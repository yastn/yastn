# Copyright 2024 The YASTN Authors. All Rights Reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
# ==============================================================================
""" Building Krylov space. """
from __future__ import annotations
from dataclasses import replace
from itertools import islice
from numbers import Number
from typing import Sequence, TypeVar

import numpy as np
import scipy.sparse.linalg as spla

from ..initialize import zeros
from ..tensor import YastnError, Leg, LegMeta, einsum, truncation_mask, Tensor
from ..tensor._auxiliary import _clear_axes, _unpack_axes, get_blocks, find_index
from ..tensor._tests import _test_axes_all
from .._split_combine_dict import split_data_and_meta, combine_data_and_meta

__all__ = ['expmv', 'eigs', 'lin_solver', 'svds']

Vector = TypeVar('Vector')


# Krylov based methods, handled by anonymous function decribing action of matrix on a vector
def expmv(f, v, t=1., tol=1e-12, ncv=10, hermitian=False, normalize=False, return_info=False, **kwargs) -> Vector:
    r"""
    Calculate :math:`e^{(tF)}v`, where :math:`v` is a vector, and :math:`F(v)` is linear operator acting on :math:`v`.

    The algorithm of: J. Niesen, W. M. Wright, ACM Trans. Math. Softw. 38, 22 (2012),
    Algorithm 919: A Krylov subspace algorithm for evaluating the phi-functions appearing in exponential integrators.

    Parameters
    ----------
        f: Callable[[vector], vector]
            defines an action of a "square matrix" on vector.

        v: vector
            input vector to apply exponential map onto.

        t: number
            exponent amplitude.

        tol: number
           targeted tolerance; it is used to update the time-step and size of Krylov space.
           The returned result should have better tolerance, as correction is included.

        ncv: int
            Initial guess for the size of the Krylov space.

        hermitian: bool
            Assume that ``f`` is a Hermitian operator, in which case Lanczos iterations are used.
            Otherwise Arnoldi iterations are used to span the Krylov space.

        normalize: bool
            Whether to normalize the result to unity using 2-norm.

        return_info: bool
            if ``True``, returns ``(vector, info)``, where

            * ``info.ncv`` : guess of the Krylov-space size,
            * ``info.error`` : estimate of error (likely over-estimate)
            * ``info.krylov_steps`` : number of execution of ``f(x)``,
            * ``info.steps`` : number of steps to reach ``t``,

        kwargs: any
            Further parameters that are passed to :func:`expand_krylov_space` and :func:`add`.
    """
    backend = v.config.backend
    # Krylov space parameters; ncv_max is not limited by v.size, as f(v) can have blocks absent in v.
    # The Krylov space exhausting the reachable subspace is detected as a happy breakdown.
    ncv, ncv_max = max(1, ncv), 30
    t_now, t_out = 0, abs(t)
    sgn = t / t_out if t_out > 0 else 0
    tau = t_out  # initial quess for a time-step
    gamma, delta = 0.8, 1.2  # Safety factors
    V, H = None, None  # reset Krylov space
    ncv_old, tau_old, omega = None, None, None
    reject, order_computed, ncv_computed = False, False, False
    info = {'ncv': ncv, 'error': 0., 'krylov_steps': 0, 'steps': 0}

    normv = v.norm()
    if normv == 0:
        if normalize:
            raise YastnError('expmv() got zero vector that cannot be normalized')
        t_out = 0
    else:
        v = v / normv

    while t_now < t_out:
        if V is None:
            V = [v]
        lenV = len(V)
        V, H, happy = v.expand_krylov_space(f, tol, ncv, hermitian, V, H, **kwargs)
        info['krylov_steps'] += len(V) - lenV + happy

        m = _krylov_dim(V, happy)
        if happy:
            tau = t_out - t_now
            h = 0
        else:
            h = H.pop((m, m - 1))
        H[(0, m)] = backend.ones((), dtype=v.yastn_dtype, device=v.device)
        T = backend.square_matrix_from_dict(H, m + 1, device=v.device)
        F = backend.expm((sgn * tau) * T)
        err = abs(h * F[m - 1, m]).item()

        # renormalized error per unit step
        omega_old, omega = omega, (t_out / tau) * (err / tol)

        # Estimate order
        if ncv == ncv_old and tau != tau_old and reject:
            order = max([1., np.log(omega / omega_old) / np.log(tau / tau_old)])
            order_computed = True
        elif reject and order_computed:
            order_computed = False
        else:
            order_computed = False
            order = 0.25 * m

        # Estimate ncv
        if ncv != ncv_old and tau == tau_old and reject:
            ncv_est = max([1.1, (omega / omega_old) ** (1. / (ncv_old - ncv))]) if omega > 0 else 1.1
            ncv_computed = True
        elif reject and ncv_computed:
            ncv_computed = False
        else:
            ncv_computed = False
            ncv_est = 2

        tau_old, ncv_old = tau, ncv
        if happy:
            omega = 0
            tau_new, ncv_new = tau, ncv
        elif m == ncv_max and omega > delta:
            tau_new, ncv_new = tau * (omega / gamma) ** (-1. / order), ncv_max
        else:
            tau_opt = tau * (omega / gamma) ** (-1. / order) if omega > 0 else t_out - t_now
            ncv_opt = int(max([1, np.ceil(m + np.log(omega / gamma) / np.log(ncv_est))])) if omega > 0 else 1
            C1 = ncv * int(np.ceil((t_out - t_now) / tau_opt))
            C2 = ncv_opt * int(np.ceil((t_out - t_now) / tau))
            tau_new, ncv_new = (tau_opt, m) if C1 < C2 else (tau, ncv_opt)

        if omega <= delta:  # Check error against target
            F[m, 0] = F[m - 1, m] * h
            F = F[:, 0]
            if happy:
                F = F[:-1]
            normF = backend.norm_matrix(F)
            normv = normv * normF
            F = F / normF
            v = _combine(V, F, **kwargs)
            t_now += tau
            info['steps'] += 1
            info['error'] += err
            V, H, reject = None, None, False
        else:
            reject = True
            H[(m, m - 1)] = h
            H.pop((0, m))
        tau = min(max(0.2 * tau, tau_new), t_out - t_now, 2 * tau)
        ncv = int(max(1, min(ncv_max, np.ceil(1.3333 * m), max(np.floor(0.75 * m), ncv_new))))
    info['ncv'] = ncv
    if not normalize:
        v = normv * v
    return (v, info) if return_info else v


EIGS_WHICH = ('LM', 'SM', 'LR', 'SR')


def eigs(f, v0, k=1, which='SR', ncv=10, maxiter=None, tol=1e-13, hermitian=False, return_info=False,
         **kwargs) -> tuple[Sequence[Number], Sequence[Vector]]:
    r"""
    Search for dominant eigenvalues of linear operator ``f`` using Krylov methods.

    By default (``maxiter=None``), a single Krylov space of dimension ``ncv`` is built from ``v0``,
    and the Ritz pairs are returned, without restarts. This is sufficient, e.g., in :meth:`yastn.tn.mps.dmrg_`,
    where ``v0`` is already a good approximation.
    With ``maxiter`` larger than 1, the Krylov space is restarted with a thick restart: the wanted Ritz vectors are kept,
    orthonormalized, together with the next Krylov vector. For hermitian ``f``, this is thick-restart Lanczos
    (K. Wu and H. Simon, SIAM J. Matrix Anal. Appl. 22, 602 (2000)). For non-hermitian ``f``, it spans the same subspace as
    the Krylov-Schur method (G. W. Stewart, SIAM J. Matrix Anal. Appl. 23, 601 (2001)), but with Ritz vectors instead of
    Schur vectors, which is less robust for nearly defective spectra. All operations are done by the backend.

    Parameters
    ----------
        f: Callable[[vector], vector]
            define an action of a 'square matrix' on the 'vector' ``v0``.
            ``f(v0)`` should preserve the signature of ``v0``.

        v0: vector
            Initial guess, 'vector' to span the Krylov space.

        k: int
            Number of desired eigenvalues and eigenvectors. The default is 1.
            If ``v0`` spans an invariant subspace of ``f`` of dimension smaller than ``k``, all its eigenpairs are returned.

        which: str
            One of [``'LM'``, ``'LR'``, ``'SM'``, ``'SR'``] specifying which `k` eigenvectors and eigenvalues to find:
            ``'LM'`` : largest magnitude,
            ``'SM'`` : smallest magnitude,
            ``'LR'`` : largest real part,
            ``'SR'`` : smallest real part.
            Note that ``'SM'`` typically targets interior eigenvalues, for which Krylov methods (without shift-and-invert) converge slowly.

        ncv: int
            Dimension of the employed Krylov space. The default is 10.
            Must be greater than ``k``, and greater than ``k + 1`` for ``maxiter > 1``.

        maxiter: int | None
            Maximal number of Krylov spaces built, i.e., of restarts plus one.
            The default is ``None``, i.e., a single Krylov space without restarts.

        tol: float
            Convergence criterion for restarts: the ``k`` eigenpairs are converged if the residual
            :math:`\|f(y) - \theta y\| \leq tol \max(|\theta|, 1)`.
            The Krylov space is also not expanded further if it becomes invariant under ``f`` within ``tol``.
            The default is ``1e-13``.

        hermitian: bool
            Assume that ``f`` is a Hermitian operator.
            Without restarts, Lanczos iterations are used; otherwise, Arnoldi iterations (with reorthogonalization).

        return_info: bool
            If ``True``, returns ``(vals, vecs, info)``, where ``info`` is a dict with fields
            ``restarts`` (number of restarts), ``krylov_steps`` (number of executions of ``f``),
            ``residuals`` (residual norms of the returned eigenpairs, estimated from the Krylov decomposition),
            and ``converged`` (whether all residuals satisfy the criterion given by ``tol``).

    Returns
    -------
        vals, vecs
            Eigenvalues (as a backend array) and the list of corresponding eigenvectors.
    """
    if which not in EIGS_WHICH:
        raise YastnError(f"eigs: which should be one of {EIGS_WHICH}.")
    if maxiter is not None and maxiter < 1:
        raise YastnError("eigs: maxiter should be None or a positive integer.")
    restarted = maxiter is not None and maxiter > 1
    if ncv < k + 1 or (restarted and ncv < k + 2):
        raise YastnError("eigs: ncv should be larger than k, and larger than k + 1 with restarts.")
    normv = v0.norm()
    if normv == 0:
        raise YastnError('Initial vector v0 of eigs should be nonzero.')

    backend = v0.config.backend
    V, H, happy = [v0 / normv], None, False
    steps, restarts = 0, 0
    while True:
        # without restarts, Lanczos for hermitian f; with restarts, Arnoldi iterations with reorthogonalization
        lenV = len(V)
        V, H, happy = v0.expand_krylov_space(f, tol, ncv, hermitian and not restarted, V, H,
                                             reorthogonalize=restarted, **kwargs)
        steps += len(V) - lenV + happy
        m = _krylov_dim(V, happy)
        T = backend.square_matrix_from_dict(H, m, device=v0.device)
        beta = 0. if happy else H[(m, m - 1)]
        if hermitian and restarted:
            T = (T + backend.conj(T).T) / 2
        val, vr = _ritz(T, which, hermitian, backend)
        kk = min(k, m)
        if not (restarted or return_info):
            break
        residuals, converged = _residuals(val, vr, beta, kk, tol)
        if not restarted or converged or happy or restarts + 1 >= maxiter:
            break
        V, H = _thick_restart(V, T, beta, val, vr, k, hermitian, backend, **kwargs)
        restarts += 1

    Y = [_combine(V, vr[:, it], **kwargs) for it in range(kk)]
    if not return_info:
        return val[:kk], Y
    info = {'restarts': restarts, 'krylov_steps': steps, 'residuals': residuals, 'converged': converged}
    return val[:kk], Y, info


def _krylov_dim(V, happy):
    """ Dimension of the Krylov space spanned by V; without a happy breakdown, the last vector is the next residual direction. """
    return len(V) if happy else len(V) - 1


def _combine(V, coeffs, **kwargs):
    """ Linear combination of the first len(coeffs) vectors in V. """
    return V[0].add(*V[1:len(coeffs)], amplitudes=coeffs, **kwargs)


def _ritz(T, which, hermitian, backend):
    """ Ritz values and vectors of the projected matrix T, ordered according to ``which``. """
    val, vr = backend.eigh(T) if hermitian else backend.eig(T)
    ind = backend.argsort_which(val, which)
    return val[ind], vr[:, ind]


def _residuals(val, vr, beta, kk, tol):
    r"""
    Residuals :math:`\|f(y) - \theta y\|` of the first kk Ritz pairs, following from the Krylov decomposition
    with beta the coupling to the next Krylov vector, and whether all of them are below ``tol`` relative to max(|theta|, 1).
    """
    m = vr.shape[0]
    residuals = [float(abs(beta * vr[m - 1, it])) for it in range(kk)]
    converged = all(r <= tol * max(float(abs(val[it])), 1.) for it, r in enumerate(residuals))
    return residuals, converged


def _thick_restart(V, T, beta, val, vr, k, hermitian, backend, **kwargs):
    """
    Keep p = k + (m - k) // 2 (at most m - 1) Ritz vectors, orthonormalized, and the next Krylov vector V[m].
    The Krylov decomposition f(V Q) = V Q (Q^dag T Q) + beta V[m] (e_m^T Q) holds for the invariant subspace Q of T.
    For hermitian T, Q are its eigenvectors (thick-restart Lanczos). Otherwise, Q is an orthonormal basis of the wanted
    eigenvectors; for real T, of the real and imaginary parts of one eigenvector of each complex-conjugate pair,
    so that the basis stays real. Returns the new basis and the projected matrix, as dict of backend scalars.
    """
    m = vr.shape[0]
    p = min(k + (m - k) // 2, m - 1)
    if hermitian:
        Q, Tn = vr[:, :p], backend.diag_create(val[:p])
    else:
        if backend.is_complex(T):
            Y = vr[:, :p]
        else:  # real T: a complex-conjugate pair gives two real vectors; it is kept or dropped together
            scale = max(float(abs(val[0])), 1.)
            ind_re, ind_im = [], []
            for it in range(m):
                n = len(ind_re) + len(ind_im)
                if n >= p:
                    break
                im = float(backend.imag(val[it]))
                if abs(im) <= 1e-12 * scale:
                    ind_re.append(it)
                elif im > 0:  # one eigenvector per pair
                    if n + 2 > m - 1:
                        break
                    ind_re.append(it)
                    ind_im.append(it)
            cols = [backend.real(vr[:, ind_re])] + ([backend.imag(vr[:, ind_im])] if ind_im else [])
            Y = backend.concatenate(cols, axis=1)
        Q, _ = backend.qr(Y)
        Tn = backend.conj(Q).T @ T @ Q
        p = Q.shape[1]
    H = {(i, j): Tn[i, j] for i in range(p) for j in range(p)}
    H.update({(p, j): beta * Q[m - 1, j] for j in range(p)})
    return [_combine(V, Q[:, i], **kwargs) for i in range(p)] + [V[m]], H


def lin_solver(f, b, v0, ncv=10, tol=1e-13, pinv_tol=1e-13, hermitian=False, maxiter=None, return_info=False,
               **kwargs) -> tuple[Vector, Number]:
    r"""
    Search for solution of the linear equation ``f(x) = b``, where ``x`` is estimated vector and ``f(x)`` is matrix-vector operation.

    The residual is minimized in the Krylov space spanned by the residual of the initial guess (GMRES),
    with the projected least-squares problem solved by pseudoinverse [1].
    With ``maxiter`` larger than 1, the Krylov space is restarted from the current residual (restarted GMRES)
    until the residual is below ``tol`` relative to the norm of ``b``.

    Ref.[1] https://www.math.iit.edu/~fass/577_ch4_app.pdf

    Parameters
    ----------
        f: function
            define an action of a 'square matrix' on the 'vector' ``v0``.
            ``f(v0)`` should preserve the signature of ``v0``.

        b: Tensor
            free term for the linear equation.

        v0: Tensor
            Initial guess.

        ncv: int
            Dimension of the employed Krylov space. The default is 10.

        tol: float
            Target residual :math:`\|f(x) - b\| \leq tol \|b\|` for restarts.
            The Krylov space is also not expanded further if it becomes invariant under ``f`` within ``tol``;
            the solution in that space is then exact up to ``pinv_tol``. The default is ``1e-13``.

        pinv_tol: float
            Cutoff for pseudoinverse. Sets lower bound on inverted Schmidt values.
            The default is ``1e-13``.

        hermitian: bool
            Not used; Arnoldi iterations with reorthogonalization are used also for hermitian ``f``,
            as the Lanczos recurrence loses orthogonality, which spoils the least-squares solution.
            Kept for compatibility.

        maxiter: int | None
            Maximal number of Krylov spaces built, i.e., of restarts plus one.
            The default is ``None``, i.e., a single Krylov space without restarts.

        return_info: bool
            If ``True``, returns ``(vf, res, info)``, where ``info`` is a dict with fields
            ``restarts`` (number of restarts), ``krylov_steps`` (number of executions of ``f``),
            and ``converged`` (whether the residual is below the target given by ``tol``).

    Returns
    -------
        vf: Tensor
            Approximation of ``v`` in ``f(v) = b`` problem.

        res: float
            norm of the residual vector ``r = norm(f(vf) - b)``.
    """
    if maxiter is not None and maxiter < 1:
        raise YastnError("lin_solver: maxiter should be None or a positive integer.")
    backend = v0.config.backend
    maxiter = 1 if maxiter is None else maxiter
    target = tol * b.norm().item()

    x, r = v0, b - f(v0)
    normr = r.norm()
    steps, cycles = 1, 0
    while normr.item() > target and cycles < maxiter:
        Q = [r / normr]
        Q, H, happy = r.expand_krylov_space(f, tol, ncv, False, Q, reorthogonalize=True, **kwargs)
        steps += len(Q) - 1 + happy
        m = _krylov_dim(Q, happy)
        # projected problem: (m + 1) x m least squares, or m x m for an invariant Krylov space
        rows = m if happy else m + 1
        T = backend.square_matrix_from_dict(H, rows, device=v0.device)[:rows, :m]
        e1 = backend.to_tensor([1] + [0] * (rows - 1), dtype='complex128' if backend.is_complex(T) else 'float64',
                               device=v0.device)
        y = backend.pinv(T, rcond=pinv_tol) @ (normr * e1)  # normr keeps the dependence on b for autograd
        x = _combine([x, *Q], [1, *y], **kwargs)
        r = b - f(x)
        normr = r.norm()
        steps, cycles = steps + 1, cycles + 1
    if not return_info:
        return x, normr
    info = {'restarts': max(cycles - 1, 0), 'krylov_steps': steps, 'converged': normr.item() <= target}
    return x, normr, info


def svds(A : Tensor, axes=(0, 1), k=1, ncv=None, tol=0, which='LM', v0=None, maxiter=None, return_singular_vectors=True, \
         solver='arpack', options=None, **kwargs) -> tuple[Tensor, Tensor, Tensor]:
    r"""
    Search for dominant singular values of tensor A using Arnoldi algorithm.

    Parameters
    ----------
        axes: tuple[int, int] | tuple[Sequence[int], Sequence[int]]
            Specify two groups of legs between which to perform SVD, as well as
            their final order.

        v0: None
            Initial guess is not supported yet; should be ``None``.

        k: int = float('inf')
            Number of singular values and singular vectors to compute. Must satisfy 1 <= k <= kmax,
            where kmax=min(M, N) for solver='propack' and kmax=min(M, N) - 1 otherwise.

        tol: float, optional
            Tolerance for singular values. Zero (default) means machine precision.

        which: str
            One of [``'LM'``, ``'LR'``, ``'SM'``, ``'SR'``] specifying which `D_total` singular vectors and singular values to find:
            ``'LM'`` : largest magnitude,
            ``'SM'`` : smallest magnitude,
            ``'LR'`` : largest real part,
            ``'SR'`` : smallest real part.

        Additional kwargs:

            sU: int = 1
                Signature of the new leg in `U`; equal to 1 or -1. The default is 1.
                `V` is going to have the opposite signature on the connecting leg.

            nU: bool = True
                Whether or not to attach the charge of ``a`` to `U`.
                If ``False``, it is attached to `V`. The default is ``True``.

            Uaxis, Vaxis: int, int = -1, 0
                specify which leg of `U` and `V` tensors are connecting with `S`. By default,
                it is the last leg of `U` and the first of `V`.

            compute_uv: bool = None
                alias for return_singular_vectors. When provided, it overrides the value of return_singular_vectors.
                For syntax consistency with :meth:`yastn.linalg.svd` and :meth:`yastn.linalg.svd_with_truncation`.

            fix_signs: bool = True
                Whether or not to fix phases in `U` and `V`,
                so that the largest element in each column of `U` is positive.
                Provide uniqueness of decomposition for non-degenerate cases.
                The default is ``False``.

            These parameters govern the truncation of singular triples after leading-k singular triples are found.

            reltol: float = 0
                relative tolerance of singular values below which to truncate across all blocks.

            reltol_block: float = 0
                relative tolerance of singular values below which to truncate within individual blocks.

            D_total: int = None
                alias for k. When provided, it overrides the value of k.
                For syntax consistency with :meth:`yastn.linalg.svd` and :meth:`yastn.linalg.svd_with_truncation`.

            D_block: int = float('inf')
                largest number of singular values to keep in a single block. Default is to keep all.

            largest_gap: bool
                If ``True``, enlarge the truncation range specified by other arguments by shifting
                the cut to the largest gap between to-be-truncated singular values across all blocks.
                It provides a heuristic mechanism to avoid truncating part of a multiplet.
                If ``True``, ``tol_block`` and ``D_block`` are ignored, as ``largest_gap`` is a global condition.
                The default is ``False``.

            eps_multiplet: float
                Relative tolerance on multiplet splitting. If relative difference between
                two consecutive elements of ``S`` is larger than ``eps_multiplet``, these
                elements are not considered as part of the same multiplet.
                Partially truncated multiplets are truncated down.
                The default is None, when this scheme is not used.
                If ``True``, ``tol_block`` and ``D_block`` are ignored, as ``eps_multiplet`` is a global condition.
                Cannot be used together with largest_gap scheme.

            hermitian: bool
                If True, blocks related by hermitian conjugation are truncated equally, truncating down to the intersecting part.
                The default is False.

            mask_f: function[yastn.Tensor] -> yastn.Tensor
                custom truncation-mask function.
                If provided, it overrides all other truncation-related arguments.
    """
    if v0 is not None:
        raise YastnError("svds: initial guess v0 is not supported.")
    sym = A.config.sym
    k = max(kwargs.get('D_total', 1), k)
    return_singular_vectors= kwargs.get('compute_uv', return_singular_vectors)
    sU= kwargs.get('sU', 1)
    nU= kwargs.get('nU', True)
    Uaxis= kwargs.get('Uaxis', -1)
    Vaxis= kwargs.get('Vaxis', 0)
    fix_signs= kwargs.get('fix_signs', True)
    eps_multiplet= kwargs.get('eps_multiplet', 1e-13)

    _test_axes_all(A, axes)
    lout_l, lout_r = _clear_axes(*axes)
    axes = _unpack_axes(A.mfs, lout_l, lout_r)

    Amat = A.fuse_legs(axes=axes, mode='hard')
    rows, cols = Amat.get_legs()

    def make_dummy_leg(l):
        if type(l) is Leg:
            return Leg(sym=l.sym, s=l.s, t=l.t, D= (1,)*len(l.t))
        if type(l) is LegMeta:
            return replace(l, D= (1,)*len(l.t), legs=(make_dummy_leg(il) for il in l.legs))
        raise YastnError('Leg type not recognized')

    v0_row = zeros(config=A.config, legs=(rows.conj(), make_dummy_leg(rows)) )
    _, row_meta = split_data_and_meta(v0_row.to_dict(level=0))
    v0_col = zeros(config=A.config, legs=(cols.conj(), make_dummy_leg(cols)) )
    _, col_meta = split_data_and_meta(v0_col.to_dict(level=0))

    # take care of negative strides
    _f_fix_shape= lambda x: x if len(x.shape)==1 else x.reshape(-1)
    _f_fix_strides = lambda x: x if np.sum(np.array(x.strides)<0)==0 else x.copy()
    to_tensor = lambda x: Amat.config.backend.to_tensor(
        _f_fix_strides(x),
        dtype=Amat.yastn_dtype, device=Amat.device)
    to_numpy = lambda x: Amat.config.backend.to_numpy(x)

    def mv(v): # Av
        col = Tensor.from_dict(combine_data_and_meta(to_tensor(_f_fix_shape(v)), col_meta))
        res = einsum('ij,jx->ix', Amat, col)
        row, res_meta = split_data_and_meta(res.to_dict(level=0), squeeze=True)
        return to_numpy(row)

    def vm(v): # A^\dag v  vs  (v* A)^\dag = A^\dag v
        row = Tensor.from_dict(combine_data_and_meta(to_tensor(_f_fix_shape(v)).conj(), row_meta))
        res = einsum('ix,ij->jx', row, Amat)
        col, res_meta= split_data_and_meta(res.to_dict(level=0), squeeze=True)
        return to_numpy(col.conj())

    # step 2: invoke dense svds
    lop_A = spla.LinearOperator((v0_row.size, v0_col.size), matvec=mv, rmatvec=vm)
    U, S, Vh = spla.svds(lop_A, k=k, ncv=ncv, tol=tol, which=which, v0=None, maxiter=maxiter, \
                                    return_singular_vectors=return_singular_vectors, solver=solver, options=options,) #rng=None)

    # Individual singular vectors are ordered by magnitude in ascending manner [scipy], across all charge sectors.
    # Instead, we want to have them ordered by charge sectors, and then by magnitude within each sector.
    # Locate the charge sectors of the singular vector by position of the largest element in the vector.
    #
    # A = U S Vh , while vA = v0_row A with vA having a structure of rows a
    #              and A v0_col = Av with Av having s structure of cols
    #
    rowA = v0_row.conj()
    colA = v0_col.conj()

    # ISSUE: in case of degeneracy, the singular vectors can be mixed-up across sectors
    #        null-space is completely degenerate
    # TODO: check if degeneracy, else post-process to separate sectors
    # gaps= _find_gaps(S, tol=kwargs.get('reltol',0), eps_multiplet=eps_multiplet, which=which)
    # if sum(gaps<eps_multiplet)>0:
    #     raise NotImplemented('Resolving degeneracies in svds not implemented yet')

    U_sorted = {}
    index_to_charge = []
    bl_rowA = get_blocks(sym, rowA.struct)
    for c_block, slc in zip(bl_rowA.t.tolist(), bl_rowA.slc.tolist()):
        c_sector = tuple(c_block[0])
        index_to_charge += [c_sector] * (slc[1] - slc[0])
        U_sorted[c_sector] = []

    # charge density per sector for multiplet of dim d located at i-d+1:i+1
    def n_occ(i, d):
        bl_rowA = get_blocks(sym, rowA.struct)
        return np.asarray([[np.linalg.norm(U[slice(*slc), i - m]) ** 2 for slc in bl_rowA.slc] for m in range(d)])

    # overlap matrix for single non-zero charge sector, iterate over subspace
    # with ascending index (compatible with slicing of U below)
    def overlaps_per_sector(c_sec, d):
        bl_rowA = get_blocks(sym, rowA.struct)
        ic = find_index(bl_rowA.t, np.array(c_sec, dtype=np.int64))
        ic_slc = bl_rowA.slc[ic]
        overlaps= np.asarray([[U[slice(*ic_slc), i + 1 - d + m_row].conj() @ U[slice(*ic_slc), i + 1 - d + m_col]
                                for m_col in range(d)] for m_row in range(d)])
        return overlaps

    def get_sharp_sectors(overlap_diag):
        assert np.all(np.isclose(overlap_diag, 0, atol=1e-12) | np.isclose(overlap_diag, 1, atol=1e-12)), "The degeneracy within the sector is not resolved"
        return np.rint(overlap_diag)

    # Relate dense singular vectors to charge sectors. Traverse singular vectors in descending order of magnitude.
    isvals = iter(range(len(S)-1,-1,-1))
    for i in isvals:
        if S[i] < kwargs.get('reltol', 0) * S[-1]:
            break # For finite reltol, this eliminates the kernel of A and its degeneracy
        # look-ahead at the dimension d of the degenerate subspace
        d = sum(S[i] - S[:i+1] < eps_multiplet)
        if d > 1: # Treat degenerate subspace

            # 1) find components of degen. subspace and compute charge density per charge sector C_secs
            C = n_occ(i, d)
            bl_rowA = get_blocks(sym, rowA.struct)
            C_secs = np.asarray([[tuple(c.ravel().tolist()) for c in bl_rowA.t] for m in range(d)])
            assert np.allclose(np.sum(C, axis=1), 1, rtol=1.0e-14,  atol=1.0e-14), 'Degenerate subspace not properly separated'

            # 2) identify charge sectors that contain the degenerate subspace
            mask = C > 1.0e-14

            # non-zero C_sectors. In each row, there are nzC_secs.shape[1] sectors, with charges in last dimension of nzC_secs
            nzC_secs = C_secs[np.ix_(np.any(mask, axis=1), np.any(mask, axis=0))]
            if nzC_secs.shape[0] < nzC_secs.shape[1]: # more non-empty charge sectors than degenerate singular triples
                raise YastnError('Singular triples i-d+1:i+1 are a part of incomplete multiplet. Charge cannot be well-defined.')

            # 3) find basis in which singular triples are charge density operator eigenstates
            nv = nzC_secs.shape[0]
            full_overlap = np.zeros((nv * nzC_secs.shape[1],) * 2, dtype=U.dtype)
            for nz_sec in range(nzC_secs.shape[1]):
                full_overlap[nz_sec * nv: (nz_sec + 1) * nv, nz_sec * nv: (nz_sec + 1) * nv] = \
                    overlaps_per_sector(tuple(nzC_secs[0, nz_sec, :]), d)

            D_0, B_0 = np.linalg.eigh(full_overlap) # o1 = B @ np.diag(D) @ B.
            sec_mask = get_sharp_sectors(D_0)
            assert sum(sec_mask)==nv, f"We should resolve multiplet of size {nv}, instead {sum(sec_mask)}"

            # build unitary from non-zero sections of B_0 corresponding to sharp sectors (D_0=1)
            UB = np.asarray([B_0[:, -u][abs(B_0[:, -u]) > 1.0e-14] for u in range(nv, 0, -1)]).T
            U[:, i - d + 1: i + 1] = U[:, i - d + 1: i + 1] @ UB
            Vh[i - d + 1: i + 1, :] = UB.conj().T @ Vh[i - d + 1: i + 1, :]

            for x in range(d):
                U_sorted[index_to_charge[np.argmax(np.abs(U[:, i - d + 1 + x]))]].append(i - d + 1 + x)

            next(islice(isvals, d - 1, d - 1), None) # skip ahead
            continue
        if i == 0:
            # special case of last singular triple being a part of a multiplet
            # 1) find components of degen. subspace and compute charge density per charge sector C_secs
            C = n_occ(i, 1)
            assert np.allclose(np.sum(C, axis=1), 1, rtol=1.0e-14,  atol=1.0e-14), 'Degenerate subspace not properly separated'

            # 2) identify charge sectors that contain the degenerate subspace
            mask = C > 1.0e-14
            if np.sum(mask) > 1: # it's a part of a multiplet
                if kwargs.get('largest_gap', False):
                    continue
                raise YastnError('Last singular triple is part of a multiplet without well-defined charge')
        U_sorted[index_to_charge[np.argmax(np.abs(U[:, i]))]].append(i)

    # Step X: construct internal leg
    t_row, D_i = zip(*((c, len(U_sorted[c])) for c in U_sorted if len(U_sorted[c]) > 0))
    n_i = tuple((Amat.n,) * len(t_row) if nU else (rows.sym.zero(),) * len(t_row))
    t_i_nU = sym.fuse(np.concatenate((
            np.array(t_row, dtype=np.int64).reshape((len(t_row), 1, rows.sym.NSYM)),
            np.array(n_i, dtype=np.int64).reshape((len(t_row), 1, rows.sym.NSYM))), axis=1),
            (rows.s, -1), -sU)
    t_i_nU = tuple(map(tuple, t_i_nU.tolist()))

    leg_internal = Leg(sym=rows.sym, s=sU, t=t_i_nU, D=D_i)

    U, S, Vh = to_tensor(U), to_tensor(S), to_tensor(Vh)
    symU = zeros(config=A.config, legs=(rows, leg_internal), n=(Amat.n if nU else None), dtype=Amat.yastn_dtype)
    symS = zeros(config=A.config, legs=(leg_internal.conj(), leg_internal), isdiag=True)
    symVh = zeros(config=A.config, legs=(leg_internal.conj(), cols), n=(Amat.n if not nU else None), dtype=Amat.yastn_dtype)

    # embed singular triples into blocks of symmetric tensors in descending order of magnitude
    bl_rowA = get_blocks(sym, rowA.struct)
    bl_colA = get_blocks(sym, colA.struct)
    bl_Amat = get_blocks(sym, Amat.struct)
    bl_symU = get_blocks(sym, symU.struct)

    for c in bl_symU.t:
        i_col_sector = find_index(bl_Amat.t[:, 0, :], c[0], sorted=True)
        c_col_sector = bl_Amat.t[i_col_sector, 1, :]
        inds = U_sorted[tuple(c[0])]
        if len(inds) < 1:
            continue
        i_row_sector = find_index(bl_rowA.t[:, 0, :], c[0], sorted=True)
        symU[c[0], c[1]] = U[slice(*bl_rowA.slc[i_row_sector]), inds]
        symS[c[1], c[1]] = S[inds].real
        i_col_sector = find_index(bl_colA.t[:, 1, :], c_col_sector, sorted=False)
        symVh[c[1], c_col_sector] = Vh[inds, slice(*bl_colA.slc[i_col_sector])]

    # fix relative phases of singular vectors
    if fix_signs:
        bl_symVh = get_blocks(sym, symVh.struct)
        meta_fix = []
        for c, slU, DU in zip(bl_symU.t, bl_symU.slc, bl_symU.D):
            i_col_sector = find_index(bl_Amat.t[:, 0, :], c[0], sorted=True)
            c_col_sector = bl_Amat.t[i_col_sector, 1, :]
            i_symVh_sector = find_index(bl_symVh.t, [c[1], c_col_sector], sorted=True)
            slVh = bl_symVh.slc[i_symVh_sector]
            DVh = bl_symVh.D[i_symVh_sector]
            meta_fix.append((None, None, slice(*slU), tuple(DU), None, slice(*slVh), tuple(DVh)))
        symU._data, symVh._data = A.config.backend.fix_svd_signs(symU._data, symVh._data, meta_fix)

    # Additional truncation
    Smask = truncation_mask(symS,
                            tol=kwargs.get('reltol', float('-inf')), tol_block=kwargs.get('reltol_block', float('-inf')),
                            D_total=kwargs.get('D_total', k), D_block=kwargs.get('D_block', float('inf')),
                            largest_gap=kwargs.get('largest_gap', False),
                            eps_multiplet=kwargs.get('eps_multiplet', None),
                            hermitian=kwargs.get('hermitian', False),
                            mask_f=kwargs.get('mask_f', None))
    symU, symS, symVh = Smask.apply_mask(symU, symS, symVh, axes=(1, 0, 0))

    symU = symU.unfuse_legs(axes=0)
    symVh = symVh.unfuse_legs(axes=1)

    symU = symU.moveaxis(source=-1, destination=Uaxis)
    symVh = symVh.moveaxis(source=0, destination=Vaxis)

    return symU, symS, symVh
