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
from itertools import islice
from numbers import Integral, Number
from typing import Any, TypeVar

import numpy as np

from ._vector import KrylovVector
from ..backend import backend_np
from ..tensor import YastnError

__all__ = ['expmv', 'eigs', 'lin_solver']

Vector = TypeVar('Vector', bound=KrylovVector)


EXPMV_TESTS = 3  # number of consecutive dimensions of the Krylov space that have to pass the test of convergence in expmv
EXPMV_MAX_SHORT_STEPS = 1000  # expmv does not start a longer sequence of time steps much shorter than 1 / (norm of f)


# Krylov based methods, handled by anonymous function decribing action of matrix on a vector
def expmv(f, v, t=1., tol=1e-12, ncv=None, hermitian=False, normalize=False, return_info=False, *,
          ncv_max=None, **kwargs) -> Vector | tuple[Vector, dict]:
    r"""
    Calculate :math:`e^{(tF)}v`, where :math:`v` is a vector, and :math:`F(v)` is linear operator acting on :math:`v`.

    The evolution is divided into time steps, each calculated in a Krylov space built from the current vector.
    From dimension ``ncv``, the error is estimated after each new vector. The space is expanded until the error for the whole
    remaining time is within the tolerance in three consecutive dimensions, as a single estimate can vanish accidentally,
    e.g., for a periodic evolution. If this does not happen up to dimension ``ncv_max``, the time step is shortened.

    The estimate of the error and the correction added to the result follow: J. Niesen, W. M. Wright,
    ACM Trans. Math. Softw. 38, 22 (2012), Algorithm 919: A Krylov subspace algorithm for evaluating the phi-functions
    appearing in exponential integrators.

    Parameters
    ----------
        f: Callable[[vector], vector]
            defines an action of a "square matrix" on vector.

        v: vector
            input vector to apply exponential map onto.

        t: number
            exponent amplitude; a Python or NumPy scalar.

        tol: number
            Target error, relative to the norm of the result; each time step gets a share proportional to its length.
            Values below 20 times the machine precision are replaced by it.
            The default is ``1e-12``.

        ncv: int | None
            Dimension of the Krylov space from which convergence is tested, after each new vector.
            The default is ``None``, i.e., 5, or ``ncv_max`` if it is smaller. As three consecutive dimensions have to pass,
            at least ``ncv + 2`` vectors are used, unless the space is exhausted, or ``ncv_max`` is reached.
            A part of the space that is very weakly coupled to ``v``, and grows much faster than the rest, can be missed
            if it is not reached by the Krylov space; the error is then underestimated. It is rare, and a larger ``ncv``
            makes it less likely.

        hermitian: bool
            Assume that ``f`` is a Hermitian operator, in which case Lanczos iterations are used.
            Otherwise Arnoldi iterations with reorthogonalization are used to span the Krylov space.

        normalize: bool
            Whether to normalize the result to unity using 2-norm.

        return_info: bool
            if ``True``, returns ``(vector, info)``, where ``info`` is a dict with fields

            * ``'error'`` : estimate of the error relative to the norm of the result. It includes the growth of
              errors of the previous time steps, and of rounding errors, so it can be above ``tol``,
            * ``'converged'`` : whether ``'error'`` is not above ``tol``,
            * ``'krylov_steps'`` : number of executions of ``f``,
            * ``'steps'`` : number of time steps to reach ``t``,
            * ``'ncv'`` : the largest dimension of the Krylov space,
            * ``'tol'`` : the one used.

        ncv_max: int | None
            The largest dimension of the Krylov space, at least 2. The default is ``None``, i.e., 30, or ``ncv``
            if it is larger. A smaller value limits the memory, but requires more executions of ``f`` in total. Values
            below about 10 are not recommended, as the number of time steps grows very fast, in particular for small ``tol``.
            :class:`yastn.YastnError` is raised if reaching ``tol`` would take thousands of very short time steps.

        kwargs: any
            Further parameters that are passed to :meth:`yastn.KrylovVector.add`.

    Returns
    -------
        vector | tuple[vector, dict]
            :math:`e^{(tF)}v` (normalized if ``normalize``), and ``info`` if ``return_info``.
    """
    _check_vector('expmv', v)
    _check_tol('expmv', tol)
    ncv, ncv_max = _check_ncv('expmv', ncv, ncv_max, default=5, default_max=30)
    if ncv_max < 2:
        raise YastnError("expmv: ncv_max should be at least 2.")
    t_now, t_out = 0., abs(t)
    if not t_out < float('inf'):  # also True for nan
        raise YastnError("expmv: t should be a finite number.")
    backend = v.config.backend
    normv = v.norm()
    lowest_tol = _lowest_tol(normv, backend)
    tol = max(tol, lowest_tol)
    log_scale = 0 * normv  # the result is multiplied by exp(log_scale)
    if normv == 0:
        if normalize:
            raise YastnError('expmv() got zero vector that cannot be normalized')
        t_out = 0.
    else:
        v = v / normv
    sgn = t / t_out if t_out > 0 else 0
    error, krylov_steps, steps, largest = 0., 0, 0, 0

    while t_now < t_out:
        space = _KrylovSpace([v], hermitian, **kwargs)
        tau = t_out - t_now
        errs, accepted = [], False
        while not (accepted or space.happy or space.m >= ncv_max):
            space.add(f(space.V[-1]))
            krylov_steps += 1
            m = space.m
            if m >= ncv or space.happy:
                T, rate = _expmv_test_matrix(space, m, sgn, hermitian)
                errs.append(_expmv_error(T, m, tau))
                err = max(errs[-EXPMV_TESTS:])
                accepted = len(errs) >= EXPMV_TESTS and err <= tol * tau / t_out
        if not accepted:
            # Shorten the time step for the same space, until its largest dimensions pass the test, with a margin for
            # the growth of errors in the next steps. Dimension 1 is not used: its estimate is linear in tau, as is the target.
            # For an invariant space, the error is zero, but the exponent can be out of the range of floating-point numbers.
            dims = [m] if space.happy else range(max(2, m + 1 - EXPMV_TESTS), m + 1)
            Ts = [_expmv_test_matrix(space, n, sgn, hermitian)[0] for n in dims]
            while True:
                err, target = max(_expmv_error(T, n, tau) for T, n in zip(Ts, dims)), 0.1 * tol * tau / t_out
                if err <= target:
                    break
                tau = tau * max(0.5, min(0.9, (target / err) ** (1 / m)))  # approach the solution from above
                if tau < lowest_tol * t_out:
                    raise YastnError("expmv: time step is negligible compared with t; use larger ncv_max or tol.")
            # a long evolution can need many steps, but each of them should then cover a time of at least 0.01 / (norm of f)
            if not space.happy and (t_out - t_now) / tau > EXPMV_MAX_SHORT_STEPS and tau * np.linalg.norm(Ts[-1][:m, :m]) < 0.01:
                raise YastnError(f"expmv: ncv_max={ncv_max} is too small to reach tol={tol:.1e}; it would take about "
                                 f"{(t_out - t_now) / tau:.0e} time steps. Use larger ncv_max or tol.")
        H = backend.square_matrix_from_dict(space.H, m)
        T = _expmv_matrix(H, 0. if space.happy else space.beta, rate, sgn, backend)
        # An invariant space does not use the additional dimensions; their elements of F, of the order of one, would only
        # spoil the accuracy of the others, which can be very small for a strongly non-normal f.
        F = backend.expm(tau * (T[:m, :m] if space.happy else T))
        v = _combine(space.V, F[:m, 0] if space.happy else [*F[:m, 0], F[m - 1, m] * space.beta], **kwargs)
        normt = v.norm()  # not the norm of F[:m, 0], as Lanczos vectors can lose orthogonality
        v = v / normt
        normv = normv * normt
        log_scale = log_scale + tau * sgn * space.H[(0, 0)]
        # Errors of the previous steps can grow with the largest rate, while the norm of the solution grows by normt.
        # The same applies to rounding errors: in the initial vector, and in f during the step, integrated over its time.
        x = min(tau * rate, 700.)
        growth, integral = np.exp(x).item(), tau * (np.expm1(x).item() / x if x > 0 else 1)
        rounding = (growth + space.scale * integral) * lowest_tol / 20
        error = (error * growth + rounding) / normt.item() + err
        t_now = t_now + tau if tau < t_out - t_now else t_out
        steps, largest = steps + 1, max(largest, m)

    if normalize:  # keep only the phase
        normv, log_scale = 1., log_scale - log_scale.real
    v = v * (normv * backend.exp(log_scale, 1))
    if not return_info:
        return v
    info = {'error': error, 'converged': error <= tol, 'krylov_steps': krylov_steps, 'steps': steps,
            'ncv': largest, 'tol': tol}
    return v, info


def _expmv_matrix(H, h, rate, sgn, backend):
    r"""
    Projected matrix sgn * H of dimension m, extended by two dimensions.
    It is shifted by <V[0]|sgn * f|V[0]>, taking the overall growth, decay, and phase out of the exponent.
    For a Hermitian f, the norm of the shifted result is not smaller than 1.

    Column m gives the correction from the next Krylov vector V[m]. Row m + 1 gives the norm of the neglected part;
    it is generated by the coupling h to V[m], and grows with the given rate. It does not affect the other rows.
    """
    m = len(H)
    shift = (sgn * H[:1, :1])[0, 0]  # multiplied as an array, as numpy < 2 promotes scalars of single precision to double
    T = backend.square_matrix_from_dict({(0, 0): shift}, m + 2)
    T[:m, :m] = sgn * H
    for i in range(m):
        T[i, i] -= shift
    T[0, m] = sgn
    T[m + 1, m - 1] = h
    T[m + 1, m + 1] = rate
    return T


def _expmv_test_matrix(space, m, sgn, hermitian):
    """ Matrix used to estimate the error for the first m Krylov vectors, and the largest rate of growth, both shifted. """
    H = space.matrix(m + 1)
    H, h = H[:m, :m], abs(H[m, m - 1])
    T = _expmv_matrix(H, h, 0., sgn, backend_np)
    rate, T[m + 1, m + 1] = _growth_rates(T[:m, :m], h, sgn, hermitian)
    return T, rate


def _expmv_error(T, m, tau):
    """ Estimate of the error relative to the norm of the result; inf if the exponent is out of the range of its data type. """
    F = backend_np.expm(tau * T)
    normF, err = np.linalg.norm(F[:m, 0]).item(), abs(F[m + 1, 0]).item()
    return err / normF if 0 < normF < 0.01 * np.finfo(F.dtype).max and err < 1e100 * normF else float('inf')


EIGS_WHICH = ('LM', 'SM', 'LR', 'SR')


def eigs(f, v0, k=1, which='SR', ncv=None, maxiter=None, tol=1e-13, hermitian=False, return_info=False, *,
         ncv_max=None, **kwargs) -> tuple[Any, list[Vector]] | tuple[Any, list[Vector], dict]:
    r"""
    Search for dominant eigenvalues of linear operator ``f`` using Krylov methods.

    The Krylov space is built from ``v0`` by Arnoldi iterations with reorthogonalization.
    From dimension ``ncv``, convergence is tested after each new vector, up to dimension ``ncv_max``.
    By default, ``ncv_max`` is equal to ``ncv`` and ``maxiter=None``, i.e., the Ritz pairs in a single Krylov space
    of dimension ``ncv`` are returned, also if they are not converged. This is sufficient, e.g., in :meth:`yastn.tn.mps.dmrg_`,
    where ``v0`` is already a good approximation.
    With ``maxiter`` larger than 1, a Krylov space of dimension ``ncv_max`` is restarted with a thick restart:
    the wanted Ritz vectors are kept, orthonormalized, together with the next Krylov vector.
    For hermitian ``f``, this is thick-restart Lanczos (K. Wu and H. Simon, SIAM J. Matrix Anal. Appl. 22, 602 (2000)).
    For non-hermitian ``f``, it spans the same subspace as the Krylov-Schur method (G. W. Stewart, SIAM J. Matrix Anal. Appl.
    23, 601 (2001)), but with Ritz vectors instead of Schur vectors, which is less robust for nearly defective spectra.
    All operations are done by the backend.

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
            As the Krylov space is built from a single vector, copies of a degenerate eigenvalue can be missed.

        which: str
            One of [``'LM'``, ``'LR'``, ``'SM'``, ``'SR'``] specifying which `k` eigenvectors and eigenvalues to find:
            ``'LM'`` : largest magnitude,
            ``'SM'`` : smallest magnitude,
            ``'LR'`` : largest real part,
            ``'SR'`` : smallest real part.
            Note that ``'SM'`` typically targets interior eigenvalues, for which Krylov methods (without shift-and-invert) converge slowly.

        ncv: int | None
            Dimension of the Krylov space from which convergence is tested, after each new vector.
            The default is ``None``, i.e., 10, or ``ncv_max`` if it is smaller.
            Convergence is tested only for the Ritz pairs in the Krylov space, so it is possible to converge to an eigenpair
            that is not among the wanted ones: if the overlap of ``v0`` with the wanted eigenvector is below about ``tol``,
            or for a clustered spectrum (a small gap between the wanted eigenvalues and the rest).
            A larger ``ncv`` makes this less likely.

        maxiter: int | None
            Maximal number of Krylov spaces built, i.e., of restarts plus one.
            The default is ``None``, i.e., a single Krylov space without restarts.

        tol: float
            Convergence criterion: the ``k`` eigenpairs are converged if the residual
            :math:`\|f(y) - \theta y\| \leq tol \|f\|`, where the norm of ``f`` is estimated by the largest norm of ``f(v)``
            for normalized vectors ``v`` in the Krylov space.
            Values below 20 times the machine precision are replaced by it.
            The default is ``1e-13``.

        hermitian: bool
            Assume that ``f`` is a Hermitian operator: eigenvalues are real, and eigenvectors are orthogonal.
            Arnoldi iterations are used also in this case, as Lanczos vectors lose orthogonality when an eigenvalue converges,
            which gives copies of eigenvalues and inaccurate eigenvectors.

        return_info: bool
            If ``True``, returns ``(vals, vecs, info)``, where ``info`` is a dict with fields
            ``restarts`` (number of restarts), ``krylov_steps`` (number of executions of ``f``),
            ``residuals`` (residual norms of the returned eigenpairs, estimated from the Krylov decomposition),
            ``converged`` (whether all residuals satisfy the criterion given by ``tol``),
            ``ncv`` (the largest dimension of the Krylov space), and ``tol`` (the one used).

        ncv_max: int | None
            The largest dimension of the Krylov space. The default is ``None``, i.e., the same as ``ncv``.
            Must be greater than ``k``, and greater than ``k + 1`` for ``maxiter > 1``.

        kwargs: any
            Further parameters that are passed to :meth:`yastn.KrylovVector.add`.

    Returns
    -------
        vals, vecs
            Eigenvalues (as a backend array) and the list of corresponding eigenvectors.

        info: dict
            Only if ``return_info``, see above.
    """
    _check_vector('eigs', v0)
    if which not in EIGS_WHICH:
        raise YastnError(f"eigs: which should be one of {EIGS_WHICH}.")
    if not isinstance(k, Integral) or k < 1:
        raise YastnError("eigs: k should be a positive integer.")
    _check_tol('eigs', tol)
    _check_maxiter('eigs', maxiter)
    maxiter = 1 if maxiter is None else maxiter
    ncv, ncv_max = _check_ncv('eigs', ncv, ncv_max, default=10, default_max=1)
    if ncv_max < k + (1 if maxiter == 1 else 2):
        raise YastnError("eigs: ncv_max (by default, equal to ncv) should be larger than k, and than k + 1 with restarts.")
    normv = v0.norm()
    if normv == 0:
        raise YastnError('Initial vector v0 of eigs should be nonzero.')

    backend = v0.config.backend
    tol = max(tol, _lowest_tol(normv, backend))
    space = _KrylovSpace([v0 / normv], False, **kwargs)
    steps, restarts = 0, 0
    while True:
        space.add(f(space.V[-1]))
        steps += 1
        m = space.m
        if m < max(ncv, k) and not space.happy:
            continue
        kk = min(k, m)
        _, _, vr = _ritz(space.matrix(m), which, hermitian, backend_np)
        residuals, converged = _residuals(vr, space.beta.item(), kk, tol * space.scale)
        if m < ncv_max and not converged and not space.happy:
            continue
        # the same with scalars of the backend, which keeps autograd
        T, val, vr = _ritz(backend.square_matrix_from_dict(space.H, m), which, hermitian, backend)
        if converged or space.happy or restarts + 1 >= maxiter:
            break
        V, H = _thick_restart(space.V, T, space.beta, val, vr, k, hermitian, backend, **kwargs)
        space = _KrylovSpace(V, False, H, space.scale, **kwargs)
        restarts += 1

    Y = [_combine(space.V, vr[:, it], **kwargs) for it in range(kk)]
    if not return_info:
        return val[:kk], Y
    info = {'restarts': restarts, 'krylov_steps': steps, 'residuals': residuals, 'converged': converged,
            'ncv': ncv_max if restarts else m, 'tol': tol}
    return val[:kk], Y, info


def _check_maxiter(name, maxiter):
    """ Validate the argument maxiter of Krylov methods. """
    if maxiter is not None and (not isinstance(maxiter, Integral) or maxiter < 1):
        raise YastnError(f"{name}: maxiter should be None or a positive integer.")


def _check_ncv(name, ncv, ncv_max, default, default_max):
    """
    Dimension of the Krylov space from which convergence is tested, and its largest dimension.
    A missing one (None) is given by its default, adjusted to the one that is provided, so that ncv <= ncv_max.
    """
    if any(n is not None and (not isinstance(n, Integral) or n < 1) for n in (ncv, ncv_max)):
        raise YastnError(f"{name}: ncv and ncv_max should be None or positive integers.")
    if ncv is None:
        ncv = default if ncv_max is None else min(default, ncv_max)
    if ncv_max is None:
        ncv_max = max(default_max, ncv)
    if ncv_max < ncv:
        raise YastnError(f"{name}: ncv_max should not be smaller than ncv.")
    return ncv, ncv_max


def _check_tol(name, tol):
    """ Validate the argument tol of Krylov methods. """
    if not tol >= 0:  # also True for nan
        raise YastnError(f"{name}: tol should be a nonnegative number.")


def _check_vector(name, v):
    """ Check that v has all members that Krylov methods need from a vector. """
    if not isinstance(v, KrylovVector):
        raise YastnError(f"{name}: a vector should have all members of yastn.KrylovVector; got {type(v).__name__}.")


def _lowest_tol(norm, backend):
    """ The lowest meaningful relative tolerance, a small multiple of machine precision for the data type of norm. """
    return 20 * float(np.finfo(backend.get_yastn_dtype(norm)).eps)  # numpy scalars do not multiply torch tensors correctly


class _KrylovSpace:
    """
    Krylov space, expanded by one vector at a time. The solver executes f, and decides when to stop.

    ``V`` is the list of orthonormal vectors, ``H`` the projected matrix as a dict of backend scalars,
    and ``m`` the dimension of the space. ``V`` has also the direction of the next residual vector, ``V[m]``, with
    the coupling ``H[(m, m - 1)]``; unless ``happy``, i.e., the space is invariant under f (happy breakdown).
    This is decided only by rounding errors: the norm ``beta`` of the residual vector is not above ``_lowest_tol``
    times ``scale``, the largest norm of f(V[j]) so far, which estimates the norm of f.
    Pass ``scale`` of the previous space in restarts.

    With ``lanczos=True``, Lanczos three-term recurrence is used; otherwise, Arnoldi iterations with two passes
    of Gram-Schmidt orthogonalization against all vectors in ``V``, keeping ``V`` orthonormal to machine precision.
    """

    def __init__(self, V, lanczos, H=None, scale=0., **kwargs):
        self.V, self.H = V, {} if H is None else H
        self.m, self.happy = len(V) - 1, False
        self.beta, self.scale = None, scale
        self.lanczos, self.kwargs = lanczos, kwargs
        self.array, self.stored = np.zeros((0, 0), dtype=np.float32), 0  # NumPy copy of H, see matrix()

    def add(self, w):
        """ Expand the space using w = f(V[-1]). """
        V, H, j = self.V, self.H, self.m
        self.scale = max(self.scale, w.norm().item())
        if self.lanczos:
            H[(j, j)] = V[j].vdot(w)
            if j == 0:
                w = w.add(V[j], amplitudes=[1, -H[(j, j)]], **self.kwargs)
            else:
                H[(j - 1, j)] = H[(j, j - 1)]
                w = w.add(V[j - 1], V[j], amplitudes=[1, -H[(j - 1, j)], -H[(j, j)]], **self.kwargs)
        else:  # Arnoldi; a single Gram-Schmidt pass loses orthogonality for a spectrum of f far from zero
            for npass in range(2):
                amplitudes = [1]
                for i in range(j + 1):
                    hi = V[i].vdot(w)
                    H[(i, j)] = hi if npass == 0 else H[(i, j)] + hi
                    amplitudes.append(-hi)
                w = w.add(*V, amplitudes=amplitudes, **self.kwargs)
        normw = w.norm()
        if not normw < float('inf'):  # also True for nan
            raise YastnError("Krylov space: initial vector v, or the result of f(v), contains nan or inf.")
        self.m += 1
        self.beta = normw
        if normw <= _lowest_tol(normw, V[0].config.backend) * self.scale:
            self.happy = True
        else:
            H[(j + 1, j)] = normw
            V.append(w / normw)

    def matrix(self, n):
        """
        Leading n x n block of the projected matrix as a NumPy array in the memory of CPU, without autograd.
        It is used to test convergence, as operations on single elements are slow for some backends.
        """
        new = [(key, self.V[0].config.backend.to_numpy(x)) for key, x in islice(self.H.items(), self.stored, None)]
        if new:  # elements stored before do not change when the space is expanded
            dtypes = (np.asarray(x).dtype for _, x in new)  # not x itself, as numpy < 2 ignores the precision of scalars
            array = np.zeros((self.m + 1, self.m + 1), dtype=np.result_type(self.array.dtype, *dtypes))
            array[:len(self.array), :len(self.array)] = self.array
            for key, x in new:
                array[key] = x
            self.array, self.stored = array, len(self.H)
        return self.array[:n, :n]


def _combine(V, coeffs, **kwargs):
    """ Linear combination of the first len(coeffs) vectors in V. """
    return V[0].add(*V[1:len(coeffs)], amplitudes=coeffs, **kwargs)


def _growth_rates(T, h, sgn, hermitian):
    r"""
    Estimates of the largest rate of growth in the evolution generated by sgn * f, where T = sgn * H is the projected matrix,
    and h is the coupling to the next Krylov vector; not smaller than zero.
    The first one is the real part of Ritz values. The second one is an upper bound used to estimate errors.
    For a Hermitian f, there is an eigenvalue at a distance from the Ritz value not larger than the norm of its residual, h * s,
    with s the last element of the Ritz vector. It does not have to be the largest eigenvalue, which can be much further
    if a small Krylov space did not resolve the edge of the spectrum. Ritz values are thus increased by h * s ** (1 / 4),
    which is between the residual and its largest value h, and still vanishes for converged Ritz values. The power is empirical:
    for random weakly coupled matrices, errors were underestimated in about 1% of cases with h * s, and below 0.1% here.
    """
    if hermitian:
        val, vr = np.linalg.eigh(T / sgn)
        rates, margins = (sgn * val).real, abs(sgn.real) * h * abs(vr[-1, :]) ** 0.25
    else:
        val, vr = np.linalg.eig(T)
        rates, margins = val.real, h * abs(vr[-1, :]) ** 0.25
    return max(0., rates.max().item()), max(0., (rates + margins).max().item())


def _ritz(T, which, hermitian, backend):
    """ Projected matrix T, symmetrized if hermitian, with its Ritz values and vectors, ordered according to ``which``. """
    if hermitian:
        T = (T + backend.conj(T).T) / 2
    val, vr = backend.eigh(T) if hermitian else backend.eig(T)
    ind = backend.argsort_which(val, which)
    return T, val[ind], vr[:, ind]


def _residuals(vr, beta, kk, target):
    r"""
    Residuals :math:`\|f(y) - \theta y\|` of the first kk Ritz pairs, following from the Krylov decomposition
    with beta the norm of the residual vector of the Krylov space, and whether all of them are not above target.
    """
    m = vr.shape[0]
    residuals = [float(abs(beta * vr[m - 1, it])) for it in range(kk)]
    return residuals, all(r <= target for r in residuals)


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


def lin_solver(f, b, v0=None, ncv=None, tol=1e-13, pinv_tol=1e-13, hermitian=False, maxiter=None, return_info=False,
               stagnation=0., *, ncv_max=None, **kwargs) -> tuple[Vector, Number] | tuple[Vector, Number, dict]:
    r"""
    Search for solution of the linear equation ``f(x) = b``, where ``x`` is estimated vector and ``f(x)`` is matrix-vector operation.

    The residual is minimized in the Krylov space spanned by the residual of the initial guess (GMRES),
    with the projected least-squares problem solved by pseudoinverse [1].
    From dimension ``ncv``, convergence is tested after each new vector: the Krylov space is expanded until the residual
    is below ``tol`` relative to the norm of ``b``, up to dimension ``ncv_max``. If this is not sufficient,
    for ``maxiter`` larger than 1, a new Krylov space is started from the current residual (restarted GMRES).
    The residual is estimated from the projected problem, and then calculated for the solution, which executes ``f`` once.
    If only the estimate is below the target, the same Krylov space is expanded further, as long as it reduces the residual.
    There are at most ``maxiter * (ncv_max + 1)`` executions of ``f``, plus one if ``v0`` is given,
    and plus one each time when the estimate was too low.

    Ref.[1] https://www.math.iit.edu/~fass/577_ch4_app.pdf

    Parameters
    ----------
        f: function
            define an action of a 'square matrix' on a 'vector'.
            ``f(v)`` should preserve the signature of ``v``.

        b: vector
            free term for the linear equation.

        v0: vector | None
            Initial guess. The default is ``None``, i.e., a zero vector, for which ``f`` is not executed.

        ncv: int | None
            Dimension of the Krylov space from which convergence is tested, after each new vector.
            The default is ``None``, i.e., 1.

        tol: float
            Target residual :math:`\|f(x) - b\| \leq tol \|b\|`.
            Values below 20 times the machine precision are replaced by it.
            The default is ``1e-13``.

        pinv_tol: float
            Cutoff for pseudoinverse. Sets lower bound on inverted Schmidt values.
            Values below 20 times the machine precision are replaced by it.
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
            ``residuals`` (list of norms of the residual vector: for the initial guess, and after each Krylov space,
            also if its solution is rejected), ``converged`` (whether the residual is below the target given by ``tol``),
            ``stagnated`` (whether it is not, and the last Krylov space did not reduce it enough, see ``stagnation``),
            ``ncv`` (the largest dimension of the Krylov space), and ``tol`` (the one used).

        stagnation: float
            Restarts stop also if a Krylov space reduces the norm of the residual by no more than this fraction,
            a number in the range [0, 1). For the default ``0.``, they stop if the residual does not decrease.

        ncv_max: int | None
            The largest dimension of the Krylov space. The default is ``None``, i.e., 10, or ``ncv`` if it is larger.

        kwargs: any
            Further parameters that are passed to :meth:`yastn.KrylovVector.add`.

    Returns
    -------
        vf: vector
            Approximation of ``v`` in ``f(v) = b`` problem; ``v0`` itself if its residual is already below the target,
            or if it is not reduced in the Krylov space.

        res: scalar
            Norm of the residual vector ``r = norm(f(vf) - b)``, as a backend scalar (it carries autograd);
            use ``res.item()`` for a Python float.

        info: dict
            Only if ``return_info``, see above.
    """
    _check_vector('lin_solver', b)
    if v0 is not None:
        _check_vector('lin_solver', v0)
    _check_tol('lin_solver', tol)
    _check_maxiter('lin_solver', maxiter)
    ncv, ncv_max = _check_ncv('lin_solver', ncv, ncv_max, default=1, default_max=10)
    if not 0 <= stagnation < 1:
        raise YastnError("lin_solver: stagnation should be in the range [0, 1).")
    backend = b.config.backend
    maxiter = 1 if maxiter is None else maxiter
    normb = b.norm()
    lowest_tol = _lowest_tol(normb, backend)
    tol, pinv_tol = max(tol, lowest_tol), max(pinv_tol, lowest_tol)
    target = tol * normb.item()

    def residual(x):
        """ Residual vector and its norm; x = None is a zero vector. """
        r = b if x is None else b.add(f(x), amplitudes=[1, -1], **kwargs)
        normr = r.norm()
        if not normr < float('inf'):  # also True for nan
            raise YastnError("lin_solver: b, v0, or the result of f contains nan or inf.")
        return r, normr

    x, steps, cycles, stagnated = v0, 0 if v0 is None else 1, 0, False
    r, normr = residual(x)
    residuals = [normr.item()]
    scale, largest = 0., 0  # estimate of the norm of f; the largest dimension of the Krylov space
    while normr > target and cycles < maxiter and not stagnated:
        space = _KrylovSpace([r / normr], False, scale=scale, **kwargs)
        # Estimate of the residual of the projected problem, normr / |u|, where u spans the left null space of
        # (m + 1) x m matrix H. It is updated with each column of H; u is kept normalized.
        u, estimate = [1.], residuals[-1]
        goal, normr_new = target, float('inf')
        while True:
            while space.m < ncv_max and not space.happy and (space.m < ncv or estimate > goal):
                space.add(f(space.V[-1]))
                steps += 1
                m = space.m
                column = [space.H[(i, m - 1)].item() for i in range(m)]
                if not space.happy:
                    last = -sum(ui * hi for ui, hi in zip(u, column)) / space.beta.item()
                    normu = (1 + abs(last) ** 2) ** 0.5
                    u = [ui / normu for ui in u] + [last / normu]
                    estimate = estimate / normu
            # projected problem: (m + 1) x m least squares, or m x m for an invariant Krylov space
            rows = m if space.happy else m + 1
            T = backend.square_matrix_from_dict(space.H, rows)[:rows, :m]
            y = backend.pinv(T, rcond=pinv_tol)[:, 0] * normr  # normr keeps the dependence on b for autograd
            x_try = _combine(space.V, y, **kwargs) if x is None else _combine([x, *space.V], [1, *y], **kwargs)
            r_try, normr_try = residual(x_try)
            steps += 1
            improved = normr_try < normr_new
            if improved:
                x_new, r_new, normr_new = x_try, r_try, normr_try
            if normr_new <= target or space.happy or m >= ncv_max or not improved:
                break
            # the estimate is too low due to rounding errors; expand the same space until it is lower
            goal = estimate * min(target / normr_new.item(), 0.1)
        scale, largest = space.scale, max(largest, m)
        cycles += 1
        residuals.append(normr_new.item())
        stagnated = residuals[-1] > target and residuals[-1] >= (1 - stagnation) * normr.item()
        if normr_new < normr:
            x, r, normr = x_new, r_new, normr_new
    if x is None:
        x = b * 0
    if not return_info:
        return x, normr
    info = {'restarts': max(cycles - 1, 0), 'krylov_steps': steps, 'residuals': residuals,
            'converged': normr.item() <= target, 'stagnated': stagnated, 'ncv': largest, 'tol': tol}
    return x, normr, info
