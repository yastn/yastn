# Copyright 2026 The YASTN Authors. All Rights Reserved.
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
"""
Partial singular value decomposition of a yastn.Tensor: Golub-Kahan-Lanczos bidiagonalization
with thick restarts, done separately in each charge sector, with all operations on the backend.
"""
from __future__ import annotations
from math import ceil
from numbers import Integral
import warnings

import numpy as np

from ..tensor import YastnError, Tensor, truncation_mask
from ..tensor._auxiliary import _clear_axes, _unpack_axes, get_blocks
from ..tensor._merging import _Fusion, _fuse_blocks, _unfuse_blocks
from ..tensor._tests import _test_axes_all
from ..tensor.linalg import _charges_as_tuples, _meta_svd
from ._krylov import _check_maxiter, _check_ncv, _check_tol, _lowest_tol

__all__ = ['svds']

SVDS_KWARGS = {'sU', 'nU', 'Uaxis', 'Vaxis', 'compute_uv', 'fix_signs', 'adaptive', 'k_block', 'D_total', 'D_block',
               'reltol', 'reltol_block', 'largest_gap', 'eps_multiplet', 'hermitian', 'mask_f'}


def svds(A: Tensor, axes=(0, 1), k=1, ncv=None, tol=1e-12, which='LM', v0=None, maxiter=100,
         return_singular_vectors=True, return_info=False, *, ncv_max=None, **kwargs) -> tuple[Tensor, Tensor, Tensor]:
    r"""
    Leading singular triples of tensor ``A``, viewed as a matrix between two groups of legs.

    As ``A`` is block-diagonal in charge sectors, the singular triples are computed separately in each sector,
    so that their charges are exact, and singular values degenerate between sectors are all found.
    In a sector, Golub-Kahan-Lanczos bidiagonalization with full reorthogonalization is used,
    with thick restarts (J. Baglama and L. Reichel, SIAM J. Sci. Comput. 27, 19 (2005)).
    It works with ``A`` and its conjugate transpose directly, not with :math:`A^\dagger A`,
    so that singular values are accurate to about machine precision times the largest one, as for a dense SVD.
    Small sectors, or sectors where many singular triples are requested, are decomposed with a dense SVD.
    All operations are done by the backend.

    The number of singular triples computed in each sector is adapted, so that at least the ``max(k, D_total)``
    largest ones overall are found, without computing that many in every sector. Starting from the share of the norm
    of each sector, a sector gets more triples (twice as many) as long as its smallest computed singular value is not
    below the ``max(k, D_total)``-th largest computed one overall (or ``reltol`` times the largest, if larger);
    the Krylov run of the sector is continued, not started over. The computed triples are then truncated globally
    as in :meth:`yastn.linalg.svd_with_truncation`, so that the result has the same structure.

    .. note::
        If a singular value is degenerate within a single sector, some of its copies can be missed, and smaller singular
        values are returned in their place, or fewer than requested, also with ``converged`` equal to ``True``.
        It is a limitation of Krylov methods with a single starting vector. The sectors decomposed with a dense SVD
        are not affected. Use :meth:`yastn.linalg.svd_with_truncation` with ``policy='fullrank'`` if all copies are needed.

    With *PyTorch* backends, the decomposition supports ``torch.autograd``, but not ``torch.func`` transforms.
    If gradients are required, sectors of a low rank, for which the Krylov space becomes invariant, are decomposed with a dense SVD.

    Parameters
    ----------
        A: yastn.Tensor
            Tensor to decompose.

        axes: tuple[int, int] | tuple[Sequence[int], Sequence[int]]
            Specify two groups of legs between which to perform SVD, as well as
            their final order.

        k: int
            Number of singular triples to compute; the default is 1. ``D_total``, if given and larger, takes precedence.

        ncv: int | None
            Dimension of the Krylov space in a sector from which convergence is tested, after each new vector.
            For dimensions of 20 or more, it is tested only after each expansion by a tenth,
            as the cost of a test grows fast with the dimension.
            The default is ``None``, i.e., ``k_t`` for ``k_t`` triples requested in that sector;
            a smaller value is replaced by it.

        tol: float
            Convergence criterion: the residual :math:`\|A^\dagger u - \sigma v\|` of each computed triple
            is at most ``tol`` times the largest singular value in its sector.
            Values below 20 times the machine precision are replaced by it.
            The default is ``1e-12``.

        which: str
            Only ``'LM'`` (largest singular values) is supported.

        v0: None
            Initial guess is not supported; should be ``None``.

        maxiter: int | None
            Maximal number of Krylov spaces built in a sector, i.e., of restarts plus one, counted over all
            continuations of the run of the sector. The default is 100; ``None`` has the same meaning.

        return_singular_vectors: bool
            If ``False``, return only the singular values `S`. The default is ``True``.

        return_info: bool
            If ``True``, return also a dict with fields ``restarts`` (summed over sectors),
            ``krylov_steps`` (number of products with the blocks of ``A`` and their conjugate transposes),
            ``k_per_sector`` (number of computed triples per sector, before the global truncation),
            ``converged`` (whether all sectors converged), ``ncv`` (the largest dimension of the Krylov space in all sectors;
            0 if only dense SVD was used), and ``tol`` (the one used).

        ncv_max: int | None
            The largest dimension of the Krylov space in a sector, for which the space is restarted.
            The default is ``None``, i.e., ``max(2 * k_t + 1, 20)``, or ``ncv`` if it is larger.
            It is not smaller than ``k_t + 2``, and is limited by the dimensions of the sector.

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

            compute_uv: bool
                Alias for ``return_singular_vectors``; when provided, it takes precedence.

            fix_signs: bool = True
                Whether or not to fix phases in `U` and `V`,
                so that the largest element in each column of `U` is positive.

            adaptive: bool = True
                Whether to adapt the number of triples computed in each sector. If ``False``,
                ``max(k, D_total)`` triples (limited by ``k_block`` and an int ``D_block``) are computed in every sector.
                Adaptation is not used with ``largest_gap``, ``eps_multiplet``, or ``mask_f``, as these truncations depend
                on all computed singular values.

            k_block: int | dict
                Largest number of singular triples to compute in a sector; a dict is indexed by charges
                of ``S``, as in :meth:`yastn.linalg.svd`; for missing charges, the smallest of its values is used.
                For symmetries with a single charge, it can be given as an integer instead of a tuple.

            The following parameters govern the truncation of the computed singular triples,
            see :meth:`yastn.linalg.truncation_mask`.

            reltol, reltol_block: float
                Relative tolerance of singular values below which to truncate, across all blocks or within a block.

            D_total: int
                Largest total number of singular triples to keep; the default is ``k``.

            D_block: int | dict
                Largest number of singular triples to keep in a single block; an int also limits the number computed.
                A dict is indexed by charges of ``S``; blocks with missing charges are removed.

            largest_gap, eps_multiplet, hermitian, mask_f:
                Passed to :meth:`yastn.linalg.truncation_mask`.

    Returns
    -------
        `U`, `S`, `V` (or `S` only), and ``info`` if ``return_info``.
    """
    if which != 'LM':
        raise YastnError("svds: only which='LM' is supported.")
    if v0 is not None:
        raise YastnError("svds: initial guess v0 is not supported.")
    if not isinstance(k, Integral) or k < 1:
        raise YastnError("svds: k should be a positive integer.")
    _check_tol('svds', tol)
    _check_maxiter('svds', maxiter)
    _check_ncv('svds', ncv, ncv_max, default=1, default_max=1)  # resolved in each sector
    for name in ('solver', 'options', 'rng'):
        if name in kwargs:
            warnings.warn(f"svds: argument {name} is no longer used.", DeprecationWarning, stacklevel=2)
            kwargs.pop(name)
    unknown = set(kwargs) - SVDS_KWARGS
    if unknown:
        raise YastnError(f"svds: unknown arguments: {', '.join(sorted(unknown))}.")
    compute_uv = kwargs.get('compute_uv', return_singular_vectors)
    sU, nU = kwargs.get('sU', 1), kwargs.get('nU', True)
    Uaxis, Vaxis = kwargs.get('Uaxis', -1), kwargs.get('Vaxis', 0)
    fix_signs = kwargs.get('fix_signs', True)
    D_total = kwargs.get('D_total', k)
    k_compute = max(D_total, k)
    D_block = _charges_as_tuples(A.config.sym, kwargs.get('D_block', float('inf')))
    k_block = _charges_as_tuples(A.config.sym, kwargs.get('k_block', None))

    _test_axes_all(A, axes)
    if A.isdiag:
        raise YastnError('svds does not support diagonal tensors. Use .diag() first.')
    config, backend, sym = A.config, A.config.backend, A.config.sym
    out_ml, out_mr = _clear_axes(*axes)
    out_hl, out_hr = _unpack_axes(A.mfs, out_ml, out_mr)
    out_hl = tuple(A.trans[ax] for ax in out_hl)
    out_hr = tuple(A.trans[ax] for ax in out_hr)
    data, struct_am, hfsm = _fuse_blocks(config, A._data, A.struct, (out_hl, out_hr))

    # a block is identified by its charge in S, which is conjugated to the charge on leg ax0 of the matrix if sU != ss
    ax0 = 1 if nU else 0
    ss = struct_am.legs[1].s if nU else -struct_am.legs[0].s
    to_key = tuple if sU == ss else sym.conj_charge
    inf = float('inf')
    D_block_max = inf if isinstance(D_block, dict) else D_block  # a dict of D_block is indexed by charges of S
    bl = get_blocks(sym, struct_am)
    k_block_missing = min(k_block.values(), default=inf) if isinstance(k_block, dict) else None  # as in _meta_svd
    sectors, kmax, key_of_block = {}, {}, {}
    for t, D, slc in zip(bl.t.tolist(), bl.D.tolist(), bl.slc.tolist()):
        key = to_key(t[ax0])
        key_of_block[slc[0]] = key
        k_block_t = inf if k_block is None else (k_block.get(key, k_block_missing) if isinstance(k_block, dict) else k_block)
        kmax_t = min(k_compute, min(D), D_block_max, k_block_t)
        if kmax_t >= 1:
            sectors[key] = _SectorSVD(data[slice(*slc)].reshape(tuple(D)), ncv, ncv_max, tol, maxiter, backend, A.yastn_dtype)
            kmax[key] = int(kmax_t)

    # number of triples to compute in each sector; truncations depending on the whole computed spectrum
    # (largest_gap, eps_multiplet, mask_f) need max(k, D_total) triples in every sector, as without adaptation
    spectrum_dependent = kwargs.get('largest_gap', False) or kwargs.get('eps_multiplet', None) is not None \
        or kwargs.get('mask_f', None) is not None
    adaptive = kwargs.get('adaptive', True) and not spectrum_dependent and k_compute < inf and len(sectors) > 1
    if adaptive:  # initial guess from the share of the norm, refined below
        total = sum(sec.nM ** 2 for sec in sectors.values())
        kt = {key: kmax[key] if kmax[key] <= 4 or total == 0 else
              min(kmax[key], max(1, ceil(k_compute * sectors[key].nM ** 2 / total)) + 2) for key in sectors}
    else:
        kt = dict(kmax)
    reltol = kwargs.get('reltol', -inf)
    results, todo = {}, set(sectors)
    while todo:
        for key in todo:
            results[key] = sectors[key].solve(kt[key])
        if not adaptive:
            break
        # threshold: the k_compute-th largest computed singular value, or reltol times the largest one if larger;
        # a sector may hide more values above it if its smallest computed one is not below it
        vals = sorted((x for res in results.values() if res is not None for x in res[1].tolist()), reverse=True)
        theta = vals[k_compute - 1] if len(vals) >= k_compute else 0.
        if vals:
            theta = max(theta, reltol * vals[0])
        todo = set()
        for key, res in results.items():
            if res is not None and kt[key] < kmax[key] and res[1].shape[0] == kt[key] and float(res[1][-1]) >= theta:
                kt[key] = min(kmax[key], 2 * kt[key])
                todo.add(key)
    results = {key: res for key, res in results.items() if res is not None}
    info = {'restarts': sum(sec.restarts for sec in sectors.values()),
            'krylov_steps': sum(sec.steps for sec in sectors.values()),
            'k_per_sector': {key: res[1].shape[0] for key, res in results.items()},
            'converged': all(sec.converged for sec in sectors.values()),
            'ncv': max((sec.largest for sec in sectors.values()), default=0),
            'tol': max(tol, _lowest_tol(data, backend))}

    k_found = {key: results[key][1].shape[0] if key in results else 0 for key in key_of_block.values()}
    meta, sizes, struct_Um, struct_S, struct_Vm = _meta_svd(sym, struct_am, sU, nU, k_found if k_found else 0)

    dtype, device = A.yastn_dtype, A.device
    sdtype = 'float32' if dtype in ('float32', 'complex64') else 'float64'
    Udata = backend.zeros((sizes[0],), dtype=dtype, device=device)
    Sdata = backend.zeros((sizes[1],), dtype=sdtype, device=device)
    Vdata = backend.zeros((sizes[2],), dtype=dtype, device=device)
    for slo, _, slU, _, slS, slV, _ in meta:  # slices into the data of a, U, S, V
        U, S, Vh = results[key_of_block[slo.start]]
        Udata[slU] = U.reshape(-1)
        Sdata[slS] = S
        Vdata[slV] = Vh.reshape(-1)
    if compute_uv and fix_signs:
        Udata, Vdata = backend.fix_svd_signs(Udata, Vdata, meta)

    S = A._replace(struct=struct_S, data=Sdata, mfs=((1,), (1,)), hfs=(_Fusion(), _Fusion()), trans=None)
    if compute_uv:
        Udata, struct_U = _unfuse_blocks(config, Udata, struct_Um, (0,), (hfsm[0], _Fusion()))
        Umfs = tuple(A.mfs[ii] for ii in out_ml) + ((1,),)
        Uhfs = tuple(A.hfs[ii] for ii in out_hl) + (_Fusion(),)
        U = A._replace(struct=struct_U, data=Udata, mfs=Umfs, hfs=Uhfs, trans=None)
        Vdata, struct_V = _unfuse_blocks(config, Vdata, struct_Vm, (1,), (_Fusion(), hfsm[1]))
        Vmfs = ((1,),) + tuple(A.mfs[ii] for ii in out_mr)
        Vhfs = (_Fusion(),) + tuple(A.hfs[ii] for ii in out_hr)
        V = A._replace(struct=struct_V, data=Vdata, mfs=Vmfs, hfs=Vhfs, trans=None)

    if S.size > 0:
        mask = truncation_mask(S, tol=kwargs.get('reltol', float('-inf')), tol_block=kwargs.get('reltol_block', float('-inf')),
                               D_total=D_total, D_block=D_block,
                               largest_gap=kwargs.get('largest_gap', False), eps_multiplet=kwargs.get('eps_multiplet', None),
                               hermitian=kwargs.get('hermitian', False), mask_f=kwargs.get('mask_f', None))
        if compute_uv:
            U, S, V = mask.apply_mask(U, S, V, axes=(-1, 0, 0))
        else:
            S = mask.apply_mask(S, axes=0)

    if not compute_uv:
        return (S, info) if return_info else S
    U = U.moveaxis(source=-1, destination=Uaxis)
    V = V.moveaxis(source=0, destination=Vaxis)
    return (U, S, V, info) if return_info else (U, S, V)


def _orthogonalize(w, X, backend):
    """ Classical Gram-Schmidt of vector w against the orthonormal columns of X, with a second pass. """
    XH = backend.conj(X).T
    h = XH @ w
    w = w - X @ h
    h2 = XH @ w
    return w - X @ h2, h + h2


class _SectorSVD:
    r"""
    Leading singular triples of the dense backend matrix M of one sector.
    Golub-Kahan-Lanczos bidiagonalization with full reorthogonalization builds orthonormal bases U and V with
    :math:`M V = U B` and :math:`M^\dagger U = V B^\dagger + \beta v e^T`. Without restarts, B is upper bidiagonal;
    after a thick restart, it is the diagonal of kept singular values with a full column coupling them to the next vector.
    Convergence is tested using a copy of B on CPU; the final B has scalars of the backend, which keeps autograd.
    The decomposition is kept between calls of :meth:`solve`, so that a run can be continued to more triples.
    Small blocks, or blocks where many triples are requested, use a dense SVD. It is used also if the Krylov space becomes
    invariant, e.g., for a low-rank M, and M requires grad.
    """

    def __init__(self, M, ncv, ncv_max, tol, maxiter, backend, dtype):
        self.M, self.ncv, self.ncv_max, self.backend, self.dtype = M, ncv, ncv_max, backend, dtype
        lowest_tol = _lowest_tol(M, backend)
        self.tol = max(tol, lowest_tol)
        self.maxit = 100 if maxiter is None else maxiter
        self.r, self.c = M.shape
        self.mn = min(self.r, self.c)
        self.nM = float(backend.norm_matrix(M))
        if not self.nM < float('inf'):  # also True for nan
            raise YastnError("svds: tensor contains nan or inf.")
        self.tiny = lowest_tol * self.nM  # vectors not above that after orthogonalization: the Krylov space is invariant
        self.dense, self.MH, self.Ub, self.Vb, self.B = None, None, None, None, {}
        self.array = np.zeros((0, 0), dtype=dtype)  # NumPy copy of B in the memory of CPU, to test convergence
        self.nu, self.happy, self.beta = 0, None, None
        self.restarts, self.steps, self.largest, self.converged = 0, 0, 0, True

    def solve(self, kt):
        """ Up to kt leading singular triples as (U, S, Vh); None if M has no nonzero singular values. """
        if self.nM == 0:
            return None
        backend = self.backend
        ncv, m = _check_ncv('svds', self.ncv, self.ncv_max, default=kt, default_max=max(2 * kt + 1, 20))
        ncv, m = max(ncv, kt), min(self.mn, max(m, kt + 2))
        target = ncv  # dimension of the next test of convergence
        if self.dense is not None or 2 * kt >= self.mn or 2 * m >= self.mn:
            return self._solve_dense(kt)
        if self.Vb is None:
            self.MH = backend.conj(self.M).T
            v = backend.rand(self.c, dtype=self.dtype, distribution=(-1, 1), device=backend.get_device(self.M))
            self.Vb = (v / backend.norm_matrix(v)).reshape((self.c, 1))
        if m > len(self.array):
            pad = m - len(self.array)
            self.array = np.pad(self.array, ((0, pad), (0, pad)))
        while True:
            while not self.happy and self.nu < target:
                self._add()
            nu = self.nu
            if nu == 0:
                return None
            nv = nu + 1 if self.happy == 'left' else nu
            P, sig, _ = np.linalg.svd(self.array[:nu, :nv])
            n = min(kt, nu)
            thr = self.tol * max(float(sig[0]), self.tiny)
            converged = bool(self.happy) or all(abs(self.beta * P[nu - 1, :n]) <= thr)
            if not converged and nu < m:
                target = min(m, nu + max(1, nu // 10))  # an interval, as the cost of a test is cubic in nu
                continue
            # the same with scalars of the backend, which keeps autograd
            Bm = backend.square_matrix_from_dict(self.B, nv, device=backend.get_device(self.M))[:nu, :nv]
            P, sig, Qh = backend.svd(Bm)
            if converged or self.restarts + 1 >= self.maxit:
                break
            # thick restart: keep p leading Ritz triples and the next vector of V
            p = min(kt + (nu - kt) // 2, nu - 1)
            self.Vb = backend.concatenate([self.Vb[:, :nu] @ backend.conj(Qh[:p, :]).T, self.Vb[:, nu:nu + 1]], axis=1)
            self.Ub = self.Ub @ P[:, :p]
            self.B = {(i, i): sig[i] for i in range(p)}
            self.array[:] = 0
            self.array[range(p), range(p)] = backend.to_numpy(sig[:p])
            self.nu, target = p, max(ncv, p + 1)
            self.restarts += 1
        self.converged = converged
        if self.happy and backend.requires_grad(self.M):
            # The residual vector neglected here is zero, but its derivative is not, which would give a wrong gradient.
            return self._solve_dense(kt)
        return self.Ub @ P[:, :n], sig[:n], Qh[:n, :] @ backend.conj(self.Vb[:, :nv]).T

    def _solve_dense(self, kt):
        """ Dense SVD as in yastn.linalg.svd, with gradients regularized for a degenerate or low-rank M. """
        if self.dense is None:
            DU, DV = (self.r, self.mn), (self.mn, self.c)
            sizes = (self.r * self.mn, self.mn, self.mn * self.c)
            meta = ((slice(0, self.r * self.c), (self.r, self.c), slice(0, sizes[0]), DU, slice(0, sizes[1]), slice(0, sizes[2]), DV),)
            U, S, Vh = self.backend.svd(self.M.reshape(-1), meta, sizes)
            self.dense = U.reshape(DU), S, Vh.reshape(DV)
        U, S, Vh = self.dense
        return U[:, :kt], S[:kt], Vh[:kt, :]

    def _add(self):
        """ Expand the bases by one vector each, unless the Krylov space is invariant. """
        backend, j = self.backend, self.nu
        w = self.M @ self.Vb[:, j]
        self.steps += 1
        if self.Ub is not None:
            w, h = _orthogonalize(w, self.Ub, backend)
            for i in range(j):
                self.B[(i, j)] = h[i]
            self.array[:j, j] = backend.to_numpy(h)
        alpha = backend.norm_matrix(w)
        if float(alpha) <= self.tiny:
            self.happy = 'left'  # M v_j lies in span(U): exact decomposition with an extra column of B
            return
        self.B[(j, j)] = alpha
        self.array[j, j] = float(alpha)
        u = (w / alpha).reshape((self.r, 1))
        self.Ub = u if self.Ub is None else backend.concatenate([self.Ub, u], axis=1)
        self.nu = j + 1
        self.largest = max(self.largest, self.nu)
        z, _ = _orthogonalize(self.MH @ u[:, 0], self.Vb, backend)
        self.steps += 1
        beta = backend.norm_matrix(z)
        self.beta = float(beta)
        if self.beta <= self.tiny:
            self.happy = 'right'  # M^dag u_j lies in span(V): exact decomposition
            return
        self.Vb = backend.concatenate([self.Vb, (z / beta).reshape((self.c, 1))], axis=1)
