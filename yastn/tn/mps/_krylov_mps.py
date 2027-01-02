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
Global Krylov time step for MPS: the state is evolved in the span of a few MPS Krylov vectors,
with all overlaps and matrix elements computed explicitly (no orthogonality assumed).

The small Gram and H matrices in the Krylov space are built and solved with NumPy/SciPy on the CPU,
outside of the backend. The overlaps are moved there as Python numbers, so the 'krylov' method is not differentiable
with the torch backend.
"""
from __future__ import annotations
import numpy as np
import scipy.linalg

from ._compression import compression_, zipper
from ._measure import measure_overlap, measure_mpo
from ._mps_obc import add
from ...tensor import YastnError

KRYLOV_DEFAULTS = {'ncv_max': 8, 'krylov_tol': None, 'thresh_G': 1e-12, 'opts_svd_k': None,
                   'max_sweeps_k': 2, 'hermitian': None, 'max_halvings': 4}


def _parse_opts_krylov(opts_krylov, opts_svd, opts_expmv=None):
    """ Fill defaults of opts_krylov and validate the keys. """
    opts = dict(KRYLOV_DEFAULTS)
    if opts_krylov is not None:
        unknown = set(opts_krylov) - set(KRYLOV_DEFAULTS)
        if unknown:
            raise YastnError(f"TDVP: unknown keys in opts_krylov: {sorted(unknown)}.")
        opts.update(opts_krylov)
    if opts['hermitian'] is None:  # the same as in the other methods, where it is passed to yastn.expmv
        opts['hermitian'] = False if opts_expmv is None else opts_expmv.get('hermitian', False)
    if opts['opts_svd_k'] is None:
        opts['opts_svd_k'] = opts_svd
    if opts['krylov_tol'] is None:
        opts['krylov_tol'] = default_krylov_tol(opts_svd, opts['opts_svd_k'])
    if opts['ncv_max'] < 2:
        raise YastnError("TDVP: opts_krylov['ncv_max'] should be at least 2.")
    return opts


TOL_KRYLOV_FACTOR = 0.1
TOL_KRYLOV_MIN = 1e-10
HALVING_GAIN = 0.25  # halve the substep only if the error estimate decreases at least by this factor


def default_krylov_tol(opts_svd, opts_svd_k):
    r"""
    Default target error of a Krylov step: ``TOL_KRYLOV_FACTOR`` times the largest truncation tolerance ``tol``
    in ``opts_svd`` and ``opts_svd_k``, but not below ``TOL_KRYLOV_MIN``; ``TOL_KRYLOV_MIN`` if neither gives ``tol``.

    The truncation of the evolved state makes an error of the order of ``tol`` in each step,
    so a smaller Krylov error does not improve the result.
    The compression of the Krylov vectors with ``tol`` also limits the resolution of the Krylov error estimate:
    it stops decreasing with more vectors at roughly :math:`10^{-3}` to :math:`10^{-1}` times ``tol``,
    and a target below that cannot be reached, leading to ``ncv_max`` vectors and splitting the step into substeps.
    """
    tols = [opts['tol'] for opts in (opts_svd, opts_svd_k) if opts is not None and opts.get('tol') is not None]
    return max(TOL_KRYLOV_FACTOR * max(tols), TOL_KRYLOV_MIN) if tols else TOL_KRYLOV_MIN


def _krylov_step_(psi, H, ds, u, opts_krylov, opts_svd, normalize=True, info=None):
    r"""
    Advance ``psi`` in place by :math:`e^{-u\, ds\, H}`, using a global Krylov space of MPS, see :meth:`yastn.tn.mps.tdvp_`.

    ``H`` is an MPO or a list of MPOs. ``opts_krylov`` should be already parsed by :func:`_parse_opts_krylov`.
    The time step is split into substeps only if the Krylov error estimate does not converge within ``ncv_max`` vectors.
    Then, the substep is halved until the estimate, re-evaluated with the same Krylov vectors, is below ``krylov_tol``;
    the resulting substep is used for the rest of the step, and halved further if needed,
    but never below ``ds / 2 ** max_halvings``, so that a step has at most ``2 ** max_halvings`` substeps.
    Halving stops if it does not reduce the estimate at least by ``HALVING_GAIN`` = 1/4,
    i.e., if the error accumulated over the step would not decrease by half.
    This happens when the estimate saturates at the resolution limited by truncation of the Krylov vectors,
    e.g., with ``D_total`` in ``opts_svd_k``; further substeps would only add truncations of the state.
    If ``info`` is a dict, it is updated with the details of the step.
    Returns ``None``, i.e., no environment to be reused by the next step.
    """
    Hs = list(H) if isinstance(H, (list, tuple)) else [H]
    rec = {'ncv': [], 'err': [], 'ds': [], 'discarded_k': [], 'discarded': [], 'G_offdiag': [], 'E': None, 'variance': None}

    remaining, dsub = ds, ds
    ds_min = ds / 2 ** opts_krylov['max_halvings']  # the substep is at least ds / 2 ** max_halvings
    while remaining > 1e-12 * ds:
        dsub = min(dsub, remaining)  # after a reduction, the substep is kept for the rest of the step
        v0 = psi.shallow_copy()
        v0.canonize_(to='first', normalize=False)
        nrm, v0.factor = v0.factor, 1
        vs, G, Hm, disc_k, w0, exact = _krylov_basis(v0, Hs, dsub, u, opts_krylov)
        if rec['E'] is None:
            rec['E'], rec['variance'] = float(Hm[0, 0].real), w0 ** 2

        m = len(vs)
        a, err = _krylov_coefficients(G, Hm, dsub, u, opts_krylov['thresh_G'])
        if exact:  # Krylov space is invariant under H
            err = 0.
        elif err >= opts_krylov['krylov_tol'] and m == opts_krylov['ncv_max']:
            while dsub > ds_min * (1 + 1e-12):  # the vectors do not depend on dsub
                a_half, err_half = _krylov_coefficients(G, Hm, dsub / 2, u, opts_krylov['thresh_G'])
                if err_half > HALVING_GAIN * err:
                    # the error accumulated over the step, err * ds / dsub, would not decrease by half:
                    # the estimate saturated, e.g., at the resolution set by truncation of the Krylov vectors
                    break
                dsub, a, err = dsub / 2, a_half, err_half
                if err < opts_krylov['krylov_tol']:
                    break

        phi = add(*vs, amplitudes=[nrm * x for x in _to_scalars(a)])
        phi.canonize_(to='last', normalize=False)
        disc = phi.truncate_(to='first', opts_svd=opts_svd, normalize=False)
        psi.A, psi.pC = phi.A, None
        psi.factor = 1 if normalize else phi.factor

        remaining = remaining - dsub
        rec['ncv'].append(m)
        rec['err'].append(err)
        rec['ds'].append(dsub)
        rec['discarded_k'].append(disc_k)
        rec['discarded'].append(disc)
        rec['G_offdiag'].append(float(np.max(np.abs(G - np.eye(m)))))

    rec['substeps'] = len(rec['ds'])
    if info is not None:
        info.update(rec)


def _krylov_basis(v0, Hs, ds, u, opts):
    """
    Build Krylov vectors starting from normalized v0, until the error estimate for the time step ds converges or ncv_max is
    reached.
    Returns vectors, Gram matrix G, matrix Hm of H, discarded weights of vector compressions, the norm of (H - E) v0,
    and whether an invariant subspace was found.
    """
    ncv_max, hermitian = opts['ncv_max'], opts['hermitian']
    opts_svd_k = opts['opts_svd_k']
    vs = [v0]
    G = np.zeros((ncv_max, ncv_max), dtype=np.complex128)
    Hm = np.zeros((ncv_max, ncv_max), dtype=np.complex128)
    G[0, 0] = complex(measure_overlap(v0, v0))
    Hm[0, 0] = complex(measure_mpo(v0, Hs, v0))
    if hermitian:
        Hm[0, 0] = Hm[0, 0].real
    disc_k, w0, exact = [], 0., False
    for k in range(ncv_max - 1):
        if k > 0:
            _, err = _krylov_coefficients(G[:k + 1, :k + 1], Hm[:k + 1, :k + 1], ds, u, opts['thresh_G'])
            if err < opts['krylov_tol']:
                break
        # target w = H v_k - sum_j Hm_jk v_j, over j = k, k - 1 (hermitian) or all j <= k.
        # The recurrence assumes orthonormal vectors (G = I), which compression breaks; the Galerkin solve in
        # _expm_coefficients uses the explicit G and Hm, which corrects for it. Coefficients G_js^{-1} Hm[js, k]
        # (orthogonal to v_j for j in js) were tested and gave no gain in accuracy.
        js = range(max(k - 1, 0), k + 1) if hermitian else range(k + 1)
        target = [[Hs, vs[k]]] + [[vs[j] * _to_scalar(-Hm[j, k])] for j in js]
        guess = add(*[zipper(h, vs[k], opts_svd=opts_svd_k) for h in Hs])
        if len(Hs) > 1:
            guess.canonize_(to='last').truncate_(to='first', opts_svd=opts_svd_k)
        out = compression_(guess, target, method='2site', max_sweeps=opts['max_sweeps_k'], opts_svd=opts_svd_k)
        if k == 0:
            w0 = abs(out.overlap)
        disc_k.append(out.max_discarded_weight)
        if abs(out.overlap) < 1e-13 * max(1., abs(Hm[k, k])):  # w = 0, the space is invariant under H
            exact = True
            break
        vn = guess
        vs.append(vn)
        n = k + 1
        for j in range(n + 1):
            G[j, n] = complex(measure_overlap(vs[j], vn))
            G[n, j] = np.conj(G[j, n])
            Hm[j, n] = complex(measure_mpo(vs[j], Hs, vn))
            Hm[n, j] = np.conj(Hm[j, n]) if hermitian else complex(measure_mpo(vn, Hs, vs[j]))
        if hermitian:
            G[n, n], Hm[n, n] = G[n, n].real, Hm[n, n].real
    m = len(vs)
    return vs, G[:m, :m], Hm[:m, :m], disc_k, w0, exact


def _expm_coefficients(G, Hm, ds, u, thresh_G):
    r"""
    Galerkin solution :math:`a = S e^{-u\, ds\, S^\dagger H S} S^\dagger G e_0`,
    with :math:`S = Q L^{-1/2}` from :math:`G = Q L Q^\dagger`.
    """
    if np.all(G.imag == 0) and np.all(Hm.imag == 0) and np.isreal(u):
        G, Hm, u = G.real, Hm.real, float(np.real(u))
    L, Q = np.linalg.eigh(G)
    keep = L > thresh_G * max(L)
    S = Q[:, keep] / np.sqrt(L[keep])
    T = S.conj().T @ Hm @ S
    return S @ (scipy.linalg.expm(-u * ds * T) @ (S.conj().T @ G[:, 0]))


def _krylov_coefficients(G, Hm, ds, u, thresh_G):
    r"""
    Coefficients :math:`a^{(m)}` of the evolved state in the basis of m Krylov vectors, and the error estimate
    :math:`\delta_m^2 / \delta_{m-1}`, where :math:`\delta_k = \|a^{(k)} - a^{(k-1)}\|_G`
    is the change of the solution after adding the k-th vector (with :math:`a^{(0)} = 0`).
    :math:`\delta_m` itself is close to the error of :math:`a^{(m-1)}`;
    the estimate assumes that the error decreases geometrically with m.
    """
    m = G.shape[0]
    a = [_expm_coefficients(G[:k, :k], Hm[:k, :k], ds, u, thresh_G) for k in range(max(m - 2, 1), m + 1)]
    if m == 1:
        return a[-1], np.inf
    if m == 2:
        a = [np.zeros(0)] + a

    def dist(x, y):  # G-norm of x - y, with y padded by zeros
        d = x.copy()
        d[:len(y)] -= y
        k = len(x)
        return float(np.sqrt(max(np.real(d.conj() @ G[:k, :k] @ d), 0.)))

    d_m, d_m1 = dist(a[2], a[1]), dist(a[1], a[0])
    err = d_m ** 2 / d_m1 if d_m1 > 0 else d_m
    return a[2], err


def _to_scalar(x):
    """ Python scalar, real if the imaginary part is zero, so that real MPS stay real. """
    x = complex(x)
    return x.real if x.imag == 0 else x


def _to_scalars(a):
    return [_to_scalar(x) for x in a]
