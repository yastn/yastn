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
Shared utilities for MPS tests: model builders, dense references, and dense tangent-space projectors.
"""
import numpy as np
import scipy.linalg
import yastn
import yastn.tn.mps as mps


# ---------------------------------------------------------------------------
# model builders, returning (I, Hterms, H_mpo)
# ---------------------------------------------------------------------------

def _heisenberg_terms(ops, couplings):
    """ Hterms of sum_{(i, j), J} J S_i.S_j for couplings given as {(i, j): J}. """
    terms = []
    for (i, j), J in couplings.items():
        terms.append(mps.Hterm(J / 2, [i, j], [ops.sp(), ops.sm()]))
        terms.append(mps.Hterm(J / 2, [i, j], [ops.sm(), ops.sp()]))
        terms.append(mps.Hterm(J, [i, j], [ops.sz(), ops.sz()]))
    return terms


def _build(ops, N, terms):
    I = mps.product_mpo(ops.I(), N)  # noqa: E741
    return I, terms, mps.generate_mpo(I, terms)


def heisenberg_nn(ops, N, J=1.0):
    """ Nearest-neighbour Heisenberg chain with open boundary conditions. """
    couplings = {(i, i + 1): J for i in range(N - 1)}
    return _build(ops, N, _heisenberg_terms(ops, couplings))


def heisenberg_ring(ops, N, J=1.0):
    """ Nearest-neighbour Heisenberg ring, i.e., with periodic boundary conditions, written as an MPO with open boundaries. """
    couplings = {(i, (i + 1) % N): J for i in range(N)}
    return _build(ops, N, _heisenberg_terms(ops, couplings))


def heisenberg_long_range(ops, N, alpha=1.0, rmin=2, J=1.0):
    """ Heisenberg chain with couplings J / r**alpha at distances r >= rmin only (no nearest-neighbour terms for rmin=2). """
    couplings = {(i, i + r): J / r ** alpha for r in range(rmin, N) for i in range(N - r)}
    return _build(ops, N, _heisenberg_terms(ops, couplings))


def heisenberg_ladder_snake(ops, L, J=1.0):
    """
    Two decoupled Heisenberg chains of length L (a ladder without rungs), in snake ordering of 2 * L sites.

    Site (x, y), with y in (0, 1), has index 2 * x + y for even x and 2 * x + 1 - y for odd x.
    Leg bonds connect sites at distance 1 or 3.
    """
    ind = lambda x, y: 2 * x + (y if x % 2 == 0 else 1 - y)
    couplings = {tuple(sorted((ind(x, y), ind(x + 1, y)))): J for x in range(L - 1) for y in (0, 1)}
    return _build(ops, 2 * L, _heisenberg_terms(ops, couplings))


def fermions_long_range_hopping(ops, N, alpha=1.0, rmin=2, t=1.0, mu=0.0):
    """ Spinless fermions with hopping -t / r**alpha at distances r >= rmin and chemical potential mu. """
    terms = []
    for r in range(rmin, N):
        for i in range(N - r):
            terms.append(mps.Hterm(-t / r ** alpha, [i, i + r], [ops.cp(), ops.c()]))
            terms.append(mps.Hterm(-t / r ** alpha, [i + r, i], [ops.cp(), ops.c()]))
    if mu:
        terms += [mps.Hterm(-mu, [i], [ops.n()]) for i in range(N)]
    return _build(ops, N, terms)


def fermions_nn_hopping(ops, N, t=1.0, mu=0.0):
    """ Spinless fermions with nearest-neighbour hopping -t and chemical potential mu, with open boundary conditions. """
    terms = []
    for i in range(N - 1):
        terms.append(mps.Hterm(-t, [i, i + 1], [ops.cp(), ops.c()]))
        terms.append(mps.Hterm(-t, [i + 1, i], [ops.cp(), ops.c()]))
    if mu:
        terms += [mps.Hterm(-mu, [i], [ops.n()]) for i in range(N)]
    return _build(ops, N, terms)


def ising_transverse(ops, N, J=1.0, g=1.0, periodic=False):
    """
    Transverse-field Ising chain H = -J sum_i X_i X_{i+1} - g sum_i Z_i, with periodic boundary conditions if periodic=True.
    Terms with zero amplitude are omitted, e.g., g=0 gives the XX part only.
    """
    bonds = [(i, (i + 1) % N) for i in range(N)] if periodic else [(i, i + 1) for i in range(N - 1)]
    terms = [mps.Hterm(-J, [i, j], [ops.x(), ops.x()]) for i, j in bonds] if J else []
    terms += [mps.Hterm(-g, [i], [ops.z()]) for i in range(N)] if g else []
    return _build(ops, N, terms)


# ---------------------------------------------------------------------------
# dense references
# ---------------------------------------------------------------------------

def dense_H(H):
    """ Dense matrix of MPO H (or of a sum of MPOs given as a list), and the fused physical leg defining the dense basis. """
    Hs = H if isinstance(H, (list, tuple)) else [H]
    Hms = [h.to_matrix() for h in Hs]
    leg = Hms[0].get_legs(axes=0)
    legs = {0: leg, 1: leg.conj()}
    return sum(Hm.to_numpy(legs=legs) for Hm in Hms), leg


def dense_state(psi, leg):
    """ Dense vector of MPS psi in the basis given by the fused physical leg from :func:`dense_H`. """
    return psi.to_matrix().to_numpy(legs={0: leg})


def exact_evolution(Hd, v, t, u=1j):
    """ exp(-u t Hd) @ v """
    return scipy.linalg.expm(-u * t * Hd) @ v


def fidelity(v, w):
    """ |<v|w>|^2 / (<v|v><w|w>) """
    return abs(np.vdot(v, w)) ** 2 / (np.vdot(v, v).real * np.vdot(w, w).real)


# ---------------------------------------------------------------------------
# dense tangent-space projectors
# ---------------------------------------------------------------------------

def _contract(tensors):
    """ Contract a sequence of MPS tensors along virtual legs; None for an empty sequence. """
    ten = None
    for A in tensors:
        ten = A if ten is None else yastn.tensordot(ten, A, axes=(ten.ndim - 1, 0))
    return ten


def tangent_vectors(psi, leg, n_sites=1):
    """
    Dense vectors (columns) spanning the n_sites-site tangent space of psi:
    states obtained by replacing n_sites consecutive tensors of psi with a single element of a block allowed by their legs,
    for all windows and all such elements.
    psi should have no central block.
    """
    N, cfg = psi.N, psi.config
    vectors = []
    for n in range(N - n_sites + 1):
        L = _contract(psi[k] for k in range(n))
        R = _contract(psi[k] for k in range(n + n_sites, N))
        W = _contract(psi[k] for k in range(n, n + n_sites))
        template = yastn.ones(cfg, legs=W.get_legs(), n=W.n)
        for t in template.get_blocks_charge():
            D = template[t].shape
            for idx in np.ndindex(*D):
                val = np.zeros(D)
                val[idx] = 1
                X = yastn.Tensor(config=cfg, s=W.s, n=W.n)
                X.set_block(ts=t, Ds=D, val=val)
                if L is not None:
                    X = yastn.tensordot(L, X, axes=(L.ndim - 1, 0))
                if R is not None:
                    X = yastn.tensordot(X, R, axes=(X.ndim - 1, 0))
                X = X.remove_leg(axis=0).remove_leg(axis=-1)
                X = X.fuse_legs(axes=(tuple(range(N)),))
                vectors.append(X.to_numpy(legs={0: leg}))
    return np.stack(vectors, axis=1)


def tangent_projector(psi, leg, n_sites=1, tol=1e-10):
    """
    Dense orthogonal projector on the n_sites-site tangent space of psi
    (span of :func:`tangent_vectors`, orthonormalized by SVD).
    """
    V = tangent_vectors(psi, leg, n_sites=n_sites)
    U, S, _ = np.linalg.svd(V, full_matrices=False)
    U = U[:, S > tol * S[0]]
    return U @ U.conj().T


def dense_projection_errors(psi, H):
    """
    Dense reference for :func:`yastn.tn.mps.projection_error`.
    Returns squared errors (eps2, eps2_2s, eps2_rest) and the variance ||(H - E) psi||^2 for normalized psi.
    """
    phi = psi.shallow_copy()
    phi.canonize_(to='first')
    Hd, leg = dense_H(H)
    v = dense_state(phi, leg)
    v = v / np.linalg.norm(v)
    E = np.vdot(v, Hd @ v)
    w = Hd @ v - E * v
    P1 = tangent_projector(phi, leg, n_sites=1)
    P2 = tangent_projector(phi, leg, n_sites=2)
    eps2 = np.linalg.norm(w - P1 @ w) ** 2
    eps2_rest = np.linalg.norm(w - P2 @ w) ** 2
    return eps2, eps2 - eps2_rest, eps2_rest, np.linalg.norm(w) ** 2
