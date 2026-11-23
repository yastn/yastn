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
r"""
Bond expansion for 1-site TDVP.

An expander is any object with an attribute ``hook`` and a method
``candidates(env, psi, bd, to, k, opts) -> (U, S)``.

* ``hook`` names where the sweep calls the expander. Only ``'pre_site'`` is implemented:
  the expander is called before evolving the central site.
  ``'post_site'`` (after the forward site update; post-expansion of McCulloch and Osborne, arXiv:2403.00562) and
  ``'pre_step'`` (once per time step; global subspace expansion of Yang and White, Phys. Rev. B 102, 094315 (2020))
  are reserved.
* The implemented variant ``'cbe'`` is controlled bond expansion of Li, Gleis, and von Delft,
  Phys. Rev. Lett. 133, 026401 (2024), see :class:`CBEExpander`.
* ``candidates`` returns at most ``k`` orthonormal vectors ``U`` in the null space of the isometry
  in front of the central site at bond ``bd``, in the direction of the sweep ``to``,
  with legs of that isometry where the virtual leg at ``bd`` enumerates the vectors.
  ``S`` is a diagonal tensor of their weights, relative to a scale of the local problem;
  vectors with weights below ``opts_expand['tol']`` are not added.
  The expander must not modify ``psi`` or ``env``.

For ``to='last'``, the central site is ``bd[0]`` and the isometry is the right-canonical tensor at ``bd[1]``;
for ``to='first'``, the central site is ``bd[1]`` and the isometry is the left-canonical tensor at ``bd[0]``.
"""
from __future__ import annotations
from math import ceil
import numpy as np

from ...initialize import block, zeros
from ...tensor import tensordot, svd, truncation_mask, bitwise_not, legs_union, YastnError

HOOKS_IMPLEMENTED = ('pre_site',)
HOOKS_RESERVED = ('post_site', 'pre_step')
EXPAND_DEFAULTS = {'variant': 'cbe', 'eta': 0.1, 'k_min': 2, 'tol': 1e-8, 'opts': None}


def two_site_null_block(env, psi, bd, to, project_far=True):
    r"""
    Two-site block :math:`H^{\rm eff}_2` acting on the two sites at ``bd``, projected on the null space
    of the isometry in front of the central site (in the direction of the sweep ``to``) and,
    if ``project_far``, of the isometry obtained by QR decomposition of the central site.

    For ``to='last'``, ``psi[bd[0]]`` is the central site and ``psi[bd[1]]`` is right-canonical;
    for ``to='first'``, ``psi[bd[1]]`` is the central site and ``psi[bd[0]]`` is left-canonical.
    ``psi`` should have no central block; it is not modified.
    Legs of the output are (left virtual, physical bd[0], physical bd[1], right virtual).

    With both projections, the blocks for different bonds are mutually orthogonal, and they span :math:`P_{2s} - P_{1s}`.

    Returns the projected block and the norm of the unprojected one.
    """
    nl, nr = bd
    if to == 'last':
        C, BR = psi[nl], psi[nr]
        AL = C.qr(axes=((0, 1), 2), sQ=1, Qaxis=2)[0] if project_far else None
    else:  # to == 'first'
        AL, C = psi[nl], psi[nr]
        BR = C.qr(axes=((1, 2), 0), sQ=-1, Qaxis=0, Raxis=1)[0] if project_far else None
    AA = AL @ C if to == 'first' else C @ BR
    T = env.Heff2(AA, bd)
    nT = T.norm()
    if AL is not None:
        T = T - tensordot(AL, tensordot(AL.conj(), T, axes=((0, 1), (0, 1))), axes=(2, 0))
    if BR is not None:
        T = T - tensordot(tensordot(T, BR.conj(), axes=((2, 3), (1, 2))), BR, axes=(2, 0))
    return T, nT


class CBEExpander:
    r"""
    Controlled bond expansion (CBE) for 1-site TDVP, in a simple form: the doubly projected two-site block
    is built explicitly with ``env.Heff2``, and the candidates are its leading singular vectors.

    Based on M. Li, A. Gleis, and J. von Delft, *Time-dependent variational principle with controlled bond expansion
    for matrix product states*, Phys. Rev. Lett. 133, 026401 (2024), which applies to TDVP the CBE introduced for DMRG in
    A. Gleis, J.-W. Li, and J. von Delft, *Controlled bond expansion for density matrix renormalization group
    ground state search at single-site costs*, Phys. Rev. Lett. 130, 246402 (2023).

    TODO: the "shrewd selection" of the paper, which avoids building the two-site block, is a cost optimization.

    Options in ``opts_expand['opts']``:

        * ``project_right`` whether to project also on the null space of the isometry obtained by factorizing the central site;
          the default is ``True``, as in CBE. I. P. McCulloch and J. J. Osborne, arXiv:2403.00562 (2024),
          argue that this projection is unnecessary.
        * ``svd_policy`` policy of :meth:`yastn.linalg.svd`; the default is ``'fullrank'``.
          For partial SVD policies, the number of singular vectors per block is limited to ``k``.
    """
    hook = 'pre_site'

    def candidates(self, env, psi, bd, to, k, opts):
        opts = {} if opts is None else opts
        T, nT = two_site_null_block(env, psi, bd, to, project_far=opts.get('project_right', True))
        policy = opts.get('svd_policy', 'fullrank')
        kw = {} if policy == 'fullrank' else {'D_block': k, 'D_total': k}
        nl, nr = bd
        if to == 'last':  # new rows of the isometry at nr
            Q = psi[nr]
            _, S, V = svd(T, axes=((0, 1), (2, 3)), sU=psi[nl].s[2], policy=policy, **kw)
            U = V.unfuse_legs(axes=1)
        else:  # new columns of the isometry at nl
            Q = psi[nl]
            U, S, _ = svd(T, axes=((0, 1), (2, 3)), sU=psi[nl].s[2], policy=policy, **kw)
            U = U.unfuse_legs(axes=0)
        S = S / nT if nT > 0 else S
        mask = truncation_mask(S, D_total=k, D_block=_null_space_dims(Q, T, to))
        U, S = mask.apply_mask(U, S, axes=(0 if to == 'last' else 2, 0))
        return U, S


EXPANDERS = {'cbe': CBEExpander()}


def parse_opts_expand(opts_expand, opts_svd, psi):
    """ Validate opts_expand at the entry of tdvp_ and fill in the defaults; returns (expander, opts). """
    if opts_expand is None:
        return None, None
    if opts_svd is None:
        raise YastnError("TDVP: provide opts_svd with opts_expand.")
    if psi.nr_phys != 1:
        raise YastnError("TDVP: opts_expand is supported for MPS only.")
    unknown = set(opts_expand) - set(EXPAND_DEFAULTS)
    if unknown:
        raise YastnError(f"TDVP: unknown keys in opts_expand: {sorted(unknown)}.")
    opts = {**EXPAND_DEFAULTS, **opts_expand}
    opts['opts'] = dict(opts['opts'] or {})
    variant = opts['variant']
    if isinstance(variant, str):
        if variant not in EXPANDERS:
            raise YastnError(f"TDVP: unknown opts_expand variant {variant}; available are {list(EXPANDERS)}.")
        variant = EXPANDERS[variant]
    hook = getattr(variant, 'hook', None)
    if hook in HOOKS_RESERVED:
        raise NotImplementedError(f"TDVP: expander hook {hook} is reserved, but not implemented.")
    if hook not in HOOKS_IMPLEMENTED or not callable(getattr(variant, 'candidates', None)):
        raise YastnError("TDVP: expander should have hook='pre_site' and a method candidates(env, psi, bd, to, k, opts).")
    if opts['k_min'] < 0 or opts['eta'] < 0:
        raise YastnError("TDVP: opts_expand['k_min'] and opts_expand['eta'] should be non-negative.")
    return variant, opts


def max_new_vectors(D_bond, opts_expand, D_total):
    r""" Upper bound on the number of vectors to add on a bond: :math:`\min(\max(k_{min}, \lceil \eta D \rceil), D_{total} + k_{min} - D)`. """
    k_min = opts_expand['k_min']
    k = max(k_min, ceil(opts_expand['eta'] * D_bond))
    return int(max(min(k, D_total + k_min - D_bond), 0))


def select(S, D_bond, opts_expand, D_total):
    """ Number of candidate vectors to add: the bound from :func:`max_new_vectors`, limited to weights S above opts_expand['tol']. """
    k = max_new_vectors(D_bond, opts_expand, D_total)
    vals = S.to_numpy().ravel() if S.size > 0 else []
    return min(k, sum(1 for x in vals if x > opts_expand['tol']))


def insert_(psi, env, bd, to, U):
    r"""
    Append vectors ``U`` to the isometry in front of the central site at bond ``bd``,
    pad the central site with zeros, and recompute the environment block containing the expanded isometry.
    New charge sectors on the bond are allowed.

    The vectors are first projected on the null space of the isometry and orthonormalized;
    vectors (or their combinations) with a negligible component in the null space are dropped.
    Returns the number of added vectors.
    """
    nl, nr = bd
    Q = psi[nr] if to == 'last' else psi[nl]
    U = _orthonormalize(U, Q, to)
    k = U.get_shape(axes=0 if to == 'last' else 2)
    if k == 0:
        return 0
    # block() records the two parts in the history of the expanded leg; it is dropped,
    # so that the leg is consistent with legs of later SVDs, as needed for fused legs in Env with precompute.
    if to == 'last':  # rows of the right isometry at nr; central site at nl
        Qn = block({(0,): Q, (1,): U}, common_legs=(1, 2)).drop_leg_history(axes=0)
        psi[nl] = tensordot(psi[nl], tensordot(Q, Qn.conj(), axes=((1, 2), (1, 2))), axes=(2, 0))
        psi[nr] = Qn
        env.clear_site_(nr)  # also clears environments cached from the old psi[nr] (precompute)
        env.update_env_(nr, to='first')
        _pad_zeros_(env, psi, nl)
    else:  # columns of the left isometry at nl; central site at nr
        Qn = block({(0,): Q, (1,): U}, common_legs=(0, 1)).drop_leg_history(axes=2)
        psi[nr] = tensordot(tensordot(Qn.conj(), Q, axes=((0, 1), (0, 1))), psi[nr], axes=(1, 0))
        psi[nl] = Qn
        env.clear_site_(nl)
        env.update_env_(nl, to='last')
        _pad_zeros_(env, psi, nr)
    return k


def _pad_zeros_(env, psi, n, max_iter=4):
    """
    Add explicit zero blocks to the central site n, for all blocks allowed by its legs extended by the legs of Heff1 acting on it.
    Krylov exponentiation of the site assumes that the action of Heff1 does not leave the block structure of the site.
    Legs are extended iteratively, as the physical leg may miss charges (e.g., for a product state).
    """
    A = psi[n]
    for _ in range(max_iter):
        HA = env.Heff1(A, n)
        legs = [legs_union(A.get_legs(axes=i), HA.get_legs(axes=i)) for i in range(3)]
        Z = zeros(config=A.config, legs=legs, n=A.n)
        size = A.size
        A = A + Z
        if A.size == size:
            break
    psi[n] = A


def truncate_site_(psi, n, to, opts_svd, normalize=True):
    r"""
    SVD-based variant of :meth:`yastn.tn.mps.MpsMpoOBC.orthogonalize_site_` truncating the bond in the direction ``to``.

    For ``to='last'``, ``psi[n] = U S V`` with ``psi[n] <- U`` and the central block ``S V`` at bond ``(n, n + 1)``;
    for ``to='first'``, ``psi[n] = U S V`` with ``psi[n] <- V`` and the central block ``U S`` at bond ``(n - 1, n)``.
    The tensor at the other side of the bond is not changed, so that its environment stays valid.
    Returns the norm of the truncated singular values, normalized by the norm of all singular values.
    """
    if psi.pC is not None:
        raise YastnError('Only one central block is allowed. Attach the existing central block before orthogonalizing site.')
    A = psi[n]
    if to == 'last':
        U, S, V = svd(A, axes=((0, 1), 2), sU=A.s[2])
    else:  # to == 'first':
        U, S, V = svd(A, axes=(0, (1, 2)), sU=A.s[0])
    mask = truncation_mask(S, **opts_svd)
    nS_all = S.norm()
    discarded = bitwise_not(mask).apply_mask(S, axes=0).norm()
    discarded = discarded / nS_all if nS_all else 0.
    U, S, V = mask.apply_mask(U, S, V, axes=(-1, 0, 0))
    nS = S.norm()
    S = S / nS if nS else S
    if to == 'last':
        psi.pC = (n, n + 1)
        psi[n], psi.A[psi.pC] = U, S @ V
    else:
        psi.pC = (n - 1, n)
        psi[n], psi.A[psi.pC] = V, U @ S
    psi.factor = 1 if normalize else psi.factor * nS
    return discarded


def _null_space_dims(Q, T, to):
    """
    Dimension of the null space of the isometry Q in each charge sector of its virtual leg at the expanded bond,
    including sectors not yet present on that leg. The other legs are taken from the two-site block T,
    as the physical leg of Q may miss some charges (e.g., for a product state).
    """
    if to == 'last':  # rows of Q: (bond) x (physical, right)
        la, lb = T.get_legs(axes=(2, 3))
        lbond = Q.get_legs(axes=0)
    else:  # columns of Q: (left, physical) x (bond)
        la, lb = T.get_legs(axes=(0, 1))
        lbond = Q.get_legs(axes=2)
    sym = Q.config.sym
    full = {}
    for ta, Da in zip(la.t, la.D):
        for tb, Db in zip(lb.t, lb.D):
            charges = np.array([[ta, tb, Q.n]], dtype=np.int64)
            t = tuple(sym.fuse(charges, (la.s, lb.s, -1), -lbond.s)[0].tolist())
            full[t] = full.get(t, 0) + Da * Db
    used = dict(zip(lbond.t, lbond.D))
    return {t: max(D - used.get(t, 0), 0) for t, D in full.items()}


def _orthonormalize(U, Q, to, cutoff=1e-6):
    """
    Project vectors U on the null space of the isometry Q and orthonormalize them with SVD,
    keeping directions with singular values above cutoff (they are close to 1 for vectors that are orthonormal and orthogonal to Q).
    """
    if U.size == 0:
        return U
    if to == 'last':  # rows
        U = U - tensordot(tensordot(U, Q.conj(), axes=((1, 2), (1, 2))), Q, axes=(1, 0))
        _, S, V = svd(U, axes=(0, (1, 2)), sU=-U.s[0])
        mask = S > cutoff
        return mask.apply_mask(V, axes=0).unfuse_legs(axes=1)
    U = U - tensordot(Q, tensordot(Q.conj(), U, axes=((0, 1), (0, 1))), axes=(2, 0))
    W, S, _ = svd(U, axes=((0, 1), 2), sU=U.s[2])
    mask = S > cutoff
    return mask.apply_mask(W, axes=2).unfuse_legs(axes=0)
