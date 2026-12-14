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
""" Expectation values, overlaps, sampling, and reduced density matrices of MPS/MPO. """
from __future__ import annotations
from itertools import groupby, accumulate
from numbers import Integral, Number
from typing import Sequence

import numpy as np

from ._env import Env, Env2
from ._mps_obc import MpsMpoOBC
from ...initialize import eye
from ...tensor import YastnError, Tensor, eigh, entropy, qr, swap_charges, sign_canonical_order, tensordot


def vdot(*args) -> Number:
    r"""
    Calculate the overlap :math:`\langle \textrm{bra}|\textrm{ket}\rangle`,
    or :math:`\langle \textrm{bra}|\textrm{op}|\textrm{ket} \rangle` depending on the number of provided arguments.

    Parameters
    ----------
    *args : yastn.tn.mps.MpsMpoOBC
        ``bra, ket`` or ``bra, op, ket``; see :meth:`yastn.tn.mps.measure_overlap` and :meth:`yastn.tn.mps.measure_mpo`.

    Returns
    -------
    Number
        The overlap or the expectation value.
    """
    if len(args) == 2:
        return measure_overlap(*args)
    return measure_mpo(*args)


def measure_overlap(bra, ket) -> Number:
    r"""
    Calculate overlap :math:`\langle \textrm{bra}|\textrm{ket} \rangle`.
    Conjugate of MPS :code:`bra` is computed internally.

    MPSs :code:`bra` and :code:`ket` must have matching length,
    physical dimensions, and symmetry.

    Parameters
    ----------
    bra : yastn.tn.mps.MpsMpoOBC
        An MPS which will be conjugated.
    ket : yastn.tn.mps.MpsMpoOBC
        An MPS.

    Returns
    -------
    Number
        The overlap.
    """
    env = Env(bra, ket)
    return env.measure(bd=(-1, env.N))


def measure_mpo(bra, op: MpsMpoOBC | Sequence[MpsMpoOBC], ket) -> Number:
    r"""
    Calculate expectation value :math:`\langle \textrm{bra}|\textrm{op}|\textrm{ket} \rangle`.

    Conjugate of MPS :code:`bra` is computed internally.
    MPSs :code:`bra`, :code:`ket`, and MPO :code:`op` must have matching length,
    physical dimensions, and symmetry.
    The result is not divided by the norms of :code:`bra` and :code:`ket`.

    Parameters
    ----------
    bra : yastn.tn.mps.MpsMpoOBC
        An MPS which will be conjugated.
    op : yastn.tn.mps.MpsMpoOBC | yastn.tn.mps.MpoPBC | Sequence[yastn.tn.mps.MpsMpoOBC | yastn.tn.mps.MpoPBC]
        An MPO, or a list of MPOs representing their sum.
    ket : yastn.tn.mps.MpsMpoOBC
        An MPS.

    Returns
    -------
    Number
        The expectation value.
    """
    env = Env(bra, [op, ket])
    return env.measure(bd=(-1, env.N))


def measure_1site(bra, O, ket, sites=None) -> dict[int, Number] | Number:
    r"""
    Calculate expectation values :math:`\langle \textrm{bra}|\textrm{O}_i|\textrm{ket} \rangle` for local operator :code:`O` at
    sites `i`.

    ``O`` can be provided as a dictionary {site: operator}, limiting the calculation to provided sites.
    ``sites`` can also be provided in the form of a list.

    Conjugate of MPS :code:`bra` is computed internally.
    For fermionic operators, a Jordan-Wigner string related to the operator charge is included in the contraction.
    The result is not divided by the norms of :code:`bra` and :code:`ket`.

    Parameters
    ----------
    bra : yastn.tn.mps.MpsMpoOBC
        An MPS which will be conjugated.
    O : yastn.Tensor | dict[int, yastn.Tensor]
        A rank-2 operator, or a dictionary of such operators {site: operator}.
        In the second case, all operators need to have the same charge.
    ket : yastn.tn.mps.MpsMpoOBC
        An MPS.
    sites : int | Sequence[int] | None
        It controls which 1-site observables to calculate.
        If *int* is provided here, compute the expectation value
        for this single site and return a number.
        In other cases, a dictionary {site: number} is returned.
        The default is None, in which case the calculation is done for all sites.

    Returns
    -------
    dict[int, Number] | Number
        Expectation values {site: value}, or a single value if ``sites`` is an int.
    """
    return_float = False
    if sites is None:
        sites = list(range(ket.N))
    elif isinstance(sites, Integral):  # single site
        if not 0 <= sites < ket.N:
            raise YastnError(f"measure_1site: site {sites} is outside of the MPS.")
        sites = [sites]
        return_float = True
    else:
        sites = sorted(set(sites))
        outside = [n for n in sites if not 0 <= n < ket.N]
        if outside:
            raise YastnError(f"measure_1site: sites {outside} are outside of the MPS.")

    if isinstance(O, dict):
        op = {k: O[k] for k in sites if k in O}
        if len(op) == 0:
            if return_float:
                raise YastnError(f"measure_1site: O has no operator at site {sites[0]}.")
            return {}
        O0 = _reference_operator(op, 'measure_1site', 'O')
    else:
        op = {k: O for k in sites}
        O0 = O

    n_left = O0.config.sym.add_charges(O0.n, new_signature=-1)
    env = Env2(bra, ket, n_left=n_left)
    env.setup_(to='first').setup_(to='last')

    results = {}
    for n, o in op.items():
        env.update_env_op_(n, o, to='first')
        results[n] = env.measure(bd=(n - 1, n))

    return results.popitem()[1] if return_float else results


def measure_2site(bra, O, P, ket, bonds='<') -> dict[tuple[int, int], Number] | Number:
    r"""
    Calculate expectation values :math:`\langle \textrm{bra}|\textrm{O}_i \textrm{P}_j|\textrm{ket} \rangle`
    of local operators :code:`O` and :code:`P` for pairs of lattice sites :math:`i, j`.

    Conjugate of MPS :code:`bra` is computed internally.
    Fermionic strings are incorporated for fermionic operators by employing :meth:`yastn.swap_gate`.
    The result is not divided by the norms of :code:`bra` and :code:`ket`.

    Parameters
    ----------
    bra : yastn.tn.mps.MpsMpoOBC
        An MPS which will be conjugated.
    O, P : yastn.Tensor | dict[int, yastn.Tensor]
        Operators with signature (1, -1).
        Each can also be a dictionary {site: operator} with all operators of the same charge.
        Then, pairs of sites for which some operator is not provided are skipped in the output.
    ket : yastn.tn.mps.MpsMpoOBC
        An MPS.
    bonds : tuple[int, int] | Sequence[tuple[int, int]] | str
        Which 2-site correlators to calculate.
        For a single bond, tuple[int, int], return a number. Otherwise, return dict[bond, number].
        It is possible to provide a string to build a list of bonds as:

        * '<' for all i < j.
        * '=' for all i == j.
        * '>' for all i > j.
        * 'a' for all i, j; equivalent to "<=>".
        * 'rx' for all i, i+x with OBC, e.g. "r1" for nearest-neighbours; x can be negative.
        * 'p' to include PBC terms in 'rx'.

        The default is '<'.

    Returns
    -------
    dict[tuple[int, int], Number] | Number
        Correlators {(i, j): value}, or a single value if ``bonds`` is a single bond.
    """
    return_float = False
    if isinstance(bonds, str):
        pairs = _parse_2site_bonds(bonds, ket.N)
    elif isinstance(bonds[0], Integral):  # single bond
        pairs = [bonds]
        return_float = True
    else:
        pairs = bonds
    outside = [tuple(pair) for pair in pairs if any(not 0 <= n < ket.N for n in pair)]
    if outside:
        raise YastnError(f"measure_2site: bonds {outside} are outside of the MPS.")

    O0 = _reference_operator(O, 'measure_2site', 'O')
    P0 = _reference_operator(P, 'measure_2site', 'P')
    if not isinstance(O, dict):
        O = {k: O for k in range(ket.N)}
    if not isinstance(P, dict):
        P = {k: P for k in range(ket.N)}

    n_left = O0.config.sym.add_charges(O0.n, P0.n, new_signature=-1)

    pairs = [(n0, n1) for n0, n1 in pairs if (n0 in O and n1 in P)]
    s0s1 = [pair for pair in pairs if pair[0] < pair[1]]
    s1s0 = [pair[::-1] for pair in pairs if pair[0] > pair[1]]
    s0s0 = sorted(pair[0] for pair in pairs if pair[0] == pair[1])

    s1s = sorted(set(pair[1] for pair in s0s1))
    s0s1 = sorted(s0s1, key=lambda x: (-x[0], x[1]))

    s0s = sorted(set(pair[1] for pair in s1s0))
    s1s0 = sorted(s1s0, key=lambda x: (-x[0], x[1]))

    env0 = Env2(bra, ket, n_left=n_left)
    env0.setup_(to='first').setup_(to='last')
    results = {}

    # here <O P> in desired order
    env = env0.shallow_copy()
    for n1 in s1s:
        env.update_env_op_(n1, P[n1], to='first')
    for n0, n01s in groupby(s0s1, key=lambda x: x[0]):
        env.update_env_op_(n0, O[n0], to='last')
        n = n0
        for _, n1 in n01s:
            while n + 1 < n1:
                n += 1
                env.update_env_(n, to='last')
            results[(n0, n1)] = env.measure(bd=(n, n1))

    # here <P O>, and we need to correct by the sign derived from swapping the operators.
    sign = swap_charges([O0.n], [P0.n], O0.config.fermionic)
    env = env0.shallow_copy()
    for n1 in s0s:
        env.update_env_op_(n1, O[n1], to='first')
    for n0, n01s in groupby(s1s0, key=lambda x: x[0]):
        env.update_env_op_(n0, P[n0], to='last')
        n = n0
        for _, n1 in n01s:
            while n + 1 < n1:
                n += 1
                env.update_env_(n, to='last')
            results[(n1, n0)] = sign * env.measure(bd=(n, n1))

    env = env0.shallow_copy()
    for n0 in s0s0:
        env.update_env_op_(n0, O[n0] @ P[n0], to='first')
        results[(n0, n0)] = env.measure(bd=(n0 - 1, n0))

    if return_float:
        if len(results) == 0:
            raise YastnError(f"measure_2site: O or P has no operator at the sites of bond {tuple(bonds)}.")
        return results.popitem()[1]
    return results


def _reference_operator(O, fname, name):
    r"""
    Operator ``O``, or one of the operators in a dict ``O`` = {site: operator}, checking that they all have the same charge.
    """
    if not isinstance(O, dict):
        return O
    if len(O) == 0:
        raise YastnError(f"{fname}: {name} should not be an empty dict.")
    O0 = next(iter(O.values()))
    if any(O0.n != x.n for x in O.values()):
        raise YastnError(f"{fname}: all operators in {name} should have the same charge.")
    return O0


def _parse_2site_bonds(bonds, N):
    if 'a' in bonds:
        return [(i, j) for i in range(N) for j in range(N)]
    pairs = []
    if '<' in bonds:
        pairs += [(i, j) for i in range(N) for j in range(i + 1, N)]
        bonds = bonds.replace('<', '')
    if '=' in bonds:
        pairs += [(i, i) for i in range(N)]
        bonds = bonds.replace('=', '')
    if '>' in bonds:
        pairs += [(i, j) for i in range(N) for j in range(i)]
        bonds = bonds.replace('>', '')
    pbc = False
    if 'p' in bonds:
        pbc = True
        bonds = bonds.replace('p', '')
    if 'r' in bonds:  # only "r" are left
        for r in bonds.split('r')[1:]:
            r = int(r)
            if pbc:
                pairs += [(i, (i + r) % N) for i in range(N)]
            else:
                pairs += [(i, (i + r)) for i in range(N) if 0 <= i + r < N]
    return sorted(set(pairs))


def measure_nsite(bra, *operators, ket, sites=None) -> Number:
    r"""
    Calculate expectation value of a product of local operators.

    Conjugate of MPS ``bra`` is computed internally.
    Fermionic strings are incorporated for fermionic operators by employing :meth:`yastn.swap_gate`.
    The result is not divided by the norms of :code:`bra` and :code:`ket`.

    Parameters
    ----------
    bra : yastn.tn.mps.MpsMpoOBC
        An MPS which will be conjugated.
    operators : Sequence[yastn.Tensor]
        List of local operators to calculate <O0_s0 O1_s1 ...>.
    ket : yastn.tn.mps.MpsMpoOBC
        An MPS. Should be provided as a keyword argument, as operators are given as \*args.
    sites : Sequence[int]
        A list of sites [s0, s1, ...] matching corresponding operators. Required.

    Returns
    -------
    Number
        The expectation value.
    """
    if sites is None or len(operators) != len(sites):
        raise YastnError("measure_nsite: number of operators and sites should match.")
    outside = [n for n in sites if not 0 <= n < bra.N]
    if outside:
        raise YastnError(f"measure_nsite: sites {outside} are outside of the MPS.")
    sign = sign_canonical_order(*operators, sites=sites, f_ordered=lambda s0, s1: s0 <= s1)
    n_left = bra.config.sym.add_charges(*(op.n for op in operators), new_signature=-1)

    ops = {}
    for n, op in zip(sites, operators):
        ops[n] = ops[n] @ op if n in ops else op

    env = Env2(bra, ket, n_left=n_left)

    for n in bra.sweep(to='last'):
        if n in ops:
            env.update_env_op_(n, ops[n], to='last')
        else:
            env.update_env_(n, to='last')
    return sign * env.measure(bd=(bra.N - 1, bra.N))


def sample(psi, projectors, number=1, return_probabilities=False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    r"""
    Sample random configurations from an MPS psi.

    Probabilities follow from :math:`|psi \rangle\langle psi|`. Works also for purification.
    Output samples as numpy array of integers, where samples[k, n] give a projector's index in the k-th sample on the n-th MPS
    site.

    It does not check whether projectors sum up to identity; calculated probabilities of provided projectors are normalized to
    one.

    Parameters
    ----------
    psi : yastn.tn.mps.MpsMpoOBC
        An MPS, or an MPO purification, to sample from. It is canonized to the first site (on a copy) if needed.
    projectors : dict[int, yastn.Tensor] | Sequence[yastn.Tensor] | dict[int, dict[int, yastn.Tensor]]
        Local vector states (or projectors) to sample from.
        Their orthogonality or local basis completeness is not checked (normalization is checked).
        We can provide a dict(key: projector), where the same set of projectors is used at each site.
        The keys should be integers, to fit into the output samples array.
        Projectors can also be provided as a list, and then the keys follow from enumeration.
        Finally, we can provide a dictionary between each site and sets of projectors (to have different projections at various
        sites).

    number : int
        Number of drawn samples.
    return_probabilities : bool
        Whether to also return probability to find each sample in the state.
        If ``True``, return: samples, probabilities.
        If ``False`` (the default), return: samples.

    Returns
    -------
    numpy.ndarray | tuple[numpy.ndarray, numpy.ndarray]
        Samples of shape ``(number, psi.N)``, and, if ``return_probabilities``, probabilities of shape ``(number,)``.

    Note
    ----
    Depending on the basis, sampling might break the symmetry of the state psi.
    In this case, psi and local states/projectors should first be cast down to dense representation.
    It is important to make sure that the local basis ordering between state sites and projectors/vectors is maintained.

    Example
    -------

    ::

        ops = yastn.operators.SpinlessFermions(sym='U1')
        I = mps.product_mpo(ops.I(), N=8)
        psi = mps.random_mps(I, n=4, D_total=8)
        # random state with 8 sites and 4 particles.

        projectors = [ops.vec_n(0), ops.vec_n(1)]  # empty and full local states
        samples = mps.sample(psi, projectors, number=15)

    """
    if not psi.is_canonical(to='first'):
        psi = psi.shallow_copy()
        psi.canonize_(to='first')

    sites = list(range(psi.N))
    if not isinstance(projectors, dict) or all(isinstance(x, Tensor) for x in projectors.values()):
        projectors = {site: projectors for site in sites}  # spread projectors over sites
    if set(sites) != set(projectors.keys()):
        raise YastnError("sample: projectors not defined for some sites.")

    # change each list of projectors into keys and projectors
    projs_sites = {}
    for k, v in projectors.items():
        if isinstance(v, dict):
            projs_sites[k, 'k'] = list(v.keys())
            if not all(isinstance(k, Integral) for k in projs_sites[k, 'k']):
                raise YastnError("sample: use integer numbers for projector keys.")
            projs_sites[k, 'p'] = list(v.values())
        else:
            projs_sites[k, 'k'] = list(range(len(v)))
            projs_sites[k, 'p'] = list(v)

        for j, pr in enumerate(projs_sites[k, 'p']):
            if pr.ndim == 1:  # vectors need conjugation
                if abs(pr.norm() - 1) > 1e-10:
                    raise YastnError("sample: local states to project on should be normalized.")
                projs_sites[k, 'p'][j] = pr.conj()
            elif pr.ndim == 2:
                if (pr.n != pr.config.sym.zero()) or abs(pr @ pr - pr).norm() > 1e-10:
                    raise YastnError("sample: matrix projectors should be projectors, P @ P == P.")
            else:
                raise YastnError("sample: projectors should consist of vectors with ndim=1 or matrices with ndim=2.")

    samples = np.zeros((number, psi.N), dtype=np.int64)
    probabilities = np.ones(number, dtype=np.float64)

    leg = psi.virtual_leg('first')
    tmp = eye(psi.config, legs=[leg, leg.conj()])
    bdrs = [tmp for _ in range(number)]

    for n in sites:
        rands = psi.config.backend.rand(number)  # in [0, 1]
        An = psi[n] if psi.nr_phys == 1 else psi[n].fuse_legs(axes=(0, 1, (2, 3)))
        for k, (bdr, cut) in enumerate(zip(bdrs, rands)):
            state = bdr @ An
            state = state.fuse_legs(axes=(1, (0, 2)))
            prob, pstates = [], []
            for proj in projs_sites[n, 'p']:
                pst = proj @ state
                pstates.append(pst)
                prob.append(pst.vdot(pst).item())
            norm_prob = sum(prob)
            prob = [x / norm_prob for x in prob]
            ind = sum(apr < cut for apr in accumulate(prob))
            proj = projs_sites[n, 'p'][ind]
            samples[k, n] = projs_sites[n, 'k'][ind]
            probabilities[k] *= prob[ind]
            tmp = pstates[ind] / pstates[ind].norm()
            tmp = tmp.unfuse_legs(axes=tmp.ndim-1)
            if psi.nr_phys == 1:
                axes = (0, 1) if tmp.ndim == 2 else ((0, 1), 2)
            else:  # psi.nr_phys == 2
                tmp = tmp.unfuse_legs(axes=tmp.ndim-1)
                axes = ((0, 2), 1) if tmp.ndim == 3 else ((0, 1, 3), 2)
            _, bdrs[k] = qr(tmp, axes=axes)
    if return_probabilities:
        return samples, probabilities
    return samples


def rdm(psi, *sites) -> Tensor:
    r"""
    Reduced density matrix of MPS ``psi`` supported on selected sites.

    For an MPO ``psi`` (e.g., a purification), its bra (ancilla) legs are traced out as well.
    The result is normalized to unit trace, also when ``psi`` is not normalized.
    To obtain reduced density matrices for many sites or pairs of sites, it is more efficient to use
    :meth:`yastn.tn.mps.rdm_1site` and :meth:`yastn.tn.mps.rdm_2site`.

    Parameters
    ----------
    psi : yastn.tn.mps.MpsMpoOBC
        An MPS or MPO. It does not have to be normalized or canonical.
    sites : int
        Distinct sites to keep, given as consecutive arguments, in any order.

    Returns
    -------
    yastn.Tensor
        Tensor with ``2 * len(sites)`` legs: a pair (ket, bra) for each site, in the order of ``sites``.
        For fermionic operators, the order of ``sites`` fixes the operator ordering, so that, e.g.,
        :math:`\textrm{Tr}(\rho\, O_i P_j) = \langle \psi | O_i P_j | \psi \rangle / \langle \psi | \psi \rangle`
        for ``rho = rdm(psi, i, j)``, with the numerator as in :meth:`yastn.tn.mps.measure_2site`;
        the needed fermionic signs are applied with swap gates.
    """
    ni, nf = min(sites), max(sites)
    if len(sites) != len(set(sites)) or ni < psi.first or nf > psi.last:
        raise YastnError("rdm: repeated site or some sites outside of psi.")

    env = Env2(psi, psi)
    env.setup_(to=(ni - 1, nf + 1))
    FL = env.F[ni - 1, ni]
    FR = env.F[nf + 1, nf]
    ii = 0
    for n in range(ni, nf + 1):
        An = psi[n]
        if psi.nr_phys == 2:
            An = An.swap_gate(axes=(0, 3))

        FL = tensordot(FL, An.conj(), axes=(ii, 0))
        if n in sites:
            axes = (ii, 0) if psi.nr_phys == 1 else ((ii, ii + 3), (0, 3))
            FL = tensordot(FL, An, axes=axes)
            FL = FL.swap_gate(axes=((ii, ii + 2), ii + 3))
            FL = FL.swap_gate(axes=(tuple(range(ii)), ii + 2))
            FL = FL.moveaxis(source=(ii + 2, ii), destination=(ii, ii + 1))
            ii += 2
        else:
            axes = ((ii, ii + 1), (0, 1)) if psi.nr_phys == 1 else ((ii, ii + 1, ii + 3), (0, 1, 3))
            FL = tensordot(FL, An, axes=axes)
    rho = tensordot(FL, FR, axes=((ii, ii + 1), (1, 0)))

    for ii, st in enumerate(sites):
        nd = sum(1 for i in sites[ii+1:] if st > i)
        axes_sw = (2 * (ii + nd), tuple(2 * i for i in range(ii, ii + nd)),
                   2 * (ii + nd) + 1, tuple(2 * i + 1 for i in range(ii, ii + nd)))
        rho = rho.swap_gate(axes=axes_sw)
        rho = rho.moveaxis(source=(2 * (ii + nd), 2 * (ii + nd) + 1), destination=(2 * ii, 2 * ii + 1))

    axes = (tuple(range(0, rho.ndim, 2)), tuple(range(1, rho.ndim, 2)))
    return rho / rho.trace(axes=axes).to_number()


def rdm_1site(psi, sites=None) -> dict[int, Tensor] | Tensor:
    r"""
    Reduced density matrices of MPS ``psi`` for single sites.

    Equivalent to :meth:`yastn.tn.mps.rdm` for each site, but environments are calculated only once.
    For an MPO ``psi`` (e.g., a purification), its bra (ancilla) legs are traced out as well.
    The results are normalized to unit trace, also when ``psi`` is not normalized.

    Parameters
    ----------
    psi : yastn.tn.mps.MpsMpoOBC
        An MPS or MPO. It does not have to be normalized or canonical.
    sites : int | Sequence[int] | None
        Sites for which to calculate reduced density matrices.
        If *int* is provided here, return a single tensor for this site.
        In other cases, a dictionary {site: tensor} is returned.
        The default is None, in which case the calculation is done for all sites.

    Returns
    -------
    dict[int, yastn.Tensor] | yastn.Tensor
        Reduced density matrices {site: rho}, or a single one if ``sites`` is an int.
        Each has two legs (ket, bra), so that
        :math:`\textrm{Tr}(\rho\, O_i) = \langle \psi | O_i | \psi \rangle / \langle \psi | \psi \rangle`,
        with the numerator as in :meth:`yastn.tn.mps.measure_1site`.
    """
    return_tensor = False
    if sites is None:
        sites = list(range(psi.N))
    elif isinstance(sites, Integral):  # single site
        sites = [sites]
        return_tensor = True
    else:
        sites = sorted(set(sites))
    outside = [n for n in sites if not 0 <= n < psi.N]
    if outside:
        raise YastnError(f"rdm_1site: sites {outside} are outside of the MPS.")

    env = Env2(psi, psi)
    env.setup_(to='first').setup_(to='last')

    results = {}
    for n in sites:
        tmp = tensordot(env.F[n - 1, n], psi[n], axes=(1, 0))
        tmp = tensordot(tmp, env.F[n + 1, n], axes=(2, 0))
        axes = ((0, 2), (0, 2)) if psi.nr_phys == 1 else ((0, 3, 2), (0, 2, 3))
        rho = tensordot(tmp, psi[n].conj(), axes=axes)
        results[n] = rho / rho.trace(axes=(0, 1)).to_number()

    return results.popitem()[1] if return_tensor else results


def rdm_2site(psi, bonds='<') -> dict[tuple[int, int], Tensor] | Tensor:
    r"""
    Reduced density matrices of MPS ``psi`` for pairs of sites :math:`i, j`.

    Equivalent to :meth:`yastn.tn.mps.rdm` for each pair, but reuses environments between the pairs,
    similarly to :meth:`yastn.tn.mps.measure_2site`.
    For an MPO ``psi`` (e.g., a purification), its bra (ancilla) legs are traced out as well.
    The results are normalized to unit trace, also when ``psi`` is not normalized.

    Parameters
    ----------
    psi : yastn.tn.mps.MpsMpoOBC
        An MPS or MPO. It does not have to be normalized or canonical.
    bonds : tuple[int, int] | Sequence[tuple[int, int]] | str
        Pairs of distinct sites for which to calculate reduced density matrices.
        For a single bond, tuple[int, int], return a single tensor. Otherwise, return dict[bond, tensor].
        It is possible to provide a string to build a list of bonds as:

        * '<' for all i < j.
        * '>' for all i > j.
        * '<>' for all i != j.
        * 'rx' for all i, i+x with OBC, e.g. "r1" for nearest-neighbours; x can be negative.
        * 'p' to include PBC terms in 'rx'.

        The default is '<'.

    Returns
    -------
    dict[tuple[int, int], yastn.Tensor] | yastn.Tensor
        Reduced density matrices {(i, j): rho}, or a single one if ``bonds`` is a single bond.
        Each has four legs: a pair (ket, bra) for site i, followed by a pair (ket, bra) for site j.
        For fermionic operators, the order of sites in the bond fixes the operator ordering, so that
        :math:`\textrm{Tr}(\rho\, O_i P_j) = \langle \psi | O_i P_j | \psi \rangle / \langle \psi | \psi \rangle`,
        with the numerator as in :meth:`yastn.tn.mps.measure_2site`.
    """
    return_tensor = False
    if isinstance(bonds, str):
        pairs = _parse_2site_bonds(bonds, psi.N)
    elif isinstance(bonds[0], Integral):  # single bond
        pairs = [tuple(bonds)]
        return_tensor = True
    else:
        pairs = [tuple(pair) for pair in bonds]
    outside = [pair for pair in pairs if any(not 0 <= n < psi.N for n in pair)]
    if outside:
        raise YastnError(f"rdm_2site: bonds {outside} are outside of the MPS.")
    if any(n0 == n1 for n0, n1 in pairs):
        raise YastnError("rdm_2site: bonds should consist of two different sites.")

    pairs = set(pairs)
    s0s1 = sorted(set((min(pair), max(pair)) for pair in pairs))  # (j, i) follows from (i, j)

    env = Env2(psi, psi)
    env.setup_(to='first').setup_(to='last')

    # string on the ancilla leg
    As = {n: psi[n] if psi.nr_phys == 1 else psi[n].swap_gate(axes=(0, 3)) for n in psi.sweep(to='last')}

    # right environments including site n1, with its physical legs open
    FRs = {}
    for n1 in set(pair[1] for pair in s0s1):
        An = As[n1].swap_gate(axes=(1, 2))
        tmp = tensordot(An, env.F[n1 + 1, n1], axes=(2, 0))
        axes = (2, 2) if psi.nr_phys == 1 else ((3, 2), (2, 3))
        FRs[n1] = tensordot(tmp, An.conj(), axes=axes)  # ket, s1, bra, s1'

    results = {}
    for n0, n01s in groupby(s0s1, key=lambda x: x[0]):
        # left environment including site n0, with its physical legs open
        tmp = tensordot(env.F[n0 - 1, n0], As[n0], axes=(1, 0))
        axes = (0, 0) if psi.nr_phys == 1 else ((0, 3), (0, 3))
        FL = tensordot(tmp, As[n0].conj(), axes=axes)  # s0, ket, s0', bra
        FL = FL.swap_gate(axes=((0, 2), 1))
        n = n0
        for _, n1 in n01s:
            while n + 1 < n1:
                n += 1
                tmp = tensordot(FL, As[n], axes=(1, 0))  # s0, s0', bra, sn, ket (, ancilla)
                axes = ((2, 3), (0, 1)) if psi.nr_phys == 1 else ((2, 3, 5), (0, 1, 3))
                FL = tensordot(tmp, As[n].conj(), axes=axes)  # s0, s0', ket, bra
                FL = FL.transpose(axes=(0, 2, 1, 3))
            rho = tensordot(FL, FRs[n1], axes=((1, 3), (0, 2)))  # s0, s0', s1, s1'
            rho = rho.swap_gate(axes=((0, 1), 2))
            rho = rho / rho.trace(axes=((0, 2), (1, 3))).to_number()
            if (n0, n1) in pairs:
                results[(n0, n1)] = rho
            if (n1, n0) in pairs:
                results[(n1, n0)] = rho.swap_gate(axes=(0, 2, 1, 3)).transpose(axes=(2, 3, 0, 1))

    return results.popitem()[1] if return_tensor else results


def mutual_information_2site(psi, bonds='<') -> dict[tuple[int, int], Number] | Number:
    r"""
    Mutual information between pairs of sites :math:`i, j` of MPS ``psi``.

    Calculates :math:`I_{ij} = S(\rho_i) + S(\rho_j) - S(\rho_{ij})`, where :math:`S(\rho) = -{\rm Tr}(\rho \log_2 \rho)`
    is von Neumann entropy, and the reduced density matrices follow from :meth:`yastn.tn.mps.rdm_1site`
    and :meth:`yastn.tn.mps.rdm_2site`. Base-2 logarithms are used.
    For an MPO ``psi`` (e.g., a purification), its bra (ancilla) legs are traced out.

    Parameters
    ----------
    psi : yastn.tn.mps.MpsMpoOBC
        An MPS or MPO. It does not have to be normalized or canonical.
    bonds : tuple[int, int] | Sequence[tuple[int, int]] | str
        Pairs of distinct sites, in the same format as in :meth:`yastn.tn.mps.rdm_2site`.
        For a single bond, tuple[int, int], return a single number. Otherwise, return dict[bond, number].
        Mutual information is symmetric in :math:`i, j`, so the default '<' covers all pairs.

    Returns
    -------
    dict[tuple[int, int], Number] | Number
        Mutual information {(i, j): value}, or a single value if ``bonds`` is a single bond.
    """
    rho2 = rdm_2site(psi, bonds=bonds)
    return_number = isinstance(rho2, Tensor)  # single bond
    if return_number:
        rho2 = {tuple(bonds): rho2}
    rho1 = rdm_1site(psi, sites=[n for bond in rho2 for n in bond])

    S1 = {n: entropy(eigh(rho, axes=(0, 1))[0]) for n, rho in rho1.items()}
    results = {}
    for (i, j), rho in rho2.items():
        S2 = entropy(eigh(rho, axes=((0, 2), (1, 3)))[0])
        results[(i, j)] = S1[i] + S1[j] - S2

    return results.popitem()[1] if return_number else results
