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
""" Methods to generate (Hamiltonian) Mpo. """
from __future__ import annotations
from functools import reduce
import numbers
from operator import matmul
from typing import NamedTuple

import numpy as np

from ._initialize import product_mpo
from ._mps_obc import Mpo, MpsMpoOBC
from ...initialize import zeros, block
from ...tensor import ncon, Leg, YastnError, Tensor, svd_with_truncation, sign_canonical_order

# MPO is built in a sweep over sites. At each bond, the sum of terms equals sum_ij J[i, j] L_i R_j, where L_i are the states
# of the MPO bond, and R_j are distinct remainders of the terms, i.e., products of their operators to the right of the bond.
#
# Names used below:
#   op        index of a local operator in _LocalOps.unique.
#   tr, tl    total charge of the operators to the right of some site; the same including the operator at this site.
#   action    pair (op, tr), which specifies an element of the MPO tensor; tr fixes its virtual legs and fermionic signs.
#   node      index of a remainder in _Remainders. Node 0 is a product of identities.
#   columns   dict {charge: sorted nodes} with labels of the columns of J.
#   transfer  list of (tl, action, old, new, amp), which takes J to the next bond. For each i, column old[i] of J
#             in the sector tl, times amp[i] (1 if amp is None), is added to the column of the node new[i], after acting
#             with action.

REST = -1  # used in columns in place of a node; a single column for all terms that have not started yet


class Hterm(NamedTuple):
    r"""
    Defines a product operator :math:`O= amplitude {\times} \bigotimes_i o_i` of local operators :math:`o_i`.
    Local operators that are not explicitly specified are assumed to be identity operators.

    If operators are fermionic, execution of :meth:`swap gates<yastn.swap_gate>` enforces fermionic order,
    with the last operator in `operators` acting first.

    Parameters
    ----------
    amplitude : Number
        Numerical multiplier in front of the operator product.
    positions : Sequence[int] | int
        Positions of the local operators :math:`o_i` in the product different than identity.
        For a single operator, an int can be provided here, together with a single tensor in ``operators``.
    operators : Sequence[yastn.Tensor] | yastn.Tensor
        Local operators in the product that are different than the identity.
        *i*-th operator is acting at ``positions[i]``.
        Each operator should have ``ndim=2`` and signature matching local identity.
    """
    amplitude: float = 1.0
    positions: tuple = ()
    operators: tuple = ()


def ind_list_tensors(op: Tensor, unique: list) -> int:
    """
    Return index of op in unique. If not present, append op to unique.

    Operators with equal elements share an index, unless they require gradients, which have to reach each of them separately.
    """
    for ind, v in enumerate(unique):
        if v is op:
            return ind
        if v.s == op.s and v.n == op.n and not v.requires_grad and not op.requires_grad and v.allclose(op):
            return ind
    unique.append(op)
    return len(unique) - 1


class _LocalOps:
    """
    Distinct local operators, referred to by their index in ``unique``, and the corresponding local bases of MPO tensors.

    Results are cached, as the same few operators appear in many terms.
    """

    def __init__(self, unique):
        self.unique = unique
        self.sym = unique[0].config.sym
        self._ids, self._tl, self._bases = {}, {}, {}

    def index(self, op) -> int:
        """ Index of the operator ``op``. """
        if id(op) not in self._ids:  # keeps reference to op, as id of a deleted object can be reused
            self._ids[id(op)] = (ind_list_tensors(op, self.unique), op)
        return self._ids[id(op)][0]

    def charge(self, op, tr) -> tuple[int, ...]:
        """ Total charge ``tl`` of the operator and the operators to the right of it. """
        if (op, tr) not in self._tl:
            self._tl[op, tr] = self.sym.add_charges(self.unique[op].n, tr)
        return self._tl[op, tr]

    def dressed(self, op, tr) -> Tensor:
        """ Turn 2-leg operator into a 4-leg one, with virtual legs (the first two) carrying charges. """
        tmp = self.unique[op].swap_gate(axes=1, charge=tr)  # string of fermionic signs
        tmp = tmp.add_leg(axis=1, s=1, t=tr)
        tmp = tmp.add_leg(axis=0, s=-1, t=self.charge(op, tr))
        assert tmp.n == self.sym.zero(), "Should not happen if charges are correctly added."
        return tmp

    def basis(self, actions) -> tuple[Tensor, dict, Leg]:
        r"""
        Tensor with operators for a tuple of ``actions`` stacked along the first leg, followed by two physical legs;
        dict {action: position in that leg}, where position is a charge and an index within it; and the leg to contract
        with the first leg.
        """
        if actions not in self._bases:
            ops = {k: self.dressed(*act).fuse_legs(axes=((0, 2), 1, 3)).drop_leg_history() for k, act in enumerate(actions)}
            tensor = block(ops, common_legs=(1, 2)).drop_leg_history()
            pos, count = {}, {}
            for op, tr in actions:
                t = self.unique[op].n
                pos[op, tr] = (t, count.get(t, 0))
                count[t] = count.get(t, 0) + 1
            self._bases[actions] = (tensor, pos, tensor.get_legs(axes=0).conj())
        return self._bases[actions]


class _Remainders:
    r"""
    Distinct remainders of the terms, i.e., products of the operators of a term that act from some site on.

    A remainder is a node of a tree: it has the ``site`` of its first operator different from the identity, the ``action`` of
    this operator, and the node ``nxt`` of the remainder that follows. Terms that end with the same operators share nodes.
    Node 0 is a product of identities; its site is N, so that it acts after all sites of the chain. Actions are stored in the
    list ``actions``, and ``action`` is an index in that list.
    """

    def __init__(self, N, zero):
        self.site, self.action, self.nxt, self.charge = [N], [-1], [-1], [zero]
        self.actions = []
        self._nodes, self._actions = {}, {}

    def add(self, sites_ops, local_ops) -> int:
        """ Node of a product operator, given as a sequence of (site, op) ordered by sites. """
        node = 0
        for site, op in reversed(sites_ops):
            key = (site, op, node)
            if key not in self._nodes:
                act = (op, self.charge[node])
                if act not in self._actions:
                    self._actions[act] = len(self.actions)
                    self.actions.append(act)
                self._nodes[key] = len(self.site)
                self.site.append(site)
                self.action.append(self._actions[act])
                self.nxt.append(node)
                self.charge.append(local_ops.charge(*act))
            node = self._nodes[key]
        return node

    def product(self, node) -> dict:
        """ Operators in the remainder, as a dict {site: op}. """
        sites_ops = {}
        while node != 0:
            sites_ops[self.site[node]] = self.actions[self.action[node]][0]
            node = self.nxt[node]
        return sites_ops

    def to_numpy(self):
        """ Turn lists describing the nodes into arrays. No nodes can be added afterwards. """
        self.site, self.action, self.nxt = np.array(self.site), np.array(self.action), np.array(self.nxt)

    def split(self, nodes):
        """ Group nodes by their first operator. For each group, yields its action and a mask of nodes. """
        inds = self.action[nodes]
        for ind in np.unique(inds).tolist():
            yield self.actions[ind], inds == ind


def generate_mpo(I, terms=None, opts_svd=None, N=None, triangular=False) -> MpsMpoOBC:
    r"""
    Generate MPO provided a list of :class:`Hterm`\-s and identity operator ``I``.

    Apply :meth:`yastn.swap_gate` to introduce fermionic degrees of freedom, where
    the fermionic order matches the order of sites in Mps.
    With this respect, local operators specified in term.operators are applied starting with the last element,
    i.e., from right to left.

    The function compresses MPO using a series of SVDs.
    Terms that vanish, e.g., with a product of two fermionic creation operators at the same site, are allowed.
    If all terms vanish or cancel out, the result is a zero MPO with bond dimensions equal to one.

    For ``torch`` backends, gradients propagate through the operators. They propagate through the amplitude only for a single
    term and ``triangular=False``; multiply one of the operators by a parameter to differentiate with respect to it. Operators
    that require gradients are treated as different from each other, also if they have the same elements. To get the smallest
    bond dimension, create each of them once, and use the same object in all terms.

    Parameters
    ----------
    I : yastn.tn.mps.MpsMpoOBC | yastn.Tensor | Sequence[yastn.Tensor]
        Identity MPO, which specifies local identity operators at each site and the number of sites.
        It is also possible to provide a local identity operator or list of such operators, together with ``N``,
        following the syntax of :meth:`mps.product_mpo<yastn.tn.mps.product_mpo>`.
    terms : Sequence[yastn.tn.mps.Hterm] | None
        Product operators making up MPO. If empty, return the identity MPO.
    opts_svd : dict | None
        Options passed to :meth:`yastn.linalg.svd_with_truncation`.
        The function employs SVD while compressing the MPO bond dimensions.
        Default ``None`` sets truncation ``tol=1e-13``, close to the numerical precision,
        which typically results in lossless compression.
        Truncation treats different products of operators to the right of the bond as orthonormal.
        For operators that overlap with the identity, e.g., particle density, the error of the MPO can be larger than
        the discarded weight, up to a factor growing with the number of sites; for traceless operators, they are similar.
        To control the error of a truncated MPO, generate it with the default ``opts_svd``, and truncate it afterwards with
        :meth:`canonize_(to='last')<yastn.tn.mps.MpsMpoOBC.canonize_>` and
        :meth:`truncate_(to='first', opts_svd=opts_svd)<yastn.tn.mps.MpsMpoOBC.truncate_>`, using ``normalize=False`` in both.
        This does not apply to ``triangular=True``, as it destroys that form; use ``opts_svd`` in that case.
    N : int | None
        Number of MPO sites.
        If identity MPO is provided, it is overridden by ``I.N``.
    triangular : bool
        If ``True``, MPO tensors have a block-triangular form, used, e.g., to construct MPOs for time evolution,

        .. math::
            \begin{pmatrix} 1 & C & D \\ 0 & A & B \\ 0 & 0 & 1 \end{pmatrix},

        where rows and columns correspond to the left and right virtual legs, and :math:`1` is the local identity operator.
        The first state at each bond means that no operator has been applied yet, and the last one that all operators have
        been applied. They have, respectively, index 0 and -1 in the sector of zero charge, and are present at all bonds
        inside the chain. The first MPO tensor is the first row, and the last one is the last column. No structure is imposed
        on :math:`A`. The identities and zeros are exact, also for a truncated MPO.

        It requires terms with zero total charge. Bond dimensions might be slightly larger than for ``triangular=False``.
        The two states are not a part of the SVD: ``D_total`` in ``opts_svd`` includes them, and has to be at least 2;
        ``tol`` is relative to the largest singular value of the terms that cross the bond; other options apply only to those
        terms. Amplitudes smaller than ``1e-13`` of the largest one are neglected. The form is lost in later changes of gauge,
        e.g., in :meth:`canonize_<yastn.tn.mps.MpsMpoOBC.canonize_>` and :meth:`truncate_<yastn.tn.mps.MpsMpoOBC.truncate_>`.
        The default is ``False``.

    Returns
    -------
    yastn.tn.mps.MpsMpoOBC
        MPO representing the sum of ``terms``.
    """

    terms = [] if terms is None else list(terms)
    if not terms and triangular:
        terms = [Hterm()]  # identity
    if not terms:
        return I.copy() if isinstance(I, MpsMpoOBC) else product_mpo(I, N)

    unique_ops = []
    if isinstance(I, MpsMpoOBC):
        N = len(I)
        Iind = [ind_list_tensors(I[n], unique_ops) for n in I.sweep()]
        unique_ops = [op.remove_leg(axis=0).remove_leg(axis=1) for op in unique_ops]
    else:
        try:  # list of identity tensors to periodically distribute along the chain
            I = list(I)
        except TypeError:  # handle single identity tensor
            I = [I]
        if N is None:
            N = len(I)
        Iind = [ind_list_tensors(In, unique_ops) for In in I]
        Iind = [Iind[n % len(Iind)] for n in range(N)]

    local_ops = _LocalOps(unique_ops)
    amplitudes, remainders, first_node = _parse_terms(terms, local_ops, Iind, N)
    opts_svd = {'tol': 1e-13} if opts_svd is None else opts_svd

    if triangular:
        if remainders.charge[first_node] != local_ops.sym.zero():
            raise YastnError("generate_mpo: triangular=True requires terms with zero total charge.")
        return _triangular_sum_of_terms(amplitudes, remainders, local_ops, Iind, opts_svd)

    if len(amplitudes) == 1:
        (node, amplitude), = amplitudes.items()
        return _product_term(amplitude, remainders.product(node), local_ops, Iind)
    if len(amplitudes) > 1:
        O = _sum_of_terms(amplitudes, remainders, local_ops, Iind, opts_svd)
        if O is not None:
            return O
    return _product_term(0, remainders.product(first_node), local_ops, Iind)  # zero MPO


def _parse_terms(terms, local_ops, Iind, N) -> tuple[dict, _Remainders, int]:
    r"""
    Represent terms as nodes of :class:`_Remainders`. Operators in each term get permuted to the fermionic order,
    with operators at later sites in the chain applied first; operators at the same site are multiplied.

    Returns a dict {node: amplitude} (without terms that vanish or cancel out), the nodes, and the node of the first of the
    terms, which has the total charge of the MPO also if all terms vanish.
    """
    f_ordered = lambda s0, s1: s0 <= s1
    sym = local_ops.sym
    unique_ops = local_ops.unique
    remainders = _Remainders(N, sym.zero())
    amplitudes, patterns, first_sites_ops = {}, {}, None
    for term in terms:
        try:
            positions = list(term.positions)
        except TypeError:
            positions = [term.positions]
        try:
            operators = list(term.operators)
        except TypeError:
            operators = [term.operators]
        if len(positions) != len(operators):
            raise YastnError("Hterm: numbers of provided positions and operators do not match.")
        if any(not isinstance(site, numbers.Integral) or site < 0 or site >= N for site in positions):
            raise YastnError("Hterm: positions should be in 0, 1, ..., N-1.")
        if any(op.s != unique_ops[Iind[site]].s for op, site in zip(operators, positions)):
            raise YastnError("Hterm: operator should be a Tensor with ndim=2 "
                             "and signature matching identity I at the corresponding site.")
        #
        # sign, products of operators, and the total charge depend only on the operators and the relative order of sites
        sites = sorted(set(positions))
        order = tuple(sites.index(site) for site in positions)
        pattern = (tuple(local_ops.index(op) for op in operators), order)
        if pattern not in patterns:
            sign = sign_canonical_order(*operators, sites=order, f_ordered=f_ordered)
            products = [reduce(matmul, (op for op, o in zip(operators, order) if o == k)) for k in range(len(sites))]
            vanishes = any(op.size == 0 for op in products)
            charge = sym.add_charges(*(op.n for op in products))
            patterns[pattern] = (sign, [local_ops.index(op) for op in products], vanishes, charge)
        sign, ops, vanishes, _ = patterns[pattern]

        # the term with identities only is assigned to the first site, so that each term starts at some site
        sites_ops = [(site, op) for site, op in zip(sites, ops) if op != Iind[site]] or [(0, Iind[0])]
        if first_sites_ops is None:
            first_sites_ops = sites_ops
        if vanishes:
            continue
        amplitude = term.amplitude * sign
        if isinstance(amplitude, np.generic):
            amplitude = amplitude.item()  # numpy scalars do not multiply torch tensors correctly
        node = remainders.add(sites_ops, local_ops)
        amplitudes[node] = amplitudes[node] + amplitude if node in amplitudes else amplitude

    if len(set(charge for _, _, _, charge in patterns.values())) != 1:
        raise YastnError("generate_mpo: provided terms do not all add up to the same total charge.")
    first_node = remainders.add(first_sites_ops, local_ops)
    remainders.to_numpy()
    return {node: amplitude for node, amplitude in amplitudes.items() if amplitude != 0}, remainders, first_node


def _product_term(amplitude, sites_ops, local_ops, Iind) -> MpsMpoOBC:
    """ MPO of a single product operator, with operators specified by the dict ``sites_ops`` = {site: op}. """
    O = Mpo(len(Iind))
    tr = local_ops.sym.zero()
    for n in O.sweep(to='first'):
        op = sites_ops.get(n, Iind[n])
        O[n] = local_ops.dressed(op, tr)
        tr = local_ops.charge(op, tr)
    O[0] = O[0] * amplitude
    return O


def _sort_terms(amplitudes, remainders, N) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Arrays with nodes of all terms, ordered by their first site, and with their amplitudes.
    Terms that start at site n are in ``slice(first[n], first[n + 1])``, where ``first`` is the third of the returned arrays.
    """
    nodes = sorted(amplitudes, key=lambda node: remainders.site[node])
    amps = [amplitudes[node] for node in nodes]
    amps = np.array([amp.item() if hasattr(amp, 'item') else amp for amp in amps])
    amps = amps.astype(np.complex128 if np.iscomplexobj(amps) else np.float64)
    nodes = np.array(nodes, dtype=np.int64)
    first = np.searchsorted(remainders.site[nodes], np.arange(N + 1))
    return nodes, amps, first


def _transfer_started(n, columns, remainders, Iop) -> list:
    """ Transfer through site ``n`` for the terms that started before this site, i.e., for all columns other than ``REST``. """
    transfer = []
    for tl, cols in columns.items():
        started = cols != REST
        later = np.flatnonzero(started & (remainders.site[cols] > n))  # identity acts at site n
        if len(later) > 0:
            transfer.append((tl, (Iop, tl), later, cols[later], None))
        now = np.flatnonzero(started & (remainders.site[cols] == n))
        for act, mask in remainders.split(cols[now]):
            transfer.append((tl, act, now[mask], remainders.nxt[cols[now[mask]]], None))
    return transfer


def _apply_transfer(J, transfer, local_ops) -> tuple[Tensor, dict]:
    """
    Act with ``transfer`` on J.

    Returns a tensor with legs: rows of J, two physical legs, new columns; and a dict with labels of the new columns.
    """
    config = J.config
    columns = {}
    for _, (_, tr), _, new, _ in transfer:
        columns.setdefault(tr, []).append(new)
    columns = {tr: np.unique(np.concatenate(columns[tr])) for tr in sorted(columns)}

    basis, pos, leg3 = local_ops.basis(tuple(sorted(set(act for _, act, _, _, _ in transfer))))
    leg2 = Leg(config, s=1, t=list(columns.keys()), D=[len(x) for x in columns.values()])
    nJ = zeros(config=config, legs=[J.get_legs(axes=0), leg2, leg3], dtype=J.yastn_dtype)
    for tl, act, old, new, amp in transfer:
        tr, (ft, fi) = act[1], pos[act]
        # no repetitions in ri, as different nodes with the same site and action have different nxt
        ri = np.searchsorted(columns[tr], new).tolist()
        tmp = J[tl + tl][:, old.tolist()]
        if amp is not None:
            tmp = tmp * config.backend.to_tensor(amp, Ds=(1, -1), dtype=J.yastn_dtype, device=J.device)
        nJ[tl + tr + ft][:, ri, fi] += tmp
    return ncon([nJ, basis], [[-0, -3, 1], [1, -1, -2]]), columns


def _sum_of_terms(amplitudes, remainders, local_ops, Iind, opts_svd) -> MpsMpoOBC | None:
    r"""
    MPO of a sum of product operators, compressed by SVD at consecutive bonds. Returns ``None`` if it is zero.

    At each bond, J is a matrix of coefficients between the states of MPO bond (rows) and distinct remainders of the terms
    (columns). Terms that have not started yet, i.e., with only identities so far, all follow from the same combination of
    rows. They are represented by a single column ``REST``, equal to that combination times the norm ``norm_rest`` of their
    amplitudes. This is equivalent to an isometry acting on their columns, so it does not change singular values and U in the
    SVD.
    """
    config = local_ops.unique[0].config
    N = len(Iind)
    nodes, amps, first = _sort_terms(amplitudes, remainders, N)
    charge = remainders.charge[nodes[0]]  # total charge of each term
    term_of_node = np.full(len(remainders.site), -1)  # position in nodes, or -1 for a remainder which is not a whole term
    term_of_node[nodes] = np.arange(len(nodes))

    norm_rest = np.linalg.norm(amps).item()
    J = Tensor(config=config, s=(-1, 1), dtype='complex128' if np.iscomplexobj(amps) else config.default_dtype)
    J.set_block(ts=(charge, charge), Ds=(1, 1), val=[norm_rest])
    columns = {charge: np.array([REST])}

    O = Mpo(N)
    for n in O.sweep():
        transfer = _transfer_started(n, columns, remainders, Iind[n])
        if charge in columns and columns[charge][0] == REST:
            identity = (Iind[n], charge)
            from_rest = []  # (action, new, amplitudes of the terms)
            # terms that start at site n
            now = np.arange(first[n], first[n + 1])
            now = now[amps[now] != 0]
            for act, mask in remainders.split(nodes[now]):
                from_rest.append((act, remainders.nxt[nodes[now[mask]]], amps[now[mask]]))
            # terms that start later, but equal the remainder of a term that has already started, join its column
            new_nodes = [new for _, _, _, new, _ in transfer] + [new for _, new, _ in from_rest]
            if new_nodes:
                same = term_of_node[np.unique(np.concatenate(new_nodes))]
                same = same[same >= first[n + 1]]
                same = same[amps[same] != 0]
                if len(same) > 0:
                    from_rest.append((identity, nodes[same], amps[same]))
                    amps[same] = 0  # not in REST anymore
            # other terms that start later
            new_norm_rest = np.linalg.norm(amps[first[n + 1]:]).item()
            if new_norm_rest > 0:
                from_rest.append((identity, np.array([REST]), np.array([new_norm_rest])))
            # REST is the first column in its sector
            transfer += [(charge, act, np.zeros_like(new), new, amp / norm_rest) for act, new, amp in from_rest]
            norm_rest = new_norm_rest

        W, columns = _apply_transfer(J, transfer, local_ops)
        if n < O.last:
            W, S, V = svd_with_truncation(W, axes=((0, 1, 2), 3), sU=1, **opts_svd)
            norm = S.norm()
            if not norm > 0:
                return None
            W = norm * W  # J stays normalized
            J = (S / norm) @ V
            columns = {t: columns[t] for t in J.get_legs(axes=1).t}  # some charges might have been truncated
        O[n] = W.transpose(axes=(0, 1, 3, 2))
    return O


def _triangular_sum_of_terms(amplitudes, remainders, local_ops, Iind, opts_svd) -> MpsMpoOBC:
    r"""
    MPO of a sum of product operators in a block-triangular form; see ``triangular`` in :meth:`generate_mpo`.

    It differs from :meth:`_sum_of_terms` in that two states are kept outside of the SVD: ``REST``, where no operators have
    been applied yet, and the one where all operators have been applied (node 0). The former is the first row and column of J,
    with a single element equal to one. The latter does not appear in J, as the operators that follow are identities. Other
    rows and columns of J are for the terms that cross the bond.
    """
    config = local_ops.unique[0].config
    zero = local_ops.sym.zero()
    N = len(Iind)

    opts_svd = dict(opts_svd)
    if opts_svd.get('D_total') is not None:
        if opts_svd['D_total'] < 2:
            raise YastnError("generate_mpo: triangular=True requires D_total of at least 2.")
        opts_svd['D_total'] -= 2

    if amplitudes:
        # terms that cancel out up to rounding errors might be the only ones that cross some bond; tol would not remove them
        cutoff = 1e-13 * max(abs(amp) for amp in amplitudes.values())
        amplitudes = {node: amp for node, amp in amplitudes.items() if abs(amp) > cutoff}
    nodes, amps, first = _sort_terms(amplitudes, remainders, N)

    one = Tensor(config=config, s=(-1, 1), dtype='complex128' if np.iscomplexobj(amps) else config.default_dtype)
    one.set_block(ts=(zero, zero), Ds=(1, 1), val=[1.])
    J, columns = one, {zero: np.array([REST])}

    O = Mpo(N)
    for n in O.sweep():
        transfer = _transfer_started(n, columns, remainders, Iind[n])
        now = np.arange(first[n], first[n + 1])  # terms that start at site n
        for act, mask in remainders.split(nodes[now]):
            new = remainders.nxt[nodes[now[mask]]]
            transfer.append((zero, act, np.zeros_like(new), new, amps[now[mask]]))  # REST is the first column in its sector

        ended, crossing = [], []  # split the transfer into terms with no operators left, and those that cross the next bond
        for tl, act, old, new, amp in transfer:
            for part, mask in ((ended, new == 0), (crossing, new != 0)):
                if mask.any():
                    part.append((tl, act, old[mask], new[mask], None if amp is None else amp[mask]))
        #
        # Blocks of MPO tensor. Block-rows: 0 for rows of J (REST and crossing), 1 for all applied.
        # Block-columns: 0 for REST, 1 for crossing, 2 for all applied.
        identity = local_ops.dressed(Iind[n], zero).transpose(axes=(0, 1, 3, 2))
        empty = zeros(config=config, legs=[J.get_legs(axes=0), one.get_legs(axes=1)], dtype=J.yastn_dtype)
        blocks = {(0, 2): ncon([empty, identity], [[-0, 1], [1, -1, -2, -3]])}  # keeps legs consistent if there are no terms
        if ended:
            blocks[0, 2] = blocks[0, 2] + _apply_transfer(J, ended, local_ops)[0]
        if n > O.first:
            blocks[1, 2] = identity
        if n < O.last:
            rest = empty.copy()
            rest[zero + zero][0, 0] = 1
            blocks[0, 0] = ncon([rest, identity], [[-0, 1], [1, -1, -2, -3]])

        J_crossing = None
        if crossing:
            C, new_columns = _apply_transfer(J, crossing, local_ops)
            # the norm of identity is kept in MPO tensors, so that J has the coefficients of normalized operators
            norm = identity.norm().item()
            U, S, V = svd_with_truncation(C / norm, axes=((0, 1, 2), 3), sU=1, **opts_svd)
            if S.norm() > 0:
                blocks[0, 1] = norm * U
                J_crossing = S @ V
        O[n] = block(blocks, common_legs=(1, 2)).drop_leg_history().transpose(axes=(0, 1, 3, 2))

        J, columns = one, {zero: np.array([REST])}
        if J_crossing is not None:
            J = block({(0, 0): one, (1, 1): J_crossing}).drop_leg_history()
            for t in J_crossing.get_legs(axes=1).t:  # some charges might have been truncated
                columns[t] = np.append(columns[t], new_columns[t]) if t == zero else new_columns[t]
    return O
