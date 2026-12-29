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
""" Test yastn.ncon() """
import re
import signal
import warnings
import sys
from itertools import combinations
import numpy as np
import pytest
import yastn
from yastn.tensor._einsum import _meta_ncon

tol = 1e-12  # pylint: disable=invalid-name


def _plan(inds, swap, order):
    """Plan the network; order None means the default (ascending) order."""
    return _meta_ncon(tuple(tuple(i) for i in inds),
                      tuple(order) if order is not None else None,
                      tuple(tuple(s) for s in swap))


def _mini_tensors(config, mk, inds, charges):
    """Random tensors with legs matched per edge label; first occurrence gets a fresh Leg."""
    legobj = {}
    ts = []
    for ind in inds:
        ll = []
        for e in ind:
            if e not in legobj:
                legobj[e] = mk()
                ll.append(legobj[e])
            else:
                ll.append(legobj[e].conj())
        ts.append(yastn.rand(config=config, n=charges[len(ts)], legs=ll))
    return ts


def test_ncon_einsum_syntax(config_kwargs):
    # Create a set of U1-symmetric tensors
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg1 = yastn.Leg(config_U1, s=1, t=(1, 0), D=(1, 1))
    leg2 = yastn.Leg(config_U1, s=1, t=(1, 0), D=(2, 2))
    leg3 = yastn.Leg(config_U1, s=1, t=(1, 0), D=(3, 3))
    leg4 = yastn.Leg(config_U1, s=1, t=(1, 0), D=(4, 4))
    leg5 = yastn.Leg(config_U1, s=1, t=(1, 0), D=(20, 10))
    leg6 = yastn.Leg(config_U1, s=1, t=(1, 0), D=(30, 20))
    leg7 = yastn.Leg(config_U1, s=1, t=(1, 0), D=(10, 5))
    a = yastn.rand(config=config_U1, legs=[leg5.conj(), leg3, leg1.conj()], n=0)
    b = yastn.rand(config=config_U1, legs=[leg4, leg2, leg5], n=1)
    c = yastn.rand(config=config_U1, legs=[leg5, leg6, leg7, leg7.conj()], n=1)
    d = yastn.rand(config=config_U1, legs=[leg6, leg7, leg5.conj(), leg7.conj()], n=1)

    # Perform basic contraction of two tensors - equivalent to a single tensordot call
    #           _                 _                        _    _
    #  (-1) 1--|a|--0 (1) (1) 2--|b|--0 (-0) = (-1)    1--|a|--|b|--0    (-0)
    #  (-3) 2--|_|               |_|--1 (-2)   (-3) 3<-2--|_|  |_|--1->2 (-2)
    #
    # The uncontracted indices, labeled by negative integers, are ordered according in
    # descending fashion on resulting tensor
    e = yastn.ncon([a, b], [[1, -1, -3], [-0, -2, 1]])
    assert e.get_shape() == (8, 6, 4, 2)

    # The same can be obtained using einsum function, which tries to mimic the syntax of np.einsum
    e1 = yastn.einsum('xbd,acx->abcd', a, b)
    assert yastn.norm(e1 - e) < 1e-12

    # Network composed of several tensors can be contracted by a single ncon call,
    # including traces and conjugations
    #           _                 _                       _    _    __    __
    #  (-2) 1--|a|--0 (4) (4) 0--|c|--2 (1) = (-2) 2<-1--|a|--|c|--|d*|--|b*|--0->3 (-3)
    #  (-0) 2--|_|               |_|--3 (1)   (-0) 0<-2--|_|  |_|  |__|  |__|--1->1 (-1)
    #                             |
    #                             1 (3)
    #                             0 (3)
    #           __                |_
    #  (-3) 0--|b*|--2(5) (5) 2--|d*|--1 (2)
    #  (-1) 1--|__|              |__|--3 (2)
    #
    f = yastn.ncon([a, b.conj(), c, d.conj()],
                   [[4, -2, -0], [-3, -1, 5], [4, 3, 1, 1], [3, 2, 5, 2]])
    assert f.get_shape() == (2, 4, 6, 8)
    #
    # In yastn.einsum(subscripts, *operands, order=None)
    #
    # Order specifies the order of contraction.
    # Otherwise, the alphabetic order of contracted indices is used.
    # Spaces in subscripts are ignored
    f2 = yastn.einsum('nCA, DBo, nmkk, mlol -> ABCD', a, b.conj(), c, d.conj(), order='klmno')
    assert yastn.norm(f2 - f) < 1e-12
    #
    # yastn.ncon() also takes order argument to specify contraction order.
    # Otherwise, an ascending order of positive contracted indices is used.
    f3 = yastn.ncon([a, b.conj(), c, d.conj()],
                    [[1, -2, -0], [-3, -1, 2], [1, 3, 4, 4], [3, 5, 2, 5]],
                    order = [4, 5, 3, 1, 2])
    assert yastn.norm(f3 - f) < 1e-12


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_ncon_einsum_basic(config_kwargs, remove_blocks):
    """ tests of ncon executing a series of tensor contractions. """
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    a = yastn.rand(s=(1, 1, 1), D=(20, 3, 1), config=config_dense, dtype='complex128')
    b = yastn.rand(s=(1, 1, -1), D=(4, 2, 20), config=config_dense, dtype='complex128')
    c = yastn.rand(s=(-1, 1, 1, -1), D=(20, 30, 10, 10), config=config_dense, dtype='complex128')
    d = yastn.rand(s=(1, 1, 1, -1), D=(30, 10, 20, 10), config=config_dense, dtype='complex128')
    e = yastn.rand(s=(1, 1), D=(3, 1), config=config_dense, dtype='complex128')
    f = yastn.rand(s=(-1, -1), D=(2, 4), config=config_dense, dtype='complex128')
    g = yastn.rand(s=(1,), D=(5,), config=config_dense, dtype='complex128')
    h = yastn.rand(s=(-1,), D=(6,), config=config_dense, dtype='complex128')

    x = yastn.ncon([a, b], ((1, -1, -3), (-0, -2, 1)))
    assert x.get_shape() == (4, 3, 2, 1)
    x1 = yastn.einsum('abc,dea->dbec', a, b)
    assert yastn.norm(x - x1) < tol

    y = yastn.ncon([a, b.conj(), c, d.conj()], ((4, -2, -0), (-3, -1, 5), (4, 3, 1, 1), (3, 2, 5, 2)))
    assert y.get_shape() == (1, 2, 3, 4)
    y1 = yastn.einsum('abc, def, aghh, gifi -> cebd', a, b.conj(), c, d.conj(), order='higaf')
    assert yastn.norm(y - y1) < tol
    ny = np.einsum('abc,def,aghh,gifi->cebd', *(x.to_numpy() for x in (a, b.conj(), c, d.conj())), optimize=True)
    assert np.allclose(y.to_numpy(), ny, rtol=tol, atol=tol * yastn.norm(y).item())

    z1 = yastn.ncon([e, f.conj()], ((-2, -0), (-1, -3)))
    z2 = yastn.ncon([f.conj(), e], ((-1, -3), (-2, -0)))
    z3 = yastn.ncon([e, f], ((-2, -0), (-1, -3)))
    z4 = yastn.ncon([f.conj(), e.conj()], ((-1, -3), (-2, -0)))
    assert all(x.get_shape() == (1, 2, 3, 4) for x in (z1, z2, z3, z4))
    assert yastn.norm(z1 - z2) < tol  # == 0.0
    assert yastn.norm(z3 - z4.conj()) < tol  # == 0.0

    y1 = yastn.ncon([a.conj(), b, c.conj(), d, g.conj(), h],
                    ((4, -2, -0), (-3, -1, 5), (4, 3, 1, 1), (3, 2, 5, 2), (-4,), (-5,)))
    assert y1.get_shape() == (1, 2, 3, 4, 5, 6)

    y2 = yastn.ncon([a, g, a.conj()], ((1, 2, 3), (-0,), (1, 2, 3)))
    assert y2.get_shape() == (5,)

    y3 = yastn.ncon([a, g, a.conj(), b, a], [[1, 2, 3], [-4], [1, 2, 3], [-3, -1, 4], [4, -2, -0]])
    assert y3.get_shape() == (1, 2, 3, 4, 5)

    y4 = yastn.ncon([a, a.conj(), b, b.conj()], [[1, 2, 3], [1, 2, 3], [6, 5, 4], [6, 5, 4]])
    y5 = yastn.ncon([a, a.conj(), b, b.conj()], [[6, 5, 4], [6, 5, 4], [1, 3, 2], [1, 3, 2]])
    assert isinstance(y4.item(), complex)
    assert isinstance(y5.item(), complex)
    assert yastn.norm(y4 - y5) / yastn.norm(y4) < tol
    assert pytest.approx((a.norm().item() ** 2) * (b.norm().item() ** 2), rel=tol) == y4.item()
    #
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.rand(config=config_U1, s=[-1, 1, -1], n=0,
                  D=((20, 10), (3, 3), (1, 1)), t=((1, 0), (1, 0), (1, 0)))
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = yastn.rand(config=config_U1, s=[1, 1, 1], n=1,
                  D=((4, 4), (2, 2), (20, 10)), t=((1, 0), (1, 0), (1, 0)))
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)
    c = yastn.rand(config=config_U1, s=[1, 1, 1, -1], n=1,
                  D=((20, 10), (30, 20), (10, 5), (10, 5)), t=((1, 0), (1, 0), (1, 0), (1, 0)))
    c = c.remove_random_blocks(number=remove_blocks, keep_legs=True)
    d = yastn.rand(config=config_U1, s=[1, 1, -1, -1], n=0,
                  D=((30, 20), (10, 5), (20, 10), (10, 5)), t=((1, 0), (1, 0), (1, 0), (1, 0)))
    d = d.remove_random_blocks(number=remove_blocks, keep_legs=True)


    e = yastn.ncon([a, b], [[1, -1, -3], [-0, -2, 1]])
    assert e.get_shape() == (8, 6, 4, 2)
    e = yastn.ncon([b, a], [[-0, -1, 1], [1, -2, -3]])
    e1 = yastn.einsum('abc,cde', b, a)
    assert yastn.norm(e - e1) < tol
    assert e.get_shape() == (8, 4, 6, 2)

    f = yastn.ncon([a, b.conj(), c, d.conj()], [[4, -2, -0], [-3, -1, 5], [4, 3, 1, 1], [3, 2, 5, 2]])
    assert remove_blocks or f.get_shape() == (2, 4, 6, 8)  # remove_blocks can eliminate some leg charges in the outcome
    g = yastn.ncon([a, a.conj(), a.conj(), b.conj()], [[1, 2, 3], [1, 2, 3], [4, -2, -0], [-3, -1, 4]])
    assert g.get_shape() == (2, 4, 6, 8)

    a = 1j * yastn.ones(config=config_dense, s=(1, 1, -1, -1), D=(1, 1, 1, 1))
    assert abs(yastn.ncon([a.conj()], [(1, 2, 2, 1)]).item() + 1j) < tol
    assert abs(yastn.ncon([a.conj()], [(1, -1, -0, 1)]).item() + 1j) < tol
    assert abs(yastn.ncon([a.conj()], [(-0, -1, -2, -3)]).item() + 1j) < tol
    assert abs(yastn.ncon([a], [(1, 2, 2, 1)]).item() - 1j) < tol

    # test order
    inds1 = ((4, -2, -0), (-3, -1, 5), (4, 3, 1, 1), (3, 2, 5, 2))
    inds2 = ((11, -4, -1), (-6, -3, 2), (11, 3, 8, 8), (3, 1, 2, 1))
    order2 = (8, 1, 3, 11, 2)
    ins1 = yastn.tensor._einsum._meta_ncon(inds1, None, ())
    ins2 = yastn.tensor._einsum._meta_ncon(inds2, order2, ())
    assert ins1 == ins2


def test_ncon_einsum_exceptions(config_kwargs):
    """ exceptions raised for inconsistent specification of the contraction in ncon and einsum. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    t, D = (0, 1), (2, 3)
    a = yastn.rand(config=config_U1, s=[-1, 1, -1], n=0,
                  t=(t, t, t), D=(D, D, D))
    #
    # syntax of einsum
    with pytest.raises(yastn.YastnError,
                       match="The first argument should be a string."):
        yastn.einsum(a, a, order='alphabetic')
    with pytest.raises(yastn.YastnError,
                       match="Subscript should have at most one separator ->"):
        yastn.einsum('xkl, xmn-> klmm -> kl', a, a)
    for subscripts in ('xy;, xyn -> ;n', '-;k, -;l -> kl', 'klm, *kln -> mn'):
        with pytest.raises(yastn.YastnError,
                           match="Only alphabetic characters can be used to index legs."):
            yastn.einsum(subscripts, a, a)
    #
    # syntax of ncon
    with pytest.raises(yastn.YastnError,
                       match="Ncon requires indices to be between -256 and 256."):
        yastn.ncon([a], [(-555, -542, -0)])
    #
    # consistency of the specification; indices are shown as provided by the user
    network = [(1, 2, -0), (1, 2, -1)]
    for message, inds, kwargs in (
            ("Got 2 tensors, but indices for 1.", [(1, 2, 3)], {}),
            ("Tensor 1 has 3 legs, but 2 indices were provided.", [(1, 2, -1), (1, 2)], {}),
            ("Index 2 appears only once, so it cannot be contracted; mark it as outgoing.", [(1, 2, -1), (1, 3, -2)], {}),
            ("Index 1 labels 3 legs; a contracted index should label exactly two.", [(1, 2, -1), (1, 1, -2)], {}),
            ("Index 1 labels 4 legs; a contracted index should label exactly two.", [(1, 1, -0), (1, 1, -1)], {}),
            ("Outgoing index -1 labels more than one leg.", [(1, 2, -1), (1, 2, -1)], {}),
            ("order: index 2 is repeated.", network, {'order': [1, 2, 2]}),
            ("order should list all contracted indices, and only them; missing: 2.", network, {'order': [1]}),
            ("order should list all contracted indices, and only them; not contracted: -1.", network, {'order': [1, 2, -1]}),
            ("order should list all contracted indices, and only them; missing: 2; not contracted: 4.",
             network, {'order': [1, 4]}),
            ("swap: index 7 does not label any leg.", network, {'swap': [(1, 7)]}),
            ("swap should consist of pairs of indices; got (1, 2, -1).", network, {'swap': [(1, 2, -1)]}),
            ("charge_swap: index 7 does not label any leg.", network, {'charge_swap': [(7, (1,))]}),
            ("charge_swap should consist of pairs (index, charge)", network, {'charge_swap': [(1,)]}),
            ("charge_swap should consist of pairs (index, charge)", network, {'charge_swap': [(1, 1)]})):
        with pytest.raises(yastn.YastnError, match=re.escape(message)):
            yastn.ncon([a, a.conj()], inds, **kwargs)
    subs = 'klm, kln -> mn'
    for message, subscripts, kwargs in (
            ("Got 2 tensors, but indices for 1.", 'klm -> klm', {}),
            ("Tensor 1 has 3 legs, but 2 indices were provided.", 'klm, kl -> m', {}),
            ("Index 'n' appears only once, so it cannot be contracted; mark it as outgoing.", 'klm, kln -> m', {}),
            ("Index 'm' appears only once, so it cannot be contracted; mark it as outgoing.", 'klm, kln ->', {}),
            ("Index 'k' labels 4 legs; a contracted index should label exactly two.", 'kkm, kkn -> mn', {}),
            ("Outgoing index 'k' labels more than one leg.", 'klm, kln -> kmn', {}),
            ("Outgoing index 'm' is repeated.", 'klm, klm -> mm', {}),
            ("Outgoing index 'x' does not label any leg.", 'klm, kln -> mnx', {}),
            ("Outgoing index 'x' does not label any leg.", 'klm, kln -> xmn', {}),
            ("Outgoing index 'x' does not label any leg.", 'klm, klm -> x', {}),
            ("order: index 'l' is repeated.", subs, {'order': 'kll'}),
            ("order should list all contracted indices, and only them; missing: 'l'.", subs, {'order': 'k'}),
            ("order should list all contracted indices, and only them; not contracted: 'm', 'x'.", subs, {'order': 'klmx'}),
            ("swap: index 'x' does not label any leg.", subs, {'swap': 'kl, kx'}),
            ("swap should consist of pairs of indices; got 'klm'.", subs, {'swap': 'klm'}),
            ("charge_swap: index 'x' does not label any leg.", subs, {'charge_swap': [('x', (1,))]}),
            ("charge_swap should consist of pairs (index, charge)", subs, {'charge_swap': [('k',)]})):
        with pytest.raises(yastn.YastnError, match=re.escape(message)):
            yastn.einsum(subscripts, a, a.conj(), **kwargs)
    #
    # a single tensor with an empty output
    with pytest.raises(yastn.YastnError, match="Index 'k' appears only once"):
        yastn.einsum('klm ->', a)
    #
    # arguments after inds are keyword-only
    with pytest.raises(TypeError):
        yastn.ncon([a, a.conj()], network, (1, 2))


def test_ncon_trace_swap_value(config_kwargs):
    r"""Swapped traces, one pair and several, against explicit swapped traces; no gadget."""
    config_Z2 = yastn.make_config(sym='Z2', fermionic=True, **config_kwargs)
    l = yastn.Leg(config_Z2, s=1, t=(0, 1), D=(1, 1))
    lc = l.conj()
    B = yastn.rand(config=config_Z2, n=1, legs=[l])
    C = yastn.rand(config=config_Z2, n=1, legs=[lc])
    D = yastn.rand(config=config_Z2, n=1, legs=[l])
    E = yastn.rand(config=config_Z2, n=1, legs=[lc])
    bc = yastn.tensordot(B, C, axes=(0, 0)).item()
    de = yastn.tensordot(D, E, axes=(0, 0)).item()

    # one traced pair, the trace row is the coboundary of {B}
    A = yastn.rand(config=config_Z2, n=0, legs=[l, lc])
    inds, swap = ((1, 1), (2,), (2,)), ((1, 2),)
    assert not any(c[0].endswith('_psplit') for c in _plan(inds, swap, None))
    x = yastn.ncon([A, B, C], inds, swap=swap)
    ref = yastn.trace(A.swap_gate(axes=(0, 1)), axes=(0, 1)).item() * bc
    assert abs(x.item() - ref) < tol

    # two traced pairs, both rows coboundaries
    A = yastn.rand(config=config_Z2, n=0, legs=[l, lc, l, lc])
    inds, swap = ((1, 1, 2, 2), (3,), (3,), (4,), (4,)), ((1, 3), (2, 4))
    assert not any(c[0].endswith('_psplit') for c in _plan(inds, swap, None))
    x = yastn.ncon([A, B, C, D, E], inds, swap=swap)
    ref = A.swap_gate(axes=(0, 1)).swap_gate(axes=(2, 3))
    ref = yastn.trace(yastn.trace(ref, axes=(0, 1)), axes=(0, 1)).item() * bc * de
    assert abs(x.item() - ref) < tol


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_ncon_einsum_swaps(config_kwargs, remove_blocks):
    """ tests of ncon executing a series of tensor contractions. """
    # Removed blocks can make the reference exactly zero; accept exact equality.
    config_Z2 = yastn.make_config(sym='Z2', fermionic=True, **config_kwargs)
    l = yastn.Leg(config_Z2, s=1, t=(0, 1), D=(1, 1))
    lc = l.conj()
    #
    # first diagram
    a = yastn.rand(config=config_Z2, legs=[l, lc])
    b = yastn.rand(config=config_Z2, legs=[l, lc])
    #
    x = yastn.ncon([a, b], ((1, 2), (2, 1)), swap=[(1, 2)])
    y = yastn.einsum('ab,ba', a, b, swap='ab')
    #
    r = a.swap_gate(axes=(0, 1))
    r = yastn.tensordot(r, b, axes=((0, 1), (1, 0)))
    #
    assert (x - r).norm() <= tol * r.norm()
    assert (y - r).norm() <= tol * r.norm()
    #
    # second diagram
    a = yastn.rand(config=config_Z2, legs=[l, l, lc, l, lc])
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = yastn.rand(config=config_Z2, legs=[l, lc, l])
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)
    c = yastn.rand(config=config_Z2, legs=[l, lc, l])
    c = c.remove_random_blocks(number=remove_blocks, keep_legs=True)

    #
    x = yastn.ncon([a, b, c, c], ((1, 4, 2, -0, 1), (2, 3, -1), (3, 4, -2), (-3, -4, -5)), swap=((-0, 3), (-1, -2), (-3, -5), (-4, -2), (-4, -5)))
    y = yastn.einsum('adbAa,bcB,cdC,DEF->ABCDEF', a, b, c, c, swap='Ac,BC,CE,DF,EF')
    #
    # reference
    r = yastn.trace(a, axes=(0, 4))
    r = yastn.tensordot(r, b, axes=(1, 0))
    r = r.swap_gate(axes=(1, 2))
    r = yastn.tensordot(r, c, axes=((2, 0), (0, 1)))
    r = r.swap_gate(axes=(1, 2))
    e = c.swap_gate(axes=(0, 2)).swap_gate(axes=(1, 2))
    r = yastn.tensordot(r, e, axes=((), ()))
    r = r.swap_gate(axes=(2, 4))
    #
    assert (x - r).norm() <= tol * r.norm()
    assert (y - r).norm() <= tol * r.norm()
    #
    # third diagram to test different contraction orders
    a = yastn.rand(config=config_Z2, n=1, legs=[l, l, l, l])
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = yastn.rand(config=config_Z2, n=1, legs=[l, l, l, l, lc])
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)
    c = yastn.rand(config=config_Z2, n=1, legs=[l, l, lc, lc])
    c = c.remove_random_blocks(number=remove_blocks, keep_legs=True)
    d = yastn.rand(config=config_Z2, n=1, legs=[l, lc, lc, lc, lc])
    d = d.remove_random_blocks(number=remove_blocks, keep_legs=True)
    e = yastn.rand(config=config_Z2, n=1, legs=[l, lc, lc, lc])
    e = e.remove_random_blocks(number=remove_blocks, keep_legs=True)
    f = yastn.rand(config=config_Z2, n=1, legs=[lc, lc])
    f = f.remove_random_blocks(number=remove_blocks, keep_legs=True)
    #
    # reference
    r = yastn.tensordot(a, b, axes=(0, 4))
    r = r.swap_gate(axes=(0, (4, 5, 6), 1, 6))
    r = yastn.tensordot(r, c, axes=((0, 3), (2, 3)))
    r = r.swap_gate(axes=((0, 2, 3), 6))
    r = yastn.tensordot(r, d, axes=((0, 2, 3, 5), (1, 3, 2, 4)))
    r = yastn.tensordot(r, e, axes=((1, 2, 3), (1, 2, 3)))
    r = yastn.tensordot(r, f, axes=((0, 1), (0, 1)))
    #
    for order in [None,
                  (2, 4, 7, 1, 3, 5, 6, 11, 8, 9, 10, 12),
                  (6, 5, 8, 10, 9, 7, 3, 2, 1, 4, 11, 12),
                  (12, 10, 1, 7, 9, 3, 6, 8, 11, 2, 5, 4),
                  (12, 11, 6, 5, 1, 4, 10, 8, 3, 7, 9, 2)]:
        x = yastn.ncon([a, b, c, d, e, f], ((1, 2, 4, 11), (3, 5, 6, 8, 1), (7, 9, 2, 3), (10, 4, 6, 5, 7), (12, 8, 9, 10), (11, 12)),
                       swap=((2, 8), (2, 5), (2, 6), (4, 8), (9, 6), (9, 5), (4, 9)), order=order)
        assert (x - r).norm() <= tol * r.norm()

    for order in [None, 'bdgacefkhijl']:
        y = yastn.einsum('abdk,cefha,gibc,jdfeg,lhij,kl', a, b, c, d, e, f,
                         swap='bh,be,bf,dh,ei,fi,di', order=order)
        assert (y - r).norm() <= tol * r.norm()


# A small network whose swaps no drawing of the network produces, kept to exercise the parity
# gadget and the warning it raises.  Edge 5 lies on the cycle C-5-D-6, so a closed curve crossing
# it must cross edge 6 as well: swap (1, 5) alone is not the crossing set of any picture.  The
# smallest drawable sets containing (1, 5) hold three crossings, e.g. ((1, 3), (1, 5), (1, 6)), and
# all 720 orders resolve those by jump moves -- as they do every set read off a drawing.
_IND_CYCLE = ((1, 2, 3), (1, 2, 4), (3, 5, 6), (4, 5, 6))
_SWAP_CYCLE = ((1, 5),)
_FORCED_CYCLE = (1, 2, 3, 4, 5, 6)  # contracts A,B over edges 1 and 2 first -> one gadget
_CLEAN_CYCLE = (3, 4, 5, 6, 1, 2)   # swap (1, 5) only becomes same-tensor at the end -> no gadget


def test_ncon_gadget_and_warning(config_kwargs):
    """The unresolvable step uses exactly one gadget and warns; an order that avoids it is silent."""
    config_Z2 = yastn.make_config(sym='Z2', fermionic=True, **config_kwargs)
    mk = lambda: yastn.Leg(config_Z2, s=1, t=(0, 1), D=(1, 1))
    _meta_ncon.cache_clear()  # the plan is cached, and so is its warning
    with pytest.warns(UserWarning, match="cannot be removed by jump moves"):
        p_forced = _plan(_IND_CYCLE, _SWAP_CYCLE, _FORCED_CYCLE)
    gadgets = [c for c in p_forced if c[0].endswith('_psplit')]
    assert len(gadgets) == 1
    assert gadgets[0][0] == 'tensordot_psplit'  # one step needs a gadget
    assert len(gadgets[0][4]) == 1              # exactly one recorded axis
    with warnings.catch_warnings():             # the order that needs no gadget stays silent
        warnings.simplefilter("error")
        p_clean = _plan(_IND_CYCLE, _SWAP_CYCLE, _CLEAN_CYCLE)
    assert not any(c[0].endswith('_psplit') for c in p_clean)
    patterns = ((1, 1, 1, 1), (1, 1, 0, 0), (0, 0, 1, 1), (1, 0, 1, 0), (0, 1, 0, 1))
    for charges in patterns:
        ts = _mini_tensors(config_Z2, mk, _IND_CYCLE, charges)
        x = yastn.ncon(ts, _IND_CYCLE, swap=_SWAP_CYCLE, order=_FORCED_CYCLE)
        ref = yastn.ncon(ts, _IND_CYCLE, swap=_SWAP_CYCLE, order=_CLEAN_CYCLE)
        # agreement with the gadget-free order is the reference
        assert abs(x.item() - ref.item()) < tol * max(abs(ref.item()), 1)


@pytest.mark.parametrize('fermionic', [(False, True), True])
def test_ncon_gadget_product_symmetry(config_kwargs, fermionic):
    """The same gadget step with a product symmetry; one or two fermionic charge components."""
    config = yastn.make_config(sym='U1xU1', fermionic=fermionic, **config_kwargs)
    tt = tuple((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1))
    mk = lambda: yastn.Leg(config, s=1, t=tt, D=(1,) * len(tt))
    for _ in range(3):  # same plans as in test_ncon_gadget_and_warning
        ts = _mini_tensors(config, mk, _IND_CYCLE, [(0, 0)] * 4)
        x = yastn.ncon(ts, _IND_CYCLE, swap=_SWAP_CYCLE, order=_FORCED_CYCLE)
        ref = yastn.ncon(ts, _IND_CYCLE, swap=_SWAP_CYCLE, order=_CLEAN_CYCLE)
        assert abs(x.item() - ref.item()) < tol * max(abs(ref.item()), 1)


@pytest.mark.parametrize('fermionic', [False, (False, False)])
def test_ncon_swap_not_fermionic(config_kwargs, fermionic):
    """Without fermionic charges swap has no effect: no gadget and no warning, but its indices are still checked."""
    config = yastn.make_config(sym='U1xU1', fermionic=fermionic, **config_kwargs)
    tt = tuple((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1))
    mk = lambda: yastn.Leg(config, s=1, t=tt, D=(1,) * len(tt))
    ts = _mini_tensors(config, mk, _IND_CYCLE, [(0, 0)] * 4)
    ref = yastn.ncon(ts, _IND_CYCLE, order=_FORCED_CYCLE)
    _meta_ncon.cache_clear()  # the plan is cached, and so is its warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = yastn.ncon(ts, _IND_CYCLE, swap=_SWAP_CYCLE, order=_FORCED_CYCLE)  # a gadget for fermions
        y = yastn.einsum('abc,abd,cef,def', *ts, swap='ae', order='abcdef')
        # norm of a single tensor
        z = yastn.ncon([ts[0], ts[0].conj()], [(1, 2, 3), (1, 2, 3)], swap=[(1, 2), (1, 3)])
    assert abs(x.item() - ref.item()) < tol * max(abs(ref.item()), 1)
    assert abs(y.item() - ref.item()) < tol * max(abs(ref.item()), 1)
    assert abs(z.item() - ts[0].norm().item() ** 2) < tol * max(abs(z.item()), 1)

    with pytest.raises(yastn.YastnError, match="swap: index 7 does not label any leg."):
        yastn.ncon(ts, _IND_CYCLE, swap=[(1, 7)])
    with pytest.raises(yastn.YastnError, match="swap should consist of pairs of indices"):
        yastn.ncon(ts, _IND_CYCLE, swap=[(1, 2, 3)])


# Typical fermionic diagrams, with the swaps their picture shows.  Each is drawable, so jump moves
# alone resolve them and the value cannot depend on the contraction order.
_DIAGRAMS = [
    # a string from the first tensor to the last, running under the chain and crossing the
    # physical legs on the way -- the Jordan-Wigner string of a hopping term
    ("string over a chain", ((-0, 1, 4), (1, 2, -1), (2, 3, -2), (3, -3, 4)), ((4, -1), (4, -2)),
     [(1, 2, 3, 4), (4, 3, 2, 1), (2, 4, 1, 3)], (0, 0, 0, 1)),
    # the traced loop of the first tensor drawn around the last one, so it crosses everything
    # attached to it: the line 3 and the open leg -1
    ("loop around a tensor", ((1, 1, 2), (2, 3, -0), (3, -1)), ((1, 3), (1, -1)),
     [(1, 2, 3), (3, 2, 1), (2, 1, 3)], (0, 0, 1)),
    # two tensors joined by two bonds, with bond 1 routed around the second tensor: on the way it
    # crosses bond 2 and that tensor's open leg
    ("bond around a tensor", ((1, 2, -0), (1, 2, -1)), ((1, 2), (1, -1)),
     [(1, 2), (2, 1)], (1, 0)),
    # scalar; the swaps change its value only for tensors with odd charges
    ("network without open legs", ((9, 1, 2, 3), (9, 2, 3), (1, 4, 5, 8), (7, 8), (4, 6), (5, 6, 7)),
     ((9, 4), (9, 5), (2, 8), (3, 8)),
     [(9, 2, 3, 1, 4, 5, 6, 7, 8), (4, 5, 6, 7, 8, 9, 2, 3, 1), (8, 1, 6, 4, 5, 7, 9, 2, 3)], (0, 1, 0, 1, 0, 0)),
]


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_ncon_order_independence(config_kwargs, remove_blocks):
    """Typical diagrams: the value does not depend on the order, and no step needs a gadget."""
    config_Z2 = yastn.make_config(sym='Z2', fermionic=True, **config_kwargs)
    mk = lambda: yastn.Leg(config_Z2, s=1, t=(0, 1), D=(1, 2))
    for name, inds, swap, orders, charges in _DIAGRAMS:
        ts = _mini_tensors(config_Z2, mk, inds, charges)
        ts = [x.remove_random_blocks(number=remove_blocks, keep_legs=True) for x in ts]
        vals = []
        for order in orders:
            assert not any(c[0].endswith('_psplit') for c in _plan(inds, swap, order)), name
            vals.append(yastn.ncon(ts, inds, swap=swap, order=order))
        ref = vals[0]
        den = max(float(ref.norm().item()), 1.0)
        for v in vals[1:]:
            assert (v - ref).norm().item() < tol * den, name


def test_ncon_no_hang_regression(config_kwargs):
    """A trace pair with a bad swap against an open leg used to hang the old planner forever."""
    if sys.platform == 'win32':
        pytest.skip('signal.alarm is not supported on Windows')
    config_Z2 = yastn.make_config(sym='Z2', fermionic=True, **config_kwargs)
    mk = lambda: yastn.Leg(config_Z2, s=1, t=(0, 1), D=(1, 1))
    inds = [(-1, 2, 1), (1, 3), (4, 4), (5, 2, 0), (3, 6, 6, 5)]
    swap = [(5, 1), (6, 0), (3, 1), (6, 1), (0, 4), (-1, 4), (2, 6)]  # a drawable set
    ts = _mini_tensors(config_Z2, mk, inds, (0, 1, 0, 1, 0))
    inds = [tuple(x) for x in inds]
    order_hang = (4, 3, 1, 2, 5, 6)
    order_plain = (1, 2, 3, 4, 5, 6)

    class _Timeout(Exception):
        pass

    def _alarm(*a):
        raise _Timeout()

    old = signal.signal(signal.SIGALRM, _alarm)
    try:
        signal.alarm(30)
        try:
            _plan(inds, swap, order_hang)
        finally:
            signal.alarm(0)
    finally:
        signal.signal(signal.SIGALRM, old)

    va = yastn.ncon(ts, inds, swap=swap, order=order_hang)
    vb = yastn.ncon(ts, inds, swap=swap, order=order_plain)
    assert (va - vb).norm().item() < 1e-10 * max(float(va.norm().item()), 1e-30)


def _assert_ncon_equals_dense(config, inds, swap, order, charges, legs):
    """
    Compare ncon of random tensors with np.einsum, for a symmetry with a single fermionic charge.

    In np.einsum, each swap is an extra matrix with -1 for two odd charges.  legs = {label: Leg with s=1}.
    """
    ts, args, seen = [], [], set()
    for ind, n in zip(inds, charges):
        ll = [legs[i].conj() if i in seen or i in ind[:k] else legs[i] for k, i in enumerate(ind)]
        seen.update(ind)
        ts.append(yastn.rand(config=config, n=n, legs=ll))
        args += [ts[-1].to_numpy(legs=dict(enumerate(ll))), [i % 52 for i in ind]]  # np.einsum takes labels 0, ..., 51
    odd = {i: np.repeat([t[0] % 2 for t in leg.t], leg.D) for i, leg in legs.items()}
    for i, j in swap:
        args += [1 - 2 * np.outer(odd[i], odd[j]), [i % 52, j % 52]]
    out = sorted((i for i in legs if i <= 0), reverse=True)
    ref = np.einsum(*args, [i % 52 for i in out], optimize=True)
    r = yastn.ncon(ts, inds, swap=swap, order=order)
    assert r.is_consistent()
    r = r.to_numpy(legs={n: legs[i] for n, i in enumerate(out)}) if out else r.item()
    assert np.max(abs(r - ref)) < tol * max(1, np.max(abs(ref))), (inds, swap, order, charges)


def _random_network(rng, ntensors=4, nbonds=9):
    """
    Random network with swaps and order of contraction, which often needs parity gadgets.

    A bond crossing a random subset of legs is likely to need a gadget if the network has many loops,
    so there are more bonds than tensors.  Half of the orders keep together bonds between the same tensors,
    as a single step with a few gadgets has to contract a few bonds.
    """
    inds = [[] for _ in range(ntensors)]
    for bond in range(1, nbonds + 1):
        for n in rng.integers(ntensors, size=2):  # n can repeat, which gives a trace
            inds[n].append(bond)
    inds[rng.integers(ntensors)].append(0)
    inds = [tuple(int(i) for i in rng.permutation(ind)) for ind in inds if ind]
    density = rng.choice([0.1, 0.5])
    swap = [pair for pair in combinations(range(nbonds + 1), 2) if rng.random() < density]
    order = [int(i) for i in rng.permutation(nbonds) + 1]
    if rng.random() < 0.5:
        order = sorted(order, key=lambda i: [i in ind for ind in inds])
    return inds, swap, order


@pytest.mark.filterwarnings("ignore:ncon. .* cannot be removed by jump moves")
def test_ncon_swaps_vs_dense(config_kwargs):
    """
    Networks with random swaps agree with dense np.einsum.

    Planning is much cheaper than contracting: plan many networks, and contract a few for each kind of step.
    """
    config_Z2 = yastn.make_config(sym='Z2', fermionic=True, **config_kwargs)
    rng = np.random.default_rng(seed=0)  # the same networks in each run
    # jump moves; steps with one gadget; steps with two or more gadgets
    counts = {'parity_sign': 0, ('tensordot_psplit', 1): 0, ('tensordot_psplit', 2): 0,
              ('trace_psplit', 1): 0, ('trace_psplit', 2): 0}
    for _ in range(5000):  # ~500 are enough
        inds, swap, order = _random_network(rng)
        kinds = {(c[0], min(len(c[-1]), 2)) if c[0].endswith('_psplit') else c[0] for c in _plan(inds, swap, order)}
        kinds = kinds & set(counts)
        if all(counts[kind] >= 10 for kind in kinds):
            continue
        for kind in kinds:
            counts[kind] += 1
        legs = {}
        for i in range(10):  # some legs have only even or only odd charges
            t = [(0, 1), (0,), (1,)][rng.choice(3, p=[0.8, 0.1, 0.1])]
            legs[i] = yastn.Leg(config_Z2, s=1, t=t, D=[1 + x for x in t])
        _assert_ncon_equals_dense(config_Z2, inds, swap, order, rng.integers(2, size=len(inds)).tolist(), legs)
        if min(counts.values()) >= 10:
            break
    assert min(counts.values()) >= 10, counts


@pytest.mark.filterwarnings("ignore:ncon. .* cannot be removed by jump moves")
def test_ncon_gadget_with_two_swaps(config_kwargs):
    """ Bond 3 needs a gadget which is crossed by legs 0 and 1, and is moved by the later trace of bond 4. """
    config_Z2 = yastn.make_config(sym='Z2', fermionic=True, **config_kwargs)
    inds, swap, order = [(2, 0), (3, 4, 4, 5, 3), (2,), (1, 5, 1)], [(0, 3), (1, 3)], (1, 3, 2, 4, 5)
    legs = {i: yastn.Leg(config_Z2, s=1, t=(0, 1), D=(1, 2)) for i in range(6)}
    for charges in ((0, 0, 0, 0), (1, 0, 1, 0), (0, 1, 0, 1)):
        _assert_ncon_equals_dense(config_Z2, inds, swap, order, charges, legs)
    #
    # no charges on the bond with a gadget
    legs[3] = yastn.Leg(config_Z2, s=1, t=(), D=())
    _assert_ncon_equals_dense(config_Z2, inds, swap, order, (0, 0, 0, 0), legs)


def test_ncon_gadget_autograd(config_kwargs):
    """Gradients through the gadget path must equal gradients through a gadget-free order."""
    if config_kwargs['backend'] != 'torch':
        pytest.skip('requires torch backend')
    import torch  # pylint: disable=import-outside-toplevel
    config_Z2 = yastn.make_config(sym='Z2', fermionic=True, **config_kwargs)
    mk = lambda: yastn.Leg(config_Z2, s=1, t=(0, 1), D=(1, 1))

    def grads(order, ts):
        cts = [t.clone() for t in ts]
        cts[0].requires_grad_()
        x = yastn.ncon(cts, _IND_CYCLE, swap=_SWAP_CYCLE, order=order)
        loss = abs(x) ** 2
        loss.to_number().backward()
        return cts[0].grad()

    for _ in range(2):
        ts = _mini_tensors(config_Z2, mk, _IND_CYCLE, (1, 1, 1, 1))
        g_forced = grads(_FORCED_CYCLE, ts)
        g_clean = grads(_CLEAN_CYCLE, ts)
        assert torch.isfinite(g_forced.data).all().item()
        assert torch.isfinite(g_clean.data).all().item()
        assert (g_forced - g_clean).norm().item() <= 1e-8 * max(g_clean.norm().item(), 1e-30)


# ------------------------------------------------------------------ #
#  FLOP tracing (yastn.trace_flops): metadata-only, no_fusion path    #
# ------------------------------------------------------------------ #
# FLOP tracing forces the 'no_fusion' tensordot path, which decomposes a
# contraction into the minimal set of block GEMMs and therefore counts the
# minimal number of FLOPs. The tests below fix tensordot_policy='no_fusion'
# so the traced result can be compared against a real (data-carrying) run.


def _nf_kwargs(config_kwargs):
    """config_kwargs pinned to the no_fusion tensordot path (see note above)."""
    if config_kwargs['backend'] == 'torch_cutensor':
        pytest.skip("FLOP tracing tests target the no_fusion path; "
                    "the torch_cutensor backend routes tensordot to cuTENSOR.")
    return {**config_kwargs, 'tensordot_policy': 'no_fusion'}


def test_flop_tracing_tensordot(config_kwargs):
    """ Single tensordot traced in metadata-only mode: analytic FLOP counts for dense and
    U1, invariant under lazy_threshold, with an empty output carrying the correct struct. """
    kw = _nf_kwargs(config_kwargs)

    # --- dense (sym='none'): a single GEMM (m,k).(k,n) ---
    # real: gemm = 2*m*n*k, sum = m*n;  complex: gemm = 8*m*n*k, sum = 2*m*n
    config_dense = yastn.make_config(sym='none', **kw)
    m, k, n = 5, 7, 4
    for dtype, cplx in [('float64', False), ('complex128', True)]:
        a = yastn.rand(config=config_dense, dtype=dtype,
                       legs=[yastn.Leg(config_dense, s=1, D=(m,)), yastn.Leg(config_dense, s=-1, D=(k,))])
        b = yastn.rand(config=config_dense, dtype=dtype,
                       legs=[yastn.Leg(config_dense, s=1, D=(k,)), yastn.Leg(config_dense, s=-1, D=(n,))])
        exp_gemm = (8 if cplx else 2) * m * n * k
        exp_sum = (2 if cplx else 1) * m * n
        for lazy in (0, 1.0):
            ref = yastn.tensordot(a, b, axes=(1, 0), lazy_threshold=lazy)
            with yastn.trace_flops() as tr:
                out = yastn.tensordot(a, b, axes=(1, 0), lazy_threshold=lazy)
            assert (tr.gemm, tr.sum, tr.total) == (exp_gemm, exp_sum, exp_gemm + exp_sum)
            assert out.struct == ref.struct
            assert out.config.backend.get_size(out.data) == 0

    # --- U1: one block GEMM per matching charge sector ---
    # a=[la, lc*], b=[lc, lb], contract lc. Matching sectors give (M, K, N):
    #   charge -1: (2, 3, 2);   charge 0: (3, 2, 4);   charge 1: (4, 5, 3)
    config_U1 = yastn.make_config(sym='U1', **kw)
    la = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(2, 3, 4))
    lc = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(3, 2, 5))
    lb = yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 4, 3))
    a = yastn.rand(config=config_U1, legs=[la, lc.conj()])
    b = yastn.rand(config=config_U1, legs=[lc, lb])
    exp_gemm = 2 * (2 * 3 * 2 + 3 * 2 * 4 + 4 * 5 * 3)  # = 192
    exp_sum = (2 * 2 + 3 * 4 + 4 * 3)                   # = 28
    for lazy in (0, 1.0):
        ref = yastn.tensordot(a, b, axes=(1, 0), lazy_threshold=lazy)
        with yastn.trace_flops() as tr:
            out = yastn.tensordot(a, b, axes=(1, 0), lazy_threshold=lazy)
        assert (tr.gemm, tr.sum) == (exp_gemm, exp_sum)  # FLOPs invariant under lazy_threshold
        assert out.struct == ref.struct
        assert out.config.backend.get_size(out.data) == 0


def test_flop_tracing_lazy_vs_nonlazy(config_kwargs):
    """ Outer-product-like U1 tensordot where lazy_threshold changes the output structure:
    the traced FLOP count is identical, but the lazy output (only produced blocks) is
    strictly smaller than the non-lazy output (all symmetry-allowed blocks, incl. zeros). """
    kw = _nf_kwargs(config_kwargs)
    config_U1 = yastn.make_config(sym='U1', **kw)
    t = (-1, 0, 1)
    lx = yastn.Leg(config_U1, s=1, t=(0,), D=(1,))  # trivial contracted leg -> outer-product-like
    free = lambda: yastn.Leg(config_U1, s=1, t=t, D=(2, 2, 2))
    a = yastn.rand(config=config_U1, legs=[free(), free(), lx.conj()])  # (la, lb, x)
    b = yastn.rand(config=config_U1, legs=[lx, free(), free()])         # (x, lc, ld)

    flops, ref_sizes = {}, {}
    for lazy in (0, 1.0):
        ref = yastn.tensordot(a, b, axes=(2, 0), lazy_threshold=lazy)
        with yastn.trace_flops() as tr:
            out = yastn.tensordot(a, b, axes=(2, 0), lazy_threshold=lazy)
        assert out.struct == ref.struct
        assert out.config.backend.get_size(out.data) == 0
        flops[lazy] = (tr.gemm, tr.sum)
        ref_sizes[lazy] = ref.config.backend.get_size(ref.data)
    # FLOPs are the same set of block GEMMs regardless of how the output is stored ...
    assert flops[0] == flops[1.0]
    # ... but lazy keeps only the produced blocks, so its output is strictly smaller.
    assert ref_sizes[1.0] < ref_sizes[0]


@pytest.mark.parametrize('dtypes', [('float64', 'complex128'), ('complex128', 'float64'), ('complex128', 'complex128')])
def test_flop_tracing_mixed_dtypes(config_kwargs, dtypes):
    """ Contraction is complex if any of the tensors is complex; the traced result has the dtype of the actual one. """
    config_U1 = yastn.make_config(sym='U1', **_nf_kwargs(config_kwargs))
    l = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    a, b = (yastn.rand(config=config_U1, legs=[l, l.conj()], dtype=dtype) for dtype in dtypes)
    d = yastn.rand(config=config_U1, legs=l, isdiag=True, dtype=dtypes[1])
    with yastn.trace_flops() as tr:
        ab, abb, ad = a @ b, a @ b @ b, a @ d
    assert ab.yastn_dtype == abb.yastn_dtype == ad.yastn_dtype == 'complex128'
    gemm, acc = 2 ** 3 + 3 ** 3, 2 ** 2 + 3 ** 2
    assert (tr.gemm, tr.sum) == (3 * 8 * gemm, 3 * 2 * acc)


@pytest.mark.parametrize('lazy_threshold', [0, 1.0])
def test_flop_tracing_ncon(config_kwargs, lazy_threshold):
    """
    FLOP tracing through a ncon network: the traced result has the structure of the actual one, but empty data.

    Includes networks where a diagonal tensor is multiplied by an intermediate result, which has empty data.
    """
    config_U1 = yastn.make_config(sym='U1', **{**_nf_kwargs(config_kwargs), 'lazy_threshold': lazy_threshold})
    l = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    a = yastn.rand(config=config_U1, legs=[l, l.conj()])
    c = yastn.rand(config=config_U1, legs=[l, l.conj(), l])
    d = yastn.rand(config=config_U1, legs=l, isdiag=True)
    plain = 2 * (2 ** 3 + 3 ** 3)  # gemm of a @ a
    for ts, inds, gemm in [((a, a, a), [(-0, 1), (1, 2), (2, -1)], 2 * plain),
                           ((a, a, d), [(-0, 1), (1, 2), (2, -1)], plain),
                           ((d, a, d, a), [(-0, 1), (1, 2), (2, 3), (3, -1)], plain),
                           ((a, a, d), [(3, 1), (1, 2), (2, 3)], plain),
                           ((d, d, d), [(-0, 1), (1, 2), (2, -1)], 0),
                           ((d, d), [(1, 2), (2, 1)], 0),
                           ((c, a, d), [(-0, 1, -2), (1, 2), (2, -1)], None)]:
        ref = yastn.ncon(ts, inds)
        with yastn.trace_flops() as tr:
            out = yastn.ncon(ts, inds)
        assert out.struct == ref.struct and out.trans == ref.trans
        assert out.mfs == ref.mfs and out.hfs == ref.hfs and out.isdiag == ref.isdiag
        assert out.config.backend.get_size(out.data) == 0
        assert tr.gemm == gemm if gemm is not None else tr.gemm > 0


def test_flop_tracing_ncon_gadget(config_kwargs):
    """ Tracing a fermionic network, where a contraction is split into parity sectors (see test_ncon_gadget_and_warning). """
    config_Z2 = yastn.make_config(sym='Z2', fermionic=True, **_nf_kwargs(config_kwargs))
    mk = lambda: yastn.Leg(config_Z2, s=1, t=(0, 1), D=(2, 3))
    ts = _mini_tensors(config_Z2, mk, _IND_CYCLE + ((7, 8), ), (0, 0, 0, 0, 0))
    # an extra tensor is contracted first, so an intermediate result with empty data enters the split contraction
    inds = ((7, 2, 3), (1, 2, 4), (3, 5, 6), (4, 5, 6), (1, 7))
    ts[4] = yastn.rand(config=config_Z2, legs=[ts[1].get_legs(0).conj(), ts[0].get_legs(0).conj()])
    order = (7,) + _FORCED_CYCLE
    assert any(c[0].endswith('_psplit') for c in _plan(inds, _SWAP_CYCLE, order))
    ref = yastn.ncon(ts, inds, swap=_SWAP_CYCLE, order=order)
    with yastn.trace_flops() as tr:
        out = yastn.ncon(ts, inds, swap=_SWAP_CYCLE, order=order)
    assert out.struct == ref.struct
    assert out.config.backend.get_size(out.data) == 0
    assert tr.gemm > 0


def test_ncon_gadget_result_size(config_kwargs):
    """A gadget step stores no more than the same step without the gadget, and tracing its pair gives that step."""
    from yastn.tensor._einsum import _contract_psplit  # pylint: disable=import-outside-toplevel
    config_U1 = yastn.make_config(sym='U1', fermionic=True, **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1, 2), D=(2, 2, 2, 2))
    P = yastn.rand(config=config_U1, legs=[leg, leg.conj(), leg])
    Q = yastn.rand(config=config_U1, legs=[leg, leg])
    plain = yastn.tensordot(P, Q, axes=(1, 0))
    R = _contract_psplit(lambda p: yastn.tensordot(p, Q, axes=(1, 0)), P, (1,))  # parity of P's leg 1 recorded
    assert R.size == plain.size
    assert (yastn.trace(R, axes=(3, 4)) - plain).norm() < tol * plain.norm()


@pytest.mark.parametrize('sym, charge', [('Z2', (1,)), ('U1', (1,)), ('U1', (2,))])
def test_ncon_charge_swap(config_kwargs, sym, charge):
    """charge_swap applies a swap gate between a leg and a fixed charge, on contracted and open legs."""
    config = yastn.make_config(sym=sym, fermionic=True, **config_kwargs)
    t = (0, 1) if sym == 'Z2' else (-1, 0, 1)
    D = (2, 3) if sym == 'Z2' else (1, 2, 1)
    la, lb, lc = (yastn.Leg(config, s=1, t=t, D=D) for _ in range(3))
    A = yastn.rand(config=config, legs=[la, lb])
    B = yastn.rand(config=config, legs=[lb.conj(), lc])

    # on the contracted leg 1, and on the open leg -1
    x = yastn.ncon([A, B], ((-0, 1), (1, -1)), charge_swap=[(1, charge), (-1, charge)])
    ref = yastn.tensordot(A.swap_gate(axes=(1,), charge=charge), B.swap_gate(axes=(1,), charge=charge), axes=(1, 0))
    assert (x - ref).norm() < tol * ref.norm()
    # the same through einsum
    y = yastn.einsum('ab,bc->ac', A, B, charge_swap=[('b', charge), ('c', charge)])
    assert (y - ref).norm() < tol * ref.norm()
    # the gate may sit on either end of a contracted leg
    x = yastn.ncon([A, B], ((-0, 1), (1, -1)), charge_swap=[(1, charge)])
    ref = yastn.tensordot(A, B.swap_gate(axes=(0,), charge=charge), axes=(1, 0))
    assert (x - ref).norm() < tol * ref.norm()
    # two gates on one leg multiply: an odd charge twice is no gate
    x = yastn.ncon([A, B], ((-0, 1), (1, -1)), charge_swap=[(1, charge), (1, charge)])
    ref = yastn.tensordot(A, B, axes=(1, 0))
    assert (x - ref).norm() < tol * ref.norm()


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
