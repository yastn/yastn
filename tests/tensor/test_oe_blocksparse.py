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
"""Tests for yastn.get_contraction_path and yastn.contract_with_unroll."""
from itertools import product
import re
import pytest
import yastn
import yastn.tensor.oe_blocksparse as oe_blocksparse
from opt_einsum.contract import PathInfo
from yastn.tensor._einsum import ncon_prefilter
from yastn.tensor.oe_blocksparse import _build_mask_tensor, _filter_tensor_blocks, slice_leg_uniform
from yastn.tensor._auxiliary import get_blocks

tol = 1e-10


def _struct_t(t):
    """leg_first: nested block-charge tuples for ncon_prefilter (from get_blocks)."""
    bl = get_blocks(t.config.sym, t.struct)
    return tuple(tuple(map(tuple, blk)) for blk in bl.t.tolist())


def _nblocks(t):
    return get_blocks(t.config.sym, t.struct).nblocks


def _data_size(t):
    return get_blocks(t.config.sym, t.struct).size


torch_test = pytest.mark.skipif("'torch' not in config.getoption('--backend')",
                                reason="Uses torch.utils.checkpoint.")


def _split_leg_intra(leg):
    """ Split the first charge sector of leg in two halves; keep other sectors whole. """
    t0, D0 = leg.t[0], leg.D[0]
    half = D0 // 2
    return [yastn.SlicedLeg(t=[t0], D=[half], slices={t0: slice(0, half)}),
            yastn.SlicedLeg(t=[t0], D=[D0 - half], slices={t0: slice(half, D0)}),
            *yastn.make_sliced_legs(leg)[1:]]


def test_get_contraction_path(config_kwargs):
    """ With unroll, the path is found for dimensions of a slice; it can differ from the path for full tensors. """
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg_i, leg_j, leg_k, leg_l = (yastn.Leg(cfg, s=1, t=(0, 1), D=(D, D)) for D in (4, 100, 4, 4))
    A = yastn.rand(config=cfg, legs=[leg_i, leg_j.conj()])
    B = yastn.rand(config=cfg, legs=[leg_j, leg_k.conj()])
    C = yastn.rand(config=cfg, legs=[leg_k, leg_l.conj()])
    expected = A @ B @ C
    for unroll, ref in ((None, [(0, 1), (0, 1)]), ({'j': 1}, [(1, 2), (0, 1)])):
        path, info = yastn.get_contraction_path(A, 'ij', B, 'jk', C, 'kl', 'il', unroll=unroll)
        assert path == ref
        assert isinstance(info, PathInfo)
        result = yastn.contract_with_unroll(A, 'ij', B, 'jk', C, 'kl', 'il', unroll={'j': 50}, optimize=path)
        assert yastn.norm(result - expected) < tol * yastn.norm(expected)


@pytest.mark.parametrize('remove_blocks', [0, 5])
@pytest.mark.parametrize('sym', ['none', 'U1'])
def test_contract_with_unroll(config_kwargs, sym, remove_blocks):
    """
    Unrolling contracted (j, k) and output (i, x, l) indices of a chain, by charge sectors, by parts of a sector,
    or by slices of a given size, gives the same result as ncon.
    """
    cfg = yastn.make_config(sym=sym, **config_kwargs)

    def leg(*D):
        return yastn.Leg(cfg, s=1, D=D[:1]) if sym == 'none' else yastn.Leg(cfg, s=1, t=(-1, 0, 1), D=D)

    legs = {'i': leg(4, 2, 3), 'x': leg(2, 1, 2), 'j': leg(5, 1, 6), 'k': leg(4, 5, 4), 'l': leg(2, 2, 1)}
    A = yastn.rand(config=cfg, legs=[legs['i'], legs['x'].conj(), legs['j'].conj()])
    B = yastn.rand(config=cfg, legs=[legs['j'], legs['k'].conj()])
    C = yastn.rand(config=cfg, legs=[legs['k'], legs['l'].conj()])
    A = A.remove_random_blocks(number=remove_blocks, keep_legs=True)
    network = (A, 'ixj', B, 'jk', C, 'kl', 'ixl')
    expected = yastn.ncon([A, B, C], [(-0, -1, 1), (1, 2), (2, -2)])

    sectors = {label: yastn.make_sliced_legs(leg) for label, leg in legs.items()}
    intra = {label: _split_leg_intra(leg) for label, leg in legs.items()}
    unrolls = [None, {}]
    unrolls += [{label: slices} for label in legs for slices in (sectors[label], intra[label], 2, 3)]
    unrolls += [{'j': intra['j'], 'k': intra['k']},
                {'j': sectors['j'], 'k': sectors['k']},
                {'i': intra['i'], 'j': sectors['j']}]
    checkpoints = (False, True) if 'torch' in config_kwargs['backend'] else (False,)
    for unroll in unrolls:
        for optimize in (None, [(1, 2), (0, 1)]):
            for checkpoint in checkpoints:
                result = yastn.contract_with_unroll(*network, unroll=unroll, optimize=optimize, checkpoint_loop=checkpoint)
                assert result.is_consistent()
                assert yastn.norm(result - expected) < tol, unroll


def test_charge_sector_partials(config_kwargs):
    """ Contractions for different charge sectors of the contracted leg have disjoint blocks, which sum to the full result. """
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    A = yastn.rand(config=cfg, legs=[leg, leg.conj()])
    B = yastn.rand(config=cfg, legs=[leg, leg.conj()])
    masks = [_build_mask_tensor(sl, leg, cfg) for sl in yastn.make_sliced_legs(leg)]
    p0, p1 = (mask.apply_mask(A, axes=1) @ mask.apply_mask(B, axes=0) for mask in masks)
    assert set(p0.get_blocks_charge()).isdisjoint(p1.get_blocks_charge())
    assert yastn.norm(p0 + p1 - A @ B) < tol


def test_contract_with_unroll_swap(config_kwargs):
    """ Swap gates give the same result as in ncon, for scalar diagrams that are also used in test_ncon_einsum.py """
    cfg = yastn.make_config(sym='Z2', fermionic=True, **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    # signatures of tensors, their total charge, indices, swap, order in ncon
    diagrams = [
        ([(1, -1), (1, -1)], 0,
         [(1, 2), (2, 1)],
         [(1, 2)], None),
        ([(1, 1, 1, 1), (1, 1, 1, 1, -1), (1, 1, -1, -1), (1, -1, -1, -1, -1), (1, -1, -1, -1), (-1, -1)], 1,
         [(1, 2, 4, 11), (3, 5, 6, 8, 1), (7, 9, 2, 3), (10, 4, 6, 5, 7), (12, 8, 9, 10), (11, 12)],
         [(2, 8), (2, 5), (2, 6), (4, 8), (9, 6), (9, 5), (4, 9)], None),
        ([(1, 1, 1, 1), (-1, -1, -1), (-1, 1, 1, 1), (1, -1), (-1, -1), (-1, 1, -1)], 0,
         [(9, 1, 2, 3), (9, 2, 3), (1, 4, 5, 8), (7, 8), (4, 6), (5, 6, 7)],
         [(9, 4), (9, 5), (2, 8), (3, 8)], (9, 2, 3, 1, 4, 5, 6, 7, 8))]
    sectors, intra = yastn.make_sliced_legs(leg), _split_leg_intra(leg)
    for signatures, n, inds, swap, order in diagrams:
        ts = [yastn.rand(config=cfg, n=n, legs=[leg if s == 1 else leg.conj() for s in ss]) for ss in signatures]
        expected = yastn.ncon(ts, inds, swap=swap, order=order)
        network = [x for t_ind in zip(ts, inds) for x in t_ind] + [()]  # indices from ncon are used as labels
        path, _ = yastn.get_contraction_path(*network)
        a, b = swap[0]
        unrolls = [None, {a: sectors, b: sectors}, {a: sectors, b: intra}]
        unrolls += [{label: slices} for label in sorted(set(sum(inds, ()))) for slices in (sectors, intra, 2)]
        for unroll in unrolls:
            result = yastn.contract_with_unroll(*network, optimize=path, swap=swap, unroll=unroll)
            assert (result - expected).norm() < tol * max(expected.norm(), 1), unroll


def test_sliced_leg_api(config_kwargs):
    """SlicedLeg construction and make_sliced_legs behave as documented."""
    # Construction: plain ints normalised to 1-tuples
    sl = yastn.SlicedLeg(t=[0, 1], D=[3, 4])
    assert sl.t == ((0,), (1,))
    assert sl.D == (3, 4)
    assert sl.tD == {(0,): 3, (1,): 4}

    # Custom slices
    sl2 = yastn.SlicedLeg(t=[(0,)], D=[2], slices={(0,): slice(0, 2)})
    assert sl2.slices[(0,)] == slice(0, 2)

    # make_sliced_legs: one SlicedLeg per charge sector
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=(0, 1, 2), D=(2, 3, 4))
    parts = yastn.make_sliced_legs(leg)
    assert len(parts) == 3
    for part, ti, Di in zip(parts, leg.t, leg.D):
        assert part.t == (ti,)
        assert part.D == (Di,)
        assert part.slices[ti] == slice(None)

    # uniform slicing with slice_leg_uniform(leg: Leg, size: int)
    parts1= slice_leg_uniform(leg, 2)
    assert len(parts1) == 5
    assert parts1[0].t == ((0,),) and parts1[0].D == (2,)
    assert parts1[1].t == ((1,),) and parts1[1].D == (2,)
    assert parts1[2].t == ((1,),(2,)) and parts1[2].D == (1,1)
    assert parts1[3].t == ((2,),) and parts1[3].D == (2,)
    assert parts1[4].t == ((2,),) and parts1[4].D == (1,)

def test_contract_with_unroll_charge_swap(config_kwargs):
    """
    charge_swap gives the same result with and without unrolling, and matches
    ncon with the swap gates applied by hand.
    """
    cfg = yastn.make_config(sym='U1', fermionic=True, **config_kwargs)
    leg_i = yastn.Leg(cfg, s=1, t=(-1, 0, 1), D=(1, 2, 1))
    leg_j = yastn.Leg(cfg, s=1, t=(-1, 0, 1), D=(2, 4, 2))
    leg_k = yastn.Leg(cfg, s=1, t=(-1, 0, 1), D=(1, 2, 1))
    A = yastn.rand(config=cfg, legs=[leg_i, leg_j.conj()], n=0)
    B = yastn.rand(config=cfg, legs=[leg_j, leg_k.conj()], n=0)
    charge_swap = [('j', (1,)), ('k', (1,))]
    expected = yastn.ncon([A.swap_gate(axes=(1,), charge=(1,)), B.swap_gate(axes=(1,), charge=(1,))],
                          [[-1, 1], [1, -2]])
    for unroll in (None, {'j': yastn.make_sliced_legs(leg_j)}, {'j': 2}):
        result = yastn.contract_with_unroll(A, ('i', 'j'), B, ('j', 'k'), ('i', 'k'),
                                            unroll=unroll, charge_swap=charge_swap)
        assert yastn.norm(result - expected) < tol * yastn.norm(expected), unroll
    with pytest.raises(yastn.YastnError, match="does not label any leg"):
        yastn.contract_with_unroll(A, ('i', 'j'), B, ('j', 'k'), ('i', 'k'), charge_swap=[('x', (1,))])


def test_sliced_unroll_slices_order(config_kwargs):
    """ The result does not depend on the order of slices, also for an output index. """
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(4, 5))
    A = yastn.rand(config=cfg, legs=[leg, leg.conj()])
    B = yastn.rand(config=cfg, legs=[leg, leg.conj()])
    expected = yastn.ncon([A, B], [(-0, 1), (1, -1)])

    def sliced(**kwargs):
        """ sliced(t0=(0, 2)) selects slice(0, 2) in charge 0 """
        slices = {(int(k[1:]),): slice(*v) for k, v in kwargs.items()}
        return yastn.SlicedLeg(t=slices.keys(), D=[len(range(*s.indices(leg[t]))) for t, s in slices.items()], slices=slices)

    uniform = slice_leg_uniform(leg, 2)
    for slices in [uniform, uniform[::-1], uniform[2:] + uniform[:2],
                   yastn.make_sliced_legs(leg)[::-1],
                   [sliced(t0=(2, 4)), sliced(t1=(0, 5)), sliced(t0=(0, 2))],
                   [sliced(t0=(-2, None)), sliced(t1=(None,)), sliced(t0=(None, -2))],
                   [sliced(t0=(0, 2), t1=(3, 5)), sliced(t0=(2, 4), t1=(0, 3))]]:  # there is no right order of these two
        for unroll in [{'i': slices}, {'j': slices}, {'k': slices}, {'i': slices, 'j': slices, 'k': slices}]:
            result = yastn.contract_with_unroll(A, 'ij', B, 'jk', 'ik', unroll=unroll)
            assert yastn.norm(result - expected) < tol
            assert all(v is slices for v in unroll.values())  # input is not modified

    slices = [sliced(t0=(0, 4, 2)), sliced(t0=(1, 4, 2)), sliced(t1=(0, 5))]
    result = yastn.contract_with_unroll(A, 'ij', B, 'jk', 'ik', unroll={'j': slices})
    assert yastn.norm(result - expected) < tol
    with pytest.raises(yastn.YastnError, match="Slices of an unrolled output leg should be contiguous."):
        yastn.contract_with_unroll(A, 'ij', B, 'jk', 'ik', unroll={'i': slices})


@pytest.mark.parametrize('sym', ['none', 'U1'])
def test_sliced_unroll_diagonal_tensor(config_kwargs, sym):
    """A slice cuts one leg of a diagonal tensor, also inside of a charge sector."""
    cfg = yastn.make_config(sym=sym, **config_kwargs)
    leg = yastn.Leg(cfg, s=1, D=(5,)) if sym == 'none' else yastn.Leg(cfg, s=1, t=(-1, 0, 1), D=(1, 2, 3))
    a = yastn.rand(config=cfg, legs=[leg, leg.conj()], dtype='complex128')
    d = yastn.rand(config=cfg, legs=leg, isdiag=True)
    e = yastn.rand(config=cfg, legs=leg, isdiag=True)
    networks = [((a, 'ij', d, 'jk', 'ik'), [(-0, 1), (1, -1)], 'ijk'),
                ((d, 'ij', a, 'jk', 'ki'), [(-1, 1), (1, -0)], 'ijk'),
                ((a, 'ij', d, 'jk', a, 'kl', 'il'), [(-0, 1), (1, 2), (2, -1)], 'jk'),
                ((a, 'ij', d, 'ji', ''), [(1, 2), (2, 1)], 'ij'),
                ((d, 'ij', e, 'jk', 'ik'), [(-0, 1), (1, -1)], 'ijk'),
                ((d, 'ij', e, 'jk', 'ki'), [(-1, 1), (1, -0)], 'ijk'),
                ((d, 'ij', e, 'ji', ''), [(1, 2), (2, 1)], 'ij')]
    for args, inds, labels in networks:
        ref = yastn.ncon(args[:-1:2], inds)
        for size in (1, 2, 4, 100, 'sectors'):
            for unrolled in [*labels, labels[:2]]:  # a single index, or two of them
                unroll = {u: size if size != 'sectors' else yastn.make_sliced_legs(leg) for u in unrolled}
                res = yastn.contract_with_unroll(*args, unroll=unroll)
                assert res.is_consistent()
                assert res.isdiag == ref.isdiag  # it is diagonal if all tensors are diagonal
                assert (res - ref).norm() < tol


@torch_test
def test_sliced_unroll_diagonal_tensors_gradient(config_kwargs):
    """Gradient of a contraction of diagonal tensors does not depend on unrolling."""
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    d, e, w = (yastn.rand(config=cfg, legs=leg, isdiag=True) for _ in range(3))
    d.requires_grad_(True)
    for unroll in (None, {'i': 1}, {'j': 2}, {'k': yastn.make_sliced_legs(leg)}):
        for checkpoint_loop in (False, True):
            d._data.grad = None
            result = yastn.contract_with_unroll(d, 'ij', e, 'jk', 'ik', unroll=unroll, checkpoint_loop=checkpoint_loop)
            yastn.vdot(w, result).backward()
            assert abs(d._data.grad - w._data * e._data).max() < tol


def test_unroll_dict_reused(config_kwargs):
    """ An integer in unroll is resolved separately for each contraction. """
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    for label in 'ij':
        unroll = {label: 2}
        for D in [(2, 2), (4, 5), (1, 3)]:
            leg = yastn.Leg(cfg, s=1, t=(0, 1), D=D)
            A = yastn.rand(config=cfg, legs=[leg, leg.conj()])
            B = yastn.rand(config=cfg, legs=[leg, leg.conj()])
            result = yastn.contract_with_unroll(A, 'ij', B, 'jk', 'ik', unroll=unroll)
            assert yastn.norm(result - A @ B) < tol
            assert unroll == {label: 2}


@pytest.mark.parametrize('mode', ['hard', 'meta'])
def test_sliced_unroll_output_index_fused_spectator(config_kwargs, mode):
    """
    Unrolling an output index keeps fusion of the other output legs, as in ncon.

    Network: A(p,i,j) x B(j,q) -> result(p,i,q), where p and q are fused and i gets unrolled.
    """
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    A = yastn.rand(config=cfg, legs=[leg, leg, leg, leg, leg.conj()], n=1)
    B = yastn.rand(config=cfg, legs=[leg, leg.conj(), leg.conj()])
    A = A.fuse_legs(axes=((0, 1), 2, 3, 4), mode='hard').fuse_legs(axes=((0, 1), 2, 3), mode=mode)
    B = B.fuse_legs(axes=(0, (1, 2)), mode=mode)
    expected = yastn.ncon([A, B], [(-0, -1, 1), (1, -2)])

    for unroll in [{'i': 1}, {'i': yastn.make_sliced_legs(leg)}, {'i': 2, 'j': 2}]:
        for out in ['piq', 'iqp']:  # position of the unrolled leg among the fused ones
            result = yastn.contract_with_unroll(A, 'pij', B, 'jq', out, unroll=dict(unroll))
            result = result.transpose(axes=tuple(out.index(x) for x in 'piq'))
            assert result.is_consistent()
            assert [leg.history() for leg in result.get_legs()] == [leg.history() for leg in expected.get_legs()]
            assert yastn.norm(result - expected) < tol
            r, e = result.unfuse_legs(axes=(0, 2)), expected.unfuse_legs(axes=(0, 2))
            assert yastn.norm(r - e) < tol
            assert yastn.norm(r.unfuse_legs(axes=0) - e.unfuse_legs(axes=0)) < tol


def test_prefilter_meta_fused_axes(config_kwargs):
    """Prefilter expands meta-fused user axes before comparing block charges."""
    cfg = yastn.make_config(sym='U1', **config_kwargs)

    leg_u0 = yastn.Leg(cfg, s=1, t=(1,), D=(1,))
    leg_u1 = yastn.Leg(cfg, s=1, t=(0,), D=(1,))
    leg_v = yastn.Leg(cfg, s=1, t=(1,), D=(1,))

    a = yastn.ones(config=cfg, legs=[leg_u0, leg_u1, leg_v.conj()], n=0)
    af = a.fuse_legs(axes=((0, 1), 2), mode='meta')
    b = yastn.ones(config=cfg, legs=[leg_v], n=1)

    expected = yastn.ncon([af, b], [(-1, 1), (1,)])
    assert float(expected.norm()) > tol

    ts_meta = {
        1: (_struct_t(b), b.ndim_n, b.trans, b.mfs),
        0: (_struct_t(af), af.ndim_n, af.trans, af.mfs),
    }
    trim = ncon_prefilter(ts_meta, ((-1, 1), (1,)), cfg.sym.NSYM)

    assert trim is not None
    assert trim[0] in (None, frozenset({0}))
    assert trim[1] in (None, frozenset({0}))


def test_prefilter_nonzero_output_trims_blocks(config_kwargs):
    """Prefilter keeps non-zero contractions and trims blocks that cannot match."""
    cfg = yastn.make_config(sym='U1', **config_kwargs)

    leg_i = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 2))
    leg_j_full = yastn.Leg(cfg, s=1, t=(0, 1), D=(3, 3))
    leg_j_partial = yastn.Leg(cfg, s=1, t=(0,), D=(3,))
    leg_k = yastn.Leg(cfg, s=1, t=(0,), D=(2,))

    a = yastn.rand(config=cfg, legs=[leg_i, leg_j_full.conj()], n=0)
    b = yastn.rand(config=cfg, legs=[leg_j_partial, leg_k.conj()], n=0)

    trim = ncon_prefilter(
        {
            0: (_struct_t(a), a.ndim_n, a.trans, a.mfs),
            1: (_struct_t(b), b.ndim_n, b.trans, b.mfs),
        },
        ((-1, 1), (1, -2)),
        cfg.sym.NSYM,
    )

    assert trim is not None
    assert trim[0] is not None and len(trim[0]) < _nblocks(a)
    assert trim[1] is None or len(trim[1]) == _nblocks(b)


def test_output_unroll_all_prefiltered_zero(config_kwargs):
    """All-skipped output-unrolled slices give zero, the value ncon gives."""
    cfg = yastn.make_config(sym='U1', **config_kwargs)

    leg_i = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))
    leg_j_left = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))
    leg_j_right = yastn.Leg(cfg, s=1, t=(2,), D=(1,))
    leg_k = yastn.Leg(cfg, s=1, t=(0,), D=(1,))

    a = yastn.ones(config=cfg, legs=[leg_i, leg_j_left.conj()], n=0)
    b = yastn.ones(config=cfg, legs=[leg_j_right, leg_k.conj()], n=2)

    expected = yastn.ncon([a, b], [[-1, 1], [1, -2]])
    assert float(expected.norm()) < tol

    unroll = {'i': yastn.make_sliced_legs(leg_i)}
    path, _ = yastn.get_contraction_path(
        a, ('i', 'j'), b, ('j', 'k'), ('i', 'k'), unroll=unroll
    )

    result = yastn.contract_with_unroll(
        a, ('i', 'j'), b, ('j', 'k'), ('i', 'k'),
        unroll=unroll, optimize=path,
    )
    # Structurally identical to the unsliced path, not merely equal in value:
    # ncon returns a blockless tensor here and so must the sliced sum.
    assert float((result - expected).norm()) < tol
    assert result.get_legs() == expected.get_legs()
    assert len(result.get_blocks_charge()) == 0


@pytest.mark.parametrize('lazy_threshold', [0, 0.5, 1])
def test_output_unroll_zero_result_legs(config_kwargs, lazy_threshold):
    """
    All combinations of slices are skipped, but ncon gives a tensor with zero blocks (for lazy_threshold < 1).
    Charges present in the result have full dimensions, not those of a single slice.
    Some charges may be missing, as lazy_threshold applies to each combination separately.
    """
    cfg = yastn.make_config(sym='U1', **{**config_kwargs, 'lazy_threshold': lazy_threshold})

    def leg(s, *t):
        return yastn.Leg(cfg, s=s, t=t, D=[q + 3 for q in t])

    a = yastn.rand(config=cfg, legs=[leg(1, 0), leg(-1, 0)])
    b = yastn.rand(config=cfg, legs=[leg(1, 0), leg(-1, 0, 1), leg(1, 0, 1), leg(1, -1, 0, 1)])
    c = yastn.rand(config=cfg, legs=[leg(1, 1), leg(-1, 1), leg(-1, 0)])
    # c requires the block (0, 1, 1, 0) of b; without it the contraction is zero.
    # The remaining 3 out of 4 blocks of b are enough for tensordot(a, b) to store all of them for lazy_threshold=0.5.
    b[(0, 1, 1, 0)][:] = 0
    b = b.remove_zero_blocks()

    expected = yastn.ncon([a, b, c], [(-0, 1), (1, 2, 3, -1), (2, 3, -2)])
    assert expected.size > 0 or lazy_threshold == 1
    for unroll in [{'i': 1}, {'m': 2}, {'i': 1, 'm': 1, 'p': 1}, {'i': 1, 'j': 1}, {'j': 1}]:
        for kwargs in [{}, {'per_combo_path': True}]:
            result = yastn.contract_with_unroll(a, 'ij', b, 'jklp', c, 'klm', 'ipm', unroll=unroll,
                                                optimize=[(0, 1), (0, 1)], **kwargs)
            assert result.is_consistent()
            for leg_r, leg_e in zip(result.get_legs(), expected.get_legs()):
                assert set(zip(leg_r.t, leg_r.D)) <= set(zip(leg_e.t, leg_e.D))
            assert (result - expected).norm() < tol


@pytest.mark.parametrize('sym', ['none', 'U1', 'U1xU1'])
def test_unroll_leg_without_charges(config_kwargs, sym):
    """ Unrolling a leg without charges gives a tensor without blocks, as ncon. """
    cfg = yastn.make_config(sym=sym, **config_kwargs)
    ts = {'none': [()], 'U1': [(0,), (1,)], 'U1xU1': [(0, 0), (1, 0)]}[sym]
    leg = yastn.Leg(cfg, s=1, t=ts, D=(2, 3)[:len(ts)])
    A = yastn.rand(config=cfg, legs=[leg, leg.conj()])
    E = yastn.zeros(config=cfg, legs=[leg, leg.conj()]).remove_zero_blocks()
    assert E.get_legs(axes=0).t == ()

    for a, b in [(E, A), (A, E), (E, E)]:
        expected = yastn.ncon([a, b], [(-0, 1), (1, -1)])
        for unroll in [{'i': 1}, {'j': 1}, {'k': 1}, {'i': 1, 'j': 2, 'k': 1}, {'i': yastn.make_sliced_legs(a.get_legs(axes=0))}]:
            for kwargs in [{}, {'optimize': [(0, 1)]}, {'per_combo_path': True}]:
                result = yastn.contract_with_unroll(a, 'ij', b, 'jk', 'ik', unroll=unroll, **kwargs)
                assert result.is_consistent()
                assert result.get_legs() == expected.get_legs()
                assert result.size == 0

        result = yastn.contract_with_unroll(a, 'ij', b, 'ji', '', unroll={'j': 1})
        assert result.item() == 0


def test_contract_with_unroll_special_tensors(config_kwargs):
    """ networks with a single tensor, tensors without legs, and tensors without charges. """
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    a = yastn.rand(config=cfg, legs=[leg, leg.conj()])
    d = yastn.rand(config=cfg, legs=leg, isdiag=True)
    x = yastn.rand(config=cfg, legs=())
    e = yastn.Tensor(config=cfg, s=(1, -1))  # no charges on its legs
    networks = [((a, 'ij', 'ji'), [(-1, -0)]),
                ((d, 'ij', 'ij'), [(-0, -1)]),
                ((x, '', ''), [()]),
                ((x, '', x, '', ''), [(), ()]),
                ((x, '', a, 'ij', 'ij'), [(), (-0, -1)]),
                ((a, 'ij', x, '', a, 'jk', x, '', 'ik'), [(-0, 1), (), (1, -1), ()]),
                ((a, 'ij', a, 'jk', a, 'kl', e, 'mn', e, 'nm', 'il'), [(-0, 1), (1, 2), (2, -1), (3, 4), (4, 3)]),
                ((a, 'ij', a, 'jk', a, 'kl', e, 'mn', 'ilmn'), [(-0, 1), (1, 2), (2, -1), (-2, -3)]),
                ((a, 'ij', a, 'jk', e, 'kl', a, 'lm', a, 'mn', 'in'), [(-0, 1), (1, 2), (2, 3), (3, 4), (4, -1)])]
    for args, inds in networks:
        expected = yastn.ncon(args[:-1:2], inds)
        labels = sorted(set(''.join(args[1::2])))
        for unroll in [None, {}] + [{label: size} for label in labels for size in (1, 100)]:
            for kwargs in [{}, {'optimizer': 'greedy'}, {'per_combo_path': True}]:
                result = yastn.contract_with_unroll(*args, unroll=unroll, **kwargs)
                assert result.is_consistent()
                assert result.isdiag == expected.isdiag
                if cfg.lazy_threshold > 0:  # otherwise, charges with zeros only may be missing
                    assert result.get_legs() == expected.get_legs()
                assert (result - expected).norm() < tol


def test_unroll_slices_from_other_leg(config_kwargs):
    """ Slices of a contracted leg have to cover only charges that appear in both tensors. """
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg1 = yastn.Leg(cfg, s=1, t=(0, 1, 2), D=(2, 3, 4))
    leg2 = yastn.Leg(cfg, s=1, t=(-1, 0, 1), D=(1, 2, 3))
    A = yastn.rand(config=cfg, legs=[leg1, leg1.conj()])
    B = yastn.rand(config=cfg, legs=[leg2, leg2.conj()])
    expected = A @ B
    for leg in (leg1, leg2):
        for slices in (yastn.make_sliced_legs(leg), slice_leg_uniform(leg, 2)):
            result = yastn.contract_with_unroll(A, 'ij', B, 'jk', 'ik', unroll={'j': slices})
            assert (result - expected).norm() < tol


def test_contract_with_unroll_exceptions(config_kwargs):
    """ exceptions raised for inconsistent labels in contract_with_unroll and get_contraction_path. """
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    A = yastn.rand(config=cfg, legs=[leg, leg.conj()])
    network = (A, 'ij', A, 'jk', 'ik')
    #
    # consistency of the network; the same rules as in ncon and einsum
    for message, args in (
            ("Outgoing index 'j' labels more than one leg.", (A, 'ij', A, 'jk', 'ijk')),
            ("Index 'k' appears only once, so it cannot be contracted; mark it as outgoing.", (A, 'ij', A, 'jk', 'i')),
            ("Index 'j' labels 3 legs; a contracted index should label exactly two.", (A, 'ij', A, 'jk', A, 'jl', 'ikl')),
            ("Outgoing index 'i' is repeated.", (A, 'ij', A, 'jk', 'iik')),
            ("Outgoing index 'x' does not label any leg.", (A, 'ij', A, 'jk', 'ikx')),
            ("Outgoing index 'ik' does not label any leg.", (A, 'ij', A, 'jk', ('ik',))),
            ("Outgoing index 'i' does not label any leg.", (A, ('ik', 'j'), A, 'jl', 'ikl')),
            ("Tensor 1 has 2 legs, but 1 indices were provided.", (A, 'ij', A, 'j', 'i')),
            ("Index 'j' labels two legs of tensor 1.", (A, 'ik', A, 'jj', 'ik')),
            ("Labels of the result should be provided as the last argument.", (A, 'ij', A, 'jk'))):
        with pytest.raises(yastn.YastnError, match=re.escape(message)):
            yastn.get_contraction_path(*args)
        for kwargs in [{}, {'optimize': [(0, 1)]}, {'unroll': {'j': 1}}, {'unroll': {'j': 1}, 'optimize': [(0, 1)]}]:
            with pytest.raises(yastn.YastnError, match=re.escape(message)):
                yastn.contract_with_unroll(*args, **kwargs)
    for message, kwargs in (
            ("swap: index 'x' does not label any leg.", {'swap': [('i', 'x')]}),
            ("swap should consist of pairs of indices; got ('i', 'j', 'k').", {'swap': [('i', 'j', 'k')]}),
            ("charge_swap: index 'x' does not label any leg.", {'charge_swap': [('x', (1,))]})):
        for unroll in [None, {'j': 1}]:
            with pytest.raises(yastn.YastnError, match=re.escape(message)):
                yastn.contract_with_unroll(*network, unroll=unroll, **kwargs)
    #
    # slices have to cover the leg
    def sliced(D=None, **kw):  # charge 0 of dimension 2 and charge 1 of dimension 3
        slices = {(int(t[1:]),): slice(*x) for t, x in kw.items()}
        if D is None:
            D = [len(range(*s.indices(leg[t]))) for t, s in slices.items()]
        return yastn.SlicedLeg(t=slices.keys(), D=D, slices=slices)

    for message, slices in (
            ("should cover charge sector (0,) exactly once.", []),
            ("should cover charge sector (1,) exactly once.", [sliced(t0=(0, 2))]),  # missing sector
            ("should cover charge sector (1,) exactly once.", [sliced(t0=(0, 2), t1=(0, 1)), sliced(t1=(2, 3))]),  # gap
            ("should cover charge sector (1,) exactly once.", [sliced(t0=(0, 2), t1=(0, 2)), sliced(t1=(1, 3))]),  # overlap
            ("should cover charge sector (0,) exactly once.", [sliced(t0=(0, 2), t1=(0, 3)), sliced(t0=(0, 2))]),  # repeated
            ("has D=2 for charge (1,), but selects 3 elements.", [sliced(t0=(0, 2), t1=(0, 3), D=(2, 2))]),
            ("has D=4 for charge (1,), but selects 3 elements.", [yastn.SlicedLeg(t=(0, 1), D=(2, 4))])):
        for label in 'ijk':
            with pytest.raises(yastn.YastnError, match=f"unrolled leg '{label}' .*{re.escape(message)}"):
                yastn.contract_with_unroll(*network, unroll={label: slices})
            with pytest.raises(yastn.YastnError, match=f"unrolled leg '{label}' .*{re.escape(message)}"):
                yastn.get_contraction_path(*network, unroll={label: slices})
    #
    # fused legs
    for mode in ('hard', 'meta'):
        F = (yastn.ncon([A, A], [(-0, -2), (-1, -3)])).fuse_legs(axes=((0, 1), (2, 3)), mode=mode)
        for slices in [1, yastn.make_sliced_legs(F.get_legs(0))]:
            for label in 'ij':
                with pytest.raises(yastn.YastnError, match=f"Unrolled leg '{label}' is fused"):
                    yastn.contract_with_unroll(F, 'ij', F, 'jk', 'ik', unroll={label: slices})
    #
    # contraction path
    network3 = (A, 'ij', A, 'jk', A, 'kl', 'il')
    for message, path in (
            ("optimize: path does not contract all 3 tensors.", [(0, 1)]),
            ("optimize: path does not contract all 3 tensors.", []),
            ("optimize: (0, 2) should be two different positions among 2 remaining tensors.", [(0, 1), (0, 2)]),
            ("optimize: (0, 0) should be two different positions among 3 remaining tensors.", [(0, 0), (0, 1)]),
            ("optimize: (-1, 0) should be two different positions among 3 remaining tensors.", [(-1, 0), (0, 1)]),
            ("optimize: (0, 1) should be two different positions among 1 remaining tensors.", [(0, 1), (0, 1), (0, 1)]),
            ("optimize should be a contraction path; use optimizer='greedy' to select", 'greedy')):
        for unroll in [None, {'j': 1}]:
            with pytest.raises(yastn.YastnError, match=re.escape(message)):
                yastn.contract_with_unroll(*network3, unroll=unroll, optimize=path)
    #
    # unknown keywords are not ignored
    for fun in (yastn.contract_with_unroll, yastn.get_contraction_path):
        for kwargs in [{}, {'unroll': {'j': 1}}]:
            with pytest.raises(TypeError, match="unrol_"):
                fun(*network, unrol_=1, **kwargs)
    #
    # unrolling a label absent from the network would sum the same contraction many times
    for slices in [yastn.make_sliced_legs(leg), 1, []]:
        for unroll in [{'x': slices}, {'j': 1, 'x': slices}]:
            for kwargs in [{}, {'optimize': [(0, 1)]}]:
                with pytest.raises(yastn.YastnError, match="Unrolled label x does not label any leg"):
                    yastn.contract_with_unroll(*network, unroll=unroll, **kwargs)
            with pytest.raises(yastn.YastnError, match="Unrolled label x does not label any leg"):
                yastn.get_contraction_path(*network, unroll=unroll)


def test_contraction_path_pair_order(config_kwargs):
    """ Order of the two positions in each pair of the contraction path does not matter. """
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    a, b, c, d = [yastn.rand(config=cfg, legs=[leg, leg.conj()]) for _ in range(4)]
    network = (a, 'ix', b, 'xy', c, 'yz', d, 'zj', 'ij')
    expected = a @ b @ c @ d
    for path in [[(0, 1), (0, 1), (0, 1)], [(2, 3), (1, 2), (0, 1)], [(1, 2), (0, 2), (0, 1)]]:
        ncon_args = oe_blocksparse._convert_path_to_ncon_args(*network, optimize=path)
        for flips in product((1, -1), repeat=3):
            flipped = [pair[::flip] for pair, flip in zip(path, flips)]
            # the same sequence of contractions
            assert oe_blocksparse._convert_path_to_ncon_args(*network, optimize=flipped)[1:] == ncon_args[1:]
            for unroll in [None, {'y': 1}, {'i': 1}]:
                result = yastn.contract_with_unroll(*network, optimize=flipped, unroll=unroll)
                assert (result - expected).norm() < tol


def test_output_unroll_partial_prefiltered_zero(config_kwargs):
    """Skipping an output-unroll position should preserve the numerical result."""
    cfg = yastn.make_config(sym='U1', **config_kwargs)

    leg_i = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))
    leg_j_full = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))
    leg_j0 = yastn.Leg(cfg, s=1, t=(0,), D=(1,))
    leg_k = yastn.Leg(cfg, s=1, t=(0,), D=(1,))

    a = yastn.ones(config=cfg, legs=[leg_i, leg_j_full.conj()], n=0)
    b = yastn.ones(config=cfg, legs=[leg_j0, leg_k.conj()], n=0)

    expected = yastn.ncon([a, b], [[-1, 1], [1, -2]])

    unroll = {'i': yastn.make_sliced_legs(leg_i)}
    path, _ = yastn.get_contraction_path(
        a, ('i', 'j'), b, ('j', 'k'), ('i', 'k'), unroll=unroll
    )

    result = yastn.contract_with_unroll(
        a, ('i', 'j'), b, ('j', 'k'), ('i', 'k'),
        unroll=unroll, optimize=path,
    )

    assert float((result - expected).norm()) < tol


def test_covering_unroll_empty_chain_matches_ncon(config_kwargs):
    """A COVERING unroll whose every combo is skipped must return exactly what
    the unsliced path returns -- same legs, no blocks -- not a zero-filled
    tensor over every charge-allowed block.

    The chain is genuinely empty while the output legs could still host the
    total charge: A carries both j sectors, B only j=0 -> k=0, C only k=1.
    That combination is what makes the two paths disagree if the zero is
    materialised with blocks.
    """
    cfg = yastn.make_config(sym='U1', **config_kwargs)

    A = yastn.Tensor(config=cfg, s=(1, -1), n=0)
    for t in (0, 1):
        A.set_block(ts=(t, t), Ds=(2, 2), val='rand')
    B = yastn.Tensor(config=cfg, s=(1, -1), n=0)
    B.set_block(ts=(0, 0), Ds=(2, 2), val='rand')
    C = yastn.Tensor(config=cfg, s=(1, -1), n=0)
    C.set_block(ts=(1, 1), Ds=(2, 2), val='rand')

    expected = yastn.ncon([A, B, C], [[-1, 1], [1, 2], [2, -2]])
    assert len(expected.get_blocks_charge()) == 0  # the chain really is empty

    path, _ = yastn.get_contraction_path(
        A, ('i', 'j'), B, ('j', 'k'), C, ('k', 'l'), ('i', 'l'))
    result = yastn.contract_with_unroll(
        A, ('i', 'j'), B, ('j', 'k'), C, ('k', 'l'), ('i', 'l'),
        unroll={'j': yastn.make_sliced_legs(A.get_legs(1).conj()),
                'k': yastn.make_sliced_legs(C.get_legs(0))}, optimize=path)

    assert result.get_legs() == expected.get_legs()
    assert result.get_shape() == expected.get_shape()
    assert len(result.get_blocks_charge()) == 0
    assert float((result - expected).norm()) < tol


def test_contracted_unroll_all_skipped_gives_zero(config_kwargs, monkeypatch):
    """All skipped contracted-only slices give zero, the value ncon gives."""
    cfg = yastn.make_config(sym='U1', **config_kwargs)

    leg_i = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))
    leg_j = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))
    leg_k = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))

    a = yastn.ones(config=cfg, legs=[leg_i, leg_j.conj()], n=0) * 0
    b = yastn.ones(config=cfg, legs=[leg_j, leg_k.conj()], n=0) * 0

    monkeypatch.setattr(oe_blocksparse, "ncon_prefilter", lambda *args, **kwargs: None)

    unroll = {'j': yastn.make_sliced_legs(leg_j)}
    path, _ = yastn.get_contraction_path(
        a, ('i', 'j'), b, ('j', 'k'), ('i', 'k'), unroll=unroll
    )
    result = yastn.contract_with_unroll(
        a, ('i', 'j'), b, ('j', 'k'), ('i', 'k'),
        unroll=unroll, optimize=path,
    )
    # Only the VALUE is defined here: the tensors do have valid charge sectors
    # and the prefilter was monkeypatched into skipping them, so the struct is
    # whatever evaluating one combo yields, not necessarily blockless.
    assert float(result.norm()) < tol
    assert float((result - yastn.ncon([a, b], [[-1, 1], [1, -2]])).norm()) < tol


def test_contracted_unroll_natural_skips_preserve_numeric_result(config_kwargs, monkeypatch):
    """Slices skipped by the metadata pipeline itself must preserve the numeric result.

    Unrolling j gives three combos, each with a different fate: j=0 carries real
    weight and survives; for j=1 both sliced tensors keep blocks, but a's j=1
    blocks have x = i + 1 in {1, 2} while b's only j=1 block has x=0, so no
    (j, x) charge pair matches and ncon_prefilter detects a zero combo; b has no
    j=2 blocks at all, so that combo is dropped by the empty-slice check before
    the prefilter runs. No behavior is faked: the monkeypatch only spies.
    """
    cfg = yastn.make_config(sym='U1', **config_kwargs)

    leg_i = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    leg_x = yastn.Leg(cfg, s=1, t=(0, 1, 2), D=(2, 2, 2))
    leg_j = yastn.Leg(cfg, s=1, t=(0, 1, 2), D=(2, 2, 2))

    a = yastn.rand(config=cfg, legs=[leg_i, leg_x.conj(), leg_j], n=0)  # x = i + j
    b = yastn.Tensor(config=cfg, s=(-1, 1, 1), n=0)  # legs (j, x, k); k = j - x
    b.set_block(ts=(0, 0, 0), Ds=(2, 2, 3), val='rand')
    b.set_block(ts=(1, 0, 1), Ds=(2, 2, 2), val='rand')

    expected = yastn.ncon([a, b], [[-1, 1, 2], [2, 1, -2]])
    assert float(expected.norm()) > tol

    original_prefilter = oe_blocksparse.ncon_prefilter
    calls = []

    def spy(ts_meta, inds, nsym):
        out = original_prefilter(ts_meta, inds, nsym)
        calls.append(({blk[2] for blk in ts_meta[0][0]}, out is None))
        return out

    monkeypatch.setattr(oe_blocksparse, "ncon_prefilter", spy)

    unroll = {'j': yastn.make_sliced_legs(leg_j)}
    path, _ = yastn.get_contraction_path(
        a, ('i', 'x', 'j'), b, ('j', 'x', 'k'), ('i', 'k'), unroll=unroll
    )
    result = yastn.contract_with_unroll(
        a, ('i', 'x', 'j'), b, ('j', 'x', 'k'), ('i', 'k'),
        unroll=unroll, optimize=path,
    )

    assert ({(0,)}, False) in calls  # j=0 combo survived the prefilter
    assert ({(1,)}, True) in calls  # j=1 combo prefiltered to zero
    assert all(js != {(2,)} for js, _ in calls)  # j=2 combo dropped before the prefilter
    assert float((result - expected).norm()) < tol


def test_output_unroll_missing_positions_preserve_numeric_result(config_kwargs, monkeypatch):
    """Output positions with no valid combos are dropped; numerics are preserved.

    'i' is unrolled over a leg with an extra charge sector (2,) that a does not
    carry, so every (i=2, j) combo masks a to zero blocks and is dropped by the
    empty-slice check before the prefilter runs — the i=2 output position gets
    no partial at all. Off-diagonal (i, j) combos are empty the same way
    (a's blocks sit at i = j), so the prefilter only ever sees the two
    surviving diagonal combos. The monkeypatch only spies.
    """
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg_i = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    leg_i_ext = yastn.Leg(cfg, s=1, t=(0, 1, 2), D=(2, 3, 2))
    leg_j = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 2))

    a = yastn.rand(config=cfg, legs=[leg_i, leg_j.conj()], n=0)  # blocks (0,0), (1,1)
    b = yastn.rand(config=cfg, legs=[leg_j, leg_j.conj()], n=0)

    expected = yastn.ncon([a, b], [[-1, 1], [1, -2]])
    assert float(expected.norm()) > tol

    original_prefilter = oe_blocksparse.ncon_prefilter
    calls = []

    def spy(ts_meta, inds, nsym):
        out = original_prefilter(ts_meta, inds, nsym)
        calls.append(({blk[0] for blk in ts_meta[0][0]}, out is None))
        return out

    monkeypatch.setattr(oe_blocksparse, "ncon_prefilter", spy)

    unroll = {
        'i': yastn.make_sliced_legs(leg_i_ext),
        'j': yastn.make_sliced_legs(leg_j),
    }
    path, _ = yastn.get_contraction_path(
        a, ('i', 'j'), b, ('j', 'k'), ('i', 'k'), unroll=unroll
    )
    result = yastn.contract_with_unroll(
        a, ('i', 'j'), b, ('j', 'k'), ('i', 'k'),
        unroll=unroll, optimize=path,
    )

    assert ({(0,)}, False) in calls and ({(1,)}, False) in calls
    assert all(i_c != {(2,)} for i_c, _ in calls)  # i=2 combos never reached the prefilter
    assert result.get_legs(axes=0).t == ((0,), (1,))
    assert float((result - expected).norm()) < tol


def test_output_unroll_surviving_position_preserves_numeric_result(config_kwargs, monkeypatch):
    """Naturally skipped combos must not disturb the surviving output positions.

    i (output) and j (contracted) are unrolled together; x is also contracted.
    Charge conservation puts a's blocks at x = i + j, while b carries only
    (j=0, x=0) and (j=1, x=2). The (i=0, j=0) and (i=1, j=1) combos match and
    survive; (i=0, j=1) and (i=1, j=0) keep blocks on both sides but share no
    (j, x) charge pair, so ncon_prefilter detects the zero combos naturally.
    Each output position thus mixes one surviving and one skipped combo. The
    monkeypatch only spies.
    """
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg_i = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    leg_x = yastn.Leg(cfg, s=1, t=(0, 1, 2), D=(2, 2, 2))
    leg_j = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 2))

    a = yastn.rand(config=cfg, legs=[leg_i, leg_x.conj(), leg_j], n=0)  # x = i + j
    b = yastn.Tensor(config=cfg, s=(-1, 1, 1), n=0)  # legs (j, x, k); k = j - x
    b.set_block(ts=(0, 0, 0), Ds=(2, 2, 3), val='rand')
    b.set_block(ts=(1, 2, -1), Ds=(2, 2, 2), val='rand')

    expected = yastn.ncon([a, b], [[-1, 1, 2], [2, 1, -2]])
    assert float(expected.norm()) > tol

    original_prefilter = oe_blocksparse.ncon_prefilter
    calls = []

    def spy(ts_meta, inds, nsym):
        out = original_prefilter(ts_meta, inds, nsym)
        i_charges = {blk[0] for blk in ts_meta[0][0]}
        j_charges = {blk[2] for blk in ts_meta[0][0]}
        calls.append(((i_charges, j_charges), out is None))
        return out

    monkeypatch.setattr(oe_blocksparse, "ncon_prefilter", spy)

    unroll = {
        'i': yastn.make_sliced_legs(leg_i),
        'j': yastn.make_sliced_legs(leg_j),
    }
    path, _ = yastn.get_contraction_path(
        a, ('i', 'x', 'j'), b, ('j', 'x', 'k'), ('i', 'k'), unroll=unroll
    )
    result = yastn.contract_with_unroll(
        a, ('i', 'x', 'j'), b, ('j', 'x', 'k'), ('i', 'k'),
        unroll=unroll, optimize=path,
    )

    assert (({(0,)}, {(0,)}), False) in calls  # surviving combos
    assert (({(1,)}, {(1,)}), False) in calls
    assert (({(0,)}, {(1,)}), True) in calls  # naturally skipped combos
    assert (({(1,)}, {(0,)}), True) in calls
    assert float((result - expected).norm()) < tol


def test_checkpoint_loop_applies_prefilter_trim(config_kwargs, monkeypatch):
    """Checkpointed iterations should receive prefilter trims for in-checkpoint application."""
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    if not hasattr(cfg.backend, "checkpoint"):
        pytest.skip("Uses torch.utils.checkpoint.")

    leg_i = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))
    leg_j_full = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))
    leg_j0 = yastn.Leg(cfg, s=1, t=(0,), D=(1,))
    leg_k = yastn.Leg(cfg, s=1, t=(0,), D=(1,))

    a = yastn.ones(config=cfg, legs=[leg_i, leg_j_full.conj()], n=0)
    b = yastn.ones(config=cfg, legs=[leg_j0, leg_k.conj()], n=0)

    # leg_first: the checkpointed iteration runs _contract_single_combo ->
    # _checkpointed_call(base_tensors, _do_contract); the prefilter trim is
    # applied by _filter_tensor_blocks *inside* _do_contract, i.e. within the
    # checkpointed region (recomputed on backward). Validate that the trim is
    # applied while execution is inside _checkpointed_call.
    in_checkpoint = {'active': False}
    trims_under_checkpoint = []

    original_ckpt = oe_blocksparse._checkpointed_call
    def wrapped_ckpt(tensors, do_contract):
        in_checkpoint['active'] = True
        try:
            return original_ckpt(tensors, do_contract)
        finally:
            in_checkpoint['active'] = False

    original_filter = oe_blocksparse._filter_tensor_blocks
    def wrapped_filter(tensor, block_indices):
        if in_checkpoint['active']:
            trims_under_checkpoint.append(block_indices)
        return original_filter(tensor, block_indices)

    def fake_prefilter(ts_meta, inds, nsym):
        trim = {tid: None for tid in ts_meta}
        trim[0] = frozenset({0})
        return trim

    monkeypatch.setattr(oe_blocksparse, "_checkpointed_call", wrapped_ckpt)
    monkeypatch.setattr(oe_blocksparse, "_filter_tensor_blocks", wrapped_filter)
    monkeypatch.setattr(oe_blocksparse, "ncon_prefilter", fake_prefilter)

    unroll = {'j': yastn.make_sliced_legs(leg_j_full)}
    path, _ = yastn.get_contraction_path(
        a, ('i', 'j'), b, ('j', 'k'), ('i', 'k'), unroll=unroll
    )

    result = yastn.contract_with_unroll(
        a, ('i', 'j'), b, ('j', 'k'), ('i', 'k'),
        unroll=unroll, optimize=path, checkpoint_loop=True,
    )

    expected = yastn.ncon([a, b], [[-1, 1], [1, -2]])

    # the prefilter trim was applied *under* checkpointing, not just anywhere
    assert frozenset({0}) in trims_under_checkpoint
    assert result.get_legs(axes=0) == expected.get_legs(axes=0)
    assert float((result - expected).norm()) < tol


@pytest.mark.parametrize('sym', ['none', 'U1', 'Z2'])
@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
def test_filter_tensor_blocks_zero_scalar(config_kwargs, sym, dtype):
    """Filtering out a scalar leaves a consistent zero that adds normally."""
    cfg = yastn.make_config(sym=sym, **config_kwargs)
    value = 2 + 3j if dtype == 'complex128' else 2
    scalar = yastn.ones(config=cfg, s=(), dtype=dtype) * value

    zero = _filter_tensor_blocks(scalar, frozenset())

    assert zero.is_consistent()
    assert zero.struct == scalar.struct
    assert zero.get_shape() == ()
    assert _nblocks(zero) == 1
    assert _data_size(zero) == zero.config.backend.get_size(zero._data) == 1
    assert zero.get_dtype() == scalar.get_dtype()
    assert zero.device == scalar.device
    assert zero.item() == 0
    assert scalar.item() == value
    for result in (zero + scalar, scalar + zero):
        assert result.is_consistent()
        assert result.item() == value
    assert (zero + zero).is_consistent()
    assert (zero + zero).item() == 0


@torch_test
@pytest.mark.parametrize('sym', ['none', 'U1', 'Z2'])
@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
def test_filter_tensor_blocks_zero_scalar_gradient(config_kwargs, sym, dtype):
    """A filtered scalar stays attached to autograd with a zero derivative."""
    cfg = yastn.make_config(sym=sym, **config_kwargs)
    scalar = yastn.ones(config=cfg, s=(), dtype=dtype)
    scalar.requires_grad_(True)

    zero = _filter_tensor_blocks(scalar, frozenset())
    assert zero.is_consistent()
    assert zero.requires_grad
    zero._data.real.sum().backward()
    assert scalar.grad() is not None
    assert scalar.grad().norm().item() == 0


def test_filter_tensor_blocks_compacts_data_for_swap(config_kwargs):
    """Trimmed tensors must remain structurally consistent under swap_gate."""
    cfg = yastn.make_config(sym='Z2', fermionic=True, **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 2))
    tensor = yastn.rand(config=cfg, n=0, legs=[leg, leg.conj()])

    trimmed = _filter_tensor_blocks(tensor, frozenset({0}))
    assert _data_size(trimmed) == trimmed.config.backend.get_size(trimmed._data)
    assert trimmed.is_consistent()

    swapped = trimmed.swap_gate(axes=(0, 1))
    assert _data_size(swapped) == swapped.config.backend.get_size(swapped._data)
    assert swapped.is_consistent()


@torch_test
def test_worker_pool_unroll_order(config_kwargs):
    """
    Worker pool caches metadata of a contraction. Repeating the contraction with labels
    in ``unroll`` given in a different order does not reuse metadata of the previous order.
    """
    if config_kwargs['default_device'] != 'cpu':
        pytest.skip("Uses a pool of CPU workers.")
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg_i = yastn.Leg(cfg, s=1, t=(0, 1, 2), D=(1, 2, 3))
    leg_j = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 2))
    A = yastn.rand(config=cfg, legs=[leg_i, leg_j.conj(), leg_i.conj()], n=0)
    B = yastn.rand(config=cfg, legs=[leg_i, leg_j, leg_i.conj()], n=0)
    expected = yastn.ncon([A, B], [[-0, -1, 1], [1, -2, -3]])

    # Slices of dimension at most 2 and 1. Combinations with charge 2 on 'c' and 1 on 'x' vanish;
    # their positions among all combinations depend on the order of labels.
    chunks = {'c': 2, 'x': 1}
    for labels in ('cx', 'xc', 'cx'):
        # 'cpu:0' differs from the device of the tensors, 'cpu', which selects the pool
        result = yastn.contract_with_unroll(
            A, ('a', 'b', 'c'), B, ('c', 'x', 'd'), ('a', 'b', 'x', 'd'),
            unroll={label: chunks[label] for label in labels}, optimize=[(0, 1)],
            devices=['cpu:0'], mp_workers_per_device=2,
        )
        assert yastn.norm(result - expected) < tol


@torch_test
def test_worker_pool_config(config_kwargs):
    """Config rebuilt in workers has the same values of all fields; different configs do not share a pool."""
    from yastn.tensor._oe_blocksparse_mp import _config_descriptor
    changes = {'fermionic': True, 'default_device': 'cpu:0', 'default_dtype': 'complex128', 'default_fusion': 'meta',
               'force_fusion': 'hard', 'tensordot_policy': 'no_fusion', 'meta_tensordot_policy': 'cpu', 'lazy_threshold': 0.25}
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    assert set(cfg._fields) == {'backend', 'sym', *changes}  # update the test if there is a new field

    assert yastn.make_config(**_config_descriptor(cfg)) == cfg
    for name, value in changes.items():
        cfg_new = cfg._replace(**{name: value})
        assert yastn.make_config(**_config_descriptor(cfg_new)) == cfg_new
        assert cfg_new == cfg or _config_descriptor(cfg_new) != _config_descriptor(cfg)  # it is a part of the key of a pool


@torch_test
def test_worker_pool_diagonal_result(config_kwargs):
    """Contraction of diagonal tensors gives a diagonal tensor, also in a worker pool."""
    if config_kwargs['default_device'] != 'cpu':
        pytest.skip("Uses a pool of CPU workers.")
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    d, e = (yastn.rand(config=cfg, legs=leg, isdiag=True) for _ in range(2))
    expected = yastn.ncon([d, e], [(-0, 1), (1, -1)])
    for unroll in ({}, {'j': 2}, {'i': yastn.make_sliced_legs(leg)}):
        result = yastn.contract_with_unroll(d, 'ij', e, 'jk', 'ik', unroll=unroll, optimize=[(0, 1)],
                                            devices=['cpu:0'], mp_workers_per_device=2)
        assert result.isdiag
        assert yastn.norm(result - expected) < tol


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0", "--tensordot_policy", "fuse_to_matrix"])
    pytest.main([__file__, "-vs", "--durations=0", "--tensordot_policy", "fuse_contracted"])
    pytest.main([__file__, "-vs", "--durations=0", "--tensordot_policy", "no_fusion"])
