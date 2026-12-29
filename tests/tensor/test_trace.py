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
""" yastn.trace() """
import numpy as np
import pytest
import yastn

tol = 1e-12  #pylint: disable=invalid-name


def trace_vs_numpy(a, axes):
    """ Compares yastn.trace vs dense operations in numpy. Return traced yastn tensor. """
    if isinstance(axes[0], int):
        axes = ((axes[0],), (axes[1],))
    out = tuple(i for i in range(a.ndim) if i not in axes[0] + axes[1])

    if not (a.isdiag or len(axes[0]) == 0):
        ma = a.fuse_legs(axes=axes+out, mode='meta')
        tDin = {0: ma.get_legs(1).conj(), 1: ma.get_legs(0).conj()}
        na = ma.to_numpy(tDin)  # to_numpy() with 2 matching axes to be traced
    else:
        na = a.to_numpy() # no trace is axes=((),())

    nat = np.trace(na) if len(axes[0]) > 0 else na
    c = yastn.trace(a, axes)

    assert c.is_consistent()
    if len(axes[0]) > 0:
        assert a.are_independent(c)

    legs_out = {nn: a.get_legs(ii) for nn, ii in enumerate(out)}
    # trace might have removed some charges on remaining legs
    nc = c.to_numpy(legs=legs_out) # for comparison they have to be filled in.
    assert np.linalg.norm(nc - nat) < tol
    return c


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_trace_basic(config_kwargs, remove_blocks):
    """ test trace for different symmetries. """
    # dense
    config_dense = yastn.make_config(sym='none', **config_kwargs)

    empty = yastn.Tensor(config_dense, s=(1, -1))
    assert yastn.trace(empty).item() == 0

    a = yastn.ones(config=config_dense, s=(-1, 1, 1, -1), D=(2, 5, 2, 5))
    b = trace_vs_numpy(a, axes=(0, 2))
    c = trace_vs_numpy(b, axes=(1, 0))
    assert pytest.approx(c.item(), rel=tol) == 10.

    a = yastn.eye(config=config_dense, D=5)
    b = trace_vs_numpy(a, axes=((), ()))
    assert yastn.norm(a - b) < tol
    c = trace_vs_numpy(a, axes=(0, 1))
    assert pytest.approx(c.item(), rel=tol) == 5.

    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg1 = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    leg2 = yastn.Leg(config_U1, s=1, t=(0, 1), D=(4, 5))
    leg3 = yastn.Leg(config_U1, s=1, t=(0, 1), D=(6, 7))
    a = yastn.ones(config=config_U1, legs=[leg1.conj(), leg2.conj(), leg3.conj(), leg3, leg2, leg1])
    b = trace_vs_numpy(a, axes=(0, 5))
    b = trace_vs_numpy(b, axes=((), ())) # no trace
    b = trace_vs_numpy(b, axes=(3, 0))
    b = trace_vs_numpy(b, axes=(0, 1))
    assert pytest.approx(b.item(), rel=tol) == 5 * 9 * 13
    b = trace_vs_numpy(a, axes=((1, 5), (4, 0)))
    b = trace_vs_numpy(b, axes=(1, 0))
    assert pytest.approx(b.item(), rel=tol) == 5 * 9 * 13

    leg = yastn.Leg(config_U1, s=1, t=(1, 2, 3), D=(3, 4, 5))
    a = yastn.eye(config=config_U1, legs=leg)
    b = trace_vs_numpy(a, axes=((), ())) # no trace
    b = trace_vs_numpy(a, axes=(0, 1))

    a = yastn.ones(config=config_U1, s=(-1, -1, 1),
                  t=[(1,), (1,), (2,)], D=[(2,), (2,), (2,)])
    b = trace_vs_numpy(a, axes=(0, 2))
    assert b.norm() < tol  # == 0

    leg4 = yastn.Leg(config_U1, s=1, t=(-2, -1, 1), D=(2, 1, 2))
    leg5 = yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(1, 2, 3))
    legs = (leg4.conj(), leg5.conj(), leg4.conj(), leg5, leg4, leg5)
    a = yastn.ones(config=config_U1, legs=legs)
    assert a.get_legs() == legs
    b = trace_vs_numpy(a, axes=((0, 4), (5, 1)))
    leg0 = yastn.Leg(config_U1, s=1, t=(-1, 1), D=(1, 2))
    assert b.get_legs() == (leg0.conj(), leg0)

    # Z2xU1
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    leg1 = yastn.Leg(config_Z2xU1, s=1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(6, 4, 9, 6))
    leg2 = yastn.Leg(config_Z2xU1, s=1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(20, 16, 25, 20))
    a = yastn.randC(config=config_Z2xU1, legs=[leg1.conj(), leg2.conj(), leg2, leg1])
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)

    b = trace_vs_numpy(a, axes=(0, 3))
    b = trace_vs_numpy(b, axes=(1, 0))
    c = a.trace(axes=((0, 1), (3, 2)))
    assert pytest.approx(c.item(), rel=tol) == b.item()

    leg = yastn.Leg(config_Z2xU1, s=1, t=((0, 0), (1, 1), (0, 2)), D=(2, 2, 2))
    a = yastn.eye(config=config_Z2xU1, legs=leg)
    b = trace_vs_numpy(a, axes=((), ())) # no trace
    assert yastn.norm(a - b) < tol
    b = trace_vs_numpy(a, axes=(0, 1))
    assert pytest.approx(b.item(), rel=tol) == 6


def test_trace_lazy_trimmed(config_kwargs):
    """ legs of a lazily-initialized result have only charges that appear in its blocks """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.Tensor(config=config_U1, s=(1, -1, 1, -1))
    a.set_block(ts=(0, 0, 0, 0), Ds=(1, 1, 1, 1), val='ones')
    a.set_block(ts=(0, 1, 3, 2), Ds=(1, 1, 1, 1), val='ones')  # not on the diagonal of traced legs
    a.set_block(ts=(1, 0, 2, 3), Ds=(1, 1, 1, 1), val='ones')
    a = a.remove_zero_blocks()

    c = a.trace(axes=(0, 1), lazy_threshold=1)
    assert c.get_blocks_charge() == ((0, 0),)
    assert all(leg.t == ((0,),) for leg in c.get_legs())
    #
    leg = yastn.Leg(config_U1, s=1, t=(0, 1, 2, 3), D=(1, 1, 1, 1))
    d = yastn.eye(config=config_U1, legs=leg)
    assert yastn.norm(d.broadcast(c, axes=0) - c) < tol
    assert yastn.norm(d @ c - c) < tol


def test_trace_lazy_threshold(config_kwargs):
    """ blocks without contributions are not stored, if the fraction of filled blocks is below lazy_threshold """
    thresholds = (0, 0.4, 0.5, 0.6, 1)
    for lazy_threshold in thresholds:
        for lazy_config in thresholds:
            config_U1 = yastn.make_config(sym='U1', **{**config_kwargs, 'lazy_threshold': lazy_config})
            #
            # legs of the result allow 4 blocks, and 2 of them are filled; each with contributions from two blocks
            filled, allowed = ((0, 0, 0, 0), (1, 2, 1, 2)), ((0, 0, 0, 0), (0, 2, 0, 2), (1, 0, 1, 0), (1, 2, 1, 2))
            a = yastn.Tensor(config=config_U1, s=(1, -1, 1, 1, -1, -1))
            for t in (0, 1):
                for ts in filled:
                    a.set_block(ts=(t, t, *ts), Ds=(1, 1, 1, 1, 1, 1), val='ones')
            a = a.remove_zero_blocks()
            c0 = a.trace(axes=(0, 1))  # from config
            c1 = a.trace(axes=(0, 1), lazy_threshold=lazy_threshold)
            assert c0.get_blocks_charge() == (filled if lazy_config > 0.5 else allowed)
            assert c1.get_blocks_charge() == (filled if lazy_threshold > 0.5 else allowed)
            assert yastn.norm(c0 - c1) < tol


def test_trace_transpose_meta(config_kwargs):
    """ test trace with meta-fuse and transpose. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.rand(config=config_U1, s=(-1, 1, 1, -1, 1, -1),
                  t=((0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
                  D=((1, 2), (3, 4), (5, 6), (3, 4), (1, 2), (7, 8)))
    #
    af = a.fuse_legs(axes=((1, 4), 5, (3, 0), 2), mode='meta')
    assert af.trans == (1, 4, 5, 3, 0, 2)
    #
    aft = af.trace(axes=(2, 0))
    at = a.trace(axes=((1, 4), (3, 0)))
    assert yastn.norm(aft - at.T) < tol  # == 0.0


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_trace_fusions(config_kwargs, remove_blocks):
    """ test trace of meta-fused and hard-fused tensors. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg1 = yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(1, 2, 3))
    leg2 = yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(4, 5, 6))

    # meta-fusion

    a = yastn.randR(config=config_U1, legs=[leg1.conj(), leg2, leg1, leg2.conj(), leg1, leg2.conj()])
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    af = yastn.fuse_legs(a, axes=((1, 2), (3, 0), (4, 5)), mode='meta')
    b = trace_vs_numpy(a, axes=((1, 2), (3, 0)))
    bf = trace_vs_numpy(af, axes=(0, 1)).unfuse_legs(axes=0)
    assert yastn.norm(bf - b) < tol

    # hard-fusion

    a = yastn.randC(config=config_U1, legs=[leg1.conj(), leg2, leg1, leg2.conj(), leg1, leg2.conj()])
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    af = yastn.fuse_legs(a, axes=((1, 2), (3, 0), (4, 5)), mode='hard')
    b = trace_vs_numpy(a, axes=((1, 2), (3, 0)))
    bf = trace_vs_numpy(af, axes=(0, 1)).unfuse_legs(axes=0)
    assert yastn.norm(bf - b) < tol

    legs = [yastn.Leg(config_U1, s=-1, t=(-1, 1), D=(1, 2)),
            yastn.Leg(config_U1, s=1, t=(-1, 2), D=(4, 6)),
            yastn.Leg(config_U1, s=1, t=(-1, 1), D=(1, 2)),
            yastn.Leg(config_U1, s=-1, t=(1, 2), D=(5, 6)),
            yastn.Leg(config_U1, s=1, t=(1, 2), D=(3, 4))]
    a = yastn.rand(config=config_U1, legs=legs)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    af = yastn.fuse_legs(a, axes=((1, 2), (3, 0), 4), mode='hard')
    b = trace_vs_numpy(a, axes=((1, 2), (3, 0)))
    bf = trace_vs_numpy(af, axes=(0, 1))
    assert yastn.norm(bf - b) < tol

    a = yastn.Tensor(config=config_U1, s=(1, -1, 1, 1, -1, -1))
    a.set_block(ts=(1, 2, 0, 2, 1, 0), Ds=(2, 3, 4, 3, 2, 4), val='rand')
    a.set_block(ts=(2, 1, 1, 1, 2, 1), Ds=(6, 5, 4, 5, 6, 4), val='rand')
    a.set_block(ts=(3, 2, 1, 2, 2, 2), Ds=(1, 3, 4, 3, 6, 2), val='rand')
    af = yastn.fuse_legs(a, axes=((0, 1), 2, (4, 3), 5), mode='hard')
    b = trace_vs_numpy(a, axes=((0, 1), (4, 3)))
    bf = trace_vs_numpy(af, axes=(0, 2))
    assert yastn.norm(bf - b) < tol

    aff = yastn.fuse_legs(af, axes=((0, 1), (2, 3)), mode='hard')
    b = trace_vs_numpy(a, axes=((0, 1, 2), (4, 3, 5)))
    bff = trace_vs_numpy(aff, axes=(0, 1))
    assert yastn.norm(bff - b) < tol

    a = yastn.Tensor(config=config_U1, s=(1, -1, 1, -1, 1, -1, 1, -1))
    a.set_block(ts=(1, 1, 2, 2, 0, 0, 1, 1), Ds=(1, 1, 2, 2, 4, 4, 1, 1), val='rand')
    a.set_block(ts=(2, 1, 1, 2, 0, 0, 1, 1), Ds=(2, 1, 1, 2, 4, 4, 1, 1), val='rand')
    a.set_block(ts=(3, 1, 1, 2, 1, 1, 0, 1), Ds=(3, 1, 1, 2, 1, 1, 4, 1), val='rand')
    af = yastn.fuse_legs(a, axes=((0, 2), (1, 3), (4, 6), (5, 7)), mode='hard')
    aff = yastn.fuse_legs(af, axes=((0, 2), (1, 3)), mode='hard')

    b = trace_vs_numpy(a, axes=((0, 2, 4, 6), (1, 3, 5, 7)))
    bf = trace_vs_numpy(af, axes=((0, 2), (1, 3)))
    bff = trace_vs_numpy(aff, axes=(0, 1))
    assert yastn.norm(b - bf) < tol
    assert yastn.norm(b - bff) < tol

    b2 = trace_vs_numpy(a, axes=((0, 2), (1, 3)))
    bf2 = trace_vs_numpy(af, axes=(0, 1))
    bf2 = bf2.unfuse_legs(axes=(0, 1)).transpose(axes=(0, 2, 1, 3))
    assert yastn.norm(b2 - bf2) < tol


def test_trace_exceptions(config_kwargs):
    """ test trigerring some expections """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    t1, D1, D2 = (0, 1), (2, 3), (4, 5)
    a = yastn.ones(config=config_U1, s=(-1, -1, -1, 1, 1, 1),
                t=[t1, t1, t1, t1, t1, t1], D=[D1, D2, D2, D2, D2, D2])
    with pytest.raises(yastn.YastnError,
                       match='Axis outside of tensor ndim.'):
        a.trace(axes=(0, 6))
    with pytest.raises(yastn.YastnError,
                       match="The same axis in axes"):
        a.trace(axes=((0, 1, 2), (2, 3, 4)))  # The same axis in axes[0] and axes[1]
    with pytest.raises(yastn.YastnError,
                       match="Repeated axis in axes"):
        a.trace(axes=((1, 2), (3, 3)))  # Repeated axis in axes[0] or axes[1].
    with pytest.raises(yastn.YastnError,
                       match="indicate different number of legs."):
        a.trace(axes=((0, 1, 2), (3, 4)))  # axes[0] and axes[1] indicate different number of legs.
    with pytest.raises(yastn.YastnError,
                       match="Signatures do not match."):
        a.trace(axes=((1, 3), (2, 4)))
    with pytest.raises(yastn.YastnError,
                       match="Bond dimensions of some charges do not match."):
        a.trace(axes=((0, 1, 2), (3, 4, 5)))
    with pytest.raises(yastn.YastnError,
                       match="Indicated axes of two tensors have different number of meta-fused legs or sub-fusions order."):
        b = a.fuse_legs(axes=((0, 1, 2), (3, 4), 5), mode='meta')
        b.trace(axes=(0, 1))
    with pytest.raises(yastn.YastnError,
                       match="Signatures do not match."):
        b = a.fuse_legs(axes=(0, (1, 3), (2, 4), 5), mode='meta')
        b.trace(axes=(1, 2))
    with pytest.raises(yastn.YastnError,
                       match="Indicated axes of two tensors have different number of hard-fused legs or sub-fusions order."):
        b = a.fuse_legs(axes=((0, 1, 2), (3, 4), 5), mode='hard')
        b.trace(axes=(0, 1))
    with pytest.raises(yastn.YastnError,
                       match="Signatures of hard-fused legs do not match."):
        b = a.fuse_legs(axes=(0, (1, 3), (4, 5), 2), mode='hard')
        b.trace(axes=(1, 2))


@pytest.mark.skipif("'torch' not in config.getoption('--backend')", reason="Uses torch.autograd.")
@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_trace_backward(config_kwargs, remove_blocks, dtype):
    """
    Gradient of trace.

    Trace is a linear function, hence for the gradient g of vdot(b, trace(a)) over a,
    vdot(g, x) = vdot(b, trace(x)) for any tensor x.
    """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg0 = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(2, 3, 4))
    leg1 = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(3, 1, 2))
    a = yastn.rand(config=config_U1, legs=[leg0, leg1, leg1.conj(), leg0.conj()], dtype=dtype)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    af = a.fuse_legs(axes=((0, 1), (3, 2)), mode='hard')

    for c, axes in [(a, (1, 2)), (a, (3, 0)), (a, ((0, 1), (3, 2))), (af, (0, 1))]:
        c = c.clone().detach()
        x = yastn.rand_like(c)
        b = yastn.rand_like(c.trace(axes=axes))
        c.requires_grad_(True)
        yastn.vdot(b, c.trace(axes=axes)).real.backward()
        ref = yastn.vdot(b, x.trace(axes=axes)).real
        assert abs(ref) > tol
        assert abs(yastn.vdot(c.grad(), x).real - ref) < tol * c.size


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
