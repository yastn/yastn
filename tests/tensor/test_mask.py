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
""" Test yastn.mask() """
import numpy as np
import pytest
import yastn

tol = 1e-12  #pylint: disable=invalid-name


def test_mask_basic(config_kwargs):
    """ series of tests for apply_mask """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    config_U1.backend.random_seed(seed=0)  # fix random seed for testing

    # U1 symmetry
    leg1 =  yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(7, 8, 9))
    leg2 =  yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(5, 6, 7))
    a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1, leg2.conj()])

    legd =  yastn.Leg(config_U1, s=1, t=(-1, 1), D=(7, 8))
    b0 = yastn.rand(config=config_U1, isdiag=True, legs=legd)

    b = b0.copy()  # create a mask by hand
    b[(-1, -1)] = b[(-1, -1)] < -2  # all false
    b[(1, 1)] = b[(1, 1)] > 0  # some true
    tr_b = b.trace(axes=(0, 1)).item()

    c = b.apply_mask(a, axes=2)

    # application of the mask should leave a single charge (1,) on this leg
    l = c.get_legs(axes=2)
    assert l.t == ((1,),) and l[(1,)] == tr_b  # in second checks the bond dimension

    d0 = b.apply_mask(b0, axes=0)
    d1 = b.apply_mask(b0, axes=-1)
    assert yastn.norm(d0 - d1) < tol
    l = d1.get_legs(axes=1)
    assert l.t == ((1,),) and l[(1,)] == tr_b

    # apply the same mask on 2 tensors
    d2, c2 = b.apply_mask(b0, a, axes=(-1, 2))
    assert (d2 - d0).norm() < tol
    assert (c2 - c).norm() < tol

    # mask with transpose and meta
    af = a.fuse_legs(axes=(3, (1, 0), 2), mode='meta')
    assert af.trans == (3, 1, 0, 2)
    rfa = b.apply_mask(af, axes=2)
    assert rfa.trans == (3, 1, 0, 2)
    ra = b.apply_mask(a, axes=2)
    raf = ra.fuse_legs(axes=(3, (1, 0), 2), mode='meta')
    assert (raf - rfa).norm() < tol

    # broadcast with transposed diag -- transpose is ignored
    bt = b.T
    assert bt.trans == (1, 0)
    r1 = b.broadcast(a, axes=2)
    r2 = bt.broadcast(a, axes=2)
    assert (r1 - r2).norm() < tol

    # Z2xU1 symmetry
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    legs = [yastn.Leg(config_Z2xU1, s=-1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(6, 3, 9, 6)),
            yastn.Leg(config_Z2xU1, s=-1, t=((0, 0), (0, 2)), D=(3, 2)),
            yastn.Leg(config_Z2xU1, s=1, t=((0, 1), (1, 0), (0, 0), (1, 1)), D=(4, 5, 6, 3)),
            yastn.Leg(config_Z2xU1, s=1, t=((0, 0), (0, 2)), D=(2, 3))]
    a = yastn.rand(config=config_Z2xU1, legs=legs)

    # diagonal tensor exactly matching first leg of a
    b = yastn.rand(config=config_Z2xU1, isdiag=True, legs=legs[0])

    b[(0, 0, 0, 0)] *= 0  # put block (0, 0, 0, 0) in diagonal b to 0.

    bgt = b > 0
    blt = b < 0
    bge = b >= 0
    ble = b <= 0
    assert bgt.trace().item() + ble.trace().item() == blt.trace().item() + bge.trace().item() == b.get_shape(axes=0)
    assert bgt.yastn_dtype == 'bool'
    assert all(bgt.bitwise_not().data == ble.data)

    for bb in [bgt, blt, bge, ble]:
        bnd_dim = bb.trace(axes=(0, 1)).item()
        c = bb.apply_mask(a, axes=0)
        l = c.get_legs(axes=0)
        assert sum(l.D) == bnd_dim

    assert blt.apply_mask(bge, axes=0).trace() < tol  # == 0.
    assert ble.apply_mask(bgt, axes=1).trace() < tol  # == 0.


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_mask_vs_broadcast_vs_tensordot(config_kwargs, remove_blocks):
    """ contract 4-leg tensor with 2-leg mask using apply_mask, broadcast, tensordot, diag, trace. """
    #
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(1, 2, 3))]

    a = yastn.rand(config=config_U1, legs=legs)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)

    leg_diag = yastn.Leg(config_U1, s=-1, t=(0, 1, 2), D=(2, 3, 4))
    b = yastn.randR(config=config_U1, legs=leg_diag, isdiag=True)
    b = (b > 0)  # create a mask eliminating roughly half of the elements
    #
    c1 = yastn.tensordot(a, b, axes=((1, 3), (0, 1)))
    #
    c2 = yastn.tensordot(a, b.diag(), axes=((1, 3), (0, 1)))
    #
    tmp = b.apply_mask(a, axes=1)
    tmp = b.apply_mask(tmp, axes=3)
    c3 = tmp.trace(axes=(1, 3))
    #
    tmp = b.broadcast(a, axes=1)
    tmp = b.broadcast(tmp, axes=3)
    c4 = tmp.trace(axes=(1, 3))
    #
    assert (c1 - c2).norm() < tol
    assert (c1 - c3).norm() < tol
    assert (c1 - c4).norm() < tol


def test_mask_exceptions(config_kwargs):
    """ trigger exceptions for apply_mask """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legd =  yastn.Leg(config_U1, s=1, t=(-1, 1), D=(8, 8))
    a = yastn.rand(config=config_U1, isdiag=True, legs=legd)
    a_nondiag = a.diag()

    leg1 = yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(7, 8, 9))
    leg2 = yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(5, 6, 7))
    b = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1, leg2.conj()])

    with pytest.raises(yastn.YastnError):
        _ = a_nondiag.apply_mask(b, axes=2)
        # First tensor should be diagonal.
    with pytest.raises(yastn.YastnError):
        bmf = b.fuse_legs(axes=(0, (1, 2), 3), mode='meta')
        _ = a.apply_mask(bmf, axes=1)
        # Second tensor`s leg specified by axes cannot be fused.
    with pytest.raises(yastn.YastnError):
        bhf = b.fuse_legs(axes=(0, (1, 2), 3), mode='hard')
        _ = a.apply_mask(bhf, axes=1)
        # Second tensor`s leg specified by axes cannot be fused.
    with pytest.raises(yastn.YastnError):
        _, _ = a.apply_mask(b, b, axes=[2, 2, 1])
        # There should be exactly one axis for each tensor to be projected.


@pytest.mark.parametrize("Dmask", [2, 5])
def test_mask_wrong_size(config_kwargs, Dmask):
    """ mask has to match dimensions of the leg for all shared charges """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg0 = yastn.Leg(config_U1, s=1, t=(0, 1), D=(3, 2))
    leg1 = yastn.Leg(config_U1, s=1, t=(0, 1), D=(4, 6))
    a = yastn.rand(config=config_U1, legs=[leg0, leg1.conj()])
    d = yastn.eye(config=config_U1, legs=leg0)

    # dimension of charge 0 is Dmask, while it is 3 in leg0; the last element is kept
    wrong = yastn.Tensor(config=config_U1, s=(1, -1), isdiag=True)
    wrong.set_block(ts=0, Ds=Dmask, val=[0] * (Dmask - 1) + [1])
    wrong.set_block(ts=1, Ds=2, val=[1, 1])

    for x, ax in [(a, 0), (a.T, 1), (a.conj(), 0), (a.consume_transpose(), 0), (d, 0), (d, 1)]:
        with pytest.raises(yastn.YastnError, match="apply_mask: .*do not match"):
            wrong.apply_mask(x, axes=ax)
    with pytest.raises(yastn.YastnError, match="apply_mask: .*do not match"):
        wrong.apply_mask(d, a, axes=(0, 0))

    # charges that are present only in the mask, or only in the tensor, are fine
    mask = yastn.Tensor(config=config_U1, s=(1, -1), isdiag=True)
    mask.set_block(ts=0, Ds=3, val=[1, 0, 1])
    mask.set_block(ts=2, Ds=Dmask, val=[1] * Dmask)
    r = mask.apply_mask(a, axes=0)
    assert r.is_consistent()
    assert r.get_legs(axes=0).tD == {(0,): 2}
    assert np.allclose(r.to_numpy(), a.to_numpy()[[0, 2], :4])


@pytest.mark.skipif("'torch' not in config.getoption('--backend')", reason="Uses torch.autograd.gradcheck().")
def test_mask_backward(config_kwargs):
    import torch

    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    config_U1.backend.random_seed(seed=0)

    leg0 =  yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(2, 3, 4))
    leg1 =  yastn.Leg(config_U1, s=1, t=(-2, -1, 0), D=(4, 2, 3))

    a = yastn.rand(config=config_U1, legs=[leg0, leg0, leg0.conj(), leg0.conj()])
    m0 = yastn.rand(config=config_U1, isdiag=True, legs=leg0) > 0
    m1 = yastn.rand(config=config_U1, isdiag=True, legs=leg1) > 0

    target_block = (0, 0, 0, 0)
    target_block_size = a[target_block].size()

    def test_f(block):
        a[target_block] = block
        b = yastn.apply_mask(m0, a, axes=0)
        c = yastn.apply_mask(m1, b, axes=2)
        res = c.norm()
        return res

    op_args = (torch.randn(target_block_size, dtype=a.get_dtype(), requires_grad=True),)
    assert torch.autograd.gradcheck(test_f, op_args, eps=1e-6, atol=1e-4, check_undefined_grad=False)


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0", "--backend", "torch"])
    pytest.main([__file__, "-vs", "--durations=0", "--tensordot_policy", "no_fusion"])
    pytest.main([__file__, "-vs", "--durations=0", "--tensordot_policy", "fuse_to_matrix"])
    pytest.main([__file__, "-vs", "--durations=0", "--tensordot_policy", "fuse_contracted"])
