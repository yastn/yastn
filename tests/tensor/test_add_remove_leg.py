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
""" yastn.add_leg() yastn.remove_leg() """
import pytest
import yastn

tol = 1e-12  #pylint: disable=invalid-name


def _test_add_remove_leg(a):
    """ run a sequence of adding and removing axis operations. """
    b = yastn.add_leg(a)  # new axis with s=-1 added as the last one;
    assert b.is_consistent()
    assert not yastn.are_independent(a, b)  # do not copy data
    assert b.config.sym.zero() == b.struct.n  # tensor charge is set here to 0
    b = b.add_leg(axis=1, s=1)
    b.is_consistent()

    c = b.remove_leg()  # removes last axis by default
    assert c.is_consistent()
    assert c.struct.n == a.struct.n
    c = c.remove_leg(axis=1)
    assert c.is_consistent()
    assert yastn.norm(a - c) < tol


def test_add_leg_basic(config_kwargs):
    """ add_leg for various symmetries """
    # dense
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    a = yastn.rand(config=config_dense, s=(-1, 1, 1, -1), D=(2, 3, 4, 5))
    _test_add_remove_leg(a)

    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.Tensor(config=config_U1, s=(-1, 1), n=-1)
    a.set_block(ts=(1, 0), Ds=(1, 1), val=1)  # creation operator
    b = yastn.Tensor(config=config_U1, s=(-1, 1), n=1)
    b.set_block(ts=(0, 1), Ds=(1, 1), val=1)  # annihilation operator
    _test_add_remove_leg(a)
    _test_add_remove_leg(b)

    ab1 = yastn.tensordot(a, b, axes=((), ()))  # outer product
    a = a.add_leg(s=1)
    b = b.add_leg(s=-1)
    ab2 = yastn.tensordot(a, b, axes=(2, 2))
    assert yastn.norm(ab1 - ab2) < tol

    # Z2xU1
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    legs = [yastn.Leg(config_Z2xU1, s=-1, t=[(0, 0), (1, 0), (0, 2), (1, 2)], D=(1, 2, 2, 4)),
            yastn.Leg(config_Z2xU1, s=1, t=[(0, -2), (0, 2)], D=(2, 3)),
            yastn.Leg(config_Z2xU1, s=1, t=[(0, -2), (0, 0), (0, 2), (1, -2), (1, 0), (1, 2)], D=(2, 4, 6, 3, 6, 9))]
    a = yastn.rand(config=config_Z2xU1, n=(1, 2), legs=legs)
    assert a.get_shape() == (9, 3, 25)
    _test_add_remove_leg(a)

    # new axis with tensor charge set by hand.
    a = a.add_leg(s=-1, axis=0, t=(0, 2))
    assert a.struct.n == (1, 0)
    a.is_consistent()
    a = a.add_leg(s=1, t=(1, 0))
    assert a.struct.n == (0, 0)
    a.is_consistent()

    # mix adding/removing axes with fusions
    assert a.get_shape() == (1, 9, 3, 25, 1)
    a = a.fuse_legs(axes=((1, 0), 2, (3, 4)), mode='hard')
    assert a.get_shape() == (9, 3, 25)
    a = a.fuse_legs(axes=((0, 1), 2), mode='meta')
    assert a.get_shape() == (27, 25)

    a = a.add_leg(axis=1)
    assert a.get_shape() == (27, 1, 25)
    a = a.add_leg(axis=3)
    assert a.get_shape() == (27, 1, 25, 1)
    a = a.unfuse_legs(axes=0)
    assert a.get_shape() == (9, 3, 1, 25, 1)
    a = a.unfuse_legs(axes=(0, 3))
    assert a.get_shape(native=True) == (9, 1, 3, 1, 25, 1, 1)
    a.is_consistent()


def test_add_leg_fused(config_kwargs):
    """ add_leg combined with fusion """
    config = yastn.make_config(sym='U1', **config_kwargs)
    leg0m = yastn.Leg(config, s=-1, t=(-1,), D=(1,))
    leg0z = yastn.Leg(config, s=1, t=(0,), D=(1,))
    leg0p = yastn.Leg(config, s=-1, t=(1,), D=(1,))
    leg1 = yastn.Leg(config, s=1, t=(-1, 0, 1), D=(2, 3, 4))

    legs = [leg1.conj(), leg0z, leg0m, leg0p, leg1]
    a = yastn.ones(config=config, legs=legs)
    #
    # test with fusions and transposition
    #
    for mode, mfs in [('hard', ((1,), (1,), (1,), (1,))),
                      ('meta', ((3, 1, 2, 1, 1), (1,), (3, 1, 2, 1, 1), (1,)))]:
        b = a.fuse_legs(axes=((2, 3), 1, 0, 4), mode=mode)
        b = b.fuse_legs(axes=((1, 0), 2, 3), mode=mode)
        legf = b.get_legs(axes=0)

        c = b.add_leg(axis=2, leg=legf)

        assert legf == c.get_legs(axes=2)
        assert c.mfs == mfs

        # negative axis is counted in the resulting tensor
        for axis in range(4):
            d0 = b.add_leg(axis=axis, leg=legf)
            d1 = b.add_leg(axis=axis - 4, leg=legf)
            assert d1.ndim == 4
            assert d1.mfs == d0.mfs
            assert d1.get_legs() == d0.get_legs() == b.get_legs()[:axis] + (legf,) + b.get_legs()[axis:]
            assert yastn.norm(d1 - d0) < tol
            assert yastn.norm(d1.remove_leg(axis=axis) - b) < tol
        assert b.add_leg(leg=legf).get_legs() == b.get_legs() + (legf,)  # default is axis=-1

        c = c.unfuse_legs(axes=(0, 2))
        c = c.unfuse_legs(axes=(1, 4))

        if mode == 'meta':
            assert c.trans == (1, 2, 3, 0, 4, 5, 6, 7)
        else:
            assert c.trans == (0, 1, 2, 3, 4, 5, 6, 7)
        legc1 = c.get_legs()
        legc2 = [leg0z, leg0m, leg0p, leg1.conj(), leg0z, leg0m, leg0p, leg1]
        assert all(l1 == l2 for l1, l2 in zip(legc1, legc2))


def test_operators_chain(config_kwargs):
    """
    Consider a sequence of operators "cp cp c cp"
    add virtual legs connecting them, starting from the end.
    """
    config = yastn.make_config(sym='U1', **config_kwargs)
    cp = yastn.Tensor(config=config, s=(1, -1), n=1)
    cp.set_block(ts=(1, 0), Ds=(1, 1), val=1)
    c = yastn.Tensor(config=config, s=(1, -1), n=-1)
    c.set_block(ts=(0, 1), Ds=(1, 1), val=1)

    nn = c.config.sym.zero()
    o4 = yastn.add_leg(cp, axis=1, t=nn, s=1)
    nn = o4.n
    o4 = yastn.add_leg(o4, axis=0, s=-1)
    assert nn == (1,)

    o3 = yastn.add_leg(c, axis=1, t=nn, s=1)
    nn = o3.n
    o3 = yastn.add_leg(o3, axis=0, s=-1)
    assert nn == (0,)

    o2 = yastn.add_leg(cp, axis=1, t=nn, s=1)
    nn = o2.n
    o2 = yastn.add_leg(o2, axis=0, s=-1)
    assert nn == (1,)

    o1 = yastn.add_leg(cp, axis=1, t=nn, s=1)
    o1 = yastn.add_leg(o1, axis=0, s=-1)
    nn = o1.get_legs(axes=0).t[0]
    assert nn == (2,)

    T1 = yastn.ncon([cp, cp, c, cp], [(-1, -5), (-2, -6), (-3 ,-7), (-4, -8)])
    T2 = yastn.ncon([o1, o2, o3, o4], [(-0, -1, 1, -5), (1, -2, 2, -6), (2, -3, 3, -7), (3, -4, -9, -8)])
    T2 = yastn.remove_leg(T2, axis=9)
    T2 = yastn.remove_leg(T2, axis=0)
    assert yastn.norm(T1 - T2) < tol
    assert T1.n == (2,)
    #
    # remove fused leg of dim=1; with transpose
    T1 = T1.consume_transpose()  # ncon might leave a pending transpose
    T3 = T1.fuse_legs(axes=((1, 4, (2, 5, 3), 6, 0, 7)), mode='hard')
    T4 = T1.fuse_legs(axes=((1, 4, (2, 5, 3), 6, 0, 7)), mode='meta')
    T3 = T3.remove_leg(axis=2)
    T4 = T4.remove_leg(axis=2)
    assert T3.trans == (0, 1, 2, 3, 4)
    assert T4.trans == (1, 2, 3, 0, 4)
    assert yastn.norm(T3 - T4) < tol
    #
    # special case when there are no blocks in the tensor
    a = yastn.Tensor(config=config, s=(1, -1, 1, -1), n=1)
    a = a.remove_leg(axis=1)
    assert a.s == (1, 1, -1)
    a = a.remove_leg(axis=1)
    assert a.s == (1, -1)
    assert a.n == (1,)


def test_add_leg_exceptions(config_kwargs):
    """ handling exceptions in yastn.add_leg()"""
    config = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config, s=1, t=(-1, 0, 1), D=(2, 3, 4))
    with pytest.raises(yastn.YastnError, match="Cannot add axis to a diagonal tensor"):
        a = yastn.eye(config=config, legs=[leg, leg.conj()])
        a.add_leg(s=1)
    with pytest.raises(yastn.YastnError, match="does not match the number of symmetry charges"):
        a = yastn.ones(config=config, n=1, legs=[leg, leg.conj()])
        a.add_leg(s=1, t=(1, 0))
    with pytest.raises(yastn.YastnError, match="Signature of the new axis should be 1 or -1"):
        a = yastn.ones(config=config, n=1, legs=[leg, leg.conj()])
        a.add_leg(s=2)
    with pytest.raises(yastn.YastnError, match="Only the leg of dimension one can be added to the tensor"):
        a = yastn.ones(config=config, legs=[leg, leg.conj()])
        new_leg = yastn.Leg(config, s=1, t=(-1,), D=(2,))
        a.add_leg(axis=1, leg=new_leg)
    with pytest.raises(yastn.YastnError, match="Only the leg of dimension one can be added to the tensor"):
        a = yastn.ones(config=config, legs=[leg, leg.conj()])
        new_leg = yastn.Leg(config, s=1, t=(), D=())
        a.add_leg(axis=1, leg=new_leg)
    with pytest.raises(yastn.YastnError, match="Only the leg of dimension one can be added to the tensor"):
        a = yastn.ones(config=config, legs=[leg, leg.conj()])
        new_leg = yastn.Leg(config, s=1, t=(-1, 0), D=(1, 1))
        a.add_leg(axis=1, leg=new_leg)


def test_remove_leg_no_blocks(config_kwargs):
    """ without blocks, the charge of the leg can be lost; the leg is then removed as if its charge was zero """
    config = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.Tensor(config=config, s=(1, -1), n=1)  # no blocks
    b = a.add_leg(axis=2, s=-1)
    assert b.n == (0,) and b.get_legs(axes=2).t == ((1,),)
    c = b.remove_leg(axis=2)
    assert c.is_consistent()
    assert c.n == a.n == (1,)

    b = b.remove_zero_blocks()  # keeps only charges that appear in the blocks
    assert b.n == (0,) and b.get_legs(axes=2).t == ()
    c = b.remove_leg(axis=2)
    assert c.is_consistent()
    assert c.n == (0,)

    a.set_block(ts=(1, 0), Ds=(1, 1), val=1)  # the same sequence for a tensor with a block recovers its charge
    c = a.add_leg(axis=2, s=-1).remove_zero_blocks().remove_leg(axis=2)
    assert c.n == a.n == (1,)
    assert yastn.norm(a - c) < tol


def test_remove_leg_exceptions(config_kwargs):
    """ handling exceptions in yastn.remove_leg()"""
    config = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config, s=1, t=(-1, 0, 1), D=(2, 3, 4))
    with pytest.raises(yastn.YastnError, match="Cannot remove axis to a diagonal tensor"):
        a = yastn.eye(config=config, legs=[leg, leg.conj()])
        a.remove_leg(axis=1)
    with pytest.raises(yastn.YastnError, match="Cannot remove axis of a scalar tensor"):
        a = yastn.ones(config=config, n=1, legs=[leg, leg.conj()])
        scalar = yastn.tensordot(a, a, axes=((0, 1), (0, 1)), conj=(0, 1))
        _ = scalar.remove_leg(axis=0)
    with pytest.raises(yastn.YastnError, match="Axis to be removed must have single charge of dimension one"):
        a = yastn.ones(config=config, legs=[leg, leg.conj(), leg, leg])
        _ = a.remove_leg(axis=1)
    with pytest.raises(yastn.YastnError, match="Axis to be removed must have single charge of dimension one"):
        leg2 = yastn.Leg(config, s=1, t=(0,), D=(2,))  # single charge, but dimension two
        a = yastn.ones(config=config, legs=[leg, leg.conj(), leg2])
        _ = a.remove_leg(axis=2)


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0",   "--tensordot_policy", "no_fusion"])
