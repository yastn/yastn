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
""" Test: yastn.Leg, get_legs() """
import numpy as np
import pytest
import yastn

tol = 1e-12  #pylint: disable=invalid-name


def test_leg_basic(config_kwargs):
    # LegBasic should strictly use tuples for charges
    leg0 = yastn.LegBasic(s=1, t=((-1,), (0,), (1,)), D=(2, 3, 4))
    leg1 = yastn.LegBasic(s=1, t=((-1,), (1,), (2,)), D=(2, 3, 4))
    leg2 = yastn.LegBasic(s=1, t=((-2,), (0,), (2,)), D=(2, 3, 4))
    leg3 = yastn.LegBasic(s=1)
    #
    legc = leg0.conj()
    assert leg0.s == -legc.s
    assert leg0.tD == legc.tD
    #
    assert not leg0.are_consistent(leg1, sgn=1)
    assert leg0.are_consistent(leg2, sgn=1)
    assert leg2.are_consistent(legc)
    assert (-1,) in leg0 and (-2,) not in leg0
    #
    leg02u = leg0.union(leg2)
    assert leg02u == yastn.LegBasic(s=1, t=((-2,), (-1,), (0,), (1,), (2,)), D=(2, 2, 3, 4, 4))
    leg02i = leg0.intersection(leg2)
    assert leg02i == yastn.LegBasic(s=1, t=((0,),), D=(3,))
    assert leg0.union(leg3) == leg0
    assert leg0.intersection(leg3) == leg3
    #
    assert leg2.add_charge((1,), 5) == yastn.LegBasic(s=1, t=((-2,), (0,), (1,), (2,)), D=(2, 3, 5, 4))
    assert leg2.add_charge((0,), 5) == yastn.LegBasic(s=1, t=((-2,), (0,), (2,)), D=(2, 5, 4))
    assert leg3.add_charge((0,), 5) == yastn.LegBasic(s=1, t=((0,),), D=(5,))


def test_leg(config_kwargs):
    """ basic operations with yastn.Leg"""
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(2, 3, 4))
    assert str(leg) == 'Leg(sym=U1, s=1, t=((-1,), (0,), (1,)), D=(2, 3, 4), hist=o)'

    # flipping signature
    legc = leg.conj()
    assert leg.s == -legc.s
    assert not leg.is_fused()
    assert str(legc) == 'Leg(sym=U1, s=-1, t=((-1,), (0,), (1,)), D=(2, 3, 4), hist=o)'

    # order of provided charges (with corresponding bond dimensions) does not matter
    leg_unsorted = yastn.Leg(config_U1, s=1, t=(1, 0, -1), D=(4, 3, 2))
    assert leg_unsorted == leg
    assert hash(leg_unsorted) == hash(leg)

    legs = (yastn.Leg(config_U1, s=-1, t=(-2, 0, 2), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(0, 4), D=(2, 4)),
            yastn.Leg(config_U1, s=1, t=(-2, 0, 2), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(0,), D=(1,)))

    a = yastn.ones(config=config_U1, legs=legs)
    assert a.get_legs() == legs

    assert legs[0].are_consistent(legs[1])
    assert legs[0].are_consistent(legs[2])
    assert not legs[0].are_consistent(legs[3])

    assert yastn.legs_union(legs[1], legs[2]) == yastn.Leg(config_U1, s=1, t=(-2, 0, 2, 4), D=(1, 2, 3, 4))
    assert a.get_legs(-1) == a.get_legs(3)

    leg0 = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    leg1 = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 4))
    leg = yastn.leg_product(leg0, leg1)
    assert str(leg) == 'Leg(sym=U1, s=1, t=((0,), (1,), (2,)), D=(4, 14, 12), hist=p(oo))'
    assert leg.is_fused()
    leg0u, leg1u = yastn.undo_leg_product(leg)
    assert leg0u == leg0
    assert leg1u == leg1


def check_gaussian_distribution(leg, nc, sigma, D_total, period=None):
    assert sum(leg.D) == D_total
    distance = [abs(t[0] - nc) for t in leg.t]
    if period:
        distance = [min(d, period - d) for d in distance]
    ref = [np.exp(d ** 2 / (-2 * sigma ** 2)) for d in distance]
    ref = np.array(ref) / sum(ref)
    dis = np.array(leg.D) / D_total
    assert np.linalg.norm(ref - dis) < 0.1


def test_gaussian_leg(config_kwargs):
    #
    config_Z3 = yastn.make_config(sym='Z3', **config_kwargs)
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    #
    config_U1.backend.random_seed(seed=0)
    for D_total in [1024, 2043]:
        for method in ['round', 'rand']:
            for sigma in [1, 2]:
                leg = yastn.gaussian_leg(config_U1, n=0, s=1, D_total=D_total, sigma=sigma, method=method)
                check_gaussian_distribution(leg, nc=0, sigma=sigma, D_total=D_total)
                #
                leg = yastn.gaussian_leg(config_U1, s=1, D_total=D_total, sigma=sigma, method=method)
                check_gaussian_distribution(leg, nc=0, sigma=sigma, D_total=D_total)
                #
                leg = yastn.gaussian_leg(config_U1, n=1, s=1, D_total=D_total, sigma=sigma, method=method)
                check_gaussian_distribution(leg, nc=1, sigma=sigma, D_total=D_total)
                #
                leg = yastn.gaussian_leg(config_U1, s=1, n=0, D_total=D_total, sigma=sigma, nonnegative=True, method=method)
                check_gaussian_distribution(leg, nc=0, sigma=sigma, D_total=D_total)
                assert all(t[0] >= 0 for t in leg.t)
                #
                leg = yastn.gaussian_leg(config_U1, s=1, n=2.5, D_total=D_total, sigma=sigma, nonnegative=True, method=method)
                check_gaussian_distribution(leg, nc=2.5, sigma=sigma, D_total=D_total)
                assert all(t[0] >= 0 for t in leg.t)
                #
                leg = yastn.gaussian_leg(config_Z3, s=1, n=2, D_total=D_total, sigma=sigma, method=method)
                check_gaussian_distribution(leg, nc=2, sigma=sigma, D_total=D_total, period=3)
                assert leg.t == ((0,), (1,), (2,))
                #
                with pytest.raises(yastn.YastnError, match="is not consistent with provided symmetry"):
                    yastn.gaussian_leg(config_U1, n=(0, 0), D_total=D_total)
                #
                leg0 = yastn.Leg(config_U1, s=-1, t=(0, 1), D=(1, 1))
                # limit charges on random leg, to be consistent with provided legs (e.g. for creation of a tensor with 3 legs)
                leg = yastn.gaussian_leg(config_U1, s=1, n=0, D_total=D_total, legs=[leg0, leg0], sigma=sigma, method=method)
                check_gaussian_distribution(leg, nc=0, sigma=sigma, D_total=D_total)
                assert leg.t == ((0,), (1,), (2,))
                #
                leg = yastn.gaussian_leg(config_U1, s=1, n=1.5, D_total=D_total, legs=[leg0.conj(), leg0], sigma=sigma, method=method)
                check_gaussian_distribution(leg, nc=1.5, sigma=sigma, D_total=D_total)
                assert leg.t == ((-1,), (0,), (1,))
                #
                config_dense = yastn.make_config()
                leg_dense = yastn.gaussian_leg(config_dense, s=1, D_total=D_total, sigma=sigma, method=method)
                assert leg_dense.D == (D_total,) and leg_dense.t == ((),)
    #
    for config in (config_U1, config_dense):
        with pytest.raises(yastn.YastnError, match="gaussian_leg: method should be 'round' or 'rand'"):
            yastn.gaussian_leg(config, method='random')
        for method in ('round', 'rand'):
            with pytest.raises(yastn.YastnError, match="gaussian_leg: D_total should be a positive integer"):
                yastn.gaussian_leg(config, D_total=0, method=method)
        for sigma in (0, -1):
            with pytest.raises(yastn.YastnError, match="gaussian_leg: sigma should be positive"):
                yastn.gaussian_leg(config, sigma=sigma)
    #
    leg_12 = yastn.Leg(config_U1, s=1, t=(1, 2), D=(1, 1))
    leg_empty = yastn.Leg(config_U1, s=1, t=(), D=())
    for kwargs in (dict(n=-10, nonnegative=True),  # all charges within 4 * sigma from n are negative
                   dict(legs=[leg_12], nonnegative=True),  # legs allow charges -1 and -2
                   dict(legs=[leg0, leg_empty])):
        for method in ('round', 'rand'):
            with pytest.raises(yastn.YastnError, match="gaussian_leg: no charges are left"):
                yastn.gaussian_leg(config_U1, method=method, **kwargs)


def test_gaussian_leg_round(config_kwargs):
    """ Exact bond dimensions for method='round'. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    config_Z3 = yastn.make_config(sym='Z3', **config_kwargs)
    config_U1xU1 = yastn.make_config(sym='U1xU1', **config_kwargs)
    config_U1xU1xZ2 = yastn.make_config(sym='U1xU1xZ2', **config_kwargs)
    leg0 = yastn.Leg(config_U1, s=-1, t=(0, 1), D=(1, 1))
    leg_02 = yastn.Leg(config_Z3, s=-1, t=(0, 2), D=(1, 1))
    #
    for config, kwargs, tD in (
            (config_U1, dict(D_total=10), {-2: 1, -1: 2, 0: 4, 1: 2, 2: 1}),
            (config_U1, dict(D_total=8, n=1, sigma=2), {-2: 1, -1: 1, 0: 1, 1: 2, 2: 1, 3: 1, 4: 1}),
            (config_U1, dict(D_total=10, n=20), {18: 1, 19: 2, 20: 4, 21: 2, 22: 1}),
            # rounded dimensions sum up to less than D_total; increase the one with the largest deficit
            (config_U1, dict(D_total=9), {-2: 1, -1: 2, 0: 4, 1: 2}),
            (config_U1, dict(D_total=6, nonnegative=True), {0: 3, 1: 2, 2: 1}),
            # rounded dimensions sum up to more than D_total; decrease the one with the largest excess
            (config_U1, dict(D_total=11), {-1: 3, 0: 4, 1: 3, 2: 1}),
            (config_U1, dict(D_total=8, nonnegative=True), {0: 4, 1: 3, 2: 1}),
            # mean charge between two integers
            (config_U1, dict(D_total=10, n=0.5), {-1: 1, 0: 4, 1: 4, 2: 1}),
            (config_U1, dict(D_total=8, n=2.5), {1: 1, 2: 3, 3: 3, 4: 1}),
            (config_U1, dict(D_total=8, n=-1.5), {-3: 1, -2: 3, -1: 3, 0: 1}),
            # distance between charges is cyclic for Z3; charges 1 and 2 are equally distant from 0
            (config_Z3, dict(D_total=10), {0: 4, 1: 3, 2: 3}),
            (config_Z3, dict(D_total=8, n=1), {0: 2, 1: 4, 2: 2}),
            (config_Z3, dict(D_total=8, n=2), {0: 2, 1: 2, 2: 4}),
            (config_Z3, dict(D_total=8, n=-1), {0: 2, 1: 2, 2: 4}),
            (config_Z3, dict(D_total=16, n=1.5, sigma=0.5), {1: 8, 2: 8}),
            (config_Z3, dict(D_total=16, n=2.5, sigma=0.5), {0: 8, 2: 8}),
            (config_Z3, dict(D_total=10, legs=[leg_02]), {0: 6, 2: 4}),
            (config_Z3, dict(D_total=10, legs=[leg_02], s=-1), {0: 6, 1: 4}),
            # charges limited by the provided legs
            (config_U1, dict(D_total=10, legs=[leg0, leg0]), {0: 6, 1: 3, 2: 1}),
            (config_U1, dict(D_total=10, legs=[leg0, leg0], s=-1), {-2: 1, -1: 3, 0: 6}),
            # mean charge far from the allowed ones
            (config_U1, dict(D_total=10, legs=[leg0, leg0], n=100), {2: 10}),
            (config_U1, dict(D_total=10, legs=[leg0, leg0], n=-100), {0: 10}),
            (config_U1, dict(D_total=10, legs=[leg0, leg0], n=2000, sigma=40), {0: 1, 1: 2, 2: 7}),
            # a few charges
            (config_U1xU1xZ2, dict(D_total=10, n=(0, 0, 1), sigma=0.5), {(-1, 0, 1): 1, (0, -1, 1): 1, (0, 0, 0): 1, (0, 0, 1): 5,
                                                                         (0, 1, 1): 1, (1, 0, 1): 1}),
            (config_U1xU1, dict(D_total=10), {(-1, -1): 1, (-1, 0): 1, (-1, 1): 1, (0, -1): 1, (0, 0): 2,
                                              (0, 1): 1, (1, -1): 1, (1, 0): 1, (1, 1): 1})):
        leg = yastn.gaussian_leg(config, method='round', **kwargs)
        assert leg == yastn.Leg(config, s=kwargs.get('s', 1), t=tuple(tD.keys()), D=tuple(tD.values()))
    #
    # charges are limited to 4 * sigma from the mean
    leg = yastn.gaussian_leg(config_U1, D_total=10 ** 7)
    assert leg.t == tuple((t,) for t in range(-4, 5))
    assert sum(leg.D) == 10 ** 7


def test_leg_meta_fusion(config_kwargs):
    """ test get_leg with meta-fused tensor"""
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(2, 3, 4))
    a = yastn.ones(config=config_U1, legs=[leg, leg, leg, leg.conj(), leg.conj()])
    assert a.get_legs([1, 3, 2, 4]) == (leg, leg.conj(), leg, leg.conj())

    am = a.fuse_legs(axes=((0, 1), (2, 3), 4), mode='meta')
    amm = am.fuse_legs(axes=((0, 1), 2), mode='meta')
    legmm = amm.get_legs(0)

    assert legmm.mf == amm.mfs[0]
    assert legmm.legs == (leg, leg, leg, leg.conj())
    assert legmm.history() == 'm(m(oo)m(oo))'
    assert legmm.is_fused()
    assert 'LegMeta' in str(legmm)

    legt = amm.get_legs((0, 1))
    assert legt[0] == legmm
    assert legt[1] == leg.conj()

    bmm = yastn.ones(config=config_U1, legs=amm.get_legs())
    assert yastn.norm(amm - bmm) < tol

    a = yastn.ones(config=config_U1, s=(1, 1, 1, 1),
                  t=[(0, 1), (-1, 1), (-1, 0), (0,)],
                  D=[(2, 3), (1, 3), (1, 2), (2,)])
    legs = a.get_legs()

    a = a.fuse_legs(axes=((0, 1), (2, 3)), mode='meta')
    umlegs = yastn.legs_union(*a.get_legs())
    assert umlegs.legs[0] == yastn.legs_union(legs[0], legs[2])
    assert umlegs.legs[0] == yastn.legs_union(legs[1], legs[3])

    ll = a.get_legs()
    assert ll[0].are_consistent(ll[1], sgn=1)
    assert not ll[0].are_consistent(leg)


def test_leg_meta_fusion_no_charges(config_kwargs):
    """ union of meta-fused legs of a tensor without blocks """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    a = yastn.ones(config=config_U1, legs=[leg, leg, leg.conj(), leg.conj()])
    b = a.remove_zero_blocks(atol=2)  # removes all blocks
    assert b.size == 0

    # single and nested meta-fusion
    a1, b1 = [x.fuse_legs(axes=((0, 1), (2, 3)), mode='meta') for x in (a, b)]
    a2, b2 = [x.fuse_legs(axes=(0, (1, 2), 3), mode='meta').fuse_legs(axes=((0, 1), 2), mode='meta') for x in (a, b)]
    for af, bf in [(a1, b1), (a2, b2)]:
        la, lb = af.get_legs(axes=0), bf.get_legs(axes=0)
        assert lb.t == () and lb.D == ()
        assert yastn.legs_union(lb, lb) == lb
        assert yastn.legs_union(la, lb) == yastn.legs_union(lb, la) == la

    # legs_union is used in to_numpy
    assert b1.to_numpy(legs=dict(enumerate(b1.get_legs()))).shape == (0, 0)
    assert b1.to_numpy(legs=dict(enumerate(a1.get_legs()))).shape == (25, 25)


def test_leg_hard_fusion(config_kwargs):
    """ legs with hard fusion """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=-1, t=(-2, 0, 2), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(0, 2), D=(5, 4)),
            yastn.Leg(config_U1, s=-1, t=(0, 2), D=(2, 3)),
            yastn.Leg(config_U1, s=1, t=(0,), D=(5,))]
    a = yastn.ones(config=config_U1, legs=legs)

    af = a.fuse_legs(axes=((0, 1), (2, 3)), mode='hard')
    legsf = af.get_legs()
    assert all(legf.is_fused() for legf in legsf)
    assert str(legsf[1]) == 'Leg(sym=U1, s=-1, t=((0,), (2,)), D=(10, 15), hist=p(oo))'
    assert legsf[0].are_consistent(legsf[1], sgn=1)

    l2, l3 = yastn.undo_leg_product(legsf[1])
    assert l2 == legs[2]
    assert l3 == legs[3]

    bf = yastn.ones(config=config_U1, legs=legsf)
    b = bf.unfuse_legs(axes=(0, 1))
    assert yastn.norm(a - b) < tol

    cf =  af.fuse_legs(axes=[(0, 1)], mode='meta')
    legmf = cf.get_legs(axes=0)
    assert legmf.history() == 'm(p(oo)p(oo))'

    df = a.fuse_legs(axes=((0, 2), (1, 3)), mode='hard')
    legsf = df.get_legs()
    assert not legsf[0].are_consistent(legsf[1])


def test_leg_exceptions(config_kwargs):
    """ raising exceptions """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    # in initialization of new tensors with Leg
    legU1 = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(2, 3, 4))
    a = yastn.ones(config=config_U1, legs=[legU1, legU1.conj()])

    with pytest.raises(yastn.YastnError,
                       match='Diagonal tensor cannot be initialized with fused legs.'):
        b = a.fuse_legs(axes=[(0, 1)], mode='meta')
        yastn.eye(config_U1, legs=[b.get_legs(0)])

    with pytest.raises(yastn.YastnError,
                       match='Diagonal tensor cannot be initialized with fused legs.'):
        b = a.fuse_legs(axes=[(0, 1)], mode='hard')
        yastn.eye(config_U1, legs=[b.get_legs(0)])

    config_Z3 = yastn.make_config(sym='Z3', **config_kwargs)
    legZ3 = yastn.Leg(config_Z3, s=1, t=(0, 1, 2), D=(2, 3, 4))
    with pytest.raises(yastn.YastnError,
                       match='Different symmetry of initialized tensor and some of the legs.'):
        a = yastn.ones(config=config_U1, legs=[legU1, legZ3])

    # in initialization of Leg
    with pytest.raises(yastn.YastnError,
                       match='Signature of Leg should be 1 or -1'):
        _ = yastn.Leg(config_U1, s=2, t=(), D=())
    with pytest.raises(yastn.YastnError,
                       match='Number of provided charges and bond dimensions do not match sym.NSYM'):
        _ = yastn.Leg(config_U1, s=1, t=(1, 0), D=(1,))
    with pytest.raises(yastn.YastnError,
                       match='D should be a tuple of positive ints.'):
        _ = yastn.Leg(config_U1, s=1, t=(1,), D=(0,))
    with pytest.raises(yastn.YastnError,
                       match='D should be a tuple of positive ints.'):
        _ = yastn.Leg(config_U1, s=1, t=(1,), D=(1.5,))
    with pytest.raises(yastn.YastnError,
                       match='Charges should be tuples of ints.'):
        _ = yastn.Leg(config_U1, s=1, t=(1.5,), D=(2,))
    with pytest.raises(yastn.YastnError,
                       match='Repeated charge index.'):
        _ = yastn.Leg(config_U1, s=1, t=(1, 1), D=(2, 2))
    with pytest.raises(yastn.YastnError,
                       match='Provided charges are outside of the natural range for specified symmetry.'):
        _ = yastn.Leg(config_Z3, s=1, t=(4,), D=(2,))

    # in undo_leg_product
    with pytest.raises(yastn.YastnError,
                       match='Leg is not a result of outer_product.'):
        yastn.undo_leg_product(legU1)
    with pytest.raises(yastn.YastnError,
                       match='Leg is not a result of outer_product.'):
        b = yastn.block({0: a, 1: a}, common_legs=(1,))
        yastn.undo_leg_product(b.get_legs(0))

    # in legs_union
    leg_Z3 = yastn.Leg(config_Z3, s=1, t=(0, 1, 2), D=(2, 2, 2))
    leg = yastn.Leg(config_U1, s=1, t=(-1, 1), D=(2, 2))

    a = yastn.rand(config_U1, legs=[leg, leg, leg, leg])
    af1 = a.fuse_legs(axes=(0, (1, 2, 3)), mode='meta')
    af2 = a.fuse_legs(axes=((0, 1), (2, 3)), mode='meta')
    with pytest.raises(yastn.YastnError,
                       match='All arguments of legs_union should have consistent fusions.'):
        yastn.legs_union(af1.get_legs(1), a.get_legs(1))
    with pytest.raises(yastn.YastnError,
                       match='Meta-fusions do not match.'):
        yastn.legs_union(af1.get_legs(1), af2.get_legs(1))
    with pytest.raises(yastn.YastnError,
                       match='Provided legs have different symmetries.'):
        yastn.legs_union(leg, leg_Z3)
    with pytest.raises(yastn.YastnError,
                       match='Provided legs have different signatures.'):
        yastn.legs_union(leg, leg.conj())
    with pytest.raises(yastn.YastnError,
                       match='Inconsistent numbers of hard-fused legs or sub-fusions order.'):
        af1 = a.fuse_legs(axes=(0, (1, 2, 3)), mode='hard')
        af2 = a.fuse_legs(axes=((0, 1), (2, 3)), mode='hard')
        yastn.legs_union(af1.get_legs(1), af2.get_legs(1))
    with pytest.raises(yastn.YastnError,
                       match='Inconsistent numbers of hard-fused legs or sub-fusions order.'):
        b = yastn.block({0: a, 1: a}, common_legs=(1, 2, 3))  # direct sum of two legs
        yastn.legs_union(af2.get_legs(0), b.get_legs(0))  # af2 has a product of two legs
    with pytest.raises(yastn.YastnError,
                       match='Legs have inconsistent dimensions.'):
        leg2 = yastn.Leg(config_U1, s=1, t=(-1, 1), D=(2, 3))
        yastn.legs_union(leg, leg2)
    with  pytest.raises(yastn.YastnError,
                        match='Inconsistent signatures of fused legs.'):
        b = yastn.rand(config_U1, legs=[leg, leg.conj(), leg, leg])
        af = a.fuse_legs(axes=((0, 1, 2), 3), mode='hard')
        bf = b.fuse_legs(axes=((0, 1, 2), 3), mode='hard')
        yastn.legs_union(af.get_legs(0), bf.get_legs(0))
    with  pytest.raises(yastn.YastnError,
                        match='Bond dimensions of fused legs do not match.'):
        leg2 = yastn.Leg(config_U1, s=1, t=(-1, 1), D=(2, 3))
        b = yastn.rand(config_U1, legs=[leg, leg2, leg, leg])
        af = a.fuse_legs(axes=((0, 1, 2), 3), mode='hard')
        bf = b.fuse_legs(axes=((0, 1, 2), 3), mode='hard')
        yastn.legs_union(af.get_legs(0), bf.get_legs(0))


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
