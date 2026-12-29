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
""" yastn.Tensor.is_consistent() """
import pytest
import yastn


def replace_leg(a, n, **kwargs):
    """ tensor a with modified n-th native leg in struct """
    legs = list(a.struct.legs)
    legs[n] = legs[n]._replace(**kwargs)
    return a._replace(struct=a.struct.replace(legs=legs))


def replace_hf_leg(a, n, k, **kwargs):
    """ tensor a with modified k-th leg in the fusion data of n-th native leg """
    hfs = list(a.hfs)
    legs = list(hfs[n].legs)
    legs[k] = legs[k]._replace(**kwargs)
    hfs[n] = hfs[n]._replace(legs=tuple(legs))
    return a._replace(hfs=hfs)


def assert_inconsistent(*tensors):
    for a in tensors:
        with pytest.raises((AssertionError, IndexError, yastn.YastnError)):
            a.is_consistent()


def test_is_consistent(config_kwargs):
    """ correct tensors, including those without blocks """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1, 2), D=(1, 2, 3))
    a = yastn.rand(config=config_U1, legs=[leg, leg, leg.conj(), leg.conj()])
    b = yastn.rand(config=config_U1, legs=[leg, leg, leg.conj(), leg.conj()], n=1)
    af = a.fuse_legs(axes=((0, 1), (2, 3)), mode='hard')
    ab = yastn.block({(0, 0): a, (1, 1): a}, common_legs=(2, 3))
    new = yastn.Tensor(config=config_U1, s=(1, -1))
    for x in (a, b, af, ab, new,
              a.transpose(axes=(2, 0, 3, 1)),
              a.fuse_legs(axes=((2, 0), (3, 1)), mode='meta').transpose(axes=(1, 0)),
              af.fuse_legs(axes=[(1, 0)], mode='hard'),
              ab.fuse_legs(axes=((1, 0), (2, 3)), mode='hard').unfuse_legs(axes=1),
              a.remove_random_blocks(number=10, keep_legs=True),
              a.remove_random_blocks(number=10, keep_legs=False),
              yastn.eye(config=config_U1, legs=leg).transpose(axes=(1, 0)),
              yastn.vdot(a, a) * a,
              yastn.tensordot(a, a, axes=((0, 1, 2, 3), (2, 3, 0, 1))),  # scalar
              # tensors without blocks
              new.trace(),
              new.add_leg(axis=0, s=1, t=1),  # added leg has charge 1
              new.to_nonsymmetric()):  # legs of dimension 0
        assert x.is_consistent()


def test_is_consistent_raises(config_kwargs):
    """ tensors with incorrect structure """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    a = yastn.rand(config=config_U1, legs=[leg, leg.conj()])
    assert a.is_consistent()
    a0 = yastn.rand(config=config_U1, legs=[leg, yastn.Leg(config_U1, s=-1, t=(0,), D=(2,))])
    assert_inconsistent(
        a._replace(data=a.data[1:]),
        a._replace(trans=(0, 0)),
        a._replace(trans=(0,)),
        a._replace(mfs=((1,),)),
        a._replace(mfs=((2, 1),)),
        a._replace(hfs=a.hfs[:1]),
        a._replace(struct=a.struct._replace(n=(0, 0))),
        a._replace(struct=a.struct.replace(mask=(True, False, True))),  # there are 2 blocks
        replace_leg(a, 0, t=((0,), (1,), (2,)), D=(2, 3, 4)),  # no block with charge 2
        replace_leg(a0, 0, t=((0,), (0,)), D=(1, 1)),  # repeated charge
        replace_leg(a, 0, D=(2, 3, 4)))  # len(t) != len(D)
    #
    # wrong order of charges; the size of data is the same
    b = replace_leg(replace_leg(a, 0, t=((1,), (0,)), D=(3, 2)), 1, t=((1,), (0,)), D=(3, 2))
    assert_inconsistent(b)
    # negative dimensions; the size of data is the same
    assert_inconsistent(replace_leg(replace_leg(a, 0, D=(-2, -3)), 1, D=(-2, -3)))
    #
    # diagonal tensor
    d = yastn.rand(config=config_U1, legs=leg, isdiag=True)
    assert d.is_consistent()
    assert_inconsistent(replace_leg(d, 1, D=(3, 2)),
                        replace_leg(d, 1, s=1),
                        d._replace(mfs=((2, 1, 1),)),
                        d._replace(struct=d.struct._replace(n=(1,)), data=d.data[:0]))
    # hard-fused legs, with correct fusion data
    f = yastn.ones(config=config_U1, legs=[leg, leg, leg.conj(), leg.conj()]).fuse_legs(axes=((0, 1), (2, 3)), mode='hard')
    d = yastn.rand(config=config_U1, legs=f.get_legs(0).drop_history(), isdiag=True)
    assert d.is_consistent() and f.is_consistent()
    assert d.struct.legs == f.struct.legs
    assert_inconsistent(d._replace(hfs=f.hfs))
    #
    # charge outside of the natural range
    config_Z2 = yastn.make_config(sym='Z2', **config_kwargs)
    leg = yastn.Leg(config_Z2, s=1, t=(0,), D=(2,))
    c = yastn.rand(config=config_Z2, legs=[leg, leg.conj()])
    assert c.is_consistent()
    assert_inconsistent(replace_leg(c, 0, t=((2,),)))


def test_is_consistent_fusion_raises(config_kwargs):
    """ data on fused legs that do not match legs of the tensor """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    a = yastn.rand(config=config_U1, legs=[leg, leg, leg.conj(), leg.conj()])
    #
    # product of spaces, two levels
    b = a.fuse_legs(axes=(0, 1, (2, 3)), mode='hard').fuse_legs(axes=(0, (1, 2)), mode='hard')
    assert b.hfs[1].tree == (3, 1, 2, 1, 1)
    # direct sum of spaces
    c = yastn.block({(0, 0): a, (1, 0): a}, common_legs=(1, 2))
    assert c.hfs[0].op == 'soo'
    #
    for x, n, ks in [(b, 1, (0, 1, 2, 3)), (c, 0, (0, 1))]:
        for y in (x, x.transpose(axes=tuple(range(x.ndim))[::-1])):
            assert y.is_consistent()
            for k in ks:
                old = y.hfs[n].legs[k]
                assert_inconsistent(replace_hf_leg(y, n, k, D=(old.D[0] + 1,) + old.D[1:]),  # wrong dimension
                                    replace_hf_leg(y, n, k, t=old.t[:-1], D=old.D[:-1]),  # lost charge
                                    replace_hf_leg(y, n, k, t=old.t[::-1], D=old.D[::-1]),  # wrong order
                                    replace_hf_leg(y, n, k, s=-old.s))
    #
    # signature of the fused leg is the signature of the first leg that was fused; here not visible in charges
    leg0 = yastn.Leg(config_U1, s=1, t=(0,), D=(2,))
    e = yastn.rand(config=config_U1, legs=[leg0, leg0, leg0.conj()]).fuse_legs(axes=((0, 1), 2), mode='hard')
    assert e.is_consistent()
    assert_inconsistent(replace_hf_leg(e, 0, 0, s=-1))
    #
    # fusion data of two legs in a wrong order
    d = yastn.rand(config=config_U1, legs=[leg, leg.conj(), leg, leg]).fuse_legs(axes=((0, 1), (2, 3)), mode='hard')
    assert d.is_consistent()
    assert_inconsistent(d._replace(hfs=d.hfs[::-1]))


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
