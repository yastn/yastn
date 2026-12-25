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
""" yastn.conj() yastn.flip_signature() """
import numpy as np
import pytest
import yastn

tol = 1e-12  #pylint: disable=invalid-name


def conj_vs_numpy(a, expected_n):
    """ run conj(), flip_signature() and a few tests. """
    b = a.conj()
    c = a.flip_signature()
    d = a.conj_blocks()
    assert all(x.is_consistent() for x in (b, c, d))

    assert all(x.n == expected_n for x in (b, c))
    assert a.n == d.n

    assert all(sa + sb == 0 for sa, sb in zip(a.s_n, b.s_n))
    assert all(sa + sc == 0 for sa, sc in zip(a.s_n, c.s_n))
    assert a.s_n == d.s_n

    na, nb, nc, nd = a.to_numpy(), b.to_numpy(), c.to_numpy(), d.to_numpy()
    assert np.linalg.norm(na.conj() - nb) < tol
    assert np.linalg.norm(na - nc) < tol
    assert np.linalg.norm(na.conj() - nd) < tol
    assert abs(yastn.vdot(a, a).item() - yastn.vdot(b, a, conj=(0, 0)).item()) < tol
    assert abs(yastn.vdot(a, a).item() - yastn.vdot(d, c, conj=(0, 0)).item()) < tol

    assert yastn.norm(a - b.conj()) < tol
    assert yastn.norm(a - c.flip_signature()) < tol
    assert yastn.norm(a - d.conj_blocks()) < tol


def test_conj_basic(config_kwargs):
    """ test conj for different symmerties """
    # Z2
    config_Z2 = yastn.make_config(sym='Z2', **config_kwargs)
    a = yastn.randC(config=config_Z2, s=(1, 1, 1, -1, -1, -1), n=1,
                  t=[(0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)],
                  D=[(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)])
    conj_vs_numpy(a, expected_n=(1,))

    # Z2xU1
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    a = yastn.rand(config=config_Z2xU1, s=(1, -1), n=(1, 2),
                  t=[[(0, 0), (1, 1), (0, 2)], [(0, 1), (0, 0), (1, 1)]],
                  D=[[1, 2, 3], [4, 5, 6]])
    conj_vs_numpy(a, expected_n=(1, -2))


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_conj_hard_fusion(config_kwargs, remove_blocks):
    config_Z2 = yastn.make_config(sym='Z2', **config_kwargs)
    a = yastn.randC(config=config_Z2, s=(1, -1, 1, -1, 1, -1),
                  t=[(0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)],
                  D=[(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)])
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    a = a.fuse_legs(axes=((0, 1), (2, 3), (4, 5)))
    a = a.fuse_legs(axes=((0, 1), 2))
    b = a.conj()
    c = a.flip_signature()
    d = a.conj_blocks()
    assert all(sa + sb == 0 for sa, sb in zip(a.s_n, b.s_n))
    assert all(sa + sc == 0 for sa, sc in zip(a.s_n, c.s_n))
    assert a.s_n == d.s_n

    assert all(la.s == - lb.s for hfa, hfb in zip(a.hfs, b.hfs) for la, lb in zip(hfa.legs, hfb.legs))
    assert all(la.s == - lc.s for hfa, hfc in zip(a.hfs, c.hfs) for la, lc in zip(hfa.legs, hfc.legs))
    assert all(la.s ==   ld.s for hfa, hfd in zip(a.hfs, d.hfs) for la, ld in zip(hfa.legs, hfd.legs))


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_flip_charges(config_kwargs, remove_blocks):
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    leg = yastn.Leg(config_Z2xU1, s=1, t=((0, 1), (1, 0), (0, -1)), D=(2, 3, 2))
    a = yastn.rand(config=config_Z2xU1, legs=[leg, leg, leg.conj(), leg.conj()])
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = a.flip_charges()
    #
    c = a.transpose(axes=(1, 3, 0, 2)).flip_charges(axes=(0, 3))
    c = c.transpose(axes=(2, 0, 3, 1))
    #
    assert a.s == (1, 1, -1, -1)
    assert b.s == (-1, -1, 1, 1)
    assert c.s == (1, -1, 1, -1)
    assert b.get_legs() == (leg.conj(), leg.conj(), leg, leg)
    assert c.get_legs() == (leg, leg.conj(), leg, leg.conj())
    assert all(x.is_consistent() for x in (a, b, c))
    assert all(yastn.are_independent(a, x) for x in (b, c))
    assert (a - b.conj()).norm() > tol
    assert (a - b.flip_charges()).norm() < tol
    assert (a - c.flip_charges(axes=(2, 1))).norm() < tol

    with pytest.raises(yastn.YastnError):
        d = a.fuse_legs(axes=(0, (1, 2), 3), mode='hard')
        d.flip_charges(axes=1)
        # Flipping charges of hard-fused leg is not supported.
    with pytest.raises(yastn.YastnError):
        d = yastn.rand(config_Z2xU1, legs=leg, isdiag=True)
        d.flip_charges()
        # Cannot flip charges of a diagonal tensor. Use diag() first.


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_switch_signature(config_kwargs, remove_blocks):
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    leg = yastn.Leg(config_Z2xU1, s=1, t=((0, 1), (1, 0), (0, -1)), D=(2, 3, 2))
    a = yastn.rand(config=config_Z2xU1, legs=[leg, leg, leg.conj(), leg.conj()])
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = a.switch_signature(axes='all')
    #
    c = a.transpose(axes=(1, 3, 0, 2)).switch_signature(axes=(0, 3))
    c = c.transpose(axes=(2, 0, 3, 1))
    #
    assert a.s == (1, 1, -1, -1)
    assert b.s == (-1, -1, 1, 1)
    assert c.s == (1, -1, 1, -1)
    assert b.get_legs() == (leg.conj(), leg.conj(), leg, leg)
    assert c.get_legs() == (leg, leg.conj(), leg, leg.conj())
    assert all(x.is_consistent() for x in (a, b, c))
    assert all(yastn.are_independent(a, x) for x in (b, c))
    assert (a - b.conj()).norm() > tol
    assert (a - b.switch_signature(axes='all')).norm() < tol
    assert (a - c.switch_signature(axes=(2, 1))).norm() < tol

    # switch_signature supports hard-fused legs.
    d = a.fuse_legs(axes=(0, (1, 2), 3), mode='hard')
    e= d.switch_signature(axes=1)
    d0= e.switch_signature(axes=1)
    assert d0.get_legs() == d.get_legs()
    assert (d0 - d).norm() < tol
    a0= d0.unfuse_legs(axes=1)
    assert a0.get_legs() == a.get_legs()
    assert (d0 - d).norm() < tol
    assert a.switch_signature(axes=(1,2)).get_legs() == e.unfuse_legs(axes=1).get_legs()
    assert (a.switch_signature(axes=(1,2)) - e.unfuse_legs(axes=1)).norm() < tol

    with pytest.raises(yastn.YastnError):
        f = yastn.rand(config_Z2xU1, legs=leg, isdiag=True)
        f.switch_signature(axes='all')
        # Cannot flip charges of a diagonal tensor. Use diag() first.


def test_switch_signature_meta_fusion(config_kwargs):
    """ switch_signature supports meta-fused legs, including those containing hard-fused ones. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 2), D=(1, 2, 3))
    a = yastn.rand(config=config_U1, n=1, legs=[leg, leg, leg.conj(), leg.conj(), leg])

    b = a.fuse_legs(axes=(3, (4, 0), (2, 1)), mode='meta')
    c = a.fuse_legs(axes=(3, (4, 0), 2, 1), mode='hard').fuse_legs(axes=(0, (1, 2), 3), mode='meta')
    c = c.transpose(axes=(2, 1, 0))
    # legs of a that get switched, for given axes of b and c
    for x, axes, axes_a in ((b, 0, (3,)), (b, 1, (4, 0)), (b, (2, 0), (1, 2, 3)), (b, 'all', 'all'),
                            (c, 0, (1,)), (c, 1, (4, 0, 2)), (c, (1, 2), (4, 0, 2, 3)), (c, 'all', 'all')):
        y = x.switch_signature(axes=axes)
        assert y.is_consistent()
        assert y.mfs == x.mfs
        assert y.n == x.n
        assert (y.switch_signature(axes=axes) - x).norm() < tol
        #
        ref = a.switch_signature(axes=axes_a)
        assert (y.s != x.s) and (ref.s != a.s)
        if x is b:
            ref = ref.transpose(axes=(3, 4, 0, 2, 1))
            y = y.unfuse_legs(axes=(1, 2))
        else:
            ref = ref.transpose(axes=(1, 4, 0, 2, 3))
            y = y.unfuse_legs(axes=1).unfuse_legs(axes=1)
        assert y.get_legs() == ref.get_legs()
        assert (y - ref).norm() < tol


def test_switch_signature_dense(config_kwargs):
    """ switch_signature for a tensor with no symmetry changes only signatures. """
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    a = yastn.rand(config=config_dense, s=(1, -1, 1), D=(2, 3, 4))
    b = a.switch_signature(axes=(0, 1))
    assert b.is_consistent()
    assert b.s == (-1, 1, 1)
    assert np.allclose(a.to_numpy(), b.to_numpy())
    #
    c = a.fuse_legs(axes=((0, 1), 2), mode='hard').switch_signature(axes=0)
    assert c.s == (-1, 1)
    assert (c.unfuse_legs(axes=0) - b).norm() < tol


def test_conj_Z2xU1(config_kwargs):
    #
    # create random complex-valued symmetric tensor with symmetry Z2 x U1
    #
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    legs = [yastn.Leg(config_Z2xU1, s=1, t=((0, 2), (1, 1), (1, 2)), D=(1, 2, 3)),
            yastn.Leg(config_Z2xU1, s=-1, t=((0, 0), (0, -1), (1, 0)), D=(4, 5, 6))]
    a = yastn.rand(config=config_Z2xU1, legs=legs, n=(1, 2), dtype="complex128")
    #
    # conjugate tensor a: verify that signature and total charge
    # has been reversed.
    #
    b = a.conj()
    assert b.get_tensor_charge() == (1, -2)
    assert b.get_signature() == (-1, 1)

    #
    # Interpreting these tensors a,b as vectors, following contraction
    #  _           _
    # | |-<-0 0-<-| |
    # |a|->-1 1->-|b|
    #
    # is equivalent to computing the square of Frobenius norm of a.
    # Result is chargeless single-element tensor equivalent to scalar.
    #
    norm_F = yastn.tensordot(a, b, axes=((0, 1), (0, 1)))
    assert norm_F.get_tensor_charge() == (0, 0)
    assert norm_F.get_signature() == ()
    assert abs(a.norm()**2 - norm_F.real().to_number()) < 1e-12

    #
    # only complex-conjugate elements of the blocks of tensor a, leaving
    # the structure i.e. signature and total charge intact.
    #
    c = a.conj_blocks()
    assert c.get_tensor_charge() == a.get_tensor_charge()
    assert c.get_signature() == a.get_signature()

    #
    # flip signature of the tensor c and its total charge, but do not
    # complex-conjugate elements of its block
    #
    d = c.flip_signature()
    assert d.get_tensor_charge() == b.get_tensor_charge()
    assert d.get_signature() == b.get_signature()

    #
    # conj() is equivalent to flip_signature().conj_blocks() (or in the
    # opposite order). Hence, tensor b and tensor d should be numerically
    # identical
    #
    assert yastn.norm(b - d) < 1e-12


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0", "--backend", "torch"])
