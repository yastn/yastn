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
""" Test elements of fuse_legs(... mode='hard') """
import numpy as np
import pytest
import yastn

# On cuda, run every test under scatter / tiled / forced-loop fuse paths (see conftest.py).
pytestmark = pytest.mark.usefixtures("fuse_scatter_path")

tol = 1e-10  #pylint: disable=invalid-name

torch_test = pytest.mark.skipif("'torch' not in config.getoption('--backend')",
                                reason="Uses torch.autograd.gradcheck().")


def test_fuse_hard(config_kwargs):
    # define a rank-5 U1-symmetric tensor
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.rand(config=config_U1, s=(-1, 1, 1, -1, 1,),
                    t=((0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
                    D=((1, 2), (3, 4), (5, 6), (7, 8), (9, 10)))

    # this tensor has 10 non-zero blocks, the largest one being
    # of shape (2, 4, 6, 8, 9) with total number of 3456 elements
    a.print_blocks_shape()
    #
    # charges         shape
    # (0, 0, 0, 0, 0) (1, 3, 5, 7, 9)
    # (0, 0, 0, 1, 1) (1, 3, 5, 8, 10)
    # (0, 0, 1, 1, 0) (1, 3, 6, 8, 9)
    # (0, 1, 0, 1, 0) (1, 4, 5, 8, 9)
    # (1, 0, 0, 0, 1) (2, 3, 5, 7, 10)
    # (1, 0, 1, 0, 0) (2, 3, 6, 7, 9)
    # (1, 0, 1, 1, 1) (2, 3, 6, 8, 10)
    # (1, 1, 0, 0, 0) (2, 4, 5, 7, 9)
    # (1, 1, 0, 1, 1) (2, 4, 5, 8, 10)
    # (1, 1, 1, 1, 0) (2, 4, 6, 8, 9)

    # Lets fuse last three legs of the tensor a into a new leg
    b = a.fuse_legs(axes=(0, 1, (2, 3, 4)), mode='hard')

    # Resulting tensor has just four non-zero blocks, with the largest
    # one holding 9176 elements
    b.print_blocks_shape()
    #
    # (0, 0, 0) (1, 3, 1147)
    # (0, 1, -1) (1, 4, 360)
    # (1, 0, 1) (2, 3, 1208)
    # (1, 1, 0) (2, 4, 1147)

    # We can also fuse more than a single group of indices.
    # Their order can be permuted as well
    c0 = a.fuse_legs(axes=(0, (3, 4), (2, 1)), mode='hard')

    # Fusion can be applied successively - fusing fused spaces together.
    # This results in a rank-2 tensor, equivalent to block-sparse matrix
    c1 = c0.fuse_legs(axes=((0, 1), 2), mode='hard')

    # Resulting matrix has three blocks and the largest block holds 13604 elements
    assert c1.s == (-1, 1)
    c1.print_blocks_shape()
    #
    # (0, 0) (283, 15)
    # (1, 1) (358, 38)
    # (2, 2) (144, 24)

    # The fusion can be simply reverted, proceeding step-by-step in reverse
    # order of the applied fusions.
    # NOTE: Unfusing an index *does not* permute the resulting indices into
    #       into their original order
    #
    # fusion step 1: 0 1 2 3 4 -> permute -> 0 3 4 2 1 -> fuse -> 0 (3 4) (2 1) = 0 1 2
    # fusion step 2: 0 1 2 -> fuse -> (0 1) 2 = 0 1
    #
    # unfuse step 2: 0 1 -> unfuse -> (0 1) 1->2 = 0 1 2
    c0_0 = c1.unfuse_legs(axes=0)
    assert yastn.norm(c0_0 - c0) < 1e-12

    # unfuse step 1: 0 1 2 -> unfuse -> 0 (3->1 4->2) (2->3 1->4) = 0 1 2 3 4
    #
    # Hence, to retrieve original tensor, we have to permute its indices
    a_0 = c0_0.unfuse_legs(axes=(1, 2))
    a_0 = a_0.transpose(axes=(0, 4, 3, 1, 2))
    assert yastn.norm(a - a_0) < 1e-12


def test_hard_corner_cases(config_kwargs):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.Tensor(config=config_U1, s=(-1, 1, 1, -1))
    b = a.fuse_legs(axes=((0, 1, 2), 3), mode='hard')
    c = b.unfuse_legs(axes=0)
    assert (c - a).norm() < tol
    assert abs(b.norm() - a.norm()) < tol
    assert b.ndim == 2

    a.set_block(ts=(1, 1, 1, 1), Ds=(1, 1, 1, 1), val='rand')
    d = a.trace(axes=((0, 1), (2, 3)))
    e = d.fuse_legs(axes=(), mode='hard')
    f = e.unfuse_legs(axes=())
    assert abs(d.item() - e.item()) < tol
    assert abs(d - f).norm() < tol

    k = yastn.Tensor(config=config_U1, s=())
    l = k.fuse_legs(axes=(), mode='hard')
    m = l.unfuse_legs(axes=())
    assert (k - m).norm() < tol
    assert (k - l).norm() < tol

    with pytest.raises(yastn.YastnError,
                       match="Empty axis in axes="):
        a.fuse_legs(axes=((0, 1), (2, 3), ()))
        # Empty axis in axes=((0, 1), (2, 3), ()). To add a new dim-1 leg, use add_leg().


def test_hard_empty_axis(config_kwargs):
    """ testing fuse_hard with restriction of empty-axis lifted. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.rand(config=config_U1, s=(1, 1, -1, -1),
                    t=((0, 1), (0, 1), (0, 1), (0, 1)),
                    D=((1, 2), (3, 4), (5, 6), (7, 8)))
    #
    af1 = yastn.tensor._merging._fuse_legs_hard(a, axes=((0,), (1,), (2,), (3,), ()), order=(0, 1, 2, 3))
    al1 = a.add_leg(s=-1, t=(0,))
    assert (af1 - al1).norm() < tol  # empty tuple in axes is equivalent to adding a new dim-1 leg.
    assert af1.s == (1, 1, -1, -1, -1)  # signature of a new leg is -1 if not first leg

    af1u = af1.unfuse_legs(axes=4)
    assert af1u.ndim == af1.ndim  # unfuse_leg does not remove a new dim-1 leg
    assert (af1u - af1).norm() < tol

    af2 = yastn.tensor._merging._fuse_legs_hard(af1, axes=((), (0,), (1,), (2,), (3,), (4,)), order=(0, 1, 2, 3, 4))
    assert af2.s == (1, 1, 1, -1, -1, -1)   # signature of a new leg is 1 for first leg
    al2 = al1.add_leg(axis=0, s=1, t=(0,))
    assert (af2 - al2).norm() < tol

    af3 = yastn.tensor._merging._fuse_legs_hard(a, axes=((), (0, 1), (), (2, 3), ()), order=(0, 1, 2, 3))
    assert af3.s == (1, 1, -1, -1, -1)
    al3 = al2.add_leg(axis=3, s=-1, t=(0,))
    al3f = al3.fuse_legs(axes=(0, (1, 2), 3, (4, 5), 6))
    assert (af3 - al3f).norm() < tol
    af3u = af3.unfuse_legs(axes=(1, 3))
    assert (af3u - al3).norm() < tol


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_hard_split(config_kwargs, remove_blocks):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.rand(config=config_U1, s=(-1, 1, 1, -1, 1),
                  t=((0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
                  D=((1, 2), (3, 4), (5, 6), (7, 8), (9, 10)))
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)

    af = a.fuse_legs(axes=(0, (2, 1), (3, 4)), mode='hard').fuse_legs(axes=((0, 1), 2), mode='hard')
    Uf, Sf, Vf = yastn.linalg.svd(af, axes=(0, 1))

    Uu, Su, Vu = yastn.linalg.svd(a, axes=((0, 1, 2), (3, 4)))
    Uuf = Uu.fuse_legs(axes=(0, (2, 1), 3), mode='hard').fuse_legs(axes=((0, 1), 2), mode='hard')
    Vuf = Vu.fuse_legs(axes=(0, (1, 2)), mode='hard')

    a2 = Uuf @ Su @ Vuf
    assert yastn.norm(af - a2) < tol  # == 0.0
    a3 =  Uf @ Sf @ Vf
    assert yastn.norm(af - a3) < tol  # == 0.0
    a4 = a3.unfuse_legs(axes=0).unfuse_legs(axes=(1, 2)).moveaxis(source=2, destination=1)
    assert yastn.norm(a - a4) < tol  # == 0.0

    Qf, Rf = yastn.linalg.qr(af, axes=(0, 1))
    Qfu = Qf.unfuse_legs(axes=0).unfuse_legs(axes=1).transpose(axes=(0, 2, 1, 3))
    Rfu = Rf.unfuse_legs(axes=1)
    assert yastn.norm(a - Qfu @ Rfu) < tol  # == 0.0
    Qu, Ru = yastn.linalg.qr(a, axes=((0, 1, 2), (3, 4)))
    Quf = Qu.fuse_legs(axes=(0, (2, 1), 3), mode='hard').fuse_legs(axes=((0, 1), 2), mode='hard')
    Ruf = Ru.fuse_legs(axes=(0, (1, 2)), mode='hard')
    assert yastn.norm(af - Quf @ Ruf) < tol  # == 0.0

    aH = yastn.tensordot(af, af.conj(), axes=(1, 1))
    Vf, Uf = yastn.linalg.eigh(aH, axes=(0, 1))
    Uf = Uf.unfuse_legs(axes=0)
    UVf = yastn.tensordot(Uf, Vf, axes=(2, 0))
    aH2 = yastn.tensordot(UVf, Uf.conj(), axes=(2, 2))
    aH = aH.unfuse_legs(axes=(0, 1))
    assert yastn.norm(aH2 - aH) < tol  # == 0.0


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_hard_transpose(config_kwargs, remove_blocks):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.ones(config=config_U1, s=(-1, -1, -1, 1, 1, 1),
                  t=[(0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)],
                  D=[(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)])
    # keep_legs keeps every charge of each leg, not every charge pair of the legs fused below, so an
    # unseeded removal can drop a fused sector and change the fused shapes asserted below
    np.random.seed(0)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    assert a.get_shape() == (3, 5, 7, 9, 11, 13)
    #
    # removing blocks preserves charges of the original legs, but some charge of the fused leg might be lost;
    # dimensions of the fused legs follow from the effective charges that are present in the remaining blocks.
    ts = a.get_blocks_charge()
    D01 = sum({0: 2, 1: 7, 2: 6}[t] for t in {t[0] + t[1] for t in ts})
    D34 = sum({0: 20, 1: 49, 2: 30}[t] for t in {t[3] + t[4] for t in ts})
    if remove_blocks == 0:
        assert (D01, D34) == (15, 99)
    #
    at = a.transpose(axes=(3, 4, 2, 1, 0, 5))
    assert at.trans == (3, 4, 2, 1, 0, 5)
    #
    b  = at.fuse_legs(axes=((4, 3), 2, (0, 1), 5), mode='hard')
    assert b.get_shape() == (D01, 7, D34, 13)
    assert b.trans == (0, 1, 2, 3)
    #
    c = np.transpose(b, axes=(3, 2, 1, 0))
    assert c.get_shape() == (13, D34, 7, D01)
    assert c.trans == (3, 2, 1, 0)
    #
    c = c.unfuse_legs(axes=(1, 3))
    assert c.get_shape() == (13, 9, 11, 7, 3, 5)
    assert c.trans == (5, 3, 4, 2, 0, 1)
    #
    c = b.moveaxis(source=1, destination=2)
    assert c.get_shape() == (D01, D34, 7, 13)
    assert c.trans == (0, 2, 1, 3)
    #
    c = c.unfuse_legs(axes=(1, 0))
    assert c.get_shape() == (3, 5, 9, 11, 7, 13)
    assert c.trans == (0, 1, 3, 4, 2, 5)


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_hard_dot(config_kwargs, remove_blocks):
    """ integration of hard fusion with dot """
    # Z2 x U1
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    legs_a = [yastn.Leg(config_Z2xU1, s=-1, t=[(0, -1), (0, 1), (1, -1), (1, 1)], D=(1, 2, 2, 4)),
            yastn.Leg(config_Z2xU1, s=1, t=[(0, -1), (0, 1), (1, -1), (1, 1)], D= (9, 4, 3, 2)),
            yastn.Leg(config_Z2xU1, s=1, t=[(0, 0), (0, 2), (1, 0), (1, 2)], D=(7, 8, 9, 10)),
            yastn.Leg(config_Z2xU1, s=-1, t=[(0, 0), (0, 2), (1, 0), (1, 2)], D=(5, 6, 7, 8)),
            yastn.Leg(config_Z2xU1, s=-1, t=[(0, 0), (0, 2), (1, 0), (1, 2)], D=(1, 2, 2, 4))]
    a = yastn.rand(config=config_Z2xU1, legs=legs_a)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)

    legs_b = [legs_a[n].conj() for n in (0, 1, 4, 3)]
    b = yastn.rand(config=config_Z2xU1, legs=legs_b)
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)

    aa = yastn.fuse_legs(a, axes=((0, 3), (4, 1), 2), mode='hard')
    bb = yastn.fuse_legs(b, axes=((0, 3), (2, 1)), mode='hard')

    c = yastn.tensordot(a, b, axes=((0, 1, 3, 4), (0, 1, 3, 2)))
    cc = yastn.tensordot(aa, bb, axes=((0, 1), (0, 1)))
    assert yastn.norm(c -  cc) < tol

    aaa = yastn.unfuse_legs(aa, axes=(0, 1)).transpose(axes=(0, 3, 4, 1, 2))
    assert yastn.norm(a - aaa) < tol
    bbb = yastn.unfuse_legs(bb, axes=0)
    bbb = yastn.unfuse_legs(bbb, axes=2).transpose(axes=(0, 3, 2, 1))
    assert yastn.norm(b - bbb) < tol

    aa = yastn.fuse_legs(aa, axes=(0, (1, 2)), mode='hard')
    aa = yastn.fuse_legs(aa, axes=[(0, 1)], mode='hard')
    aaa = yastn.unfuse_legs(aa, axes=0)
    aaa = yastn.unfuse_legs(aaa, axes=1)
    aaa = yastn.unfuse_legs(aaa, axes=(0, 1)).transpose(axes=(0, 3, 4, 1, 2))
    assert yastn.norm(a - aaa) < tol

    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs_a = [yastn.Leg(config_U1, s=-1, t=(-1, 1, 2), D=(1, 2, 3)),
              yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(4, 5, 6)),
              yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(7, 8, 9)),
              yastn.Leg(config_U1, s=-1, t=(-1, 1, 2), D=(10, 11, 12))]
    a = yastn.rand(config=config_U1, legs=legs_a)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)

    legs_b = [legs_a[0].conj(),
              legs_a[1].conj(),
              yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(10, 7, 11))]
    b = yastn.rand(config=config_U1, legs=legs_b)
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)

    bb = yastn.fuse_legs(b, axes=((0, 1), 2), mode='hard')
    aa =  yastn.fuse_legs(a, axes=((0, 1), 2, 3), mode='hard')

    aaa = yastn.unfuse_legs(aa, axes=0)
    bbb = yastn.unfuse_legs(bb, axes=0)

    c = yastn.tensordot(a, b, axes=((0, 1), (0, 1)))
    cc = yastn.tensordot(aa, bb, axes=(0, 0))

    assert yastn.norm(c -  cc) < tol
    assert yastn.norm(a - aaa) < tol
    assert yastn.norm(b - bbb) < tol


def test_hard_dot_sparse(config_kwargs):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.Tensor(config=config_U1, s=(-1, 1, 1, -1), n=-2)
    a.set_block(ts=(2, 1, 0, 1), Ds=(2, 1, 5, 3), val='rand')
    a.set_block(ts=(1, 1, -1, 1), Ds=(1, 1, 6, 3), val='rand')
    a.set_block(ts=(1, 2, -1, 2), Ds=(1, 2, 6, 4), val='rand')

    b = yastn.Tensor(config=config_U1, s=(-1, 1, 1, -1), n=1)
    b.set_block(ts=(1, 2, 0, 0), Ds=(1, 2, 4, 4), val='rand')
    b.set_block(ts=(1, 1, 1, 0), Ds=(1, 1, 3, 4), val='rand')
    b.set_block(ts=(2, 2, 1, 0), Ds=(2, 2, 3, 4), val='rand')

    aa = yastn.fuse_legs(a, axes=((1, 0), 2, 3), mode='hard')
    bb = yastn.fuse_legs(b, axes=((1, 0), 2, 3), mode='hard')

    leg = aa.get_legs(0)
    xx = yastn.rand(config=aa.config, legs=[leg, leg.conj()])

    xa = yastn.tensordot(xx, aa, axes=(1, 0))
    ref = yastn.tensordot(xx.unfuse_legs(axes=1), a, axes=((1, 2), (1, 0)))
    assert yastn.norm(xa - ref) < tol
    xa = yastn.tensordot(xx.conj(), aa, axes=(0, 0))
    ref = yastn.tensordot(xx.conj().unfuse_legs(axes=0), a, axes=((0, 1), (1, 0)))
    assert yastn.norm(xa - ref) < tol

    c = yastn.tensordot(a.conj(), b, axes=((0, 1), (0, 1)))
    cc = yastn.tensordot(aa.conj(), bb, axes=(0, 0))
    assert yastn.norm(c -  cc) < tol

    aat = aa.fuse_legs(axes=((1, 2), 0), mode='hard').conj()
    bbt = bb.fuse_legs(axes=(0, (1, 2)), mode='hard')
    ccc = yastn.tensordot(aat, bbt, axes=(1, 0))
    assert yastn.norm(c -  ccc.unfuse_legs(axes=(0, 1))) < tol

    aaa = yastn.unfuse_legs(aa, axes=0).transpose(axes=(1, 0, 2, 3))
    bbb = yastn.unfuse_legs(bb, axes=0).transpose(axes=(1, 0, 2, 3))
    assert yastn.norm(a - aaa) < tol
    assert yastn.norm(b - bbb) < tol


def _test_fuse_mix(a):
    ma = a.fuse_legs(axes=((0, 1), (5, 2), (4, 3)), mode='meta')
    assert (ma.ndim_n, ma.ndim) == (6, 3)
    assert ma.trans == (0, 1, 5, 2, 4, 3)
    ha = a.fuse_legs(axes=((0, 1), (5, 2), (4, 3)), mode='hard')
    assert (ha.ndim_n, ha.ndim) == (3, 3)
    assert ha.trans == (0, 1, 2)
    #
    hma = ma.fuse_legs(axes=((2, 0), 1), mode='hard')
    assert (hma.ndim_n, hma.ndim) == (2, 2)
    assert hma.trans == (0, 1)
    #
    hha = ha.fuse_legs(axes=((2, 0), 1), mode='hard')
    assert (hha.ndim_n, hha.ndim) == (2, 2)
    assert hha.trans == (0, 1)
    #
    assert yastn.norm(hma - hha) < tol
    #
    mma = ma.fuse_legs(axes=((2, 0), 1), mode='meta')
    assert (mma.ndim_n, mma.ndim) == (6, 2)
    assert mma.trans == (4, 3, 0, 1, 5, 2)
    #
    mha = ha.fuse_legs(axes=((2, 0), 1), mode='meta')
    assert (mha.ndim_n, mha.ndim) == (3, 2)
    assert mha.trans == (2, 0, 1)
    #
    fmma = yastn.fuse_meta_to_hard(mma)
    fmha = yastn.fuse_meta_to_hard(mha)
    fhha = yastn.fuse_meta_to_hard(hha)
    assert fmma.trans == (0, 1)
    assert fmha.trans == (0, 1)
    assert fhha is hha
    #
    assert yastn.norm(fmma - hha) < tol
    assert yastn.norm(fmha - hha) < tol
    assert yastn.norm(fhha - hha) < tol
    #
    umha = mha.unfuse_legs(axes=(0, 1))
    assert umha.trans == (3, 0, 1, 2)
    assert (umha.ndim_n, umha.ndim) == (4, 4)
    #
    # hard and meta unfuse at the same time
    ha = a.fuse_legs(axes=(0, 1, (2, 3), 4, 5), mode='hard')
    mha = ha.fuse_legs(axes=((0, 1), (3, 4), 2), mode='meta')
    mmha = mha.fuse_legs(axes=((1, 0), 2), mode='meta')
    assert (mmha.ndim_n, mmha.ndim) == (5, 2)
    assert mmha.trans == (3, 4, 0, 1, 2)
    assert mmha.mfs == ((4, 2, 1, 1, 2, 1, 1), (1,))
    #
    ummha = mmha.unfuse_legs(axes=(0, 1))
    assert (ummha.ndim_n, ummha.ndim) == (6, 4)
    assert ummha.trans == (4, 5, 0, 1, 2, 3)
    assert ummha.mfs == ((2, 1, 1), (2, 1, 1), (1,), (1,))
    #
    uummha = ummha.unfuse_legs(axes=(0, 1))
    assert (uummha.ndim_n, uummha.ndim) == (6, 6)
    assert uummha.trans == (4, 5, 0, 1, 2, 3)
    assert uummha.mfs == ((1,), (1,), (1,), (1,), (1,), (1,))
    assert (a.transpose((4, 5, 0, 1, 2, 3)) - uummha).norm() < tol
    #
    # hard and meta unfuse at the same time; other combination
    ha = a.fuse_legs(axes=(0, 1, 2, 3, (4, 5)), mode='hard')
    #
    mha = ha.fuse_legs(axes=((1, 0), 4, (3, 2)), mode='meta')
    assert mha.trans == (1, 0, 4, 3, 2)
    assert mha.mfs == ((2, 1, 1), (1,), (2, 1, 1))
    assert mha.is_consistent()
    #
    umha = mha.unfuse_legs(axes=(0, 1, 2))
    assert umha.trans == (1, 0, 4, 5, 3, 2)
    assert umha.mfs == ((1,), (1,), (1,), (1,), (1,), (1,))
    assert (a.transpose((1, 0, 4, 5, 3, 2)) - umha).norm() < tol
    assert umha.is_consistent()
    #
    umha = mha.unfuse_legs(axes=(0, 1))
    assert umha.trans == (1, 0, 4, 5, 3, 2)
    assert umha.mfs == ((1,), (1,), (1,), (1,), (2, 1, 1))
    assert umha.is_consistent()
    #
    umha = mha.unfuse_legs(axes=(1, 2))
    assert umha.trans == (1, 0, 4, 5, 3, 2)
    assert umha.mfs == ((2, 1, 1), (1,), (1,), (1,), (1,))
    assert umha.is_consistent()
    #
    umha = mha.unfuse_legs(axes=(1,))
    assert umha.trans == (1, 0, 4, 5, 3, 2)
    assert umha.mfs == ((2, 1, 1), (1,), (1,), (2, 1, 1))
    assert umha.is_consistent()


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_fuse_mix(config_kwargs, remove_blocks):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.randR(config=config_U1, s=(1, -1, 1, 1, -1, 1),
                    t=[(-3, -2), (-2, -1), (-1, 0), (0, 1), (1, 2), (2, 3)],
                    D=[(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)])
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)

    _test_fuse_mix(a)

    a = yastn.Tensor(config=config_U1, s=(1, -1, 1, 1, -1, 1))
    a.set_block(ts=(1, 2, -1, 2, 0, 0), Ds=(1, 2, 3, 4, 5, 6), val='rand')
    a.set_block(ts=(2, 1, 1, -2, 1, 1), Ds=(6, 5, 4, 3, 2, 1), val='rand')
    _test_fuse_mix(a)


def test_auxiliary_merging_functions(config_kwargs):
    mf1 = (1,)
    nt = yastn.tensor._merging._mf_to_ntree(mf1)
    mfx = yastn.tensor._merging._ntree_to_mf(nt)
    assert mf1 == mfx
    yastn.tensor._merging._ntree_eliminate_lowest(nt)
    new_mf1 = tuple(yastn.tensor._merging._ntree_to_mf(nt))
    assert new_mf1 == (1,)

    mf2 = (9, 5, 1, 3, 2, 1, 1, 1, 1, 4, 1, 3, 1, 1, 1)
    nt = yastn.tensor._merging._mf_to_ntree(mf2)
    mfx = yastn.tensor._merging._ntree_to_mf(nt)
    assert mf2 == mfx
    yastn.tensor._merging._ntree_eliminate_lowest(nt)
    new_mf2 = tuple(yastn.tensor._merging._ntree_to_mf(nt))
    assert new_mf2 == (6, 4, 1, 2, 1, 1, 1, 2, 1, 1)

    mf3 = (8, 2, 1, 1, 1, 5, 3, 1, 1, 1, 1, 1)
    nt = yastn.tensor._merging._mf_to_ntree(mf3)
    mfx = yastn.tensor._merging._ntree_to_mf(nt)
    assert mf3 == mfx
    yastn.tensor._merging._ntree_eliminate_lowest(nt)
    new_mf3 = tuple(yastn.tensor._merging._ntree_to_mf(nt))
    assert new_mf3 == (5, 1, 1, 3, 1, 1, 1)

    axes, new_mfs = yastn.tensor._merging._consume_mfs_lowest((mf1, mf2, mf3))
    assert axes == ((0,), (1,), (2, 3), (4,), (5,), (6,), (7, 8, 9), (10, 11), (12,), (13, 14, 15), (16,), (17,))
    assert (new_mf1, new_mf2, new_mf3) == new_mfs


def test_hard_intersection_fusion_data(config_kwargs):
    """
    Fusion data returned by _masks_hfs_intersection, for nested hard fusions of legs with different
    charge content, matches the one of a tensor built directly from the intersected legs.
    """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    intersection = yastn.tensor._merging._masks_hfs_intersection
    X = yastn.Leg(config_U1, s=-1, t=tuple(range(-8, 9)), D=(1,) * 17)  # all blocks are present

    def leg(t, D):
        return yastn.Leg(config_U1, s=1, t=t, D=D)

    La = [leg((-1, 0, 1), (1, 2, 1)), leg((0, 1), (2, 3)), leg((0, 2), (1, 2)), leg((-1, 0), (2, 1)), leg((0, 1, 2), (1, 1, 1))]
    Lb = [leg((0, 1, 2), (2, 1, 3)), leg((-1, 0, 1), (4, 2, 3)), leg((0, 1, 2), (1, 5, 2)), leg((-1, 0), (2, 1)), leg((1, 2), (1, 1))]
    Lc = [leg((0, 1), (2, 1)), leg((0, 1), (2, 3)), leg((0, 2), (1, 2)), leg((-1, 0), (2, 1)), leg((1, 2), (1, 1))]

    def fused(legs, tree):
        T = yastn.rand(config_U1, legs=legs + [X])
        if tree == 'pp':  # ((o, o), (o, o), o)
            T = T.fuse_legs(axes=((0, 1), (2, 3), 4, 5), mode='hard')
            return T.fuse_legs(axes=((0, 1, 2), 3), mode='hard')
        # tree == 'nested':  (o, ((o, o), o), o)
        T = T.fuse_legs(axes=(0, (1, 2), 3, 4, 5), mode='hard')
        T = T.fuse_legs(axes=(0, (1, 2), 3, 4), mode='hard')
        return T.fuse_legs(axes=((0, 1, 2), 3), mode='hard')

    for tree in ('pp', 'nested'):
        a, b, c = fused(La, tree), fused(Lb, tree).conj(), fused(Lc, tree)
        _, _, hfa, hfb = intersection(config_U1.sym, a.struct.legs[0], b.struct.legs[0], a.hfs[0], b.hfs[0])
        assert hfa == c.hfs[0]
        assert hfb == c.conj().hfs[0]
        # contraction of the fused legs agrees with the one of unfused legs
        r = yastn.tensordot(a, b, axes=(0, 0))
        au, bu = a.unfuse_legs(axes=0), b.unfuse_legs(axes=0)
        nf = au.ndim - 1
        ref = yastn.tensordot(au, bu, axes=(tuple(range(nf)), tuple(range(nf))))
        while ref.ndim != 2:
            au, bu = au.unfuse_legs(axes=tuple(range(nf))), bu.unfuse_legs(axes=tuple(range(nf)))
            nf = au.ndim - 1
            ref = yastn.tensordot(au, bu, axes=(tuple(range(nf)), tuple(range(nf))))
        assert (r - ref).norm() < tol

    # leg being a direct sum of (o, o) and o
    def summed(l0, l1, l2):
        A = yastn.rand(config_U1, legs=[l0, l1, X]).fuse_legs(axes=((0, 1), 2), mode='hard')
        B = yastn.rand(config_U1, legs=[l2, X])
        return yastn.block({(0,): A, (1,): B}, common_legs=(1,))

    a = summed(leg((0, 1), (1, 2)), leg((0, 1), (2, 1)), leg((-1, 0, 2), (1, 2, 1)))
    b = summed(leg((1, 2), (2, 3)), leg((-1, 0, 1), (1, 2, 1)), leg((0, 2), (2, 1))).conj()
    c = summed(leg((1,), (2,)), leg((0, 1), (2, 1)), leg((0, 2), (2, 1)))
    _, _, hfa, hfb = intersection(config_U1.sym, a.struct.legs[0], b.struct.legs[0], a.hfs[0], b.hfs[0])
    assert hfa == c.hfs[0]
    assert hfb == c.conj().hfs[0]


def test_unfuse_transposed(config_kwargs):
    """ Unfuse, in a single call, a few legs of a lazily transposed tensor that consist of different numbers of sub-legs. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=s, t=(0, 1), D=(2, 3)) for s in (1, 1, 1, 1, -1, -1)]
    a = yastn.rand(config_U1, n=1, legs=legs)
    groups = ((0, 1, 2), (3,), (4, 5))
    for mode in ('hard', 'meta'):
        f = a.fuse_legs(axes=groups, mode=mode)
        for order in ((0, 1, 2), (2, 1, 0), (1, 2, 0), (2, 0, 1)):
            ref = a.transpose(axes=sum((groups[i] for i in order), ()))
            u = f.transpose(axes=order).unfuse_legs(axes=(0, 1, 2))
            assert u.is_consistent()
            assert u.get_legs() == ref.get_legs()
            assert (u - ref).norm() < tol
    #
    # hard-fused legs next to a meta-fused leg, which itself contains a hard-fused leg
    legs = [yastn.Leg(config_U1, s=s, t=(0, 1), D=(1, 2)) for s in (1, 1, 1, 1, -1, -1, -1, -1)]
    a = yastn.rand(config_U1, n=1, legs=legs)
    f = a.fuse_legs(axes=((0, 1, 2), 3, (4, 5), (6, 7)), mode='hard').fuse_legs(axes=(0, (1, 2), 3), mode='meta')
    groups = ((0, 1, 2), (3, 4, 5), (6, 7))
    for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        ft = f.transpose(axes=order)
        for axes in ((0, 1), (0, 2), (1, 2), (0, 1, 2)):
            u = ft.unfuse_legs(axes=axes)
            ref = ft
            for ax in axes[::-1]:
                ref = ref.unfuse_legs(axes=ax)
            assert u.is_consistent()
            assert u.get_legs() == ref.get_legs()
            assert (u - ref).norm() < tol
            #
            u = u.unfuse_legs(axes=range(u.ndim))
            u = u.unfuse_legs(axes=range(u.ndim))  # hard-fused leg inside the meta-fused one
            assert (u - a.transpose(axes=sum((groups[i] for i in order), ()))).norm() < tol


@pytest.mark.parametrize('D', [{-1: 1, 0: 2, 1: 3, 2: 4}, {-1: 2, 0: 2, 1: 2, 2: 2}])
def test_transposed_mask_needed(config_kwargs, D):
    """
    Add and contract tensors sharing the same lazy transpose, where hard-fused legs have different charge content.

    For equal dimensions of all charges, fused legs differ only in charges.
    """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    def rand(t0, t1, t2, t3):
        legs = [yastn.Leg(config_U1, s=s, t=t, D=[D[x] for x in t]) for s, t in zip((1, 1, -1, -1, 1), (t0, t1, t2, t3, (0, 1)))]
        return yastn.rand(config_U1, legs=legs)

    a = rand((0, 1), (0, 1), (0, 1), (0, 1))
    b = rand((1, 2), (-1, 0), (0, 1), (0, 2))
    c = rand((-1, 0), (0, 1), (1, 2), (-1, 0))
    groups = ((0, 1), (2, 3), (4,))
    for order in ((0, 1, 2), (1, 0, 2), (2, 0, 1), (1, 2, 0)):
        fa, fb, fc = [x.fuse_legs(axes=groups, mode='hard').transpose(axes=order) for x in (a, b, c)]
        assert fa.trans == fb.trans == fc.trans
        axes = sum((groups[i] for i in order), ())
        for r, ref in ((fa + fb, a + b), (fa - fb, a - b),
                       (yastn.add(fa, fb, fc), yastn.add(a, b, c)),
                       (yastn.add(fa, fb, fa), yastn.add(a, b, a)),  # masks are needed only for the first pair
                       (yastn.add(fa, fa, fb), yastn.add(a, a, b))):  # and only for the last pair
            assert r.is_consistent()
            assert (r.unfuse_legs(axes=(0, 1, 2)) - ref.transpose(axes=axes)).norm() < tol
        #
        axes = (order.index(0), order.index(1))
        r = yastn.tensordot(fa.conj(), fb, axes=(axes, axes))
        ref = yastn.tensordot(a.conj(), b, axes=((0, 1, 2, 3), (0, 1, 2, 3)))
        assert ref.norm() > tol
        assert (r - ref).norm() < tol


def test_block_leg_with_lost_charge(config_kwargs):
    """
    Leg resulting from block() can lose a charge, e.g., in a contraction, while its fusion data still include that charge.
    Test operations that require masks for such a leg, and for its product with another leg.
    """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    def leg(t, D, s=1):
        return yastn.Leg(config_U1, s=s, t=t, D=D)

    X = leg((-2, -1, 0, 1, 2), (1, 2, 2, 2, 1), s=-1)
    P = yastn.ones(config_U1, legs=[leg((0, 2), (2, 1)), leg((0, 2), (2, 1), s=-1)])  # removes charge 1

    a0, a1 = [yastn.rand(config_U1, legs=[l, X]) for l in (leg((0, 1), (2, 1)), leg((0, 1, 2), (1, 3, 2)))]
    b0, b1 = [yastn.rand(config_U1, legs=[l, X]) for l in (leg((0, 1), (2, 1)), leg((0, 1), (1, 3)))]
    a = yastn.block({(0,): a0, (1,): a1}, common_legs=(1,)) @ P
    b = yastn.block({(0,): b0, (1,): b1}, common_legs=(1,))
    a0, a1 = a0 @ P, a1 @ P
    assert a.get_legs(axes=0).t == ((0,), (2,))  # charge 1 is lost
    assert b.get_legs(axes=0).t == ((0,), (1,))

    # contraction over a block leg is a sum of contractions of individual blocks
    ab = yastn.tensordot(a0, b0, axes=(0, 0), conj=(0, 1)) + yastn.tensordot(a1, b1, axes=(0, 0), conj=(0, 1))
    assert (yastn.tensordot(a, b, axes=(0, 0), conj=(0, 1)) - ab).norm() < tol

    # block leg fused with another leg
    c = yastn.rand(config_U1, legs=[leg((0, 1, 2), (1, 2, 1)), X])
    d = yastn.rand(config_U1, legs=[leg((0, 1), (1, 2)), X])
    ac = yastn.tensordot(a, c, axes=((), ())).fuse_legs(axes=((0, 2), 1, 3), mode='hard')
    bd = yastn.tensordot(b, d, axes=((), ())).fuse_legs(axes=((0, 2), 1, 3), mode='hard')
    cd = yastn.tensordot(c, d, axes=(0, 0), conj=(0, 1))
    ref = yastn.tensordot(ab, cd, axes=((), ())).transpose(axes=(0, 2, 1, 3))
    assert ref.norm() > tol
    assert (yastn.tensordot(ac, bd, axes=(0, 0), conj=(0, 1)) - ref).norm() < tol
    #
    r = ac + bd
    assert r.is_consistent()
    assert (r.unfuse_legs(axes=0) - ac.unfuse_legs(axes=0) - bd.unfuse_legs(axes=0)).norm() < tol
    assert abs(yastn.vdot(r, r) - yastn.vdot(ac, ac) - yastn.vdot(bd, bd) - 2 * yastn.vdot(ac, bd).real) < tol * yastn.vdot(r, r).real

    # union does not reintroduce a charge that is not present in any of the legs
    e = b @ yastn.ones(config_U1, legs=[leg((0,), (2,)), leg((0,), (2,), s=-1)])
    union = yastn.legs_union(a.get_legs(axes=0), e.get_legs(axes=0))
    assert union.t == ((0,), (2,))
    assert union.D == (3, 2)


def test_block_of_block_with_lost_charge(config_kwargs):
    """
    Nested block() flattens the direct sum. Fusion data of the result should not include
    charges that the inner block leg had lost, e.g., in a contraction.
    """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    def leg(t, D, s=1):
        return yastn.Leg(config_U1, s=s, t=t, D=D)

    X = leg((-2, -1, 0, 1, 2, 3), (1, 2, 2, 2, 1, 1), s=-1)
    P = yastn.ones(config_U1, legs=[leg((0, 2), (2, 1)), leg((0, 2), (2, 1), s=-1)])  # removes charge 1

    def rand(*legs):
        r = yastn.rand(config_U1, legs=[*legs, X])
        return r.fuse_legs(axes=((0, 1), 2), mode='hard') if len(legs) == 2 else r

    def block(*tensors):
        return yastn.block({(n,): x for n, x in enumerate(tensors)}, common_legs=(1,))

    # inner blocks: product of two legs; elementary leg; elementary leg with a single charge that gets lost in a
    a = [rand(leg((0, 1), (1, 2)), leg((0, 1), (2, 1))), rand(leg((0, 1, 2), (1, 3, 2))), rand(leg((1,), (2,)))]
    b = [rand(leg((0, 1), (1, 2)), leg((0, 1), (2, 1))), rand(leg((0, 1), (1, 3))), rand(leg((1, 2), (2, 1)))]
    c = rand(leg((0, 1), (2, 2)))
    d = rand(leg((0, 1, 3), (2, 2, 1)))

    inner = block(*a) @ P
    assert inner.get_legs(axes=0).t == ((0,), (2,))  # charge 1 is lost
    ac = block(inner, c)
    bd = block(block(*b), d)
    assert ac.is_consistent()
    assert ac.get_legs(axes=0).history() == bd.get_legs(axes=0).history() == 's(p(oo)ooo)'

    # dimensions following from fusion data match those of the leg
    leg_ac = ac.get_legs(axes=0)
    for t, D in leg_ac.tD.items():
        assert D == sum(l.tD.get(t, 0) for l in (leg_ac.hf.legs[0], *leg_ac.hf.legs[3:]))

    ref = sum(yastn.vdot(x @ P, y) for x, y in zip(a[:2], b[:2])) + yastn.vdot(c, d)  # a[2] @ P has no blocks
    assert abs(yastn.vdot(ac, bd) - ref) < tol
    r = ac + bd
    assert r.is_consistent()
    assert abs(yastn.vdot(r, r) - yastn.vdot(ac, ac) - yastn.vdot(bd, bd) - 2 * ref) < tol * yastn.vdot(r, r)

    ref = yastn.tensordot(c, d, axes=(0, 0), conj=(0, 1))
    for x, y in zip(a[:2], b[:2]):
        ref = ref + yastn.tensordot(x @ P, y, axes=(0, 0), conj=(0, 1))
    assert (yastn.tensordot(ac, bd, axes=(0, 0), conj=(0, 1)) - ref).norm() < tol


def test_fuse_hard_dense(config_kwargs):
    # for dense
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    a = yastn.rand(config=config_dense, s=(-1, 1, 1, -1), D=(6, 2, 6, 2), dtype='float64')
    af = yastn.fuse_legs(a, axes=((1, 2), (3, 0)), mode='hard')
    tra = yastn.trace(a, axes=((1, 2), (3, 0)))
    traf = yastn.trace(af, axes=(0, 1))
    assert yastn.norm(tra - traf) < tol


@torch_test
@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_fuse_unfuse_backward(config_kwargs, remove_blocks, dtype):
    """
    Gradients of fuse_legs and unfuse_legs.

    Both operations only change positions of elements, hence the gradient of vdot(f(b), f(a)) over a is equal to b.
    """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=-1, t=(-1, 1, 2), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(4, 5, 6)),
            yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(3, 8, 9)),
            yastn.Leg(config_U1, s=-1, t=(-1, 1, 2), D=(3, 11, 12))]
    a = yastn.rand(config=config_U1, legs=legs, dtype=dtype)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = yastn.rand_like(a)

    def fuse(x):
        return x.fuse_legs(axes=((0, 2), 1, 3), mode='hard')

    def fuse_unfuse(x):
        return x.fuse_legs(axes=((3, 0, 1), 2), mode='hard').unfuse_legs(axes=0)

    for f in (fuse, fuse_unfuse):
        c = a.clone().detach()
        c.requires_grad_(True)
        yastn.vdot(f(b), f(c)).real.backward()
        assert yastn.norm(c.grad() - b) < tol


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_leg_product(config_kwargs, remove_blocks):
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    l0 = yastn.Leg(config_Z2xU1, s=-1, t=[(0, -1), (0, 1), (1, -1), (1, 1)], D=(1, 2, 2, 4))
    l1 = yastn.Leg(config_Z2xU1, s=1, t=[(0, 0), (0, 2), (1, 0), (1, 2)], D=(7, 8, 9, 10))
    l2 = yastn.Leg(config_Z2xU1, s=1, t=[(0, -1), (0, 1), (1, -1), (1, 1)], D= (9, 4, 3, 2))
    l3 = yastn.Leg(config_Z2xU1, s=-1, t=[(0, 0), (0, 2), (1, 0), (1, 2)], D=(5, 6, 7, 8))

    a = yastn.rand(config=config_Z2xU1, legs=[l0, l1, l2, l3])
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)

    fa = yastn.fuse_legs(a, axes=((0, 1), (2, 3)), mode='hard')
    pfa0 = yastn.leg_product(l0, l1)
    lfa0 = fa.get_legs(axes=0)
    pfa1 = yastn.leg_product(l2, l3)
    lfa1 = fa.get_legs(axes=1)
    assert (pfa0, pfa1) == (lfa0, lfa1)

    ffa = yastn.fuse_legs(fa, axes=[(0, 1)], mode='hard')
    pffa = yastn.leg_product(lfa0, lfa1, t_allowed=[(0, 0)])
    lffa = ffa.get_legs(axes=0)
    assert pffa == lffa
    assert pffa.is_fused()

    ul0, ul1 = lfa0.unfuse_leg()
    ul2, ul3 = lfa1.unfuse_leg()
    ulf0, ulf1 = lffa.unfuse_leg()
    assert (ul0, ul1, ul2, ul3) == (l0, l1, l2, l3)
    assert (ulf0, ulf1) == (lfa0, lfa1)
    assert not ul0.is_fused()


def test_initialize_eye(config_kwargs):
    """ eye() for legs resulting from nested hard fusions. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(1, 2, 1)),
            yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(2, 3, 2)),
            yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(3, 4, 3)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(1, 3, 1))]
    a = yastn.rand(config=config_U1, legs=legs)
    b = a.fuse_legs(axes=(0, (1, 2), 3), mode='hard')
    c = b.fuse_legs(axes=(0, (1, 2)), mode='hard')
    leg = c.get_legs(axes=1).conj()
    #
    # legs with opposite signatures; identity
    e = yastn.eye(config_U1, legs=leg, isdiag=False)
    assert e.isdiag is False
    assert (c - c @ e).norm() < tol
    #
    e = e.unfuse_legs(axes=(0, 1)).unfuse_legs(axes=(0, 2))
    assert e.get_legs() == (*(l.conj() for l in legs[1:]), *legs[1:])
    aa = yastn.tensordot(a, e, axes=((1, 2, 3), (0, 1, 2)))
    assert (a - aa).norm() < tol
    #
    # legs with the same signature; equivalent to flip_charges on all fused legs
    e = yastn.eye(config_U1, legs=[leg, leg], isdiag=False)
    af = a.flip_charges(axes=(1, 2, 3))
    cf = af.fuse_legs(axes=(0, (1, 2), 3), mode='hard').fuse_legs(axes=(0, (1, 2)), mode='hard')
    assert (c @ e - cf).norm() < tol
    #
    # not fused legs with the same signature; only charges -1 and 1 have a match
    leg = yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(1, 2, 3))
    e = yastn.eye(config_U1, legs=[leg, leg], isdiag=False)
    assert e.get_shape() == (3, 3)
    assert abs(yastn.vdot(e, e) - 2) < tol

    leg = b.fuse_legs(axes=(0, (1, 2)), mode='meta').get_legs(axes=1)
    with pytest.raises(yastn.YastnError, match="does not support 'meta'-fused legs"):
        yastn.eye(config_U1, legs=leg.conj(), isdiag=False)


@pytest.mark.parametrize('default_fusion', ['hard', 'meta'])
def test_initialize_eye_many_fused_legs(config_kwargs, default_fusion):
    """ eye() for legs being hard fusions of various numbers of legs, independently of default_fusion. """
    config_U1 = yastn.make_config(sym='U1', **{**config_kwargs, 'default_fusion': default_fusion})
    legs = [yastn.Leg(config_U1, s=s, t=t, D=D) for s, t, D in
            ((1, (0, 1), (1, 2)), (-1, (-1, 0), (2, 1)), (1, (0, 2), (2, 1)), (1, (0, 1), (1, 1)), (-1, (0, 1, 2, 3), (1, 2, 2, 1)))]
    a = yastn.rand(config_U1, legs=legs)

    fused = [a.fuse_legs(axes=((0, 1), 2, 3, 4), mode='hard'),
             a.fuse_legs(axes=((0, 1, 2), 3, 4), mode='hard'),
             a.fuse_legs(axes=((0, 1, 2, 3), 4), mode='hard'),
             a.fuse_legs(axes=((0, 1), 2, 3, 4), mode='hard').fuse_legs(axes=((0, 1, 2), 3), mode='hard')]
    for f, history in zip(fused, ('p(oo)', 'p(ooo)', 'p(oooo)', 'p(p(oo)oo)')):
        leg = f.get_legs(axes=0)
        assert leg.history() == history
        for lin in (leg.conj(), [leg.conj(), leg]):
            e = yastn.eye(config_U1, legs=lin, isdiag=False)
            assert e.is_consistent()
            assert [l.history() for l in e.get_legs()] == [history, history]
            assert e.get_signature() == (-leg.s, leg.s)
            assert np.allclose(e.to_numpy(), np.eye(e.get_shape(axes=0)))
            assert (yastn.tensordot(e, f, axes=(0, 0)) - f).norm() < tol


def test_initialize_eye_fused_legs_charges(config_kwargs):
    """ eye() for hard-fused legs has the requested total charge, and only those charges on legs that were provided. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(1, 2))

    # fused legs with a subset of charges {0, 1, 2} that follow from the product
    f0 = yastn.leg_product(leg, leg, t_allowed=[(1,)])
    f1 = yastn.leg_product(leg, leg, t_allowed=[(0,), (1,)])
    f3 = yastn.leg_product(leg, f1, leg, t_allowed=[(1,), (3,)])
    for f in (f0, f1, f3):
        for n in (None, 0, (0,)):
            e = yastn.eye(config_U1, legs=[f, f.conj()], isdiag=False, n=n)
            assert e.is_consistent()
            assert e.n == (0,)
            assert e.get_legs() == (f, f.conj())
            assert np.allclose(e.to_numpy(), np.eye(sum(f.D)))
        a = yastn.rand(config_U1, legs=[f, leg, leg.conj(), leg.conj()])
        assert (yastn.tensordot(e, a, axes=(1, 0)) - a).norm() < tol

    # nonzero total charge; each allowed block is an identity matrix, as for legs that are not fused
    g0, g1 = yastn.leg_product(leg, leg), yastn.leg_product(leg, leg).conj()
    e = yastn.eye(config_U1, legs=[g0, g1], isdiag=False, n=1)
    ref = yastn.eye(config_U1, legs=[g0.drop_history(), g1.drop_history()], isdiag=False, n=1)
    for x in (e, ref):
        assert x.is_consistent()
        assert x.n == (1,)
        assert x.get_blocks_charge() == ((1, 0), (2, 1))
        assert x.get_blocks_shape() == ((4, 1), (4, 4))
    assert e.get_legs(axes=0).history() == e.get_legs(axes=1).history() == 'p(oo)'
    assert (e.drop_leg_history() - ref).norm() < tol
    assert abs(e.norm() ** 2 - 5) < tol

    # sub-legs of two legs have different charges; elements are 1 for matching elements of sub-legs
    l0 = yastn.leg_product(leg, leg)
    l1 = yastn.leg_product(leg, yastn.Leg(config_U1, s=1, t=(0,), D=(1,))).conj()
    e = yastn.eye(config_U1, legs=[l0, l1], isdiag=False)
    assert e.is_consistent()
    assert e.get_legs(axes=1) == l1
    assert abs(e.norm() ** 2 - 3) < tol
    b = yastn.rand(config_U1, n=1, legs=[l1.conj()])
    assert (yastn.tensordot(b, e, axes=(0, 1)).unfuse_legs(axes=0) - b.unfuse_legs(axes=0)).norm() < tol

    # both legs with the same signature
    e = yastn.eye(config_U1, legs=[yastn.leg_product(leg, leg.conj(), t_allowed=[(0,)])] * 2, isdiag=False)
    assert e.is_consistent()
    assert e.get_signature() == (1, 1)
    assert e.get_blocks_charge() == ((0, 0),)
    assert abs(e.norm() ** 2 - 1) < tol  # only charges (0, 0) of sub-legs match (0, 0)


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
