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
""" Test adding a single block to the tensor with yastn.set_block """
from itertools import product
import numpy as np
import pytest
import yastn

tol = 1e-12  #pylint: disable=invalid-name


def test_U1(config_kwargs):
    """ initialization of tensor with U1 symmetry """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    # 3-dim tensor
    a = yastn.Tensor(config=config_U1, s=(-1, 1, 1))  # initialize empty tensor
    assert a.get_shape() == (0, 0, 0)
    a.set_block(ts=(1, -1, 2), Ds=(2, 5, 3), val='rand')  # add a block filled with random numbers
    a.set_block(ts=(2, 0, 2), Ds=(3, 6, 3), val='rand')  # add a block filled with random numbers
    assert (1, -1, 2) in a
    assert (2, 0, 2) in a
    assert a.to_numpy().shape == a.get_shape() == (5, 11, 3)

    b = yastn.Tensor(config=config_U1, s=(-1, 1, 1))  # initialize empty tensor
    b.set_block(ts=(1, 0, 1), Ds=(2, 6, 2), val='rand')  # add a block filled with random numbers
    b.set_block(ts=(2, 0, 2), Ds=(3, 6, 3), val='rand')  # add a block filled with random numbers
    assert b.to_numpy().shape == b.get_shape() == (5, 6, 5)

    legs = (yastn.Leg(config_U1, s=-1, t=(-2, 0, 2), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(0, 2), D=(1, 2,)),
            yastn.Leg(config_U1, s=1, t=(-2, 0, 2), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(0,), D=(1,)))
    c = yastn.ones(config=config_U1, legs=legs)
    assert c.get_shape() == (6, 3, 6, 1)
    assert pytest.approx(c.norm().item() ** 2, rel=tol) == 30
    c.set_block(ts=(-2, 0, -2, 0), val='zeros')  # replaces existing block
    assert (-2, 0, -2, 0) in c
    assert c.get_shape() == (6, 3, 6, 1)
    assert pytest.approx(c.norm().item() ** 2, rel=tol) == 29
    assert c.nblocks == 5
    c.set_block(ts=(2, 0, 0, 2), Ds=(3, 1, 2, 3), val='ones')  # adds a new block changing tensor shape
    assert c.get_shape() == (6, 3, 6, 4)
    assert pytest.approx(c.norm().item() ** 2, rel=tol) == 47
    assert c.nblocks == 6

    # 0-dim tensor
    a = yastn.ones(config=config_U1)  # s=() # t=(), D=()
    assert pytest.approx(a.item(), rel=tol) == 1
    a.set_block(val=3)
    assert pytest.approx(a.item(), rel=tol) == 3
    assert a.get_shape() == ()

    # diagonal tensor
    a = yastn.rand(config=config_U1, isdiag=True, t=0, D=5)
    # for U1 simplified notation of charges avoiding some brackets is usually supported, if unambiguous.
    a.set_block(ts=0, val='rand')
    a.set_block(ts=1, val='rand', Ds=4)
    assert 0 in a
    npa = a.to_numpy()
    assert npa.shape == a.get_shape() == (9, 9)
    assert a.is_consistent()
    assert np.linalg.norm(np.diag(np.diag(npa)) - npa) < tol  # == 0.0


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_Z2xU1(config_kwargs, remove_blocks):
    """ initialization of tensor with more complicated symmetry indexed by 2 numbers"""
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    # 3-dim tensor
    legs = [yastn.Leg(config_Z2xU1, s=-1, t=[(0, 0), (1, 0), (0, 2), (1, 2)], D=[1, 2, 2, 4]),
            yastn.Leg(config_Z2xU1, s=1, t=[(0, -2), (0, 2)], D=[1, 2]),
            yastn.Leg(config_Z2xU1, s=1, t=[(0, -2), (0, 0), (0, 2), (1, -2), (1, 0), (1, 2)], D=[2, 4, 6, 3, 6, 9])]
    a = yastn.ones(config=config_Z2xU1, legs=legs)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    assert a.get_shape() == (9, 3, 30)
    assert pytest.approx(a.norm().item() ** 2, rel=tol) == a.size == 104

    a.set_block(ts=((0, 0), (0, 0), (0, 0)), Ds=(1, 5, 4), val=np.sqrt(np.arange(20)))
    assert ((0, 0), (0, 0), (0, 0)) in a
    assert pytest.approx(a.norm().item() ** 2, rel=tol) == 294  # sum(range(20)) == 190
    assert a.get_shape() == (9, 8, 30)
    assert a.is_consistent()

    # setting values in the exhisting block are also possible using __setitem__
    a[(0, 0, 0, 0, 0, 0)] = a[(0, 0, 0, 0, 0, 0)] * 2
    assert pytest.approx(a.norm().item() ** 2, rel=tol) == 864  # sum(4 * range(20)) == 760

    b = a.fuse_legs(axes=((0, 1), 2), mode='hard')  # if tensor is hard-fused, have to refer to fused blocks
    assert ((0, 0), (0, 0)) in b

    a = a.fuse_legs(axes=((0, 1), 2), mode='meta')
    # if tensor is meta-fused, have to refer to unfused blocks
    assert ((0, 0), (0, 0), (0, 0)) in a
    a.set_block(ts=((0, 0), (0, 0), (0, 0)), Ds=(1, 5, 4), val=np.sqrt(np.arange(20)))
    assert pytest.approx(a.norm().item() ** 2, rel=tol) == 294  # sum(range(20)) == 190
    assert a.get_shape() == (72, 30)
    assert a.get_shape(native=True) == (9, 8, 30)

    # 3-dim tensor
    legs = [yastn.Leg(config_Z2xU1, s=-1, t=[(0, 1), (1, 0)], D=[1, 2]),
            yastn.Leg(config_Z2xU1, s=1, t=[(0, 0)], D=[3]),
            yastn.Leg(config_Z2xU1, s=1, t=[(0, 1), (1, 0)], D=[1, 2])]
    a = yastn.ones(config=config_Z2xU1, legs=legs)
    assert a.get_shape() == (3, 3, 3)

    a.set_block(ts=((0, 1), (0, -2), (0, 3)), Ds=(1, 5, 6), val='ones')
    a.set_block(ts=(0, 1, 0, -2, 0, 3), Ds=(1, 5, 6), val='ones') # those two have the same effect
    assert ((0, 1), (0, -2), (0, 3)) in a
    assert (0, 1, 0, -2, 0, 3) in a
    assert a.get_shape() == (3, 8, 9)
    assert a.is_consistent()

    # diagonal tensor
    leg = yastn.Leg(config_Z2xU1, s=1, t=[(0, 0), (1, 1), (0, 2)], D=[2, 3, 5])
    a = yastn.rand(config=config_Z2xU1, isdiag=True, legs=[leg, leg.conj()])
    assert a.get_shape() == (10, 10)

    a.set_block(ts=(0, 0), val='ones')  # in a diagonal tensor, can fill-in matching charge on a second leg
    a.set_block(ts=((1, 1), (1, 1)), val='ones')
    a.set_block(ts=((0, 2), (0, 2)), val='ones')
    a.set_block(ts=(1, 3), val='ones', Ds=1)
    assert (1, 3) in a
    npa = a.to_numpy()
    assert npa.shape == a.get_shape() == (11, 11)
    assert np.allclose(npa, np.eye(11), rtol=tol, atol=tol)
    assert a.is_consistent()


def test_set_block_transpose(config_kwargs):
    """ Tensor.__getitem__  with transpose. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = (yastn.Leg(config_U1, s=1, t=(-2, 0, 2), D=(2, 1, 3)),
            yastn.Leg(config_U1, s=-1, t=(-1, 1), D=(3, 2)),
            yastn.Leg(config_U1, s=1, t=(-2, 0, 2), D=(1, 3, 4)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(4, 2, 5)))
    a = yastn.rand(config=config_U1, legs=legs)
    #
    # get block of a
    block0 = a[(-2, -1, 2, 1)]
    assert block0.shape == (2, 3, 4, 5)
    #
    # transpose a, and get the same block after transpose
    at = a.transpose(axes=(3, 2, 0, 1))
    block1 = at[(1, 2, -2, -1)]
    assert block1.shape == (5, 4, 2, 3)
    block0t = config_U1.backend.permute_dims(block0, block0.shape, axes=(3, 2, 0, 1))
    assert config_U1.backend.allclose(block0t, block1, rtol=1e-12, atol=1e-12)
    #
    # set block of a.transpose, and check that it is properly assigned in a
    new = np.arange(2 * 3 * 4 * 5).reshape(5, 4, 2, 3)
    at[(1, 2, -2, -1)] = config_U1.backend.to_tensor(new, Ds=new.size, dtype=a.yastn_dtype, device=a.device)
    new_rt = config_U1.backend.to_numpy(a[(-2, -1, 2, 1)])
    assert np.allclose(new, new_rt.transpose((3, 2, 0, 1)), atol=1e-12, rtol=1e-12)


def test_contains_transpose(config_kwargs):
    """ test ``key in tensor`` for a tensor with a pending transpose """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.rand(config=config_U1, s=(1, 1, -1, -1), n=1,
                   t=((0, 1, 2), (0, 1), (0, 1, 3), (0, 1)), D=((1, 2, 3), (2, 3), (1, 2, 1), (3, 1)))
    b = a.transpose(axes=(2, 0, 3, 1))
    assert b.trans != (0, 1, 2, 3)
    c = b.consume_transpose()
    keys = set(product(range(4), repeat=4))
    assert {key for key in keys if key in b} == {key for key in keys if key in c} == set(c.get_blocks_charge())
    assert all(b[key].shape == c[key].shape for key in keys if key in b)

    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    a = yastn.Tensor(config=config_Z2xU1, s=(1, 1, -1))
    a.set_block(ts=((0, 1), (1, 2), (1, 3)), Ds=(1, 2, 3), val='rand')
    b = a.transpose(axes=(2, 0, 1))
    assert ((1, 3), (0, 1), (1, 2)) in b
    assert (1, 3, 0, 1, 1, 2) in b
    assert ((0, 1), (1, 2), (1, 3)) not in b
    assert ((1, 3), (0, 1)) not in b  # wrong number of charges


def test_dense(config_kwargs):
    """ initialization of dense tensor with no symmetry """
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    # 3-dim tensor
    a = yastn.Tensor(config=config_dense, s=(-1, 1, 1))  # initialize empty tensor
    a.set_block(Ds=(4, 5, 6), val='rand')  # add the only possible block for dense tensor
    npa = a.to_numpy()
    assert np.isrealobj(npa) == (config_dense.default_dtype == 'float64')
    assert npa.shape == a.get_shape() == (4, 5, 6)
    assert a.is_consistent()

    # 0-dim tensor
    a = yastn.Tensor(config=config_dense)  # s=()
    a.set_block(val=3)  # 0-dim tensor is a number
    npa = a.to_numpy()
    assert np.isrealobj(npa) == (config_dense.default_dtype == 'float64')
    assert npa.shape == a.get_shape() == ()
    assert pytest.approx(a.item(), rel=tol) == 3
    assert a.is_consistent()

    # 1-dim tensor
    a = yastn.Tensor(config=config_dense, s=1)  # s=(1,)
    a.set_block(Ds=5, val='ones')
    npa = a.to_numpy()
    assert np.isrealobj(npa) == (config_dense.default_dtype == 'float64')
    assert npa.shape == a.get_shape() == (5,)
    assert a.is_consistent()

    # diagonal tensor
    a = yastn.Tensor(config=config_dense, isdiag=True)
    a.set_block(Ds=5, val='ones')
    npa = a.to_numpy()
    assert np.isrealobj(npa) == (config_dense.default_dtype == 'float64')
    assert npa.shape == a.get_shape() == (5, 5)
    assert a.is_consistent()
    assert np.linalg.norm(np.diag(np.diag(npa)) - npa) < tol  # == 0.0


def test_set_block_hard_fused(config_kwargs):
    """ Dimensions of a new block have to agree with fusion data of hard-fused legs. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(1, 2))
    legc = yastn.Leg(config_U1, s=-1, t=(0, 1, 2), D=(1, 1, 1))
    #
    # product of spaces: sectors 0, 1, 2 of the fused leg have dimensions 1, 4, 4
    a = yastn.rand(config=config_U1, legs=[leg, leg, legc]).fuse_legs(axes=((0, 1), 2), mode='hard')
    # direct sum of spaces: sectors 0, 1, 2 of the blocked leg have dimensions 1, 5, 4
    legs = [yastn.Leg(config_U1, s=1, t=(0, 1), D=(1, 2)), yastn.Leg(config_U1, s=1, t=(1, 2), D=(3, 4))]
    b = yastn.block({n: yastn.rand(config=config_U1, legs=[lg, legc]) for n, lg in enumerate(legs)}, common_legs=1)
    #
    for x, D1 in [(a, 4), (b, 5)]:
        assert x.get_legs(axes=0).tD[(1,)] == D1
        y = x.copy()
        y[(1, 1)] = y[(1, 1)] * 0
        y = y.remove_zero_blocks()
        assert y.get_legs(axes=0).t == ((0,), (2,))  # fused leg has lost charge 1, but fusion data have it
        #
        for ts, Ds in [((1, 1), (D1 - 1, 1)), ((1, 1), (D1 + 1, 1)), ((3, 3), (1, 1))]:
            with pytest.raises(yastn.YastnError, match="Provided Ds is not consistent with fusion data of hard-fused legs."):
                y.set_block(ts=ts, Ds=Ds, val='ones')
        #
        y.set_block(ts=(1, 1), Ds=(D1, 1), val=x[(1, 1)])
        assert y.is_consistent()
        assert (x - y).norm() < tol
        if x is a:
            assert (a.unfuse_legs(axes=0) - y.unfuse_legs(axes=0)).norm() < tol
    #
    # nested fusion, also with an additional layer of meta-fusion; Ds refer to native legs
    c = yastn.rand(config=config_U1, legs=[leg, leg, leg, legc, legc])
    c = c.fuse_legs(axes=((0, 1), 2, 3, 4), mode='hard').fuse_legs(axes=((0, 1), 2, 3), mode='hard')
    d = c.fuse_legs(axes=((0, 1), 2), mode='meta')
    for x in (c, d):
        D3 = c.get_legs(axes=0).tD[(3,)]
        assert D3 == 8
        y = x.copy()
        for ts in ((3, 1, 2), (3, 2, 1)):
            y[ts] = y[ts] * 0
        y = y.remove_zero_blocks()
        with pytest.raises(yastn.YastnError, match="Provided Ds is not consistent with fusion data of hard-fused legs."):
            y.set_block(ts=(3, 1, 2), Ds=(D3 + 1, 1, 1), val='ones')
        for ts in ((3, 1, 2), (3, 2, 1)):
            y.set_block(ts=ts, Ds=(D3, 1, 1), val=x[ts])
        assert (x - y).norm() < tol


def test_set_block_exceptions(config_kwargs):
    """ test raise YaseError by set_block()"""
    # 3-dim tensor
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    a = yastn.ones(config=config_U1, legs=[leg, leg, leg.conj()])
    b = a.copy()
    with pytest.raises(yastn.YastnError):
        b = a.copy()
        b.set_block(ts=(0, 0, 0), Ds=(3, 2, 2), val='ones')  # here (3, ...) is inconsistent bond dimension
        # Inconsistend bond dimension of charge.
    with pytest.raises(yastn.YastnError):
        b = a.copy()
        b.set_block(ts=(0, 0), Ds=(2, 2), val='ones')
        # Size of ts is not consistent with tensor rank and the number of symmetry sectors.
    with pytest.raises(yastn.YastnError):
        b = a.copy()
        b.set_block(ts=(0, 0, 0), Ds=(2, 2), val='ones')
        # 'Size of Ds is not consistent with tensor rank.'
    with pytest.raises(yastn.YastnError):
        b = a.copy()
        b.set_block(ts=(3, 0, 0), Ds=(2, 2, 2), val='ones')
        # Charges ts are not consistent with the symmetry rules: f(t @ s) == n
    with pytest.raises(yastn.YastnError):
        b = a.copy()
        b.set_block(ts=(1, 1, 2), val='ones')
        # Provided Ds. Cannot infer all bond dimensions from existing blocks.
    with pytest.raises(yastn.YastnError):
        b = yastn.Tensor(config=config_U1, isdiag=True)
        b.set_block(ts=(0, 0), Ds=(1, 2), val='ones')
        # Diagonal tensor requires the same bond dimensions on both legs.
    with pytest.raises(yastn.YastnError):
        b= a.copy()
        b.set_block(ts=(0, 0, 0), val='four')
        # val should be in ("zeros", "ones", "rand")
    with pytest.raises(yastn.YastnError):
        a[(1, 1, 1)] = np.ones((3, 3, 3))
        # tensor does not have block specified by key
    with pytest.raises(yastn.YastnError):
        a[(1, 1, 1)]
        # tensor does not have block specified by key
    with pytest.raises(yastn.YastnError):
        b= a.fuse_legs(axes=((0,1),2))
        b.set_block(ts=(0,0), Ds=a[(0,0)].shape, val='zeros') # cannot set blocks on fused tensors


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0", "--backend", "torch"])
