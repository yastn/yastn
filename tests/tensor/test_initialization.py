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
""" yastn.rand(), yastn.zeros(), yastn.ones(), yastn.eye()  yastn.to_numpy() """
import numpy as np
import pytest
import yastn

tol = 1e-12  #pylint: disable=invalid-name


def test_initialize_dense(config_kwargs):
    """ initialization of dense tensor with no symmetry """
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    #
    # 3-dim tensor
    a = yastn.ones(config=config_dense, s=(-1, 1, 1), D=(1, 2, 3))
    npa = a.to_numpy()
    assert np.isrealobj(npa) == (config_dense.default_dtype == 'float64')
    assert npa.shape == a.get_shape() == (1, 2, 3)
    assert a.size == np.sum(npa != 0.)
    assert a.is_consistent()

    b = yastn.ones(config=config_dense, legs=a.get_legs())
    assert yastn.norm(a - b) < tol  # == 0.0
    assert b.is_consistent()

    # 0-dim tensor
    a = yastn.ones(config=config_dense)  # s=() D=()
    npa = a.to_numpy()
    assert np.isrealobj(npa) == (config_dense.default_dtype == 'float64')
    assert npa.shape == a.get_shape() == ()
    assert a.size == np.sum(npa != 0.)
    assert pytest.approx(a.item(), rel=tol) == 1
    assert a.is_consistent()

    # 1-dim tensor
    a = yastn.zeros(config=config_dense, s=1, D=5)  # s=(1,)
    npa = a.to_numpy()
    assert np.isrealobj(npa) == (config_dense.default_dtype == 'float64')
    assert npa.shape == a.get_shape() == (5,)
    assert a.is_consistent()

    b = yastn.zeros(config=config_dense, legs=a.get_legs())
    assert yastn.norm(a - b) < tol  # == 0.0
    assert a.struct == b.struct

    # diagonal tensor
    a = yastn.rand(config=config_dense, isdiag=True, D=5)
    npa = a.to_numpy()
    assert np.isrealobj(npa) == (config_dense.default_dtype == 'float64')
    assert npa.shape == a.get_shape() == (5, 5)
    assert a.size == np.sum(npa != 0.)
    assert a.is_consistent()
    assert np.linalg.norm(np.diag(np.diag(npa)) - npa) < tol  # == 0.0
    #
    # rand options
    config_dense.backend.random_seed(seed=0)
    D = 1000
    c = yastn.rand(config=config_dense, s=1, D=D).to_numpy()
    assert sum(c > 0) > 0.45 * D and sum(c < 0) > 0.45 * D
    #
    c = yastn.rand(config=config_dense, distribution=(0, 1), s=1, D=D).to_numpy()
    assert sum(c >= 0) == D and sum(c <= 1) == D
    #
    c = yastn.rand(config=config_dense, distribution='normal', s=1, D=D).to_numpy()
    assert sum(c < 1) > 0.79 * D and sum(c > 1) > 0.11 * D
    #
    c = yastn.rand(config=config_dense, s=1, D=D, dtype='complex128').to_numpy()
    assert sum(c.imag > 0) > 0.45 * D and sum(c.imag < 0) > 0.45 * D
    assert sum(c.real > 0) > 0.45 * D and sum(c.real < 0) > 0.45 * D
    #
    c = yastn.rand(config=config_dense, distribution=(0, 1), s=1, D=D, dtype='complex128').to_numpy()
    assert sum(c.imag >= 0) == D and sum(c.imag <= 1) == D
    assert sum(c.real >= 0) == D and sum(c.real <= 1) == D
    #
    c = yastn.rand(config=config_dense, distribution='normal', s=1, D=D, dtype='complex128').to_numpy()
    assert sum(c.imag < np.sqrt(0.5)) > 0.79 * D and sum(c.imag > np.sqrt(0.5)) > 0.11 * D
    assert sum(c.real < np.sqrt(0.5)) > 0.79 * D and sum(c.real > np.sqrt(0.5)) > 0.11 * D
    #
    legs = [yastn.Leg(config_dense, s=-1, D=(1,)),
            yastn.Leg(config_dense, s=1, D=())]
    a1 = yastn.ones(config=config_dense, legs=legs)
    assert a1.shape == (0, 0)


def test_initialize_U1(config_kwargs):
    """ initialization of tensor with U1 symmetry """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    #
    # 4-dim tensor
    legs = [yastn.Leg(config_U1, s=-1, t=(-2, 0, 2), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(0, 2), D=(1, 2)),
            yastn.Leg(config_U1, s=1, t=(-2, 0, 2), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(0,), D=(1,))]

    a1 = yastn.ones(config=config_U1, legs=legs)
    a2 = yastn.ones(config=config_U1, s=(-1, 1, 1, 1),
                  t=((-2, 0, 2), (0, 2), (-2, 0, 2), 0),
                  D=((1, 2, 3), (1, 2), (1, 2, 3), 1))
    a3 = yastn.ones(config=config_U1, legs=a2.get_legs())

    assert yastn.norm(a1 - a2) < tol  # == 0.0
    assert yastn.norm(a1 - a3) < tol  # == 0.0

    npa = a1.to_numpy()
    assert np.isrealobj(npa) == (config_U1.default_dtype == 'float64')
    assert npa.shape == a1.get_shape() == (6, 3, 6, 1)
    assert a1.size == np.sum(npa != 0.)
    assert a1.is_consistent()
    #
    # 0-dim tensor
    a = yastn.ones(config=config_U1)  # s=()  # t=(), D=()
    npa = a.to_numpy()
    assert np.isrealobj(npa) == (config_U1.default_dtype == 'float64')
    assert npa.shape == a.get_shape() == ()
    assert a.size == np.sum(npa != 0.)
    assert pytest.approx(a.item(), rel=tol) == 1
    assert a.is_consistent()

    # 1-dim tensor
    a1 = yastn.ones(config=config_U1, s=-1, t=0, D=5)
    a2 = yastn.ones(config=config_U1, legs=[yastn.Leg(config_U1, s=-1, t=[0], D=[5])])
    a3 = yastn.ones(config=config_U1, legs=a2.get_legs())

    assert yastn.norm(a1 - a2) < tol  # == 0.0
    assert yastn.norm(a1 - a3) < tol  # == 0.0

    npa = a1.to_numpy()
    assert np.isrealobj(npa) == (config_U1.default_dtype == 'float64')
    assert npa.shape == a1.get_shape() == (5,)
    assert a1.size == np.sum(npa != 0.)
    assert a1.is_consistent()

    # diagonal tensor
    a1 = yastn.ones(config=config_U1, isdiag=True, t=0, D=5)
    leg = yastn.Leg(config_U1, s=1, t=[0], D=[5])
    a2 = yastn.ones(config=config_U1, isdiag=True, legs=leg) # a2 and a3 are equivalent initializations
    a3 = yastn.ones(config=config_U1, isdiag=True, legs=[leg, leg.conj()])
    assert all(yastn.norm(a1 - x) < tol  for x in (a2, a3))  # == 0.0

    npa = a1.to_numpy()
    assert np.isrealobj(npa) == (config_U1.default_dtype == 'float64')
    assert npa.shape == a1.get_shape() == (5, 5)
    assert a1.size == np.sum(npa != 0.)
    assert np.linalg.norm(np.diag(np.diag(npa)) - npa) < tol  # == 0.0
    assert a1.is_consistent()

    # diagonal tensor
    a1 = yastn.rand(config=config_U1, isdiag=True, t=(-1, 0, 1), D=(2, 3, 4), dtype='complex128')
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(2, 3, 4))
    a2 = yastn.ones(config=config_U1, isdiag=True, legs=leg, dtype='complex128')
    assert a1.struct == a2.struct

    npa = a1.to_numpy()
    assert np.iscomplexobj(npa)
    assert npa.shape == a1.get_shape() == (9, 9)
    assert a1.size == np.sum(npa != 0.)
    assert np.linalg.norm(np.diag(np.diag(npa)) - npa) < tol  # == 0.0
    assert a1.is_consistent()

    # diagonal tensor
    a3 = yastn.eye(config=config_U1, t=(-1, 0, 1), D=(2, 3, 4))
    assert a1.struct == a3.struct

    npa = a3.to_numpy()
    assert np.allclose(npa, np.eye(9))

    assert np.isrealobj(npa) == (config_U1.default_dtype == 'float64')
    assert npa.shape == a3.get_shape() == (9, 9)
    assert a3.size == np.sum(npa != 0.)
    assert np.linalg.norm(np.diag(np.diag(npa)) - npa.conj()) < tol  # == 0.0
    assert a3.is_consistent()
    #
    # empty leg
    legs = [yastn.Leg(config_U1, s=-1, t=(-2, 0, 2), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(), D=())]
    a1 = yastn.ones(config=config_U1, legs=legs)
    assert a1.shape == (0, 0)


def test_rand_like(config_kwargs):
    """ rand_like copies structure of a tensor, with or without its missing blocks """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(2, 3, 4))
    #
    a = yastn.ones(config=config_U1, legs=[leg, leg, leg.conj(), leg.conj()], n=1)
    a[(1, 0, 0, 0)][:] = 0
    a[(1, 1, 0, 1)][:] = 0
    lazy = a.remove_zero_blocks()
    assert len(lazy.get_blocks_charge()) == len(a.get_blocks_charge()) - 2
    #
    tensors = [a, lazy,
               lazy.transpose(axes=(2, 0, 3, 1)),
               lazy.fuse_legs(axes=((0, 2), 1, 3), mode='hard'),
               lazy.fuse_legs(axes=(1, (3, 0), 2), mode='meta'),
               yastn.eye(config=config_U1, legs=leg),
               yastn.Tensor(config=config_U1, s=(1, -1, 1), n=1),  # no blocks
               yastn.ones(config=config_U1),  # scalar
               yastn.ones(config=config_dense, s=(1, -1, 1), D=(2, 3, 4)),
               yastn.Tensor(config=config_dense, s=(1, -1))]
    for x in tensors:
        b = yastn.rand_like(x)
        assert b.is_consistent()
        assert (b.struct, b.trans, b.mfs, b.hfs) == (x.struct, x.trans, x.mfs, x.hfs)
        #
        c = yastn.rand_like(x, keep_lazy=False)  # all blocks allowed by legs of x
        assert c.is_consistent()
        assert c.get_legs() == x.get_legs()
        assert c.size == yastn.ones(config=x.config, legs=x.get_legs(), n=x.n, isdiag=x.isdiag).size
        assert (c + x).struct == c.struct  # blocks of c include those of x
    #
    # dtype and device follow the tensor, unless specified
    for dtype in ['float64', 'float32', 'complex128', 'complex64', 'bool']:
        x = yastn.ones(config=config_U1, legs=[leg, leg.conj()], dtype=dtype)
        b = yastn.rand_like(x)
        assert b.yastn_dtype == dtype
        assert b.device == x.device
        assert yastn.rand_like(x, dtype='complex128', device=x.device).yastn_dtype == 'complex128'
    #
    # does not modify the original tensor
    b = yastn.rand_like(a, distribution=(5, 7))
    assert 5 <= b.to_numpy().max() <= 7
    assert a.norm(p='inf') == 1


def test_initialize_dtype(config_kwargs):
    """ Initialization with different dtypes """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=-1, t=(-2, 0, 2), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(-2, 0, 2), D=(3, 2, 1)),
            yastn.Leg(config_U1, s=1, t=(-2, 0, 2), D=(1, 2, 3))]

    for dtype in ['float64', 'float32', 'complex128', 'complex64', 'bool']:
        a = yastn.ones(config=config_U1, legs=legs, dtype=dtype)
        assert a.yastn_dtype == dtype
        b = yastn.zeros(config=config_U1, legs=legs, dtype=dtype)
        assert b.yastn_dtype == dtype
        c = yastn.rand(config=config_U1, legs=legs, dtype=dtype, distribution=(-2, 2))
        assert c.yastn_dtype == dtype
        d = yastn.rand(config=config_U1, legs=legs, dtype=dtype, distribution='normal')
        assert d.yastn_dtype == dtype


def test_rand_distribution(config_kwargs):
    """ rand, randR, and randC use distribution in the same way """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(20, 30))
    legs = [leg, leg.conj()]

    for f, dtype in [(yastn.rand, 'float64'), (yastn.rand, 'complex128'), (yastn.randR, 'float64'), (yastn.randC, 'complex128')]:
        def parts(**kwargs):
            """ real and imaginary part of all elements """
            a = f(config=config_U1, legs=legs, dtype=dtype, **kwargs)
            assert a.yastn_dtype == dtype
            x = config_U1.backend.to_numpy(a.data)
            return (x.real, x.imag) if 'complex' in dtype else (x,)

        for x in parts():  # the default is (-1, 1)
            assert -1 <= x.min() < -0.8 and 0.8 < x.max() <= 1
        for x in parts(distribution=(5, 7)):
            assert 5 <= x.min() < 5.2 and 6.8 < x.max() <= 7
        for x in parts(distribution='normal'):
            assert x.min() < -1 and x.max() > 1
            assert abs((x ** 2).mean() - (0.5 if 'complex' in dtype else 1)) < 0.3


def test_initialize_Z2xU1(config_kwargs):
    """ Initialization of tensor with more complicated symmetry indexed by 2 numbers"""
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    #
    # 3-dim tensor
    legs = [yastn.Leg(config_Z2xU1, s=-1, t=[(0, 1), (1, 0)], D=[1, 2]),
            yastn.Leg(config_Z2xU1, s=1, t=[(0, 0)], D=[3]),
            yastn.Leg(config_Z2xU1, s=1, t=[(0, 1), (1, 0)], D=[1, 2])]
    a1 =  yastn.ones(config=config_Z2xU1, legs=legs)
    a2 = yastn.ones(config=config_Z2xU1, s=(-1, 1, 1),
                   t=[[(0, 1), (1, 0)], [(0, 0)], [(0, 1), (1, 0)]],
                   D=[[1, 2], 3, [1, 2]])
    a3 = yastn.ones(config=config_Z2xU1, legs=a2.get_legs())

    assert yastn.norm(a1 - a2) < tol  # == 0.0
    assert yastn.norm(a1 - a3) < tol  # == 0.0

    npa = a1.to_numpy()
    assert np.isrealobj(npa) == (config_Z2xU1.default_dtype == 'float64')
    assert npa.shape == a1.get_shape() == (3, 3, 3)
    assert a1.is_consistent()

    # 1-dim tensor
    a1 = yastn.ones(config=config_Z2xU1, legs=[yastn.Leg(config_Z2xU1, s=1, t=[(0, 0)], D=[2])])
    a2 = yastn.ones(config=config_Z2xU1, s=1, t=[[(0, 0)]], D=[[2]])
    a3 = yastn.ones(config=config_Z2xU1, legs=a2.get_legs())

    assert yastn.norm(a1 - a2) < tol  # == 0.0
    assert yastn.norm(a1 - a3) < tol  # == 0.0

    npa = a1.to_numpy()
    assert np.isrealobj(npa) == (config_Z2xU1.default_dtype == 'float64')
    assert npa.shape == a1.get_shape() == (2,)
    assert a1.size == np.sum(npa != 0.)
    assert a1.is_consistent()

    # diagonal tensor
    leg = yastn.Leg(config_Z2xU1, s=1, t=[(0, 0), (1, 1), (0, 2)], D=[2, 2, 2])
    a1 = yastn.rand(config=config_Z2xU1, isdiag=True, legs=leg)
    a2 = yastn.rand(config=config_Z2xU1, isdiag=True,
                  t=[[(0, 0), (1, 1), (0, 2)]],
                  D=[[2, 2, 2]])
    assert a1.struct == a2.struct
    npa = a1.to_numpy()
    assert np.isrealobj(npa) == (config_Z2xU1.default_dtype == 'float64')
    assert npa.shape == a1.get_shape() == (6, 6)
    assert a1.size == np.sum(npa != 0.)
    assert np.linalg.norm(np.diag(np.diag(npa)) - npa) < tol  # == 0.0
    assert a1.is_consistent()

    # diagonal tensor
    a1 = yastn.eye(config=config_Z2xU1,
                  t=[[(0, 1), (1, 2)], [(0, 1), (1, 1)]],
                  D=[[2, 5], [2, 7]])
    legs = [yastn.Leg(config_Z2xU1, s=1, t=[(0, 1), (1, 2)], D=[2, 5]),
            yastn.Leg(config_Z2xU1, s=-1, t=[(0, 1), (1, 1)], D=[2, 7])]
    a2 = yastn.eye(config=config_Z2xU1, legs=legs)  ## only the matching parts are used
    leg = yastn.Leg(config_Z2xU1, s=1, t=[(0, 1)], D=[2])
    a3 = yastn.eye(config=config_Z2xU1, legs=leg) # same as legs=[leg, leg.conj()]

    assert yastn.norm(a1 - a2) < tol  # == 0.0
    assert yastn.norm(a1 - a3) < tol  # == 0.0

    npa = a1.to_numpy()
    assert np.isrealobj(npa) == (config_Z2xU1.default_dtype == 'float64')
    assert npa.shape == a1.get_shape() == (2, 2)
    assert a1.size == np.sum(npa != 0.)

    assert np.linalg.norm(np.diag(np.diag(npa)) - npa) < tol  # == 0.0
    assert a1.is_consistent()


def test_initialize_exceptions(config_kwargs):
    """ test raise YaseError by fill_tensor()"""
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    with pytest.raises(yastn.YastnError):
        yastn.ones(config=config_dense, s=(1, 1), D=[(1,), (1,), (1,)])
        # Number of elements in D does not match tensor rank.
    with pytest.raises(yastn.YastnError):
        yastn.ones(config=config_U1, s=(1, 1), t=[(0,), (0,)], D=[(1,), (1,), (1,)])
        # Number of elements in D does not match tensor rank
    with pytest.raises(yastn.YastnError):
        yastn.ones(config=config_U1, s=(1, 1), t=[(0,), (0,), (0,)], D=[(1,), (1,)])
        # Number of elements in t does not match tensor rank.
    with pytest.raises(yastn.YastnError):
        yastn.ones(config=config_U1, s=(1, 1), t=[(0,), (0,)], D=[(1, 2), (1,)])
        # Elements of t and D do not match
    with pytest.raises(yastn.YastnError):
        yastn.eye(config=config_U1, t=[(0,), (0,)], D=[(1,), (2,)])
        # Diagonal tensor requires the same bond dimensions on both legs.
    with pytest.raises(yastn.YastnError):
        _ = yastn.Tensor(config=config_U1, n=(0, 0))
        # n does not match the number of symmetry sectors
    with pytest.raises(yastn.YastnError):
        _ = yastn.Tensor(config=config_U1, isdiag=True, s=(1, 1))
        # Diagonal tensor should have s equal (1, -1) or (-1, 1)
    with pytest.raises(yastn.YastnError):
        _ = yastn.Tensor(config=config_U1, isdiag=True, n=1)
        # Tensor charge of a diagonal tensor should be 0
    for D in [((1, 2), (2,)), ((2, 2), (2,))]:
        with pytest.raises(yastn.YastnError, match="Repeated charge index."):
            yastn.ones(config=config_U1, s=(1, -1), t=((0, 0), (0,)), D=D)
    with pytest.raises(yastn.YastnError, match="Repeated charge index."):
        yastn.eye(config=config_U1, t=((0, 1, 0),), D=((1, 2, 3),))
    with pytest.raises(yastn.YastnError, match="Leg of a dense tensor should have a single dimension."):
        yastn.ones(config=config_dense, s=(1, -1), D=((1, 2), (3,)))


@pytest.mark.parametrize('sym, zero, good, bad', [('Z2', 0, 1, [2, -1]),
                                                  ('Z3', 0, 2, [3, -1]),
                                                  ('U1xU1xZ2', (0, 0, 0), (2, -3, 1), [(2, -3, 2), (0, 0, -1)])])
def test_charges_outside_natural_range(config_kwargs, sym, zero, good, bad):
    """ charges have to be in the natural range of the symmetry, e.g., 0 or 1 for Z2 """
    config = yastn.make_config(sym=sym, **config_kwargs)
    match = "charges are outside of the natural range for specified symmetry"
    #
    # charges in the natural range
    leg = yastn.Leg(config, s=1, t=(zero, good), D=(2, 3))
    a = yastn.rand(config=config, s=(1, -1), t=((zero, good), (zero, good)), D=((2, 3), (2, 3)))
    assert a.get_legs() == (leg, leg.conj())
    a = yastn.rand(config=config, legs=[leg, leg.conj()], n=good)
    assert a.n == (good if isinstance(good, tuple) else (good,))
    assert a.size > 0
    a = yastn.Tensor(config=config, s=(1, -1))
    a.set_block(ts=(good, good), Ds=(3, 3), val='ones')
    assert a.size == 9
    #
    for t in bad:
        with pytest.raises(yastn.YastnError, match=match):
            yastn.Leg(config, s=1, t=(t,), D=(2,))
        with pytest.raises(yastn.YastnError, match=match):
            yastn.rand(config=config, s=(1, -1), t=((zero, t), (zero,)), D=((2, 3), (2,)))
        with pytest.raises(yastn.YastnError, match=match):
            yastn.eye(config=config, t=((t,),), D=((2,),))
        with pytest.raises(yastn.YastnError, match=match):
            yastn.rand(config=config, legs=[leg, leg.conj()], n=t)
        with pytest.raises(yastn.YastnError, match=match):
            yastn.Tensor(config=config, s=(1, -1), n=t)
        with pytest.raises(yastn.YastnError, match=match):
            a.set_block(ts=(t, t), Ds=(3, 3), val='ones')
        with pytest.raises(yastn.YastnError, match=match):
            b = yastn.Tensor(config=config, isdiag=True)
            b.set_block(ts=t, Ds=3, val='ones')
    assert a.size == 9


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
