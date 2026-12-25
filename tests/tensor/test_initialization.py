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

    a4 = yastn.rand_like(a3)
    assert a4.struct == a3.struct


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


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
