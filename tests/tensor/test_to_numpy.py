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
""" yastn.to_nonsymmetric() yastn.to_dense() yastn.to_numpy() """
import itertools
import numpy as np
import pytest
import yastn

tol = 1e-12  #pylint: disable=invalid-name


def test_to_numpy_basic(config_kwargs):
    """ a.to_numpy() is equivalent to np.array(a.to_dense())"""
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    norms = []
    tens = [yastn.rand(config=config_U1, s=(-1, -1, 1),
                      t=((-1, 1, 2), (-1, 1, 2), (1, 2)),
                      D=((1, 3, 4), (4, 5, 6), (3, 4))),
            yastn.rand(config=config_U1, s=(-1, -1, 1),
                      t=((-1, 0), (1, 2), (0, 1)),
                      D=((1, 2), (5, 6), (2, 3))),
            yastn.rand(config=config_U1, s=(-1, -1, 1),
                      t=((0, 1), (0, 1), (1, 2)),
                      D=((2, 3), (5, 5), (3, 4)))]
    shapes = [(8, 15, 7), (3, 11, 5), (5, 10, 7)]
    common_shape = (10, 20, 9)
    norms.append(_test_to_numpy_v1(tens, shapes, common_shape))

    # with meta-fusion
    mtens = [a.fuse_legs(axes=((0, 1), 2), mode='meta') for a in tens]
    mtens = [ma.fuse_legs(axes=[(0, 1)], mode='meta') for ma in mtens]
    mshapes = [(840,), (165,), (350,)]
    mcommon_shape = (1800,)
    norms.append(_test_to_numpy_v1(mtens, mshapes, mcommon_shape))

    htens = [a.fuse_legs(axes=((0, 1), 2), mode='hard') for a in tens]
    htens = [ha.fuse_legs(axes=[(0, 1)], mode='hard') for ha in htens]
    hshapes = [(126,), (58,), (135,)]
    hcommon_shape = (383,)
    norms.append(_test_to_numpy_v1(htens, hshapes, hcommon_shape))

    assert all(pytest.approx(n, rel=tol) == norms[0] for n in norms)

    # provided individual legs
    d = yastn.rand(config=config_U1, s=(-1, 1, 1),
                  t=((-1, 0), (-2, -1), (0, 1, 2)),
                  D=((1, 2), (3, 4), (2, 3, 4)))
    a = tens[0]
    lsa = {1: d.get_legs(1).conj(), 0: d.get_legs(2).conj()}
    lsd = {1: a.get_legs(1).conj(), 2: a.get_legs(0).conj()}
    na = a.to_numpy(legs=lsa)
    nd = d.to_numpy(legs=lsd)
    nad = np.tensordot(na, nd, axes=((1, 0), (1, 2)))

    ad = yastn.tensordot(a, d, axes=((1, 0), (1, 2)))
    lsad = {0: a.get_legs(2), 1: d.get_legs(0)}
    assert np.allclose(ad.to_numpy(legs=lsad), nad)

    # the same with leg fusion
    for mode in ('hard', 'meta'):
        fa = a.fuse_legs(axes=(2, (1, 0)), mode=mode)
        fd = d.fuse_legs(axes=((1, 2), 0), mode=mode)
        fad = fa @ fd
        na = fa.to_numpy(legs={1: fd.get_legs(0).conj()})
        nd = fd.to_numpy(legs={0: fa.get_legs(1).conj()})
        assert np.allclose(na @ nd, nad)
        assert np.allclose(ad.to_numpy(legs=lsad), nad)
        assert np.allclose(fad.to_numpy(legs=lsad), nad)


def test_to_raw_tensor(config_kwargs):
    """ test to_raw_tensor and getting single block """
    # leg with a single charge sector
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    leg = yastn.Leg(config_Z2xU1, s=1, t=[(0, 0)], D=[2])
    a = yastn.ones(config=config_Z2xU1, legs=[leg, leg, leg])
    assert pytest.approx(a.norm().item() ** 2) == 8.

    raw = a.to_raw_tensor()  # if there is only one single block in tensor
    assert raw.shape == (2, 2, 2)

    raw = a[((0, 0), (0, 0), (0, 0))]  # accesing specific block
    assert raw.shape == (2, 2, 2)

    # add 1 to all elements of the block
    a[((0, 0), (0, 0), (0, 0))] += 1  # (broadcasted by underlaying backend tensors)
    assert pytest.approx(a.norm().item() ** 2) == 32.

    # add 2nd block to the tensor
    a.set_block(ts=((1, 0), (1, 0), (0, 0)), Ds=(2, 2, 2), val='ones')
    with pytest.raises(yastn.YastnError, match="Only tensor with a single block can be converted to raw tensor"):
        _ = a.to_raw_tensor()

    # tensor with a pending transpose
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    for Ds in ((2, 3, 4), (3, 3, 3)):
        a = yastn.Tensor(config=config_U1, s=(1, 1, -1))
        a.set_block(ts=(0, 1, 1), Ds=Ds, val='rand')
        b = a.transpose(axes=(2, 0, 1))
        raw = b.to_raw_tensor()
        assert raw.shape == (Ds[2], Ds[0], Ds[1])
        assert np.allclose(config_U1.backend.to_numpy(raw), b.to_numpy())
        assert np.allclose(config_U1.backend.to_numpy(raw), config_U1.backend.to_numpy(b[(1, 0, 1)]))
        raw[0, 0, 0] = 7.  # raw tensor shares memory with a
        assert a.to_numpy()[0, 0, 0] == 7.

    # diagonal tensor gives 1D array
    a = yastn.rand(config=config_U1, isdiag=True, legs=yastn.Leg(config_U1, s=1, t=(1,), D=(3,)))
    raw = a.to_raw_tensor()
    assert raw.shape == (3,)
    assert np.allclose(np.diag(config_U1.backend.to_numpy(raw)), a.to_numpy())


@pytest.mark.parametrize("dtype", ['float64', 'complex128', 'float32', 'complex64'])
def test_from_raw_tensor(config_kwargs, dtype):
    """ from_raw_tensor and to_raw_tensor are inverse, and share memory also for permuted axes """
    config_U1 = yastn.make_config(sym='U1', fermionic=True, **config_kwargs)
    backend = config_U1.backend
    legs = [yastn.Leg(config_U1, s=1, t=(0,), D=(D,)) for D in (2, 3, 4)]
    for Ds in ((), (5,), (2, 3), (3, 3), (4, 1), (2, 3, 4), (3, 1, 2), (1, 1, 3), (2, 2, 2)):
        x = backend.rand((int(np.prod(Ds)),), dtype=dtype, device=config_U1.default_device).reshape(Ds)
        signature = (1, -1, 1)[:len(Ds)]
        for axes in itertools.permutations(range(len(Ds))):
            raw = backend.permute_dims(x, Ds, axes)
            nraw = backend.to_numpy(raw)
            a = yastn.Tensor.from_raw_tensor(raw, config_U1, s=signature)
            assert a.is_consistent()
            assert a.config.sym.SYM_ID == 'dense' and a.config.fermionic
            assert a.get_shape() == tuple(raw.shape) and a.get_signature() == signature
            assert a.yastn_dtype == dtype and a.device == backend.get_device(raw)
            assert backend.is_contiguous(a.data)
            assert (a.to_numpy() == nraw).all()
            assert (a.consume_transpose().to_numpy() == nraw).all()
            assert (backend.to_numpy(a.to_raw_tensor()) == nraw).all()
            #
            # transpose of the result
            b = a.transpose(axes)
            assert (b.to_numpy() == nraw.transpose(axes)).all()
            assert (backend.to_numpy(b.to_raw_tensor()) == nraw.transpose(axes)).all()
            #
            # data is not copied in either direction
            a.data[0] = 7
            assert raw[(0,) * len(Ds)] == 7 and b.to_raw_tensor()[(0,) * len(Ds)] == 7
    #
    # contraction with the result of to_nonsymmetric
    c = yastn.rand(config=config_U1, legs=[legs[0], legs[1].conj()], dtype=dtype)
    v = yastn.Tensor.from_raw_tensor(backend.rand((3,), dtype=dtype, device=config_U1.default_device), config_U1, s=1)
    cv = c.to_nonsymmetric() @ v
    assert np.allclose(cv.to_numpy(), c.to_numpy() @ v.to_numpy(), rtol=1e-5, atol=1e-5)


def test_from_raw_tensor_layouts(config_kwargs):
    """ data which is not contiguous is copied; axes of dimension 1 do not give a lazy transpose. """
    config = yastn.make_config(sym='none', **config_kwargs)
    x = config.backend.rand((24,), dtype='float64', device=config.default_device).reshape(4, 6)
    row = x[:1, :3]
    broadcasted = np.broadcast_to(row, (4, 3)) if isinstance(x, np.ndarray) else row.expand(4, 3)
    for raw, copied in [(x[:, ::2], True), (x[::2], True), (x[:, 1:3], True), (x[:, 0], True), (broadcasted, True),
                        (x[1:3], False), (x[2], False), (x[:, None], False), (x[None], False), (x[:, :, None], False)]:
        a = yastn.Tensor.from_raw_tensor(raw, config)
        ref = config.backend.to_numpy(raw).copy()
        assert a.is_consistent()
        assert a.get_signature() == (1,) * len(ref.shape)
        assert a.trans == tuple(range(len(ref.shape)))
        assert config.backend.is_contiguous(a.data)
        assert (a.to_numpy() == ref).all()
        a.data[0] = 7.
        assert (config.backend.to_numpy(raw).ravel()[0] == 7.) == (not copied)


@pytest.mark.skipif("'torch' not in config.getoption('--backend')")
def test_from_raw_tensor_autograd(config_kwargs):
    """ gradient with respect to the raw tensor """
    config = yastn.make_config(sym='none', **config_kwargs)
    x, w = config.backend.rand((24,), dtype='float64', device=config.default_device).reshape(2, 3, 4).unbind(0)
    x = x.clone().requires_grad_(True)
    a = yastn.Tensor.from_raw_tensor(x.T, config, s=(1, -1))
    (a.transpose((1, 0)).to_raw_tensor() * w).sum().backward()
    assert (x.grad - w).norm() < tol


def test_from_raw_tensor_exceptions(config_kwargs):
    """ exceptions raised by from_raw_tensor """
    config = yastn.make_config(sym='none', **config_kwargs)
    x = config.backend.zeros((2, 3), device=config.default_device)
    is_numpy = isinstance(x, np.ndarray)
    for data in ([1., 2.], 1.) if is_numpy else ([1., 2.], 1., np.ones(3)):
        with pytest.raises(yastn.YastnError, match="from_raw_tensor: data should be an array of the backend"):
            yastn.Tensor.from_raw_tensor(data, config)
    with pytest.raises(yastn.YastnError, match="from_raw_tensor: all dimensions of data should be positive"):
        yastn.Tensor.from_raw_tensor(x[:0], config)
    for s in (1, (1,), (1, 1, 1), (1, 0)):
        with pytest.raises(yastn.YastnError, match="from_raw_tensor: s should have 1 or -1 for each axis"):
            yastn.Tensor.from_raw_tensor(x, config, s=s)
    int8 = x.astype(np.int8) if is_numpy else x.char()
    with pytest.raises(yastn.YastnError, match="from_raw_tensor: dtype .*int8 is not supported"):
        yastn.Tensor.from_raw_tensor(int8, config)


def test_to_nonsymmetric_diag(config_kwargs):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.rand(config=config_U1, t=(-1, 0, 1), D=(2, 3, 4), isdiag=True)
    an = a.to_nonsymmetric()
    assert an.isdiag == True

    na = a.to_numpy()
    da = np.diag(np.diag(na))
    assert np.allclose(na, da)
    assert pytest.approx(a.trace().item(), rel=tol) == np.trace(da)
    assert pytest.approx(an.trace().item(), rel=tol) == np.trace(da)


def test_to_nonsymmetric_diag_legs(config_kwargs):
    """ extra charges on one or both legs of a diagonal tensor """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.rand(config=config_U1, isdiag=True, legs=yastn.Leg(config_U1, s=1, t=(0, 1), D=(1, 2)))
    l0 = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(3, 1, 2))
    l1 = yastn.Leg(config_U1, s=-1, t=(0, 1, 2), D=(1, 2, 4))
    na = a.to_numpy()

    for legs, shape, slcs in [({0: l0}, (6, 3), (slice(3, 6), slice(0, 3))),
                              ({1: l1}, (3, 7), (slice(0, 3), slice(0, 3))),
                              ({0: l0, 1: l1}, (6, 7), (slice(3, 6), slice(0, 3))),
                              ({0: l0, 1: l0.conj()}, (6, 6), (slice(3, 6), slice(3, 6)))]:
        ref = np.zeros(shape)
        ref[slcs] = na
        assert np.array_equal(a.to_numpy(legs=legs), ref)
        for key in (None, "reverse"):
            assert np.array_equal(a.to_numpy(legs=legs, key=key), a.diag().to_numpy(legs=legs, key=key))
        # swapping legs of a diagonal tensor
        legsT = {1 - n: leg for n, leg in legs.items()}
        assert np.array_equal(a.transpose(axes=(1, 0)).to_numpy(legs=legsT), ref.T)
        #
        an = a.to_nonsymmetric(legs=legs)
        assert an.is_consistent()
        assert an.get_shape() == shape
        assert an.isdiag == (shape[0] == shape[1])  # it is not diagonal, if legs do not match


def test_to_nonsymmetric_basic(config_kwargs):
    """ test to_nonsymmetric() """
    # dense to dense (trivial)
    config_dense = yastn.make_config(sym='dense', **config_kwargs)
    a = yastn.rand(config=config_dense, s=(-1, 1, 1, -1), D=(2, 3, 4, 5))
    an = a.to_nonsymmetric()
    # for dense, to_nonsymetric() should result in the same config
    assert yastn.norm(a - an) < tol  # == 0.0
    assert an.are_independent(a)
    assert an.is_consistent()

    # U1 to dense
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=-1, t=(-1, 1, 0), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(4, 5, 6)),
            yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(7, 8, 9)),
            yastn.Leg(config_U1, s=-1, t=(-1, 1, 2), D=(10, 11, 12))]
    a = yastn.rand(config=config_U1, legs=legs)

    legs[0] = yastn.Leg(config_U1, s=-1, t=(-2, 1, 2), D=(1, 2, 3))
    legs[2] = yastn.Leg(config_U1, s=1, t=(1, 2, 3), D=(8, 9, 10))
    b = yastn.rand(config=config_U1, legs=legs)

    an = a.to_nonsymmetric(legs=dict(enumerate(b.get_legs())))
    bn = b.to_nonsymmetric(legs=dict(enumerate(a.get_legs())))
    assert pytest.approx(yastn.vdot(an, bn).item(), rel=tol) == yastn.vdot(a, b).item()
    with pytest.raises(yastn.YastnError, match="Two tensors have different symmetry rules"):
        a.vdot(bn)
    assert an.are_independent(a)
    assert bn.are_independent(b)
    assert an.is_consistent()
    assert bn.is_consistent()

    with pytest.raises(yastn.YastnError, match="Specified leg out of ndim"):
        _ = a.to_nonsymmetric(legs={5: legs[0]})


def test_to_nonsymmetric_reverse(config_kwargs):
    """ test to_nonsymmetric(key="reverse"), blocks ordered by decreasing charges """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.Tensor(config=config_U1, s=(1, -1))
    a.set_block(ts=(0, 0), Ds=(1, 1), val=[[1]])
    a.set_block(ts=(1, 1), Ds=(2, 2), val=[[2, 0], [0, 3]])
    # default: charge 0 block, then charge 1 block
    assert np.allclose(a.to_nonsymmetric().to_numpy(), np.diag([1, 2, 3]))
    # "reverse": charge 1 block, then charge 0 block; order inside blocks is kept
    assert np.allclose(a.to_nonsymmetric(key="reverse").to_numpy(), np.diag([2, 3, 1]))


def test_to_nonsymmetric_scalar_no_blocks(config_kwargs):
    """ scalar without blocks, e.g., from a full contraction of tensors with no matching blocks, is zero """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    for dtype in ('float64', 'complex128'):
        a = yastn.Tensor(config=config_U1, s=(-1, 1), dtype=dtype)
        b = yastn.Tensor(config=config_U1, s=(1, -1), dtype=dtype)
        a.set_block(ts=(0, 0), Ds=(2, 3), val='ones')
        b.set_block(ts=(1, 1), Ds=(4, 5), val='ones')
        scalars = [yastn.tensordot(a, b, axes=((0, 1), (0, 1))),
                   yastn.einsum('ij,ij->', a, b),
                   yastn.Tensor(config=config_U1, s=(-1, 1), dtype=dtype).trace(),
                   yastn.Tensor(config=config_U1, dtype=dtype),
                   yastn.Tensor(config=config_U1, n=1, dtype=dtype)]  # charge does not allow for any block
        for x in scalars:
            assert x.is_consistent()
            for native in (False, True):
                r = x.to_nonsymmetric(native=native)
                assert r.is_consistent()
                assert r.size == 1
                assert r.yastn_dtype == dtype
                assert r.item() == 0
            assert x.to_numpy().shape == ()
            assert x.to_numpy() == 0
            assert x.to_dense().shape == ()

        # scalar with a block
        c = yastn.tensordot(a, a.conj(), axes=((0, 1), (0, 1)))
        assert c.to_numpy().shape == ()
        assert abs(c.to_numpy() - 6) < tol


def _test_to_numpy_v1(tens, shapes, common_shape):
    assert all(a.to_numpy().shape == sh for a, sh in zip(tens, shapes))

    legs = [a.get_legs() for a in tens]
    ndim = tens[0].ndim

    # all dense tensors will have matching shapes
    lss = {ii: yastn.legs_union(*(a_legs[ii] for a_legs in legs)) for ii in range(ndim)}
    ntens = [a.to_numpy(legs=lss) for a in tens]
    assert all(na.shape == common_shape for na in ntens)
    sum_tens = tens[0]
    sum_ntens = ntens[0]
    for n in range(1, len(tens)):
        sum_tens = sum_tens + tens[n]
        sum_ntens = sum_ntens + ntens[n]
    assert np.allclose(sum_tens.to_numpy(), sum_ntens)
    return np.linalg.norm(sum_ntens)


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
