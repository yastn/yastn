# Copyright 2025 The YASTN Authors. All Rights Reserved.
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
""" Tensor.to_dict() Tensor.from_dict() """
import os
import pickle
import subprocess
import sys
import numpy as np
import pytest
import yastn
from yastn.tensor._auxiliary import HashedMask

tol = 1e-12


def are_identical_tensors(a, b):
    da, db = a.__dict__, b.__dict__
    assert da.keys() == db.keys()
    for k in da:
        if k != '_data':
            assert da[k] == db[k]
    assert type(a.data) is type(b.data)
    assert np.allclose(a.to_numpy(), b.to_numpy())


@pytest.mark.parametrize("resolve_ops", [True, False])
@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_to_from_dict(resolve_ops, config_kwargs, remove_blocks):
    config = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config, s=1, t=(0, 1, 2), D= (3, 5, 2)),
            yastn.Leg(config, s=-1, t=(0, 1, 3), D= (1, 2, 3)),
            yastn.Leg(config, s=1, t=(-1, 0, 1), D= (2, 3, 4)),
            yastn.Leg(config, s=1, t=(-1, 0, 1), D= (4, 3, 2))]

    a = yastn.rand(config, legs=legs)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    a = a.fuse_legs(axes=(0, (1, 2), 3), mode='hard')
    a = a.fuse_legs(axes=(0, (1, 2)), mode='meta')

    for level, ind in zip([0, 1, 2], [False, False, True]):
        d = a.to_dict(level=level,resolve_ops=resolve_ops)
        b = yastn.Tensor.from_dict(d)
        assert b.is_consistent()

        data, meta = yastn.split_data_and_meta(d)
        dd = yastn.combine_data_and_meta(data, meta)
        c = yastn.Tensor.from_dict(dd)
        d = yastn.from_dict(dd)
        assert d.is_consistent()
        #
        are_identical_tensors(a, b)
        are_identical_tensors(a, c)
        are_identical_tensors(a, d)
        assert yastn.are_independent(a, b) == ind
        #
        # the result below depends on the backend: TODO
        # assert yastn.are_independent(b, c) == ind  # for numpy
        # # assert yastn.are_independent(b, c) == False  # for torch
        # torch.as_tensor and numpy.array have different behavior in creating a copy


def test_to_dict_embed(config_kwargs):
    """ test embedding zeros to match another tensor """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.Tensor(config=config_U1, s=(-1, 1, 1, 1))
    a.set_block(ts=(2, 0, 1, 1), Ds=(1, 2, 3, 4))
    a.set_block(ts=(0, 1, 0, -1), Ds=(5, 6, 7, 8))
    a.set_block(ts=(1, -1, 2, 0), Ds=(2, 1, 2, 1))
    af = a.fuse_legs(axes=((0, 1), (2, 3)), mode='hard')
    aff = af.fuse_legs(axes=[(0, 1)], mode='meta')
    #
    # creates tensor matching a filling in all possible matching blocks with zeros.
    a_ref = yastn.zeros(config=a.config, legs=a.get_legs())
    af_ref = a_ref.fuse_legs(axes=((0, 1), (2, 3)), mode='hard')
    aff_ref = af_ref.fuse_legs(axes=[(0, 1)], mode='meta')
    #
    # here have to add zero blocks
    check_dict_with_meta(a, a_ref)
    check_dict_with_meta(af, af_ref)
    check_dict_with_meta(aff, aff_ref)


def check_dict_with_meta(a, a_reference) :
    _, meta = yastn.split_data_and_meta(a_reference.to_dict(level=0))
    r1d, _ = yastn.split_data_and_meta(a.to_dict(level=0, meta=meta))
    c = yastn.Tensor.from_dict(yastn.combine_data_and_meta(r1d, meta))
    assert yastn.norm(a - c) < 1e-12


def check_vector_with_meta(a, a_reference, level):
    """ vector generated using meta of a_reference gives back tensor a, with the structure of a_reference. """
    _, meta = yastn.split_data_and_meta(a_reference.to_dict(level=level))
    for resolve_ops in (False, True):
        r1d, new_meta = yastn.split_data_and_meta(a.to_dict(level=level, meta=meta, resolve_ops=resolve_ops))
        assert len(r1d[0]) == a_reference.size == new_meta['size']
        assert all(new_meta[k] == meta[k] for k in ('level', 'config', 'trans', 'hfs', 'mfs'))
        c = yastn.Tensor.from_dict(yastn.combine_data_and_meta(r1d, meta))
        assert c.is_consistent()
        assert c.struct == a_reference.struct
        assert c.trans == a_reference.trans
        assert yastn.norm(a - c) < tol


@pytest.mark.parametrize("level", [0, 1, 2])
def test_to_dict_meta_transpose(config_kwargs, level):
    """ order of data follows meta, also when pending transpositions of the tensor and in meta are different """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3)),
            yastn.Leg(config_U1, s=1, t=(0, 1, 2), D=(4, 5, 1)),
            yastn.Leg(config_U1, s=-1, t=(0, 1), D=(3, 2)),
            yastn.Leg(config_U1, s=-1, t=(0, 1, 2), D=(1, 2, 3))]
    a = yastn.rand(config_U1, legs=legs)
    #
    b = a.transpose(axes=(1, 2, 3, 0))  # pending transposition
    c = b.consume_transpose()  # the same tensor, no pending transposition
    d = a.transpose(axes=(3, 1, 0, 2)).consume_transpose().transpose(axes=(1, 3, 0, 2))  # another pending transposition
    assert len({x.trans for x in (b, c, d)}) == 3
    assert (b - c).norm() < tol and (b - d).norm() < tol
    #
    b0 = b.copy()
    b0[(0, 0, 0, 0)] = b0[(0, 0, 0, 0)] * 0
    b0 = b0.remove_zero_blocks()  # some blocks are missing
    assert b0.trans == b.trans and b0.size < b.size
    #
    for ref in (b, c, d):
        for x in (b, c, d, b0, b0.consume_transpose()):
            check_vector_with_meta(x, ref, level)
            check_vector_with_meta(x.fuse_legs(axes=((0, 1), 2, 3), mode='meta'),
                                   ref.fuse_legs(axes=((0, 1), 2, 3), mode='meta'), level)
    #
    # hard-fused legs, with different fusion history in the tensor and in meta
    e = yastn.rand(config_U1, legs=[legs[0], yastn.Leg(config_U1, s=1, t=(0,), D=(4,)), *legs[2:]])
    ef = e.fuse_legs(axes=((0, 1), 2, 3), mode='hard')
    af = a.fuse_legs(axes=((0, 1), 2, 3), mode='hard')
    for axes in [(0, 1, 2), (2, 0, 1), (2, 1, 0)]:
        eft, aft = ef.transpose(axes=axes), af.transpose(axes=axes)
        for ref in (aft, aft.consume_transpose()):
            for x in (aft, eft, eft.consume_transpose()):
                check_vector_with_meta(x, ref, level)
    #
    # diagonal tensor
    g = yastn.rand(config_U1, legs=legs[0], isdiag=True)
    gt = g.transpose(axes=(1, 0))
    for ref in (gt, gt.consume_transpose()):
        for x in (gt, gt.consume_transpose()):
            check_vector_with_meta(x, ref, level)


@pytest.mark.parametrize("level", [0, 1, 2])
def test_to_dict_meta_mask(config_kwargs, level):
    """ meta of a tensor which does not have all blocks allowed by its legs """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(1, 2))
    a = yastn.rand(config_U1, legs=[leg, leg, leg.conj(), leg.conj()])

    def remove_blocks(x, *ts):
        x = x.copy()
        for t in ts:
            x[t] = x[t] * 0
        return x.remove_zero_blocks()

    b = remove_blocks(a, (0, 1, 0, 1))
    c = remove_blocks(a, (0, 1, 0, 1), (1, 0, 0, 1))  # subset of blocks of b
    d = remove_blocks(a, (0, 1, 0, 1), (1, 1, 1, 1))  # subset of blocks of b
    e = remove_blocks(a, (1, 0, 0, 1))  # has a block that is missing in b
    assert all(x.struct.mask.array is not None for x in (b, c, d, e))
    #
    for ref in (b, b.transpose(axes=(2, 0, 1, 3)).consume_transpose().transpose(axes=(1, 2, 0, 3))):
        assert (ref - b).norm() < tol
        for x in (b, c, d, c.transpose(axes=(1, 0, 3, 2)).consume_transpose().transpose(axes=(1, 0, 3, 2))):
            check_vector_with_meta(x, ref, level)
            check_vector_with_meta(x.fuse_legs(axes=(0, (1, 2), 3), mode='hard'),
                                   ref.fuse_legs(axes=(0, (1, 2), 3), mode='hard'), level)
        #
        _, meta = yastn.split_data_and_meta(ref.to_dict(level=level))
        for x in (a, e):
            with pytest.raises(yastn.YastnError, match="Tensor is inconsistent with meta."):
                x.to_dict(level=level, meta=meta)


@pytest.mark.skipif("'torch' not in config.getoption('--backend')", reason="Uses torch.autograd.gradcheck().")
def test_to_dict_backward(config_kwargs):
    import torch

    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    config_U1.backend.random_seed(seed=0)

    a = yastn.Tensor(config=config_U1, s=(-1, 1, 1, 1))
    a.set_block(ts=(2, 0, 1, 1), Ds=(1, 2, 3, 4))
    a.set_block(ts=(0, 1, 0, -1), Ds=(5, 6, 7, 8))
    a.set_block(ts=(1, -1, 2, 0), Ds=(2, 1, 2, 1))
    #
    # creates tensor with all posible blocks consistent with the legs of a.
    a_ref = yastn.zeros(config=a.config, legs=a.get_legs())
    af_ref = a_ref.fuse_legs(axes=((0, 1), (2, 3)), mode='hard')
    _, meta = yastn.split_data_and_meta(a_ref.to_dict(level=0))
    _, metaf = yastn.split_data_and_meta(af_ref.to_dict(level=0))

    target_block = (2, 0, 1, 1)
    target_block_size = a[target_block].size()

    def test_f(block):
        # a[target_block] = block  # TODO
        a.set_block(ts=target_block, val=block)
        r1d, _ = yastn.split_data_and_meta(a.to_dict(level=0, meta=meta))
        c = yastn.Tensor.from_dict(yastn.combine_data_and_meta(r1d, meta))

        res = c.norm()
        return res

    def test_ff(block):
        a[target_block] = block
        af = a.fuse_legs(axes=((0, 1), (2, 3)), mode='hard')
        r1d, _ = yastn.split_data_and_meta(af.to_dict(level=0, meta=metaf))
        c = yastn.Tensor.from_dict(yastn.combine_data_and_meta(r1d, metaf))
        res = c.norm()
        return res

    torch.autograd.set_detect_anomaly(True)

    op_args = (torch.randn(target_block_size, dtype=a.get_dtype(), requires_grad=True),)
    assert torch.autograd.gradcheck(test_f, op_args, eps=1e-6, atol=1e-4, check_undefined_grad=False)


    op_args = (torch.randn(target_block_size, dtype=a.get_dtype(), requires_grad=True),)
    assert torch.autograd.gradcheck(test_ff, op_args, eps=1e-6, atol=1e-4, check_undefined_grad=False)


def check_to_numpy(a1, config):
    """ save/load to numpy and tests consistency."""
    d1 = a1.to_dict()
    a2 = 2 * a1  # second tensor to be saved
    d2 = a2.to_dict()
    data = {'tensor1': d1, 'tensor2': d2}  # two tensors to be saved
    np.save('tmp.npy', data)
    ldata = np.load('tmp.npy', allow_pickle=True).item()
    os.remove('tmp.npy')

    b1 = yastn.from_dict(ldata['tensor1'], config=config)
    b2 = yastn.from_dict(ldata['tensor2'], config=config)

    assert all(yastn.norm(a - b) < 1e-12 for a, b in [(a1, b1), (a2, b2)])
    assert all(b.is_consistent() for b in (b1, b2))
    assert all(yastn.are_independent(a, b) for a, b in [(a1, b1), (a2, b2)])
    are_identical_tensors(a1, b1)
    are_identical_tensors(a2, b2)


# def check_to_hdf5(a, *args):
#     """ Test if two Tensor-s have the same values. """
#     h5py = pytest.importorskip("h5py")
#     try:
#         os.remove("tmp.h5")
#     except OSError:
#         pass
#     with h5py.File('tmp.h5', 'w') as f:
#         a.save_to_hdf5(f, './')
#     with h5py.File('tmp.h5', 'r') as f:
#         b = yastn.load_from_hdf5(a.config, f, './')
#     os.remove("tmp.h5")
#     b.is_consistent()
#     assert yastn.are_independent(a, b)
#     are_identical_tensors(a.consume_transpose(), b)


@pytest.mark.parametrize("test_f", [check_to_numpy])  # ,check_to_hdf5
def test_save_load(config_kwargs, test_f):
    """ test exporting tensor to native python data-structure,
        that allows robust saving/loading with np.save/load."""
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    a = yastn.rand(config=config_dense)  # s=() i.e. a scalar
    assert a.size == 1
    test_f(a, config_dense)

    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=1, t=(0, 1, 2), D= (3, 5, 2)),
            yastn.Leg(config_U1, s=-1, t=(0, 1, 3), D= (1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D= (2, 3, 4))]

    a = yastn.rand(config=config_U1, legs=legs)
    test_f(a, config_U1)

    a = yastn.randC(config=config_U1, legs=legs, n=1)
    test_f(a, config_U1) # here a is complex

    a = yastn.rand(config=config_U1, isdiag=True, legs=legs[0])
    test_f(a, config_U1)

    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    legs = [yastn.Leg(config_Z2xU1, s=-1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(1, 2, 3, 4)),
            yastn.Leg(config_Z2xU1, s=1, t=((0, -2), (0, 2)), D=(2, 1)),
            yastn.Leg(config_Z2xU1, s=1, t=((0, -2), (0, 0), (0, 2), (1, -2), (1, 0), (1, 2)), D=(2, 3, 5, 4, 1, 6))]
    a = yastn.ones(config=config_Z2xU1, legs=legs, n=(0, -2))
    test_f(a, config_Z2xU1)

    a = yastn.ones(config=config_U1, s=(-1, -1, -1, 1, 1, 1),
                  t=[(0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)],
                  D=[(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)])
    a = a.fuse_legs(axes=((0, 2), 1, (4, 3), 5), mode='hard')
    a = a.fuse_legs(axes=((0, 2), 1, 3), mode='hard')
    a = a.fuse_legs(axes=((0, 2), 1), mode='meta')
    test_f(a, config_U1)


def test_old_to_dict(config_kwargs):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    for fn in ['inputs/tensor_to_dict_v0.npy',
               'inputs/tensor_to_dict_v2.npy']:
        fname = os.path.join(os.path.dirname(__file__), fn)
        d = np.load(fname, allow_pickle=True).item()
        a = yastn.from_dict(d['a'], config_U1)
        U = yastn.from_dict(d['U'], config_U1)
        S = yastn.from_dict(d['S'], config_U1)
        V = yastn.from_dict(d['V'], config_U1)
        assert all(x.is_consistent() for x in [a, U, S, V])
        assert (U @ S @ V - a).norm() < 1e-12
        SS = a.svd(axes=((0, 1), 2), compute_uv=False)
        assert (SS - S).norm() < 1e-12


@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
@pytest.mark.parametrize('isdiag', [False, True])
def test_old_to_dict_empty(config_kwargs, isdiag, dtype):
    """ tensors without blocks stored in older formats """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    hfs = [{'tree': (1,), 'op': 'o', 's': (s,), 't': (), 'D': ()} for s in (1, -1)]
    data = np.zeros(0, dtype=dtype)
    v0 = {'type': 'Tensor', '_d': data, 's': (1, -1), 'n': (0,), 't': (), 'D': (), 'isdiag': isdiag,
          'mfs': ((1,), (1,)), 'hfs': hfs, 'SYM_ID': 'U1', 'fermionic': False}
    v1 = {'type': 'Tensor', 'dict_ver': 1, 'level': 2, 'config': {'sym': 'U1', 'fermionic': False}, 'data': data,
          'struct': {'s': (1, -1), 'n': (0,), 'diag': isdiag, 't': (), 'D': (), 'size': 0},
          'slices': [], 'isdiag': isdiag, 'hfs': tuple(hfs), 'mfs': ((1,), (1,))}
    v2 = {**v1, 'dict_ver': 2, 'trans': (0, 1)}
    ref = yastn.Tensor(config=config_U1, s=(1, -1), isdiag=isdiag, dtype=dtype)
    for d in (v0, v1, v2):
        a = yastn.from_dict(d, config_U1)
        assert a.is_consistent()
        assert a.size == 0
        are_identical_tensors(a, ref)


@pytest.mark.parametrize('dtype', ['float32', 'float64', 'complex64', 'complex128', 'int32', 'int64', 'bool'])
def test_from_dict_dtype(config_kwargs, dtype):
    """ from_dict preserves dtype of the data, irrespective of default_dtype in config. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    rand = yastn.randC if 'complex' in dtype else yastn.rand
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    a = 10 * rand(config=config_U1, legs=[leg, leg.conj()])
    a = a.to(dtype=dtype)
    assert a.yastn_dtype == dtype
    for level in (0, 1, 2):
        for config in (None, config_U1):
            b = yastn.from_dict(a.to_dict(level=level), config=config)
            assert b.yastn_dtype == dtype
            are_identical_tensors(a, b)

    # older formats
    for fn, key in [('inputs/tensor_to_dict_v0.npy', '_d'), ('inputs/tensor_to_dict_v2.npy', 'data')]:
        fname = os.path.join(os.path.dirname(__file__), fn)
        d = np.load(fname, allow_pickle=True).item()['a']
        ref = yastn.from_dict(d, config_U1)
        d[key] = (d[key] * (10 + 10j) if 'complex' in dtype else d[key] * 10).astype(dtype)
        b = yastn.from_dict(d, config_U1)
        assert b.yastn_dtype == dtype
        ref = ref * (10 + 10j) if 'complex' in dtype else ref * 10
        assert np.allclose(b.to_numpy(), ref.to_numpy().astype(dtype))


def test_from_dict_independent_data(config_kwargs):
    """ With the default level=2, tensor does not share memory with the dictionary it was created from. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    a = yastn.rand(config=config_U1, legs=[leg, leg.conj()])
    d = a.to_dict()
    data = d['data'].copy()
    for config in (None, config_U1):
        b = yastn.from_dict(d, config=config)
        b._data[:] = 0  # modify tensor in place
        assert (d['data'] == data).all()
        #
        b = yastn.from_dict(d, config=config)
        d['data'][:] = 0  # modify dictionary in place
        assert yastn.norm(a.to(device='cpu') - b.to(device='cpu')) < tol
        d['data'][:] = data


def test_to_dict_exceptions(config_kwargs):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    a = yastn.Tensor(config=config_U1, s=(-1, 1, 1, 1))
    a.set_block(ts=(2, 0, 1, 1), Ds=(1, 2, 3, 4))
    _, a_meta = yastn.split_data_and_meta(a.to_dict(level=0))

    ad = yastn.eye(config=config_U1, legs=yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3)))
    _, ad_meta = yastn.split_data_and_meta(ad.to_dict(level=0))

    with pytest.raises(yastn.YastnError,
                       match="Symmetry rule in config does not match the one in stored in d."):
        config_Z2 = yastn.make_config(sym='Z2', **config_kwargs)
        d = a.to_dict()
        yastn.from_dict(d, config=config_Z2)
    with pytest.raises(yastn.YastnError,
                       match="Fermionic statistics in config does not match the one in stored in d."):
        config_U1_fermionic = yastn.make_config(sym='U1', fermionic=True, **config_kwargs)
        d = a.to_dict()
        yastn.from_dict(d, config=config_U1_fermionic)
    #
    # dictionaries in the older format are checked as well
    fname = os.path.join(os.path.dirname(__file__), 'inputs/tensor_to_dict_v2.npy')
    d_old = np.load(fname, allow_pickle=True).item()['a']
    assert d_old['dict_ver'] == 2
    with pytest.raises(yastn.YastnError, match="Symmetry rule in config does not match"):
        yastn.from_dict(d_old, config=config_Z2)
    with pytest.raises(yastn.YastnError, match="Fermionic statistics in config does not match"):
        yastn.from_dict(d_old, config=config_U1_fermionic)
    with pytest.raises(yastn.YastnError, match="Tensor does not match d\\['type'\\] == wrong"):
        yastn.Tensor.from_dict({**d_old, 'type': 'wrong'})
    #
    # tensor and its elements
    leg = a.struct.legs[0]
    for x, name in ((a, 'Tensor'), (a.struct, '_struct'), (leg, 'LegBasic'), (a.hfs[0], '_Fusion')):
        with pytest.raises(yastn.YastnError, match=f"{name} does not match d\\['type'\\] == wrong"):
            type(x).from_dict({**x.to_dict(), 'type': 'wrong'})
        with pytest.raises(yastn.YastnError, match=f"{name}.to_dict with dict_ver = 99 not supported"):
            type(x).from_dict({**x.to_dict(), 'dict_ver': 99})
    #
    with pytest.raises(yastn.YastnError,
                      match="Tensor is inconsistent with meta: Signatures do not match."):
        b = yastn.Tensor(config=config_U1, s=(1, 1, 1, 1))
        _ = b.to_dict(meta=a_meta)
    with pytest.raises(yastn.YastnError,
                       match="Tensor is inconsistent with meta: Tensor charges do not match."):
        b = yastn.Tensor(config=config_U1, s=(-1, 1, 1, 1), n=1)
        _ = b.to_dict(meta=a_meta)
    with pytest.raises(yastn.YastnError,
                       match="Tensor is inconsistent with meta: Cannot add diagonal tensor to non-diagonal tensor."):
        b = yastn.Tensor(config=config_U1, s=(1, -1))
        _ = b.to_dict(meta=ad_meta)
    with pytest.raises(yastn.YastnError,
                       match="Tensor is inconsistent with meta: Tensors have different number of legs."):
        b = yastn.Tensor(config=config_U1, s=(-1, 1, 1, 1))
        b = b.fuse_legs(axes=((0, 1), (2, 3)), mode='meta')
        _ = b.to_dict(meta=a_meta)
    with pytest.raises(yastn.YastnError,
                       match="Tensor is inconsistent with meta."):
        b = yastn.Tensor(config=config_U1, s=(-1, 1, 1, 1))
        b.set_block(ts=(1, -1, 2, 0), Ds=(2, 3, 3, 4))
        _ = b.to_dict(meta=a_meta)
    with pytest.raises(yastn.YastnError,
                       match="Tensor is inconsistent with meta."):
        af = a.fuse_legs(axes=((0, 1), (2, 3)), mode='hard')
        _, af_meta = yastn.split_data_and_meta(af.to_dict())
        b = yastn.Tensor(config=config_U1, s=(-1, 1, 1, 1))
        b.set_block(ts=(1, -1, 2, 0), Ds=(2, 3, 3, 4))
        bf = b.fuse_legs(axes=((0, 1), (2, 3)), mode='hard')
        _ = bf.to_dict(meta=af_meta)
    with pytest.raises(yastn.YastnError,
                       match="Tensor is inconsistent with meta: Bond dimensions of some charges do not match."):
        b = yastn.Tensor(config=config_U1, s=(-1, 1, 1, 1))
        b.set_block(ts=(2, 0, 1, 1), Ds=(2, 3, 3, 4))
        _ = b.to_dict(meta=a_meta)


def test_pickle_mask_between_processes():
    """ hash of bytes differs between processes; a mask from another process has to equal the same mask made here """
    masks = [HashedMask([True, False, True]), HashedMask(None)]
    code = ("import pickle, sys; from yastn.tensor._auxiliary import HashedMask; "
            "sys.stdout.buffer.write(pickle.dumps([HashedMask([True, False, True]), HashedMask(None)]))")
    root = os.path.dirname(os.path.dirname(os.path.abspath(yastn.__file__)))
    env = {**os.environ, 'PYTHONHASHSEED': '1', 'PYTHONPATH': root + os.pathsep + os.environ.get('PYTHONPATH', '')}
    out = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, check=True).stdout
    for received, mask in zip(pickle.loads(out), masks):
        assert received == mask
        assert hash(received) == hash(mask)
    assert not pickle.loads(out)[0].array.flags.writeable


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0", "--backend", "torch"])
