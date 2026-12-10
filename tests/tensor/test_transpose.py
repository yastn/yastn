# Copyright 2024 The YASTN Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for yastn.vdot() and yastn.moveaxis()."""
from unittest.mock import patch

import numpy as np
import pytest
import yastn
from yastn.tensor._auxiliary import get_blocks
from ._nonabelian_utils import four_leg_tensor

tol = 1e-12  #pylint: disable=invalid-name


def _run_transpose_first_three(config_kwargs, sym):
    config = yastn.make_config(sym=sym, **config_kwargs)
    a = four_leg_tensor(config, D=1)
    for order in ((1, 0, 2, 3), (1, 2, 0, 3), (2, 0, 1, 3),
                  (0, 2, 1, 3), (2, 1, 0, 3)):
        inverse = tuple(np.argsort(order))
        moved = a.transpose(order).consume_transpose()
        restored = moved.transpose(inverse).consume_transpose()
        assert np.isclose(moved.norm().item(), a.norm().item(), atol=1e-13)
        assert (restored - a).norm() < tol


def test_transpose_SU2(config_kwargs):
    _run_transpose_first_three(config_kwargs, 'SU2')


def test_transpose_SU2xU1(config_kwargs):
    _run_transpose_first_three(config_kwargs, 'SU2xU1')


@pytest.mark.parametrize('sym', ['SU2', 'SU2xU1'])
@pytest.mark.parametrize('r_first', [True, False])
@pytest.mark.parametrize('masked', [True, False])
def test_s3_rf_consumed_in_one_recoupling(config_kwargs, sym, r_first, masked):
    config = yastn.make_config(sym=sym, **config_kwargs)
    charges = ((0,), (1,)) if sym == 'SU2' else ((0, 0), (1, 2))
    legs = [yastn.Leg(config, s=s, t=charges, D=dims)
            for s, dims in zip((1, 1, -1, -1), ((1, 2), (2, 1), (2, 3), (3, 1)))]
    a = yastn.rand(config, legs=legs, dtype='complex128')
    if masked:
        a = a.remove_random_blocks(number=1, keep_legs=True)
    torch_backend = config.backend.BACKEND_ID in ('torch', 'torch_cutensor')
    if torch_backend:
        a.requires_grad_()

    r, f = (1, 0, 2, 3), (1, 2, 0, 3)
    first, second = (r, f) if r_first else (f, r)
    expected = a.transpose(first).consume_transpose().transpose(second).consume_transpose()
    with patch.object(config.backend, 'recouple', wraps=config.backend.recouple) as recouple:
        pending = a.transpose(first).transpose(second)
        assert pending.data is a.data
        recouple.assert_not_called()
        found = pending.consume_transpose()
        recouple.assert_called_once()

    assert found.struct == expected.struct and found.hfs == expected.hfs
    assert found.trans == expected.trans == (0, 1, 2, 3)
    assert found.size > 0 and expected.norm().item() > 0
    np.testing.assert_allclose(config.backend.to_numpy(found.data), config.backend.to_numpy(expected.data),
                               atol=1e-12, rtol=1e-12)
    if torch_backend:
        import torch
        gradient = torch.randn_like(found.data)
        actual_grad, = torch.autograd.grad(found.data, a.data, gradient)
        expected_grad, = torch.autograd.grad(expected.data, a.data, gradient)
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)


def test_transpose_SU2_rank_two_cg_exchange_phase(config_kwargs):
    config = yastn.make_config(sym='SU2', **config_kwargs)
    half = yastn.Leg(config, s=1, t=(1,), D=(2,))
    a = yastn.rand(config, legs=(half, half))
    moved = a.transpose((1, 0)).consume_transpose()
    expected = -config.backend.to_numpy(a.data).reshape(2, 2).T.reshape(-1)
    assert np.allclose(config.backend.to_numpy(moved.data), expected)


def test_transpose_SU2_rank_three_f_move(config_kwargs):
    config = yastn.make_config(sym='SU2', **config_kwargs)
    half = yastn.Leg(config, s=1, t=(1,), D=(2,))
    one = yastn.Leg(config, s=1, t=(2,), D=(1,))
    a = yastn.rand(config, legs=(half, half, one))
    moved = a.transpose((1, 2, 0)).consume_transpose()
    assert get_blocks(config.sym, a.struct).channels == ((2,),)
    assert get_blocks(config.sym, moved.struct).channels == ((1,),)
    restored = moved.transpose((2, 0, 1)).consume_transpose()
    assert (restored - a).norm() < tol


def test_transpose_SU2xU1_higher_rank_preserves_channel_suffix(config_kwargs):
    config = yastn.make_config(sym='SU2xU1', **config_kwargs)
    plus = yastn.Leg(config, s=1, t=((1, 2),), D=(1,))
    scalar = yastn.Leg(config, s=1, t=((0, 0),), D=(2,))
    a = yastn.rand(config, legs=(plus, plus, plus.conj(), plus.conj(), scalar))
    old = get_blocks(config.sym, a.struct).channels
    moved = a.transpose((1, 2, 0, 3, 4)).consume_transpose()
    new = get_blocks(config.sym, moved.struct).channels
    assert {path[4:] for path in old} == {path[4:] for path in new}
    restored = moved.transpose((2, 0, 1, 3, 4)).consume_transpose()
    assert (restored - a).norm() < tol

def run_moveaxis(a, ad, source, destination, result_D, result_s):
    newa = a.moveaxis(source=source, destination=destination)
    assert newa.to_numpy().shape == result_D
    assert newa.get_shape() == result_D
    assert newa.s == result_s
    assert np.moveaxis(ad, source=source, destination=destination).shape == result_D
    assert newa.is_consistent()
    assert not a.are_independent(newa)


def run_transpose(a, ad, axes, result_D, result_s):
    newa = a.transpose(axes=axes)
    assert newa.to_numpy().shape == result_D
    assert newa.get_shape() == result_D
    assert newa.s == result_s
    assert np.transpose(ad, axes=axes).shape == result_D
    assert newa.is_consistent()
    assert not a.are_independent(newa)


def test_transpose_syntax(config_kwargs):
    #
    # Define a rank-6 U1-symmetric tensor.
    #
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.ones(config=config_U1, s=(-1, -1, -1, 1, 1, 1),
                t=[(0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)],
                D=[(2, 3), (4, 5), (6, 7), (6, 5), (4, 3), (2, 1)])

    #
    # For each leg its dense dimension is given by the sum of dimensions
    # of individual sectors. Hence, the (dense) shape of this tensor
    # is (2+3, 4+5, 6+7, 6+5, 4+3, 2+1).
    assert a.get_shape() == (5, 9, 13, 11, 7, 3)

    #
    # Permute the legs of the tensor and check the shape
    # is changed accordingly.
    b = a.transpose(axes=(0, 2, 4, 1, 3, 5))
    assert b.get_shape() == (5, 13, 7, 9, 11, 3)

    #
    # If axes is not provided, reverse the order.
    # This can also be done with the shorthand self.T.
    a.transpose().get_shape() == (3, 7, 11, 13, 9, 5)
    a.T.get_shape() == (3, 7, 11, 13, 9, 5)

    #
    # Sometimes it is more convenient to specify only the pairs of legs to swap
    # rather than an explicit permutation of all legs. In this example, we
    # reverse the permutation from the previous step, yielding a tensor
    # numerically identical to a.
    #
    c = b.moveaxis(source=(1, 2), destination=(2, 4))
    assert c.get_shape() == a.get_shape()
    assert yastn.norm(a - c) < 1e-12


def test_transpose_basic(config_kwargs):
    """Test transpose for different symmetries."""
    # dense
    config_dense = yastn.make_config(sym='dense', **config_kwargs)
    a = yastn.ones(config=config_dense, s=(-1, 1, 1, -1), D=(2, 3, 4, 5))
    assert a.get_shape() == (2, 3, 4, 5)
    ad = a.to_numpy()
    run_transpose(a, ad, axes=(1, 3, 2, 0), result_D=(3, 5, 4, 2), result_s=(1, -1, 1, -1))
    run_moveaxis(a, ad, source=1, destination=-1, result_D=(2, 4, 5, 3), result_s=(-1, 1, -1, 1))
    run_moveaxis(a, ad, source=(1, 3), destination=(1, 0), result_D=(5, 3, 2, 4), result_s=(-1, 1, -1, 1))
    run_moveaxis(a, ad, source=(3, 1), destination=(0, 1), result_D=(5, 3, 2, 4), result_s=(-1, 1, -1, 1))
    run_moveaxis(a, ad, source=(3, 1), destination=(1, 0), result_D=(3, 5, 2, 4), result_s=(1, -1, -1, 1))
    run_moveaxis(a, ad, source=(1, 3), destination=(0, 1), result_D=(3, 5, 2, 4), result_s=(1, -1, -1, 1))

    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.ones(config=config_U1, s=(-1, -1, -1, 1, 1, 1),
                  t=[(0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)],
                  D=[(2, 3), (4, 5), (6, 7), (6, 5), (4, 3), (2, 1)])
    ad = a.to_numpy()
    assert a.get_shape() == (5, 9, 13, 11, 7, 3)
    run_transpose(a, ad, axes=(1, 2, 3, 0, 5, 4), result_D=(9, 13, 11, 5, 3, 7), result_s=(-1, -1, 1, -1, 1, 1))
    run_moveaxis(a, ad, source=1, destination=4, result_D=(5, 13, 11, 7, 9, 3), result_s=(-1, -1, 1, 1, -1, 1))
    run_moveaxis(a, ad, source=(2, 0), destination=(0, 2), result_D=(13, 9, 5, 11, 7, 3), result_s=(-1, -1, -1, 1, 1, 1))
    run_moveaxis(a, ad, source=(2, -1, 0), destination=(-1, 2, -2), result_D=(9, 11, 3, 7, 5, 13), result_s=(-1, 1, 1, 1, -1, -1))

    # Z2xU1
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    legs = [yastn.Leg(config_Z2xU1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(7, 3, 4, 5), s=-1),
            yastn.Leg(config_Z2xU1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(5, 4, 3, 2), s=-1),
            yastn.Leg(config_Z2xU1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(3, 4, 5, 6), s=1),
            yastn.Leg(config_Z2xU1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(1, 2, 3, 4), s=1)]
    a = yastn.ones(config=config_Z2xU1, legs=legs)
    assert a.get_shape() == (19, 14, 18, 10)
    ad = a.to_numpy()
    run_transpose(a, ad, axes=(1, 2, 3, 0), result_D=(14, 18, 10, 19), result_s=(-1, 1, 1, -1))
    run_moveaxis(a, ad, source=-1, destination=-3, result_D=(19, 10, 14, 18), result_s=(-1, 1, -1, 1))


def test_transpose_output(config_kwargs):
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    legs = [yastn.Leg(config_Z2xU1, t=((0, 1),), D=(2,), s=1),
            yastn.Leg(config_Z2xU1, t=((1, 0),), D=(3,), s=1),
            yastn.Leg(config_Z2xU1, t=((1, 1),), D=(4,), s=-1)]
    #
    b = yastn.rand(config=config_Z2xU1, legs=legs)
    assert b.get_shape() == (2, 3, 4)
    assert b.size == 24
    assert b.get_blocks_charge() == ((0, 1, 1, 0, 1, 1),)
    assert b.get_blocks_shape() == ((2, 3, 4),)
    assert b.get_legs() == tuple(legs)
    assert b.s == (1, 1, -1)
    #
    b = b.transpose(axes=(1, 2, 0))
    #
    assert b.get_shape() == (3, 4, 2)
    assert b.get_blocks_charge() == ((1, 0, 1, 1, 0, 1),)
    assert b.get_blocks_shape() == ((3, 4, 2),)
    assert b.get_legs() == tuple(legs[i] for i in [1, 2, 0])
    assert b.s == (1, -1, 1)


def test_transpose_diag(config_kwargs):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.eye(config=config_U1, t=(-1, 0, 2), D=(2, 2 ,4))
    at = a.transpose(axes=(1, 0))
    assert yastn.tensordot(a, at, axes=((0, 1), (0, 1))).item() == 8.
    assert yastn.vdot(a, at, conj=(0, 0)).item() == 8.
    a = a.transpose(axes=(1, 0))
    assert yastn.vdot(a, at).item() == 8.


def test_transpose_exceptions(config_kwargs):
    """Test handling of exceptions."""
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.ones(config=config_U1, s=(-1, -1, -1, 1, 1, 1),
                  t=[(0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)],
                  D=[(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)])
    with pytest.raises(yastn.YastnError):
        _ = a.transpose(axes=(0, 1, 3, 5))  # Provided axes do not match tensor ndim.
    with pytest.raises(yastn.YastnError):
        _ = a.transpose(axes=(0, 1, 1, 2, 2, 3))  # Provided axes do not match tensor ndim.


@pytest.mark.skipif("'torch' not in config.getoption('--backend')",
                    reason="Uses torch.autograd.gradcheck().")
@pytest.mark.parametrize('consume', [True, False])
def test_transpose_backward(config_kwargs, consume):
    import torch

    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.rand(config=config_U1, s=(-1, -1, -1, 1, 1, 1),
                  t=[(0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)],
                  D=[(1, 2), (2, 1), (2, 3), (3, 2), (1, 3), (3, 1)])
    b = a.transpose(axes=(1, 2, 3, 0, 5, 4))
    if consume:
        b = b.consume_transpose()
    target_block = (0, 1, 0, 0, 1, 0)
    target_block_size = a[target_block].size()

    def test_f(block):
        a.set_block(ts=target_block, val=block)
        tmp_a = a.transpose(axes=(1, 2, 3, 0, 5, 4))
        if consume:
            tmp_a = tmp_a.consume_transpose()
        ab = b.vdot(tmp_a)
        return ab

    op_args = (torch.randn(target_block_size, dtype=a.get_dtype(), requires_grad=True),)
    test = torch.autograd.gradcheck(test_f, op_args, eps=1e-6, atol=1e-4, check_undefined_grad=False)  # TODO check_undefined_grad=True
    assert test


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
    pytest.main([__file__, "-vs", "--durations=0", "--backend", "torch"])
