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
"""Tests for yastn.vdot() and yastn.moveaxis()."""
import numpy as np
import pytest
import yastn

tol = 1e-12  #pylint: disable=invalid-name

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
    assert a.transpose().get_shape() == (3, 7, 11, 13, 9, 5)
    assert a.T.get_shape() == (3, 7, 11, 13, 9, 5)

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
    with pytest.raises(yastn.YastnError, match="Provided axes do not match tensor ndim"):
        _ = a.transpose(axes=(0, 1, 3, 5))
    with pytest.raises(yastn.YastnError, match="Provided axes do not match tensor ndim"):
        _ = a.transpose(axes=(0, 1, 1, 2, 2, 3))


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
