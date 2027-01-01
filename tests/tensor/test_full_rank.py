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
""" Test yastn.is_full_rank() """
import numpy as np
import pytest
import yastn


def test_full_rank_dense(config_kwargs):
    """ Dense matrices: rectangular and rank-deficient, versus the rank from numpy. """
    config = yastn.make_config(sym='none', **config_kwargs)
    config.backend.random_seed(seed=0)
    leg5, leg3 = yastn.Leg(config, s=1, D=[5]), yastn.Leg(config, s=-1, D=[3])
    a = yastn.rand(config, legs=[leg5, leg3])
    for tol in (None, 1e-12):
        assert not a.is_full_rank(tol=tol)  # side='left' is the default; rank 3 < 5
        assert a.is_full_rank(side='right', tol=tol)
        assert a.is_full_rank(side='min', tol=tol)
        assert yastn.is_full_rank(a.transpose(axes=(1, 0)), tol=tol)  # 3 x 5
    #
    # rank 2 matrix of size 4 x 4
    b = yastn.rand(config, legs=[yastn.Leg(config, s=1, D=[4]), yastn.Leg(config, s=-1, D=[2])])
    c = yastn.rand(config, legs=[yastn.Leg(config, s=1, D=[2]), yastn.Leg(config, s=-1, D=[4])])
    bc = b @ c
    assert np.linalg.matrix_rank(bc.to_numpy()) == 2
    assert bc.is_full_rank()  # structural rank assumes generic blocks
    assert not bc.is_full_rank(tol=1e-12)
    assert not bc.is_full_rank(side='min', tol=1e-12)


def test_full_rank_missing_sector(config_kwargs):
    """
    U1 tensor (left virtual, physical, right virtual), where the charges (1, 1) of the left legs have no partner on the right leg.
    The shapes of the fused tensor are square, but the space of the left legs is not spanned.
    """
    config = yastn.make_config(sym='U1', **config_kwargs)
    config.backend.random_seed(seed=0)
    l = yastn.Leg(config, s=1, t=(0, 1), D=(1, 1))
    s = yastn.Leg(config, s=1, t=(0, 1), D=(1, 1))
    r = yastn.Leg(config, s=-1, t=(0, 1), D=(1, 2))
    a = yastn.rand(config, legs=[l, s, r])
    assert a.fuse_legs(axes=((0, 1), 2)).get_shape() == (3, 3)
    for tol in (None, 1e-12):
        assert not a.is_full_rank(axes=((0, 1), 2), tol=tol)
        assert a.is_full_rank(axes=((0, 1), 2), side='right', tol=tol)
        assert a.is_full_rank(axes=((0, 1), 2), side='min', tol=tol)
        # lazy transpose, and fused legs give the same answer
        assert not a.transpose(axes=(2, 1, 0)).is_full_rank(axes=((2, 1), 0), tol=tol)
        for mode in ('hard', 'meta'):
            af = a.fuse_legs(axes=((0, 1), 2), mode=mode)
            assert not af.is_full_rank(tol=tol)
            assert af.is_full_rank(side='right', tol=tol)
    #
    # with the charge 2 on the right leg, the left space is spanned
    r2 = yastn.Leg(config, s=-1, t=(0, 1, 2), D=(1, 2, 1))
    a2 = yastn.rand(config, legs=[l, s, r2])
    Q, _ = yastn.qr(a2, axes=((0, 1), 2), sQ=-1)
    for tol in (None, 1e-12):
        assert a2.is_full_rank(axes=((0, 1), 2), tol=tol)
        assert Q.is_full_rank(axes=((0, 1), 2), tol=tol)  # isometry onto the whole left space


def test_full_rank_sides(config_kwargs):
    """ Sector (0, 0) has a block 2 x 3, and sector (1, 1) a block 3 x 2. """
    config = yastn.make_config(sym='U1', **config_kwargs)
    config.backend.random_seed(seed=0)
    a = yastn.Tensor(config=config, s=(1, -1))
    a.set_block(ts=(0, 0), Ds=(2, 3), val='rand')
    a.set_block(ts=(1, 1), Ds=(3, 2), val='rand')
    for tol in (None, 1e-12):
        assert not a.is_full_rank(side='left', tol=tol)
        assert not a.is_full_rank(side='right', tol=tol)
        assert a.is_full_rank(side='min', tol=tol)
    #
    # a block of zeros: full rank structurally, rank zero numerically
    b = yastn.Tensor(config=config, s=(1, -1))
    b.set_block(ts=(0, 0), Ds=(2, 2), val='rand')
    b.set_block(ts=(1, 1), Ds=(1, 1), val='zeros')
    assert b.is_full_rank(side='min')
    assert not b.is_full_rank(side='min', tol=1e-12)


def test_full_rank_tol_and_diag(config_kwargs):
    """ The numerical rank uses tol relative to the largest singular value of the whole tensor; diagonal tensors. """
    config = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.Tensor(config=config, s=(1, -1))
    a.set_block(ts=(0, 0), Ds=(1, 1), val=[[1.]])
    a.set_block(ts=(1, 1), Ds=(1, 1), val=[[1e-13]])
    assert a.is_full_rank()
    assert a.is_full_rank(tol=1e-14)
    assert not a.is_full_rank(tol=1e-12)  # 1e-13 is small relative to the largest singular value, though not in its block
    #
    leg = yastn.Leg(config, s=1, t=(0, 1), D=(2, 3))
    d = yastn.ones(config, legs=[leg, leg.conj()], isdiag=True)
    assert d.is_full_rank() and d.is_full_rank(tol=1e-12)
    d.set_block(ts=(1, 1), Ds=3, val=[1., 0., 1.])
    assert d.is_full_rank()  # structural rank ignores the zero
    assert not d.is_full_rank(tol=1e-12)


def test_full_rank_raise(config_kwargs):
    config = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.rand(config, legs=[yastn.Leg(config, s=1, t=(0,), D=(2,)), yastn.Leg(config, s=-1, t=(0,), D=(2,))])
    with pytest.raises(yastn.YastnError, match="side should be"):
        a.is_full_rank(side='up')
    with pytest.raises(yastn.YastnError, match="tol should be"):
        a.is_full_rank(tol=-1.)


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
