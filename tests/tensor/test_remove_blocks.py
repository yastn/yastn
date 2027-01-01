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
""" yastn.remove_random_blocks()  yastn.remove_zero_blocks() """
import numpy as np
import pytest
import yastn

tol = 1e-12  #pylint: disable=invalid-name


def test_remove_random_blocks(config_kwargs):
    """ testig remove_random_blocks """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    #
    legs = [yastn.Leg(config_U1, s=-1, t=(-2, 0, 2), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(-2, 0, 2), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(1, 2, 3))]
    a = yastn.rand(config=config_U1, legs=legs)
    assert a.nblocks == 13
    assert a.size == 220
    b = a.remove_random_blocks(number=5, keep_legs = True)
    assert b.nblocks < a.nblocks
    assert b.size < a.size
    assert a.get_legs() == b.get_legs()
    c = b.remove_random_blocks(number=5, keep_legs = True)
    assert c.nblocks <= b.nblocks
    assert c.size <= b.size
    assert a.get_legs() == c.get_legs()
    assert np.array_equal(b.struct.mask.array * c.struct.mask.array, c.struct.mask.array)


def test_remove_zero_blocks(config_kwargs):
    """ testig remove_zero_blocks """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    #
    legs = [yastn.Leg(config_U1, s=-1, t=(-2, 0, 2), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(-2, 0, 2), D=(1, 2, 3)),
            yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(1, 2, 3))]
    a = yastn.rand(config=config_U1, legs=legs)
    assert a.nblocks == 13
    assert a.size == 220

    target_blocks = [(2, 1, 0, 1),
                     (0, 0, 0, 0)]

    ts = target_blocks[0]
    a[ts] = a[ts] * 0
    b = a.remove_zero_blocks()
    assert b.nblocks == 12
    assert b.size == 220 - 54
    assert (b - a).norm() < tol

    ts = target_blocks[1]
    b[ts] = b[ts] * 0
    c = b.remove_zero_blocks()
    assert c.nblocks == 11
    assert c.size == 220 - 54 - 16
    assert (c - b).norm() < tol

    assert all(ts not in c for ts in target_blocks)

    assert a.struct.mask.array is None
    assert b.struct.mask.array is not None
    assert c.struct.mask.array is not None

    # cutoff is not defined with nan or inf; no blocks are removed, in particular those with nan or inf
    for value in (float('nan'), float('inf')):
        d = a.copy()
        d[(0, 0, 0, 0)][1, 1, 1, 1] = value
        assert not d.norm(p='inf') < float('inf')
        assert d.remove_zero_blocks().get_blocks_charge() == a.get_blocks_charge()


@pytest.mark.parametrize('keep_legs', [True, False])
def test_remove_random_blocks_no_blocks(config_kwargs, keep_legs):
    """ removing blocks from a tensor without blocks returns the same tensor """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    a = yastn.rand(config=config_U1, legs=[leg, leg.conj()])
    #
    for x in (yastn.Tensor(config=config_U1, s=(1, -1)),  # new tensor
              yastn.Tensor(config=config_U1, s=(1, -1), isdiag=True),
              yastn.Tensor(config=config_U1, s=(), n=1),  # scalar; charge does not allow for any block
              yastn.Tensor(config=config_U1, s=(1, -1)).trace(lazy_threshold=1),  # scalar without blocks
              a.remove_random_blocks(number=100, keep_legs=False),  # all blocks got removed
              (0 * a).remove_zero_blocks()):
        assert x.size == 0
        b = x.remove_random_blocks(number=2, keep_legs=keep_legs)
        assert b.is_consistent()
        assert b.struct == x.struct
        assert b.size == 0


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
