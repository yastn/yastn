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
""" Test tensor operations on an empty tensor. """
import pytest
import yastn

tol = 1e-12  #pylint: disable=invalid-name


def test_empty_tensor(config_kwargs):
    """ Test some tensor operations on an empty tensor. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.Tensor(config=config_U1, s=(1, 1, -1, -1))

    assert a.norm() < tol

    b = a.fuse_legs(axes=((0, 1), (2, 3)), mode='hard')
    c = b.unfuse_legs(axes=(0, 1))
    assert (a - c).norm() < tol

    d = yastn.tensordot(a, a, axes=((2, 3), (0, 1)))
    assert (a - d).norm() < tol

    assert a.item() == 0.


def test_empty_new_tensor(config_kwargs):
    """ new tensor has no data, unless it has no legs """
    for sym in ('dense', 'U1', 'U1xU1xZ2'):
        config = yastn.make_config(sym=sym, **config_kwargs)
        for dtype in ('float64', 'complex128'):
            for kwargs in ({'s': 1}, {'s': (1, -1)}, {'s': (1, 1, -1)}, {'isdiag': True}):
                a = yastn.Tensor(config=config, dtype=dtype, **kwargs)
                assert a.size == a.nblocks == 0
                for x in (a, a.copy(), a.conj(), a.T, 2 * a, a + a):
                    assert x.is_consistent()
                    assert x.size == 0
                    assert x.yastn_dtype == dtype
                    assert x.norm() == 0

            # adding a block
            a = yastn.Tensor(config=config, s=(1, -1), dtype=dtype)
            zero = config.sym.zero()
            a.set_block(ts=zero + zero, Ds=(2, 3), val='ones')
            assert a.is_consistent()
            assert a.size == 6
            assert a.yastn_dtype == dtype
            assert abs(a.norm() ** 2 - 6) < tol

            # there is a single block in a tensor without legs
            a = yastn.Tensor(config=config, dtype=dtype)
            assert a.is_consistent()
            assert a.size == a.nblocks == 1
            assert a.item() == 0


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
