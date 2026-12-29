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
""" MPS is not a vector for Krylov methods from yastn.krylov. """
import pytest
import yastn
import yastn.tn.mps as mps


def test_mps_is_not_krylov_vector(config_kwargs):
    """
    Krylov methods assume exact linear combinations of vectors, and MPS have to be truncated.
    Time evolution in a Krylov space of MPS is done by mps.tdvp_(..., method='krylov').
    """
    ops = yastn.operators.Spin12(sym='dense', **config_kwargs)
    I = mps.product_mpo(ops.I(), N=4)
    psi = mps.random_mps(I, D_total=4)
    assert not isinstance(psi, yastn.KrylovVector)
    with pytest.raises(yastn.YastnError, match="expmv: .*yastn.KrylovVector"):
        yastn.expmv(lambda x: I @ x, psi, 0.1)


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
