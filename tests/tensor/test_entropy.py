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
""" yastn.linalg.entropy() """
import numpy as np
import pytest
import yastn

tol = 1e-12  #pylint: disable=invalid-name


def test_entropy(config_kwargs):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    P = yastn.eye(config=config_U1, legs=yastn.Leg(config_U1, s=1, t=(-2, -1, 0), D=(4, 12, 25)))

    # here P does not sum to 1.
    # This gets normalized during calculation of entropy
    entropy = yastn.entropy(P)
    assert pytest.approx(entropy.item(), rel=tol) == np.log2(41)

    entropy = yastn.entropy(P, alpha=2)
    assert pytest.approx(entropy.item(), rel=tol) == np.log2(41)

    # zero tensor
    assert yastn.entropy(P * 0) == 0

    #  empty tensor
    b = yastn.Tensor(config=config_U1, s=(1, -1), isdiag=True)
    assert yastn.entropy(b) == 0

    # negative values, e.g., from finite precision of eigh, are discarded
    a = yastn.Tensor(config=config_U1, s=(1, -1), isdiag=True)
    a.set_block(ts=0, Ds=3, val=[0.5, 0.5, -1e-8])
    for alpha in (1, 2):
        assert abs(yastn.entropy(a, alpha=alpha).item() - 1) < 1e-7

    with pytest.raises(yastn.YastnError, match="yastn.linalg.entropy requires diagonal tensor"):
        Pnondiag = P.diag()
        entropy = yastn.entropy(Pnondiag)

    with pytest.raises(yastn.YastnError, match="yastn.linalg.entropy requires positive order alpha"):
        entropy = yastn.entropy(P, alpha=-2)


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("alpha", [1, 2, 0.5])
def test_entropy_negative_elements(config_kwargs, alpha, dtype):
    """ Negative elements, e.g., rounding errors in the spectrum of a density matrix, are discarded; result is real. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    P = yastn.Tensor(config=config_U1, s=(1, -1), isdiag=True, dtype=dtype)
    P.set_block(ts=0, Ds=3, val=[0.5, 0.25, -1e-8])
    P.set_block(ts=1, Ds=2, val=[0.25, -1e-8])
    ref = 1.5 if alpha == 1 else np.log2(2 * 0.25 ** alpha + 0.5 ** alpha) / (1 - alpha)
    entropy = yastn.entropy(P, alpha=alpha).item()
    assert isinstance(entropy, float)  # real also for complex dtype
    assert abs(entropy - ref) < 1e-6

    # no positive probabilities
    assert yastn.entropy(-1 * P, alpha=alpha) == 0


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
