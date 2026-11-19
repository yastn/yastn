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
""" yastn.tn.mps.projection_error() """
import pytest
import yastn
import yastn.tn.mps as mps
try:
    from ._evolution_utils import (heisenberg_nn, heisenberg_long_range, fermions_long_range_hopping,
                                   dense_projection_errors)
except ImportError:  # running the file directly
    from _evolution_utils import (heisenberg_nn, heisenberg_long_range, fermions_long_range_hopping,
                                  dense_projection_errors)

tol = 1e-8  # pylint: disable=invalid-name


def _model(case, config_kwargs, N):
    """ Long-range model without nearest-neighbour terms, and the charge of a random state. """
    if case == 'fermions_U1':
        ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
        return ops, fermions_long_range_hopping(ops, N, alpha=1.0), N // 2
    sym = 'dense' if case == 'spins_dense' else 'U1'
    ops = yastn.operators.Spin12(sym=sym, **config_kwargs)
    return ops, heisenberg_long_range(ops, N, alpha=1.0), (() if sym == 'dense' else 0)


@pytest.mark.parametrize("case", ['spins_dense', 'spins_U1', 'fermions_U1'])
def test_projection_error_dense_reference(config_kwargs, case):
    """ eps, eps_2s, eps_rest agree with dense 1-site and 2-site tangent-space projectors. """
    ops, (I, _, H), n = _model(case, config_kwargs, N=6)
    ops.random_seed(seed=0)
    psi = mps.random_mps(I, n=n, D_total=3)
    psi0 = psi.copy()

    out = mps.projection_error(psi, H)
    eps2, eps2_2s, eps2_rest, variance = dense_projection_errors(psi, H)
    assert abs(out.variance - variance) < tol * variance
    assert abs(out.eps2 - eps2) < tol * variance
    assert abs(out.eps2_2s - eps2_2s) < tol * variance
    assert abs(out.eps2_rest - eps2_rest) < tol * variance
    assert eps2_rest > 1e-3 and eps2_2s > 1e-3  # both parts are non-trivial in this test
    assert abs(sum(out.eps2_bonds) - out.eps2_2s) < 1e-14 and len(out.eps2_bonds) == psi.N - 1
    assert abs(out.eps ** 2 - out.eps2) < 1e-12 and abs(out.eps_2s ** 2 + out.eps_rest ** 2 - out.eps2) < 1e-12
    assert all((psi[k] - psi0[k]).norm() < 1e-14 for k in psi.sweep())  # psi is not modified

    # H given as a sum of MPOs
    I, terms, _ = _model(case, config_kwargs, N=6)[1]
    H_sum = [mps.generate_mpo(I, terms[:len(terms) // 2]), mps.generate_mpo(I, terms[len(terms) // 2:])]
    out_sum = mps.projection_error(psi, H_sum)
    assert abs(out_sum.eps2 - out.eps2) < tol * variance
    assert abs(out_sum.eps2_rest - out.eps2_rest) < tol * variance

    # without the two-site part
    out_1s = mps.projection_error(psi, H, two_site=False)
    assert abs(out_1s.eps2 - out.eps2) < 1e-12
    assert out_1s.eps_2s is None and out_1s.eps_rest is None and out_1s.eps2_bonds == ()


def test_projection_error_two_site_formula(config_kwargs):
    r"""
    eps_rest^2 agrees with the independent formula for the two-site tangent space:
    ||phi||^2 - \sum_b ||(Heff2 - E) psi2_b||^2 + \sum_{interior n} ||(Heff1 - E) C_n||^2.
    """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    ops.random_seed(seed=0)
    I, _, H = heisenberg_long_range(ops, N=8, alpha=0.5)
    psi = mps.random_mps(I, n=0, D_total=4).canonize_(to='first')
    out = mps.projection_error(psi, H)

    env = mps.Env(psi, [H, psi]).setup_(to='first')
    E = env.measure(bd=(-1, 0))
    s2, s1 = 0., 0.
    for n in range(psi.N - 1):
        AA = psi[n] @ psi[n + 1]
        tmp = env.Heff2(AA, (n, n + 1)) - E * AA
        s2 += tmp.norm() ** 2
        psi.orthogonalize_site_(n, to='last')
        env.clear_site_(n)
        env.update_env_(n, to='last')
        psi.absorb_central_(to='last')
        if n + 1 < psi.N - 1:
            tmp = env.Heff1(psi[n + 1], n + 1) - E * psi[n + 1]
            s1 += tmp.norm() ** 2
    assert abs(out.E - E) < tol
    assert abs(out.eps2_rest - (out.variance - s2 + s1)) < tol * out.variance


def test_projection_error_eigenstate(config_kwargs):
    """ Converged DMRG ground state has a vanishing projection error. """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    ops.random_seed(seed=0)
    I, _, H = heisenberg_nn(ops, N=8)
    psi = mps.random_mps(I, n=0, D_total=16)  # D=16 is exact for N=8
    mps.dmrg_(psi, H, method='2site', max_sweeps=20, energy_tol=1e-14, opts_svd={'D_total': 16})
    out = mps.projection_error(psi, H)
    assert out.variance < 1e-10
    assert out.eps < 1e-5 and out.eps_2s < 1e-5 and out.eps_rest < 1e-5


@pytest.mark.parametrize("sym", ['dense', 'U1'])
def test_projection_error_product_state(config_kwargs, sym):
    """
    Product state: for couplings at range r >= 2 only, the two-site part vanishes and eps_rest = eps;
    for the nearest-neighbour chain, the whole error is captured by the two-site tangent space.
    """
    ops = yastn.operators.Spin12(sym=sym, **config_kwargs)
    N = 8
    psi = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=N)

    _, _, H = heisenberg_long_range(ops, N, alpha=1.0, rmin=2)
    out = mps.projection_error(psi, H)
    assert out.eps > 0.1
    assert out.eps_2s < 1e-12 and all(abs(e) < 1e-14 for e in out.eps2_bonds)
    assert abs(out.eps_rest - out.eps) < 1e-12

    _, _, H = heisenberg_nn(ops, N)
    out = mps.projection_error(psi, H)
    assert out.eps > 0.1
    assert out.eps_rest < 1e-7
    assert abs(out.eps_2s - out.eps) < 1e-7


def test_projection_error_compress(config_kwargs):
    """ norm_method='compress' reproduces 'exact' without truncation, and gives a lower bound with truncation. """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    ops.random_seed(seed=0)
    I, _, H = heisenberg_long_range(ops, N=8, alpha=0.5)
    psi = mps.random_mps(I, n=0, D_total=4)
    out = mps.projection_error(psi, H)
    out_c = mps.projection_error(psi, H, norm_method='compress', opts_svd={'tol': 1e-14})
    assert abs(out_c.eps2 - out.eps2) < tol * out.variance
    out_c = mps.projection_error(psi, H, norm_method='compress', opts_svd={'D_total': 4})
    assert out_c.variance < out.variance and out_c.eps2 < out.eps2


def test_projection_error_raise(config_kwargs):
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    I, _, H = heisenberg_nn(ops, N=4)
    psi = mps.random_mps(I, n=0, D_total=2)
    with pytest.raises(yastn.YastnError, match="psi should be an MPS"):
        mps.projection_error(mps.random_mpo(I, D_total=2), H)
    with pytest.raises(yastn.YastnError, match="MpoPBC is not supported"):
        mps.projection_error(psi, mps.Mpo(N=4, periodic=True))
    with pytest.raises(yastn.YastnError, match="H should be an MPO"):
        mps.projection_error(psi, psi)
    with pytest.raises(yastn.YastnError, match="provide at least one MPO"):
        mps.projection_error(psi, [])
    with pytest.raises(yastn.YastnError, match="norm_method should be"):
        mps.projection_error(psi, H, norm_method='approximate')
    with pytest.raises(yastn.YastnError, match="provide opts_svd"):
        mps.projection_error(psi, H, norm_method='compress')


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
