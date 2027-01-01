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
""" test tdvp_Kraus_ """
import numpy as np
import pytest
from scipy.linalg import expm
import yastn
import yastn.tn.mps as mps


def amplitude_damping_channel(dt, gamma, ops):
    """
    Kraus operators of amplitude damping with jump operator sqrt(gamma) S^-, during time dt,
    K_0 = I - (1 - sqrt(1 - p)) S^+ S^- and K_1 = sqrt(p) S^-, with p = 1 - exp(-gamma dt).
    Returns rank-3 tensor with the last leg enumerating Kraus operators.
    """
    p = 1 - np.exp(-gamma * dt)
    K0 = ops.I() - (1 - np.sqrt(1 - p)) * (ops.sp() @ ops.sm())
    K1 = np.sqrt(p) * ops.sm()
    return yastn.block({0: K0.add_leg(axis=2, s=1), 1: K1.add_leg(axis=2, s=1)}, common_legs=(0, 1))


def purification_from_mps(psi):
    """ MPO purification of MPS, adding an ancilla leg of dimension 1 to each tensor. """
    phi = mps.Mpo(psi.N)
    for n in psi.sweep():
        phi[n] = psi[n].add_leg(axis=3, s=-1)
    phi.factor = psi.factor
    return phi


def lindblad_reference(rho0, H, gamma, Ls, tf, M=200):
    """
    Solution of the Lindblad equation d rho / dt = -i [H(t), rho] + gamma(t) sum_L (L rho L^+ - {L^+ L, rho} / 2)
    for dense matrices, as a product of exponents of the Lindbladian at midpoints of M time steps.
    It acts on rho flattened row-major, where vec(A rho B) = kron(A, B.T) vec(rho).
    """
    Id = np.eye(rho0.shape[0])

    def lindbladian(t):
        Ht = H(t)
        L = -1j * (np.kron(Ht, Id) - np.kron(Id, Ht.T))
        for A in Ls:
            AdA = A.conj().T @ A
            L += gamma(t) * (np.kron(A, A.conj()) - 0.5 * np.kron(AdA, Id) - 0.5 * np.kron(Id, AdA.T))
        return L
    rho = rho0.reshape(-1)
    for k in range(M):
        rho = expm(tf / M * lindbladian((k + 0.5) * tf / M)) @ rho
    return rho.reshape(rho0.shape)


@pytest.mark.parametrize("method", ['1site', '2site'])
@pytest.mark.parametrize("time_dependent", [False, True])
def test_tdvp_Kraus_lindblad(config_kwargs, method, time_dependent):
    """
    Spin chain with amplitude damping, compared with the exact solution of the Lindblad equation
    d rho / dt = -i [H, rho] + gamma sum_i (S^-_i rho S^+_i - {S^+_i S^-_i, rho} / 2).
    For time_dependent, the field along x, f(t), and the damping rate, gamma(t), depend on time.
    For method='1site', the first snapshot is reached with '2site' steps that grow the bond dimensions.
    H and Kraus maps do not commute, and the error is second order in dt.
    """
    N, tf = 3, 1.0
    ops = yastn.operators.Spin12(sym='dense', **config_kwargs)
    I = mps.product_mpo(ops.I(), N)
    terms = [mps.Hterm(1, [i, i + 1], [ops.x(), ops.x()]) for i in range(N - 1)]
    terms += [mps.Hterm(0.7, [i], [ops.z()]) for i in range(N)]
    H0 = mps.generate_mpo(I, terms)
    H1 = mps.generate_mpo(I, [mps.Hterm(0.5, [i], [ops.x()]) for i in range(N)])
    if time_dependent:
        f = lambda t: 1 + np.sin(2 * t)
        gamma = lambda t: 0.4 * (1 + t)
        H = lambda t: [H0, f(t) * H1]
    else:
        f = lambda t: 1
        gamma = lambda t: 0.4
        H = H0 + H1
    K = lambda n, t, dt: amplitude_damping_channel(dt, gamma(t), ops)
    #
    # exact reference
    psi0 = purification_from_mps(mps.product_mps(ops.vec_x(val=1), N))
    rho0 = (psi0 @ psi0.H).to_matrix().to_numpy()
    H0d, H1d = H0.to_matrix().to_numpy(), H1.to_matrix().to_numpy()
    Ls = [mps.generate_mpo(I, [mps.Hterm(1, [n], [ops.sm()])]).to_matrix().to_numpy() for n in range(N)]
    rho_ex = lindblad_reference(rho0, lambda t: H0d + f(t) * H1d, gamma, Ls, tf)
    #
    opts = {'opts_expmv': {'hermitian': True, 'tol': 1e-13},
            'opts_svd': {'D_total': 8, 'tol': 1e-12},
            'opts_svd_kraus': {'D_total': 8, 'tol': 1e-12}}  # limits growing dimensions
    errs = []
    for dt in (0.1, 0.05):
        psi = psi0.copy()
        current = yastn.Method('2site')
        for step in mps.tdvp_Kraus_(psi, H, K, times=(0, 0.2, tf), dt=dt, method=current, **opts):
            current.update_(method)
        assert step.method == method and step.time_independent != time_dependent
        rho = (psi @ psi.H).to_matrix().to_numpy()
        assert abs(np.trace(rho) - 1) < 1e-10  # Kraus maps preserve the trace
        errs.append(np.linalg.norm(rho - rho_ex))
    assert errs[1] < 2e-3
    assert errs[0] / errs[1] > 3.5  # second order gives 4


def test_tdvp_Kraus_raise(config_kwargs):
    """ Input validation of tdvp_Kraus_; scalar times, yield_initial, and method. """
    N = 4
    ops = yastn.operators.Spin12(sym='Z2', **config_kwargs)
    I = mps.product_mpo(ops.I(), N)
    H = mps.generate_mpo(I, [mps.Hterm(-1, [i], [ops.z()]) for i in range(N)])
    psi = purification_from_mps(mps.random_mps(I, D_total=4))
    K = lambda n, t, dt: amplitude_damping_channel(dt, 0.1, ops)
    opts = {'opts_svd': {'D_total': 4}, 'opts_svd_kraus': {'D_total': 2}}

    with pytest.raises(yastn.YastnError, match="TDVP: provide opts_svd_kraus"):
        next(mps.tdvp_Kraus_(psi, H, K, opts_svd={'D_total': 4}))
    with pytest.raises(yastn.YastnError, match="TDVP: provide opts_svd for 2site"):
        next(mps.tdvp_Kraus_(psi, H, K, opts_svd_kraus={'D_total': 2}))
    with pytest.raises(yastn.YastnError, match="TDVP: tdvp_Kraus_ requires psi to be a purification"):
        next(mps.tdvp_Kraus_(mps.random_mps(I, D_total=4), H, K, **opts))
    with pytest.raises(yastn.YastnError, match="TDVP: method 3site not recognized"):
        next(mps.tdvp_Kraus_(psi, H, K, method='3site', **opts))
    with pytest.raises(yastn.YastnError, match="TDVP: dt should be positive"):
        next(mps.tdvp_Kraus_(psi, H, K, dt=0, **opts))
    with pytest.raises(yastn.YastnError, match="TDVP: times should be an ascending tuple"):
        next(mps.tdvp_Kraus_(psi, H, K, times=(0, 0.2, 0.1), **opts))

    steps = list(mps.tdvp_Kraus_(psi, H, K, times=0.2, dt=0.1, yield_initial=True, **opts))
    assert len(steps) == 2
    assert steps[0].ti == steps[0].tf == 0 and steps[0].steps == 0
    assert abs(steps[1].tf - 0.2) < 1e-12 and steps[1].steps == 2
    #
    # '1site' does not need opts_svd; switching the method in between snapshots
    next(mps.tdvp_Kraus_(psi, H, K, method='1site', opts_svd_kraus={'D_total': 2}))
    method = yastn.Method('2site')
    for step in mps.tdvp_Kraus_(psi, H, K, times=(0, 0.1, 0.2), dt=0.1, method=method, **opts):
        assert step.method == str(method)
        method.update_('1site')
    assert step.method == '1site'


@pytest.mark.parametrize("method", ['1site', '2site'])
def test_tdvp_Kraus_normalization(config_kwargs, method, tol=1e-10):
    """ The output purification is normalized, also for psi with a norm different from 1 and with truncation. """
    N = 4
    ops = yastn.operators.Spin12(sym='Z2', **config_kwargs)
    I = mps.product_mpo(ops.I(), N)
    H = mps.generate_mpo(I, [mps.Hterm(-1, [i, i + 1], [ops.x(), ops.x()]) for i in range(N - 1)])
    K = lambda n, t, dt: amplitude_damping_channel(dt, 0.1, ops)
    for D_total in (1, 8):
        psi = 3 * purification_from_mps(mps.random_mps(I, D_total=4)).canonize_(to='first')
        out = next(mps.tdvp_Kraus_(psi, H, K, method=method, opts_svd={'D_total': D_total}, opts_svd_kraus={'D_total': 2}))
        assert abs(psi.norm() - 1) < tol
        assert len(out.info) == out.steps == 1 and out.info[0]['expmv']['krylov_steps'] > 0


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
