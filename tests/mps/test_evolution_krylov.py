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
""" yastn.tn.mps.tdvp_() with method='krylov', and switching between methods. """
import warnings
import numpy as np
import pytest
import scipy.linalg
import yastn
import yastn.tn.mps as mps
try:
    from ._model_utils import (heisenberg_nn, heisenberg_long_range, heisenberg_ladder_snake,
                               dense_H, dense_state, exact_evolution, fidelity)
except ImportError:  # running the file directly
    from _model_utils import (heisenberg_nn, heisenberg_long_range, heisenberg_ladder_snake,
                              dense_H, dense_state, exact_evolution, fidelity)

tol = 1e-10  # pylint: disable=invalid-name
opts_exact = {'tol': 1e-14}  # no truncation for N = 6


def test_krylov_convergence(config_kwargs):
    """
    Long-range model from a product state: the error decreases with ncv_max and with the bond dimension in opts_svd.
    The error estimate agrees with the true error of a step.
    """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    N, T = 6, 0.2
    I, terms, H = heisenberg_long_range(ops, N, alpha=1.0)
    psi0 = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=N)
    Hd, leg = dense_H(H)
    v0 = dense_state(psi0, leg)
    vT = exact_evolution(Hd, v0, T)

    errs = []
    for ncv in (3, 5, 7):
        psi = psi0.copy()
        with pytest.warns(RuntimeWarning, match="did not reach"):  # fixed ncv; krylov_tol is not reachable
            outs = list(mps.tdvp_(psi, H, times=(0, T), dt=0.1, method='krylov', opts_svd=opts_exact,
                                  opts_krylov={'ncv_max': ncv, 'krylov_tol': 1e-15, 'max_halvings': 0}))
        errs.append(np.linalg.norm(dense_state(psi, leg) - vT))
        assert len(outs[-1].info) == outs[-1].steps == 2
        assert all(info['ncv'] == [ncv] and info['substeps'] == 1 for info in outs[-1].info)
    assert all(e1 < e0 / 100 for e0, e1 in zip(errs[:-1], errs[1:]))
    assert errs[-1] < 1e-10

    errs = []
    for D in (2, 4, 8):
        psi = psi0.copy()
        list(mps.tdvp_(psi, H, times=(0, T), dt=0.1, method='krylov', opts_svd={'D_total': D, 'tol': 1e-14},
                       opts_krylov={'opts_svd_k': opts_exact}))
        errs.append(np.linalg.norm(dense_state(psi, leg) - vT))
    assert errs[0] > errs[1] > errs[2] and errs[-1] < 1e-10

    # single step without truncation: the error estimate agrees with the true error within an order of magnitude
    ds, v1 = 0.1, exact_evolution(Hd, v0, 0.1)
    for krylov_tol in (1e-6, 1e-8, 1e-10):
        psi = psi0.copy()
        outs = list(mps.tdvp_(psi, H, times=(0, ds), dt=ds, method='krylov', opts_svd=opts_exact,
                              opts_krylov={'krylov_tol': krylov_tol}))
        info = outs[-1].info[0]
        err = np.linalg.norm(dense_state(psi, leg) - v1)
        assert info['err'][0] < krylov_tol and 0.1 < info['err'][0] / err < 10
    assert abs(info['E'] - np.vdot(v0, Hd @ v0).real) < tol
    assert abs(info['variance'] - (np.linalg.norm(Hd @ v0) ** 2 - info['E'] ** 2)) < tol

    # H given as a sum of MPOs, and the three-term recurrence for hermitian H, give the same result as the default hermitian=False
    psi = psi0.copy()
    list(mps.tdvp_(psi, H, times=(0, T), dt=0.1, method='krylov', opts_svd=opts_exact))
    H_sum = [mps.generate_mpo(I, terms[:len(terms) // 2]), mps.generate_mpo(I, terms[len(terms) // 2:])]
    for HH, hermitian in ((H_sum, False), (H_sum, True), (H, True)):
        phi = psi0.copy()
        list(mps.tdvp_(phi, HH, times=(0, T), dt=0.1, method='krylov', opts_svd=opts_exact,
                       opts_krylov={'hermitian': hermitian}))
        assert (phi - psi).norm() < 1e-9


def test_krylov_ladder_beyond_tangent_space(config_kwargs):
    """
    Rung-decoupled ladder in snake ordering, from a product state with aligned spins on all bonds at distance 1:
    the whole projection error lies outside the two-site tangent space, so that '1site' (also with CBE) and '2site' TDVP
    stay stuck, while 'krylov' follows the exact evolution, also when followed by '1site' with CBE.
    """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    up, dn = ops.vec_z(val=1), ops.vec_z(val=-1)
    _, _, H = heisenberg_ladder_snake(ops, L=3)
    psi0 = mps.product_mps([up, up, up, dn, dn, dn])
    Hd, leg = dense_H(H)
    v0 = dense_state(psi0, leg)

    pe = mps.projection_error(psi0, H)
    assert pe.eps > 0.5 and pe.eps_2s < 1e-12

    times = (0, 0.5, 1.0)
    opts = {'dt': 0.1, 'opts_svd': {'tol': 1e-12, 'D_total': 8}, 'opts_expmv': {'hermitian': True, 'tol': 1e-12}}
    for method, kwargs in [('1site', {}), ('1site', {'opts_expand': {}}), ('2site', {}), ('krylov', {})]:
        psi = psi0.copy()
        for out in mps.tdvp_(psi, H, times=times, method=method, **opts, **kwargs):
            v, vex = dense_state(psi, leg), exact_evolution(Hd, v0, out.tf)
            assert fidelity(vex, v0) < 0.9  # the exact state evolves
            if method == 'krylov':
                assert 1 - fidelity(v, vex) < 1e-10
            else:  # stuck in the initial product state
                assert 1 - fidelity(v, v0) < 1e-12
                assert max(psi.get_bond_dimensions()) == 1

    # 'krylov' for the initial stage, then '1site' with CBE
    psi, method = psi0.copy(), yastn.Method('krylov')
    for out in mps.tdvp_(psi, H, times=times, method=method, opts_expand={}, **opts):
        method.update_('1site')
        assert 1 - fidelity(dense_state(psi, leg), exact_evolution(Hd, v0, out.tf)) < 1e-10
    assert out.method == '1site'


@pytest.mark.parametrize('hermitian', [False, True])
def test_krylov_loose_vector_compression(config_kwargs, hermitian):
    """
    Strongly truncated Krylov vectors are far from orthogonal; the result stays normalized and stable,
    with the error bounded by the discarded weights of the vector compressions.
    """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    N, T = 6, 0.2
    _, _, H = heisenberg_long_range(ops, N, alpha=1.0)
    psi0 = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=N)
    Hd, leg = dense_H(H)
    vT = exact_evolution(Hd, dense_state(psi0, leg), T)
    for D in (2, 3):
        psi = psi0.copy()
        with pytest.warns(RuntimeWarning, match="did not reach"):  # the estimate is limited by the compression
            infos = list(mps.tdvp_(psi, H, times=(0, T), dt=0.1, method='krylov', opts_svd=opts_exact,
                                   opts_krylov={'opts_svd_k': {'D_total': D}, 'max_halvings': 0, 'hermitian': hermitian}))[-1].info
        G_offdiag = max(info['G_offdiag'][0] for info in infos)
        disc_k = max(max(info['discarded_k'][0]) for info in infos)
        err = np.linalg.norm(dense_state(psi, leg) - vT)
        assert G_offdiag > 0.1  # visible loss of orthogonality
        assert abs(psi.norm() - 1) < 1e-12
        assert 1e-3 < err < disc_k


def test_krylov_step_halving(config_kwargs):
    """ Small ncv_max and a large time step: the step is split into substeps and still follows the exact evolution. """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    N, T = 6, 0.8
    _, _, H = heisenberg_long_range(ops, N, alpha=1.0)
    psi = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=N)
    Hd, leg = dense_H(H)
    vT = exact_evolution(Hd, dense_state(psi, leg), T)
    with pytest.warns(RuntimeWarning, match="split into substeps"):
        outs = list(mps.tdvp_(psi, H, times=(0, T), dt=T, method='krylov', opts_svd=opts_exact,
                              opts_krylov={'ncv_max': 5, 'krylov_tol': 1e-8, 'max_halvings': 5}))
    info = outs[-1].info[0]
    assert 1 < info['substeps'] <= 2 ** 5 and abs(sum(info['ds']) - T) < 1e-12
    assert all(err < 1e-8 for err in info['err'])
    assert np.linalg.norm(dense_state(psi, leg) - vT) < 1e-7

    # with strongly truncated Krylov vectors, krylov_tol cannot be reached; the number of substeps is still bounded
    psi = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=N)
    with pytest.warns(RuntimeWarning, match="did not reach"):
        outs = list(mps.tdvp_(psi, H, times=(0, 0.2), dt=0.2, method='krylov', opts_svd={'D_total': 2},
                              opts_krylov={'ncv_max': 4, 'max_halvings': 3, 'hermitian': True}))
    assert outs[-1].info[0]['substeps'] == 2 ** 3


@pytest.mark.parametrize('hermitian', [False, True])
def test_krylov_saturated_estimate(config_kwargs, hermitian):
    """
    With Krylov vectors truncated by D_total, the error estimate saturates above krylov_tol and halving
    the substep does not reduce the accumulated error; the step is then not split.
    """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    N, T = 6, 0.3
    _, _, H = heisenberg_long_range(ops, N, alpha=1.0, rmin=1)
    psi = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=N)
    Hd, leg = dense_H(H)
    vT = exact_evolution(Hd, dense_state(psi, leg), T)
    with pytest.warns(RuntimeWarning, match="did not reach"):
        outs = list(mps.tdvp_(psi, H, times=(0, T), dt=0.1, method='krylov', opts_svd={'tol': 1e-6, 'D_total': 4},
                              opts_krylov={'hermitian': hermitian}))
    infos = outs[-1].info
    assert all(info['substeps'] == 1 for info in infos)
    assert max(err for info in infos for err in info['err']) > 1e-7  # above the default krylov_tol
    assert np.linalg.norm(dense_state(psi, leg) - vT) < 0.1  # limited by D_total = 4


def test_krylov_time_dependent_and_imaginary_time(config_kwargs):
    """ Time-dependent H agrees with dense midpoint propagation; imaginary-time evolution approaches the ground state. """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    N = 6
    I, terms, _ = heisenberg_nn(ops, N)
    field = [mps.Hterm(1, [n], [ops.sz()]) for n in range(0, N, 2)]
    H0, H1 = mps.generate_mpo(I, terms), mps.generate_mpo(I, field)
    Ht = lambda t: [H0, H1 * np.cos(2 * t)]
    psi = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=N)
    (Hd0, leg), (Hd1, _) = dense_H(H0), dense_H(H1)
    v = dense_state(psi, leg)
    T, dt = 0.3, 0.1
    out = list(mps.tdvp_(psi, Ht, times=(0, T), dt=dt, method='krylov', opts_svd=opts_exact))[-1]
    assert out.time_independent is False
    for k in range(out.steps):
        v = scipy.linalg.expm(-1j * dt * (Hd0 + np.cos(2 * (k + 0.5) * dt) * Hd1)) @ v
    assert np.linalg.norm(dense_state(psi, leg) - v) < 1e-8

    # imaginary time; the norm is tracked for normalize=False
    psi, H = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=N), H0
    phi = mps.random_mps(I, n=0, D_total=8)
    E0 = mps.dmrg_(phi, H, method='2site', max_sweeps=10, opts_svd={'D_total': 8}).energy
    Es = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # substeps are possible for dt = 0.5
        for _ in mps.tdvp_(psi, H, times=np.linspace(0, 5, 6), dt=0.5, u=1, method='krylov', normalize=False,
                           opts_svd={'tol': 1e-12, 'D_total': 8}, opts_krylov={'krylov_tol': 1e-8}):
            Es.append(mps.measure_mpo(psi, H, psi).real / mps.measure_overlap(psi, psi).real)
    assert all(e1 < e0 for e0, e1 in zip(Es[:-1], Es[1:]))
    assert 0 < Es[-1] - E0 < 1e-2
    neel = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=N)
    v = scipy.linalg.expm(-5 * Hd0) @ dense_state(neel, leg)
    assert abs(Es[-1] - np.vdot(v, Hd0 @ v).real / np.vdot(v, v).real) < 1e-8
    assert abs(psi.norm() - np.linalg.norm(v)) < 1e-6 * psi.norm()


def test_krylov_eigenstate(config_kwargs):
    """ For an eigenstate, the Krylov space is invariant after the first vector, and the state only acquires a phase. """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    _, _, H = heisenberg_long_range(ops, N=6)
    psi = mps.product_mps(ops.vec_z(val=1), N=6)
    E = mps.measure_mpo(psi, H, psi).item()
    phi = psi.copy()
    out = list(mps.tdvp_(phi, H, times=(0, 0.3), dt=0.1, method='krylov', opts_svd=opts_exact, normalize=False))[-1]
    assert all(info['ncv'] == [1] and info['err'] == [0.] for info in out.info)
    assert abs(mps.vdot(psi, phi) - np.exp(-0.3j * E)) < tol


def test_krylov_default_tol(config_kwargs):
    """
    The default krylov_tol follows the truncation tolerance: fewer Krylov vectors,
    with the error of the evolution still below the truncation tolerance.
    """
    from yastn.tn.mps._krylov_mps import _parse_opts_krylov
    assert _parse_opts_krylov(None, {'tol': 1e-6})['krylov_tol'] == pytest.approx(1e-7)
    assert _parse_opts_krylov({'opts_svd_k': {'tol': 1e-4}}, {'tol': 1e-6})['krylov_tol'] == pytest.approx(1e-5)
    assert _parse_opts_krylov({'opts_svd_k': {'D_total': 4}}, {'tol': 1e-6})['krylov_tol'] == pytest.approx(1e-7)
    assert _parse_opts_krylov(None, {'D_total': 8})['krylov_tol'] == 1e-10  # no tol
    assert _parse_opts_krylov(None, {'tol': 1e-14})['krylov_tol'] == 1e-10  # not below the previous default
    assert _parse_opts_krylov({'krylov_tol': 1e-12}, {'tol': 1e-6})['krylov_tol'] == 1e-12  # explicit value is kept
    #
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    N, T = 6, 0.5
    _, _, H = heisenberg_long_range(ops, N, alpha=1.0, rmin=1)
    Hd, leg = dense_H(H)
    opts_svd = {'D_total': 64, 'tol': 1e-4}
    psi = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=N)
    list(mps.tdvp_(psi, H, times=(0, 1.0), dt=0.1, method='2site', opts_svd=opts_svd))
    vT = exact_evolution(Hd, dense_state(psi, leg), T)
    ncv = {}
    for name, opts_krylov in (('strict', {'krylov_tol': 1e-10}), ('default', None)):
        phi = psi.copy()
        outs = list(mps.tdvp_(phi, H, times=(0, T), dt=0.1, method='krylov', opts_svd=opts_svd, opts_krylov=opts_krylov))
        ncv[name] = sum(info['ncv'][0] for info in outs[-1].info)
        assert all(info['substeps'] == 1 for info in outs[-1].info)
        assert np.linalg.norm(dense_state(phi, leg) - vT) < opts_svd['tol']
    assert ncv['default'] < ncv['strict']


def test_krylov_non_hermitian(config_kwargs):
    """
    By default, H is not assumed to be hermitian, as in the other methods; opts_expmv['hermitian'] is respected.
    Regression test: 'krylov' assumed a hermitian H, giving a wrong result for a non-hermitian one.
    """
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    N, T = 6, 0.3
    terms = [mps.Hterm(1., [i, j], [ops.cp(), ops.c()]) for i in range(N) for j in (i - 1, i + 1) if 0 <= j < N]
    terms += [mps.Hterm(-0.5j * (i + 1), [i], [ops.n()]) for i in range(N)]  # losses
    H = mps.generate_mpo(mps.product_mpo(ops.I(), N), terms)
    psi0 = mps.product_mps([ops.vec_n(val=i % 2) for i in range(N)])
    Hd, leg = dense_H(H)
    ref = scipy.linalg.expm(-1j * T * Hd) @ dense_state(psi0, leg)
    for opts, exact in (({}, True), ({'opts_expmv': {'tol': 1e-12}}, True), ({'opts_expmv': {'hermitian': False}}, True),
                        ({'opts_expmv': {'hermitian': True}, 'opts_krylov': {'hermitian': False}}, True),
                        ({'opts_expmv': {'hermitian': True}}, False)):
        psi = psi0.copy()
        list(mps.tdvp_(psi, H, times=(0, T), dt=0.1, method='krylov', opts_svd=opts_exact, normalize=False, **opts))
        assert (np.linalg.norm(dense_state(psi, leg) - ref) < 1e-8) == exact


def test_krylov_raise(config_kwargs):
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    _, _, H = heisenberg_nn(ops, N=4)
    psi = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=4)
    with pytest.raises(yastn.YastnError, match="TDVP: provide opts_svd for krylov method"):
        next(mps.tdvp_(psi, H, method='krylov'))
    with pytest.raises(yastn.YastnError, match="TDVP: unknown keys in opts_krylov"):
        next(mps.tdvp_(psi, H, method='krylov', opts_svd=opts_exact, opts_krylov={'ncv': 4}))
    with pytest.raises(yastn.YastnError, match=r"TDVP: opts_krylov\['ncv_max'\] should be at least 2"):
        next(mps.tdvp_(psi, H, method='krylov', opts_svd=opts_exact, opts_krylov={'ncv_max': 1}))
    method = yastn.Method('1site')
    gen = mps.tdvp_(psi, H, times=(0, 0.1, 0.2), method=method)
    next(gen)
    method.update_('2site')  # validated when the method changes
    with pytest.raises(yastn.YastnError, match="TDVP: provide opts_svd for 2site"):
        next(gen)


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
