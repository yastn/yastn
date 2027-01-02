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
""" test tdvp """
import numpy as np
import warnings
import pytest
import yastn
import yastn.tn.mps as mps
try:
    from .test_generate_mpo import mpo_hopping_Hterm
    from ._model_utils import (heisenberg_nn, heisenberg_long_range, fermions_nn_hopping, ising_transverse,
                               dense_H, dense_state, exact_evolution, fidelity)
except ImportError:  # running the file directly
    from test_generate_mpo import mpo_hopping_Hterm
    from _model_utils import (heisenberg_nn, heisenberg_long_range, fermions_nn_hopping, ising_transverse,
                              dense_H, dense_state, exact_evolution, fidelity)


@pytest.mark.parametrize('sym', ['U1', 'Z2'])
def test_tdvp_sudden_quench(config_kwargs, sym, tol=1e-10):
    """
    Simulate a sudden quench of a free-fermionic (hopping) model.
    Compare observables versus known reference results.
    """
    N, n = 6, 3  # Consider a system of 6 modes and 3 particles.
    #
    # Load operators
    #
    ops = yastn.operators.SpinlessFermions(sym=sym, **config_kwargs)
    #
    # Hopping matrix, functions consuming it use only upper-triangular part.
    #
    J0 = [[1,   0.5j, 0,    0.3,  0.1,  0   ],
          [0,  -1,    0.5j, 0,    0.3,  0.1 ],
          [0,   0,    1,    0.5j, 0,    0.3 ],
          [0,   0,    0,   -1,    0.5j, 0   ],
          [0,   0,    0,    0,    1,    0.5j],
          [0,   0,    0,    0,    0,   -1   ]]
    #
    # Generate corresponding MPO using the function from previous examples
    #
    H0 = mpo_hopping_Hterm(config_kwargs, sym, J0)
    #
    # Find the ground state using DMRG
    # Bond dimension Dmax = 8 for N = 6 is large enough
    # to avoid truncation errors in the test
    #
    Dmax = 8
    opts_svd = {'tol': 1e-15, 'D_total': Dmax}
    #
    # Run DMRG for the ground state
    # global ground state is for n=3, i.e., works for Z2 and U1
    #
    I = mps.product_mpo(ops.I(), N)
    n_psi = n % 2 if sym == 'Z2' else n  # for U1; charge of MPS
    psi = mps.random_mps(I, D_total=Dmax, n=n_psi)
    #
    out = mps.dmrg_(psi, H0, method='2site', max_sweeps=2, opts_svd=opts_svd)
    out = mps.dmrg_(psi, H0, method='1site', max_sweeps=10,
                    energy_tol=1e-14, Schmidt_tol=1e-14)
    #
    # Get reference results for the ground state and check mps
    #
    C0ref, E0ref = gs_correlation_matrix_exact(J0, n)  # defined below
    assert abs(out.energy - E0ref) < tol
    #
    # Calculate correlation matrix for MPS and test vs exact reference
    #
    C0psi = correlation_matrix_from_mps(psi, ops, tol)  # defined below
    assert np.allclose(C0ref, C0psi, rtol=tol)
    #
    # Sudden quench with a new Hamiltonian
    #
    J1 = [[-1,   0.5,   0,  -0.3, 0.1, 0  ],
          [ 0,   1  ,   0.5, 0,  -0.3, 0.1],
          [ 0,   0  ,  -1,   0.5, 0,  -0.3],
          [ 0,   0  ,   0,   1,   0.5, 0  ],
          [ 0,   0  ,   0,   0,  -1,   0.5],
          [ 0,   0  ,   0,   0,   0,   1  ]]
    H1 = mpo_hopping_Hterm(config_kwargs, sym, J1)
    #
    # Run time evolution and calculate correlation matrix at two snapshots
    #
    times = (0, 0.25, 0.6)
    #
    # Parameters for expmv in tdvp_,
    # 'ncv' is the size of Krylov space from which convergence is tested.
    # It is expanded at each site/bond until the error is below 'tol'.
    #
    opts_expmv = {'hermitian': True, 'ncv': 5, 'tol': 1e-12}
    #
    for method in ('1site', '2site', '12site'):  # test various methods
        # shallow_copy is sufficient to retain the initial state
        phi = psi.shallow_copy()
        for step in mps.tdvp_(phi, H1, times=times, method=method, dt=0.125,
                              opts_svd=opts_svd, opts_expmv=opts_expmv):
            #
            # Calculate correlation matrix from mps.
            # Compare with exact reference results defined below.
            #
            Cphi = correlation_matrix_from_mps(phi, ops, tol)
            Cref = evolve_correlation_matrix_exact(C0ref, J1, step.tf)
            assert np.allclose(Cref, Cphi, rtol=tol)


def correlation_matrix_from_mps(psi, ops, tol):
    """
    Calculate correlation matrix for MPS psi.
    """
    assert abs(psi.norm() - 1) < tol  # check normalization
    cpc = mps.measure_2site(psi, ops.cp(), ops.c(), psi, bonds='<=>')  # all
    C = np.zeros((psi.N, psi.N), dtype=np.complex128)
    for (n1, n2), v in cpc.items():
        C[n2, n1] = v
    return C


def gs_correlation_matrix_exact(J, n):
    """
    Correlation matrix for the ground state
    of n particles with hopping Hamiltonian matrix J.
    C[m, n] = <c_n^dag c_m>
    """
    J = np.triu(J, 0) + np.triu(J, 1).T.conj()
    D, V = np.linalg.eigh(J)
    Egs = np.sum(D[:n])
    C0 = np.zeros(len(D))
    C0[:n] = 1
    C = V @ np.diag(C0) @ V.T.conj()
    return C, Egs


def evolve_correlation_matrix_exact(Ci, J, t):
    """
    Evolve correlation matrix C by time t with hopping Hamiltonian J.
    Diagonal elements of J array is on-site potential and
    upper triangular terms of J are hopping amplitudes.
    """
    J = np.triu(J, 0) + np.triu(J, 1).T.conj()
    # U = expm(1j * t * J)
    D, V = np.linalg.eigh(J)
    U = V @ np.diag(np.exp(1j * t * D)) @ V.T.conj()
    Cf = U.conj().T @ Ci @ U
    return Cf


@pytest.mark.parametrize('sym', ['U1'])
def test_tdvp_sudden_quench_mpo_sum(config_kwargs, sym, tol=1e-10):
    """
    Simulate a sudden quench of a free-fermionic (hopping) model.
    Compare observables versus known reference results.
    """
    N, n = 6, 3
    ops = yastn.operators.SpinlessFermions(sym=sym, **config_kwargs)

    J0 = [[1,   0.5j, 0,    0.3,  0.1,  0   ],
          [0,  -1,    0.5j, 0,    0.3,  0.1 ],
          [0,   0,    1,    0.5j, 0,    0.3 ],
          [0,   0,    0,   -1,    0.5j, 0   ],
          [0,   0,    0,    0,    1,    0.5j],
          [0,   0,    0,    0,    0,   -1   ]]
    H0 = mpo_hopping_Hterm(config_kwargs, sym, J0)

    Dmax = 8
    opts_svd = {'tol': 1e-15, 'D_total': Dmax}
    I = mps.product_mpo(ops.I(), N)
    n_psi = n % 2 if sym == 'Z2' else n  # for U1; charge of MPS
    psi = mps.random_mps(I, D_total=Dmax, n=n_psi)
    out = mps.dmrg_(psi, H0, method='2site', max_sweeps=2, opts_svd=opts_svd)
    out = mps.dmrg_(psi, H0, method='1site', max_sweeps=10,
                    energy_tol=1e-14, Schmidt_tol=1e-14)
    #
    C0ref, E0ref = gs_correlation_matrix_exact(J0, n)
    assert abs(out.energy - E0ref) < tol
    #
    # verify MPS vs reference
    #
    C0psi = correlation_matrix_from_mps(psi, ops, tol)
    assert np.allclose(C0ref, C0psi, rtol=tol)
    #
    # Sudden quench with a new Hamiltonian, here as sum of Mpos
    #
    J1 = np.asarray(
        [[-1,   0.5,   0,  -0.3, 0.1, 0  ],
         [ 0,   1  ,   0.5, 0,  -0.3, 0.1],
         [ 0,   0  ,  -1,   0.5, 0,  -0.3],
         [ 0,   0  ,   0,   1,   0.5, 0  ],
         [ 0,   0  ,   0,   0,  -1,   0.5],
         [ 0,   0  ,   0,   0,   0,   1  ]])
    J1s = [np.zeros_like(J1) for _ in range(J1.shape[0])]
    for i in range(len(J1s)):
        J1s[i][:, i] = J1[:, i]
    H1 = [mpo_hopping_Hterm(config_kwargs, sym, col) for col in J1s]
    #
    # Run time evolution and calculate correlation matrix at two snapshots
    #
    times = (0, 0.25, 0.6)
    #
    # Parameters for expmv in tdvp_,
    # 'ncv' is the size of Krylov space from which convergence is tested.
    # It is expanded at each site/bond until the error is below 'tol'.
    #
    opts_expmv = {'hermitian': True, 'ncv': 5, 'tol': 1e-12}
    #
    for method in ('12site', ):   # '1site', '2site', test various methods
        # shallow_copy is sufficient to retain the initial state
        phi = psi.shallow_copy()
        for step in mps.tdvp_(phi, H1, times=times, method=method, dt=0.125,
                              opts_svd=opts_svd, opts_expmv=opts_expmv,
                              order='4th', yield_initial=True, subtract_E=True):
            #
            # Calculate correlation matrix from mps
            # and exact reference
            #
            Cphi = correlation_matrix_from_mps(phi, ops, tol)
            Cref = evolve_correlation_matrix_exact(C0ref, J1, step.tf)
            #
            # Compare results with references
            #
            assert np.allclose(Cref, Cphi, rtol=tol)


@pytest.mark.parametrize('sym', ['Z2'])
def test_tdvp_sudden_quench_Heisenberg(config_kwargs, sym, tol=1e-5):
    """
    Simulate a sudden quench of a free-fermionic (hopping) model.
    Compare observables versus known reference results.

    Here we employ the Heisenberg picture to evolve an operator of interest.
    Test constructor [-H, H.on_bra()]
    """
    N, n = 6, 3  # Consider a system of 6 modes and 3 particles.
    #
    # Load operators
    #
    ops = yastn.operators.SpinlessFermions(sym=sym, **config_kwargs)
    #
    # Hopping matrix, it is hermitized inside functions consuming it.
    #
    J0 = [[1,   0.5j, 0,    0.3,  0.1,  0   ],
          [0,  -1,    0.5j, 0,    0.3,  0.1 ],
          [0,   0,    1,    0.5j, 0,    0.3 ],
          [0,   0,    0,   -1,    0.5j, 0   ],
          [0,   0,    0,    0,    1,    0.5j],
          [0,   0,    0,    0,    0,   -1   ]]
    H0 = mpo_hopping_Hterm(config_kwargs, sym, J0)
    assert (H0 - H0.conjugate_transpose(keep_virtual_signature=True)).norm() < tol * H0.norm()  # H0 is hermitian
    #
    Dmax = 8
    opts_svd = {'tol': 1e-15, 'D_total': Dmax}
    I = mps.product_mpo(ops.I(), N)
    n_psi = n % 2 if sym == 'Z2' else n  # for U1; charge of MPS
    psi = mps.random_mps(I, D_total=Dmax, n=n_psi)
    #
    out = mps.dmrg_(psi, H0, method='2site', max_sweeps=2, opts_svd=opts_svd)
    out = mps.dmrg_(psi, H0, method='1site', max_sweeps=10,
                    energy_tol=1e-14, Schmidt_tol=1e-14)
    #
    C0ref, E0ref = gs_correlation_matrix_exact(J0, n)
    assert abs(out.energy - E0ref) < tol
    #
    # Sudden quench with a new Hamiltonian
    #
    J1 = [[-1,   0.5,   0,  -0.3, 0.1, 0  ],
          [ 0,   1  ,   0.5, 0,  -0.3, 0.1],
          [ 0,   0  ,  -1,   0.5, 0,  -0.3],
          [ 0,   0  ,   0,   1,   0.5, 0  ],
          [ 0,   0  ,   0,   0,  -1,   0.5],
          [ 0,   0  ,   0,   0,   0,   1  ]]
    H1 = mpo_hopping_Hterm(config_kwargs, sym, J1)
    #
    # C[m, n] = <c_n^dag c_m>
    pps = [(m, n) for m in range(6) for n in range(m + 1, 6)]
    terms = [mps.Hterm(1, pp[::-1], (ops.cp(), ops.c())) for pp in pps]
    O = mps.generate_mpo(I, terms)
    #
    e0ref = sum(C0ref[pp] for pp in pps)
    e0 = mps.vdot(psi, O, psi)
    assert abs(e0 - e0ref) < tol * abs(e0ref)
    #
    OO = O.shallow_copy()
    opts_expmv = {'hermitian': False, 'ncv': 5, 'tol': 1e-12}
    opts_svd = {'tol': 1e-15, 'D_total': 64}

    HH = [-H1, H1.on_bra()]
    for step in mps.tdvp_(OO, HH, times=(0, 0.00001, 0.00002, 0.00005, 0.0001, 0.002, 0.005, 0.01, 0.05),
                          method='2site', dt=0.01, normalize=False,
                          opts_svd=opts_svd, opts_expmv=opts_expmv):
        Cref = evolve_correlation_matrix_exact(C0ref, J1, step.tf)
        e1ref = sum(Cref[pp] for pp in pps)
        e1 = mps.vdot(psi, OO, psi)
        assert abs(e1 - e1ref) < tol * abs(e1ref)

    for step in mps.tdvp_(OO, HH, times=(0.05, 0.1, 0.2),
                          method='12site', dt=0.01, normalize=False,
                          opts_svd=opts_svd, opts_expmv=opts_expmv):
        Cref = evolve_correlation_matrix_exact(C0ref, J1, step.tf)
        e1ref = sum(Cref[pp] for pp in pps)
        e1 = mps.vdot(psi, OO, psi)
        assert abs(e1 - e1ref) < tol * abs(e1ref)


@pytest.mark.parametrize('sym', ['Z2'])
def test_tdvp_KZ_quench(config_kwargs, sym):
    """
    Simulate a slow quench across a quantum critical point in
    a small transverse field Ising chain with periodic boundary conditions.
    Compare with exact reference results.
    """
    #
    N = 10  # Consider a system of 10 sites
    #
    # Load spin-1/2 operators
    #
    ops = yastn.operators.Spin12(sym=sym, **config_kwargs)
    #
    # Hterm-s to generate H = -sum_i X_i X_{i+1} - g * Z_i
    #
    I = mps.product_mpo(ops.I(), N)  # identity MPO
    termsXX = [mps.Hterm(-1, [i, (i + 1) % N], [ops.x(), ops.x()]) for i in range(N)]
    HXX = mps.generate_mpo(I, termsXX)
    termsZ = [mps.Hterm(-1, i, ops.z()) for i in range(N)]
    HZ = mps.generate_mpo(I, termsZ)
    #
    # Kibble-Zurek quench across a critical point at gc = 1
    # tauQ is the quench time
    #
    tauQ, gc = 1, 1
    ti, tf = -tauQ, tauQ  # evolve from gi = 2 to gf = 0
    H = lambda t: [HXX, (gc - t / tauQ) * HZ]  # linear quench
    #
    # Analytical reference expectation values measured
    # at g = 1 and g = 0 (for tauQ=1, gi=2 and N=10)
    #
    XXex = {1: 0.470182292934, 0: 0.738769410121}
    Zex = {1: 0.776255260472, 0: 0.163491011822}
    Egs = -2.127120881869  # the ground state energy at gi = 2
    #
    # Start with the ground state at gi = 2
    # Run DMRG to get the initial ground state
    #
    Dmax = 10
    psi = mps.random_mps(I, D_total=Dmax)
    out = mps.dmrg_(psi, H(ti), method='2site', max_sweeps=2,
                    opts_svd={'tol': 1e-6, 'D_total': Dmax})
    out = mps.dmrg_(psi, H(ti), method='1site', max_sweeps=10,
                    energy_tol=1e-12, Schmidt_tol=1e-12)
    #
    # Test ground state energy versus reference
    #
    assert abs(out.energy / N - Egs) < 1e-7
    assert psi.get_bond_dimensions() == (1, 2, 4, 8, 10, 10, 10, 8, 4, 2, 1)
    #
    # Slow quench to gf = 0
    # Sets up tdvp_ parameters; allows the growth of the bond dimension.
    #
    Dmax = 16
    opts_expmv = {'hermitian': True, 'tol': 1e-12}
    opts_svd = {'tol': 1e-6, 'D_total': Dmax}
    #
    for step in mps.tdvp_(psi, H, times=(ti, 0, tf),
                          method='12site', dt=0.04, order='2nd',
                          opts_svd=opts_svd, opts_expmv=opts_expmv,
                          precompute=True):
        #
        # tdvp_() always gives an iterator
        # Calculate expectation values at snapshots
        #
        EZ = mps.measure_1site(psi, ops.z(), psi)
        EXX = mps.measure_2site(psi, ops.x(), ops.x(), psi, bonds='r1p')  # periodic nn
        #
        # Compare them with the exact result
        #
        gg = round(gc - step.tf / tauQ)  # g at the snapshot
        assert all(abs(EXX[k, (k + 1) % N] - XXex[gg]) < 1e-4 for k in range(N))
        assert all(abs(EZ[k] - Zex[gg]) < 1e-4 for k in range(N))
        #
        # Bond dimension was updated
        #
        bd_ref = (1, 2, 4, 8, 16, 16, 16, 8, 4, 2, 1)
        assert psi.get_bond_dimensions() == bd_ref


def test_tdvp_12site_enlarge_bond(config_kwargs, tol=1e-8):
    """
    In method='12site', the 2-site update is used when some charges are missing on physical legs
    of the state, or when the 2-site update is expected to add Schmidt values above opts_svd['tol']
    (i.e., any non-zero ones if tol is not given); otherwise, the 1-site update is used.
    """
    N, T = 6, 0.2
    opts = {'times': (0, T), 'dt': 0.05, 'method': '12site', 'opts_expmv': {'hermitian': True, 'tol': 1e-12}}
    #
    # charges missing: U1 product state carries a single charge on each physical leg
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    _, _, H = fermions_nn_hopping(ops, N, t=-1.0)
    psi = mps.product_mps([ops.vec_n(1), ops.vec_n(0)] * (N // 2))
    #
    # Schmidt values above tol: Z2 random state with small bond dimension and all charges present
    ops2 = yastn.operators.Spin12(sym='Z2', **config_kwargs)
    I2, _, H2 = ising_transverse(ops2, N, g=0.5)
    psi2 = mps.random_mps(I2, n=0, D_total=2).canonize_(to='first')
    #
    for H, psi in [(H, psi), (H2, psi2)]:
        phi = psi.copy()
        D0 = max(phi.get_bond_dimensions())
        out = list(mps.tdvp_(phi, H, opts_svd={'tol': 1e-12, 'D_total': 8}, **opts))
        assert abs(out[-1].tf - T) < 1e-12
        assert max(phi.get_bond_dimensions()) > D0  # bond dimension was enlarged by 2-site updates
        #
        # here 2-site updates are used on all bonds, so 12site reproduces 2site
        phi2 = psi.copy()
        list(mps.tdvp_(phi2, H, opts_svd={'tol': 1e-12, 'D_total': 8}, **{**opts, 'method': '2site'}))
        assert (phi - phi2).norm() < tol
        #
        # compare with exact evolution; the error is dominated by the time step dt
        Hd, leg = dense_H(H)
        vpsi = dense_state(psi, leg)
        vref = exact_evolution(Hd, vpsi / np.linalg.norm(vpsi), T)
        assert np.linalg.norm(dense_state(phi, leg) - vref) < 1e-4
    #
    # new Schmidt values would be below tol: no 2-site update, so 12site reproduces 1site;
    # for MPO (purification), it is decided by the current Schmidt values being below tol
    rho2 = mps.random_mpo(I2, D_total=2).canonize_(to='first')
    for psi in (psi2, rho2):
        phi1 = psi.copy()
        list(mps.tdvp_(phi1, H2, **{**opts, 'method': '1site'}))
        phi = psi.copy()
        list(mps.tdvp_(phi, H2, opts_svd={'tol': 1.0, 'D_total': 8}, **opts))
        assert phi.get_bond_dimensions() == psi.get_bond_dimensions()
        assert (phi - phi1).norm() < tol
    #
    # for MPO (purification), bonds grow only if tol is given
    for opts_svd, grows in [({'D_total': 8}, False), ({'D_total': 8, 'tol': 1e-12}, True)]:
        phi = rho2.copy()
        list(mps.tdvp_(phi, H2, opts_svd=opts_svd, **opts))
        assert (max(phi.get_bond_dimensions()) > max(rho2.get_bond_dimensions())) == grows


def test_tdvp_12site_growth(config_kwargs):
    """
    In method='12site', bonds grow as in '2site', also without opts_svd['tol'] or with a large tol;
    without tol, round-off in a stationary part of the state does not make bonds grow.
    """
    opts = {'dt': 0.05, 'opts_expmv': {'hermitian': True, 'tol': 1e-12}}
    #
    # global quench from the Neel state
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    N, T = 8, 0.5
    _, _, H = heisenberg_nn(ops, N)
    psi0 = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=N)
    Hd, leg = dense_H(H)
    vT = exact_evolution(Hd, dense_state(psi0, leg), T)
    for opts_svd in ({'D_total': 16}, {'D_total': 16, 'tol': 1e-4}):
        errs, bonds = {}, {}
        for method in ('2site', '12site'):
            psi = psi0.copy()
            list(mps.tdvp_(psi, H, times=(0, T), method=method, opts_svd=opts_svd, **opts))
            errs[method] = 1 - fidelity(vT, dense_state(psi, leg))
            bonds[method] = psi.get_bond_dimensions()
        assert bonds['12site'] == bonds['2site'] and max(bonds['12site']) > 2
        assert errs['12site'] < 2 * errs['2site'] + 1e-10
    #
    # local quench without tol: a single flipped spin in the ferromagnetic state has Schmidt rank 2 on every bond.
    # Far from the excitation, the state is stationary, and the projected two-site block is round-off;
    # it does not trigger 2-site updates, which would add vectors of round-off without tol.
    ops = yastn.operators.Spin12(sym='dense', **config_kwargs)
    N = 16
    _, _, H = heisenberg_nn(ops, N)
    up, dn = ops.vec_z(val=1), ops.vec_z(val=-1)
    psi = mps.product_mps([up] * (N // 2) + [dn] + [up] * (N // 2 - 1))
    list(mps.tdvp_(psi, H, times=(0, T), method='12site', opts_svd={'D_total': 8}, **opts))
    assert max(psi.get_bond_dimensions()) == 2


def test_tdvp_12site_transport(config_kwargs, tol=1e-4):
    """
    Transport through a single-level impurity between two reservoirs in the mixed energy-spatial basis,
    following M. M. Rams and M. Zwolak, Phys. Rev. Lett. 124, 137701 (2020).
    The modes of both reservoirs are ordered by energy and interleaved, with the impurity in the middle.
    In this basis, the entanglement is localized around the bias window,
    and method='12site' keeps the bond dimension small away from it.

    The initial product state has a bias, and the impurity is decoupled. Most of H|psi>
    (hopping between the impurity and distant modes) lies outside the two-site tangent space of a product state,
    so a single global 'krylov' step is done before switching to '12site'.
    """
    NL, mu, w0 = 8, 1.0, 1.0  # modes in each reservoir, bias, and hopping in the reservoir chains
    # impurity energy and its coupling to the reservoir chains, giving transmission 1/2 at zero energy
    wS, v = w0, w0 / np.sqrt(2)
    #
    # modes of open chains of NL sites; the impurity couples to their end sites
    k = np.arange(1, NL + 1)
    eps = 2 * w0 * np.cos(np.pi * k / (NL + 1))
    vk = v * np.sqrt(2 / (NL + 1)) * np.sin(np.pi * k / (NL + 1))
    modes = sorted([(e, 'L', g) for e, g in zip(eps, vk)] + [(e, 'R', g) for e, g in zip(eps, vk)])
    sites = [m for m in modes if m[0] < 0] + [(wS, 'S', 0.)] + [m for m in modes if m[0] >= 0]
    N, nS = len(sites), NL
    #
    # after the quench: impurity coupled, no bias
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    I = mps.product_mpo(ops.I(), N)
    terms = [mps.Hterm(e, [i], [ops.n()]) for i, (e, _, _) in enumerate(sites)]
    for i, (_, r, g) in enumerate(sites):
        if r != 'S':
            terms.append(mps.Hterm(g, [nS, i], [ops.cp(), ops.c()]))
            terms.append(mps.Hterm(g, [i, nS], [ops.cp(), ops.c()]))
    H = mps.generate_mpo(I, terms)
    #
    # before the quench: reservoirs filled up to +mu/2 (L) and -mu/2 (R), empty impurity
    occ = [int((r == 'L' and e < mu / 2) or (r == 'R' and e < -mu / 2)) for e, r, _ in sites]
    psi0 = mps.product_mps([ops.vec_n(val=o) for o in occ])
    #
    # exact occupations from the single-particle correlation matrix <c_i^dag c_j>(t) = (U^* C0 U^T)_ij, U = exp(-iht)
    h = np.diag([e for e, _, _ in sites])
    for i, (_, r, g) in enumerate(sites):
        if r != 'S':
            h[i, nS] = h[nS, i] = g
    w, V = np.linalg.eigh(h)
    T = 1.5
    U = V @ np.diag(np.exp(-1j * w * T)) @ V.conj().T
    n_exact = np.diag(U.conj() @ np.diag(occ) @ U.T).real
    #
    opts_svd = {'D_total': 12, 'tol': 1e-6}
    opts_expmv = {'hermitian': True, 'tol': 1e-12}
    psi1 = psi0.copy()
    list(mps.tdvp_(psi1, H, times=(0, 0.1), dt=0.1, method='krylov', opts_svd=opts_svd, opts_expmv=opts_expmv,
                   opts_krylov={'ncv_max': 20}))
    assert mps.projection_error(psi1, H).eps_rest < 1e-4  # after the krylov step, 2-site updates can capture the evolution
    #
    psis = {}
    for method in ('2site', '12site'):
        psis[method] = psi1.copy()
        list(mps.tdvp_(psis[method], H, times=(0.1, T), dt=0.2, method=method, opts_svd=opts_svd, opts_expmv=opts_expmv))
        n_mps = np.array([mps.measure_1site(psis[method], ops.n(), psis[method], sites=[i])[i].item() for i in range(N)]).real
        assert np.max(np.abs(n_mps - n_exact)) < tol
    #
    bds = psis['12site'].get_bond_dimensions()
    assert bds == psis['2site'].get_bond_dimensions()
    assert max(bds) == opts_svd['D_total']  # saturated around the bias window ...
    assert max(bds[:4] + bds[-4:]) <= 4  # ... but not for modes far from it


def test_tdvp_canonize(config_kwargs, tol=1e-10):
    """ tdvp_ canonizes psi to the first site; the result does not depend on the canonical form of the input. """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    N = 6
    I, _, H = heisenberg_long_range(ops, N, alpha=0, rmin=1)  # all pairs of sites with equal couplings
    psi0 = mps.random_mps(I, n=0, D_total=4)
    opts = {'times': (0, 0.2), 'dt': 0.05, 'opts_svd': {'D_total': 8, 'tol': 1e-12},
            'opts_expmv': {'hermitian': True, 'tol': 1e-12}}
    for method, kwargs in [('1site', {}), ('1site', {'opts_expand': {}}), ('2site', {}), ('12site', {})]:
        psi_f = psi0.copy().canonize_(to='first')
        psi_l = psi0.copy().canonize_(to='last')
        assert not psi_l.is_canonical(to='first')
        list(mps.tdvp_(psi_f, H, method=method, **opts, **kwargs))
        list(mps.tdvp_(psi_l, H, method=method, **opts, **kwargs))
        assert psi_l.is_canonical(to='first')
        assert (psi_f - psi_l).norm() < tol


def test_tdvp_raise(config_kwargs):
    ops = yastn.operators.Spin12(sym='dense', **config_kwargs)
    I = mps.product_mpo(ops.I(), N=3)
    H = mps.random_mpo(I, D_total=3)
    psi = mps.random_mpo(I, D_total=2)

    with pytest.raises(yastn.YastnError):
        next(mps.tdvp_(psi, H, method='one-site'))
        # TDVP: tdvp method one-site not recognized
    with pytest.raises(yastn.YastnError):
        next(mps.tdvp_(psi, H, method='2site'))
        # TDVP: provide opts_svd for 2site method.
    with pytest.raises(yastn.YastnError):
        next(mps.tdvp_(psi, H, dt=0.))
        # TDVP: dt should be positive.
    with pytest.raises(yastn.YastnError):
        next(mps.tdvp_(psi, H, times=(1, 0)))
        # TDVP: times should be an ascending tuple.
    with pytest.raises(yastn.YastnError):
        next(mps.tdvp_(psi, H, order='1st'))
        # TDVP: order should be in ('2nd', '4th')

    out = next(mps.tdvp_(psi, H, dt=0.1, times=0.1))
    # times=0.1 => times=(0, 0.1)
    assert out.ti == 0 and out.tf == 0.1 and out.steps == 1


def test_tdvp_time_dependent(config_kwargs, tol=1e-8):
    """ H given as a callable reproduces time-independent evolution; subtract_E only changes the global phase. """
    N = 6
    ops = yastn.operators.Spin12(sym='Z2', **config_kwargs)
    I, _, H = ising_transverse(ops, N, g=0.5)
    psi = mps.random_mps(I, n=0, D_total=8).canonize_(to='first')  # normalized; bond dimension 8 is exact for 6 sites
    opts = {'times': (0, 0.2), 'dt': 0.05, 'method': '2site',
            'opts_svd': {'D_total': 8}, 'opts_expmv': {'hermitian': True, 'tol': 1e-12}}
    #
    phi0 = psi.copy()
    out0 = mps.tdvp_(phi0, H, **opts)
    phi1 = psi.copy()
    out1 = mps.tdvp_(phi1, lambda t: [H], subtract_E=True, **opts)
    for out in (out0, out1):
        step = list(out)[-1]
        assert abs(step.tf - 0.2) < 1e-12
    assert list(mps.tdvp_(psi.copy(), lambda t: H, **opts))[-1].time_independent is False
    assert abs(abs(mps.vdot(phi0, phi1)) - 1) < tol
    #
    # exact evolution
    Hd, leg = dense_H(H)  # embed states in the full space of H
    vref = exact_evolution(Hd, dense_state(psi, leg), 0.2)
    assert np.linalg.norm(dense_state(phi0, leg) - vref) < tol


@pytest.mark.parametrize('method', ['1site', '2site', '12site', 'krylov'])
def test_tdvp_normalize(config_kwargs, method, tol=1e-10):
    """ Argument normalize, for psi with a norm different from 1 and with truncation of bond dimensions. """
    ops = yastn.operators.Spin12(sym='Z2', **config_kwargs)
    I, _, H = ising_transverse(ops, N=6, g=0.5)
    opts = {'times': 0.1, 'dt': 0.1, 'method': method, 'opts_expmv': {'hermitian': True, 'tol': 1e-12}}
    psi = 3 * mps.random_mps(I, n=0, D_total=8).canonize_(to='first')  # canonical, with the norm in psi.factor
    for D_total in (1, 8):
        phi = psi.shallow_copy()
        next(mps.tdvp_(phi, H, opts_svd={'D_total': D_total}, **opts))
        assert abs(phi.norm() - 1) < tol
    phi = psi.shallow_copy()
    next(mps.tdvp_(phi, H, opts_svd={'D_total': 8}, normalize=False, **opts))  # without truncation, the norm is conserved
    assert abs(phi.norm() - 3) < 1e-8


@pytest.mark.parametrize('method', ['1site', '2site', '12site'])
def test_tdvp_expmv_info(config_kwargs, method):
    """ TDVP_out.info summarizes calls of expmv in each time step; a warning is emitted once if the error is above tol. """
    ops = yastn.operators.Spin12(sym='Z2', **config_kwargs)
    I, _, H = ising_transverse(ops, N=6, g=0.5)
    psi = mps.random_mps(I, n=0, D_total=8).canonize_(to='first')
    opts_expmv = {'hermitian': True, 'tol': 1e-10}
    opts = {'method': method, 'opts_svd': {'D_total': 8}, 'opts_expmv': opts_expmv}

    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)  # no warnings for a small time step
        outs = list(mps.tdvp_(psi.copy(), H, times=(0, 0.2, 0.3), dt=0.1, yield_initial=True, **opts))
    assert outs[0].info is None  # no steps
    assert [len(out.info) for out in outs[1:]] == [2, 1]
    assert [info['t'] for out in outs[1:] for info in out.info] == pytest.approx([0, 0.1, 0.2])
    for info in (info['expmv'] for out in outs[1:] for info in out.info):
        assert set(info) == {'error', 'tol', 'ncv', 'krylov_steps'}
        assert info['error'] < 2 * info['tol'] and info['tol'] == 1e-10
        assert 1 <= info['ncv'] <= 30 and info['krylov_steps'] > 6
    assert opts_expmv == {'hermitian': True, 'tol': 1e-10}  # not modified

    # imaginary time evolution with a large time step: backward updates amplify errors
    with pytest.warns(RuntimeWarning, match="estimated error of expmv in local updates") as record:
        out = list(mps.tdvp_(psi.copy(), 50 * H, times=(0, 1, 2), dt=0.5, u=1, **opts))[-1]
    assert sum("expmv" in str(w.message) for w in record) == 1  # once per call of tdvp_
    assert all(w.filename == __file__ for w in record if "expmv" in str(w.message))
    assert max(info['expmv']['error'] for info in out.info) > 1e-9

    # single site: no local updates in '2site' method
    psi = mps.product_mps(ops.vec_z(val=1), N=1)
    H = mps.product_mpo(ops.z(), N=1)
    out = next(mps.tdvp_(psi, H, times=0.1, dt=0.1, **opts))
    assert (out.info[0]['expmv']['krylov_steps'] == 0) == (method == '2site')


def test_evolve_alias():
    """ evolve_ is another name of tdvp_ """
    assert mps.evolve_ is mps.tdvp_


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
