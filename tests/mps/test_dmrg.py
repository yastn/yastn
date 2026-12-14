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
""" test dmrg """
import numpy as np
import pytest
import yastn
import yastn.tn.mps as mps
try:
    from ._model_utils import ising_transverse
except ImportError:  # running the file directly
    from _model_utils import ising_transverse


def run_dmrg(phi, H, O_occ, E_target, occ_target, opts_svd, tol, precompute=False):
    r"""
    Run mps.dmrg_ to find the ground state and
    a few low-energy states of the Hamiltonian H.
    Verify resulting energies against known reference solutions.
    """
    #
    # DMRG can look for solutions in a space
    # orthogonal to provided MPSs. We start with empty list,
    # project = [], and keep adding to it previously found eigenstates.
    # This allows us to find the ground state
    # and a few consecutive lowest-energy eigenstates.
    #
    project, states = [], []
    for ref_eng, ref_occ in zip(E_target, occ_target):
        #
        # We find a state and check that its energy and total occupation
        # matches the expected reference values.
        #
        # We copy initial random MPS psi, as
        # yastn.dmrg_ modifies provided input state in place.
        #
        psi = phi.shallow_copy()
        #
        # We set up dmrg_ to terminate iterations
        # when energy is converged within some tolerance.
        # precompute bool argument controls contraction order, see dmrg_ docs.
        #
        out = mps.dmrg_(psi, H, project=project, method='2site',
                        energy_tol=tol / 10, max_sweeps=20, opts_svd=opts_svd,
                        precompute=precompute)
        #
        # Output of _dmrg is a nametuple with information about the run,
        # including the final energy.
        # Occupation number has to be calculated using measure_mpo.
        #
        eng = out.energy
        occ = mps.measure_mpo(psi, O_occ, psi)
        assert abs(eng - mps.measure_mpo(psi, H, psi)) < 1e-10  # energy does not include penalty terms of project
        assert abs(eng - ref_eng) < tol * 100
        assert abs(occ - ref_occ) < tol * 100
        #
        # We further iterate with '1site' DMRG
        # and stricter convergence criterion.
        #
        out = mps.dmrg_(psi, H, project=project, method='1site',
                        Schmidt_tol=tol / 10, max_sweeps=20, precompute=precompute)

        eng = mps.measure_mpo(psi, H, psi)
        occ = mps.measure_mpo(psi, O_occ, psi)
        # test that energy output by dmrg is correct
        assert abs(eng - ref_eng) < tol
        assert abs(occ - ref_occ) < tol
        assert abs(eng - out.energy) < tol  # test dmrg_ output information
        #
        # Finally, we add the found state psi to the list of states
        # to be projected out in the next step of the loop.
        #
        penalty = 100
        project.append((penalty, psi))
        states.append(psi)
    return states


def test_dmrg_XX_model_dense(config_kwargs, tol=1e-6):
    """
    Initialize random MPS of dense tensors and
    runs a few sweeps of DMRG with the Hamiltonian of XX model.
    """
    # Knowing the exact solution we can compare it with the DMRG result.
    # In this test we will consider sectors of different occupations.
    #
    # In this example we use yastn.Tensor with no symmetry imposed.
    #
    # Here, the Hamiltonian for N = 7 sites
    # is obtained with the automatic generator.
    #
    N = 7
    #
    ops = yastn.operators.Spin12(sym='dense', **config_kwargs)
    generate = mps.Generator(N=N, operators=ops)
    parameters = {"t": 1.0, "mu": 0.2,
                  "rN": range(N),
                  "rNN": [(i, i+1) for i in range(N - 1)]}
    H_str = r"\sum_{i,j \in rNN} t ( sp_{i} sm_{j} + sp_{j} sm_{i} )"
    H_str += r" + \sum_{j \in rN} mu sp_{j} sm_{j}"
    H = generate.mpo_from_latex(H_str, parameters)
    #
    # and MPO to measure occupation:
    #
    O_occ = generate.mpo_from_latex(r"\sum_{j \in rN} sp_{j} sm_{j}",
                                    parameters)
    #
    # Known energies and occupations of low-energy eigenstates.
    #
    Eng_gs = [-3.427339492125, -3.227339492125, -2.861972627395]
    occ_gs = [3, 4, 2]
    #
    # Set options for truncation for '2site' method of mps.dmrg_.
    #
    Dmax = 8
    opts_svd = {'tol': 1e-8, 'D_total': Dmax}
    #
    # Finally run DMRG starting from random MPS psi
    #
    psi = generate.random_mps(D_total=Dmax)
    #
    # A single run for a ground state can be done using:
    # mps.dmrg_(psi, H, method=method,energy_tol=tol/10,
    #           max_sweeps=20, opts_svd=opts_svd)
    #
    # We create a subfunction run_dmrg to explain how to
    # target some sectors for occupation. This is not necessary
    # but we do it for the sake of clarity and testing.
    #
    run_dmrg(psi, H, O_occ, Eng_gs, occ_gs, opts_svd, tol)
    #
    # _dmrg can be executed as a generator to monitor states
    # between dmrg sweeps. This is done by setting `iterator=True`.
    #
    psi = generate.random_mps(D_total=Dmax)
    for step in mps.dmrg_(psi, H, method='1site',
                          max_sweeps=20, iterator=True):
        occ = mps.measure_mpo(psi, O_occ, psi)  # measure occupation
        # here breaks if it is close to the known result.
        if abs(occ.item() - occ_gs[0]) < tol:
            break
    assert step.sweeps < 20
    # Here, dmrg stopped based on convergence, not on max_sweeps.


def test_dmrg_XX_model_Z2(config_kwargs, tol=1e-5):
    """
    Initialize random MPS of Z2 tensors and tests mps.dmrg_ vs known results.
    """
    ops = yastn.operators.SpinlessFermions(sym='Z2', **config_kwargs)
    generate = mps.Generator(N=7, operators=ops)
    N, Dmax = 7, 8
    opts_svd = {'tol': 1e-8, 'D_total': Dmax}

    Eng_occ_target = {
        0: ([-3.227339492125, -2.861972627395, -2.461972627395],
            [4, 2, 4]),
        1: ([-3.427339492125, -2.661972627395, -2.261972627395],
            [3, 3, 5])}
    H_str = r"\sum_{i,j \in rNN} t (cp_{i} c_{j} + cp_{j} c_{i})"
    H_str += r" + \sum_{j\in rN} mu cp_{j} c_{j}"
    parameters = {"t": 1.0, "mu": 0.2,
                  "rN": range(N),
                  "rNN": [(i, i+1) for i in range(N - 1)]}
    H = generate.mpo_from_latex(H_str, parameters)
    O_occ = generate.mpo_from_latex(r"\sum_{j\in rN} cp_{j} c_{j}", parameters)

    for parity, (E_target, occ_target) in Eng_occ_target.items():
        psi = generate.random_mps(D_total=Dmax, n=parity)
        run_dmrg(psi, H, O_occ, E_target, occ_target, opts_svd, tol)


def test_dmrg_XX_model_U1(config_kwargs, tol=1e-6):
    """
    Initialize random MPS of U1 tensors and tests _dmrg vs known results.
    """
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    generate = mps.Generator(N=7, operators=ops)

    N = 7
    H_str = r"\sum_{i,j \in rNN} t (cp_{i} c_{j} + cp_{j} c_{i})"
    H_str += r" + \sum_{j\in rN} mu cp_{j} c_{j}"
    parameters = {"t": 1.0, "mu": 0.2,
                  "rN": range(N),
                  "rNN": [(i, i+1) for i in range(N - 1)]}
    H = generate.mpo_from_latex(H_str, parameters)
    O_occ = generate.mpo_from_latex(r"\sum_{j\in rN} cp_{j} c_{j}", parameters)

    Eng_sectors = {
        2: [-2.861972627395, -2.213125929752],  # -1.779580427103],
        3: [-3.427339492125, -2.661972627395],  # -2.013125929752],
        4: [-3.227339492125, -2.461972627395],  # -1.813125929752]
        }

    Dmax = 8
    opts_svd = {'tol': 1e-8, 'D_total': Dmax}

    for occ_sector, E_target in Eng_sectors.items():
        psi = generate.random_mps(D_total=Dmax, n=occ_sector)
        occ_target = [occ_sector] * len(E_target)
        run_dmrg(psi, H, O_occ, E_target, occ_target, opts_svd, tol)


def test_dmrg_XX_model_U1_sum_of_Mpos(config_kwargs, tol=1e-6):
    """
    As test_dmrg_XX_model_U1, with H given as a sum of MPOs and precompute=True, in a single charge sector.
    """
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    generate = mps.Generator(N=7, operators=ops)

    N = 7
    H_str_nn = r"\sum_{i,j \in rNN} (cp_{i} c_{j} + cp_{j} c_{i})"
    H_str_n = r"\sum_{j \in rN} cp_{j} c_{j}"
    parameters = {"rN": list(range(N)),
                  "rNN": [(i, i+1) for i in range(N - 1)]}
    H_nn = generate.mpo_from_latex(H_str_nn, parameters)
    H_n = generate.mpo_from_latex(H_str_n, parameters)
    O_occ = generate.mpo_from_latex(r"\sum_{j \in rN} cp_{j} c_{j}", parameters)

    Eng_sectors = {3: [-3.427339492125, -2.661972627395]}

    Dmax = 8
    opts_svd = {'tol': 1e-8, 'D_total': Dmax}

    t, mu = 1.0, 0.2
    H = [t * H_nn, mu * H_n]

    for occ_sector, E_target in Eng_sectors.items():
        psi = generate.random_mps(D_total=Dmax, n=occ_sector)
        occ_target = [occ_sector] * len(E_target)
        run_dmrg(psi, H, O_occ, E_target, occ_target, opts_svd, tol, precompute=True)


def test_dmrg_Ising_PBC_Z2(config_kwargs, tol=1e-4):
    """
    Initialize random MPS of Z2 tensors and tests _dmrg vs known results for the Ising ring given as a periodic MPO;
    eigenstates are also checked with compression_ of H|psi> and with tdvp_.
    """
    ops = yastn.operators.Spin12(sym='Z2', **config_kwargs)
    N = 8
    I, _, H0 = ising_transverse(ops, N, periodic=True)  # OBC MPO of the ring
    P0 = mps.product_mpo(ops.z(), N)

    # the same MPOs as MpoPBC, with sites shifted by N // 2
    H = mps.Mpo(N, periodic=True)
    P = mps.Mpo(N, periodic=True)
    dn = N // 2
    for n in range(N):
        H[(n + dn) % N] = H0[n].copy()
        P[(n + dn) % N] = P0[n].copy()

    Eng_sectors = {
        0: [-10.2516617910, -8.6909392148],  # -7.2490195708, -7.2490195708, -7.2490195708, -7.2490195708, -6.1454220537],
        1: [-10.0546789842, -8.5239452547],  # -8.5239452547, -7.2262518595, -7.2262518595, -6.9932115253, -6.3591608542],
        }

    Dmax = 16
    opts_svd = {'tol': 1e-10, 'D_total': Dmax}

    for parity, E_target in Eng_sectors.items():
        psi = mps.random_mps(I, D_total=Dmax, n=(parity,)).canonize_(to='first')
        parity_target = [(-1) ** parity] * len(E_target)
        psis = run_dmrg(psi, H, P, E_target, parity_target, opts_svd, tol / 100, precompute=True)
        for EE, psi in zip(E_target, psis):
            psi1 = mps.zipper(H, psi, opts_svd=opts_svd, normalize=False)
            mps.compression_(psi1, [H, psi], method='2site', max_sweeps=4, opts_svd=opts_svd, normalize=False)
            mps.compression_(psi1, [H, psi], method='1site', max_sweeps=10, normalize=False)
            assert (EE * psi - psi1).norm() < tol
            #
            # evolve in real time  # test Heff0 in PBC
            tf = 0.1
            next(mps.tdvp_(psi1, H, method='1site', times=(0, tf), dt=0.05, normalize=False, precompute=True))
            assert (EE * psi * (np.exp(-1j * EE * tf)) - psi1).norm() < tol


def test_dmrg_method_change(config_kwargs):
    """ yastn.Method updated in between sweeps; dmrg_ for a single site. """
    N = 10  # Consider a system of 10 sites
    ops = yastn.operators.Spin12(sym='Z2', **config_kwargs)
    I, _, HXX = ising_transverse(ops, N, g=0, periodic=True)
    _, _, HZ = ising_transverse(ops, N, J=0)

    psi = mps.random_mps(I, n=0, D_total=8)
    method = yastn.Method('2site')
    opts_svd = {"D_total": 16}
    opts_eigs = {'hermitian': True, 'ncv': 3, 'which': 'SR'}
    for out in mps.dmrg_(psi, [HXX, HZ], method=method, max_sweeps=10, iterator=True, opts_svd=opts_svd,
                         opts_eigs=opts_eigs, energy_tol=1e-10, Schmidt_tol=1e-10):
        if out.sweeps == 2:
            method.update_('1site')
        assert out.method == ('2site' if out.sweeps <= 2 else '1site')
    #
    # a single site has no bonds for Schmidt values or truncation
    I = mps.product_mpo(ops.I(), N=1)
    H = mps.generate_mpo(I, [mps.Hterm(-1, [0], [ops.z()])])
    psi = mps.random_mps(I, n=0, D_total=1)  # sector with Sz = 1/2
    out = mps.dmrg_(psi, H, method='1site', Schmidt_tol=1e-8, max_sweeps=2)
    assert abs(out.energy + 1) < 1e-10 and out.max_dSchmidt == 0
    out = mps.dmrg_(psi, H, method='2site', Schmidt_tol=1e-8, max_sweeps=2, opts_svd=opts_svd)
    assert out.max_dSchmidt == 0 and out.max_discarded_weight == 0


def test_dmrg_raise(config_kwargs):
    ops = yastn.operators.Spin12(sym='dense', **config_kwargs)
    I = mps.product_mpo(ops.I(), N=7)
    H = mps.random_mpo(I, D_total=5)
    psi = mps.random_mpo(I, D_total=4)

    with pytest.raises(yastn.YastnError):
        mps.dmrg_(psi, H, method='1site', Schmidt_tol=-1)
        #  DMRG: Schmidt_tol has to be positive or None.
    with pytest.raises(yastn.YastnError):
        mps.dmrg_(psi, H, method='1site', energy_tol=-1)
        # DMRG: energy_tol has to be positive or None.
    with pytest.raises(yastn.YastnError):
        mps.dmrg_(psi, H, method='one-site')
        # DMRG: dmrg method one-site not recognized.
    with pytest.raises(yastn.YastnError):
        mps.dmrg_(psi, H, method='2site')
        # DMRG: provide opts_svd for 2site method.
    with pytest.raises(yastn.YastnError, match="Env: Env_project works only for MPS"):
        mps.dmrg_(psi, H, method='1site', project=[mps.random_mpo(I, D_total=2)])
    with pytest.raises(yastn.YastnError, match="DMRG: max_sweeps has to be a positive integer"):
        mps.dmrg_(psi, H, method='1site', max_sweeps=0)
    #
    # yastn.Method updated in between sweeps is validated before each sweep
    H = mps.generate_mpo(I, [mps.Hterm(-1, [n, n + 1], [ops.z(), ops.z()]) for n in range(6)])
    for new, msg in [('2site', "DMRG: provide opts_svd for 2site method"),
                     ('one-site', "DMRG: dmrg method one-site not recognized")]:
        phi = mps.random_mps(I, D_total=4)
        method = yastn.Method('1site')
        gen = mps.dmrg_(phi, H, method=method, max_sweeps=3, iterator=True)
        assert next(gen).method == '1site'
        method.update_(new)
        with pytest.raises(yastn.YastnError, match=msg):
            next(gen)


@pytest.mark.parametrize("method", ['1site', '2site'])
def test_dmrg_normalization(config_kwargs, method, tol=1e-10):
    """ Energy and the output state are normalized, also for psi with a norm different from 1 and with truncation. """
    ops = yastn.operators.Spin12(sym='Z2', **config_kwargs)
    I, _, H = ising_transverse(ops, N=6, g=0.5)
    for D_total in (2, 8):
        psi = 3 * mps.random_mps(I, n=0, D_total=8).canonize_(to='first')  # canonical, with the norm in psi.factor
        E0 = mps.measure_mpo(psi, H, psi).item() / 9
        for out in mps.dmrg_(psi, H, method=method, max_sweeps=2, iterator=True, opts_svd={'D_total': D_total}):
            assert abs(psi.norm() - 1) < tol
            assert abs(out.energy - mps.measure_mpo(psi, H, psi).item()) < tol
            assert abs(out.denergy - abs(out.energy - E0)) < tol
            E0 = out.energy


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
