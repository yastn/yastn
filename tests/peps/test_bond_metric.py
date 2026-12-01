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
""" Test bond_metric for various environments. """
import pytest
import yastn
import yastn.tn.fpeps as fpeps


def test_spinless_infinite_approx(config_kwargs):
    """ Simulate purification of free fermions in an infinite system.s """
    geometry = fpeps.SquareLattice(dims=(2, 3), boundary='infinite')

    t, beta = 1, 0.6  # chemical potential
    D = 4
    dbeta = 0.1

    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    I, c, cdag = ops.I(), ops.c(), ops.cp()
    g_hop = fpeps.gates.gate_nn_hopping(t, dbeta / 2, I, c, cdag)  # nn gate for 2D fermi sea
    gates = fpeps.gates.distribute(geometry, gates_nn=g_hop)

    psi = fpeps.product_peps(geometry, I) # initialized at infinite temperature
    env = fpeps.EnvBP(psi, which='BP')

    opts_svd = {"D_total": D , 'tol_block': 1e-15}
    steps = round((beta / 2) / dbeta)
    dbeta = (beta / 2) / steps

    for step in range(steps):
        print(f"beta = {(step + 1) * dbeta:0.3f}" )
        fpeps.evolution_step_(env, gates, opts_svd=opts_svd)

    opts_svd = {"D_total": 2 * D, 'tol_block': 1e-15}

    env_NTU = fpeps.EnvNTU(psi, which='NN')

    env_MPS = fpeps.EnvApproximate(psi,
                                   which='43+',
                                   opts_svd=opts_svd,
                                   update_sweeps=1)

    env_CTM = fpeps.EnvCTM(psi, init='eye')
    info = env_CTM.iterate_(opts_svd=opts_svd, max_sweeps=20, corner_tol=1e-8)
    print(info)

    env_BP = fpeps.EnvBP(psi, which='NN+BP')
    info = env_BP.iterate_(max_sweeps=10, diff_tol=1e-10)
    print(info)
    #
    for s0, s1, dirn in [[(0, 0), (0, 1), 'h'], [(0, 1), (1, 1), 'v']]:
        QA, QB = psi[s0], psi[s1]

        Gs = {'FU': env_CTM.bond_metric(QA, QB, s0, s1, dirn).g}

        for k in ['NN', 'NN+', 'NN++', 'NNN', 'NNN+', 'NNN++', 'Ladder1', 'Ladder2', 'Ladder3', 'Ladder']:
            env_NTU.which = k
            assert env_NTU.which == k
            Gs[k] = env_NTU.bond_metric(QA, QB, s0, s1, dirn).g

        for k in ['43', '43+', '65', '65+', '87', '87+']:
            env_MPS.which = k
            assert env_MPS.which == k
            Gs[k] = env_MPS.bond_metric(QA, QB, s0, s1, dirn).g

        for k in ['NN+BP', 'NNN+BP', 'NNC+BP', 'Ladder+BP', 'Ladder1+BP', 'Ladder2+BP', 'Ladder3+BP', 'L4+BP']:
            env_BP.which = k
            assert env_BP.which == k
            Gs[k] = env_BP.bond_metric(QA, QB, s0, s1, dirn).g

        Gs = {k: v / v.norm() for k, v in Gs.items()}

        assert (Gs['NN'] - Gs['NN+']).norm() < 1e-2
        assert (Gs['NN+'] - Gs['NN++']).norm() < 1e-3
        assert (Gs['NN++'] - Gs['NNN++']).norm() < 1e-3
        assert (Gs['NNN'] - Gs['43']).norm() < 1e-5
        assert (Gs['NNN+'] - Gs['43+']).norm() < 1e-5
        assert (Gs['43'] - Gs['43+']).norm() < 1e-2
        assert (Gs['43+'] - Gs['65']).norm() < 1e-3
        assert (Gs['65'] - Gs['65+']).norm() < 1e-4
        assert (Gs['65+'] - Gs['87']).norm() < 1e-5
        assert (Gs['87'] - Gs['87+']).norm() < 1e-5
        assert (Gs['87+'] - Gs['FU']).norm() < 1e-5
        assert (Gs['NN+BP'] - Gs['FU']).norm() < 1e-3
        assert (Gs['NN+BP'] - Gs['NN+']).norm() < 1e-2
        assert (Gs['NNC+BP'] - Gs['NN+BP']).norm() < 1e-3
        assert (Gs['NNC+BP'] - Gs['NNN+BP']).norm() < 1e-3
        assert (Gs['NNN+BP'] - Gs['NNN+']).norm() < 1e-3
        assert (Gs['NN+BP'] - Gs['Ladder2+BP']).norm() < 1e-4
        assert (Gs['NN'] - Gs['Ladder2']).norm() < 1e-3
        assert (Gs['Ladder2'] - Gs['Ladder']).norm() < 1e-10
        assert (Gs['Ladder2+BP'] - Gs['Ladder+BP']).norm() < 1e-10
        assert (Gs['Ladder1'] - Gs['NN']).norm() < 1e-10
        assert (Gs['Ladder1+BP'] - Gs['NN+BP']).norm() < 1e-6
        assert (Gs['Ladder2'] - Gs['Ladder3']).norm() < 1e-4
        assert (Gs['Ladder2+BP'] - Gs['Ladder3+BP']).norm() < 1e-4
        assert (Gs['NN+BP'] - Gs['L4+BP']).norm() < 1e-3
        assert (Gs['FU'] - Gs['L4+BP']).norm() < 1e-3


    with pytest.raises(yastn.YastnError):
        fpeps.EnvApproximate(psi, which="some")
        # Type of EnvApprox which='some' not recognized.

    with pytest.raises(yastn.YastnError):
        fpeps.EnvBP(psi, which="some")
        # Type of EnvBP bond_metric which='some' not recognized.

    with pytest.raises(yastn.YastnError):
        fpeps.EnvNTU(psi, which="some")


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
