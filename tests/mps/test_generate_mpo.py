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
import pytest
import numpy as np
import yastn
import yastn.tn.mps as mps


def mpo_hopping_Hterm(config_kwargs, sym='U1', J=[[1, 1, 1], [0, 1, 1], [0, 0, 1]]):
    """
    Fermionic hopping Hamiltonian on N sites with hoppings at arbitrary range.

    The upper triangular part of N x N matrix J defines hopping amplitudes,
    and the diagonal defines on-site chemical potentials.
    """
    ops = yastn.operators.SpinlessFermions(sym=sym, **config_kwargs)
    c, cp, occ = ops.c(), ops.cp(), ops.n()
    #
    Hterms = []  # list of Hterm(amplitude, positions, operators)
    #
    # Each Hterm corresponds to a single product of local operators.
    # Hamiltonian is a sum of such products.
    #
    N = len(J)
    #
    # chemical potential on site n
    #
    for n in range(N):
        if abs(J[n][n]) > 0:
            Hterms.append(mps.Hterm(amplitude=J[n][n],
                                    positions=n,
                                    operators=occ))
    #
    # hopping term between sites m and n
    for m in range(N):
        for n in range(m + 1, N):
            if abs(J[m][n]) > 0:
                Hterms.append(mps.Hterm(amplitude=J[m][n],
                                        positions=(m, n),
                                        operators=(cp, c)))
                Hterms.append(mps.Hterm(amplitude=np.conj(J[m][n]),
                                        positions=(n, m),
                                        operators=(cp, c)))
    #
    # We need an identity MPO operator.
    #
    I = mps.product_mpo(ops.I(), N)
    #
    # Generate MPO for Hterms
    #
    H = mps.generate_mpo(I, Hterms)
    #
    return H


def test_mpo_hopping_Hterm(config_kwargs, tol=1e-12):
    """ test example generating mpo using Hterm """
    N = 10
    J = np.triu(np.random.rand(N, N))
    #
    # we make it hermitian
    J += np.tril(J.T, -1).conj()

    for sym, n in [('Z2', (0,)), ('U1', (N // 2,))]:
        H = mpo_hopping_Hterm(config_kwargs, sym, J)
        ops = yastn.operators.SpinlessFermions(sym=sym, **config_kwargs)
        I = mps.product_mpo(ops.I(), N)
        psi = mps.random_mps(I, D_total=16, n=n).canonize_(to='last').canonize_(to='first')

        E1 = mps.vdot(psi, H, psi)

        cp, c = ops.cp(), ops.c()
        ecpc = mps.measure_2site(psi, cp, c, psi, bonds='a')
        assert len(ecpc) == N * N
        E2 = sum(J[n1, n2] * v for (n1, n2), v in ecpc.items())

        assert pytest.approx(E1.item(), rel=tol) == E2.item()

        eccp = mps.measure_2site(psi, c, cp, psi, bonds="<")  # defaulf bonds
        assert all(abs(eccp[k].conj() + ecpc[k]) < tol for k in eccp)
        assert len(eccp) == N * (N - 1) / 2


def test_generate_mpo_basic(config_kwargs):
    """ test generate_mpo on simple fermionic examples """
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)

    I1 = mps.product_mpo(ops.I(), N=4)  # identity as single operator
    I2 = mps.generate_mpo([ops.I(), ops.I()], N=4)  # no terms provided; identity as a list
    I3 = mps.generate_mpo([ops.I(), ops.I(), ops.I(), ops.I()], terms=[])  # empty terms; identity as a list; N not provided
    I4 = mps.generate_mpo(ops.I(), terms=[mps.Hterm(amplitude=4)], N=4)  # single term with no operators
    # single term with no operators
    I5 = mps.generate_mpo([ops.I(), ops.I(), ops.I(), ops.I()], terms=[mps.Hterm(amplitude=4)])

    assert (I1 - I2).norm() < 1e-12
    assert (I1 - I3).norm() < 1e-12
    assert (4 * I1 - I4).norm() < 1e-12
    assert (4 * I1 - I5).norm() < 1e-12

    # local operators and state for testing
    c, cp, n = ops.c(), ops.cp(), ops.n()
    v0, v1 = ops.vec_n(0), ops.vec_n(1)
    v1101 = mps.product_mps([v1, v1, v0, v1])
    v0111 = mps.product_mps([v0, v1, v1, v1])
    psi = v0111 + v1101

    # test product operator with fermionic anticommutation relations
    Hterms1 = [mps.Hterm(1., positions=[0, 3, 2], operators=[cp, n, c])]
    O1 = mps.generate_mpo(ops.I(), Hterms1, N=4)
    Hterms2 = [mps.Hterm(1., positions=[2, 3, 0, 3], operators=[c, cp, cp, c])]
    O2 = mps.generate_mpo(I1, Hterms2)
    assert abs(O1.norm() - 2 ** 0.5) < 1e-12
    assert abs(O2.norm() - 2 ** 0.5) < 1e-12
    assert (O1 - O2).norm() < 1e-12
    assert abs(mps.vdot(psi, O1, psi) + 1) < 1e-12

    # two identical terms
    O12 = mps.generate_mpo(ops.I(), Hterms1 + Hterms2, N=4)
    assert (2 * O1 - O12).norm() < 1e-12
    O12 = mps.generate_mpo(ops.I(), Hterms1 + Hterms1, N=4)
    assert (2 * O1 - O12).norm() < 1e-12

    # make O hetmitian
    Hterms = [mps.Hterm(1., positions=[2, 3, 0, 3], operators=[c, cp, cp, c]),
              mps.Hterm(1., positions=[0, 3, 2, 3], operators=[c, cp, cp, c])]
    O = mps.generate_mpo(I1, Hterms)
    assert abs(mps.vdot(psi, O, psi) + 2) < 1e-12
    psir = mps.random_mps(I1, n=2, D_total=16, dtype='complex128')
    tmp = mps.vdot(psir, O, psir).item()
    assert abs(tmp.imag) < 1e-12  # expectation value is real for hermitian O

    # more terms changing particle number
    v1100 = mps.product_mps([v1, v1, v0, v0])
    v1001 = mps.product_mps([v1, v0, v0, v1])
    v0110 = mps.product_mps([v0, v1, v1, v0])
    psi2 = v1100 - v1001 - 1j * v0110
    # psi = v0111 + v1101
    Hterms = [mps.Hterm(1., positions=[2, 0, 1], operators=[c, cp, c]),  # 0111 + 1101 -> 0011 - 1001 -> 1011 -> -1001
              mps.Hterm(1j, positions=[0, 2, 3], operators=[cp, c, c]),  # 0111 + 1101 -> 0110 + 1100 -> -0100 -> -1100
              mps.Hterm(1, positions=[2, 3, 2], operators=[cp, c, c])]  # 0111 + 1101 -> -0101 -> 0100 -> -0110

    O23 = mps.generate_mpo(I1, Hterms)
    assert abs(mps.vdot(psi2, O23, psi) - 1 + 2j) < 1e-12


def test_generate_mpo_raise(config_kwargs):
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    I = mps.product_mpo(ops.I(), N=7)

    with pytest.raises(yastn.YastnError,
                       match="Hterm: positions should be in"):
        Hterms = [mps.Hterm(1., positions=[7], operators=[ops.sz()])]
        mps.generate_mpo(I, Hterms)

    with pytest.raises(yastn.YastnError,
                       match="Hterm: numbers of provided positions and operators"):
        Hterms = [mps.Hterm(1., positions=[2], operators=[ops.sz(), ops.sz()])]
        mps.generate_mpo(I, Hterms)

    with pytest.raises(yastn.YastnError,
                       match="Hterm: operator should be a Tensor with ndim=2"):
        Hterms = [mps.Hterm(1., positions=[2], operators=[ops.sz().conj()])]
        mps.generate_mpo(I, Hterms)

    with pytest.raises(yastn.YastnError,
                       match="generate_mpo: .*same total charge"):
        Hterms = [mps.Hterm(1., positions=[3], operators=[ops.sp()]),
                  mps.Hterm(1., positions=[3], operators=[ops.sm()])]
        mps.generate_mpo(I, Hterms)

    with pytest.raises(yastn.YastnError,
                       match="generate_mpo: .*same total charge"):  # also if one of the terms vanishes
        Hterms = [mps.Hterm(1., positions=[3, 3], operators=[ops.sp(), ops.sp()]),
                  mps.Hterm(1., positions=[3], operators=[ops.sz()])]
        mps.generate_mpo(I, Hterms)

    with pytest.raises(yastn.YastnError,
                       match="generate_mpo: triangular=True requires .*zero total charge"):
        Hterms = [mps.Hterm(1., positions=[3], operators=[ops.sp()])]
        mps.generate_mpo(I, Hterms, triangular=True)

    with pytest.raises(yastn.YastnError,
                       match="generate_mpo: triangular=True requires D_total"):
        Hterms = [mps.Hterm(1., positions=[3], operators=[ops.sz()])]
        mps.generate_mpo(I, Hterms, opts_svd={'D_total': 1}, triangular=True)


def test_generate_mpo_vs_fkron(config_kwargs):
    """ generate_mpo of a product of fermionic operators agrees with yastn.fkron. """
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    #
    cp, c, I = ops.cp(), ops.c(), ops.I()
    #
    O = mps.generate_mpo(I, [mps.Hterm(1., positions=[3, 1, 0, 2], operators=[cp, cp, c, c])], N=4)
    P = yastn.fkron(cp, cp, c, c, sites=(3, 1, 0, 2))
    Q = yastn.fkron(c, cp, c, cp, application_order=(2, 0, 1, 3))
    assert (O.to_tensor() - P).norm() < 1e-12
    assert (O.to_tensor() - Q).norm() < 1e-12
    #
    O = mps.generate_mpo(I, [mps.Hterm(1., positions=[1, 3, 0], operators=[cp, c, c])], N=4)
    P = yastn.fkron(cp, I, c, c, sites=(1, 2, 3, 0))
    Q = yastn.fkron(c, cp, I, c, application_order=(2, 0, 3, 1))
    assert (O.to_tensor() - P).norm() < 1e-12
    assert (O.to_tensor() - Q).norm() < 1e-12


def test_generate_mpo_complex_operator(config_kwargs):
    """ complex operators with real amplitudes give a complex MPO """
    ops = yastn.operators.Spin12(sym='dense', **config_kwargs)
    H = ops.z() + 0.4 * ops.y()  # complex Hermitian operator
    I = mps.product_mpo(ops.I(), N=3)

    for terms in ([mps.Hterm(1.0, [1], [H])],  # single term
                  [mps.Hterm(1.0, [n], [H]) for n in range(3)] + [mps.Hterm(0.5, [0, 2], [H, H])]):
        O = mps.generate_mpo(I, terms)
        ref_terms = [mps.Hterm(term.amplitude + 0j, term.positions, term.operators) for term in terms]
        Oref = mps.generate_mpo(I, ref_terms)
        assert O.to_tensor().yastn_dtype == 'complex128'
        assert (O.to_tensor() - Oref.to_tensor()).norm() < 1e-12

    # all real stays real
    O = mps.generate_mpo(I, [mps.Hterm(1.0, [n], [ops.z()]) for n in range(3)])
    assert all(O[n].yastn_dtype == 'float64' for n in O.sweep())

    # numpy complex amplitude
    O = mps.generate_mpo(I, [mps.Hterm(np.complex64(1j), [n], [ops.z()]) for n in range(3)])
    assert all(O[n].yastn_dtype == 'complex128' for n in O.sweep())
    Oref = mps.generate_mpo(I, [mps.Hterm(1j, [n], [ops.z()]) for n in range(3)])
    assert (O - Oref).norm() < 1e-6


def sum_of_mpos(I, terms, N):
    """ Reference for generate_mpo: a sum of product MPOs for individual terms. """
    return mps.add(*[mps.generate_mpo(I, [term], N=N) for term in terms])


def random_terms(patterns, M, N):
    """ M terms with random amplitudes, positions, and operators selected from patterns. Positions can repeat. """
    terms = []
    for ind in np.random.randint(len(patterns), size=M):
        ops = patterns[ind]
        terms.append(mps.Hterm(np.random.normal(), np.random.randint(N, size=len(ops)).tolist(), ops))
    return terms


def check_triangular(H):
    """ H has exactly the form [1 C D; 0 A B; 0 0 1], with identities at index 0 and -1 in the sector of zero charge. """
    zero = H.config.sym.zero()
    k = len(zero)
    for n in H.sweep():
        for ts in H[n].get_blocks_charge():
            tl, tp, tr, tq = [ts[i * k: (i + 1) * k] for i in range(4)]
            block = H.config.backend.to_numpy(H[n][ts])
            identity = np.eye(block.shape[1]) if tp == tq else 0
            if n > H.first and tl == zero:  # row of the last state
                if tr == zero:
                    assert np.all(block[-1, :, -1, :] == identity)
                    assert np.all(block[-1, :, :-1, :] == 0)
                else:
                    assert np.all(block[-1] == 0)
            if n < H.last and tr == zero:  # column of the first state
                if tl == zero:
                    assert np.all(block[0, :, 0, :] == identity)
                    assert np.all(block[1:, :, 0, :] == 0)
                else:
                    assert np.all(block[:, :, 0, :] == 0)
    assert all(D >= 2 for D in H.get_bond_dimensions()[1:-1])
    assert all(H[n].get_legs(axes=i).tD[zero] >= 2 for n in H.sweep() for i, edge in ((0, H.first), (2, H.last)) if n != edge)


def check_vs_sum(I, terms, N, tol=1e-12, triangular=False):
    """ generate MPO and compare it with the sum of MPOs for individual terms """
    H = mps.generate_mpo(I, terms, N=N, triangular=triangular)
    if triangular:
        check_triangular(H)
    assert all(H[n].get_legs(axes=2) == H[n + 1].get_legs(axes=0).conj() for n in range(N - 1))
    assert (H - sum_of_mpos(I, terms, N)).norm() < tol * sum(abs(term.amplitude) for term in terms) * 2 ** (N / 2)
    return H


@pytest.mark.parametrize("triangular", [False, True])
@pytest.mark.parametrize("sym", ['U1', 'Z2', 'dense'])
def test_generate_mpo_random_terms(config_kwargs, sym, triangular):
    """ sums of many terms agree with sums of product MPOs """
    if sym == 'dense':
        ops = yastn.operators.Spin12(sym='dense', **config_kwargs)
        I, x, y, z = ops.I(), ops.x(), ops.y(), ops.z()
        sets_of_patterns = [[(), (z,), (y,), (I,), (x, x), (x, y), (I, z), (z, x, z)]]
    else:
        ops = yastn.operators.SpinlessFermions(sym=sym, **config_kwargs)
        I, c, cp, n = ops.I(), ops.c(), ops.cp(), ops.n()
        sets_of_patterns = [[(), (n,), (I,), (cp, c), (c, cp), (n, n), (I, n), (cp, n, c), (cp, cp, c, c)]]
        if not triangular:  # operators that change the charge
            sets_of_patterns.append([(cp,), (cp, n), (n, cp), (cp, cp, c), (c, I, cp, cp)])

    for patterns in sets_of_patterns:
        for N, M in [(1, 1), (1, 4), (2, 1), (2, 10), (5, 3), (5, 40)]:
            terms = random_terms(patterns, M, N)
            check_vs_sum(I, terms, N, triangular=triangular)
            terms = [term._replace(amplitude=term.amplitude * (1 + 1j * i)) for i, term in enumerate(terms)]
            check_vs_sum(I, terms, N, triangular=triangular)


@pytest.mark.parametrize("triangular", [False, True])
def test_generate_mpo_other_spaces(config_kwargs, triangular):
    """ symmetry with one of the charges fermionic, and sites with different local spaces """
    N = 5
    ops = yastn.operators.SpinfulFermions(sym='U1xU1', **config_kwargs)
    config = ops.config._replace(fermionic=(False, True))
    cu, cpu, cd, cpd, I = [op._replace(config=config) for op in (ops.c('u'), ops.cp('u'), ops.c('d'), ops.cp('d'), ops.I())]
    terms = random_terms([(cpu, cu), (cpd, cd), (cpu, cpd, cd, cu), (cu, cpu)], 30, N)
    check_vs_sum(I, terms, N, triangular=triangular)

    # alternating sites with spin-1/2 and spin-1; identity provided as a list and as an MPO
    s12 = yastn.operators.Spin12(sym='U1', **config_kwargs)
    s1 = yastn.operators.Spin1(sym='U1', **config_kwargs)
    Is, sz, sp, sm = [(getattr(s12, name)(), getattr(s1, name)()) for name in ('I', 'sz', 'sp', 'sm')]
    terms = [mps.Hterm(np.random.normal(), [i, j], [sz[i % 2], sz[j % 2]]) for i in range(N) for j in range(N)]
    terms += [mps.Hterm(np.random.normal(), [i, j], [sp[i % 2], sm[j % 2]]) for i in range(N) for j in range(i % 2, N, 2)]
    terms += [mps.Hterm(np.random.normal(), [i], [Is[i % 2]]) for i in range(N)]
    H = check_vs_sum(mps.product_mpo(Is, N), terms, N, triangular=triangular)
    assert (H - mps.generate_mpo(Is, terms, N=N, triangular=triangular)).norm() < 1e-12 * H.norm()


def test_generate_mpo_bond_dimension(config_kwargs):
    """ For a quadratic form, bond dimensions follow from ranks of off-diagonal blocks of its matrix. """
    N, rank = 12, 2
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    full = np.random.normal(size=(N, N))
    low = np.random.normal(size=(N, rank)) @ np.random.normal(size=(rank, N))
    for A in (full, low):
        terms = [mps.Hterm(A[i, j], [i, j], [ops.cp(), ops.c()]) for i in range(N) for j in range(N)]
        H = mps.generate_mpo(ops.I(), terms, N=N)
        Ds = [np.linalg.matrix_rank(A[:n, n:]) + np.linalg.matrix_rank(A[n:, :n]) + 2 for n in range(1, N)]
        assert H.get_bond_dimensions() == (1, *Ds, 1)

    # a term that is the same as the remainder of another one: (n_0 + 1) n_3
    H = check_vs_sum(ops.I(), [mps.Hterm(1., [0, 3], [ops.n(), ops.n()]), mps.Hterm(1., [3], [ops.n()])], N=5)
    assert H.get_bond_dimensions() == (1, 1, 1, 1, 1, 1)


def test_generate_mpo_truncation(config_kwargs):
    """ truncation which removes all states with some charge """
    N = 6
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    I, c, cp, n = ops.I(), ops.c(), ops.cp(), ops.n()
    hopping = [mps.Hterm(1., pos, [cp, c]) for i in range(N - 1) for pos in ([i, i + 1], [i + 1, i])]
    density = [mps.Hterm(1., [0, 3], [n, n])]
    H0 = sum_of_mpos(I, hopping, N)

    # weak term which is below the tolerance
    H = mps.generate_mpo(I, hopping + [mps.Hterm(1e-8, [0, 3], [n, n])], N=N, opts_svd={'tol': 1e-6})
    assert max(H.get_bond_dimensions()) == 4
    assert (H - H0).norm() < 1e-6 * H0.norm()
    H = mps.generate_mpo(I, hopping + [mps.Hterm(1e-100, [0, 3], [n, n])], N=N)
    assert (H - H0).norm() < 1e-12 * H0.norm()

    # sector with zero charge is truncated first
    H = mps.generate_mpo(I, hopping + density, N=N, opts_svd={'D_block': {(0,): 0, (1,): 4, (-1,): 4}})
    assert H.norm() < 1e-12
    for D_total in (1, 2, 3, 5):
        H = mps.generate_mpo(I, hopping + density, N=N, opts_svd={'D_total': D_total})
        assert max(H.get_bond_dimensions()) <= D_total
    H1 = sum_of_mpos(I, hopping + density, N)
    assert (H - H1).norm() < 1e-12 * H1.norm()


def test_generate_mpo_vanishing_terms(config_kwargs):
    """ terms that vanish or cancel out """
    N = 4
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    I, c, cp, n = ops.I(), ops.c(), ops.cp(), ops.n()
    zero = mps.Hterm(1., [1, 1, 1, 1], [cp, cp, c, c])  # cp @ cp = 0
    term0, term1 = mps.Hterm(1., [0, 1, 1, 0], [cp, cp, c, c]), mps.Hterm(1., [0], [n])
    minus0 = term0._replace(amplitude=-1.)

    Href = sum_of_mpos(I, [term0, term1], N)
    for terms in ([term0, zero, term1], [zero, term0, term1],
                  [term0, term1, term1, minus0, term0, zero, term1._replace(amplitude=-1)]):
        H = mps.generate_mpo(I, terms, N=N)
        assert (H - Href).norm() < 1e-12

    # all vanish, cancel out, have zero amplitudes, or zero operators
    for terms in ([zero], [zero, zero], [term0, minus0], [term0, term1, term1._replace(amplitude=-1), minus0],
                  [mps.Hterm(0., [0], [n]), mps.Hterm(0., [1], [n])],
                  [mps.Hterm(1., [0], [0 * n]), mps.Hterm(1., [2], [0 * n])]):
        H = mps.generate_mpo(I, terms, N=N)
        assert H.get_bond_dimensions() == (1,) * (N + 1)
        assert H.norm() < 1e-12
        assert (Href + H - Href).norm() < 1e-12
        psi = mps.random_mps(mps.product_mpo(I, N), n=2, D_total=4)
        assert abs(mps.vdot(psi, H, psi)) < 1e-12


def test_generate_mpo_triangular_truncation(config_kwargs):
    """ truncation does not change identities and zeros in the triangular form """
    N = 5
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    I, c, cp, n = ops.I(), ops.c(), ops.cp(), ops.n()
    terms = random_terms([(), (n,), (cp, c), (n, n), (cp, n, c), (cp, cp, c, c)], 40, N)
    for opts_svd in ({'tol': 1e-2}, {'tol': 0.5}, {'tol': 2}, {'D_total': 2}, {'D_total': 4, 'tol': 1e-12}, {'D_block': 1}):
        opts = dict(opts_svd)
        H = mps.generate_mpo(I, terms, opts_svd=opts, N=N, triangular=True)
        check_triangular(H)
        assert max(H.get_bond_dimensions()) <= opts_svd.get('D_total', np.inf)
        assert opts == opts_svd  # input is not modified

    # truncation that removes a whole sector, or all terms that cross the bonds
    hopping = [mps.Hterm(1., pos, [cp, c]) for i in range(N - 1) for pos in ([i, i + 1], [i + 1, i])]
    density = [mps.Hterm(1., [i], [n]) for i in range(N)]
    terms = hopping + density + [mps.Hterm(1e-8, [0, 3], [n, n])]
    for opts_svd, kept in (({'tol': 1e-6}, hopping + density), ({'D_total': 2}, density), ({'D_block': 0}, density),
                           ({'D_block': {(0,): 0, (1,): 4, (-1,): 4}}, hopping + density)):
        H = mps.generate_mpo(I, terms, N=N, opts_svd=opts_svd, triangular=True)
        check_triangular(H)
        Href = sum_of_mpos(I, kept, N)
        assert (H - Href).norm() < 1e-7 * Href.norm()


def test_generate_mpo_triangular_special_cases(config_kwargs):
    N = 4
    ops = yastn.operators.Spin12(sym='dense', **config_kwargs)
    I, x, z = ops.I(), ops.x(), ops.z()
    XX = [mps.Hterm(1., [i, i + 1], [x, x]) for i in range(N - 1)]
    X = [mps.Hterm(0.5, [i], [x]) for i in range(N)]
    Z = [mps.Hterm(1., [i], [z]) for i in range(N)]

    # the smallest MPO has no place for both identities at the first and the last bond
    assert check_vs_sum(I, XX + X, N).get_bond_dimensions() == (1, 2, 3, 2, 1)
    assert check_vs_sum(I, XX + X, N, triangular=True).get_bond_dimensions() == (1, 3, 3, 3, 1)

    # no terms, and an identity
    for terms in (None, [], [mps.Hterm()], [mps.Hterm(1., [2], [I])]):
        H = mps.generate_mpo(I, terms, N=N, triangular=True)
        check_triangular(H)
        assert H.get_bond_dimensions() == (1, 2, 2, 2, 1)
        assert (H - mps.product_mpo(I, N)).norm() < 1e-12

    # terms that cancel out up to rounding errors do not increase the bond dimension
    cancel = [mps.Hterm(amp, [0, 2], [x, x]) for amp in (0.1, 0.2, -0.3)]
    assert check_vs_sum(I, Z + cancel, N, triangular=True).get_bond_dimensions() == (1, 2, 2, 2, 1)

    # all terms vanish, cancel out, have zero amplitudes, or zero operators
    for terms in ([mps.Hterm(1., [0, 0], [ops.sp(), ops.sp()])], [XX[0], XX[0]._replace(amplitude=-1.)],
                  [mps.Hterm(0., [0], [x])], [mps.Hterm(1., [0, 2], [0 * x, x])]):
        H = mps.generate_mpo(I, terms, N=N, triangular=True)
        check_triangular(H)
        assert H.get_bond_dimensions() == (1, 2, 2, 2, 1)
        assert H.norm() < 1e-12


def mpo_first_order_exp(H, I, dt):
    """
    MPO approximating exp(dt * H) to the first order in dt, with the error per site independent of the system size.

    H is an MPO from mps.generate_mpo(I, terms, triangular=True), with blocks [1 C D; 0 A B; 0 0 1].
    The resulting MPO has blocks [1 + dt * D, C; dt * B, A]. I is a local identity operator.

    This is the W^I construction of M. P. Zaletel, R. S. K. Mong, C. Karrasch, J. E. Moore, and F. Pollmann,
    Phys. Rev. B 91, 165112 (2015).
    """
    zero = H.config.sym.zero()
    W = H.shallow_copy()
    for n in H.sweep(to='last', dl=1):
        # the last state (index -1) is redirected to the first one (index 0), with a factor dt
        leg = H[n].get_legs(axes=2)
        R = yastn.eye(H.config, legs=[leg.conj(), leg], isdiag=False)
        R[zero + zero][-1, -1] = 0
        R[zero + zero][-1, 0] = dt
        W[n] = yastn.ncon([H[n], R], [[-0, -1, 1, -3], [1, -2]])
    # the last tensor is the last column of H; here, it should be the first column of the new MPO
    R = yastn.zeros(H.config, legs=[H[H.last].get_legs(axes=0), H[H.last].get_legs(axes=2)])
    R[zero + zero][0, 0] = 1
    W[H.last] = dt * H[H.last] + yastn.ncon([R, I], [[-0, -2], [-1, -3]])
    return W


def test_generate_mpo_triangular_first_order_exp(config_kwargs):
    """ MPO for time evolution from blocks of a triangular MPO """
    N = 6
    terms = []
    spins = yastn.operators.Spin12(sym='U1', **config_kwargs)
    for i in range(N - 1):
        terms.append(mps.Hterm(0.7, [i, i + 1], [spins.sz(), spins.sz()]))
        terms.append(mps.Hterm(0.5, [i, i + 1], [spins.sp(), spins.sm()]))
        terms.append(mps.Hterm(0.5, [i, i + 1], [spins.sm(), spins.sp()]))
    terms += [mps.Hterm(0.3 * (i + 1), [i], [spins.sz()]) for i in range(N)]

    fermions = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    c, cp, n = fermions.c(), fermions.cp(), fermions.n()
    terms_f = [mps.Hterm(1 / abs(i - j), [i, j], [cp, c]) for i in range(N) for j in range(N) if i != j]
    terms_f += [mps.Hterm(1 / (i - j) ** 2, [i, j], [n, n]) for i in range(N) for j in range(i)]

    for I, terms in ((spins.I(), terms), (fermions.I(), terms_f)):
        H = mps.generate_mpo(I, terms, N=N, triangular=True)
        E, V = np.linalg.eigh(H.to_matrix().to_numpy())
        errors = []
        for dt in (0.01, 0.005):
            W = mpo_first_order_exp(H, I, dt)
            errors.append(np.linalg.norm(W.to_matrix().to_numpy() - (V * np.exp(dt * E)) @ V.T.conj()))
        assert 3.7 < errors[0] / errors[1] < 4.3  # proportional to dt ** 2


def test_generate_mpo_input_types(config_kwargs):
    """ iterators with temporary operators, and amplitudes that are numpy scalars """
    N = 6
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    I, n = ops.I(), ops.n()
    Href = mps.generate_mpo(I, [mps.Hterm(i + 1., [i], [n]) for i in range(N)], N=N)
    H = mps.generate_mpo(I, (mps.Hterm(1., i, (i + 1) * ops.n()) for i in range(N)), N=N)
    assert (H - Href).norm() < 1e-12 * Href.norm()
    assert (mps.generate_mpo(I, iter([]), N=N) - mps.product_mpo(I, N)).norm() < 1e-12

    for amplitude in (1 + 2j, np.complex64(1 + 2j), np.complex128(1 + 2j)):
        for M in (1, 2):  # a single term is a product MPO
            H = mps.generate_mpo(I, [mps.Hterm(amplitude, [i], [n]) for i in range(M)], N=N)
            psi = mps.product_mps(ops.vec_n(1), N)
            assert abs(mps.vdot(psi, H, psi) - (1 + 2j) * M) < 1e-5

    ops = yastn.operators.SpinlessFermions(sym='U1', **{**config_kwargs, 'default_dtype': 'float32'})
    terms = random_terms([(ops.cp(), ops.c()), (ops.n(),)], 20, N)
    H = check_vs_sum(ops.I(), terms, N, tol=1e-5)
    assert all(H[i].yastn_dtype == 'float32' for i in H.sweep())


def test_generate_mpo_autograd(config_kwargs):
    """ gradients with respect to parameters of operators """
    if 'torch' not in config_kwargs['backend']:
        pytest.skip("requires autograd")
    import torch
    N = 5
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    psi = mps.random_mps(mps.product_mpo(ops.I(), N), n=2, D_total=8)
    x = torch.tensor([0.7, 1.1, 0.9], dtype=torch.float64, device=psi[0].device, requires_grad=True)
    for A in (np.random.normal(size=(N, N)), np.ones((N, N))):  # the latter gives degenerate singular values
        def energy(x, generate):
            c, cp, n = x[0] * ops.c(), x[1] * ops.cp(), x[2] * ops.n()
            terms = [mps.Hterm(A[i, j], [i, j], [cp, c]) for i in range(N) for j in range(N)]
            terms += [mps.Hterm(0.3 * (i + 1), [i, i + 2], [n, n]) for i in range(N - 2)]
            return mps.vdot(psi, generate(ops.I(), terms, N), psi)

        grad_ref, = torch.autograd.grad(energy(x, sum_of_mpos), x)
        for triangular in (False, True):
            generate = lambda I, terms, N: mps.generate_mpo(I, terms, N=N, triangular=triangular)
            grad, = torch.autograd.grad(energy(x, generate), x)
            # regularization in the backward of SVD gives errors that grow for close singular values
            assert (grad - grad_ref).norm() < 1e-6 * grad_ref.norm()

    # operators with equal elements, but multiplied by different parameters
    I, n = ops.I(), ops.n()
    psi = mps.product_mps(ops.vec_n(1), N)
    for op in (n, I):
        for triangular in (False, True):
            x = torch.ones(N, dtype=torch.float64, device=psi[0].device, requires_grad=True)
            H = mps.generate_mpo(I, [mps.Hterm(1., [i], [x[i] * op]) for i in range(N)], N=N, triangular=triangular)
            grad, = torch.autograd.grad(mps.vdot(psi, H, psi), x)
            assert (grad - 1).norm() < 1e-12

    # amplitude that requires gradient: it is propagated for a single term; otherwise only the value is used
    x = torch.tensor(0.7, dtype=torch.float64, device=psi[0].device, requires_grad=True)
    grad, = torch.autograd.grad(mps.vdot(psi, mps.generate_mpo(I, [mps.Hterm(x, [1], [n])], N=N), psi), x)
    assert abs(grad - 1) < 1e-12
    for triangular in (False, True):
        H = mps.generate_mpo(I, [mps.Hterm(x, [i], [n]) for i in range(N)], N=N, triangular=triangular)
        assert abs(mps.vdot(psi, H, psi) - 0.7 * N) < 1e-12


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
