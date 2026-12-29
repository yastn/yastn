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
""" yastn.linalg.eigh() """
from itertools import product
import pytest
import yastn

tol = 1e-9  #pylint: disable=invalid-name


def test_eigh_block_lanczos_zero_block(config_kwargs):
    """Block Lanczos does not pass an all-zero sector to ARPACK."""
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(72, 72))
    a = yastn.rand(config=config_U1, legs=[leg.conj(), leg])
    a = a + a.transpose(axes=(1, 0)).conj()
    a.set_block(ts=(0, 0), val='zeros')

    S, U = yastn.eigh(a, axes=(0, 1), policy='block_lanczos', D_block=1)

    assert S.get_blocks_charge() == ((1, 1),)
    assert U.is_consistent()
    assert S.is_consistent()


@pytest.mark.parametrize('sym, ts', [('U1', (-1, 0, 1)), ('Z3', (0, 1, 2))])
def test_eigh_block_lanczos_dict_D_block(config_kwargs, sym, ts):
    """Charges in dict D_block refer to charges of S, for all signatures."""
    config = yastn.make_config(sym=sym, **config_kwargs)
    leg = yastn.Leg(config, s=1, t=ts, D=(8, 8, 8))
    D_block = {(t,): t + 2 for t in ts}  # a different limit for each charge
    for l, sU in product((leg, leg.conj()), (1, -1)):
        a = yastn.rand(config=config, legs=[l, l.conj()])
        a = a + a.transpose(axes=(1, 0)).conj()
        S0, _ = yastn.eigh(a, axes=(0, 1), sU=sU, which='LM')
        S, U = yastn.eigh(a, axes=(0, 1), sU=sU, which='LM', policy='block_lanczos', D_block=D_block)
        assert S.get_legs(axes=1).s == sU
        assert S.get_legs(axes=1).tD == D_block
        assert yastn.norm(a @ U - U @ S) < tol
        for t, D in D_block.items():
            assert abs(S[t + t] - S0[t + t][:D]).max() < tol


def eigh_combine(a, which='SR'):
    """ decompose and contracts Hermitian tensor using eigh decomposition """
    a2 = yastn.tensordot(a, a, axes=((0, 1), (0, 1)), conj=(0, 1))  # makes Hermitian matrix from a
    S, U = yastn.linalg.eigh(a2, axes=((0, 1), (2, 3)), which=which)
    US = yastn.tensordot(U, S, axes=(2, 0))
    USU = yastn.tensordot(US, U, axes=(2, 2), conj=(0, 1))
    assert yastn.norm(a2 - USU) < tol  # == 0.0
    assert U.is_consistent()
    assert S.is_consistent()

    # changes signature of new leg; and position of new leg
    S, U = yastn.eigh(a2, axes=((0, 1), (2, 3)), Uaxis=0, sU=-1, which=which)
    US = yastn.tensordot(S, U, axes=(0, 0))
    USU = yastn.tensordot(US, U, axes=(0, 0), conj=(0, 1))
    assert yastn.norm(a2 - USU) < tol  # == 0.0
    assert U.is_consistent()
    assert S.is_consistent()


@pytest.mark.parametrize("which", ['SR', 'LR', 'LM', 'SM'])
def test_eigh_basic(config_kwargs, which):
    """ test eigh decomposition for various symmetries """
    # dense
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    a = yastn.rand(config=config_dense, s=(-1, 1, -1, 1), D=[11, 12, 13, 21])
    eigh_combine(a, which=which)

    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4)),
            yastn.Leg(config_U1, s=-1, t=(-2, 0, 2), D=(5, 6, 7)),
            yastn.Leg(config_U1, s=1, t=(-2, -1, 0, 1, 2), D=(6, 5, 4, 3, 2)),
            yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))]
    a = yastn.rand(config=config_U1, n=1, legs=legs)
    eigh_combine(a, which=which)

    # Z2xU1
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    legs = [yastn.Leg(config_Z2xU1, s=-1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(2, 3, 4, 5)),
            yastn.Leg(config_Z2xU1, s=-1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(5, 4, 3, 2)),
            yastn.Leg(config_Z2xU1, s=1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(3, 4, 5, 6)),
            yastn.Leg(config_Z2xU1, s=1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(1, 2, 3, 4))]
    a = yastn.ones(config=config_Z2xU1, legs=legs)
    eigh_combine(a, which=which)

    # test eigh of empty Tensor
    for config in [config_dense, config_U1, config_Z2xU1]:
        a = yastn.Tensor(config, s=(1, -1, -1, 1))
        for kwargs in [{}, {'policy': 'block_lanczos', 'D_block': 1}]:
            S, U = yastn.linalg.eigh(a, axes=((0, 1), (2, 3)), **kwargs)
            assert S.size == U.size == 0


@pytest.mark.parametrize("which", ['LM', 'SR'])
def test_eigh_block_lanczos(config_kwargs, which):
    """ the partial solver gives the same result as truncation of the full decomposition """
    for sym, ts, Ds in [('none', ((),), (12,)),
                        ('U1', (-1, 0, 1), (6, 7, 5)),
                        (yastn.sym.sym_Z2xU1, ((0, 0), (0, 2), (1, 0), (1, 2)), (7, 6, 5, 8))]:
        config = yastn.make_config(sym=sym, **config_kwargs)
        leg = yastn.Leg(config, s=1, t=ts, D=Ds)
        a = yastn.rand(config=config, legs=[leg, leg.conj(), leg.conj(), leg])
        a = a + a.transpose(axes=(2, 3, 0, 1)).conj()
        for sU, Uaxis in [(1, -1), (-1, 0)]:
            kwargs = {'axes': ((0, 1), (2, 3)), 'which': which, 'D_block': 5, 'sU': sU, 'Uaxis': Uaxis}
            S, U = yastn.linalg.eigh(a, policy='block_lanczos', **kwargs)
            S_full, U_full = yastn.linalg.eigh_with_truncation(a, policy='fullrank', **kwargs)
            assert U.get_legs(axes=Uaxis).s == sU
            assert U.is_consistent()
            assert S.is_consistent()
            assert yastn.norm(S - S_full) < tol
            U, U_full = U.moveaxis(Uaxis, -1), U_full.moveaxis(Uaxis, -1)
            USU = yastn.tensordot(U @ S, U, axes=(2, 2), conj=(0, 1))
            USU_full = yastn.tensordot(U_full @ S_full, U_full, axes=(2, 2), conj=(0, 1))
            assert yastn.norm(USU - USU_full) < tol


@pytest.mark.parametrize("which", ['SR', 'LR', 'LM', 'SM'])
def test_eigh_Z3(config_kwargs, which):
    config_Z3 = yastn.make_config(sym='Z3', **config_kwargs)
    for s, sU in product((-1, 1), (-1, 1)):
        leg = yastn.Leg(config_Z3, s=s, t=(0, 1, 2), D=(2, 5, 3))
        a = yastn.rand(config=config_Z3, legs=[leg, leg.conj()], dtype='complex128')
        a = a + a.transpose(axes=(1, 0)).conj()
        S, U = yastn.linalg.eigh(a, axes=(0, 1), sU=sU, which=which)
        assert yastn.norm(a - U @ S @ U.transpose(axes=(1, 0)).conj()) < tol  # == 0.0
        assert U.is_consistent()
        assert S.is_consistent()


def test_eigh_transpose_meta(config_kwargs):
    """ test eigh decomposition with meta-fuse and transpose """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.rand(config=config_U1, s=(-1, 1, 1, -1),
                  t=((0, 1), (0, 1), (0, 1), (0, 1)),
                  D=((1, 2), (3, 4), (5, 6), (7, 8)))
    #
    aH = yastn.tensordot(a, a.conj(), axes=(3, 3))
    aHf = aH.fuse_legs(axes=((0, 2), 1, (3, 5), 4), mode='meta')
    aHff = aHf.fuse_legs(axes=((0, 1), (2, 3)), mode='meta')
    assert aHff.trans == (0, 2, 1, 3, 5, 4)
    Sff, Uff = yastn.linalg.eigh(aHff, axes=(0, 1))
    USUff = Uff @ Sff @ Uff.H
    assert yastn.norm(USUff - aHff) < tol  # == 0.0


def hermitian_with_spectrum(config, spectrum):
    """ Hermitian matrix with a given spectrum; spectrum is a dict {charge: eigenvalues} """
    leg = yastn.Leg(config, s=1, t=tuple(spectrum), D=tuple(len(x) for x in spectrum.values()))
    S = yastn.zeros(config=config, legs=[leg, leg.conj()], isdiag=True)
    for t, x in spectrum.items():
        S.set_block(ts=t, Ds=len(x), val=x)
    U, _ = yastn.qr(yastn.rand(config=config, legs=[leg, leg.conj()]), sQ=-1)
    return U @ S @ U.conj().transpose(axes=(1, 0))


def kept_eigenvalues(a, **kwargs):
    """ sorted eigenvalues kept by eigh_with_truncation(); test that they correspond to eigenvectors """
    S, U = yastn.eigh_with_truncation(a, axes=(0, 1), **kwargs)
    assert S.is_consistent() and U.is_consistent()
    assert yastn.norm(a @ U - U @ S) < tol
    return sorted(S.to_numpy().diagonal().tolist())


def test_eigh_with_truncation_defaults(config_kwargs):
    """ eigh_with_truncation() with default tolerances """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = hermitian_with_spectrum(config_U1, {0: [3, 2, -4, 0.1], 1: [2.9, 0.9, -0.2, -5]})

    # by default, which='LR' discards non-positive eigenvalues
    for kwargs, expected in [({}, [0.1, 0.9, 2, 2.9, 3]),
                             ({'which': 'LM'}, [-5, -4, -0.2, 0.1, 0.9, 2, 2.9, 3]),
                             ({'which': 'SR'}, [-5, -4, -0.2, 0.1, 0.9, 2, 2.9, 3]),
                             ({'which': 'LR', 'D_total': 3}, [2, 2.9, 3]),
                             ({'which': 'LM', 'D_total': 3}, [-5, -4, 3]),
                             ({'which': 'SR', 'D_total': 3}, [-5, -4, -0.2]),
                             ({'which': 'SM', 'D_total': 3}, [-0.2, 0.1, 0.9]),
                             ({'which': 'SR', 'D_block': 1}, [-5, -4]),
                             ({'which': 'LR', 'tol': 0.5}, [2.9, 3]),
                             ({'which': 'LR', 'tol': -float('inf'), 'tol_block': -float('inf'), 'D_total': 6}, [-0.2, 0.1, 0.9, 2, 2.9, 3]),
                             ({'D_total': 1, 'largest_gap': True}, [2, 2.9, 3]),
                             ({'D_total': 2, 'largest_gap': True, 'which': 'LM'}, [-5, -4, 2, 2.9, 3])]:
        assert kept_eigenvalues(a, **kwargs) == pytest.approx(expected, abs=tol), kwargs

    # tolerance provided by the user is not supported here
    for kwargs in [{'which': 'SR', 'tol': 0}, {'which': 'SM', 'tol_block': 1e-8}]:
        with pytest.raises(yastn.YastnError, match="Truncation by tolerance with which='SR' or 'SM' is not supported."):
            yastn.eigh_with_truncation(a, axes=(0, 1), **kwargs)
    with pytest.raises(yastn.YastnError, match="Truncation by block cannot be used"):
        yastn.eigh_with_truncation(a, axes=(0, 1), tol_block=1e-8, largest_gap=True)

    # no positive eigenvalues
    a = hermitian_with_spectrum(config_U1, {0: [-3, -2], 1: [-1]})
    for largest_gap in (True, False):
        S, U = yastn.eigh_with_truncation(a, axes=(0, 1), largest_gap=largest_gap)
        assert S.size == U.size == 0


def test_eigh_with_truncation_multiplets(config_kwargs):
    """ eigh_with_truncation() that does not split multiplets, or keeps related blocks equal """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    # triplet of eigenvalue 2 and doublet of eigenvalue 0.5, distributed over different charges
    a = hermitian_with_spectrum(config_U1, {-1: [2, 0.5], 0: [3, 2, 0.5, -4], 1: [2, 0.1]})
    for kwargs, expected in [({'D_total': 3}, [2, 2, 3]),
                             ({'D_total': 3, 'eps_multiplet': 1e-6}, [3]),
                             ({'D_total': 4, 'eps_multiplet': 1e-6}, [2, 2, 2, 3]),
                             ({'D_total': 5, 'eps_multiplet': 1e-6}, [2, 2, 2, 3]),
                             ({'D_total': 3, 'eps_multiplet': 1e-6, 'which': 'LM'}, [-4, 3]),
                             ({'tol': 0.6, 'eps_multiplet': 1e-6}, [3]),
                             ({'eps_multiplet': 1e-6}, [0.1, 0.5, 0.5, 2, 2, 2, 3]),
                             ({'D_total': 3, 'eps_multiplet': 1e-6, 'policy': 'block_lanczos', 'k_block': 3}, [3])]:
        assert kept_eigenvalues(a, **kwargs) == pytest.approx(expected, abs=tol), kwargs
    #
    for kwargs, match in [({'tol_block': 1e-8}, "Truncation by block cannot be used"),
                          ({'D_block': 2}, "Truncation by block cannot be used"),
                          ({'which': 'SR'}, "Only which = 'LM' or 'LR' are supported"),
                          ({'largest_gap': True}, "Truncation multiplets cannot perform both schemes")]:
        with pytest.raises(yastn.YastnError, match=match):
            yastn.eigh_with_truncation(a, axes=(0, 1), eps_multiplet=1e-6, **kwargs)
    #
    # the same number of eigenvalues for charges -1 and 1; charge -2 is not present
    a = hermitian_with_spectrum(config_U1, {-1: [2.1, 0.5], 0: [3], 1: [2, 1.5], 2: [1.8]})
    for kwargs, expected in [({'D_total': 5}, [1.5, 1.8, 2, 2.1, 3]),
                             ({'D_total': 5, 'hermitian': True}, [2, 2.1, 3]),
                             ({'D_total': 2, 'hermitian': True}, [3]),
                             ({'D_total': 2, 'hermitian': True, 'which': 'SR'}, [0.5, 1.5])]:
        assert kept_eigenvalues(a, **kwargs) == pytest.approx(expected, abs=tol), kwargs


@pytest.mark.parametrize("which", ['LR', 'LM', 'SR'])
def test_eigh_with_truncation_block_lanczos(config_kwargs, which):
    """ eigh_with_truncation() passes arguments to a partial solver """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    # block for charge 1 is large enough to employ the partial solver
    a = hermitian_with_spectrum(config_U1, {0: [3, 2, -4, 0.1], 1: [(-1) ** n * 1.2 ** (n / 2) for n in range(80)]})
    for kwargs in [{'D_block': 3}, {'D_block': {(0,): 1, (1,): 4}}, {'D_block': 3, 'D_total': 2}]:
        expected = kept_eigenvalues(a, which=which, **kwargs)
        assert kept_eigenvalues(a, which=which, policy='block_lanczos', **kwargs) == pytest.approx(expected, rel=1e-8)
    assert len(kept_eigenvalues(a, which=which, policy='block_lanczos', k_block=2)) == 4
    with pytest.raises(yastn.YastnError, match="requires passing argument D_block"):
        yastn.eigh_with_truncation(a, axes=(0, 1), which=which, policy='block_lanczos')


def test_eigh_exceptions(config_kwargs):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=-1, t=(-1, 0), D=(2, 3)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0), D=(5, 6))]
    a = yastn.rand(config_U1, n=2, legs=legs)
    with pytest.raises(yastn.YastnError, match="eigh requires tensor charge to be zero."):
        yastn.eigh(a, axes=(0, 1))
    a = yastn.rand(config_U1, n=0, legs=legs)
    with pytest.raises(yastn.YastnError, match="Tensor likely is not hermitian."):
        yastn.eigh(a, axes=(0, 1))
    with pytest.raises(yastn.YastnError, match="Invalid EIGH solver/policy wrong_policy."):
        yastn.eigh(a, axes=(0, 1), policy='wrong_policy')


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
