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


def eigh_combine(a,which='SR'):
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
def test_eigh_basic(config_kwargs,which):
    """ test eigh decomposition for various symmetries """
    # dense
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    a = yastn.rand(config=config_dense, s=(-1, 1, -1, 1), D=[11, 12, 13, 21])
    eigh_combine(a,which=which)

    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4)),
            yastn.Leg(config_U1, s=-1, t=(-2, 0, 2), D=(5, 6, 7)),
            yastn.Leg(config_U1, s=1, t=(-2, -1, 0, 1, 2), D=(6, 5, 4, 3, 2)),
            yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))]
    a = yastn.rand(config=config_U1, n=1, legs=legs)
    eigh_combine(a,which=which)

    # Z2xU1
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    legs = [yastn.Leg(config_Z2xU1, s=-1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(2, 3, 4, 5)),
            yastn.Leg(config_Z2xU1, s=-1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(5, 4, 3, 2)),
            yastn.Leg(config_Z2xU1, s=1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(3, 4, 5, 6)),
            yastn.Leg(config_Z2xU1, s=1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(1, 2, 3, 4))]
    a = yastn.ones(config=config_Z2xU1, legs=legs)
    eigh_combine(a,which=which)

    # test eigh of empty Tensor
    for config in [config_dense, config_U1, config_Z2xU1]:
        a = yastn.Tensor(config, s=(1, -1, -1, 1))
        S, U = yastn.linalg.eigh(a, axes=((0, 1), (2, 3)))
        assert S.size == U.size == 0


@pytest.mark.parametrize("which", ['SR', 'LR', 'LM', 'SM'])
def test_eigh_Z3(config_kwargs,which):
    # Z3
    config_Z3 = yastn.make_config(sym='Z3', **config_kwargs)
    s0set = (-1, 1)
    sUset = (-1, 1)
    for s, sU in product(s0set, sUset):
        leg = yastn.Leg(config_Z3, s=s, t=(0, 1, 2), D=(2, 5, 3))
        a = yastn.rand(config=config_Z3,legs=[leg, leg.conj()], dtype='complex128')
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


def test_eigh_exceptions(config_kwargs):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=-1, t=(-1, 0), D=(2, 3)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0), D=(5, 6))]
    with pytest.raises(yastn.YastnError):
        a = yastn.rand(config_U1, n=2, legs=legs)
        _ = yastn.eigh(a, axes=(0, 1))
        # eigh requires tensor charge to be zero.
    with pytest.raises(yastn.YastnError):
        a = yastn.rand(config_U1, n=0, legs=legs)
        _ = yastn.eigh(a, axes=(0, 1))
        # Tensor likely not Hermitian. Legs of effective square blocks not match.


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
