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
"""Tests for yastn.linalg.qr()."""
from itertools import product
import pytest
import yastn

tol = 1e-10  #pylint: disable=invalid-name


def run_qr_combine(a):
    """Decompose and contract tensor ``a`` using a QR decomposition."""
    assert a.ndim == 4

    def check_diag_R_nonnegative(R):
        """Check that the diagonal of R is chosen to be non-negative."""
        for t in R.get_blocks_charge():
            assert all(R.config.backend.diag_get(R.real()[t]) >= 0)
            assert all(R.config.backend.diag_get(R.imag()[t]) == 0)

    Q, R = yastn.linalg.qr(a, axes=((3, 1), (2, 0)))
    QR = yastn.tensordot(Q, R, axes=(2, 0))
    QR = QR.transpose(axes=(3, 1, 2, 0))
    assert yastn.norm(a - QR) < 1e-12  # == 0.0
    assert Q.is_consistent()
    assert R.is_consistent()
    check_diag_R_nonnegative(R.fuse_legs(axes=(0, (1, 2)), mode='hard'))

    # Change the signature of the new leg and its placement.
    Q2, R2 = yastn.qr(a, axes=((3, 1), (2, 0)), sQ=-1, Qaxis=0, Raxis=-1)
    QR2 = yastn.tensordot(R2, Q2, axes=(2, 0)).transpose(axes=(1, 3, 0, 2))
    assert yastn.norm(a - QR2) < 1e-12  # == 0.0
    assert Q2.is_consistent()
    assert R2.is_consistent()
    check_diag_R_nonnegative(R2.fuse_legs(axes=((0, 1), 2), mode='hard'))


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_qr_basic(config_kwargs, remove_blocks):
    """Test QR decomposition for various symmetries."""
    # dense
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    a = yastn.rand(config=config_dense, s=(-1, 1, -1, 1), D=[11, 12, 13, 21])
    run_qr_combine(a)

    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4)),
            yastn.Leg(config_U1, s=-1, t=(-2, 0, 2), D=(5, 6, 7)),
            yastn.Leg(config_U1, s=1, t=(-2, -1, 0, 1, 2), D=(6, 5, 4, 3, 2)),
            yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))]
    a = yastn.rand(config=config_U1, legs=legs, n=1)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    run_qr_combine(a)

    # Z2xU1
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    legs = [yastn.Leg(config_Z2xU1, s=1, t=[(0, 0), (0, 2), (1, 0), (1, 2)], D=(2, 3, 4, 5)),
            yastn.Leg(config_Z2xU1, s=1, t=[(0, 0), (0, 2), (1, 0), (1, 2)], D=(5, 4, 3, 2)),
            yastn.Leg(config_Z2xU1, s=-1, t=[(0, 0), (0, 2), (1, 0), (1, 2)], D=(3, 4, 5, 6)),
            yastn.Leg(config_Z2xU1, s=-1, t=[(0, 0), (0, 2), (1, 0), (1, 2)], D=(1, 2, 3, 4))]
    a = yastn.ones(config=config_Z2xU1, legs=legs)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    run_qr_combine(a)

    # test qr of empty Tensor
    for config in [config_dense, config_U1, config_Z2xU1]:
        a = yastn.Tensor(config, s=(1, -1, 1))
        Q, R = yastn.linalg.qr(a, axes=(0, (1, 2)))
        assert Q.size == R.size == 0


def test_qr_Z3(config_kwargs):
    # Z3
    config_Z3 = yastn.make_config(sym='Z3', **config_kwargs)
    sset = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    nset = (0, 1, 2)
    sQset = (-1, 1)
    for s, n, sQ in product(sset, nset, sQset):
        a = yastn.rand(config=config_Z3, s=s, n=n, t=[(0, 1, 2), (0, 1, 2)], D=[(2, 5, 3), (5, 2, 3)], dtype='complex128')
        Q, R = yastn.linalg.qr(a, axes=(0, 1), sQ=sQ)
        assert yastn.norm(a - Q @ R) < tol  # == 0.0
        assert Q.is_consistent()
        assert R.is_consistent()
        for t in R.get_blocks_charge():
            assert all(R.config.backend.diag_get(R.real()[t]) >= 0)
            assert all(R.config.backend.diag_get(R.imag()[t]) == 0)


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_qr_transpose_meta(config_kwargs, remove_blocks):
    """Test QR decomposition with meta-fusion and transposition."""
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.rand(config=config_U1, s=(-1, 1, 1, -1, 1,),
                  t=((0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
                  D=((1, 2), (3, 4), (5, 6), (7, 8), (9, 10)))
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    #
    af = a.fuse_legs(axes=(2, (0, 1), (4, 3)), mode='meta')
    assert af.trans == (2, 0, 1, 4, 3)
    aft = af.transpose(axes=((2, 0, 1)))
    assert aft.trans == (4, 3, 2, 0, 1)
    #
    Qft, Rft = yastn.linalg.qr(aft, axes=((1, 2), 0))
    Q, R = yastn.linalg.qr(a, axes=((2, 0, 1), (4, 3)))
    #
    QRft = (Qft @ Rft).transpose((2, 0, 1))
    assert (aft - QRft).norm() < tol
    #
    Qm = Q.fuse_legs(axes=(0, (1, 2), 3), mode='meta')
    Rm = R.fuse_legs(axes=(0, (1, 2)), mode='meta')
    assert yastn.norm(Qft - Qm) < tol  # == 0.0
    assert yastn.norm(Rft - Rm) < tol  # == 0.0


@pytest.mark.parametrize('mode', ['hard', 'meta'])
def test_qr_empty_group(config_kwargs, mode):
    """ all legs in one of the groups; the other tensor has only the connecting leg """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(1, 2, 3))
    a = yastn.rand(config=config_U1, legs=[leg, leg, leg.conj()], n=1)
    a = a.fuse_legs(axes=((0, 1), 2), mode=mode).transpose(axes=(1, 0))

    for axes, ndims in [(((), (0, 1)), (1, 3)), (((0, 1), ()), (3, 1))]:
        Q, R = yastn.qr(a, axes=axes, sQ=-1)
        assert (Q.ndim, R.ndim) == ndims
        assert min(Q.ndim_n, R.ndim_n) == 1
        assert Q.is_consistent() and R.is_consistent()
        assert Q.n == a.n
        assert yastn.norm(Q @ R - a) < tol


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
