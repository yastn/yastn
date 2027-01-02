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
""" basic methods of single Mps """
import pytest
import yastn
import yastn.tn.mps as mps


def test_canonize(config_kwargs, tol=1e-12):
    """ Initialize random mps and checks canonization. """
    ops = yastn.operators.Spin1(sym='Z3', **config_kwargs)

    N = 16
    I = mps.product_mpo(ops.I(), N=N)
    for n in (0, 1, 2):
        psi = mps.random_mps(I, n=n, D_total=16)
        check_canonize(psi, tol)
    H = mps.random_mpo(I, D_total=8, dtype='complex128')
    check_canonize(H, tol)

    ops = yastn.operators.Spin12(sym='dense', **config_kwargs)
    I = mps.product_mpo(ops.I(), N=N)
    psi = mps.random_mps(I, D_total=16, dtype='complex128')
    check_canonize(psi, tol)
    H = mps.random_mpo(I, D_total=8)
    check_canonize(H, tol)

    with pytest.raises(yastn.YastnError):
        psi.orthogonalize_site_(4, to="center")
        # "to" should be in "first" or "last"
    with pytest.raises(yastn.YastnError):
        psi.orthogonalize_site_(4, to="last")
        psi.orthogonalize_site_(5, to="last")
        # Only one central block is allowed. Attach the existing central block before orthogonalizing site.


def check_canonize(psi, tol=1e-12):
    """ Canonize mps to left and right, running tests if it is canonical. """
    ref_s = (-1, 1, 1) if psi.nr_phys == 1 else (-1, 1, 1, -1)
    norm = psi.norm()
    for to in ('last', 'first'):
        psi.canonize_(to=to, normalize=False)
        assert psi.is_canonical(to=to, tol=tol)
        assert all(psi[site].s == ref_s for site in psi.sweep())
        assert psi.pC is None
        assert len(psi.A) == len(psi)
        assert abs(psi.factor / norm - 1) < tol
        assert abs(mps.vdot(psi, psi) / norm ** 2 - 1) < tol
        #
        # without a central block, diagonalize_central_ does nothing
        A, factor = dict(psi.A), psi.factor
        assert psi.diagonalize_central_(opts_svd={'D_total': 1}) == 0
        assert psi.factor == factor and all(psi[k] is A[k] for k in A)

    for to in ('last', 'first'):
        phi = psi.shallow_copy()
        phi.canonize_(to=to)
        assert abs(phi.factor - 1) < tol
        assert abs(mps.vdot(phi, phi) - 1) < tol


def test_reverse(config_kwargs, tol=1e-12):
    """ reverse_sites of MPS with a central block and of MPO; reversing twice gives back the same state. """
    N = 8
    ops = yastn.operators.Spin1(sym='Z3', **config_kwargs)
    I = mps.product_mpo(ops.I(), N=N)

    psi = mps.random_mps(I, n=2, D_total=16).canonize_(to='first')
    psi.orthogonalize_site_(n=0, to='last', normalize=False)

    phi = psi.reverse_sites()
    phi.absorb_central_(to='last')
    phi = phi.reverse_sites()

    psi.absorb_central_(to='last')
    assert abs(mps.vdot(phi, psi) - 1) < tol

    psi = mps.random_mpo(I, D_total=8)
    phi = psi.reverse_sites()
    phi = phi.reverse_sites()
    assert abs(mps.vdot(phi, psi) / mps.vdot(phi, phi) - 1) < tol


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
