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
import numpy as np
import pytest
import yastn

tol = 1e-10  #pylint: disable=invalid-name

torch_test = pytest.mark.skipif("'torch' not in config.getoption('--backend')",
                                reason="Uses torch.autograd.gradcheck().")


def test_svds_zero_block(config_kwargs):
    """Partial SVD excludes a structurally present but zero-valued sector."""
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(3, 3))
    a = yastn.rand(config=config_U1, legs=[leg.conj(), leg])
    a.set_block(ts=(0, 0), val='zeros')

    U, S, V = yastn.svd(a, policy='block_arnoldi', D_block=1,
                        svds_thresh=1)

    assert S.get_blocks_charge() == ((1, 1),)
    assert all(x.is_consistent() for x in (U, S, V))


@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
def test_svds_U1_matrix(config_kwargs, dtype):
    """ check lowrank svd vs full-rank svd with truncation. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1, 2, 3, 4, 5), D=(1, 2, 4, 8, 64, 128))
    config_U1.backend.random_seed(seed=0)  # fix seed for testing

    a = yastn.rand(config=config_U1, legs=[leg.conj(), leg], dtype=dtype)
    #
    # fixing singular values for testing;
    U, S, V = yastn.linalg.svd(a)
    S = yastn.exp(-S)
    a = U @ (S / S.norm()) @ V
    #
    # actual test
    U1, S1, V1 = yastn.linalg.svd_with_truncation(a, D_total=15, fix_signs=True)
    U2, S2, V2 = yastn.svds(a, D_total=15, fix_signs=True)
    assert (S1 - S2).norm() < tol # this tests the compatibility of block structure between svd and svds
    assert (U1 @ S1 @ V1 - U2 @ S2 @ V2).norm() < tol
    l1 = S1.get_legs(axes=0)
    l2 = S2.get_legs(axes=0)
    assert l1 == l2
    assert U1.yastn_dtype == dtype
    assert S1.yastn_dtype == 'float64'
    assert V1.yastn_dtype == dtype
    assert U2.yastn_dtype == dtype
    assert S2.yastn_dtype == 'float64'
    assert V2.yastn_dtype == dtype


@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
def test_svds_U1_rank4(config_kwargs, dtype):
    """ check lowrank svd vs full-rank svd with truncation. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg0 = yastn.Leg(config_U1, s=1, t=(0, 1, 2,), D=(1, 2, 8))
    leg1 = yastn.Leg(config_U1, s=1, t=(0, 1, 2,), D=(1, 2, 8))
    config_U1.backend.random_seed(seed=0)  # fix seed for testing

    a = yastn.rand(config=config_U1, legs=[leg0.conj(), leg1.conj(), leg0, leg1], dtype=dtype)
    #
    # fixing singular values for testing;
    U, S, V = yastn.linalg.svd(a, axes=((0, 1), (2, 3)))
    S = yastn.exp(-S)
    a = U @ (S / S.norm()) @ V
    #
    # actual test
    U1, S1, V1 = yastn.linalg.svd_with_truncation(a, axes=((0,1), (2,3)), D_total=15, fix_signs=True)
    U2, S2, V2 = yastn.svds(a, axes=((0,1), (2,3)), D_total=15, fix_signs=True)
    assert (S1 - S2).norm() < tol # this tests the compatibility of block structure between svd and svds
    assert (U1 @ S1 @ V1 - U2 @ S2 @ V2).norm() < tol
    l1 = S1.get_legs(axes=0)
    l2 = S2.get_legs(axes=0)
    assert l1 == l2


@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
@pytest.mark.parametrize('reltol', [0, 1.0e-14])
def test_svds_U1_kernel(config_kwargs, dtype, reltol):
    """ check lowrank svd vs full-rank svd with truncation. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1, 2, 3, 4, 5), D=(1, 2, 4, 8, 64, 128))
    config_U1.backend.random_seed(seed=0)  # fix seed for testing

    a = yastn.rand(config=config_U1, legs=[leg.conj(), leg], dtype=dtype)
    #
    # fixing singular values for testing;
    U, S, V = yastn.linalg.svd(a)
    S = yastn.exp(-S)
    S._data[10:]=0
    a = U @ (S / S.norm()) @ V
    #
    # actual test
    U1, S1, V1 = yastn.linalg.svd_with_truncation(a, D_total=15, fix_signs=True, tol=1e-14)
    U2, S2, V2 = yastn.svds(a, D_total=15, fix_signs=True, reltol=reltol)
    assert (S1 - S2).norm() < tol # this tests the compatibility of block structure between svd and svds
    assert (U1 @ S1 @ V1 - U2 @ S2 @ V2).norm() < tol
    assert S1.get_shape() == (10, 10)  # singular values from the kernel are removed
    if reltol > 0:
        assert S1.get_legs(axes=0) == S2.get_legs(axes=0)
    else:  # D_total singular values are kept, including those from the kernel
        assert S2.get_shape() == (15, 15)
    assert U1.yastn_dtype == dtype
    assert S1.yastn_dtype == 'float64'
    assert V1.yastn_dtype == dtype
    assert U2.yastn_dtype == dtype
    assert S2.yastn_dtype == 'float64'
    assert V2.yastn_dtype == dtype

@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
def test_svds_U1_multiplets(config_kwargs, dtype):
    #
    # Start with random tensor with 4 legs.
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=1, t=(0, 1), D=(5, 6)),
            yastn.Leg(config_U1, s=1, t=(-1, 0), D=(5, 6)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4))]
    a = yastn.rand(config=config_U1, n=1, legs=legs,  dtype=dtype)

    #
    # Fixing singular values for testing.
    # Create new tensor *a* that will be used for testing.
    Ur, Sr, Vr = yastn.linalg.svd(a, axes=((0, 1), (2, 3)), sU=-1)
    Sr.set_block(ts=(-2, -2), Ds=4, val=[2**(-ii - 6) for ii in range(4)])
    Sr.set_block(ts=(-1, -1), Ds=12, val=[2**(-ii - 2) for ii in range(12)])
    Sr.set_block(ts=(0, 0), Ds=25, val=[2**(-ii - 1) for ii in range(25)])
    a = yastn.ncon([Ur, Sr, Vr], [(-1, -2, 1), (1, 2), (2, -3, -4)])

    #
    # Opts for truncation; truncates below (global) relative tolerance reltol with respect to largest singular value
    # up to a total of D_total singular values, with at most D_block singular values for each charge sector.
    #
    # There is a multiplet boundary at D=15 so the truncation is well defined
    opts = {'reltol': 0.01, 'D_block': 100, 'D_total': 15,}
    U1, S1, V1 = yastn.svds(a, axes=((0, 1), (2, 3)), sU=-1, nU=True, **opts)
    assert S1.get_blocks_charge() == ((-2, -2), (-1, -1), (0, 0))
    assert S1.s[0] == 1 and U1.n == a.n and V1.n == (0,) and S1.get_shape() == (opts['D_total'],)*2

    #
    # svd_with_truncation is a shorthand for
    U, S, V = yastn.svd(a, axes=((0, 1), (2, 3)), sU=-1,) # nU=True
    mask = yastn.linalg.truncation_mask(S, tol=opts['reltol'], **opts)
    U1p, S1p, V1p = mask.apply_mask(U, S, V, axes=(2, 0, 0))
    assert all((x - y).norm() < 1e-12 for x, y in ((S1, S1p), (U1 @ S1 @ V1, U1p @ S1p @ V1p)))

    #
    # Specific charges of S1 depend on signature of a new leg comming from U,
    # and where charge of tensor 'a' is attached
    U1, S1, V1 = yastn.svds(a, axes=((0, 1), (2, 3)), **opts)  # sU=1, nU=True
    assert S1.get_blocks_charge() == ((0, 0), (1, 1), (2, 2))
    assert S1.s[0] == -1 and U1.n == a.n and V1.n == (0,) and S1.get_shape() == (opts['D_total'],)*2

    U1, S1, V1 = yastn.svds(a, axes=((0, 1), (2, 3)), sU=-1, nU=False, **opts)
    assert S1.get_blocks_charge() == ((-1, -1), (0, 0), (1, 1))
    assert S1.s[0] == 1 and U1.n == (0,) and V1.n == a.n and S1.get_shape() == (opts['D_total'],)*2

    U1, S1, V1 = yastn.svds(a, axes=((0, 1), (2, 3)), sU=1, nU=False, **opts)
    assert S1.get_blocks_charge() == ((-1, -1), (0, 0), (1, 1))
    assert S1.s[0] == -1 and U1.n == (0,) and V1.n == a.n and S1.get_shape() == (opts['D_total'],)*2



@pytest.mark.parametrize('part_of_multiplet', [1, 2])
def test_svds_U1_truncate_multiplets(config_kwargs, part_of_multiplet):
    """
    Test truncation, when explicit preservation of multiplets is requested
    """
    #
    # Start with random tensor with 4 legs.
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=1, t=(0, 1), D=(5, 6)),
            yastn.Leg(config_U1, s=1, t=(-1, 0), D=(5, 6)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4))]
    a = yastn.rand(config=config_U1, n=1, legs=legs)
    #
    # Fixing singular values for testing.
    # Create new tensor *a* that will be used for testing.
    Ur, Sr, Vr = yastn.linalg.svd(a, axes=((0, 1), (2, 3)), sU=-1)
    Sr.set_block(ts=(-2, -2), Ds=4, val=[2**(-ii - 6) for ii in range(4)])
    Sr.set_block(ts=(-1, -1), Ds=12, val=[2**(-ii - 2) for ii in range(12)])
    Sr.set_block(ts=(0, 0), Ds=25, val=[2**(-ii - 1) for ii in range(25)])

    a = yastn.ncon([Ur, Sr, Vr], [(-1, -2, 1), (1, 2), (2, -3, -4)])
    #
    # Opts for truncation; truncates below (global) relative tolerance reltol with respect to largest singular value
    # up to a total of D_total singular values, with at most D_block singular values for each charge sector.
    #
    # There is a multiplet boundary at D=12, so 13th singular triple is part of a multiplet
    if part_of_multiplet == 2:
        opts = {'reltol': 0.01, 'D_total': 12+part_of_multiplet, 'eps_multiplet': 1e-3}
    else:
        opts = {'reltol': 0.01, 'k': 15, 'D_total': 12+part_of_multiplet, 'eps_multiplet': 1e-3}
        # bigger k not cutting multiplet will allow for unique truncation

    U1, S1, V1 = yastn.svds(a, axes=((0, 1), (2, 3)), sU=-1, nU=True, **opts)
    assert S1.get_blocks_charge() == ((-2, -2), (-1, -1), (0, 0))
    assert S1.s[0] == 1 and U1.n == a.n and V1.n == (0,) and S1.get_shape() == (12,) * 2
    #
    # svd_with_truncation is a shorthand for
    U, S, V = yastn.svd(a, axes=((0, 1), (2, 3)), sU=-1,) # nU=True
    mask = yastn.linalg.truncation_mask(S, **opts)
    U1p, S1p, V1p = mask.apply_mask(U, S, V, axes=(2, 0, 0))
    assert (S1 - S1p).norm() < 1e-12
    assert (U1 @ S1 @ V1 - U1p @ S1p @ V1p).norm() < 1e-12


@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
def test_svds_Z2xU1_matrix(config_kwargs, dtype):
    """ check lowrank svd vs full-rank svd with truncation. """
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    l0 = yastn.Leg(config_Z2xU1, s=1, t=[(0, 0), (0, 2), (1, 0), (1, 2)], D=(7, 8, 9, 10))
    config_Z2xU1.backend.random_seed(seed=0)  # fix seed for testing

    a = yastn.rand(config=config_Z2xU1, legs=[l0, l0.conj()], dtype=dtype)
    #
    # fixing singular values for testing;
    U, S, V = yastn.linalg.svd(a)
    S = yastn.exp(-S)
    a = U @ (S / S.norm()) @ V
    #
    # actual test
    U1, S1, V1 = yastn.linalg.svd_with_truncation(a, D_total=15, fix_signs=True)
    U2, S2, V2 = yastn.svds(a, D_total=15, fix_signs=True)
    assert (S1 - S2).norm() < tol # this tests the compatibility of block structure between svd and svds
    assert (U1 @ S1 @ V1 - U2 @ S2 @ V2).norm() < tol
    l1 = S1.get_legs(axes=0)
    l2 = S2.get_legs(axes=0)
    assert l1 == l2


@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
def test_svds_Z2xU1_rank4(config_kwargs, dtype):
    """ check lowrank svd vs full-rank svd with truncation. """
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    l0 = yastn.Leg(config_Z2xU1, s=1, t=[(0, 0), (0, 2), (1, 0), (1, 2)], D=(7, 8, 9, 10))
    l1 = yastn.Leg(config_Z2xU1, s=1, t=[(0, -1), (0, 1), (1, -1), (1, 1)], D= (9, 4, 3, 2))
    config_Z2xU1.backend.random_seed(seed=0)  # fix seed for testing

    a = yastn.rand(config=config_Z2xU1, legs=[l0, l1, l0.conj(), l1.conj()], dtype=dtype)
    #
    # fixing singular values for testing;
    U, S, V = yastn.linalg.svd(a, axes=((0, 1), (2, 3)))
    S = yastn.exp(-S)
    a = U @ (S / S.norm()) @ V
    #
    # actual test
    U1, S1, V1 = yastn.linalg.svd_with_truncation(a, axes=((0, 1), (2, 3)), D_total=15, fix_signs=True)
    U2, S2, V2 = yastn.svds(a, axes=((0, 1), (2, 3)), D_total=15, fix_signs=True)
    assert (S1 - S2).norm() < tol # this tests the compatibility of block structure between svd and svds
    assert (U1 @ S1 @ V1 - U2 @ S2 @ V2).norm() < tol
    l1 = S1.get_legs(axes=0)
    l2 = S2.get_legs(axes=0)
    assert l1 == l2


def test_svds_gkl_rank4(config_kwargs):
    """
    Sectors large enough for Golub-Kahan-Lanczos bidiagonalization, with fused legs of the same signature
    (a case where the previous implementation, based on scipy, returned inaccurate results).
    """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    config_U1.backend.random_seed(seed=0)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(4, 6, 8))
    a = yastn.rand(config_U1, legs=[leg.conj(), leg, leg.conj(), leg])
    for nU, sU in ((True, 1), (False, -1)):
        U1, S1, V1, info = yastn.svds(a, axes=((0, 1), (2, 3)), sU=sU, nU=nU, D_total=8, return_info=True)
        U0, S0, V0 = yastn.linalg.svd_with_truncation(a, axes=((0, 1), (2, 3)), sU=sU, nU=nU, D_total=8)
        assert info['krylov_steps'] > 0 and info['converged']
        assert (S1 - S0).norm() < tol
        assert (yastn.ncon([U1, S1, V1], [(-0, -1, 1), (1, 2), (2, -2, -3)]) -
                yastn.ncon([U0, S0, V0], [(-0, -1, 1), (1, 2), (2, -2, -3)])).norm() < tol
        assert type(S1._data) is type(a._data)  # computed by the backend


def test_svds_degenerate_sectors(config_kwargs):
    """ Identical blocks in sectors -1 and 1: degenerate singular values in different sectors are all found. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    config_U1.backend.random_seed(seed=0)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(60, 60, 60))
    b = yastn.rand(config_U1, legs=[leg.conj(), leg])
    a = yastn.Tensor(config=config_U1, s=(-1, 1))
    a.set_block(ts=(-1, -1), Ds=(60, 60), val=b[(1, 1)])
    a.set_block(ts=(1, 1), Ds=(60, 60), val=b[(1, 1)])
    a.set_block(ts=(0, 0), Ds=(60, 60), val=1e-3 * b[(0, 0)])  # weak, so that the cut does not split a degenerate pair
    U1, S1, V1 = yastn.svds(a, D_total=10)
    U0, S0, V0 = yastn.linalg.svd_with_truncation(a, D_total=10)
    assert S1.get_legs(axes=0).D == S0.get_legs(axes=0).D == (5, 5)  # both copies of each pair
    assert (S1 - S0).norm() < tol
    assert (U1 @ S1 @ V1 - U0 @ S0 @ V0).norm() < tol


def test_svds_precision(config_kwargs):
    """ Singular values from 1 down to 1e-12 are resolved to about machine precision times the largest one. """
    config = yastn.make_config(sym='none', **config_kwargs)
    config.backend.random_seed(seed=0)
    D, k = 300, 40
    a = yastn.rand(config, s=(-1, 1), D=[D, D])
    U, S, V = yastn.linalg.svd(a)
    vals = [10 ** (-12 * i / (k - 1)) for i in range(k)] + [1e-14] * (D - k)
    S.set_block(Ds=D, val=vals)
    a = U @ S @ V
    U1, S1, V1, info = yastn.svds(a, D_total=k, tol=1e-14, return_info=True)
    assert info['krylov_steps'] > 0
    s1 = sorted(S1.to_numpy().diagonal().tolist(), reverse=True)
    assert max(abs(x - y) for x, y in zip(s1, vals[:k])) < 1e-13


def test_svds_edge_cases(config_kwargs):
    """ compute_uv=False, D_total above the rank, low rank and zero tensors, fused input, Uaxis and Vaxis. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    config_U1.backend.random_seed(seed=0)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(3, 4, 5))
    a = yastn.rand(config_U1, legs=[leg.conj(), leg], n=1)
    for nU in (True, False):
        S1 = yastn.svds(a, D_total=4, nU=nU, compute_uv=False)
        U1, S2, V1 = yastn.svds(a, D_total=4, nU=nU)
        U0, S0, V0 = yastn.linalg.svd_with_truncation(a, D_total=4, nU=nU)
        assert (S1 - S0).norm() < tol and (S2 - S0).norm() < tol and (U1 @ S2 @ V1 - U0 @ S0 @ V0).norm() < tol
    #
    U1, S1, V1 = yastn.svds(a, D_total=100)  # all singular triples
    assert S1.get_shape(axes=0) == yastn.linalg.svd(a)[1].get_shape(axes=0) and (U1 @ S1 @ V1 - a).norm() < tol
    #
    U1, S1, V1 = yastn.svds(a, D_total=4, Uaxis=0, Vaxis=-1)
    U0, S0, V0 = yastn.linalg.svd_with_truncation(a, D_total=4)
    assert (U1.transpose(axes=(1, 0)) @ S1 @ V1.transpose(axes=(1, 0)) - U0 @ S0 @ V0).norm() < tol
    #
    # low-rank tensor in a sector large enough for GKL: the Krylov space becomes invariant
    leg2 = yastn.Leg(config_U1, s=1, t=(0,), D=(200,))
    x = yastn.rand(config_U1, legs=[leg2.conj(), yastn.Leg(config_U1, s=1, t=(0,), D=(3,))])
    y = yastn.rand(config_U1, legs=[yastn.Leg(config_U1, s=-1, t=(0,), D=(3,)), leg2])
    U1, S1, V1 = yastn.svds(x @ y, D_total=10)
    assert S1.get_shape(axes=0) <= 10 and (U1 @ S1 @ V1 - x @ y).norm() < tol * (x @ y).norm()
    #
    U1, S1, V1 = yastn.svds(0 * (x @ y), D_total=10)  # zero tensor
    assert S1.norm() == 0
    #
    b = yastn.rand(config_U1, legs=[leg.conj(), leg, leg.conj(), leg])
    for mode in ('hard', 'meta'):
        bf = b.fuse_legs(axes=((0, 1), 2, 3), mode=mode)
        U1, S1, V1 = yastn.svds(bf, axes=(0, (1, 2)), D_total=5)
        U0, S0, V0 = yastn.linalg.svd_with_truncation(bf, axes=(0, (1, 2)), D_total=5)
        assert (S1 - S0).norm() < tol
        assert (yastn.ncon([U1, S1, V1], [(-0, 1), (1, 2), (2, -1, -2)]) -
                yastn.ncon([U0, S0, V0], [(-0, 1), (1, 2), (2, -1, -2)])).norm() < tol


def test_svds_adaptive(config_kwargs):
    """ The adaptive number of triples per sector gives the same result as computing max(k, D_total) in every sector. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    config_U1.backend.random_seed(seed=0)
    leg = yastn.Leg(config_U1, s=1, t=(-3, -2, -1, 0, 1, 2, 3), D=(50, 60, 70, 80, 70, 60, 50))
    a = yastn.rand(config_U1, legs=[leg.conj(), leg])
    for opts in ({'D_total': 30}, {'D_total': 30, 'reltol': 0.5}):
        U1, S1, V1, info1 = yastn.svds(a, return_info=True, **opts)
        U2, S2, V2, info2 = yastn.svds(a, return_info=True, adaptive=False, **opts)
        U0, S0, V0 = yastn.linalg.svd_with_truncation(a, tol=opts.get('reltol', 0), **opts)
        assert S1.get_legs(axes=0) == S2.get_legs(axes=0) == S0.get_legs(axes=0)
        assert (S1 - S0).norm() < tol and (U1 @ S1 @ V1 - U0 @ S0 @ V0).norm() < tol
        assert sum(info1['k_per_sector'].values()) < sum(info2['k_per_sector'].values())
    #
    # largest_gap depends on all computed singular values: no adaptation, i.e., as adaptive=False
    for opts in ({'D_total': 30, 'largest_gap': True}, {'k': 40, 'D_total': 30, 'largest_gap': True}):
        U1, S1, V1, info1 = yastn.svds(a, return_info=True, **opts)
        U2, S2, V2 = yastn.svds(a, adaptive=False, **opts)
        assert all(n == max(opts.get('k', 1), 30) for n in info1['k_per_sector'].values())
        assert S1.get_legs(axes=0) == S2.get_legs(axes=0) and (S1 - S2).norm() < tol
    #
    # tol=0 (machine precision in the scipy-based version) converges
    _, S1, _, info1 = yastn.svds(a, D_total=30, tol=0, return_info=True)
    U0, S0, V0 = yastn.linalg.svd_with_truncation(a, D_total=30)
    assert info1['converged'] and (S1 - S0).norm() < tol
    #
    # maxiter limits the number of Krylov spaces of a sector, including continuations of its run
    for maxiter in (1, 3):
        _, _, _, info1 = yastn.svds(a, D_total=30, maxiter=maxiter, return_info=True)
        assert info1['restarts'] <= (maxiter - 1) * 7 and not info1['converged']


def test_svds_exact_low_rank(config_kwargs):
    """
    A sector of exactly low rank (diagonal): the Krylov space becomes invariant, with M v in the span of U.
    In the adaptive scheme, the sector starts with fewer triples than its rank, and is continued after the breakdown.
    A sector with k_block=0 is skipped.
    """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    config_U1.backend.random_seed(seed=0)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(100, 100, 100))
    b = yastn.rand(config_U1, legs=[leg.conj(), leg])
    a = yastn.Tensor(config=config_U1, s=(-1, 1))
    a.set_block(ts=(-1, -1), Ds=(100, 100), val=0.05 * b[(-1, -1)])  # largest singular value about 1
    a.set_block(ts=(1, 1), Ds=(100, 100), val=0.05 * b[(1, 1)])
    d = [1.4 + 0.02 * i for i in range(10)] + [0] * 90  # rank 10, singular values above the other sectors
    a.set_block(ts=(0, 0), Ds=(100, 100), val=np.diag(d))
    U1, S1, V1, info = yastn.svds(a, D_total=12, return_info=True)
    U0, S0, V0 = yastn.linalg.svd_with_truncation(a, D_total=12)
    assert info['k_per_sector'][(0,)] == 10 and info['converged']
    assert (S1 - S0).norm() < tol and (U1 @ S1 @ V1 - U0 @ S0 @ V0).norm() < tol
    #
    U1, S1, V1 = yastn.svds(a, D_total=100, k_block={(0,): 0, (-1,): 3, (1,): 3})
    assert S1.get_legs(axes=0).t == ((-1,), (1,)) and S1.get_legs(axes=0).D == (3, 3)
    S0 = yastn.linalg.svd_with_truncation(a, D_block=3)[1]
    for t in ((-1, -1), (1, 1)):
        assert np.allclose(S1[t].tolist(), S0[t].tolist(), atol=tol)


def test_svds_ncv_max(config_kwargs):
    """ Krylov space is expanded from ncv until all triples converge, up to ncv_max; then it is restarted. """
    config = yastn.make_config(sym='none', **config_kwargs)
    rng = np.random.default_rng(0)
    D = 200
    U, V = (np.linalg.qr(rng.normal(size=(D, D)))[0] for _ in range(2))
    sv = 0.5 ** np.arange(D)
    a = yastn.Tensor(config=config, s=(-1, 1))
    a.set_block(Ds=(D, D), val=U @ np.diag(sv) @ V)

    def run(k, **opts):
        _, S, _, info = yastn.svds(a, k=k, return_info=True, **opts)
        assert info['converged'] and np.allclose(np.sort(S.to_numpy().diagonal())[::-1], sv[:k], rtol=0, atol=tol)
        return info

    for k in (1, 4):
        info = run(k)
        ncv = info['ncv']
        assert k < ncv < 20 and info['krylov_steps'] == 2 * ncv and info['restarts'] == 0  # the default ncv_max is 20
        assert run(k, ncv=15)['ncv'] == 15  # at least ncv vectors
        info = run(k, ncv_max=ncv - 2)
        assert info['ncv'] == ncv - 2 and info['restarts'] > 0
        info = yastn.svds(a, k=k, ncv_max=ncv - 2, maxiter=1, return_info=True)[-1]
        assert not info['converged'] and info['restarts'] == 0
    assert run(1, tol=0)['tol'] == 20 * np.finfo('float64').eps


@pytest.mark.parametrize("dtype", ['float32', 'complex64'])
@pytest.mark.parametrize("scale", [1e-6, 1., 1e6])
def test_svds_single_precision(config_kwargs, dtype, scale):
    """
    Exact low rank in single precision, where the end of the Krylov space has to be detected.
    Regression test: the threshold was below rounding errors, which gave restarts up to maxiter.
    """
    config = yastn.make_config(sym='none', **config_kwargs)
    D, rank = 120, 5
    for seed in range(5):
        rng = np.random.default_rng(seed)
        x, y = (np.linalg.qr(rng.normal(size=(D, rank)))[0] for _ in range(2))
        sv = scale * np.arange(rank, 0, -1)
        a = yastn.Tensor(config=config, s=(-1, 1), dtype=dtype)
        a.set_block(Ds=(D, D), val=x @ np.diag(sv) @ y.T)
        U, S, V, info = yastn.svds(a, k=8, return_info=True)
        assert info['converged'] and info['restarts'] == 0 and info['krylov_steps'] < 30
        assert U.yastn_dtype == V.yastn_dtype == dtype and S.yastn_dtype == 'float32'
        assert (U @ S @ V - a).norm() < 1e-5 * a.norm()
        assert np.allclose(np.sort(S.to_numpy().diagonal())[::-1][:rank], sv, rtol=1e-5)


@torch_test
@pytest.mark.parametrize("ncv_max", [None, 5])
def test_svds_autograd(config_kwargs, ncv_max):
    """ Gradient of the sum of leading singular values with respect to the matrix, also with restarts. """
    config = yastn.make_config(sym='none', **config_kwargs)
    rng = np.random.default_rng(0)
    D, k = 60, 2
    U, V = (np.linalg.qr(rng.normal(size=(D, D)))[0] for _ in range(2))
    a = yastn.Tensor(config=config, s=(-1, 1))
    a.set_block(Ds=(D, D), val=U @ np.diag(0.6 ** np.arange(D)) @ V)
    a.requires_grad_(True)
    _, S, _, info = yastn.svds(a, k=k, tol=1e-10, ncv_max=ncv_max, return_info=True)
    assert info['converged'] and (info['restarts'] > 0) == (ncv_max is not None)
    S.trace().to_number().backward()
    assert np.allclose(a.grad().to_numpy(), U[:, :k] @ V[:k, :], rtol=0, atol=1e-6)


@pytest.mark.parametrize('sU, nU', [(1, True), (1, False), (-1, True), (-1, False)])
def test_svds_k_block_dict(config_kwargs, sU, nU):
    """ k_block given as a dict, and info['k_per_sector'], are indexed by charges of S. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=1, t=(-1, 0, 2), D=(5, 6, 7)),
            yastn.Leg(config_U1, s=-1, t=(-2, -1, 0, 1), D=(6, 5, 7, 4))]
    a = yastn.rand(config_U1, legs=legs, n=1)
    S = yastn.linalg.svd(a, sU=sU, nU=nU, compute_uv=False)
    k_block = {t: k for k, t in enumerate(S.get_legs(axes=1).t, start=1)}  # different in each sector
    U1, S1, V1, info = yastn.svds(a, sU=sU, nU=nU, D_total=100, k_block=k_block, return_info=True)
    leg = S1.get_legs(axes=1)
    assert dict(zip(leg.t, leg.D)) == info['k_per_sector'] == k_block
    U0, S0, V0 = yastn.linalg.svd_with_truncation(a, sU=sU, nU=nU, D_block=k_block)
    assert (S1 - S0).norm() < tol
    assert (U1 @ S1 @ V1 - U0 @ S0 @ V0).norm() < tol


def test_svd_policy_krylov(config_kwargs):
    """ yastn.linalg.svd with policy='krylov' computes k_block leading singular triples in each sector. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    config_U1.backend.random_seed(seed=0)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(30, 60, 30))
    a = yastn.rand(config_U1, legs=[leg.conj(), leg])
    U1, S1, V1 = yastn.linalg.svd(a, policy='krylov', k_block=5)
    U0, S0, V0 = yastn.linalg.svd_with_truncation(a, D_block=5)
    assert S1.get_shape(axes=0) == 15 and (S1 - S0).norm() < tol
    assert (U1 @ S1 @ V1 - U0 @ S0 @ V0).norm() < tol


@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
def test_svd_policy_krylov_options(config_kwargs, dtype):
    """ yastn.linalg.svd with policy='krylov' respects the same options as the default policy. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(30, 60, 50))  # dense svd is used in the smallest sector
    a = yastn.rand(config_U1, legs=[leg.conj(), leg], dtype=dtype)
    opts = {'policy': 'krylov', 'k_block': 5}
    U0, S0, V0 = yastn.linalg.svd_with_truncation(a, D_block=5, fix_signs=True)
    #
    # position of the new legs, and moving data to cpu
    for kwargs in ({}, {'svd_on_cpu': True}):
        U1, S1, V1 = yastn.linalg.svd(a, Uaxis=0, Vaxis=-1, fix_signs=True, **opts, **kwargs)
        assert U1.get_legs(axes=0) == S1.get_legs(axes=0).conj() and V1.get_legs(axes=1) == S1.get_legs(axes=1).conj()
        assert all(x.device == a.device and x.config == a.config for x in (U1, S1, V1))
        assert (S1 - S0).norm() < tol
        assert (U1.transpose() - U0).norm() < 1e-6 and (V1.transpose() - V0).norm() < 1e-6
        S2 = yastn.linalg.svd(a, compute_uv=False, **opts, **kwargs)
        assert S2.device == a.device and (S2 - S0).norm() < tol


def test_svd_policy_krylov_fix_signs(config_kwargs, monkeypatch):
    """ Signs are fixed only if requested, also with policy='krylov'. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(50, 60))
    a = yastn.rand(config_U1, legs=[leg.conj(), leg])
    calls, fix_svd_signs = [], config_U1.backend.fix_svd_signs

    def recording_fix_svd_signs(*args):
        calls.append(1)
        return fix_svd_signs(*args)

    monkeypatch.setattr(config_U1.backend, 'fix_svd_signs', recording_fix_svd_signs)
    for kwargs, expected in (({}, 0), ({'fix_signs': False}, 0), ({'fix_signs': True}, 1)):
        calls.clear()
        yastn.linalg.svd(a, policy='krylov', k_block=5, **kwargs)
        assert len(calls) == expected


def test_svds_k_block_missing_charge(config_kwargs):
    """ For charges missing in a dict k_block, all partial solvers use the smallest of its values. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(60, 50, 60))
    a = yastn.rand(config_U1, legs=[leg.conj(), leg])
    k_block = {(0,): 4, (1,): 2}
    for S in (yastn.linalg.svd(a, policy='lowrank', k_block=k_block)[1],
              yastn.linalg.svd(a, policy='krylov', k_block=k_block)[1],
              yastn.linalg.svd(a, policy='krylov', D_block=k_block)[1],
              yastn.svds(a, D_total=100, k_block=k_block)[1]):
        assert S.get_legs(axes=1).tD == {(-1,): 2, (0,): 4, (1,): 2}


def test_svds_raise(config_kwargs):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(3, 3))
    a = yastn.rand(config=config_U1, legs=[leg.conj(), leg])
    with pytest.raises(yastn.YastnError, match="v0 is not supported"):
        yastn.svds(a, D_total=2, v0=a)
    with pytest.raises(yastn.YastnError, match="only which='LM'"):
        yastn.svds(a, D_total=2, which='SM')
    with pytest.raises(yastn.YastnError, match="maxiter should be"):
        yastn.svds(a, D_total=2, maxiter=0)
    with pytest.raises(yastn.YastnError, match="svds: ncv_max should not be smaller than ncv"):
        yastn.svds(a, D_total=2, ncv=5, ncv_max=4)
    for opts in ({'ncv': 0}, {'ncv_max': 0}):
        with pytest.raises(yastn.YastnError, match="svds: ncv and ncv_max should be"):
            yastn.svds(a, D_total=2, **opts)
    with pytest.raises(yastn.YastnError, match="svds does not support diagonal tensors"):
        yastn.svds(yastn.eye(config_U1, legs=[leg.conj(), leg]))
    with pytest.raises(yastn.YastnError, match="krylov policy in svd requires passing argument D_block or k_block"):
        yastn.linalg.svd(a, policy='krylov')
    with pytest.warns(DeprecationWarning, match="solver is no longer used"):
        yastn.svds(a, D_total=2, solver='arpack')
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(3, 60))  # sectors solved by dense svd, and by Krylov iterations
    for t in (0, 1):
        for value in (float('nan'), float('inf')):
            a = yastn.rand(config=config_U1, legs=[leg.conj(), leg])
            a[(t, t)][1, 2] = value
            with pytest.raises(yastn.YastnError, match="svds: .*nan or inf"):
                yastn.svds(a, D_total=2)
            with pytest.raises(yastn.YastnError, match="svds: .*nan or inf"):
                yastn.linalg.svd(a, policy='krylov', D_block=2)

if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
