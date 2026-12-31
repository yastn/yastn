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


@pytest.mark.parametrize('policy', ['block_arnoldi', 'krylov'])
def test_svds_zero_block(config_kwargs, policy):
    """Partial SVD excludes a structurally present but zero-valued sector."""
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(3, 3))
    a = yastn.rand(config=config_U1, legs=[leg.conj(), leg])
    a.set_block(ts=(0, 0), val='zeros')

    U, S, V = yastn.svd(a, policy=policy, D_block=1, svds_thresh=1)

    assert S.get_blocks_charge() == ((1, 1),)
    assert all(x.is_consistent() for x in (U, S, V))


@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
@pytest.mark.parametrize('sym', ['U1', yastn.sym.sym_Z2xU1], ids=['U1', 'Z2xU1'])
def test_svds_vs_svd_with_truncation(config_kwargs, sym, dtype):
    """ svds gives the same result as the full SVD followed by truncation, including the structure of blocks. """
    config = yastn.make_config(sym=sym, **config_kwargs)
    if sym == 'U1':  # matrix, with small and large sectors
        leg = yastn.Leg(config, s=1, t=(0, 1, 2, 3, 4, 5), D=(1, 2, 4, 8, 64, 128))
        legs, axes = [leg.conj(), leg], (0, 1)
    else:
        l0 = yastn.Leg(config, s=1, t=[(0, 0), (0, 2), (1, 0), (1, 2)], D=(7, 8, 9, 10))
        l1 = yastn.Leg(config, s=1, t=[(0, -1), (0, 1), (1, -1), (1, 1)], D=(9, 4, 3, 2))
        legs, axes = [l0, l1, l0.conj(), l1.conj()], ((0, 1), (2, 3))
    U, S, V = yastn.linalg.svd(yastn.rand(config=config, legs=legs, dtype=dtype), axes=axes)
    S = yastn.exp(-S)  # fix singular values for testing
    a = U @ (S / S.norm()) @ V
    S._data[10:] = 0
    a_kernel = U @ (S / S.norm()) @ V  # rank 10
    #
    for x, reltol, D in ((a, 0, 15), (a_kernel, 1e-14, 10)):
        U0, S0, V0 = yastn.linalg.svd_with_truncation(x, axes=axes, D_total=15, tol=reltol)
        U1, S1, V1, info = yastn.svds(x, axes=axes, D_total=15, reltol=reltol, return_info=True)
        assert info['converged'] and (x is a_kernel or info['krylov_steps'] > 0)  # large sectors of a_kernel are zero
        assert S1.get_shape() == (D, D) and S1.get_legs(axes=0) == S0.get_legs(axes=0)
        assert (S1 - S0).norm() < tol
        assert (U1 @ S1 @ V1 - U0 @ S0 @ V0).norm() < tol
        assert U1.yastn_dtype == V1.yastn_dtype == dtype and S1.yastn_dtype == 'float64'
    #
    # without reltol, D_total singular values are kept, including those from the kernel
    S1 = yastn.svds(a_kernel, axes=axes, D_total=15, compute_uv=False)
    assert S1.get_shape() == (15, 15) and abs(S1.norm() - 1) < tol


@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
def test_svds_multiplets(config_kwargs, dtype):
    """ Truncation at boundaries of multiplets, and charges of S for all signatures. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=1, t=(0, 1), D=(5, 6)),
            yastn.Leg(config_U1, s=1, t=(-1, 0), D=(5, 6)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4))]
    axes = ((0, 1), (2, 3))
    a = yastn.rand(config=config_U1, n=1, legs=legs, dtype=dtype)
    #
    # fix singular values for testing
    U, S, V = yastn.linalg.svd(a, axes=axes, sU=-1)
    S.set_block(ts=(-2, -2), Ds=4, val=[2**(-ii - 6) for ii in range(4)])
    S.set_block(ts=(-1, -1), Ds=12, val=[2**(-ii - 2) for ii in range(12)])
    S.set_block(ts=(0, 0), Ds=25, val=[2**(-ii - 1) for ii in range(25)])
    a = U @ S @ V
    U, S, V = yastn.linalg.svd(a, axes=axes, sU=-1)
    #
    # There is a multiplet boundary at 15, so the truncation is well defined. The next one down is at 12: with eps_multiplet,
    # multiplets cut by D_total are removed. A multiplet cut by max(k, D_total) is not computed fully in a sector.
    for opts, D in (({'D_total': 15, 'D_block': 100}, 15),
                    ({'D_total': 14, 'eps_multiplet': 1e-3}, 12),
                    ({'D_total': 13, 'eps_multiplet': 1e-3, 'k': 15}, 12)):
        U1, S1, V1 = yastn.svds(a, axes=axes, sU=-1, reltol=0.01, **opts)
        assert S1.get_shape() == (D, D)
        mask = yastn.linalg.truncation_mask(S, tol=0.01, **opts)
        U0, S0, V0 = mask.apply_mask(U, S, V, axes=(2, 0, 0))
        assert (S1 - S0).norm() < 1e-12
        assert (U1 @ S1 @ V1 - U0 @ S0 @ V0).norm() < 1e-12
    #
    # Charges of S depend on the signature of the new leg of U, and on where the charge of a is attached.
    for sU, nU, ts in ((-1, True, (-2, -1, 0)), (1, True, (0, 1, 2)), (-1, False, (-1, 0, 1)), (1, False, (-1, 0, 1))):
        U1, S1, V1 = yastn.svds(a, axes=axes, sU=sU, nU=nU, reltol=0.01, D_total=15)
        assert S1.get_blocks_charge() == tuple((t, t) for t in ts)
        assert S1.s == (-sU, sU) and S1.get_shape() == (15, 15)
        assert (U1.n, V1.n) == ((a.n, (0,)) if nU else ((0,), a.n))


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
    # legs transposed without moving data
    at = a.transpose(axes=(1, 0))
    U1, S1, V1 = yastn.svds(at, D_total=4)
    U0, S0, V0 = yastn.linalg.svd_with_truncation(at.consume_transpose(), D_total=4)
    assert (S1 - S0).norm() < tol and (U1 @ S1 @ V1 - U0 @ S0 @ V0).norm() < tol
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
    # tolerance in each block
    S1 = yastn.svds(a, D_total=30, reltol_block=0.95)[1]
    S0 = yastn.linalg.svd_with_truncation(a, D_total=30, tol_block=0.95)[1]
    assert S1.get_legs(axes=0) == S0.get_legs(axes=0) and 0 < S1.get_shape(axes=0) < 30 and (S1 - S0).norm() < tol
    #
    # custom mask, which keeps fewer than 30 singular values in each sector
    mask_f = lambda x: x > 0.8 * x.norm(p='inf')
    S1 = yastn.svds(a, D_total=30, mask_f=mask_f)[1]
    S0 = yastn.linalg.svd_with_truncation(a, mask_f=mask_f)[1]
    assert S1.get_legs(axes=0) == S0.get_legs(axes=0) and max(S0.get_legs(axes=0).D) < 30 and (S1 - S0).norm() < tol
    #
    # truncations that depend on all computed singular values: no adaptation, i.e., as adaptive=False
    for opts in ({'D_total': 30, 'largest_gap': True}, {'k': 40, 'D_total': 30, 'largest_gap': True},
                 {'D_total': 30, 'eps_multiplet': 1e-3}, {'D_total': 30, 'mask_f': mask_f}):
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
        # the largest dimension is at least k + 2; maxiter=None allows for restarts
        info = run(k, ncv_max=k, maxiter=None)
        assert info['ncv'] == k + 2 and info['restarts'] > 0
    assert run(1, tol=0)['tol'] == 20 * np.finfo('float64').eps
    #
    # the result and the number of steps do not depend on the scale of the tensor
    infos = []
    for scale in (1., 1e-20, 1e20):
        config.backend.random_seed(seed=0)  # the initial vector is random
        _, S, _, info = yastn.svds(scale * a, k=4, ncv_max=8, return_info=True)
        assert np.allclose(np.sort(S.to_numpy().diagonal())[::-1] / scale, sv[:4], rtol=0, atol=tol)
        infos.append(info)
    assert infos[0]['converged'] and infos[0] == infos[1] == infos[2]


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


@torch_test
@pytest.mark.parametrize('D, rank', [(40, 5), (200, 2), (200, 5)])
def test_svds_autograd_low_rank(config_kwargs, D, rank):
    """
    Gradient for a matrix of rank smaller than the number of requested triples, in blocks solved by dense SVD (D=40)
    and by Krylov iterations. Regression test: in the first case, the gradient was nan; in the second one, it was wrong,
    as the derivative of the vanishing residual was neglected when the Krylov space became invariant.
    """
    config = yastn.make_config(sym='none', **config_kwargs)
    rng = np.random.default_rng(0)
    U, V = (np.linalg.qr(rng.normal(size=(D, rank)))[0] for _ in range(2))
    data = U @ np.diag(np.linspace(1, 0.7, rank)) @ V.T
    grads = {}
    for policy in ('fullrank', 'krylov'):
        a = yastn.Tensor(config=config, s=(-1, 1))
        a.set_block(Ds=(D, D), val=data)
        a.requires_grad_(True)
        U, S, V = yastn.linalg.svd_with_truncation(a, policy=policy, D_block=10, tol=1e-10)
        assert S.get_shape(axes=0) == rank
        (U @ S @ V).to_dense()[:3, :3].sum().backward()
        grads[policy] = a.grad().to_numpy()
    assert np.isfinite(grads['krylov']).all()
    assert np.linalg.norm(grads['krylov'] - grads['fullrank']) < 1e-8 * np.linalg.norm(grads['fullrank'])


@torch_test
def test_svds_torch_func(config_kwargs):
    """ Transforms from torch.func are not supported, and raise an exception that explains it. """
    import torch
    config = yastn.make_config(sym='none', **config_kwargs)
    a = yastn.rand(config, s=(-1, 1), D=(100, 100))
    with pytest.raises(RuntimeError, match="inside torch.func transforms"):
        torch.func.vjp(lambda x: yastn.svds(a._replace(data=x), k=3, compute_uv=False)._data.sum(), a._data)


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


def test_svds_D_block_dict(config_kwargs):
    """ A dict D_block limits the number of kept triples, but not the number of computed ones; missing charges are removed. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1, 2), D=(60, 60, 60, 60))
    a = yastn.rand(config_U1, legs=[leg.conj(), leg], n=1)
    for sU, D_block in ((1, {(-1,): 4, (0,): 2}), (-1, {(1,): 4, (0,): 2})):  # indexed by charges of S
        U1, S1, V1, info = yastn.svds(a, sU=sU, D_total=20, D_block=D_block, adaptive=False, return_info=True)
        U0, S0, V0 = yastn.linalg.svd_with_truncation(a, sU=sU, D_total=20, D_block=D_block)
        assert set(info['k_per_sector'].values()) == {20}
        assert S1.get_legs(axes=1) == S0.get_legs(axes=1) and 0 < S1.get_shape(axes=0) <= 6
        assert (S1 - S0).norm() < tol and (U1 @ S1 @ V1 - U0 @ S0 @ V0).norm() < tol


def test_svds_info_without_vectors(config_kwargs):
    """ compute_uv=False, and its alias return_singular_vectors=False, return S, or S and info. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(60, 80))
    a = yastn.rand(config_U1, legs=[leg.conj(), leg])
    _, S0, _, info0 = yastn.svds(a, D_total=6, return_info=True)
    for name in ('compute_uv', 'return_singular_vectors'):
        S1, info1 = yastn.svds(a, D_total=6, return_info=True, **{name: False})
        S2 = yastn.svds(a, D_total=6, **{name: False})
        assert (S1 - S0).norm() < tol and (S2 - S0).norm() < tol
        assert info1.keys() == info0.keys() and info1['converged'] and info1['krylov_steps'] > 0


@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
def test_svd_policy_krylov_options(config_kwargs, dtype):
    """ yastn.linalg.svd with policy='krylov' respects the same options as the default policy. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(30, 60, 50))  # dense svd is used in the smallest sector
    a = yastn.rand(config_U1, legs=[leg.conj(), leg], dtype=dtype)
    opts = {'policy': 'krylov', 'k_block': 5}
    U0, S0, V0 = yastn.linalg.svd_with_truncation(a, D_block=5, fix_signs=True)
    #
    U1, S1, V1 = yastn.linalg.svd(a, **opts)
    assert S1.get_legs(axes=1).D == (5, 5, 5) and (S1 - S0).norm() < tol
    assert (U1 @ S1 @ V1 - U0 @ S0 @ V0).norm() < tol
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


def test_svds_fix_signs(config_kwargs, monkeypatch):
    """ Signs are fixed by default in svds, and only if requested in svd with policy='krylov'. """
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
    for kwargs, expected in (({}, 1), ({'fix_signs': False}, 0), ({'fix_signs': True}, 1)):
        calls.clear()
        yastn.svds(a, D_total=5, **kwargs)
        assert len(calls) == expected


def test_svds_k_block_missing_charge(config_kwargs):
    """ For charges missing in a dict k_block, all partial solvers use the smallest of its values. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(60, 50, 60))
    a = yastn.rand(config_U1, legs=[leg.conj(), leg])
    for k_block in ({(0,): 4, (1,): 2}, {0: 4, 1: 2}):  # charges can be given as integers; they used to be ignored
        for S in (yastn.linalg.svd(a, policy='lowrank', k_block=k_block)[1],
                  yastn.linalg.svd(a, policy='krylov', k_block=k_block)[1],
                  yastn.linalg.svd(a, policy='krylov', D_block=k_block)[1],
                  yastn.svds(a, D_total=100, k_block=k_block)[1]):
            assert S.get_legs(axes=1).tD == {(-1,): 2, (0,): 4, (1,): 2}
        # blocks missing in D_block are truncated
        for S in (yastn.linalg.svd_with_truncation(a, D_block=k_block)[1], yastn.svds(a, D_total=100, D_block=k_block)[1]):
            assert S.get_legs(axes=1).tD == {(0,): 4, (1,): 2}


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
    for k in (0, 2.5):
        with pytest.raises(yastn.YastnError, match="svds: k should be a positive integer"):
            yastn.svds(a, k=k)
    with pytest.raises(yastn.YastnError, match="svds: tol should be"):
        yastn.svds(a, D_total=2, tol=float('nan'))
    with pytest.raises(yastn.YastnError, match="svds: unknown arguments: D_blok, ncvmax"):
        yastn.svds(a, D_total=2, ncvmax=10, D_blok=2)
    with pytest.raises(yastn.YastnError, match="Keys of a dictionary should be charges"):
        yastn.svds(a, D_total=2, k_block={(0, 0): 2})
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
