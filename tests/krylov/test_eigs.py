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
""" Test yastn.eigs(), with and without restarts. """
import numpy as np
import pytest
import yastn

KEY = {'LM': lambda x: -abs(x), 'SM': abs, 'LR': lambda x: -x.real, 'SR': lambda x: x.real}


def test_eigs_arnoldi(config_kwargs):
    """ Dominant eigenvalue of a (non-hermitian) transfer matrix of an MPS tensor, with restarts. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    config_U1.backend.random_seed(seed=0)  # fix seed for testing

    legs = [yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(2, 3, 4)),
            yastn.Leg(config_U1, s=1, t=(0, 1), D=(1, 1)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4))]
    a = yastn.rand(config=config_U1, legs=legs)  # could be an MPS tensor

    tm = yastn.ncon([a, a.conj()], [(-1, 1, -3), (-2, 1, -4)])
    tm = tm.fuse_legs(axes=((2, 3), (0, 1)), mode='hard')
    f = lambda t: yastn.ncon([t, a, a.conj()], [(1, 3, -3), (1, 2, -1), (3, 2, -2)])
    #
    # v0 has an extra leg carrying charges; each charge sector is an independent block of the transfer matrix
    legs = [a.get_legs(0).conj(), a.get_legs(0), yastn.Leg(a.config, s=1, t=(-1, 0, 1, -2, 2), D=(1, 1, 1, 1, 1))]
    ev = np.linalg.eigvals(tm.to_numpy())
    for which in ('LM', 'LR', 'SR'):
        v0 = yastn.randC(config=a.config, legs=legs)
        vals, vecs, info = yastn.eigs(f, v0=v0, k=1, which=which, ncv=10, maxiter=100, tol=1e-10, return_info=True)
        assert info['converged'] and info['restarts'] > 0
        assert type(vals) is type(v0._data)  # eigenvalues as a backend array
        assert abs(KEY[which](vals[0].item()) - KEY[which](min(ev, key=KEY[which]))) < 1e-8
        assert (f(vecs[0]) - vals[0].item() * vecs[0]).norm() < 1e-8


def test_eigs_lanczos(config_kwargs):
    """ Hermitian operator: Lanczos without restarts, and thick-restart Lanczos with k = 1 and 3. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    config_U1.backend.random_seed(seed=0)  # fix seed for testing
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(3, 5, 3))
    A = yastn.rand(config_U1, legs=[leg.conj(), leg, leg, leg.conj()], dtype='complex128')
    A = (A + A.conj().transpose(axes=(2, 3, 0, 1))) / 2
    f = lambda x: yastn.tensordot(A, x, axes=((2, 3), (0, 1)))
    ev = np.linalg.eigvalsh(A.config.backend.to_numpy(A.fuse_legs(axes=((0, 1), (2, 3)), mode='hard')[(0, 0)]))  # v0 has charge 0
    #
    for which in ('SR', 'LR', 'LM'):
        for k in (1, 3):
            v0 = yastn.rand(config_U1, legs=[leg.conj(), leg], n=0, dtype='complex128')
            vals, vecs, info = yastn.eigs(f, v0, k=k, which=which, ncv=12, maxiter=100, tol=1e-12,
                                          hermitian=True, return_info=True)
            assert info['converged']
            ref = sorted(ev, key=KEY[which])[:k]
            assert np.allclose(sorted(np.real(vals.tolist())), sorted(ref), atol=1e-10)
            for th, y in zip(vals, vecs):
                assert (f(y) - th.item() * y).norm() < 1e-10
            G = np.array([[yastn.vdot(x, y).item() for y in vecs] for x in vecs])  # orthonormal eigenvectors
            assert np.allclose(G, np.eye(k), atol=1e-10)


def test_eigs_real_nonhermitian(config_kwargs):
    """ Real non-hermitian operator with k > 1: the restarted basis stays real (real Schur form). """
    config = yastn.make_config(sym='Z2', **config_kwargs)
    config.backend.random_seed(seed=1)
    leg = yastn.Leg(config, s=1, t=(0, 1), D=(6, 6))
    A = yastn.rand(config, legs=[leg.conj(), leg, leg, leg.conj()], dtype='float64')
    f = lambda x: yastn.tensordot(A, x, axes=((2, 3), (0, 1)))
    ev = np.linalg.eigvals(A.config.backend.to_numpy(A.fuse_legs(axes=((0, 1), (2, 3)), mode='hard')[(0, 0)]))
    for which in ('LM', 'LR'):
        v0 = yastn.rand(config, legs=[leg.conj(), leg], n=0, dtype='float64')
        vals, vecs, info = yastn.eigs(f, v0, k=2, which=which, ncv=14, maxiter=200, tol=1e-10, return_info=True)
        assert info['converged'] and info['restarts'] > 0
        assert type(vals) is type(v0._data)
        ref = sorted(ev, key=KEY[which])[:2]
        assert sorted(KEY[which](x) for x in vals.tolist()) == pytest.approx(sorted(KEY[which](x) for x in ref), abs=1e-8)
        for th, y in zip(vals, vecs):
            assert (f(y) - th.item() * y).norm() < 1e-8


def test_eigs_restart_conjugate_pair(config_kwargs, monkeypatch):
    """
    Real non-hermitian operator with eigenvalues 5, 4, 3 +- 1j, ..., and the smallest Krylov space allowed for restarts.
    At a restart, the complex pair following the two real eigenvalues does not fit in the kept space, and is dropped.
    """
    kept, thick_restart = [], yastn.krylov._krylov._thick_restart

    def recording_thick_restart(V, T, beta, val, *args, **kwargs):
        res = thick_restart(V, T, beta, val, *args, **kwargs)
        kept.append(([abs(x.imag) > 1e-6 for x in val.tolist()[:3]], len(res[0]) - 1))  # which Ritz values are complex; vectors kept
        assert all(x.yastn_dtype == 'float64' for x in res[0])
        return res

    monkeypatch.setattr(yastn.krylov._krylov, '_thick_restart', recording_thick_restart)
    config = yastn.make_config(sym='none', **config_kwargs)
    D = 30
    for seed in range(5):
        rng = np.random.default_rng(seed)
        T = np.diag(np.concatenate([[5., 4., 3., 3.], rng.uniform(-0.5, 0.5, D - 4)]))
        T[2, 3], T[3, 2] = 1., -1.  # eigenvalues 3 +- 1j
        Q = np.linalg.qr(rng.normal(size=(D, D)))[0] + 0.02 * rng.normal(size=(D, D))  # non-normal, well-conditioned
        A = yastn.Tensor(config=config, s=(-1, 1))
        A.set_block(Ds=(D, D), val=Q @ T @ np.linalg.inv(Q))
        f = lambda x: A @ x
        v0 = yastn.Tensor(config=config, s=(-1,))
        v0.set_block(Ds=(D,), val=rng.normal(size=D))
        kept.clear()
        vals, vecs, info = yastn.eigs(f, v0, k=2, which='LM', ncv=4, maxiter=500, tol=1e-10, return_info=True)
        assert info['converged'] and info['restarts'] == len(kept)
        dims = [n for is_complex, n in kept if is_complex == [False, False, True]]
        assert len(dims) > 0 and all(n == 2 for n in dims)
        assert np.allclose(sorted(np.real(vals.tolist())), [4, 5], atol=1e-8)
        for th, y in zip(vals, vecs):
            assert (f(y) - th.item() * y).norm() < 1e-8 * y.norm()


def test_eigs_default_and_small_space(config_kwargs):
    """ Without maxiter, a single Krylov space is built; a small invariant subspace gives exact eigenpairs. """
    config = yastn.make_config(sym='U1', **config_kwargs)
    config.backend.random_seed(seed=0)
    leg = yastn.Leg(config, s=1, t=(-1, 0, 1), D=(3, 5, 3))
    A = yastn.rand(config, legs=[leg.conj(), leg, leg, leg.conj()])
    A = A + A.conj().transpose(axes=(2, 3, 0, 1))  # real symmetric
    f = lambda x: yastn.tensordot(A, x, axes=((2, 3), (0, 1)))
    v0 = yastn.rand(config, legs=[leg.conj(), leg], n=0)
    for hermitian in (True, False):
        vals, vecs, info = yastn.eigs(f, v0, k=1, ncv=5, hermitian=hermitian, return_info=True)
        assert info['restarts'] == 0 and info['krylov_steps'] == 5
        assert info['residuals'][0] == pytest.approx((f(vecs[0]) - vals[0].item() * vecs[0]).norm().item(), rel=1e-6, abs=1e-12)
    #
    # operator diag(1, 2) on a 2-dimensional space reachable from v0
    leg2 = yastn.Leg(config, s=1, t=(0,), D=(2,))
    D = yastn.Tensor(config=config, s=(-1, 1))
    D.set_block(ts=(0, 0), Ds=(2, 2), val=np.diag([1., 2.]))
    f2 = lambda x: D @ x
    v2 = yastn.ones(config, legs=[leg2.conj(), yastn.Leg(config, s=1, t=(0,), D=(1,))])
    for maxiter in (None, 5):
        vals, vecs, info = yastn.eigs(f2, v2, k=1, which='SR', ncv=4, maxiter=maxiter, hermitian=True, return_info=True)
        assert abs(vals[0].item() - 1) < 1e-12 and info['converged'] and info['krylov_steps'] == 2
        vals, vecs = yastn.eigs(f2, v2, k=3, which='SR', ncv=6, maxiter=maxiter, hermitian=True)
        assert len(vecs) == 2 and np.allclose(sorted(vals.tolist()), [1, 2])  # only 2 eigenpairs reachable


@pytest.mark.parametrize("dtype, tol", [('float64', 1e-11), ('complex128', 1e-11), ('float32', 1e-3), ('complex64', 1e-3)])
@pytest.mark.parametrize("scale", [1e-14, 1., 1e6])
def test_eigs_exhausted_space(config_kwargs, dtype, tol, scale):
    """
    Krylov space of the size of the entire space has to be detected for each norm of f and precision of data.
    Regression test: the threshold was absolute. For a small f, the space ended after one vector; for a large f or in
    single precision, vectors made of rounding errors were added, giving eigenvalues that do not exist.
    """
    config = yastn.make_config(sym='none', **config_kwargs)
    D = 6
    for seed in range(10):
        rng = np.random.default_rng(seed)
        general = rng.normal(size=(D, D)) + (1j * rng.normal(size=(D, D)) if 'complex' in dtype else 0)
        for An, hermitian in ((general + general.conj().T, True),
                              (general, False),
                              (np.diag(np.ones(D - 1), 1), False),  # nilpotent
                              (general * (np.arange(D) < 3), False)):  # singular
            A = yastn.Tensor(config=config, s=(-1, 1), dtype=dtype)
            A.set_block(Ds=(D, D), val=scale * An)
            v0 = yastn.Tensor(config=config, s=(-1,), dtype=dtype)
            v0.set_block(Ds=(D,), val=rng.normal(size=D))
            norm = scale * np.linalg.norm(An, ord=2)
            for maxiter in (None, 20):
                (val,), (vec,), info = yastn.eigs(lambda x: A @ x, v0, k=1, which='LM', ncv=2 * D, maxiter=maxiter,
                                                  hermitian=hermitian, return_info=True)
                assert (A @ vec - val.item() * vec).norm() < tol * norm
                assert info['converged'] and info['krylov_steps'] <= D
                if hermitian:
                    assert abs(abs(val.item()) - norm) < tol * norm


@pytest.mark.parametrize("maxiter", [None, 3])
@pytest.mark.parametrize("hermitian", [True, False])
def test_eigs_offset(config_kwargs, hermitian, maxiter, tol=1e-10):
    """
    Adding a constant to f shifts the eigenvalues, and does not change the Krylov space.
    Regression test: without restarts, Arnoldi vectors were not orthogonal, giving wrong eigenvalues.
    """
    config = yastn.make_config(sym='none', **config_kwargs)
    rng = np.random.default_rng(0)
    D = 100
    U, _ = np.linalg.qr(rng.normal(size=(D, D)))
    v0 = yastn.Tensor(config=config, s=(-1,))
    v0.set_block(Ds=(D,), val=rng.normal(size=D))
    for which in ('SR', 'LR'):
        ref = {}
        for offset in (0, 5, -50):
            A = yastn.Tensor(config=config, s=(-1, 1))
            A.set_block(Ds=(D, D), val=U @ np.diag(np.linspace(-1, 1, D) + offset) @ U.T)
            vals, vecs, info = yastn.eigs(lambda x: A @ x, v0, k=2, which=which, ncv=20, maxiter=maxiter,
                                          hermitian=hermitian, return_info=True)
            ref[offset] = np.array(vals.tolist()) - offset
            assert np.allclose(ref[offset], ref[0], rtol=0, atol=tol)
            for th, y, res in zip(vals.tolist(), vecs, info['residuals']):
                assert abs((A @ y - th * y).norm() - res) < tol


@pytest.mark.parametrize("maxiter", [None, 3])
@pytest.mark.parametrize("hermitian", [True, False])
def test_eigs_converged(config_kwargs, hermitian, maxiter, tol=1e-10):
    """
    Krylov space larger than needed for convergence: each eigenvalue appears once, and eigenvectors are orthonormal.
    Regression test: Lanczos vectors lost orthogonality, giving copies of eigenvalues, or a not normalized eigenvector.
    """
    config = yastn.make_config(sym='none', **config_kwargs)
    rng = np.random.default_rng(0)
    D = 100
    U, _ = np.linalg.qr(rng.normal(size=(D, D)))
    ev = np.concatenate([[-5, -4, -3], np.linspace(-1, 1, D - 3)])
    A = yastn.Tensor(config=config, s=(-1, 1))
    A.set_block(Ds=(D, D), val=U @ np.diag(ev) @ U.T)
    v0 = yastn.Tensor(config=config, s=(-1,))
    v0.set_block(Ds=(D,), val=rng.normal(size=D))
    for k in (1, 3):
        vals, vecs = yastn.eigs(lambda x: A @ x, v0, k=k, which='SR', ncv=30, maxiter=maxiter, hermitian=hermitian)
        assert np.allclose(vals.tolist(), ev[:k], rtol=0, atol=tol)
        for th, y in zip(vals.tolist(), vecs):
            assert (A @ y - th * y).norm() < tol
            assert abs(y.norm() - 1) < tol
        if hermitian:  # orthogonality of eigenvectors is imposed only for hermitian=True
            G = np.array([[yastn.vdot(x, y).item() for y in vecs] for x in vecs])
            assert np.allclose(G, np.eye(k), rtol=0, atol=tol)


@pytest.mark.parametrize("hermitian", [True, False])
def test_eigs_smallest_magnitude(config_kwargs, hermitian, tol=1e-9):
    """ which='SM' for a spectrum of both signs; the wanted eigenvalues are separated from the others. """
    config = yastn.make_config(sym='none', **config_kwargs)
    rng = np.random.default_rng(0)
    D = 30
    U = np.linalg.qr(rng.normal(size=(D, D)))[0]
    ev = np.concatenate([[-0.1, 0.3], np.linspace(-2.2, -2, D // 2 - 1), np.linspace(2, 2.2, D // 2 - 1)])
    A = yastn.Tensor(config=config, s=(-1, 1))
    A.set_block(Ds=(D, D), val=U @ np.diag(ev) @ U.T)
    v0 = yastn.Tensor(config=config, s=(-1,))
    v0.set_block(Ds=(D,), val=rng.normal(size=D))
    for opts in ({'ncv': 29}, {'ncv': 15, 'maxiter': 100}):
        vals, vecs, info = yastn.eigs(lambda x: A @ x, v0, k=2, which='SM', tol=1e-10, hermitian=hermitian, return_info=True, **opts)
        assert info['converged'] and np.allclose(vals.tolist(), [-0.1, 0.3], rtol=0, atol=tol)  # in this order
        assert all((A @ y - th * y).norm() < tol for th, y in zip(vals.tolist(), vecs))


@pytest.mark.parametrize("hermitian", [True, False])
@pytest.mark.parametrize("k", [1, 3])
def test_eigs_ncv_max(config_kwargs, k, hermitian, tol=1e-8):
    """ Krylov space is expanded from ncv until all k eigenpairs converge, up to ncv_max; then it is restarted. """
    config = yastn.make_config(sym='none', **config_kwargs)
    rng = np.random.default_rng(0)
    D = 100
    U = np.linalg.qr(rng.normal(size=(D, D)))[0]
    if not hermitian:
        U = U + 0.02 * rng.normal(size=(D, D))
    ev = np.concatenate([[-5, -4, -3], np.linspace(-1, 1, D - 3)])
    A = yastn.Tensor(config=config, s=(-1, 1))
    A.set_block(Ds=(D, D), val=U @ np.diag(ev) @ np.linalg.inv(U))
    v0 = yastn.Tensor(config=config, s=(-1,))
    v0.set_block(Ds=(D,), val=rng.normal(size=D))
    calls = []

    def f(x):
        calls.append(1)
        return A @ x

    def run(**opts):
        calls.clear()
        vals, vecs, info = yastn.eigs(f, v0, k=k, which='SR', tol=tol, hermitian=hermitian, return_info=True, **opts)
        assert info['krylov_steps'] == len(calls) and info['tol'] == tol
        for th, y, res in zip(vals.tolist(), vecs, info['residuals']):
            assert abs((A @ y - th * y).norm() - res) < 1e-12
        if info['converged']:
            assert np.allclose(vals.tolist(), ev[:k], rtol=0, atol=100 * tol)
        return info

    info = run(ncv=5, ncv_max=60)
    steps = info['krylov_steps']
    assert info['converged'] and info['restarts'] == 0 and 5 < steps == info['ncv'] < 40
    # one vector less is not sufficient; also if the space is not tested earlier
    for ncv in (5, steps - 1):
        info = run(ncv=ncv, ncv_max=steps - 1)
        assert not info['converged'] and info['krylov_steps'] == info['ncv'] == steps - 1
    # the space has at least ncv vectors, and exactly ncv if ncv_max is not given; the default is 10
    for opts, ncv in (({'ncv': steps + 5, 'ncv_max': 60}, steps + 5), ({'ncv': 7}, 7), ({'ncv_max': 7}, 7), ({}, 10)):
        info = run(**opts)
        assert info['krylov_steps'] == info['ncv'] == ncv and info['restarts'] == 0
    # restarts
    info = run(ncv=5, ncv_max=10, maxiter=50)
    assert info['converged'] and 0 < info['restarts'] < 49 and info['ncv'] == 10
    # the last Krylov space is not expanded to ncv_max, if it is not needed
    assert info['krylov_steps'] <= run(ncv=10, maxiter=50)['krylov_steps']
    info = run(ncv=5, ncv_max=6, maxiter=2)
    assert not info['converged'] and info['restarts'] == 1 and info['ncv'] == 6


@pytest.mark.skipif("'torch' not in config.getoption('--backend')", reason="Uses torch.autograd.")
@pytest.mark.parametrize("maxiter", [None, 10])
@pytest.mark.parametrize("hermitian", [True, False])
def test_eigs_autograd(config_kwargs, hermitian, maxiter):
    """ Gradient of the smallest eigenvalue of a symmetric matrix; it is the projector on the eigenvector. """
    config = yastn.make_config(sym='none', **config_kwargs)
    rng = np.random.default_rng(0)
    D = 20
    U = np.linalg.qr(rng.normal(size=(D, D)))[0]
    A = yastn.Tensor(config=config, s=(-1, 1))
    A.set_block(Ds=(D, D), val=U @ np.diag([-3, *np.linspace(-1, 1, D - 1)]) @ U.T)
    v0 = yastn.Tensor(config=config, s=(-1,))
    v0.set_block(Ds=(D,), val=rng.normal(size=D))
    A.requires_grad_(True)
    opts = {'ncv': 3, 'ncv_max': 8 if maxiter else 19, 'maxiter': maxiter, 'tol': 1e-10}
    (val,), _, info = yastn.eigs(lambda x: A @ x, v0, hermitian=hermitian, return_info=True, **opts)
    assert info['converged'] and (info['restarts'] > 0) == (maxiter is not None)
    val.real.backward()
    grad = A.grad().to_numpy()
    assert np.allclose(grad, np.outer(U[:, 0], U[:, 0]), rtol=0, atol=1e-6)


def test_eigs_raise(config_kwargs):
    config = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config, s=1, t=(0,), D=(4,))
    A = yastn.rand(config, legs=[leg.conj(), leg])
    v0 = yastn.rand(config, legs=[leg.conj(), yastn.Leg(config, s=1, t=(0,), D=(1,))])
    f = lambda x: A @ x
    with pytest.raises(yastn.YastnError, match="which should be one of"):
        yastn.eigs(f, v0, which='XX')
    with pytest.raises(yastn.YastnError, match="ncv_max .* should be larger than k"):
        yastn.eigs(f, v0, k=3, ncv=3)
    with pytest.raises(yastn.YastnError, match="ncv_max .* should be larger than k"):
        yastn.eigs(f, v0, k=2, ncv=3, maxiter=10)
    with pytest.raises(yastn.YastnError, match="ncv_max .* should be larger than k"):
        yastn.eigs(f, v0, k=3, ncv_max=3)
    with pytest.raises(yastn.YastnError, match="eigs: ncv_max should not be smaller than ncv"):
        yastn.eigs(f, v0, ncv=5, ncv_max=4)
    for opts in ({'ncv': 0}, {'ncv_max': 0}):
        with pytest.raises(yastn.YastnError, match="eigs: ncv and ncv_max should be"):
            yastn.eigs(f, v0, **opts)
    for maxiter in (0, 2.5):
        with pytest.raises(yastn.YastnError, match="eigs: maxiter should be"):
            yastn.eigs(f, v0, maxiter=maxiter)
    for k in (0, 1.5):
        with pytest.raises(yastn.YastnError, match="eigs: k should be a positive integer"):
            yastn.eigs(f, v0, k=k)
    with pytest.raises(yastn.YastnError, match="eigs: tol should be"):
        yastn.eigs(f, v0, tol=float('nan'))
    with pytest.raises(yastn.YastnError, match="should be nonzero"):
        yastn.eigs(f, 0 * v0)
    for value in (float('nan'), float('inf')):
        A_bad, v_bad = A.copy(), v0.copy()
        A_bad[(0, 0)][1, 2] = value
        v_bad[(0, 0)][1, 0] = value
        with pytest.raises(yastn.YastnError, match="Krylov space: .*nan or inf"):
            yastn.eigs(lambda x: A_bad @ x, v0, ncv=3)
        with pytest.raises(yastn.YastnError, match="Krylov space: .*nan or inf"):
            yastn.eigs(f, v_bad, ncv=3)


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
