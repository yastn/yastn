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

torch_test = pytest.mark.skipif("'torch' not in config.getoption('--backend')", reason="Uses torch.autograd.")

numtol = 1e-16
errtol = 1e-12
pinv_tol = 1e-13

def test_dense(config_kwargs):
    config = yastn.make_config(sym='none', **config_kwargs)
    config.backend.random_seed(seed=0)  # fix seed for testing

    D = 10
    a = yastn.rand(config=config, s=(-1, 1), D=[D, D])
    b = yastn.rand(config=config, s=(-1,), D=[D])
    f = lambda x: a @ x

    v0 = b.copy() * 0
    _, res = yastn.lin_solver(f, b, v0, ncv=D, tol=numtol, pinv_tol=pinv_tol, hermitian=False)
    assert res < errtol

    d1, d2 = 10, 2
    a = yastn.rand(config=config, s=(-1, 1, 1, -1), D=[d1, d2, d1, d2])
    b = yastn.rand(config=config, s=(-1, 1), D=[d1, d2])
    f = lambda x: a.tensordot(x, axes=((2,3), (0,1)))

    v0 = b.copy() * 0
    _, res = yastn.lin_solver(f, b, v0, ncv=d1*d2, tol=numtol, pinv_tol=pinv_tol, hermitian=False)
    assert res < errtol


def test_U1(config_kwargs):
    config = yastn.make_config(sym='U1', **config_kwargs)
    config.backend.random_seed(seed=0)  # fix seed for testing

    leg = yastn.Leg(config, s=-1, t=(-1, 0, 1), D=(2, 3, 4))
    a = yastn.rand(config=config, legs=[leg, leg.conj()])
    b = yastn.rand(config=config, legs=[leg])
    f = lambda x: a @ x
    v0 = b.copy() * 0
    _, res = yastn.lin_solver(f, b, v0, ncv=sum(leg.D), tol=numtol, pinv_tol=pinv_tol, hermitian=False)
    assert res < errtol

    leg1 = yastn.Leg(config, s=-1, t=(-1, 0, 1), D=(2, 3, 4))
    leg2 = yastn.Leg(config, s=1, t=(-1, 0, 1), D=(3, 2, 2))
    a = yastn.rand(config=config, legs=[leg1, leg2, leg1.conj(), leg2.conj()])
    b = yastn.rand(config=config, legs=[leg1, leg2])
    f = lambda x: a.tensordot(x, axes=((2,3), (0,1)))

    v0 = b.copy() * 0
    _, res = yastn.lin_solver(f, b, v0, ncv=sum(leg1.D)*sum(leg2.D), tol=numtol, pinv_tol=pinv_tol, hermitian=False)
    assert res < errtol


def test_complex_exact_guess_and_small_space(config_kwargs):
    """ Complex operator; initial guess that is already the solution; Krylov space invariant under f before ncv. """
    config = yastn.make_config(sym='U1', **config_kwargs)
    config.backend.random_seed(seed=0)
    leg = yastn.Leg(config, s=-1, t=(-1, 0, 1), D=(2, 3, 4))
    a = yastn.randC(config=config, legs=[leg, leg.conj()])
    b = yastn.randC(config=config, legs=[leg])
    f = lambda x: a @ x
    for hermitian in (False, True):
        ah = (a + a.conj().transpose(axes=(1, 0))) / 2 if hermitian else a
        fh = lambda x: ah @ x
        x, res = yastn.lin_solver(fh, b, 0 * b, ncv=sum(leg.D), tol=numtol, pinv_tol=pinv_tol, hermitian=hermitian)
        assert res < errtol
    #
    x3, res3 = yastn.lin_solver(f, f(b), b, ncv=4)  # exact initial guess
    assert res3 == 0 and (x3 - b).norm() == 0
    #
    # f = 2 * identity: the Krylov space is one-dimensional, and the solution exact
    x4, res4 = yastn.lin_solver(lambda z: 2 * z, b, 0 * b, ncv=5)
    assert res4 < errtol and (2 * x4 - b).norm() < errtol


def test_hermitian_and_restarts(config_kwargs):
    """
    Hermitian operator with a large Krylov space: accurate (Arnoldi with reorthogonalization is used).
    Restarts reach the target residual with a small Krylov space.
    """
    config = yastn.make_config(sym='U1', **config_kwargs)
    config.backend.random_seed(seed=0)
    leg = yastn.Leg(config, s=-1, t=(-1, 0, 1), D=(20, 40, 20))
    a = yastn.randC(config=config, legs=[leg, leg.conj()])
    b = yastn.randC(config=config, legs=[leg])
    ah = a + a.conj().transpose(axes=(1, 0))
    _, res = yastn.lin_solver(lambda x: ah @ x, b, 0 * b, ncv_max=40, hermitian=True)
    assert res < 1e-10 * b.norm()
    #
    aw = 0.1 * a / 40 ** 0.5  # well conditioned 1 + aw
    f = lambda x: x + aw @ x
    _, res0, info0 = yastn.lin_solver(f, b, 0 * b, ncv_max=6, return_info=True)
    assert info0['restarts'] == 0 and info0['krylov_steps'] == 8 and not info0['converged']  # 1 + 6 + 1
    assert info0['ncv'] == 6 and info0['tol'] == 1e-13
    x, res, info = yastn.lin_solver(f, b, 0 * b, ncv_max=6, maxiter=20, tol=1e-13, return_info=True)
    assert info['converged'] and info['restarts'] > 0 and res < 1e-13 * b.norm() < res0
    assert (f(x) - b).norm() < 1e-12 * b.norm()
    assert len(info['residuals']) == info['restarts'] + 2 and not info['stagnated']
    assert abs(info['residuals'][0] - b.norm()) < 1e-12 * b.norm() and info['residuals'][-1] == res
    #
    with pytest.raises(yastn.YastnError, match="lin_solver: maxiter should be"):
        yastn.lin_solver(f, b, 0 * b, maxiter=0)
    for opts in ({'ncv': 0}, {'ncv_max': 0}):
        with pytest.raises(yastn.YastnError, match="lin_solver: ncv and ncv_max should be"):
            yastn.lin_solver(f, b, 0 * b, **opts)
    with pytest.raises(yastn.YastnError, match="lin_solver: ncv_max should not be smaller than ncv"):
        yastn.lin_solver(f, b, 0 * b, ncv=12, ncv_max=11)
    for stagnation in (-0.1, 1., float('nan')):
        with pytest.raises(yastn.YastnError, match="lin_solver: stagnation should be"):
            yastn.lin_solver(f, b, 0 * b, stagnation=stagnation)


def test_lin_solver_early_stopping(config_kwargs):
    """ The Krylov space is expanded only until the target residual is reached; v0=None saves one execution of f. """
    config = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config, s=-1, t=(-1, 0, 1), D=(20, 40, 20))
    b = yastn.randC(config=config, legs=[leg])
    a = yastn.randC(config=config, legs=[leg, leg.conj()])
    calls = []

    def f(x):  # well conditioned
        calls.append(1)
        return x + (0.4 / 40 ** 0.5) * (a @ x)

    solutions = []
    for v0, extra in ((None, 1), (0 * b, 2)):  # extra executions for the residuals at the end, and of v0
        for tol in (1e-4, 1e-8):
            calls.clear()
            x, res, info = yastn.lin_solver(f, b, v0, ncv_max=60, tol=tol, return_info=True)
            assert info['krylov_steps'] == len(calls) < 50
            assert info['converged'] and info['restarts'] == 0 and info['ncv'] == info['krylov_steps'] - extra
            assert res <= tol * b.norm() and abs((f(x) - b).norm() - res) < 1e-12 * b.norm()
            # one Krylov vector less is not sufficient
            _, res1, info1 = yastn.lin_solver(f, b, v0, ncv_max=info['ncv'] - 1, tol=tol, return_info=True)
            assert res1 > tol * b.norm() and not info1['converged']
            # at least ncv vectors
            _, res2, info2 = yastn.lin_solver(f, b, v0, ncv=info['ncv'] + 3, tol=tol, return_info=True)
            assert res2 < res and info2['ncv'] == info['ncv'] + 3
            solutions.append((x, info['krylov_steps']))
    for (x, steps), (x0, steps0) in zip(solutions[:2], solutions[2:]):
        assert (x - x0).norm() < 1e-12 * x0.norm() and steps0 == steps + 1
    #
    # positive definite operator; terms in the recurrence for the estimated residual cancel each other
    diag = yastn.Tensor(config=config, s=(-1, 1))
    diag.set_block(ts=(0, 0), val=np.diag(np.linspace(0.1, 1, 40)), Ds=(40, 40))
    ones = yastn.ones(config=config, s=(-1,), t=(0,), D=(40,))
    _, _, info = yastn.lin_solver(lambda x: diag @ x, ones, ncv_max=40, tol=1e-8, return_info=True)
    assert info['converged'] and info['krylov_steps'] < 35
    #
    # upper bound on the number of executions; the default ncv_max is 10, or ncv if it is larger
    for opts, ncv in (({'ncv_max': 3}, 3), ({'ncv': 2, 'ncv_max': 3}, 3), ({}, 10), ({'ncv': 3}, 10), ({'ncv': 12}, 12)):
        calls.clear()
        _, _, info = yastn.lin_solver(f, b, maxiter=2, tol=1e-15, return_info=True, **opts)
        assert len(calls) == 2 * (ncv + 1) and info['ncv'] == ncv
    #
    # b = 0; f is not executed
    calls.clear()
    x, res, info = yastn.lin_solver(f, 0 * b, return_info=True)
    assert x.norm() == 0 and res == 0 and info['converged'] and len(calls) == 0


def test_lin_solver_stagnation(config_kwargs):
    """ Restarts stop if the residual does not decrease enough; the best solution is returned. """
    config = yastn.make_config(sym='none', **config_kwargs)
    D = 12
    shift = yastn.Tensor(config=config, s=(-1, 1))
    shift.set_block(val=np.roll(np.eye(D), 1, axis=0), Ds=(D, D))
    unit = yastn.Tensor(config=config, s=(-1,))
    unit.set_block(val=np.eye(D)[0], Ds=(D,))
    #
    # residual of GMRES for a cyclic shift does not decrease until the full space is spanned
    v0 = 0 * unit
    x, res, info = yastn.lin_solver(lambda x: shift @ x, unit, v0, ncv_max=D - 2, maxiter=10, return_info=True)
    assert info['stagnated'] and not info['converged'] and info['restarts'] == 0
    assert res == 1 and info['residuals'] == [1, 1] and x is v0
    x, res = yastn.lin_solver(lambda x: shift @ x, unit, ncv_max=D - 2, maxiter=10)
    assert res == 1 and x.norm() == 0
    x, res, info = yastn.lin_solver(lambda x: shift @ x, unit, ncv_max=D, maxiter=10, return_info=True)
    assert info['converged'] and not info['stagnated'] and res < errtol
    #
    # slow convergence: positive definite diagonal operator with a small ncv_max
    diag = yastn.Tensor(config=config, s=(-1, 1))
    diag.set_block(val=np.diag(np.linspace(0.01, 1, 40)), Ds=(40, 40))
    b = yastn.ones(config=config, s=(-1,), D=(40,))
    f = lambda x: diag @ x
    x, res, info = yastn.lin_solver(f, b, ncv_max=2, maxiter=20, return_info=True)
    assert info['restarts'] == 19 and not info['stagnated'] and not info['converged']
    x, res, info = yastn.lin_solver(f, b, ncv_max=2, maxiter=20, stagnation=0.5, return_info=True)
    residuals = info['residuals']
    assert info['restarts'] < 19 and info['stagnated'] and not info['converged']
    assert all(r1 < 0.5 * r0 for r0, r1 in zip(residuals[:-2], residuals[1:-1]))
    assert 0.5 * residuals[-2] <= residuals[-1] < residuals[-2]
    assert res == residuals[-1] and abs((f(x) - b).norm() - res) < errtol  # the last solution is still the best one
    #
    # convergence has priority over stagnation
    tol = 1.01 * residuals[1] / residuals[0]
    _, _, info = yastn.lin_solver(f, b, ncv_max=2, maxiter=20, tol=tol, stagnation=0.999, return_info=True)
    assert info['converged'] and not info['stagnated']


@pytest.mark.parametrize("dtype", ['float32', 'complex64'])
def test_lin_solver_single_precision(config_kwargs, dtype):
    """ Single precision is supported, and kept in the solution. """
    config = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config, s=-1, t=(0, 1), D=(10, 10))
    a = yastn.rand(config=config, legs=[leg, leg.conj()], dtype=dtype)
    b = yastn.rand(config=config, legs=[leg], dtype=dtype)
    f = lambda x: 10 * x + a @ x
    for v0 in (None, b):
        x, res, info = yastn.lin_solver(f, b, v0, ncv_max=5, maxiter=10, tol=1e-5, return_info=True)
        assert x.yastn_dtype == dtype and info['converged']
        assert res < 1e-5 * b.norm() and (f(x) - b).norm() < 2e-5 * b.norm()


def test_lin_solver_real_linear(config_kwargs):
    """
    Solve x + A @ conj(x) = b for arrays of the backend (NumPy or PyTorch).
    The operator is linear only for real coefficients, so real and imaginary parts of x form a real vector.
    """
    config = yastn.make_config(sym='none', **config_kwargs)
    D = 10
    A = 0.1 * yastn.randC(config=config, s=(1, -1), D=(D, D)).to_raw_tensor()
    b = yastn.randC(config=config, s=(1,), D=(D,)).to_raw_tensor()

    def to_vector(x):
        data = config.backend.concatenate((x.real, x.imag), axis=0)
        return yastn.Tensor.from_raw_tensor(data, config)

    def from_vector(v):
        data = v.to_raw_tensor()
        return data[:D] + 1j * data[D:]

    def f(v):
        x = from_vector(v)
        return to_vector(x + A @ x.conj())

    v, res = yastn.lin_solver(f, to_vector(b), ncv_max=2 * D, tol=1e-10)
    x = from_vector(v)
    assert res < 1e-10 * to_vector(b).norm()
    assert abs(x + A @ x.conj() - b).max() < 1e-9


def test_lin_solver_not_finite(config_kwargs):
    """ nan or inf in b, v0, or f(v) raises an exception, instead of returning v0 with residual nan. """
    config = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config, s=-1, t=(0, 1), D=(4, 4))
    a = yastn.rand(config=config, legs=[leg, leg.conj()])
    b = yastn.rand(config=config, legs=[leg])
    for value in (float('nan'), float('inf')):
        a_bad, b_bad = a.copy(), b.copy()
        a_bad[(0, 0)][1, 2] = value
        b_bad[(0,)][1] = value
        for A, B, v0 in ((a, b_bad, b), (a, b, b_bad), (a_bad, b, b)):
            with pytest.raises(yastn.YastnError, match="lin_solver: .*nan or inf"):
                yastn.lin_solver(lambda x: A @ x, B, v0)


def test_lin_solver_scale_invariance(config_kwargs):
    """
    The solution does not depend on the scale of f.
    Regression test: for the norm of f below tol, the Krylov space was taken as invariant after one vector.
    """
    config = yastn.make_config(sym='U1', **config_kwargs)
    config.backend.random_seed(seed=0)
    leg = yastn.Leg(config, s=-1, t=(-1, 0, 1), D=(10, 20, 10))
    a = yastn.rand(config=config, legs=[leg, leg.conj()])
    b = yastn.rand(config=config, legs=[leg])
    for scale in (1., 1e-14):
        f = lambda x: scale * (a @ x)
        x, res = yastn.lin_solver(f, b, 0 * b, ncv_max=40)
        assert res.item() < 1e-12 * b.norm().item()
        assert (a @ x - b / scale).norm() < 1e-12 * (b / scale).norm()


@pytest.mark.parametrize("cond", [1e7, 1e10])
def test_lin_solver_ill_conditioned(config_kwargs, cond, tol=1e-6):
    """
    Regression test: a residual vector below tol times the norm of f was taken as the end of the Krylov space.
    The remaining vectors are needed to reach tol, if the condition number is large.
    """
    config = yastn.make_config(sym='none', **config_kwargs)
    D = 40
    for seed in range(5):
        rng = np.random.default_rng(seed)
        U, V = (np.linalg.qr(rng.normal(size=(D, D)))[0] for _ in range(2))
        a = yastn.Tensor(config=config, s=(-1, 1))
        a.set_block(Ds=(D, D), val=U @ np.diag(np.geomspace(1, 1 / cond, D)) @ V)
        b = yastn.Tensor(config=config, s=(-1,))
        b.set_block(Ds=(D,), val=rng.normal(size=D))
        x, res, info = yastn.lin_solver(lambda x: a @ x, b, ncv_max=D, tol=tol, return_info=True)
        assert info['converged']
        assert (a @ x - b).norm() < 1.1 * tol * b.norm()


@pytest.mark.parametrize("dtype, tol", [('float64', 1e-14), ('float32', 3e-6)])
def test_lin_solver_low_estimate(config_kwargs, dtype, tol):
    """
    For tol close to rounding errors, the residual can be above the target when its estimate is already below.
    Regression test: the solver stopped, although a few more vectors in the same Krylov space are sufficient.
    """
    config = yastn.make_config(sym='none', **config_kwargs)
    D = 80
    for seed in (8, 20, 29, 63, 64):
        rng = np.random.default_rng(seed)
        U = np.linalg.qr(rng.normal(size=(D, D)))[0]
        a = yastn.Tensor(config=config, s=(-1, 1), dtype=dtype)
        a.set_block(Ds=(D, D), val=U @ np.diag(np.geomspace(1, 0.1, D)) @ U.T)
        b = yastn.Tensor(config=config, s=(-1,), dtype=dtype)
        b.set_block(Ds=(D,), val=rng.normal(size=D))
        x, res, info = yastn.lin_solver(lambda x: a @ x, b, ncv_max=D, tol=tol, return_info=True)
        assert info['converged'] and res.item() <= tol * b.norm().item()
        assert info['restarts'] == 0 and len(info['residuals']) == 2 and info['ncv'] < D


@pytest.mark.parametrize("dtype, tol", [('float64', 1e-10), ('float32', 1e-4)])
def test_lin_solver_singular(config_kwargs, dtype, tol):
    """ Symmetric singular operator: the residual is the part of b in its kernel, and the solution has no such part. """
    config = yastn.make_config(sym='none', **config_kwargs)
    D = 8
    for seed in range(5):
        rng = np.random.default_rng(seed)
        U = np.linalg.qr(rng.normal(size=(D, D)))[0]
        a = yastn.Tensor(config=config, s=(-1, 1), dtype=dtype)
        a.set_block(Ds=(D, D), val=U @ np.diag([0, 0, -2, -1, 1, 2, 3, 4]) @ U.T)
        bn = rng.normal(size=D)
        kernel = U[:, :2] @ (U[:, :2].T @ bn)
        for val, ref in ((bn, np.linalg.norm(kernel)), (bn - kernel, 0)):
            b = yastn.Tensor(config=config, s=(-1,), dtype=dtype)
            b.set_block(Ds=(D,), val=val)
            x, res, info = yastn.lin_solver(lambda x: a @ x, b, ncv_max=2 * D, tol=0.1 * tol, return_info=True)
            assert abs(res.item() - ref) < tol
            assert info['converged'] == (ref == 0)
            assert x.norm() < 2 * b.norm()  # the smallest nonzero eigenvalue is 1


@torch_test
def test_lin_solver_autograd(config_kwargs):
    """ Gradient of the norm of the solution with respect to b and to the operator. """
    config = yastn.make_config(sym='none', **config_kwargs)
    config.backend.random_seed(seed=0)
    # full Krylov space; and, for a well-conditioned operator, a smaller one that is sufficient for tol, also with a restart
    for scale, D, opts, tol in ((0, 6, {'v0': 0, 'ncv': 6}, 1e-10),
                                (20, 40, {'ncv_max': 40, 'tol': 1e-10}, 1e-8),
                                (20, 40, {'ncv_max': 6, 'tol': 1e-10, 'maxiter': 10}, 1e-8)):
        a = yastn.rand(config, s=(-1, 1), D=[D, D])
        b = yastn.rand(config, s=(-1,), D=[D])
        a.requires_grad_(True)
        b.requires_grad_(True)
        if 'v0' in opts:
            opts['v0'] = 0 * b.detach()
        x, _, info = yastn.lin_solver(lambda z: scale * z + a @ z, b, return_info=True, **opts)
        assert D == 6 or info['krylov_steps'] < 25
        assert ('maxiter' in opts) == (info['restarts'] > 0)
        x.norm().backward()
        an, bn = scale * np.eye(D) + a.detach().to_numpy(), b.detach().to_numpy()
        xn = np.linalg.solve(an, bn)
        gref = np.linalg.solve(an.T, xn / np.linalg.norm(xn))  # d|x|/db = A^{-T} x / |x|
        assert np.linalg.norm(b.grad().to_numpy() - gref) < tol * np.linalg.norm(gref)
        assert np.linalg.norm(a.grad().to_numpy() + np.outer(gref, xn)) < tol * np.linalg.norm(gref) * np.linalg.norm(xn)


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
