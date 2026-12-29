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
    _, res = yastn.lin_solver(lambda x: ah @ x, b, 0 * b, ncv=40, hermitian=True)
    assert res < 1e-10 * b.norm()
    #
    aw = 0.1 * a / 40 ** 0.5  # well conditioned 1 + aw
    f = lambda x: x + aw @ x
    _, res0, info0 = yastn.lin_solver(f, b, 0 * b, ncv=6, return_info=True)
    assert info0['restarts'] == 0 and info0['krylov_steps'] == 9 and not info0['converged']  # 1 + 1 + 6 + 1
    x, res, info = yastn.lin_solver(f, b, 0 * b, ncv=6, maxiter=20, tol=1e-13, return_info=True)
    assert info['converged'] and info['restarts'] > 0 and res < 1e-13 * b.norm() < res0
    assert (f(x) - b).norm() < 1e-12 * b.norm()
    #
    with pytest.raises(yastn.YastnError, match="maxiter should be"):
        yastn.lin_solver(f, b, 0 * b, maxiter=0)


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
        x, res = yastn.lin_solver(f, b, 0 * b, ncv=40)
        assert res.item() < 1e-12 * b.norm().item()
        assert (a @ x - b / scale).norm() < 1e-12 * (b / scale).norm()


@torch_test
def test_lin_solver_autograd(config_kwargs):
    """ Gradient of the norm of the solution with respect to b. """
    config = yastn.make_config(sym='none', **config_kwargs)
    config.backend.random_seed(seed=0)
    a = yastn.rand(config, s=(-1, 1), D=[6, 6])
    b = yastn.rand(config, s=(-1,), D=[6])
    b.requires_grad_(True)
    x, _ = yastn.lin_solver(lambda z: a @ z, b, 0 * b.detach(), ncv=6)
    x.norm().backward()
    an, bn = a.to_numpy(), b.detach().to_numpy()
    xn = np.linalg.solve(an, bn)
    gref = np.linalg.solve(an.T, xn / np.linalg.norm(xn))  # d|x|/db = A^{-T} x / |x|
    assert np.linalg.norm(b.grad().to_numpy() - gref) < 1e-10 * np.linalg.norm(gref)


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
