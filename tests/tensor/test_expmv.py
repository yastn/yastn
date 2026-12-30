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
""" Test function yastn.linalg.expmw() """
import math
import numpy as np
import pytest
import scipy.linalg
import yastn


def run_expmv(A, v, tau, tol, ncv, hermitian):
    """ tests of yastn.linalg.expmv() for calculating expm(tau * A) * v """
    if hermitian:
        A = (A + A.conj().transpose(axes=(2, 3, 0, 1))) / 2
    f = lambda x: yastn.tensordot(A, x, axes=((2, 3), (0, 1)))
    An = A.to_numpy()
    sA = An.shape
    An = An.reshape((sA[0] * sA[1], sA[2] * sA[3]))
    vn = v.to_numpy().reshape(-1)
    wn = scipy.linalg.expm(tau * An) @ vn

    out, info = yastn.expmv(f, v, tau, tol, ncv, hermitian=hermitian, normalize=False, return_info=True)
    assert out.are_independent(v)
    w = out.to_numpy().reshape(-1)
    normwn = np.linalg.norm(wn)
    err = np.linalg.norm(w - wn) / normwn if normwn > 0 else np.linalg.norm(w - wn)
    print(info, err)
    assert err <= tol

    if scipy.linalg.norm(vn) > 0:
        wn /= scipy.linalg.norm(wn)
        out = yastn.expmv(f, v, tau, tol, ncv, hermitian=hermitian, normalize=True)
        assert out.are_independent(v)
        w = out.to_numpy().reshape(-1)
        assert np.linalg.norm(w - wn) <= tol * np.linalg.norm(wn)
    else:
        with pytest.raises(yastn.YastnError):
            out = yastn.expmv(f, v, tau, tol, ncv, hermitian=hermitian, normalize=True)


@pytest.mark.parametrize("D, ncv, tau, tol", [(8, 5, 2., 1e-10), (8, 5, 2j, 1e-10), (8, 5, -2., 1e-10), (8, 5, -2j, 1e-10), (8, 5, 0, 1e-10), (4, 20, 2, 1e-10)])
def test_expmv(config_kwargs, D, ncv, tau, tol):
    """ initialize test of yastn.expmv() for various symmetries. """
    #
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    config_Z2 = yastn.make_config(sym='Z2', **config_kwargs)
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    #
    leg_dense = yastn.Leg(config_dense, s=1, D=[D])
    leg_Z2 = yastn.Leg(config_Z2, s=1, t=(0, 1), D=(D//2, D//2))
    leg_U1 = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(D//4, D//2, D//4))

    for cfg, leg in ((config_dense, leg_dense), (config_Z2, leg_Z2), (config_U1, leg_U1)):
        A = yastn.rand(config=cfg, legs=[leg.conj(), leg, leg, leg.conj()], dtype='complex128')
        v = yastn.rand(config=cfg, legs=[leg.conj(), leg], dtype='complex128')
        run_expmv(A, v, tau, tol, ncv, hermitian=True)
        run_expmv(A, v, tau, tol, ncv, hermitian=False)

    v0 = 0 * v
    A0 = 0 * A
    run_expmv(A0, v, tau, tol, ncv, hermitian=True)
    run_expmv(A0, v, tau, tol, ncv, hermitian=False)
    run_expmv(A, v0, tau, tol, ncv, hermitian=True)
    run_expmv(A, v0, tau, tol, ncv, hermitian=False)


@pytest.mark.parametrize("t, tol", [(2.0j, 1e-10), (2.0j, 1e-4), (-2.0j, 1e-10), (-2.0j, 1e-4), (2.0, 1e-10), (2.0, 1e-4), (-2.0, 1e-10), (-2.0, 1e-4)])
def test_expmv_tm(config_kwargs, t, tol):
    """ combining yastn.expmv() with more complicated contraction """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(2, 3, 4)),
            yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4))]
    a = yastn.rand(config=config_U1, legs=legs)

    # dense transfer matrix build from a
    tm = yastn.ncon([a, a.conj()], [(-1, 1, -3), (-2, 1, -4)])
    tm = tm.fuse_legs(axes=((0, 1), (2, 3)))
    tmn = tm.to_numpy()

    ## initializing random tensor matching TM, with extra leg carrying charges; this are independent blocks in calculation
    legs = [a.get_legs(2).conj(), a.get_legs(2), yastn.Leg(a.config, s=1, t=(-2, -1, 0, 1, 2), D=(1, 1, 1, 1, 1))]
    v = yastn.rand(config=a.config, legs=legs, dtype='float64')

    vn = np.sum(v.fuse_legs(axes=[(0, 1), 2]).to_numpy(), axis=1)
    wn1 = scipy.linalg.expm(t * tmn) @ vn

    f = lambda x : yastn.ncon([a, a.conj(), x], [(-1, 1, 2), (-2, 1, 3), (2, 3, -3)])
    out, info = yastn.expmv(f, v, t, tol, return_info=True)
    assert out.are_independent(v)

    wn2 = np.sum(out.fuse_legs(axes=[(0, 1), 2]).to_numpy(), axis=1)
    err = np.linalg.norm(wn1 - wn2) / np.linalg.norm(wn1)
    print(info, err)
    assert err < tol


@pytest.mark.parametrize("hermitian", [True, False])
def test_expmv_new_blocks(config_kwargs, hermitian, tol=1e-10):
    """
    f(v) has blocks absent in v, so the Krylov space is larger than v.size.
    Regression test: expmv used to cap the Krylov space at v.size and did not converge.
    """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    L, tau = 40, 4.
    #
    # a particle hopping on L sites; site k is the block (k, -k) of a tensor with legs (a, b) and total charge 0
    A = yastn.Tensor(config=config_U1, s=(1, 1, -1, -1), dtype='complex128')  # legs (a, b, a*, b*)
    for k in range(L - 1):
        A.set_block(ts=(k + 1, -k - 1, k, -k), Ds=(1, 1, 1, 1), val=1)
        A.set_block(ts=(k, -k, k + 1, -k - 1), Ds=(1, 1, 1, 1), val=1)
    f = lambda x: yastn.tensordot(A, x, axes=((2, 3), (0, 1)))
    #
    v = yastn.Tensor(config=config_U1, s=(1, 1), dtype='complex128')
    v.set_block(ts=(0, 0), Ds=(1, 1), val=1)  # particle on site 0
    assert v.size == 1
    #
    out = yastn.expmv(f, v, -1j * tau, tol=tol, hermitian=hermitian)
    #
    Hn = np.diag(np.ones(L - 1), 1) + np.diag(np.ones(L - 1), -1)
    wn = scipy.linalg.expm(-1j * tau * Hn)[:, 0]
    legs = {0: yastn.Leg(config_U1, s=1, t=range(L), D=(1,) * L),
            1: yastn.Leg(config_U1, s=1, t=range(-L + 1, 1), D=(1,) * L)}
    w = np.fliplr(out.to_numpy(legs=legs)).diagonal()  # charge -k of leg b is at position L - 1 - k
    assert np.linalg.norm(w - wn) < tol
    assert out.size > 10  # more blocks than v, and than the default ncv


@pytest.mark.parametrize("hermitian", [True, False])
@pytest.mark.parametrize("t, coupling", [(30., 1e-7), (10., 1e-7), (60., 1e-9), (30j, 1e-7)])
def test_expmv_weak_coupling(config_kwargs, t, coupling, hermitian, tol=1e-6):
    """
    v is an eigenvector, weakly coupled to the rest of the space, which can grow faster during the evolution.
    Regression test: the growth of the neglected part was not included in the error, and a residual below tol was taken
    as a happy breakdown, neglected over the whole time t.
    """
    config = yastn.make_config(sym='none', **config_kwargs)
    D = 40
    for seed in range(20):
        rng = np.random.default_rng(seed)
        Hn = rng.normal(size=(D, D)) / (2 * D) ** 0.5
        if hermitian:
            Hn = (Hn + Hn.T) / 2 ** 0.5
        Hn[0, :], Hn[:, 0] = 0, 0
        Hn[0, 0] = 1.
        Hn[0, 1:] = Hn[1:, 0] = coupling * rng.normal(size=D - 1) / D ** 0.5
        A = yastn.Tensor(config=config, s=(-1, 1))
        A.set_block(Ds=(D, D), val=Hn)
        v = yastn.Tensor(config=config, s=(-1,))
        v.set_block(Ds=(D,), val=np.eye(D)[0])
        out, info = yastn.expmv(lambda x: A @ x, v, t, tol=tol, ncv=5, hermitian=hermitian, return_info=True)
        wn = scipy.linalg.expm(t * Hn)[:, 0]
        error = np.linalg.norm(out.to_numpy() - wn) / np.linalg.norm(wn)
        assert error < 3 * tol  # tol is a target, with the error estimated from the Krylov space
        assert error < 1.1 * info['error'] < 30 * tol


def tridiagonal(config, diagonal, offdiagonal, dtype='float64'):
    """ Symmetric tridiagonal matrix, the first basis vector, and the matrix as numpy array. """
    An = np.diag(diagonal) + np.diag(offdiagonal, 1) + np.diag(offdiagonal, -1)
    D = len(An)
    A = yastn.Tensor(config=config, s=(-1, 1), dtype=dtype)
    A.set_block(Ds=(D, D), val=An)
    v = yastn.Tensor(config=config, s=(-1,), dtype=dtype)
    v.set_block(Ds=(D,), val=np.eye(D)[0])
    return A, v, An


@pytest.mark.parametrize("opts", [{}, {'ncv': 1}, {'ncv': 1, 'ncv_max': 14}])
@pytest.mark.parametrize("hermitian", [True, False])
def test_expmv_accidental_convergence(config_kwargs, opts, hermitian, tol=1e-10):
    """
    A single estimate of the error can be small, although the Krylov space is not sufficient.
    Regression test: such results were accepted, with an error up to the norm of the result.
    """
    config = yastn.make_config(sym='none', **config_kwargs)
    #
    # Spin of dimension d, coupled to a chain by its last state. The spin alone returns to the initial state after time 2 pi,
    # and its probability to be in the last state, integrated with the phase, vanishes.
    for d in (4, 10, 14):
        spin = np.sqrt(np.arange(1, d) * np.arange(d - 1, 0, -1)) / 2
        A, v, An = tridiagonal(config, np.zeros(d + 20), np.concatenate([spin, np.ones(20)]))
        for t in (2j * np.pi, 4j * np.pi):
            out, info = yastn.expmv(lambda x: A @ x, v, t, tol=tol, hermitian=hermitian, return_info=True, **opts)
            assert np.linalg.norm(out.to_numpy() - scipy.linalg.expm(t * An)[:, 0]) < tol
            assert info['converged'] and info['ncv'] <= opts.get('ncv_max', 30)
    if 'ncv_max' in opts:
        return
    #
    # chain with a weak link after p sites; the part behind the link grows faster
    for p in range(3, 13):
        for weak in (1e-3, 1e-5):
            A, v, An = tridiagonal(config, [0] * p + [2] * 20, [0.5] * (p - 1) + [weak] + [0.5] * 19)
            out, info = yastn.expmv(lambda x: A @ x, v, 5., tol=tol, hermitian=hermitian, return_info=True, **opts)
            wn = scipy.linalg.expm(5. * An)[:, 0]
            error = np.linalg.norm(out.to_numpy() - wn) / np.linalg.norm(wn)
            assert error < tol and error < info['error']


@pytest.mark.parametrize("dtype, tols", [('float64', (1e-6, 1e-10, 1e-16)), ('float32', (1e-3, 1e-8))])
@pytest.mark.parametrize("ncv_max", [None, 16])
@pytest.mark.parametrize("hermitian", [True, False])
def test_expmv_error_estimate(config_kwargs, dtype, tols, ncv_max, hermitian):
    """
    info['error'] is not below the true error, also for tol below rounding errors, and for errors growing during the evolution.
    Regression test: for a small overlap of v with the dominant eigenvectors, the true error was up to 1e6 times larger.
    """
    config = yastn.make_config(sym='none', **config_kwargs)
    D = 50
    S = np.linspace(-1, 1, D)
    for seed, overlap in enumerate((1, 1e-3, 1e-6)):
        rng = np.random.default_rng(seed)
        U, _ = np.linalg.qr(rng.normal(size=(D, D)))
        A = yastn.Tensor(config=config, s=(-1, 1), dtype=dtype)
        A.set_block(Ds=(D, D), val=U @ np.diag(S) @ U.T)
        v = yastn.Tensor(config=config, s=(-1,), dtype=dtype)
        v.set_block(Ds=(D,), val=U @ (rng.normal(size=D) * np.where(S > 0.3, overlap, 1)))
        # the reference is for the matrix and vector rounded to dtype
        An, vn = A.to_numpy().astype('float64'), v.to_numpy().astype('float64')
        for t in (5., 40., 10j):
            wn = scipy.linalg.expm(t * An) @ vn
            for tol in tols:
                out, info = yastn.expmv(lambda x: A @ x, v, t, tol=tol, ncv_max=ncv_max, hermitian=hermitian, return_info=True)
                error = np.linalg.norm(out.to_numpy() - wn) / np.linalg.norm(wn)
                assert error < 2 * info['error'] + 50 * np.finfo(dtype).eps  # rounding errors in the projected problem
                assert info['converged'] == (info['error'] <= info['tol'])
                assert info['tol'] == max(tol, 20 * np.finfo(dtype).eps)
                if overlap == 1 and tol > 1e-12 and not (dtype == 'float32' and tol < 1e-6):
                    assert info['converged']


@pytest.mark.parametrize("tol", [1e-6, 1e-10])
@pytest.mark.parametrize("ncv_max", [None, 12])
def test_expmv_decreasing_norm(config_kwargs, ncv_max, tol):
    """ The error is relative to the norm of the result, also if it is much smaller than the norm of v (non-normal f). """
    config = yastn.make_config(sym='none', **config_kwargs)
    # Two chains, both decaying with rate g. The first one is driven by the second one, so that <v|f|v> = 0,
    # and the decay is not included in the shift by <v|f|v>, used in expmv.
    D, g, t = 30, 10., 2.
    An = np.diag([-g] * (2 * D)) + np.diag([2 * g] * D, D)
    for chain in (range(D - 1), range(D, 2 * D - 1)):
        for i in chain:
            An[i, i + 1] = An[i + 1, i] = 0.5
    vn = np.zeros(2 * D)
    vn[[0, D]] = 1
    A = yastn.Tensor(config=config, s=(-1, 1))
    A.set_block(Ds=An.shape, val=An)
    v = yastn.Tensor(config=config, s=(-1,))
    v.set_block(Ds=vn.shape, val=vn)
    wn = scipy.linalg.expm(t * An) @ vn
    assert np.linalg.norm(wn) < 1e-6 * np.linalg.norm(vn)
    out, info = yastn.expmv(lambda x: A @ x, v, t, tol=tol, ncv_max=ncv_max, return_info=True)
    error = np.linalg.norm(out.to_numpy() - wn) / np.linalg.norm(wn)
    assert error < tol and error < info['error']


@pytest.mark.parametrize("t", [0.1, -0.1, 0.1j])
@pytest.mark.parametrize("hermitian", [True, False])
def test_expmv_correction(config_kwargs, t, hermitian):
    """ The result includes the leading contribution of the next Krylov vector, outside of the Krylov space. """
    config = yastn.make_config(sym='none', **config_kwargs)
    # Krylov vectors are consecutive sites of the chain
    A, v, An = tridiagonal(config, np.zeros(10), np.ones(9))
    wn = scipy.linalg.expm(t * An)[:, 0]
    for m in (2, 3, 4):
        out, info = yastn.expmv(lambda x: A @ x, v, t, tol=1., ncv=m, ncv_max=m, hermitian=hermitian, return_info=True)
        assert info['steps'] == 1 and info['ncv'] == m
        assert abs(out.to_numpy()[m] / wn[m] - 1) < 0.01


def test_backend_expm(config_kwargs):
    """
    Exponent of a tridiagonal matrix; its smallest elements are used to estimate the error in expmv.
    Regression test: they were too small or zero for torch, as the Taylor series was truncated for a small norm of the matrix.
    """
    config = yastn.make_config(sym='none', **config_kwargs)
    for m in (6, 10):
        for x in (0.01, 0.03, 0.1):
            A = yastn.zeros(config=config, s=(1, -1), D=(m + 1, m + 1))
            A[()][range(1, m + 1), range(m)] = x
            F = config.backend.to_numpy(config.backend.expm(A[()]))
            ref = np.array([x ** n / math.factorial(n) for n in range(m + 1)])
            assert all(F[:, 0] > 0.9 * ref)
            assert np.allclose(F[:, 0], ref, rtol=0, atol=1e-15)


@pytest.mark.parametrize("hermitian", [True, False])
def test_expmv_ncv_max(config_kwargs, hermitian, tol=1e-10):
    """ Convergence is tested from dimension ncv up to ncv_max, where the time step is shortened. """
    config = yastn.make_config(sym='none', **config_kwargs)
    A, v, An = tridiagonal(config, np.zeros(60), np.ones(59))
    calls = []

    def f(x):
        calls.append(1)
        return A @ x

    def run(t, **opts):
        calls.clear()
        out, info = yastn.expmv(f, v, t, tol=tol, hermitian=hermitian, return_info=True, **opts)
        assert np.linalg.norm(out.to_numpy() - scipy.linalg.expm(t * An)[:, 0]) < tol
        assert info['krylov_steps'] == len(calls) and info['converged'] and info['tol'] == tol
        return info

    info = run(3j)
    ncv = info['ncv']
    assert info['steps'] == 1 and len(calls) == ncv < 30
    # test of convergence has to pass in three consecutive dimensions
    assert run(3j, ncv=ncv - 2)['ncv'] == ncv
    assert run(3j, ncv=ncv - 1)['ncv'] == ncv + 1
    assert run(3j, ncv=35)['ncv'] == 35  # ncv_max is equal to ncv
    assert run(3j, ncv=35, ncv_max=40)['ncv'] == 37
    assert run(1e-3j)['ncv'] == 7  # the default ncv is 5
    # shorter time steps
    for ncv_max in (8, 12, ncv - 1):
        info = run(3j, ncv_max=ncv_max)
        assert info['ncv'] == ncv_max and info['steps'] > 1 and len(calls) <= ncv_max * info['steps']
    #
    for opts, match in (({'ncv': 0}, "ncv and ncv_max should be"), ({'ncv_max': 0}, "ncv and ncv_max should be"),
                        ({'ncv': 12, 'ncv_max': 11}, "ncv_max should not be smaller than ncv"),
                        ({'ncv_max': 1}, "ncv_max should be at least 2")):
        with pytest.raises(yastn.YastnError, match="expmv: " + match):
            yastn.expmv(f, v, 1j, **opts)
    with pytest.raises(yastn.YastnError, match="expmv: time step is negligible"):
        yastn.expmv(f, v, 1e18j, hermitian=hermitian)


@pytest.mark.parametrize("hermitian", [True, False])
def test_expmv_not_finite(config_kwargs, hermitian):
    """ nan or inf in v, f(v), or t raises an exception. Regression test: expmv used to loop forever. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(4, 4))
    A = yastn.rand(config=config_U1, legs=[leg, leg.conj()])
    A = A + A.H
    v = yastn.rand(config=config_U1, legs=[leg])
    for value in (float('nan'), float('inf')):
        v_bad, A_bad = v.copy(), A.copy()
        v_bad[(0,)][1] = value
        A_bad[(0, 0)][1, 2] = value
        with pytest.raises(yastn.YastnError, match="Krylov space: .*nan or inf"):
            yastn.expmv(lambda x: A @ x, v_bad, 0.1, hermitian=hermitian)
        with pytest.raises(yastn.YastnError, match="Krylov space: .*nan or inf"):
            yastn.expmv(lambda x: A_bad @ x, v, 0.1, hermitian=hermitian)
        with pytest.raises(yastn.YastnError, match="expmv: t should be a finite number"):
            yastn.expmv(lambda x: A @ x, v, value, hermitian=hermitian)


@pytest.mark.parametrize("dtype, t, tol", [('float64', 1000., 1e-10), ('float64', -1000., 1e-10),
                                           ('float32', 1e5, 1e-4), ('float32', -1e5, 1e-4)])
@pytest.mark.parametrize("ncv", [5, 20])
@pytest.mark.parametrize("hermitian", [True, False])
def test_expmv_long_time(config_kwargs, dtype, t, tol, ncv, hermitian):
    """
    exp(t A) v is outside of the range of floating-point numbers, but the normalized result is well defined.
    Regression test: expmv used to loop forever, raise OverflowError, or return nan.
    In single precision, it never finished because of scipy.linalg.expm.
    """
    config = yastn.make_config(sym='none', **config_kwargs)
    D = 8
    U, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(D, D)))
    vn = np.ones(D) / D ** 0.5
    wn = U[:, -1 if t > 0 else 0]  # dominant eigenvector of the first matrix
    for An, ref in ((U @ np.diag(np.linspace(-1, 1, D)) @ U.T, wn * np.sign(wn @ vn)),  # overflow
                    (2 * np.eye(D), vn)):  # overflow for t > 0, underflow for t < 0
        A = yastn.Tensor(config=config, s=(-1, 1), dtype=dtype)
        A.set_block(Ds=(D, D), val=An)
        v = yastn.Tensor(config=config, s=(-1,), dtype=dtype)
        v.set_block(Ds=(D,), val=vn)
        out = yastn.expmv(lambda x: A @ x, v, t, tol=tol, ncv=ncv, hermitian=hermitian, normalize=True)
        assert np.linalg.norm(out.to_numpy() - ref) < tol


@pytest.mark.parametrize("dtype, t, tol", [('float64', 2000., 1e-10), ('float64', -10., 1e-10),
                                           ('float32', 100., 1e-4), ('complex64', 5j, 1e-4)])
@pytest.mark.parametrize("hermitian", [True, False])
def test_expmv_small_space(config_kwargs, dtype, t, tol, hermitian):
    """ Krylov space of the size of the entire space, which has to be detected for each precision of data. """
    config = yastn.make_config(sym='none', **config_kwargs)
    for D, ncv in ((1, 5), (4, 3), (4, 15), (8, 15)):
        for seed in range(6):
            rng = np.random.default_rng(seed)
            An, vn = rng.normal(size=(D, D)) / D ** 0.5, rng.normal(size=D)
            if hermitian:
                An = (An + An.T) / 2 ** 0.5
            A = yastn.Tensor(config=config, s=(-1, 1), dtype=dtype)
            A.set_block(Ds=(D, D), val=An)
            v = yastn.Tensor(config=config, s=(-1,), dtype=dtype)
            v.set_block(Ds=(D,), val=vn)
            out, info = yastn.expmv(lambda x: A @ x, v, t, tol=tol, ncv=ncv, hermitian=hermitian,
                                    normalize=True, return_info=True)
            growth = np.linalg.eigvals(t * An).real.max()  # to avoid overflow in the reference
            wn = scipy.linalg.expm(t * An - growth * np.eye(D)) @ vn
            assert np.linalg.norm(out.to_numpy() - wn / np.linalg.norm(wn)) < 3 * tol
            assert out.yastn_dtype == dtype
            assert info['krylov_steps'] < 100


@pytest.mark.parametrize("t", [5., -5., 5j, 3 - 4j])
@pytest.mark.parametrize("hermitian", [True, False])
def test_expmv_offset(config_kwargs, t, hermitian, tol=1e-10):
    """
    Adding a constant to f multiplies the result by a number, which can be very small or very large.
    It should not affect the relative error or the number of executions of f.
    Regression test: the error was not relative to the norm of the result, and Arnoldi vectors were not orthogonal.
    """
    config = yastn.make_config(sym='none', **config_kwargs)
    rng = np.random.default_rng(0)
    D = 100
    U, _ = np.linalg.qr(rng.normal(size=(D, D)))
    S, vn = np.linspace(-1, 1, D), rng.normal(size=D)
    v = yastn.Tensor(config=config, s=(-1,))
    v.set_block(Ds=(D,), val=vn)
    krylov_steps = {}
    for offset in (0, 20, -20):
        A = yastn.Tensor(config=config, s=(-1, 1))
        A.set_block(Ds=(D, D), val=U @ np.diag(S + offset) @ U.T)
        out, info = yastn.expmv(lambda x: A @ x, v, t, tol=tol, hermitian=hermitian, return_info=True)
        wn = U @ (np.exp(t * (S + offset)) * (U.T @ vn))
        assert np.linalg.norm(out.to_numpy() - wn) < tol * np.linalg.norm(wn)
        assert info['error'] < 2 * tol
        krylov_steps[offset] = info['krylov_steps']
    assert max(krylov_steps.values()) <= 1.5 * krylov_steps[0]


@pytest.mark.parametrize("t", [300., -300.])
@pytest.mark.parametrize("hermitian", [True, False])
def test_expmv_many_steps(config_kwargs, t, hermitian, tol=1e-10):
    """
    Evolution converging to the dominant eigenvector in many time steps, where Lanczos vectors lose orthogonality.
    Regression test: the norm of the vector was drifting away from 1, amplified with each step.
    """
    config = yastn.make_config(sym='none', **config_kwargs)
    rng = np.random.default_rng(0)
    D = 100
    U, _ = np.linalg.qr(rng.normal(size=(D, D)))
    S, vn = np.linspace(-1, 1, D), rng.normal(size=D)
    S[0], S[-1] = -2, 2
    A = yastn.Tensor(config=config, s=(-1, 1))
    A.set_block(Ds=(D, D), val=U @ np.diag(S) @ U.T)
    v = yastn.Tensor(config=config, s=(-1,))
    v.set_block(Ds=(D,), val=vn)
    wn = U @ (np.exp(t * S - abs(2 * t)) * (U.T @ vn))
    out, info = yastn.expmv(lambda x: A @ x, v, t, tol=1e-12, hermitian=hermitian, normalize=True, return_info=True)
    assert abs(out.norm() - 1) < tol
    assert np.linalg.norm(out.to_numpy() - wn / np.linalg.norm(wn)) < tol
    assert info['krylov_steps'] < 300


@pytest.mark.skipif("'torch' not in config.getoption('--backend')", reason="Uses torch.autograd.")
@pytest.mark.parametrize("t", [0.7, -0.5j, 8.])
@pytest.mark.parametrize("hermitian", [True, False])
def test_expmv_autograd(config_kwargs, t, hermitian):
    """ Gradient of the overlap of the result with a fixed vector, with respect to the operator and the vector. """
    config = yastn.make_config(sym='none', **config_kwargs)
    rng = np.random.default_rng(0)
    D, eps = 6, 1e-5
    An, vn, un = rng.normal(size=(D, D)) / 4, rng.normal(size=D), rng.normal(size=D)
    dAn, dvn = rng.normal(size=(D, D)), rng.normal(size=D)
    if hermitian:
        An, dAn = (An + An.T) / 2, (dAn + dAn.T) / 2
    A, dA, v, dv, u = (yastn.Tensor(config=config, s=(-1, 1)[:x.ndim]) for x in (An, dAn, vn, dvn, un))
    for x, xn in ((A, An), (dA, dAn), (v, vn), (dv, dvn), (u, un)):
        x.set_block(Ds=xn.shape, val=xn)
    A.requires_grad_(True)
    v.requires_grad_(True)
    out = yastn.expmv(lambda x: A @ x, v, t, ncv=4, hermitian=hermitian)  # Krylov space smaller than D
    abs(u.vdot(out)).backward()
    g = lambda x: abs(un @ scipy.linalg.expm(t * (An + x * dAn)) @ (vn + x * dvn))
    ref = (g(eps) - g(-eps)) / (2 * eps)
    assert abs(A.grad().vdot(dA).real + v.grad().vdot(dv).real - ref) < 1e-7 * abs(ref)


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
