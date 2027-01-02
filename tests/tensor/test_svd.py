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
"""Tests for yastn.linalg.svd() and truncation of its singular values."""
import os
from itertools import product
import numpy as np
import pytest
import scipy.sparse.linalg
import yastn

tol = 1e-10  #pylint: disable=invalid-name

torch_test = pytest.mark.skipif("'torch' not in config.getoption('--backend')",
                                reason="Uses torch.autograd.gradcheck().")
numpy_test = pytest.mark.skipif("'np' not in config.getoption('--backend')",
                                reason="Limit test to numpy.")
randomized_test = pytest.mark.skipif("'torch' not in config.getoption('--backend')",
                                     reason="Uses torch.svd_lowrank().")

def svd_combine(a):
    """Decompose and contract a tensor using an SVD decomposition."""
    U, S, V = yastn.linalg.svd(a, axes=((3, 1), (2, 0)), sU=-1)
    US = yastn.tensordot(U, S, axes=(2, 0))
    USV = yastn.tensordot(US, V, axes=(2, 0))
    USV = USV.transpose(axes=(3, 1, 2, 0))
    assert yastn.norm(a - USV) < tol  # == 0.0
    assert all(x.is_consistent() for x in (a, U, S, V))

    onlyS = yastn.linalg.svd(a, axes=((3, 1), (2, 0)), sU=-1, compute_uv=False)
    assert yastn.norm(S - onlyS) < tol

    # Change the signature of the new leg and its placement.
    U, S, V = yastn.linalg.svd(a, axes=((3, 1), (2, 0)), sU=1, nU=False, Uaxis=0, Vaxis=-1, fix_signs=True)
    US = yastn.tensordot(S, U, axes=(0, 0))
    USV = yastn.tensordot(US, V, axes=(0, 2))
    USV = USV.transpose(axes=(3, 1, 2, 0))
    assert yastn.norm(a - USV) < tol  # == 0.0
    assert all(x.is_consistent() for x in (U, S, V))

    onlyS = yastn.linalg.svd(a, axes=((3, 1), (2, 0)), sU=1, nU=False, compute_uv=False)
    assert yastn.norm(S - onlyS) < tol


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_svd_basic(config_kwargs, remove_blocks):
    """Test SVD decomposition for various symmetries."""
    # dense
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    a = yastn.rand(config=config_dense, s=(-1, 1, -1, 1), D=[11, 12, 13, 21])
    svd_combine(a)

    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4)),
            yastn.Leg(config_U1, s=-1, t=(-2, 0, 2), D=(5, 6, 7)),
            yastn.Leg(config_U1, s=1, t=(-2, -1, 0, 1, 2), D=(6, 5, 4, 3, 2)),
            yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))]
    a = yastn.rand(config=config_U1, n=1, legs=legs)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    svd_combine(a)

    # U1 with a few blocks
    a = yastn.Tensor(config=config_U1, s=(-1, -1, 1, 1))
    a.set_block(ts=(1, 0, 1, 0), Ds=(2, 3, 4, 5), val='rand')
    a.set_block(ts=(0, 1, 0, 1), Ds=(3, 2, 5, 4), val='rand')
    a.set_block(ts=(0, 0, 0, 0), Ds=(3, 3, 5, 5), val='rand')
    svd_combine(a)

    # Z2xU1
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    legs = [yastn.Leg(config_Z2xU1, s=-1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(2, 3, 4, 5)),
            yastn.Leg(config_Z2xU1, s=-1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(5, 4, 3, 2)),
            yastn.Leg(config_Z2xU1, s=1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(2, 1, 3, 3)),
            yastn.Leg(config_Z2xU1, s=1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(1, 2, 3, 4))]
    a = yastn.ones(config=config_Z2xU1, legs=legs)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    svd_combine(a)

    # test svd of empty Tensor
    for config in [config_dense, config_U1, config_Z2xU1]:
        a = yastn.Tensor(config, s=(1, -1, 1))
        U, S, V = yastn.linalg.svd(a, axes=(0, (1, 2)))
        assert U.size == S.size == V.size == 0


def test_svd_Z3(config_kwargs):
    # Z3
    config_Z3 = yastn.make_config(sym='Z3', **config_kwargs)
    sset = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    nset = (0, 1, 2)
    sUset = (-1, 1)
    nUset = (True, False)
    for s, n, sU, nU in product(sset, nset, sUset, nUset):
        a = yastn.rand(config=config_Z3, s=s, n=n, t=[(0, 1, 2), (0, 1, 2)], D=[(2, 5, 3), (5, 2, 3)], dtype='complex128')
        U, S, V = yastn.linalg.svd(a, axes=(0, 1), sU=sU, nU=nU)
        assert yastn.norm(a - U @ S @ V) < tol  # == 0.0
        assert all(x.is_consistent() for x in (U, S, V))


def test_svd_complex(config_kwargs):
    """Test SVD decomposition and dtype propagation."""
    # dense
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    a = yastn.rand(config=config_dense, s=(-1, 1, -1, 1), D=[11, 12, 13, 21], dtype='complex128')
    U, S, V = yastn.linalg.svd(a, axes=((0, 1), (2, 3)), sU=-1)
    assert U.yastn_dtype == 'complex128'
    assert S.yastn_dtype == 'float64'

    US = yastn.tensordot(U, S, axes=(2, 0))  # here tensordot goes though broadcasting
    USV = yastn.tensordot(US, V, axes=(2, 0))
    assert yastn.norm(a - USV) < tol  # == 0.0

    SS = yastn.diag(S)
    assert SS.yastn_dtype == 'float64'
    US = yastn.tensordot(U, SS, axes=(2, 0))
    USV = yastn.tensordot(US, V, axes=(2, 0))
    assert yastn.norm(a - USV) < tol  # == 0.0

    svd_combine(a)


def test_svd_transpose_meta(config_kwargs):
    """Test SVD decomposition with meta-fusion and transposition."""
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.rand(config=config_U1, s=(-1, 1, 1, -1, 1,),
                  t=((0, 1), (0, 1), (0, 1), (0, 1), (0, 1)),
                  D=((1, 2), (3, 4), (5, 6), (7, 8), (9, 10)))
    #
    af = a.fuse_legs(axes=(2, (0, 1), (4, 3)), mode='meta')
    aff = af.fuse_legs(axes=((0, 2), 1), mode='meta')
    assert aff.trans == (2, 4, 3, 0, 1)
    #
    Uff, Sff, Vff = yastn.linalg.svd(aff, axes=(0, 1))
    USVff = Uff @ Sff @ Vff
    assert yastn.norm(USVff - aff) < tol  # == 0.0
    #
    U, S, V = yastn.linalg.svd(a, axes=((2, 4, 3), (0, 1)))
    Um = U.fuse_legs(axes=(0, (1, 2), 3), mode='meta')
    Um = Um.fuse_legs(axes=((0, 1), 2), mode='meta')
    Vm = V.fuse_legs(axes=(0, (1, 2)), mode='meta')
    assert yastn.norm(Uff - Um) < tol  # == 0.0
    assert yastn.norm(Sff - S) < tol  # == 0.0
    assert yastn.norm(Vff - Vm) < tol  # == 0.0


def test_svd_fix_signs(config_kwargs):
    """
    Check the fixing of phases of the columns in U.
    Make the largest-magnitude element in each column real and positive.
    """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    U = yastn.Tensor(config=config_U1, s=(-1, 1), dtype='complex128')
    S = yastn.Tensor(config=config_U1, s=(-1, 1), isdiag=True)
    V = yastn.Tensor(config=config_U1, s=(-1, 1), dtype='complex128')

    is2 = 0.5 ** 0.5
    U.set_block(ts=(0, 0), Ds=(3, 2), val= [[-is2, -1/2], [is2, -1/2], [0, is2 * 1j]])
    U.set_block(ts=(1, 1), Ds=(2, 2), val= [[0, 1j], [1, 0]])
    S.set_block(ts=(0, 0), Ds=(2, 2), val= [0.5, 0.2])
    S.set_block(ts=(1, 1), Ds=(2, 2), val= [0.3, 0.2])
    V.set_block(ts=(0, 0), Ds=(2, 2), val= [[0, 1], [1, 0]])
    V.set_block(ts=(1, 1), Ds=(2, 3), val= [[1, 0, 0], [0, 0.8j, 0.6]])

    Ufixed = yastn.Tensor(config=config_U1, s=(-1, 1), dtype='complex128')
    Ufixed.set_block(ts=(0, 0), Ds=(3, 2), val= [[is2, 1j / 2], [-is2, 1j / 2], [0, is2]])
    Ufixed.set_block(ts=(1, 1), Ds=(2, 2), val= [[0, 1], [1, 0]])

    USV = U @ S @ V
    for f in [yastn.svd_with_truncation, yastn.svd]:
        nU, nS, nV = f(USV, axis=(0, 1), fix_signs=True)
        nUSV = nU @ nS @ nV
        assert yastn.norm(nUSV - USV) < tol
        assert (nU - Ufixed).norm() < tol


def test_svd_lowrank_basic(config_kwargs):
    """Check low-rank SVD versus full-rank SVD with truncation."""
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1, 2, 3, 4, 5), D=(1, 2, 4, 8, 64, 128))
    config_U1.backend.random_seed(seed=0)  # fix seed for testing
    for dtype in ['float64', 'complex128']:
        a = yastn.rand(config=config_U1, legs=[leg.conj(), leg], dtype=dtype)
        #
        # Fix the singular values for testing; low-rank SVD can be unstable
        # for random matrices.
        U, S, V = yastn.linalg.svd(a)
        S = yastn.exp(-S)
        a = U @ (S / S.norm()) @ V
        #
        # Run the actual test.
        U1, S1, V1 = yastn.linalg.svd_with_truncation(a, D_block=3, fix_signs=True)
        U2, S2, V2 = yastn.linalg.svd(a, D_block=3, policy='lowrank', fix_signs=True)
        assert (S1 - S2).norm() < tol
        assert (U1 @ S1 @ V1 - U2 @ S2 @ V2).norm() < tol
        l1 = S1.get_legs(axes=0)
        l2 = S2.get_legs(axes=0)
        assert l1 == l2
        assert l1.t == ((0,), (1,), (2,), (3,), (4,), (5,))
        assert l1.D == (1, 2, 3, 3, 3, 3)
        assert U1.yastn_dtype == dtype
        assert S1.yastn_dtype == 'float64'
        assert V1.yastn_dtype == dtype
        assert U2.yastn_dtype == dtype
        assert S2.yastn_dtype == 'float64'
        assert V2.yastn_dtype == dtype


def test_svd_truncate_lowrank(config_kwargs):
    """Check SVD and lowrank SVD combined with truncation."""
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=1, t=(0, 1), D=(5, 6)),
            yastn.Leg(config_U1, s=1, t=(-1, 0), D=(5, 6)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4))]
    a = yastn.rand(config=config_U1, n=1, legs=legs)

    # Decompose the tensor and build a reference tensor from the factors.
    U, S, V = yastn.linalg.svd(a, axes=((0, 1), (2, 3)), sU=-1)

    # Fix the singular values explicitly so that truncation behavior is
    # deterministic and easy to reason about in the test.
    S.set_block(ts=(-2, -2), Ds=4, val=[2**(-ii - 6) for ii in range(4)])
    S.set_block(ts=(-1, -1), Ds=12, val=[2**(-ii - 2) for ii in range(12)])
    S.set_block(ts=(0, 0), Ds=25, val=[2**(-ii - 1) for ii in range(25)])

    a = yastn.ncon([U, S, V], [(-1, -2, 1), (1, 2), (2, -3, -4)])

    # First check that global truncation reduces the spectrum to the
    # requested total bond dimension. Here low-rank SVD driver is used.
    opts = {'tol': 0.01, 'D_block': 100, 'D_total': 12}
    _, S2, _ = yastn.linalg.svd_with_truncation(a, axes=((0, 1), (2, 3)), sU=-1, **opts, policy='lowrank')
    assert S2.get_shape() == (12, 12)

    # Then verify that truncation by charge produces the same result when
    # the left and right factors are split with different charge conventions.
    opts = {'D_block': {(0,): 2, (-1,): 0}, 'policy': 'lowrank'}
    U1, S1, V1 = yastn.linalg.svd_with_truncation(a, axes=((0, 1), (2, 3)), nU=True, sU=-1, **opts)
    assert S1.get_shape() == (2, 2)
    a1 = U1 @ S1 @ V1

    # Truncation by charge requires care when assigning charges to the
    # new factors, especially for different values of nU and sU.
    opts = {'D_block': {(1,): 2}, 'policy': 'lowrank'}
    U2, S2, V2 = yastn.linalg.svd_with_truncation(a, axes=((0, 1), (2, 3)), nU=False, sU=-1, **opts)
    assert S2.get_shape() == (2, 2)
    a2 = U2 @ S2 @ V2
    assert yastn.norm(a1 - a2) < tol


@pytest.mark.parametrize('policy', ['lowrank', 'block_arnoldi', pytest.param('randomized', marks=randomized_test)])
@pytest.mark.parametrize('sym, ts', [('U1', (-2, -1, 0, 1, 2)), ('Z3', (0, 1, 2))])
def test_svd_partial_dict_D_block(config_kwargs, sym, ts, policy):
    """Charges in dict D_block refer to charges of S, for partial and full SVD, and all signatures."""
    config = yastn.make_config(sym=sym, **config_kwargs)
    leg = yastn.Leg(config, s=1, t=ts, D=(16,) * len(ts))
    D_block = {(t,): t + 3 for t in range(-2, 3)}  # a different limit for each charge; from 1 to 5
    opts = {'block_arnoldi': {'thresh': 1},  # employ the partial solver also in small blocks
            'randomized': {'q': 16}}.get(policy, {})  # exact, if the number of random vectors is equal to the block size
    for s, n, sU, nU, dtype in product((1, -1), (0, 1), (1, -1), (True, False), ('float64', 'complex128')):
        a = yastn.rand(config=config, legs=[leg if s == 1 else leg.conj(), leg.conj() if s == 1 else leg], n=n, dtype=dtype)
        kwargs = {'sU': sU, 'nU': nU, 'D_block': D_block, 'fix_signs': True}
        U0, S0, V0 = yastn.svd_with_truncation(a, **kwargs)
        U1, S1, V1 = yastn.svd_with_truncation(a, policy=policy, **kwargs, **opts)
        l0, l1 = S0.get_legs(axes=1), S1.get_legs(axes=1)
        assert l0.s == sU
        assert l0.tD == {t: D_block[t] for t in l0.t}
        assert l0 == l1
        assert yastn.norm(S0 - S1) < tol
        assert yastn.norm(U0 @ S0 @ V0 - U1 @ S1 @ V1) < tol
        assert yastn.norm(U0 - U1) < 1e-6  # less accurate for close singular values
        assert yastn.norm(V0 - V1) < 1e-6


@pytest.mark.parametrize('policy', ['block_arnoldi', 'block_propack'])
@pytest.mark.parametrize('name', ['thresh', 'svds_thresh'])
def test_svd_partial_thresh(config_kwargs, monkeypatch, policy, name):
    """Partial solver is used in blocks where min(D) * thresh is not smaller than the number of requested singular values."""
    scipy_version = tuple(int(x) for x in scipy.__version__.split('.')[:2])
    if policy == 'block_propack' and scipy_version < (1, 13) and not os.environ.get('SCIPY_USE_PROPACK'):
        pytest.skip("scipy < 1.13 requires environment variable SCIPY_USE_PROPACK to use propack.")

    solved = []  # sizes of blocks where the partial solver was used
    svds = scipy.sparse.linalg.svds

    def recording_svds(A, *args, **kwargs):
        solved.append(min(A.shape))
        return svds(A, *args, **kwargs)

    monkeypatch.setattr(scipy.sparse.linalg, 'svds', recording_svds)

    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1, 2, 3), D=(3, 4, 16, 80))
    a = yastn.rand(config=config_U1, legs=[leg.conj(), leg])
    # fix the singular values; partial solvers can be unstable for random matrices.
    U, S, V = yastn.svd(a)
    S = yastn.exp(-S)
    a = U @ (S / S.norm()) @ V

    U0, S0, V0 = yastn.svd_with_truncation(a, D_block=3)
    for kwargs, expected in [({}, [80]),  # default thresh=0.1
                             ({name: 0}, []),
                             ({name: 0.01}, []),
                             ({name: 0.25}, [16, 80])]:
        solved.clear()
        U1, S1, V1 = yastn.svd_with_truncation(a, D_block=3, policy=policy, **kwargs)
        assert sorted(solved) == expected
        assert yastn.norm(S0 - S1) < tol
        assert yastn.norm(U0 @ S0 @ V0 - U1 @ S1 @ V1) < 1e-6  # singular vectors from propack are less accurate

    # full SVD is used if all singular values are requested; arpack solver cannot provide them.
    solved.clear()
    U1, S1, V1 = yastn.svd(a, D_block=3, policy=policy, **{name: 1})
    assert 3 not in solved and {16, 80} <= set(solved)
    assert yastn.norm(S0 - S1) < tol
    assert yastn.norm(U0 @ S0 @ V0 - U1 @ S1 @ V1) < 1e-6


@randomized_test
def test_svd_randomized_q(config_kwargs, monkeypatch):
    """Argument q sets the number of random vectors, within limits set by the block and the number of singular values."""
    import torch
    used = {}  # q used for each size of a block
    svd_lowrank = torch.svd_lowrank

    def recording_svd_lowrank(A, q=6, niter=2, M=None):
        used[min(A.shape)] = q
        return svd_lowrank(A, q=q, niter=niter, M=M)

    monkeypatch.setattr(torch, 'svd_lowrank', recording_svd_lowrank)

    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1, 2), D=(2, 5, 30))
    a = yastn.rand(config=config_U1, legs=[leg.conj(), leg])
    for kwargs, expected in [({}, {2: 2, 5: 5, 30: 6}),  # default is twice the number of singular values
                             ({'q': 10}, {2: 2, 5: 5, 30: 10}),
                             ({'q': 4}, {2: 2, 5: 4, 30: 4}),
                             ({'q': 1}, {2: 2, 5: 3, 30: 3}),
                             ({'q': 100}, {2: 2, 5: 5, 30: 30})]:
        used.clear()
        S = yastn.svd(a, D_block=3, policy='randomized', **kwargs)[1]
        assert used == expected
        assert S.get_legs(axes=0).D == (2, 3, 3)


@pytest.mark.xfail(reason='Converging SVD might depend on linear algebra backend', strict=False,
                   raises=(RuntimeError, np.linalg.LinAlgError))  # only no convergence; wrong result is a failure
def test_svd_ill_conditioned(config_kwargs):
    """ test svd on ill-conditioned matrix """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    fname = os.path.join(os.path.dirname(__file__), 'inputs/ill_conditioned_svd.npy')
    tensor_dict = np.load(fname, allow_pickle=True).item()
    tensor = yastn.from_dict(tensor_dict, config_U1)
    U, S, V = yastn.svd(tensor, axes=((0, 1), (2, 3)))
    assert (U @ S @ V - tensor).norm() < tol * tensor.norm()


def test_svd_tensor_charge_division(config_kwargs):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4)),
            yastn.Leg(config_U1, s=-1, t=(-2, 0, 2), D=(5, 6, 7)),
            yastn.Leg(config_U1, s=1, t=(-2, -1, 0, 1, 2), D=(6, 5, 4, 3, 2)),
            yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))]
    a = yastn.rand(config=config_U1, n=3, legs=legs)

    U1, S1, V1 = yastn.linalg.svd(a, axes=((0, 1), (2, 3)), nU=True, sU=1)
    US1 = yastn.tensordot(U1, S1, axes=(2, 0))
    USV1 = yastn.tensordot(US1, V1, axes=(2, 0))
    assert yastn.norm(a - USV1) < tol  # == 0.0
    assert U1.struct.n == (3,)
    assert V1.struct.n == (0,)
    assert S1.get_blocks_charge() == ((0, 0), (1, 1), (2, 2), (3, 3))

    U2, S2, V2 = yastn.linalg.svd(a, axes=((0, 1), (2, 3)), nU=False, sU=1)
    US2 = yastn.tensordot(U2, S2, axes=(2, 0))
    USV2 = yastn.tensordot(US2, V2, axes=(2, 0))
    assert yastn.norm(a - USV2) < tol  # == 0.0
    assert U2.struct.n == (0,)
    assert V2.struct.n == (3,)
    assert S2.get_blocks_charge() == ((-3, -3), (-2, -2), (-1, -1), (0, 0))

    assert all(abs(S2[(-3, -3)] - S1[(0, 0)]) < tol)


@pytest.mark.parametrize('nU', [True, False])
@pytest.mark.parametrize('mode', ['hard', 'meta'])
def test_svd_empty_group(config_kwargs, mode, nU):
    """ all legs in one of the groups; the other tensor has only the connecting leg """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(1, 2, 3))
    a = yastn.rand(config=config_U1, legs=[leg, leg, leg.conj()], n=1)
    a = a.fuse_legs(axes=((0, 1), 2), mode=mode).transpose(axes=(1, 0))

    U, S, V = yastn.svd(a, axes=((), (0, 1)), nU=nU, sU=-1)
    assert (U.ndim_n, S.get_shape(), V.ndim) == (1, (1, 1), 3)
    assert all(x.is_consistent() for x in (U, S, V))
    assert U.n == (a.n if nU else (0,))
    assert yastn.norm(U @ S @ V - a) < tol
    assert abs(S.trace().item() - a.norm().item()) < tol

    U, S, V = yastn.svd(a, axes=((0, 1), ()), nU=nU, sU=-1)
    assert (U.ndim, S.get_shape(), V.ndim_n) == (3, (1, 1), 1)
    assert all(x.is_consistent() for x in (U, S, V))
    assert V.n == ((0,) if nU else a.n)
    assert yastn.norm(U @ S @ V - a) < tol
    assert (V @ V.conj()).item() == pytest.approx(1)


@torch_test
@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_svd_backward_basic(config_kwargs, remove_blocks):
    import torch
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    for dtype in ["float64", "complex128"]:
        for p in ['inf', 'fro']:
            a = yastn.rand(config=config_U1, s=(-1, -1, 1, 1),
                    t=[(0, 1), (0, 1), (0, 1), (0, 1)],
                    D=[(2, 3), (2, 2), (1, 2), (2, 1)], dtype=dtype)
            a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)

            def test_f(data):
                a._data=data
                U, S, V = a.svd(axes=([0, 1], [2, 3]))
                return S.norm(p=p)

            op_args = (torch.randn_like(a.data,requires_grad=True), )
            test = torch.autograd.gradcheck(test_f, op_args, eps=1e-6, atol=1e-4)
            assert test


@torch_test
@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_svd_backward_truncate(config_kwargs, remove_blocks):
    import torch
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    for dtype in ["float64", "complex128"]:
        a = yastn.rand(config=config_U1, s=(-1, -1, 1, 1),
                      t=[(0, 1), (0, 1), (0, 1), (0, 1)],
                      D=[(2, 3), (2, 2), (1, 2), (2, 1)], dtype=dtype)
        a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)

        b = yastn.rand(config=config_U1, s=(-1, -1),
                      t=[(0, 1), (0, 1)],
                      D=[(1, 2), (2, 1)], dtype=dtype)

        c = yastn.rand(config=config_U1, s=(1, 1),
                      t=[(0, 1), (0, 1)],
                      D=[(2, 2), (2, 2)], dtype=dtype)

        def test_f(data):
            a._data=data
            U, S, Vh = a.svd_with_truncation(axes=([0, 1], [2, 3]), D_total=8)
            r = c.tensordot(U, axes=([0, 1], [0, 1]))
            r = r.tensordot(S, axes=(0, 0))
            r = r.tensordot(Vh, axes=(0, 0))
            r = r.tensordot(b, axes=([0, 1], [0, 1]))
            return r.to_number()

        op_args = (torch.randn_like(a.data, requires_grad=True),)
        test = torch.autograd.gradcheck(test_f, op_args, eps=1e-6, atol=1e-4)
        assert test


def _svd_backward_inputs(torch, m, n, dtype, fullrank_uv, support):
    """ SVD of a block with exact degeneracies (pairs, and zero singular values when rectangular)
    and cotangents supported on the triplets ``support``. """
    k = min(m, n)
    s = torch.linspace(2, 0.1, k, dtype=torch.float64)
    s[1], s[4], s[8] = s[0], s[5], s[9]  # degenerate pairs; support may split them
    if m != n:
        s[-2:] = 0
    Q1 = torch.linalg.qr(torch.randn(m, m, dtype=dtype))[0][:, :k]
    Q2 = torch.linalg.qr(torch.randn(n, n, dtype=dtype))[0][:, :k]
    A = (Q1 * s.to(dtype)) @ Q2.conj().T
    from yastn.backend.linalg.torch_svd_gesdd import SVDGESDD
    u, S, vh = SVDGESDD.forward(A, None, fullrank_uv, None, None)
    gu, gs, gvh = torch.zeros_like(u), torch.zeros_like(S), torch.zeros_like(vh)
    gu[:, support] = torch.randn(m, len(support), dtype=dtype)
    gvh[support, :] = torch.randn(len(support), n, dtype=dtype)
    gs[support] = torch.randn(len(support), dtype=torch.float64)
    return u, S, vh, gu, gs, gvh


@torch_test
@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
@pytest.mark.parametrize('m, n, fullrank_uv', [(30, 30, False), (30, 18, False), (18, 30, False), (30, 30, True)])
@pytest.mark.parametrize('support', ['empty', 'small', 'all'])
def test_svd_backward_kept_triplets(config_kwargs, monkeypatch, dtype, m, n, fullrank_uv, support):
    """ SVD backward from thin products over the triplets with a nonzero cotangent
    equals the full formula, including degenerate and zero singular values. """
    import torch
    from types import SimpleNamespace
    from yastn.backend.linalg.torch_svd_gesdd import SVDGESDD
    dtype = getattr(torch, dtype)
    k = min(m, n)
    support = {'empty': [], 'small': [0, 2, 3, 4, 9, k - 1], 'all': list(range(k))}[support]
    u, S, vh, gu, gs, gvh = _svd_backward_inputs(torch, m, n, dtype, fullrank_uv, support)
    ctx = SimpleNamespace(diagnostics=None,
                          saved_tensors=(u, S, vh, torch.tensor(1e-12, dtype=torch.float64), S.max()))
    cases = [(gu, gs, gvh), (None, gs, None)]
    if not torch.is_complex(gu):  # the full formula requires gu for complex blocks
        cases += [(None, gs, gvh), (gu, None, None)]
    for g in cases:
        with torch.no_grad():  # as in a backward without create_graph
            monkeypatch.setattr(SVDGESDD, 'kept_triplets_max_fraction', 0)
            ref = SVDGESDD.backward(ctx, *g)[0]
            monkeypatch.setattr(SVDGESDD, 'kept_triplets_max_fraction', 1)
            new = SVDGESDD.backward(ctx, *g)[0]
        assert new.shape == ref.shape == (m, n)
        assert (new - ref).norm() <= 1e-12 * max(ref.norm(), 1)
        if not support:
            assert new.norm() == 0


@torch_test
@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
def test_svd_backward_truncate_kept_triplets(config_kwargs, monkeypatch, dtype):
    """ Gradient through svd_with_truncation: the kept-triplets backward is used for
    blocks with few kept values and agrees with the full formula and with finite differences. """
    import torch
    import yastn.backend.linalg.torch_svd_gesdd as gesdd
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=-1, t=(0, 1), D=(3, 4)), yastn.Leg(config_U1, s=-1, t=(0, 1), D=(4, 3)),
            yastn.Leg(config_U1, s=1, t=(0, 1), D=(4, 3)), yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 5))]
    a = yastn.rand(config=config_U1, legs=legs, dtype=dtype)
    w = yastn.rand(config=config_U1, legs=legs, dtype=dtype)
    wU = yastn.rand(config=config_U1, legs=legs[:2] + [l.conj() for l in legs[:2]], dtype=dtype)

    def f(data):  # invariant under the phases of the singular vectors
        a._data = data
        U, S, Vh = a.svd_with_truncation(axes=([0, 1], [2, 3]), D_total=5)
        USVh = U.tensordot(S, axes=(2, 0)).tensordot(Vh, axes=(2, 0))
        UUh = U.tensordot(U.conj(), axes=(2, 2))
        return (yastn.vdot(w, USVh) + yastn.vdot(wU, UUh)).real

    calls = []
    kept = gesdd._backward_kept_triplets
    monkeypatch.setattr(gesdd, '_backward_kept_triplets', lambda *args: calls.append(args[-2].numel()) or kept(*args))
    data = a.data.clone().requires_grad_(True)
    grad_new, = torch.autograd.grad(f(data), data)
    assert calls and min(calls) < max(calls)  # several blocks, kept and fully truncated ones
    monkeypatch.setattr(gesdd.SVDGESDD, 'kept_triplets_max_fraction', 0)
    grad_ref, = torch.autograd.grad(f(data), data)
    assert (grad_new - grad_ref).norm() <= 1e-12 * grad_ref.norm()
    monkeypatch.setattr(gesdd.SVDGESDD, 'kept_triplets_max_fraction', 0.5)
    assert torch.autograd.gradcheck(f, (data,), eps=1e-6, atol=1e-5, fast_mode=True)  # random direction


@torch_test
def test_svd_second_derivative_zero_cotangent(config_kwargs):
    """ Hessian of (S - S0) ** 2 at its minimum, where all cotangents of the SVD are zero, but not their derivatives. """
    import torch
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(3, 4))
    a = yastn.rand(config=config_U1, legs=[leg, leg.conj()], dtype='float64')
    U0, S0, V0 = yastn.linalg.svd(a, axes=(0, 1))

    def f(data):
        S = yastn.linalg.svd(a._replace(data=data), axes=(0, 1))[1]
        return yastn.vdot(S - S0, S - S0) / 2

    data = a.data.clone().requires_grad_(True)
    grad, = torch.autograd.grad(f(data), data, create_graph=True)
    v = yastn.rand_like(a)
    Hv, = torch.autograd.grad((grad * v.data).sum(), data)
    # first-order change of S is dS = diag(U^H v V^H), so H v = U dS V
    dS = (U0.H @ v @ V0.H).diag()
    assert (a._replace(data=Hv) - U0 @ dS @ V0).norm() < tol


@torch_test
@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
def test_svd_devices(config_kwargs, request, dtype):
    """ svd_devices spreads the per-block SVDs over devices (``--devices``, default two CPU workers);
    factors (up to the phases of the singular vectors, which may differ between devices) and the
    gradient through svd_with_truncation equal those of the serial call. """
    import torch
    devices = (request.config.getoption("--devices") or 'cpu,cpu').split(',')
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=-1, t=(-2, -1, 0, 1, 2), D=(2, 3, 6, 4, 2)), yastn.Leg(config_U1, s=-1, t=(0, 1), D=(5, 3)),
            yastn.Leg(config_U1, s=1, t=(-2, -1, 0, 1, 2), D=(3, 4, 7, 3, 2)), yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 5))]
    a = yastn.rand(config=config_U1, legs=legs, dtype=dtype)
    w = yastn.rand(config=config_U1, legs=legs, dtype=dtype)
    axes = ([0, 1], [2, 3])

    def usv(U, S, V):
        return U.tensordot(S, axes=(2, 0)).tensordot(V, axes=(2, 0))

    U0, S0, V0 = yastn.linalg.svd(a, axes=axes)

    def check(U1, S1, V1):  # phase-invariant comparison with the serial factors
        for x0, x1 in ((U0, U1), (S0, S1), (V0, V1)):
            assert x0.struct == x1.struct and x1.device == a.device
        assert (S1 - S0).norm() <= 1e-12 * S0.norm()
        assert (usv(U1, S1, V1) - usv(U0, S0, V0)).norm() <= 1e-12 * a.norm()
        for X0, X1, ax in ((U0, U1, 2), (V0, V1, 0)):  # projectors onto the singular subspaces
            P0, P1 = X0.tensordot(X0.conj(), axes=(ax, ax)), X1.tensordot(X1.conj(), axes=(ax, ax))
            assert (P1 - P0).norm() <= 1e-10 * P0.norm()

    U1, S1, V1 = yastn.linalg.svd(a, axes=axes, svd_devices=devices)
    assert len(S0.get_blocks_charge()) > len(devices)  # more blocks than devices
    check(U1, S1, V1)
    for dev in (devices[0], torch.device(devices[0])):  # a single device, not wrapped in a list
        check(*yastn.linalg.svd(a, axes=axes, svd_devices=dev))

    def f(data, **kwargs):  # invariant under the phases of the singular vectors
        a._data = data
        U, S, V = a.svd_with_truncation(axes=axes, D_total=10, **kwargs)
        return yastn.vdot(w, usv(U, S, V)).real

    data = a.data.clone().requires_grad_(True)
    loss0, loss1 = f(data), f(data, svd_devices=devices)
    assert abs(float(loss1 - loss0)) <= 1e-12 * abs(float(loss0))
    g0, = torch.autograd.grad(loss0, data)
    g1, = torch.autograd.grad(loss1, data)
    assert g1.device == data.device and (g1 - g0).norm() <= 1e-10 * g0.norm()


@torch_test
@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
def test_svd_backward_no_blocks(config_kwargs, dtype):
    """ a tensor without blocks adds nothing to the gradient, and backward does not raise. """
    import torch
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    a = yastn.rand(config=config_U1, legs=[leg, leg.conj()], dtype=dtype)
    empty = yastn.Tensor(config=config_U1, s=(1, -1), dtype=dtype)
    a.requires_grad_(True)
    empty.requires_grad_(True)

    for svd in (yastn.svd, yastn.svd_with_truncation):
        U, S, V = svd(empty, axes=(0, 1))
        cost = a.norm() ** 2 + S.norm() ** 2 + (U @ S @ V).norm() ** 2
        grad_a, grad_empty = torch.autograd.grad(cost, (a.data, empty.data))
        assert torch.allclose(grad_a, 2 * a.data, rtol=tol, atol=tol)
        assert grad_empty.shape == (0,) and grad_empty.dtype == empty.data.dtype


def test_svd_partial_largest_gap_warns(config_kwargs):
    """ largest_gap needs the full spectrum: with a partial SVD policy it warns; eps_multiplet does not. """
    import warnings
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(4, 5, 4))
    a = yastn.rand(config=config_U1, legs=[leg, leg.conj()])
    opts = {'D_total': 5, 'k_block': 3, 'policy': 'lowrank'}
    with pytest.warns(RuntimeWarning, match='eps_multiplet'):
        yastn.linalg.svd_with_truncation(a, largest_gap=True, **opts)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        yastn.linalg.svd_with_truncation(a, eps_multiplet=1e-8, **opts)
        yastn.linalg.svd_with_truncation(a, largest_gap=True, D_total=5)


def test_svd_exceptions(config_kwargs):
    """ raising exceptions by svd(), and some corner cases. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=1, t=(0, 1), D=(5, 6)),
            yastn.Leg(config_U1, s=1, t=(-1, 0), D=(5, 6)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4))]
    a = yastn.rand(config=config_U1, legs=legs)

    with pytest.raises(yastn.YastnError, match="Invalid SVD solver/policy wrong_policy."):
        yastn.svd(a, axes=((0, 1), 2), policy='wrong_policy')
    with pytest.raises(yastn.YastnError, match="lowrank policy in svd requires passing argument"):
        yastn.svd(a, axes=((0, 1), 2), policy='lowrank')
    for policy in ('lowrank', 'block_arnoldi'):
        with pytest.raises(yastn.YastnError, match="compute_uv == False is supported only for policy='fullrank'"):
            yastn.svd(a, axes=((0, 1), 2), policy=policy, D_block=2, compute_uv=False)
    if 'torch' not in config_U1.backend.BACKEND_ID:
        with pytest.raises(yastn.YastnError, match="randomized policy in svd requires torch backend"):
            yastn.svd(a, axes=((0, 1), 2), policy='randomized', D_block=2)


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
