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
""" yastn.linalg.svd() and truncation of its singular values """
import pytest
import yastn

tol = 1e-10  #pylint: disable=invalid-name
seed = 22

torch_test = pytest.mark.skipif("'torch' not in config.getoption('--backend')",
                                reason="Uses torch.autograd.gradcheck().")

def eig_combine(a):
    """ decompose and contracts tensor using svd decomposition """
    U, S, V = yastn.linalg.eig(a, axes=((3, 1), (2, 0)), sU=-1)
    US = yastn.tensordot(U, S, axes=(2, 0))
    USV = yastn.tensordot(US, V, axes=(2, 0))
    USV = USV.transpose(axes=(3, 1, 2, 0))
    assert yastn.norm(a - USV) < tol  # == 0.0
    assert all(x.is_consistent() for x in (a, U, S, V))

    onlyS = yastn.linalg.eig(a, axes=((3, 1), (2, 0)), sU=-1, compute_uv=False)
    assert yastn.norm(S - onlyS) < tol

    # changes signature of new leg; and position of new leg
    U, S, V = yastn.linalg.eig(a, axes=((3, 1), (2, 0)), sU=1, Uaxis=0, Vaxis=-1, fix_signs=True)
    US = yastn.tensordot(S, U, axes=(0, 0))
    USV = yastn.tensordot(US, V, axes=(0, 2))
    USV = USV.transpose(axes=(3, 1, 2, 0))
    assert yastn.norm(a - USV) < tol  # == 0.0
    assert all(x.is_consistent() for x in (U, S, V))

    onlyS = yastn.linalg.eig(a, axes=((3, 1), (2, 0)), sU=1, compute_uv=False)
    assert yastn.norm(S - onlyS) < tol


def test_eig_basic(config_kwargs):
    """ test svd decomposition for various symmetries """
    # dense
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    config_dense.backend.random_seed(seed=seed)

    a = yastn.rand(config=config_dense, s=(-1, 1, -1, 1), D=[11, 11, 13, 13])
    eig_combine(a)

    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(2, 3, 4)),
            yastn.Leg(config_U1, s=-1, t=(-1, 0, 1), D=(2, 3, 4)),
            yastn.Leg(config_U1, s=1, t=(-2, 0, 2), D=(2, 3, 4)),
            yastn.Leg(config_U1, s=-1, t=(-2, 0, 2), D=(2, 3, 4))]
    a = yastn.rand(config=config_U1, n=0, legs=legs)
    eig_combine(a)

    # test eig of empty Tensor
    for config in [config_dense, config_U1]:
        a = yastn.Tensor(config, s=(-1, 1))
        U, S, V = yastn.linalg.eig(a, axes=(0, 1))
        assert U.size == S.size == V.size == 0


def test_eig_transpose_meta(config_kwargs):
    """ test eig decomposition with meta-fuse and transpose """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.rand(config=config_U1, s=(-1, 1, 1, -1),
                  t=((0, 1), (0, 1), (0, 1), (0, 1)),
                  D=((1, 2), (3, 4), (1, 2), (3, 4)))
    #
    af = a.fuse_legs(axes=((1, 2), (3, 0)), mode='meta')
    assert af.trans == (1, 2, 3, 0)
    #
    aft = af.transpose(axes=(1, 0))
    Uf, Sf, Vf = yastn.linalg.eig(aft, axes=(1, 0))
    USVf = Uf @ Sf @ Vf
    assert yastn.norm(USVf - af) < tol  # == 0.0
    #
    U, S, V = yastn.linalg.eig(a, axes=((1, 2), (3, 0)))
    Um = U.fuse_legs(axes=((0, 1), 2), mode='meta')
    Vm = V.fuse_legs(axes=(0, (1, 2)), mode='meta')
    assert yastn.norm(Uf - Um) < tol  # == 0.0
    assert yastn.norm(Sf - S) < tol  # == 0.0
    assert yastn.norm(Vf - Vm) < tol  # == 0.0


def test_eig_repeated_eigenvalues(config_kwargs):
    """ left and right eigenvectors of a repeated eigenvalue have to be biorthogonal """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.Tensor(config=config_U1, s=(1, -1), dtype='float64')
    # blocks are diagonalizable, but not symmetric
    a.set_block(ts=(0, 0), Ds=(3, 3), val=[[0, 1, 0], [0, 1, 0], [1, -1, 1]])  # eigenvalues 1, 1, 0
    a.set_block(ts=(1, 1), Ds=(3, 3), val=[[-1, 1, 0], [0, 0, 0], [1, -1, 0]])  # eigenvalues -1, 0, 0
    a.set_block(ts=(2, 2), Ds=(3, 3), val=[[2, 0, 1], [0, 2, 1], [0, 0, 1]])  # eigenvalues 2, 2, 1

    for b in (a, (1 + 2j) * a):
        U, S, V = yastn.linalg.eig(b, axes=(0, 1))
        assert yastn.norm(U @ S @ V - b) < tol
        VU = V @ U
        assert yastn.norm(VU - yastn.eye(config_U1, legs=VU.get_legs(), isdiag=False)) < tol


@pytest.mark.xfail(reason='Raising error might depend on linear algebra backend', strict=False)
def test_eig_degeneracy_fail(config_kwargs):
    # Z2xU1
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    legs = [yastn.Leg(config_Z2xU1, s=-1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(1, 2, 3, 1)),
            yastn.Leg(config_Z2xU1, s=1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(1, 2, 3, 1)),
            yastn.Leg(config_Z2xU1, s=1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(1, 2, 3, 1)),
            yastn.Leg(config_Z2xU1, s=-1, t=((0, 0), (0, 2), (1, 0), (1, 2)), D=(1, 2, 3, 1))]
    a = yastn.ones(config=config_Z2xU1, legs=legs)
    with pytest.raises(ValueError):
        eig_combine(a)
        # fails to biorthogonalize due to degeneracies in eigenspaces


def test_eig_complex(config_kwargs):
    """ test eig decomposition and dtype propagation """
    # dense
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    config_dense.backend.random_seed(seed=seed)

    a = yastn.rand(config=config_dense, s=(-1, 1, 1, -1), D=[11, 11, 11, 11], dtype='complex128')
    U, S, V = yastn.linalg.eig(a, axes=((0, 1), (2, 3)), sU=-1)
    assert U.yastn_dtype == 'complex128'
    assert S.yastn_dtype == 'complex128'

    US = yastn.tensordot(U, S, axes=(2, 0))  # here tensordot goes though broadcasting
    USV = yastn.tensordot(US, V, axes=(2, 0))
    assert yastn.norm(a - USV) < tol  # == 0.0

    SS = yastn.diag(S)
    assert SS.yastn_dtype == 'complex128'
    US = yastn.tensordot(U, SS, axes=(2, 0))
    USV = yastn.tensordot(US, V, axes=(2, 0))
    assert yastn.norm(a - USV) < tol  # == 0.0

    eig_combine(a)


@pytest.mark.parametrize('mode', ['hard', 'meta'])
def test_eig_eigh_fused_legs_content(config_kwargs, mode):
    """ fused legs of a square matrix should have matching content, not only matching charges and dimensions. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    def leg(s, *t):
        return yastn.Leg(config_U1, s=s, t=t, D=(1,) * len(t))

    # |0, 0><1, -1| is nilpotent; fused legs have equal charges and dimensions
    a = yastn.ones(config=config_U1, legs=[leg(1, 0), leg(1, 0), leg(-1, 1), leg(-1, -1)])
    af = a.fuse_legs(axes=((0, 1), (2, 3)), mode=mode)
    # the same for legs fused twice, where content differs in the inner fusion
    b = yastn.ones(config=config_U1, legs=[leg(1, 0), leg(1, 0), leg(1, 0), leg(-1, 1), leg(-1, -1), leg(-1, 0)])
    bf = b.fuse_legs(axes=((0, 1), 2, (3, 4), 5), mode=mode).fuse_legs(axes=((0, 1), (2, 3)), mode=mode)
    # different order of fusion
    c = yastn.ones(config=config_U1, legs=[leg(1, 0), leg(1, 0), leg(1, 0), leg(-1, 0), leg(-1, 0), leg(-1, 0)])
    cf = c.fuse_legs(axes=((0, 1), 2, 3, (4, 5)), mode='hard').fuse_legs(axes=((0, 1), (2, 3)), mode='hard')
    for x, axes in ((a, ((0, 1), (2, 3))), (af, (0, 1)), (b, ((0, 1, 2), (3, 4, 5))), (bf, (0, 1)), (cf, (0, 1))):
        with pytest.raises(yastn.YastnError, match="Legs of effective square blocks do not match"):
            yastn.eig(x, axes=axes)
        with pytest.raises(yastn.YastnError, match="Legs of effective square blocks do not match"):
            yastn.eigh(x, axes=axes)


def test_eig_eigh_fused_leg_lost_charge(config_kwargs):
    """ fusion data can list charges that the leg has lost; this is not a mismatch of content. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg0 = yastn.Leg(config_U1, s=1, t=(0, 5), D=(2, 3))
    leg1 = yastn.Leg(config_U1, s=1, t=(0, 1), D=(1, 2))
    a = yastn.ones(config=config_U1, legs=[leg0, leg1, yastn.Leg(config_U1, s=-1, t=(0, 1, 5), D=(1, 1, 1))])
    b = yastn.ones(config=config_U1, legs=[yastn.Leg(config_U1, s=1, t=(0, 1), D=(1, 1)),
                                           yastn.Leg(config_U1, s=-1, t=(0,), D=(2,)), leg1.conj()])
    a, b = a.fuse_legs(axes=((0, 1), 2), mode='hard'), b.fuse_legs(axes=(0, (1, 2)), mode='hard')
    ab = a @ b  # its first leg has lost charge 5; matrix of ones in sectors of size 2 and 4
    assert ab.get_legs(axes=0).tD == ab.get_legs(axes=1).tD == {(0,): 2, (1,): 4}
    assert ab.hfs[0] != ab.hfs[1].conj()

    S = yastn.eig(ab, axes=(0, 1), sU=-1, which='LM', compute_uv=False)
    assert abs(S[(0, 0)][0] - 2) < tol and abs(S[(1, 1)][0] - 4) < tol
    c = yastn.rand_like(ab)  # eigenvectors of a matrix of ones might be numerically dependent
    U, S, V = yastn.eig(c, axes=(0, 1), sU=-1, which='LM')
    assert yastn.norm(U @ S @ V - c) < tol
    S, U = yastn.eigh(ab, axes=(0, 1), sU=-1, which='LM')
    assert abs(S[(0, 0)][0] - 2) < tol and abs(S[(1, 1)][0] - 4) < tol
    assert yastn.norm(U @ S @ U.H - ab) < tol


def test_eig_eigh_scalar(config_kwargs):
    """ both groups of legs are empty """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    a = yastn.ones(config=config_U1, legs=[leg, leg.conj()]).trace()
    assert a.ndim == 0

    U, S, V = yastn.eig(a, axes=((), ()))
    assert U.ndim_n == V.ndim_n == 1
    assert all(x.is_consistent() for x in (U, S, V))
    assert abs((U @ S @ V).item() - 5) < tol

    S, U = yastn.eigh(a, axes=((), ()))
    assert U.ndim_n == 1
    assert all(x.is_consistent() for x in (U, S))
    assert abs((U @ S @ U.conj()).item() - 5) < tol


def test_eig_exceptions(config_kwargs):
    """ raising exceptions by eig(), and some corner cases. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config_U1, s=1, t=(0, 1), D=(5, 6)),
            yastn.Leg(config_U1, s=-1, t=(0, 1), D=(5, 6)),]
    a = yastn.rand(config=config_U1, legs=legs)

    with pytest.raises(yastn.YastnError):
        _ = yastn.eig(a, axes=((0, 1), 2), policy='wrong_policy')
        # svd policy should be one of (`lowrank`, `fullrank`)
    with pytest.raises(yastn.YastnError):
        _ = yastn.eig(a, axes=((0, 1), 2), policy='lowrank')
        # lowrank policy in svd requires passing argument D_block

    # blocks of a tensor with nonzero charge connect different charge sectors
    config_Z2 = yastn.make_config(sym='Z2', **config_kwargs)
    leg = yastn.Leg(config_Z2, s=1, t=(0, 1), D=(2, 2))
    a = yastn.rand(config=config_Z2, n=1, legs=[leg, leg.conj()])
    for compute_uv in (True, False):
        with pytest.raises(yastn.YastnError, match="eig requires tensor charge to be zero"):
            yastn.eig(a, axes=(0, 1), compute_uv=compute_uv)

    # matrix without a full set of eigenvectors has no U, S, V, but has eigenvalues
    for val in ([[0, 1, 0], [0, 0, 0], [0, 0, 2]],
                [[1, 1, 0], [0, 1, 1], [0, 0, 1]],
                [[-1, 0, 1], [0, -1, 1], [1, -1, -1]]):
        a = yastn.Tensor(config=config_U1, s=(1, -1), dtype='float64')
        a.set_block(ts=(0, 0), Ds=(2, 2), val=[[2, 1], [1, 2]])
        a.set_block(ts=(1, 1), Ds=(3, 3), val=val)
        for b in (a, 1j * a):
            with pytest.raises(ValueError, match="eig: .*full set of linearly independent eigenvectors"):
                yastn.eig(b, axes=(0, 1))
            S = yastn.eig(b, axes=(0, 1), compute_uv=False)
            assert abs(S.trace() - b.trace()).to_number() < tol


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"]) #, "--backend", "torch"])
