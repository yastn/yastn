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
""" yastn.diag() """
import numpy as np
import pytest
import yastn

tol = 1e-12  #pylint: disable=invalid-name

torch_test = pytest.mark.skipif("'torch' not in config.getoption('--backend')",
                                reason="Uses torch.autograd.")


def test_diag_basic(config_kwargs):
    """ test yastn.diag() """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(4, 5, 6))

    a1 = yastn.rand(config=config_U1, legs=[leg, leg.conj()])  # isdiag == False
    a2 = a1.diag()  # isdiag == True
    a3 = a2.diag()  # isdiag == False
    a4 = a3.diag()  # isdiag == True
    a5 = a4.diag()  # isdiag == False

    assert all(yastn.are_independent(x, y) for x, y in [(a1, a2), (a2, a3), (a3, a4), (a4, a5)])

    na1 = a1.to_numpy()
    na5 = a5.to_numpy()
    assert np.allclose(np.diag(np.diag(na1)), na5)
    assert yastn.norm(a2 - a4) < tol  # == 0.0
    assert yastn.norm(a3 - a5) < tol  # == 0.0
    assert yastn.norm(a1 - a5) > tol  # are not identical


def test_diag_transposed(config_kwargs):
    """ diag() of a lazily transposed tensor follows the order of transposed legs. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(4, 5, 6))

    a = yastn.rand(config=config_U1, legs=[leg, leg.conj()])  # isdiag == False
    d = yastn.rand(config=config_U1, legs=[leg, leg.conj()], isdiag=True)
    for x in (a, d):
        xT = x.transpose(axes=(1, 0))
        r = xT.diag()
        assert r.is_consistent()
        assert r.isdiag != x.isdiag
        assert r.get_legs() == xT.get_legs() == (leg.conj(), leg)
        assert (r - xT.consume_transpose().diag()).norm() < tol
        assert np.allclose(np.diag(r.to_numpy()), np.diag(x.to_numpy()))


@torch_test
@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
def test_diag_gradient(config_kwargs, dtype):
    """ gradient of diag(), from a matrix to a diagonal tensor and vice versa. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(1, 2, 3))
    a = yastn.rand(config=config_U1, legs=[leg, leg.conj()], dtype=dtype)
    d = yastn.rand(config=config_U1, legs=leg, isdiag=True, dtype=dtype)
    for x, w in [(a, d.clone()), (d, a.clone())]:
        x.requires_grad_(True)
        yastn.vdot(w, x.diag()).real.backward()
        # vdot(w, x.diag()) == vdot(w.diag(), x), so the gradient is w.diag()
        assert (x._replace(data=x._data.grad) - w.diag()).norm() < tol


def test_diag_exceptions(config_kwargs):
    """ triggering exceptions by yastn.diag()"""
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    t1, D1, D2 = (-1, 0, 1), (2, 3, 4), (3, 4, 5)
    with pytest.raises(yastn.YastnError, match="Diagonal tensor requires 2 legs with opposite signatures"):
        a = yastn.rand(config=config_U1, s=(-1, 1, 1), t=(t1, t1, t1), D=(D1, D1, D1))
        _ = a.diag()
    with pytest.raises(yastn.YastnError, match="Diagonal tensor requires 2 legs with opposite signatures"):
        a = yastn.rand(config=config_U1, s=(1, 1), t=(t1, t1), D=(D1, D1))
        _ = a.diag()
    with pytest.raises(yastn.YastnError, match="Diagonal tensor requires zero tensor charge"):
        a = yastn.rand(config=config_U1, s=(-1, 1), t=(t1, t1), D=(D1, D1), n=1)
        a.diag()
    with pytest.raises(yastn.YastnError, match="Diagonal tensor cannot have fused legs"):
        a = yastn.rand(config=config_U1, s=(-1, 1, 1), t=(t1, t1, t1), D=(D1, D1, D1))
        a = a.fuse_legs(axes=((0, 1), 2), mode='hard')
        a.diag()
    with pytest.raises(yastn.YastnError, match="Diagonal tensor cannot have fused legs"):
        a = yastn.rand(config=config_U1, s=(-1, 1), t=(t1, t1), D=(D1, D1))
        a = a.fuse_legs(axes=((0, 1),), mode='meta')
        a.diag()
    with pytest.raises(yastn.YastnError, match="allowed only for square blocks"):
        a = yastn.rand(config=config_U1, s=(-1, 1), t=(t1, t1), D=(D1, D2))
        a.diag()


@pytest.mark.parametrize('sym', ['dense', 'U1'])
def test_diag_decompositions(config_kwargs, sym):
    """ decompositions of a diagonal tensor raise; it should be first turned into a matrix with yastn.diag() """
    config = yastn.make_config(sym=sym, **config_kwargs)
    leg = yastn.Leg(config, s=1, D=(3,)) if sym == 'dense' else yastn.Leg(config, s=1, t=(0, 1), D=(2, 3))
    a = yastn.rand(config=config, legs=leg, isdiag=True)
    #
    for x in (a, a.transpose(axes=(1, 0))):
        for fun, kwargs in [(yastn.svd, {}),
                            (yastn.svd, {'compute_uv': False}),
                            (yastn.svd, {'policy': 'krylov', 'D_block': 1}),
                            (yastn.svd_with_truncation, {'D_total': 2}),
                            (yastn.qr, {}),
                            (yastn.eigh, {}),
                            (yastn.eigh, {'policy': 'block_lanczos', 'D_block': 1}),
                            (yastn.eigh_with_truncation, {'D_total': 2}),
                            (yastn.eig, {})]:
            name = fun.__name__.replace('_with_truncation', '')
            with pytest.raises(yastn.YastnError, match=f"^{name} does not support diagonal tensors"):
                fun(x, axes=(0, 1), **kwargs)
        #
        U, S, V = yastn.svd(x.diag(), axes=(0, 1))
        assert (U @ S @ V - x.diag()).norm() < tol
        Q, R = yastn.qr(x.diag(), axes=(0, 1))
        assert (Q @ R - x.diag()).norm() < tol
        S, U = yastn.eigh(x.diag(), axes=(0, 1))
        assert (U @ S @ U.H - x.diag()).norm() < tol


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])

