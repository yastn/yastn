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
""" yastn.tensordot() """
import numpy as np
import pytest
import yastn

# On cuda, run every test under scatter / tiled / forced-loop fuse paths (see conftest.py).
pytestmark = pytest.mark.usefixtures("fuse_scatter_path")

tol = {"float64": 1e-12, "complex128": 1e-12,  #pylint: disable=invalid-name
       "float32": 1e-6, "complex64": 1e-6}  #pylint: disable=invalid-name

tol_ad = {"float64": 1e-8, "complex128": 1e-8,  #pylint: disable=invalid-name
          "float32": 2e-4, "complex64": 2e-4}  #pylint: disable=invalid-name


torch_test = pytest.mark.skipif("'torch' not in config.getoption('--backend')",
                                reason="Uses torch.autograd.gradcheck().")


def _test_tensordot_grad(a, b, axes, dtype):
    refcfg_args= a.config._asdict()
    refcfg_args["backend"]= "torch"
    refcfg= yastn.make_config(**refcfg_args)

    ref_a = a.copy()
    ref_a.config = refcfg
    ref_b = b.copy()
    ref_b.config = refcfg

    ref_a.requires_grad_(True)
    ref_b.requires_grad_(True)
    ref_ab = yastn.tensordot(ref_a, ref_b, axes=axes)
    ref_cost_f = ref_ab.norm()
    ref_cost_f.backward()

    a.requires_grad_(True)
    b.requires_grad_(True)
    if a.grad()._data is not None: a.grad()._data.zero_()
    if b.grad()._data is not None: b.grad()._data.zero_()
    ab= yastn.tensordot(a, b, axes=axes)
    cost_f = ab.norm()
    cost_f.backward()

    assert (ref_cost_f.item() - cost_f.item()) < tol[dtype]
    tt = tol_ad[dtype]
    assert np.allclose(ref_a.grad().to_numpy(), a.grad().to_numpy(), rtol=tt * 100, atol=tt)
    assert np.allclose(ref_b.grad().to_numpy(), b.grad().to_numpy(), rtol=tt * 100, atol=tt)


def _test_tensordot_grad_mixed(a, b, axes):
    ref_a = a.copy()
    ref_b = b.copy()
    ref_a.requires_grad_(True)
    ref_b.requires_grad_(True)
    ref_ab = yastn.tensordot(ref_a.to(dtype='complex128'), ref_b, axes=axes)
    ref_cost_f = ref_ab.norm()
    ref_cost_f.backward()

    a.requires_grad_(True)
    b.requires_grad_(True)
    if a.grad()._data is not None: a.grad()._data.zero_()
    if b.grad()._data is not None: b.grad()._data.zero_()
    ab = yastn.tensordot(a, b, axes=axes)
    cost_f = ab.norm()
    cost_f.backward()

    assert abs(ref_cost_f.item() - cost_f.item()) < tol['complex128']
    assert a.grad()._data.dtype == a.get_dtype()
    assert b.grad()._data.dtype == b.get_dtype()
    tt = tol_ad['complex128']
    assert np.allclose(ref_a.grad().to_numpy(), a.grad().to_numpy(), rtol=tt * 100, atol=tt)
    assert np.allclose(ref_b.grad().to_numpy(), b.grad().to_numpy(), rtol=tt * 100, atol=tt)


def _test_tensordot_grad_mixed_dtype(a, b, axes):
    refcfg_args = a.config._asdict()
    refcfg_args["backend"] = "torch"
    refcfg = yastn.make_config(**refcfg_args)

    ref_a = a.copy().to(dtype='complex128')
    ref_a.config = refcfg
    ref_b = b.copy()
    ref_b.config = refcfg

    ref_a.requires_grad_(True)
    ref_b.requires_grad_(True)
    ref_ab = yastn.tensordot(ref_a, ref_b, axes=axes)
    ref_cost_f = ref_ab.norm()
    ref_cost_f.backward()

    a.requires_grad_(True)
    b.requires_grad_(True)
    if a.grad()._data is not None: a.grad()._data.zero_()
    if b.grad()._data is not None: b.grad()._data.zero_()
    ab = yastn.tensordot(a, b, axes=axes)
    cost_f = ab.norm()
    cost_f.backward()

    tt = tol_ad['complex128']
    assert (ref_cost_f.item() - cost_f.item()) < tol['complex128']
    assert a.grad().yastn_dtype == 'float64'
    assert b.grad().yastn_dtype == 'complex128'
    assert np.allclose(ref_a.grad().to_numpy().real, a.grad().to_numpy(), rtol=tt * 100, atol=tt)
    assert np.allclose(ref_b.grad().to_numpy(), b.grad().to_numpy(), rtol=tt * 100, atol=tt)


@torch_test
@pytest.mark.parametrize("dtype", ["float64", "complex128", "float32", "complex64"])
def test_tensordot_backward_rank0(config_kwargs, dtype):
    """ gradient of a contraction with a tensor that has no legs """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    for legs in ([leg, leg.conj()], []):  # matrix; another tensor without legs
        for order in ('sa', 'as'):
            s = yastn.rand(config=config_U1, legs=[], dtype=dtype)
            a = yastn.rand(config=config_U1, legs=legs, dtype=dtype)
            s.requires_grad_(True)
            a.requires_grad_(True)
            r = yastn.tensordot(s, a, axes=((), ())) if order == 'sa' else yastn.tensordot(a, s, axes=((), ()))
            cost = r.norm() ** 2  # |s|^2 |a|^2
            cost.backward()
            s2, a2 = s.norm().item() ** 2, a.norm().item() ** 2
            assert abs(cost.item() - s2 * a2) < tol[dtype] * 100
            assert (s.grad() - 2 * a2 * s).norm().item() < tol_ad[dtype]
            assert (a.grad() - 2 * s2 * a).norm().item() < tol_ad[dtype]


@torch_test
def test_ncon_backward_rank0(config_kwargs):
    """ tensor without legs appears as an intermediate result """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    v = yastn.rand(config=config_U1, legs=[leg])
    w = yastn.rand(config=config_U1, legs=[leg.conj()])
    a = yastn.rand(config=config_U1, legs=[leg, leg.conj()])
    for x in (v, w, a):
        x.requires_grad_(True)
    r = yastn.ncon([v, w, a], [(1,), (1,), (-0, -1)])
    (r.norm() ** 2).backward()
    vw, a2 = yastn.tensordot(v, w, axes=(0, 0)).item(), a.norm().item() ** 2
    assert (v.grad() - 2 * a2 * vw * w.conj()).norm().item() < tol_ad['float64']
    assert (w.grad() - 2 * a2 * vw * v.conj()).norm().item() < tol_ad['float64']
    assert (a.grad() - 2 * vw ** 2 * a).norm().item() < tol_ad['float64']


@torch_test
@pytest.mark.parametrize("dtype", ["float64", "complex128", "float32", "complex64"])
@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_tensordot_fuse_hard_backward_0(config_kwargs, dtype, remove_blocks):
    import torch
    torch.manual_seed(1)
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    ref_cfg = config_kwargs
    ref_cfg["backend"] = "torch"

    config_U1.backend.random_seed(seed=0)
    t1 = (-1, 0, 1)
    D1 = (1, 1, 1)
    #
    a = yastn.rand(config=config_U1, s=(-1, 1, 1),
                t=(t1, t1, t1), D=(D1, D1, D1), dtype=dtype)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = yastn.rand(config=config_U1, s=(1, 1, 1),
                t=(t1, t1, t1), D=(D1, D1, D1), dtype=dtype)
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)

    _test_tensordot_grad(a, b.conj(), axes=((2, 1), (1, 2)), dtype=dtype)


@torch_test
@pytest.mark.parametrize("dtype", ["float64", "complex128", "float32", "complex64"])
def test_tensordot_fuse_hard_backward_01(config_kwargs,dtype):
    import torch
    torch.manual_seed(1)
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    ref_cfg = config_kwargs
    ref_cfg["backend"] = "torch"

    config_U1.backend.random_seed(seed=0)
    t1 = (0, 1)
    D1 = (1, 1)
    #
    a = yastn.rand(config=config_U1, s=(-1, 1),
                t=(t1, t1), D=(D1, D1), dtype=dtype)
    b = yastn.rand(config=config_U1, s=(-1, 1),
                t=(t1, t1), D=(D1, D1), dtype=dtype)

    _test_tensordot_grad(a, b, axes=(1, 0), dtype=dtype)


@torch_test
@pytest.mark.parametrize("dtype", ["float64", "complex128", "float32", "complex64"])
def test_tensordot_fuse_hard_backward_02(config_kwargs,dtype):
    import torch
    torch.manual_seed(1)
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    ref_cfg = config_kwargs
    ref_cfg["backend"] = "torch"

    config_U1.backend.random_seed(seed=0)
    t1 = (0,)
    D1 = (1,)
    #
    a = yastn.rand(config=config_U1, s=(-1, 1),
                t=(t1, t1), D=(D1, D1), dtype=dtype)
    b = yastn.rand(config=config_U1, s=(-1, 1),
                t=(t1, t1), D=(D1, D1), dtype=dtype)

    _test_tensordot_grad(a, b, axes=(1, 0), dtype=dtype)


@torch_test
@pytest.mark.parametrize("dtype", ["float64", "complex128", "float32", "complex64"])
def test_tensordot_fuse_hard_backward_1(config_kwargs,dtype):
    import torch
    torch.manual_seed(1)
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    ref_cfg = config_kwargs
    ref_cfg["backend"] = "torch"

    config_U1.backend.random_seed(seed=0)
    t1 = (-1, 0, 1)
    D1 = (2, 2, 2)
    #
    a = yastn.rand(config=config_U1, s=(-1, 1),
                t=(t1, t1), D=(D1, D1), dtype=dtype)
    b = yastn.rand(config=config_U1, s=(1, 1),
                t=(t1, t1), D=(D1, D1), dtype=dtype)

    _test_tensordot_grad(a, b.conj(), axes=(1, 0), dtype=dtype)


@torch_test
def test_tensordot_fuse_hard_backward_12(config_kwargs):
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    ref_cfg = config_kwargs
    ref_cfg["backend"] = "torch"

    config_U1.backend.random_seed(seed=0)
    t1 = (-1, 0, 1)
    D1 = (2, 2, 2)
    #
    dtype = 'float64'
    a = yastn.rand(config=config_U1, s=(-1, 1),
                t=(t1, t1), D=(D1, D1), dtype=dtype)
    b = yastn.rand(config=config_U1, s=(1, 1),
                t=(t1, t1), D=(D1, D1), dtype=dtype)

    _test_tensordot_grad(a, b, axes=(0, 0), dtype=dtype)


@torch_test
def test_tensordot_fuse_hard_backward_13(config_kwargs):
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    ref_cfg = config_kwargs
    ref_cfg["backend"] = "torch"

    config_U1.backend.random_seed(seed=0)
    t1 = (-1, 0, 1)
    D1 = (2, 2, 2)
    #
    dtype = 'float64'
    a = yastn.rand(config=config_U1, s=(-1, 1),
                t=(t1, t1), D=(D1, D1), dtype=dtype)
    b = yastn.rand(config=config_U1, s=(1, -1),
                t=(t1, t1), D=(D1, D1), dtype=dtype)

    _test_tensordot_grad(a, b, axes=(1, 1), dtype=dtype)


@torch_test
@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_tensordot_fuse_hard_backward_2(config_kwargs, remove_blocks):
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    ref_cfg = config_kwargs
    ref_cfg["backend"] = "torch"

    config_U1.backend.random_seed(seed=0)
    t1, t2 = (-1, 0, 1), (-1, 0, 1),
    D1, D2 = (1, 1, 1), (2, 2, 2),
    #
    dtype = 'float64'
    a = yastn.rand(config=config_U1, s=(-1, 1, 1),
                t=(t1, t1, t2), D=(D1, D2, D1), dtype=dtype)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = yastn.rand(config=config_U1, s=(1, 1, 1),
                t=(t1, t1, t2), D=(D1, D2, D1), dtype=dtype)
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)

    _test_tensordot_grad(a, b.conj(), axes=((2, 1), (0, 1)), dtype=dtype)


@torch_test
@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_tensordot_fuse_hard_backward_mixed_dtype(config_kwargs, remove_blocks):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    config_U1.backend.random_seed(seed=0)
    t1 = (-1, 0, 1)
    D1 = (1, 1, 1)
    t2 = (-1, 0, 1)
    D2 = (2, 2, 2)

    a = yastn.rand(config=config_U1, s=(-1, 1, 1),
                t=(t1, t1, t2), D=(D1, D2, D1), dtype='float64')
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = yastn.rand(config=config_U1, s=(1, 1, 1),
                t=(t1, t1, t2), D=(D1, D2, D1), dtype='complex128')
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)

    _test_tensordot_grad_mixed_dtype(a, b.conj(), axes=((2, 1), (0, 1)))


@torch_test
@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_tensordot_fuse_hard_backward_22(config_kwargs, remove_blocks):
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    ref_cfg = config_kwargs
    ref_cfg["backend"] = "torch"

    config_U1.backend.random_seed(seed=0)
    t1 = (-1, 0, 1)
    D1, D2 = (1, 1, 1), (2, 2, 2),
    #
    dtype = 'float64'
    a = yastn.rand(config=config_U1, s=(-1, 1, 1),
                t=(t1, t1, t1), D=(D1, D2, D1), dtype=dtype)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = yastn.rand(config=config_U1, s=(1, -1, 1),
                t=(t1, t1, t1), D=(D1, D2, D1), dtype=dtype)
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)

    _test_tensordot_grad(a, b, axes=((0, 1), (0, 1)), dtype=dtype)


@torch_test
@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_tensordot_fuse_hard_backward_23(config_kwargs, remove_blocks):
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    ref_cfg = config_kwargs
    ref_cfg["backend"] = "torch"

    config_U1.backend.random_seed(seed=0)
    t1, t2 = (-1, 0, 1), (-1, 0, 1),
    D1, D2 = (2, 2, 2), (2, 2, 2),
    #
    dtype = 'float64'
    a = yastn.rand(config=config_U1, s=(-1, 1, 1),
                t=(t1, t1, t2), D=(D1, D2, D1), dtype=dtype)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = yastn.rand(config=config_U1, s=(1, -1, 1),
                t=(t1, t1, t2), D=(D1, D2, D1), dtype=dtype)
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)

    _test_tensordot_grad(a, b, axes=((0, 1), (0, 1)), dtype=dtype)


@torch_test
@pytest.mark.parametrize("dtype", ["float64", "complex128", "float32", "complex64"])
@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_tensordot_fuse_hard_backward_3(config_kwargs, dtype, remove_blocks):
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    ref_cfg = config_kwargs
    ref_cfg["backend"] = "torch"

    config_U1.backend.random_seed(seed=0)
    t1, t2 = (-1, 0, 1), (-1, 0, 1),
    D1, D2 = (2, 2, 2), (2, 2, 2),

    a = yastn.rand(config=config_U1, s=(-1, 1, 1),
                t=(t1, t1, t2), D=(D1, D2, D2), dtype=dtype)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = yastn.rand(config=config_U1, s=(1, 1, 1),
                t=(t1, t1, t2), D=(D1, D2, D2), dtype=dtype)
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)

    _test_tensordot_grad(a, b.conj(), axes=((2, 1), (1, 0)), dtype=dtype)


@torch_test
def test_tensordot_fuse_hard_backward_mixed_dtype_axes_order(config_kwargs):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    config_U1.backend.random_seed(seed=0)
    t1, t2 = (-1, 0, 1), (-1, 0, 1),
    D1, D2 = (2, 2, 2), (2, 2, 2),

    a = yastn.rand(config=config_U1, s=(-1, 1, 1),
                t=(t1, t1, t2), D=(D1, D2, D2), dtype='float64')
    b = yastn.rand(config=config_U1, s=(1, 1, 1),
                t=(t1, t1, t2), D=(D1, D2, D2), dtype='complex128')

    _test_tensordot_grad_mixed(a, b.conj(), axes=((2, 1), (1, 0))) # transpose_dot_sum
    _test_tensordot_grad_mixed(a, b.conj(), axes=((1, 2), (0, 1))) # dot_som


@torch_test
@pytest.mark.parametrize("extent", [1, 2])
@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_tensordot_fuse_hard_backward_4(config_kwargs, extent, remove_blocks):
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    ref_cfg = config_kwargs
    ref_cfg["backend"] = "torch"

    config_U1.backend.random_seed(seed=0)
    t1, t2, t3 = (-1, 0, 1), (-2, 0, 2), (-3, 0, 3)
    D1, D2, D3 = (extent, extent, extent), (extent, extent, extent), (extent, extent, extent)
    #
    dtype = 'float64'
    a = yastn.rand(config=config_U1, s=(-1, 1, 1, -1, 1, 1),
                t=(t1, t1, t2, t2, t3, t3), D=(D1, D2, D2, D1, D1, D2), dtype=dtype)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = yastn.rand(config=config_U1, s=(-1, 1, 1, -1, 1, 1),
                t=(t2, t2, t3, t3, t1, t1), D=(D2, D3, D1, D3, D1, D2), dtype=dtype)
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)

    axes = ((1, 5, 2, 3), (1, 4, 2, 0))
    _test_tensordot_grad(a, b.conj(), axes=axes, dtype=dtype)


@torch_test
def test_tensordot_fuse_hard_Z2xU1(config_kwargs):
    """ test tensordot for different symmetries. """
    # Z2xU1
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    t1 = [(0, -1), (0, 1), (1, -1), (1, 1)]
    t2 = [(0, 0), (0, 2), (1, 0), (1, 2)]
    dtype = 'float64'

    a = yastn.rand(config=config_Z2xU1, s=(-1, 1, 1, -1),
                  t=(t1, t1, t1, t1),
                  D=((1, 2, 2, 4), (9, 4, 3, 2), (5, 6, 7, 8), (7, 8, 9, 10)),
                  dtype=dtype)
    b = yastn.rand(config=config_Z2xU1, s=(1, -1, 1),
                  t=(t1, t1, t2),
                  D=((1, 2, 2, 4), (9, 4, 3, 2), (5, 6, 7, 8)),
                  dtype=dtype)

    _test_tensordot_grad(a,b, axes=((0, 1), (0, 1)), dtype=dtype)
    _test_tensordot_grad(b,a, axes=((1, 0), (1, 0)), dtype=dtype)

    # corner cases;
    a = yastn.rand(config=config_Z2xU1, s=(-1, 1),
                  t=(t1, t1), D=((1, 2, 3, 4), (2, 3, 4, 5)))
    b = yastn.rand(config=config_Z2xU1, s=(-1, 1),
                  t=(t2, t2), D=((1, 2, 3, 4), (2, 3, 4, 5)))
    #
    # no matching charges
    # with pytest.raises(RuntimeError,  # TODO: mixed outcomes for different policies
    #                    match="element 0 of tensors does not require grad and does not have a grad_f"):
    # _test_tensordot_grad(b, a, axes=(1, 0), dtype=dtype)


@torch_test
@pytest.mark.exclude_fusion_scatter_tiled
@pytest.mark.parametrize("dtype", ["float64", "complex128", "float32", "complex64"])
@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_tensordot_fuse_hard_gradcheck(config_kwargs, dtype, remove_blocks):
    import torch
    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    config_U1.backend.random_seed(seed=0)
    t1, t2, t3 = (-1, 0, 1), (-2, 0, 2), (-3, 0, 3)
    D1, D2, D3 = (1, 2, 2), (2, 2, 1), (1, 2, 1)
    #
    a = yastn.rand(config=config_U1, s=(-1, 1, 1, -1, 1, 1),
                t=(t1, t1, t2, t2, t3, t3), D=(D1, D2, D2, D1, D1, D2), dtype=dtype)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = yastn.rand(config=config_U1, s=(-1, 1, 1, -1, 1, 1),
                t=(t2, t2, t3, t3, t1, t1), D=(D2, D3, D1, D3, D1, D2), dtype=dtype)
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)
    fb = yastn.fuse_legs(b, axes=(0, (4, 3, 1), (5, 2)), mode='hard')
    ffb = yastn.fuse_legs(fb, axes=(0, (2, 1)), mode='hard')

    target_block = (0, 0, 0, 0, 0, 0)
    if target_block in a:  # can be removed by remove_blocks
        target_block_size = a[target_block].size()

        def test_f_native(block):
            a.set_block(ts=target_block, val=block)
            ab = yastn.tensordot(a, b.conj(), axes=((1, 2, 3, 4, 5), (1, 2, 3, 4, 5)))
            ab = ab.norm()
            return ab

        def test_f_fused(block):
            a.set_block(ts=target_block, val=block)
            fa = yastn.fuse_legs(a, axes=(0, (4, 3, 1), (5, 2)), mode='hard')
            ffa = yastn.fuse_legs(fa, axes=(0, (2, 1)), mode='hard')
            ffab = yastn.tensordot(ffa.conj(), ffb, axes=(1, 1))
            ffab = ffab.norm()
            return ffab

        tt = tol_ad[dtype]
        op_args = (torch.randn(target_block_size, dtype=a.get_dtype(), requires_grad=True),)
        assert torch.autograd.gradcheck(test_f_native, op_args, eps=tt * 100, atol=tt, check_undefined_grad=False)  # TODO check_undefined_grad=True

        op_args = (torch.randn(target_block_size, dtype=a.get_dtype(), requires_grad=True),)
        assert torch.autograd.gradcheck(test_f_fused, op_args, eps=tt * 100, atol=tt,  check_undefined_grad=False)  # TODO check_undefined_grad=True


@torch_test
@pytest.mark.exclude_fusion_scatter_tiled
@pytest.mark.parametrize("dtype", ["float64", "complex128", "float32", "complex64"])
@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_tensordot_gradcheck(config_kwargs, dtype, remove_blocks):
    import torch

    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    config_U1.backend.random_seed(seed=0)

    a = yastn.rand(config=config_U1, s=(-1, -1, 1, 1),
                t=[(0, 1), (0, 1), (0, 1), (0, 1)],
                D=[(2, 3), (4, 5), (4, 3), (2, 1)], dtype=dtype)
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b1 = yastn.rand(config=config_U1, s=(1, 1, -1, -1),  # charges match exactly
                t=[(0, 1), (0, 1), (0, 1), (0, 1)],
                D=[(2, 3), (4, 5), (4, 3), (2, 1)], dtype=dtype)
    b1 = b1.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b2 = yastn.rand(config=config_U1, s=(1, 1, -1, -1),  # some block mismatches
                t=[(0, 2), (1, 2), (0, 1, 2), (0, 1, 2)],
                D=[(2, 3), (5, 6), (4, 3, 4), (2, 1, 3)], dtype=dtype)
    b2 = b2.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b3 = yastn.rand(config=config_U1, s=(1, 1, -1, -1),  # no matching blocks in a @ b
                t=[(0, 2), (-1, 2), (-1,  2), (0, 1, 2)],
                D=[(2, 3), (5, 6), (4, 4), (2, 1, 3)], dtype=dtype)
    b3 = b3.remove_random_blocks(number=remove_blocks, keep_legs=True)

    for b in [b1, b2, b3]:
        target_block = (0, 1, 1, 0)
        if target_block in a:  # can be removed by remove_blocks
            target_block_size = a[target_block].size()

            def test_f(block):
                a.set_block(ts=target_block, val=block)
                ab = yastn.tensordot(a, b, axes=((1, 2), (1, 2)))  # 2 outgoing legs are a problem
                ab = ab.norm()
                return ab

            op_args = (torch.randn(target_block_size, dtype=a.get_dtype(), requires_grad=True),)
            tt = tol_ad[dtype]
            assert torch.autograd.gradcheck(test_f, op_args, eps=tt * 100, atol=tt, check_undefined_grad=False)  # TODO check_undefined_grad=True


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0", "--backend", "torch", "--tensordot_policy", "fuse_to_matrix"])
    # pytest.main([__file__, "-vs", "--durations=0", "--backend", "torch", "--tensordot_policy", "fuse_contracted"])
    # pytest.main([__file__, "-vs", "--durations=0", "--backend", "torch", "--tensordot_policy", "no_fusion"])
