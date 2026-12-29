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


def check_tensordot_grad(a, b, axes, conj=(0, 0)):
    """
    Test gradients of |c|^2 for c = tensordot(a, b) against dense numpy: grad_a = 2 (c . b^*) and grad_b = 2 (a^* . c),
    summed over legs of b in c, and legs of a in c, respectively. The reference is independent of the backend.
    """
    a, b = a.copy(), b.copy()
    axes_a, axes_b = ((ax,) if isinstance(ax, int) else ax for ax in axes)
    #
    # dense a and b; contracted legs might have different charges
    legs_a, legs_b = {}, {}
    for ia, ib in zip(axes_a, axes_b):
        la, lb = a.get_legs(ia), b.get_legs(ib)
        legs_a[ia] = yastn.legs_union(la, lb if la.s == lb.s else lb.conj())
        legs_b[ib] = legs_a[ia] if la.s == lb.s else legs_a[ia].conj()
    na, nb = a.to_numpy(legs=legs_a), b.to_numpy(legs=legs_b)
    nac, nbc = na.conj() if conj[0] else na, nb.conj() if conj[1] else nb
    #
    # einsum indices of a, b, and c
    ind_a = list(range(a.ndim))
    ind_b = [axes_a[axes_b.index(n)] if n in axes_b else a.ndim + n for n in range(b.ndim)]
    ind_c = [n for n in ind_a + ind_b if (n in ind_a) != (n in ind_b)]
    nc = np.einsum(nac, ind_a, nbc, ind_b, ind_c)
    ref_a = 2 * np.einsum(nc, ind_c, nbc.conj(), ind_b, ind_a)
    ref_b = 2 * np.einsum(nac.conj(), ind_a, nc, ind_c, ind_b)
    #
    a.requires_grad_(True)
    b.requires_grad_(True)
    cost = yastn.tensordot(a, b, axes=axes, conj=conj).norm() ** 2
    cost.backward()
    #
    tt = tol_ad[a.yastn_dtype]
    assert abs(cost.item() - np.linalg.norm(nc) ** 2) < tt * max(1, cost.item())
    for x, ref, cj, legs in ((a, ref_a, conj[0], legs_a), (b, ref_b, conj[1], legs_b)):
        assert x.grad().yastn_dtype == x.yastn_dtype
        ref = ref.conj() if cj else ref
        ref = ref if x.is_complex() else ref.real
        ref = ref * (x.detach() ** 0).to_numpy(legs=legs)  # gradient has only the blocks that are present in x
        assert np.linalg.norm(x.grad().to_numpy(legs=legs) - ref) < tt * max(1, np.linalg.norm(ref))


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
@pytest.mark.parametrize("dtypes", [("float64", "float64"), ("complex128", "complex128"),
                                    ("float32", "float32"), ("complex64", "complex64"),
                                    ("float64", "complex128"), ("complex128", "float64")])
@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_tensordot_backward(config_kwargs, dtypes, remove_blocks):
    """ gradients for different numbers, orders, charges, and dimensions of contracted legs """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    t0, t1, t2, t3 = (0,), (-1, 0, 1), (-2, 0, 2), (-3, 0, 3)
    I0, I1, D1, D2, D3 = (1,), (1, 1, 1), (2, 2, 2), (1, 2, 3), (4, 1, 2)
    #
    # signature, charges, and dimensions of a; the same for b; contracted legs
    cases = [
        # matrices
        ((-1, 1), (t0, t0), (I0, I0), (-1, 1), (t0, t0), (I0, I0), (1, 0)),
        ((-1, 1), (t1, t1), (I1, I1), (-1, 1), (t1, t1), (I1, I1), (1, 0)),
        ((-1, 1), (t1, t1), (D2, D3), (-1, 1), (t1, t1), (D3, D1), (1, 0)),
        ((-1, 1), (t1, t1), (D2, D3), (1, 1), (t1, t1), (D2, D1), (0, 0)),
        ((-1, 1), (t1, t1), (D2, D3), (1, -1), (t1, t1), (D1, D3), (1, 1)),
        # two contracted legs, in different orders
        ((-1, 1, 1), (t1, t1, t1), (I1, I1, I1), (-1, -1, -1), (t1, t1, t1), (I1, I1, I1), ((2, 1), (1, 2))),
        ((-1, 1, 1), (t1, t1, t1), (D1, D2, D3), (-1, -1, -1), (t1, t1, t1), (D3, D2, D1), ((2, 1), (0, 1))),
        ((-1, 1, 1), (t1, t1, t1), (D1, D2, D3), (-1, -1, -1), (t1, t1, t1), (D2, D3, D1), ((2, 1), (1, 0))),
        ((-1, 1, 1), (t1, t1, t1), (D1, D2, D3), (-1, -1, -1), (t1, t1, t1), (D2, D3, D1), ((1, 2), (0, 1))),
        ((-1, 1, 1), (t1, t1, t1), (D1, D2, D3), (1, -1, 1), (t1, t1, t1), (D1, D2, D3), ((0, 1), (0, 1))),
        # all legs of one, or of both tensors
        ((-1, 1, 1), (t1, t1, t1), (D1, D2, D3), (-1, 1), (t1, t1), (D3, D1), ((0, 2), (1, 0))),
        ((-1, 1, 1), (t1, t1, t1), (D1, D2, D3), (-1, 1, -1), (t1, t1, t1), (D3, D1, D2), ((0, 1, 2), (1, 2, 0))),
        # four contracted legs
        ((-1, 1, 1, -1, 1, 1), (t1, t1, t2, t2, t3, t3), (I1, I1, I1, I1, I1, I1),
         (1, -1, -1, 1, -1, -1), (t2, t2, t3, t3, t1, t1), (I1, I1, I1, I1, I1, I1), ((1, 5, 2, 3), (4, 2, 1, 0))),
        ((-1, 1, 1, -1, 1, 1), (t1, t1, t2, t2, t3, t3), (D1, D2, D2, D1, D1, D3),
         (1, -1, -1, 1, -1, -1), (t2, t2, t3, t3, t1, t1), (D1, D2, D3, D1, D2, D1), ((1, 5, 2, 3), (4, 2, 1, 0))),
        # some charges of contracted legs do not match; no matching charges
        ((-1, -1, 1, 1), ((0, 1),) * 4, ((2, 3), (4, 5), (4, 3), (2, 1)),
         (1, 1, -1, -1), ((0, 2), (1, 2), (0, 1, 2), (0, 1, 2)), ((2, 3), (5, 6), (4, 3, 4), (2, 1, 3)), ((1, 2), (1, 2))),
        ((-1, -1, 1, 1), ((0, 1),) * 4, ((2, 3), (4, 5), (4, 3), (2, 1)),
         (1, 1, -1, -1), ((0, 2), (-1, 2), (-1, 2), (0, 1, 2)), ((2, 3), (5, 6), (4, 4), (2, 1, 3)), ((1, 2), (1, 2))),
    ]
    for sa, ta, Da, sb, tb, Db, axes in cases:
        a = yastn.rand(config=config_U1, s=sa, t=ta, D=Da, dtype=dtypes[0])
        b = yastn.rand(config=config_U1, s=sb, t=tb, D=Db, dtype=dtypes[1])
        a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
        b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)
        check_tensordot_grad(a, b, axes)
        check_tensordot_grad(a, b.conj(), axes, conj=(0, 1))
        check_tensordot_grad(b.conj(), a, axes[::-1], conj=(1, 0))


@torch_test
def test_tensordot_backward_symmetries(config_kwargs):
    """ gradients for a dense tensor and for a product symmetry """
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    a = yastn.rand(config=config_dense, s=(-1, 1, 1, -1), D=(2, 3, 4, 5))
    b = yastn.rand(config=config_dense, s=(1, -1, 1), D=(2, 3, 6))
    check_tensordot_grad(a, b, axes=((0, 1), (0, 1)))
    check_tensordot_grad(b, a, axes=((1, 0), (1, 0)))
    #
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    t1 = [(0, -1), (0, 1), (1, -1), (1, 1)]
    t2 = [(0, 0), (0, 2), (1, 0), (1, 2)]
    a = yastn.rand(config=config_Z2xU1, s=(-1, 1, 1, -1), t=(t1, t1, t1, t1),
                   D=((1, 2, 2, 4), (4, 2, 3, 2), (1, 2, 1, 3), (3, 1, 2, 1)))
    b = yastn.rand(config=config_Z2xU1, s=(1, -1, 1), t=(t1, t1, t2),
                   D=((1, 2, 2, 4), (4, 2, 3, 2), (3, 2, 1, 2)))
    check_tensordot_grad(a, b, axes=((0, 1), (0, 1)))
    check_tensordot_grad(b, a, axes=((1, 0), (1, 0)))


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


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0", "--backend", "torch"])
