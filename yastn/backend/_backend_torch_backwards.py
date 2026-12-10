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
"""Support of torch as a data structure used by yastn."""
import contextlib
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Sequence
from functools import lru_cache
import numpy as np
import torch

from .._profile import nsys_profile
from .._cache_registry import register_cache

from .linalg.torch_svd_gesdd import SVDGESDD
from .linalg.torch_svds_scipy import SVDS_SCIPY
# from .linalg.torch_eig_arnoldi import SYMARNOLDI, SYMARNOLDI_2C


def _project_grad_dtype(grad, target_dtype):
    """Cast an accumulated gradient back to the dtype of its input operand.

    Backward passes promote to a common dtype (e.g. real+complex -> complex);
    the gradient of a lower-dtype input must be projected back to it, taking the
    real part when the input is real but the promoted gradient is complex.
    """
    if grad.dtype == target_dtype:
        return grad
    if grad.is_complex() and not torch.empty((), dtype=target_dtype).is_complex():
        grad = grad.real
    return grad.to(dtype=target_dtype)


def _blocks_tile(reshape, size):
    r"""Do the blocks of ``reshape`` tile ``[0, size)`` exactly, i.e. does every element of the flat
    data belong to some block?

    When they do, a loop that assigns every block covers the whole output and the output buffer does
    not need zero-initialization. Blocks are expected in increasing order of their slice; an
    out-of-order ``reshape`` conservatively returns ``False`` (falling back to a zeroed buffer).
    """
    covered = 0
    for slo, *_ in reshape:
        if slo.start != covered:
            return False
        covered = slo.stop
    return covered == size


def _svd_blocks_on_devices(data_in, meta, devices, out, reg, fullrank_uv, driver, diagnostics):
    r"""
    Per-block SVDs of one block-sparse SVD call, spread over ``devices``.

    The blocks are independent, and a chain of many small solver kernels per block leaves one GPU
    latency-bound; running blocks concurrently on several devices shortens the call. Blocks go to devices
    largest first, each to the least-loaded device, with estimated cost ``m n min(m, n)``. One Python
    thread per device (the solver releases the GIL) moves its blocks there, decomposes them, and copies
    the factors into ``out = (Udata, Sdata, Vhdata)`` on the input's device. Cross-device copies are
    ordered against the current streams of both devices, so no explicit synchronisation is needed.
    """
    cost = [Do[0] * Do[1] * min(Do) for _, Do, *_ in meta]
    load, assign = [0] * len(devices), [[] for _ in devices]
    for i in sorted(range(len(meta)), key=lambda i: -cost[i]):
        d = min(range(len(devices)), key=load.__getitem__)
        assign[d].append(meta[i])
        load[d] += cost[i]
    Udata, Sdata, Vhdata = out

    def work(dev, blocks):
        dev = torch.device(dev)
        ctx = torch.cuda.device(dev) if dev.type == 'cuda' else contextlib.nullcontext()
        with ctx, torch.no_grad():  # grad mode is thread-local; forward runs without a graph
            for slo, Do, slU, DU, slS, slV, DV in blocks:
                U, S, Vh = SVDGESDD.forward(data_in[slo].view(Do).to(dev), reg, fullrank_uv, driver, diagnostics)
                Udata[slU].view(DU).copy_(U)
                Sdata[slS].copy_(S)
                Vhdata[slV].view(DV).copy_(Vh)

    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        for f in [ex.submit(work, dev, blocks) for dev, blocks in zip(devices, assign) if blocks]:
            f.result()


class kernel_svd(torch.autograd.Function):
    @staticmethod
    def forward(data_in, meta, sizes, fullrank_uv=False, ad_decomp_reg=1.0e-12, driver=None, diagnostics=None,
                devices=None):
        r"""
        ``devices``: optional sequence of devices to spread the per-block SVDs over
        (see :func:`_svd_blocks_on_devices`); the factors are returned on the input's device.
        """
        real_dtype = data_in.real.dtype if data_in.is_complex() else data_in.dtype
        Udata = torch.empty((sizes[0],), dtype=data_in.dtype, device=data_in.device)
        Sdata = torch.empty((sizes[1],), dtype=real_dtype, device=data_in.device)
        Vhdata = torch.empty((sizes[2],), dtype=data_in.dtype, device=data_in.device)
        reg = torch.as_tensor(ad_decomp_reg, dtype=real_dtype, device=data_in.device)
        if devices:
            _svd_blocks_on_devices(data_in, meta, devices, (Udata, Sdata, Vhdata), reg, fullrank_uv, driver, diagnostics)
            return Udata, Sdata, Vhdata
        for slo, Do, slU, DU, slS, slV, DV in meta:
            U, S, Vh = SVDGESDD.forward(data_in[slo].view(Do), reg, fullrank_uv, driver, diagnostics)
            Udata[slU].reshape(DU)[:] = U
            Sdata[slS] = S
            Vhdata[slV].reshape(DV)[:] = Vh
        return Udata, Sdata, Vhdata

    @staticmethod
    # inputs is a Tuple of all of the inputs passed to forward.
    # output is the output of the forward().
    def setup_context(ctx, inputs, output):
        data_in, meta, _, _, ad_decomp_reg, _, diagnostics, *_ = inputs
        reg = torch.as_tensor(ad_decomp_reg, dtype=data_in.real.dtype, device=data_in.device)
        Udata, Sdata, Vhdata = output
        ctx.save_for_backward(Udata, Sdata, Vhdata, reg)
        ctx.meta = meta
        ctx.size_in = data_in.numel()
        ctx.diagnostics = diagnostics

    @staticmethod
    def backward(ctx, Udata_b, Sdata_b, Vhdata_b):
        Udata, Sdata, Vhdata, reg = ctx.saved_tensors
        Smax = Sdata.max()
        data_b= torch.zeros((ctx.size_in,), dtype=Udata.dtype, device=Udata.device)
        for slo, Do, slU, DU, slS, slV, DV in ctx.meta:
            loc_ctx = SimpleNamespace(diagnostics=ctx.diagnostics,
                saved_tensors = (Udata[slU].view(DU), Sdata[slS], Vhdata[slV].view(DV), reg, Smax))
            data_b[slo].view(Do)[:], _, _, _, _ = SVDGESDD.backward(loc_ctx, Udata_b[slU].view(DU), Sdata_b[slS], Vhdata_b[slV].view(DV))
        return data_b, None, None, None, None, None, None, None


class kernel_svds_scipy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, data_in, meta, sizes, thresh, solver, **kwargs):
        real_dtype = data_in.real.dtype if data_in.is_complex() else data_in.dtype
        Udata = torch.empty((sizes[0],), dtype=data_in.dtype, device=data_in.device)
        Sdata = torch.empty((sizes[1],), dtype=real_dtype, device=data_in.device)
        Vhdata = torch.empty((sizes[2],), dtype=data_in.dtype, device=data_in.device)
        for slo, Do, slU, DU, slS, slV, DV in meta:
            k = slS.stop - slS.start
            U, S, V = SVDS_SCIPY.apply(data_in[slo].view(Do), k, thresh, solver, **kwargs)
            Udata[slU].reshape(DU)[:] = U
            Sdata[slS] = S
            Vhdata[slV].reshape(DV)[:] = V

        ctx.save_for_backward(Udata, Sdata, Vhdata)
        ctx.meta = meta
        ctx.size_in = data_in.numel()
        return Udata, Sdata, Vhdata

    @staticmethod
    def backward(ctx, Udata_b, Sdata_b, Vhdata_b):
        raise Exception("backward not implemented")
        Udata, Sdata, Vhdata = ctx.saved_tensors
        data_b= torch.zeros((data_size,), dtype=Udata.dtype, device=Udata.device)
        return None,None,None,None,None,None


class kernel_dot(torch.autograd.Function):
    @staticmethod
    def forward(data_A, data_B, meta, size_C):
        dtype = torch.promote_types(data_A.dtype, data_B.dtype)
        if dtype != data_A.dtype:
            data_A = data_A.to(dtype=dtype)
        if dtype != data_B.dtype:
            data_B = data_B.to(dtype=dtype)
        newdata = torch.zeros((size_C,), dtype=dtype, device=data_A.device)
        for slc, Dc, sla, Da, slb, Db in meta:
            newdata[slc].view(Dc)[:] = data_A[sla].view(Da) @ data_B[slb].view(Db)
        return newdata

    @staticmethod
    def setup_context(ctx, inputs, output):
        data_A, data_B, meta, _ = inputs
        ctx.save_for_backward(data_A, data_B)
        ctx.meta= meta

    @staticmethod
    def backward(ctx, data_C_b):
        # adjoint of block-sparse matrix-matrix multiplication A.B = C
        # A_b = C_b.B^T ; B_b = A^T . C_b
        data_A, data_B = ctx.saved_tensors
        data_A_dtype, data_B_dtype = data_A.dtype, data_B.dtype
        dtype = torch.promote_types(data_A.dtype, data_B.dtype)
        data_A_b = torch.zeros_like(data_A, dtype=dtype)
        data_B_b = torch.zeros_like(data_B, dtype=dtype)
        if dtype != data_A.dtype:
            data_A = data_A.to(dtype=dtype)
        if dtype != data_B.dtype:
            data_B = data_B.to(dtype=dtype)
        for slc, Dc, sla, Da, slb, Db in ctx.meta:
            Ab = data_A_b[sla].view(Da)
            Bb = data_B_b[slb].view(Db)
            Cb = data_C_b[slc].view(Dc)
            B = data_B[slb].view(Db)
            A = data_A[sla].view(Da)
            Ab += Cb @ B.adjoint()  #  += is for fuse_contracted
            Bb += A.adjoint() @ Cb
        # project gradients back to each input's dtype (real+complex mixes)
        data_A_b = _project_grad_dtype(data_A_b, data_A_dtype)
        data_B_b = _project_grad_dtype(data_B_b, data_B_dtype)
        return data_A_b, data_B_b, None, None


class kernel_transpose_dot_sum(torch.autograd.Function):
    @staticmethod
    def forward(data_A, data_B, meta, reshape_A, reshape_B, order_A, order_B, size_C):
        dtype = torch.promote_types(data_A.dtype, data_B.dtype)
        if dtype != data_A.dtype:
            data_A = data_A.to(dtype=dtype)
        if dtype != data_B.dtype:
            data_B = data_B.to(dtype=dtype)
        data_C = torch.zeros((size_C,), dtype=dtype, device=data_A.device)
        At = {ii: data_A[slo].view(Do).permute(order_A).reshape(Dl, Dr) for ii, (slo, Do, Dl, Dr) in enumerate(reshape_A)}
        Bt = {ii: data_B[slo].view(Do).permute(order_B).reshape(Dl, Dr) for ii, (slo, Do, Dl, Dr) in enumerate(reshape_B)}
        for sln, Dn, ta, tb in meta:
            data_C[sln].view(Dn)[:] += At[ta] @ Bt[tb]
        return data_C

    @staticmethod
    def setup_context(ctx, inputs, output):
        data_A, data_B, meta, reshape_A, reshape_B, order_A, order_B, _ = inputs
        ctx.save_for_backward(data_A, data_B)
        ctx.meta = meta
        ctx.reshape_A = reshape_A
        ctx.reshape_B = reshape_B
        ctx.order_A = order_A
        ctx.order_B = order_B

    @staticmethod
    def backward(ctx, data_C_b):
        # adjoint of block-sparse matrix-matrix multiplication A . B = C
        # A_b = C_b . B^T ; B_b = A^T . C_b
        data_A, data_B = ctx.saved_tensors
        data_A_dtype, data_B_dtype = data_A.dtype, data_B.dtype
        promoted_dtype = torch.promote_types(torch.promote_types(data_A_dtype, data_B_dtype), data_C_b.dtype)
        inv_order_A = tuple(np.argsort(ctx.order_A))
        inv_order_B = tuple(np.argsort(ctx.order_B))

        if promoted_dtype != data_A.dtype:
            data_A = data_A.to(dtype=promoted_dtype)
        if promoted_dtype != data_B.dtype:
            data_B = data_B.to(dtype=promoted_dtype)
        if promoted_dtype != data_C_b.dtype:
            data_C_b = data_C_b.to(dtype=promoted_dtype)

        At = {ii: data_A[slo].view(Do).permute(ctx.order_A).reshape(Dl, Dr) for ii, (slo, Do, Dl, Dr) in enumerate(ctx.reshape_A)}
        Bt = {ii: data_B[slo].view(Do).permute(ctx.order_B).reshape(Dl, Dr) for ii, (slo, Do, Dl, Dr) in enumerate(ctx.reshape_B)}
        # Block accumulators are (Dl, Dr) views into a single buffer laid out like the input:
        # one allocation and one zero-fill instead of one per block.
        acc_A = torch.zeros_like(data_A)
        acc_B = torch.zeros_like(data_B)
        At_b = {ii: acc_A[slo].view(Dl, Dr) for ii, (slo, Do, Dl, Dr) in enumerate(ctx.reshape_A)}
        Bt_b = {ii: acc_B[slo].view(Dl, Dr) for ii, (slo, Do, Dl, Dr) in enumerate(ctx.reshape_B)}

        for sln, Dn, ta, tb in ctx.meta:
            tmp = data_C_b[sln].view(Dn)
            At_b[ta].addmm_(tmp, Bt[tb].adjoint())   # fused; no temporary per GEMM
            Bt_b[tb].addmm_(At[ta].adjoint(), tmp)
        del At, Bt   # permuted copies of the inputs are dead once the GEMMs are done

        # Permute each accumulated block back into the input layout. Every block is assigned (blocks
        # that no meta entry touches carry the zeros of acc_*), so the output needs zero-init only
        # where the blocks leave gaps in the flat data. Each accumulator is released as soon as its
        # gradient is built, so the two sides never hold four full-size buffers at once.
        data_A_b = torch.empty_like(data_A) if _blocks_tile(ctx.reshape_A, data_A.numel()) else torch.zeros_like(data_A)
        for v, (sl, Di, _, _) in zip(At_b.values(), ctx.reshape_A):
            inv_Di = tuple(Di[n] for n in ctx.order_A)
            data_A_b[sl].reshape(Di)[:] = v.reshape(inv_Di).permute(inv_order_A)
        del acc_A, At_b

        data_B_b = torch.empty_like(data_B) if _blocks_tile(ctx.reshape_B, data_B.numel()) else torch.zeros_like(data_B)
        for v, (sl, Di, _, _) in zip(Bt_b.values(), ctx.reshape_B):
            inv_Di = tuple(Di[n] for n in ctx.order_B)
            data_B_b[sl].reshape(Di)[:] = v.reshape(inv_Di).permute(inv_order_B)
        del acc_B, Bt_b

        # project gradients back to each input's dtype (real+complex mixes)
        data_A_b = _project_grad_dtype(data_A_b, data_A_dtype)
        data_B_b = _project_grad_dtype(data_B_b, data_B_dtype)

        return data_A_b, data_B_b, None, None, None, None, None, None


class kernel_negate_blocks(torch.autograd.Function):

    @staticmethod
    def _sign(slices : Sequence[Sequence[int]], n, device):
        # 2 * (int8 * n) + bool * n mem cost
        #
        sl = torch.as_tensor(slices, dtype=torch.long, device=device)  # (N, 2)
        delta = torch.zeros(n + 1, dtype=torch.int8, device=device)
        delta.index_put_((sl[:, 0],), torch.tensor(1, dtype=torch.int8, device=device), accumulate=True)
        delta.index_put_((sl[:, 1],), torch.tensor(-1, dtype=torch.int8, device=device), accumulate=True)
        delta.cumsum_(0)              # in-place cumulative sum, shape (n+1,)
        delta.mul_(-2).add_(1)        # +1 / -1, shape (n,)
        return delta[:n]

    @staticmethod
    def forward(data_in, slices):
        return data_in * kernel_negate_blocks._sign(slices, data_in.numel(), data_in.device)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, slices = inputs
        ctx.slices = slices

    @staticmethod
    def backward(ctx, data_out_b):
        return data_out_b * kernel_negate_blocks._sign(ctx.slices, data_out_b.numel(), data_out_b.device), None


class kernel_apply_mask(torch.autograd.Function):
    @staticmethod
    def forward(data_in, mask, meta, size_out, axis, ndim):
        slc0 = (slice(None),) * axis
        slc2 = (slice(None),) * (ndim - (axis + 1))
        data_out = torch.zeros((size_out,), dtype=data_in.dtype, device=data_in.device)
        for sln, Dn, sla, Da, tm in meta:
            slcs = slc0 + (mask[tuple(tm)],) + slc2
            data_out[slice(*sln)].view(tuple(Dn))[:] = data_in[slice(*sla)].view(tuple(Da))[slcs]
        return data_out

    def setup_context(ctx, inputs, output):
        data_in, mask, meta, _, axis, ndim = inputs
        ctx.mask = mask
        ctx.meta = meta
        ctx.axis = axis
        ctx.ndim = ndim
        ctx.size_in = data_in.numel()

    @staticmethod
    def backward(ctx, data_out_b):
        mask = ctx.mask
        slc0 = (slice(None),) * ctx.axis
        slc2 = (slice(None),) * (ctx.ndim - (ctx.axis + 1))
        data_in_b = torch.zeros((ctx.size_in,), dtype=data_out_b.dtype, device=data_out_b.device)
        for sln, Dn, sla, Da, tm in ctx.meta:
            slcs = slc0 + (mask[tuple(tm)],) + slc2
            data_in_b[slice(*sla)].view(tuple(Da))[slcs] = data_out_b[slice(*sln)].view(tuple(Dn))
        return data_in_b, None, None, None, None, None


class kernel_embed_mask(torch.autograd.Function):
    @staticmethod
    def forward(data_in, mask, meta, size_out, axis, ndim):
        slc0 = (slice(None),) * axis
        slc2 = (slice(None),) * (ndim - (axis + 1))
        data_out = torch.zeros((size_out,), dtype=data_in.dtype, device=data_in.device)
        for sln, Dn, sla, Da, tm in meta:
            slcs = slc0 + (mask[tm],) + slc2
            data_out[sln].view(Dn)[slcs] = data_in[sla].view(Da)
        return data_out

    def setup_context(ctx, inputs, output):
        data_in, mask, meta, _, axis, ndim = inputs
        ctx.mask = mask
        ctx.meta = meta
        ctx.axis = axis
        ctx.ndim = ndim
        ctx.size_in = data_in.numel()

    @staticmethod
    def backward(ctx, data_out_b):
        mask = ctx.mask
        slc0 = (slice(None),) * ctx.axis
        slc2 = (slice(None),) * (ctx.ndim - (ctx.axis + 1))
        data_in_b = torch.zeros((ctx.size_in,), dtype=data_out_b.dtype, device=data_out_b.device)
        for sln, Dn, sla, Da, tm in ctx.meta:
            slcs = slc0 + (mask[tm],) + slc2
            data_in_b[sla].view(Da)[:] = data_out_b[sln].view(Dn)[slcs]
        return data_in_b, None, None, None, None, None


class kernel_embed_transpose(torch.autograd.Function):
    @staticmethod
    def forward(data_in, order, meta, size_out):
        data_out = torch.zeros((size_out,), dtype=data_in.dtype, device=data_in.device)
        for sln, Dn, slo, Do in meta:
            data_out[sln].view(Dn)[:] = data_in[slo].view(Do).permute(order)
        return data_out

    @staticmethod
    def setup_context(ctx, inputs, output):
        data_in, order, meta, _ = inputs
        ctx.order = order
        ctx.meta = meta
        ctx.size_in = data_in.numel()

    @staticmethod
    def backward(ctx, data_out_b):
        inv_order = tuple(np.argsort(ctx.order))
        data_in_b = torch.zeros((ctx.size_in,), dtype=data_out_b.dtype, device=data_out_b.device)
        for sln, Dn, slo, Do in ctx.meta:
            data_in_b[slo].view(Do)[:] = data_out_b[sln].view(Dn).permute(inv_order)
        return data_in_b, None, None, None


class kernel_embed_slices(torch.autograd.Function):
    @staticmethod
    def forward(data_in, meta, size_out):
        data_out = torch.zeros((size_out,), dtype=data_in.dtype, device=data_in.device)
        for sln, slo in meta:
            data_out[sln] = data_in[slo]
        return data_out

    @staticmethod
    def setup_context(ctx, inputs, output):
        data_in, meta, _ = inputs
        ctx.meta = meta
        ctx.size_in = data_in.numel()

    @staticmethod
    def backward(ctx, data_out_b):
        data_in_b = torch.zeros((ctx.size_in,), dtype=data_out_b.dtype, device=data_out_b.device)
        for sln, slo in ctx.meta:
            data_in_b[slo] = data_out_b[sln]
        return data_in_b, None, None


class kernel_transpose_and_merge(torch.autograd.Function):
    @staticmethod
    def forward(data_in, order, meta, size_out):
        data_out = torch.zeros((size_out,), dtype=data_in.dtype, device=data_in.device)
        for sln, Dn, slo, Do, ssln, Dns in meta:
            data_out[sln].reshape(Dn)[ssln] = data_in[slo].reshape(Do).permute(order).reshape(Dns)
        return data_out

    @staticmethod
    def setup_context(ctx, inputs, output):
        data_in, order, meta, _ = inputs
        ctx.order = order
        ctx.meta = meta
        ctx.size_in = data_in.numel()

    @staticmethod
    def backward(ctx, data_out_b):
        inv_order = tuple(np.argsort(ctx.order))
        data_in_b = torch.zeros((ctx.size_in,), dtype=data_out_b.dtype, device=data_out_b.device)
        for sln, Dn, slo, Do, ssln, _ in ctx.meta:
            inv_Do = tuple(Do[n] for n in ctx.order)
            data_in_b[slo].view(Do)[:] = data_out_b[sln].view(Dn)[ssln].view(inv_Do).permute(inv_order)
        return data_in_b, None, None, None


@register_cache
@lru_cache(maxsize=1024)
@nsys_profile
def pack_transpose_and_merge_params(order, meta, size_in):
    r"""
    Precompute small per-block parameter tensors for the scatter/index-map variant of
    ``transpose_and_merge``. ``order`` is the single global permutation shared by all blocks,
    so each source element's destination flat index is pure integer arithmetic.

    Blocks are sorted by their source start so that ``searchsorted`` maps a global source
    position to its block. ``params['contiguous']`` records whether the source blocks tile
    ``[0, size_in)`` exactly. When they do not (e.g. the sub-legs ``struct_sub`` path of
    ``_fuse_blocks``, which fuses only a subset of source blocks), some source positions belong
    to no block; :class:`kernel_transpose_and_merge_scatter` then routes those to a sentinel sink.
    """
    if not meta:
        return None
    ndimo, ndimn = len(order), len(meta[0][1])
    rows = np.array([(slo.start, slo.stop, sln.start, *Do, *Dn, *(s.start for s in ssln), *Dns)
                     for sln, Dn, slo, Do, ssln, Dns in meta], dtype=np.int64).reshape(len(meta), -1)
    c = np.cumsum([3, ndimo, ndimn, ndimn])
    return pack_merge_params_np(order, rows[:, :2], rows[:, 3:c[1]], rows[:, 2],
                                rows[:, c[1]:c[2]], rows[:, c[2]:c[3]], rows[:, c[3]:], size_in)


def _strides_np(D):
    r"""Row-major inner strides of each row of ``D`` (``[nblocks, ndim]``)."""
    s = np.ones_like(D)
    for d in range(D.shape[1] - 2, -1, -1):
        s[:, d] = s[:, d + 1] * D[:, d + 1]
    return s


def pack_merge_params_np(order, slo, Do, sln_start, Dn, ssln_start, Dns, size_in, device='cpu'):
    r"""
    Vectorized builder of the :func:`pack_transpose_and_merge_params` dict from per-block integer
    arrays (one row per block): ``slo`` [n, 2] source range, ``Do`` source shape, ``sln_start``
    destination block start, ``Dn`` destination block shape, ``ssln_start`` offsets of the sub-block
    inside it and ``Dns`` its shape. Each source block lands in its destination as
    ``out[sln].reshape(Dn)[ssln] = data[slo].reshape(Do).permute(order).reshape(Dns)``.
    The index tensors are placed on ``device``.
    """
    order = tuple(int(x) for x in order)
    inv_order = np.argsort(order)
    ind = np.argsort(slo[:, 0], kind='stable')
    slo, Do, sln_start, Dn, ssln_start, Dns = (np.asarray(x, dtype=np.int64)[ind]
                                               for x in (slo, Do, sln_start, Dn, ssln_start, Dns))
    contiguous = bool(slo[0, 0] == 0 and slo[-1, 1] == size_in and np.all(slo[1:, 0] == slo[:-1, 1]))
    wperm = _strides_np(Do[:, order])[:, inv_order]          # weight of source index d in the permuted flat index
    # one packed [nblocks, K] int64 table (columns: slo_start, slo_stop, Do, wperm, sDo1, Dns,
    # sDns1, ssln_start, sDn1, sln_start) so _build_dest does a *single* per-element gather instead
    # of ~9; K = 3 + 3*ndimo + 4*ndimn.
    packed = torch.from_numpy(np.hstack([slo, Do, wperm, _strides_np(Do), Dns, _strides_np(Dns),
                                         ssln_start, _strides_np(Dn), sln_start[:, None]])).to(device=device)
    return {'ndimo': Do.shape[1], 'ndimn': Dn.shape[1], 'contiguous': contiguous,
            'slo_start': packed[:, 0].contiguous(),   # separate 1D copy for searchsorted
            'packed': packed}


@nsys_profile
def _build_dest(params, g, sentinel=None):
    r"""
    Vectorized destination flat index for arbitrary source positions ``g`` (int64 tensor).

    With ``sentinel is None`` every position in ``g`` is assumed to land in a block (contiguous
    coverage, or ``g`` restricted to real block positions as in the compact/hybrid path). With an
    int ``sentinel`` source positions that fall in a gap between blocks are routed to ``sentinel``
    (the caller's sink slot) rather than a wrong block.
    """
    ndimo, ndimn = params['ndimo'], params['ndimn']
    packed = params['packed']
    b = torch.searchsorted(params['slo_start'], g, right=True) - 1
    bc = b.clamp_min(0) if sentinel is not None else b        # keep gather indices valid for gaps

    # ``g`` is block-sorted, so ``bc`` has exactly one consecutive run per block. Expand each per-block
    # column to ``[len(g)]`` with ``repeat_interleave`` one at a time (pipelined) instead of gathering
    # the whole ``[len(g), K]`` at once -- peak working set is ~6 [len(g)] vectors, not K.
    blocks, counts = torch.unique_consecutive(bc, return_counts=True)
    col = lambda i: torch.repeat_interleave(packed[blocks, i], counts)   # column i -> [len(g)]

    o = 2
    l = g - col(0)                                           # slo_start
    i_perm = torch.zeros_like(g)                             # decode Do, permute, reshape(Dns)
    for d in range(ndimo):
        i_perm += ((l // col(o + 2*ndimo + d)) % col(o + d)) * col(o + ndimo + d)   # sDo1, Do, wperm

    o2 = o + 3 * ndimo
    i_dest = col(packed.shape[1] - 1).clone()               # sln_start; reshape(Dns) -> +ssln -> encode Dn
    for e in range(ndimn):
        i_dest += ((i_perm // col(o2 + ndimn + e)) % col(o2 + e) + col(o2 + 2*ndimn + e)) * col(o2 + 3*ndimn + e)

    if sentinel is not None:                                 # gap elements -> sink
        i_dest = torch.where((b >= 0) & (g < col(1)), i_dest, i_dest.new_full((), sentinel))   # slo_stop
    return i_dest


def build_source_to_dest(params, lo, hi, device, sentinel=None):
    r"""Destination flat index for the contiguous source range ``[lo, hi)`` (int64, on ``device``)."""
    g = torch.arange(lo, hi, dtype=torch.int64, device=device)
    return _build_dest(params, g, sentinel)


def _range_tiles(starts, stops, tile):
    r"""
    Yield the concatenated integer ranges ``[starts[i], stops[i])`` (int64 tensors on one device,
    disjoint) in chunks of at most ``tile`` positions (``None``/0: one chunk). The hybrid fuse/unfuse kernels
    rebuild their compact index maps from these chunks in the forward and again in the backward, so the
    transient index memory is bounded by ``tile`` and nothing of size of the data is saved for the backward.
    """
    lens = stops - starts
    cum = torch.cumsum(lens, 0)
    total = int(cum[-1]) if cum.numel() else 0
    off = cum - lens                                          # start offset of each range in the concatenation
    step = tile or max(total, 1)
    for lo in range(0, total, step):
        p = torch.arange(lo, min(lo + step, total), dtype=torch.int64, device=starts.device)
        b = torch.searchsorted(cum, p, right=True)            # range holding concatenated position p
        yield starts[b] + (p - off[b])


class kernel_transpose_and_merge_scatter(torch.autograd.Function):
    r"""
    Index-map variant of :class:`kernel_transpose_and_merge`. Collapses the per-block permute-copy
    loop into a single ``scatter_`` driven by a source->destination index map built on the fly on
    the GPU (uncached). ``chunk`` tiles the source range so the transient int64 index buffer is
    bounded by ``chunk`` rather than ``size_in`` (``None`` => single tile over the whole array).

    Several inputs can be scattered into one zero-initialized output: pass a list of params, one
    per input, with the first input as ``data_in`` and the others after ``dtype`` (the output
    dtype; ``None`` keeps that of ``data_in``). Destinations of different inputs are disjoint.

    When a params' ``contiguous`` is ``False`` (partial coverage, e.g. the sub-legs contraction
    path) source positions with no destination are routed to a one-element sink appended to the
    output; the sink is dropped on return and contributes zero gradient.
    """
    @staticmethod
    @nsys_profile("kernel_transpose_and_merge_scatter")
    def forward(data_in, params, size_out, chunk, dtype=None, *datas_more):
        params_list = params if isinstance(params, (list, tuple)) else [params]
        datas = (data_in, *datas_more)
        dtype = data_in.dtype if dtype is None else dtype
        contiguous = all(p['contiguous'] for p in params_list)
        sentinel = None if contiguous else size_out           # gaps -> sink slot at index size_out
        data_out = torch.zeros((size_out + (0 if contiguous else 1),), dtype=dtype, device=data_in.device)
        for p, d in zip(params_list, datas):
            step = chunk or max(d.numel(), 1)
            for lo in range(0, d.numel(), step):
                hi = min(lo + step, d.numel())
                s2d = build_source_to_dest(p, lo, hi, data_in.device, None if p['contiguous'] else sentinel)
                data_out.scatter_(0, s2d, d[lo:hi].to(dtype))
        return data_out if contiguous else data_out[:size_out]   # slice is a view, no copy

    @staticmethod
    def setup_context(ctx, inputs, output):
        # separate from forward so that torch.func transforms (torch.func.vjp) accept the Function
        data_in, params, size_out, chunk, *rest = inputs
        ctx.params_list = params if isinstance(params, (list, tuple)) else [params]
        ctx.chunk, ctx.size_out, ctx.n_inputs = chunk, size_out, len(inputs)
        ctx.metas_in = [(d.numel(), d.dtype) for d in (data_in, *rest[1:])]

    @staticmethod
    def backward(ctx, data_out_b):
        dev, size_out, chunk = data_out_b.device, ctx.size_out, ctx.chunk
        grads = []
        for params, (size_in, dtype) in zip(ctx.params_list, ctx.metas_in):
            data_in_b = torch.empty((size_in,), dtype=dtype, device=dev)
            step = chunk or max(size_in, 1)
            for lo in range(0, size_in, step):
                hi = min(lo + step, size_in)
                if params['contiguous']:                     # adjoint of a permutation = gather
                    g = data_out_b[build_source_to_dest(params, lo, hi, dev)]
                else:                                        # clamp sink in-range, zero gap grads
                    s2d = build_source_to_dest(params, lo, hi, dev, size_out)
                    g = data_out_b[s2d.clamp_max(size_out - 1)].masked_fill_(s2d >= size_out, 0)
                data_in_b[lo:hi] = _project_grad_dtype(g, dtype)
            grads.append(data_in_b)
        return (grads[0], *([None] * (min(ctx.n_inputs, 5) - 1)), *grads[1:])


class kernel_unmerge(torch.autograd.Function):
    @staticmethod
    def forward(data_in, meta, size_out):
        data_out = torch.zeros((size_out,), dtype=data_in.dtype, device=data_in.device)
        for sln, Dn, slo, Do, sslo in meta:
            data_out[sln].view(Dn)[:] = data_in[slo].view(tuple(Do))[sslo]
        return data_out

    @staticmethod
    def setup_context(ctx, inputs, output):
        data_in, meta, _ = inputs
        ctx.meta = meta
        ctx.size_in = data_in.numel()

    @staticmethod
    def backward(ctx, data_out_b):
        data_in_b = torch.zeros((ctx.size_in,), dtype=data_out_b.dtype, device=data_out_b.device)
        for sln, Dn, slo, Do, sslo in ctx.meta:
            data_in_b[slo].view(Do)[sslo] = data_out_b[sln].view(Dn)
        return data_in_b, None, None


class kernel_unmerge_scatter(torch.autograd.Function):
    r"""
    Index-map variant of :class:`kernel_unmerge`. Unmerge is a pure dest->source gather (no permute,
    dense dest), so a single ``data_in[gather_idx]`` replaces the per-block sub-block-copy loop. The
    index is built on the fly on the GPU (uncached) by reusing :func:`build_source_to_dest` with a
    meta relabeled to the ``order = identity`` case (see ``backend_torch.unmerge``). ``chunk`` tiles
    the dest range so the transient int64 index buffer is bounded by ``chunk`` rather than ``size_out``.
    """
    @staticmethod
    def forward(data_in, params, size_out, chunk):
        data_out = torch.empty((size_out,), dtype=data_in.dtype, device=data_in.device)
        dev = data_in.device
        step = size_out if not chunk else chunk
        for lo in range(0, size_out, step):
            hi = min(lo + step, size_out)
            gidx = build_source_to_dest(params, lo, hi, dev)   # dest [lo,hi) -> source flat index
            data_out[lo:hi] = data_in[gidx]
        return data_out

    @staticmethod
    def setup_context(ctx, inputs, output):
        data_in, params, _, chunk = inputs
        ctx.params = params
        ctx.chunk = chunk
        ctx.size_in = data_in.numel()

    @staticmethod
    def backward(ctx, data_out_b):
        params, chunk, dev = ctx.params, ctx.chunk, data_out_b.device
        size_out = data_out_b.numel()
        data_in_b = torch.zeros((ctx.size_in,), dtype=data_out_b.dtype, device=dev)
        step = size_out if not chunk else chunk
        for lo in range(0, size_out, step):
            hi = min(lo + step, size_out)
            gidx = build_source_to_dest(params, lo, hi, dev)   # adjoint of a gather = scatter-add
            data_in_b.scatter_add_(0, gidx, data_out_b[lo:hi])
        return data_in_b, None, None, None


class kernel_transpose_and_merge_hybrid(torch.autograd.Function):
    r"""
    Hybrid of :class:`kernel_transpose_and_merge` (loop) and its scatter variant. Large blocks go
    through the per-block permute-copy loop (bandwidth-optimal, no index build); the many small
    blocks go through a compact scatter over their source positions (``starts``/``stops`` of the small
    source blocks) and destinations from ``params``, both built per ``tile`` in the forward and rebuilt in
    the backward (only small-block data is touched, no sentinel). Large and small blocks write disjoint
    regions of the output.
    """
    @staticmethod
    def forward(data_in, order, meta_large, params, starts, stops, tile, size_out):
        data_out = torch.zeros((size_out,), dtype=data_in.dtype, device=data_in.device)
        for sln, Dn, slo, Do, ssln, Dns in meta_large:
            data_out[sln].reshape(Dn)[ssln] = data_in[slo].reshape(Do).permute(order).reshape(Dns)
        for src in _range_tiles(starts, stops, tile):
            data_out.scatter_(0, _build_dest(params, src), data_in[src])
        return data_out

    @staticmethod
    def setup_context(ctx, inputs, output):
        data_in, order, meta_large, params, starts, stops, tile, _ = inputs
        ctx.order, ctx.meta_large, ctx.params, ctx.tile = order, meta_large, params, tile
        ctx.save_for_backward(starts, stops)
        ctx.size_in = data_in.numel()

    @staticmethod
    def backward(ctx, data_out_b):
        order = ctx.order
        inv_order = tuple(np.argsort(order))
        starts, stops = ctx.saved_tensors
        data_in_b = torch.zeros((ctx.size_in,), dtype=data_out_b.dtype, device=data_out_b.device)
        for sln, Dn, slo, Do, ssln, _ in ctx.meta_large:
            inv_Do = tuple(Do[n] for n in order)
            data_in_b[slo].view(Do)[:] = data_out_b[sln].view(Dn)[ssln].view(inv_Do).permute(inv_order)
        for src in _range_tiles(starts, stops, ctx.tile):    # adjoint of the compact scatter = gather
            data_in_b[src] = data_out_b[_build_dest(ctx.params, src)]
        return data_in_b, None, None, None, None, None, None, None


class kernel_unmerge_hybrid(torch.autograd.Function):
    r"""
    Hybrid of :class:`kernel_unmerge` (loop) and its gather variant. Large blocks go through the
    per-block sub-block-copy loop; the many small blocks go through a compact gather over their dest
    positions (``starts``/``stops`` of the small dest blocks) and source indices from ``params`` (relabeled
    dest -> source), both built per ``tile`` in the forward and rebuilt in the backward.
    """
    @staticmethod
    def forward(data_in, meta_large, params, starts, stops, tile, size_out):
        data_out = torch.zeros((size_out,), dtype=data_in.dtype, device=data_in.device)
        for sln, Dn, slo, Do, sslo in meta_large:
            data_out[sln].view(Dn)[:] = data_in[slo].view(tuple(Do))[sslo]
        for dst in _range_tiles(starts, stops, tile):
            data_out[dst] = data_in[_build_dest(params, dst)]
        return data_out

    @staticmethod
    def setup_context(ctx, inputs, output):
        data_in, meta_large, params, starts, stops, tile, _ = inputs
        ctx.meta_large, ctx.params, ctx.tile = meta_large, params, tile
        ctx.save_for_backward(starts, stops)
        ctx.size_in = data_in.numel()

    @staticmethod
    def backward(ctx, data_out_b):
        starts, stops = ctx.saved_tensors
        data_in_b = torch.zeros((ctx.size_in,), dtype=data_out_b.dtype, device=data_out_b.device)
        for sln, Dn, slo, Do, sslo in ctx.meta_large:
            data_in_b[slo].view(Do)[sslo] = data_out_b[sln].view(Dn)
        for dst in _range_tiles(starts, stops, ctx.tile):   # adjoint of the compact gather = scatter-add
            data_in_b.scatter_add_(0, _build_dest(ctx.params, dst), data_out_b[dst])
        return data_in_b, None, None, None, None, None, None
