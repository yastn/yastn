#!/usr/bin/env python3
# Copyright 2026 The YASTN Authors. All Rights Reserved.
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
"""SPMD (torch.distributed) correctness test for
``contract_with_unroll(distributed=True)`` — the multi-node
``_oe_blocksparse_dist`` path.

Every rank builds a structurally identical network, runs the distributed
contraction, and compares forward + backward against the *serial*
(``devices=None``) path on the same rank. Covers single-key (contracted-only
unroll) and multi-key (output-unrolled) contractions.

Launch (single node, N ranks):

    torchrun --nproc_per_node=2 tests/tensor/test_oe_blocksparse_dist.py
    torchrun --nproc_per_node=4 tests/tensor/test_oe_blocksparse_dist.py

Backend/device is auto-selected: ``nccl``/CUDA when GPUs are present (one rank
per GPU via ``LOCAL_RANK``), else ``gloo``/CPU (validates SPMD logic,
collectives and autograd without GPUs). Exit code 0 iff every rank passes.

A pytest wrapper (``test_distributed_via_torchrun``) launches the 2- and 4-rank
runs as subprocesses; it is skipped unless the torch backend is selected.
"""
import os
import socket
import subprocess
import sys

import pytest

# Under torchrun, sys.path[0] is this script's directory, so the source-tree
# ``yastn`` package (repo root) is not importable. Put the repo root first.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

TOL = 1e-9
TOL_AD = 1e-7


# --------------------------------------------------------------------------- #
# Network + per-case builders (identical on every rank given a fixed seed).
# --------------------------------------------------------------------------- #
def _build(cfg, fuse=None, dtypes=('float64', 'float64', 'float64'), seed=1234):
    import torch
    import yastn
    torch.manual_seed(seed)
    leg_i = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    leg_j = yastn.Leg(cfg, s=1, t=(0, 1), D=(3, 2))
    leg_k = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    leg_l = yastn.Leg(cfg, s=1, t=(0, 1), D=(3, 2))
    A = yastn.rand(config=cfg, legs=[leg_i, leg_j.conj()], n=0, dtype=dtypes[0])
    B = yastn.rand(config=cfg, legs=[leg_j, leg_k.conj()], n=0, dtype=dtypes[1])
    C = yastn.rand(config=cfg, legs=[leg_k, leg_l.conj()], n=0, dtype=dtypes[2])
    if fuse is not None:  # output leg 'l' is a fusion of two legs
        C = yastn.rand(config=cfg, legs=[leg_k, leg_l.conj(), leg_l.conj()], n=0, dtype=dtypes[2])
        C = C.fuse_legs(axes=(0, (1, 2)), mode=fuse)
    return (A, B, C), (leg_i, leg_j, leg_k, leg_l)


# unroll specs: label -> list[SlicedLeg]. 'j'/'k' are contracted (single-key),
# 'i' is an output index (multi-key: assembled with block()).
def _unroll_contracted(legs):
    import yastn
    _, leg_j, _, _ = legs
    return {'j': yastn.make_sliced_legs(leg_j)}


def _unroll_output(legs):
    import yastn
    leg_i, _, _, _ = legs
    return {'i': yastn.make_sliced_legs(leg_i)}


def _unroll_mixed(legs):
    import yastn
    leg_i, leg_j, _, _ = legs
    return {'i': yastn.make_sliced_legs(leg_i), 'j': yastn.make_sliced_legs(leg_j)}


_REAL = ('float64', 'float64', 'float64')
_REAL_COMPLEX = ('float64', 'complex128', 'float64')

_CASES = [
    ("single-key (contracted 'j')", _unroll_contracted, None, _REAL),
    ("multi-key (output 'i')", _unroll_output, None, _REAL),
    ("mixed (output 'i' + contracted 'j')", _unroll_mixed, None, _REAL),
    ("mixed, hard-fused output 'l'", _unroll_mixed, 'hard', _REAL),
    ("mixed, meta-fused output 'l'", _unroll_mixed, 'meta', _REAL),
    # with 4 ranks, some have no combination of slices to contract
    ("single-key, real and complex inputs", _unroll_contracted, None, _REAL_COMPLEX),
    ("multi-key, real and complex inputs", _unroll_output, None, _REAL_COMPLEX),
]


def _contract(A, B, C, unroll, path, **kw):
    import yastn
    return yastn.contract_with_unroll(
        A, ('i', 'j'), B, ('j', 'k'), C, ('k', 'l'), ('i', 'l'),
        unroll=unroll, optimize=path, **kw)


def _forward_diff(cfg, spec, fuse, dtypes):
    import yastn
    (A, B, C), legs = _build(cfg, fuse, dtypes)
    path, _ = yastn.get_contraction_path(
        A, ('i', 'j'), B, ('j', 'k'), C, ('k', 'l'), ('i', 'l'))
    unroll = spec(legs)
    serial = _contract(A, B, C, unroll, path, devices=None)
    distrib = _contract(A, B, C, unroll, path, distributed=True)
    if fuse is not None:
        serial, distrib = serial.unfuse_legs(axes=1), distrib.unfuse_legs(axes=1)
        assert serial.ndim == distrib.ndim == 3
    return float(yastn.norm(distrib - serial))


def _backward_diff(cfg, spec, fuse, dtypes):
    import yastn
    # serial reference
    (A, B, C), legs = _build(cfg, fuse, dtypes)
    path, _ = yastn.get_contraction_path(
        A, ('i', 'j'), B, ('j', 'k'), C, ('k', 'l'), ('i', 'l'))
    for t in (A, B, C):
        t.requires_grad_(True)
    _contract(A, B, C, spec(legs), path, devices=None).norm().backward()
    ref_grads = [A.grad(), B.grad(), C.grad()]

    # distributed
    (A2, B2, C2), legs2 = _build(cfg, fuse, dtypes)
    for t in (A2, B2, C2):
        t.requires_grad_(True)
    _contract(A2, B2, C2, spec(legs2), path, distributed=True).norm().backward()
    dist_grads = [A2.grad(), B2.grad(), C2.grad()]

    return max(float(yastn.norm(g - r)) for g, r in zip(dist_grads, ref_grads))


def _backward_diff_without_blocks(cfg):
    """ Z2 network, where one of two combinations of slices gives a result without blocks: for u=1,
    charges of each two tensors match, but not of all three around the loop i-j-k. """
    import torch
    import yastn
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    leg_u = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))
    grads = []
    for kw in ({'devices': None}, {'distributed': True}):
        torch.manual_seed(1234)
        a = yastn.rand(config=cfg, legs=[leg_u, leg, leg])
        b = yastn.rand(config=cfg, legs=[leg.conj(), leg])
        c = yastn.rand(config=cfg, legs=[leg.conj(), leg.conj()])
        d = yastn.rand(config=cfg, legs=[leg_u.conj(), leg])
        for t in (a, b, c, d):
            t.requires_grad_(True)
        yastn.contract_with_unroll(a, 'uij', b, 'jk', c, 'ki', d, 'up', 'p', unroll={'u': 1}, **kw).norm().backward()
        grads.append([t.grad() for t in (a, b, c, d)])
    return max(float(yastn.norm(g - r)) for g, r in zip(*grads))


def _traced_mismatch(cfg, spec, fuse, dtypes):
    """FLOP tracing with distributed=True: every rank must report the serial count of the
    whole contraction (each rank counts its bin, the counts are summed) and the serial
    output struct and dtype, with empty data. Returns a description of the mismatch, or ''."""
    import yastn
    (A, B, C), legs = _build(cfg, fuse, dtypes)
    path, _ = yastn.get_contraction_path(
        A, ('i', 'j'), B, ('j', 'k'), C, ('k', 'l'), ('i', 'l'))
    with yastn.trace_flops() as ref:
        serial = _contract(A, B, C, spec(legs), path, devices=None)
    with yastn.trace_flops() as tr:
        distrib = _contract(A, B, C, spec(legs), path, distributed=True)
    if (tr.gemm, tr.sum) != (ref.gemm, ref.sum) or ref.gemm == 0:
        return f"counts {(tr.gemm, tr.sum)} != serial {(ref.gemm, ref.sum)}"
    if distrib.struct != serial.struct:
        return "struct differs from serial"
    if distrib.yastn_dtype != serial.yastn_dtype:
        return "dtype differs from serial"
    if distrib.config.backend.get_size(distrib.data) != 0:
        return "data not empty"
    return ""


def _sharded_prefilter_mismatch(cfg, spec, fuse, dtypes, rank, world):
    """The prefilter sharded over ranks and gathered (as the distributed driver does it) must
    equal the unsharded call. Returns a description of the mismatch, or ''."""
    import torch.distributed as dist
    import yastn
    from yastn.tensor.oe_blocksparse import _metadata_filter_combos
    from yastn.tensor._oe_blocksparse_dist import _merge_prefilter_shards
    (A, B, C), legs = _build(cfg, fuse, dtypes)
    net = (A, ('i', 'j'), B, ('j', 'k'), C, ('k', 'l'), ('i', 'l'))
    path, _ = yastn.get_contraction_path(*net)
    unroll = spec(legs)
    ncombos = 1
    for v in unroll.values():
        ncombos *= len(v)
    args = ((A, B, C), [('i', 'j'), ('j', 'k'), ('k', 'l')], ('i', 'l'), unroll, path)
    ref = _metadata_filter_combos(*args, collect_dim_overrides=True)
    shard = _metadata_filter_combos(*args, collect_dim_overrides=True,
                                    combo_indices=range(rank, ncombos, world))
    shards = [None] * world
    dist.all_gather_object(shards, shard)
    return "" if _merge_prefilter_shards(shards) == ref else "merged shards differ from serial"


# --------------------------------------------------------------------------- #
# SPMD entry point (run under torchrun).
# --------------------------------------------------------------------------- #
def _run_spmd():
    import torch
    import torch.distributed as dist
    import yastn

    world = int(os.environ.get("WORLD_SIZE", 1))
    # Use CUDA/NCCL only when each rank can own a distinct GPU; otherwise fall
    # back to gloo/CPU (a single-GPU box can't give N>1 ranks their own device).
    use_cuda = (torch.cuda.is_available()
                and torch.cuda.device_count() >= world
                and os.environ.get("YASTN_DIST_TEST_CPU", "0") != "1")
    backend = 'nccl' if use_cuda else 'gloo'
    dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world = dist.get_world_size()
    if use_cuda:
        local_rank = int(os.environ.get('LOCAL_RANK', rank % torch.cuda.device_count()))
        torch.cuda.set_device(local_rank)
        device = f'cuda:{local_rank}'
        reduce_dev = device
    else:
        device = 'cpu'
        reduce_dev = 'cpu'

    cfg = yastn.make_config(sym='U1', backend='torch',
                            default_device=device, default_dtype='float64')
    cfg_Z2 = yastn.make_config(sym='Z2', backend='torch',
                               default_device=device, default_dtype='float64')

    checks = []
    for label, *case in _CASES:
        checks.append((f"forward, {label}", TOL, _forward_diff, (cfg, *case)))
        checks.append((f"backward, {label}", TOL_AD, _backward_diff, (cfg, *case)))
    checks.append(("backward, partial result without blocks", TOL_AD, _backward_diff_without_blocks, (cfg_Z2,)))

    failures = []
    for label, tol, fun, args in checks:
        try:
            diff = fun(*args)
            if not (diff < tol):
                failures.append(f"[{label}] diff {diff:.3e} >= {tol:.0e}")
            if rank == 0:
                print(f"rank0 {label}: {diff:.2e}", flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            failures.append(f"[{label}] EXCEPTION: {e}\n{traceback.format_exc()}")

    # FLOP tracing across ranks (lazy 0: counted from charge histograms), and the sharded prefilter
    cfg0 = yastn.make_config(sym='U1', backend='torch', default_device=device,
                             default_dtype='float64', tensordot_policy='no_fusion', lazy_threshold=0)
    for label, *case in _CASES:
        try:
            for what, msg in (("traced", _traced_mismatch(cfg0, *case)),
                              ("prefilter", _sharded_prefilter_mismatch(cfg0, *case, rank, world))):
                if msg:
                    failures.append(f"[{label}] {what}: {msg}")
            if rank == 0:
                print(f"rank0 {label}: traced + sharded prefilter checked", flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            failures.append(f"[{label}] EXCEPTION (traced): {e}\n{traceback.format_exc()}")

    n_fail = torch.tensor([len(failures)], dtype=torch.int64, device=reduce_dev)
    dist.all_reduce(n_fail, op=dist.ReduceOp.SUM)
    if failures:
        print(f"rank {rank}/{world} FAILURES:\n  " + "\n  ".join(failures), flush=True)
    dist.barrier()
    if rank == 0:
        total = int(n_fail.item())
        print(f"\n=== distributed test ({backend}, world={world}): "
              f"{'PASS' if total == 0 else f'FAIL ({total} failures)'} ===", flush=True)
    dist.destroy_process_group()
    return 0 if int(n_fail.item()) == 0 else 1


# --------------------------------------------------------------------------- #
# pytest wrapper: launch the SPMD script under torchrun.
# --------------------------------------------------------------------------- #
def _torch_selected(request):
    try:
        return 'torch' in request.config.getoption('--backend')
    except Exception:
        return False


@pytest.mark.parametrize("nproc", [2, 4])
def test_distributed_via_torchrun(request, nproc):
    if not _torch_selected(request):
        pytest.skip("Requires --backend torch")
    # No GPU-count gate: the SPMD script uses nccl/CUDA when each rank can own a
    # GPU and otherwise falls back to gloo/CPU, so it runs on any box.
    env = dict(os.environ)
    env["PYTHONPATH"] = _REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    # The default port of torchrun is fixed, and runs at the same time would collide.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]  # a free port
    cmd = [sys.executable, "-m", "torch.distributed.run", "--master_addr=127.0.0.1", f"--master_port={port}",
           f"--nproc_per_node={nproc}", "--nnodes=1", os.path.abspath(__file__)]
    proc = subprocess.run(cmd, env=env, cwd=os.getcwd(),
                          capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise AssertionError(
            f"torchrun (nproc={nproc}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


if __name__ == "__main__":
    sys.exit(_run_spmd())
