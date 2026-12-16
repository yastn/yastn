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
"""Multiprocessing dispatch for `_contract_with_sliced_unroll`.

Spawns a pool of persistent worker processes (one or more per device) and
dispatches the unrolled-combo sum across them. Workers are GIL-free, so on
launch-overhead-bound workloads (many small blocks per slice) they scale
better than the threaded path, which is GIL-bound.

Autograd: a custom torch.autograd.Function. By default (``keep_graphs``,
without ``checkpoint_loop``) a forward under autograd keeps each worker's graph
in the worker, and every backward of the same autograd node runs on it (see
``_SavedGraphHandle`` for its release and :func:`release_slice_pool_cache` to
drop all of them at once). Otherwise (the **checkpoint pattern**) the forward
in workers is no_grad; on backward, workers re-run their assigned combos with
autograd enabled (each combo checkpointed with ``checkpoint_loop``), call
backward per output_pos_key, and ship per-input gradient data tensors back via
CUDA IPC.

Supports both:
- Single-key contractions (no output-unrolled labels). The result has a single
  block; workers return ``{(): partial_data}`` and parent uses ``merged[()]``.
- Multi-key contractions (output-unrolled labels). Workers return
  ``{key: partial_data}`` for each key they touched; parent assembles via
  ``yastn_block`` and, in backward, re-runs the block step in autograd-enabled
  mode to split ``grad_out_data`` back into per-key gradients before shipping.
"""
import os
import atexit
import logging
import queue as _queue
import weakref
from collections import OrderedDict, deque
import torch
import torch.multiprocessing as _mp

from ._auxiliary import get_trimmed_struct
from ..backend.backend_torch import resolve_lazy

log = logging.getLogger(__name__)

# Module-level pool registry: (devices_tuple, mp_workers_per_device,
# config_descriptor_hash) -> _PersistentWorkerPool
_pool_registry = {}

# Bound the per-pool assembly-recipe cache so long, shape-evolving runs don't
# accumulate one entry per distinct structure without limit (LRU eviction).
_STRUCT_CACHE_MAXSIZE = 512

# How often a result-drain waits before checking whether an assigned worker has
# died without posting (turns an infinite res_q.get() hang into an error).
_WORKER_POLL_SECONDS = 30.0



def _apply_allocator_conf(conf):
    r"""Apply torch CUDACachingAllocator settings once, at worker startup, so the
    whole worker lifetime runs under them (a block-sparse worker only ever runs
    contractions). 

    See https://docs.pytorch.org/docs/2.13/notes/cuda.html#memory-management

    Only runtime-mutable knobs take effect — ``garbage_collection_threshold``,
    ``max_split_size_mb``, ``roundup_*``; ``backend`` / ``expandable_segments``
    are fixed at allocator init and cannot be changed here. An explicit
    ``conf`` (threaded from ``contract_with_unroll(alloc_conf=...)``) wins;
    otherwise ``YASTN_OE_ALLOC_CONF`` from the environment (inherited by the
    spawned worker) is used. Failures are logged, not fatal."""
    conf = conf or os.environ.get('YASTN_OE_ALLOC_CONF')
    if not conf:
        return
    try:
        import torch
        if not torch.cuda.is_available():
            return
        setfn = (getattr(torch._C, '_accelerator_setAllocatorSettings', None)
                 or torch.cuda.memory._set_allocator_settings)
        setfn(conf)
        log.info("worker applied torch CUDACachingAllocator conf: %s", conf)
    except Exception as e:
        log.warning("worker could not apply torch CUDACachingAllocator conf %r: %s", conf, e)


def _config_descriptor(config):
    return {
        'backend': config.backend.BACKEND_ID,
        'sym': config.sym.SYM_ID,
        'default_device': config.default_device,
        'default_dtype': config.default_dtype,
        'fermionic': config.fermionic,
        'default_fusion': config.default_fusion,
        'force_fusion': config.force_fusion,
        'tensordot_policy': config.tensordot_policy
    }


def _serialize_yastn(t):
    """yastn.Tensor -> dict for IPC. Data is detached with lazy views resolved; metadata is picklable."""
    d = t.to_dict(level=1)
    d['data'] = resolve_lazy(d['data'].detach())
    return d


def _deserialize_yastn(d, config):
    from . import Tensor
    return Tensor.from_dict(d, config=config)


def _struct_identity(t):
    """Hashable, allocation-free structural fingerprint of a tensor under the
    leg-first model: its ``struct`` (legs / n / isdiag), any pending transpose,
    and its meta/hard fusion histories. These are exactly the fields ``to_dict``
    compares for structural equality, and each is already a hashable
    NamedTuple/tuple in memory (``get_blocks`` and the ``_meta_*`` routines
    lru_cache on ``struct`` / ``hfs``), so no ``to_dict``/serialization
    round-trip is needed to key on structure.

    Lossless: two tensors share this identity iff they are structurally
    identical, so a dict/lru keyed on it cannot false-hit — unlike the earlier
    key, which projected the serialized struct down and could collide."""
    return (t.struct, t.trans, t.hfs, t.mfs)


def _build_cache_key(tensors, unroll, ig_list, out_ig, optimize, swap, per_combo_path):
    """Stable, cheap key for the assembly-info cache, built from in-memory
    hashable metadata (no ``to_dict``/``_freeze`` round-trip). ``per_combo_path``
    participates because cached entries carry ``dim_overrides_per_combo`` only
    when it was True at insertion time; reusing a False-time entry for a
    True-time call would leave workers with a missing payload.

    Each input contributes its full leg-first structural fingerprint, so any
    difference in leg structure, pending transpose or fusion history misses the
    cache. Config/sym are fixed per pool, so they need not enter the key."""
    input_keys = tuple(_struct_identity(t) for t in tensors)
    unroll_key = tuple(sorted(
        (str(k), tuple((sl.t, sl.D) for sl in sls)) for k, sls in unroll.items()
    ))
    return (input_keys, unroll_key,
            tuple(tuple(ig) for ig in ig_list), tuple(out_ig),
            str(optimize), str(swap), bool(per_combo_path))


def _meta_only(yastn_dict):
    return {k: v for k, v in yastn_dict.items() if k != 'data'}


def _zeros_meta(config, legs, n):
    """Serialized ``to_dict(level=1)`` metadata (minus ``data``) for
    ``zeros(legs, n)`` WITHOUT allocating the full block-data buffer.

    ``zeros`` -> ``_fill_tensor`` computes the struct via ``get_blocks`` (pure
    metadata) and only then allocates ``_init_block(bl.size)``. We stop before
    that allocation: the ``Tensor`` shell already carries a 1-element placeholder
    buffer, so a large output costs no full-size zero buffer per cache miss."""
    from . import Tensor
    from ._auxiliary import _unpack_legs, get_blocks
    ulegs, mfs = _unpack_legs(legs)
    s = tuple(lg.s for lg in ulegs)
    hfs = tuple(lg.hf for lg in ulegs)
    a = Tensor(config=config, s=s, n=n, isdiag=False, mfs=mfs, hfs=hfs)
    legs_tD = tuple(lb._replace(t=lg.t, D=lg.D) for lb, lg in zip(a.struct.legs, ulegs))

    # ``Tensor(config, s, n)`` starts with EMPTY struct legs (t=(), D=()), so
    # trimming ``a.struct`` against ``legs_tD`` would intersect the requested
    # charges with nothing and drop every block. Inject the full charges into
    # the struct first, then let ``get_trimmed_struct`` (sub_legs=None) keep the
    # complete charge-conserving block set.
    struct_full = a.struct._replace(legs=legs_tD)
    struct_new = get_trimmed_struct(config.sym, struct_full)
    bl = get_blocks(config.sym, struct_new)
    a.struct = struct_new
    d = _meta_only(a.to_dict(level=1))
    d['size'] = bl.size  # to_dict read size from the 1-element placeholder buffer
    return d


def _derive_output_structs(tensors, ig_list, out_ig, unroll, surviving, config):
    """Derive ``(per_key_struct, full_struct, common_legs_axes)`` from input
    legs alone — NO block contraction on data.

    In a tensor-network contraction the output legs are exactly the free
    (uncontracted) input legs gathered in ``out_ig`` order; an output-unrolled
    leg is additionally restricted to its per-key slice.

    Single-key (no output-unrolled leg): the output struct is the full gathered
    legs, built metadata-only via :func:`_zeros_meta` (no data buffer).

    Multi-key (output-unrolled): build a zero skeleton per *surviving* output
    key and assemble them with the *same* ``block`` + ``drop_leg_history`` the
    forward pass uses, so ``full_struct`` matches the assembled ``out_data``
    exactly — including when an output slice has no surviving combo (absent from
    both). Abelian charge conservation gives the output charge as the fused
    input charge.

    Skeletons are in canonical form (identity pending-transpose). ``ncon`` may
    return a value-identical partial carrying a *lazy* transpose; a single-key
    partial that covers the whole struct is then shipped in its own layout
    (:func:`_ship_partial`), any other partial is zero-filled to this struct.
    (No per-operand conjugation is assumed, which the dispatcher does not pass.)"""
    from ..initialize import zeros as yastn_zeros
    from ._legs import Leg
    sym = config.sym
    out_ig_list = list(out_ig)

    # Each output label is a free leg carried by exactly one (tensor, axis).
    label_src = {}
    for k, ig in enumerate(ig_list):
        for a, lbl in enumerate(ig):
            if lbl in out_ig_list:
                label_src[lbl] = (k, a)
    out_legs_full = [tensors[k].get_legs(a) for k, a in (label_src[L] for L in out_ig_list)]

    n_out = sym.add_charges(*(t.struct.n for t in tensors))

    unroll_labels = list(unroll.keys())
    sizes = [len(unroll[u]) for u in unroll_labels]
    label_pos = {u: i for i, u in enumerate(unroll_labels)}
    output_unroll_axes = {out_ig_list.index(u): u for u in unroll_labels if u in out_ig_list}
    blocked_axes = sorted(output_unroll_axes.keys())
    ndim_out = len(out_ig_list)
    common_legs_axes = ([ax for ax in range(ndim_out) if ax not in blocked_axes]
                        if blocked_axes else None)

    if common_legs_axes is None:
        # Single-key: metadata-only, no full zero buffer (the large-output case).
        d = _zeros_meta(config, out_legs_full, n_out)
        return {(): d}, d, None

    def _unravel(n):
        # combo index -> per-unroll-label slice index, in itertools.product order
        # (last label varies fastest); avoids materializing the full product.
        idx = [0] * len(sizes)
        for i in range(len(sizes) - 1, -1, -1):
            idx[i] = n % sizes[i]
            n //= sizes[i]
        return idx

    # Multi-key: a zero skeleton per surviving output key, assembled via the
    # SAME block()+drop_leg_history the forward pass uses so full_struct matches
    # out_data exactly.
    per_key_tensors = {}
    for n in surviving:
        idx = _unravel(n)
        opk = tuple(idx[label_pos[output_unroll_axes[ax]]] for ax in blocked_axes)
        if opk in per_key_tensors:
            continue
        legs = list(out_legs_full)
        for i, ax in enumerate(blocked_axes):
            sl = unroll[output_unroll_axes[ax]][opk[i]]
            legs[ax] = Leg(sym=config, s=out_legs_full[ax].s, t=sl.t, D=sl.D)
        per_key_tensors[opk] = yastn_zeros(config=config, legs=legs, n=n_out)

    per_key_struct = {opk: _meta_only(t.to_dict(level=1)) for opk, t in per_key_tensors.items()}
    from ..initialize import block as yastn_block
    assembled = yastn_block(per_key_tensors, common_legs=common_legs_axes).drop_leg_history()
    full_struct = _meta_only(assembled.to_dict(level=1))
    return per_key_struct, full_struct, common_legs_axes


def _per_device_input_replicas(input_data_tensors, worker_devs, original_device):
    r"""Replicate input data tensors once per unique worker device.

    Workers on the same device receive IPC handles to the same per-device
    buffer, so N workers on cuda:1 share one cuda:1 replica instead of
    creating N independent copies inside ``Tensor.from_dict``.
    """
    original_device = str(original_device)
    data_per_dev = {original_device: [resolve_lazy(d.detach()) for d in input_data_tensors]}
    for dev in {str(d) for d in worker_devs}:
        if dev == original_device:
            continue
        data_per_dev[dev] = [d.to(dev) for d in data_per_dev[original_device]]
    return data_per_dev


def _patch_worker_kwargs(ncon_kwargs, assigned, pf_trim_per_combo, dim_overrides_per_combo):
    """Build a per-worker copy of ncon_kwargs carrying just this worker's
    slice of precomputed prefilter data, so the worker's
    ``_contract_with_sliced_unroll`` can skip re-running ``_meta_combo_check``
    / ``_post_trim_label_dims`` for combos the parent already prefiltered."""
    if pf_trim_per_combo is None and dim_overrides_per_combo is None:
        return ncon_kwargs
    patched = dict(ncon_kwargs)
    if pf_trim_per_combo is not None:
        patched['_precomputed_pf_trim'] = {n: pf_trim_per_combo[n]
                                           for n in assigned if n in pf_trim_per_combo}
    if dim_overrides_per_combo is not None:
        patched['_precomputed_dim_overrides'] = {n: dim_overrides_per_combo[n]
                                                  for n in assigned if n in dim_overrides_per_combo}
    return patched


def _zero_fill_to_full(partial, full_struct_dict, cfg):
    """Return a yastn Tensor with full_struct_dict's struct, equal to partial
    on partial's blocks and zero elsewhere. Autograd-tracked through partial.
    Used by workers to align per-key partial sums to the cached per-key struct.
    """
    from . import Tensor
    # Leg-first: to_dict(level=1) serializes the struct as {'legs','n','isdiag'}
    # (no 'size' — it is derived on demand via get_blocks) and emits the total
    # data size at the top level as full_struct_dict['size'] (== a.size). The
    # old struct['size']/struct.size lookups both went stale under leg-first.
    full_size = full_struct_dict['size']
    zeros_data = torch.zeros(full_size,
                             dtype=partial._data.dtype,
                             device=partial._data.device)
    zero_tensor = Tensor.from_dict({**full_struct_dict, 'data': zeros_data},
                                   config=cfg)
    return zero_tensor + partial


def _same_layout(a, b):
    """True if two serialized tensors (``to_dict(level=1)``-style metadata) have
    the same data layout: struct, pending transpose, fusion history and size.
    Config (and hence device) is ignored; masked structs never match."""
    if a['struct']['mask'] is not None or b['struct']['mask'] is not None:
        return False
    return all(a[k] == b[k] for k in ('struct', 'trans', 'hfs', 'mfs', 'size'))


def _covers_full(p, full_struct_dict):
    """True if ``p`` holds every block of ``full_struct_dict`` and differs from it
    at most by a pending transpose. Compares the layout ``consume_transpose``
    would produce, computed from metadata only. Such a partial can be summed and
    differentiated in its own layout; zero-filling it would only materialise
    the transpose into a second full-size buffer."""
    if p.struct.mask.array is not None:
        return False
    tr = p.trans
    canonical = {'struct': p.struct.replace(legs=tuple(p.struct.legs[i] for i in tr)).to_dict(),
                 'trans': tuple(range(len(tr))),
                 'hfs': tuple(p.hfs[i].to_dict() for i in tr),
                 'mfs': p.mfs,
                 'size': p.size}
    return _same_layout(canonical, full_struct_dict)


def _ship_partial(key, p, per_key_struct, cfg):
    """Serialize one per-key partial for the parent as ``(dict, native)``.

    A single-key partial that already covers the full output struct is shipped
    in its own layout (``native=True``); the parent sums such partials directly
    when all workers report the same layout. Anything else is zero-filled to the
    canonical per-key struct (``native=False``). Output-unrolled keys are always
    zero-filled: the parent's ``block`` would materialise any transpose anyway."""
    if key == () and _covers_full(p, per_key_struct[key]):
        return _serialize_yastn(p), True
    return _serialize_yastn(_zero_fill_to_full(p, per_key_struct[key], cfg)), False


def _align_partials(per_worker_partials, device, cfg):
    """Bring each key's worker partials ``{key: (dict, native)}`` to one common
    layout, in place, and return ``{key: layout dict or None}`` (None = the
    canonical per-key struct).

    A key keeps the native layout when every worker shipped it natively with
    identical metadata. Otherwise native partials are transposed here into the
    canonical struct, which they cover in full, matching the zero-filled ones."""
    from . import Tensor
    key_meta = {}
    for key in {k for w in per_worker_partials for k in w}:
        entries = [w[key] for w in per_worker_partials if key in w]
        d0 = entries[0][0]
        if all(native for _, native in entries) and \
           all(_same_layout(d, d0) for d, _ in entries[1:]):
            key_meta[key] = _meta_only(d0)
            continue
        key_meta[key] = None
        for d, native in entries:
            if native:
                t = Tensor.from_dict({**d, 'data': d['data'].to(device)}, config=cfg)
                d['data'] = t.consume_transpose()._data
    return key_meta


class _SavedGraphHandle:
    """Cleanup anchor that releases autograd graphs held by pool workers.

    Workers keep (input leaves, outputs) under graph ids so that later
    backward calls run ``torch.autograd.grad`` on the kept graph instead of
    recomputing it. The worker copies are useless once the parent's matching
    autograd node is gone (or its saved tensors were released by a backward
    without ``retain_graph``). The owner arranges for :meth:`drop` to be called
    at that point (``__del__`` covers the case where the handle dies with the
    autograd ctx). :meth:`drop` runs from finalizers, which may interrupt the
    same thread inside a ``Queue.put`` (a non-reentrant lock), so it only
    appends ``(rank, graph_ids)`` to ``pool.pending_drops`` (a deque); the pool
    sends them as fire-and-forget ``drop_graphs`` commands before its next
    command (:func:`_flush_pending_drops`). ``pool`` is any object with a
    ``pending_drops`` deque and ``drop_graphs(rank, graph_ids)``.
    """

    def __init__(self, pool, rank_to_graph_ids):
        self._pool = pool
        # Copy to dict-of-list-of-int so we don't keep references to
        # any other transient data alive via this handle.
        self._rank_to_gids = {r: list(gids)
                              for r, gids in rank_to_graph_ids.items()
                              if gids}
        # Buffers the kept graphs' leaves share with the parent (set by the owner), released on drop.
        self.inputs = None

    def drop(self, final=True):
        """Tell the workers to release the graphs. ``final=False`` keeps the
        handle armed, for an error path after which the same autograd node may
        still run another backward (which then recomputes and may keep a new
        graph under the same ids)."""
        try:  # robust against interpreter shutdown
            pool = self._pool
            if pool is None:
                return
            for rank, gids in self._rank_to_gids.items():
                pool.pending_drops.append((rank, gids))
            if final:
                self._pool, self._rank_to_gids, self.inputs = None, {}, None
        except Exception:
            pass

    def __del__(self):
        self.drop()


def _flush_pending_drops(pool):
    """Send the drops queued by :meth:`_SavedGraphHandle.drop` (call from normal
    code before sending a command, never from a finalizer)."""
    q = pool.pending_drops
    while q:
        try:
            rank, gids = q.popleft()
        except IndexError:
            break
        pool.drop_graphs(rank, gids)


def _install_parent_death_signal():
    """Linux: ask the kernel to SIGTERM this worker if the parent dies, so a
    parent killed by signal (no atexit -> _shutdown_all_pools never runs) does
    not leak non-daemon workers holding CUDA contexts. Best-effort / no-op
    elsewhere."""
    try:
        import os, signal, ctypes, multiprocessing
        PR_SET_PDEATHSIG = 1
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
        # Race: if the parent already died before prctl, we were reparented and
        # will never get the signal — exit now. Compared with the parent's pid
        # (not with 1: the parent may itself run as PID 1, e.g. in a container).
        parent = multiprocessing.parent_process()
        if parent is not None and os.getppid() != parent.pid:
            os._exit(1)
    except Exception:
        pass


def _worker_main(rank, gpu_dev, config_desc, cmd_q, res_q,
                 log_queue=None, log_level=logging.INFO, logger_levels=None,
                 alloc_conf=None):
    """Worker process entry point. Loops on cmd_q until 'shutdown'."""
    import torch
    _install_parent_death_signal()
    # Route this worker's logging (notably get_contraction_path path-info
    # reports at INFO level) through the parent's QueueListener. Spawn-mode
    # children inherit no logging config, so without this every log.info call
    # in a worker is silently dropped.
    from .._mp_logging import install_worker_log_handler
    install_worker_log_handler(log_queue, log_level,
                               tag=f"oe_mp rank {rank} dev {gpu_dev}",
                               logger_levels=logger_levels)
    if str(gpu_dev).startswith('cuda'):
        gpu_idx = int(str(gpu_dev).split(':')[1])
        torch.cuda.set_device(gpu_idx)
        _apply_allocator_conf(alloc_conf)
    from ._initialize import make_config
    from ._control_lru import get_cache_info
    # Override default_device to this worker's assigned GPU so yastn tensors
    # reconstructed from IPC are placed on the right device (Tensor.from_dict
    # honors config.default_device).
    cfg = make_config(**{**config_desc, 'default_device': str(gpu_dev)})
    log.info("worker ready")
    # Autograd graphs kept by a forward for the backwards of the parent's node:
    # forward txn id -> dict(leaves, partials, outputs, uses), see _run_transaction.
    graphs = {}

    while True:
        try:
            msg = cmd_q.get()
        except (EOFError, KeyboardInterrupt):
            break
        cmd = msg[0]
        if cmd == 'shutdown':
            if os.getenv('YASTN_PROFILE', '0') == '1':
                msg= f"oe_mp rank {rank} dev {gpu_dev} cache info:\n"
                msg+="\n".join([ " ".join(map(str,rec)) for rec in get_cache_info().items() ])
                print(msg)
            break
        if cmd == 'drop_graphs':  # fire-and-forget, no reply
            for gid in msg[1]:
                graphs.pop(gid, None)
            continue
        try:
            if cmd in ('forward', 'backward'):
                res_q.put(_run_transaction(cmd, msg[1:], rank, cfg, graphs))
            elif cmd == 'graphs':
                res_q.put(('graphs_done', rank, None, {g: v['uses'] for g, v in graphs.items()}))
            elif cmd == 'release':  # drop every kept graph, return the cache to the driver
                graphs.clear()
                if str(gpu_dev).startswith('cuda'):
                    torch.cuda.empty_cache()
                if len(msg) > 1 and msg[1]:
                    _release_host_caches()
                res_q.put(('release_done', rank, None, None))
            else:
                raise ValueError(f"unknown worker command {cmd!r}")
        except Exception:
            import traceback
            res_q.put((cmd + '_err', rank, msg[1] if len(msg) > 1 else None,
                       traceback.format_exc()))
        # Drop the command (input handles, cotangents) before blocking on the
        # next one; the transaction's own buffers died with its frame.
        del msg


def _release_host_caches():
    """Drop this process's yastn lru caches and the cuTENSOR block-sparse plan and descriptor
    caches (torch_cutensor backend; each plan holds host memory), and return the freed heap
    to the OS. Later contractions rebuild what they need."""
    import ctypes, gc, sys
    from ._control_lru import clear_cache
    clear_cache()
    tapp = sys.modules.get('tapp_torch.ops')   # loaded only by the torch_cutensor backend
    for n in ('plan_cache_clear', 'descriptor_cache_clear'):
        if getattr(tapp, n, None):
            getattr(tapp, n)()
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # not glibc
        pass


def _run_transaction(cmd, args, rank, cfg, graphs):
    """Run one forward/backward transaction and return the result message.

    Kept in its own frame so that partials, zero-filled copies, cotangents and
    leaf grads are released on return instead of staying alive while the
    worker waits for the next command. Shipped tensors stay alive through the
    IPC reference count until the parent drops them.

    A forward with ``keep`` runs with autograd on copies of the inputs and
    keeps its graph (input leaves and partials) in ``graphs`` under its txn id,
    for the backwards of the parent's autograd node; otherwise it runs without
    autograd and every backward recomputes. A failing backward drops the graph
    it was given. ``grad_mask`` (one bool per input) selects the inputs that
    become autograd leaves; the others enter as plain data and get no gradient."""
    (txn_id, serialized_inputs, ig_list, out_ig, unroll, optimize,
     swap, ncon_kwargs, assigned_indices, per_key_struct, *rest) = args
    if cmd == 'backward':
        _grad_per_key, _key_meta, graph_id, _checkpoint_loop, _grad_mask = rest
        try:
            return _backward(rank, cfg, graphs, *args)
        except Exception:
            graphs.pop(graph_id, None)
            raise

    keep, grad_mask = rest
    inputs = [_deserialize_yastn(d, cfg) for d in serialized_inputs]
    if keep:
        # Leaves share the parent's per-device input buffer, which the parent keeps until the graph is
        # dropped (``_SavedGraphHandle.inputs``); a leaf rejects in-place writes.
        for t, m in zip(inputs, grad_mask):
            t._data = t._data.detach().requires_grad_(m)
    with torch.set_grad_enabled(keep):
        partials = _contract_partials(inputs, ig_list, out_ig, unroll, optimize, swap,
                                      ncon_kwargs, assigned_indices)
    with torch.no_grad():
        out = {k: _ship_partial(k, p, per_key_struct, cfg) for k, p in partials.items()}
    if keep:
        graphs[txn_id] = dict(leaves=[t._data for t in inputs], partials=partials, outputs=None, uses=0)
    return ('forward_done', rank, txn_id, out)


def _contract_partials(inputs, ig_list, out_ig, unroll, optimize, swap,
                       ncon_kwargs, assigned_indices, checkpoint_loop=False):
    """This worker's partial results of the sliced contraction, one per output key,
    over its assigned slice combinations, each combination checkpointed with
    ``checkpoint_loop``."""
    from .oe_blocksparse import _contract_with_sliced_unroll
    interleaved = [x for t, ig in zip(inputs, ig_list) for x in (t, ig)] + [out_ig]
    return _contract_with_sliced_unroll(
        *interleaved, unroll=unroll, optimize=optimize, swap=swap,
        _combo_indices=assigned_indices,
        _return_partials=True,
        mp_workers_per_device=0,
        checkpoint_loop=checkpoint_loop,
        **ncon_kwargs,
    )


def _outputs_per_key(partials, keys, key_meta, per_key_struct, cfg):
    """Per key in ``keys``: the tensor to differentiate and, if the cotangent
    arrives in a native forward layout ``key_meta[key]`` that the partial does
    not have, that layout (the cotangent is then brought to the canonical
    struct, which the partial is zero-filled to)."""
    outputs = {}
    for key, partial in partials.items():
        if key not in keys:
            continue
        fmeta = key_meta.get(key)
        if fmeta is not None and _same_layout(_meta_only(partial.to_dict(level=1)), fmeta):
            # The cotangent is laid out like this partial: no zero-fill.
            outputs[key] = (resolve_lazy(partial._data), None)
        else:
            outputs[key] = (_zero_fill_to_full(partial, per_key_struct[key], cfg)._data, fmeta)
    return outputs


def _backward(rank, cfg, graphs, txn_id, serialized_inputs, ig_list, out_ig, unroll, optimize,
              swap, ncon_kwargs, assigned_indices, per_key_struct, grad_per_key, key_meta, graph_id,
              checkpoint_loop, grad_mask):
    """Worker backward: input grads for the cotangents ``grad_per_key``, on the
    graph kept by the forward under ``graph_id`` (if any) or on a recomputed
    one. The arguments after ``graphs`` are those of the parent's 'backward'
    message; ``key_meta`` is the forward-time layout of each key's merged
    output (None = canonical struct). Only the inputs flagged in ``grad_mask``
    are differentiated; the others get None."""
    from . import Tensor
    saved = graphs.get(graph_id) if graph_id is not None else None
    if saved is None:
        inputs = [_deserialize_yastn(d, cfg) for d in serialized_inputs]
        for t, m in zip(inputs, grad_mask):  # the parent holds the inputs until this backward replies
            t._data = t._data.detach().requires_grad_(m)
        partials = _contract_partials(inputs, ig_list, out_ig, unroll, optimize, swap,
                                      ncon_kwargs, assigned_indices, checkpoint_loop)
        leaves = [t._data for t in inputs]
        outputs = _outputs_per_key(partials, grad_per_key, key_meta, per_key_struct, cfg)
        del partials, inputs
    else:
        if saved['outputs'] is None:  # first backward: outputs for every key, kept for the later ones
            partials = saved.pop('partials')
            saved['outputs'] = _outputs_per_key(partials, partials, key_meta, per_key_struct, cfg)
            del partials
        leaves, outputs = saved['leaves'], saved['outputs']
        saved['uses'] += 1

    device = leaves[0].device
    out_tensors, grad_tensors = [], []
    for key, (o, fmeta) in outputs.items():
        if key not in grad_per_key:
            continue
        g = grad_per_key[key]
        if g.device != device:
            g = g.to(device)
        if fmeta is not None:
            g = Tensor.from_dict({**fmeta, 'data': g}, config=cfg).consume_transpose()._data
        out_tensors.append(o)
        grad_tensors.append(g)
    # A kept graph's leaves follow the forward's mask; the backward's may be narrower.
    want = [i for i, (m, t) in enumerate(zip(grad_mask, leaves)) if m and t.requires_grad]
    grads = (torch.autograd.grad(out_tensors, [leaves[i] for i in want], grad_tensors,
                                 retain_graph=saved is not None, allow_unused=True)
             if out_tensors and want else [None] * len(want))
    out = [None] * len(leaves)
    for i, g in zip(want, grads):
        out[i] = resolve_lazy(g.detach()) if g is not None else torch.zeros_like(leaves[i].detach())
    return ('backward_done', rank, txn_id, out)


class _PersistentWorkerPool:
    def __init__(self, devices, n_per_device, config_desc, alloc_conf=None):
        from .._mp_logging import (
            start_parent_log_listener, parent_log_level, snapshot_logger_levels)
        ctx = _mp.get_context('spawn')
        self.devices = list(devices)
        self.n_per_device = n_per_device
        self.config_desc = config_desc
        self.alloc_conf = alloc_conf
        self.cmd_qs = []
        self.res_q = ctx.Queue()
        self.procs = []
        self._next_txn = 0
        # Multiprocess-safe logging: parent owns the only real handler via a
        # QueueListener; workers push records onto self.log_queue. When this
        # pool is created inside another pool's worker, that worker's own
        # QueueHandler is reused as the listener target, forwarding records up
        # the chain. See yastn._mp_logging.
        self.log_queue, self.log_listener = start_parent_log_listener(ctx)
        log_level = parent_log_level()
        logger_levels = snapshot_logger_levels()
        rank = 0
        self.worker_devs = []
        for dev in self.devices:
            for _slot in range(n_per_device):
                cmd_q = ctx.Queue()
                p = ctx.Process(
                    target=_worker_main,
                    args=(rank, dev, config_desc, cmd_q, self.res_q,
                          self.log_queue, log_level, logger_levels,
                          self.alloc_conf),
                    daemon=False,
                )
                p.start()
                self.cmd_qs.append(cmd_q)
                self.procs.append(p)
                self.worker_devs.append(dev)
                rank += 1
        self.n_workers = rank
        self._struct_cache = OrderedDict()
        # (rank, graph ids) queued by _SavedGraphHandle.drop, see _flush_pending_drops.
        self.pending_drops = deque()

    def cache_get(self, key):
        """LRU read of the assembly-recipe cache."""
        try:
            self._struct_cache.move_to_end(key)
            return self._struct_cache[key]
        except KeyError:
            return None

    def cache_put(self, key, value):
        """LRU write; evict the oldest entry past the size bound."""
        self._struct_cache[key] = value
        self._struct_cache.move_to_end(key)
        while len(self._struct_cache) > _STRUCT_CACHE_MAXSIZE:
            self._struct_cache.popitem(last=False)

    def get_result(self, active_worker_idxs):
        """Blocking get from ``res_q`` with a liveness guard: if no message
        arrives within ``_WORKER_POLL_SECONDS`` and an assigned worker has died
        (CUDA OOM kill, segfault) without posting, raise instead of hanging
        forever. Legitimately long contractions just keep waiting."""
        while True:
            try:
                return self.res_q.get(timeout=_WORKER_POLL_SECONDS)
            except _queue.Empty:
                dead = [(i, self.procs[i].exitcode) for i in active_worker_idxs
                        if not self.procs[i].is_alive()]
                if dead:
                    raise RuntimeError(
                        f"MP worker(s) died before posting results "
                        f"(rank, exitcode): {dead} — likely CUDA OOM kill or segfault")

    def allocate_txn(self):
        """Next transaction id. Called before each dispatch, so it first sends
        the drops queued since the last command."""
        _flush_pending_drops(self)
        self._next_txn += 1
        return self._next_txn

    def drop_graphs(self, rank, graph_ids):
        """Fire-and-forget: worker ``rank`` releases its kept graphs
        ``graph_ids`` (no reply). Swallows errors from a closed queue."""
        try:
            self.cmd_qs[rank].put(('drop_graphs', list(graph_ids)))
        except Exception:
            pass

    def _query_all(self, cmd, *args):
        """Send ``(cmd, *args)`` to every worker after the queued drops, and return
        ``{rank: payload}`` of their ``cmd + '_done'`` replies."""
        _flush_pending_drops(self)
        for q in self.cmd_qs:
            q.put((cmd, *args))
        out = {}
        while len(out) < self.n_workers:
            kind, rank, _txn, payload = self.get_result(range(self.n_workers))[:4]
            if kind == cmd + '_done':
                out[rank] = payload
            elif kind == cmd + '_err':
                raise RuntimeError(f"worker {rank} {cmd} failed: {payload}")
        return out

    def retained_graphs(self):
        """{rank: {graph id: times reused}} of the graphs each worker keeps
        (diagnostics, tests).
        Earlier drops are applied first (FIFO per worker)."""
        return self._query_all('graphs')

    def release(self, host=False):
        """Every worker drops all its kept graphs and returns its cached GPU
        memory to the driver; with ``host``, it also drops its host-side caches
        (yastn lru caches, cuTENSOR plans and descriptors). Blocks until all
        have done so."""
        self._query_all('release', host)

    def shutdown(self):
        for q in self.cmd_qs:
            try:
                q.put(('shutdown',))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        # Stop the listener only after workers are joined, so any record they
        # emitted has been enqueued before the listener drains and stops.
        from .._mp_logging import stop_parent_log_listener
        stop_parent_log_listener(self.log_listener)


def _get_or_create_pool(devices, n_per_device, config, alloc_conf=None):
    desc = _config_descriptor(config)
    # alloc_conf participates in the key: workers bake it in at spawn, so a
    # different value must get its own pool rather than reuse existing workers.
    key = (tuple(str(d) for d in devices), int(n_per_device),
           tuple(sorted(desc.items())), alloc_conf)
    if key not in _pool_registry:
        _pool_registry[key] = _PersistentWorkerPool(devices, n_per_device, desc, alloc_conf)
    return _pool_registry[key]


def release_slice_pool_cache(host=False):
    """Drop every autograd graph kept by the slice worker pools and return the
    workers' cached GPU memory to the driver. Call when no backward through a
    pooled contraction is pending, e.g. at the end of a fixed-point backward,
    so that the release does not wait for the parent's autograd nodes to be
    collected. A later backward through such a node recomputes. ``host=True``
    also drops the workers' host-side caches (yastn lru caches, cuTENSOR plans
    and descriptors), e.g. to free host memory for another process pool; the
    distributed CTM workers use it for their own slice pools. Errors are logged,
    not raised; no-op without pools."""
    for pool in list(_pool_registry.values()):
        try:
            pool.release(host)
        except Exception as e:
            log.warning("slice pool release failed: %s", e)


@atexit.register
def _shutdown_all_pools():
    for pool in list(_pool_registry.values()):
        pool.shutdown()
    _pool_registry.clear()


class _MultiprocSlicedUnrollFunction(torch.autograd.Function):
    """Custom autograd.Function dispatching unrolled combos to a worker pool.

    Inputs: (*input_data_tensors, meta_bundle). The per-key output structs are
    derived from input legs upfront (see _derive_output_structs), so:
    Forward: workers compute per-key partials (keeping their graph with
    keep_graphs, else no_grad) and zero-fill each to its
    per-key struct, except a single-key partial that already covers it, which
    is shipped in its own layout (see _ship_partial); parent brings each key to
    one layout (_align_partials), sums raw data per key, optionally calls
    yastn_block, returns assembled out_data.
    Backward: parent re-runs yastn_block on saved merged data with autograd
    enabled, extracts per-key grads via local backward, ships per-key grads
    (in the forward's per-key layout) to workers; workers use the graph their
    forward kept, or re-run their combos with autograd, call per-key partial
    backward, return per-input grads. Parent sums input grads across
    workers.
    """

    @staticmethod
    def forward(ctx, *all_args):
        meta = all_args[-1]
        input_data_tensors = all_args[:-1]
        n_inputs = len(input_data_tensors)

        pool = meta['pool']
        worker_assignments = meta['worker_assignments']
        ig_list = meta['ig_list']
        out_ig = meta['out_ig']
        unroll = meta['unroll']
        optimize = meta['optimize']
        swap = meta['swap']
        ncon_kwargs = meta['ncon_kwargs']
        input_meta_list = meta['input_meta_list']
        per_key_struct = meta['per_key_struct']
        common_legs_axes = meta['common_legs_axes']
        parent_config = meta['parent_config']

        txn_id = pool.allocate_txn()
        ctx.txn_id = txn_id

        original_device = meta['original_device']
        data_per_dev = _per_device_input_replicas(
            input_data_tensors, pool.worker_devs, original_device)

        pf_trim_per_combo = meta.get('pf_trim_per_combo')
        dim_overrides_per_combo = meta.get('dim_overrides_per_combo')

        # With keep_graphs, a forward under autograd keeps the workers' graphs
        # for the backwards of this node; otherwise every backward recomputes.
        # The graphs are dropped with the node's saved tensors (sentinel below).
        keep = meta['grad'] and meta['keep_graphs'] and not meta['checkpoint_loop']
        grad_mask = meta['grad_mask']
        active_idxs = [i for i, a in enumerate(worker_assignments) if a]
        # Dispatch forward to workers
        for w_idx in range(pool.n_workers):
            assigned = worker_assignments[w_idx]
            if not assigned:
                continue
            dev = str(pool.worker_devs[w_idx])
            serialized_inputs = [
                {**m, 'data': data} for data, m in zip(data_per_dev[dev], input_meta_list)
            ]
            worker_kwargs = _patch_worker_kwargs(
                ncon_kwargs, assigned, pf_trim_per_combo, dim_overrides_per_combo)
            pool.cmd_qs[w_idx].put((
                'forward', txn_id, serialized_inputs, ig_list, out_ig,
                unroll, optimize, swap, worker_kwargs, assigned,
                per_key_struct, keep, grad_mask,
            ))

        n_active = len(active_idxs)
        per_worker_partials = []  # list of {key: serialized yastn dict}
        while len(per_worker_partials) < n_active:
            msg = pool.get_result(active_idxs)
            kind, _rank, _txn, payload = msg[:4]
            if _txn != txn_id:
                # leftover from an earlier transaction that raised mid-drain
                log.warning("discarding stale %s message from txn %s", kind, _txn)
                continue
            if kind != 'forward_done':
                if keep:  # the other workers may keep graphs no handle will drop
                    _SavedGraphHandle(pool, {i: [txn_id] for i in active_idxs}).drop()
                raise RuntimeError(f"worker forward failed: {msg}")
            per_worker_partials.append(payload)

        # Per key, the partials are summed as raw data. That needs one common
        # layout: either every worker shipped the key in the same native layout
        # (kept, so the output carries it), or the key falls back to the
        # canonical per-key struct and native partials are transposed into it
        # here. Contributions are gathered back to the original device.
        key_meta = _align_partials(per_worker_partials, original_device, parent_config)
        # Partials are released as they are added, and repeated keys are summed in place, so the
        # parent holds about one output plus one incoming partial rather than all of them.
        merged_data, owned = {}, set()  # owned: summed into a buffer of the parent's own
        while per_worker_partials:
            w_partials = per_worker_partials.pop()
            for key in list(w_partials):
                d = w_partials.pop(key)[0]['data'].to(original_device)
                if key in owned:
                    merged_data[key].add_(d)
                elif key in merged_data:  # the first partial may be shared with a worker
                    merged_data[key] = merged_data[key] + d
                    owned.add(key)
                else:
                    merged_data[key] = d
                del d
        merged_keys = sorted(merged_data.keys())
        if common_legs_axes is None:
            out_data = merged_data[()]
            # Layout of the returned tensor (read by the dispatcher).
            meta['out_meta'] = key_meta[()] or meta['full_struct']
        else:
            from . import Tensor
            from ..initialize import block as yastn_block
            per_key_tensors = {}
            for k in merged_keys:
                tdict = {**per_key_struct[k], 'data': merged_data[k]}
                per_key_tensors[k] = Tensor.from_dict(tdict, config=parent_config)
            assembled = yastn_block(per_key_tensors, common_legs=common_legs_axes)
            assembled = assembled.drop_leg_history()
            out_data = assembled._data

        # The merged per-key data is only needed to replay ``block`` in the
        # multi-key backward; the single-key backward uses grad_out_data as is.
        to_save = list(input_data_tensors)
        if common_legs_axes is not None:
            to_save.extend(merged_data[k] for k in merged_keys)
        # Graphs kept by the workers under this forward's txn id are dropped
        # when the saved tensors are released: by the first backward without
        # retain_graph, or with the node. An empty sentinel tensor saved with
        # the inputs carries the finalizer.
        ctx.graph_handle = None
        if keep:
            ctx.graph_handle = _SavedGraphHandle(pool, {i: [txn_id] for i in active_idxs})
            ctx.graph_handle.inputs = data_per_dev
            sentinel = torch.empty(0)
            weakref.finalize(sentinel, ctx.graph_handle.drop)
            to_save.append(sentinel)
        ctx.save_for_backward(*to_save)
        ctx.n_inputs = n_inputs
        ctx.merged_keys = merged_keys
        ctx.key_meta = key_meta
        ctx.meta = meta

        return out_data

    @staticmethod
    def backward(ctx, grad_out_data):
        meta = ctx.meta
        pool = meta['pool']
        worker_assignments = meta['worker_assignments']
        ig_list = meta['ig_list']
        out_ig = meta['out_ig']
        unroll = meta['unroll']
        optimize = meta['optimize']
        swap = meta['swap']
        ncon_kwargs = meta['ncon_kwargs']
        input_meta_list = meta['input_meta_list']
        per_key_struct = meta['per_key_struct']
        common_legs_axes = meta['common_legs_axes']
        parent_config = meta['parent_config']
        n_inputs = ctx.n_inputs
        merged_keys = ctx.merged_keys

        saved = ctx.saved_tensors
        input_data_tensors = saved[:n_inputs]
        merged_data_saved = saved[n_inputs:n_inputs + len(merged_keys)]

        # Extract per-key gradient: rerun the block step with autograd-enabled
        # leaves to split grad_out_data back into per-key chunks.
        if common_legs_axes is None:
            # Single-key: per-key grad is grad_out_data unchanged
            grad_per_key = {(): resolve_lazy(grad_out_data.detach())}
        else:
            from . import Tensor
            from ..initialize import block as yastn_block
            with torch.enable_grad():
                leaves = {k: merged_data_saved[i].detach().clone().requires_grad_(True)
                          for i, k in enumerate(merged_keys)}
                per_key_tensors = {}
                for k in merged_keys:
                    tdict = {**per_key_struct[k], 'data': leaves[k]}
                    per_key_tensors[k] = Tensor.from_dict(tdict, config=parent_config)
                assembled = yastn_block(per_key_tensors, common_legs=common_legs_axes)
                assembled = assembled.drop_leg_history()
                assembled._data.backward(grad_out_data.detach())
            grad_per_key = {k: resolve_lazy(leaves[k].grad.detach()) for k in merged_keys
                            if leaves[k].grad is not None}

        # Dispatch backward to workers with per-key grads.
        # Note: do NOT pre-replicate inputs per device here. A worker on another
        # device copies the inputs to its device on arrival and drops the copy
        # after this backward; a parent-side per-device replica would have to stay
        # alive throughout the backward (PyTorch IPC requires the producer to
        # outlive consumers), one extra input-sized buffer per remote device.
        # Inputs the parent's autograd asks for (fixed when this node was recorded).
        grad_mask = tuple(bool(m) for m in ctx.needs_input_grad[:n_inputs])
        txn_id = pool.allocate_txn()
        # No graph id once the handle is disarmed: nobody would drop that graph.
        armed = ctx.graph_handle is not None and ctx.graph_handle._pool is not None
        graph_id = ctx.txn_id if armed else None
        pf_trim_per_combo = meta.get('pf_trim_per_combo')
        dim_overrides_per_combo = meta.get('dim_overrides_per_combo')
        for w_idx in range(pool.n_workers):
            assigned = worker_assignments[w_idx]
            if not assigned:
                continue
            serialized_inputs = []
            for data, m in zip(input_data_tensors, input_meta_list):
                d = {**m, 'data': resolve_lazy(data.detach())}
                serialized_inputs.append(d)
            worker_kwargs = _patch_worker_kwargs(
                ncon_kwargs, assigned, pf_trim_per_combo, dim_overrides_per_combo)
            pool.cmd_qs[w_idx].put((
                'backward', txn_id, serialized_inputs, ig_list, out_ig,
                unroll, optimize, swap, worker_kwargs, assigned,
                per_key_struct, grad_per_key, ctx.key_meta, graph_id, meta['checkpoint_loop'],
                grad_mask,
            ))

        n_active = sum(1 for a in worker_assignments if a)
        active_idxs = [i for i, a in enumerate(worker_assignments) if a]
        per_worker_input_grads = []
        try:
            while len(per_worker_input_grads) < n_active:
                msg = pool.get_result(active_idxs)
                kind, _rank, _txn, payload = msg[:4]
                if _txn != txn_id:
                    # leftover from an earlier transaction that raised mid-drain
                    log.warning("discarding stale %s message from txn %s", kind, _txn)
                    continue
                if kind != 'backward_done':
                    raise RuntimeError(f"worker backward failed: {msg}")
                per_worker_input_grads.append(payload)
        except BaseException:
            # Drop the graphs the workers kept for this node now rather than
            # when it dies (a failed worker dropped its own). A later backward
            # recomputes.
            if ctx.graph_handle is not None:
                ctx.graph_handle.drop(final=False)
            raise

        # Sum per-input grads across workers. Workers may live on different
        # GPUs, so gather each contribution to the original (input) device
        # before adding.
        original_device = meta['original_device']
        summed = []
        for k in range(n_inputs):
            if not grad_mask[k]:
                summed.append(None)
                continue
            acc = per_worker_input_grads[0][k]
            if str(acc.device) != str(original_device):
                acc = acc.to(original_device)
            for w_grads in per_worker_input_grads[1:]:
                g = w_grads[k]
                if str(g.device) != str(original_device):
                    g = g.to(original_device)
                acc = acc + g
            summed.append(acc)

        return (*summed, None)


def _contract_with_sliced_unroll_mp(*args, unroll, optimize, checkpoint_loop=False,
                                    keep_graphs=True, swap=None, devices=None,
                                    mp_workers_per_device, **kwargs):
    """Multiprocess dispatcher for _contract_with_sliced_unroll. Supports both
    single-key (no output unroll) and multi-key (output-unrolled) cases.

    By default (``keep_graphs``, without ``checkpoint_loop``), under autograd,
    each worker keeps its forward graph in its memory until the autograd node is
    released (or :func:`release_slice_pool_cache`), and every backward of the
    node runs on it. With ``keep_graphs=False`` or ``checkpoint_loop`` the
    workers' forward runs without autograd and every backward recomputes each
    worker's share (each slice combination checkpointed with
    ``checkpoint_loop``)."""
    log.info("mp_unroll dispatch: mp_workers_per_device=%s devices=%s "
             "n_unroll_labels=%d", mp_workers_per_device, devices, len(unroll))
    alloc_conf = kwargs.pop('alloc_conf', None)
    tensors = args[0:2 * (len(args) // 2):2]
    ig_list = list(args[1:2 * (len(args) // 2):2])
    out_ig = args[-1]

    parent_config = tensors[0].config
    original_device = str(tensors[0].device)
    if devices is None:
        devices = [original_device]
    else:
        if not isinstance(devices, (list, tuple)):
            devices = [devices]
        devices = list(dict.fromkeys(str(d) for d in devices))

    pool = _get_or_create_pool(devices, mp_workers_per_device, parent_config, alloc_conf)

    per_combo_path = bool(kwargs.get("per_combo_path", False))
    # Cache: (per_key_struct, full_struct, common_legs_axes, surviving_combos,
    #         pf_trim_per_combo, dim_overrides_per_combo)
    cache_key = _build_cache_key(tensors,
                                 unroll, ig_list, out_ig, optimize, swap, per_combo_path)
    cached = pool.cache_get(cache_key)
    if cached is not None:
        # Cache holds prefilter results too, so workers always get the
        # precomputed payload without re-running _metadata_filter_combos.
        (per_key_struct, full_struct, common_legs_axes,
         surviving, pf_trim_per_combo, dim_overrides_per_combo) = cached
    else:
        from .oe_blocksparse import _metadata_filter_combos
        surviving, pf_trim_per_combo, dim_overrides_per_combo = _metadata_filter_combos(
            tensors, ig_list, out_ig, unroll, optimize, swap,
            collect_dim_overrides=per_combo_path)
        # Derive the assembly structs from input legs (no data contraction);
        # the cache is a pure performance memo.
        per_key_struct, full_struct, common_legs_axes = _derive_output_structs(
            tensors, ig_list, out_ig, unroll, surviving, parent_config)
        pool.cache_put(cache_key, (per_key_struct, full_struct, common_legs_axes,
                                   surviving, pf_trim_per_combo, dim_overrides_per_combo))

    if not surviving:
        # No combo survived the charge prefilter: there is nothing to
        # distribute and the result is zero. The serial path produces it by
        # evaluating one combo, so it needs no struct derivation here.
        from .oe_blocksparse import _contract_with_sliced_unroll
        return _contract_with_sliced_unroll(
            *args, unroll=unroll, optimize=optimize, checkpoint_loop=checkpoint_loop,
            swap=swap, mp_workers_per_device=0, **kwargs)

    # Distribute SURVIVING combo indices round-robin across workers
    worker_assignments = [[] for _ in range(pool.n_workers)]
    for i, combo_idx in enumerate(surviving):
        worker_assignments[i % pool.n_workers].append(combo_idx)

    input_data_tensors = []
    input_meta_list = []
    for t in tensors:
        d = t.to_dict(level=1)
        input_data_tensors.append(d.pop('data'))
        input_meta_list.append(d)

    meta = {
        'pool': pool,
        'worker_assignments': worker_assignments,
        'ig_list': ig_list,
        'out_ig': out_ig,
        'unroll': unroll,
        'optimize': optimize,
        'swap': swap,
        'ncon_kwargs': kwargs,
        'input_meta_list': input_meta_list,
        'per_key_struct': per_key_struct,
        'common_legs_axes': common_legs_axes,
        'full_struct': full_struct,
        'parent_config': parent_config,
        'original_device': original_device,
        'checkpoint_loop': checkpoint_loop,
        'keep_graphs': keep_graphs,
        'pf_trim_per_combo': pf_trim_per_combo,
        'dim_overrides_per_combo': dim_overrides_per_combo,
        'grad': torch.is_grad_enabled() and any(d.requires_grad for d in input_data_tensors),
        # Inputs the workers differentiate: a keeping forward makes leaves of these only.
        'grad_mask': tuple(torch.is_grad_enabled() and d.requires_grad for d in input_data_tensors),
    }

    out_data = _MultiprocSlicedUnrollFunction.apply(*input_data_tensors, meta)
    # The forward records the layout of a single-key output (possibly a pending
    # transpose of full_struct); otherwise full_struct, derived from input legs.
    out_meta = meta.get('out_meta', meta['full_struct'])
    from . import Tensor
    return Tensor.from_dict({**out_meta, 'data': out_data}, config=parent_config)
