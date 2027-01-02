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
import logging
import os
from functools import lru_cache
from contextlib import nullcontext
from itertools import product
from operator import itemgetter
import time
from typing import Hashable, Mapping, Sequence, Union

import numpy as np
import opt_einsum as oe  # type: ignore
from opt_einsum.contract import PathInfo  # type: ignore
try:
    from opt_einsum.contract import _VALID_CONTRACT_KWARGS
except ImportError:
    _VALID_CONTRACT_KWARGS = {'optimize', 'memory_limit', 'einsum_call', 'use_blas', 'shapes'}
from . import Tensor, ncon, split_data_and_meta, combine_data_and_meta
from .._profile import nvtx, nsys_profile, active_flop_tracer
from ..initialize import block as yastn_block
from ._legs import Leg
from ._einsum import ncon_prefilter, _apply_charge_swaps_, _check_network
from ._auxiliary import _clear_axes, _unpack_axes, get_blocks, get_trimmed_struct
from ._merging import _meta_mask
from ._yastnerror import YastnError

log = logging.getLogger(__name__)


def _raise_if_tracing(dispatch):
    r"""
    Refuse to hand work to worker processes under :func:`yastn.trace_flops`. The tracer is
    local to the calling process, and multiprocess workers would run the real contraction and
    report nothing back. (Distributed ranks count their own combos and sum the counts.)
    """
    if active_flop_tracer() is not None:
        raise YastnError(
            f"FLOP tracing (yastn.trace_flops) counts only the calling process and cannot be "
            f"combined with {dispatch} dispatch. Drop `devices` to count serially, or use "
            f"`distributed=True` to count across ranks.")


@lru_cache(maxsize=8)
def _cache_release_level(raw):
    r"""Parse ``YASTN_OE_CUDA_CACHE_RELEASE_LEVEL`` robustly. If invalid, warn and pass 0."""
    if not raw:
        return 0
    try:
        return int(raw)
    except (TypeError, ValueError):
        log.warning("Ignoring invalid YASTN_OE_CUDA_CACHE_RELEASE_LEVEL=%r "
                    "(expected integer); using 0.", raw)
        return 0


class SlicedLeg:
    r"""
    Describes a subset of a YASTN tensor leg: a selection of charge sectors,
    each optionally restricted to a contiguous slice within the sector's full
    block dimension.

    A collection of non-overlapping ``SlicedLeg`` objects whose union covers
    all charge sectors of a leg forms a valid partition.  Iterating over such
    a partition and summing the partial contractions reproduces the full result,
    while each individual contraction operates on a strictly smaller tensor.

    Parameters
    ----------
    t : Sequence[tuple | int]
        Charge sectors included in this slice.  Each element must be a tuple
        of ints (one per symmetry component, length ``NSYM``), or a plain int
        for single-component symmetries (normalised to a 1-tuple internally).
    D : Sequence[int]
        Dimension of each charge sector *within this slice*.  Must equal
        ``len(t)``.  Use ``full_D`` when the entire block is selected.
    slices : dict[tuple, slice], optional
        Maps each charge tuple to a ``slice`` object into the full block
        dimension of that sector.  If omitted, every sector uses
        ``slice(None)`` (i.e. the full block is selected).
    """

    def __init__(self, t, D, slices=None):
        # normalise each charge to a tuple of ints
        self.t = tuple(
            tuple(ti) if hasattr(ti, '__iter__') else (int(ti),) for ti in t
        )
        self.D = tuple(int(d) for d in D)
        if len(self.t) != len(self.D):
            raise ValueError("SlicedLeg: len(t) must equal len(D)")
        if slices is None:
            self.slices = {ti: slice(None) for ti in self.t}
        else:
            # normalise keys the same way
            self.slices = {
                (tuple(k) if hasattr(k, '__iter__') else (int(k),)): v
                for k, v in slices.items()
            }

    @property
    def tD(self):
        """Dict mapping charge tuple → dimension in this slice."""
        return dict(zip(self.t, self.D))

    def __repr__(self):
        return f"SlicedLeg(t={self.t}, D={self.D}, slices={self.slices})"


def make_sliced_legs(leg):
    r"""
    Split a YASTN :class:`yastn.Leg` into one :class:`SlicedLeg` per charge
    sector (the simplest non-overlapping partition).

    Each returned :class:`SlicedLeg` covers exactly one charge sector and
    includes the full block dimension of that sector (``slice(None)``).

    Parameters
    ----------
    leg : yastn.Leg

    Returns
    -------
    list[SlicedLeg]
    """
    return [SlicedLeg(t=(ti,), D=(Di,)) for ti, Di in zip(leg.t, leg.D)]


def slice_leg_uniform(leg: Leg, size: int):
    r"""
    Uniformly slice YASTN :class:`yastn.Leg` into segments of at most ``size``.
    Resulting slices can span multiple charge sectors.

    The returned list of :class:`SlicedLeg` objects forms a valid partition of
    the leg, with each slice selecting a contiguous subset of the block
    dimension within each charge sector.  The last slice  may be
    smaller than the specified size.

    Parameters
    ----------
    leg : yastn.Leg
    size : int

    Returns
    -------
    list[SlicedLeg]
    """
    sliced_legs = []
    ts, Ds, slices = [], [], {}
    remaining = size
    for t, D in zip(leg.t, leg.D):
        sector_offset = 0
        while sector_offset < D:
            take = min(D - sector_offset, remaining)
            ts.append(t)
            Ds.append(take)
            slices[t] = slice(sector_offset, sector_offset + take)
            sector_offset += take
            remaining -= take
            if remaining == 0:
                sliced_legs.append(SlicedLeg(t=ts, D=Ds, slices=slices))
                ts, Ds, slices = [], [], {}
                remaining = size
    if ts:
        sliced_legs.append(SlicedLeg(t=ts, D=Ds, slices=slices))
    return sliced_legs


def _build_mask_tensor(sliced_leg, full_leg, config, device=None):
    r"""
    Build a YASTN diagonal mask tensor for ``apply_mask``.

    For each charge sector in ``sliced_leg``, the diagonal block has 1.0 at
    positions selected by the corresponding slice and 0.0 elsewhere.
    Charge sectors absent from ``sliced_leg`` are simply omitted (the block is
    empty / all-zero and therefore not stored).

    Parameters
    ----------
    sliced_leg : SlicedLeg
    full_leg : yastn.Leg
        The full leg of the target tensor (provides total block dimensions).
    config : yastn config
    device : str, optional
        Target device for the mask tensor.  When provided and different from
        ``config.default_device``, the finished mask is moved with ``.to()``.

    Returns
    -------
    yastn.Tensor  (diagonal)
    """
    nsym = config.sym.NSYM
    n = (0,) * nsym
    mask_tensor = Tensor(config=config, s=(full_leg.s, -full_leg.s), n=n, isdiag=True)
    sl_tD = sliced_leg.tD
    for ti, full_D in zip(full_leg.t, full_leg.D):
        if ti not in sl_tD:
            continue
        sl = sliced_leg.slices.get(ti, slice(None))
        data = np.zeros(full_D)
        data[sl] = 1.0
        mask_tensor.set_block(ts=ti, Ds=full_D, val=data)
    if device is not None and device != mask_tensor.device:
        mask_tensor = mask_tensor.to(device)
    return mask_tensor


def _checkpointed_call(tensors, do_contract):
    r"""Run ``do_contract(reconstructed_tensors)`` under
    :func:`torch.utils.checkpoint.checkpoint`.

    Inputs are split into raw data (autograd-tracked) + structural metadata
    (Python objects); ``do_contract`` runs inside the checkpointed region
    so its intermediate activations are recomputed on backward instead of
    stored. The output YASTN structure is captured via a mutable cell —
    no separate no-grad pre-run is needed.
    """
    input_datas, input_metas = zip(
        *(split_data_and_meta(t.to_dict(level=0), squeeze=True) for t in tensors)
    )
    _out_meta = [None]

    def _fn(*datas):
        reconst = [Tensor.from_dict(combine_data_and_meta(d, m))
                   for d, m in zip(datas, input_metas)]
        result = do_contract(reconst)
        r_data, r_meta = split_data_and_meta(result.to_dict(level=0), squeeze=True)
        _out_meta[0] = r_meta
        return r_data

    assert hasattr(tensors[0].config.backend, "checkpoint"), \
        "Backend does not support checkpointing"
    checkpoint = tensors[0].config.backend.checkpoint
    result_data = checkpoint(_fn, *input_datas, use_reentrant=False)
    return Tensor.from_dict(combine_data_and_meta(result_data, _out_meta[0]))



def _filter_tensor_blocks(tensor, block_indices):
    r"""
    Restrict ``tensor`` to exactly the blocks in ``block_indices``.

    leg_first: the kept subset is recorded in ``struct.mask`` over the
    leg-derived block enumeration (``get_trimmed_struct`` also drops leg
    charges that no kept block uses and re-expresses the mask over the trimmed
    enumeration), and ``_data`` is compacted to the kept blocks' segments,
    whose canonical order a subset preserves.

    ``block_indices`` index into ``get_blocks(sym, tensor.struct).t`` order
    (the same order fed to :func:`ncon_prefilter`).  ``None`` keeps all blocks.
    A scalar with no retained blocks is represented by its one-element zero.
    """
    if block_indices is None:
        return tensor

    sym = tensor.config.sym
    bl = get_blocks(sym, tensor.struct)
    if bl.nblocks == 0 or len(block_indices) >= bl.nblocks:
        return tensor

    indices = sorted(block_indices)
    if not indices:
        if tensor.ndim_n == 0:
            # A neutral scalar has one allowed block and no leg sectors to
            # remove. Keep that block and its zero derivative in autograd.
            return tensor * 0
        # zero contraction: strip all charges from every native leg
        empty_legs = tuple(leg._replace(t=(), D=()) for leg in tensor.struct.legs)
        new_struct = get_trimmed_struct(sym, tensor.struct, empty_legs)
        return tensor._replace(struct=new_struct, data=tensor._data[:0])

    # lift kept indices onto the full leg-derived enumeration that struct.mask
    # is defined over (present blocks are its True positions)
    mask_arr = tensor.struct.mask.array
    nfull = bl.nblocks if mask_arr is None else len(mask_arr)
    present = np.arange(nfull) if mask_arr is None else np.flatnonzero(mask_arr)
    keep = np.zeros(nfull, dtype=bool)
    keep[present[indices]] = True
    new_struct = get_trimmed_struct(sym, tensor.struct.replace(mask=keep))
    if active_flop_tracer() is not None:  # tracing: keep the struct change, skip the data op
        data = tensor._data[:0]
    else:
        data = tensor.config.backend.gather_slices(tensor._data, bl.slc[indices])
    return tensor._replace(struct=new_struct, data=data)


def _meta_filter_struct(sym, struct, kept_indices):
    r"""Return a copy of ``struct`` retaining only the listed block indices.

    Metadata-only — no data buffer.  leg_first: block indices index into
    ``get_blocks(sym, struct).t``; since the block set is derived from the
    legs, we restrict each native leg to the charge sectors spanned by the
    kept blocks (see :func:`_filter_tensor_blocks`).
    """
    bl = get_blocks(sym, struct)
    if not kept_indices:
        empty_legs = tuple(leg._replace(t=(), D=()) for leg in struct.legs)
        return get_trimmed_struct(sym, struct, empty_legs)

    if len(kept_indices) >= bl.nblocks:
        return struct
    indices = sorted(kept_indices)
    kept_t = bl.t[indices]
    new_legs = []
    for ax, leg in enumerate(struct.legs):
        surviving = {tuple(map(int, c)) for c in kept_t[:, ax, :]}
        new_t = tuple(t for t in leg.t if t in surviving)
        new_D = tuple(d for t, d in zip(leg.t, leg.D) if t in surviving)
        new_legs.append(leg._replace(t=new_t, D=new_D))
    return get_trimmed_struct(sym, struct, tuple(new_legs))


def _post_trim_label_dims(masked_meta_tensors, index_groups, pf_trim):
    r"""Per-label effective dim after meta-mask + ``pf_trim``.

    For each label, intersect the surviving charges across all tensors
    that carry it and sum the corresponding block dims. Labels carried
    on hard-fused / meta-fused legs use the fused dim returned by
    :func:`get_legs`.

    Returns a ``{label: int}`` dict suitable for the ``dim_overrides``
    argument of :func:`_preprocess_interleaved_to_expr_and_shapes`.
    """
    label_dim_per_charge = {}
    label_surviving = {}
    for k, (mt, ig) in enumerate(zip(masked_meta_tensors, index_groups)):
        sym = mt.config.sym
        kept = pf_trim.get(k) if pf_trim is not None else None
        if kept is not None and len(kept) < get_blocks(sym, mt.struct).nblocks:
            mt = mt._replace(struct=_meta_filter_struct(sym, mt.struct, kept))
        if get_blocks(sym, mt.struct).nblocks == 0:
            continue
        for ax, u in enumerate(ig):
            leg = mt.get_legs(ax)
            charge_dim = dict(zip(leg.t, leg.D))
            if u not in label_surviving:
                label_dim_per_charge[u] = dict(charge_dim)
                label_surviving[u] = set(charge_dim)
            else:
                label_surviving[u] &= set(charge_dim)
                label_dim_per_charge[u].update(charge_dim)
    return {u: max(1, sum(label_dim_per_charge[u][c] for c in label_surviving[u]))
            for u in label_surviving}


def _build_template_interleaved(tensors, index_groups, out_ig):
    r"""Reassemble (T, ig)+ ... + out_ig into the interleaved layout used by
    :func:`_convert_path_to_ncon_args` and
    :func:`_preprocess_interleaved_to_expr_and_shapes`."""
    template = []
    for t, ig in zip(tensors, index_groups):
        template.extend([t, ig])
    template.append(out_ig)
    return template


def _build_unroll_axis_lookup(index_groups, unroll_labels):
    r"""``(tensor_idx, unroll_label) -> user_axis`` for every (tensor, label)
    pair where the tensor's index group carries the label. Tensors that don't
    carry a given label are absent from the result."""
    lookup = {}
    for k, ig in enumerate(index_groups):
        ig_index = {label: idx for idx, label in enumerate(ig)}
        for u in unroll_labels:
            if u in ig_index:
                lookup[(k, u)] = ig_index[u]
    return lookup


def _apply_unroll_meta_masks(tensors, sl_map, axis_lookup, unroll_labels):
    r"""Apply :func:`_apply_meta_mask` for every (tensor, label) in
    ``axis_lookup`` using the slices in ``sl_map``. Returns a new list with
    masked tensors; tensors that don't carry any unrolled label are returned
    by reference."""
    masked = list(tensors)
    for k in range(len(tensors)):
        for u in unroll_labels:
            if (k, u) not in axis_lookup:
                continue
            masked[k] = _apply_meta_mask(masked[k], sl_map[u].t, sl_map[u].D, axis_lookup[(k, u)])
    return masked


def _apply_meta_mask(tensor, mask_t, mask_D, axis):
    r"""Metadata-only version of apply_mask for a single axis."""
    ax = axis % len(tensor.mfs)
    if tensor.mfs[ax] != (1,):
        raise ValueError('Second tensor`s leg specified by axis cannot be fused.')
    ax = sum(tensor.mfs[ii][0] for ii in range(ax))
    ax = tensor.trans[ax]
    if tensor.hfs[ax].tree != (1,):
        raise ValueError('Second tensor`s leg specified by axes cannot be fused.')
    # leg_first: _meta_mask(sym, struct, mask_t, mask_D, axis) -> (..., struct_c, ...).
    # Restricting an unfused native leg's charges leaves mfs/hfs/trans valid; the
    # meta tensor's stale _data is never read (only struct/legs via get_blocks/get_legs).
    _, _, struct_c, _, _ = _meta_mask(tensor.config.sym, tensor.struct, mask_t, mask_D, ax)
    return tensor._replace(struct=struct_c)


def _meta_combo_check(masked_meta_tensors, pf_inds, nsym):
    r"""Skip + ``ncon_prefilter`` check on already-mask-applied metadata tensors.

    Returns ``(survives, pf_trim)``: ``survives`` is False when any
    tensor has no blocks or when ``ncon_prefilter`` returns ``None``;
    ``pf_trim`` is the filter dict (or ``None`` for ``nsym == 0``) to be
    consumed by ``_contract_single_combo``.
    """
    # leg_first: block charges come from get_blocks(sym, struct); build the
    # nested-tuple struct_t once per tensor for ncon_prefilter (and reuse its
    # nblocks for the empty-block skip check).
    sym = masked_meta_tensors[0].config.sym
    bls = [get_blocks(sym, mt.struct) for mt in masked_meta_tensors]
    if any(bl.nblocks == 0 for bl in bls):
        return False, None
    if pf_inds is None:
        return True, None
    ts_meta = {k: (tuple(tuple(map(tuple, blk)) for blk in bls[k].t.tolist()),
                   masked_meta_tensors[k].ndim_n,
                   masked_meta_tensors[k].trans, masked_meta_tensors[k].mfs)
               for k in range(len(masked_meta_tensors))}
    pf_trim = ncon_prefilter(ts_meta, pf_inds, nsym)
    return (pf_trim is not None), pf_trim

@nsys_profile
def _metadata_filter_combos(tensors, index_groups, out_ig, unroll, optimize, swap=None,
                             collect_dim_overrides=False, combo_indices=None):
    r"""Run the metadata-only prefilter over every combo of ``unroll``, or only over the
    combos whose index is in ``combo_indices`` (a shard; the results keep global indices).

    Mirrors the per-combo skip / ``ncon_prefilter`` checks but operates only
    on tensor metadata (struct, dims, charges) — no GPU work, no data ops.
    Returns surviving combo indices and a ``{combo_idx: pf_trim}`` dict so
    the contraction loop can skip recomputing the prefilter per combo.
    ``dim_overrides_per_combo`` is collected only when requested, since
    it triggers per-axis :meth:`get_legs` work that is wasted unless the
    caller will run a per-combo path search.

    Returns
    -------
    surviving : list[int]
        Combo indices in canonical ``itertools.product`` order over
        ``unroll`` values.
    pf_trim_per_combo : dict[int, dict | None]
        Per-combo prefilter result; values are ``None`` when ``nsym == 0``.
    dim_overrides_per_combo : dict[int, dict] | None
        ``None`` unless ``collect_dim_overrides``.
    """
    unroll_labels = list(unroll.keys())
    pf_trim_per_combo = {}
    dim_overrides_per_combo = {} if collect_dim_overrides else None
    combo_indices = None if combo_indices is None else frozenset(combo_indices)

    if not unroll_labels:
        if combo_indices is not None and 0 not in combo_indices:
            return [], pf_trim_per_combo, dim_overrides_per_combo
        pf_trim_per_combo[0] = None
        if collect_dim_overrides:
            dim_overrides_per_combo[0] = {}  # pylint: disable=unsupported-assignment-operation
        return [0], pf_trim_per_combo, dim_overrides_per_combo

    axis_lookup = _build_unroll_axis_lookup(index_groups, unroll_labels)
    template = _build_template_interleaved(tensors, index_groups, out_ig)
    _, ncon_igs, _, _ = _convert_path_to_ncon_args(*template, optimize=optimize, swap=swap)
    nsym = tensors[0].config.sym.NSYM
    pf_inds = tuple(_clear_axes(*ncon_igs)) if nsym > 0 else None

    surviving = []
    for n, combo in enumerate(product(*(unroll[u] for u in unroll_labels))):
        if combo_indices is not None and n not in combo_indices:
            continue
        sl_map = dict(zip(unroll_labels, combo))
        masked = _apply_unroll_meta_masks(tensors, sl_map, axis_lookup, unroll_labels)
        survives, pf_trim = _meta_combo_check(masked, pf_inds, nsym)
        if not survives:
            continue
        surviving.append(n)
        pf_trim_per_combo[n] = pf_trim
        if collect_dim_overrides:
            dim_overrides_per_combo[n] = _post_trim_label_dims(masked, index_groups, pf_trim)  # pylint: disable=unsupported-assignment-operation
    return surviving, pf_trim_per_combo, dim_overrides_per_combo


def _contract_with_sliced_unroll(*args, unroll, optimize, checkpoint_loop=False, swap=None, devices=None,
                                  distributed=False, distributed_group=None,
                                  _combo_indices=None, _return_partials=False,
                                  mp_workers_per_device=0,
                                  per_combo_path=False, combo_path_kwargs=None,
                                  _precomputed_pf_trim=None,
                                  _precomputed_dim_overrides=None,
                                  oom_retry:bool|None=None, alloc_conf=None):
    r"""
    Contract a tensor network with block-sparse index unrolling.

    For each combination of :class:`SlicedLeg` objects (one per unroll index),
    mask the relevant tensors with :meth:`~yastn.Tensor.apply_mask`, run the
    full ``ncon`` contraction on the reduced tensors, then accumulate the
    partial results.

    Both contracted and output indices may be unrolled.  Partials are grouped
    by their position along output-unrolled axes; contracted-only unroll combos
    are summed with ``+`` within each group.  The groups are then assembled into
    the final tensor via :func:`yastn.block`.

    Parameters
    ----------
    *args : interleaved ``(T1, ig1, T2, ig2, ..., out_ig)``
        Tensor network in opt_einsum's interleaved format.  An explicit output
        index group is required (odd number of elements in ``args``).
    unroll : dict[label, list[SlicedLeg]]
        Keys are index labels to unroll; values are lists of non-overlapping
        :class:`SlicedLeg` objects whose union spans all charge sectors of
        that index.
    optimize : list[tuple[int, int]]
        Pairwise contraction path (as returned by :func:`get_contraction_path`).
    checkpoint_loop : bool
        If ``True`` and PyTorch is available, each loop-body iteration is
        wrapped in :func:`torch.utils.checkpoint.checkpoint`.  Masking and
        ``ncon`` intermediates are recomputed during backward instead of
        stored, trading extra forward computation for lower peak memory.
        Default: ``False``.
    devices : list[str], optional
        Device strings (e.g. ``['cuda:0', 'cuda:1']``) to dispatch combos
        across. Requires ``mp_workers_per_device >= 1`` — multi-device
        dispatch goes through the :mod:`_oe_blocksparse_mp` worker pool.
        ``None`` (default) runs serially on the original device.
        ``devices=[X]`` with ``mp_workers_per_device==1`` runs serially
        on ``X`` (no worker spawn), restoring the output to the input
        device on return.
    mp_workers_per_device : int, optional
        Number of worker processes per device in the multiprocess pool.
        Default 0 disables MP and requires ``devices=None``.
    per_combo_path : bool, optional
        If True, search a contraction path tuned to each combo's per-axis
        slice dim (cached by ``(expr, shapes)`` so combos with matching
        dim signatures share a search). The user-supplied ``optimize`` is
        ignored except as a fallback for the metadata prefilter. Default
        False — ``optimize`` is reused for every combo.
    combo_path_kwargs : dict, optional
        Forwarded to :func:`_get_contraction_path_cached` when
        ``per_combo_path=True``. Keys may include ``optimizer``,
        ``memory_limit``, ``names``, ``who``.
    oom_retry : bool, optional
        If True, on torch, retry a single OOM failure.
        This is a workaround for caching-allocator fragmentation that appears
        under expandable_segments:False. Enable it only where that regime is
        effectively forced: a torch/CUDA backend on a system lacking the
        pidfd_open syscall, where multi-device MP must run under expandable_segments:False.
        Set globally via env variable ``YASTN_OE_OOM_RETRY"="1"`` or per-call via this argument (priority).
    alloc_conf : str, optional
        Allocator settings applied by each worker of the multiprocess pool at startup;
        it has priority over env variable ``YASTN_OE_ALLOC_CONF``.

    Returns
    -------
    yastn.Tensor
    """
    assert len(args) % 2 == 1, \
        "_contract_with_sliced_unroll requires explicit output index group"

    # ---- Dispatch routing ----
    # distributed=True                          -> SPMD over torch.distributed
    # devices=None                              -> serial on tensors[0].device
    # devices=[X] where X == tensors[0].device  -> serial (demoted)
    # devices=[X] + mp_workers_per_device==1    -> serial on X (move + restore)
    # devices=[...] + mp_workers_per_device==0  -> error
    # otherwise                                 -> multiprocess pool
    # Worker-mode calls (_combo_indices / _return_partials) skip routing.

    # Distributed (multi-node) SPMD path takes precedence over the single-node
    # `devices`/MP routing. Only worthwhile with world_size > 1; a degenerate
    # single-rank group falls through to the serial/MP logic below.
    if distributed and _combo_indices is None and not _return_partials:
        from ._oe_blocksparse_dist import (_contract_with_sliced_unroll_dist,
                                           _dist_world_size)
        if _dist_world_size(distributed_group) > 1:
            return _contract_with_sliced_unroll_dist(
                *args, unroll=unroll, optimize=optimize,
                checkpoint_loop=checkpoint_loop, swap=swap,
                group=distributed_group, per_combo_path=per_combo_path,
                combo_path_kwargs=combo_path_kwargs, oom_retry=oom_retry)

    _restore_device = None
    if devices is not None and _combo_indices is None and not _return_partials:
        if not isinstance(devices, (list, tuple)):
            devices = [devices]
        devices = list(dict.fromkeys(str(d) for d in devices))
        _orig_device = str(args[0].device)
        # Same-device singleton is equivalent to devices=None — demote so it
        # doesn't trip the mp_workers_per_device check below.
        if len(devices) == 0 or (len(devices) == 1 and devices[0] == _orig_device):
            devices = None

        if devices is not None:
            if mp_workers_per_device == 0:
                raise ValueError(
                    f"Multi-device dispatch (devices={devices}) requires "
                    "mp_workers_per_device >= 1.")

            if len(devices) == 1 and mp_workers_per_device == 1:
                # Single device + single worker: spawning a process buys
                # nothing — run serial on the target device, restore output.
                new_args = list(args)
                for i in range(0, 2 * (len(args) // 2), 2):
                    new_args[i] = new_args[i].to(devices[0])
                args = tuple(new_args)
                _restore_device = _orig_device
                devices = None
            else:
                _raise_if_tracing(f"multiprocess (devices={devices})")
                from ._oe_blocksparse_mp import _contract_with_sliced_unroll_mp
                # NOTE: the MP path runs each worker's forward under
                # torch.no_grad() and replays it on backward (checkpoint
                # pattern). So checkpoint_loop=False does NOT preserve a
                # live autograd graph across worker boundaries.
                return _contract_with_sliced_unroll_mp(
                    *args, unroll=unroll, optimize=optimize,
                    checkpoint_loop=checkpoint_loop, swap=swap, devices=devices,
                    mp_workers_per_device=mp_workers_per_device,
                    per_combo_path=per_combo_path,
                    combo_path_kwargs=combo_path_kwargs, oom_retry=oom_retry, alloc_conf=alloc_conf)

    tensors = args[0 : 2 * (len(args) // 2) : 2]
    index_groups = list(args[1 : 2 * (len(args) // 2) : 2])
    out_ig = args[-1]

    unroll_labels = list(unroll.keys())
    tensor_unroll_info = _build_unroll_axis_lookup(index_groups, unroll_labels)

    # Output-unrolled labels: map output axis -> (label, full_leg from any
    # input tensor carrying it). Contracted-only unroll labels are absent.
    out_ig_list = list(out_ig)
    output_unroll_info = {}
    for u in unroll_labels:
        if u not in out_ig_list:
            continue
        k = next(k for k in range(len(tensors)) if (k, u) in tensor_unroll_info)
        full_leg = tensors[k].get_legs(tensor_unroll_info[(k, u)])
        output_unroll_info[out_ig_list.index(u)] = (u, full_leg)

    output_unroll_labels = [u for _, (u, _) in sorted(output_unroll_info.items())]

    original_device = tensors[0].device

    # torch+CUDA specific
    # External allocators (e.g. cuTENSOR via torch_cutensor) need PyTorch's
    # caching allocator released so they can reclaim freed memory; pure
    # PyTorch on CUDA already reuses internally and empty_cache() is a
    # net loss.
    #
    # YASTN_OE_CUDA_CACHE_RELEASE_LEVEL (default 0) tunes how often the blocking
    # empty_cache runs. A release point tagged `level` fires only when the env
    # value is >= level, so higher = more frequent (and more blocking):
    #   0 = never;
    #   1 = once per _contract_with_sliced_unroll, before processing combos;
    #   2 = + after processing each combo; 3 = + per tensordot.
    _needs_cache_release = lambda level: \
        getattr(tensors[0].config.backend, 'BACKEND_ID', '') == 'torch_cutensor' \
        and _cache_release_level(os.getenv("YASTN_OE_CUDA_CACHE_RELEASE_LEVEL")) >= level
    def _release_cuda_cache(devs):
        r"""Release PyTorch's cached-but-unused GPU memory on *devs*."""
        import torch as _torch
        for d in devs:
            if 'cuda' in str(d):
                with _torch.cuda.device(d):
                    _torch.cuda.empty_cache()

    _torch_cuda_backend = ('torch' in getattr(tensors[0].config.backend, 'BACKEND_ID', '')
                           and 'cuda' in str(original_device))
    _oom_retry = _torch_cuda_backend and (oom_retry or (os.environ.get("YASTN_OE_OOM_RETRY", "0") == "1"))\
        and (oom_retry is not False)

    # Build mask tensors once per (tensor, label, sliced_leg, device) so the
    # combo loop just looks them up.
    mask_cache = {}
    for (k, u), user_ax in tensor_unroll_info.items():
        cfg = tensors[k].config
        dev0 = tensors[k].device
        full_leg = tensors[k].get_legs(user_ax)
        for sl in unroll[u]:
            mask_cache[(k, u, id(sl), dev0)] = _build_mask_tensor(sl, full_leg, cfg, device=dev0)

    _template_interleaved = _build_template_interleaved(tensors, index_groups, out_ig)

    # path tuple -> (ncon_igs, ncon_order, ncon_swap). Same path
    # across many combos hits this cache; with per_combo_path, entries equal
    # the number of unique slice-dim signatures.
    _ncon_args_cache = {}

    def _ncon_args_for_path(path):
        path_key = tuple(tuple(p) for p in path)
        cached = _ncon_args_cache.get(path_key)
        if cached is None:
            _, _igs, _order, _ncon_swap = _convert_path_to_ncon_args(
                *_template_interleaved, optimize=path, swap=swap
            )
            cached = (_igs, _order, _ncon_swap)
            _ncon_args_cache[path_key] = cached
        return cached

    _combo_path_kwargs = dict(combo_path_kwargs or {})
    if isinstance(_combo_path_kwargs.get("names"), list):
        _combo_path_kwargs["names"] = tuple(_combo_path_kwargs["names"])
    if isinstance(_combo_path_kwargs.get("optimizer_kwargs"), dict):
        _combo_path_kwargs["optimizer_kwargs"] = tuple(sorted(_combo_path_kwargs["optimizer_kwargs"].items()))

    # expr depends only on index labels — build it once; per-combo `shapes`
    # is assembled directly from dim_overrides below.
    _all_label_seqs = list(index_groups) + [out_ig]
    if per_combo_path:
        _combo_expr, _ = _preprocess_interleaved_to_expr_and_shapes(*_template_interleaved)
    else:
        _combo_expr = None

    def _path_for_combo(dim_overrides):
        # Short-circuit: nothing to per-combo-tune when no axis is unrolled
        # or when dim_overrides wasn't collected (degenerate / cache-quirk).
        if not per_combo_path or not unroll_labels or not dim_overrides:
            return optimize, None
        shapes = tuple(tuple(dim_overrides[lbl] for lbl in seq)
                       for seq in _all_label_seqs)
        path, path_info = _get_contraction_path_cached(_combo_expr, shapes, **_combo_path_kwargs)
        return path, path_info

    # Single-process: run the prefilter once. Worker mode: the MP parent has
    # already prefiltered and passes the result via _precomputed_*, so the
    # worker skips the pipeline entirely.
    if _precomputed_pf_trim is None:
        assert _combo_indices is None, \
            "Worker mode requires _precomputed_pf_trim from the MP dispatcher"
        _, pf_trim_per_combo, dim_overrides_per_combo = _metadata_filter_combos(
            tensors, index_groups, out_ig, unroll, optimize, swap,
            collect_dim_overrides=per_combo_path)
    else:
        pf_trim_per_combo = _precomputed_pf_trim
        dim_overrides_per_combo = _precomputed_dim_overrides

    # id(sliced_leg) -> index in unroll[u] for each output-unrolled label.
    sl_to_idx = {u: {id(sl): i for i, sl in enumerate(unroll[u])}
                 for u in output_unroll_labels}

    @nsys_profile
    def _apply_masks_for_combo(base_tensors, sl_map, target_device):
        masked = list(base_tensors)
        for k in range(len(base_tensors)):
            for u in unroll_labels:
                if (k, u) not in tensor_unroll_info:
                    continue
                user_ax = tensor_unroll_info[(k, u)]
                mask_t = mask_cache[(k, u, id(sl_map[u]), target_device)]
                masked[k] = mask_t.apply_mask(masked[k], axes=user_ax)
        return masked

    # In worker mode the parent dictates the subset; otherwise we process
    # everything that survived the prefilter. Profiling tags use the global
    # combo index, so we keep `n` alongside each entry.
    all_combos = list(product(*(unroll[u] for u in unroll_labels)))
    indices = ([n for n in _combo_indices if n in pf_trim_per_combo]
               if _combo_indices is not None else sorted(pf_trim_per_combo.keys()))
    assigned = []
    for n in indices:
        sl_map = dict(zip(unroll_labels, all_combos[n]))
        opk = tuple(sl_to_idx[u][id(sl_map[u])] for u in output_unroll_labels)
        assigned.append((n, sl_map, opk))

    # FLOP tracing (yastn.trace_flops) counts each combo on structures only: the slices are
    # applied as metadata and inputs carry empty data. Inputs that the prefilter trims carry a
    # struct.mask, so the tensordot steps touching them count per sector rather than from
    # charge histograms; these counters report how often that happens.
    _tracing = active_flop_tracer() is not None
    _trace_counts = {"histogram": 0, "fallback": 0}

    def _contract_single_combo(base_tensors, sl_map, pf_trim=None, use_checkpoint=False, dim_overrides=None, tag=None):
        combo_path, path_info = _path_for_combo(dim_overrides)
        cur_igs, cur_order, cur_swap = _ncon_args_for_path(combo_path)
        # if os.environ.get("YASTN_PROFILE","0") == "1":
        #     msg=f"_contract_single_combo {tag}\n"
        #     msg+=f"combo_path ncon {cur_igs} swaps {len(cur_swap)} {cur_swap}\n"
        #     msg+=str(path_info)
        #     print(msg)

        def _do_contract(masked_input):
            if _tracing:
                masked = _apply_unroll_meta_masks(masked_input, sl_map, tensor_unroll_info, unroll_labels)
                masked = [t._replace(data=t._data[:0]) for t in masked]
            else:
                masked = _apply_masks_for_combo(masked_input, sl_map, masked_input[0].device)
            if pf_trim is not None:
                for k, trim_k in pf_trim.items():
                    # _filter_tensor_blocks handles trim_k=None and full-trim internally.
                    if trim_k is not None:
                        masked[k] = _filter_tensor_blocks(masked[k], trim_k)
            if _tracing:
                trimmed = any(t.struct.mask.array is not None for t in masked)
                _trace_counts["fallback" if trimmed else "histogram"] += 1
            return ncon(masked, cur_igs, order=cur_order, swap=cur_swap,
                        release_cuda_cache=_needs_cache_release(3), oom_retry=_oom_retry)

        if use_checkpoint and not _tracing:
            return _checkpointed_call(base_tensors, _do_contract)
        return _do_contract(base_tensors)

    def _process_combos(assigned, iter_tensors, dev, stream_ctx):
        r"""Process ``(n, sl_map, output_pos_key)`` entries on one device,
        accumulating partials into ``{output_pos_key: tensor}``. Thread-safe:
        reads only from shared immutable state; writes only to the local dict.
        """
        local_partials = {}
        for n, sl_map, output_pos_key in assigned:
            with stream_ctx:
                tag = f"_contract_with_sliced_unroll {n}"
                if dev is not None:
                    tag += f" [device={dev}]"
                if nvtx.enabled:
                    nvtx.range_push(tag)

                pf_trim = pf_trim_per_combo[n]
                combo_dim_overrides = (dim_overrides_per_combo[n]
                                       if dim_overrides_per_combo is not None else None)
                partial = _contract_single_combo(iter_tensors, sl_map, pf_trim=pf_trim,
                                                 use_checkpoint=checkpoint_loop,
                                                 dim_overrides=combo_dim_overrides,
                                                 tag=tag)

                prev = local_partials.get(output_pos_key)
                local_partials[output_pos_key] = partial if prev is None else prev + partial

                if nvtx.enabled: nvtx.range_pop()

                # Release per-combo cache to keep cuTENSOR / external allocators
                # from fragmenting when intermediates churn (no-op for pure torch).
                if _needs_cache_release(2):
                    _release_cuda_cache([dev] if dev is not None else [original_device])
        return local_partials

    if _needs_cache_release(1):
        _release_cuda_cache([original_device])

    output_pos_partials = _process_combos(assigned, tensors, None, nullcontext())

    if _tracing:
        considered = len(_combo_indices) if _combo_indices is not None else len(all_combos)
        log.info("FLOP tracing: %d combos on full slices (histogram), %d with prefilter-trimmed "
                 "inputs (per-step fallback), %d skipped by the prefilter",
                 _trace_counts["histogram"], _trace_counts["fallback"], considered - len(assigned))

    # Worker-mode: parent sums across workers and assembles itself.
    if _return_partials:
        return output_pos_partials

    if not output_pos_partials and all_combos:
        log.debug("no valid charge sectors in any of %d combos -> zero",
                  len(all_combos))
        # EVERY combo was skipped by the charge prefilter, so the contraction is zero.
        # Zero blocks can still appear in the result (it depends on lazy_threshold), so evaluate
        # one combo for each position along output-unrolled axes to get legs of full dimensions.
        for combo in all_combos:
            sl_map = dict(zip(unroll_labels, combo))
            opk = tuple(sl_to_idx[u][id(sl_map[u])] for u in output_unroll_labels)
            if opk not in output_pos_partials:
                output_pos_partials[opk] = _contract_single_combo(tensors, sl_map)

    if not output_unroll_info:
        result = output_pos_partials.get((), None)
        if result is not None and _restore_device is not None:
            result = result.to(_restore_device)
        return result

    # Assemble: output-unrolled axes are blocked; all others are common_legs.
    blocked_axes = sorted(output_unroll_info.keys())
    ndim_out = next(iter(output_pos_partials.values())).ndim
    common_legs_axes = [ax for ax in range(ndim_out) if ax not in blocked_axes]
    result = _block_partials(output_pos_partials, common_legs_axes)
    if _restore_device is not None:
        result = result.to(_restore_device)
    return result


def _block_partials(partials, common_legs):
    r"""
    Assemble the output from partial results for slices of the unrolled output legs.

    :param partials: Mapping[Sequence[int], Tensor] from positions of the slices to partial results
    :param common_legs: Sequence[int] output legs that are not unrolled

    The output has the same fusion of legs as the result of ncon. To this end, block() acts on native legs,
    as it would turn meta-fusion into hard-fusion, and the history of blocking is dropped on the unrolled legs.
    """
    mfs = next(iter(partials.values())).mfs
    common, = _unpack_axes(mfs, common_legs)
    result = yastn_block({k: a._replace(mfs=None) for k, a in partials.items()}, common_legs=common)
    result = result.drop_leg_history(axes=[ax for ax in range(result.ndim) if ax not in common])
    return result._replace(mfs=mfs)


def _check_interleaved(args, swap=None):
    r"""
    Check if the network in the interleaved format is consistent, using labels provided by the user.
    """
    if len(args) % 2 == 0:
        raise YastnError("Labels of the result should be provided as the last argument.")
    inds = args[1::2]
    _check_network(args[:-1:2], inds, tuple(args[-1]), None, swap or ())
    for n, ind in enumerate(inds):
        for label in ind:
            if list(ind).count(label) > 1:
                raise YastnError(f"Index {label!r} labels two legs of tensor {n}. Use yastn.trace() first.")


def _validate_and_resolve_unroll(*args,
        unroll=None) \
            -> Mapping[Hashable,Union[Sequence[SlicedLeg],int]]:
    r"""
    Validates the ``unroll`` argument and resolves any integer values
    to lists of :class:`SlicedLeg` objects via uniform slicing of the corresponding leg in the input tensors.

    :param unroll: Mapping[Hashable,Union[Sequence[SlicedLeg],int]] or None

    Returns
    -------
    Mapping[Hashable,Sequence[SlicedLeg]] or None
    """
    if unroll is None:
        return None
    if not isinstance(unroll, dict):
        raise YastnError("unroll should be None or a dict {index: list of SlicedLeg or positive integer}; "
                         f"got {type(unroll).__name__}.")
    unroll = dict(unroll)  # do not modify the input, which can be reused for other tensors
    for k, v in unroll.items():
        if not (isinstance(v, int) and v > 0) and not (isinstance(v, list) and all(isinstance(sl, SlicedLeg) for sl in v)):
            raise YastnError(f"unroll for index {k!r} should be a list of SlicedLeg or a positive integer; got {v!r}.")
        # Find legs with label k in the network; there are two of them for a contracted index
        legs = [t.get_legs(tuple(ig).index(k)) for t, ig in zip(args[:-1:2], args[1::2]) if k in tuple(ig)]
        if not legs:
            raise YastnError(f"Unrolled label {k} does not label any leg of the input tensors.")
        if any(leg.is_fused() for leg in legs):
            raise YastnError(f"Unrolled leg {k!r} is fused, which is not supported. Use unfuse_legs() first.")
        if isinstance(v, list):
            _check_slices(k, v, legs)
            if k in tuple(args[-1]):
                unroll[k] = _order_output_slices(v, legs[0])
        else:
            unroll[k] = slice_leg_uniform(legs[0], v)
        if not unroll[k]:
            unroll[k] = [SlicedLeg(t=(), D=())]  # no charges to cover; a single slice gives an empty tensor
    return unroll


def _check_slices(label, sliced_legs, legs):
    r"""
    Check if slices cover the unrolled leg, with no gaps and overlaps.

    ``legs`` are all legs with that label. Charges that are not present in all of them do not contribute
    to the contraction, so they are not checked.
    """
    counts = {t: np.zeros(D, dtype=np.int64) for t, D in zip(legs[0].t, legs[0].D) if all(t in leg.t for leg in legs)}
    for sl in sliced_legs:
        for t, D in sl.tD.items():
            if t in counts:
                selected = counts[t][sl.slices.get(t, slice(None))]
                if selected.size != D:
                    raise YastnError(f"A slice of unrolled leg {label!r} has D={D} for charge {t}, "
                                     f"but selects {selected.size} elements.")
                selected += 1  # view of counts[t]
    for t, count in counts.items():
        if np.any(count != 1):
            raise YastnError(f"Slices of unrolled leg {label!r} should cover charge sector {t} exactly once.")


def _cuts_sectors(sliced_legs, full_leg):
    r"""
    Whether some of the slices contain only a part of a charge sector of the leg.
    """
    full_D = dict(zip(full_leg.t, full_leg.D))
    return any(D != full_D.get(t, D) for sl in sliced_legs for t, D in sl.tD.items())


def _order_output_slices(sliced_legs, full_leg):
    r"""
    Order slices of an output leg.

    Partial results get blocked in the order of the list, so in each charge sector it has to follow positions
    of the slices. If it does not, split the slices into individual sectors, which can always be ordered.
    """
    full_D = dict(zip(full_leg.t, full_leg.D))
    parts, starts = [], {}
    for sl in sliced_legs:
        for t, D in sl.tD.items():
            slc = sl.slices.get(t, slice(None))
            start, _, step = slc.indices(full_D.get(t, D))
            if step != 1:
                raise YastnError("Slices of an unrolled output leg should be contiguous.")
            parts.append((t, start, SlicedLeg(t=(t,), D=(D,), slices={t: slc})))
            starts.setdefault(t, []).append(start)
    if all(x == sorted(x) for x in starts.values()):
        return sliced_legs
    return [part for _, _, part in sorted(parts, key=itemgetter(0, 1))]


def _convert_path_to_ncon_args(*args, optimize, swap=None):
    path= optimize
    if isinstance(path, str):
        raise YastnError(f"optimize should be a contraction path; use optimizer={path!r} to select "
                         "an algorithm of path search.")
    if len(args) == 3 and [tuple(p) for p in path] == [(0,)]:  # opt_einsum has a single step also for a single tensor
        path= []

    # args is an interleaved sequence of tensors and index groups (Sequence[Hashable]),
    # with a single extra index group at the end specifying output indices
    tensors= args[0 : 2 * (len(args) // 2) : 2]
    in_igs= list(list(ig) for ig in args[1 : 2 * (len(args) // 2) : 2] )
    out_ig= args[-1]

    # path is a sequence of tuple[int] specifying which tensors to contract at each step, starting from first pair
    # path uses positions in current list of tensors, which is shrinking at each step
    if all([len(e)==2 for e in path]):
        # pairwise contractions only - straightforward conversion
        order= None

        # from original labeling to ncon labeling
        igs_to_ncon_igs= {i: None for i in list(set(sum(in_igs,[])))}

        # convert indexing to ncon format (with implied order given by path)
        i=1
        im=len(in_igs)-1 # index of last original tensor in_igs
        orig_ig_inds= list(range(len(in_igs)))
        for n, p in enumerate(path):
            if p[0] == p[1] or not all(0 <= x < len(in_igs) for x in p):
                raise YastnError(f"optimize: {tuple(p)} should be two different positions "
                                 f"among {len(in_igs)} remaining tensors.")
            p = sorted(p)  # tensor at the larger position is popped first
            ig2= in_igs.pop(p[1])
            ig1= in_igs.pop(p[0])
            orig_ig_inds.pop(p[1])
            orig_ig_inds.pop(p[0])
            orig_ig_inds.append(-n-1)

            # find common indices - to be contracted over
            common_inds= set(ig1).intersection(set(ig2))
            out_inds= list([ind for ind in ig1+ig2 if ind not in common_inds])
            # print(f"{n} {p}->{(i_ig1,i_ig2)} {ig1} {ig2} common {common_inds} -> {out_inds} boundary im {im}")

            # assign ascending positive labels to common indices
            #
            for ci in common_inds:
                if igs_to_ncon_igs[ci] is None:
                    igs_to_ncon_igs[ci]= i
                    i+= 1
                else:
                    assert igs_to_ncon_igs[ci]== i, "Inconsistent mapping to ncon indices"

            # Append index group for the resulting tensor at the end, move last original index
            # NOTE we are not handling order here
            if (p[0] <= im or p[1] <= im):
                im= im- (p[0] <= im) - (p[1] <= im)
            in_igs.append(out_inds)

        if len(in_igs) != 1:
            raise YastnError(f"optimize: path does not contract all {len(tensors)} tensors.")

        # assign outgoing indices
        for i,oi in enumerate(out_ig):
            if igs_to_ncon_igs[oi] is None:
                igs_to_ncon_igs[oi]= -i-1

    else:
        raise NotImplementedError(
            "contract_with_unroll only supports pairwise contraction paths. "
            "Got a path step contracting more than 2 tensors simultaneously."
        )

    ncon_igs= [ [igs_to_ncon_igs[i] for i in ig] for ig in args[1 : 2 * (len(args) // 2) : 2] ]

    # convert swap labels to ncon indices
    ncon_swap = None
    if swap is not None:
        ncon_swap = [tuple(igs_to_ncon_igs[v] for v in ss) for ss in swap]

    return tensors, ncon_igs, order, ncon_swap


def _model_shape_as_dense(t: Tensor):
    return tuple(sum(s.D) for s in t.get_legs())

def _preprocess_interleaved_to_expr_and_shapes(*args, dim_overrides=None):
    r"""Cast interleaved einsum input into default einsum format and collect
    per-leg shape proxies used by the contraction-path cost model.

    Each label's dim defaults to the dense shape proxy from
    :func:`_model_shape_as_dense`; ``dim_overrides`` replaces selected
    entries (e.g. unrolled axes' per-combo slice dim, or post-prefilter
    effective dims).

    :param args: input to einsum in interleaved format
    :param dim_overrides: dict mapping label -> override dim. Used for
        unrolled labels (slice dim) and, when available, all labels
        (post-trim effective dim from intersected surviving charges).
    """
    dim_overrides = dim_overrides or {}

    if dim_overrides:
        all_igs = args[1::2] + (args[-1],)
        for u in dim_overrides:
            assert sum(u in ig for ig in all_igs) >= 2, \
                f"Invalid label {u}: must appear in >=2 index groups"

    to_ints = set([i for ig in args[1::2] for i in ig])
    to_ints = {i: idx for idx, i in enumerate(to_ints)}

    expr = ",".join(
        ["".join(oe.get_symbol(to_ints[y]) for y in x) for x in args[1::2]]
    )
    expr += "->" + "".join(oe.get_symbol(to_ints[y]) for y in args[-1])

    i_to_s = {
        i: s
        for ig, t in zip(args[1::2], args[0 : 2 * (len(args) // 2) : 2])
        for i, s in zip(ig, _model_shape_as_dense(t))
    }
    i_to_s.update(dim_overrides)

    shapes = tuple(
        tuple(i_to_s[i] for i in ig)
        for ig in args[1::2] + (args[-1],)
    )

    return expr, shapes

@lru_cache(maxsize=128)
def _log_input_mem_size(shapes : tuple[tuple[int]],names=None,who=None,**kwargs):
    # log the total size (memory footprint) of tensors entering contraction
    if kwargs.get("verbosity",1):
        if names:
            in_mem_list=", ".join(f"{n} {t} {np.asarray(t).prod()}" for n, t in zip(names, shapes))
        else:
            in_mem_list=", ".join(f"{n} {t} {np.asarray(t).prod()}" for n, t in enumerate(shapes))
        log.info(f"{who} input sizes "+in_mem_list)
        log.info(f"{who} total size {sum(np.asarray(t).prod() for t in shapes)}")


def get_contraction_path(*tn_to_contract, unroll=None,
                         names:Sequence[str]=None, who:str=None, **kwargs)-> tuple[Sequence[tuple[int]], PathInfo]:
    r"""Returns optimal contraction path for tensor network contraction specified in interleaved
    format. Takes into account unrolled indices if any.

    :param tn_to_contract: input to einsum in interleaved format. Explicit index labeling
                           of output is required
    :param unroll: Mapping[Hashable,Union[Sequence[SlicedLeg],int]]
        indices to unroll
    :param names: string labels for tensors used for more readable logging. The order of
                  names has to follow order of tensors as they appear in ``tn_to_contract``
    :param who: string id for logging identifying this optimal contraction path search
    :param optimizer: str or ``opt_einsum.paths.PathOptimizer``, optional
        The optimizer to use for contraction path search. See
        https://optimized-einsum.readthedocs.io/en/stable/optimal_path.html for details.
        Options are:
        - None (or 'default', 'dp', 'dynamic-programming'): use the default ``DynamicProgramming`` optimizer
        - user-provided ``PathOptimizer`` instance
    :param optimizer_kwargs: dict, optional
        Additional keyword arguments to pass to the optimizer. For the default ``DynamicProgramming`` optimizer,
        you can specify ``minimize``, ``search_outer``, and ``cost_cap``. Where ``minimize`` can be
        - 'write' (default) total amount of data written to memory
        - 'flops' total number of floating point operations
        - 'size' maximum size of any intermediate tensor

    Returns
    -------
    path : Sequence[tuple[int]]
        Optimal contraction path as a sequence of tuples specifying which pair of tensors to contract at each step.
        The path is in terms of positions in current list of tensors, which is shrinking at each step.
    path_info : opt_einsum.contract.PathInfo
         Detailed information about the contraction path, including shapes and memory usage of intermediate tensors.
    """
    _check_interleaved(tn_to_contract)
    unroll = _validate_and_resolve_unroll(*tn_to_contract, unroll=unroll)

    # Both _log_input_mem_size and _get_contraction_path_cached are
    # @lru_cache'd, so all keyword arguments must be hashable. The
    # documented form names=['A', 'B', ...] is a list — normalise to tuple.
    if isinstance(names, list):
        names = tuple(names)
    if isinstance(kwargs.get("optimizer_kwargs"), dict):
        kwargs["optimizer_kwargs"] = tuple(sorted(kwargs["optimizer_kwargs"].items()))

    # TODO how to report block-sparse memory footprint & shape
    #      Here, we pass shape of the underlying 1D data array
    _log_input_mem_size(tuple(tuple(t._data.shape) for t in tn_to_contract[:-1][0::2]),names=names,who=who,**kwargs)

    if unroll:
        # Per-combo dim along each unrolled axis = total D of the
        # representative (largest) slice. The cost model sees this dim
        # in place of the full leg, so the path it picks reflects the
        # work actually done inside one iteration of the unroll loop.
        unroll_dims = {
            label: max(sum(sl.D) for sl in sliced_legs)
            for label, sliced_legs in unroll.items()
        }
    else:
        unroll_dims = None

    expr, shapes = _preprocess_interleaved_to_expr_and_shapes(
        *tn_to_contract, dim_overrides=unroll_dims
    )

    # TODO only shapes are used in performance model for contraction path search
    #      This is works straightforwardly for block-sparse, as shapes of t.to_dense()
    #      Better alternatives ?
    t0= time.perf_counter()
    res= _get_contraction_path_cached(
        expr, shapes, names=names, who=who, **kwargs
    )
    t1= time.perf_counter()
    log.info(f"{who} contraction path search"
             + (f" (unroll dims {unroll_dims})" if unroll_dims else "")
             + f" took {t1-t0} [s]")
    return res


@lru_cache(maxsize=128)
def _get_contraction_path_cached(
    expr, shapes, names=None, who=None, optimizer=None, optimizer_kwargs=(), **kwargs
):
    r"""Cachable function finding optimal contraction path for tensor network contraction
    specified in default einsum format with shapes only. All arguments must be hashable (lru_cache).

    :param expr: input to einsum in default format
    :param shapes: shapes of tensors to be contracted; last entry is the output shape.
                   Unrolled axes are encoded directly as the per-combo slice dim.
    :param names: string labels for tensors used for more readable logging. The order of
                  names has to follow order of tensors as they appear in ``tn_to_contract``
    :param who: string id for logging identifying this optimal contraction path search
    :param optimizer_kwargs: tuple of ``(key, value)`` items with kwargs for the optimizer
                             to be created; overlaid on the built-in defaults (caller values win)
    """
    if names and len(names) != len(shapes) - 1:
        raise YastnError(f"names should label all {len(shapes) - 1} tensors; got {len(names)} names.")

    default_optimizer_kwargs = {'dp': {'minimize': 'write', 'search_outer': False, 'cost_cap': True}}
    if optimizer in [None, "default", "dp", "dynamic-programming"]:
        # Merge caller-supplied kwargs over the defaults; optimizer_kwargs wins on conflicts.
        dp_kwargs = {**default_optimizer_kwargs.get("dp", {}), **dict(optimizer_kwargs)}
        optimizer = oe.DynamicProgramming(**dp_kwargs)

    # Optimizers of opt_einsum do not support dimension 0 (leg without charges): the naive cost would be 0.
    in_shapes = tuple(tuple(max(D, 1) for D in shape) for shape in shapes[:-1])
    path = kwargs.pop("path", None)
    kwargs.pop("shapes", False)
    if not path:
        path, path_info = oe.contract_path(
            expr, *in_shapes, optimize=optimizer, shapes=True, **kwargs
        )  # ,use_blas=)

    path_info, mem_list = _get_contraction_path_info(
        path, expr, *in_shapes, names=names, shapes=True
    )
    # Concise summary at INFO; full PathInfo table only at DEBUG (opt-in via
    # raising this module's logger to DEBUG, e.g. --log_oe_path).
    # opt_cost is the path's total FLOP estimate; peak-mem is only its largest
    # intermediate. The two can disagree by orders of magnitude, so a contraction
    # that looks cheap by peak-mem may still dominate the runtime.
    _cost = getattr(path_info, "opt_cost", None)
    log.info(f"{who} optimizer {optimizer} peak-mem {max(mem_list):4.3e}"
             + (f" opt-cost {_cost:4.3e}" if _cost is not None else ""))
    if log.isEnabledFor(logging.DEBUG):
        log.debug(
            f"{who} optimizer {optimizer}"
            + f"\n{path}\n{path_info}\npeak-mem {max(mem_list):4.3e} mem {[f'{x:4.3e}' for x in mem_list]}"
        )
    return path, path_info


def _get_contraction_path_info(path, *operands, **kwargs):
    r"""opt_einsum contraction path reporting function extended
    to use user-supplied tensor labels ``names`` for description of individual operations.

    :param names: string labels for tensors used for more readable logging. The order of
                  names has to follow the order of tensors as they appear in ``operands``
    """
    names = kwargs.pop("names", None)

    unknown_kwargs = set(kwargs) - _VALID_CONTRACT_KWARGS
    if len(unknown_kwargs):
        raise TypeError(
            "einsum_path: Did not understand the following kwargs: {}".format(
                unknown_kwargs
            )
        )

    shapes = kwargs.pop("shapes", False)
    use_blas = kwargs.pop("use_blas", True)

    # The expression is explicit; see _preprocess_interleaved_to_expr_and_shapes
    input_subscripts, output_subscript = operands[0].split("->")
    operands = operands[1:]

    # Build a few useful list and sets
    input_list = input_subscripts.split(",")
    if names:
        inputs_to_names = list(names)
    input_sets = [set(x) for x in input_list]
    if shapes:
        input_shps = operands
    else:
        input_shps = [x.shape for x in operands]
    output_set = set(output_subscript)
    indices = set(input_subscripts.replace(",", ""))

    # Get length of each unique dimension and ensure all dimensions are correct
    size_dict = {}
    for tnum, term in enumerate(input_list):
        sh = input_shps[tnum]

        if len(sh) != len(term):
            raise ValueError(
                "Einstein sum subscript '{}' does not contain the "
                "correct number of indices for operand {}.".format(
                    input_list[tnum], tnum
                )
            )
        for cnum, char in enumerate(term):
            dim = int(sh[cnum])

            if char in size_dict:
                # For broadcasting cases we always want the largest dim size
                if size_dict[char] == 1:
                    size_dict[char] = dim
                elif dim not in (1, size_dict[char]):
                    raise ValueError(
                        "Size of label '{}' for operand {} ({}) does not match previous "
                        "terms ({}).".format(char, tnum, size_dict[char], dim)
                    )
            else:
                size_dict[char] = dim

    # Compute size of each input array plus the output array
    size_list = [
        oe.helpers.compute_size_by_dict(term, size_dict)
        for term in input_list + [output_subscript]
    ]

    num_ops = len(input_list)

    # Compute naive cost
    # This isnt quite right, need to look into exactly how einsum does this
    # indices_in_input = input_subscripts.replace(',', '')

    inner_product = (sum(len(x) for x in input_sets) - len(indices)) > 0
    naive_cost = oe.helpers.flop_count(indices, inner_product, num_ops, size_dict)

    cost_list = []
    scale_list = []
    size_list = [] # sizes of outputs
    contraction_list = []
    mem_list= []

    # Build contraction tuple (positions, gemm, einsum_str, remaining)
    for cnum, contract_inds in enumerate(path):
        # Make sure we remove inds from right to left
        contract_inds = tuple(sorted(list(contract_inds), reverse=True))

        try:
            contract_tuple = oe.helpers.find_contraction(
                contract_inds, input_sets, output_set
            )
        except TypeError:
            # inputt_sets have to be frozenset sets for v3.4.0
            contract_tuple = oe.helpers.find_contraction(
                contract_inds, [frozenset(s) for s in input_sets], output_set
            )
        out_inds, input_sets, idx_removed, idx_contract = contract_tuple

        # Compute cost, scale, and size
        cost = oe.helpers.flop_count(
            idx_contract, idx_removed, len(contract_inds), size_dict
        )
        cost_list.append(cost)
        scale_list.append(len(idx_contract))
        size_list.append(oe.helpers.compute_size_by_dict(out_inds, size_dict))

        tmp_inputs = [input_list.pop(x) for x in contract_inds]
        if names:
            tmp_inds_to_names = [inputs_to_names.pop(x) for x in contract_inds]
        # make list
        input_shps= list(input_shps) if type(input_shps)==tuple else input_shps
        tmp_shapes = [input_shps.pop(x) for x in contract_inds]

        if use_blas:
            do_blas = oe.blas.can_blas(tmp_inputs, out_inds, idx_removed, tmp_shapes)
        else:
            do_blas = False

        # Last contraction
        if (cnum - len(path)) == -1:
            idx_result = output_subscript
        else:
            # use tensordot order to minimize transpositions
            all_input_inds = "".join(tmp_inputs)
            idx_result = "".join(sorted(out_inds, key=all_input_inds.find))

        shp_result = oe.parser.find_output_shape(tmp_inputs, tmp_shapes, idx_result)

        input_list.append(idx_result)
        if names:
            inputs_to_names.append(f"_TMP_{cnum}")
        input_shps.append(np.asarray(shp_result))

        # sum the currently contracted ops and remaining ops
        # Here, all shapes have to by np.ndarray
        mem_list.append(sum([x.prod() if hasattr(x,'prod') else np.asarray(x).prod() for x in tmp_shapes+input_shps]))

        einsum_str= ",".join(tmp_inputs) + "->" + idx_result
        if names:
            einsum_str = ",".join(tmp_inds_to_names) + "->" + inputs_to_names[-1]

        # for large expressions saving the remaining terms at each step can
        # incur a large memory footprint - and also be messy to print
        if len(input_list) <= 20:
            remaining = tuple(input_list)
        else:
            remaining = None

        contraction = (contract_inds, idx_removed, einsum_str, remaining, do_blas)
        contraction_list.append(contraction)

    opt_cost = sum(cost_list)

    # TODO associate input_subscripts with names
    path_print = PathInfo(
        contraction_list,
        input_subscripts,
        output_subscript,
        indices,
        path,
        scale_list,
        naive_cost,
        opt_cost,
        size_list,
        size_dict,
    )

    return path_print, mem_list


def contract_with_unroll(*args, unroll=None, optimize=None, swap=None, charge_swap=None, checkpoint_loop=False,
                         optimizer=None, optimizer_kwargs=None, memory_limit=None, names=None, who=None,
                         devices=None, mp_workers_per_device=0, distributed=False, distributed_group=None,
                         per_combo_path=False, combo_path_kwargs=None, oom_retry=None, alloc_conf=None,
                         verbosity=None) -> Tensor:
    r"""
    Extension of opt_einsum's contract allowing for index unrolling
    and use of checkpointing over unrolled loop.

    Parameters
    ----------
    args:
        Input to einsum in interleaved format. Explicit index labeling of output is required.

    unroll: Mapping[Hashable, Sequence[SlicedLeg] | int] | None
        Indices to unroll. An integer gives the maximal size of a slice.
        Otherwise, slices have to cover the leg exactly once. Fused legs are not supported.

    optimize: Sequence[tuple[int, int]] | None
        Contraction path. If omitted, it is computed via :func:`get_contraction_path` for the same ``unroll``,
        and with ``optimizer``, ``optimizer_kwargs``, ``memory_limit``, ``names``, and ``who``.

    swap: Sequence[tuple[Hashable, Hashable]] | None
        Pairs of labels of legs where swap gate is applied, as in :meth:`yastn.ncon`.

    charge_swap: Sequence[tuple[Hashable, Sequence[int]]] | None
        Sequence of pairs ``(label, charge)``: a swap gate between the leg ``label`` and a one-dimensional leg
        of fixed ``charge``, as in :meth:`yastn.ncon`. Applied to the input tensors before the path search and
        any unrolling, which it commutes with.

    checkpoint_loop: bool
        If True, each unrolled loop iteration is wrapped in :func:`torch.utils.checkpoint.checkpoint`,
        avoiding storage of masking and ncon intermediates across all iterations simultaneously.

    optimizer, optimizer_kwargs, memory_limit, names, who:
        Arguments of the path search; see :func:`get_contraction_path`. Not used if ``optimize`` is provided.

    devices: str | Sequence[str] | None
        Devices to distribute the unrolled loop across. More than one device requires ``mp_workers_per_device >= 1``.
        The default is None, which keeps the device of the tensors.

    mp_workers_per_device: int
        Number of worker processes per device.

    distributed: bool
        If True, dispatch the unrolled-combo sum across an already-initialised ``torch.distributed`` process group
        (SPMD, one rank per GPU, scales across nodes via NCCL). Every rank must reach this call with a structurally
        identical copy of the inputs. Requires a dict ``unroll`` and a torch backend;
        ``devices``/``mp_workers_per_device`` are ignored. See :mod:`._oe_blocksparse_dist`.
        A single-rank group falls back to serial.

    distributed_group:
        Selects a non-default process group for ``distributed=True``.

    per_combo_path: bool
        If True, search for a contraction path separately for each combination of slices.

    combo_path_kwargs: dict | None
        Arguments of the path search for ``per_combo_path=True``:
        ``optimizer``, ``optimizer_kwargs``, ``memory_limit``, ``names``, ``who``.

    oom_retry: bool | None
        If True (torch/CUDA backends), retry a contraction once after an out-of-memory error.
        The default is None, which follows env variable ``YASTN_OE_OOM_RETRY``.

    alloc_conf: str | None
        Allocator settings of the worker processes. The default is None, which follows env variable ``YASTN_OE_ALLOC_CONF``.

    verbosity:
        Accepted, but has no effect.

    Returns
    -------
    yastn.Tensor
    """
    _check_interleaved(args, swap)
    if charge_swap:
        args = list(args)
        ts, inds = args[0: 2 * (len(args) // 2): 2], args[1: 2 * (len(args) // 2): 2]
        _apply_charge_swaps_(ts, inds, charge_swap)
        args[0: 2 * (len(args) // 2): 2] = ts
        args = tuple(args)
    unroll = _validate_and_resolve_unroll(*args, unroll=unroll)

    if optimize is None:
        optimize, _ = get_contraction_path(*args, unroll=unroll, names=names, who=who, optimizer=optimizer,
                                           optimizer_kwargs=optimizer_kwargs or {}, memory_limit=memory_limit)

    if unroll is None:
        tensors_orig = args[0: 2 * (len(args) // 2): 2]
        original_device = tensors_orig[0].device if tensors_orig else None
        target_dev = None
        if devices:
            devs = devices if isinstance(devices, (list, tuple)) else [devices]
            devs = [str(d) for d in devs]
            if devs and devs[0] != str(original_device):
                target_dev = devs[0]
        if target_dev is not None:
            new_args = list(args)
            for i in range(0, 2 * (len(args) // 2), 2):
                new_args[i] = new_args[i].to(target_dev)
            args = tuple(new_args)
        ts, inds, order, ncon_swap = _convert_path_to_ncon_args(
            *args, swap=swap, optimize=optimize)
        do = lambda x: ncon(x, inds, order=order, swap=ncon_swap)
        return _checkpointed_call(ts, do) if checkpoint_loop else do(ts)

    # block-sparse sliced unrolling: unroll is {label: [SlicedLeg, ...]}
    # A slice cuts a single leg of a tensor. For a diagonal tensor, apply_mask cuts both of them, so it has
    # to be turned into a matrix, unless slices contain whole charge sectors only.
    # If all tensors are diagonal, it is always done, as diagonal partial results are not supported.
    all_diag = all(t.isdiag for t in args[:-1:2])
    args = list(args)
    for i in range(0, len(args) - 1, 2):
        if all_diag or (args[i].isdiag and any(_cuts_sectors(unroll[u], args[i].get_legs(ax))
                                               for ax, u in enumerate(args[i + 1]) if u in unroll)):
            args[i] = args[i].diag()
    result = _contract_with_sliced_unroll(*args, unroll=unroll, optimize=optimize,
                                          checkpoint_loop=checkpoint_loop, swap=swap,
                                          devices=devices, mp_workers_per_device=mp_workers_per_device,
                                          distributed=distributed, distributed_group=distributed_group,
                                          per_combo_path=per_combo_path, combo_path_kwargs=combo_path_kwargs,
                                          oom_retry=oom_retry, alloc_conf=alloc_conf)
    # product of diagonal tensors is diagonal, as without unrolling
    return result.diag() if all_diag and result.ndim == 2 and not result.isdiag else result
