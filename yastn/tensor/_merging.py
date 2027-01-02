# Copyright 2024 The YASTN Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
r""" Support for merging blocks in yastn.Tensor """
from __future__ import annotations

import os
import warnings
from functools import lru_cache
from math import prod
from itertools import groupby, product
from operator import itemgetter
from typing import NamedTuple, TYPE_CHECKING

import numpy as np
from .._profile import nsys_profile
from .._cache_registry import register_cache
from ..sym import sym_SU2, sym_SU2xU1

from ._auxiliary import _struct, _flatten, _clear_axes, _unpack_legs, get_blocks, _product_indices
from ._auxiliary import find_matching_indices, find_matching_block_keys, get_trimmed_struct, convert_to_tuples_and_slices
from ._legbasic import LegBasic
from ._tests import _test_axes_all
from ._yastnerror import YastnError

if TYPE_CHECKING:
    from . import Tensor

__all__ = ['set_num_threads_cpp', 'get_num_threads_cpp', 'fuse_legs', 'unfuse_legs', 'fuse_meta_to_hard', '_Fusion']

# Streamed fuse/unfuse trades intermediate buffers for block-wise composition,
# which can severely increase runtime. Keep it disabled in normal execution;
# dedicated tests explicitly enable it to retain numerical coverage.
_USE_STREAMED_NONABELIAN_FUSION = False
_NONABELIAN_FUSION_MIN_SIZE = 1 << 20

# Limit streamed transpose composition to small inputs. This element-count
# heuristic bounds its use until a workload-based cost model is available.
_RECOUPLE_SEQUENCE_MAX_SIZE = 1 << 20


class _LegSlices(NamedTuple):
    r"""Immutable structure describing how to decompose a leg."""
    t: tuple = ()  # list of effective charges
    D: tuple = ()  # list of their bond dimensions
    dec: tuple = ()  # and their decompositions


class _DecRecord(NamedTuple):
    r"""A single record in ``_LegSlices.dec[i]``."""
    t: tuple = ()  # charge
    Dslc: tuple = (None, None)  # slice
    Dprod: int = 0  # size of slice, equal to product of Drsh
    Drsh: tuple = ()  # original shape of fused dims in a block
    channel: tuple = ()  # internal fusion path (non-Abelian product)


class _Fusion(NamedTuple):
    r"""
    Information identifying the structure of hard fusion

    tree gives linearized structure of the fusion tree.
    E.g., tree = (6, 4, 1, 2, 1, 1, 1, 2, 1, 1) means that 6 original legs are fused
    followed by information about the number of legs constituting each sub-branch,
    where 1 corresponds to original legs.
    The above example represents the fusion of ((o, (o, o), o), (o, o))
    op gives the type of fusion:
    'p' product of spaces, 's' direct sum, 'o' original space with no internal structure.

    Charges t and dimensions D are given for fused spaces only.
    Their indexing is shifted by one compared to tree, op, s.
    For the top level, charges and dimensions follow from existing blocks.
    """
    tree: tuple = (1,)  # order of fusions
    op: str = 'o'  # type of node; 'o' original; 'p' product; 's' sum  len(node) = len(tree)
    legs: tuple = () # fused legs; len(legs) = len(tree) - 1

    def conj(self):
        legs_conj = tuple(leg.conj() for leg in self.legs)
        return self._replace(legs=legs_conj)

    def is_fused(self):
        return self.tree[0] > 1

    def to_dict(self):
        r""" Serializes _Fusion to dictionary. """
        return {'type': type(self).__name__,
                'dict_ver': 1,
                'tree': self.tree,
                'op': self.op,
                'legs': tuple(leg.to_dict() for leg in self.legs)}

    @classmethod
    def from_dict(cls, d):
        r""" De-serializes _Fusion from the dictionary ``d``. """
        if 'dict_ver' not in d:
            legs = tuple(LegBasic(s=s, t=t, D=D) for s, t, D in zip(d['s'][1:], d['t'], d['D']))
            return cls(tree=d['tree'], op=d['op'], legs=legs)
        if d['dict_ver'] == 1:
            if cls.__name__ != d['type']:
                raise YastnError(f"{cls.__name__} does not match d['type'] == {d['type']}")
            return cls(tree=d['tree'], op=d['op'], legs=tuple(LegBasic.from_dict(x) for x in d['legs']))
        raise YastnError(f"_Fusion.to_dict with dict_ver = {d['dict_ver']} not supported")

    def is_consistent(self):
        assert isinstance(self, _Fusion)
        assert isinstance(self.tree, tuple)
        assert isinstance(self.op, str)
        assert isinstance(self.legs, tuple)
        assert len(self.tree) == len(self.op)
        assert len(self.tree) == len(self.legs) + 1
        assert all(isinstance(x, int) for x in self.tree)
        assert all(y in ('p', 's') if x > 1 else y == 'o' for x, y in zip(self.tree, self.op))
        assert all(isinstance(x, LegBasic) for x in self.legs)
        assert all(x.is_consistent() for x in self.legs)
        return True


#  =========== fuse legs ======================


def fuse_legs(a, axes, mode=None) -> 'Tensor':
    r"""
    Fuse groups of legs into effective legs, reducing the rank of the tensor.

    .. note::
        Fusion can be reverted back by :meth:`yastn.Tensor.unfuse_legs`

    First, the legs are permuted into desired order. Then, selected groups of consecutive legs
    are fused. The desired order of the legs is given by a tuple ``axes``
    of leg indices where the groups of legs to be fused are denoted by inner tuples ::

        axes=(0,1,(2,3,4),5)  keep leg order, fuse legs (2,3,4) into new leg
        ->   (0,1, 2,     3)
            __              __
        0--|  |--3      0--|  |--3<-5
        1--|  |--4  =>  1--|__|
        2--|__|--5          |
                            2<-(2,3,4)


        axes=(2,(3,1),4,(7,6),5,0)  permute indices, then fuse legs (3,1) into new leg
        ->   (0, 1,   2, 3,   4,5)  and legs (7,6) into another new leg
            __                   __
        0--|  |--4        0->5--|  |--2<-4
        1--|  |--5 =>           |  |--4<-5
        2--|  |--6        2->0--|  |--3<-(7,6)
        3--|__|--7    (3,1)->1--|__|


    Two types of fusion are supported: `meta` and `hard`:

        * ``'hard'`` changes both the structure and data by aggregating smaller blocks into larger ones. Such fusion allows to balance number of non-zero blocks and typical block size.

        * ``'meta'`` performs the fusion only at the level of syntax, where it operates as a tensor with lower rank. Tensor structure and data (blocks) are not affected - apart from a transpose that may be needed for consistency.

    It is possible to use both `meta` and `hard` fusion of legs on the same tensor.
    Applying hard fusion on tensor turns all previous meta fused legs into hard fused
    ones.

    Parameters
    ----------
    axes: Sequence[int | Sequence[int]]
        tuple of leg indices. Groups of legs to be fused together are accumulated within inner tuples.

    mode: str
        can select ``'hard'`` or ``'meta'`` fusion. If ``None``, uses ``default_fusion``
        from tensor's :doc:`configuration </tensor/configuration>`.
        Configuration option ``force_fusion`` can be used to override ``mode`` (introduced for debugging purposes).
    """
    if a.isdiag:
        raise YastnError('Cannot fuse legs of a diagonal tensor.')
    if mode is None:
        mode = a.config.default_fusion
    if a.config.force_fusion is not None:
        mode = a.config.force_fusion

    order = tuple(_flatten(axes))
    _test_axes_all(a, order)
    axes = tuple(_clear_axes(*axes))
    if any(len(x) == 0 for x in axes):
        raise YastnError(f'Empty axis in {axes=}. To add a new dim-1 leg, use add_leg().')

    if mode == 'meta':
        mfs = []
        for group in axes:
            if len(group) == 1:
                mfs.append(a.mfs[group[0]])
            else:
                new_mf = [sum(a.mfs[ii][0] for ii in group)]
                for ii in group:
                    new_mf.extend(a.mfs[ii])
                mfs.append(tuple(new_mf))
        c = a.transpose(axes=order)
        c.mfs = tuple(mfs)
        return c
    if mode == 'hard':
        c = fuse_meta_to_hard(a)
        return _fuse_legs_hard(c, axes, order)
    raise YastnError('mode not in (`meta`, `hard`). Mode can be specified in config file.')


def _fuse_legs_hard(a, axes, order):
    r"""
    Perform hard fusion for the specified native legs.

    The transpose mapping is accounted for in this routine.
    """
    order = tuple(a.trans[ax] for ax in order)
    axes = tuple(tuple(a.trans[ax] for ax in group) for group in axes)
    if (not getattr(a.config.sym, 'IS_ABELIAN', True)
            and (sum(len(group) > 1 for group in axes) > 1
                 or any(len(group) > 1 and group != tuple(range(len(group))) for group in axes))
            and all(group for group in axes)):
        return _fuse_disjoint_nonabelian_groups(a, axes)
    if (not getattr(a.config.sym, 'IS_ABELIAN', True) and _has_nontrivial_irreps(a)
            and order != tuple(range(a.ndim_n))):
        group_sizes = tuple(map(len, axes))
        a = (_apply_s3_transpose(a, order) if order in _s3_orders(a.ndim_n)
             else _apply_fusion_tree_transpose(a, order))
        starts = np.cumsum((0,) + group_sizes)
        axes = tuple(tuple(range(starts[n], starts[n + 1]))
                     for n in range(len(group_sizes)))
        order = tuple(range(a.ndim_n))
    meta_mrg, size, struct_new, legs_old = _meta_fuse_hard(a.config.sym, a.struct, axes)
    from ._nonabelian import fusion_transpose_and_merge
    data = fusion_transpose_and_merge(a.config, a._data, a.struct, struct_new,
                                      axes, order, meta_mrg, size)

    mfs = ((1,),) * len(struct_new.legs)
    hfs = []
    for axs, legs in zip(axes, legs_old):
        hfs_axs = tuple(a.hfs[ax] for ax in axs)
        legs_basic = tuple(leg.basic() for leg in legs)
        hfs.append(_combine_hfs_prod(hfs_axs, legs_basic))
    out = a._replace(mfs=mfs, hfs=hfs, struct=struct_new, data=data, trans=None)
    return out


def _fuse_disjoint_nonabelian_groups(a, axes):
    """Build sibling hard-fusion subtrees one at a time by default.

    A canonical left-associated flat channel can expose only one requested
    subtree at a time.  Sequentially moving every group to the prefix and
    hard-fusing it stores that subtree's outgoing irrep in its effective leg,
    so no channel information is discarded when the next group is built.
    The experimental composed path plans these without intermediate data.
    """
    fused_kernel = (_USE_STREAMED_NONABELIAN_FUSION
                    and getattr(a.config.backend, 'recouple_and_merge', None) is not None
                    and a.size >= _NONABELIAN_FUSION_MIN_SIZE)
    if sum(len(group) > 1 for group in axes) == 1 and fused_kernel:
        return _fuse_single_nonabelian_group(a, axes)
    if fused_kernel and getattr(a.config.backend, 'recouple_and_fuse', None) is not None:
        result = _fuse_nonabelian_groups_streamed(a, axes)
        if result is not None:
            return result
    a = a._replace(trans=tuple(range(a.ndim_n)))
    tokens = [frozenset((i,)) for i in range(a.ndim_n)]
    desired = [frozenset(group) for group in axes]
    last_group = max(i for i, group in enumerate(axes) if len(group) > 1)
    for group_index, (ordered_group, group) in enumerate(zip(axes, desired)):
        if len(group) < 2:
            continue
        positions = [i for i, token in enumerate(tokens) if token <= group]
        if frozenset().union(*(tokens[i] for i in positions)) != group:
            raise YastnError("Overlapping or inconsistent non-Abelian fusion groups.")
        # The order within each group fixes its CG basis and signature.
        # Membership alone would silently replace (1, 0) with (0, 1).
        positions.sort(key=lambda i: min(ordered_group.index(leaf) for leaf in tokens[i]))
        permutation = tuple(positions + [i for i in range(len(tokens)) if i not in positions])
        if fused_kernel:
            k = len(positions)
            one_group = (tuple(positions),) + tuple((i,) for i in permutation[k:])
            tokens = [group] + [tokens[i] for i in permutation[k:]]
            if group_index == last_group:
                final_order = tuple(tokens.index(wanted) for wanted in desired)
                one_group = tuple(one_group[i] for i in final_order)
                tokens = [tokens[i] for i in final_order]
            a = _fuse_single_nonabelian_group(a, one_group)
            continue
        if permutation != tuple(range(len(tokens))):
            a = _apply_fusion_tree_transpose(a, permutation)
            tokens = [tokens[i] for i in permutation]
        k = len(positions)
        one_group = (tuple(range(k)),) + tuple((i,) for i in range(k, len(tokens)))
        a = _fuse_legs_hard(a, one_group, tuple(range(len(tokens))))
        tokens = [group] + tokens[k:]

    final_order = tuple(tokens.index(group) for group in desired)
    if final_order != tuple(range(len(tokens))):
        a = _apply_fusion_tree_transpose(a, final_order)
    return a


def _fuse_nonabelian_groups_streamed(a, axes):
    """Plan several prefix merges and execute their adjoint with source views."""
    from ._nonabelian import fusion_weights
    from ..backend._recoupling import adjoint_recoupling_steps
    struct, hfs, steps = a.struct, a.hfs, []
    tokens = [frozenset((i,)) for i in range(a.ndim_n)]
    desired = [frozenset(group) for group in axes]
    for ordered_group, group in zip(axes, desired):
        if len(group) < 2:
            continue
        positions = [i for i, token in enumerate(tokens) if token <= group]
        positions.sort(key=lambda i: min(ordered_group.index(leaf) for leaf in tokens[i]))
        permutation = tuple(positions + [i for i in range(len(tokens)) if i not in positions])
        if permutation != tuple(range(len(tokens))):
            plans = _meta_fusion_tree_transpose(a.config.sym, struct, permutation)
            steps.extend(('recouple', plan[1], plan[2]) for plan in plans)
            struct = plans[-1][0]
            hfs = tuple(hfs[i] for i in permutation)
        k = len(positions)
        prefix = (tuple(range(k)),) + tuple((i,) for i in range(k, len(tokens)))
        meta, _, fused, legs_old = _meta_fuse_hard(a.config.sym, struct, prefix)
        weights, lengths = fusion_weights(a.config.sym, struct, fused, prefix, meta)
        source_weights, start = {}, 0
        for weight, length in zip(weights, lengths):
            source_weights[start] = float(weight)
            start += int(length)
        # Transpose the merge, retaining its weights (not reciprocal weights).
        records = tuple((source.start, destination.start, merged_shape, old_shape,
                         tuple(sl.start for sl in subslices), source_weights[source.start])
                        for destination, merged_shape, source, old_shape, subslices, _ in meta)
        steps.append(('unmerge', k, records))
        hfs = tuple(_combine_hfs_prod(tuple(hfs[i] for i in axs),
                                      tuple(leg.basic() for leg in legs))
                    for axs, legs in zip(prefix, legs_old))
        struct = fused
        tokens = [group] + [tokens[i] for i in permutation[k:]]
    final_order = tuple(tokens.index(group) for group in desired)
    if final_order != tuple(range(len(tokens))):
        plans = _meta_fusion_tree_transpose(a.config.sym, struct, final_order)
        steps.extend(('recouple', plan[1], plan[2]) for plan in plans)
        struct = plans[-1][0]
        hfs = tuple(hfs[i] for i in final_order)
    adjoint = []
    for kind, parameter, records in reversed(steps):
        if kind == 'recouple':
            parameter, records = adjoint_recoupling_steps(((parameter, records),))[0]
        adjoint.append((kind, parameter, records))
    blocks = get_blocks(a.config.sym, a.struct)
    inputs = tuple((int(start), tuple(map(int, shape))) for (start, _), shape in zip(blocks.slc, blocks.D))
    size = get_blocks(a.config.sym, struct).size
    data = a.config.backend.recouple_and_fuse(a._data, tuple(adjoint), inputs, size)
    if data is None:
        return None
    return a._replace(struct=struct, data=data, trans=None, hfs=hfs, mfs=((1,),) * len(axes))


def _fuse_single_nonabelian_group(a, axes):
    """Plan the prefix fusion and both permutations before allocating data.

    In particular, append_vec_br fuses (2, (0, 3), 1). Materializing its
    prefix permutation, merge, and final permutation separately keeps three
    full buffers alive because the caller still owns the original tensor.
    """
    from ._nonabelian import fusion_weights
    group = next(group for group in axes if len(group) > 1)
    order = group + tuple(i for i in range(a.ndim_n) if i not in group)
    before = (_meta_fusion_tree_transpose(a.config.sym, a.struct, order)
              if order != tuple(range(a.ndim_n)) else ())
    struct = before[-1][0] if before else a.struct
    prefix = (tuple(range(len(group))),) + tuple((i,) for i in range(len(group), a.ndim_n))
    meta, size, fused, legs_old = _meta_fuse_hard(a.config.sym, struct, prefix)
    weights, lengths = fusion_weights(a.config.sym, struct, fused, prefix, meta)
    hfs_old = tuple(a.hfs[i] for i in order)
    hfs = tuple(_combine_hfs_prod(tuple(hfs_old[i] for i in axs),
                                  tuple(leg.basic() for leg in legs))
                for axs, legs in zip(prefix, legs_old))
    tokens = [frozenset(group)] + [frozenset((i,)) for i in order[len(group):]]
    final_order = tuple(tokens.index(frozenset(axs)) for axs in axes)
    after = (_meta_fusion_tree_transpose(a.config.sym, fused, final_order)
             if final_order != tuple(range(len(axes))) else ())
    if after:
        fused, size = after[-1][0], after[-1][3]
    data = a.config.backend.recouple_and_merge(
        a._data, tuple((plan[1], plan[2]) for plan in before), meta,
        tuple((plan[1], plan[2]) for plan in after), size, tuple(weights), tuple(lengths))
    return a._replace(struct=fused, data=data, trans=None, mfs=((1,),) * len(axes),
                      hfs=tuple(hfs[i] for i in final_order))


def _has_nontrivial_irreps(a):
    """Whether any leg carries a representation with a magnetic multiplet."""
    return any(a.config.sym.irrep_dimension(t) > 1
               for leg in a.struct.legs for t in leg.t)


def _s3_orders(ndim):
    """Permutations of the first up-to-three leaves, leaving the tail fixed."""
    tail = tuple(range(3, ndim))
    if ndim == 2:
        return ((0, 1), (1, 0))
    return tuple(head + tail for head in
                 ((0, 1, 2), (1, 0, 2), (1, 2, 0),
                  (2, 0, 1), (0, 2, 1), (2, 1, 0)))


def _apply_s3_transpose(a, order):
    """Apply a permutation of the first three leaves, folding R phases into F."""
    head = tuple(order[:3])
    if head in ((1, 0), (1, 0, 2)):
        return _swap_adjacent_fusion_leaves(a, 0)
    if head in ((0, 2, 1), (2, 1, 0)):
        return _apply_recoupling(a, *_meta_s3_rf(a.config.sym, a.struct, order))
    cyclic = (1, 2, 0) + tuple(range(3, a.ndim_n))
    if head == (2, 0, 1):
        a = _f_move_12_to_23_and_transpose(a, cyclic)
    if head in ((1, 2, 0), (2, 0, 1)):
        a = _f_move_12_to_23_and_transpose(a, cyclic)
    return a


@register_cache(key='fusion_tree_s3_rf')
@lru_cache(maxsize=128)
def _meta_s3_rf(sym, struct, order):
    """Fold the one-to-one R block map into the input or output of the F move."""
    cyclic = (1, 2, 0) + tuple(range(3, len(order)))
    if order[0] == 0:  # R followed by F: read the original source with its phase.
        middle, _, r_meta, _ = _meta_swap_adjacent_fusion_leaves(sym, struct, 0)
        final, _, f_meta, size = _meta_f_move_12_to_23(sym, middle, cyclic)
        sources = {dst: (src, shape, phase) for dst, src, shape, phase in r_meta}
        combined = []
        for dst, mid, _, weight in f_meta:
            src, shape, phase = sources[mid]
            combined.append((dst, src, shape, phase * weight))
    else:  # F followed by R: write to the final destination with its phase.
        middle, _, f_meta, _ = _meta_f_move_12_to_23(sym, struct, cyclic)
        final, _, r_meta, size = _meta_swap_adjacent_fusion_leaves(sym, middle, 0)
        destinations = {src: (dst, phase) for dst, src, _, phase in r_meta}
        combined = []
        for mid, src, shape, weight in f_meta:
            dst, phase = destinations[mid]
            combined.append((dst, src, shape, weight * phase))
    return final, order, tuple(combined), size


def _apply_fusion_tree_transpose(a, order):
    """Permute arbitrary leaves of a canonical fusion tree using F/R moves."""
    order = tuple(order)
    if order == tuple(range(a.ndim_n)):
        return a
    plans = _meta_fusion_tree_transpose(a.config.sym, a.struct, order)
    if len(plans) > 1 and a.size < _RECOUPLE_SEQUENCE_MAX_SIZE:
        steps = tuple((plan[1], plan[2]) for plan in plans)
        data = a.config.backend.recouple_sequence(a._data, steps, plans[-1][3])
        return a._replace(struct=plans[-1][0], data=data,
                          hfs=tuple(a.hfs[i] for i in order),
                          mfs=((1,),) * a.ndim_n, trans=None)
    # Multiple plans mean composition exceeded the work or metadata budget.
    # For large inputs, retain that sequential fallback instead of recomposing
    # the same product block by block in recouple_sequence.
    for plan in plans:
        a = _apply_recoupling(a, *plan)
    return a


@register_cache(key='fusion_tree_transpose')
@lru_cache(maxsize=128)
def _meta_fusion_tree_transpose(sym, struct, order):
    """Compose adjacent swaps when the combined sparse map remains small.

    Only structural coefficients and offsets are cached. The final structure
    is exactly the sequential one, including masked channels and zero blocks.
    Fall back to the original steps if composition would increase element
    work or exceed the bounded metadata construction budget.
    """
    current = list(range(len(order)))
    steps = []
    for destination, leaf in enumerate(order):
        source = current.index(leaf)
        while source > destination:
            plan = _meta_swap_adjacent_fusion_leaves(sym, struct, source - 1)
            steps.append(plan)
            struct = plan[0]
            current[source - 1], current[source] = current[source], current[source - 1]
            source -= 1
    if len(steps) < 2:
        return tuple(steps)
    tables = tuple(step[2] for step in steps)
    total_terms = sum(map(len, tables))
    budget = min(65536, total_terms)
    # Older builds may support only the adjacent-swap planner. Bound native
    # input copies as well as products. Keep the Python path for oversized maps.
    if (_SWAP_THREADS and sym is sym_SU2xU1 and total_terms >= 128
            and max(map(len, tables)) <= 4 * budget
            and (native := _load_swap_native()) is not None and hasattr(native, 'compose')):
        combined = native.compose(tables, budget, _SWAP_THREADS)
    else:
        combined = _compose_swap_metadata_python(tables, budget)
    if combined is None:
        return tuple(steps)
    combined_order = steps[0][1]
    for _, next_order, _, _ in steps[1:]:
        combined_order = tuple(combined_order[i] for i in next_order)
    old_work = sum(prod(record[2]) for step in steps for record in step[2])
    if sum(prod(record[2]) for record in combined) >= old_work:
        return tuple(steps)
    return ((steps[-1][0], combined_order, combined, steps[-1][3]),)


def _compose_swap_metadata_python(tables, budget):
    combined = tables[0]
    for next_meta in tables[1:]:
        incoming = {}
        for destination, source, shape, coefficient in combined:
            incoming.setdefault(destination, []).append((source, shape, coefficient))
        merged, products = {}, 0
        for destination, middle, _, right in next_meta:
            for source, shape, left in incoming.get(middle, ()):
                products += 1
                if products > 4 * budget:
                    return None
                key = (destination, source)
                if key in merged:
                    old_shape, value = merged[key]
                    merged[key] = (old_shape, value + left * right)
                else:
                    merged[key] = (shape, left * right)
                    if len(merged) > budget:
                        return None
        combined = tuple((destination, source, shape, coefficient)
                         for (destination, source), (shape, coefficient) in merged.items()
                         if coefficient != 0.)
    return combined


@register_cache(key='split_channel')
@lru_cache(maxsize=1 << 18)
def _split_channel(channel, nsym):
    return tuple(tuple(channel[n:n + nsym])
                 for n in range(0, len(channel), nsym))


def _adjacent_swap_coefficient(sym, x, left, right, z, y, yp):
    """F^-1 R F depends on six irreps, independently of block multiplicities."""
    if sym.SYM_ID == 'SU2xU1':
        return _adjacent_swap_u1_cached(x, left, right, z, y, yp)
    return _adjacent_swap_coefficient_cached(sym, x, left, right, z, y, yp)


@register_cache(key='adjacent_swap_u1')
@lru_cache(maxsize=4096)
def _adjacent_swap_u1_cached(x, left, right, z, y, yp):
    # Preserve the U1 deltas of both F symbols before sharing numerical
    # coefficients across charge sectors. The middle charge is left+right.
    # This full-charge LRU is independent of the numerical spin LRU below.
    if (y[1] != x[1] + left[1] or yp[1] != x[1] + right[1]
            or z[1] != x[1] + left[1] + right[1]):
        return 0.0
    return _adjacent_swap_coefficient_cached(
        sym_SU2, (x[0],), (left[0],), (right[0],), (z[0],), (y[0],), (yp[0],))


@lru_cache(maxsize=16384)
def _adjacent_swap_coefficient_cached(sym, x, left, right, z, y, yp):
    return sum(sym.f_symbol(x, left, right, z, y, middle)
               * sym.braiding_phase(left, right, middle)
               * sym.f_symbol(x, right, left, z, yp, middle)
               for middle in sym.fusion_outcomes(left, right))


@register_cache(key='oriented_block_charges')
@lru_cache(maxsize=1 << 16)
def _oriented_block_charges(sym, flat_charges, signs):
    """Oriented per-leg charges of one reduced block, indexed by flattened charges.

    Fusion-tree swaps canonicalize the same block charges many times within a
    step (different swap positions and evolving structures), so the result is
    shared through the cache.
    """
    nsym = sym.NSYM
    per_leg = tuple(tuple(flat_charges[i:i + nsym]) for i in range(0, len(flat_charges), nsym))
    return tuple(sym.canonical_charge(t) if s == 1 else sym.conj_charge(t)
                 for t, s in zip(per_leg, signs))


# YASTN_SWAP_THREADS is the original name used in Slurm scripts.
@lru_cache(maxsize=1)
def _load_swap_native():
    try:
        from . import _swap_native
    except (ImportError, OSError):
        return None
    return _swap_native


def _cpp_threads(requested):
    if requested is not None:
        if (isinstance(requested, bool) or not isinstance(requested, (int, np.integer))
                or not 0 <= requested <= 1024):
            raise ValueError("Expected a C++ thread count between 0 and 1024")
        if requested == 0:
            return 0
    native = _load_swap_native()
    if native is None:
        if requested is not None:
            warnings.warn("Native fusion extension unavailable, using Python", RuntimeWarning, stacklevel=3)
        return 0
    if requested is None:
        return 1
    if requested > 1 and not getattr(native, 'openmp', False):
        warnings.warn("Native extension built without OpenMP, using one thread", RuntimeWarning, stacklevel=3)
        return 1
    return int(requested)


def _initial_cpp_threads():
    for key in ("YASTN_CPP_THREADS", "YASTN_SWAP_THREADS"):
        if key in os.environ:
            try:
                return _cpp_threads(int(os.environ[key]))
            except ValueError as exc:
                raise ValueError(f"{key} must be an integer between 0 and 1024") from exc
    return _cpp_threads(None)


_SWAP_THREADS = _initial_cpp_threads()


def set_num_threads_cpp(threads):
    """Set the process-wide SU2xU1 C++ planner thread limit for future cache misses.

    Call before starting workers. Zero selects Python, one selects serial C++,
    and larger values allow OpenMP on large tables. Missing extensions fall back
    to Python. Existing metadata, backend thread pools and BLAS are unchanged.
    """
    global _SWAP_THREADS
    _SWAP_THREADS = _cpp_threads(threads)


def get_num_threads_cpp():
    """Return the effective thread limit for native fusion planning, or 0 for Python."""
    return _SWAP_THREADS


def _swap_spin_coefficient(x, left, right, z, y, yp):
    return _adjacent_swap_coefficient_cached(sym_SU2, (x,), (left,), (right,), (z,), (y,), (yp,))


@register_cache(key='fusion_tree_adjacent_swap')
@lru_cache(maxsize=1024)
def _meta_swap_adjacent_fusion_leaves(sym, struct, position):
    """Exchange leaves ``position`` and ``position + 1`` by ``R`` or ``F^-1 R F``."""
    ndim = len(struct.legs)
    if not 0 <= position < ndim - 1:
        raise YastnError("Adjacent fusion-tree swap is outside tensor rank.")
    order = list(range(ndim))
    order[position], order[position + 1] = order[position + 1], order[position]
    order = tuple(order)
    bl_old = get_blocks(sym, struct)
    legs_new = tuple(struct.legs[i] for i in order)
    struct_new = struct.replace(legs=legs_new, channels=(), mask=None)
    bl_new = get_blocks(sym, struct_new)

    # Small tables rarely amortize the call and input conversion.
    if (_SWAP_THREADS and sym is sym_SU2xU1 and bl_new.nblocks >= 32
            and hasattr(native := _load_swap_native(), 'plan')):
        trivial = ndim == 2 and struct.legs[0].s != struct.legs[1].s
        meta, keep, offset = native.plan(
            bl_old.t, bl_old.channels, bl_new.t, bl_new.channels,
            bl_old.slc, bl_old.D, bl_new.slc, position, struct.n[0], trivial,
            _swap_spin_coefficient, _SWAP_THREADS)
        if len(keep) != bl_new.nblocks:
            struct_new = struct_new.mask_from_ind(bl_new.nblocks, keep)
        return struct_new, order, meta, offset

    # A swap only mixes one intermediate channel. Index by all unchanged
    # channels so large fusion spaces do not require a quadratic scan.
    #
    # This body is python-loop bound, so everything loop invariant is hoisted and block charges
    # are keyed by their raw bytes -- the same dictionary job as a tuple of python ints, without
    # building one object per charge component per block.
    nsym = sym.NSYM
    n_total = tuple(struct.n)
    changed = position - 1
    at_front = position == 0
    signs = tuple(leg.s for leg in struct.legs)
    braid_trivial = ndim == 2 and struct.legs[0].s != struct.legs[1].s
    t_old = np.ascontiguousarray(bl_old.t, dtype=np.int64)
    # An adjacent transposition is its own inverse. Reorder the entire table
    # once rather than allocating a small indexed array for every output block.
    t_new = np.ascontiguousarray(bl_new.t[:, order, :], dtype=np.int64)
    slc_old = bl_old.slc[:, 0].tolist()
    D_old = tuple(map(tuple, bl_old.D.tolist()))
    sizes_new = (bl_new.slc[:, 1] - bl_new.slc[:, 0]).tolist()
    old_by_channels, orientations = {}, {}
    for index, (charges, channel) in enumerate(zip(t_old, bl_old.channels)):
        charge_key = charges.tobytes()
        path = _split_channel(channel, nsym)
        fixed = path if at_front else path[:changed] + path[changed + 1:]
        old_by_channels.setdefault((charge_key, fixed), []).append((index, path))
        if charge_key not in orientations:
            orientations[charge_key] = _oriented_block_charges(
                sym, tuple(charges.reshape(-1).tolist()), signs)

    meta, keep, offset = [], [], 0
    for out_index, (charges_new, channel_new_flat) in enumerate(zip(t_new, bl_new.channels)):
        charge_key = charges_new.tobytes()
        path_new = _split_channel(channel_new_flat, nsym)
        fixed = (path_new if at_front
                 else path_new[:changed] + path_new[changed + 1:])
        candidates = old_by_channels.get((charge_key, fixed))
        if not candidates:
            continue
        oriented = orientations[charge_key]
        terms = []
        for in_index, path_old in candidates:
            if at_front:
                total = path_old[0] if path_old else n_total
                coefficient = sym.braiding_phase(oriented[0], oriented[1], total)
                if braid_trivial:
                    coefficient = 1.0
            else:
                # Prefix and suffix channels are unchanged. Only the channel
                # directly below the exchanged pair can mix.
                x = oriented[0] if position == 1 else path_old[position - 2]
                left, right = oriented[position], oriented[position + 1]
                y, yp = path_old[changed], path_new[changed]
                z = path_old[position] if position < ndim - 2 else n_total
                coefficient = _adjacent_swap_coefficient(sym, x, left, right, z, y, yp)
            if abs(coefficient) < 1e-15:
                continue
            terms.append((slc_old[in_index], D_old[in_index], float(coefficient)))
        if terms:
            for source, shape, coefficient in terms:
                meta.append((offset, source, shape, coefficient))
            offset += sizes_new[out_index]
            keep.append(out_index)

    if len(keep) != bl_new.nblocks:
        struct_new = struct_new.mask_from_ind(bl_new.nblocks, keep)
    return struct_new, order, tuple(meta), offset


def _apply_recoupling(a, struct, order, meta, size):
    data = a.config.backend.recouple(a._data, order, meta, size)
    return a._replace(struct=struct, data=data,
                      hfs=tuple(a.hfs[i] for i in order),
                      mfs=((1,),) * a.ndim_n, trans=None)


def _swap_adjacent_fusion_leaves(a, position):
    return _apply_recoupling(a, *_meta_swap_adjacent_fusion_leaves(a.config.sym, a.struct, position))


def _f_move_spin_coefficient(a, b, c, total, ab, bc):
    return (sym_SU2.f_symbol((a,), (b,), (c,), (total,), (ab,), (bc,))
            * sym_SU2.braiding_phase((bc,), (a,), (total,)))


@register_cache(key='fusion_tree_f_move')
@lru_cache(maxsize=1024)
def _meta_f_move_12_to_23(sym, struct, order):
    """Recouple the first three legs and put ``(j2, j3)`` first.

    This constructs the destination blocks from the permuted legs instead of
    reusing source channel labels.  That distinction is essential for product
    symmetries: in SU2xU1 the old channel carries ``q1 + q2`` whereas the new
    channel carries ``q2 + q3``.
    """
    ndim = len(struct.legs)
    bl_old = get_blocks(sym, struct)
    path_size = (ndim - 2) * sym.NSYM
    if ndim < 3 or any(len(path) != path_size for path in bl_old.channels):
        raise YastnError("F move requires a canonical left-associated fusion tree.")
    legs_new = tuple(struct.legs[i] for i in order)
    struct_new = struct.replace(legs=legs_new, channels=(), mask=None)
    bl_new = get_blocks(sym, struct_new)
    if (_SWAP_THREADS and sym is sym_SU2xU1 and bl_new.nblocks >= 32
            and order == (1, 2, 0) + tuple(range(3, ndim))
            and hasattr(native := _load_swap_native(), 'f_move')):
        result = native.f_move(bl_old.t, bl_old.channels, bl_new.t, bl_new.channels,
                               bl_old.slc, bl_old.D, bl_new.slc, 1, struct.n[0], False,
                               _f_move_spin_coefficient, _SWAP_THREADS)
        if result:
            return struct_new, order, result[0], result[2]
    inverse = tuple(np.argsort(order))
    old_keys = {tuple(charges.reshape(-1).tolist()) for charges in bl_old.t}
    keep = np.fromiter(
        (tuple(charges[np.asarray(inverse)].reshape(-1).tolist()) in old_keys
         for charges in bl_new.t), dtype=bool, count=bl_new.nblocks)
    if not np.all(keep):
        struct_new = struct_new.mask_from_ind(bl_new.nblocks, np.flatnonzero(keep))
        bl_new = get_blocks(sym, struct_new)
    if any(len(path) != path_size for path in bl_new.channels):
        raise YastnError("F move produced a non-canonical fusion tree.")

    old_by_charges = {}
    for i, charges in enumerate(bl_old.t):
        old_by_charges.setdefault(tuple(charges.reshape(-1).tolist()), []).append(i)
    meta = []
    for out_i, charges_new in enumerate(bl_new.t):
        charges_old = charges_new[np.asarray(inverse)]
        key = tuple(charges_old.reshape(-1).tolist())
        path23 = bl_new.channels[out_i]
        j23 = tuple(path23[:sym.NSYM])
        suffix = tuple(path23[sym.NSYM:])
        J = (tuple(path23[sym.NSYM:2 * sym.NSYM])
             if ndim > 3 else tuple(struct.n))
        oriented = tuple(sym.canonical_charge(t) if leg.s == 1 else sym.conj_charge(t)
                         for t, leg in zip(map(tuple, charges_old), struct.legs))
        j1, j2, j3 = oriented[:3]
        matched = False
        for in_i in old_by_charges.get(key, ()):
            path12 = bl_old.channels[in_i]
            if tuple(path12[sym.NSYM:]) != suffix:
                continue
            j12 = tuple(path12[:sym.NSYM])
            coefficient = (sym.f_symbol(j1, j2, j3, J, j12, j23)
                           * sym.braiding_phase(j23, j1, J))
            meta.append((int(bl_new.slc[out_i, 0]), int(bl_old.slc[in_i, 0]),
                         tuple(bl_old.D[in_i]), float(coefficient)))
            matched = True
        if not matched:
            raise YastnError("Cannot match SU2 fusion channels after leg permutation.")
    return struct_new, order, tuple(meta), bl_new.size


def _f_move_12_to_23_and_transpose(a, order):
    return _apply_recoupling(a, *_meta_f_move_12_to_23(a.config.sym, a.struct, tuple(order)))


@nsys_profile
def _fuse_blocks(config, data, struct, axes, struct_sub=None, connector_first=True, lazy_threshold=None):
    order = sum(axes, start=())
    sub_legs = struct_sub.legs if struct_sub is not None else None
    meta_mrg, size, struct_mrg, legs_group = _meta_fuse_hard(config.sym, struct, axes, sub_legs, connector_first, lazy_threshold)
    from ._nonabelian import fusion_transpose_and_merge
    data = fusion_transpose_and_merge(config, data, struct, struct_mrg,
                                      axes, order, meta_mrg, size)
    hfs = []
    for legs in legs_group:
        hfs_axs = tuple(_Fusion() for _ in legs)
        legs_basic = tuple(LegBasic(s=leg.s, t=leg.t, D=leg.D) for leg in legs)
        hfs.append(_combine_hfs_prod(hfs_axs, legs_basic))
    return data, struct_mrg, tuple(hfs)


@lru_cache(maxsize=1024)
@nsys_profile
def _meta_fuse_hard(sym, struct, axes, legs_sub=None, connector_first=True, lazy_threshold=None):
    r"""Prepare backend metadata for hard-fusing the selected legs."""
    assert not struct.isdiag, "Sanity check. Contact developers."
    #
    st_full = get_blocks(sym, struct)
    if legs_sub is None or legs_sub == struct.legs:
        st = st_full
        slc = st.slc
    else:
        struct = get_trimmed_struct(sym, struct, legs_sub)
        st = get_blocks(sym, struct)
        slc = st_full.slc[find_matching_block_keys(
            st_full.t, st_full.channels, st.t, st.channels, both=False)]
    #
    slegs = tuple(tuple(struct.legs[n].s for n in axis) for axis in axes)
    s_eff = tuple(ss[0] if ss else -1 for ss in slegs)
    if axes and not axes[0] and connector_first:
        s_eff = (1,) + s_eff[1:]
    #
    teff = np.zeros((st.nblocks, len(s_eff), sym.NSYM), dtype=np.int64)
    is_abelian = getattr(sym, 'IS_ABELIAN', True)
    prefix = axes[0] if axes else ()
    canonical_prefix = (not is_abelian and 1 < len(prefix) < len(struct.legs)
                        and axes == (tuple(range(len(prefix))),) +
                        tuple((i,) for i in range(len(prefix), len(struct.legs))))
    if is_abelian:
        for n, axs in enumerate(axes):
            teff[:, n, :] = sym.fuse(st.t[:, axs, :], slegs[n], s_eff[n]) if axs else sym.zero()
    elif canonical_prefix:
        # A source block already satisfies the total selection rule. Collapsing
        # its canonical prefix leaves a valid suffix tree, so no fusion-outcome
        # enumeration or can_fuse call is needed to rediscover its outgoing irrep.
        channels = np.asarray(st.channels, dtype=np.int64).reshape(
            st.nblocks, (len(struct.legs) - 2) * sym.NSYM)
        start = (len(prefix) - 2) * sym.NSYM
        teff[:, 0, :] = channels[:, start:start + sym.NSYM]
        if s_eff[0] == -1:
            duals = {t: sym.conj_charge(t) for t in set(map(tuple, teff[:, 0, :].tolist()))}
            teff[:, 0, :] = np.asarray(
                [duals[tuple(t)] for t in teff[:, 0, :].tolist()], dtype=np.int64).reshape(st.nblocks, sym.NSYM)
        teff[:, 1:, :] = st.t[:, len(prefix):, :]
    else:
        # Resolve branching using the selection rule of the complete output
        # block. This is exact whenever the source block has a unique fusion
        # channel (e.g. rank-three intertwiners and binary fusion steps).
        for ib, block_t in enumerate(st.t):
            grouped = []
            source_channel = st.channels[ib]
            fixed_prefix = False
            for axs, signs, sout in zip(axes, slegs, s_eff):
                if not axs:
                    grouped.append((sym.zero(),))
                elif len(axs) == 1:
                    grouped.append((tuple(block_t[axs[0]]),))
                elif tuple(axs) == tuple(range(len(axs))) and source_channel:
                    # The source tree already fixes this prefix irrep. Select
                    # it before enumerating other fusion outcomes.
                    pos = (len(axs) - 2) * sym.NSYM
                    expected = tuple(source_channel[pos: pos + sym.NSYM])
                    if sout == -1:
                        expected = sym.conj_charge(expected)
                    grouped.append((expected,))
                    fixed_prefix = True
                else:
                    charges = tuple(map(tuple, block_t[list(axs), :]))
                    grouped.append(sym.signed_fusion_outcomes(charges, signs, sout))
            allowed = [candidate for candidate in product(*grouped)
                       if sym.can_fuse(candidate, struct.n, signatures=s_eff)]
            if fixed_prefix:
                # The source channel also fixes path multiplicities.
                allowed = list(dict.fromkeys(allowed))
            # Repeated candidates are distinct outer-multiplicity channels.
            if len(allowed) != 1:
                raise YastnError(
                    "Non-Abelian hard fusion needs an explicit fusion channel; "
                    f"block {tuple(map(tuple, block_t))} has {len(allowed)} compatible channels; "
                    f"axes={axes}, source_channel={source_channel}.")
            teff[ib] = np.asarray(allowed[0], dtype=np.int64)
    #
    lls, legs_old = [], []
    for n, axs in enumerate(axes):
        legs_old.append(tuple(struct.legs[ax] for ax in axes[n]))
        if len(axs) > 1:
            teff_set = tuple(set(map(tuple, teff[:, n, :].tolist())))
            legs_in = tuple(struct.legs[ia] for ia in axs)
            lls.append(_leg_structure_combine_charges_prod(sym, legs_in, teff_set, s_eff[n]))
        elif len(axs) == 1:
            t, D = struct.legs[axs[0]].t, struct.legs[axs[0]].D
            dec = tuple((_DecRecord(tt, (0, DD), DD, (DD,)),) for tt, DD in zip(t, D))
            lls.append(_LegSlices(t, D, dec))
        else:  # len(a) == 0
            t, D = (sym.zero(),), (1,)
            dec = ((_DecRecord((), (0, 1), 1, (1,)),),)
            lls.append(_LegSlices(t, D, dec))

    legs_new = tuple(LegBasic(s=s, t=ll.t, D=ll.D) for s, ll in zip(s_eff, lls))

    struct_new = _struct(legs=legs_new, n=struct.n, isdiag=struct.isdiag)
    struct_new = get_trimmed_struct(sym, struct_new)
    bl_new = get_blocks(sym, struct_new)

    ndimo = len(struct.legs)
    ndimn = len(struct_new.legs)
    rows = None
    if (canonical_prefix and sym is sym_SU2xU1 and _SWAP_THREADS and st.nblocks >= 32
            and hasattr(native := _load_swap_native(), 'prefix')):
        # Only the fused leg has non-trivial decomposition slices. Preserve
        # channel labels even for identical physical charges and dimensions.
        records = [(*te, *rec.t, *rec.channel, *rec.Dslc, rec.Dprod)
                   for te, group in zip(lls[0].t, lls[0].dec) for rec in group]
        if records:
            rows = native.prefix(st.t, st.channels, st.D, np.ascontiguousarray(slc), teff,
                                 bl_new.t, bl_new.channels, np.asarray(records, dtype=np.int64),
                                 s_eff[0], _SWAP_THREADS)
    if rows is None:
        rows = _fusion_rows_python(sym, struct, axes, st, slc, teff, lls, s_eff, struct_new, bl_new)
    meta, ind = rows
    ind_u, inv_c = np.unique(ind, return_inverse=True)

    if lazy_threshold and bl_new.nblocks and len(ind_u) / bl_new.nblocks < lazy_threshold:
        struct_new = struct_new.mask_from_ind(bl_new.nblocks, ind_u)
        bl_new = get_blocks(sym, struct_new)
        slc_new = bl_new.slc
        D_new = bl_new.D
    else:
        slc_new = bl_new.slc[ind_u]
        D_new = bl_new.D[ind_u]


    meta = np.column_stack([slc_new[inv_c], D_new[inv_c], meta])

    meta_dt = np.dtype([
        ('sln', np.int64, (2,)),
        ('Dn',  np.int64, (ndimn,)),
        ('slo', np.int64, (2,)),
        ('Do',  np.int64, (ndimo,)),
        ('ssln', np.int64, (ndimn, 2)),
        ('Dns', np.int64, (ndimn,))])
    meta = meta.view(meta_dt).reshape(-1)
    meta = convert_to_tuples_and_slices(meta)
    return meta, bl_new.size, struct_new, legs_old


def _fusion_rows_python(sym, struct, axes, st, slc, teff, lls, s_eff, struct_new, bl_new):
    is_abelian = getattr(sym, 'IS_ABELIAN', True)
    teff_split = list(tuple(map(tuple, x)) for x in teff.tolist())
    if len(axes) > 0:
        told_split = list(zip(*[st.t[:, axs, :].reshape(st.nblocks, len(axs) * sym.NSYM).tolist() for axs in axes]))
        told_split = list((tuple(map(tuple, x)) for x in told_split))
    else:
        told_split = tuple(map(tuple, st.t.reshape(st.nblocks, len(struct.legs) * sym.NSYM).tolist()))
    teff = list(map(tuple, teff.reshape(st.nblocks, len(axes) * sym.NSYM).tolist()))

    smeta = sorted(((tes, tn, tos, tuple(co), slo, Do)
                    for tes, tn, tos, co, slo, Do
                    in zip(teff_split, teff, told_split, st.channels, slc, st.D)),
                   key=lambda x: (x[0], x[1], x[2], x[3]))

    # Index each leg's decompositions once. A duplicate key remains ambiguous,
    # just as in the original per-block search; never silently select one path.
    path_lengths = tuple((len(axs) - 2) * sym.NSYM
                         if not is_abelian and len(axs) > 2 and axs == tuple(range(len(axs)))
                         else None for axs in axes)
    decomposition_indices = []
    for ls, path_len in zip(lls, path_lengths):
        lookup = {}
        for te, records in zip(ls.t, ls.dec):
            for record in records:
                key = (te, record.t, record.channel) if path_len is not None else (te, record.t)
                lookup[key] = None if key in lookup else record
        decomposition_indices.append(lookup)

    meta, tnew, cnew = [], [], []
    # ic = 0
    for tes, tn, tos, co, slo, Do in smeta:
        # while tuple(bl_new.t[ic].ravel()) != tn:
        #     ic += 1
        # sln, Dn = bl_new.slc[ic], bl_new.D[ic]

        de = []
        for ng, (te, tt, lookup, path_len) in enumerate(zip(tes, tos, decomposition_indices, path_lengths)):
            if path_len is not None:
                wanted = co[:path_len]
                if s_eff[ng] == -1:
                    wanted = tuple(x for pos in range(0, path_len, sym.NSYM)
                                   for x in sym.conj_charge(wanted[pos:pos + sym.NSYM]))
                key = (te, tt, wanted)
            else:
                key = (te, tt)
            record = lookup.get(key)
            if record is None:
                dd = lls[ng].dec[lls[ng].t.index(te)]
                raise YastnError(
                    "Cannot identify a unique hard-fusion decomposition channel: "
                    f"group={axes[ng]}, charges={tt}, source={co}, "
                    f"paths={tuple(d.channel for d in dd)}.")
            de.append(record)
        sub_slc = tuple(x for d in de for x in d.Dslc)
        Dsln = tuple(d.Dprod for d in de)
        tnew.append(tn)
        if getattr(sym, 'IS_ABELIAN', True):
            cnew.append(())
        else:
            # A canonical prefix of k leaves contributes k-1 entries to the
            # old left-associated fusion path.  Its outgoing irrep is now an
            # external charge, while the untouched suffix remains the fusion
            # path of the reduced tensor.  Keeping that suffix is essential:
            # blocks with equal external charges but different channels must
            # never be merged into the same destination slice.
            prefix = axes[0] if axes else ()
            if len(axes) <= 2:
                # Rank-zero, one, and two invariant tensors have no internal
                # fusion-path labels.
                cnew.append(())
            elif len(prefix) > 1 and tuple(prefix) == tuple(range(len(prefix))):
                cnew.append(co[(len(prefix) - 1) * sym.NSYM:])
            else:
                cnew.append(co)
        meta.append((*slo, *Do, *sub_slc, *Dsln))

    ndimo = len(struct.legs)
    ndimn = len(struct_new.legs)
    meta = np.array(meta, dtype=np.int64).reshape(len(meta), 2 + 3 * ndimn + ndimo)
    tnew = np.array(tnew, dtype=np.int64).reshape(len(tnew), ndimn, sym.NSYM)
    nontrivial_irreps = (not getattr(sym, 'IS_ABELIAN', True)
                         and any(sym.irrep_dimension(t) > 1
                                 for leg in struct.legs for t in leg.t))
    prefix = axes[0] if axes else ()
    channel_aware = (nontrivial_irreps and
                     (len(axes) <= 2 or
                      (len(prefix) > 1 and
                       tuple(prefix) == tuple(range(len(prefix))))))
    if not channel_aware:
        ind = find_matching_indices(bl_new.t, tnew, both=False)  # tnew is not sorted
    else:
        ind = find_matching_block_keys(bl_new.t, bl_new.channels,
                                       tnew, tuple(cnew), both=False)
    return meta, ind


def fuse_meta_to_hard(a):
    r"""Convert all meta fusions into hard fusions and return the updated tensor."""
    while any(mf != (1,) for mf in a.mfs):
        axes, new_mfs = _consume_mfs_lowest(a.mfs)
        order = tuple(range(a.ndim_n))
        a = _fuse_legs_hard(a, axes, order)
        a.mfs = new_mfs
    return a

#  =========== unfuse legs ======================


@nsys_profile
def unfuse_legs(a, axes) -> 'Tensor':
    r"""
    Unfuse legs, reverting one layer of fusion.

    If the tensor has been obtained by fusing some legs together, `unfuse_legs`
    can revert such fusion. The legs to be unfused are passed in ``axes`` as `int`
    or `tuple[int]` in case of more legs to be unfused. The unfused legs are inserted at
    the positions of the fused legs. The remaining legs are shifted accordingly ::

        axes=2              unfuse leg 2 into legs 2,3,4
        ->   (0,1,2,3,4,5)
            __                 __
        0--|  |--3         0--|  |--3
        1--|__|        =>  1--|  |--4
            |              2--|__|--5<-3
            2=(2,3,4)


        axes=(    2,      5  )  unfuse leg 2 into legs 2,3 and leg 5 into legs 6,7
        ->   (0,1,2,3,4,5,6,7)
                  __                   __
              0--|  |--3           0--|  |--4
                 |  |--4       =>  1--|  |--5
              1--|  |--5=(6,7)     2--|  |--6
        (2,3)=2--|__|              3--|__|--7


    Unfusing a leg obtained by fusing together other previously fused legs, unfuses
    only the last fusion. ::

        axes=2              unfuse leg 2 into legs 2,3
        ->   (0,1,2,3,4)
            __                    __
        0--|  |--3            0--|  |--3=(3,4)
        1--|__|           =>  1--|  |
            |                 2--|__|--4<-3
            2=(2,3=(3,4))

    `fuse_legs` may involve leg transposition, which is not undone by `unfuse_legs`.

    Parameters
    ----------
    axes: int | Sequence[int]
        leg(s) to unfuse.
    """
    if a.isdiag:
        raise YastnError('Cannot unfuse legs of a diagonal tensor.')
    if isinstance(axes, int):
        axes = (axes,)
    axes = tuple(ax % a.ndim for ax in axes)
    if not getattr(a.config.sym, 'IS_ABELIAN', True):
        hard_axes = tuple(ax for ax in axes
                          if a.mfs[ax][0] == 1
                          and a.hfs[a.trans[ax]].tree[0] > 1)
        if (_USE_STREAMED_NONABELIAN_FUSION
                and len(hard_axes) > 1 and len(set(axes)) == len(axes)
                and a.trans == tuple(range(a.ndim_n)) and all(mf == (1,) for mf in a.mfs)
                and a.size >= _NONABELIAN_FUSION_MIN_SIZE
                and getattr(a.config.backend, 'recouple_and_unfuse', None) is not None):
            result = _unfuse_nonabelian_axes_streamed(a, tuple(sorted(hard_axes, reverse=True)))
            if result is not None:
                return result
        if hard_axes and (len(hard_axes) > 1 or hard_axes[0] != 0):
            for ax in sorted(hard_axes, reverse=True):
                a = _unfuse_nonabelian_axis(a, ax)
            remaining = tuple(ax for ax in axes if ax not in hard_axes)
            return unfuse_legs(a, remaining) if remaining else a
    ui, mfs, axes_mf, axes_uf, axes_hf = 0, [], [], [], []
    for mi in range(a.ndim):
        hi = a.trans[ui]
        if mi not in axes or (a.mfs[mi][0] == 1 and a.hfs[hi].tree[0] == 1):
            mfs.append(a.mfs[mi])
        elif a.mfs[mi][0] > 1:
            stack = a.mfs[mi]
            lstack = len(stack)
            pos_init, cum = 1, 0
            for pos in range(1, lstack):
                if cum == 0:
                    cum = stack[pos]
                if stack[pos] == 1:
                    cum = cum - 1
                    if cum == 0:
                        mfs.append(stack[pos_init: pos + 1])
                        pos_init = pos + 1
        elif a.hfs[hi].op[0] == 'p':  # and a.hfs[ni].tree[0] > 1 and a.mfs[mi][0] == 1 and mi in axes
            axes_hf.append(hi)
            axes_uf.append(ui)
            axes_mf.append(len(mfs))
            mfs.append((1,))  # a.mfs[mi] == (1,)
        else:  # c.hfs[ni].op == 's':
            raise YastnError('Cannot unfuse a leg obtained as a result of yastn.block()')
        ui += a.mfs[mi][0]
    if axes_hf:
        data, struct, nlegs, hfs = _unfuse_blocks(a.config, a._data, a.struct, tuple(axes_hf), tuple(a.hfs), return_hfs=True)

        for unfused, n in zip(nlegs[::-1], axes_mf[::-1]):
            mfs = mfs[:n] + [(1,)] * unfused + mfs[n+1:]

        trans = list(a.trans)
        for unfused, n in zip(nlegs[::-1], axes_uf[::-1]):
            trans = trans[:n] + [trans[n]] * unfused + trans[n+1:]
        for ax in range(max(trans), -1, -1):
            newax = sum(i < ax for i in trans)
            ii = trans.index(ax)
            while ii < len(trans) and trans[ii] == ax:
                trans[ii] = newax
                newax += 1
                ii += 1

        out = a._replace(struct=struct, mfs=tuple(mfs), hfs=hfs, data=data, trans=trans)
        return out
    out = a._replace(mfs=tuple(mfs))
    return out


def _unfuse_nonabelian_axes_streamed(a, axes):
    """Plan all unfusions before allocating a single final output buffer."""
    from ._nonabelian import fusion_weights
    struct, hfs, steps = a.struct, a.hfs, []
    for axis in axes:
        ndim = len(struct.legs)
        permutation = (axis,) + tuple(i for i in range(ndim) if i != axis)
        if axis:
            before = _meta_fusion_tree_transpose(a.config.sym, struct, permutation)
            steps.extend(('recouple', plan[1], plan[2]) for plan in before)
            struct = before[-1][0]
            hfs = tuple(hfs[i] for i in permutation)
        meta, _, expanded, nlegs, hfs = _meta_unfuse_hard(a.config.sym, struct, (0,), hfs)
        nleaves = nlegs[0]
        groups = (tuple(range(nleaves)),) + tuple((i,) for i in range(nleaves, len(expanded.legs)))
        reverse_meta = tuple((m[2], m[3], m[0], (), m[4], ()) for m in meta)
        weights, lengths = fusion_weights(a.config.sym, expanded, struct, groups, reverse_meta)
        blocks = get_blocks(a.config.sym, expanded)
        shapes = {int(start): tuple(map(int, shape)) for (start, _), shape in zip(blocks.slc, blocks.D)}
        inverse_weights = {}
        start = 0
        for weight, length in zip(weights, lengths):
            inverse_weights[start] = float(1. / weight)
            start += int(length)
        records = tuple((sln.start, slo.start, Do, shapes[sln.start],
                         tuple(sl.start for sl in subslices), inverse_weights[sln.start])
                        for sln, _, slo, Do, subslices in meta)
        steps.append(('unmerge', nleaves, records))
        struct = expanded
        if axis:
            restore = (tuple(range(nleaves, nleaves + axis)) + tuple(range(nleaves))
                       + tuple(range(nleaves + axis, len(expanded.legs))))
            after = _meta_fusion_tree_transpose(a.config.sym, struct, restore)
            steps.extend(('recouple', plan[1], plan[2]) for plan in after)
            struct = after[-1][0]
            hfs = tuple(hfs[i] for i in restore)
    blocks = get_blocks(a.config.sym, struct)
    outputs = tuple((int(start), tuple(map(int, shape))) for (start, _), shape in zip(blocks.slc, blocks.D))
    data = a.config.backend.recouple_and_unfuse(a._data, tuple(steps), outputs, blocks.size)
    if data is None:
        return None
    return a._replace(struct=struct, data=data, trans=None, hfs=hfs,
                      mfs=((1,),) * len(struct.legs))


def _unfuse_nonabelian_axis(a, axis):
    """Expose one hard-fused subtree at the prefix, unfuse, and restore order."""
    if axis == 0:
        return unfuse_legs(a, 0)
    if (_USE_STREAMED_NONABELIAN_FUSION
            and getattr(a.config.backend, 'recouple_and_merge', None) is not None
            and a.size >= _NONABELIAN_FUSION_MIN_SIZE
            and a.trans == tuple(range(a.ndim_n)) and all(mf == (1,) for mf in a.mfs)):
        return _unfuse_nonabelian_axis_streamed(a, axis)
    ndim = a.ndim
    permutation = (axis,) + tuple(i for i in range(ndim) if i != axis)
    b = _apply_fusion_tree_transpose(a, permutation)
    b = unfuse_legs(b, 0)
    nleaves = b.ndim - ndim + 1
    others = tuple(i for i in range(ndim) if i != axis)
    current = tuple(('leaf', i) for i in range(nleaves)) + tuple(('old', i) for i in others)
    desired = (tuple(('old', i) for i in range(axis)) +
               tuple(('leaf', i) for i in range(nleaves)) +
               tuple(('old', i) for i in range(axis + 1, ndim)))
    restore = tuple(current.index(token) for token in desired)
    return _apply_fusion_tree_transpose(b, restore)


def _unfuse_nonabelian_axis_streamed(a, axis):
    """Unmerge between two basis changes with no full recoupling buffers."""
    from ._nonabelian import fusion_weights
    ndim = a.ndim_n
    permutation = (axis,) + tuple(i for i in range(ndim) if i != axis)
    before = _meta_fusion_tree_transpose(a.config.sym, a.struct, permutation)
    struct = before[-1][0]
    permuted_hfs = tuple(a.hfs[i] for i in permutation)
    meta, size, expanded, nlegs, hfs = _meta_unfuse_hard(a.config.sym, struct, (0,), permuted_hfs)
    nleaves = nlegs[0]
    groups = (tuple(range(nleaves)),) + tuple((i,) for i in range(nleaves, len(expanded.legs)))
    blocks = get_blocks(a.config.sym, expanded)
    shapes = {start: tuple(shape) for (start, _), shape in zip(blocks.slc, blocks.D)}
    reverse_meta = tuple((slo, Do, sln, shapes[sln.start], subslices, ())
                         for sln, _, slo, Do, subslices in meta)
    weights, lengths = fusion_weights(a.config.sym, expanded, struct, groups, reverse_meta)
    restore = (tuple(range(nleaves, nleaves + axis)) + tuple(range(nleaves))
               + tuple(range(nleaves + axis, len(expanded.legs))))
    after = _meta_fusion_tree_transpose(a.config.sym, expanded, restore)
    final_struct, size = after[-1][0], after[-1][3]
    data = a.config.backend.recouple_and_merge(
        a._data, tuple((plan[1], plan[2]) for plan in before), reverse_meta,
        tuple((plan[1], plan[2]) for plan in after), size,
        tuple(1. / weight for weight in weights), tuple(lengths), adjoint=True)
    return a._replace(struct=final_struct, data=data, trans=None,
                      mfs=((1,),) * len(expanded.legs), hfs=tuple(hfs[i] for i in restore))


@nsys_profile
def _unfuse_blocks(config, data, struct, axes, hfsm, return_hfs=False, lazy_threshold=None):
    axes_trim = tuple(ax for ax in axes if hfsm[ax].tree[0] > 1)
    if axes_trim:
        old_struct = struct
        meta, size, struct, nlegs, hfs = _meta_unfuse_hard(config.sym, struct, axes_trim, hfsm, lazy_threshold)
        if (_USE_STREAMED_NONABELIAN_FUSION
                and not getattr(config.sym, 'IS_ABELIAN', True)
                and getattr(config.backend, 'recouple_and_merge', None) is not None
                and size >= _NONABELIAN_FUSION_MIN_SIZE):
            from ._nonabelian import fusion_weights
            counts = dict(zip(axes_trim, nlegs))
            starts = np.cumsum((0,) + tuple(counts.get(i, 1) for i in range(len(old_struct.legs))))
            groups = tuple(tuple(range(starts[i], starts[i+1])) for i in range(len(old_struct.legs)))
            reverse_meta = tuple((m[2], m[3], m[0], m[1], m[4], ()) for m in meta)
            weights, lengths = fusion_weights(config.sym, struct, old_struct, groups, reverse_meta)
            data = config.backend.recouple_and_merge(data, (), reverse_meta, (), size,
                tuple(1. / weight for weight in weights), tuple(lengths), adjoint=True)
            return (data, struct, nlegs, hfs) if return_hfs else (data, struct)
        data = config.backend.unmerge(data, meta, size)
        if not getattr(config.sym, 'IS_ABELIAN', True):
            from ._nonabelian import fusion_scale_inplace
            counts = dict(zip(axes_trim, nlegs))
            starts = np.cumsum((0,) + tuple(counts.get(i, 1) for i in range(len(old_struct.legs))))
            groups = tuple(tuple(range(starts[i], starts[i+1])) for i in range(len(old_struct.legs)))
            reverse_meta = tuple((m[2], m[3], m[0], (), m[4], ()) for m in meta)
            data = fusion_scale_inplace(config, data, struct, old_struct, groups, reverse_meta)
    if return_hfs:
        return data, struct, nlegs, hfs
    return data, struct


@lru_cache(maxsize=1024)
@nsys_profile
def _meta_unfuse_hard(sym, struct, axes, hfs, lazy_threshold=None):
    r"""Prepare backend metadata for hard-unfusing the selected legs."""
    assert not struct.isdiag, "Sanity check. Contact developers."

    lls, hfs_new, nlegs_unfused = [], [], []
    legs_new = []
    for n, hf in enumerate(hfs):
        if n in axes and hf.tree[0] > 1:
            legs_part, hfs_part = _unfuse_Fusion(hf)
            legs_new.extend(legs_part)
            lls.append(_leg_structure_combine_charges_prod(sym, legs_part, struct.legs[n].t, struct.legs[n].s))
            hfs_new.extend(hfs_part)
            nlegs_unfused.append(len(hfs_part))
        else:
            legs_new.append(struct.legs[n])
            dec = tuple((_DecRecord(tt, (0, DD), DD, (DD,)),) for tt, DD in struct.legs[n].tD.items())
            lls.append(_LegSlices(struct.legs[n].t, struct.legs[n].D, dec))
            hfs_new.append(hf)

    bl_old = get_blocks(sym, struct)

    struct_new = _struct(legs=legs_new, n=struct.n, isdiag=struct.isdiag)
    struct_new = get_trimmed_struct(sym, struct_new)
    bl_new = get_blocks(sym, struct_new)

    tnew, cnew, meta = [], [], []

    old_t = bl_old.t.tolist()
    old_slc = map(tuple, bl_old.slc)

    for to, co, slo, Do in zip(old_t, bl_old.channels, old_slc, bl_old.D):
        ind = tuple(ls.t.index(tuple(to[n])) for n, ls in enumerate(lls))
        decs = tuple(tuple(ls.dec[ii]) for ls, ii in zip(lls, ind))
        for tt in product(*decs):
            tn = sum((x.t for x in tt), ())
            sub_slc = tuple(y for x in tt for y in x.Dslc)
            Dsln = tuple(x.Dprod for x in tt)
            tnew.append(tn)
            if not getattr(sym, 'IS_ABELIAN', True):
                charges = tuple(tuple(tn[i:i + sym.NSYM])
                                for i in range(0, len(tn), sym.NSYM))
                signatures = tuple(leg.s for leg in legs_new)
                paths = sym.signed_fusion_paths(charges, struct.n, signatures)
                if len(legs_new) <= 2:
                    flat_paths = [()]
                elif 0 in axes and hfs[0].tree[0] > 1:
                    expected = tuple(to[0])
                    internal = tt[0].channel
                    if struct.legs[0].s == -1:
                        expected = sym.conj_charge(expected)
                        internal = tuple(
                            x for pos in range(0, len(internal), sym.NSYM)
                            for x in sym.conj_charge(internal[pos:pos + sym.NSYM]))
                    # The decomposition record retains the internal path of
                    # the fused prefix.  Appending its outgoing irrep and the
                    # reduced tensor's suffix reconstructs the original
                    # canonical channel without an ambiguous path search.
                    flat_paths = [internal + expected + tuple(co)]
                else:
                    flat_paths = [tuple(x for charge in path for x in
                                        (charge if isinstance(charge, tuple) else (charge,)))
                                  for path in paths]
                if len(flat_paths) != 1:
                    raise YastnError("Cannot reconstruct a unique non-Abelian fusion channel while unfusing.")
                cnew.append(flat_paths[0])
            else:
                cnew.append(())
            meta.append((*Dsln, *slo, *Do, *sub_slc))

    ndimo = len(struct.legs)
    meta = np.array(meta, dtype=np.int64).reshape(len(meta), 2 + 4 * ndimo)
    tnew = np.array(tnew, dtype=np.int64).reshape(len(tnew), len(legs_new), sym.NSYM)
    ind_c = find_matching_block_keys(bl_new.t, bl_new.channels, tnew, tuple(cnew), both=False)

    if lazy_threshold and bl_new.nblocks and len(ind_c) / bl_new.nblocks < lazy_threshold:
        struct_new = struct_new.mask_from_ind(bl_new.nblocks, ind_c)
        bl_new = get_blocks(sym, struct_new)
        arg_c = np.argsort(ind_c)
        meta = np.column_stack([bl_new.slc, meta[arg_c]])
    else:
        meta = np.column_stack([bl_new.slc[ind_c], meta])

    meta_dt = np.dtype([
        ('sln', np.int64, (2,)),
        ('Dn',  np.int64, (ndimo,)),
        ('slo', np.int64, (2,)),
        ('Do',  np.int64, (ndimo,)),
        ('sslo', np.int64, (ndimo, 2))])
    meta = meta.view(meta_dt).reshape(-1)
    meta = convert_to_tuples_and_slices(meta)
    return meta, bl_new.size, struct_new, tuple(nlegs_unfused), tuple(hfs_new)


#  =========== masks ======================


@lru_cache(maxsize=1024)
def _meta_mask(sym, struct, mask_t, mask_D, axis):
    r"""Prepare backend metadata and the resulting tensor structure for masking."""
    leg_a = struct.legs[axis]
    mask_tD = {t: D for t, D in sorted(zip(mask_t, mask_D)) if D > 0 and t in leg_a}
    leg_c = LegBasic(s=leg_a.s, t=tuple(mask_tD.keys()), D=tuple(mask_tD.values()))

    if struct.isdiag:
        if axis == 0:
            legs_c = (leg_c, leg_c.conj())
        else:
            legs_c = (leg_c.conj(), leg_c)
            axis = 0
        ndim = 1
    else:
        legs_c = struct.legs[:axis] + (leg_c,) + struct.legs[axis + 1:]
        ndim = len(legs_c)

    struct_c = get_trimmed_struct(sym, struct, legs_c)
    bl_c = get_blocks(sym, struct_c)
    D_c = bl_c.D[:, :1] if struct.isdiag else bl_c.D

    bl_a = get_blocks(sym, struct)
    D_a = bl_a.D[:, :1] if struct.isdiag else bl_a.D
    taxis = bl_a.t[:, axis, :]

    # Equal external charges can label several SU2 fusion channels. Keep
    # those blocks distinct when masking or embedding into a larger space.
    ind_a = find_matching_block_keys(bl_a.t, bl_a.channels, bl_c.t, bl_c.channels, both=False)
    meta = np.column_stack([bl_c.slc, D_c, bl_a.slc[ind_a], D_a[ind_a], taxis[ind_a]])
    meta_dt = np.dtype([
        ('sln', np.int64, (2,)),
        ('Dn', np.int64, (ndim,)),
        ('sla', np.int64, (2,)),
        ('Da', np.int64, (ndim,)),
        ('tm', np.int64, (sym.NSYM,))])
    meta = meta.view(meta_dt).reshape(-1)
    # meta = convert_to_tuples_and_slices(meta)
    return meta, bl_c.size, struct_c, axis, ndim


def _mask_nonzero(mask):
    r"""
    Convert boolean masks into index masks.
    For a trivial mask with all values ``True``, return ``None``.
    """
    if all(np.all(v) for v in mask.values()):
        return None
    mask = {k: v.nonzero()[0] for k, v in mask.items()}
    mask = {k: v for k, v in mask.items() if len(v) > 0}
    return mask


def _mask_tensors_leg_intersection(a, b, axa, axb):
    r"""Return masks for the intersecting parts of the selected legs of two tensors."""
    msk_a, msk_b = [], []
    a_hfs, b_hfs = list(a.hfs), list(b.hfs)
    for i1, i2 in zip(axa, axb):
        ma, mb, a_hfs[i1], b_hfs[i2] = _masks_hfs_intersection(a.config.sym, a.struct.legs[i1], b.struct.legs[i2], a.hfs[i1], b.hfs[i2])
        msk_a.append(_mask_nonzero(ma))
        msk_b.append(_mask_nonzero(mb))

    return msk_a, msk_b, tuple(a_hfs), tuple(b_hfs)


def _embed_tensor(a, legs, legs_new):
    r"""
    Embed a tensor to fill in zero blocks when fusion structures do not match.

    The provided leg information is taken from ``legs_new`` as a mapping
    ``{n: leg}`` produced by ``legs_union``.
    """

    legs_new = [legs_new[n] if n in legs_new else legs[n] for n in range(len(legs))]
    legs, _ = _unpack_legs(legs)
    legs_new, _ = _unpack_legs(legs_new)

    hfs = tuple(lb.hf for lb in legs_new)
    assert a.ndim_n == len(hfs), "Sanity check. Contact developers."

    for axis, (la, lb) in enumerate(zip(legs, legs_new)):
        if la.hf != lb.hf:  # mask needed
            mb = _mask_embed_in_union(a.config.sym, la, la.hf, lb.hf)
            mask_tD = {t: len(v) for t, v in mb.items()}
            mask = _mask_nonzero(mb)
            if mask is not None:
                mask_t = tuple(mask_tD.keys())
                mask_D = tuple(mask_tD.values())
                meta, size, struct, axis, ndim = _meta_mask(a.config.sym, a.struct, mask_t, mask_D, axis)
                data = a.config.backend.embed_mask(a._data, mask, meta, size, axis, ndim)
                a = a._replace(struct=struct, data=data, hfs=hfs)
    return a

#  =========== auxiliary functions handling fusion logic ======================


@lru_cache(maxsize=1024)
def _leg_structure_combine_charges_prod(sym, legs_in, t_out, s_out):
    r"""
    Combine effective charges and dimensions from a list of charges and dimensions for a few legs,
    forming product of spaces.
    """
    shapes = [len(leg.t) for leg in legs_in]
    t_in = [np.array(leg.t, dtype=np.int64).reshape(ll, sym.NSYM) for leg, ll in zip(legs_in, shapes)]
    D_in = [np.array(leg.D, dtype=np.int64) for leg in legs_in]
    s_in = [leg.s for leg in legs_in]
    nlegs = len(legs_in)

    indices = _product_indices(shapes)
    comb_t = np.empty((len(indices), nlegs, sym.NSYM), dtype=np.int64)
    for i, tt in enumerate(t_in):
        comb_t[:, i, :] = tt[indices[:, i], :]

    if getattr(sym, 'IS_ABELIAN', True):
        teff = sym.fuse(comb_t, s_in, s_out)
        rows = [(indices[i], comb_t[i], teff[i]) for i in range(len(indices))]
    else:
        rows = []
        allowed = set(map(tuple, t_out))
        for index, charges in zip(indices, comb_t):
            outcomes = sym.signed_fusion_outcomes(tuple(map(tuple, charges)), s_in, s_out)
            for out in dict.fromkeys(outcomes):
                if out in allowed:
                    paths = sym.signed_fusion_paths(tuple(map(tuple, charges)), out, s_in, s_out)
                    rows.extend((index, charges, np.asarray(out, dtype=np.int64),
                                 tuple(x for charge in path for x in
                                       (charge if isinstance(charge, tuple) else (charge,))))
                                for path in paths)
        if rows:
            indices = np.asarray([row[0] for row in rows], dtype=np.int64)
            comb_t = np.asarray([row[1] for row in rows], dtype=np.int64)
            teff = np.asarray([row[2] for row in rows], dtype=np.int64)
            channels = tuple(row[3] for row in rows)
        else:
            indices = np.zeros((0, nlegs), dtype=np.int64)
            comb_t = np.zeros((0, nlegs, sym.NSYM), dtype=np.int64)
            teff = np.zeros((0, sym.NSYM), dtype=np.int64)
            channels = ()

    if getattr(sym, 'IS_ABELIAN', True):
        t_out = np.array(t_out, dtype=np.int64).reshape(1, len(t_out), sym.NSYM)
        inds = np.any(np.all(teff.reshape(len(teff), 1, sym.NSYM) == t_out, axis=2), axis=1)
        inds = np.flatnonzero(inds)
        indices = indices[inds]
        comb_t = comb_t[inds]
        teff = teff[inds]

    comb_D = np.empty((len(indices), nlegs), dtype=np.int64)
    for i, DD in enumerate(D_in):
        comb_D[:, i] = DD[indices[:, i]]

    Deff = tuple(np.prod(comb_D, axis=1, dtype=np.int64).tolist())
    Dlegs = tuple(map(tuple, comb_D.tolist()))
    teff = tuple(map(tuple, teff.tolist()))
    tlegs = tuple(map(tuple, comb_t.reshape(len(comb_t), len(s_in) * sym.NSYM).tolist()))
    return _leg_structure_merge(teff, tlegs, Deff, Dlegs,
                                channels if not getattr(sym, 'IS_ABELIAN', True) else None)


def _leg_structure_combine_charges_sum(legs_in, pos=None):
    r"""
    Combine effective charges and dimensions from a list of charges and dimensions for a few legs,
    forming direct sum of spaces.
    """
    t_in = [leg.t for leg in legs_in]
    D_in = [leg.D for leg in legs_in]

    if pos is None:
        pos = range(len(t_in))
    teff, plegs, Deff, Dlegs = [], [], [], []
    for n, tns, Dns in zip(pos, t_in, D_in):
        for tn, Dn in zip(tns, Dns):
            plegs.append(n)
            teff.append(tn)
            Deff.append(Dn)
            Dlegs.append((Dn,))
    return _leg_structure_merge(teff, plegs, Deff, Dlegs)


def _leg_structure_merge(teff, tlegs, Deff, Dlegs, channels=None):
    r"""Build the decomposition structure for merging several legs into one."""
    if channels is None:
        channels = ((),) * len(teff)
    tt = sorted(set(zip(teff, tlegs, Deff, Dlegs, channels)))
    t, D, dec = [], [], []
    for te, grp in groupby(tt, key=itemgetter(0)):
        Dlow, dect = 0, []
        for _, tl, De, Dl, channel in grp:
            Dhigh = Dlow + De
            dect.append(_DecRecord(tl, (Dlow, Dhigh), De, Dl, channel))
            Dlow = Dhigh
        t.append(te)
        D.append(Dhigh)
        dec.append(tuple(dect))
    return _LegSlices(tuple(t), tuple(D), tuple(dec))


def _combine_hfs_prod(hfs, legs):
    r"""Combine fusion-history objects for a product of spaces."""
    if len(hfs) == 0:
        return _Fusion()
    if len(hfs) == 1:
        return hfs[0]
    tree_fused = [sum(hf.tree[0] for hf in hfs)]
    op_fused = 'p'  # product
    legs_fused = []
    for leg, hf in zip(legs, hfs):
        tree_fused.extend(hf.tree)
        op_fused += hf.op
        legs_fused.append(leg)
        legs_fused.extend(hf.legs)
    return _Fusion(tree=tuple(tree_fused), op=op_fused, legs=tuple(legs_fused))


def _combine_hfs_sum(hfs, legs):
    r"""Combine fusion-history objects for a direct sum of spaces."""
    if len(hfs) == 1:
        return hfs[0]
    tree_fused = [sum(hf.tree[0] for hf in hfs)]
    op_fused = 's'  # sum
    legs_fused = []
    for hf, leg in zip(hfs, legs):
        if hf.op[0] != 's':
            ds = 0
            legs_fused.append(leg)
        else:  # hf.op[0] == 's':
            ds = 1
        tree_fused.extend(hf.tree[ds:])
        op_fused += hf.op[ds:]
        legs_fused.extend(hf.legs)
    return _Fusion(tree=tuple(tree_fused), op=op_fused, legs=tuple(legs_fused))


def _merge_masks_prod(sym, ls, ms):
    r"""Combine masks for a product of spaces using the leg-slice decomposition."""
    msk = {tt: np.ones(Dt, dtype=bool) for tt, Dt in zip(ls.t, ls.D)}
    nsym = sym.NSYM
    for tt, dect in zip(ls.t, ls.dec):
        for rec in dect:
            msi = ms[0]
            tmp = msi[rec.t[:nsym]]
            for i, msi in enumerate(ms[1:], start=1):
                tmp = np.outer(tmp, msi[rec.t[i * nsym: (i + 1) * nsym]]).ravel()
            msk[tt][slice(*rec.Dslc)] = tmp
    return msk


def _merge_masks_sum(ls, ms):
    r"""Combine masks for a direct sum of spaces using the leg-slice decomposition."""
    msk = {tt: np.ones(Dt, dtype=bool) for tt, Dt in zip(ls.t, ls.D)}
    for tt, dect in zip(ls.t, ls.dec):
        for rec in dect:
            msk[tt][slice(*rec.Dslc)] = ms[rec.t][tt]
    return msk


def _mask_falsify_mismatches_(ms1, ms2):
    r"""Set mask entries to ``False`` for indices that are not present in both dictionaries."""
    set1, set2 = set(ms1), set(ms2)
    for t in set1 - set2:
        ms1[t] *= False
    for t in set2 - set1:
        ms2[t] *= False
    return ms1, ms2


@lru_cache(maxsize=1024)
def _masks_hfs_intersection(sym, lega, legb, hfa, hfb):
    r"""
    Calculate two masks that project onto intersection of two spaces.
    ts = tuple[ts0, ts1], where ts0, ts1 are top-layer charges in two intersected legs.
    Ds = tuple[Ds0, Ds1] with corresponding top-layer bond dimensions.
    hfs = tuple[hfs0, hfs1], where hfs0, hfs1 are hard fusion data for two spaces
    """
    teff = tuple(sorted(set(lega.t) & set(legb.t)))
    tree = list(hfa.tree)

    if len(tree) == 1:
        ma0 = {t: np.ones(D, dtype=bool) for t, D in zip(lega.t, lega.D) if t in teff}
        ma1 = {t: np.ones(D, dtype=bool) for t, D in zip(legb.t, legb.D) if t in teff}
        if any(ma0[t].size != ma1[t].size for t in teff):
            raise YastnError('Bond dimensions of some charges do not match.')
        return ma0, ma1, hfa, hfb

    msk_a = [{t: np.ones(D, dtype=bool) for t, D in zip(hfa.legs[i].t, hfa.legs[i].D)} for i, l in enumerate(tree[1:]) if l == 1]
    msk_b = [{t: np.ones(D, dtype=bool) for t, D in zip(hfb.legs[i].t, hfb.legs[i].D)} for i, l in enumerate(tree[1:]) if l == 1]

    keeped_ts, keeped_Ds = [], []
    for ma0, ma1 in zip(msk_a, msk_b):
        keeped_t, keeped_D = [], []
        for t in set(ma0) & set(ma1):
            if ma0[t].size != ma1[t].size:
                raise YastnError('Bond dimensions of fused legs do not match.')
            keeped_t.append(t)
            keeped_D.append(ma0[t].size)
        keeped_ts.append(tuple(keeped_t))
        keeped_Ds.append(tuple(keeped_D))
        _mask_falsify_mismatches_(ma0, ma1)

    # lists to be consumed during parsing of the tree
    op = list(hfa.op)
    legsa = [lega.trim(teff)] + list(hfa.legs)
    legsb = [legb.trim(teff)] + list(hfb.legs)

    # parse the tree, building masks
    while len(tree) > 1:
        it, io, no = _tree_cut_contiguous_leafs_(tree)
        # Remove original leafs to be fused; collect info for fusion
        del op[it: it + no]
        legs_in_a = tuple(legsa.pop(it) for _ in range(no))
        legs_in_b = tuple(legsb.pop(it) for _ in range(no))
        ms_a = [msk_a.pop(io) for _ in range(no)]
        ms_b = [msk_b.pop(io) for _ in range(no)]
        assert op[it - 1] in 'sp', 'Sanity check. Contact developers.'
        if op[it - 1] == 'p':
            ls_a = _leg_structure_combine_charges_prod(sym, legs_in_a, legsa[it - 1].t, legsa[it - 1].s)
            ls_b = _leg_structure_combine_charges_prod(sym, legs_in_b, legsb[it - 1].t, legsb[it - 1].s)
            ma = _merge_masks_prod(sym, ls_a, ms_a)
            mb = _merge_masks_prod(sym, ls_b, ms_b)
            legs_in = tuple(LegBasic(s=leg.s, t=t, D=D) for leg, t, D in zip(legsa, keeped_ts[:no], tuple(keeped_Ds[:no])))
            reduced_ls = _leg_structure_combine_charges_prod(sym, legs_in, legsa[it - 1].t, legsa[it - 1].s)
        else:  # op[it - 1] == 's':
            ls_a = _leg_structure_combine_charges_sum(legs_in_a)
            ls_b = _leg_structure_combine_charges_sum(legs_in_b)
            ma = _merge_masks_sum(ls_a, ms_a)
            mb = _merge_masks_sum(ls_b, ms_b)
            legs_in = tuple(LegBasic(s=leg.s, t=t, D=D) for leg, t, D in zip(legsa, keeped_ts[:no], tuple(keeped_Ds[:no])))
            reduced_ls = _leg_structure_combine_charges_sum(legs_in)
        _mask_falsify_mismatches_(ma, mb)
        msk_a.insert(io, ma)
        msk_b.insert(io, mb)

        keeped_ts.insert(0, reduced_ls.t)
        keeped_Ds.insert(0, reduced_ls.D)
    # Only the final leaf is left in msks[0] and msks[1]

    legs = tuple(LegBasic(s=leg.s, t=t, D=D) for leg, t, D in zip(hfa.legs, tuple(keeped_ts[1:]), tuple(keeped_Ds[1:])))
    new_hfa = _Fusion(tree=hfa.tree, op=hfa.op, legs=legs)
    new_hfb = _Fusion(tree=hfb.tree, op=hfb.op, legs=legs)
    return msk_a.pop(), msk_b.pop(), new_hfa, new_hfb


def _mask_embed_in_union(sym, leg0, hf0, hfu):
    r"""
    Return a mask to embed hard-fusion hf0 into hfu.
    hf0 should be a subspace of hfu, and consistent with it.
    The above is not checked. hfu should follow from _hfs_union including hf0.
    t0 are the top-layer charges for which masks are calculated.
    Return a dictionty {charge: mask}
    """
    # to be consumed during parsing of the tree
    tree = list(hfu.tree)
    op = list(hfu.op)
    legs_u = [leg0] + list(hfu.legs)
    legs_0 = [leg0] + list(hf0.legs)

    msk = [{t: np.ones(D, dtype=bool) * (t in legs_0[i].t) for t, D in zip(legs_u[i].t, legs_u[i].D)}
           for i, leafs in enumerate(tree) if leafs == 1]

    # parse the tree, building mask
    while len(tree) > 1:
        it, io, no = _tree_cut_contiguous_leafs_(tree)
        # Remove original leafs to be fused; collect info for fusion
        del op[it: it + no]
        del legs_0[it: it + no]
        ms_in = [msk.pop(io) for _ in range(no)]
        legs_in = tuple(legs_u.pop(it) for _ in range(no))
        assert op[it - 1] in 'sp', 'Sanity check. Contact developers.'
        if op[it - 1] == 'p':
            ls = _leg_structure_combine_charges_prod(sym, legs_in, legs_u[it - 1].t, legs_u[it - 1].s)
            ma = _merge_masks_prod(sym, ls, ms_in)
        else:  # op[it - 1] == 's':
            ls = _leg_structure_combine_charges_sum(legs_in)
            ma = _merge_masks_sum(ls, ms_in)

        for t in ma.keys():
            if t not in legs_0[it - 1].t:
                ma[t] *= False
        msk.insert(io, ma)
    # Only the final leaf is left in msk
    return msk.pop()


def _hfs_union(legs):
    r"""
    Consumes fusion trees from the bottom, while building the union of fused spaces.

    Parameters
    ----------
    sym: module
        symmetry class
    ts: Sequence[Sequence[tuple[int]]]
        List of top-level changes in each fused space.
    hfs: Sequence[_Fusion]
        List of _Fusion characterizing each fused space.
        They should have matching fusion tree, op and signatures.

    Returns
    -------
    tu, Du, hfs
        top-level charges in the union, their corresponding dimensions, _Fusion describing the union.
    """
    sym = legs[0].sym
    hfs = [leg.hf for leg in legs]
    ts = [leg.t for leg in legs]

    if any(hfs[0].tree != hf.tree or hfs[0].op != hf.op for hf in hfs):
        raise YastnError("Inconsistent numbers of hard-fused legs or sub-fusions order.")
    if any(leg0.s != leg1.s for hf in hfs for leg0, leg1 in zip(hf.legs, hfs[0].legs)):
        raise YastnError("Inconsistent signatures of fused legs.")

    # to be consumed during parsing of the tree
    tree = list(hfs[0].tree)
    op = list(hfs[0].op)
    ss = [legs[0].s] + [leg.s for leg in hfs[0].legs]

    legsu, hfu = [], []
    for i, leafs in enumerate(tree[1:]):
        if leafs == 1:
            leg = hfs[0].legs[i]
            try:
                for hf in hfs[1:]:
                    leg = leg.union(hf.legs[i])
            except ValueError:
                raise YastnError('Bond dimensions of fused legs do not match.')
            legsu.append(leg)
            hfu.append(_Fusion())

    tss = [tuple(sorted({t for tl in ts for t in tl}))]  # len(tss) == len(tree)
    tss += [tuple(sorted({t for hf in hfs for t in hf.legs[i].t})) for i in range(len(tree) - 1)]

    while len(tree) > 1:
        it, io, no = _tree_cut_contiguous_leafs_(tree)
        # Remove original leafs to be fused; collect info for fusion
        del op[it: it + no]
        del tss[it: it + no]
        del ss[it: it + no]

        legs_in = tuple(legsu.pop(io) for _ in range(no))
        hf_in = [hfu.pop(io) for _ in range(no)]
        # it - 1 is the index of new fused space in the tree
        t_out = tss[it - 1]
        s_out = ss[it - 1]
        assert op[it - 1] in 'sp', 'Sanity check. Contact developers.'
        # Perform fusion and collect results for new lowest leaf
        if op[it - 1] == 'p':
            ls = _leg_structure_combine_charges_prod(sym, legs_in, t_out, s_out)
            hf = _combine_hfs_prod(hf_in, legs_in)
        else:  # op[it - 1] == 's':
            ls = _leg_structure_combine_charges_sum(legs_in)
            hf = _combine_hfs_sum(hf_in, legs_in)
        legsu.insert(io, LegBasic(s=s_out, t=ls.t, D=ls.D))
        hfu.insert(io, hf)
    # Only the final leaf is left in tu, Du, and hfu
    return legsu.pop(), hfu.pop()


def _tree_cut_contiguous_leafs_(tree):
    r""" Parse tree searching for the first group of contiguous legs/leafs to merge. """
    fo, count, parents = 0, 1, []
    for ind, nleafs in enumerate(tree):
        if nleafs > 1:  # fused space
            no = 0  # the number of elements in the grouop
            count = nleafs
            parents.append(ind)
        else:  # original leg/leaf
            fo += 1
            no += 1
            count -= 1
        if count == 0:
            break

    it = ind - no + 1  # index of the first group element in the tree
    io = fo - no  # first element of the gruop among original legs

    # update tree in place; tree should be a list
    del tree[it: it + no]
    for nn in parents:  # parent nodes are before deleted ones
        tree[nn] -= (no - 1)

    return it, io, no


def _unfuse_Fusion(hf):
    r""" One layer of unfuse. """
    legs, hfs = [], []
    n_init, cum = 1, 0
    for n in range(1, len(hf.tree)):
        if cum == 0:
            cum = hf.tree[n]
        if hf.tree[n] == 1:
            cum -= 1
            if cum == 0:
                legs.append(hf.legs[n_init - 1])
                hfs.append(_Fusion(tree=hf.tree[n_init: n + 1], op=hf.op[n_init: n + 1], legs=hf.legs[n_init: n]))
                n_init = n + 1
    return tuple(legs), hfs


def _consume_mfs_lowest(mfs):
    r"""
    Collects all fusions to be done in the lowest layer, based on fusion trees.
    Returns axes and new mfs.
    """
    new_mfs, axes, leg = [], [], 0
    for mf in mfs:
        if mf == (1,):
            new_mfs.append((1,))
            axes.append((leg,))
            leg += 1
        else:
            group, count = [], 0
            for nlegs in mf:  # parsing m tree to identify the lowest layer
                if nlegs > 1:
                    count = nlegs
                    for x in group:
                        axes.append((x,))
                    group = []
                else:
                    group.append(leg)
                    leg += 1
                    count -= 1
                if count == 0:
                    axes.append(tuple(group))
                    group = []
            for x in group:
                axes.append((x,))
            nt = _mf_to_ntree(mf)
            _ntree_eliminate_lowest(nt)
            new_mfs.append(_ntree_to_mf(nt))
    return tuple(axes), tuple(new_mfs)


def _ntree_eliminate_lowest(ntree):
    r""" Eliminates lowest possible layer of merges """
    if all(len(x) == 0 for x in ntree):
        ntree.clear()
    else:
        for x in ntree:
            _ntree_eliminate_lowest(x)


def _mf_to_ntree(mf):
    r""" Change linear fusion tree into nested lists. """
    ntree = []
    if mf[0] > 1:
        pos_init, cum = 1, 0
        for pos, nlegs in enumerate(mf[1:]):
            if cum == 0:
                cum = nlegs
            if nlegs == 1:
                cum -= 1
                if cum == 0:
                    ntree.append(_mf_to_ntree(mf[pos_init: pos + 2]))
                    pos_init = pos + 2
    return ntree


def _ntree_to_mf(ntree):
    """ Change nested lists into linear fusion tree. """
    mf = ()
    for subtree in ntree:
        mf = mf + _ntree_to_mf(subtree)
    nlegs = max(1, sum(x == 1 for x in mf))
    return (nlegs,) + mf
