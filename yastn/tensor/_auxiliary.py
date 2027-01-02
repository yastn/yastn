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
""" Auxiliary functions used by yastn.Tensor. """
from __future__ import annotations

import hashlib
from functools import lru_cache
from itertools import accumulate, chain, starmap
from math import prod
from typing import NamedTuple, Sequence

import numpy as np

from ..sym import sym_none, sym_SU2xU1
from ._legbasic import LegBasic
from ._yastnerror import YastnError
from .._profile import nsys_profile
from .._cache_registry import register_cache

__all__ = ['_config', '_struct', 'get_blocks', 'hash_blocks', 'sign_canonical_order', 'swap_charges',
           'find_matching_indices', 'find_matching_block_keys', 'HashedMask', '_compress_slices',
           'convert_to_tuples_and_slices']


class _config(NamedTuple):
    backend: any = None
    sym: any = sym_none
    fermionic: tuple = False
    default_device: str = 'cpu'
    default_dtype: str = 'float64'
    default_fusion: str = 'hard'
    force_fusion: str = None
    tensordot_policy: str = 'fuse_contracted'
    meta_tensordot_policy: str = 'auto'
    lazy_threshold: float= None
    # 0 does not use lazy, default for cutensor backend;
    # 1 uses lazy whenever possible;
    # for (0, 1) uses lazy when the fraction of
    # eliminated blocks exceeds lazy_threshold


class HashedMask:
    __slots__ = ('_arr', '_hash')
    _NONE_HASH = hash(None)

    def __init__(self, arr):
        if arr is None or sum(arr) == len(arr):  # no mask, or all True
            self._arr = None
            self._hash = self._NONE_HASH
        else:
            if isinstance(arr, (tuple, list)):
                arr = np.array(arr, dtype=bool)
            arr.flags.writeable = False
            self._arr = arr
            self._hash = hash(arr.data.tobytes())

    @property
    def array(self) -> np.ndarray | None:
        return self._arr

    def tolist(self) -> np.ndarray | None:
        return self._arr if self._arr is None else self._arr.tolist()

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other) -> bool:
        if not isinstance(other, HashedMask):
            return False
        if self is other:
            return True
        if self._hash != other._hash:
            return False
        if self._arr is None or other._arr is None:
            return self._arr is other._arr
        return np.array_equal(self._arr, other._arr)


class _struct(NamedTuple):
    legs: tuple = ()  # tuple[LegBasic]
    n: tuple = ()  # tensor charge
    isdiag: bool = False  # isdiag
    mask: HashedMask = HashedMask(None)
    channels: tuple = ()  # optional fusion-channel label per unmasked block

    def replace(self, **kwargs):
        if 'mask' in kwargs and not isinstance(kwargs['mask'], HashedMask):
            kwargs['mask'] = HashedMask(kwargs['mask'])
        if 'legs' in kwargs and not isinstance(kwargs['legs'], tuple):
            kwargs['legs'] = tuple(kwargs['legs'])
        if 'channels' in kwargs and not isinstance(kwargs['channels'], tuple):
            kwargs['channels'] = tuple(kwargs['channels'])
        return self._replace(**kwargs)

    def mask_from_ind(self, nblocks, ind):
        mask = np.zeros(nblocks, dtype=bool)
        mask[ind] = True
        return self.replace(mask=mask)

    def to_dict(self):
        r""" Serializes _struct to dictionary. """
        return {'type': type(self).__name__,
                'dict_ver': 2,
                'legs': tuple(leg.to_dict() for leg in self.legs),
                'n': self.n,
                'isdiag': self.isdiag,
                'mask': self.mask.array,
                'channels': self.channels}

    @classmethod
    def from_dict(cls, d):
        r""" De-serializes _struct from the dictionary ``d``. """
        if 'dict_ver' not in d:  # legacy serialization before version tags
            legs = tuple(LegBasic.from_dict(leg) for leg in d['legs'])
            return cls(legs=legs, n=d['n'], isdiag=d['isdiag'], mask=HashedMask(d.get('mask')),
                       channels=tuple(d.get('channels', ())))
        if d['dict_ver'] in (1, 2):
            if cls.__name__ != d['type']:
                raise YastnError(f"{cls.__name__} does not match d['type'] == {d['type']}")
            legs = tuple(LegBasic.from_dict(leg) for leg in d['legs'])
            mask = HashedMask(d['mask'])
            return cls(legs=legs, n=d['n'], isdiag=d['isdiag'], mask=mask,
                       channels=tuple(d.get('channels', ())))
        raise YastnError(f"_struct.to_dict with dict_ver = {d['dict_ver']} not supported")

    def is_consistent(self):
        assert isinstance(self, _struct)
        assert isinstance(self.legs, tuple)
        assert all(leg.is_consistent() for leg in self.legs)
        assert isinstance(self.n, tuple)
        assert all(isinstance(x, int) for x in self.n)
        assert isinstance(self.isdiag, bool)
        assert isinstance(self.channels, tuple)
        assert all(isinstance(path, tuple) and all(isinstance(x, int) for x in path)
                   for path in self.channels)
        return True


class _blocks(NamedTuple):
    t: np.array = None  # list of block charges nblocks x ndim_n x nsym
    D: np.array = None  # list of block shapes  nblocks x ndim_n
    slc: np.array = None  # list of block slices nblocks x 2
    size: int = 0  # data size
    nblocks: int = 0  # number of blocks
    coords: np.array = None  # list of block coordinates
    channels: tuple = ()  # fusion-channel label included in block identity


def hash_blocks(bl, out=str) -> str | bytes:
    """
    Persistent, cross-process hash of a NamedTuple whose fields are either
    hashable Python objects or numpy arrays (e.g. :class:`_blocks`).

    The digest is stable across interpreter runs. Array fields are hashed by
    content together with their shape and dtype; contiguity is canonicalized so
    that equivalent C-/F-ordered arrays yield the same digest.
    """
    h = hashlib.blake2b()
    for v in bl:
        if isinstance(v, np.ndarray):
            v = np.ascontiguousarray(v)
            h.update(str(v.shape).encode())
            h.update(v.dtype.str.encode())
            h.update(v.tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest() if out is str else h.digest()


def _flatten(nested_iterator):
    for item in nested_iterator:
        try:
            yield from _flatten(item)
        except TypeError:
            yield item


def _unpack_axes(mfs, *args):
    """ Unpack meta axes into native axes based on ``a.mfs``. """
    clegs = tuple(accumulate(x[0] for x in mfs))
    return tuple(tuple(chain(*(range(clegs[ii] - mfs[ii][0], clegs[ii]) for ii in axes))) for axes in args)


def _clear_axes(*args):
    return ((axis,) if isinstance(axis, int) else tuple(axis) for axis in args)


def _unpack_legs(legs):
    """ Return native legs and mfs. """
    ulegs, mfs = [], []
    for leg in legs:
        if hasattr(leg, 'mf'):  # meta-fused
            mfs.append(leg.mf)
            ulegs.extend(leg.legs)
        else:  # _Leg
            mfs.append((1,))
            ulegs.append(leg)
    return tuple(ulegs), tuple(mfs)


def _compress_slices(meta):
    if len(meta) == 0:
        return meta
    s1, s2 = meta.shape
    c2 = s2 // 2
    slcs = meta.reshape(s1, c2, 2).transpose((1, 0, 2))
    inds = np.any(slcs[:, 1:, 0] != slcs[:, :-1, 1], axis=0)
    mask = np.ones((s1, 2), dtype=bool)
    mask[1:, 0] = inds
    mask[:-1, 1] = inds
    mask = mask.reshape(2 * s1)
    n1 = np.sum(inds) + 1
    slcs = slcs.reshape(c2, 2 * s1)
    joined_slcs = slcs[:, mask].reshape(c2, n1, 2).transpose((1, 0, 2))
    return np.ascontiguousarray(joined_slcs.reshape(n1, s2))


def swap_charges(charges_0, charges_1, fss) -> int:
    """ Calculates a sign accumulated while swapping lists of charges. """
    if not fss:
        return 1
    t0 = np.array(charges_0, dtype=np.int64)
    t1 = np.array(charges_1, dtype=np.int64)
    if fss is True:
        return 1 - 2 * (np.sum(t0 * t1, dtype=np.int64).item() % 2)
    return 1 - 2 * (np.sum((t0 * t1)[:, fss], dtype=np.int64).item() % 2)


def sign_canonical_order(*operators, sites=None, f_ordered=None) -> int:
    """
    Calculates a sign corresponding to the commutation of operators into canonical order,
    where the corresponding sites get ordered according to fermionic order.
    We assume that in canonical ordering, the operators at sites appearing
    later in the fermionic order are applied first.

    For instance, consider operators O, P at sites=(s0, s1),
    which corresponds to a product operator Q = O_s0 P_s1.
    If s0 <= s1 in fermionic order, then the sign is 1.
    If s1 < s0 in fermionic order, Q = sign * P_s1 O_s0,
    where the sign follows from swapping the charges carried by O and P.
    Operators at the same site are not swapped.

    Parameters
    ----------
    operators: Sequence[yastn.Tensor]
        List of local operators to calculate <O_s0 Ps_s1 ...>.

    sites: Sequence[Sites]
        A list of sites [s0, s1, ...] matching the operators.

    f_order: Callable
        Function with 2 arguments, telling whether 2 sites are fermionically ordered.
    """

    if not operators or not operators[0].config.fermionic:
        return 1

    sites = list(sites)
    # operators = list(operators)
    charges = [op.n for op in operators]

    charges_0, charges_1 = [], []

    while sites:
        first_ind, first_site = 0, sites[0]
        for ind, site in enumerate(sites[1:], start=1):
            if not f_ordered(first_site, site):
                first_ind, first_site = ind, site
        sites.pop(first_ind)
        c1 = charges.pop(first_ind)
        for c0 in charges[:first_ind]:
            charges_0.append(c0)
            charges_1.append(c1)

    if len(charges_0) == 0:
        return 1
    return swap_charges(charges_0, charges_1, operators[0].config.fermionic)


#: Identical fusion-channel rows recur across the block tables of sibling
#: structures (permuted legs, revised masks, evolving bonds), so the rows are
#: deduplicated through a bounded insertion-ordered pool and shared as the same
#: immutable tuple objects. This keeps the ``channels`` API and its hashing
#: semantics unchanged while avoiding one Python-int tuple per block per table.
_channel_rows: dict = {}
_CHANNEL_ROWS_MAX = 1 << 20
_channel_row_hits = 0


def intern_channel_row(row):
    """Return the shared tuple equal to ``row`` (bounded insertion-ordered pool)."""
    global _channel_row_hits
    pooled = _channel_rows.get(row)
    if pooled is not None:
        _channel_row_hits += 1
        return pooled
    if len(_channel_rows) >= _CHANNEL_ROWS_MAX:
        # Drop the oldest half; tuples are immutable, so eviction is safe at any time.
        for key in list(_channel_rows)[: _CHANNEL_ROWS_MAX // 2]:
            del _channel_rows[key]
    _channel_rows[row] = row
    return row


def channel_rows_stats():
    """``(hits, pooled_rows)`` of the channel-row pool; diagnostics only."""
    return _channel_row_hits, len(_channel_rows)


def _su2xu1_topology(tblocks, iblocks, taxes, saxes, n):
    """Orient each leg sector once, then expand rows in fusion-path order."""
    sym = sym_SU2xU1
    signs = sym._validate_signatures(len(taxes), saxes, 1)
    target = sym.canonical_charge(n)
    oriented = tuple(tuple(map(sym.canonical_charge if sign == 1 else sym.conj_charge, sectors))
                     for sign, sectors in zip(signs, taxes))
    # Inputs to the signed-path cache are now validated Python integer pairs.
    # Bound temporary Python lists even for large external-sector products.
    lookup = sym._signed_fusion_paths_cached
    counts, channels = [], []
    from . import _merging
    threads = _merging.get_num_threads_cpp()
    native = _merging._load_swap_native() if threads and len(taxes) >= 3 and len(iblocks) >= 32 else None
    for start in range(0, len(iblocks), 4096):
        if hasattr(native, 'topology') and all(abs(x) < (1 << 63) for x in target):
            batch = native.topology(tblocks[start:start + 4096], tuple(map(int, signs)), *target, threads)
            if batch is not None:
                counts.extend(batch[0])
                channels.extend(map(intern_channel_row, batch[1]))
                continue
        for coords in iblocks[start:start + 4096].tolist():
            paths = lookup(tuple(leg[i] for leg, i in zip(oriented, coords)), target)
            counts.append(len(paths))
            for path in paths:
                channels.append(intern_channel_row(tuple(chain.from_iterable(path))))

    if all(count == 1 for count in counts):
        # Keep the writeability flags of the charge-only cache unchanged.
        tblocks, iblocks = tblocks.view(), iblocks.view()
    else:
        repeats = np.asarray(counts, dtype=np.intp)
        tblocks = tblocks.repeat(repeats, axis=0)
        iblocks = iblocks.repeat(repeats, axis=0)
    tblocks.setflags(write=False)
    iblocks.setflags(write=False)
    return tblocks, iblocks, tuple(channels)


@register_cache(key='get_blocks_topology')
@lru_cache(maxsize=128)
@nsys_profile
def _get_blocks_topology(sym, taxes, saxes, n):
    """Non-Abelian channel expansion, independent of dimensions and filters.

    Keys retain the symmetry, full charges, signatures and total charge.
    Arrays are shared by structures with different D, channels or masks and
    must remain read-only. Bound the number of retained unfiltered topologies
    separately from the complete block-table cache.
    """
    tblocks, iblocks = get_blocks_charges_all(sym, taxes, saxes, n)
    if sym is sym_SU2xU1:
        return _su2xu1_topology(tblocks, iblocks, taxes, saxes, n)
    expanded_t, expanded_i, channels = [], [], []
    for charges, coords in zip(tblocks, iblocks):
        paths = sym.signed_fusion_paths(tuple(map(tuple, charges)), n, saxes)
        for path in paths:
            expanded_t.append(charges)
            expanded_i.append(coords)
            channels.append(intern_channel_row(tuple(
                x for charge in path
                for x in (charge if isinstance(charge, tuple) else (charge,)))))
    ndim = len(taxes)
    tblocks = np.asarray(expanded_t, dtype=np.int64).reshape(len(expanded_t), ndim, sym.NSYM)
    iblocks = np.asarray(expanded_i, dtype=np.int64).reshape(len(expanded_i), ndim)
    tblocks.setflags(write=False)
    iblocks.setflags(write=False)
    return tblocks, iblocks, tuple(channels)


@lru_cache(maxsize=1024)
@nsys_profile
def get_blocks(sym, struct) -> _blocks:
    """
    Generate all allowed block charges, their dimensions, slices, coordinates and total size.
    """
    saxes = tuple(leg.s for leg in struct.legs)
    taxes = tuple(leg.t for leg in struct.legs)
    if getattr(sym, 'IS_ABELIAN', True):
        tblocks, iblocks = get_blocks_charges_all(sym, taxes, saxes, struct.n)
        channels = ((),) * len(tblocks)
    else:
        tblocks, iblocks, channels = _get_blocks_topology(sym, taxes, saxes, struct.n)
        if struct.channels:
            allowed = set(struct.channels)
            keep = np.fromiter((path in allowed for path in channels), dtype=bool, count=len(channels))
            tblocks, iblocks = tblocks[keep], iblocks[keep]
            channels = tuple(path for path, flag in zip(channels, keep) if flag)

    if struct.mask.array is not None:
        tblocks = tblocks[struct.mask.array]
        iblocks = iblocks[struct.mask.array]
        channels = tuple(path for path, keep in zip(channels, struct.mask.array) if keep)

    Dblocks = np.empty(iblocks.shape, dtype=np.int64)
    for i, leg in enumerate(struct.legs):
        Dax = np.array(leg.D, dtype=np.int64)
        Dblocks[:, i] = Dax[iblocks[:, i]]

    nblocks = len(iblocks)
    #
    slices = np.zeros((nblocks, 2), dtype=np.int64)
    Dp = Dblocks[:, 0] if struct.isdiag else np.prod(Dblocks, axis=1, dtype=np.int64)
    np.cumsum(Dp, out=slices[:, 1])
    slices[1:, 0] = slices[:-1, 1]
    size = np.sum(Dp, dtype=np.int64).item()
    #
    return _blocks(t=tblocks, D=Dblocks, slc=slices, size=size, nblocks=nblocks,
                   coords=iblocks, channels=channels)


@nsys_profile
def get_trimmed_struct(sym, struct, sub_legs=None):
    # A non-Abelian mask indexes channel-resolved blocks, while
    # get_blocks_charges_all() below enumerates charge tuples before their
    # fusion-path expansion.  Reapplying such a mask to the latter is both
    # dimensionally wrong and would discard the distinction between two
    # channels carrying identical external charges.  A masked lazy tensor is
    # allowed to retain unused leg sectors, so no further leg trimming is
    # necessary in this case.
    if (not getattr(sym, 'IS_ABELIAN', True) and sub_legs is None
            and struct.mask.array is not None):
        return struct
    if (not getattr(sym, 'IS_ABELIAN', True) and sub_legs is not None
            and struct.mask.array is not None):
        # Non-Abelian masks enumerate (external charges, fusion channel)
        # blocks.  Reusing them in the charge-only trimming engine gives a
        # mask of the wrong length once a contracted leg is intersected.
        # Build the narrowed unmasked candidate first, then retain precisely
        # the channel-resolved keys present in the original masked structure.
        old = get_blocks(sym, struct)
        candidate = get_trimmed_struct(
            sym, _struct(legs=tuple(sub_legs), n=struct.n,
                         isdiag=struct.isdiag))
        new = get_blocks(sym, candidate)
        old_keys = {(tuple(t.reshape(-1).tolist()), tuple(c))
                    for t, c in zip(old.t, old.channels)}
        keep = [i for i, (t, c) in enumerate(zip(new.t, new.channels))
                if (tuple(t.reshape(-1).tolist()), tuple(c)) in old_keys]
        return candidate.mask_from_ind(new.nblocks, keep)
    saxes = tuple(int(leg.s) for leg in struct.legs)
    # taxes_full = tuple(leg.t for leg in struct.legs)
    # taxes_full = tuple(tuple(tt for tt, d in zip(leg.t, leg.D) if d > 0) for leg in struct.legs)
    taxes_full = tuple(tuple(tuple(map(int, tt)) for tt, d in zip(leg.t, leg.D) if d > 0) for leg in struct.legs)
    if sub_legs is None:
        taxes_sub = taxes_full
    else:
        # taxes_sub = tuple(leg.t for leg in sub_legs)
        taxes_sub = tuple(tuple(tuple(map(int, tt)) for tt, d in zip(leg.t, leg.D) if d > 0) for leg in sub_legs)
    taxes_new, mask_sub = get_trimmed_struct_engine(sym, taxes_full, saxes, struct.n, struct.mask, taxes_sub)
    legs_old = struct.legs if sub_legs is None else sub_legs  # use sub_legs to update bond dims e.g. in mask
    legs_new = tuple(leg.trim(tax) for leg, tax in zip(legs_old, taxes_new))
    return _struct(legs=tuple(legs_new), n=struct.n, isdiag=struct.isdiag, mask=mask_sub)


@lru_cache(maxsize=1024)
@nsys_profile
def get_trimmed_struct_engine(sym, taxes_full, saxes, n, mask, taxes_sub):
    #
    tblocks_full, _ = get_blocks_charges_all(sym, taxes_full, saxes, n)
    if mask.array is not None:
        tblocks_full = tblocks_full[mask.array]
    #
    tblocks_sub, iblocks_sub = get_blocks_charges_all(sym, taxes_sub, saxes, n)
    inds_sub = find_matching_indices(tblocks_sub, tblocks_full, both=False)
    iblocks_sub = iblocks_sub[inds_sub]
    icharges_sub = [np.unique(iblocks_sub[:, i]).tolist() for i in range(len(taxes_sub))]
    taxes_new = tuple(tuple(tax[i] for i in inds) for tax, inds in zip(taxes_sub, icharges_sub))

    if taxes_new != taxes_sub:
        return get_trimmed_struct_engine(sym, taxes_full, saxes, n, mask, taxes_new)

    if mask.array is not None:
        mask_sub = np.zeros(len(tblocks_sub), dtype=bool)
        mask_sub[inds_sub] = True
        mask_sub = HashedMask(mask_sub)
    else:
        mask_sub = mask

    return taxes_new, mask_sub


def _product_indices(sizes):
    """ Indices of the cartesian product of ``range(n)``, in lexicographic (C) order. """
    if len(sizes) == 0:
        return np.zeros((1, 0), dtype=np.int64)
    return np.indices(sizes, dtype=np.int64).reshape(len(sizes), -1).T


def _row_view(a):
    """ 1d structured view of the rows of a 2d array, so that rows can be sorted and searched. """
    a = np.ascontiguousarray(a)
    return a.view([(f'f{i}', a.dtype) for i in range(a.shape[1])]).ravel()


def _group_charges(sym, tarr, s, axes):
    """ Cartesian product of charges on ``axes``: indices, charges, and what they fuse to. """
    indices = _product_indices([len(tarr[i]) for i in axes])
    t = np.empty((len(indices), len(axes), sym.NSYM), dtype=np.int64)
    for i, ax in enumerate(axes):
        t[:, i, :] = tarr[ax][indices[:, i], :]
    return indices, t, sym.fuse(t, np.array([s[ax] for ax in axes], dtype=np.int64), 1)


@lru_cache(maxsize=1024)
@nsys_profile
def get_blocks_charges_all(sym, taxes: Sequence[Sequence[int]], s: Sequence[int], n: Sequence[int]):
    """
    Params
    ------
    taxes: List of lists of charges for each leg
    """
    if not getattr(sym, 'IS_ABELIAN', True):
        return _get_blocks_charges_nonabelian(sym, taxes, s, n)

    _SPLIT_MIN = 4096
    nsym = sym.NSYM
    ndim = len(taxes)
    sizes = [len(tax) for tax in taxes]

    if 0 in sizes:  # a leg carrying no charges admits no blocks
        return (np.zeros((0, ndim, nsym), dtype=np.int64),
                np.zeros((0, ndim), dtype=np.int64))

    tarr = tuple(np.array(tax, dtype=np.int64).reshape(len(tax), nsym) for tax in taxes)

    # Enumerating every combination of charges costs prod(sizes), i.e. exponentially many in the
    # rank, while only a small fraction of them fuses to n. Instead, split the legs into two
    # groups of comparable size, enumerate each group on its own -- about sqrt(prod(sizes))
    # combinations each -- and join the two groups on the charge they have to share.
    h = ndim if nsym == 0 or prod(sizes) <= _SPLIT_MIN else \
        min((max(prod(sizes[:c]), prod(sizes[c:])), c) for c in range(ndim + 1))[1]

    lind, lt, lfused = _group_charges(sym, tarr, s, range(h))

    if h == ndim:  # a single group, so filter it directly
        ind = np.all(lfused == np.array(n, dtype=np.int64), axis=1)
        tblocks, iblocks = lt[ind], lind[ind]
    elif sym.add_charges(n) != tuple(n):
        # fused charges are canonical representatives of their sector, so a non-canonical n
        # is matched by none of them
        tblocks = np.zeros((0, ndim, nsym), dtype=np.int64)
        iblocks = np.zeros((0, ndim), dtype=np.int64)
    else:
        rind, rt, rfused = _group_charges(sym, tarr, s, range(h, ndim))

        # charge the first group has to carry to complete each combination of the second, n - r
        nt = np.broadcast_to(np.array(n, dtype=np.int64), (len(rfused), nsym))
        rneed = sym.fuse(np.stack([nt, rfused], axis=1), np.array([1, -1], dtype=np.int64), 1)

        # join the groups on that charge, keeping the lexicographic order of the indices
        order = np.argsort(_row_view(rneed), kind='stable')
        rkeys = _row_view(rneed[order])
        lkeys = _row_view(lfused)
        lo = np.searchsorted(rkeys, lkeys, side='left')
        counts = np.searchsorted(rkeys, lkeys, side='right') - lo

        nblocks = int(counts.sum())
        starts = np.zeros(len(counts), dtype=np.int64)
        np.cumsum(counts[:-1], out=starts[1:])
        # ragged gather: for each row of the first group, its matches in their original order
        lsel = np.repeat(np.arange(len(lind), dtype=np.int64), counts)
        rsel = order[np.repeat(lo - starts, counts) + np.arange(nblocks, dtype=np.int64)]

        iblocks = np.empty((nblocks, ndim), dtype=np.int64)
        iblocks[:, :h], iblocks[:, h:] = lind[lsel], rind[rsel]
        tblocks = np.empty((nblocks, ndim, nsym), dtype=np.int64)
        tblocks[:, :h], tblocks[:, h:] = lt[lsel], rt[rsel]

    return tblocks, iblocks


def _get_blocks_charges_nonabelian(sym, taxes, signatures, n):
    """Enumerate irrep combinations admitted by a non-Abelian selection rule.

    Outer multiplicities belong to the tensor fusion tree and are intentionally
    not duplicated here; this routine only selects external-leg sectors.
    """
    nsym, ndim = sym.NSYM, len(taxes)
    sizes = tuple(len(tax) for tax in taxes)
    if 0 in sizes:
        return (np.zeros((0, ndim, nsym), dtype=np.int64),
                np.zeros((0, ndim), dtype=np.int64))
    if sym.SYM_ID == 'SU2xU1':
        # Select additive charges before constructing the spin-sector product.
        # The Abelian enumerator also preserves repeated q labels and leg order.
        from ..sym import sym_U1
        particle_taxes = tuple(tuple((t[1],) for t in tax) for tax in taxes)
        _, iblocks = get_blocks_charges_all(sym_U1, particle_taxes, signatures, (n[1],))
    else:
        iblocks = _product_indices(sizes)
    tblocks = np.empty((len(iblocks), ndim, nsym), dtype=np.int64)
    for axis, tax in enumerate(taxes):
        values = np.asarray(tax, dtype=np.int64).reshape(len(tax), nsym)
        tblocks[:, axis, :] = values[iblocks[:, axis]]
    if sym.SYM_ID in ('SU2', 'SU2xU1'):
        # A product of spins contains every doubled spin between the polygon
        # lower bound and their sum, in steps of two. No path enumeration is
        # needed to decide whether an external-sector combination is allowed.
        spins = tblocks[:, :, 0]
        total = np.sum(spins, axis=1)
        lower = np.maximum(2 * np.max(spins, axis=1, initial=0) - total, total % 2)
        keep = (lower <= n[0]) & (n[0] <= total) & ((total - n[0]) % 2 == 0)
    else:
        keep = np.fromiter((sym.can_fuse(tuple(map(tuple, row)), n, signatures=signatures) for row in tblocks),
                           dtype=bool, count=len(tblocks))
    return tblocks[keep], iblocks[keep]


def find_index(tset, tt, sorted=True):
    rs, *cs = tset.shape
    cp = np.prod(cs, dtype=np.int64)
    if not isinstance(tt, np.ndarray):
        tt = np.array(tt, dtype=np.int64)
    if cp == 0 and rs == 1 and tt.size == 0:
        return 0
    elif cp > 0 and rs > 0:
        tset = tset.reshape(rs, cp)
        tt = tt.reshape(cp)
        struct_dt = np.dtype([('', tset.dtype)] * cp)
        tset_view = np.ascontiguousarray(tset).view(struct_dt).ravel()
        tt_view = np.ascontiguousarray(tt).view(struct_dt).ravel()
        if not sorted:
            ind = np.where(tset_view == tt_view)[0]
            if len(ind) == 1:
                return ind[0]
        else:
            ind = np.searchsorted(tset_view, tt_view)[0]
            if ind < len(tset) and np.array_equal(tset[ind], tt):
                return ind
    raise ValueError()


def argsort_t(tset):
    rs, *cs = tset.shape
    cp = np.prod(cs, dtype=np.int64)
    if rs == 0:
        return np.array([], dtype=np.int64)
    if cp == 0 and rs == 1:
        return np.array([0], dtype=np.int64)
    tset = tset.reshape(rs, cp)
    struct_dt = np.dtype([('', tset.dtype)] * cp)
    tset_view = np.ascontiguousarray(tset).view(struct_dt).ravel()
    return np.argsort(tset_view)


def _encode_rows_shared(tsets):
    """
    Order-preserving int64 keys for the rows of each 2-D array in ``tsets`` (all sharing the
    same number of columns), computed over the shared per-column value set so that equal rows
    across arrays receive equal keys. Returns a list of 1-D int64 key arrays (one per input),
    or ``None`` if the mixed-radix key space would overflow int64.

    The encoding is monotonic w.r.t. the per-column lexicographic order used by
    ``np.unique(..., axis=0)`` and by a ``[('', dt)] * ncols`` structured-dtype view (column 0
    most significant, numeric per column). Hence an input already sorted in that order yields
    an ascending key array, so ``np.searchsorted`` on it stays valid. Charge blocks are small
    integers with few distinct values per column, so the key space usually fits comfortably.
    """
    cp = tsets[0].shape[1]
    sizes = [len(t) for t in tsets]
    if cp == 0:  # zero-width rows: a single (empty) class
        keys = np.zeros(sum(sizes), dtype=np.int64)
    else:
        stacked = np.concatenate(tsets, axis=0) if len(tsets) > 1 else tsets[0]
        ranks, radices, prod = [], [], 1
        for j in range(cp):
            u, inv = np.unique(stacked[:, j], return_inverse=True)  # per-column ranks preserve order
            ranks.append(inv.reshape(-1))
            radices.append(len(u))
            prod *= len(u)
            if prod >= (1 << 62):
                return None
        keys = np.zeros(sum(sizes), dtype=np.int64)
        w = 1
        for j in range(cp - 1, -1, -1):  # column 0 carries the largest weight (most significant)
            keys += ranks[j] * w
            w *= radices[j]
    out, off = [], 0
    for s in sizes:
        out.append(keys[off: off + s])
        off += s
    return out


def _row_keys_pair(t1, t2):
    """
    A comparable-and-searchsortable 1-D key per row of ``t1`` / ``t2`` (same #columns).
    Uses the fast order-preserving int64 encoding, falling back to a structured-dtype view
    of the raw rows when the int64 key space would overflow. In both cases keys of ``t1`` and
    ``t2`` share an ordering, and ``t1`` sorted by rows implies its keys are ascending.
    """
    enc = _encode_rows_shared([t1, t2])
    if enc is not None:
        return enc[0], enc[1]
    struct_dt = np.dtype([('', t1.dtype)] * t1.shape[1])
    return (np.ascontiguousarray(t1).view(struct_dt).ravel(),
            np.ascontiguousarray(t2).view(struct_dt).ravel())


@nsys_profile
def find_matching_indices(tset1, tset2, both=True):
    rs1, *cs1 = tset1.shape
    rs2, *cs2 = tset2.shape
    assert cs1 == cs2, "Sanity check. Contact developers."
    cp = np.prod(cs1, dtype=np.int64)
    if cp == 0 and rs1 == 1 and rs2 == 1:
        ind1 = ind2 = np.array([0], dtype=np.int64)
    elif cp > 0 and rs1 > 0 and rs2 > 0:
        v1, v2 = _row_keys_pair(tset1.reshape(rs1, cp), tset2.reshape(rs2, cp))
        ind1 = np.searchsorted(v1, v2)
        mask = ind1 < rs1
        safe_ind = np.where(mask, ind1, 0)
        mask = mask & (v1[safe_ind] == v2)
        ind1 = ind1[mask]
        if both:
            ind2 = np.flatnonzero(mask)
    else:
        ind1 = ind2 = np.array([], dtype=np.int64)
    return (ind1, ind2) if both else ind1


def find_matching_block_keys(tset1, channels1, tset2, channels2, both=True):
    """Match block identities ``(charges, fusion_channel)``.

    Empty channel labels use the original optimized matcher exactly.  The
    explicit-channel path intentionally favors clarity; channel-bearing block
    counts are normally small compared with dense block dimensions.
    """
    channels1, channels2 = tuple(channels1), tuple(channels2)
    if not any(channels1) and not any(channels2):
        return find_matching_indices(tset1, tset2, both=both)
    rs1, rs2 = len(tset1), len(tset2)
    lookup = {(tuple(tset1[i].reshape(-1).tolist()), channels1[i]): i for i in range(rs1)}
    pairs = [(lookup[(tuple(tset2[j].reshape(-1).tolist()), channels2[j])], j)
             for j in range(rs2)
             if (tuple(tset2[j].reshape(-1).tolist()), channels2[j]) in lookup]
    ind1 = np.asarray([x[0] for x in pairs], dtype=np.int64)
    if both:
        return ind1, np.asarray([x[1] for x in pairs], dtype=np.int64)
    return ind1


def convert_to_tuples_and_slices(arr):
    tmp = []
    for name in arr.dtype.names:
        col = arr[name].tolist()
        if "ssl" in name:
            tmp.append([tuple(starmap(slice, xs)) for xs in col])
        elif "sl" in name:
            tmp.append(list(starmap(slice, col)))
        elif arr[name].ndim > 1:
            tmp.append(list(map(tuple, col)))
        else:
            tmp.append(col)
    return list(zip(*tmp))
