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
""" Methods outputting data from yastn.Tensor. """
from __future__ import annotations

from functools import reduce
from numbers import Number
from operator import mul
from typing import Sequence, TYPE_CHECKING

import numpy as np

from ._algebra import add
from ._auxiliary import _clear_axes, _unpack_axes, _struct, _flatten, get_blocks, find_index
from ._legbasic import legs_from_dict_v2
from ._legs import Leg, LegMeta, legs_union, _legs_mask_needed
from ._merging import _embed_tensor
from ._yastnerror import YastnError
from ..sym import sym_none
from .._split_combine_dict import combine_data_and_meta

if TYPE_CHECKING:
    import numpy
    import torch
    from . import Tensor

__all__ = ['requires_grad']


def to_dict(a, level=2, meta=None, resolve_ops=False) -> dict:
    r"""
    Serialize YASTN tensor to a dictionary containing all the information needed to recreate the tensor.
    Complementary function is :meth:`yastn.Tensor.from_dict` or a general :meth:`yastn.from_dict`.

    Using argument `level == 2` allows robust saving with numpy.save method.

    Parameters
    ----------
    a: yastn.Tensor
        tensor to serialize.
    level: int
        Controls how much internal Tensor data and meta sub-classes are turned into basic python data structures.
        For level == 0, nothing is converted.
        For level >= 1, converts information about config and tensor block structure into python dictionaries.
        For level >= 2, turns tensor data into numpy array.
        Level == 2 (or == 1 for numpy backend) allows saving with numpy.save, which is the default.
        For level < 2, data are not copied: the dictionary, and possibly a tensor created from it, share memory with the tensor.

    meta: dict
        There is an option to provide meta-data obtained from earlier application of :meth:`yastn.Tensor.to_dict`.
        Extra zero blocks (missing in tensor) are then included in the returned 1D array
        to make it consistent with structure given in ``meta``.
        The order of data follows ``meta``, also if the tensor has a different pending transposition.
        Raises error if tensor has some blocks which are not included in ``meta`` or otherwise
        :code:`meta` does not match the tensor.

    .. note::
        :meth:`yastn.Tensor.to_dict` and :meth:`yastn.Tensor.from_dict`, together with
        :meth:`yastn.split_data_and_meta` and :meth:`yastn.combine_data_and_meta` provide mechanism
        that allows using external matrix-free methods, such as :func:`eigs` implemented in SciPy.
        See example at :ref:`examples/tensor/decomposition:combining with scipy.sparse.linalg.eigs`.
    """
    if resolve_ops:
        return a.consume_transpose().to_dict(level=level, meta=meta, resolve_ops=False)

    if level >= 1:
        config = a.config._asdict()
        config['sym'] = config['sym'].SYM_ID
        config['backend'] = config['backend'].BACKEND_ID
        hfs = tuple(hf.to_dict() for hf in a.hfs)
        struct = a.struct.to_dict()
    else:
        config = a.config
        hfs = a.hfs
        struct = a.struct

    data = a.data if level < 2 else a.config.backend.to_numpy(a.data)

    d = {'type': type(a).__name__,
         'dict_ver': 3,
         'level': level,
         'config': config,
         'data': data,
         'struct': struct,
         'trans': a.trans,
         'hfs': hfs,
         'mfs': a.mfs,
         'size': a.size}

    if meta is not None and not _match_meta(a, d, meta):
        tmp = a.config.backend.zeros(meta['size'], dtype=a.yastn_dtype, device=a.device)
        ap = type(a).from_dict(combine_data_and_meta(tmp, meta))
        try:
            a = add(a, ap, lazy_threshold=1)  # fill-in zero blocks; keeps only blocks present in a or ap
        except YastnError as e:
            raise YastnError("Tensor is inconsistent with meta: " + str(e))
        if a.trans != ap.trans:  # reorder data, so that ap.trans gives the same order of logical legs
            order = tuple(a.trans[ap.trans.index(n)] for n in range(a.ndim_n))
            a = a._replace(trans=order).consume_transpose()._replace(trans=ap.trans)
        d = a.to_dict(level=level)
        if not _match_meta(a, d, meta):
            raise YastnError("Tensor is inconsistent with meta.")
    return d


def _match_meta(a, d, meta) -> bool:
    """ Check if dictionary d of tensor a has the same structure as meta. """
    if not all(meta[k] == d[k] for k in ['type', 'dict_ver', 'config', 'trans', 'hfs', 'mfs']):
        return False
    # compare _struct, as mask in struct.to_dict() is an array
    struct = meta['struct']
    return a.struct == (_struct.from_dict(struct) if isinstance(struct, dict) else struct)


# def save_to_hdf5(a, file, path) -> None:
#     """
#     Export tensor into hdf5 type file.

#     Complementary function is :meth:`yastn.load_from_hdf5`.

#     Parameters
#     ----------
#     a : yastn.Tensor
#         tensor to export.
#     """
#     a = a.consume_transpose()
#     _d = a.config.backend.to_numpy(a._data)
#     hfs = tuple(tuple(hf) for hf in a.hfs)
#     file.create_dataset(path+'/isdiag', data=[int(a.isdiag)])
#     file.create_group(path+'/mfs/'+str(a.mfs))
#     file.create_group(path+'/hfs/'+str(hfs))
#     file.create_dataset(path+'/n', data=a.struct.n)
#     file.create_dataset(path+'/s', data=a.struct.s)
#     file.create_dataset(path+'/ts', data=a.struct.t)
#     file.create_dataset(path+'/Ds', data=a.struct.D)
#     file.create_dataset(path+'/matrix', data=_d)


############################
#    output information    #
############################


def print_properties(a, file=None):
    """
    Print a number of properties of the tensor:

        * symmetry,
        * signature,
        * total charge,
        * whether it is a diagonal tensor,
        * meta/logical rank - treating meta-fused legs as a single logical leg,
        * native rank,
        * total dimension of all existing charge sectors for each leg, treating meta-fused legs as a single leg,
        * total dimension of all existing charge sectors for native leg,
        * number of non-empty blocks
        * total number of elements across all non-empty blocks,
        * fusion tree for each leg,
        * fusion history with ``'o'`` indicating original legs, ``'m'`` meta-fusion,
          ``'p'`` hard-fusion (product), ``'s'`` blocking (sum).
    """
    print("symmetry     :", a.config.sym.SYM_ID, file=file)
    print("signature    :", a.s, file=file)  # signature
    print("charge       :", a.n, file=file)  # total charge of tensor
    print("isdiag       :", a.isdiag, file=file)
    print("dim meta     :", a.ndim, file=file)  # number of meta legs
    print("dim native   :", a.ndim_n, file=file)  # number of native legs
    print("shape meta   :", a.get_shape(native=False), file=file)
    print("shape native :", a.get_shape(native=True), file=file)
    print("no. blocks   :", a.nblocks, file=file)  # number of blocks
    print("size         :", a.size, file=file)  # total number of elements in all blocks
    st = {i: leg.history() for i, leg in enumerate(a.get_legs())}
    print("legs fusions :", st, "\n", file=file)


def __str__(a) -> str:
    legs = a.get_legs()
    ts = tuple(leg.t for leg in legs)
    Ds = tuple(leg.D for leg in legs)
    s = f"{a.config.sym.SYM_ID} s= {a.s} n= {a.n}\n"
    s += f"leg charges : {ts}\n"
    s += f"dimensions  : {Ds}"
    return s


def __repr__(a) -> str:
    """Return the string representation of the tensor."""
    return __str__(a)


def requires_grad(a) -> bool:
    """Return ``True`` if the tensor data have autograd enabled."""
    return a.config.backend.requires_grad(a._data)


def print_blocks_shape(a, file=None) -> str:
    """Print the shape of each block as a charge/shape pair."""
    for t, D in zip(a.get_blocks_charge(), a.get_blocks_shape()):
        print(f"{t} {D}", file=file)


def is_complex(a) -> bool:
    """Return ``True`` if the tensor data are complex."""
    return a.config.backend.is_complex(a._data)


def get_tensor_charge(a) -> Sequence[int]:
    """Return the tensor total charge, equivalent to :attr:`yastn.Tensor.n`."""
    return a.struct.n


def get_signature(a, native=False) -> Sequence[int]:
    """
    Return tensor signature, equivalent to :attr:`yastn.Tensor.s`.

    If ``native=True``, ignore fusion with ``mode=meta`` and return the signature of tensors's native legs, see :attr:`yastn.Tensor.s_n`.
    """
    return a.s_n if native else a.s


def get_rank(a, native=False) -> int:
    """
    Return tensor rank equivalent to :attr:`yastn.Tensor.ndim`.

    If ``native=True``, ignore fusion with ``mode=meta`` and count native legs, see :attr:`yastn.Tensor.ndim_n`.
    """
    return a.ndim_n if native else a.ndim


def get_blocks_charge(a) -> Sequence[Sequence[int]]:
    """
    Return charges of all native blocks.

    In case of product of abelian symmetries, for each block the individual symmetry
    charges are flattened into a single tuple.
    """
    bl = get_blocks(a.config.sym, a.struct)
    tset = bl.t[:, a.trans, :].reshape(bl.nblocks, a.ndim_n * a.config.sym.NSYM)
    return tuple(map(tuple, tset.tolist()))


def get_blocks_shape(a) -> Sequence[Sequence[int]]:
    """
    Shapes of all native blocks.
    """
    bl = get_blocks(a.config.sym, a.struct)
    Dset = bl.D[:, a.trans]
    return tuple(map(tuple, Dset.tolist()))


def get_shape(a, axes=None, native=False) ->  int | Sequence[int]:
    r"""
    Return effective bond dimensions as sum of dimensions along sectors for each leg.

    Parameters
    ----------
    axes : int | Sequence[int]
        indices of legs; If ``axes=None`` returns shape for all legs. The default is ``axes=None``.
    """
    if axes is None:
        axes = tuple(range(a.ndim_n if native else a.ndim))
    return_int = False
    if isinstance(axes, int):
        axes = [axes]
        return_int = True

    legs_n = []  # native legs
    legs_m = []  # number of legs forming LegMeta
    for leg in a.get_legs(axes, native=native):
        if isinstance(leg, LegMeta):
            legs_n.extend(leg.legs)
            legs_m.append(len(leg.legs))
        else:
            legs_n.append(leg)
            legs_m.append(1)
    Dtot_n = tuple(sum(leg.D) for leg in legs_n)
    Dtot_a, i = [], 0
    for dd in legs_m:
        Dtot_a.append(reduce(mul, Dtot_n[i: i+dd], 1))
        i += dd
    Dtot_a = tuple(Dtot_a)
    return Dtot_a[0] if return_int else Dtot_a


def get_dtype(a) -> 'numpy.dtype' | 'torch.dtype':
    """
    ``dtype`` of tensor data used by the backend.
    """
    return a.config.backend.get_dtype(a._data)


def __getitem__(a, key) -> 'numpy.ndarray' | 'torch.tensor':
    """
    Block corresponding to a given charge combination.

    The type of the returned tensor corresponds to specified backend, e.g.,
    :class:`numpy.ndarray` or :class:`torch.Tensor` for *NumPy* and *PyTorch* respectively.
    In case of diagonal tensor, the output is a 1D array.

    Parameters
    ----------
    key : Sequence[int] | Sequence[Sequence[int]]
        charges of the block.
    """
    try:
        key = np.array(key, dtype=np.int64).reshape(a.ndim_n, a.config.sym.NSYM)
        reverse_trans = np.argsort(a.trans)
        ukey = key[reverse_trans, :].ravel()
        bl = get_blocks(a.config.sym, a.struct)
        ind = find_index(bl.t, ukey, sorted=True)
    except ValueError as exc:
        raise YastnError('Tensor does not have the block specified by key.') from exc
    x = a._data[slice(*bl.slc[ind])]
    return x if a.isdiag else a.config.backend.permute_dims(x, bl.D[ind], a.trans)


def __contains__(a, key) -> bool:
    key = tuple(_flatten(key)) if (hasattr(key,'__iter__') or hasattr(key,'__next__')) else (key,)
    if a.isdiag and len(key) == a.config.sym.NSYM:
        key = key + key
    try:
        key = np.array(key, dtype=np.int64).reshape(a.ndim_n, a.config.sym.NSYM)
        reverse_trans = np.argsort(a.trans)
        ukey = key[reverse_trans, :].ravel()
        bl = get_blocks(a.config.sym, a.struct)
        _ = find_index(bl.t, ukey, sorted=True)
        return True
    except ValueError:
        return False


##################################################
#    output tensors info - advanced structure    #
##################################################


def get_legs(a, axes=None, native=False) -> Leg | Sequence[Leg]:
    r"""
    Return a leg or a set of legs of the tensor ``a``.

    Parameters
    ----------
    axes : int | Sequence[int] | None
        Indices of legs to retrieve. If ``None`` returns list with all legs.

    native : bool
        If ``True``, ignore fusion with ``mode=meta`` and return native legs.
        Otherwise returns meta-fused legs (if such leg fusion was performed).
        The default is ``False``.
    """
    legs = []
    if axes is None:
        axes = tuple(range(a.ndim if not native else a.ndim_n))
    multiple_legs = hasattr(axes, '__iter__')
    axes, = _clear_axes(axes)
    for ax in axes:
        nax = (ax,)
        if not native:
            nax, = _unpack_axes(a.mfs, (ax,))

        nax = tuple(a.trans[ax] for ax in nax)

        legs_ax = []
        for i in nax:
            leg = Leg(a.config, s=a.struct.legs[i].s, t=a.struct.legs[i].t, D=a.struct.legs[i].D, hf=a.hfs[i])
            legs_ax.append(leg)

        if not native and a.mfs[ax][0] > 1:
            bl = get_blocks(a.config.sym, a.struct)

            tseta = bl.t[:, nax, :].reshape(bl.nblocks, len(nax) * a.config.sym.NSYM).tolist()
            Dseta = np.prod(bl.D[:, nax], axis=1, dtype=np.int64).tolist()
            tDn = {tuple(tn): Dn for tn, Dn in zip(tseta, Dseta)}
            tDn = dict(sorted(tDn.items()))
            t, D = tuple(tDn.keys()), tuple(tDn.values())
            leg = LegMeta(a.config.sym, s=legs_ax[0].s, t=t, D=D, mf=a.mfs[ax], legs=tuple(legs_ax))
            legs.append(leg)
        else:
            legs.append(legs_ax.pop())

    return tuple(legs) if multiple_legs else legs.pop()


############################
#   Down-casting tensors   #
############################

def to_dense(a, legs=None, native=False, key=None) -> 'numpy.ndarray' | 'torch.tensor':
    r"""
    Create dense tensor corresponding to the symmetric tensor.

    The type of the returned tensor depends on the backend, i.e. ``numpy.ndarray`` or ``torch.tensor``.
    Blocks are ordered according to increasing charges on each leg, unless specified otherwise by ``key``.
    It is possible to supply a list of additional charge sectors to be included by
    explicitly specifying ``legs``.
    Specified ``legs`` should be consistent with current structure of the tensor.
    This allows to fill in extra zero blocks.

    Parameters
    ----------
    legs : dict[int, yastn.Leg]
        specify extra charge sectors on the legs by adding desired :class:`yastn.Leg`
        under legs's index into dictionary.

    native: bool
        output native tensor (ignoring meta-fusion of legs).

    key: Callable | str | None
        used in sorted(leg.charges, key=key) to fix the order of
        blocks placement in non-symmetric tensor. Pass "reverse" to reverse the order of blocks.
        The default is None, where the order is ascending in values of block's charges.
    """
    c = a.to_nonsymmetric(legs=legs, native=native, key=key)
    x = c.config.backend.clone(c._data)
    D = tuple(leg.D[0] for leg in c.struct.legs)
    x = c.config.backend.diag_create(x) if c.isdiag else x.reshape(D)
    return x


def to_numpy(a, legs=None, native=False, key=None) -> 'numpy.ndarray':
    r"""
    Create dense :class:`numpy.ndarray`` corresponding to the symmetric tensor.
    See :func:`yastn.to_dense`.
    """
    return a.config.backend.to_numpy(a.to_dense(legs=legs, native=native, key=key))


def to_raw_tensor(a) -> 'numpy.ndarray' | 'torch.tensor':
    """
    If the symmetric tensor has just a single non-empty block, return raw tensor representing
    that block.

    The type of the returned tensor depends on the backend, i.e. ``numpy.ndarray`` or ``torch.tensor``.
    In case of diagonal tensor, the output is a 1D array.
    """
    bl = get_blocks(a.config.sym, a.struct)
    if len(bl.D) == 1:
        return a._data if a.isdiag else a.config.backend.permute_dims(a._data, bl.D[0], a.trans)
    raise YastnError('Only tensor with a single block can be converted to raw tensor.')


def to_nonsymmetric(a, legs=None, native=False, key=None) -> 'Tensor':
    r"""
    Create equivalent :class:`yastn.Tensor` with no explicit symmetry. All blocks of the original
    tensor are accumulated into a single block.

    Blocks are ordered according to increasing charges on each leg, unless specified otherwise by ``key``.
    It is possible to supply a list of additional charge sectors to be included by explicitly
    specifying ``legs``. These legs should be consistent with current structure of the tensor.
    This allows to fill in extra zero blocks.

    .. note::
        YASTN structure is redundant since resulting tensor is effectively just
        a single dense block. To obtain this single dense block directly, use :meth:`yastn.Tensor.to_dense`.

    .. note::
        For a diagonal tensor, the result is diagonal, unless ``legs`` make its two legs different.

    Parameters
    ----------
    legs : dict[int, yastn.Leg]
        specify extra charge sectors on the legs by adding desired :class:`yastn.Leg`
        under legs's index into dictionary.

    native: bool
        output native tensor (ignoring meta-fusion of legs).

    key: Callable | str | None
        used in sorted(leg.charges, key=key) to fix the order of
        blocks placement in non-symmetric tensor. Pass "reverse" to reverse the order of blocks.
        The default is None, where the order is ascending in values of block's charges.
    """
    config_dense = a.config._replace(sym=sym_none)
    a = a.consume_transpose()
    #
    legs_a = list(a.get_legs(native=native))
    ndim_a = len(legs_a)  # ndim_n if native else ndim

    if legs is not None:
        if any((n < 0) or (n >= ndim_a) for n in legs.keys()):
            raise YastnError('Specified leg out of ndim')
        legs_new = {n: legs_union(legs_a[n], leg) for n, leg in legs.items()}
        if any(_legs_mask_needed(leg, legs_a[n]) for n, leg in legs_new.items()):
            a = _embed_tensor(a, legs_a, legs_new)  # mask needed
        for n, leg in legs_new.items():
            legs_a[n] = leg
        if a.isdiag and legs_a[0] != legs_a[1].conj():  # a rectangular matrix
            a = a.diag()

    legs_n = []  # native legs
    legs_m = []  # number of legs forming LegMeta
    for leg in legs_a:
        if isinstance(leg, LegMeta):
            legs_n.extend(leg.legs)
            legs_m.append(len(leg.legs))
        else:
            legs_n.append(leg)
            legs_m.append(1)

    if ndim_a == 0:  # scalar
        meta = [((0, 1), ())] if a.size > 0 else []  # there might be no blocks
    else:
        tD = []
        for leg in legs_n:
            Dlow, tDn = 0, {}
            leg_tD = leg.tD
            sorted_tn = sorted(leg_tD.keys(), key=key) if key != "reverse" else sorted(leg_tD.keys(), reverse=True)
            for tn in sorted_tn:
                Dn = leg_tD[tn]
                Dhigh = Dlow + Dn
                tDn[tn] = (Dlow, Dhigh)
                Dlow = Dhigh
            tD.append(tDn)

        bl = get_blocks(a.config.sym, a.struct)
        tset_ax = list(zip(*[bl.t[:, ax, :].reshape(bl.nblocks, a.config.sym.NSYM).tolist() for ax in range(a.ndim_n)]))
        meta = [(sl, tuple(tDn[tuple(tt)] for tDn, tt in zip(tD, t_ax))) for sl, t_ax in zip(bl.slc, tset_ax)]

    Dtot_n = tuple(sum(leg.D) for leg in legs_n)
    Dtot_a, i = [], 0
    for dd in legs_m:
        Dtot_a.append(reduce(mul, Dtot_n[i: i+dd], 1))
        i += dd
    Dtot_a = tuple(Dtot_a)

    Dtot = Dtot_n if native else Dtot_a
    c_s = a.get_signature(native)
    c_t = ((),)
    c_D = (Dtot,)

    if a.isdiag:
        Dtot = Dtot[:1]
        Dtot_n = Dtot_n[:-1]
        meta = [(sl, D[:1]) for sl, D in meta]


    meta = [list(_flatten(x)) for x in meta]
    ndim = a.ndim_n - a.isdiag
    meta = np.array(meta, dtype=np.int64).reshape(len(meta), 2 + 2 * ndim)
    meta_dt = np.dtype([
        ('slo', np.int64, (2,)),
        ('Dss',  np.int64, (ndim, 2))])
    meta = meta.view(meta_dt).reshape(-1)

    c_legs = legs_from_dict_v2({"s": c_s, "n": (), "t": c_t, "D": c_D})
    c_struct = _struct(legs=c_legs, n=(), isdiag=a.isdiag)
    data = a.config.backend.merge_to_dense(a._data, Dtot_n, meta)
    return a._replace(config=config_dense, struct=c_struct, data=data, mfs=None, hfs=None, trans=None)


def _check_not_fermionic(config, name):
    r"""
    Raise :class:`yastn.YastnError` if ``config`` is fermionic.

    Swap gates act trivially on non-symmetric tensors, so fermionic signs would be lost in
    tensor network structures converted with ``to_nonsymmetric``.
    """
    f = config.fermionic
    if any(f) if isinstance(f, tuple) else bool(f):
        raise YastnError(f"{name}.to_nonsymmetric() is not supported for fermionic config; "
                         "swap gates act trivially on non-symmetric tensors.")


def _to_nonsymmetric_unfused(a, axes=(), legs=None, native=False, key=None) -> 'Tensor':
    r"""
    :meth:`yastn.Tensor.to_nonsymmetric` keeping the hard fusion of the legs listed in ``axes``.

    Each hard-fused leg in ``axes`` is unfused (one level), the tensor is converted with
    :meth:`yastn.Tensor.to_nonsymmetric`, and the resulting dense legs are fused back with ``mode='hard'``.
    The dense fused leg then has the same structure as a hard fusion of separately converted
    constituent legs. Legs in ``axes`` that are not hard-fused, and all other legs, are converted as they are;
    axes beyond the rank of the tensor are ignored.

    ``legs`` is passed to :meth:`yastn.Tensor.to_nonsymmetric`, with keys being axes of the original
    tensor; it should not include the legs that get unfused.
    """
    fused = sorted({ax for ax in axes if ax < a.ndim and a.get_legs(axes=ax).is_fused()}, reverse=True)
    if not fused:
        return a.to_nonsymmetric(legs=legs, native=native, key=key)
    if legs is not None and any(ax in fused for ax in legs):
        raise YastnError("legs cannot be specified for the legs that are unfused.")
    splits = {}  # original axis -> number of legs it is unfused into
    for ax in fused:  # from the highest axis down, so lower indices stay valid
        ndim = a.ndim
        a = a.unfuse_legs(axes=ax)
        splits[ax] = a.ndim - ndim + 1
    if legs is not None:  # shift the axes by the extra legs created by unfusing at lower axes
        legs = {ax + sum(n - 1 for f, n in splits.items() if f < ax): leg for ax, leg in legs.items()}
    a = a.to_nonsymmetric(legs=legs, native=native, key=key)
    groups, ax_new = [], 0
    for ax in range(a.ndim - sum(n - 1 for n in splits.values())):
        n = splits.get(ax, 1)
        groups.append(tuple(range(ax_new, ax_new + n)) if n > 1 else ax_new)
        ax_new += n
    return a.fuse_legs(axes=tuple(groups), mode='hard')


def zero_of_dtype(a):
    """ Return zero scalar of the instance specified by backend and dtype. """
    return a.config.backend.zeros((), dtype=a.yastn_dtype, device=a.device)


def to_number(a) -> Number:
    r"""
    Assuming the symmetric tensor has just a single non-empty block of total dimension one,
    return this element as a scalar.

    The type of the scalar is given by the backend.
    For empty tensor returns `0`.

    .. note::
        This operation preserves autograd.
    """
    size = a.size
    if size == 1:
        x = a.config.backend.first_element(a._data)
    elif size == 0:
        x = a.zero_of_dtype()
    else:
        raise YastnError('Only single-element (symmetric) Tensor can be converted to scalar')
    return x


def item(a) -> float:
    """
    Assuming the symmetric tensor has just a single non-empty block of total dimension one,
    return this element as standard Python scalar.

    For empty tensor returns :math:`0`.
    """
    size = a.config.backend.get_size(a._data)
    if size == 1:
        return a.config.backend.item(a._data)
    if size == 0:
        return 0
    raise YastnError("Only single-element (symmetric) Tensor can be converted to scalar")
