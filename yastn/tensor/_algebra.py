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
""" Linear operations and operations on a single yastn.Tensor. """
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from ._auxiliary import _struct, get_blocks, find_matching_indices, _compress_slices, get_trimmed_struct, convert_to_tuples_and_slices
from ._legs import legs_union
from ._merging import _embed_tensor
from ._tests import YastnError, _test_can_be_combined, _unpack_trans_test_axes_pair
from .._cache_registry import DEFAULT_CACHE_SIZE
from .._profile import active_flop_tracer

if TYPE_CHECKING:
    from . import Tensor

__all__ = ['add', 'real', 'imag', 'sqrt', 'rsqrt', 'reciprocal', 'exp', 'bitwise_not', 'clip', 'allclose']


def __add__(a, b) -> 'Tensor':
    """
    Add two tensors, use: :math:`a + b`.

    Signatures and total charges of two tensors should match.
    """
    (a, b), hfs = _pre_addition(a, b)
    metas, size, struct_new = _meta_addition(a.config.sym, a.struct, b.struct,
                                             lazy_threshold=a.config.lazy_threshold)
    if active_flop_tracer() is not None:  # tracing: keep the struct of the sum, skip the data op
        data = a._data[:0] + b._data[:0]
    else:
        data = a.config.backend.add((a._data, b._data), metas, size)
    out = a._replace(hfs=hfs, struct=struct_new, data=data)
    return out


def __sub__(a, b) -> 'Tensor':
    """
    Subtract two tensors, use: :math:`a - b`.

    Signatures and total charges of two tensors should match.
    """
    (a, b), hfs = _pre_addition(a, b)
    metas, size, struct_new = _meta_addition(a.config.sym, a.struct, b.struct,
                                             lazy_threshold=a.config.lazy_threshold)
    if active_flop_tracer() is not None:  # tracing: keep the struct of the difference, skip the data op
        data = a._data[:0] - b._data[:0]
    else:
        data = a.config.backend.sub(a._data, b._data, metas, size)
    out = a._replace(hfs=hfs, struct=struct_new, data=data)
    return out


def add(*tensors, amplitudes=None, lazy_threshold=None, **kwargs) -> 'Tensor':
    r"""
    Linear combination of tensors with given amplitudes, :math:`\sum_i amplitudes[i] tensors[i]`.

    Parameters
    ----------
    tensors: Sequence[yastn.Tensor]
        Signatures and total charges of all tensors should match.

    amplitudes: None | Sequence[Number]
        If ``None``, all amplitudes are assumed to be one.
        Otherwise, the number of tensors and amplitudes should be the same.
        Individual amplitude can be ``None``, which gives the same result as ``1``
        but without an extra multiplication.

    lazy_threshold: None | float
        As in :meth:`yastn.tensordot`: if the blocks filled by the ``tensors`` are fewer than this
        fraction of the blocks allowed by the merged legs, the result stores only the filled ones.
        ``None`` takes the value from the tensors' config.
    """
    if amplitudes is not None:
        if len(tensors) != len(amplitudes):
            raise YastnError("Number of tensors and amplitudes do not match.")
        tensors = [v * amp if amp is not None else v for v, amp in zip(tensors, amplitudes)]

    if len(tensors) == 1:
        return tensors[0]

    tensors, hfs = _pre_addition(*tensors)
    structs = [a.struct for a in tensors]
    if lazy_threshold is None:
        lazy_threshold = tensors[0].config.lazy_threshold
    metas, size, struct_new = _meta_addition(tensors[0].config.sym, *structs, lazy_threshold=lazy_threshold)
    if active_flop_tracer() is not None:  # tracing: keep the struct change, skip the data op
        data = sum(v._data[:0] for v in tensors)
    else:
        data = tensors[0].config.backend.add([v._data for v in tensors], metas, size)
    out = tensors[0]._replace(hfs=hfs, struct=struct_new, data=data)
    return out


def _pre_addition(*tensors):
    """Test and prepare tensors before addition."""
    for ten in tensors[1:]:
        _test_can_be_combined(tensors[0], ten)

    if len(set(ten.trans for ten in tensors)) > 1:  # if ten.trans differ
        tensors = [ten.consume_transpose() for ten in tensors]

    mask_needed = False
    a = tensors[0]
    for b in tensors[1:]:
        if a.struct.n != b.struct.n:
            raise YastnError('Tensor charges do not match.')
        if a.isdiag != b.isdiag:
            raise YastnError('Cannot add diagonal tensor to non-diagonal tensor.')
        mask_needed_ab, _ = _unpack_trans_test_axes_pair(a, b, sgn=1)
        mask_needed = mask_needed or mask_needed_ab

    if mask_needed:
        # _embed_tensor requires that the order of legs matches the native order in struct and hfs
        tensors = [ten.consume_transpose() for ten in tensors]
        legss = [tensor.get_legs(native=True) for tensor in tensors]
        ulegs = {n: legs_union(*(legs[n] for legs in legss)) for n in range(a.ndim_n)}
        hfs = tuple(ulegs[n].hf for n in range(a.ndim_n))
        tensors = [_embed_tensor(tensor, legs, ulegs) for tensor, legs in zip(tensors, legss)]
    else:
        hfs = a.hfs

    return tensors, hfs


@lru_cache(maxsize=DEFAULT_CACHE_SIZE)
def _meta_addition(sym, *structs, lazy_threshold=None):
    """Prepare backend metadata and the resulting tensor structure for addition.

    The result's legs are the union of the inputs' legs.  With ``lazy_threshold`` the rule of
    tensordot applies: if the blocks the inputs fill are fewer than that fraction of the blocks
    the legs allow, the result keeps only those (a mask) instead of zero blocks for the rest."""
    if all(structs[0] == struct for struct in structs[1:]):
        bl_new = get_blocks(sym, structs[0])
        size = bl_new.size
        meta = ((slice(0, size), slice(0, size)),)
        metas = [meta] * len(structs)
        return metas, size, structs[0]

    ndim = len(structs[0].legs)  # nlegs
    legs_new = []
    for n in range(ndim):
        leg = structs[0].legs[n]
        for struct in structs[1:]:
            try:
                leg = leg.union(struct.legs[n], isdiag=structs[0].isdiag)
            except ValueError:
                raise YastnError('Bond dimensions of some charges do not match.')
        legs_new.append(leg)

    struct_new = _struct(legs=tuple(legs_new), n=structs[0].n, isdiag=structs[0].isdiag)
    struct_new = get_trimmed_struct(sym, struct_new)
    bl_new = get_blocks(sym, struct_new)
    bls_old = [get_blocks(sym, struct) for struct in structs]
    matches = [find_matching_indices(bl_new.t, bl.t) for bl in bls_old]  # (in the result, in the input)
    if lazy_threshold and not struct_new.isdiag and bl_new.nblocks:
        filled = np.unique(np.concatenate([ind_n for ind_n, _ in matches]))
        if 0 < len(filled) < lazy_threshold * bl_new.nblocks:
            struct_new = struct_new.mask_from_ind(sym, bl_new.nblocks, filled)
            bl_new = get_blocks(sym, struct_new)
            matches = [find_matching_indices(bl_new.t, bl.t) for bl in bls_old]  # the result's slices moved

    meta_dt = np.dtype([
        ('sln', np.int64, (2,)),
        ('slo', np.int64, (2,))])

    metas = []
    for struct, bl_old, (ind_n, ind_o) in zip(structs, bls_old, matches):
        meta = np.column_stack([bl_new.slc[ind_n], bl_old.slc[ind_o]])
        if struct.isdiag:
            dd = np.minimum(meta[:, 1] - meta[:, 0], meta[:, 3] - meta[:, 2])
            meta[:, 1] = meta[:, 0] + dd
            meta[:, 3] = meta[:, 2] + dd
        meta = _compress_slices(meta)
        meta = meta.view(meta_dt).reshape(-1)
        meta = convert_to_tuples_and_slices(meta)
        metas.append(meta)

    return metas, bl_new.size, struct_new


def allclose(a, b, rtol=1e-13, atol=1e-13) -> bool:
    """
    Check if `a` and `b` are identical within a desired tolerance.
    To be :code:`True`, all tensors' blocks and merge history have to be identical.
    If this condition is satisfied, execute :code:`backend.allclose` function
    to compare tensors' data.

    Note that if two tensors differ by zero blocks, the function returns :code:`False`.
    To resolve such differences, use :code:`(a - b).norm() < tol`

    Parameters
    ----------
    a, b: yastn.Tensor
        Tensor for comparison.

    rtol, atol: float
        Desired relative and absolute precision.
    """
    if a.struct != b.struct or a.hfs != b.hfs or a.mfs != b.mfs or a.trans != b.trans:
        return False
    return a.config.backend.allclose(a._data, b._data, rtol, atol)


def __lt__(a, number) -> 'Tensor[bool]':
    """
    Logical tensor with elements less-than a number (if it makes sense for backend data tensors),
    use: `mask = tensor < number`

    Intended for diagonal tensor to be applied as a truncation mask.
    """
    data = a._data < number
    return a._replace(data=data)


def __gt__(a, number) -> 'Tensor[bool]':
    """
    Logical tensor with elements greater-than a number (if it makes sense for backend data tensors),
    use: `mask = tensor > number`

    Intended for diagonal tensor to be applied as a truncation mask.
    """
    data = a._data > number
    return a._replace(data=data)


def __le__(a, number) -> 'Tensor[bool]':
    """
    Logical tensor with elements less-than-or-equal-to a number (if it makes sense for backend data tensors),
    use: `mask = tensor <= number`

    Intended for diagonal tensor to be applied as a truncation mask.
    """
    data = a._data <= number
    return a._replace(data=data)


def __ge__(a, number) -> 'Tensor[bool]':
    """
    Logical tensor with elements greater-than-or-equal-to a number (if it makes sense for backend data tensors),
    use: `mask = tensor >= number`

    Intended for diagonal tensor to be applied as a truncation mask.
    """
    data = a._data >= number
    return a._replace(data=data)


def __mul__(a, number) -> 'Tensor':
    """ Multiply tensor by a number, use: `number * tensor`. """
    data = a._data * number
    if a.config.backend.get_size(data) != a.config.backend.get_size(a._data):
        raise YastnError("Multiplication cannot change data size; broadcasting not supported.")
    return a._replace(data=data)


def __rmul__(a, number) -> 'Tensor':
    """ Multiply tensor by a number, use: `tensor * number`. """
    return a.__mul__(number)


def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
    """ This is to circumvent problems with `np.float64 * Mps`. """
    if ufunc.__name__ == 'multiply':
        lhs, rhs = inputs
        return rhs.__mul__(lhs)
    raise YastnError(f"Only np.float * Mps is supported; {ufunc.__name__} was called.")


def __neg__(a) -> 'Tensor':
    """ Multiply tensor by -1, use: `-tensor`. """
    return a.__mul__(-1)


def __pow__(a, exponent) -> 'Tensor':
    """ Element-wise exponent of tensor, use: `tensor ** exponent`. """
    data = a._data ** exponent
    if a.config.backend.get_size(data) != a.config.backend.get_size(a._data):
        raise YastnError("Exponent cannot change data size; broadcasting not supported.")
    return a._replace(data=data)


def __truediv__(a, number) -> 'Tensor':
    """ Divide tensor by a scalar, use: `tensor / number`. """
    data = a._data / number
    if a.config.backend.get_size(data) != a.config.backend.get_size(a._data):
        raise YastnError("truediv cannot change data size; broadcasting not supported.")
    return a._replace(data=data)


def __abs__(a) -> 'Tensor':
    r"""
    Return tensor with element-wise absolute values.

    Can be called on tensor as ``abs(tensor)``.
    """
    data = a.config.backend.absolute(a._data)
    return a._replace(data=data)


def real(a) -> 'Tensor':
    r"""
    Return tensor with imaginary part set to zero.

    .. note::
        Follows the behavior of the :meth:`backend.real()`
        when it comes to creating a new copy of the data or handling datatype :code:`dtype`.
    """
    data = a.config.backend.real(a._data)
    return a._replace(data=data)


def imag(a) -> 'Tensor':
    r"""
    Return tensor with real part set to zero.

    .. note::
        Follows the behavior of the :meth:`backend.imag()`
        when it comes to creating a new copy of the data or handling datatype :code:`dtype`.
    """
    data = a.config.backend.imag(a._data)
    return a._replace(data=data)


def sqrt(a) -> 'Tensor':
    """ Return tensor after applying element-wise square root for each tensor element. """
    data = a.config.backend.sqrt(a._data)
    return a._replace(data=data)


def rsqrt(a, cutoff=0) -> 'Tensor':
    """
    Return element-wise operation `1/sqrt(tensor)`.

    The tensor elements with absolute value below the cutoff are set to zero.

    Parameters
    ----------
    cutoff: real scalar
        (element-wise) cutoff for inversion
    """
    data = a.config.backend.rsqrt(a._data, cutoff=cutoff)
    return a._replace(data=data)


def reciprocal(a, cutoff=0) -> 'Tensor':
    """
    Return element-wise operation `1/tensor`.

    The tensor elements with absolute value below the cutoff are set to zero.

    Parameters
    ----------
    cutoff: real scalar
        (element-wise) cutoff for inversion
    """
    data = a.config.backend.reciprocal(a._data, cutoff=cutoff)
    return a._replace(data=data)


def exp(a, step=1.) -> 'Tensor':
    r"""
    Return element-wise `\exp(step * tensor)`.

    .. note::
        This applies only to non-empty blocks of tensor
    """
    data = a.config.backend.exp(a._data, step)
    return a._replace(data=data)


def bitwise_not(a) -> 'Tensor[bool]':
    r"""
    Return tensor after applying bitwise not on each tensor element.

    .. note::
        Operation applies only to non-empty blocks of tensor with tensor data dtype
        that allows for bitwise operation, i.e. intended for
        masks used to truncate tensor legs.
    """
    data = a.config.backend.bitwise_not(a._data)
    return a._replace(data=data)


def clip(a, a_min=None, a_max=None) -> 'Tensor':
    r"""
    Return element-wise `min(max(tensor, a_min), a_max)`,
    limiting tensor elements to the interval `[a_min, a_max]`.

    At least one of the bounds has to be provided; the other one is then not applied.
    For `a_min > a_max`, the upper bound takes precedence and all elements are set to `a_max`.

    Not supported for complex and bool tensors.

    .. note::
        This applies only to non-empty blocks of tensor.
        In particular, `a_min` does not raise the elements of structurally absent blocks,
        which remain zero.

    Parameters
    ----------
    a_min, a_max: real scalar
        lower and upper bound for tensor elements
    """
    if a_min is None and a_max is None:
        raise YastnError("clip requires at least one of a_min, a_max.")
    if a.is_complex():
        raise YastnError("clip is not supported for complex tensors.")
    if a.yastn_dtype == 'bool':
        raise YastnError("clip is not supported for bool tensors.")
    data = a.config.backend.clip(a._data, a_min=a_min, a_max=a_max)
    return a._replace(data=data)
