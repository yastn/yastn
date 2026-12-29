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
""" Testing and controls. """
from itertools import chain

import numpy as np

from ._auxiliary import _flatten, _unpack_axes, _struct, _test_charges_range, get_blocks
from ._yastnerror import YastnError

__all__ = ['are_independent', 'is_consistent', 'YastnError']


def _test_can_be_combined(a, b):
    """Check if config's of two tensors allow for performing operations mixing them. """
    if type(a) is not type(b):
        raise YastnError('Operation requires two yastn.Tensor-s')
    if a.config.sym.SYM_ID != b.config.sym.SYM_ID:
        raise YastnError('Two tensors have different symmetry rules.')
    if a.config.fermionic != b.config.fermionic:
        raise YastnError('Two tensors have different assigment of fermionic statistics.')
    if a.config.backend.BACKEND_ID != b.config.backend.BACKEND_ID:
        raise YastnError('Two tensors have different backends.')


def _unpack_trans_test_axes_pair(a, b, sgn=1, axes=None):
    """
    Test if legs of a in axes[0] and legs ob b in axes[1] have matching signature and fusion structures.
    sgn in (-1, 1) is the sign of required match between signatures.

    Return meta-unfused axes (after application of trans) and information if hard-fusion mask will be required.
    """

    if axes is None:
        if a.ndim != b.ndim:
            raise YastnError('Tensors have different number of legs.')
        axes = (tuple(range(a.ndim)), tuple(range(b.ndim)))
        ua = tuple(range(a.ndim_n))
        ub = tuple(range(b.ndim_n))
    else:
        if len(axes[0]) != len(axes[1]):
            raise YastnError('axes[0] and axes[1] indicate different number of legs.')
        sa0, sa1 = set(axes[0]), set(axes[1])
        if len(sa0) != len(axes[0]) or len(sa1) != len(axes[1]):
            raise YastnError('Repeated axis in axes[0] or axes[1].')
        if sa0 - set(range(a.ndim)) or sa1 - set(range(b.ndim)):
            raise YastnError('Axis outside of tensor ndim.')
        ua, = _unpack_axes(a.mfs, axes[0])
        ub, = _unpack_axes(b.mfs, axes[1])

    # transpose axes
    haxes = (tuple(a.trans[ax] for ax in ua),
             tuple(b.trans[ax] for ax in ub))

    if not all(a.struct.legs[i1].s == sgn * b.struct.legs[i2].s for i1, i2 in zip(*haxes)):
        raise YastnError('Signatures do not match.')

    if any(a.mfs[i1] != b.mfs[i2] for i1, i2 in zip(*axes)):
        raise YastnError('Indicated axes of two tensors have different number of meta-fused legs or sub-fusions order.')

    mask_needed = False  # for hard-fused legs
    for i1, i2 in zip(*haxes):
        if a.hfs[i1].tree != b.hfs[i2].tree or a.hfs[i1].op != b.hfs[i2].op:
            raise YastnError('Indicated axes of two tensors have different number of hard-fused legs or sub-fusions order.')
        if any(leg1.s != sgn * leg2.s for leg1, leg2 in zip(a.hfs[i1].legs, b.hfs[i2].legs)):
            raise YastnError('Signatures of hard-fused legs do not match.')
        if any(leg1.t != leg2.t or leg1.D != leg2.D for leg1, leg2 in zip(a.hfs[i1].legs, b.hfs[i2].legs)):
            mask_needed = True
    return mask_needed, haxes


def _test_axes_all(a, axes, native=False):
    axes = tuple(_flatten(axes))
    ndim = a.ndim_n if native else a.ndim
    if ndim != len(axes) or sorted(set(axes)) != list(range(ndim)):
        raise YastnError('Provided axes do not match tensor ndim.')


def are_independent(a, b, independent=True):
    """
    Test if all elements of two yastn tensors are independent objects in memory.
    """
    test = []
    test.append(a is not b)
    test.append(a._data is not b._data)
    test.append(a.config.backend.is_independent(a._data, b._data))
    return all(test) == independent


def is_consistent(a):
    """
    Test if yastn tensor does not contain inconsistent structures.

    Checks that the size of data follows from the legs, charges on the legs are sorted, in the natural range
    of the symmetry, and appear in some block (if there are any blocks), and that information
    about transposition and fusions matches the legs.
    Raises an exception if this is not the case. Otherwise, returns ``True``.
    """
    sym = a.config.sym
    bl = get_blocks(sym, a.struct)
    assert a.config.backend.get_shape(a._data) == (bl.size,)
    assert isinstance(a.struct, _struct)
    assert a.struct.is_consistent()
    assert isinstance(a.hfs, tuple)
    assert all(hf.is_consistent() for hf in a.hfs)
    assert isinstance(a.mfs, tuple)
    assert all(isinstance(mf, tuple) and all(isinstance(x, int) for x in mf) for mf in a.mfs)
    #
    assert len(a.struct.n) == sym.NSYM
    for leg in chain(a.struct.legs, *(hf.legs for hf in a.hfs)):
        assert all(len(t) == sym.NSYM for t in leg.t)
        _test_charges_range(sym, leg.t)
    if bl.nblocks > 0:  # e.g., add_leg to a tensor without blocks gives a leg with a charge
        assert all(np.all(np.bincount(bl.coords[:, n], minlength=len(leg.t))) for n, leg in enumerate(a.struct.legs))
    #
    assert sorted(a.trans) == list(range(a.ndim_n))
    assert all(mf.count(1) == mf[0] for mf in a.mfs)
    assert sum(mf[0] for mf in a.mfs) == a.ndim_n
    assert len(a.hfs) == a.ndim_n
    assert all(hf.is_consistent_with_leg(sym, leg) for hf, leg in zip(a.hfs, a.struct.legs))
    if a.isdiag:
        assert not any(hf.is_fused() for hf in a.hfs)
        assert a.mfs == ((1,), (1,))
    return True
