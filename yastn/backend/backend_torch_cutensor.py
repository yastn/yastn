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
from contextlib import nullcontext
from typing import Sequence, Union
import numpy as np
import torch
import tapp_torch  # noqa: F401 -- required extension; fail early if missing
from .._profile import nsys_profile
from .backend_torch import *  # noqa: F401 -- re-export the torch backend API
from .backend_torch import mp as mp  # noqa: F401 -- used by distributed CTMRG, outside __all__


BACKEND_ID = "torch_cutensor"

from tapp_torch.ops import descriptor_cache_stats, plan_cache_stats  # noqa: F401 -- exposed as backend attributes


def _on_device(x):
    """ cuTENSOR launches on the current CUDA device whatever the device of its operands. """
    return torch.cuda.device(x.device) if x.is_cuda else nullcontext()


def tensordot_bs(Adata, Bdata, *args):
    dtype = torch.promote_types(Bdata.dtype, Adata.dtype)
    if Adata.dtype != dtype:
        Adata = Adata.to(dtype=dtype)
    if Bdata.dtype != dtype:
        Bdata = Bdata.to(dtype=dtype)
    with _on_device(Adata):
        return torch.ops.tapp_torch.tensordot_bs(Adata, Bdata, *args)

@nsys_profile
def tensordot_dense(Adata, Bdata, DA, DB, nin_a, nin_b, modes_out):
    dtype = torch.promote_types(Bdata.dtype, Adata.dtype)
    if Adata.dtype != dtype:
        Adata = Adata.to(dtype=dtype)
    if Bdata.dtype != dtype:
        Bdata = Bdata.to(dtype=dtype)
    Adata = Adata.reshape(DA)
    Bdata = Bdata.reshape(DB)
    with _on_device(Adata):
        return torch.ops.tapp_torch.tensordot(Adata, Bdata, nin_a, nin_b, modes_out).reshape(-1)


@nsys_profile
def tensordot_bs_v2(
    a: torch.Tensor, b: torch.Tensor,
    nin_a: Sequence[int], nin_b: Sequence[int],
    a_numSectionsPerMode : Sequence[int], 
    a_sectionExtents : Sequence[int], # flattened list of section extents for each mode of a
    a_coords : Union[torch.Tensor, np.ndarray], # 1D int64, flattened non-zero block coordinates
    a_strides: Union[torch.Tensor, np.ndarray], # 1D int64, flattened strides for each non-zero block
    a_offsets: Union[torch.Tensor, np.ndarray], # int64
    b_numSectionsPerMode, b_sectionExtents, b_coords, b_strides, b_offsets,
    c_numSectionsPerMode, c_sectionExtents, c_coords, c_strides, c_offsets,
    modes_out: Sequence[int], hashes_int64: Sequence[int]):

    # from_numpy is no-copy
    # contiguous is no-op if the tensor is already contiguous
    def _as_tensor(v):
        return torch.from_numpy(v).contiguous() if isinstance(v, np.ndarray) else v

    a_coords, a_strides, a_offsets = _as_tensor(a_coords), _as_tensor(a_strides), _as_tensor(a_offsets)
    b_coords, b_strides, b_offsets = _as_tensor(b_coords), _as_tensor(b_strides), _as_tensor(b_offsets)
    c_coords, c_strides, c_offsets = _as_tensor(c_coords), _as_tensor(c_strides), _as_tensor(c_offsets)

    dtype = torch.promote_types(a.dtype, b.dtype)
    a = a.to(dtype=dtype)
    b = b.to(dtype=dtype)

    # Signature 
    #
    # A: Tensor, B: Tensor,
    # contracted_modes_A: List[int], contracted_modes_B: List[int],
    # a_numSectionsPerMode: List[int], a_sectionExtents: List[int],
    # a_blocks: Tensor, a_strides: Tensor, a_offsets: Tensor,
    # b_numSectionsPerMode: List[int], b_sectionExtents: List[int],
    # b_blocks: Tensor, b_strides: Tensor, b_offsets: Tensor,
    # c_numSectionsPerMode: List[int], c_sectionExtents: List[int],
    # c_blocks: Tensor, c_strides: Tensor, c_offsets: Tensor,
    # modes_out: Optional[List[int]] = None, key_flags: int = 0
    #
    # with all but A,B Tensor arguments being CPU Tensors of int64
    #
    if a.is_cuda and a.device.index and hashes_int64:
        # TAPP caches cuTENSOR descriptors and plans under these digests (8 words per tensor) alone, while a
        # plan belongs to the device it was made on. Fold the device in so each GPU gets its own entries;
        # not needed once TAPP keys its caches by device.
        hashes_int64 = [h ^ a.device.index if k % 8 == 0 else h for k, h in enumerate(hashes_int64)]
    with _on_device(a):
        res = torch.ops.tapp_torch.tensordot_bs_v2(a, b, nin_a, nin_b,
            a_numSectionsPerMode, a_sectionExtents, a_coords, a_strides, a_offsets,
            b_numSectionsPerMode, b_sectionExtents, b_coords, b_strides, b_offsets,
            c_numSectionsPerMode, c_sectionExtents, c_coords, c_strides, c_offsets,
            modes_out, hashes_int64)
    return res