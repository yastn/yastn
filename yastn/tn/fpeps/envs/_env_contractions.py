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
import contextvars
import logging
from typing import Sequence

from ....initialize import ones, eye
from ....tensor import tensordot, Leg, Tensor, ncon, YastnError
from .._geometry import Site

log = logging.getLogger(__name__)

__all__ = ['hair_t', 'hair_l', 'hair_b', 'hair_r',
           'cor_tl', 'cor_bl', 'cor_br', 'cor_tr',
           'edge_t', 'edge_l', 'edge_b', 'edge_r',
           'append_vec_tl', 'append_vec_tr',
           'append_vec_bl', 'append_vec_br',
           'corner2x2',
           'tensors_from_psi', 'cut_into_hairs',
           'identity_boundary', 'trivial_peps_tensor',
           'update_env_fetch_args', 'update_env_dir']


def trivial_peps_tensor(config):
    triv = ones(config, legs=[Leg(config, t=(config.sym.zero(),), D=(1,))])
    for s in (-1, 1, 1, -1):
        triv = triv.add_leg(axis=0, s=s)
    return triv


def tensors_from_psi(d, psi):
    if any(v is None for v in d.values()):
        triv = trivial_peps_tensor(psi.config)
    for k, v in d.items():
        d[k] = triv if v is None else psi[v]


def identity_boundary(config, leg):
    if leg.is_fused():
        return eye(config, legs=leg.unfuse_leg(), isdiag=False).fuse_legs(axes=[(0, 1)])
    else:
        return ones(config, legs=[leg])


def cut_into_hairs(A):
    """ rank-one approximation of a tensor into hairs """
    hl, _, hr = A.svd_with_truncation(axes=(0, 1), D_total=1)
    hl = hl.remove_leg(axis=1).unfuse_legs(axes=0).transpose(axes=(1, 0))
    hr = hr.remove_leg(axis=0).unfuse_legs(axes=0).transpose(axes=(1, 0))
    return hl, hr


def hair_t(A_bra, ht=None, hl=None, hr=None, A_ket=None):
    """ top hair tensor """
    if A_ket is None:
        A_ket = A_bra  # t l b r sa
    if hr is not None:
        A_ket = ncon([hr, A_ket], [(-3, 1), (-0, -1, -2, 1, -4)])
    if hl is not None:
        A_ket = ncon([hl, A_ket], [(-1, 1), (-0, 1, -2, -3, -4)])
    if ht is not None:
        A_ket = ncon([ht, A_ket], [(-0, 1), (1, -1, -2, -3, -4)])
    return tensordot(A_bra.conj(), A_ket, axes=((0, 1, 3, 4), (0, 1, 3, 4)))  # b' b


def hair_l(A_bra, ht=None, hl=None, hb=None, A_ket=None):
    """ left hair tensor """
    if A_ket is None:
        A_ket = A_bra  # t l b r sa
    if hb is not None:
        A_ket = ncon([hb, A_ket], [(-2, 1), (-0, -1, 1, -3, -4)])
    if hl is not None:
        A_ket = ncon([hl, A_ket], [(-1, 1), (-0, 1, -2, -3, -4)])
    if ht is not None:
        A_ket = ncon([ht, A_ket], [(-0, 1), (1, -1, -2, -3, -4)])
    return tensordot(A_bra.conj(), A_ket, axes=((0, 1, 2, 4), (0, 1, 2, 4)))  # r' r


def hair_b(A_bra, hl=None, hb=None, hr=None, A_ket=None):
    """ bottom hair tensor """
    if A_ket is None:
        A_ket = A_bra  # t l b r sa
    if hr is not None:
        A_ket = ncon([hr, A_ket], [(-3, 1), (-0, -1, -2, 1, -4)])
    if hb is not None:
        A_ket = ncon([hb, A_ket], [(-2, 1), (-0, -1, 1, -3, -4)])
    if hl is not None:
        A_ket = ncon([hl, A_ket], [(-1, 1), (-0, 1, -2, -3, -4)])
    return tensordot(A_bra.conj(), A_ket, axes=((1, 2, 3, 4), (1, 2, 3, 4)))  # t' t


def hair_r(A_bra, ht=None, hb=None, hr=None, A_ket=None):
    """ right hair tensor """
    if A_ket is None:
        A_ket = A_bra  # t l b r sa
    if hr is not None:
        A_ket = ncon([hr, A_ket], [(-3, 1), (-0, -1, -2, 1, -4)])
    if hb is not None:
        A_ket = ncon([hb, A_ket], [(-2, 1), (-0, -1, 1, -3, -4)])
    if ht is not None:
        A_ket = ncon([ht, A_ket], [(-0, 1), (1, -1, -2, -3, -4)])
    return tensordot(A_bra.conj(), A_ket, axes=((0, 2, 3, 4), (0, 2, 3, 4)))  # l' l

#
# Initialization of corner and edge tensors from PEPS on-site tensor

def cor_tl(A_bra, ht=None, hl=None, A_ket=None):
    """ top-left corner tensor """
    if A_ket is None:
        A_ket = A_bra  # t l b r sa
    if hl is not None:
        A_ket = ncon([hl, A_ket], [(-1, 1), (-0, 1, -2, -3, -4)])
    if ht is not None:
        A_ket = ncon([ht, A_ket], [(-0, 1), (1, -1, -2, -3, -4)])
    ctl = tensordot(A_bra, A_ket.conj(), axes=((0, 1, 4), (0, 1, 4)))  # b r b' r'
    ctl = ctl.swap_gate(axes=((0, 2), 3))  # b b' X r'
    return ctl.fuse_legs(axes=((0, 2), (1, 3)))  # [b b'] [r r']


def cor_bl(A_bra, hb=None, hl=None, A_ket=None):
    """ bottom-left corner tensor """
    if A_ket is None:
        A_ket = A_bra  # t l b r sa
    if hb is not None:
        A_ket = ncon([hb, A_ket], [(-2, 1), (-0, -1, 1, -3, -4)])
    if hl is not None:
        A_ket = ncon([hl, A_ket], [(-1, 1), (-0, 1, -2, -3, -4)])
    cbl = tensordot(A_bra, A_ket.conj(), axes=((1, 2, 4), (1, 2, 4)))  # t r t' r'
    return cbl.fuse_legs(axes=((1, 3), (0, 2)))  # [r r'] [t t']


def cor_br(A_bra, hb=None, hr=None, A_ket=None):
    """ bottom-right corner tensor """
    if A_ket is None:
        A_ket = A_bra  # t l b r sa
    if hr is not None:
        A_ket = ncon([hr, A_ket], [(-3, 1), (-0, -1, -2, 1, -4)])
    if hb is not None:
        A_ket = ncon([hb, A_ket], [(-2, 1), (-0, -1, 1, -3, -4)])
    cbr = tensordot(A_bra, A_ket.conj(), axes=((2, 3, 4), (2, 3, 4)))  # t l t' l'
    cbr = cbr.swap_gate(axes=((1, 3), 2))  # l l' X t'
    return cbr.fuse_legs(axes=((0, 2), (1, 3)))  # [t t'] [l l']


def cor_tr(A_bra, ht=None, hr=None, A_ket=None):
    """ top-right corner tensor """
    A_bra = A_bra.swap_gate(axes=(0, 1, 2, 3))  # t X l, b X r
    A_ket = A_bra if A_ket is None else A_ket.swap_gate(axes=(0, 1, 2, 3))  # t X l, b X r
    if hr is not None:
        A_ket = ncon([hr, A_ket], [(-3, 1), (-0, -1, -2, 1, -4)])
    if ht is not None:
        A_ket = ncon([ht, A_ket], [(-0, 1), (1, -1, -2, -3, -4)])
    ctr = tensordot(A_bra, A_ket.conj(), axes=((0, 3, 4), (0, 3, 4)))  # l b l' b'
    return ctr.fuse_legs(axes=((0, 2), (1, 3)))  # [l l'] [b b']


def edge_l(A_bra, hl=None, A_ket=None):
    """ left edge tensor where left legs of double-layer A tensors can be contracted with hl """
    if A_ket is None:
        A_ket = A_bra  # t l b r sa
    if hl is not None:
        A_ket = ncon([hl, A_ket], [(-1, 1), (-0, 1, -2, -3, -4)])
    egl = tensordot(A_bra, A_ket.conj(), axes=((1, 4), (1, 4)))  # t b r t' b' r'
    egl = egl.swap_gate(axes=((1, 4), 5))  # b b' X r'
    return egl.fuse_legs(axes=((1, 4), (2, 5), (0, 3)))  # [b b'] [r r'] [t t']


def edge_t(A_bra, ht=None, A_ket=None):
    """ top edge tensor where top legs of double-layer A tensors can be contracted with ht """
    A_bra = A_bra.swap_gate(axes=(0, 1))  # t X l
    A_ket = A_bra if A_ket is None else A_ket.swap_gate(axes=(0, 1))  # t X l
    if ht is not None:
        A_ket = ncon([ht, A_ket], [(-0, 1), (1, -1, -2, -3, -4)])
    egt = tensordot(A_bra, A_ket.conj(), axes=((0, 4), (0, 4)))  # l b r l' b' r'
    egt = egt.swap_gate(axes=((1, 4), 5))  # b b' X r'
    return egt.fuse_legs(axes=((0, 3), (1, 4), (2, 5))) # [l l'] [b b'] [r r']


def edge_r(A_bra, hr=None, A_ket=None):
    """ right edge tensor where right legs of double-layer A tensors can be contracted with hr """
    A_bra = A_bra.swap_gate(axes=(2, 3))  # b X r
    A_ket = A_bra if A_ket is None else A_ket.swap_gate(axes=(2, 3))  # b X r
    if hr is not None:
        A_ket = ncon([hr, A_ket], [(-3, 1), (-0, -1, -2, 1, -4)])
    egr = tensordot(A_bra, A_ket.conj(), axes=((3, 4), (3, 4)))  # t l b t' l' b'
    egr = egr.swap_gate(axes=((1, 4), 3))  # l l' X t'
    return egr.fuse_legs(axes=((0, 3), (1, 4), (2, 5)))  # [t t'] [l l'] [b b']


def edge_b(A_bra, hb=None, A_ket=None):  # A = [t l] [b r] s;  hb = b' b
    """ bottom edge tensor where bottom legs of double-layer A tensors can be contracted with hb """
    if A_ket is None:
        A_ket = A_bra  # t l b r sa
    if hb is not None:
        A_ket = ncon([hb, A_ket], [(-2, 1), (-0, -1, 1, -3, -4)])
    egb = tensordot(A_bra, A_ket.conj(), axes=((2, 4), (2, 4)))  # t l r t' l' r'
    egb = egb.swap_gate(axes=((1, 4), 3)) # l l' X t'
    return egb.fuse_legs(axes=((2, 5), (0, 3), (1, 4)))  # [r r'] [t t'] [l l']

#
# Typical contractions featuring in CTM for square lattice

def append_vec_tl(Ac, A, vectl, op=None, mode='old', in_b=(2, 1), out_a=(2, 3)):
    # A = t l b r s;  Ac = t' l' b' r' s;  vectl = x [l l'] [t t'] y (order in axes0)
    """ Append the A and Ac tensors to the top-left vector """
    if A.config.fermionic:
        assert A.n == Ac.n == A.config.sym.zero(), "Sanity check; A, Ac should nor carry charge. "
    if op is not None:
        A = tensordot(A, op, axes=(4, 1))
    axes0 = tuple(ax for ax in range(vectl.ndim) if ax not in in_b)
    axes0 = (in_b[0], axes0, in_b[1])  # (2, (0, 3), 1), in_b == (t, l)
    vectl = vectl.fuse_legs(axes=axes0)  # [t t'] [x y] [l l']
    vectl = vectl.unfuse_legs(axes=(0, 2))  # t t' [x y] l l'
    vectl = vectl.swap_gate(axes=(1, (3, 4)))  # t' X l l'
    vectl = tensordot(vectl, Ac.conj(), axes=((1, 4), (0, 1)))  # t [x y] l b' r' s
    vectl = tensordot(A, vectl, axes=((0, 1, 4), (0, 2, 5)))  # b r [x y] b' r'
    vectl = vectl.swap_gate(axes=((0, 3), 4))  # b b' X r'

    if mode == 'old':
        vectl = vectl.fuse_legs(axes=((0, 3), 2, (1, 4)))  # [b b'] [x y] [r r']
        vectl = vectl.unfuse_legs(axes=1)  # [b b'] x y [r r']
        return vectl.transpose(axes=(1, 0, 2, 3))  # x [b b'] y [r r']

    if out_a == (2, 3):
        axes1 = ((0, 3), (1, 4))  # [b b'] [r r']
    elif out_a == (3, 2):
        axes1 = ((1, 4), (0, 3))  # [r r'] [b b']
    if mode == 'self-b':
        axes1, axes2 = axes1 + (2,), 2  # [] [] [x y] -> [] [] x y
    elif mode == 'b-self':
        axes1, axes2 = (2,) + axes1, 0  # [x y] [] [] -> x y [] []
    vectl = vectl.fuse_legs(axes=axes1)
    return vectl.unfuse_legs(axes=axes2)


def append_vec_br(Ac, A, vecbr, op=None, mode='old', in_b=(2, 1), out_a=(0, 1)):
    # A = t l b r s;  Ac = t' l' b' r' s;  vecbr = x [r r'] [b b'] y (order in axes0)
    """ Append the A and Ac tensors to the bottom-right vector. """
    if A.config.fermionic:
        assert A.n == Ac.n == A.config.sym.zero(), "Sanity check; A, Ac should nor carry charge. "
    if op is not None:
        A = tensordot(A, op, axes=(4, 1))
    axes0 = tuple(ax for ax in range(vecbr.ndim) if ax not in in_b)
    axes0 = (in_b[0], axes0, in_b[1])  # (2, (0, 3), 1), in_b == (b, r)
    vecbr = vecbr.fuse_legs(axes=axes0)  # [b b'] [x y] [r r']
    vecbr = vecbr.unfuse_legs(axes=(0, 2))  # b b' [x y] r r'
    vecbr = vecbr.swap_gate(axes=((0, 1), 4))  # b b' X r'
    vecbr = tensordot(vecbr, Ac.conj(), axes=((1, 4), (2, 3)))  # b [x y] r t' l' s
    vecbr = tensordot(A, vecbr, axes=((2, 3, 4), (0, 2, 5)))  # t l [x y] t' l'
    vecbr = vecbr.swap_gate(axes=((1, 4), 3))  # l l' X t'

    if mode == 'old':
        vecbr = vecbr.fuse_legs(axes=((0, 3), 2, (1, 4)))  # [t t'] [x y] [l l']
        vecbr = vecbr.unfuse_legs(axes=1)  # [t t'] x y [l l']
        return vecbr.transpose(axes=(1, 0, 2, 3))  # x [t t'] y [l l']

    if out_a == (0, 1):
        axes1 = ((0, 3), (1, 4))  # [t t'] [l l']
    elif out_a == (1, 0):
        axes1 = ((1, 4), (0, 3))  # [l l'] [t t']
    if mode == 'self-b':
        axes1, axes2 = axes1 + (2,), 2  # [] [] [x y] -> [] [] x y
    elif mode == 'b-self':
        axes1, axes2 = (2,) + axes1, 0  # [x y] [] [] -> x y [] []
    vecbr = vecbr.fuse_legs(axes=axes1)
    return vecbr.unfuse_legs(axes=axes2)


def append_vec_tr(Ac, A, vectr, op=None, mode='old', in_b=(1, 2), out_a=(1, 2)):
    # A = [t l] [b r] s;  Ac = [t' l'] [b' r'] s;  vectr = x [t t'] [r r'] y
    """ Append the A and Ac tensors to the top-left vector """
    if A.config.fermionic:
        assert A.n == Ac.n == A.config.sym.zero(), "Sanity check; A, Ac should nor carry charge. "

    if op is not None:
        A = tensordot(A, op, axes=(4, 1))
        n_vec = A.config.sym.add_charges(vectr.n, op.n)
    else:
        n_vec = vectr.n
    # We have to assume that vactr can carry explicit charge;
    # We will swap with it for good swap placement.

    A = A.swap_gate(axes=(2, 4))  # b X s
    Ac = Ac.swap_gate(axes=(2, (0, 3)))  # b' X t' r'

    axes0 = tuple(ax for ax in range(vectr.ndim) if ax not in in_b)
    axes0 = (in_b[0], axes0, in_b[1])  # (1, (0, 3), 2), in_b == (t, r)
    vectr = vectr.fuse_legs(axes=axes0)  # [t t'] [x y] [r r']
    vectr = vectr.unfuse_legs(axes=(0, 2))  # t t' [x y] r r'
    vectr = vectr.swap_gate(axes=(1, 2))  # t' X [x y]
    vectr = vectr.swap_gate(axes=1, charge=n_vec)  # t' X [charge_vectr op.n]

    vectr = tensordot(vectr, Ac.conj(), axes=((1, 4), (0, 3)))  # t [x y] r l' b' s
    vectr = tensordot(A, vectr, axes=((0, 3, 4), (0, 2, 5)))  # l b [x y] l' b'
    vectr = vectr.swap_gate(axes=(1, (3, 4)))  # b X l' b'

    if mode == 'old':
        vectr = vectr.fuse_legs(axes=((0, 3), 2, (1, 4)))  # [l l'] [x y] [b b']
        vectr = vectr.unfuse_legs(axes=1)  # [l l'] x y [b b']
        return vectr.transpose(axes=(1, 0, 2, 3))  # x [l l'] y [b b']

    if out_a == (1, 2):
        axes1 = ((0, 3), (1, 4))  # [l l'] [b b']
    elif out_a == (2, 1):
        axes1 = ((1, 4), (0, 3))  # [b b'] [l l']
    if mode == 'self-b':
        axes1, axes2 = axes1 + (2,), 2  # [] [] [x y] -> [] [] x y
    elif mode == 'b-self':
        axes1, axes2 = (2,) + axes1, 0  # [x y] [] [] -> x y [] []
    vectr = vectr.fuse_legs(axes=axes1)
    return vectr.unfuse_legs(axes=axes2)


def append_vec_bl(Ac, A, vecbl, op=None, mode='old', in_b=(2, 1), out_a=(0, 3)):
    # A = [t l] [b r] s;  Ac = [t' l'] [b' r'] s;  vecbl = x [b b'] [l l'] y
    """ Append the A and Ac tensors to the top-left vector. """
    if A.config.fermionic:
        assert A.n == Ac.n == A.config.sym.zero(), "Sanity check; A, Ac should nor carry charge. "

    if op is not None:
        A = tensordot(A, op, axes=(4, 1))
    n_vec = vecbl.n
    # We have to assume that vacbl can carry explicit charge;
    # We will swap with it for good swap placement.

    A = A.swap_gate(axes=(2, 4))  # b X s
    Ac = Ac.swap_gate(axes=(2, (0, 3)))  # b' X t' r'

    axes0 = tuple(ax for ax in range(vecbl.ndim) if ax not in in_b)
    axes0 = (in_b[1], axes0, in_b[0])  # (1, (0, 3), 2), in_b == (l, b)
    vecbl = vecbl.fuse_legs(axes=axes0)  # [b b'] [x y] [l l']
    vecbl = vecbl.unfuse_legs(axes=(0, 2))  # b b' [x y] l l'
    vecbl = vecbl.swap_gate(axes=(0, (1, 4)))  # b X b' l'

    vecbl = tensordot(vecbl, Ac.conj(), axes=((1, 4), (2, 1)))  # b [x y] l t' r' t' s
    vecbl = tensordot(A, vecbl, axes=((2, 1, 4), (0, 2, 5)))  # t r [x y] t' r'

    vecbl = vecbl.swap_gate(axes=(2, 3))  #  [x y] X t'
    vecbl = vecbl.swap_gate(axes=3, charge=n_vec)  # t' X [charge_vec A]

    if mode == 'old':
        vecbl = vecbl.fuse_legs(axes=((1, 4), 2, (0, 3)))  # [r r'] [x y] [t t']
        vecbl = vecbl.unfuse_legs(axes=1)  # [r r'] x y [t t']
        return vecbl.transpose(axes=(1, 0, 2, 3))  # x [r r'] y [t t']

    if out_a == (3, 0):
        axes1 = ((1, 4), (0, 3))  # [r r'] [t t']
    elif out_a == (0, 3):
        axes1 = ((0, 3), (1, 4))  # [t t'] [r r']
    if mode == 'self-b':
        axes1, axes2 = axes1 + (2,), 2  # [] [] [x y] -> [] [] x y
    elif mode == 'b-self':
        axes1, axes2 = (2,) + axes1, 0  # [x y] [] [] -> x y [] []
    vecbl = vecbl.fuse_legs(axes=axes1)
    return vecbl.unfuse_legs(axes=axes2)


def halves_4x4_lhr(ts:Sequence[Tensor], *, implicit=False, einsum=False, checkpoint=False, slices=0, devices=None):
    """
    Contract top and bottom halves of 4x4 network of PEPS and its CTM environment, i.e. a 2x2 patch
    of PEPS with its CTM boundary::

        c_tl   t_t_0  t_t_2  c_tr       -- top_half -----
        t_l_0  a_0    a_2    t_r_2     |0                |1
        t_l_1  a_1    a_3    t_r_3  =  |1                |0
        c_bl   t_b_1  t_b_3  c_br       -- bottom_half --

    Legs are ordered as per the CTM conventions, see :class:`yastn.tn.fpeps.EnvCtm`.

    Args:
        ts: Sequence of Tensors in order (the boundary is traversed clockwise):
            [t_t_0, c_tl, t_l_0, a_0,
             t_b_1, c_bl, t_l_1, a_1,
             t_t_2, c_tr, t_r_2, a_2,
             t_b_3, c_br, t_r_3, a_3]

    ``implicit=True`` returns each half as its pair of enlarged corner factors.
    ``einsum=True`` contracts each half (each corner if implicit) as one network with
    :func:`yastn.contract_with_unroll`; sites the einsum path does not cover fall back to the
    default contraction (corner by corner). ``checkpoint`` checkpoints either path (PyTorch
    backend): only the inputs and the halves are kept, the corners are recomputed in the backward.
    ``slices``, ``devices`` (einsum path only): each half contracted in slices of the chi bond joining its
    two corners (each implicit corner: of its outer leg), spread over ``devices``, as on the serial path
    (see ``CTMOpts.halves_slices``).

    Returns::
        top_half, bottom_half: Tensor
    """
    if einsum and _einsum_ok(*ts[3::4]):
        return _halves_einsum('lhr', ts, implicit, checkpoint, slices, devices)
    return _halves_default('lhr', ts, implicit, checkpoint)  # top: b(left) b(right); bottom: t(right) t(left)

def halves_4x4_tvb(ts, *, implicit=False, einsum=False, checkpoint=False, slices=0, devices=None):
    """
    Contract left and right halves of 4x4 network of PEPS and its CTM environment, i.e. a 2x2 patch
    of PEPS with its CTM boundary::

        c_tl   t_t_0  t_t_2  c_tr       -------1 0-------
        t_l_0  a_0    a_2    t_r_2     |                 |
        t_l_1  a_1    a_3    t_r_3  =  left_half         right_half
        c_bl   t_b_1  t_b_3  c_br      |                 |
                                        -------0 1-------

    Legs are ordered as per the CTM conventions, see :class:`yastn.tn.fpeps.EnvCtm`.

    Args:
        ts: Sequence of Tensors in order (the boundary is traversed clockwise):
            [t_t_0, c_tl, t_l_0, a_0,
             t_b_1, c_bl, t_l_1, a_1,
             t_t_2, c_tr, t_r_2, a_2,
             t_b_3, c_br, t_r_3, a_3]

    ``implicit=True`` returns each half as its pair of enlarged corner factors.
    ``einsum`` / ``checkpoint`` / ``slices`` / ``devices`` as in :func:`halves_4x4_lhr`.

    Returns::
        left_half, right_half: Tensor
    """
    if einsum and _einsum_ok(*ts[3::4]):
        return _halves_einsum('tvb', ts, implicit, checkpoint, slices, devices)
    return _halves_default('tvb', ts, implicit, checkpoint)  # left: l(bottom) l(top); right: r(top) r(bottom)

def corner2x2(id_c2x2, t1, c, t2, onsite_t, mode='fuse', einsum=False, checkpoint=False, slices=0, devices=None):
    """
    Contract 2x2 corner of PEPS and its CTM environment from two edges t1, t2 and corner c with onsite tensor onsite_t.
    Legs are ordered as per the CTM conventions, see :class:`yastn.tn.fpeps.EnvCtm`.

    Args:
        id_c2x2: str
            Identifier of corner: 'tl', 'bl', 'tr', 'br' for top-left, bottom-left, top-right, bottom-right corner, respectively.
        mode: str
            'fuse' (default) to fuse output legs into two pairs, returning a rank-2 tensor.
        einsum, checkpoint: bool
            mode='fuse' only: contract the corner as one network, see :func:`halves_4x4_lhr`;
            checkpoint the corner (either path), so the backward keeps only its inputs and output.
        slices, devices:
            einsum path only: contract the corner in slices (an int: of the outer leg of t1; a dict:
            ``{label: n}``), each checkpointed with ``checkpoint``, spread over ``devices``
            (see ``CTMOpts.halves_slices``).
    """
    if einsum and mode == 'fuse' and _einsum_ok(onsite_t):
        return _corner_einsum(id_c2x2, t1, c, t2, onsite_t, checkpoint, slices, devices)
    if checkpoint and mode == 'fuse':
        return _checkpoint(t1.config, corner2x2, id_c2x2, t1, c, t2, onsite_t)
    if id_c2x2 == 'tl':
        return corner2x2_tl(t1, c, t2, onsite_t, mode=mode)
    elif id_c2x2 == 'bl':
        return corner2x2_bl(t1, c, t2, onsite_t, mode=mode)
    elif id_c2x2 == 'tr':
        return corner2x2_tr(t1, c, t2, onsite_t, mode=mode)
    elif id_c2x2 == 'br':
        return corner2x2_br(t1, c, t2, onsite_t, mode=mode)

def corner2x2_tl(t_left, c_topleft, t_top, onsite_t, mode='fuse'):
    cor_tl = t_left @ c_topleft @ t_top
    cor_tl = tensordot(cor_tl, onsite_t, axes=((2, 1), (0, 1)))
    if mode == 'fuse':
        cor_tl = cor_tl.fuse_legs(axes=((0, 2), (1, 3)))
    return cor_tl

def corner2x2_bl(t_bottom, c_bottomleft, t_left, onsite_t, mode='fuse'):
    cor_bl = t_bottom @ c_bottomleft @ t_left
    cor_bl = tensordot(cor_bl, onsite_t, axes=((2, 1), (1, 2)))
    if mode == 'fuse':
        cor_bl = cor_bl.fuse_legs(axes=((0, 3), (1, 2)))
    return cor_bl

def corner2x2_tr(t_top, c_topright, t_right, onsite_t, mode='fuse'):
    cor_tr = t_top @ c_topright @ t_right
    cor_tr = tensordot(cor_tr, onsite_t, axes=((1, 2), (0, 3)))
    if mode == 'fuse':
        cor_tr = cor_tr.fuse_legs(axes=((0, 2), (1, 3)))
    return cor_tr

def corner2x2_br(t_right, c_bottomright, t_bottom, onsite_t, mode='fuse'):
    cor_br = t_right @ c_bottomright @ t_bottom
    cor_br = tensordot(cor_br, onsite_t, axes=((2, 1), (2, 3)))
    if mode == 'fuse':
        cor_br = cor_br.fuse_legs(axes=((0, 2), (1, 3)))
    return cor_br

#
# Einsum path of corner2x2 / halves_4x4_* (``einsum=True``): the enlarged corner t1 @ c @ t2 x
# DoublePepsTensor written as one network of the unfused env tensors, ket, conj(bra) and op for
# yastn.contract_with_unroll, so opt_einsum picks the contraction order (and, with
# ``checkpoint=True``, the whole network is one torch checkpoint).  A half is both of its corners
# and the bond between them in ONE network.  Results equal the default path: same legs and fusion
# (up to zero blocks), values to rounding.
#
# Labels (per corner): x, y -- outer legs of t1 and t2; a, a2 -- t1-c and c-t2 bonds;
# k* / b* -- ket / conj(bra) legs t, l, b, r, s; S -- physical leg of conj(bra) (= ks without op,
# the output leg ss of op otherwise).  Edge mid legs are fused [ket bra].
#
# _CORNER_LEGS[id] = (mid of t1, mid of t2, out dir fused with x, out dir fused with y)
_CORNER_LEGS = {'tl': ('l', 't', 'b', 'r'), 'bl': ('b', 'l', 'r', 't'),
                'tr': ('t', 'r', 'l', 'b'), 'br': ('r', 'b', 't', 'l')}
# Swap gates of append_vec_{id}, one label pair each.  A swap gate is a charge-diagonal sign,
# so it can sit anywhere in the network.
_CORNER_SWAPS = {
    # vectl.swap_gate(axes=(t', (l, l'))); vectl.swap_gate(axes=((b, b'), r'))
    'tl': (('bt', 'kl'), ('bt', 'bl'), ('kb', 'br'), ('bb', 'br')),
    # vecbr.swap_gate(axes=((b, b'), r')); vecbr.swap_gate(axes=((l, l'), t'))
    'br': (('kb', 'br'), ('bb', 'br'), ('kl', 'bt'), ('bl', 'bt')),
    # A.swap_gate(axes=(b, s)); Ac.swap_gate(axes=(b', (t', r'))); vectr.swap_gate(axes=(t', [x y]));
    # vectr.swap_gate(axes=(b, (l', b')))
    'tr': (('kb', 'S'), ('bb', 'bt'), ('bb', 'br'), ('bt', 'x'), ('bt', 'y'), ('kb', 'bl'), ('kb', 'bb')),
    # A.swap_gate(axes=(b, s)); Ac.swap_gate(axes=(b', (t', r'))); vecbl.swap_gate(axes=(b, (b', l')));
    # vecbl.swap_gate(axes=([x y], t'))
    'bl': (('kb', 'S'), ('bb', 'bt'), ('bb', 'br'), ('kb', 'bb'), ('kb', 'bl'), ('x', 'bt'), ('y', 'bt')),
}
_DIRS = 'tlbrs'
_TS = {'tl': slice(0, 4), 'bl': slice(4, 8), 'tr': slice(8, 12), 'br': slice(12, 16)}
_HALVES = {'lhr': (('tl', 'tr'), ('br', 'bl')), 'tvb': (('bl', 'tl'), ('tr', 'br'))}  # half = cor0 @ cor1


def _einsum_ok(*sites):
    """ The einsum path covers DoublePepsTensor sites in canonical order with a rank-2 op;
    anything else stays on the default path. """
    return all(hasattr(a, 'ket') and a.trans == (0, 1, 2, 3) and a.ket.ndim == 5 and
               (a.op is None or a.op.ndim == 2) for a in sites)


def _corner_net(cid, t1, c, t2, a, p='', rename=None):
    """ (args, swap, charge_swap) of corner2x2(cid, ...) in contract_with_unroll's interleaved
    format; labels get suffix p, then rename (used to join two corners into a half). """
    rename = rename or {}
    S = 'ss' if a.op is not None else 'ks'
    L = lambda n: rename.get((S if n == 'S' else n) + p, (S if n == 'S' else n) + p)
    m1, m2, _, _ = _CORNER_LEGS[cid]
    a2 = 'a' if c is None else 'a2'  # c = None: t1 and t2 share their bond (edge absorption)
    args = [t1.unfuse_legs(axes=1), [L('x'), L('k' + m1), L('b' + m1), L('a')]]
    args += [] if c is None else [c, [L('a'), L('a2')]]
    args += [t2.unfuse_legs(axes=1), [L(a2), L('k' + m2), L('b' + m2), L('y')],
            a.ket, [L('k' + d) for d in _DIRS],
            a.bra.conj(), [L('b' + d) for d in 'tlbr'] + [L('S')]]
    if a.op is not None:
        args += [a.op, [L('ss'), L('ks')]]
    swap = [(L(u), L(v)) for u, v in _CORNER_SWAPS[cid]]
    charge_swap = []
    if t1.config.fermionic:
        for ax, n in a.swaps.items():  # Ab_Ak_with_charge_swap
            name = ax[0] + _DIRS[int(ax[1])]
            charge_swap.append((L('S' if name == 'bs' else name), n))
        if cid in ('tr', 'bl'):  # vec.swap_gate(axes=t', charge=n_vec); op.n enters for tr only
            sym = t1.config.sym
            n_vec = sym.add_charges(t1.n, c.n, t2.n)
            if cid == 'tr' and a.op is not None:
                n_vec = sym.add_charges(n_vec, a.op.n)
            charge_swap.append((L('bt'), n_vec))
    return args, swap, charge_swap


def _checkpoint(config, f, *args):
    """ f(*args) under the backend's non-reentrant checkpoint (torch backends). """
    if not hasattr(config.backend, 'checkpoint'):
        raise YastnError(f"Checkpointing is not supported by the {config.backend.BACKEND_ID} backend.")
    return config.backend.checkpoint(f, *args, use_reentrant=False)


# Set while a checkpointed move (CTMOpts.checkpoint_move) runs: its recomputation in the backward
# would not reach graphs kept by a slice pool, so the pool recomputes instead.
_IN_CHECKPOINTED_MOVE = contextvars.ContextVar('_IN_CHECKPOINTED_MOVE', default=False)

_UNSLICED_WARNED = set()  # labels already reported by _contract_sliced as contracted unsliced


def _contract_sliced(nets, out, checkpoint, slices=0, devices=None, cut=None):
    """ Contract the joined nets to the output labels ``out``.
    slices: n > 1 cuts leg ``cut`` (default out[0]) into n slices; {label: n} cuts the named legs of
    the network instead. Sliced output legs are reassembled, sliced contracted legs summed. Slices are
    contracted separately and, with ``devices``, spread over a worker pool. ``checkpoint``: serial,
    each slice is checkpointed; on the pool, workers recompute their share in the backward, otherwise
    (and outside a checkpointed move) they keep their forward graphs (``keep_graphs`` of
    ``contract_with_unroll``). """
    from ....tensor.oe_blocksparse import contract_with_unroll, slice_leg_uniform
    args, swap, charge_swap = (sum((n[i] for n in nets), []) for i in range(3))
    if not isinstance(slices, dict):
        slices = {cut or out[0]: slices}
    occ = {}  # label -> [(position in args, axis)]
    for k, ls in zip(range(0, len(args), 2), args[1::2]):
        for i, l in enumerate(ls):
            occ.setdefault(l, []).append((k, i))
    legs = {l: args[k].get_legs(axes=i) for l, ((k, i), *_) in occ.items()}
    if set(slices) - set(legs):
        raise YastnError(f"Cannot slice {sorted(set(slices) - set(legs))}: legs of this network are {sorted(legs)}.")
    for l in [l for l, n in slices.items() if n > 1 and legs[l].is_fused()]:
        # A leg with fusion history cannot be sliced. A contracted leg only has to match its
        # partner, so when both ends carry the same hard fusion its history is dropped on both and
        # the leg is sliced as a plain one. Otherwise this call contracts that leg unsliced.
        ends = [args[k].get_legs(axes=i) for k, i in occ[l]]
        if l not in out and len(ends) == 2 and isinstance(ends[0], Leg) and ends[0] == ends[1].conj():
            for k, i in occ[l]:
                args[k] = args[k].drop_leg_history(axes=i)
        else:
            if l not in _UNSLICED_WARNED:
                _UNSLICED_WARNED.add(l)
                log.warning("leg %s carries a fusion history and cannot be sliced: contracted unsliced", l)
            slices = {u: n for u, n in slices.items() if u != l}
    unroll = {l: slice_leg_uniform(legs[l], -(-sum(legs[l].D) // n)) for l, n in slices.items() if n > 1}
    kw = {'unroll': unroll} if unroll else {}
    if unroll and devices:
        kw.update(devices=list(devices), mp_workers_per_device=1,
                  keep_graphs=not checkpoint and not _IN_CHECKPOINTED_MOVE.get())
    return contract_with_unroll(*args, out, checkpoint_loop=checkpoint,
                                swap=swap or None, charge_swap=charge_swap or None, **kw)


def _contract_net(nets, out, checkpoint, slices=0, devices=None, cut=None):
    """ _contract_sliced; output legs x k b y k b fused to [x [k b]] [y [k b]]. """
    t = _contract_sliced(nets, out, checkpoint, slices, devices, cut)
    t = t.fuse_legs(axes=(0, (1, 2), 3, (4, 5)))
    return t.fuse_legs(axes=((0, 1), (2, 3)))


def _corner_einsum(cid, t1, c, t2, a, checkpoint=False, slices=0, devices=None):
    _, _, o1, o2 = _CORNER_LEGS[cid]
    out = ['x', 'k' + o1, 'b' + o1, 'y', 'k' + o2, 'b' + o2]
    return _contract_net([_corner_net(cid, t1, c, t2, a)], out, checkpoint, slices, devices)


def absorb_edge_einsum(d, T, A, P0, P1, checkpoint=False, slices=0, devices=None):
    """ New edge tensor of move ``d`` (as ``_env_ctm._absorb_edge``) as one network: the corner
    network of tl (d = l, t) or br (d = r, b) with the old edge and P0 in place of t1 @ c @ t2,
    closed by P1. ``checkpoint``, ``slices``, ``devices``: see ``_contract_sliced``; an int cuts the
    new leg coming from P0. """
    cid = 'tl' if d in 'lt' else 'br'
    _, _, o1, o2 = _CORNER_LEGS[cid]
    if d in 'lr':  # T @ P0;  P1 closes x and o1;  new edge (P1, o2, P0)
        args, swap, cs = _corner_net(cid, T, None, P0, A)
        p1, out, cut = ['x', 'k' + o1, 'b' + o1, 'n'], ['n', 'k' + o2, 'b' + o2, 'y'], 'y'
    else:  # P0^T @ T;  P1 closes y and o2;  new edge (P0, o1, P1)
        args, swap, cs = _corner_net(cid, P0.transpose(axes=(2, 1, 0)), None, T, A)
        p1, out, cut = ['y', 'k' + o2, 'b' + o2, 'n'], ['x', 'k' + o1, 'b' + o1, 'n'], 'x'
    args += [P1.unfuse_legs(axes=1), p1]
    t = _contract_sliced([(args, swap, cs)], out, checkpoint, slices, devices, cut=cut)
    return t.fuse_legs(axes=(0, (1, 2), 3))


def _halves_einsum(kind, ts, implicit, checkpoint, slices=0, devices=None):
    """ halves_4x4_{kind}, each half (each corner if implicit) as one network. """
    if implicit:
        return tuple(tuple(_corner_einsum(cid, *ts[_TS[cid]], checkpoint, slices, devices) for cid in pair)
                     for pair in _HALVES[kind])
    return tuple(_half_einsum(P, Q, ts[_TS[P]], ts[_TS[Q]], checkpoint, slices, devices)
                 for P, Q in _HALVES[kind])


def _half_einsum(P, Q, tsP, tsQ, checkpoint=False, slices=0, devices=None):
    """ Half cor_P @ cor_Q as one network (tsP, tsQ: t1, c, t2, a of each corner).
    slices: see ``_contract_sliced``; an int cuts the chi bond joining the two corners (label y1), which is
    contracted, so the slices' results are summed (no reassembly of the output). checkpoint, devices: see
    ``_contract_sliced``. """
    _, _, oP1, oP2 = _CORNER_LEGS[P]
    _, _, oQ1, oQ2 = _CORNER_LEGS[Q]
    # [y [k b]] of P contracts with [x [k b]] of Q
    bond = {'x2': 'y1', 'k' + oQ1 + '2': 'k' + oP2 + '1', 'b' + oQ1 + '2': 'b' + oP2 + '1'}
    nets = [_corner_net(P, *tsP, p='1'), _corner_net(Q, *tsQ, p='2', rename=bond)]
    out = ['x1', 'k' + oP1 + '1', 'b' + oP1 + '1', 'y2', 'k' + oQ2 + '2', 'b' + oQ2 + '2']
    return _contract_net(nets, out, checkpoint, slices, devices, cut='y1')


def _halves_default(kind, ts, implicit, checkpoint=False):
    """ halves_4x4_{kind} corner by corner (corner2x2, then half = cor0 @ cor1); with ``checkpoint``,
    run under the backend checkpoint, so the corners are recomputed in the backward. """
    if checkpoint:
        return _checkpoint(ts[0].config, _halves_default, kind, ts, implicit)
    cor = {cid: corner2x2(cid, *ts[_TS[cid]]) for cid in _TS}
    if implicit:
        return tuple(tuple(cor[c] for c in pair) for pair in _HALVES[kind])
    return tuple(cor[P] @ cor[Q] for P, Q in _HALVES[kind])


#
# update of CTM tensors given (some) projectors
def update_env_fetch_args( site, env, move: str ):
    """
    Fetch the necessary tensors from the environment for updating the environment
    along the specified move direction.

    move: str
        'l', 'r', 't', 'b' for left, right, top, bottom move, respectively.
        If combined moves are desired, e.g., 'h' for 'lr' or 'v' for 'tb', the function should be called
        multiple times for each individual move.

    Returns:
        Returns arguments for the update_env_{l,r,t,b} functions in the following order::
            (DoublePepsTensor,Tensor,Tensor,Tensor) or (None,)*4 
            + (Site,Tensor,Tensor,Tensor) or (None,)*4
            + (Site,Tensor,Tensor,Tensor) or (None,)*4
    """
    assert move in ['l', 'r', 't', 'b'], "move must be one of 'l', 'r', 't', 'b'"
    
    psi= env.psi
    if move in 'l':
        l = psi.nn_site(site, d='l')
        tl = psi.nn_site(site, d='tl')
        bl = psi.nn_site(site, d='bl')

        res= ((psi[l], env[l].l, env.proj[l].hlt, env.proj[l].hlb ) if l else (None,)*4) \
            + ((tl, env.proj[tl].hlb, env[l].tl, env[l].t) if tl else (None,)*4) \
            + ((bl, env.proj[bl].hlt, env[l].b, env[l].bl, ) if bl else (None,)*4)
        return res

    if move in 'r': 
        r = psi.nn_site(site, d='r')
        tr = psi.nn_site(site, d='tr')
        br = psi.nn_site(site, d='br')

        res= ((psi[r], env[r].r, env.proj[r].hrb, env.proj[r].hrt ) if r else (None,)*4) \
            + ((tr, env.proj[tr].hrb, env[r].t, env[r].tr,) if tr else (None,)*4) \
            + ((br, env.proj[br].hrt, env[r].br, env[r].b, ) if br else (None,)*4)
        return res
    
    if move in 't':
        t = psi.nn_site(site, d='t')
        tl = psi.nn_site(site, d='tl')
        tr = psi.nn_site(site, d='tr')

        res= ((psi[t], env[t].t, env.proj[t].vtl, env.proj[t].vtr ) if t else (None,)*4) \
            + ((tl, env.proj[tl].vtr, env[t].l, env[t].tl,) if tl else (None,)*4) \
            + ((tr, env.proj[tr].vtl, env[t].tr, env[t].r, ) if tr else (None,)*4)
        return res

    if move in 'b': 
        b = psi.nn_site(site, d='b')
        bl = psi.nn_site(site, d='bl')
        br = psi.nn_site(site, d='br')

        res= ((psi[b], env[b].b, env.proj[b].vbr, env.proj[b].vbl ) if b else (None,)*4) \
            + ((bl, env.proj[bl].vbr, env[b].bl, env[b].l) if bl else (None,)*4) \
            + ((br, env.proj[br].vbl, env[b].r, env[b].br) if br else (None,)*4)
        return res

def update_env_dir( move: str, *args ):
    """
    Update the CTM environment tensors along the specified move direction.

    move: str
        'l', 'r', 't', 'b' for left, right, top, bottom move, respectively.
        If combined moves are desired, e.g., 'h' for 'lr' or 'v' for 'tb', the function should be called
        multiple times for each individual move.

    args:
        Arguments as returned by :func:`update_env_fetch_args`.
    
    Returns:
        Updated environment tensors as returned by the corresponding 
        :func:`update_env_{l,r,t,b}` function.
    """
    assert move in ['l', 'r', 't', 'b'], "move must be one of 'l', 'r', 't', 'b'"

    if move in 'l':
        return update_env_l(*args)
    if move in 'r':
        return update_env_r(*args)
    if move in 't':
        return update_env_t(*args)
    if move in 'b':
        return update_env_b(*args)

def update_env_l( psi_l, env_l_l, proj_l_hlt, proj_l_hlb,
                  site_tl : Site, proj_tl_hlb, env_l_tl, env_l_t,
                  site_bl : Site, proj_bl_hlt, env_l_b, env_l_bl, ):

    res_env_l= None
    if psi_l is not None:
        tmp = env_l_l @ proj_l_hlt
        tmp = tensordot(psi_l, tmp, axes=((0, 1), (2, 1)))
        tmp = tensordot(proj_l_hlb, tmp, axes=((0, 1), (2, 0)))
        res_env_l = tmp / tmp.norm(p='inf')

    res_env_tl= None
    if site_tl is not None:
        tmp = tensordot(proj_tl_hlb, env_l_tl @ env_l_t, axes=((0, 1), (0, 1)))
        res_env_tl = tmp / tmp.norm(p='inf')

    res_env_bl= None
    if site_bl is not None:
        tmp = tensordot(env_l_b, env_l_bl @ proj_bl_hlt, axes=((2, 1), (0, 1)))
        res_env_bl = tmp / tmp.norm(p='inf')
    
    return res_env_l, res_env_tl, res_env_bl

def update_env_r( psi_r, env_r_r, proj_r_hrb, proj_r_hrt,
                  site_tr : Site, proj_tr_hrb, env_r_t, env_r_tr,
                  site_br : Site, proj_br_hrt, env_r_br, env_r_b, ):

    res_env_r= None
    if psi_r is not None:
        tmp = env_r_r @ proj_r_hrb
        tmp = tensordot(psi_r, tmp, axes=((2, 3), (2, 1)))
        tmp = tensordot(proj_r_hrt, tmp, axes=((0, 1), (2, 0)))
        res_env_r = tmp / tmp.norm(p='inf')

    res_env_tr= None
    if site_tr is not None:
        tmp = tensordot(env_r_t, env_r_tr @ proj_tr_hrb, axes=((2, 1), (0, 1)))
        res_env_tr = tmp / tmp.norm(p='inf')

    res_env_br= None
    if site_br is not None:
        tmp = tensordot(proj_br_hrt, env_r_br @ env_r_b, axes=((0, 1), (0, 1)))
        res_env_br = tmp / tmp.norm(p='inf')
    
    return res_env_r, res_env_tr, res_env_br

def update_env_t( psi_t, env_t_t, proj_t_vtl, proj_t_vtr,
                  site_tl : Site, proj_tl_vtr, env_t_l, env_t_tl,
                  site_tr : Site, proj_tr_vtl, env_t_tr, env_t_r, ):

    res_env_t= None
    if psi_t is not None:
        tmp = tensordot(proj_t_vtl, env_t_t, axes=(0, 0))
        tmp = tensordot(tmp, psi_t, axes=((2, 0), (0, 1)))
        tmp = tensordot(tmp, proj_t_vtr, axes=((1, 3), (0, 1)))
        res_env_t = tmp / tmp.norm(p='inf')

    res_env_tl= None
    if site_tl is not None:
        tmp = tensordot(env_t_l, env_t_tl @ proj_tl_vtr, axes=((2, 1), (0, 1)))
        res_env_tl = tmp / tmp.norm(p='inf')

    res_env_tr= None
    if site_tr is not None:
        tmp = tensordot(proj_tr_vtl, env_t_tr @ env_t_r, axes=((0, 1), (0, 1)))
        res_env_tr = tmp / tmp.norm(p='inf')
    
    return res_env_t, res_env_tl, res_env_tr

def update_env_b( psi_b, env_b_b, proj_b_vbr, proj_b_vbl, 
                    site_bl : Site, proj_bl_vbr, env_b_bl, env_b_l,
                    site_br : Site, proj_br_vbl, env_b_r, env_b_br, ): 
    
    res_env_b= None
    if psi_b is not None:   
        tmp = tensordot(proj_b_vbr, env_b_b, axes=(0, 0))
        tmp = tensordot(tmp, psi_b, axes=((2, 0), (2, 3)))
        tmp = tensordot(tmp, proj_b_vbl, axes=((1, 3), (0, 1)))
        res_env_b = tmp / tmp.norm(p='inf')
    
    res_env_bl= None
    if site_bl is not None:
        tmp = tensordot(proj_bl_vbr, env_b_bl @ env_b_l, axes=((0, 1), (0, 1)))
        res_env_bl = tmp / tmp.norm(p='inf')

    res_env_br= None
    if site_br is not None:
        tmp = tensordot(env_b_r, env_b_br @ proj_br_vbl, axes=((2, 1), (0, 1)))
        res_env_br = tmp / tmp.norm(p='inf')
    
    return res_env_b, res_env_bl, res_env_br
