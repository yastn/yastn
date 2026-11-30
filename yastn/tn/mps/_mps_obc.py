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
""" Mps structure and its basic manipulations. """
from __future__ import annotations
from numbers import Number
from typing import Sequence

from ._mps_parent import _MpsMpoParent
from ...initialize import block, eye
from ...tensor import add as tensor_add
from ...tensor import ncon, Tensor, svd, truncation_mask, bitwise_not, entropy, tensordot, YastnError


###################################
#   auxiliary for basic algebra   #
###################################

def Mps(N) -> MpsMpoOBC:
    r""" Generate empty MPS for system of `N` sites, fixing ``nr_phys=1``. """
    return MpsMpoOBC(N, nr_phys=1)


def Mpo(N, periodic=False) -> MpsMpoOBC | MpoPBC:
    r"""
    Generate empty MPO for system of `N` sites, fixing ``nr_phys=2``.

    A flag ``periodic`` allows initializing periodic MPO,
    which is a special class supported as an operator in MPS :ref:`environments<mps/environment:Environments>`.
    """
    if periodic:
        return MpoPBC(N, nr_phys=2)
    return MpsMpoOBC(N, nr_phys=2)


def add(*states, amplitudes=None) -> MpsMpoOBC:
    r"""
    Linear superposition of several MPS/MPOs with specific amplitudes, i.e., :math:`\sum_j \textrm{amplitudes[j]}{\times}\textrm{states[j]}`.

    Compression (truncation of bond dimensions) is not performed.

    Parameters
    ----------
    states : Sequence[yastn.tn.mps.MpsMpoOBC]
        MPSs, or MPOs, to add, given as consecutive arguments.
        They should have the same number of sites and no central blocks.
    amplitudes : Sequence[Number] | None
        If ``None``, all amplitudes are set to :math:`1`.

    Returns
    -------
    yastn.tn.mps.MpsMpoOBC
        The sum, with bond dimensions being sums of bond dimensions of ``states``.
    """
    if amplitudes is None:
        amplitudes = [1] * len(states)

    if len(states) != len(amplitudes):
        raise YastnError('Number of MpsMpoOBC-s to add must be equal to the number of coefficients in amplitudes.')

    if any(not isinstance(state, MpsMpoOBC) for state in states):
        raise YastnError('All added states should be MpsMpoOBC-s.')

    phi = MpsMpoOBC(N=states[0].N, nr_phys=states[0].nr_phys)

    if any(psi.N != phi.N for psi in states):
        raise YastnError('All MpsMpoOBC to add must have equal number of sites.')
    if any(psi.nr_phys != phi.nr_phys for psi in states):
        raise YastnError('All states to add should be either Mps or Mpo.')
    if any(psi.pC is not None for psi in states):
        raise YastnError('Absorb central block of MpsMpoOBC-s before calling add.')

    amplitudes = [x * psi.factor for x, psi in zip(amplitudes, states)]

    if phi.N == 1:
        phi.A[0] = tensor_add(*(psi.A[0] for psi in states), amplitudes=amplitudes)
        return phi

    n = phi.first
    d = {(j,): psi.A[n] * amplitudes[j] for j, psi in enumerate(states)}
    common_legs = (0, 1) if phi.nr_phys == 1 else (0, 1, 3)
    phi.A[n] = block(d, common_legs)

    common_legs = (1,) if phi.nr_phys == 1 else (1, 3)
    for n in phi.sweep(to='last', df=1, dl=1):
        d = {(j, j): psi.A[n] for j, psi in enumerate(states)}
        phi.A[n] = block(d, common_legs)

    n = phi.last
    d = {(j,): psi.A[n] for j, psi in enumerate(states)}
    common_legs = (1, 2) if phi.nr_phys == 1 else (1, 2, 3)
    phi.A[n] = block(d, common_legs)

    return phi


def multiply(a, b, mode=None) -> MpsMpoOBC:
    r"""
    Performs MPO-MPS product resulting in a new MPS, or
    MPO-MPO product resulting in a new MPO.

    For MPS/MPO with no symmetry, the bond dimensions
    of the result are given by the product of the bond dimensions of the inputs.
    For symmetric MPS/MPO the virtual spaces of the result are given by
    :ref:`fusion <tensor/algebra:fusion of legs (reshaping)>`
    (i.e. resolving tensor product into direct sum) of the virtual spaces
    of the inputs.

    .. math::
        V^{\textrm{result}}_{j,j+1} = V^{a}_{j,j+1} \otimes V^{b}_{j,j+1}
        = \sum_{c} V^{\textrm{result},c}_{j,j+1},

    where the charge sectors :math:`V^{\textrm{result},c}` are computed during fusion.

    .. note::
        One can equivalently call ``a @ b``.

    Parameters
    ----------
    a, b : yastn.tn.mps.MpsMpoOBC
        MPO and MPS, or two MPOs to be multiplied.
        ``a`` has to be an MPO; multiplication by an MPS from the left is not supported.
    mode : str | None
        Mode for :meth:`Tensor.fuse_legs()<yastn.Tensor.fuse_legs>`.
        If ``None`` (the default), use default setting from YASTN tensor's
        :ref:`configuration<tensor/configuration:yastn configuration>`.

    Returns
    -------
    yastn.tn.mps.MpsMpoOBC
        MPS if ``b`` is an MPS, or MPO if ``b`` is an MPO.
    """
    if not isinstance(a, MpsMpoOBC) or not isinstance(b, MpsMpoOBC):
        raise YastnError('multiply requires two MpsMpoOBC-s.')

    if a.N != b.N:
        raise YastnError('MpsMpoOBC-s to multiply must have equal number of sites.')

    if a.pC is not None or b.pC is not None:
        raise YastnError('Absorb central blocks of MpsMpoOBC-s before calling multiply.')

    nr_phys = a.nr_phys + b.nr_phys - 2

    if a.nr_phys == 1:
        raise YastnError(' Multiplication by MPS from left is not supported.')

    phi = MpsMpoOBC(N=a.N, nr_phys=nr_phys)

    axes_fuse = ((0, 3), 1, (2, 4)) if b.nr_phys == 1 else ((0, 3), 1, (2, 4), 5)
    for n in phi.sweep():
        phi.A[n] = tensordot(a.A[n], b.A[n], axes=(3, 1)).fuse_legs(axes_fuse, mode)
    phi.A[phi.first] = phi.A[phi.first].drop_leg_history(axes=0)
    phi.A[phi.last] = phi.A[phi.last].drop_leg_history(axes=2)
    phi.factor = a.factor * b.factor
    return phi


class MpoPBC(_MpsMpoParent):
    r"""
    MPO with `N` sites and periodic boundary conditions,
    where the virtual legs of the first and the last site are connected.

    It can be applied on an MPS (not an MPO) with OBC in :meth:`yastn.tn.mps.Env`,
    and so in :meth:`yastn.tn.mps.measure_mpo`, :meth:`yastn.tn.mps.dmrg_`, :meth:`yastn.tn.mps.tdvp_`,
    and in targets of :meth:`yastn.tn.mps.compression_`; and in :meth:`yastn.tn.mps.zipper`.
    It is not supported by :meth:`yastn.tn.mps.projection_error`,
    nor by :meth:`yastn.tn.mps.add` and :meth:`yastn.tn.mps.multiply`.
    Initialize it with :meth:`yastn.tn.mps.Mpo` with ``periodic=True``.
    """

    def __init__(self, N=1, nr_phys=2):
        if nr_phys != 2:
            raise YastnError("MpoPBC: nr_phys should be 2.")
        super().__init__(N=N, nr_phys=2)

    def to_tensor(self) -> Tensor:
        r"""
        Contract periodic MPO to a single tensor, tracing out the virtual leg closing the boundary.
        Should only be used for a system with a very few sites.

        ::

            Tensor leg order

               1     3        2N-1
               |     |          |
            ┌──┴─────┴── ... ───┴──┐
            |          MPO         |
            └──┬─────┬── ... ───┬──┘
               |     |          |
               0     2        2N-2

        """
        ten = self.A[self.first]
        if self.N == 1:
            return self.factor * ten.trace(axes=(0, 2))
        for n in self.sweep(to='last', df=1):
            ind = 2 * n
            if n == self.last:
                ten = tensordot(ten, self.A[n], axes=((ind, 0), (0, 2)))
            else:
                ten = tensordot(ten, self.A[n], axes=(ind, 0))
        return self.factor * ten


class MpsMpoOBC(_MpsMpoParent):
    r"""
    MPS (``nr_phys=1``) or MPO (``nr_phys=2``) with `N` sites and open boundary conditions.
    """

    def __init__(self, N=1, nr_phys=1):
        r"""
        Initialize empty MPS (``nr_phys=1``) or MPO (``nr_phys=2``)
        for system of `N` sites. Empty MPS/MPO has no tensors assigned.

        MpsMpoOBC tensors (sites) are indexed by integers :math:`0,1,2,\ldots,N-1`,
        where :math:`0` corresponds to the ``'first'`` site.
        They can be accessed with ``[]`` operator.
        MPS/MPO can contain a central block associated with a bond and indexed by a tuple :math:`(n,n+1)`.
        At most one central block is allowed.

        :ref:`The legs' order <mps/properties:index convention>` of each tensor is:
        (0) virtual leg pointing towards the first site, (1) 1st physical leg, i.e., :math:`|\textrm{ket}\rangle`,
        (2) virtual leg pointing towards the last site, and, in case of MPO, (3) 2nd physical leg, i.e., :math:`\langle \textrm{bra}|`.

        Parameter ``self.factor`` allows separating the norm of the object (potentially different from :math:`1`)
        from the canonical form of MPS or MPO tensors.
        """
        super().__init__(N=N, nr_phys=nr_phys)
        self.pC = None  # index of the central block, None if it does not exist

    def __add__(self, phi) -> MpsMpoOBC:
        """ Sum of two Mps's or two Mpo's. """
        return add(self, phi)

    def __sub__(self, phi) -> MpsMpoOBC:
        """ Subtraction of two Mps's or two Mpo's. """
        return add(self, phi, amplitudes=(1, -1))

    def __matmul__(self, phi) -> MpsMpoOBC:
        """ Multiply Mpo by Mpo or Mps. """
        return multiply(self, phi)

    def orthogonalize_site_(self, n, to='first', normalize=True) -> None:
        r"""
        Performs QR (or RQ) decomposition of on-site tensor at ``n``-th site.
        Two modes of usage are:

            * ``to='last'`` - Advance left canonical form: Assuming first `n-1` sites are already
              in the left canonical form, brings n-th site to left canonical form,
              i.e., extends left canonical form by one site towards the ``'last'`` site::

                 --A---            --
                |  |    = Identity|
                 --A*--            --

            * ``to='first'`` - Advance right canonical form: Assuming all `m > n` sites are already
              in right canonical form, brings n-th site to right canonical form, i.e.,
              extends right canonical form by one site towards the ``'first'`` site::

                --A---    --
                  |   | =   |Identity
                --A*--    --

        The R factor is stored as the central block on the bond ``(n - 1, n)`` for ``to='first'``,
        or ``(n, n + 1)`` for ``to='last'``.

        Parameters
        ----------
        n : int
            Index of site to be orthogonalized.
        to : str
            A choice of canonical form: ``'last'`` or ``'first'``.
        normalize : bool
            Whether to keep track of the norm by accumulating it in self.factor;
            The default is ``True``, i.e., sets the norm to :math:`1`.
            The central block at the end of the procedure is normalized to unity.
        """
        if self.pC is not None:
            raise YastnError('Only one central block is allowed. Attach the existing central block before orthogonalizing site.')

        if to == 'first':
            self.pC = (n - 1, n)
            ax = (1, 2) if self.nr_phys == 1 else (1, 2, 3)
            # A = ax(A)--Q--0 1--R--0(0A) => 0--Q*--    --
            #                                   1   2 =   |Identity
            #                                0--Q---    --
            self.A[n], R = self.A[n].qr(axes=(ax, 0), sQ=-1, Qaxis=0, Raxis=1)
        elif to == 'last':
            self.pC = (n, n + 1)
            ax = (0, 1) if self.nr_phys == 1 else (0, 1, 3)
            # A = ax(A)--Q--2 0--R--1(2A) =>  --Q*--2            --
            #                                0  1     = Identity|
            #                                 --Q---2            --
            self.A[n], R = self.A[n].qr(axes=(ax, 2), sQ=1, Qaxis=2)
        else:
            raise YastnError('"to" should be in "first" or "last"')
        nR = R.norm()
        self.A[self.pC] = R / nR if nR else R
        self.factor = 1 if normalize else self.factor * nR

    def diagonalize_central_(self, opts_svd, normalize=True) -> Number:
        r"""
        Use svd() to perform SVD of the central block C = U @ S @ V, where S contains singular (Schmidt) values.
        Truncation is done based on ``opts_svd``.

        Attach U and V respectively to the left and right sites
        (or to the central site at the edges when there are no left or right sites).

        Parameters
        ----------
        opts_svd : dict
            Options passed to :meth:`yastn.linalg.truncation_mask`.
            It includes information on how to truncate the Schmidt values.
        normalize : bool
            Whether to keep track of the norm of retained Schmidt values by accumulating it in self.factor.
            The default is ``True``, i.e., sets the norm to :math:`1`.
            The truncated Schmidt values (central block) at the end of the procedure are normalized to unity.

        Returns
        -------
        float
            The norm of truncated Schmidt values, divided by the norm of all Schmidt values.
            Zero if there is no central block.
        """
        if self.pC is None:  # no central block to diagonalize
            return 0.

        U, S, V = svd(self.A[self.pC], axes=(0, 1), sU=1)
        nSold = S.norm()

        mask = truncation_mask(S, **opts_svd)
        nSout = bitwise_not(mask).apply_mask(S, axes=0).norm()
        discarded = nSout / nSold if nSold else 0.

        U, S, V = mask.apply_mask(U, S, V, axes=(1, 0, 0))
        nS = S.norm()
        self.A[self.pC] = S / nS if nS else S
        self.factor = 1 if normalize else self.factor * nS

        n1, n2 = self.pC

        if n1 >= self.first:
            ax = (-0, -1, 1) if self.nr_phys == 1 else (-0, -1, 1, -3)
            self.A[n1] = ncon([self.A[n1], U], (ax, (1, -2)))
        else:
            self.A[self.pC] = U @ self.A[self.pC]

        if n2 <= self.last:
            self.A[n2] = V @ self.A[n2]
        else:
            self.A[self.pC] = self.A[self.pC] @ V
        return discarded

    def remove_central_(self) -> None:
        """ Removes (ignores) the central block. Do nothing if it does not exist. """
        if self.pC is not None:
            del self.A[self.pC]
            self.pC = None

    def absorb_central_(self, to='last') -> None:
        r"""
        Absorb central block towards the ``'first'`` or the ``'last'`` site.

        If the central block is outside of the chain, it goes in the one direction possible.
        Do nothing if central does not exist.

        Parameters
        ----------
        to : str
            ``'last'`` (the default) or ``'first'``.
        """
        if self.pC is not None:
            C = self.A.pop(self.pC)
            n1, n2 = self.pC
            self.pC = None

            if (to == 'first' and n1 >= self.first) or n2 > self.last:
                ax = (-0, -1, 1) if self.nr_phys == 1 else (-0, -1, 1, -3)
                self.A[n1] = ncon([self.A[n1], C], (ax, (1, -2)))
            else:  # (to == 'last' and n2 <= self.last) or n1 < self.first
                self.A[n2] = C @ self.A[n2]

    def norm(self) -> Number:
        """ Calculate norm of MPS/MPO via canonization. """
        phi = self.shallow_copy()
        phi.canonize_(to='first', normalize=False)
        return phi.factor

    def canonize_(self, to='first', normalize=True) -> MpsMpoOBC:
        r"""
        Sweep through the MPS/MPO and put it in right/left canonical form
        (``to='first'`` or ``to='last'``, respectively)
        using :meth:`QR <yastn.linalg.qr>` decomposition.
        It is assumed that tensors are enumerated
        by index increasing from 0 (``'first'``) to N-1 (``'last'``).

        Finally, the trivial central block of dimension :math:`1` obtained for terminal sites
        is attached at the end of the chain.

        It updates MPS/MPO in place.

        Parameters
        ----------
        to : str
            ``'first'`` (the default) or ``'last'``.
        normalize : bool
            Whether to keep track of the norm of the state by accumulating it in self.factor;
            The default is ``True``, i.e., sets the norm to :math:`1`.
            The individual tensors at the end of the procedure are in a proper canonical form.

        Returns
        -------
        yastn.tn.mps.MpsMpoOBC
            ``self``, for chaining.
        """
        self.absorb_central_(to=to)
        for n in self.sweep(to=to):
            self.orthogonalize_site_(n=n, to=to, normalize=normalize)
            self.absorb_central_(to=to)
        return self

    def is_canonical(self, to='first', n=None, tol=1e-12) -> bool:
        r"""
        Check if MPS/MPO is in a canonical form.

        Always returns ``False`` if MPS/MPO has a central block.

        Parameters
        ----------
        to : str
            ``'first'`` (the default) or ``'last'``.
        n : int | None
            Can check a single site if int provided. If None, check all sites.
        tol : float
            Tolerance of the check. The default is 1e-12.

        Returns
        -------
        bool
        """
        if to == 'first':
            # 0--A*--
            #    1   2
            # 0--A---
            cl = (1, 2) if self.nr_phys == 1 else (1, 2, 3)
        else:  # to == 'last'
            #  --A*--2
            # 0  1
            #  --A---2
            cl = (0, 1) if self.nr_phys == 1 else (0, 1, 3)
        it = self.sweep(to=to) if n is None else [n]
        for n in it:
            x = tensordot(self.A[n], self.A[n].conj(), axes=(cl, cl))
            x = x.drop_leg_history()
            x0 = eye(config=x.config, legs=x.get_legs((0, 1)))
            if (x - x0.diag()).norm() > tol:  # == 0
                return False
        return self.pC is None  # True if no central block

    def truncate_(self, to='last', opts_svd=None, normalize=True) -> Number:
        r"""
        Sweep through the MPS/MPO and put it in right/left canonical form
        (``to='first'`` or ``to='last'``, respectively),
        truncating each bond with :meth:`diagonalize_central_`
        (QR decomposition followed by SVD of the central block and :meth:`yastn.linalg.truncation_mask`).
        It is assumed that tensors are enumerated
        by index increasing from 0 (``'first'``) to N-1 (``'last'``).

        Access to singular values during the sweep allows truncation of virtual spaces.

        The truncation is effective when it is done in the canonical form.
        The canonical form has to be ensured prior to truncation by setting it
        opposite to the direction of the sweep in ``truncate_``. I.e., prepare MPS/MPO in
        the right canonical form (``to='first'``) for truncation using ``to='last'`` and
        the left canonical form (``to='last'``) for truncation using ``to='first'``.

        The MPS/MPO is updated in place.

        Parameters
        ----------
        to : str
            ``'last'`` (the default) or ``'first'``.
        opts_svd : dict
            Options passed to :meth:`yastn.linalg.truncation_mask`,
            including options governing truncation. Required.
        normalize : bool
            Whether to keep in self.factor the norm of the initial state projected on the direction of the truncated state.
            The default is ``True``, i.e., sets the norm to :math:`1`.
            The individual tensors at the end of the procedure are in a proper canonical form.

        Returns
        -------
        float
            The norm of truncated elements divided by the norm of the untruncated state.
            Local truncation errors from consecutive bonds are combined as orthogonal components.
        """
        discarded2_total = 0.
        if opts_svd is None:
            raise YastnError("truncate_: provide opts_svd.")

        for n in self.sweep(to=to):
            self.orthogonalize_site_(n=n, to=to, normalize=normalize)
            discarded_local = self.diagonalize_central_(opts_svd=opts_svd, normalize=normalize)
            discarded2_local = discarded_local ** 2
            discarded2_total = discarded2_local + discarded2_total - discarded2_total * discarded2_local
            self.absorb_central_(to=to)
        return discarded2_total ** 0.5

    def pre_2site(self, bd, precompute=False) -> Tensor:
        r"""
        Merge two neighbouring MPS/MPO sites and return the resulting tensor.

        The legs are ordered as expected by ``Heff2`` of the environments
        (see :meth:`yastn.tn.mps.Env`) and by :meth:`post_2site_`:

        * MPS: (left virtual, physical n, physical n + 1, right virtual);
          with ``precompute=True``, fused into ((left virtual, physical n), (physical n + 1, right virtual)).
        * MPO: (left virtual, (ket n, ket n + 1), (bra n, bra n + 1), right virtual).

        Parameters
        ----------
        bd : tuple[int, int]
            (n, n + 1), index of two sites to merge.
        precompute : bool
            Fuse legs for MPS as required by the precompute variant of the environment.
            Ignored for MPO.

        Returns
        -------
        yastn.Tensor
        """
        nl, nr = bd
        if self.nr_phys == 1:
            AA = self.A[nl] @ self.A[nr]
            if precompute:
                AA = AA.fuse_legs(axes=((0, 1), (2, 3)))
            return AA
        # else:  # self.nr_phys == 2
        Al = self.A[nl].transpose(axes=(0, 1, 3, 2))
        Ar = self.A[nr].transpose(axes=(0, 1, 3, 2))
        AA = Al @ Ar
        return AA.fuse_legs(axes=(0, (1, 3), (2, 4), 5))

    def post_2site_(self, AA, bd, opts_svd) -> Number:
        r"""
        Unmerge AA tensor into two neighbouring MPS/MPO sites and a central block on the bond ``bd``,
        using :meth:`yastn.linalg.svd` and :meth:`yastn.linalg.truncation_mask` to truncate the bond dimension.
        The central block is not normalized.

        Input tensor should be a result of :meth:`pre_2site` (or fused consistently).

        Parameters
        ----------
        AA : yastn.Tensor
            Tensor to be unmerged. It is not modified.
        bd : tuple[int, int]
            (n, n + 1), index of two sites to unmerge.
        opts_svd : dict
            Options passed to :meth:`yastn.linalg.svd` and :meth:`yastn.linalg.truncation_mask`.

        Returns
        -------
        float
            Discarded weight :math:`\sqrt{\sum_{i\in\textrm{discarded}}\lambda_i^2 / \sum_i\lambda_i^2}`,
            where :math:`\lambda_i` are singular values across the bond.
        """
        nl, nr = self.pC = bd
        if self.nr_phys == 1 and AA.ndim == 4:
            AA = AA.fuse_legs(axes=((0, 1), (2, 3)))
        if self.nr_phys == 2:
            AA = AA.unfuse_legs(axes=(1, 2))
            AA = AA.fuse_legs(axes=((0, 1, 3), (2, 5, 4)))

        U, S, V = svd(AA, axes=(0, 1), sU=1, **opts_svd)
        mask = truncation_mask(S, **opts_svd)
        U, self.A[bd], V = mask.apply_mask(U, S, V, axes=(1, 0, 0))
        if self.nr_phys == 1:
            self.A[nl] = U.unfuse_legs(axes=0)
        else:  # self.nr_phys == 2:
            self.A[nl] = U.unfuse_legs(axes=0).transpose(axes=(0, 1, 3, 2))
        self.A[nr] = V.unfuse_legs(axes=1)
        nS = S.norm()
        discarded_weight = bitwise_not(mask).apply_mask(S, axes=0).norm()
        if nS:
            discarded_weight = discarded_weight / nS
        return discarded_weight

    def pre_1site(self, n, precompute=False) -> Tensor:
        r"""
        Prepare 1-site tensor for ``Heff1`` of the environments, see :meth:`yastn.tn.mps.Env`.

        The legs are ordered as:

        * MPS: (left virtual, physical, right virtual);
          with ``precompute=True``, fused into (left virtual, (physical, right virtual)).
        * MPO: (left virtual, ket, bra, right virtual).

        Parameters
        ----------
        n : int
            Index of site.
        precompute : bool
            Fuse legs for MPS as required by the precompute variant of the environment.
            Ignored for MPO.

        Returns
        -------
        yastn.Tensor
        """
        A = self.A[n]
        if self.nr_phys == 1 and precompute:
            A = A.fuse_legs(axes=(0, (1, 2)))
        elif self.nr_phys == 2:
            A = A.transpose(axes=(0, 1, 3, 2))
        return A

    def post_1site_(self, A, n) -> None:
        """ Assign 1-site tensor to MPS/MPO site ``n``, undoing changes from :meth:`pre_1site`. """
        if self.nr_phys == 1 and A.ndim == 2:
            A = A.unfuse_legs(axes=1)
        elif self.nr_phys == 2:
            A = A.transpose(axes=(0, 1, 3, 2))
        self.A[n] = A

    def get_entropy(self, alpha=1) -> Sequence[Number]:
        r"""
        Entropy of bipartition across each bond, along MPS/MPO from the first to the last site,
        including trivial leftmost and rightmost cuts.  This gives a list with N+1 elements.

        Parameters
        ----------
        alpha : float
            Order of Renyi entropy; it should be positive.
            ``alpha=1`` (the default) is von Neumann entropy: :math:`-{\rm Tr}(\rho \cdot {\rm log2}(\rho))`
            otherwise: :math:`\frac{1}{1-alpha} {\rm log2}({\rm Tr}(\rho ^{alpha}))`

        Returns
        -------
        Sequence[Number]
        """
        schmidt_spectra = self.get_Schmidt_values()
        return [entropy(spectrum ** 2, alpha=alpha) for spectrum in schmidt_spectra]

    def get_Schmidt_values(self) -> Sequence[Tensor]:
        r"""
        Schmidt values for bipartition across all bonds along MPS/MPO from the first to the last site,
        including trivial leftmost and rightmost cuts. This gives a list with N+1 elements.
        Schmidt values are stored as diagonal tensors and are normalized.
        """
        SV = []
        psi = self.shallow_copy()
        psi.canonize_(to='first')
        # canonize_ attaches trivial central block at the end
        axes = (0, (1, 2)) if self.nr_phys == 1 else (0, (1, 2, 3))
        _, sv, _ = svd(psi.A[self.first], axes=axes, sU=1)
        SV.append(sv)
        for n in psi.sweep(to='last'):
            psi.orthogonalize_site_(n=n, to='last')
            _, sv, _ = svd(psi.A[psi.pC], sU=1)
            SV.append(sv)
            psi.absorb_central_(to='last')
        return SV

    def to_tensor(self) -> Tensor:
        r"""
        Contract MPS/MPO to a single tensor.
        Should only be used for a system with a very few sites.

        ::

            Tensor leg order

            ┌─────────── ... ──────┐
            |         MPS          |
            └──┬─────┬── ... ───┬──┘
               |     |          |
               0     1         N-1

               1     3        2N-1
               |     |          |
            ┌──┴─────┴── ... ───┴──┐
            |          MPO         |
            └──┬─────┬── ... ───┬──┘
               |     |          |
               0     2        2N-2

        """
        ten = self.A[self.first].remove_leg(axis=0)
        for n in self.sweep(to='last', df=1):
            ind = n if self.nr_phys == 1 else 2 * n - 1
            ten = tensordot(ten, self.A[n], axes=(ind, 0))
        return self.factor * ten.remove_leg(axis=-self.nr_phys)
