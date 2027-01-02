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
""" MpsMpoParent structure and basic methods common for OBC and PBC. """
from __future__ import annotations
from numbers import Integral
from typing import Iterator, Sequence

from ...tensor import YastnError, Tensor, Leg
from ...tensor._output import _check_not_fermionic, _to_nonsymmetric_unfused
from ...tn.fpeps._doublePepsTensor import DoublePepsTensor

TENSOR_CLASSES = {"Tensor": Tensor,
                  "DoublePepsTensor": DoublePepsTensor}


def _conj_site(ten, keep_virtual_signature):
    """ Conjugate site tensor or central block; optionally switch signatures of virtual legs back. """
    ten = ten.conj()
    if keep_virtual_signature:
        ten = ten.switch_signature(axes=(0, 1) if ten.ndim == 2 else (0, 2))
    return ten


class _MpsMpoParent:
    r"""
    Parent class with elements common to MPS/MPO with open boundaries, :class:`yastn.tn.mps.MpsMpoOBC`,
    and periodic MPO, :class:`yastn.tn.mps.MpoPBC`.
    """

    def __init__(self, N=1, nr_phys=1):
        if not isinstance(N, Integral) or N <= 0:
            raise YastnError(f'{type(self).__name__}: number of sites N should be a positive integer.')
        if nr_phys not in (1, 2):
            raise YastnError(f'{type(self).__name__}: number of physical legs, nr_phys, should be 1 or 2.')
        self._N = N
        self.A = {i: None for i in range(N)}  # dict of mps tensors; indexed by integers
        self.pC = None  # index of the central block, None if it does not exist
        self._first = 0  # index of the first lattice site
        self._last = N - 1  # index of the last lattice site
        self._nr_phys = nr_phys
        self.factor = 1  # multiplicative factor is real and positive (e.g. norm)

    @property
    def first(self) -> int:
        r""" Index of the first site, i.e., 0. """
        return self._first

    @property
    def last(self) -> int:
        r""" Index of the last site, i.e., N - 1. """
        return self._last

    @property
    def nr_phys(self) -> int:
        r""" Number of physical legs of each tensor, i.e., 1 for MPS and 2 for MPO. """
        return self._nr_phys

    @property
    def N(self) -> int:
        r""" Number of sites. """
        return self._N

    def __len__(self):
        return self._N

    # Axes of site tensors: l - left virtual, p - physical (ket, and bra for MPO), r - right virtual.
    _ax_l = 0
    _ax_r = 2

    @property
    def _ax_p(self) -> tuple[int, ...]:
        r""" Physical axes of a site tensor: (1,) for MPS, and (1, 3) for MPO. """
        return (1,) if self._nr_phys == 1 else (1, 3)

    @property
    def _ax_lp(self) -> tuple[int, ...]:
        r""" Left virtual and physical axes of a site tensor: (0, 1) for MPS, and (0, 1, 3) for MPO. """
        return (0, 1) if self._nr_phys == 1 else (0, 1, 3)

    @property
    def _ax_pr(self) -> tuple[int, ...]:
        r""" Physical and right virtual axes of a site tensor: (1, 2) for MPS, and (1, 2, 3) for MPO. """
        return (1, 2) if self._nr_phys == 1 else (1, 2, 3)

    @property
    def config(self):
        r""" :ref:`YASTN configuration<tensor/configuration:yastn configuration>` of the tensor at the first site. """
        return self.A[0].config

    def sweep(self, to='last', df=0, dl=0) -> Iterator[int]:
        r"""
        Generator of indices of all sites going from the first site to the last site, or vice-versa.

        Parameters
        ----------
        to : str
            ``'first'`` or ``'last'``.
        df : int
            Shift iterator by :math:`{\rm df}\ge 0` from the first site.
        dl : int
            Shift iterator by :math:`{\rm dl}\ge 0` from the last site.

        Returns
        -------
        Iterator[int]
        """
        if to == 'last':
            return range(df, self.N - dl)
        if to == 'first':
            return range(self.N - 1 - dl, df - 1, -1)
        raise YastnError(f"{type(self).__name__}.sweep: to should be 'first' or 'last'.")

    def __getitem__(self, n) -> Tensor:
        """ Return tensor corresponding to n-th site."""
        try:
            return self.A[n]
        except KeyError as e:
            raise YastnError(f"{type(self).__name__}: does not have site with index {n}.") from e

    def __setitem__(self, n, tensor):
        """
        Assign tensor to n-th site of Mps or Mpo.

        Assigning central block is not supported.
        """
        if not isinstance(n, Integral) or n < self.first or n > self.last:
            raise YastnError(f"{type(self).__name__}: n should be an integer in 0, 1, ..., N-1.")
        if tensor.ndim != self.nr_phys + 2:
            raise YastnError(f"{type(self).__name__}: Tensor rank should be {self.nr_phys + 2}.")
        self.A[n] = tensor

    def shallow_copy(self) -> _MpsMpoParent:
        r"""
        New instance of the same class, e.g., :class:`yastn.tn.mps.MpsMpoOBC`, pointing to the same tensors as the old one.

        Shallow copy is usually sufficient to retain the old MPS/MPO.
        """
        phi = type(self)(N=self.N, nr_phys=self.nr_phys)
        phi.A = dict(self.A)
        phi.pC = self.pC
        phi.factor = self.factor
        if hasattr(self, 'flag'):
            phi.flag = self.flag
        return phi

    def on_bra(self) -> _MpsMpoParent:
        r"""
        A shallow copy of the tensor with an added ``on_bra`` flag.

        The flag is only relevant in functions using :meth:`Env()<yastn.tn.mps.Env>`.
        It makes the Mpo operator acting on an Mpo state to be applied on the bra legs (or auxiliary legs),
        instead of a default application on ket legs.
        For instance, :code:`Heff = [-H, H.on_bra()]` can be used to evolve an operator in the Heisenberg picture.

        This flag gets propagated by __mul__, conj, transpose, and other functions employing shallow_copy.
        It is not saved/loaded, or propagated by more complicated functions.
        """
        phi = self.shallow_copy()
        phi.flag = 'on_bra'
        return phi

    def clone(self) -> _MpsMpoParent:
        r"""
        Makes a clone of MPS or MPO by :meth:`cloning<yastn.Tensor.clone>`
        all :class:`yastn.Tensor<yastn.Tensor>`'s into a new and independent instance of the same class.
        """
        phi = self.shallow_copy()
        for ind, ten in phi.A.items():
            phi.A[ind] = ten.clone()
        return phi

    def copy(self) -> _MpsMpoParent:
        r"""
        Makes a copy of MPS or MPO by :meth:`copying<yastn.Tensor.copy>` all :class:`yastn.Tensor<yastn.Tensor>`'s
        into a new and independent instance of the same class.
        """
        phi = self.shallow_copy()
        for ind, ten in phi.A.items():
            phi.A[ind] = ten.copy()
        return phi

    def conj(self, keep_virtual_signature=False) -> _MpsMpoParent:
        r"""
        Complex conjugation of MPS/MPO, conjugating all tensors (including the central block, if present).

        As in :meth:`yastn.Tensor.conj`, it also flips the signatures of all legs and the charges.
        ``factor`` is real and positive, so it is not changed.

        Parameters
        ----------
        keep_virtual_signature : bool
            If ``True``, switch the signatures of virtual legs back to the original ones,
            using :meth:`yastn.Tensor.switch_signature`, which is more expensive than conjugation alone.
            Charges on virtual legs are flipped, consistently with the conjugated total charge.
            The default is ``False``.

        Returns
        -------
        yastn.tn.mps.MpsMpoOBC | yastn.tn.mps.MpoPBC
            New MPS/MPO; tensors are not copied if not changed.
        """
        phi = self.shallow_copy()
        for ind, ten in phi.A.items():
            phi.A[ind] = _conj_site(ten, keep_virtual_signature)
        return phi

    def to_nonsymmetric(self, native=False, key=None) -> _MpsMpoParent:
        r"""
        New MPS/MPO with all tensors converted by :meth:`yastn.Tensor.to_nonsymmetric`.

        Legs of all tensors are assumed to be consistent, i.e., connected legs carry the same charge sectors,
        so that each tensor can be converted independently and the dense legs match.
        Hard-fused physical legs are unfused, converted, and fused back,
        so that their fusion structure is kept in the non-symmetric tensors.

        Operators to be used with the converted MPS/MPO should be converted with the same ``key``.
        Where they do not carry all charge sectors of the physical legs, pass them in ``legs``
        of :meth:`yastn.Tensor.to_nonsymmetric`.

        Parameters
        ----------
        native : bool
            Passed to :meth:`yastn.Tensor.to_nonsymmetric`.
        key : Callable | str | None
            Passed to :meth:`yastn.Tensor.to_nonsymmetric`.

        Returns
        -------
        yastn.tn.mps.MpsMpoOBC | yastn.tn.mps.MpoPBC
            New MPS/MPO with non-symmetric tensors.

        Raises
        ------
        YastnError
            If the config is fermionic, as swap gates act trivially on non-symmetric tensors,
            or if any virtual leg is fused, which is not supported.
        """
        _check_not_fermionic(self.config, type(self).__name__)
        phi = self.shallow_copy()
        for ind, ten in phi.A.items():  # includes the central block A[pC], if present
            if isinstance(ten, Tensor):
                # legs are ordered (left, ket, right) for MPS and (left, ket, right, bra) for MPO;
                # the central block has two virtual legs
                virtual_axes = (0, 1) if ten.ndim == 2 else (0, 2)
                if any(ten.get_legs(axes=ax).is_fused() for ax in virtual_axes):
                    raise YastnError(f"{type(self).__name__}.to_nonsymmetric() is not supported for fused virtual legs.")
                phys_axes = tuple(ax for ax in range(ten.ndim) if ax not in virtual_axes)
                phi.A[ind] = _to_nonsymmetric_unfused(ten, axes=phys_axes, native=native, key=key)
            else:
                phi.A[ind] = ten.to_nonsymmetric(native=native, key=key)
        return phi

    def transpose(self) -> _MpsMpoParent:
        """ Transpose of MPO. For MPS, return self."""
        if self.nr_phys == 1:
            return self
        phi = self.shallow_copy()
        for n in phi.sweep(to='last'):
            phi.A[n] = phi.A[n].transpose(axes=(0, 3, 2, 1))
        return phi

    def conjugate_transpose(self, keep_virtual_signature=False) -> _MpsMpoParent:
        r"""
        Transpose and conjugate MPO. For MPS, return self.conj().

        As in :meth:`conj<yastn.tn.mps.MpsMpoOBC.conj>`, the signatures of all legs are flipped, including the virtual ones.
        Hence, by default the result cannot be directly added to an MPO with the original signatures,
        e.g., ``H + H.H`` raises an error; use ``H + H.conjugate_transpose(keep_virtual_signature=True)``.

        Parameters
        ----------
        keep_virtual_signature : bool
            If ``True``, switch the signatures of virtual legs back to the original ones,
            using :meth:`yastn.Tensor.switch_signature`, which is more expensive than conjugation alone.
            The default is ``False``.

        Returns
        -------
        yastn.tn.mps.MpsMpoOBC | yastn.tn.mps.MpoPBC
            New MPS/MPO.
        """
        if self.nr_phys == 1:
            return self.conj(keep_virtual_signature=keep_virtual_signature)
        phi = self.shallow_copy()
        for ind, ten in phi.A.items():  # includes the central block A[pC], if present
            if ten.ndim == 4:
                ten = ten.transpose(axes=(0, 3, 2, 1))
            phi.A[ind] = _conj_site(ten, keep_virtual_signature)
        return phi

    @property
    def T(self) -> _MpsMpoParent:
        r""" Transpose of MPO. For MPS, return self.

        Same as :meth:`self.transpose()<yastn.tn.mps.MpsMpoOBC.transpose>` """
        return self.transpose()

    @property
    def H(self) -> _MpsMpoParent:
        r""" Transpose and conjugate of MPO. For MPS, return self.conj().
        Signatures of virtual legs are flipped.

        Same as :meth:`self.conjugate_transpose()<yastn.tn.mps.MpsMpoOBC.conjugate_transpose>` """
        return self.conjugate_transpose()

    def reverse_sites(self) -> _MpsMpoParent:
        r"""
        New MPS/MPO with reversed order of sites and respectively transposed virtual tensor legs.
        """
        phi = type(self)(N=self.N, nr_phys=self.nr_phys)
        phi.factor = self.factor
        axes = (2, 1, 0) if self.nr_phys == 1 else (2, 1, 0, 3)
        for n in phi.sweep(to='last'):
            phi.A[n] = self.A[self.N - n - 1].transpose(axes=axes)
        if self.pC is None:
            phi.pC = None
        else:
            phi.pC = (self.N - self.pC[1] - 1, self.N - self.pC[0] - 1)
            phi.A[phi.pC] = self.A[self.pC].transpose(axes=(1, 0))
        return phi

    def __mul__(self, number) -> _MpsMpoParent:
        r"""
        New MPS/MPO multiplied by a scalar.

        The absolute value of ``number`` is accumulated in ``factor``,
        and its phase (sign) multiplies the tensor at the first site.
        Also :code:`number * psi`, :code:`psi / number`, and :code:`-psi` are supported.
        """
        phi = self.shallow_copy()
        am = abs(number)
        phi.factor = am * self.factor
        if am > 0:
            phi.A[0] = phi.A[0] * (number / am)
        return phi

    def __rmul__(self, number) -> _MpsMpoParent:
        """ New MPS/MPO with the first tensor multiplied by a scalar. """
        return self.__mul__(number)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """ This is to circumvent problems with np.float64 * Mps. """
        if ufunc.__name__ == 'multiply':
            lhs, rhs = inputs
            return rhs.__mul__(lhs)
        raise YastnError(f"{type(self).__name__}: only np.float * Mps is supported; {ufunc.__name__} was called.")

    def __neg__(self) -> _MpsMpoParent:
        """ New MPS/MPO multiplied by -1. """
        return self.__mul__(-1)

    def __truediv__(self, number) -> _MpsMpoParent:
        """ Divide MPS/MPO by a scalar. """
        return self.__mul__(1 / number)

    def virtual_leg(self, to):
        r"""
        Return the virtual :class:`yastn.Leg` at the edge of MPS/MPO.

        Parameters
        ----------
        to : str
            ``'first'`` for the left leg of the first site, or ``'last'`` for the right leg of the last site.

        Returns
        -------
        yastn.Leg
        """
        if to == 'first':
            return self.A[self.first].get_legs(axes=0)
        if to == 'last':
            return self.A[self.last].get_legs(axes=2)
        raise YastnError(f"{type(self).__name__}.virtual_leg: to should be 'first' or 'last'; got {to!r}.")

    def get_bond_dimensions(self) -> Sequence[int]:
        r"""
        Returns total bond dimensions of all virtual spaces along MPS/MPO from
        the first to the last site, including trivial leftmost and rightmost virtual spaces.
        This gives a tuple with N+1 elements.
        """
        return tuple(sum(leg.D) for leg in self.get_virtual_legs())

    def get_bond_charges_dimensions(self) -> Sequence[dict[Sequence[int], int]]:
        r"""
        Returns list of charge sectors and their dimensions for all virtual spaces along MPS/MPO
        from the first to the last site, including trivial leftmost and rightmost virtual spaces.
        Each element of the list is a dictionary {charge: sectorial bond dimension}.
        This gives a list with N+1 elements.
        """
        return [leg.tD for leg in self.get_virtual_legs()]

    def get_virtual_legs(self) -> Sequence[Leg]:
        r"""
        Returns :class:`yastn.Leg` of all virtual spaces along MPS/MPO from
        the first to the last site, in the form of the `0th` leg of each MPS/MPO tensor.
        Finally, append the rightmost virtual spaces, i.e., `2nd` leg of the last tensor,
        conjugating it so that all legs have signature `-1`.
        This gives a list with N+1 elements.
        """
        legs = [self.A[n].get_legs(axes=0) for n in self.sweep(to='last')]
        legs.append(self.A[self.last].get_legs(axes=2).conj())
        return legs

    def get_physical_legs(self) -> Sequence[Leg] | Sequence[tuple[Leg, Leg]]:
        r"""
        Returns :class:`yastn.Leg` of all physical spaces along MPS/MPO from
        the first to the last site. For MPO return a tuple of ket and bra spaces for each site.
        """
        if self.nr_phys == 2:
            return [self.A[n].get_legs(axes=(1, 3)) for n in self.sweep(to='last')]
        return [self.A[n].get_legs(axes=1) for n in self.sweep(to='last')]

    def to_matrix(self) -> Tensor:
        r"""
        Contract MPS/MPO to a single tensor and then reshape to vector/matrix by fusing all physical legs into a single leg.
        For MPOs also all dual(bra) legs are fused into a single leg.
        """
        if self.nr_phys == 1:
            axes = (tuple(range(self.N)),)
        else:
            axes = (tuple(range(0, 2 * self.N, 2)), tuple(range(1, 2 * self.N, 2)))
        return self.to_tensor().fuse_legs(axes=axes)

    def to_dict(self, level=2) -> dict:
        r"""
        Serialize MPS/MPO to a dictionary.
        Complementary functions are :meth:`yastn.tn.mps.MpsMpoOBC.from_dict` (also for ``MpoPBC``),
        or a general :meth:`yastn.from_dict`.
        See :meth:`yastn.Tensor.to_dict` for further description.
        """
        factor = self.factor if level < 2 else self.config.backend.to_numpy(self.factor)
        return {'type': type(self).__name__,
                'dict_ver': 1,
                'N': self.N,
                'pC': self.pC,
                'nr_phys': self.nr_phys,
                'factor': factor,
                'A': {k: v.to_dict(level=level) for k, v in self.A.items()}}

    @classmethod
    def from_dict(cls, d, config=None):
        r"""
        De-serializes MPS or MPO from the dictionary ``d``.
        See :meth:`yastn.Tensor.from_dict` for further description.
        """
        if d['dict_ver'] == 1:
            if cls.__name__ != d['type']:
                raise YastnError(f"{cls.__name__}.from_dict: class does not match d['type'] == {d['type']}.")
            psi = cls(N=d['N'], nr_phys=d['nr_phys'])
            psi.factor = d['factor']
            psi.pC = d['pC']
            psi.A = {k: TENSOR_CLASSES[v['type']].from_dict(v, config=config) for k, v in d['A'].items()}
            return psi
        raise YastnError(f"{cls.__name__}.from_dict: unsupported dict_ver == {d['dict_ver']}.")
