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
""" Interface of a vector in Krylov methods. """
from __future__ import annotations
from typing import Any, Protocol, runtime_checkable

__all__ = ['KrylovVector']


@runtime_checkable
class KrylovVector(Protocol):
    r"""
    What :meth:`yastn.expmv`, :meth:`yastn.eigs`, and :meth:`yastn.lin_solver` need from a vector.

    Any object that has the members below can be used; it does not have to inherit from this class.
    In particular, :class:`yastn.Tensor` is a ``KrylovVector``.
    ``isinstance(v, yastn.KrylovVector)`` checks that all members are present, but not how they work.
    All operations should return new objects, without changing the existing ones.

    Attributes
    ----------
    config : :ref:`YASTN configuration <tensor/configuration:yastn  configuration>`
        Only ``config.backend`` is used, for operations on small matrices projected on the Krylov space.
    """
    config: Any

    def vdot(self, other) -> 'scalar':  # noqa: F821 -- a scalar of the backend
        r"""
        Inner product :math:`\langle \textrm{self}|\textrm{other} \rangle`, linear in ``other``, as a scalar of the backend.

        It can be a real inner product of complex data, if ``f`` is linear only for real coefficients.
        """

    def norm(self) -> 'scalar':  # noqa: F821 -- a scalar of the backend
        r"""
        Norm following from the inner product, :math:`\sqrt{\langle \textrm{self}|\textrm{self} \rangle}`, as a scalar of the backend.
        """

    def add(self, *others, amplitudes=None, **kwargs) -> KrylovVector:
        r"""
        Linear combination of ``self`` and ``others`` (possibly none), exact up to the machine precision.

        ``amplitudes`` has one number for each vector, starting with ``self``. It is a list or a 1D array of the backend,
        and can be complex also for real vectors. ``kwargs`` are the additional arguments of the Krylov method.
        """

    def __mul__(self, number) -> KrylovVector:
        r""" Product with a number. """

    def __truediv__(self, number) -> KrylovVector:
        r""" Division by a number. """
