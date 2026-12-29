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
""" class yastn.Leg """
from __future__ import annotations

from typing import NamedTuple

from ._yastnerror import YastnError

__all__ = ['LegBasic', 'legs_from_dict_v2']

class LegBasic(NamedTuple):
    s: int = 1  # leg signature in (1, -1)
    t: tuple = ()  # leg charges
    D: tuple = ()  # and their dimensions

    def conj(self):
        return LegBasic(s=-self.s, t=self.t, D=self.D)

    def conj_charges(self, sym):
        tD = sorted((sym.conj_charge(tt), DD) for tt, DD in zip(self.t, self.D))
        return LegBasic(s=-self.s, t=tuple(x[0] for x in tD), D=tuple(x[1] for x in tD))

    def to_dict(self):
        r""" Serializes LegBasic to dictionary. """
        return {'type': type(self).__name__,
                'dict_ver': 1,
                's': self.s,
                't': self.t,
                'D': self.D}

    @classmethod
    def from_dict(cls, d):
        r""" De-serializes LegBasic from the dictionary ``d``. """
        if 'dict_ver' not in d:  # leg stored before it carried its own version tag
            return cls(s=d['s'], t=d['t'], D=d['D'])
        if d['dict_ver'] == 1:
            if cls.__name__ != d['type']:
                raise YastnError(f"{cls.__name__} does not match d['type'] == {d['type']}")
            return cls(s=d['s'], t=d['t'], D=d['D'])
        raise YastnError(f"LegBasic.to_dict with dict_ver = {d['dict_ver']} not supported")

    def __getitem__(self, t) -> int:
        r"""
        Size of a charge sector.

        Parameters
        ----------
        t : int | Sequence[int]
            selected charge sector
        """
        return self.D[self.t.index(t)]

    def add_charge(self, t, D) -> LegBasic:
        r"""
        Add a space of charge t and dimension D.

        Parameters
        ----------
        t : int | Sequence[int]
            selected charge sector
        """
        t = tuple(t)
        di = 1 if t in self.t else 0
        ind = sum(x < t for x in self.t)
        newt = self.t[:ind] + (t,) + self.t[ind+di:]
        newD = self.D[:ind] + (D,) + self.D[ind+di:]
        return LegBasic(s=self.s, t=newt, D=newD)

    def __contains__(self, t) -> bool:
        r"""
        Test if charge sector is in the leg.

        Parameters
        ----------
        t : int | Sequence[int]
            selected charge sector
        """
        return t in self.t

    def __str__(self):
        return (f"LegBasic(s={self.s}, t={self.t}, D={self.D})")

    def __repr__(self) -> str:
        return str(self)

    def basic(self) -> LegBasic:
        return self

    @property
    def tD(self) -> dict[tuple, int]:
        r"""
        Return charge sectors `t` and their sizes `D` as a dictionary ``{t: D}``.
        """
        return dict(zip(self.t, self.D))

    def are_consistent(self, other, sgn=-1) -> bool:
        tD0, tD1 = self.tD, other.tD
        return not (self.s != sgn * other.s or any(tD0[k] != tD1[k] for k in tD0.keys() & tD1.keys()))

    def union(self, other, isdiag=False) -> LegBasic:
        if not isdiag and not self.are_consistent(other, sgn=1):
            raise ValueError("Cannot take an union of inconsistent legs")
        tD0, tD1 = self.tD, other.tD
        if isdiag:  # takes larger dimension for common charge
            tD = [(k, max(tD0.get(k, 0), tD1.get(k, 0))) for k in sorted(tD0.keys() | tD1.keys())]
        else:
            tD = sorted({**tD0, **tD1}.items())
        return LegBasic(s=self.s, t=tuple(x[0] for x in tD), D=tuple(x[1] for x in tD))

    def intersection(self, other) -> LegBasic:
        if not self.are_consistent(other, sgn=1):
            raise ValueError("Cannot take an intersection of inconsistent legs")
        tD0, tD1 = self.tD, other.tD
        t = tuple(sorted(tD0.keys() & tD1.keys()))
        return LegBasic(s=self.s, t=t, D=tuple(tD0[k] for k in t))

    def trim(self, tsub) -> LegBasic:
        tD = self.tD
        return LegBasic(s=self.s, t=tuple(tsub), D=tuple(tD[k] for k in tsub))

    def is_consistent(self):
        assert isinstance(self, LegBasic)
        assert isinstance(self.s, int)
        assert self.s in (-1, 1)
        assert isinstance(self.t, tuple)
        assert isinstance(self.D, tuple)
        assert all(isinstance(x, int) for tt in self.t for x in tt)
        assert all(isinstance(x, int) for x in self.D)
        assert len(self.t) == len(self.D)
        assert all(t0 < t1 for t0, t1 in zip(self.t, self.t[1:]))  # charges are sorted and do not repeat
        assert all(x >= 0 for x in self.D)
        return True


def legs_from_dict_v2(struct):
    nsym = len(struct['n'])
    ndim = len(struct['s'])
    legs = []
    for i in range(ndim):
        tDn = {tn[i * nsym: (i + 1) * nsym]: Dn[i] for tn, Dn in zip(struct['t'], struct['D'])}
        tDn = dict(sorted(tDn.items()))
        leg = LegBasic(s=struct['s'][i], t=tuple(tDn.keys()), D=tuple(tDn.values()))
        legs.append(leg)
    return tuple(legs)
