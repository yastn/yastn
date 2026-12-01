# Copyright 2025 The YASTN Authors. All Rights Reserved.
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
from __future__ import annotations
from itertools import pairwise
from typing import NamedTuple

from tqdm import tqdm

from ._env_contractions import *
from ._env_dataclasses import EnvBP_local
from .._evolution import BipartiteBondMetric, BondMetric
from .._gates_auxiliary import gate_fix_swap_gate, match_ancilla, clear_projectors, clear_operator_input
from .._geometry import Bond, Site, Lattice
from .._peps import Peps2Layers, DoublePepsTensor, PEPS_CLASSES
from ....initialize import eye
from ....tensor import YastnError, tensordot, vdot, ncon, Tensor, add as tensor_add


class BP_out(NamedTuple):
    sweeps: int = 0
    max_diff: float = None
    converged: bool = False


class EnvBP():

    def __init__(self, psi, init='eye', tol_positive=1e-12, which="BP"):
        r"""
        Environment used in belief propagation contraction scheme.

        Parameters
        ----------
        psi: yastn.tn.Peps
            PEPS lattice to be contracted using BP.
            If ``psi`` has physical legs, a double-layer PEPS with no physical legs is formed.

        init: str
            None, 'eye'. Initialization scheme, see :meth:`yastn.tn.fpeps.EnvBP.reset_`.

        which: str
            Type of environment from 'BP', 'NN+BP', 'NNN+BP', 'Ladder+BP', 'NNC+BP'
        """
        self.geometry = psi.geometry
        for name in ["dims", "sites", "nn_site", "bonds", "site2index", "Nx", "Ny", "boundary", "f_ordered", "nn_bond_dirn"]:
            setattr(self, name, getattr(self.geometry, name))

        self.psi = Peps2Layers(psi) if psi.has_physical() else psi
        self.env = Lattice(self.geometry, objects={site: EnvBP_local() for site in self.sites()})
        self.tol_positive = tol_positive
        self._set_which(which)

        if init not in (None, 'eye'):
            raise YastnError(f"EnvBP {init=} not recognized. Should be 'eye' or None.")
        if init is not None:
            self.reset_(init=init)

    def _get_which(self):
        return self._which

    def _set_which(self, which):
        if which not in ('BP', 'L4+BP', 'NN+BP', 'NNN+BP', 'NNC+BP') and "ladder" not in which.lower():
            raise YastnError(f"Type of EnvBP bond_metric {which=} not recognized.")
        self._which = which

    which = property(fget=_get_which, fset=_set_which)

    @property
    def config(self):
        return self.psi.config

    def __getitem__(self, site):
        return self.env[site]

    def __setitem__(self, site, obj):
        self.env[site] = obj

    def copy(self) -> EnvBP:
        env = EnvBP(self.psi, init=None, which=self.which)
        env.env = self.env.copy()
        return env

    def clone(self) -> EnvBP:
        env = EnvBP(self.psi, init=None, which=self.which)
        env.env = self.env.clone()
        return env

    def shallow_copy(self) -> EnvBP:
        env = EnvBP(self.psi, init=None, which=self.which)
        env.env = self.env.shallow_copy()
        return env

    def to_dict(self, level=2):
        r"""
        Serialize EnvBP to a dictionary.
        Complementary function is :meth:`yastn.EnvBP.from_dict` or a general :meth:`yastn.from_dict`.
        See :meth:`yastn.Tensor.to_dict` for further description.
        """
        return {'type': type(self).__name__,
                'dict_ver': 1,
                'which': self.which,
                'psi': self.psi.to_dict(level=level),
                'env': self.env.to_dict(level=level)}

    @classmethod
    def from_dict(cls, d, config=None):
        r"""
        De-serializes EnvBP from the dictionary ``d``.
        See :meth:`yastn.Tensor.from_dict` for further description.
        """
        if 'dict_ver' not in d:
            psi = PEPS_CLASSES["Peps"].from_dict(d['psi'], config)
            env = EnvBP(psi, init=None)
            for site in env.sites():
                for dirn, v in d['data'][site].items():
                    setattr(env[site], dirn, Tensor.from_dict(v, config))
                    tmp = getattr(env[site], dirn)
                    s = tmp.s[1]
                    S, U = tmp.eigh(axes=(0, 1), sU=s)
                    _, R = (S.sqrt() @ U.H).qr(axes=(0, 1), sQ=s)
                    setattr(env[site], dirn + 'R', R / R.norm())
            return env

        if d['dict_ver'] == 1:
            if cls.__name__ != d['type']:
                raise YastnError(f"{cls.__name__} does not match d['type'] == {d['type']}")
            psi = PEPS_CLASSES[d['psi']['type']].from_dict(d['psi'], config=config)
            env = cls(psi, init=None, which=d.get('which', 'BP'))
            env.env = Lattice.from_dict(d['env'], config=config)
            return env


    def reset_(self, init='eye'):
        r"""
        Initialize BP environment.

        Parameters
        ----------
        init: str
            For 'eye' starts with identity environments.
        """
        config = self.psi.config
        for site in self.sites():
            legs = self.psi[site].get_legs()
            for ind, dirn in enumerate(['tR', 'lR', 'bR', 'rR']):
                if self.nn_site(site, d=dirn[0]) is None or init == 'eye':
                    tmp = eye(config, legs=legs[ind].unfuse_leg(), isdiag=False)
                setattr(self[site], dirn, tmp / tmp.norm())


    def measure_1site(self, O, site=None) -> dict:
        r"""
        Calculate local expectation values within BP environment.

        Returns a number if ``site`` is provided.
        If ``None``, returns a dictionary {site: value} for all unique lattice sites.

        Parameters
        ----------
        env: EnvBP
            Class containing BP environment tensors along with lattice structure data.

        O: Tensor
            Single-site operator
        """

        if site is None:
            opdict = clear_operator_input(O, self.sites())
        else:
            opdict = {site: {(): O}}

        out = {}
        for site, ops in opdict.items():

            lenv = self[site]
            ten = self.psi[site]

            if isinstance(ten, DoublePepsTensor):
                Atlbr = ncon([ten.ket, lenv.tR, lenv.lR, lenv.bR, lenv.rR], [(1, 2, 3, 4, -4), (-0, 1), (-1, 2), (-2, 3), (-3, 4)])
                val_no = vdot(Atlbr, Atlbr)

                for nz, op in ops.items():
                    op = match_ancilla(ten.ket, op)
                    Atmp = tensordot(Atlbr, op, axes=(4, 1))
                    val_op = vdot(Atlbr, Atmp)
                    out[site + nz] = val_op / val_no
            else:
                pass

        if len(out) == 1:
            return out[site + nz]
        return out

    def measure_nn(self, O, P, bond=None) -> dict:
        r"""
        Calculate nearest-neighbor expectation values within BP environment.

        Return a number if the nearest-neighbor ``bond`` is provided.
        If ``None``, returns a dictionary {bond: value} for all unique lattice bonds.

        Parameters
        ----------
        O, P: yastn.Tensor
            Calculate <O_s0 P_s1>.
            P is applied first, which might matter for fermionic operators.

        bond: yastn.tn.fpeps.Bond | tuple[tuple[int, int], tuple[int, int]]
            Bond of the form (s0, s1). Sites s0 and s1 should be nearest-neighbors on the lattice.
        """

        if bond is None:
            if isinstance(O, dict):
                Odict = clear_operator_input(O, self.sites())
                Pdict = clear_operator_input(P, self.sites())
                out = {}
                for (s0, s1) in self.bonds():
                    for nz0, op0 in Odict[s0].items():
                        for nz1, op1 in Pdict[s1].items():
                            out[s0 + nz0, s1 + nz1] = self.measure_nn(op0, op1, bond=(s0, s1))
                return out
            else:
                return {bond: self.measure_nn(O, P, bond) for bond in self.bonds()}

        if O.ndim == 2 and P.ndim == 2:
            O = O.add_leg(s=1, axis=2)
            P = P.add_leg(s=-1, axis=2)
            O = O.swap_gate(axes=(1, 2))

        dirn = self.nn_bond_dirn(*bond)
        if O.ndim == 3 and P.ndim == 3:
            O, P = gate_fix_swap_gate(O, P, dirn, self.f_ordered(*bond))

        s0, s1 = bond if dirn in ('lr', 'tb') else bond[::-1]
        G0, G1 = (O, P) if dirn in ('lr', 'tb') else (P, O)
        env0, env1 = self[s0], self[s1]
        ten0, ten1 = self.psi[s0], self.psi[s1]

        if dirn in ('lr', 'rl'):
            tmp0 = hair_l(ten0.bra, ht=env0.t, hl=env0.l, hb=env0.b, A_ket=ten0.ket)
            tmp1 = hair_r(ten1.bra, ht=env1.t, hr=env1.r, hb=env1.b, A_ket=ten1.ket)
            val_no = vdot(tmp0, tmp1, conj=(0, 0))

            ten0 = ten0.apply_gate_on_ket(G0, dirn='l')  # if G0.ndim <= 3 else G0
            ten1 = ten1.apply_gate_on_ket(G1, dirn='r')  # if G1.ndim <= 3 else G1

            tmp0 = hair_l(ten0.bra, ht=env0.t, hl=env0.l, hb=env0.b, A_ket=ten0.ket)
            tmp1 = hair_r(ten1.bra, ht=env1.t, hr=env1.r, hb=env1.b, A_ket=ten1.ket)
            val_op = vdot(tmp0, tmp1, conj=(0, 0))
        else:  # dirn in ('tb', 'bt'):
            tmp0 = hair_t(ten0.bra, ht=env0.t, hl=env0.l, hr=env0.r, A_ket=ten0.ket)
            tmp1 = hair_b(ten1.bra, hl=env1.l, hr=env1.r, hb=env1.b, A_ket=ten1.ket)
            val_no = vdot(tmp0, tmp1, conj=(0, 0))

            ten0 = ten0.apply_gate_on_ket(G0, dirn='t')  # if G0.ndim <= 3 else G0
            ten1 = ten1.apply_gate_on_ket(G1, dirn='b')  # if G1.ndim <= 3 else G1

            tmp0 = hair_t(ten0.bra, ht=env0.t, hl=env0.l, hr=env0.r, A_ket=ten0.ket)
            tmp1 = hair_b(ten1.bra, hl=env1.l, hr=env1.r, hb=env1.b, A_ket=ten1.ket)
            val_op = vdot(tmp0, tmp1, conj=(0, 0))

        return val_op / val_no

    def update_(self) -> float:
        r"""
        Perform one step of BP update. Environment tensors are updated in place.

        Returns
        -------
        diff: maximal difference between belief tensors befor and after the update.
        """
        #
        diffs  = [self.update_bond_(bond) for bond in self.bonds('h')]
        diffs += [self.update_bond_(bond[::-1]) for bond in self.bonds('h')[::-1]]
        diffs += [self.update_bond_(bond) for bond in self.bonds('v')]
        diffs += [self.update_bond_(bond[::-1]) for bond in self.bonds('v')[::-1]]
        #
        return max(diffs)

    def update_bond_(env, bond):
        #
        env_tmp = env  # update env in-place

        bond = Bond(*bond)
        dirn = env.nn_bond_dirn(*bond)
        s0, s1 = bond
        ten0, env0 = env.psi[s0], env[s0]

        if dirn == 'lr':
            tmp = ncon([ten0.ket, env0.tR, env0.lR, env0.bR], [(1, 2, 3, -3, -4), (-0, 1), (-1, 2), (-2, 3)])
            _, R = tmp.qr(axes=((0, 1, 2, 4), 3), sQ=tmp.s[3])
            R = R / R.norm()
            diff = diff_beliefs(env[s1].lR, R)
            env_tmp[s1].lR = R
            env_tmp[s1].l = None
        if dirn == 'rl':
            tmp = ncon([ten0.ket, env0.tR, env0.bR, env0.rR], [(1, -1, 2, 3, -4), (-0, 1), (-2, 2), (-3, 3)])
            _, R = tmp.qr(axes=((0, 2, 3, 4), 1), sQ=tmp.s[1])
            R = R / R.norm()
            diff = diff_beliefs(env[s1].rR, R)
            env_tmp[s1].rR = R
            env_tmp[s1].r = None
        if dirn == 'tb':
            tmp = ncon([ten0.ket, env0.tR, env0.lR, env0.rR], [(1, 2, -2, 3, -4), (-0, 1), (-1, 2), (-3, 3)])
            _, R = tmp.qr(axes=((0, 1, 3, 4), 2), sQ=tmp.s[2])
            R = R / R.norm()
            diff = diff_beliefs(env[s1].tR, R)
            env_tmp[s1].tR = R
            env_tmp[s1].t = None
        if dirn == 'bt':
            tmp = ncon([ten0.ket, env0.lR, env0.bR, env0.rR], [(-0, 1, 2, 3, -4), (-1, 1), (-2, 2), (-3, 3)])
            _, R = tmp.qr(axes=((1, 2, 3, 4), 0), sQ=tmp.s[0])
            R = R / R.norm()
            diff = diff_beliefs(env[s1].bR, R)
            env_tmp[s1].bR = R
            env_tmp[s1].b = None

        return diff

    def bond_metric(self, Q0, Q1, s0, s1, dirn):
        r"""
        Calculates bond metric within BP environment.

        ::

            If which == 'BP':

                     t       t
                     ║       ║
                l════Q0══  ══Q1═══r
                     ║       ║
                     b       b


            If which == 'NN+BP':

                      t        t
                      ║        ║
                l══(-1 +0)══(-1 +1)══r
                      ║        ║
                l═════Q0══   ══Q1════r
                      ║        ║
                l══(+1 +0)══(+1 +1)══l
                      ║        ║
                      b        b


            If which == 'NNN+BP':

                      t       t        t       t
                      ║       ║        ║       ║
                l══(-1 -1)=(-1 +0)══(-1 +1)=(-1 +2)══r
                      ║       ║        ║       ║
                l══(+0 -1)════Q0══   ══Q1═══(+0 +2)══r
                      ║       ║        ║       ║
                l══(+1 -1)=(+1 +0)══(+1 +1)=(+1 +2)══r
                      ║       ║        ║       ║
                      b       b        b       b


            If which == 'NNC+BP':

                    t       t        t
                    ║       ║        ║
                l══(-1 -1)=(-1 +0)══(-1 +1)=rt
                    ║       ║        ║       ║
                l══(+0 -1)════Q0══   ══Q1═══(+0 +2)══r
                    ║       ║        ║       ║
                    b  l=(+1 +0)══(+1 +1)=(+1 +2)══r
                            ║        ║       ║
                            b        b       b


            If which == 'Ladder+BP':

                      t        t
                      ║        ║
                l══(-2 +0)══(-2 +1)══r
                      ║        ║
                l══(-1 +0)══(-1 +1)══r
                      ║        ║
                l═════Q0══   ══Q1════r
                      ║        ║
                l══(+1 +0)══(+1 +1)══l
                      ║        ║
                l══(+2 +0)══(+2 +1)══l
                      ║        ║
                      b        b

            If which == 'L4+BP':

                    t        t
                    ║        ║
              l══(-1 +0)══(-1 +1)══r           t        t              t        t
                    ║        ║                 ║        ║              ║        ║
              l═════Q0══   ══Q1════r  +  l═════Q0══   ══Q1════r  -  l══Q0══   ══Q1══r
                    ║        ║                 ║        ║              ║        ║
                    b        b           l══(+1 +0)══(+1 +1)══l        b        b
                                               ║        ║
                                               b        b

        """
        if dirn in ("h", "lr") and self.which == "BP":
            assert self.psi.nn_site(s0, (0, 1)) == s1
            vecl = hair_l(Q0, ht=self[s0].t, hl=self[s0].l, hb=self[s0].b)
            vecr = hair_r(Q1, ht=self[s1].t, hb=self[s1].b, hr=self[s1].r).T
            return BipartiteBondMetric(gL=vecl, gR=vecr)  # (rr' rr,  ll ll')

        if dirn in ("v", "tb") and self.which == "BP":
            assert self.psi.nn_site(s0, (1, 0)) == s1
            vect = hair_t(Q0, ht=self[s0].t, hl=self[s0].l, hr=self[s0].r)
            vecb = hair_b(Q1, hl=self[s1].l, hb=self[s1].b, hr=self[s1].r).T
            return BipartiteBondMetric(gL=vect, gR=vecb)  # (bb' bb,  tt tt')

        if dirn in ("h", "lr") and self.which == "L4+BP":
            assert self.psi.nn_site(s0, (0, 1)) == s1
            m = {d: self.psi.nn_site(s0, d=d) for d in [(-1,0), (1,0), (1,1), (-1,1)]}
            mm = dict(m)  # for testing for None
            tensors_from_psi(m, self.psi)
            m = {k: (v.ket if isinstance(v, DoublePepsTensor) else v) for k, v in m.items()}

            env_bl = cor_bl(Q0, hl=self[s0].l, hb=self[s0].b)
            env_br = cor_br(Q1, hr=self[s1].r, hb=self[s1].b)
            env_tl = cor_tl(Q0, hl=self[s0].l, ht=self[s0].t)
            env_tr = cor_tr(Q1, hr=self[s1].r, ht=self[s1].t)

            sm = mm[-1, 0]
            ctl = cor_tl(m[-1, 0]) if sm is None else cor_tl(m[-1, 0], ht=self[sm].t, hl=self[sm].l)
            wtl = 1 if sm is None else (self[sm].b.fuse_legs(axes=[(1, 0)]) @ ctl @ self[sm].r.fuse_legs(axes=[(1, 0)])).to_number()
            sm = mm[-1, 1]
            ctr = cor_tr(m[-1, 1]) if sm is None else cor_tr(m[-1, 1], ht=self[sm].t, hr=self[sm].r)
            wtr = 1 if sm is None else (self[sm].l.fuse_legs(axes=[(1, 0)]) @ ctr @ self[sm].b.fuse_legs(axes=[(1, 0)])).to_number()
            sm = mm[ 1, 1]
            cbr = cor_br(m[ 1, 1]) if sm is None else cor_br(m[ 1, 1], hb=self[sm].b, hr=self[sm].r)
            wbr = 1 if sm is None else (self[sm].t.fuse_legs(axes=[(1, 0)]) @ cbr @ self[sm].l.fuse_legs(axes=[(1, 0)])).to_number()
            sm = mm[ 1, 0]
            cbl = cor_bl(m[ 1, 0]) if sm is None else cor_bl(m[ 1, 0], hb=self[sm].b, hl=self[sm].l)
            wbl = 1 if sm is None else (self[sm].r.fuse_legs(axes=[(1, 0)]) @ cbl @ self[sm].t.fuse_legs(axes=[(1, 0)])).to_number()

            vecl = hair_l(Q0, ht=self[s0].t, hl=self[s0].l, hb=self[s0].b)
            vecr = hair_r(Q1, ht=self[s1].t, hb=self[s1].b, hr=self[s1].r)

            gt = (env_bl @ ctl @ ctr @ env_br) * (wbr * wbl)
            gb = (env_tl.T @ cbl.T @ cbr.T @ env_tr.T) * (wtr * wtl)
            g0 = tensordot(vecl, vecr, axes= ((), ())) * (wbr * wbl * wtr * wtl)
            g = (gt + gb).unfuse_legs(axes=(0, 1)).fuse_legs(axes=((1, 3), (0, 2))) - g0.fuse_legs(axes=((0, 2), (1, 3)))
            return BondMetric(g=g)

        if dirn in ("v", "tb") and self.which == "L4+BP":
            assert self.psi.nn_site(s0, (1, 0)) == s1
            m = {d: self.psi.nn_site(s0, d=d) for d in [(0,-1), (1,-1), (1,1), (0,1)]}
            mm = dict(m)  # for testing for None
            tensors_from_psi(m, self.psi)
            m = {k: (v.ket if isinstance(v, DoublePepsTensor) else v) for k, v in m.items()}

            env_tl = cor_tl(Q0, ht=self[s0].t, hl=self[s0].l)
            env_bl = cor_bl(Q1, hb=self[s1].b, hl=self[s1].l)
            env_tr = cor_tr(Q0, ht=self[s0].t, hr=self[s0].r)
            env_br = cor_br(Q1, hb=self[s1].b, hr=self[s1].r)

            sm = mm[0,  1]
            ctr = cor_tr(m[0,  1]) if sm is None else cor_tr(m[0,  1], ht=self[sm].t, hr=self[sm].r)
            wtr = 1 if sm is None else (self[sm].l.fuse_legs(axes=[(1, 0)]) @ ctr @ self[sm].b.fuse_legs(axes=[(1, 0)])).to_number()
            sm = mm[1,  1]
            cbr = cor_br(m[1,  1]) if sm is None else cor_br(m[1,  1], hb=self[sm].b, hr=self[sm].r)
            wbr = 1 if sm is None else (self[sm].t.fuse_legs(axes=[(1, 0)]) @ cbr @ self[sm].l.fuse_legs(axes=[(1, 0)])).to_number()
            sm = mm[1, -1]
            cbl = cor_bl(m[1, -1]) if sm is None else cor_bl(m[1, -1], hb=self[sm].b, hl=self[sm].l)
            wbl = 1 if sm is None else (self[sm].r.fuse_legs(axes=[(1, 0)]) @ cbl @ self[sm].t.fuse_legs(axes=[(1, 0)])).to_number()
            sm = mm[0, -1]
            ctl = cor_tl(m[0, -1]) if sm is None else cor_tl(m[0, -1], ht=self[sm].t, hl=self[sm].l)
            wtl = 1 if sm is None else (self[sm].b.fuse_legs(axes=[(1, 0)]) @ ctl @ self[sm].r.fuse_legs(axes=[(1, 0)])).to_number()

            vect = hair_t(Q0, ht=self[s0].t, hl=self[s0].l, hr=self[s0].r)
            vecb = hair_b(Q1, hl=self[s1].l, hb=self[s1].b, hr=self[s1].r)

            gr = env_tl @ ctr @ cbr @ env_bl * (wbl * wtl)
            gl = env_tr.T @ ctl.T @ cbl.T @ env_br.T * (wbr * wtr)
            g0 = tensordot(vect, vecb, axes= ((), ())) * (wbr * wbl * wtr * wtl)
            g = (gr + gl).unfuse_legs(axes=(0, 1)).fuse_legs(axes=((1, 3), (0, 2))) - g0.fuse_legs(axes=((0, 2), (1, 3)))
            return BondMetric(g=g)

        if dirn in ("h", "lr") and self.which == "NN+BP":
            assert self.psi.nn_site(s0, (0, 1)) == s1
            m = {d: self.psi.nn_site(s0, d=d) for d in [(-1,0), (1,0), (1,1), (-1,1)]}
            mm = dict(m)  # for testing for None
            tensors_from_psi(m, self.psi)
            m = {k: (v.ket if isinstance(v, DoublePepsTensor) else v) for k, v in m.items()}

            env_l = edge_l(Q0, hl=self[s0].l)  # [bl bl'] [rr rr'] [tl tl']
            env_r = edge_r(Q1, hr=self[s1].r)  # [tr tr'] [ll ll'] [br br']

            sm = mm[-1, 0]
            ctl = cor_tl(m[-1, 0]) if sm is None else cor_tl(m[-1, 0], ht=self[sm].t, hl=self[sm].l)
            sm = mm[-1, 1]
            ctr = cor_tr(m[-1, 1]) if sm is None else cor_tr(m[-1, 1], ht=self[sm].t, hr=self[sm].r)
            sm = mm[ 1, 1]
            cbr = cor_br(m[ 1, 1]) if sm is None else cor_br(m[ 1, 1], hb=self[sm].b, hr=self[sm].r)
            sm = mm[ 1, 0]
            cbl = cor_bl(m[ 1, 0]) if sm is None else cor_bl(m[ 1, 0], hb=self[sm].b, hl=self[sm].l)

            g = tensordot((cbr @ cbl) @ env_l, (ctl @ ctr) @ env_r, axes=((0, 2), (2, 0)))  # [rr rr'] [ll ll']
            return BondMetric(g=g.unfuse_legs(axes=(0, 1)).fuse_legs(axes=((1, 3), (0, 2))))

        if dirn in ("v", "tb") and self.which == "NN+BP":
            assert self.psi.nn_site(s0, (1, 0)) == s1
            m = {d: self.psi.nn_site(s0, d=d) for d in [(0,-1), (1,-1), (1,1), (0,1)]}
            mm = dict(m)  # for testing for None
            tensors_from_psi(m, self.psi)
            m = {k: (v.ket if isinstance(v, DoublePepsTensor) else v) for k, v in m.items()}

            env_t = edge_t(Q0, ht=self[s0].t)  # [lt lt'] [bb bb'] [rt rt']
            env_b = edge_b(Q1, hb=self[s1].b)  # [rb rb'] [tt tt'] [lb lb']

            sm = mm[1, -1]
            cbl = cor_bl(m[1, -1]) if sm is None else cor_bl(m[1, -1], hb=self[sm].b, hl=self[sm].l)
            sm = mm[0, -1]
            ctl = cor_tl(m[0, -1]) if sm is None else cor_tl(m[0, -1], ht=self[sm].t, hl=self[sm].l)
            sm = mm[0,  1]
            ctr = cor_tr(m[0,  1]) if sm is None else cor_tr(m[0,  1], ht=self[sm].t, hr=self[sm].r)
            sm = mm[1,  1]
            cbr = cor_br(m[1,  1]) if sm is None else cor_br(m[1,  1], hb=self[sm].b, hr=self[sm].r)

            g = tensordot((cbl @ ctl) @ env_t, (ctr @ cbr) @ env_b, axes=((0, 2), (2, 0)))  # [bb bb'] [tt tt']
            return BondMetric(g=g.unfuse_legs(axes=(0, 1)).fuse_legs(axes=((1, 3), (0, 2))))

        if dirn in ("h", "lr") and self.which == "NNN+BP":
            assert self.psi.nn_site(s0, (0, 1)) == s1
            sts = [(-1,-1), (0,-1), (1,-1), (1,0), (1,1), (1,2), (0,2), (-1,2), (-1,1), (-1,0)]
            m = {d: self.psi.nn_site(s0, d=d) for d in sts}
            mm = dict(m)  # for testing for None
            tensors_from_psi(m, self.psi)
            m = {k: (v.ket if isinstance(v, DoublePepsTensor) else v) for k, v in m.items()}

            sm = mm[0, -1]
            ell = edge_l(m[0, -1]) if sm is None else edge_l(m[0, -1], hl=self[sm].l)
            sm = mm[-1, -1]
            clt = cor_tl(m[-1, -1]) if sm is None else cor_tl(m[-1, -1], ht=self[sm].t, hl=self[sm].l)
            sm = mm[-1, 0]
            elt = edge_t(m[-1, 0]) if sm is None else edge_t(m[-1, 0], ht=self[sm].t)
            sm = mm[1, 0]
            elb = edge_b(m[1, 0]) if sm is None else edge_b(m[1, 0], hb=self[sm].b)
            sm = mm[1, -1]
            clb = cor_bl(m[1, -1]) if sm is None else cor_bl(m[1, -1], hb=self[sm].b, hl=self[sm].l)
            vecl = append_vec_tl(Q0, Q0, ell @ (clt @ elt))
            vecl = tensordot(elb @ clb, vecl, axes=((2, 1), (0, 1)))

            sm = mm[0, 2]
            err = edge_r(m[0, 2]) if sm is None else edge_r(m[0, 2], hr=self[sm].r)
            sm = mm[1, 2]
            crb = cor_br(m[1, 2]) if sm is None else cor_br(m[1, 2], hb=self[sm].b, hr=self[sm].r)
            sm = mm[1, 1]
            erb = edge_b(m[1, 1]) if sm is None else edge_b(m[1, 1], hb=self[sm].b)
            sm = mm[-1, 1]
            ert = edge_t(m[-1, 1]) if sm is None else edge_t(m[-1, 1], ht=self[sm].t)
            sm = mm[-1, 2]
            crt = cor_tr(m[-1, 2]) if sm is None else cor_tr(m[-1, 2], hr=self[sm].r, ht=self[sm].t)
            vecr = append_vec_br(Q1, Q1, err @ (crb @ erb))
            vecr = tensordot(ert @ crt, vecr, axes=((2, 1), (0, 1)))
            g = tensordot(vecl, vecr, axes=((0, 1), (1, 0)))  # [rr rr'] [ll ll']
            return BondMetric(g=g.unfuse_legs(axes=(0, 1)).fuse_legs(axes=((1, 3), (0, 2))))

        if dirn in ("v", "tb") and self.which == "NNN+BP":
            assert self.psi.nn_site(s0, (1, 0)) == s1
            sts = [(-1,-1), (0,-1), (1,-1), (2,-1), (2,0), (2,1), (1,1), (0,1), (-1,1), (-1,0)]
            m = {d: self.psi.nn_site(s0, d=d) for d in sts}
            mm = dict(m)  # for testing for None
            tensors_from_psi(m, self.psi)
            m = {k: (v.ket if isinstance(v, DoublePepsTensor) else v) for k, v in m.items()}

            sm = mm[0, -1]
            etl = edge_l(m[0, -1]) if sm is None else edge_l(m[0, -1], hl=self[sm].l)
            sm = mm[-1, -1]
            ctl = cor_tl(m[-1, -1]) if sm is None else cor_tl(m[-1, -1], ht=self[sm].t, hl=self[sm].l)
            sm = mm[-1, 0]
            ett = edge_t(m[-1, 0]) if sm is None else edge_t(m[-1, 0], ht=self[sm].t)
            sm = mm[-1, 1]
            ctr = cor_tr(m[-1, 1]) if sm is None else cor_tr(m[-1, 1], ht=self[sm].t, hr=self[sm].r)
            sm = mm[0, 1]
            etr = edge_r(m[0, 1]) if sm is None else edge_r(m[0, 1], hr=self[sm].r)
            vect = append_vec_tl(Q0, Q0, etl @ (ctl @ ett))
            vect = tensordot(vect, ctr @ etr, axes=((2, 3), (0, 1)))

            sm = mm[1, 1]
            ebr = edge_r(m[1, 1]) if sm is None else edge_r(m[1, 1], hr=self[sm].r)
            sm = mm[2, 1]
            cbr = cor_br(m[2, 1]) if sm is None else cor_br(m[2, 1], hb=self[sm].b, hr=self[sm].r)
            sm = mm[2, 0]
            ebb = edge_b(m[2, 0]) if sm is None else edge_b(m[2, 0], hb=self[sm].b)
            sm = mm[2, -1]
            cbl = cor_bl(m[2, -1]) if sm is None else cor_bl(m[2, -1], hb=self[sm].b, hl=self[sm].l)
            sm = mm[1, -1]
            ebl = edge_l(m[1, -1]) if sm is None else edge_l(m[1, -1], hl=self[sm].l)
            vecb = append_vec_br(Q1, Q1, ebr @ (cbr @ ebb))
            vecb = tensordot(vecb, cbl @ ebl, axes=((2, 3), (0, 1)))
            g = tensordot(vect, vecb, axes=((0, 2), (2, 0)))  # [bb bb'] [tt tt']
            return BondMetric(g=g.unfuse_legs(axes=(0, 1)).fuse_legs(axes=((1, 3), (0, 2))))

        if dirn in ("h", "lr") and self.which == "NNC+BP":
            assert self.psi.nn_site(s0, (0, 1)) == s1
            sts = [(-1,-1), (0,-1), (1,-1), (1,0), (1,1), (1,2), (0,2), (-1,2), (-1,1), (-1,0)]
            m = {d: self.psi.nn_site(s0, d=d) for d in sts}
            mm = dict(m)  # for testing for None
            tensors_from_psi(m, self.psi)
            m = {k: (v.ket if isinstance(v, DoublePepsTensor) else v) for k, v in m.items()}
            #
            sm = mm[-1, -1]
            clt = cor_tl(m[-1, -1]) if sm is None else cor_tl(m[-1, -1], ht=self[sm].t, hl=self[sm].l)
            sm = mm[1, -1]
            clb = cor_bl(m[1, -1]) if sm is None else cor_bl(m[1, -1], hb=self[sm].b, hl=self[sm].l)
            sm = mm[1, 2]
            crb = cor_br(m[1, 2]) if sm is None else cor_br(m[1, 2], hb=self[sm].b, hr=self[sm].r)
            sm = mm[-1, 2]
            crt = cor_tr(m[-1, 2]) if sm is None else cor_tr(m[-1, 2], hr=self[sm].r, ht=self[sm].t)
            #
            htl_t, htl_l = cut_into_hairs(clt)
            htr_r, htr_t = cut_into_hairs(crt)
            hbr_b, hbr_r = cut_into_hairs(crb)
            hbl_l, hbl_b = cut_into_hairs(clb)
            #
            # tl br path
            #
            sm = mm[0, -1]
            ell = cor_bl(m[0, -1]) if sm is None else cor_bl(m[0, -1], hb=hbl_b, hl=self[sm].l)
            sm = mm[-1, 0]
            elt = edge_t(m[-1, 0]) if sm is None else edge_t(m[-1, 0], ht=self[sm].t)
            sm = mm[-1, 1]
            ert = cor_tr(m[-1, 1]) if sm is None else cor_tr(m[-1, 1], hr=htr_r, ht=self[sm].t)
            sm = mm[1, 0]
            elb = cor_bl(m[1, 0]) if sm is None else cor_bl(m[1, 0], hb=self[sm].b, hl=hbl_l)
            sm = mm[0, 2]
            err = cor_tr(m[0, 2]) if sm is None else cor_tr(m[0, 2], hr=self[sm].r, ht=htr_t)
            sm = mm[1, 1]
            erb = edge_b(m[1, 1]) if sm is None else edge_b(m[1, 1], hb=self[sm].b)
            vecl = (ell @ clt) @ elt
            vecl = vecl.add_leg(axis=0)
            vecl = append_vec_tl(Q0, Q0, vecl, mode='self-b')
            vecl = vecl.remove_leg(axis=2)
            vecl = tensordot(elb, vecl, axes=(1, 0))
            vecr = (err @ crb) @ erb
            vecr = vecr.add_leg(axis=0)
            vecr = append_vec_br(Q1, Q1, vecr, mode='self-b')
            vecr = vecr.remove_leg(axis=2)
            vecr = tensordot(ert, vecr, axes=(1, 0))
            g1 = tensordot(vecl, vecr, axes=((0, 2), (2, 0)))  # [rr rr'] [ll ll']
            g1 = g1 / g1.trace(axes=(0, 1)).to_number()
            #
            # bl tr path
            #
            sm = mm[0, -1]
            ell = cor_tl(m[0, -1]) if sm is None else cor_tl(m[0, -1], ht=htl_t, hl=self[sm].l)
            sm = mm[-1, 0]
            elt = cor_tl(m[-1, 0]) if sm is None else cor_tl(m[-1, 0], ht=self[sm].t, hl=htl_l)
            sm = mm[-1, 1]
            ert = edge_t(m[-1, 1]) if sm is None else edge_t(m[-1, 1], ht=self[sm].t)
            sm = mm[1, 0]
            elb = edge_b(m[1, 0]) if sm is None else edge_b(m[1, 0], hb=self[sm].b)
            sm = mm[0, 2]
            err = cor_br(m[0, 2]) if sm is None else cor_br(m[0, 2], hr=self[sm].r, hb=hbr_b)
            sm = mm[1, 1]
            erb = cor_br(m[1, 1]) if sm is None else cor_br(m[1, 1], hb=self[sm].b, hr=hbr_r)
            vecl = elb @ (clb @ ell)
            vecl = vecl.add_leg(axis=3)
            vecl = append_vec_bl(Q0, Q0, vecl, mode='b-self', out_a=(3, 0))
            vecl = vecl.remove_leg(axis=1)
            vecl = tensordot(vecl, elt, axes=(2, 0))
            vecr = ert @ (crt @ err)
            vecr = vecr.add_leg(axis=3)
            vecr = append_vec_tr(Q1, Q1, vecr, mode='b-self')
            vecr = vecr.remove_leg(axis=1)
            vecr = tensordot(vecr, erb, axes=(2, 0))
            g2 = tensordot(vecl, vecr, axes=((0, 2), (2, 0)))  # [rr rr'] [ll ll']
            g2 = g2 / g2.trace(axes=(0, 1)).to_number()
            g = (g1 + g2) / 2
            return BondMetric(g=g.unfuse_legs(axes=(0, 1)).fuse_legs(axes=((1, 3), (0, 2))))

        if dirn in ("v", "tb") and self.which == "NNC+BP":
            assert self.psi.nn_site(s0, (1, 0)) == s1
            sts = [(-1,-1), (0,-1), (1,-1), (2,-1), (2,0), (2,1), (1,1), (0,1), (-1,1), (-1,0)]
            m = {d: self.psi.nn_site(s0, d=d) for d in sts}
            mm = dict(m)  # for testing for None
            tensors_from_psi(m, self.psi)
            m = {k: (v.ket if isinstance(v, DoublePepsTensor) else v) for k, v in m.items()}
            #
            sm = mm[-1, -1]
            ctl = cor_tl(m[-1, -1]) if sm is None else cor_tl(m[-1, -1], ht=self[sm].t, hl=self[sm].l)
            sm = mm[-1, 1]
            ctr = cor_tr(m[-1, 1]) if sm is None else cor_tr(m[-1, 1], ht=self[sm].t, hr=self[sm].r)
            sm = mm[2, 1]
            cbr = cor_br(m[2, 1]) if sm is None else cor_br(m[2, 1], hb=self[sm].b, hr=self[sm].r)
            sm = mm[2, -1]
            cbl = cor_bl(m[2, -1]) if sm is None else cor_bl(m[2, -1], hb=self[sm].b, hl=self[sm].l)
            #
            htl_t, htl_l = cut_into_hairs(ctl)
            htr_r, htr_t = cut_into_hairs(ctr)
            hbr_b, hbr_r = cut_into_hairs(cbr)
            hbl_l, hbl_b = cut_into_hairs(cbl)
            #
            # tl br path
            #
            sm = mm[0, -1]
            etl = edge_l(m[0, -1]) if sm is None else edge_l(m[0, -1], hl=self[sm].l)
            sm = mm[-1, 0]
            ett = cor_tr(m[-1, 0]) if sm is None else cor_tr(m[-1, 0], ht=self[sm].t, hr=htr_r)
            sm = mm[0, 1]
            etr = cor_tr(m[0, 1]) if sm is None else cor_tr(m[0, 1], ht=htr_t, hr=self[sm].r)
            sm = mm[1, 1]

            ebr = edge_r(m[1, 1]) if sm is None else edge_r(m[1, 1], hr=self[sm].r)
            sm = mm[2, 0]
            ebb = cor_bl(m[2, 0]) if sm is None else cor_bl(m[2, 0], hb=self[sm].b, hl=hbl_l)
            sm = mm[1, -1]
            ebl = cor_bl(m[1, -1]) if sm is None else cor_bl(m[1, -1], hb=hbl_b, hl=self[sm].l)

            vect = etl @ (ctl @ ett)
            vect = vect.add_leg(axis=3)
            vect = append_vec_tl(Q0, Q0, vect, mode='b-self')
            vect = vect.remove_leg(axis=1)
            vect = tensordot(vect, etr, axes=(2, 0))

            vecb = ebr @ (cbr @ ebb)
            vecb = vecb.add_leg(axis=3)
            vecb = append_vec_br(Q1, Q1, vecb, mode='b-self')
            vecb = vecb.remove_leg(axis=1)
            vecb = tensordot(vecb, ebl, axes=(2, 0))
            g1 = tensordot(vect, vecb, axes=((0, 2), (2, 0)))  # [bb bb'] [tt tt']
            g1 = g1 / g1.trace(axes=(0, 1)).to_number()
            #
            # tr bl path
            #
            sm = mm[0, -1]
            etl = cor_tl(m[0, -1]) if sm is None else cor_tl(m[0, -1], ht=htl_t, hl=self[sm].l)
            sm = mm[-1, 0]
            ett = cor_tl(m[-1, 0]) if sm is None else cor_tl(m[-1, 0], ht=self[sm].t, hl=htl_l)
            sm = mm[0, 1]
            etr = edge_r(m[0, 1]) if sm is None else edge_r(m[0, 1], hr=self[sm].r)
            sm = mm[1, 1]
            ebr = cor_br(m[1, 1]) if sm is None else cor_br(m[1, 1], hb=hbr_b, hr=self[sm].r)
            sm = mm[2, 0]
            ebb = cor_br(m[2, 0]) if sm is None else cor_br(m[2, 0], hb=self[sm].b, hr=hbr_r)
            sm = mm[1, -1]
            ebl = edge_l(m[1, -1]) if sm is None else edge_l(m[1, -1], hl=self[sm].l)

            vect = (ett @ ctr) @ etr
            vect = vect.add_leg(axis=0)
            vect = append_vec_tr(Q0, Q0, vect, mode='self-b')
            vect = vect.remove_leg(axis=2)
            vect = tensordot(etl, vect, axes=(1, 0))

            vecb = (ebb @ cbl) @ ebl
            vecb = vecb.add_leg(axis=0)
            vecb = append_vec_bl(Q1, Q1, vecb, mode='self-b', out_a=(3, 0))
            vecb = vecb.remove_leg(axis=2)
            vecb = tensordot(ebr, vecb, axes=(1, 0))
            g2 = tensordot(vect, vecb, axes=((0, 2), (2, 0)))  # [bb bb'] [tt tt']
            g2 = g2 / g2.trace(axes=(0, 1)).to_number()

            g = (g1 + g2) / 2
            return BondMetric(g=g.unfuse_legs(axes=(0, 1)).fuse_legs(axes=((1, 3), (0, 2))))


        if dirn in ("h", "lr") and "ladder" in self.which.lower():
            digits = ''.join(c for c in self.which if c.isdigit())
            nn = int(digits) if digits else 2

            assert self.psi.nn_site(s0, (0, 1)) == s1
            sites = []
            for ii in range(1, nn + 1):
                sites.extend([(-ii, 0), (-ii, 1), (ii, 0), (ii, 1)])

            m = {d: self.psi.nn_site(s0, d=d) for d in sites}
            mm = dict(m)  # for testing for None
            tensors_from_psi(m, self.psi)
            m = {k: (v.ket if isinstance(v, DoublePepsTensor) else v) for k, v in m.items()}

            ctl = cor_tl(m[-nn, 0]) if mm[-nn, 0] is None else cor_tl(m[-nn, 0], ht=self[mm[-nn, 0]].t, hl=self[mm[-nn, 0]].l)
            ctr = cor_tr(m[-nn, 1]) if mm[-nn, 1] is None else cor_tr(m[-nn, 1], ht=self[mm[-nn, 1]].t, hr=self[mm[-nn, 1]].r)
            cbr = cor_br(m[ nn, 1]) if mm[ nn, 1] is None else cor_br(m[ nn, 1], hb=self[mm[ nn, 1]].b, hr=self[mm[ nn, 1]].r)
            cbl = cor_bl(m[ nn, 0]) if mm[ nn, 0] is None else cor_bl(m[ nn, 0], hb=self[mm[ nn, 0]].b, hl=self[mm[ nn, 0]].l)

            env_tl = {ii: edge_l(m[-ii, 0]) if mm[-ii, 0] is None else edge_l(m[-ii, 0], hl=self[mm[-ii, 0]].l) for ii in range(1, nn)}
            env_tr = {ii: edge_r(m[-ii, 1]) if mm[-ii, 1] is None else edge_r(m[-ii, 1], hr=self[mm[-ii, 1]].r) for ii in range(1, nn)}
            env_br = {ii: edge_r(m[ ii, 1]) if mm[ ii, 1] is None else edge_r(m[ ii, 1], hr=self[mm[ ii, 1]].r) for ii in range(1, nn)}
            env_bl = {ii: edge_l(m[ ii, 0]) if mm[ ii, 0] is None else edge_l(m[ ii, 0], hl=self[mm[ ii, 0]].l) for ii in range(1, nn)}

            env_l = edge_l(Q0, hl=self[s0].l)  # [bl bl'] [rr rr'] [tl tl']
            env_r = edge_r(Q1, hr=self[s1].r)  # [tr tr'] [ll ll'] [br br']

            et = ctl @ ctr
            eb = cbr @ cbl
            for ii in range(1, nn):
                et = ncon([et, env_tl[ii], env_tr[ii]], [[1, 3], [-0, 2, 1], [3, 2, -1]])
                eb = ncon([eb, env_br[ii], env_bl[ii]], [[1, 3], [-0, 2, 1], [3, 2, -1]])
            g = ncon([eb, env_l, et, env_r], [[3, 2], [2, -0, 1], [1, 4], [4, -1, 3]])

        if dirn in ("v", "tb") and "ladder" in self.which.lower():
            digits = ''.join(c for c in self.which if c.isdigit())
            nn = int(digits) if digits else 2

            assert self.psi.nn_site(s0, (1, 0)) == s1
            sites = []
            for ii in range(1, nn + 1):
                sites.extend([(0, -ii), (1, -ii), (0, ii), (1, ii)])

            m = {d: self.psi.nn_site(s0, d=d) for d in sites}
            mm = dict(m)  # for testing for None
            tensors_from_psi(m, self.psi)
            m = {k: (v.ket if isinstance(v, DoublePepsTensor) else v) for k, v in m.items()}

            env_t = edge_t(Q0, ht=self[s0].t)  # [lt lt'] [bb bb'] [rt rt']
            env_b = edge_b(Q1, hb=self[s1].b)  # [rb rb'] [tt tt'] [lb lb']

            cbl = cor_bl(m[1, -nn]) if mm[1, -nn] is None else cor_bl(m[1, -nn], hb=self[mm[1, -nn]].b, hl=self[mm[1, -nn]].l)
            ctl = cor_tl(m[0, -nn]) if mm[0, -nn] is None else cor_tl(m[0, -nn], ht=self[mm[0, -nn]].t, hl=self[mm[0, -nn]].l)
            ctr = cor_tr(m[0,  nn]) if mm[0,  nn] is None else cor_tr(m[0,  nn], ht=self[mm[0,  nn]].t, hr=self[mm[0,  nn]].r)
            cbr = cor_br(m[1,  nn]) if mm[1,  nn] is None else cor_br(m[1,  nn], hb=self[mm[1,  nn]].b, hr=self[mm[1,  nn]].r)

            env_tl = {ii: edge_t(m[0, -ii]) if mm[0, -ii] is None else edge_t(m[0, -ii], ht=self[mm[0, -ii]].t) for ii in range(1, nn)}
            env_bl = {ii: edge_b(m[1, -ii]) if mm[1, -ii] is None else edge_b(m[1, -ii], hb=self[mm[1, -ii]].b) for ii in range(1, nn)}
            env_tr = {ii: edge_t(m[0,  ii]) if mm[0,  ii] is None else edge_t(m[0,  ii], ht=self[mm[0,  ii]].t) for ii in range(1, nn)}
            env_br = {ii: edge_b(m[1,  ii]) if mm[1,  ii] is None else edge_b(m[1,  ii], hb=self[mm[1,  ii]].b) for ii in range(1, nn)}

            el = cbl @ ctl
            er = ctr @ cbr
            for ii in range(1, nn):
                el = ncon([el, env_bl[ii], env_tl[ii]], [[1, 3], [-0, 2, 1], [3, 2, -1]])
                er = ncon([er, env_tr[ii], env_br[ii]], [[1, 3], [-0, 2, 1], [3, 2, -1]])
            g = ncon([el, env_t, er, env_b], [[4, 1], [1, -0, 2], [2, 3], [3, -1, 4]])

        return BondMetric(g=g.unfuse_legs(axes=(0, 1)).fuse_legs(axes=((1, 3), (0, 2))))


    def apply_patch(self):
        self.env.apply_patch()

    def move_to_patch(self, sites):
        self.env.move_to_patch(sites)

    def pre_truncation_(env, sites):
        if len(sites) > 2:
            for s0, s1 in pairwise(sites[-1::-1]):
                env.update_bond_((s0, s1))
            for s0, s1 in pairwise(sites):
                env.update_bond_((s0, s1))

    def post_truncation_(env, bond, max_sweeps=0, **kwargs):
        env.update_bond_(bond)
        env.update_bond_(bond[::-1])
        if max_sweeps > 0:
            env.iterate_(max_sweeps=max_sweeps)

    def iterate_(env, max_sweeps=1, iterator=False, diff_tol=None, **kwargs):
        r"""
        Perform BP updates :meth:`yastn.tn.fpeps.EnvBP.update_` until convergence.
        Convergence can be measured based on maximal difference between old and new tensors.

        Outputs iterator if ``iterator==True``, which allows
        inspecting ``env``, e.g., calculating expectation values,
        outside of ``iterate_`` function after each sweeps.

        Parameters
        ----------
        max_sweeps: int
            Maximal number of sweeps.

        iterator: bool
            If True, ``iterate_`` returns a generator that would yield output after every sweep.
            The default is False, in which case  ``iterate_`` sweeps are performed immediately.

        diff_tol: float
            Convergence tolerance for the change of belief tensors in one iteration.
            The default is None, in which case convergence is not checked and it is up to user to implement
            convergence check.

        Returns
        -------
        Generator if iterator is True.

        BP_out(NamedTuple)
            NamedTuple including fields:

                * ``sweeps`` number of performed lbp updates.
                * ``max_diff`` maximal difference between old and new belief tensors.
                * ``converged`` whether convergence based on ``diff_tol`` has been reached.
        """
        kwargs["iterator_step"] = kwargs.get("iterator_step", int(iterator))
        tmp = _iterate_(env, max_sweeps, diff_tol, **kwargs)
        return tmp if kwargs["iterator_step"] else next(tmp)

    def sample(self, projectors, number=1, xrange=None, yrange=None, progressbar=False, return_probabilities=False, flatten_one=True, **kwargs) -> dict[Site, list]:
        r"""
        Sample random configurations from PEPS.
        Output a dictionary linking sites with lists of sampled projectors` keys for each site.
        Projectors should be summing up to identity -- this is not checked.

        Parameters
        ----------
        projectors: Dict[Any, yast.Tensor] | Sequence[yast.Tensor] | Dict[Site, Dict[Any, yast.Tensor]]
            Projectors to sample from. We can provide a dict(key: projector), where the sampled results will be given as keys,
            and the same set of projectors is used at each site. For a list of projectors, the keys follow from enumeration.
            Finally, we can provide a dictionary between each site and sets of projectors.

        number: int
            Number of independent samples.

        xrange: tuple[int, int]
            range of rows to sample from, [r0, r1); r0 included, r1 excluded.

        yrange: tuple[int, int]
            range of columns to sample from.

        progressbar: bool
            Whether to display progressbar. The default is ``False``.

        return_probabilities: bool
            Whether to return a tuple (samples, probabilities). The default is ``False``, where a dict samples is returned.

        flatten_one: bool
            Whether, for number==1, pop one-element lists for each lattice site to return samples={site: ind, } instead of {site: [ind]}.
            The default is ``True``.
        """
        if xrange is None:
            xrange = [0, self.Nx]
        if yrange is None:
            yrange = [0, self.Ny]

        if self.nn_site((xrange[0], yrange[0]), (0, 0)) is None or \
           self.nn_site((xrange[1] - 1, yrange[1] - 1), (0, 0)) is None:
           raise YastnError(f"Window range {xrange=}, {yrange=} does not fit within the lattice.")

        sites = [Site(nx, ny) for ny in range(*yrange) for nx in range(*xrange)]
        projs_sites = clear_projectors(sites, projectors)

        out = {site: [] for site in sites}
        probabilities = []
        rands = self.psi.config.backend.rand(self.Nx * self.Ny * number)  # in [0, 1]
        count = 0

        for _ in tqdm(range(number), desc="Sample...", disable=not progressbar):
            probability = 1.
            env = {site: EnvBP_local() for site in sites}
            for (nx, ny) in sites:
                nx0, ny0 = nx % self.Nx, ny % self.Ny
                env[nx, ny] = self[nx0, ny0].shallow_copy()

            for ny in range(*yrange):
                for nx in range(*xrange):
                    nx0, ny0 = nx % self.Nx, ny % self.Ny
                    lenv = env[nx, ny]
                    ten = self.psi[nx0, ny0]
                    Atlbr = ncon([ten.ket, lenv.tR, lenv.lR, lenv.bR, lenv.rR], [(1, 2, 3, 4, -4), (-0, 1), (-1, 2), (-2, 3), (-3, 4)])
                    #
                    proj_sum = tensor_add(*projs_sites[nx, ny].values())
                    proj_sum = match_ancilla(ten.ket, proj_sum)
                    Atmp = tensordot(Atlbr, proj_sum, axes=(4, 1))
                    norm_prob = vdot(Atlbr, Atmp)
                    #
                    acc_prob = 0
                    for k, proj in projs_sites[(nx, ny)].items():
                        proj = match_ancilla(ten.ket, proj)
                        Atmp = tensordot(Atlbr, proj, axes=(4, 1))
                        prob = vdot(Atlbr, Atmp) / norm_prob
                        acc_prob += prob
                        if rands[count] <= acc_prob:
                            break
                    out[nx, ny].append(k)
                    ketp = tensordot(ten.ket, proj, axes=(4, 1)) / prob
                    if nx + 1 < xrange[1]:
                        tmp = ncon([ketp, lenv.tR, lenv.lR, lenv.rR], [(1, 2, -2, 3, -4), (-0, 1), (-1, 2), (-3, 3)])
                        _, R = tmp.qr(axes=((0, 1, 3, 4), 2), sQ=tmp.s[2])
                        env[nx + 1, ny].tR = R / R.norm()
                        env[nx + 1, ny].t = None

                    if ny + 1 < yrange[1]:
                        tmp = ncon([ketp, lenv.tR, lenv.lR, lenv.bR], [(1, 2, 3, -3, -4), (-0, 1), (-1, 2), (-2, 3)])
                        _, R = tmp.qr(axes=((0, 1, 2, 4), 3), sQ=tmp.s[3])
                        env[nx, ny + 1].lR = R / R.norm()
                        env[nx, ny + 1].l = None
                    probability *= prob
                    count += 1
            probabilities.append(probability)

        if number == 1 and flatten_one:
            out = {site: smp.pop() for site, smp in out.items()}

        if return_probabilities:
            return out, probabilities
        return out


def _iterate_(env, max_sweeps, diff_tol, **kwargs):
    """ Generator for ctmrg_(). """
    iterator_step = kwargs.get("iterator_step", 0)
    converged = None
    for sweep in range(1, max_sweeps + 1):
        max_diff = env.update_()

        if diff_tol is not None and max_diff < diff_tol:
            converged = True
            break

        if iterator_step and sweep % iterator_step == 0 and sweep < max_sweeps:
            yield BP_out(sweeps=sweep, max_diff=max_diff, converged=converged)
    yield BP_out(sweeps=sweep, max_diff=max_diff, converged=converged)


def diff_beliefs(old, new):
    try:
        return (old - new).norm()
    except YastnError:
        return 1.
