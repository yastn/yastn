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
""" Environments for the <mps| mpo |mps> and <mps|mps> contractions. """
from __future__ import annotations
import abc
import copy
from numbers import Integral, Number

from ._mps_obc import MpsMpoOBC, MpoPBC
from ...initialize import eye
from ...tensor import tensordot, ncon, vdot, Tensor, YastnError


def Env(bra, target, **kwargs):
    r"""
    Initialize a proper environment supporting contraction of MPS/MPO's:
    :math:`\langle \textrm{bra} | \textrm{target} \rangle` where
    :math:`|\textrm{target} \rangle` can be an MPS/MPO, an operator acting on MPS/MPO, or a sum of thereof.

    Parameters
    ----------
    bra : yastn.tn.mps.MpsMpoOBC
        Can be an MPS or an MPO -- the target should be of the matching form.

    target : Sequence | yastn.tn.mps.MpsMpoOBC
        Dispatch over a set of supported targets:

        * ket or [ket] for :math:`\langle \textrm{bra} | \textrm{ket} \rangle`.
        * [mpo, ket]  for :math:`\langle \textrm{bra} | \textrm{mpo} | \textrm{ket} \rangle`.
        * [[mpo_1, mpo_2, ...], ket] for :math:`\langle \textrm{bra} | \sum_i \textrm{mpo}_i | \textrm{ket} \rangle`.
        * [[ket_1], [mpo_2, ket_2], [[mpo_3, mpo_4], ket_3]] for a sum of any combination of the above.

        Here, ``mpo`` can also be a :class:`yastn.tn.mps.MpoPBC`, which is supported only for MPS ``bra`` and ``ket``.
        For MPO ``bra`` and ``ket`` (e.g., purifications), an OBC ``mpo`` acts on the ket (physical) legs,
        unless it has an attribute ``flag == 'on_bra'``, in which case it acts on the bra (ancilla) legs.

    precompute : bool
        Keyword argument. If ``True``, use the environment caching the contraction of
        environments with the neighbouring MPO tensors, which speeds up repeated applications of the effective Hamiltonian.
        It is used only for an MPS ``bra`` and ``ket`` with an OBC MPO, and ignored otherwise. The default is ``False``.

    Returns
    -------
    yastn.tn.mps._env.EnvParent
        Environment object supporting, among others, :meth:`setup_`, :meth:`update_env_`, and :meth:`measure`.

    Note
    ----
    :meth:`compression_<yastn.tn.mps.compression_>` directly calls ``Env(psi, target)``.
    :meth:`dmrg_<yastn.tn.mps.dmrg_>` and :meth:`tdvp_<yastn.tn.mps.tdvp_>` call ``Env(psi, target=[H, psi])``.
    """
    if isinstance(target, MpsMpoOBC):
        return Env2(bra=bra, ket=target)  # ket
    if isinstance(target[-1], MpsMpoOBC):
        ket = target[-1]
        if len(target) == 1:
            return Env2(bra=bra, ket=target[0])
        if len(target) == 2:
            op = target[0]
            if isinstance(op, MpsMpoOBC):
                if ket.nr_phys == 1:
                    if kwargs.get('precompute'):
                        return Env_mps_mpo_mps_precompute(bra, op, ket)
                    return Env_mps_mpo_mps(bra, op, ket)
                elif ket.nr_phys == 2 and hasattr(op, 'flag') and op.flag == 'on_bra':
                    return Env_mpo_mpobra_mpo(bra, op, ket)
                else:  # ket.nr_phys == 2 and default 'on_ket"
                    return Env_mpo_mpo_mpo(bra, op, ket)
            elif isinstance(op, MpoPBC):
                if bra.nr_phys != 1:
                    raise YastnError("Env: Application of MpoPBC on Mpo is not supported. "
                                     "Contact developers to add this functionality.")
                return Env_mps_mpopbc_mps(bra, op, ket)
            elif hasattr(op, '__iter__'):
                return Env_sum([Env(bra, [o, ket], **kwargs) for o in op])
            else:
                raise YastnError("Env: Input cannot be parsed.")
        raise YastnError("Env: Input cannot be parsed.")  # len(target) > 2

    # simple environments are handled
    # we flatten more complicated ones into Env_sum
    envs = []
    for tmp in target:
        if not hasattr(tmp, '__iter__'):
            raise YastnError("Env: Input cannot be parsed.")
        env = Env(bra, tmp, **kwargs)
        if isinstance(env, Env_sum):
            envs.extend(env.envs)
        else:
            envs.append(env)
    return Env_sum(envs)


class EnvParent(metaclass=abc.ABCMeta):
    r"""
    Interface for environments of 1D tensor networks, :math:`\langle \textrm{bra} | \textrm{target} \rangle`.
    """
    # Developer notes (internal conventions, not part of the public documentation).
    #
    # Environment tensors are stored in the dictionary self.F:
    #   * F[n - 1, n] is the left environment, contracting all sites up to n - 1;
    #     F[-1, 0] is the trivial environment at the first edge.
    #   * F[n + 1, n] is the right environment, contracting all sites from n + 1;
    #     F[N, N - 1] is the trivial environment at the last edge.
    #   * Env_mps_mpo_mps_precompute adds cached keys (n - 1, n, n) and (n + 1, n, n), see its get_FL and get_FR.
    #
    # Legs of the environment tensors are ordered as:
    #   * <bra|ket>:                left (bra, ket), right (ket, bra).
    #   * <bra|mpo|ket>, OBC MPO:   left and right (ket, mpo, bra).
    #   * <bra|mpo|ket>, PBC MPO:   left and right (ket, mpo, mpo boundary, bra),
    #                               where the third leg carries the MPO bond closing the periodic boundary.
    # Code outside of this module relies on this layout: mps.rdm, fpeps/envs/_env_cluster_approximate.py,
    # and fpeps/envs/_env_ctm_measure.py index env.F directly.
    #
    # update_env_ is the only method storing environments in F. It calls update_env_to_last / update_env_to_first,
    # which return the new environment without modifying F, so that measure can also apply them to
    # intermediate environments that are not stored.

    def __init__(self, bra=None) -> None:
        self.config = bra.config
        self.bra = bra
        self.N = self.bra.N
        self.nr_phys = bra.nr_phys
        self.F = {}  # dict of envs dict[tuple[int, int], Tensor]

    def setup_(self, to='last'):
        r"""
        Setup all environments in given direction.

        Parameters
        ----------
        to : str | int | tuple[int, int]
            If to == ``first`` or ``last``, sweep all sites, preparing respectively, right and left environments.
            Otherwise, to specifies a site or a bond, environments of which to calculate by sweeping from edges.

        Returns
        -------
        EnvParent
            ``self``, for chaining.
        """
        if isinstance(to, str):
            if to not in ('first', 'last'):
                raise YastnError("Env: to should be 'first' or 'last'.")
            for n in self.bra.sweep(to=to):
                self.update_env_(n, to=to)
        else:
            if isinstance(to, Integral):
                to = (to - 1, to + 1)
            # assume to is a tuple
            for n in range(to[0] + 1):
                self.update_env_(n, to='last')
            for n in range(self.N-1, to[1] - 1, -1):
                self.update_env_(n, to='first')
        return self

    def clear_site_(self, *args):
        r"""
        Clear environments pointing from sites whose indices are provided in args.
        """
        for n in args:
            self.F.pop((n, n - 1), None)
            self.F.pop((n, n + 1), None)

    @abc.abstractmethod
    def factor(self) -> Number:
        r"""
        Collect factors from constituent MPSs and MPOs.
        """

    @abc.abstractmethod
    def measure(self, bd=(-1, 0)) -> Number:
        r"""
        Calculate overlap between environments at ``bd`` bond.

        Parameters
        ----------
        bd : tuple[int, int]
            Index of bond at which to calculate overlap. Left and right environments at this bond should be calculated
            beforehand, e.g., with :meth:`setup_`.
            The default is (-1, 0), i.e., the left edge, which requires ``setup_(to='first')``.
            Environments of the sites between the two ends of a longer bond are contracted (without storing them).

        Returns
        -------
        Number
            The full contraction, including the factors of constituent MPSs and MPOs.
        """

    def _envs_at_bond(self, bd):
        r"""
        Left and right environments at bond ``bd``, for :meth:`measure`.

        For a longer bond, the sites between its two ends are included in the left environment (without storing it).
        """
        n1, n2 = sorted(bd)
        vecL = self.F[n1, n1 + 1]
        for n in range(n1 + 1, n2):
            vecL = self.update_env_to_last(vecL, n)
        return vecL, self.F[n2, n2 - 1]

    def update_env_(self, n, to='last'):
        r"""
        Update environment including site ``n``, in the direction given by ``to``.

        Parameters
        ----------
        n : int
            Index of site to include to the environment.
        to : str
            ``'first'`` or ``'last'``.
        """
        if to == 'last':
            self.F[n, n + 1] = self.update_env_to_last(self.F[n - 1, n], n)
        elif to == 'first':
            self.F[n, n - 1] = self.update_env_to_first(self.F[n + 1, n], n)
        else:
            raise YastnError("Env: to should be 'first' or 'last'.")

    @abc.abstractmethod
    def update_env_to_last(self, vecL, n) -> Tensor:
        r"""
        Return the left environment including site ``n``, given the left environment ``vecL`` up to site ``n - 1``.

        It does not modify ``self.F``.
        """

    @abc.abstractmethod
    def update_env_to_first(self, vecR, n) -> Tensor:
        r"""
        Return the right environment including site ``n``, given the right environment ``vecR`` from site ``n + 1``.

        It does not modify ``self.F``.
        """

    @abc.abstractmethod
    def Heff0(self, C, bd) -> Tensor:
        r"""
        Action of Heff on central block ``Heff0 @ C``.

        Parameters
        ----------
        C : yastn.Tensor
            A central block.
        bd : tuple[int, int]
            Index of bond on which it acts, e.g. (1, 2) [or (2, 1) as it is ordered].
        """

    @abc.abstractmethod
    def Heff1(self, A, n) -> Tensor:
        r"""
        Action of Heff on a single site MPS tensor ``Heff1 @ A``.

        Parameters
        ----------
        A : yastn.Tensor
            Site tensor.
        n : int
            Index of corresponding site.
        """

    def project_ket_on_bra_1(self, n) -> Tensor:
        r"""
        Action of Heff1 on ``n``-th ket MPS tensor ``Heff1 @ ket[n]``.
        """
        A = self.ket.pre_1site(n)
        return self.Heff1(A, n) * self.ket.factor

    @abc.abstractmethod
    def Heff2(self, AA, bd) -> Tensor:
        r"""
        Action of Heff on a merged tensor of two sites ``Heff2 @ AA``.

        Parameters
        ----------
        AA : yastn.Tensor
            Merged tensor for 2 sites, with legs as returned by ``MpsMpoOBC.pre_2site``, i.e.,
            (left virtual, physical n, physical n + 1, right virtual) for MPS, and
            (left virtual, (ket n, ket n + 1), (bra n, bra n + 1), right virtual) for MPO.
            The result has the same legs.
        bd : tuple[int, int]
            Index of bond on which it acts, e.g. (1, 2) [or (2, 1) as it gets ordered].
        """

    def project_ket_on_bra_2(self, bd) -> Tensor:
        r"""
        Action of Heff2 on ``bd=(n, n+1)`` ket MPS tensors ``Heff2 @ AA``.
        """
        AA = self.ket.pre_2site(bd)
        return self.Heff2(AA, bd) * self.ket.factor

    @abc.abstractmethod
    def charges_missing(self, n):
        """
        Auxiliary function for the choice between 1-site and 2-site updates in '12site' TDVP.
        It checks if some charges are missing on the physical leg of the state
        as compared to the physical leg of the operator.

        In some corner cases, it is possible that symmetries might restrict
        1-site update from including this charge into the physical leg of psi.
        2-site update is better in such cases.
        """

    def hole(self, n) -> Tensor:
        r"""
        Environment of the MPO tensor ``op[n]``, i.e., the full network with ``op[n]`` removed.

        The returned tensor has the legs of ``op[n]`` in the same order, so that
        contracting all of them with ``op[n]`` gives ``measure() / factor()``.
        It is used in :mod:`yastn.tn.fpeps` boundary MPS environments.
        Supported for MPS ``bra`` and ``ket``, with OBC or PBC MPO ``op``.
        """
        raise NotImplementedError(f"hole is not implemented in {type(self).__name__}.")

    def shallow_copy(self):
        r"""
        A shallow copy of environment class, that creates a new copy of dictionary storing env tensors.
        """
        env = copy.copy(self)
        env.F = dict(self.F)
        return env


class Env_sum(EnvParent):
    r"""
    Sum of environments ``envs`` sharing the same ``bra``, e.g., for
    :math:`\langle \textrm{bra} | \sum_i \textrm{mpo}_i | \textrm{ket} \rangle`.

    Updates are delegated to the constituent environments; measurements and actions of effective operators are summed.
    """

    def __init__(self, envs):
        super().__init__(bra=envs[0].bra)
        self.envs = envs

    def clear_site_(self, *args):
        for env in self.envs:
            env.clear_site_(*args)

    def factor(self):
        return 1

    def update_env_(self, n, to='last'):
        for env in self.envs:
            env.update_env_(n, to)

    def update_env_to_last(self, vecL, n):  # pragma: no cover
        raise NotImplementedError("Env_sum updates the environments of its terms in update_env_.")

    def update_env_to_first(self, vecR, n):  # pragma: no cover
        raise NotImplementedError("Env_sum updates the environments of its terms in update_env_.")

    def measure(self, bd=(-1, 0)):
        return sum(env.measure(bd) for env in self.envs)

    def _sum(self, method, *args):
        r""" Sum of the results of ``method(*args)`` of the constituent environments. """
        tmp = getattr(self.envs[0], method)(*args)
        for env in self.envs[1:]:
            tmp = tmp + getattr(env, method)(*args)
        return tmp

    def Heff0(self, C, bd):
        return self._sum('Heff0', C, bd)

    def Heff1(self, A, n):
        return self._sum('Heff1', A, n)

    def project_ket_on_bra_1(self, n):
        return self._sum('project_ket_on_bra_1', n)

    def Heff2(self, AA, bd):
        return self._sum('Heff2', AA, bd)

    def project_ket_on_bra_2(self, bd):
        return self._sum('project_ket_on_bra_2', bd)

    def charges_missing(self, n):
        return any(env.charges_missing(n) for env in self.envs)

    def shallow_copy(self):
        r"""
        A shallow copy of environment class, with shallow copies of the constituent environments.
        """
        env = copy.copy(self)
        env.envs = [x.shallow_copy() for x in self.envs]
        return env


class Env2(EnvParent):
    r"""
    Environment for the overlap :math:`\langle \textrm{bra} | \textrm{ket} \rangle` of two MPSs (or two MPOs).

    It is used for overlaps and, with :meth:`update_env_op_`, for expectation values of local operators.
    ``n_left`` is the charge of the left boundary environment ``F[-1, 0]``;
    a non-zero value compensates the total charge of local operators inserted between bra and ket.
    """

    def __init__(self, bra=None, ket=None, n_left=None):
        super().__init__(bra)
        self.ket = ket

        if self.bra.nr_phys != self.ket.nr_phys:
            raise YastnError('Env: bra and ket should have the same number of physical legs.')
        if self.bra.N != self.ket.N:
            raise YastnError('Env: bra and ket should have the same number of sites.')

        legs = [self.bra.virtual_leg('first'), self.ket.virtual_leg('first').conj()]
        self.F[-1, 0] = eye(self.config, legs=legs, isdiag=False, n=n_left)
        legs = [self.ket.virtual_leg('last').conj(), self.bra.virtual_leg('last')]
        self.F[self.N, self.N - 1] = eye(self.config, legs=legs, isdiag=False)

    def factor(self):
        return self.bra.factor * self.ket.factor

    def measure(self, bd=(-1, 0)):
        vecL, vecR = self._envs_at_bond(bd)
        return self.factor() * tensordot(vecL, vecR, axes=((0, 1), (1, 0))).to_number()

    def update_env_to_first(self, vecR, n):
        tmp = tensordot(self.ket.A[n], vecR, axes=(2, 0))
        tmp = tmp.swap_gate(axes=1, charge=vecR.n)
        axes = ((1, 2), (1, 2)) if self.nr_phys == 1 else ((1, 3, 2), (1, 2, 3))
        return tensordot(tmp, self.bra.A[n].conj(), axes=axes)

    def update_env_to_last(self, vecL, n):
        tmp = tensordot(vecL, self.ket.A[n], axes=(1, 0))
        tmp = tmp.swap_gate(axes=1, charge=vecL.n)
        axes = ((0, 1), (0, 1)) if self.nr_phys == 1 else ((0, 1, 3), (0, 1, 3))
        return tensordot(self.bra.A[n].conj(), tmp, axes=axes)

    def Heff0(self, C, bd):  # pragma: no cover
        raise NotImplementedError("Should not be triggered by current higher-level functions.")

    def Heff1(self, A, n):
        return self.F[n - 1, n] @ A @ self.F[n + 1, n]

    def Heff2(self, AA, bd):
        """ Heff2 @ AA """
        n1, n2 = sorted(bd)
        return self.F[n1 - 1, n1] @ AA @ self.F[n2 + 1, n2]

    def update_env_op_(self, n, op, to='first'):
        """
        Contractions for 2-layer environment update, with on-site operator ``op`` applied on site ``n``.

        If the operator has a charge, it gets propagated to the environment;
        In to='last', the charge of the environment is propagated with a proper swap gate,
        so that in measure_2site, a combination of to='last' and 'first'
        corresponds to the situation where the latter operator is applied first.
        Conventions are adapted to application in measure_1site, measure_2site,
        and measure_nsite, consistently with fermionic order.
        """
        if to not in ('first', 'last'):
            raise YastnError("Env: to should be 'first' or 'last'.")
        if to == 'first':
            tmp = tensordot(self.ket.A[n], self.F[n + 1, n], axes=(2, 0))
            tmp = tensordot(op, tmp, axes=(1, 1))
            axes = ((0, 2), (1, 2)) if self.nr_phys == 1 else ((0, 3, 2), (1, 2, 3))
            self.F[n, n - 1] = tensordot(tmp, self.bra.A[n].conj(), axes=axes)
        else:  # to == 'last'
            tmp = tensordot(self.bra.A[n].conj(), self.F[n - 1, n], axes=(0, 0))
            tmp = tensordot(op, tmp, axes=(0, 0))
            tmp = tmp.swap_gate(axes=0, charge=tmp.n)
            axes = ((2, 0), (0, 1)) if self.nr_phys == 1 else ((3, 0, 2), (0, 1, 3))
            self.F[n, n + 1] = tensordot(tmp, self.ket.A[n], axes=axes)

    def charges_missing(self, n):  # pragma: no cover
        raise NotImplementedError("Should not be triggered by current higher-level functions.")


PROJECT_PENALTY = 100  # default penalty of Env_project, used for MPSs in dmrg_(..., project=[...]) without explicit penalty


class Env_project(Env2):
    r"""
    Environment for the projector :math:`\textrm{penalty} \cdot |\textrm{proj}\rangle\langle\textrm{proj}|`,
    added to the effective Hamiltonian in :meth:`yastn.tn.mps.dmrg_` to target excited states orthogonal to ``proj``.
    Only MPS is supported.
    """

    def __init__(self, bra, proj, penalty=PROJECT_PENALTY):
        super().__init__(bra, proj)
        self.penalty = penalty
        if self.nr_phys != 1:
            raise YastnError("Env: Env_project works only for MPS, i.e., bra.nr_phys==1. Ask developers if extension needed.")

    def Heff1(self, A, n):
        tmp = self.ket.A[n] @ self.F[n + 1, n]
        if A.ndim == 2:
            tmp = tmp.fuse_legs(axes=(0, (1, 2)))
        tmp = self.F[n - 1, n] @ tmp
        return tmp * (self.penalty * vdot(tmp, A))

    def Heff2(self, AA, bd):
        """ Heff2 @ AA """
        n1, n2 = sorted(bd)
        tmp1 = self.F[n1 - 1, n1] @ self.ket.A[n1]
        tmp2 = self.ket.A[n2] @ self.F[n2 + 1, n2]
        if AA.ndim == 2:
            tmp1 = tmp1.fuse_legs(axes=((0, 1), 2))
            tmp2 = tmp2.fuse_legs(axes=(0, (1, 2)))
        tmp = tmp1 @ tmp2
        return tmp * (self.penalty * vdot(tmp, AA))


class EnvParent_3(EnvParent):
    r"""
    Base class for environments of :math:`\langle \textrm{bra} | \textrm{op} | \textrm{ket} \rangle` with an MPO ``op``.
    """

    def __init__(self, bra, op, ket):
        super().__init__(bra)
        self.ket = ket
        self.op = op

        if op.N != self.N or ket.N != self.N:
            raise YastnError("Env: MPO operator, bra and ket should have the same number of sites.")
        if self.bra.nr_phys != self.ket.nr_phys:
            raise YastnError('Env: bra and ket should have the same number of physical legs.')
        if self.op.nr_phys != 2:
            raise YastnError('Env: MPO operator should have 2 physical legs.')

    def factor(self) -> float:
        return self.bra.factor * self.op.factor * self.ket.factor

    charges_axis = 1  # leg of op and bra compared in charges_missing: the physical one

    def charges_missing(self, n):
        op_t = self.op.A[n].get_legs(axes=self.charges_axis).t
        psi_t = self.bra.A[n].get_legs(axes=self.charges_axis).t
        return any(tt not in psi_t for tt in op_t)

    def measure(self, bd=(-1, 0)):
        vecL, vecR = self._envs_at_bond(bd)
        return self.factor() * vdot(vecL, vecR, conj=(0, 0))


class EnvParent_3_obc(EnvParent_3):
    r"""
    Base class for environments of :math:`\langle \textrm{bra} | \textrm{op} | \textrm{ket} \rangle` with an MPO ``op`` with
    open boundaries.
    """

    def __init__(self, bra, op, ket):
        super().__init__(bra, op, ket)

        legs = [self.ket.virtual_leg('first').conj(), self.bra.virtual_leg('first')]
        legv = op.virtual_leg('first').conj()
        n_lt = ket.config.sym.add_charges(legv.t[0], signatures=(legv.s,), new_signature=-1)
        tmp = eye(self.config, legs=legs, isdiag=False, n=n_lt)
        self.F[-1, 0] = tmp.add_leg(axis=1, leg=legv)

        legs = [self.ket.virtual_leg('last').conj(), self.bra.virtual_leg('last')]
        legv = op.virtual_leg('last').conj()
        n_rt = ket.config.sym.add_charges(legv.t[0], signatures=(legv.s,), new_signature=-1)
        tmp = eye(self.config, legs=legs, isdiag=False, n=n_rt)
        self.F[self.N, self.N - 1] = tmp.add_leg(axis=1, leg=legv)

    def Heff0(self, C, bd):
        n1, n2 = sorted(bd)
        tmp = tensordot(self.F[n1, n2], C @ self.F[n2, n1], axes=((0, 1), (0, 1)))
        return tmp * self.op.factor


class Env_mps_mpo_mps(EnvParent_3_obc):
    r"""
    Environment for :math:`\langle \textrm{bra} | \textrm{op} | \textrm{ket} \rangle` with MPS ``bra`` and ``ket``, and OBC MPO
    ``op``.
    """

    def update_env_to_last(self, vecL, n):
        tmp = vecL @ self.bra.A[n].conj()
        tmp = tensordot(self.op.A[n], tmp, axes=((0, 1), (1, 2)))
        return tensordot(self.ket.A[n], tmp, axes=((0, 1), (2, 1)))

    def update_env_to_first(self, vecR, n):
        tmp = self.ket.A[n] @ vecR
        tmp = tensordot(tmp, self.op.A[n], axes=((2, 1), (2, 3)))
        return tensordot(tmp, self.bra.A[n].conj(), axes=((3, 1), (1, 2)))

    def Heff1(self, A, n):
        tmp = A @ self.F[n + 1, n]
        tmp = tensordot(self.op.A[n], tmp, axes=((2, 3), (2, 1)))
        tmp = tensordot(self.F[n - 1, n], tmp, axes=((0, 1), (2, 0)))
        return tmp * self.op.factor

    def Heff2(self, AA, bd):
        n1, n2 = sorted(bd)
        tmp = AA @ self.F[n2 + 1, n2]
        tmp = tensordot(self.op.A[n2], tmp, axes=((2, 3), (3, 2)))
        tmp = tensordot(self.op.A[n1], tmp, axes=((2, 3), (0, 3)))
        tmp = tensordot(self.F[n1 - 1, n1], tmp, axes=((0, 1), (3, 0)))
        return tmp * self.op.factor

    def hole(self, n):
        tmp = self.F[n - 1, n] @ self.bra.A[n].conj()
        tmp = tensordot(tmp, self.F[n + 1, n], axes=(3, 2))
        tmp = tensordot(tmp, self.ket.A[n], axes=((3, 0), (2, 0)))
        return tmp


class Env_mps_mpo_mps_precompute(Env_mps_mpo_mps):
    r"""
    Variant of :class:`Env_mps_mpo_mps` that caches the environments contracted with the MPO tensor of the neighbouring site:
    ``F[n - 1, n, n]`` is ``F[n - 1, n]`` contracted with ``op[n]`` (see :meth:`get_FL`),
    and ``F[n + 1, n, n]`` is ``F[n + 1, n]`` contracted with ``op[n]`` (see :meth:`get_FR`).
    They are reused in consecutive applications of :meth:`Heff1` and :meth:`Heff2`, and in :meth:`update_env_`.
    """

    def clear_site_(self, *args):
        r"""
        Clear environments pointing from sites whose indices are provided in args,
        including the cached environments derived from them.
        """
        for n in args:
            self.F.pop((n, n - 1), None)
            self.F.pop((n, n + 1), None)
            self.F.pop((n, n - 1, n - 1), None)
            self.F.pop((n, n + 1, n + 1), None)

    def update_env_(self, n, to='last'):
        r"""
        Update environment including site ``n``, in the direction given by ``to``.

        Use the cached environment from :meth:`get_FL` or :meth:`get_FR` if it exists.
        The cached environment derived from the previous ``F[n, n + 1]`` (or ``F[n, n - 1]``) is dropped,
        so that it gets recalculated from the updated one.
        """
        if to == 'last' and (n - 1, n, n) in self.F:
            Aket = self.ket.A[n].fuse_legs(axes=((0, 1), 2))
            Abra = self.bra.A[n].fuse_legs(axes=((0, 1), 2))
            tmp = tensordot(Aket, self.F[n - 1, n, n], axes=(0, 0))
            self.F[n, n + 1] = tmp @ Abra.conj()
        elif to == 'first' and (n + 1, n, n) in self.F:
            Aket = self.ket.A[n].fuse_legs(axes=(0, (1, 2)))
            Abra = self.bra.A[n].fuse_legs(axes=(0, (1, 2)))
            tmp = Aket @ self.F[n + 1, n, n]
            self.F[n, n - 1] = tensordot(tmp, Abra.conj(), axes=(2, 1))
        else:
            super().update_env_(n, to=to)  # validates to
        m = n + 1 if to == 'last' else n - 1
        self.F.pop((n, m, m), None)

    def get_FL(self, n):
        if (n - 1, n, n) not in self.F:
            tmp = tensordot(self.F[n - 1, n], self.op.A[n], axes=(1, 0))
            self.F[n - 1, n, n] = tmp.fuse_legs(axes=((0, 4), 3, (1, 2)))
        return self.F[n - 1, n, n]

    def get_FR(self, n):
        if (n + 1, n, n) not in self.F:
            tmp = tensordot(self.op.A[n], self.F[n + 1, n], axes=(2, 1))
            self.F[n + 1, n, n] = tmp.fuse_legs(axes=((2, 3), 0, (1, 4)))
        return self.F[n + 1, n, n]

    def Heff1(self, A, n):
        unfused = (A.ndim == 3)  # A from MpsMpoOBC.pre_1site(n, precompute=True) is fused as (left, (physical, right))
        if unfused:
            A = A.fuse_legs(axes=(0, (1, 2)))
        FR = self.get_FR(n)
        tmp = tensordot(self.F[n - 1, n], A @ FR, axes=((0, 1), (0, 1)))
        if unfused:
            tmp = tmp.unfuse_legs(axes=1)
        return tmp * self.op.factor

    def Heff2(self, AA, bd):
        unfused = (AA.ndim == 4)  # AA from MpsMpoOBC.pre_2site(bd, precompute=True) is fused as ((left, phys), (phys, right))
        if unfused:
            AA = AA.fuse_legs(axes=((0, 1), (2, 3)))
        n1, n2 = sorted(bd)
        FL = self.get_FL(n1)
        FR = self.get_FR(n2)
        tmp = tensordot(FL, AA @ FR, axes=((0, 1), (0, 1)))
        if unfused:
            tmp = tmp.unfuse_legs(axes=(0, 1))
        return tmp * self.op.factor


class Env_mpo_mpo_mpo(EnvParent_3_obc):
    r"""
    Environment for :math:`\langle \textrm{bra} | \textrm{op} | \textrm{ket} \rangle` with MPO ``bra`` and ``ket``,
    and OBC MPO ``op`` acting on the ket (physical) legs of ``ket``.
    """

    def update_env_to_last(self, vecL, n):
        tmp = vecL @ self.bra.A[n].conj()
        tmp = tensordot(self.op.A[n], tmp, axes=((0, 1), (1, 2)))
        return tensordot(self.ket.A[n], tmp, axes=((1, 0, 3), (1, 2, 4)))

    def update_env_to_first(self, vecR, n):
        tmp = tensordot(self.ket.A[n], vecR, axes=(2, 0))
        tmp = tensordot(tmp, self.op.A[n], axes=((3, 1), (2, 3)))
        return tensordot(tmp, self.bra.A[n].conj(), axes=((4, 2, 1), (1, 2, 3)))

    def Heff1(self, A, n):
        tmp = A @ self.F[n + 1, n]
        tmp = tensordot(self.op.A[n], tmp, axes=((2, 3), (3, 1)))
        tmp = tensordot(self.F[n - 1, n], tmp, axes=((0, 1), (2, 0)))
        return tmp * self.op.factor

    def Heff2(self, AA, bd):
        n1, n2 = sorted(bd)
        # fuse AA as [l, (b,b), (t,t), r]
        tmp = AA @ self.F[n2 + 1, n2]
        tmp = tmp.unfuse_legs(axes=1)
        tmp = tensordot(self.op.A[n2], tmp, axes=((2, 3), (4, 2)))
        tmp = tensordot(self.op.A[n1], tmp, axes=((2, 3), (0, 3)))
        tmp = tmp.fuse_legs(axes=(3, 0, (1, 2), 4, 5))
        tmp = tensordot(self.F[n1 - 1, n1], tmp, axes=((0, 1), (0, 1)))
        return tmp * self.op.factor


class Env_mpo_mpobra_mpo(EnvParent_3_obc):
    r"""
    Environment for :math:`\langle \textrm{bra} | \textrm{op} | \textrm{ket} \rangle` with MPO ``bra`` and ``ket``,
    and OBC MPO ``op`` acting on the bra (ancilla) legs of ``ket``; selected by ``op.flag == 'on_bra'``.
    """

    charges_axis = 3  # op acts on the ancilla legs

    def update_env_to_last(self, vecL, n):
        tmp = tensordot(vecL, self.ket.A[n], axes=(0, 0))
        tmp = tensordot(tmp, self.op.A[n], axes=((0, 4), (0, 1)))
        return tensordot(tmp, self.bra.A[n].conj(), axes=((0, 1, 4), (0, 1, 3)))

    def update_env_to_first(self, vecR, n):
        tmp = tensordot(vecR, self.bra.A[n].conj(), axes=(2, 2))
        tmp = tensordot(self.op.A[n], tmp, axes=((2, 3), (1, 4)))
        return tensordot(self.ket.A[n], tmp, axes=((1, 2, 3), (4, 2, 1)))

    def Heff1(self, A, n):
        tmp = tensordot(self.F[n - 1, n], A, axes=(0, 0))
        tmp = tensordot(tmp, self.op.A[n], axes=((0, 3), (0, 1)))
        tmp = tensordot(tmp, self.F[n + 1, n], axes=((2, 3), (0, 1)))
        return tmp * self.op.factor

    def Heff2(self, AA, bd):
        n1, n2 = sorted(bd)
        # fuse AA as [l, (t,t), (b,b), r]
        tmp = tensordot(self.F[n1 - 1, n1], AA, axes=(0, 0))
        tmp = tmp.unfuse_legs(axes=3)
        tmp = tensordot(tmp, self.op.A[n1], axes=((0, 3), (0, 1)))
        tmp = tensordot(tmp, self.op.A[n2], axes=((4, 2), (0, 1)))
        tmp = tmp.fuse_legs(axes=(0, 1, (3, 5), 2, 4))
        tmp = tensordot(tmp, self.F[n2 + 1, n2], axes=((3, 4), (0, 1)))
        return tmp * self.op.factor


class EnvParent_3_pbc(EnvParent_3):
    r"""
    Base class for environments of :math:`\langle \textrm{bra} | \textrm{op} | \textrm{ket} \rangle`
    with a periodic MPO ``op``, :class:`yastn.tn.mps.MpoPBC`.
    """

    def __init__(self, bra, op, ket):
        super().__init__(bra, op, ket)

        lfk = self.ket.virtual_leg('first')
        lfo = self.op.virtual_leg('first')
        lfb = self.bra.virtual_leg('first')
        tmp_oo = eye(self.config, legs=[lfo.conj(), lfo], isdiag=False)
        tmp_bk = eye(self.config, legs=[lfk.conj(), lfb], isdiag=False)
        self.F[-1, 0] = ncon([tmp_bk, tmp_oo], ((-0, -3), (-1, -2)))

        llk = self.ket.virtual_leg('last')
        llo = self.op.virtual_leg('last')
        llb = self.bra.virtual_leg('last')
        tmp_oo = eye(self.config, legs=[llo.conj(), llo], isdiag=False)
        tmp_bk = eye(self.config, legs=[llk.conj(), llb], isdiag=False)
        self.F[self.N, self.N - 1] = ncon([tmp_bk, tmp_oo], ((-0, -3), (-1, -2)))

    def Heff0(self, C, bd):
        n1, n2 = sorted(bd)
        tmp = tensordot(self.F[n1, n2], C @ self.F[n2, n1], axes=((0, 1, 2), (0, 1, 2)))
        return tmp * self.op.factor


class Env_mps_mpopbc_mps(EnvParent_3_pbc):
    r"""
    Environment for :math:`\langle \textrm{bra} | \textrm{op} | \textrm{ket} \rangle` with MPS ``bra`` and ``ket``,
    and periodic MPO ``op``, :class:`yastn.tn.mps.MpoPBC`.
    """

    def update_env_to_last(self, vecL, n):
        tmp = vecL @ self.bra.A[n].conj()
        tmp = tensordot(self.op.A[n], tmp, axes=((0, 1), (1, 3)))
        return tensordot(self.ket.A[n], tmp, axes=((0, 1), (2, 1)))

    def update_env_to_first(self, vecR, n):
        tmp = tensordot(vecR, self.bra.A[n].conj(), axes=(3, 2))
        tmp = tensordot(self.op.A[n], tmp, axes=((1, 2), (4, 1)))
        return tensordot(self.ket.A[n], tmp, axes=((1, 2), (1, 2)))

    def Heff1(self, A, n):
        precompute = (A.ndim == 2)
        if precompute:  # Env_mps_mpopbc_mps does not have a separate precompute version
            A = A.unfuse_legs(axes=1)

        tmp = A @ self.F[n + 1, n]
        tmp = tensordot(self.op.A[n], tmp, axes=((2, 3), (2, 1)))
        tmp = tensordot(self.F[n - 1, n], tmp, axes=((0, 1, 2), (2, 0, 3)))

        if precompute:
            tmp = tmp.fuse_legs(axes=(0, (1, 2)))
        return tmp * self.op.factor

    def Heff2(self, AA, bd):
        precompute = (AA.ndim == 2)
        if precompute:
            AA = AA.unfuse_legs(axes=(0, 1))

        n1, n2 = sorted(bd)
        tmp = AA @ self.F[n2 + 1, n2]
        tmp = tensordot(self.op.A[n2], tmp, axes=((2, 3), (3, 2)))
        tmp = tensordot(self.op.A[n1], tmp, axes=((2, 3), (0, 3)))
        tmp = tensordot(self.F[n1 - 1, n1], tmp, axes=((0, 1, 2), (3, 0, 4)))

        if precompute:
            tmp = tmp.fuse_legs(axes=((0, 1), (2, 3)))
        return tmp * self.op.factor

    def hole(self, n):
        tmp = self.F[n - 1, n] @ self.bra.A[n].conj()
        tmp = tensordot(tmp, self.F[n + 1, n], axes=((2, 4), (2, 3)))
        tmp = tensordot(tmp, self.ket.A[n], axes=((3, 0), (2, 0)))
        return tmp
