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
""" Various variants of the DMRG algorithm for Mps."""
from __future__ import annotations
import logging
from typing import NamedTuple, Sequence

from ._env import Env_sum, Env_project, PROJECT_PENALTY
from ._measure import Env
from ._mps_obc import MpsMpoOBC
from ...krylov import eigs
from ...tensor import YastnError

logger = logging.getLogger(__name__)


#################################
#           dmrg                #
#################################

class DMRG_out(NamedTuple):
    r""" Output of :meth:`yastn.tn.mps.dmrg_`; see there for the description of the fields. """
    sweeps: int = 0
    method: str = ''
    energy: float = None
    denergy: float = None
    max_dSchmidt: float = None
    max_discarded_weight: float = None


def dmrg_(psi, H, project=None, method='1site',
          energy_tol=None, Schmidt_tol=None, max_sweeps=1, iterator=False,
          opts_eigs=None, opts_svd=None, precompute=False, **kwargs):
    r"""
    Perform DMRG sweeps until convergence, starting from MPS ``psi``.

    The inner loop sweeps over MPS updating sites from the first site to the last and back, constituting a single iteration.
    Convergence can be controlled based on energy and/or Schmidt values (which is a more sensitive measure of convergence).
    The DMRG algorithm sweeps through the lattice at most ``max_sweeps`` times
    or until all convergence measures (with provided tolerance other than the default ``None``) change by less than the
    provided tolerance during a single sweep.

    Outputs iterator if ``iterator==True``, which allows
    inspecting ``psi`` outside of ``dmrg_`` function after every sweep.

    Parameters
    ----------
    psi : yastn.tn.mps.MpsMpoOBC
        Initial state. It is updated during execution.
        If ``psi`` is not already canonized to the first site, it will be canonized at the start of the algorithm.
        The output state from ``dmrg_`` is canonized to the first site and normalized to unity.
    H : yastn.tn.mps.MpsMpoOBC | yastn.tn.mps.MpoPBC | Sequence
        MPO (or a sum of MPOs) to minimize against, see :meth:`Env()<yastn.tn.mps.Env>`.
    project : Sequence[yastn.tn.mps.MpsMpoOBC | tuple[float, yastn.tn.mps.MpsMpoOBC]] | None
        Add a penalty to the directions spanned by MPSs in the list.
        In practice, the penalty is a multiplicative factor that adds a penalty term to the Hamiltonian.
        As a result, the energy of said MPS rises and another lowest-energy is targeted by energy minimization.
        It can be used to find a few low-energy states of the Hamiltonian
        if the penalty is larger than the energy gap from the ground state.
        Use ``[(penalty, MPS), ...]`` to provide individual penalty for
        each MPS by hand as a list of tuples ``(penalty, MPS)``, where ``penalty`` is a number and ``MPS`` is an MPS object.
        If input is a list of MPSs, i.e., ``[mps, ...]``, the option uses default ``penalty=100``.
    method : str | yastn.Method
        DMRG variant to use; options are ``'1site'`` or ``'2site'``.
        Auxiliary class :class:`yastn.Method` can be used to change the method in between sweeps while the yield gets called
        after each sweep.
    energy_tol : float | None
        Convergence tolerance for the change of energy in a single sweep.
        By default is None, in which case energy convergence is not checked.
    Schmidt_tol : float | None
        Convergence tolerance for the change of Schmidt values on the worst cut/bond in a single sweep.
        By default is None, in which case Schmidt values convergence is not checked.
    max_sweeps : int
        Maximal number of sweeps. The default is 1, i.e., a single sweep is performed also if tolerances are provided;
        increase it to sweep until convergence.
    iterator : bool
        If True, ``dmrg_`` returns a generator that would yield output after every sweep.
        The default is False, in which case ``dmrg_`` sweeps are performed immediately.
    opts_eigs : dict | None
        Options passed to :meth:`yastn.eigs`.
        If None, use default {'hermitian': True, 'ncv': 3, 'which': 'SR'}, which assumes that ``H`` is hermitian.
    opts_svd : dict | None
        Options passed to :meth:`yastn.linalg.svd_with_truncation`
        used to truncate virtual spaces (virtual bond dimension of tensors) in ``method='2site'``.
        Required for that method.
    precompute : bool
        Controls MPS-MPO-MPS contraction order.
        If ``False``, use an approach optimal for a single matrix-vector product calculation during iterative Krylov-space
        building, scaling as O(D^3 M d + D^2 M^2 d^2).
        If ``True``, uses less optimal contraction order, scaling as O(D^3 M d^2 + D^2 M^2 d^2).
        However, the latter allows precomputing and reusing part of the diagram during consecutive iterations.
        Which one is more efficient depends on the parameters. The default is ``False``.
        It is used only for an MPS with an OBC MPO ``H``, and ignored otherwise.

    Returns
    -------
    DMRG_out(NamedTuple) | Generator[DMRG_out]
        Generator if ``iterator=True``. NamedTuple including fields:

            * ``sweeps`` number of performed dmrg sweeps.
            * ``method`` method used in the last sweep.
            * ``energy`` energy after the last sweep, i.e., the expectation value of ``H`` without the penalty terms of
              ``project``.
            * ``denergy`` absolute value of energy change in the last sweep.
            * ``max_dSchmidt`` norm of Schmidt values change on the worst cut in the last sweep.
            * ``max_discarded_weight`` the largest discarded weight among the bonds in the last '2site' sweep,
              see ``return_discarded`` in :meth:`yastn.linalg.svd_with_truncation`; ``None`` for '1site'.
    """
    # Legacy: kwargs["iterator_step"] is kept for backward compatibility; the public API is iterator.
    # Do not document it.
    kwargs["iterator_step"] = kwargs.get("iterator_step", int(iterator))
    tmp = _dmrg_(psi, H, project, method,
                 energy_tol, Schmidt_tol, max_sweeps,
                 opts_eigs, opts_svd, precompute, **kwargs)
    return tmp if kwargs["iterator_step"] else next(tmp)


def _dmrg_(psi, H: MpsMpoOBC | Sequence[MpsMpoOBC], project, method,
           energy_tol, Schmidt_tol, max_sweeps,
           opts_eigs, opts_svd, precompute, **kwargs):
    """ Generator for dmrg_(). """
    iterator_step = kwargs.get("iterator_step", 0)

    if not psi.is_canonical(to='first'):
        psi.canonize_(to='first', normalize=True)
    psi.factor = 1  # also for psi provided in the canonical form; energy is measured in a normalized state

    env_H = Env(psi, [H, psi], precompute=precompute)  # energy is measured without the penalty terms of project
    env = env_H
    if project:
        env = Env_sum([env_H])
        for pr in project:
            penalty, st = (PROJECT_PENALTY, pr) if isinstance(pr, MpsMpoOBC) else pr
            env.envs.append(Env_project(psi, st, penalty))
    env.setup_(to='first')

    E_old = env_H.measure().item().real

    if opts_eigs is None:
        opts_eigs = {'hermitian': True, 'ncv': 3, 'which': 'SR'}

    if Schmidt_tol is not None:
        if not Schmidt_tol > 0:
            raise YastnError('DMRG: Schmidt_tol has to be positive or None.')
        Schmidt_old = psi.get_Schmidt_values()
        Schmidt_old = {(n-1, n): sv for n, sv in enumerate(Schmidt_old)}

    max_dS = None
    Schmidt = None if Schmidt_tol is None else {}

    if energy_tol is not None and not energy_tol > 0:
        raise YastnError('DMRG: energy_tol has to be positive or None.')
    if not max_sweeps >= 1:
        raise YastnError('DMRG: max_sweeps has to be a positive integer.')

    _check_method(str(method), opts_svd)  # validate the input before the first sweep

    for sweep in range(1, max_sweeps + 1):
        name = str(method)  # method can be yastn.Method updated in place between sweeps
        _check_method(name, opts_svd)
        if name == '1site':
            _dmrg_sweep_1site_(env, opts_eigs=opts_eigs, Schmidt=Schmidt, precompute=precompute)
            max_dw = None
        else:  # name == '2site'
            max_dw = _dmrg_sweep_2site_(env, opts_eigs=opts_eigs,
                                        opts_svd=opts_svd, Schmidt=Schmidt, precompute=precompute)

        E = env_H.measure().item().real
        dE, E_old = abs(E_old - E), E
        converged = []

        if energy_tol is not None:
            converged.append(dE < energy_tol)

        if Schmidt_tol is not None:
            max_dS = max(((Schmidt[k] - Schmidt_old[k]).norm().item() for k in Schmidt.keys()), default=0.)
            Schmidt_old = Schmidt.copy()
            converged.append(max_dS < Schmidt_tol)

        logger.info('Sweep = %03d  energy = %0.14f  dE = %0.4e  dSchmidt = %s', sweep, E, dE, max_dS)

        if len(converged) > 0 and all(converged):
            break
        if iterator_step and sweep % iterator_step == 0 and sweep < max_sweeps:
            yield DMRG_out(sweep, name, E, dE, max_dS, max_dw)
    yield DMRG_out(sweep, name, E, dE, max_dS, max_dw)


def _check_method(name, opts_svd):
    """ Validate the name of the DMRG method; '2site' requires opts_svd. """
    if name not in ('1site', '2site'):
        raise YastnError(f"DMRG: dmrg method {name} not recognized.")
    if opts_svd is None and name == '2site':
        raise YastnError(f"DMRG: provide opts_svd for {name} method.")


def _dmrg_sweep_1site_(env, opts_eigs=None, Schmidt=None, precompute=False):
    r"""
    Perform sweep with 1-site DMRG, see :meth:`yastn.tn.mps.dmrg_` for description.

    The state ``env.bra`` is updated in place, and ``env`` is ready for the next sweep.
    """
    psi = env.bra
    for to in ('last', 'first'):
        for n in psi.sweep(to=to):
            A = psi.pre_1site(n, precompute=precompute)
            _, (A,) = eigs(lambda x: env.Heff1(x, n), A, k=1, **opts_eigs)
            psi.post_1site_(A, n)
            psi.orthogonalize_site_(n, to=to, normalize=True)
            if Schmidt is not None and to == 'first' and n != psi.first:
                Schmidt[psi.pC] = psi[psi.pC].svd(sU=1, compute_uv=False)
            psi.absorb_central_(to=to)
            env.clear_site_(n)
            env.update_env_(n, to=to)


def _dmrg_sweep_2site_(env, opts_eigs=None, opts_svd=None, Schmidt=None, precompute=False):
    r"""
    Perform sweep with 2-site DMRG, see :meth:`yastn.tn.mps.dmrg_` for description.

    The state ``env.bra`` is updated in place, and ``env`` is ready for the next sweep.

    Returns
    -------
    float
        The largest discarded weight among the bonds.
    """
    psi = env.bra

    max_disc_weight = 0.
    for to, dn in (('last', 0), ('first', 1)):
        for n in psi.sweep(to=to, dl=1):
            bd = (n, n + 1)
            AA = psi.pre_2site(bd, precompute=precompute)
            _, (AA,) = eigs(lambda v: env.Heff2(v, bd), AA, k=1, **opts_eigs)
            _disc_weight_bd = psi.post_2site_(AA, bd, opts_svd)
            max_disc_weight = max(max_disc_weight, _disc_weight_bd)
            pCnorm = psi.A[psi.pC].norm()
            if pCnorm:  # truncation lowers the norm of the central block
                psi.A[psi.pC] = psi.A[psi.pC] / pCnorm
            if Schmidt is not None and to == 'first':
                Schmidt[psi.pC] = psi[psi.pC]
            psi.absorb_central_(to=to)
            env.clear_site_(n, n + 1)
            env.update_env_(n + dn, to=to)
    env.update_env_(psi.first, to='first')
    return max_disc_weight
