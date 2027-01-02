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
""" Algorithm for variational optimization of Mps to match the target state."""
from __future__ import annotations
import logging
from typing import NamedTuple

from ._measure import Env
from ._mps_obc import MpsMpoOBC, MpoPBC, _add_discarded2
from ...initialize import ones, eye
from ...tensor import YastnError

logger = logging.getLogger(__name__)


class Compression_out(NamedTuple):
    r""" Output of :meth:`yastn.tn.mps.compression_`; see there for the description of the fields. """
    sweeps: int = 0
    overlap: float | complex = None
    doverlap: float = None
    max_dSchmidt: float = None
    max_discarded_weight: float = None


def compression_(psi, target, method='1site',
                 overlap_tol=None, Schmidt_tol=None, max_sweeps=1,
                 iterator=False, opts_svd=None, normalize=True, **kwargs):
    r"""
    Perform variational optimization sweeps until convergence to best approximate the target, starting from MPS/MPO
    :code:`psi`.

    The outer loop sweeps over ``psi`` updating sites from the first site to the last and back.
    Convergence can be controlled based on overlap and/or Schmidt values (which is a more sensitive measure of convergence).
    The algorithm performs at most :code:`max_sweeps`. If tolerance measures are provided,
    the calculation ends when the convergence criteria are satisfied, e.g., change in overlap or Schmidt values between sweeps
    is less than the provided tolerance.

    Works for

        * optimization against provided MPS: ``target`` is ``MPS`` or list ``[MPS]``
        * against MPO acting on MPS: ``target`` is a list ``[MPO, MPS]``.
        * against sum of MPOs acting on MPS: ``target`` is a list ``[[MPO, MPO, ...], MPS]``.
        * sum of any of the three above: target is ``[[MPS], [MPO, MPS], [[MPO, MPO, ...], MPS], ...]``
        * for ``psi`` being itself an MPO, all MPS's above should be replaced with MPO, e.g., ``[MPO, MPO]``

    Outputs iterator if ``iterator==True``, which allows
    inspecting ``psi`` outside of ``compression_`` function after every sweep.

    Parameters
    ----------
    psi : yastn.tn.mps.MpsMpoOBC
        Initial state. It is updated during execution.
        It is first canonized to the first site, if not provided in such a form.
        State resulting from ``compression_`` is canonized to the first site.
    target : yastn.tn.mps.MpsMpoOBC | Sequence
        Defines target state. The target can be:

        * an MPS, e.g. target = MPS or [MPS],
        * an MPO acting on MPS (target = [MPO, MPS]),
        * sum of MPOs acting on MPS, e.g, [[MPO, MPO], MPS],
        * or the sum of the above, e.g., [[MPS], [MPO, MPS], [[MPO, MPO], MPS]].
        * If ``psi`` and ``target`` are MPOs, the MPS in above list is replaced by MPO.

    method : str | yastn.Method
        Which optimization variant to use from ``'1site'``, ``'2site'``.
        Auxiliary class :class:`yastn.Method` can be used to change the method in between sweeps while the yield gets called
        after each sweep.
    overlap_tol : float | None
        Convergence tolerance for the change of relative overlap in a single sweep.
        By default is ``None``, in which case overlap convergence is not checked.
    Schmidt_tol : float | None
        Convergence tolerance for the change of Schmidt values on the worst cut/bond in a single sweep.
        By default is ``None``, in which case Schmidt values convergence is not checked.
    max_sweeps : int
        Maximal number of sweeps. The default is 1, i.e., a single sweep is performed also if tolerances are provided;
        increase it to sweep until convergence.
    iterator : bool
        If ``True``, :code:`compression_` returns a generator that would yield output after every sweep.
        The default is ``False``, in which case :code:`compression_` sweeps are performed immediately.
    opts_svd : dict | None
        Options passed to :meth:`yastn.linalg.svd_with_truncation`
        used to truncate virtual spaces in :code:`method='2site'`. Required for that method.
    normalize : bool
        If ``True`` (the default), the resulting ``psi`` is normalized to unity.
        Otherwise, ``psi`` carries the overlap :math:`\langle \psi | \textrm{target} \rangle` (computed with normalized
        :math:`\psi`), i.e., it is the projection of the target on the direction of ``psi``.

    Returns
    -------
    Compression_out(NamedTuple) | Generator[Compression_out]
        Generator if ``iterator=True``. NamedTuple with fields

            * :code:`sweeps` number of performed sweeps.
            * :code:`overlap` overlap after the last sweep; float, or complex for complex tensors.
            * :code:`doverlap` absolute value of relative overlap change in the last sweep.
            * :code:`max_dSchmidt` norm of Schmidt values change on the worst cut in the last sweep.
            * :code:`max_discarded_weight` the largest discarded weight among the bonds in the last '2site' sweep,
              see ``return_discarded`` in :meth:`yastn.linalg.svd_with_truncation`; ``None`` for '1site'.
    """
    # Legacy: kwargs["iterator_step"] is kept for backward compatibility; the public API is iterator.
    # Do not document it.
    kwargs["iterator_step"] = kwargs.get("iterator_step", int(iterator))
    tmp = _compression_(psi, target, method,
                        overlap_tol, Schmidt_tol, max_sweeps,
                        opts_svd, normalize, **kwargs)
    return tmp if kwargs["iterator_step"] else next(tmp)


def _compression_(psi, target, method,
                  overlap_tol, Schmidt_tol, max_sweeps,
                  opts_svd, normalize, **kwargs):
    """ Generator for compression_(). """
    iterator_step = kwargs.get("iterator_step", 0)

    if not psi.is_canonical(to='first'):
        psi.canonize_(to='first', normalize=True)
    psi.factor = 1  # also for psi provided in the canonical form; overlap is measured with a normalized state

    env = Env(psi, target)
    env.setup_(to='first')

    overlap_old = env.measure().item()

    if Schmidt_tol is not None:
        if not Schmidt_tol > 0:
            raise YastnError('Compression: Schmidt_tol has to be positive or None.')
        Schmidt_old = psi.get_Schmidt_values()
        Schmidt_old = {(n-1, n): sv for n, sv in enumerate(Schmidt_old)}
    max_dS, max_dw = None, None
    Schmidt = None if Schmidt_tol is None else {}

    if overlap_tol is not None and not overlap_tol > 0:
        raise YastnError('Compression: overlap_tol has to be positive or None.')
    if not max_sweeps >= 1:
        raise YastnError('Compression: max_sweeps has to be a positive integer.')

    _check_method(str(method), opts_svd)  # validate the input before the first sweep

    for sweep in range(1, max_sweeps + 1):
        name = str(method)  # method can be yastn.Method updated in place between sweeps
        _check_method(name, opts_svd)
        if name == '1site':
            max_dw = None
            _compression_sweep_1site_(env, Schmidt=Schmidt)
        else:  # name == '2site'
            max_dw = _compression_sweep_2site_(env, opts_svd=opts_svd, Schmidt=Schmidt)

        psi.factor = 1
        overlap_b = env.measure()  # backend scalar, used to rescale psi
        overlap = overlap_b.item()
        doverlap = abs((overlap - overlap_old) / overlap) if overlap else 0.
        overlap_old = overlap
        converged = []

        if not normalize:
            am = abs(overlap_b)
            psi.factor = am
            if am > 0:
                psi.A[psi.first] = psi.A[psi.first] * (overlap_b / am)

        if overlap_tol is not None:
            converged.append(doverlap < overlap_tol)

        if Schmidt_tol is not None:
            max_dS = max(((Schmidt[k] - Schmidt_old[k]).norm().item() for k in Schmidt.keys()), default=0.)
            Schmidt_old = Schmidt.copy()
            converged.append(max_dS < Schmidt_tol)

        logger.info('Sweep = %03d  overlap = %s  doverlap = %0.4e  dSchmidt = %s', sweep, overlap, doverlap, max_dS)

        if len(converged) > 0 and all(converged):
            break
        if iterator_step and sweep % iterator_step == 0 and sweep < max_sweeps:
            yield Compression_out(sweep, overlap, doverlap, max_dS, max_dw)
    yield Compression_out(sweep, overlap, doverlap, max_dS, max_dw)


def _check_method(name, opts_svd):
    """ Validate the name of the compression method; '2site' requires opts_svd. """
    if name not in ('1site', '2site'):
        raise YastnError(f"Compression: method {name} not recognized.")
    if opts_svd is None and name == '2site':
        raise YastnError(f"Compression: provide opts_svd for {name} method.")


def _compression_sweep_1site_(env, Schmidt=None):
    r"""
    A single sweep of 1-site variational compression, from the first site to the last and back.

    The state :math:`\psi`, i.e., ``env.bra``, with fixed virtual spaces is updated in place
    to maximize the overlap with the target defined by the environment ``env``,
    e.g., :math:`\langle \psi | \psi_{\textrm{target}}\rangle` or :math:`\langle \psi | O |\psi_{\textrm{target}}\rangle`.
    It is assumed that :math:`\psi` is canonized to the first site and that ``env`` has the right environments set up.
    At the end, :math:`\psi` is canonized to the first site.

    Parameters
    ----------
    env : yastn.tn.mps._env.EnvParent
        Environment of :math:`\langle \psi | \textrm{target} \rangle`, see :meth:`yastn.tn.mps.Env`.
    Schmidt : dict | None
        If a dictionary is provided, it is filled with Schmidt values {bond: values} recorded in the backward sweep.
    """
    bra = env.bra
    for to in ('last', 'first'):
        for n in bra.sweep(to=to):
            bra.remove_central_()
            A = env.project_ket_on_bra_1(n)
            bra.post_1site_(A, n)
            bra.orthogonalize_site_(n, to=to, normalize=True)
            if Schmidt is not None and to == 'first' and n != bra.first:
                Schmidt[bra.pC] = bra[bra.pC].svd(sU=1, compute_uv=False)
            env.clear_site_(n)
            env.update_env_(n, to=to)
    bra.absorb_central_(to='first')
    env.update_env_(n, to=to)


def _compression_sweep_2site_(env, opts_svd=None, Schmidt=None):
    r"""
    A single sweep of 2-site variational compression, from the first site to the last and back.

    Analogous to :meth:`_compression_sweep_1site_`, but the bond dimensions are updated
    and truncated using ``opts_svd``, see :meth:`yastn.linalg.svd_with_truncation`.

    Returns
    -------
    float
        The largest discarded weight among the bonds.
    """
    max_disc_weight = 0.
    bra = env.bra
    for to, dn in (('last', 0), ('first', 1)):
        for n in bra.sweep(to=to, dl=1):
            bd = (n, n + 1)
            AA = env.project_ket_on_bra_2(bd)
            _disc_weight_bd = bra.post_2site_(AA, bd, opts_svd)
            pCnorm = bra.A[bra.pC].norm()
            if pCnorm:
                bra.A[bra.pC] = bra.A[bra.pC] / pCnorm
            max_disc_weight = max(max_disc_weight, _disc_weight_bd)
            if Schmidt is not None and to == 'first':
                Schmidt[bra.pC] = bra[bra.pC]
            bra.absorb_central_(to=to)
            env.clear_site_(n, n + 1)
            env.update_env_(n + dn, to=to)
    env.update_env_(bra.first, to='first')
    return max_disc_weight


def zipper(a, b, opts_svd=None, normalize=True, return_discarded=False) -> MpsMpoOBC | tuple[MpsMpoOBC, float]:
    r"""
    Apply MPO ``a`` on MPS/MPO ``b``, performing SVD compression during the sweep.

    Perform canonization of ``b`` to the last site.
    Next, sweep back, attaching to it elements of ``a`` one at a time,
    truncating the resulting bond dimensions along the way.
    The resulting state is canonized to the first site.

    Parameters
    ----------
    a : yastn.tn.mps.MpsMpoOBC | yastn.tn.mps.MpoPBC
        MPO; MpoPBC can only be applied on MPS.
    b : yastn.tn.mps.MpsMpoOBC
        MPS or MPO.
    opts_svd : dict | None
        Truncation options passed to :meth:`yastn.linalg.svd_with_truncation`.
        The default is None, which sets truncation tolerance to 1e-14.
    normalize : bool
        If ``True`` (the default), the norm of the result is set to :math:`1`.
        If ``False``, keeps track of the norm of the initial state projected on the direction of the truncated state.
        The individual tensors at the end of the procedure are in a proper canonical form.
    return_discarded : bool
        Whether to return the approximation discarded weights together with the resulting MPS/MPO.
        The default is ``False``, i.e., returns only MPS/MPO.
        Discarded weight approximates norm of truncated elements normalized by the norm of the untruncated state.

    Returns
    -------
    yastn.tn.mps.MpsMpoOBC | tuple[yastn.tn.mps.MpsMpoOBC, float]
        The resulting MPS/MPO, and the discarded weight if ``return_discarded=True``.
    """
    if not (isinstance(a, MpoPBC) or (isinstance(a, MpsMpoOBC) and a.nr_phys == 2)):
        raise YastnError('Zipper: the first argument should be an MPO; applying MPS on MPS/MPO is not supported.')
    if a.N != b.N:
        raise YastnError('Zipper: Mpo and Mpo/Mps must have the same number of sites to be multiplied.')
    if isinstance(a, MpoPBC) and b.nr_phys != 1:
        raise YastnError("Zipper: Application of MpoPBC on Mpo is currently not supported. "
                         "Contact developers to add this functionality.")
    if opts_svd is None:
        opts_svd = {'tol': 1e-14}

    psi = b.shallow_copy()
    psi.canonize_(to='last', normalize=normalize)
    if not normalize:
        psi.factor = psi.factor * a.factor

    if isinstance(a, MpoPBC):
        psi, discarded = _zipper_MpoPBC(a, psi, opts_svd, normalize)
    else:  # MpsMpoOBC with nr_phys == 2
        psi, discarded = _zipper_MpoOBC(a, psi, opts_svd, normalize)

    if return_discarded:
        return psi, discarded
    return psi


def _zipper_MpoOBC(a, psi, opts_svd, normalize) -> tuple[MpsMpoOBC, float]:
    """ Zipper for OBC MPO ``a``; returns the result and the discarded weight. """

    la, lpsi = a.virtual_leg('last'), psi.virtual_leg('last')

    tmp = ones(psi.config, legs=[lpsi.conj(), la.conj(), lpsi, la])
    tmp = tmp.fuse_legs(axes=(0, 1, (2, 3))).drop_leg_history(axes=2)

    discarded2_total = 0.
    for n in psi.sweep(to='first'):
        tmp = psi[n].tensordot(tmp, axes=(2, 0))
        if psi.nr_phys == 2:
            tmp = tmp.fuse_legs(axes=(0, 1, 3, (4, 2)))
        tmp = a[n].tensordot(tmp, axes=((2, 3), (2, 1)))

        U, S, V, discarded = tmp.svd_with_truncation(axes=((2, 0), (1, 3)), sU=1, nU=False, **opts_svd, return_discarded=True)
        discarded2_total = _add_discarded2(discarded2_total, discarded)
        nS = S.norm()

        psi[n] = V if psi.nr_phys == 1 else V.unfuse_legs(axes=2)
        if nS:
            S = S / nS
        tmp = U @ S
        psi.factor = psi.factor * nS

    tmp = tmp.fuse_legs(axes=((0, 1), 2)).drop_leg_history(axes=0)
    ntmp = tmp.norm()
    if ntmp:
        tmp = tmp / ntmp
    psi[psi.first] = tmp @ psi[psi.first]
    psi.factor = 1 if normalize else psi.factor * ntmp

    return psi, discarded2_total ** 0.5


def _zipper_MpoPBC(a, psi, opts_svd, normalize) -> tuple[MpsMpoOBC, float]:
    """ Zipper for periodic MPO ``a``; returns the result and the discarded weight. """
    lmpo, lpsi = a.virtual_leg('last'), psi.virtual_leg('last')

    tmp = eye(psi.config, legs=lmpo, isdiag=False)
    tmp = tmp.tensordot(eye(psi.config, legs=lpsi, isdiag=False), axes=((), ()))
    tmp = tmp.transpose(axes=(3, 0, 1, 2))

    discarded2_total = 0.
    for n in psi.sweep(to='first'):
        tmp = psi[n].tensordot(tmp, axes=(2, 0))
        tmp = tmp.fuse_legs(axes=((0, 2), 1, 3, 4))
        tmp = a[n].tensordot(tmp, axes=((2, 3), (2, 1)))

        if n > psi.first:
            U, S, V, discarded = tmp.svd_with_truncation(axes=((2, 0), (1, 3)), sU=1, nU=False,
                                                         **opts_svd, return_discarded=True)
            discarded2_total = _add_discarded2(discarded2_total, discarded)
            nS = S.norm()

            psi[n] = V if psi.nr_phys == 1 else V.unfuse_legs(axes=2)
            if nS:
                S = S / nS
            tmp = (U @ S).unfuse_legs(axes=0)
            psi.factor = psi.factor * nS
        else:  # n == first
            tmp = tmp.unfuse_legs(axes=2)
            tmp = tmp.trace(axes=(0, 3))
            ntmp = tmp.norm()
            psi.factor = 1 if normalize else psi.factor * ntmp
            if ntmp:
                tmp = tmp / ntmp
            psi[n] = tmp.transpose(axes=(1, 0, 2))

    return psi, discarded2_total ** 0.5
