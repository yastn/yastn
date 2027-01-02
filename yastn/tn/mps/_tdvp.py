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
""" Various variants of the TDVP algorithm for Mps."""
from __future__ import annotations
from typing import NamedTuple
import warnings

from tqdm import tqdm

from ._measure import Env
from ._krylov_mps import _krylov_step_, _parse_opts_krylov
from ._expansion import parse_opts_expand, max_new_vectors, insert_, truncate_site_, two_site_null_block
from ._mps_obc import _add_discarded2
from ...krylov import expmv
from ...tensor import YastnError, vdot, truncation_mask, qr, svd


class TDVP_out(NamedTuple):
    r""" Output of :meth:`yastn.tn.mps.tdvp_`; see there for the description of the fields. """
    ti: float = 0.
    tf: float = 0.
    time_independent: bool = None
    dt: float = 0.
    steps: int = 0
    method: str = ''
    info: list = None


def tdvp_(psi, H,
          times=(0, 0.1), dt=0.1, u=1j, method='1site', order='2nd',
          opts_expmv=None, opts_svd=None, normalize=True,
          subtract_E=False, precompute=False,
          progressbar=False, yield_initial=False, opts_krylov=None, opts_expand=None):
    r"""
    Iterator performing TDVP sweeps to solve :math:`\frac{d}{dt} |\psi(t)\rangle = -uH|\psi(t)\rangle`.

    Parameters
    ----------
    psi : yastn.tn.mps.MpsMpoOBC
        Initial state, MPS or MPO (e.g., a purification). It is updated during execution.
        It is first canonized to the first site, if not provided in such a form.
        Resulting state is also canonized to the first site.
    H : yastn.tn.mps.MpsMpoOBC | yastn.tn.mps.MpoPBC | Sequence | Callable
        Evolution generator given either as (sum of) MPO for time-independent problem
        or as a function returning (sum of) MPO for time-dependent problem, i.e. ``Callable[[float], Mpo]``
        or ``Callable[[float], Sequence[Mpo]]``, see :meth:`Env()<yastn.tn.mps.Env>`.
    times : float | tuple[float, ...]
        Initial and final times; can also provide intermediate times for snapshots returned
        by the iterator. If only the final time is provided, initial time is set to 0.
    dt : float
        Time step.
        It is adjusted down to have an integer number of time-steps to reach the next snapshot.
    u : Number
        For real time evolution ``u=1j``, for imaginary time evolution ``u=1``.
        The default is 1j.
    method : str | yastn.Method
        Algorithm to use among ``'1site'``, ``'2site'``, ``'12site'``, and ``'krylov'``.
        ``'12site'`` uses the 2-site update only for bonds that are expected to grow: bonds below ``opts_svd['D_total']``
        for which the 2-site update would add Schmidt values above ``0.1 * opts_svd['tol']`` (``1e-15`` without ``tol``),
        estimated from the part of
        :math:`H|\psi\rangle` in the two-site tangent space at the bond, see :meth:`yastn.tn.mps.projection_error`;
        a part below :math:`10^{-12}` relative to the action of the 2-site effective Hamiltonian is treated as round-off.
        For MPO (purification), the 2-site update is used if the smallest Schmidt value at the bond in some charge sector
        is above ``opts_svd['tol']``; without ``tol``, the bonds do not grow.
        The method is read before each time step. Auxiliary class :class:`yastn.Method` allows changing it
        in between the snapshots given by ``times``, i.e., when the iterator yields, e.g.::

            method = yastn.Method('krylov')
            for step in mps.tdvp_(psi, H, times=(0, 0.5, 1, 2), method=method, ...):
                if step.tf >= 0.5:
                    method.update_('2site')

        ``'krylov'`` performs a global Krylov time step: the state is evolved in the span of up to ``ncv_max`` Krylov vectors
        :math:`|v_0\rangle \propto |\psi\rangle`, :math:`|v_{k+1}\rangle \propto H|v_k\rangle - \ldots`, each compressed to an
        MPS.
        Overlaps and matrix elements of :math:`H` between the vectors are calculated explicitly,
        and the time step is solved exactly in their span, so that orthogonality of the vectors is not assumed.
        It is not limited by the projection on the tangent space of the MPS manifold, see
        :meth:`yastn.tn.mps.projection_error`,
        and has no time-step splitting error for time-independent :math:`H`; ``order`` is then ignored,
        and so is ``opts_expmv`` except for ``hermitian``.
        For time-dependent :math:`H`, it uses :math:`H(t + dt/2)`, which is a second-order method.
        The size of the Krylov space is adapted to reach ``krylov_tol``.
        If this is not possible with ``ncv_max`` vectors, the step is split into substeps (a warning is emitted once per call).
        The substep is halved only as long as this reduces the error accumulated over the step at least by half.
        If ``krylov_tol`` is not reached, e.g., when the error estimate saturates at the resolution set by
        truncation of the Krylov vectors, or after ``2 ** max_halvings`` substeps, the step is completed anyway,
        and a separate warning is emitted once per call; the error estimates are given in ``info``.
        The final superposition of the Krylov vectors is truncated with ``opts_svd``, at a cost of :math:`O((m D)^3)` per bond
        for :math:`m` vectors of bond dimension :math:`D`.
        This makes the method suitable mainly for the initial stage of the evolution, e.g., from a product state,
        when the bond dimension is small and the 1-site or 2-site TDVP is limited by the projection error.
    order : str
        Order of Suzuki-Trotter decomposition, '2nd' or '4th'.
        4th order step is composed of five 2nd order steps.
        Ignored for ``method='krylov'``.
    opts_expmv : dict | None
        Options passed to :meth:`yastn.expmv`.
        Unspecified options use default :meth:`yastn.expmv` settings, in particular ``hermitian=False``;
        pass ``{'hermitian': True}`` for hermitian `H` to use cheaper Lanczos iterations.
    opts_svd : dict | None
        Options passed to :meth:`yastn.linalg.svd_with_truncation`
        used to truncate virtual spaces in ``method='2site'``, ``'12site'``, and ``'krylov'``, and with ``opts_expand``.
        Required in those cases, and not used otherwise.
    normalize : bool
        Whether to normalize the result to unity using 2-norm. If ``False``, keeps track of the norm.
        The default is ``True``.
    subtract_E : bool
        Whether to subtract the instantaneous energy from the Hamiltonian while performing local updates.
        The default is ``False``.
    precompute : bool
        Controls MPS-MPO-MPS contraction order.
        If ``False``, use an approach optimal for a single matrix-vector product calculation during iterative Krylov-space
        building, scaling as O(D^3 M d + D^2 M^2 d^2).
        If ``True``, uses less optimal contraction order, scaling as O(D^3 M d^2 + D^2 M^2 d^2).
        However, the latter allows precomputing and reusing part of the diagram during consecutive iterations.
        Which one is more efficient depends on the parameters. The default is ``False``.
    progressbar : bool
        Whether to show the progress bar toward the next snapshot. The default is ``False``.
    yield_initial : bool
        Whether to yield the initial state before performing evolution. The default is ``False``.
    opts_krylov : dict | None
        Options for ``method='krylov'``. Unspecified options take the default values:

            * ``ncv_max`` maximal size of the Krylov space in a time step; the default is 8.
            * ``krylov_tol`` target error of a time step.
              With :math:`\delta_m` the change of the solution after adding the :math:`m`-th Krylov vector,
              the error is estimated as :math:`\delta_m^2 / \delta_{m-1}`, assuming its geometric decrease with :math:`m`.
              The default is 0.1 times the larger of ``tol`` in ``opts_svd`` and in ``opts_svd_k``, but not below 1e-10,
              and 1e-10 if neither gives ``tol``. A smaller target does not pay off: truncation of the evolved state
              makes an error of the order of ``tol`` in each step, and the estimate, limited by the compression of the Krylov
              vectors, stops decreasing at roughly :math:`10^{-3}` to :math:`10^{-1}` times ``tol``.
            * ``thresh_G`` relative cutoff on eigenvalues of the Gram matrix of Krylov vectors; the default is 1e-12.
            * ``opts_svd_k`` truncation of Krylov vectors; the default is ``opts_svd``.
            * ``max_sweeps_k`` number of 2-site compression sweeps for each Krylov vector; the default is 2.
            * ``hermitian`` whether :math:`H` is hermitian, which allows using the three-term recurrence
              and the symmetry of the Gram and :math:`H` matrices. The default is the value in ``opts_expmv``,
              and ``False`` if it is not there. For a hermitian :math:`H`, ``True`` is faster.
            * ``max_halvings`` maximal number of halvings of the substep if the error does not converge with ``ncv_max``
              vectors, i.e., a time step is split into at most ``2 ** max_halvings`` substeps; the default is 4.
    opts_expand : dict | None
        Bond expansion in ``'1site'`` steps for MPS; it is ignored in steps of other methods, which is useful when switching
        methods with :class:`yastn.Method`. If ``method`` is given as a str, it raises for ``'2site'``, ``'12site'``, and
        ``'krylov'``, and for ``'1site'`` with MPO ``psi`` (purification), where it would never be used.
        Requires ``opts_svd``, which sets ``D_total`` and the tolerance of truncation, see below.
        The default is ``None``, i.e., no expansion. Unspecified options take the default values:

            * ``variant`` the expansion method; ``'cbe'`` (the default) for controlled bond expansion (CBE)
              based on M. Li, A. Gleis, and J. von Delft, *Time-dependent variational principle with controlled
              bond expansion for matrix product states*, Phys. Rev. Lett. 133, 026401 (2024).
              It can also be a user-supplied expander, see ``yastn/tn/mps/_expansion.py`` for the interface.
            * ``eta`` relative growth of the bond dimension: at most
              :math:`k = \min(\max(k_{min}, \lceil \eta D \rceil), D_{total} + k_{min} - D)` vectors are added
              to a bond of dimension :math:`D`; the default is 0.1.
            * ``k_min`` minimal number of added vectors; a bond at ``D_total`` still gets ``k_min`` candidates,
              and the truncation after the site update selects the best ``D_total`` states. The default is 2.
            * ``tol`` vectors with singular values below ``tol`` times the norm of the two-site effective Hamiltonian
              acting on the (normalized) two-site state are not added; the default is 1e-8.
            * ``opts`` variant-specific options. For ``'cbe'``: ``project_right`` (the default is ``True``)
              whether to project also on the null space of the isometry obtained by factorizing the central site,
              as in CBE; and ``svd_policy`` (the default is ``'fullrank'``) passed to :meth:`yastn.linalg.svd`.

        Before each site update in the sweep, the expansion appends vectors to the virtual space of the bond in front of the
        site, chosen from the part of :math:`H|\psi\rangle` outside the 1-site tangent space and inside the 2-site one.
        After the update, the bond is truncated with SVD according to ``opts_svd``.
        Truncation breaks exact conservation of the norm and energy of 1-site TDVP at the level of the discarded weight,
        which is reported in ``info``. The expansion is supported for MPS (not MPO).
        Like ``'2site'``, it cannot capture the projection error outside the 2-site tangent space,
        see :meth:`yastn.tn.mps.projection_error`; ``'krylov'`` can be used in the initial stage of the evolution in such
        cases.

    Returns
    -------
    Generator[TDVP_out]
        Yields after reaching each snapshot in ``times``. NamedTuple with fields:

            * ``ti`` initial time of the time-interval.
            * ``tf`` current time.
            * ``time_independent`` whether the Hamiltonian is time-independent.
            * ``dt`` time-step used.
            * ``steps`` number of time-steps in the last time-interval.
            * ``method`` method used in the last time-step.
            * ``info`` a list with a dict for each time-step in the last time-interval; ``None`` if there were no steps.
              It has a key ``t``, time at the beginning of the step.
              For steps of methods other than ``'krylov'``, it has a key ``expmv``, a dict that summarizes calls of
              :meth:`yastn.expmv` in the step: ``error``, the largest of estimated errors, ``tol``, the tolerance used,
              ``ncv``, the largest dimension of the Krylov space, and ``krylov_steps``, the total number of Krylov vectors.
              A warning is emitted once per call if ``error`` is above ``10 * tol``. This can happen in imaginary time
              evolution with a large time step, where backward updates amplify errors.
              For steps with ``opts_expand``, it also has a key ``expand``, a dict with
              ``added``, a dict with the number of vectors added to each bond during the step, and
              ``discarded``, the accumulated discarded weight of truncations in the step.
              For ``'krylov'`` steps, it has keys:
              ``substeps`` number of substeps, and lists over substeps:
              ``ds`` substep length, ``ncv`` size of the Krylov space, ``err`` error estimate,
              ``discarded_k`` discarded weights of compressions of consecutive Krylov vectors,
              ``discarded`` discarded weight of the final truncation,
              ``G_offdiag`` maximal deviation of the Gram matrix of Krylov vectors from identity;
              also ``E`` and ``variance`` of the normalized state at the beginning of the step,
              the latter estimated from the compression of :math:`(H-E)|\psi\rangle`.
    """
    if order not in ('2nd', '4th'):
        raise YastnError("TDVP: order should be in ('2nd', '4th')")
    opts_krylov = _parse_opts_krylov(opts_krylov, opts_svd, opts_expmv)
    expander, opts_expand = parse_opts_expand(opts_expand, opts_svd)
    if expander is not None and isinstance(method, str):  # fixed method that would never use opts_expand
        if method in ('2site', '12site', 'krylov'):
            raise YastnError(f"TDVP: opts_expand is used in '1site' steps only; it is not supported for method='{method}'.")
        if method == '1site' and psi.nr_phys != 1:
            raise YastnError("TDVP: opts_expand is supported for MPS only.")
    expand = expander is not None and psi.nr_phys == 1  # used in '1site' steps

    time_independent = not callable(H)
    if time_independent:
        Ht = lambda t: H
        et = lambda e: e
    else:
        Ht = H
        et = lambda e: None

    step_info = {}  # filled by '1site' steps with opts_expand
    expmv_ = _Expmv(opts_expmv)

    def get_routine(name):  # name is a str
        if name in ('2site', '12site', 'krylov') and opts_svd is None:
            raise YastnError(f"TDVP: provide opts_svd for {name} method.")
        if name == '1site' and expand:
            return lambda t, dt0, env: _tdvp_sweep_1site_expand_(psi, Ht(t), dt0, u, et(env), expmv_, opts_svd, normalize,
                                                                 subtract_E, precompute, expander, opts_expand, step_info)
        if name == '1site':
            return lambda t, dt0, env: _tdvp_sweep_1site_(psi, Ht(t), dt0, u, et(env), expmv_,
                                                          normalize, subtract_E, precompute)
        if name == '2site':
            return lambda t, dt0, env: _tdvp_sweep_2site_(psi, Ht(t), dt0, u, et(env), expmv_,
                                                          opts_svd, normalize, subtract_E, precompute)
        if name == '12site':
            return lambda t, dt0, env: _tdvp_sweep_12site_(psi, Ht(t), dt0, u, et(env), expmv_,
                                                           opts_svd, normalize, subtract_E, precompute)
        if name == 'krylov':
            return lambda t, dt0, info: _krylov_step_(psi, Ht(t), dt0, u, opts_krylov, opts_svd, normalize, info)
        raise YastnError(f"TDVP: tdvp method {name} not recognized; use '1site', '2site', '12site', or 'krylov'.")

    current = _method_name(method)
    # get_routine validates the input; warnings are emitted once per call
    env, routine, warned = None, get_routine(current), set()

    def step(t, ds):
        nonlocal env, current, routine
        name = _method_name(method)
        if name != current:
            routine, current, env = get_routine(name), name, None
        if name == 'krylov':
            info = {'t': t}
            env = routine(t + ds / 2, ds, info)  # midpoint H for time-dependent problem; returns None
            # stacklevel=4 points warnings to the user code iterating tdvp_: step <- _time_steps <- tdvp_ <- user
            if any(err >= opts_krylov['krylov_tol'] for err in info['err']):
                if 'unconverged' not in warned:
                    warnings.warn("TDVP: Krylov error estimate did not reach opts_krylov['krylov_tol'] with "
                                  "opts_krylov['ncv_max'] vectors and at most 2 ** opts_krylov['max_halvings'] substeps; "
                                  "it may be limited by truncation of Krylov vectors. See 'err' in TDVP_out.info.",
                                  RuntimeWarning, stacklevel=4)
                    warned.add('unconverged')
            elif info['substeps'] > 1 and 'substeps' not in warned:
                warnings.warn("TDVP: Krylov error did not converge within opts_krylov['ncv_max'] vectors; "
                              "the time step was split into substeps.", RuntimeWarning, stacklevel=4)
                warned.add('substeps')
            return info
        step_info.clear()
        if order == '2nd':
            env = routine(t + ds/2, ds, env)
        else:  # order == '4th':
            s2 = 0.41449077179437573714
            env = routine(t + 0.5 * s2 * ds, ds * s2, env)
            env = routine(t + 1.5 * s2 * ds, ds * s2, env)
            env = routine(t + 0.5 * ds, ds * (1 - 4 * s2), env)
            env = routine(t + (1 - 1.5 * s2) * ds, ds * s2, env)
            env = routine(t + (1 - 0.5 * s2) * ds, ds * s2, env)
        info = {'t': t, 'expmv': expmv_.summary()}
        if step_info:
            info['expand'] = dict(step_info)
        return info

    snapshot = lambda t0, t, ds, steps, infos: TDVP_out(t0, t, time_independent, ds, steps, current, infos if infos else None)
    yield from _time_steps(psi, times, dt, step, snapshot, progressbar, yield_initial)


def _time_steps(psi, times, dt, step, snapshot, progressbar, yield_initial):
    r"""
    Time-stepping loop shared by :meth:`yastn.tn.mps.tdvp_` and :meth:`yastn.tn.mps.tdvp_Kraus_`.

    Validates ``times`` and ``dt``, and canonizes ``psi`` to the first site if needed.
    Between consecutive snapshots in ``times``, ``dt`` is adjusted down to an integer number of time steps ``steps``
    of length ``ds``, and ``step(t, ds)`` performs the time step from ``t`` to ``t + ds``.
    After reaching each snapshot, yields ``snapshot(t0, t, ds, steps, infos)``, where ``infos`` lists
    the values other than ``None`` returned by ``step`` in this time interval.
    With ``yield_initial``, first yields ``snapshot(times[0], times[0], dt, 0, [])``.
    """
    if dt <= 0:
        raise YastnError('TDVP: dt should be positive.')
    if not hasattr(times, '__iter__'):
        times = (0, times)
    if any(t1 - t0 <= 0 for t0, t1 in zip(times[:-1], times[1:])):
        raise YastnError('TDVP: times should be an ascending tuple.')

    if not psi.is_canonical(to='first'):
        psi.canonize_(to='first', normalize=False)

    if yield_initial:
        yield snapshot(times[0], times[0], dt, 0, [])
    for t0, t1 in zip(times[:-1], times[1:]):
        steps = int((t1 - t0 - 1e-12) // dt) + 1
        t, ds = t0, (t1 - t0) / steps
        infos = []
        for _ in tqdm(range(steps), desc="TDVP...", disable=not progressbar):
            info = step(t, ds)
            if info is not None:
                infos.append(info)
            t = t + ds
        yield snapshot(t0, t, ds, steps, infos)


def _method_name(method):
    """ Name of the method to use in the next time step; ``method`` is a str or :class:`yastn.Method` updated in place. """
    return str(method)


def _tdvp_sweep_1site_(psi, H, dt=0.1, u=1j, env=None, expmv_=None, normalize=True, subtract_E=False, precompute=False):
    r""" Perform sweep with 1-site TDVP update, see :meth:`yastn.tn.mps.tdvp_` for description. """

    env = _init_env(psi, H, env, precompute)

    for to in ('last', 'first'):
        for n in psi.sweep(to=to):
            _update_A(env, n, -u * 0.5 * dt, expmv_, normalize=normalize, subtract_E=subtract_E, precompute=precompute)
            psi.orthogonalize_site_(n, to=to, normalize=normalize)
            env.clear_site_(n)
            env.update_env_(n, to=to)
            _update_C(env, u * 0.5 * dt, expmv_, normalize=normalize, subtract_E=subtract_E)
            psi.absorb_central_(to=to)

    env.update_env_(psi.first, to='first')
    return env


def _tdvp_sweep_1site_expand_(psi, H, dt, u, env, expmv_, opts_svd, normalize, subtract_E, precompute,
                              expander, opts_expand, info):
    r"""
    Perform sweep with 1-site TDVP update and bond expansion before each site update, see :meth:`yastn.tn.mps.tdvp_` for
    description.

    For the sweep toward the last site and the central site n, vectors from the expander are appended to the right-canonical
    tensor at n + 1, the central site is evolved (acquiring blocks for the new states), and its SVD truncated to ``opts_svd``
    gives the left-canonical tensor at n and the central block, which is evolved backward and absorbed into the site n + 1.
    The sweep toward the first site is a mirror image. ``info`` accumulates the number of added vectors per bond,
    and the discarded weight of truncations.
    """
    env = _init_env(psi, H, env, precompute)
    D_total = opts_svd.get('D_total', float('inf'))
    added = info.setdefault('added', {})
    disc2 = info.get('discarded', 0.) ** 2

    for to in ('last', 'first'):
        for n in psi.sweep(to=to):
            bd = (n, n + 1) if to == 'last' else (n - 1, n)
            inside = bd[0] >= psi.first and bd[1] <= psi.last
            if inside:
                D_bond = psi[n].get_shape(axes=2 if to == 'last' else 0)
                k = max_new_vectors(D_bond, opts_expand, D_total)
                if k > 0:
                    U, S = expander.candidates(env, psi, bd, to, k, opts_expand['opts'])
                    Smax = S.norm(p='inf') if S.size > 0 else 0.
                    if Smax > opts_expand['tol']:  # at most k vectors with weights above tol
                        mask = truncation_mask(S, tol=opts_expand['tol'] / Smax, D_total=k)
                        U = mask.apply_mask(U, axes=0 if to == 'last' else 2)
                        k = insert_(psi, env, bd, to, U)
                    else:
                        k = 0
                added[bd] = added.get(bd, 0) + k
            _update_A(env, n, -u * 0.5 * dt, expmv_, normalize=normalize, subtract_E=subtract_E, precompute=precompute)
            if inside:
                d = truncate_site_(psi, n, to, opts_svd, normalize=normalize)
                disc2 = _add_discarded2(disc2, d)
            else:
                psi.orthogonalize_site_(n, to=to, normalize=normalize)
            env.clear_site_(n)
            env.update_env_(n, to=to)
            _update_C(env, u * 0.5 * dt, expmv_, normalize=normalize, subtract_E=subtract_E)
            psi.absorb_central_(to=to)

    env.update_env_(psi.first, to='first')
    info['discarded'] = disc2 ** 0.5
    return env


def _tdvp_sweep_2site_(psi, H, dt=0.1, u=1j, env=None, expmv_=None, opts_svd=None,
                       normalize=True, subtract_E=False, precompute=False):
    r""" Perform sweep with 2-site TDVP update, see :meth:`yastn.tn.mps.tdvp_` for description. """

    env = _init_env(psi, H, env, precompute)

    for to, dn in (('last', 1), ('first', 0)):
        for n in psi.sweep(to=to, dl=1):
            _update_AA(env, (n, n + 1), -u * 0.5 * dt, expmv_, opts_svd,
                       normalize=normalize, subtract_E=subtract_E, precompute=precompute)
            psi.absorb_central_(to=to)
            env.clear_site_(n, n + 1)
            env.update_env_(n + 1 - dn, to=to)
            if n + dn != getattr(psi, to):
                _update_A(env, n + dn, u * 0.5 * dt, expmv_, normalize=normalize, subtract_E=subtract_E, precompute=precompute)

    env.clear_site_(psi.first)
    env.update_env_(psi.first, to='first')
    return env


GROWTH_SAFETY = 0.1  # 2-site update in '12site' if new Schmidt values are expected above GROWTH_SAFETY * tol
GROWTH_ROUNDOFF = 1e-12  # ... and if the projected two-site block is above round-off, relative to the unprojected one
SCHMIDT_MARGIN = 1.1  # MPO in '12site': 2-site update if the smallest Schmidt value in a block is above SCHMIDT_MARGIN * tol


def _enlarge_bond_precheck(env, bd, opts_svd):
    """
    Checks for the choice between 1-site and 2-site updates in '12site' that do not depend on the Schmidt values.
    Returns ``True`` (use 2-site update) if some charges are missing on physical legs of psi,
    ``False`` (use 1-site update) for a bond outside of the chain, with maximal bond dimension,
    or at full rank, i.e., if the bond already spans the space of the legs on its left or right side,
    and ``None`` if undecided.
    """
    if bd[0] < 0 or bd[1] >= env.N:
        return False  # do not enlarge bond outside of the chain

    if env.charges_missing(bd[0]) or env.charges_missing(bd[1]):
        return True  # true if some charges are missing on physical legs of psi

    AL, AR = env.bra[bd[0]], env.bra[bd[1]]
    if 'D_total' in opts_svd and AL.get_shape(axes=2) >= opts_svd['D_total']:
        return False  # maximal bond dimension
    psi = env.bra
    if (AL.is_full_rank(axes=(psi._ax_lp, psi._ax_r), side='left') or
            AR.is_full_rank(axes=(psi._ax_l, psi._ax_pr), side='right')):
        return False  # full rank; no states orthogonal to the bond on one of its sides
    return None


def _enlarge_bond_schmidt(env, bd, opts_svd):
    """
    Choice between 1-site and 2-site updates in '12site' around the bond ``bd`` based on its Schmidt values;
    used for MPO (purification). The 2-site update is used if the smallest Schmidt value in some block is above
    ``SCHMIDT_MARGIN * opts_svd['tol']``, i.e., the bond is not truncated and new Schmidt states could survive truncation.
    """
    decided = _enlarge_bond_precheck(env, bd, opts_svd)
    if decided is not None:
        return decided

    psi = env.bra
    AL = psi[bd[0]].fuse_legs(axes=(psi._ax_lp, psi._ax_r))
    AR = psi[bd[1]].fuse_legs(axes=(psi._ax_l, psi._ax_pr))
    if 'tol' in opts_svd:
        _, R0 = qr(AL, axes=(0, 1), sQ=1)
        _, R1 = qr(AR, axes=(1, 0), Raxis=1, sQ=-1)
        S = svd(R0 @ R1, compute_uv=False)
        if any(S[t][-1] > opts_svd['tol'] * SCHMIDT_MARGIN for t in S.get_blocks_charge()):
            return True  # the smallest Schmidt value in a block is above tolerance; the bond can grow

    return False  # no hint for using 2-site update


def _enlarge_bond(env, bd, to, opts_svd, du):
    r"""
    Decide if '12site' sweep should use 2-site update around the bond ``bd``; the central site is in front of it in the
    direction ``to``.

    After the checks of :func:`_enlarge_bond_precheck` (missing charges, ``D_total`` reached, full rank),
    the decision for an MPS is based on the part of :math:`H|\psi\rangle` in the two-site tangent space at the bond
    and outside of the 1-site one, i.e., the doubly projected block :math:`T_b` of :func:`two_site_null_block`.
    A 2-site half-step of size :math:`|du|/2` adds Schmidt states with weights of order :math:`|du| \|T_b\| / 2`,
    relative to the norm of the state; the 2-site update is used if they are expected to survive truncation,
    i.e., above ``GROWTH_SAFETY * opts_svd['tol']`` (with ``tol=1e-14`` if not given).
    :math:`T_b` is also required to be above ``GROWTH_ROUNDOFF`` times the norm of the unprojected block
    :math:`H^{\rm eff}_2 AA`;
    below that, it is round-off, e.g., in a stationary part of the state, and the decision would be random without ``tol``.
    For MPO (purification), the decision is based on the Schmidt values, see :func:`_enlarge_bond_schmidt`.
    """
    psi = env.bra
    if psi.nr_phys != 1:
        return _enlarge_bond_schmidt(env, bd, opts_svd)
    decided = _enlarge_bond_precheck(env, bd, opts_svd)
    if decided is not None:
        return decided
    nC = psi[bd[0] if to == 'last' else bd[1]].norm()
    if nC == 0:
        return False
    T, nH = two_site_null_block(env, psi, bd, to, project_far=True)
    nT = T.norm()
    if nT <= GROWTH_ROUNDOFF * nH:
        return False  # round-off
    return 0.5 * abs(du) * nT / nC > GROWTH_SAFETY * opts_svd.get('tol', 1e-14)


def _tdvp_sweep_12site_(psi, H, dt=0.1, u=1j, env=None, expmv_=None, opts_svd=None,
                        normalize=True, subtract_E=False, precompute=False):
    r"""
    Perform sweep with mixed TDVP update, see :meth:`yastn.tn.mps.tdvp_` for description.

    This mixes 1-site and 2-site updates; the 2-site update is used for a bond that can grow, see :func:`_enlarge_bond`.
    """

    env = _init_env(psi, H, env, precompute)

    for to, dn in (('last', 1), ('first', 0)):
        update_two = False
        for n in psi.sweep(to=to):
            if not update_two:
                if _enlarge_bond(env, (n - 1 + dn, n + dn), to, opts_svd, u * dt):
                    update_two = True
                else:
                    _update_A(env, n, -u * 0.5 * dt, expmv_, normalize=normalize, subtract_E=subtract_E, precompute=precompute)
                    psi.orthogonalize_site_(n, to=to, normalize=normalize)
                    env.clear_site_(n)
                    env.update_env_(n, to=to)
                    _update_C(env, u * 0.5 * dt, expmv_, normalize=normalize, subtract_E=subtract_E)
                    psi.absorb_central_(to=to)
            else:
                _update_AA(env, (n - dn, n - dn + 1), -u * 0.5 * dt, expmv_, opts_svd,
                           normalize=normalize, subtract_E=subtract_E, precompute=precompute)
                psi.absorb_central_(to=to)
                env.clear_site_(n - dn, n - dn + 1)
                env.update_env_(n + 1 - 2 * dn, to=to)
                if _enlarge_bond(env, (n - 1 + dn, n + dn), to, opts_svd, u * dt):
                    _update_A(env, n, u * 0.5 * dt, expmv_, normalize=normalize, subtract_E=subtract_E, precompute=precompute)
                else:
                    psi.orthogonalize_site_(n, to=to, normalize=normalize)
                    env.clear_site_(n)
                    env.update_env_(n, to=to)
                    _update_C(env, u * 0.5 * dt, expmv_, normalize=normalize, subtract_E=subtract_E)
                    psi.absorb_central_(to=to)
                    update_two = False

    env.clear_site_(psi.first)
    env.update_env_(psi.first, to='first')
    return env


def _init_env(psi, H, env, precompute):
    """ Initialize the environment for all tdvp methods, unless it is provided from the previous sweep. """
    return Env(psi, [H, psi], precompute=precompute).setup_(to='first') if env is None else env


EXPMV_WARN = 10  # warn if the error of expmv is above EXPMV_WARN * tol; rounding errors can give values slightly above tol


class _Expmv:
    r"""
    :meth:`yastn.expmv` with fixed options ``opts_expmv``, which collects information on all calls in a time step.
    """

    def __init__(self, opts_expmv):
        self.opts = {} if opts_expmv is None else dict(opts_expmv)
        self.opts['return_info'] = True
        self.warned = False
        self.infos = []

    def __call__(self, f, x, du, normalize, subtract_E):
        r"""
        Return :math:`e^{du\, f} x`.

        For ``subtract_E``, ``f`` is shifted by its expectation value in ``x``, :math:`f - \langle x|f|x \rangle`.
        """
        if subtract_E:
            E0 = vdot(x, f(x))
            g = lambda v: f(v) - E0 * v
        else:
            g = f
        y, info = expmv(g, x, du, **self.opts, normalize=normalize)
        self.infos.append(info)
        return y

    def summary(self):
        """
        Summarize calls since the previous summary in a dict, see ``info`` in :meth:`yastn.tn.mps.tdvp_`.
        Emit a warning, once per object, if the error is much above the tolerance.
        """
        infos, self.infos = self.infos, []
        out = {'error': max((info['error'] for info in infos), default=0.),  # no calls for a 2-site sweep with N=1
               'tol': max((info['tol'] for info in infos), default=0.),
               'ncv': max((info['ncv'] for info in infos), default=0),
               'krylov_steps': sum(info['krylov_steps'] for info in infos)}
        if not self.warned and not out['error'] <= EXPMV_WARN * out['tol']:  # also for nan
            # stacklevel=5 points to the user code iterating tdvp_: summary <- step <- _time_steps <- tdvp_ <- user
            warnings.warn(f"TDVP: estimated error of expmv in local updates, {out['error']:.1e}, is above its tolerance "
                          f"{out['tol']:.1e}; try a smaller time step. See 'expmv' in TDVP_out.info.",
                          RuntimeWarning, stacklevel=5)
            self.warned = True
        return out


def _update_A(env, n, du, expmv_, normalize=True, subtract_E=False, precompute=False):
    """ Updates env.bra[n] by exp(du Heff1). """
    A = env.bra.pre_1site(n, precompute=precompute)
    A = expmv_(lambda x: env.Heff1(x, n), A, du, normalize, subtract_E)
    env.bra.post_1site_(A, n)


def _update_C(env, du, expmv_, normalize=True, subtract_E=False):
    """ Updates env.bra[bd] by exp(du Heff0). """
    bd = env.bra.pC
    if bd[0] != -1 and bd[1] != env.N:  # do not update central block outside of the chain
        env.bra.A[bd] = expmv_(lambda x: env.Heff0(x, bd), env.bra[bd], du, normalize, subtract_E)


def _update_AA(env, bd, du, expmv_, opts_svd, normalize=True, subtract_E=False, precompute=False):
    """ Merge two sites given in bd into AA, updates AA by exp(du Heff2) and unmerge the sites. """
    AA = env.bra.pre_2site(bd, precompute=precompute)
    AA = expmv_(lambda x: env.Heff2(x, bd), AA, du, normalize, subtract_E)
    env.bra.post_2site_(AA, bd, opts_svd)
    if normalize:  # truncation lowers the norm of the central block
        nC = env.bra.A[bd].norm()
        if nC:
            env.bra.A[bd] = env.bra.A[bd] / nC
        env.bra.factor = 1


def _update_A_Kraus(env, n, K, opts_svd_kraus):
    """ Updates env.bra[n] by applying Kraus operator K and truncating purification leg. """
    tmp = env.bra[n].tensordot(K, axes=(1, 1))
    tmp = tmp.swap_gate(axes=(0, 4))
    U, S, _ = tmp.svd_with_truncation(axes=((0, 3, 1), (2, 4)), sU=env.bra[n].s[3], **opts_svd_kraus)
    env.bra.A[n] = U @ (S / S.norm())


def tdvp_Kraus_(psi, H, K,
                times=(0, 0.1), dt=0.1, method='2site',
                opts_expmv=None, opts_svd=None, opts_svd_kraus=None,
                progressbar=False, yield_initial=False):
    r"""
    Combine 1-site or 2-site TDVP with local Kraus maps to simulate open-system (e.g., Lindbladian) dynamics of a purification.

    The density matrix :math:`\rho = {\rm Tr}_{\rm anc} |\psi\rangle \langle \psi|` is represented by a purification
    :math:`|\psi\rangle`, given as an MPO with ancilla (bra) legs.
    Each time step consists of a sweep toward the last site and back, each for half of the time step.
    In a sweep, the TDVP updates of the unitary part are interleaved with Kraus maps applied at the orthogonality center.
    The unitary part is real-time evolution, :math:`\frac{d}{dt} |\psi(t)\rangle = -iH|\psi(t)\rangle`,
    i.e., ``u=1j`` in :meth:`yastn.tn.mps.tdvp_`, which cannot be changed.
    The two sweeps mirror each other, so that the time step is symmetric and the method is of second order in ``dt``.

    Kraus operators are applied on the ket (physical) legs, and their index is absorbed into the ancilla leg of the
    purification, which is then truncated with ``opts_svd_kraus``.
    This local truncation cannot remove the entanglement between ancillas of different sites,
    so ancilla and virtual dimensions grow quickly; in practice, they should be limited with ``D_total``
    in ``opts_svd_kraus`` and ``opts_svd``.
    With ``method='1site'``, virtual dimensions do not change, which also limits the ancilla dimension at each site.

    Parameters
    ----------
    psi : yastn.tn.mps.MpsMpoOBC
        Initial purification, i.e., MPO with physical (ket) and ancilla (bra) legs.
        A pure state can be given as an MPS with an ancilla leg of dimension one added to each tensor.
        It is updated during execution.
        It is first canonized to the first site, if not provided in such a form.
        Resulting state is also canonized to the first site, and normalized to unity.
    H : yastn.tn.mps.MpsMpoOBC | Sequence | Callable
        Evolution generator given either as (sum of) MPO for time-independent problem
        or as a function returning (sum of) MPO for time-dependent problem, i.e. ``Callable[[float], Mpo]``
        or ``Callable[[float], Sequence[Mpo]]``, see :meth:`Env()<yastn.tn.mps.Env>`.
    K : Callable[[int, float, float], yastn.Tensor]
        ``K(n, t, dt)`` returns a rank-3 tensor combining Kraus operators :math:`K_k` acting on site ``n``
        at time ``t`` for a time step ``dt``, with legs (new physical leg, physical leg of ``psi``, Kraus index :math:`k`).
        In each time step, it is called twice for each site, with ``t`` at the midpoint of the time step
        and ``dt`` equal to half of the time step.
    times : float | tuple[float, ...]
        Initial and final times; can also provide intermediate times for snapshots returned
        by the iterator. If only the final time is provided, initial time is set to 0.
    dt : float
        Time step.
        It is adjusted down to have an integer number of time-steps to reach the next snapshot.
    method : str | yastn.Method
        TDVP updates in a sweep, ``'2site'`` (the default) or ``'1site'``.
        ``'1site'`` does not change virtual dimensions, which should be large enough already in the initial state.
        The method can be changed in between the snapshots using the mutable :class:`yastn.Method`,
        e.g., switching from ``'2site'`` to ``'1site'`` once the virtual dimensions have grown.
    opts_expmv : dict | None
        Options passed to :meth:`yastn.expmv`.
        Unspecified options use default :meth:`yastn.expmv` settings, in particular ``hermitian=False``;
        pass ``{'hermitian': True}`` for hermitian `H` to use cheaper Lanczos iterations.
    opts_svd : dict
        Options passed to :meth:`yastn.linalg.svd_with_truncation`
        used to truncate virtual MPS spaces. Required for ``method='2site'``.
    opts_svd_kraus : dict
        Options passed to :meth:`yastn.linalg.svd_with_truncation` used to truncate auxiliary purification spaces. Required.
    progressbar : bool
        Whether to show the progress bar toward the next snapshot. The default is ``False``.
    yield_initial : bool
        Whether to yield the initial state before performing evolution. The default is ``False``.

    Returns
    -------
    Generator[TDVP_out]
        Yields after reaching each snapshot in ``times``. NamedTuple with fields:

            * ``ti`` initial time of the time-interval.
            * ``tf`` current time.
            * ``time_independent`` whether the Hamiltonian is time-independent.
            * ``dt`` time-step used.
            * ``steps`` number of time-steps in the last time-interval.
            * ``method`` method used in the last time-step.
            * ``info`` a list with a dict for each time-step in the last time-interval, with keys ``t`` and ``expmv``,
              see :meth:`yastn.tn.mps.tdvp_`; ``None`` if there were no steps.
    """
    if psi.nr_phys != 2:
        raise YastnError("TDVP: tdvp_Kraus_ requires psi to be a purification, i.e., MPO with physical and ancilla legs.")
    if opts_svd_kraus is None:
        raise YastnError("TDVP: provide opts_svd_kraus.")

    def get_routine(name):  # name is a str
        if name == '1site':
            return lambda Ht, Kt, ds, env: _tdvp_sweep_1site_Kraus_(psi, Ht, Kt, ds, env, expmv_, opts_svd_kraus)
        if name == '2site':
            if opts_svd is None:
                raise YastnError("TDVP: provide opts_svd for 2site method.")
            return lambda Ht, Kt, ds, env: _tdvp_sweep_2site_Kraus_(psi, Ht, Kt, ds, env, expmv_, opts_svd, opts_svd_kraus)
        raise YastnError(f"TDVP: method {name} not recognized in tdvp_Kraus_; use '1site' or '2site'.")

    time_independent = not callable(H)
    expmv_ = _Expmv(opts_expmv)
    current = _method_name(method)
    env, routine = None, get_routine(current)  # get_routine validates the input

    def step(t, ds):
        nonlocal env, current, routine
        name = _method_name(method)
        if name != current:
            routine, current, env = get_routine(name), name, None
        tm = t + ds / 2  # midpoint H and K for time-dependent problem
        Ht = H if time_independent else H(tm)
        Kt = lambda n, dt: K(n, tm, dt)
        env = routine(Ht, Kt, ds, env if time_independent else None)
        return {'t': t, 'expmv': expmv_.summary()}

    snapshot = lambda t0, t, ds, steps, infos: TDVP_out(t0, t, time_independent, ds, steps, current, infos if infos else None)
    yield from _time_steps(psi, times, dt, step, snapshot, progressbar, yield_initial)


def _tdvp_sweep_1site_Kraus_(psi, H, K, dt=0.1, env=None, expmv_=None, opts_svd_kraus=None):
    r""" Perform sweep of 1-site TDVP with Kraus operators, see :meth:`yastn.tn.mps.tdvp_Kraus_` for description. """
    u = 1j
    env = _init_env(psi, H, env, precompute=False)

    for n in psi.sweep(to='last'):
        _update_A_Kraus(env, n, K(n, 0.5 * dt), opts_svd_kraus)
        _update_A(env, n, -u * 0.5 * dt, expmv_)
        psi.orthogonalize_site_(n, to='last')
        env.clear_site_(n)
        env.update_env_(n, to='last')
        _update_C(env, u * 0.5 * dt, expmv_)
        psi.absorb_central_(to='last')

    for n in psi.sweep(to='first'):
        _update_A(env, n, -u * 0.5 * dt, expmv_)
        _update_A_Kraus(env, n, K(n, 0.5 * dt), opts_svd_kraus)  # after the forward step: mirror of the sweep to the last site
        psi.orthogonalize_site_(n, to='first')
        env.clear_site_(n)
        env.update_env_(n, to='first')
        _update_C(env, u * 0.5 * dt, expmv_)
        psi.absorb_central_(to='first')

    env.update_env_(psi.first, to='first')
    return env


def _tdvp_sweep_2site_Kraus_(psi, H, K, dt=0.1, env=None, expmv_=None, opts_svd=None, opts_svd_kraus=None):
    r""" Perform sweep of 2-site TDVP with Kraus operators, see :meth:`yastn.tn.mps.tdvp_Kraus_` for description. """
    u = 1j
    env = _init_env(psi, H, env, precompute=False)

    n = psi.first
    _update_A_Kraus(env, n, K(n, 0.5 * dt), opts_svd_kraus)
    for n in psi.sweep(to='last', dl=1):
        _update_AA(env, (n, n + 1), -u * 0.5 * dt, expmv_, opts_svd)
        psi.absorb_central_(to='last')
        env.clear_site_(n, n + 1)
        env.update_env_(n, to='last')
        if n + 1 != psi.last:
            _update_A(env, n + 1, u * 0.5 * dt, expmv_)
        _update_A_Kraus(env, n + 1, K(n + 1, 0.5 * dt), opts_svd_kraus)

    n = psi.last
    _update_A_Kraus(env, psi.last, K(n, 0.5 * dt), opts_svd_kraus)
    for n in psi.sweep(to='first', dl=1):
        _update_AA(env, (n, n + 1), -u * 0.5 * dt, expmv_, opts_svd)
        psi.absorb_central_(to='first')
        env.clear_site_(n, n + 1)
        env.update_env_(n + 1, to='first')
        # before the backward step: mirror of the sweep to the last site
        _update_A_Kraus(env, n, K(n, 0.5 * dt), opts_svd_kraus)
        if n != psi.first:
            _update_A(env, n, u * 0.5 * dt, expmv_)

    env.clear_site_(psi.first)
    env.update_env_(psi.first, to='first')
    return env
