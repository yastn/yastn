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
r"""
Structured options for the PEPS CTM environment routines.

* :class:`CTMOpts` -- main CTM algorithm options.
* :class:`SIOpts` -- subspace-iteration options (optionally used to accelerate CTM).
* :class:`FixedPointOpts` -- the CTM with fixed-point gradient algorithm.

All three are plain stdlib dataclasses carrying only config-representable
types, so a downstream application can build them from a YAML/TOML/JSON file
with :func:`from_dict`, layer command-line overrides on top with
:func:`override`, and generate its own CLI flags from :func:`argspec` -- without
YASTN depending on any configuration framework.

Single point of reference for default values. :func:`make_ctm_opts` is the single
boundary that accepts loose keyword arguments; it rejects unknown names.
"""
from __future__ import annotations

from dataclasses import MISSING, dataclass, field, fields, is_dataclass, replace
from math import isfinite
from numbers import Integral, Real
import re
from typing import Any, Callable, Literal, get_args, get_origin, get_type_hints

from ....tensor import YastnError


__all__ = ['SIOpts', 'CTMOpts', 'FixedPointOpts', 'make_si_opts', 'make_ctm_opts',
           'DEFAULT_SVD_TOL', 'DEFAULT_FIX_SIGNS',
           'make_fixed_point_opts',
           'to_dict', 'from_dict', 'override', 'argspec']


# Default ``tol`` handed to svd_with_truncation when the caller pinned neither
# 'tol' nor 'tol_block'.
DEFAULT_SVD_TOL = 1e-14

# Force deterministic (CTM) projectors SVD gauge.
DEFAULT_FIX_SIGNS = True

# Truncation keys the SI projector path forwards to ``truncation_mask``.
# Narrower than the full opts_svd since SI path always uses full-rank SVD.
SI_TRUNCATION_KEYS = ('tol', 'tol_block', 'D_block', 'D_total', 'largest_gap',
                      'eps_multiplet', 'hermitian', 'mask_f')

# Keys that are meaningful to CTM but are not svd_with_truncation arguments,
# and so must be stripped before opts_svd is splatted into it.
# NOTE 'verbosity' is deliberately NOT here: yastn.linalg reads it out of its
# own **kwargs (linalg.py:145, 247, 625, 864) to log spectra, and the
# fixed-point tests set it inside opts_svd. Stripping it would silently
# disable that. 'profiling_mode' by contrast is read nowhere in linalg.
_CTM_ONLY_SVD_KEYS = ('profiling_mode',)

# Renamed options still accepted on input. The canonical name is the value.
# These exist purely as a deprecation shim; delete a row once no stored config
# can carry the old name.
_SI_ALIASES = {'asvr_iterations': 'adaptive_spectrum_iterations'}
_REFINEMENT_ALIASES = {'cwo': 'per_sector_oversampling',
                       'asvr': 'adaptive_spectrum',
                       'rds': 'sector_dimensions'}

# Must stay in step with the Literal on SIOpts.refinement; a test asserts it.
REFINEMENTS = ('per_sector_oversampling', 'adaptive_spectrum', 'sector_dimensions')
_CTM_ALIASES = {'opts_svd_ctm': 'opts_svd'}

_MOVES = 'hvlrtbd'

# svd policies that compute only k_block values per sector ('krylov' is a global
# solver: its k is not per sector).
PARTIAL_SVD_POLICIES = ('lowrank', 'randomized', 'block_arnoldi', 'block_propack')


def _normalize_devices(devices):
    r"""Return a canonical device tuple without importing a tensor backend.

    ``'cuda'`` becomes ``'cuda:0'``, also as the local part of a remote entry ``'host:port/device'``.
    Each entry is a rank. Expand ``'device*W'`` in place so normalizing an
    expanded tuple again preserves both rank order and multiplicity.
    """
    if devices is None:
        return None
    if isinstance(devices, str):
        devices = (devices,)

    def canonical(device):
        if '/' in device:  # worker on another node, 'host:port/device'
            address, local = device.split('/', 1)
            return f"{address}/{canonical(local)}"
        if device == 'cuda':
            return 'cuda:0'
        match = re.fullmatch(r'cuda:([0-9]+)', device)
        return f"cuda:{int(match.group(1))}" if match is not None else device

    out = []
    for value in devices:
        match = re.fullmatch(r'(.+)\*([0-9]+)', str(value))
        device, n = (match.group(1), int(match.group(2))) if match is not None else (str(value), 1)
        if n == 0:
            raise YastnError("devices must have positive worker counts.")
        out.extend([canonical(device)] * n)
    if not out:
        raise YastnError("devices must be a non-empty sequence, or None.")
    return tuple(out)


def _unknown(name, allowed, what):
    return YastnError(
        f"{what} {name!r} not recognized. Accepted: {', '.join(sorted(allowed))}.")


@dataclass(frozen=True, kw_only=True)
class SIOpts:
    r"""
    Options of the recycled subspace-iteration (SI) projectors.

    Parameters
    ----------
    enabled: bool
        Whether SI projectors are used at all. The default is ``False``.
    oversampling: int
        Extra directions carried beyond the requested bond dimension.
    niter: int
        Number of subspace iterations when adjusting the range-finders.
    tol: float
        Target subspace error of the range-finders, weighted by the singular
        value of each direction.
    warmup: int
        Number of projector updates before the redistribution schedule starts.
    redistribute_sectors: bool
        Reallocate the SI rank between charge sectors, on the warmup /
        ``redistribute_frequency`` schedule.
    redistribute_frequency: int
        Redistribute every that many updates once past ``warmup``.
        ``0`` disables the recurring redistribution.
    refinement: str
        Sector-refinement algorithm: ``'per_sector_oversampling'``,
        ``'adaptive_spectrum'`` or ``'sector_dimensions'``.
    adaptive_spectrum_iterations: int
        Refinement passes used by ``refinement='adaptive_spectrum'``.
        Ignored by the other refinements.
    skip_SI_update: bool
        Skip the subspace iteration entirely on an update that is past
        ``warmup``, outside the redistribution schedule, and whose bases
        already report an error below ``tol``. Trades accuracy for speed.
    rebase: bool
        When changed corner legs invalidate the recycled bases, carry them onto
        the new row space instead of drawing fresh ones.
    recycle_grad: bool
        Keep the recycled bases attached to the autograd graph.
    """
    enabled: bool = field(default=False, metadata={
        'help': 'use recycled subspace-iteration projectors'})
    oversampling: int = field(default=5, metadata={
        'help': 'extra directions beyond the requested bond dimension'})
    niter: int = field(default=5, metadata={
        'help': 'subspace iterations when adjusting range-finders'})
    tol: float = field(default=1e-3, metadata={
        'help': 'target weighted subspace error of the range-finders'})
    warmup: int = field(default=5, metadata={
        'help': 'projector updates before the redistribution schedule starts'})
    redistribute_sectors: bool = field(default=False, metadata={
        'help': 'reallocate SI rank between charge sectors'})
    redistribute_frequency: int = field(default=0, metadata={
        'help': 'redistribute every N updates past warmup; 0 disables'})
    refinement: Literal['per_sector_oversampling',
                        'adaptive_spectrum',
                        'sector_dimensions'] = field(
        default='per_sector_oversampling',
        metadata={'help': 'sector-refinement algorithm'})
    adaptive_spectrum_iterations: int = field(default=5, metadata={
        'help': "refinement passes for refinement='adaptive_spectrum'"})
    skip_SI_update: bool = field(default=False, metadata={
        'help': 'skip subspace iteration once the bases are converged'})
    rebase: bool = field(default=True, metadata={
        'help': 'carry invalidated bases onto changed corner legs'})
    recycle_grad: bool = field(default=False, metadata={
        'help': 'keep recycled bases attached to the autograd graph'})

    def __post_init__(self):
        refinement = _REFINEMENT_ALIASES.get(self.refinement, self.refinement)
        if refinement != self.refinement:
            object.__setattr__(self, 'refinement', refinement)
        if refinement not in REFINEMENTS:
            raise YastnError(
                f"SI {refinement=} not recognized. Accepted: "
                f"{', '.join(repr(a) for a in REFINEMENTS)} "
                f"(or the former acronyms {', '.join(repr(a) for a in _REFINEMENT_ALIASES)}).")
        for name in ('oversampling', 'niter', 'warmup',
                     'redistribute_frequency', 'adaptive_spectrum_iterations'):
            if getattr(self, name) < 0:
                raise YastnError(f"SI {name}={getattr(self, name)} must be non-negative.")


@dataclass(frozen=True, kw_only=True)
class CTMOpts:
    r"""
    Options of a CTM environment sweep.

    Construct with :func:`make_ctm_opts`, which accepts the legacy keyword
    spellings and reports unknown names. Direct construction is fine too; all
    normalization and validation happens in ``__post_init__``, so
    ``dataclasses.replace`` and :func:`from_dict` are equally safe.

    Parameters
    ----------
    moves: str
        Sequence of moves forming a single sweep, drawn from ``'l'``, ``'r'``,
        ``'t'``, ``'b'``, ``'h'``, ``'v'`` (and ``'d'`` for the c4v variant).
        Sensible choices are ``'hv'`` and ``'lrtb'``.
    method: str
        Projector construction. Must contain ``'2x2'``, ``'1x2'`` or ``'2x1'``,
        or be exactly ``'1site'`` / ``'2site'``.
    max_sweeps: int
        Maximal number of sweeps.
    corner_tol: float | None
        Convergence tolerance on the change of corner singular values.
        ``None`` disables the built-in check.
    conv_check: Callable | None
        Custom convergence check ``f(env, history) -> (converged, history)``,
        used instead of the ``corner_tol`` comparison. Previously this was
        passed as a callable ``corner_tol``; splitting the two keeps
        ``corner_tol`` expressible in a configuration file.
    iterator_step: int
        Yield an intermediate result every that many sweeps. ``0`` runs all
        sweeps eagerly and returns a single result.
    opts_svd: dict
        Options forwarded to :meth:`yastn.linalg.svd_with_truncation`, setting
        the environment bond dimension. Copied on construction; treat the
        stored dict as read-only and go through :meth:`svd_kwargs`.
    use_qr: bool
        Whether to include an intermediate QR while calculating projectors.
    predict_k_block: bool
        Distributed AD pool only (``_env_ctm_dist_mp_AD``). With a per-sector
        partial-SVD policy (``'randomized'``, ``'block_arnoldi'``,
        ``'block_propack'``, ``'lowrank'``), send each projector pair the
        per-sector ``k_block`` predicted from that pair's previous projectors,
        ``max(d + 10, int(1.1 d))``, falling back to ``opts_svd['k_block']``
        (then ``'D_block'``) when the pair has no previous projectors. A pair
        whose predicted ``k_block`` caps a sector is recomputed with the
        fallback. Default ``True``, matching the serial path, which ignores
        this flag and always predicts. ``False`` sends ``opts_svd`` unchanged.
    cutoff: float
        Absolute pseudo-inverse cutoff in projector construction.
    opts_si: SIOpts | None
        Subspace-iteration options; see :class:`SIOpts`. A plain dict is
        accepted and converted.
    checkpoint_move: False | str
        ``'reentrant'`` or ``'nonreentrant'`` to checkpoint each whole move on the
        PyTorch backend; ``False`` disables it. A checkpointed move overrides
        ``halves_checkpoint`` and ``absorb_checkpoint`` (both set to ``False``).
    halves: 'einsum' | 'default'
        Contraction of the enlarged corners / halves of the 2x2-corner projectors.
        ``'default'`` (default) contracts corner by corner. ``'einsum'`` contracts each half (each
        enlarged corner when the halves stay implicit) as one network with
        :func:`yastn.contract_with_unroll`, letting opt_einsum choose the order. Sites it does not cover (not a
        DoublePepsTensor in canonical order with a rank-2 op) fall back to the corner-by-corner
        contraction.  See ``halves_4x4_lhr``.
    halves_checkpoint: bool
        Checkpoint the halves (corners) of either ``halves`` path (PyTorch backend), with
        ``checkpoint_move=False`` (a checkpointed move overrides it). Per contraction: unsliced, the
        whole half (corner) is torch-checkpointed, so autograd keeps only its inputs and outputs and
        recomputes it in the backward; sliced (``halves_slices``), each slice is checkpointed on its
        own; on a slice worker pool (two or more ``slice_devices``), the workers' forward runs without
        autograd and every backward recomputes each worker's share. Without checkpointing (and
        outside a checkpointed move), a pool forward under autograd keeps each worker's graph in the
        worker's memory until the autograd node is released, and every backward of it (e.g. the
        repeated VJPs of the fixed-point backward) runs on that graph.
    halves_slices: int | dict[str, int]
        ``halves='einsum'`` only: contract each half as one network in slices, each slice
        separately; with ``halves_checkpoint`` each slice is checkpointed on its own. The serial path
        and the AD-aware distributed CTM (inside each worker) apply it; the non-AD distributed
        ``iterate_D_`` ignores it, as it ignores ``absorb_slices`` and ``slice_devices``.
        An int n cuts the default leg into n slices: the chi bond joining the half's two corners
        (contracted, so the slices are summed), or, for implicit halves, the outer leg of each
        corner (reassembled). ``{label: n}`` cuts the named legs of the network instead, labels as in
        ``_env_contractions`` (corner suffix 1 / 2 in a half, e.g. ``'y1'``, ``'x1'``, ``'kl1'``).
        0 or 1 = no slicing.
    slice_devices: tuple[str, ...] | None
        With ``halves_slices`` / ``absorb_slices``: devices the slices are spread over (one worker
        process per device, which also runs the slice's backward); ``None`` = the device of the inputs.
        On the AD-aware distributed CTM each worker runs a pool of its own on these devices, named as
        on the worker's node.
    absorb_checkpoint: bool
        Torch-checkpoint the absorption of each move (distributed pool: new T and C;
        serial path: each new edge T, from the projectors, the old edge and the site),
        so autograd keeps only its inputs and outputs and re-contracts it in the
        backward; the projectors and their SVDs keep their graph (PyTorch backend).
        With ``checkpoint_move=False`` (a checkpointed move overrides it), per contraction as for
        ``halves_checkpoint``: unsliced, each new edge; with ``absorb_slices``, each slice; on a
        slice worker pool, the workers' shares.
    absorb: 'einsum' | 'default'
        Contraction of each new edge T from the old edge, the site and the projectors.
        ``'default'`` (default) contracts it pairwise. ``'einsum'`` contracts it as one network with
        :func:`yastn.contract_with_unroll`, letting opt_einsum choose the order (the AD-aware
        distributed CTM: inside each worker; the non-AD ``iterate_D_`` uses the pairwise
        contraction). Sites it does not cover (as for ``halves``) use the pairwise contraction.
    absorb_slices: int | dict[str, int]
        ``absorb='einsum'`` only: contract each new edge T as one network in slices (the AD-aware
        distributed CTM: inside each worker);
        with ``absorb_checkpoint`` each slice is checkpointed on its own. An int n cuts the new
        environment leg into n slices (reassembled); ``{label: n}`` cuts the named legs of the
        network instead (labels as for ``halves_slices``, no corner suffix). 0 or 1 = no slicing.
    devices: tuple[str, ...] | None
        Devices for explicit distributed CTM paths. Ordinary :class:`EnvCTM`
        serial entry points do not dispatch based on this field. Entries are
        stringified and bare ``'cuda'`` becomes ``'cuda:0'``. Each entry is a
        separate worker rank. In the AD pool, ``'cuda:0*2'`` is shorthand
        for two consecutive ``'cuda:0'`` entries. Sharing a GPU
        pays off only with CUDA MPS running on the node (without MPS the processes
        time-slice the GPU and a sweep is slower). Remote workers are named
        ``'host:port/cuda:0'``, see ``_env_ctm_dist_mp_AD.serve_workers``.
    profiling_mode: str | None
        Profiling instrumentation, e.g. ``'NVTX'``.
    parallelism: 'auto' | 'sites' | 'intra_site'
        Scheduling policy for distributed CTM. ``'sites'`` keeps each site's
        projector and directional jobs on one worker. ``'intra_site'`` treats
        projector branches and directions as independent jobs. ``'auto'``
        deals jobs evenly and splits a site's projector branches only where
        that shortens the busiest worker; see ``_assign_jobs`` in
        ``_env_ctm_dist_mp_AD``.
    log_sectors: bool
        Log the environment legs' charge-sector dimensions whenever the
        truncation reallocates them (``CTM SECTORS iter N ...``). Off by
        default. CTM does not converge while that allocation keeps changing,
        so this is the diagnostic for a stalled or jumping ``|delta_C|``.
    verbosity: int
        Diagnostic verbosity.
    """
    # --- sweep control ---
    moves: str = field(default='hv', metadata={
        'help': "moves forming one sweep, e.g. 'hv' or 'lrtb'"})
    method: str = field(default='2x2 corner', metadata={
        'help': "projector construction; contains '2x2', '1x2' or '2x1'"})
    max_sweeps: int = field(default=1, metadata={'help': 'maximal number of sweeps'})
    corner_tol: float | None = field(default=None, metadata={
        'help': 'tolerance on the change of corner singular values'})
    conv_check: Callable | None = field(default=None, metadata={
        'help': 'custom convergence check (not expressible in a config file)'})
    iterator_step: int = field(default=0, metadata={
        'help': 'yield an intermediate result every N sweeps; 0 runs eagerly'})
    # --- projector construction ---
    opts_svd: dict[str, Any] = field(default_factory=dict, metadata={
        'help': 'options forwarded to svd_with_truncation'})
    use_qr: bool = field(default=True, metadata={
        'help': 'intermediate QR while calculating projectors'})
    predict_k_block: bool = field(default=True, metadata={
        'help': "distributed pool: per-pair k_block predicted from the previous "
                "projectors for partial-SVD policies (serial always predicts); False: fixed k_block"})
    cutoff: float = field(default=0.0, metadata={
        'help': 'absolute pseudo-inverse cutoff in projector construction'})
    opts_si: SIOpts | None = field(default=None, metadata={
        'help': 'subspace-iteration options; see SIOpts'})
    # --- execution ---
    checkpoint_move: Literal[False, 'reentrant', 'nonreentrant'] = field(
        default=False, metadata={'help': 'checkpoint each whole move (PyTorch backend); '
                                         'overrides halves_checkpoint and absorb_checkpoint'})
    halves: Literal['einsum', 'default'] = field(default='default', metadata={
        'help': "corners/halves contraction: 'einsum' (contract_with_unroll) or 'default'"})
    halves_checkpoint: bool = field(default=False, metadata={
        'help': "checkpoint the halves of either halves path (serial: each half or slice; "
                "slice pool: recompute the workers' share in the backward, else keep their graphs)"})
    halves_slices: int | dict[str, int] = field(default=0, metadata={
        'help': "einsum halves: number of slices of the corner-corner bond, or {leg label: slices}"})
    slice_devices: tuple[str, ...] | None = field(default=None, metadata={
        'help': "devices the halves/absorb slices are spread over"})
    absorb_checkpoint: bool = field(default=False, metadata={
        'help': "checkpoint the absorption of each move (serial: each edge or slice; "
                "slice pool: recompute the workers' share in the backward, else keep their graphs)"})
    absorb: Literal['einsum', 'default'] = field(default='default', metadata={
        'help': "new-edge contraction: 'einsum' (contract_with_unroll) or 'default'"})
    absorb_slices: int | dict[str, int] = field(default=0, metadata={
        'help': "einsum absorption: number of slices of the new edge leg, or {leg label: slices}"})
    devices: tuple[str, ...] | None = field(default=None, metadata={
        'help': 'devices for the distributed CTM paths'})
    profiling_mode: str | None = field(default=None, metadata={
        'help': "profiling instrumentation, e.g. 'NVTX'"})
    parallelism: Literal['auto', 'sites', 'intra_site'] = field(default='auto', metadata={
        'help': "distributed scheduling: 'auto', 'sites', or 'intra_site'"})
    log_sectors: bool = field(default=False, metadata={
        'help': "log env charge-sector dims whenever the truncation reallocates them"})
    verbosity: int = field(default=0, metadata={'help': 'diagnostic verbosity'})
    def __post_init__(self):
        st = lambda name, value: object.__setattr__(self, name, value)

        # A callable corner_tol used to be the way to plug in a custom check.
        if callable(self.corner_tol):
            if self.conv_check is not None:
                raise YastnError("Pass either a callable corner_tol or conv_check, not both.")
            st('conv_check', self.corner_tol)
            st('corner_tol', None)
        if self.corner_tol is not None and self.corner_tol < 0:
            raise YastnError(f"corner_tol={self.corner_tol} must be non-negative or None.")

        # opts_svd is caller-owned; copy it so no callee can write through.
        opts_svd = dict(self.opts_svd)
        if 'tol' not in opts_svd and 'tol_block' not in opts_svd:
            opts_svd['tol'] = DEFAULT_SVD_TOL
        st('opts_svd', opts_svd)

        if isinstance(self.opts_si, dict):
            st('opts_si', make_si_opts(**self.opts_si))
        elif self.opts_si is not None and not isinstance(self.opts_si, SIOpts):
            raise YastnError(f"opts_si must be a dict or SIOpts, got {type(self.opts_si).__name__}.")

        st('devices', _normalize_devices(self.devices))

        if self.parallelism not in ('auto', 'sites', 'intra_site'):
            raise YastnError(
                f"parallelism={self.parallelism!r} not recognized. Should be "
                "'auto', 'sites', or 'intra_site'.")

        if not self.checkpoint_move:  # normalize 0/None/'' to False
            st('checkpoint_move', False)
        elif self.checkpoint_move not in ('reentrant', 'nonreentrant'):
            raise YastnError(
                f"checkpoint_move={self.checkpoint_move!r} not recognized. "
                "Should be 'reentrant', 'nonreentrant', or False.")
        if self.checkpoint_move:  # the move's checkpoint replaces the inner ones (no double recompute)
            st('halves_checkpoint', False)
            st('absorb_checkpoint', False)

        for name in ('halves', 'absorb'):
            if getattr(self, name) not in ('einsum', 'default'):
                raise YastnError(f"{name}={getattr(self, name)!r} not recognized. Should be 'einsum' or 'default'.")
        for name in ('halves_slices', 'absorb_slices'):  # normalised: 0 = no slicing
            v = getattr(self, name)
            if isinstance(v, dict):
                if not all(isinstance(n, int) and n >= 1 for n in v.values()):
                    raise YastnError(f"{name}={v!r}: slice counts must be positive integers.")
                v = {k: n for k, n in v.items() if n > 1}
            elif not isinstance(v, int) or v < 0:
                raise YastnError(f"{name}={v!r} must be a non-negative int or a dict {{leg label: slices}}.")
            st(name, v if v and v != 1 else 0)
        if self.halves_slices and self.halves != 'einsum':
            raise YastnError("halves_slices needs halves='einsum'.")
        if self.absorb_slices and self.absorb != 'einsum':
            raise YastnError("absorb_slices needs absorb='einsum'.")
        st('slice_devices', _normalize_devices(self.slice_devices) if self.slice_devices else None)
        # The slice pool runs one worker per distinct device (one slice share each); a repeated entry
        # would be merged silently.
        if self.slice_devices and len(set(self.slice_devices)) < len(self.slice_devices):
            raise YastnError(f"slice_devices={self.slice_devices!r} has repeated entries; one worker per device.")

        # Mirror the dispatch in EnvCTM._update_projectors_ exactly, so that no
        # method string accepted by the code is rejected here.
        m = self.method
        if not ('1x2' in m or '2x1' in m or '2x2' in m or m in ('1site', '2site')):
            raise YastnError(
                f"CTM update method={m!r} not recognized. Should contain '1x2' or '2x2'.")

        bad = sorted(set(self.moves) - set(_MOVES))
        if bad or not self.moves:
            raise YastnError(
                f"CTM moves={self.moves!r} not recognized. "
                f"Each move should be one of {', '.join(repr(c) for c in _MOVES)}.")

        if self.max_sweeps < 0 or self.iterator_step < 0:
            raise YastnError("max_sweeps and iterator_step must be non-negative.")

    # ------------------------------------------------------------------
    @property
    def si_enabled(self) -> bool:
        """Whether SI projectors are active for this sweep."""
        return self.opts_si is not None and self.opts_si.enabled

    @property
    def partial_svd(self) -> bool:
        """Whether ``opts_svd['policy']`` is a partial-SVD solver."""
        return self.opts_svd.get('policy', 'fullrank') in PARTIAL_SVD_POLICIES

    def svd_kwargs(self, **overrides) -> dict:
        r"""
        The keyword arguments for :meth:`yastn.linalg.svd_with_truncation`.

        This is the single boundary at which options become SVD arguments.
        Returns a fresh dict every call, so a per-pair prediction such as
        ``svd_kwargs(k_block=...)`` never leaks into the next projector or the
        next sweep.
        """
        kwargs = {k: v for k, v in self.opts_svd.items()
                  if k not in _CTM_ONLY_SVD_KEYS}
        kwargs.setdefault('fix_signs', DEFAULT_FIX_SIGNS)
        # 'verbosity' stays in: linalg.svd reads it to log spectra.
        kwargs.update(overrides)
        return kwargs

    def si_trunc_kwargs(self) -> dict:
        r"""
        The subset of ``opts_svd`` the SI path forwards to ``truncation_mask``.

        Narrower than :meth:`svd_kwargs` by design; see
        ``SI_TRUNCATION_KEYS``.
        """
        return {k: self.opts_svd[k] for k in SI_TRUNCATION_KEYS if k in self.opts_svd}

    def svd_verbosity(self) -> int:
        """``verbosity`` as carried inside ``opts_svd``, falling back to the sweep-level one."""
        return self.opts_svd.get('verbosity', self.verbosity)


@dataclass(frozen=True, kw_only=True)
class FixedPointOpts:
    r"""
    Options of the fixed-point CTM, see :func:`yastn.tn.fpeps.envs.fixed_pt.fp_ctmrg`.

    ``FixedPoint`` reverses the CTM, so the forward settings carry over
    to the backward path by design: ``fp`` is ``fwd`` with selective overrides,
    and the Neumann series in the backward pass takes its iteration budget from
    ``fp.max_sweeps`` and its gradient tolerance from ``fp.corner_tol``.
    The additional configuration specific to fixed point approach is defined here.

    Parameters
    ----------
    fwd: CTMOpts
        Options of the forward CTMRG convergence.
    fp: CTMOpts
        Options of the single gauge-fixing CTM step, and -- through
        ``max_sweeps`` and ``corner_tol`` -- of the Neumann backward loop.
        Built from ``fwd`` with overrides applied.
    neumann_patience: int
        Iterations without improvement before the Neumann series gives up.
        Unlike the budget and tolerance, this has no forward counterpart.
    backward_solver: str
        Linear solver of the backward, ``'gmres'`` (default) or ``'neumann'``.
    gmres_tol: float
        GMRES target relative residual.
    gmres_restart: int
        GMRES Krylov dimension of one restart cycle.
    gmres_max_iter: int
        GMRES budget of vector-Jacobian products. The true residual closing a cycle
        and the final site gradient can add up to two more products.
    gmres_stagnation: float
        Stop GMRES when a restart cycle improves the relative residual by less than
        this fraction, and return the current iterate (default 0.05); 0 disables it.
    gmres_basis_device: str | None
        Device holding the GMRES vectors, e.g. ``'cpu'``; ``None`` keeps them on the
        device of the right-hand side.
    project_env_gauge: bool
        Project the env-gauge directions out of the backward's right-hand side
        (default ``True``).
    devices: tuple[str, ...] | None
        Devices for the distributed fixed-point path. Entries use the same
        normalization as :attr:`CTMOpts.devices`.
    verbosity: int
        Diagnostic verbosity.
    stuck_block, stuck_window, stuck_factor, stuck_min_sweeps, stuck_max_dC
        Stall detector of the forward CTM loop, see
        :meth:`yastn.tn.fpeps.envs.fixed_pt.FixedPoint.get_converged_env`.
    gauge: EnvGauge | None
        Precomputed gauge of the fixed point used in place of the gauge eigen-solves
        (``None``: solve). It is checked after use and solved for if it does not map the
        CTM step onto the fixed point. A runtime object: left out of :func:`to_dict`
        and :func:`argspec`.
    """
    fwd: CTMOpts = field(default_factory=CTMOpts, metadata={
        'help': 'options of the forward CTMRG convergence'})
    fp: CTMOpts = field(default_factory=CTMOpts, metadata={
        'help': 'options of the gauge-fixing CTM step; inherits from fwd'})
    neumann_patience: int = field(default=10, metadata={
        'help': 'Neumann iterations without improvement before giving up'})
    # Backward linear solve (1 - J^T) x = g. 'neumann' sums the series (needs spectral radius < 1);
    # 'gmres' (restarted, on the REAL view: the CTM step is not holomorphic, so the VJP is only
    # R-linear) only needs (1 - J^T) invertible.
    backward_solver: Literal['neumann', 'gmres'] = field(default='gmres', metadata={
        'help': "backward solve: 'gmres' (default) or 'neumann'"})
    gmres_tol: float = field(default=1e-8, metadata={
        'help': 'GMRES relative residual tolerance'})
    gmres_restart: int = field(default=30, metadata={'help': 'GMRES Krylov dimension before restart'})
    gmres_max_iter: int = field(default=200, metadata={
        'help': 'GMRES VJP budget, plus up to two VJPs for the true residual and final site gradient'})
    gmres_stagnation: float = field(default=0.05, metadata={
        'help': 'stop GMRES when a restart cycle improves the relative residual by less than this '
                'fraction (e.g. 0.05 = 5%) and return the current iterate; 0 disables it'})
    gmres_basis_device: str | None = field(default=None, metadata={
        'help': "device holding the GMRES vectors (Krylov basis, right-hand side, residual, solution), e.g. "
                "'cpu' for host memory; only the vector entering a VJP and its result visit the device of the "
                "right-hand side. None keeps them there"})
    project_env_gauge: bool = field(default=True, metadata={
        'help': 'project the backward right-hand side (env cotangent) onto the complement of the '
                'unitary env-bond gauge directions before the fixed-point solve'})
    devices: tuple[str, ...] | None = field(default=None, metadata={
        'help': 'devices for the distributed fixed-point path'})
    verbosity: int = field(default=0, metadata={'help': 'diagnostic verbosity'})
    # Forward-CTM block-min stagnation early-stop. The logic lives in
    # FixedPoint.get_converged_env; without these fields fp_ctmrg had no way to
    # reach it, so the detector was unreachable (stuck_block defaulted to 0 =
    # off) even though its keyword arguments were still implemented.
    stuck_block: int = field(default=0, metadata={
        'help': 'sweeps per block for the stuck detector; 0 disables it'})
    stuck_window: int = field(default=3, metadata={
        'help': 'how many blocks back the block minimum is compared against'})
    stuck_factor: float = field(default=2.0, metadata={
        'help': 'improvement factor the block minimum must beat'})
    stuck_min_sweeps: int = field(default=60, metadata={
        'help': 'sweeps before the stuck detector may fire'})
    stuck_max_dC: float = field(default=0.0, metadata={
        'help': 'stagnation counts only while the block-min |delta_C| is above this (0 = always)'})
    gauge: object = field(default=None, metadata={
        'help': 'precomputed EnvGauge used by the gauge fixing in place of its eigen-solves (None: solve)',
        'runtime': True})

    @property
    def stuck_kwargs(self) -> dict:
        """The stuck-detector keyword arguments of ``get_converged_env``."""
        return {'stuck_block': self.stuck_block, 'stuck_window': self.stuck_window,
                'stuck_factor': self.stuck_factor,
                'stuck_min_sweeps': self.stuck_min_sweeps, 'stuck_max_dC': self.stuck_max_dC}

    def __post_init__(self):
        for name in ('fwd', 'fp'):
            value = getattr(self, name)
            if isinstance(value, dict):
                object.__setattr__(self, name, make_ctm_opts(**value))  # pylint: disable=not-a-mapping
            elif not isinstance(value, CTMOpts):
                raise YastnError(
                    f"FixedPointOpts.{name} must be a dict or CTMOpts, "
                    f"got {type(value).__name__}.")
        object.__setattr__(self, 'devices', _normalize_devices(self.devices))
        if self.neumann_patience < 0:
            raise YastnError("neumann_patience must be non-negative.")
        if self.backward_solver not in ('neumann', 'gmres'):
            raise YastnError(f"backward_solver must be 'neumann' or 'gmres', got {self.backward_solver!r}.")
        for name in ('gmres_restart', 'gmres_max_iter'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise YastnError(f"{name} must be a positive integer, got {value!r}.")
        for name in ('gmres_tol', 'gmres_stagnation'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise YastnError(f"{name} must be a finite real number, got {value!r}.")
        if self.gmres_tol <= 0:
            raise YastnError(f"gmres_tol must be positive, got {self.gmres_tol!r}.")
        if not 0.0 <= self.gmres_stagnation < 1.0:
            raise YastnError(f"gmres_stagnation must be in [0, 1), got {self.gmres_stagnation!r}.")
        if not isinstance(self.project_env_gauge, bool):
            raise YastnError(f"project_env_gauge must be a boolean, got {self.project_env_gauge!r}.")

    # ------------------------------------------------------------------
    @property
    def neumann_max_iter(self) -> int:
        """Neumann iteration budget, carried over from the FP step's sweep budget."""
        return self.fp.max_sweeps

    @property
    def neumann_tol(self) -> float:
        """Neumann gradient tolerance, carried over from the FP step's corner tolerance."""
        return self.fp.corner_tol

    @classmethod
    def from_legacy_dicts(cls, ctm_opts_fwd=None, ctm_opts_fp=None, devices=None):
        r"""
        Build from the ``ctm_opts_fwd`` / ``ctm_opts_fp`` dicts of ``fp_ctmrg``.

        Reproduces the historical derivation exactly: ``fp`` starts as a copy of
        ``fwd`` and is then overridden selectively, with ``opts_svd`` merged key
        by key rather than replaced.

        ``neumann_patience`` and the backward-solver options are lifted out of
        either dict (``ctm_opts_fp`` wins) before the rest is handed to
        :func:`make_ctm_opts`. Unknown keys, including the former
        ``fp_devices``, are rejected.
        """
        fwd_kwargs = dict(ctm_opts_fwd) if ctm_opts_fwd else {}
        fp_kwargs = dict(ctm_opts_fp) if ctm_opts_fp else {}

        # Not CTM options: make_ctm_opts would reject them.
        patience = fp_kwargs.pop('neumann_patience',
                                 fwd_kwargs.pop('neumann_patience', 10))
        solver = {}
        for k in ('backward_solver', 'gmres_tol', 'gmres_restart', 'gmres_max_iter',
                  'gmres_stagnation', 'gmres_basis_device', 'project_env_gauge'):
            for kw in (fwd_kwargs, fp_kwargs):   # fp last: it wins
                if k in kw:
                    solver[k] = kw.pop(k)

        # Forward-CTM stuck detector: get_converged_env keyword arguments, not CTM
        # options. Taken from fwd (that is the only loop they act on); a copy in fp
        # is accepted and ignored so an inherited dict does not raise.
        stuck = {}
        for _k, _d in (('stuck_block', 0), ('stuck_window', 3),
                       ('stuck_factor', 2.0), ('stuck_min_sweeps', 60), ('stuck_max_dC', 0.0)):
            _v = fwd_kwargs.pop(_k, _d)
            fp_kwargs.pop(_k, None)
            stuck[_k] = _v

        # The diagnostic verbosity of the backward pass came from ctm_opts_fp
        # alone, defaulting to 0 -- it did NOT inherit fwd's. Keep that: it is
        # distinct from fp.verbosity, which is the merged CTM-level setting.
        verbosity = fp_kwargs.get('verbosity', 0)

        fwd = make_ctm_opts(**fwd_kwargs)
        fp = make_ctm_opts(fwd, **fp_kwargs)  # inherit everything, override selectively
        return cls(fwd=fwd, fp=fp, devices=devices,
                   neumann_patience=patience, verbosity=verbosity, **stuck, **solver)


# ----------------------------------------------------------------------
# factories
# ----------------------------------------------------------------------

def _resolve(kwargs, aliases, allowed, what):
    """Apply the alias table, then reject anything not in ``allowed``."""
    out = {}
    for name, value in kwargs.items():
        canonical = aliases.get(name, name)
        if canonical not in allowed:
            raise _unknown(name, allowed, what)
        if canonical in out:
            raise YastnError(
                f"{what} {name!r} duplicates {canonical!r}; pass only one.")
        out[canonical] = value
    return out


def make_si_opts(base: SIOpts | None = None, **kwargs) -> SIOpts:
    r"""
    Build :class:`SIOpts`, accepting the legacy key spellings.

    Unknown keys raise :class:`YastnError` rather than being silently dropped.
    """
    allowed = {f.name for f in fields(SIOpts)}
    resolved = _resolve(kwargs, _SI_ALIASES, allowed, 'SI option')
    if base is None:
        return SIOpts(**resolved)
    if not isinstance(base, SIOpts):
        raise YastnError(f"base must be SIOpts or None, got {type(base).__name__}.")
    return replace(base, **resolved) if resolved else base


def make_ctm_opts(base: CTMOpts | None = None, **kwargs) -> CTMOpts:
    r"""
    Build :class:`CTMOpts` from loose keyword arguments.

    This is the single entry point through which every calling convention
    funnels -- a direct keyword call, :func:`from_dict` for a configuration
    file, and :func:`override` for command-line layering -- so the unknown-key
    error cannot be bypassed.

    ``base`` supplies the starting values; anything passed as a keyword
    overrides it. ``iterator=True`` is accepted as the historical spelling of
    ``iterator_step=1``, and ``opts_svd_ctm`` as that of ``opts_svd``.

    Parameters
    ----------
    base: CTMOpts | None
        Options to derive from. ``None`` starts from the defaults.

    Example
    -------

    ::

        opts = make_ctm_opts(opts_svd={'D_total': 64}, max_sweeps=200,
                             corner_tol=1e-8, use_qr=False)
        tighter = make_ctm_opts(opts, corner_tol=1e-10)
    """
    if base is not None and not isinstance(base, CTMOpts):
        raise YastnError(f"base must be CTMOpts or None, got {type(base).__name__}.")

    # None uniformly means "not supplied", so a public signature can forward all
    # of its defaults without clobbering `base`. To clear a field, use override().
    kwargs = {k: v for k, v in kwargs.items() if v is not None}

    # 'iterator' is a bool spelling of iterator_step.
    if 'iterator' in kwargs:
        iterator = kwargs.pop('iterator')
        if 'iterator_step' not in kwargs:
            kwargs['iterator_step'] = int(iterator)

    allowed = {f.name for f in fields(CTMOpts)}
    resolved = _resolve(kwargs, _CTM_ALIASES, allowed, 'CTM option')

    # Nested bundles are merged into the base's rather than replacing them, so
    # make_ctm_opts(base, opts_si={'niter': 3}) keeps the rest of base's SIOpts
    # and make_ctm_opts(base, opts_svd={'policy': ...}) keeps base's truncation.
    # This is what the fixed-point layer's fp-derived-from-fwd merge needs, and
    # it is the same rule for both bundles.
    if isinstance(resolved.get('opts_si'), dict):
        current = base.opts_si if base is not None else None
        resolved['opts_si'] = make_si_opts(current, **resolved['opts_si'])

    if base is not None and isinstance(resolved.get('opts_svd'), dict):
        resolved['opts_svd'] = {**base.opts_svd, **resolved['opts_svd']}

    if base is None:
        return CTMOpts(**resolved)
    return replace(base, **resolved) if resolved else base


def make_fixed_point_opts(base: FixedPointOpts | None = None, **kwargs) -> FixedPointOpts:
    r"""
    Build :class:`FixedPointOpts`. ``fwd`` and ``fp`` accept plain dicts.
    """
    if base is not None and not isinstance(base, FixedPointOpts):
        raise YastnError(f"base must be FixedPointOpts or None, got {type(base).__name__}.")
    allowed = {f.name for f in fields(FixedPointOpts)}
    resolved = _resolve(kwargs, {}, allowed, 'fixed-point option')
    for name in ('fwd', 'fp'):
        if isinstance(resolved.get(name), dict):
            current = getattr(base, name) if base is not None else None
            resolved[name] = make_ctm_opts(current, **resolved[name])
    if base is None:
        return FixedPointOpts(**resolved)
    return replace(base, **resolved) if resolved else base


# ----------------------------------------------------------------------
# configuration-file and CLI helpers
# ----------------------------------------------------------------------

_FACTORIES = {SIOpts: make_si_opts, CTMOpts: make_ctm_opts,
              FixedPointOpts: make_fixed_point_opts}


def to_dict(opts) -> dict:
    r"""
    Nested plain-dict representation, ready for YAML/JSON.

    Note that a callable option has no serializable form: ``conv_check``, and
    ``mask_f`` inside ``opts_svd``, come out as the objects themselves. They
    round-trip in memory but not through a file, and :func:`from_dict` cannot
    set them -- code must. Runtime objects (``FixedPointOpts.gauge``) are left out.
    """
    if not is_dataclass(opts):
        raise YastnError(f"to_dict expects an options dataclass, got {type(opts).__name__}.")
    out = {}
    for f in fields(opts):
        if f.metadata.get('runtime'):
            continue
        value = getattr(opts, f.name)
        if is_dataclass(value):
            out[f.name] = to_dict(value)
        elif isinstance(value, dict):
            out[f.name] = dict(value)
        elif isinstance(value, tuple):
            out[f.name] = list(value)
        else:
            out[f.name] = value
    return out


def from_dict(cls, d: dict):
    r"""
    Build an options object of type ``cls`` from a nested plain dict.

    The inverse of :func:`to_dict`, and the entry point for a configuration
    file. Validates through the same factory as every other path, so an
    unknown key in the file is an error rather than a silent no-op.
    """
    factory = _FACTORIES.get(cls)
    if factory is None:
        raise YastnError(
            f"from_dict expects one of {', '.join(c.__name__ for c in _FACTORIES)}, "
            f"got {getattr(cls, '__name__', cls)!r}.")
    if not isinstance(d, dict):
        raise YastnError(f"from_dict expects a dict, got {type(d).__name__}.")
    return factory(**d)


def override(opts, overrides: dict):
    r"""
    Layer dotted-path overrides on top of ``opts``, returning a new object.

    The command-line half of the configuration story: a config file builds the
    base with :func:`from_dict`, then flags layered on top override individual
    leaves.

    ::

        opts = override(opts, {'max_sweeps': 200, 'opts_svd.D_total': 64,
                               'opts_si.niter': 3})

    A path may address a dataclass field, a nested dataclass field, or a key
    inside ``opts_svd``. Each layer is validated.
    """
    if not overrides:
        return opts
    tree = {}
    for dotted, value in overrides.items():
        parts = str(dotted).split('.')
        if not all(parts):
            raise YastnError(f"Malformed override path {dotted!r}.")
        node = tree
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise YastnError(f"Override path {dotted!r} conflicts with another override.")
        if parts[-1] in node and isinstance(node[parts[-1]], dict):
            raise YastnError(f"Override path {dotted!r} conflicts with another override.")
        node[parts[-1]] = value
    return _apply_overrides(opts, tree)


def _apply_overrides(obj, tree):
    if is_dataclass(obj):
        aliases = _SI_ALIASES if isinstance(obj, SIOpts) else _CTM_ALIASES
        allowed = {f.name for f in fields(obj)}
        changes = {}
        for name, value in tree.items():
            canonical = aliases.get(name, name)
            if canonical not in allowed:
                raise _unknown(name, allowed, f'{type(obj).__name__} option')
            current = getattr(obj, canonical)
            if isinstance(value, dict) and (is_dataclass(current) or isinstance(current, dict)):
                changes[canonical] = _apply_overrides(current, value)
            elif isinstance(value, dict) and current is None:
                changes[canonical] = value  # e.g. opts_si.* on a bare CTMOpts
            else:
                changes[canonical] = value
        # replace() re-runs __post_init__, so every override layer is validated
        # and normalized exactly like a fresh construction. Unlike the factory it
        # does not drop None, so an override can deliberately clear a field.
        return replace(obj, **changes)
    if isinstance(obj, dict):
        out = dict(obj)
        for name, value in tree.items():
            current = out.get(name)
            out[name] = (_apply_overrides(current, value)
                         if isinstance(value, dict) and isinstance(current, (dict,))
                         else value)
        return out
    raise YastnError(f"Cannot apply overrides to a {type(obj).__name__}.")


def argspec(cls, prefix: str = ''):
    r"""
    Yield ``(dotted_name, type, default, help, choices)`` for every option.

    Lets a downstream application generate its command-line flags from the
    schema, so adding a CTM option never means editing that CLI. ``choices``
    is derived from the ``Literal`` annotations, and ``help`` from each
    field's ``metadata['help']``.

    ::

        for name, typ, default, help_, choices in argspec(CTMOpts):
            parser.add_argument(f'--{name}', default=default, help=help_,
                                **({'choices': choices} if choices else {}))
    """
    if not (isinstance(cls, type) and is_dataclass(cls)):
        raise YastnError(f"argspec expects an options dataclass, got {cls!r}.")
    hints = get_type_hints(cls)
    for f in fields(cls):
        if f.metadata.get('runtime'):
            continue
        hint = hints[f.name]
        name = f'{prefix}{f.name}'
        nested = next((a for a in (get_args(hint) or (hint,))
                       if isinstance(a, type) and is_dataclass(a)), None)
        if nested is not None:
            yield from argspec(nested, prefix=f'{name}.')
            continue
        choices = None
        for candidate in (hint, *get_args(hint)):
            if get_origin(candidate) is Literal:
                choices = get_args(candidate)
                break
        if f.default is not MISSING:
            default = f.default
        elif f.default_factory is not MISSING:
            default = f.default_factory()
        else:
            default = None
        yield name, hint, default, f.metadata.get('help', ''), choices
