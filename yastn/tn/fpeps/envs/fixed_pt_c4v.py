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
import logging
import time

import torch
from dataclasses import replace

from ._ctm_opts import CTMOpts, FixedPointOpts
from ._env_ctm import corner_spectra_summary
from ._env_ctm_c4v import EnvCTM_c4v
from .fixed_pt import fast_env_T_gauge_multi_sites, NoFixedPointError, _concat_data, _assemble_dict_from_1d, extract_phase, _layout
from .rdm import *
from .._geometry import Lattice
from ....tensor import tensordot
from ...._split_combine_dict import split_data_and_meta, combine_data_and_meta

log = logging.getLogger("FixedPoint_c4v")


def env_raw_data_c4v(env):
    '''
    Combine all env_c4v raw tensors into a 1d tensor.
    '''
    data_list = []
    slice_list = []
    numel = 0
    for site in env.sites():
        for dirn in ["tl", "t"]:
            data_list.append(getattr(env[site], dirn)._data)
            slice_list.append((numel, len(data_list[-1])))
            numel += len(data_list[-1])

    return torch.cat(data_list), slice_list

def _apply_gauge_c4v(env, sigma, T_phase, C_phase):
    """Gauge-fix the single site of ``env`` in place: sigma on both env bonds of T and C (sigma^dagger on
    the first leg), then one U(1) phase each for T and C."""
    sigma_p = sigma.flip_signature()  # flip signatures but keep the same charge sectors
    site = env.sites()[0]
    fixed_t = tensordot(tensordot(sigma, env[site].t, axes=(0, 0), conj=(1, 0)), sigma_p, axes=(2, 0))
    fixed_t._data = fixed_t._data * torch.exp(1j*T_phase).to(fixed_t._data.dtype)
    setattr(env[site], "t", fixed_t)
    fixed_C = tensordot(tensordot(sigma_p, env[site].tl, axes=(0, 0), conj=(1, 0)), sigma, axes=(1, 0))
    fixed_C._data = fixed_C._data * torch.exp(1j*C_phase).to(fixed_C._data.dtype)
    setattr(env[site], "tl", fixed_C)


def find_gauge_c4v(env_old, env, verbose=False):
    r"""
    Find the gauge transformation matrix sigma that connects env and env_old.
    T: environment tensor for A; T': environment tensor for B
    #   --[leg1]--T_new-----T_new^'--[leg2]--sigma--- == ---sigma--[leg3]---T_old---T_old^' ---[leg4]---
    #               |          |                                              |         |
    #               A          B                                              A         B
    Args:
        env_old (EnvCTM_c4v): CTM_c4v environment
        env (EnvCTM_c4v): CTM_c4v environment after a single CTMRG step

    Returns:
        tuple(Tensor, Tensor, Tensor) | None: gauge transformation matrix sigma and the phases
        T_phase, C_phase of T and C; None if no gauge (zero mode) is found.
    """
    site = env.sites()[0]
    T_olds, T_news = [env_old[site].t, env_old[site].t.flip_signature()], [env[site].t, env[site].t.flip_signature()]
    zero_modes = fast_env_T_gauge_multi_sites(env.psi.config, T_olds, T_news)
    if len(zero_modes) == 0:
        return None

    site = env.sites()[0]
    sigma = zero_modes[0]
    sigma._data.detach_()

    # Note: The sigma matrix for T_new^' can be obtained by flipping signatures of sigma matrix
    site = env.sites()[0]
    sigma_p = sigma.flip_signature() # flip signatures but keep the same charge sectors
    fixed_t = tensordot(
        tensordot(sigma, env[site].t, axes=(0, 0), conj=(1, 0)), sigma_p, axes=(2, 0),
    )
    T_old = env_old[site].t

    v1, v2 = T_old._data, fixed_t._data
    T_phase = extract_phase(v1, v2)
    if verbose:
        fixed_t._data = fixed_t._data * torch.exp(1j*T_phase).to(fixed_t._data.dtype)
        print("T diff:", (fixed_t - T_old).norm() / T_old.norm())

    fixed_C = tensordot(
        tensordot(sigma_p, env[site].tl, axes=(0, 0), conj=(1, 0)),
        sigma,
        axes=(1, 0),
    )
    C_old = env_old[site].tl
    v1, v2 = C_old._data, fixed_C._data
    C_phase = extract_phase(v1, v2)
    if verbose:
        fixed_C._data = fixed_C._data * torch.exp(1j*C_phase).to(fixed_C._data.dtype)
        print("C diff:", (fixed_C - C_old).norm() / C_old.norm())

    return sigma, T_phase, C_phase

def fp_ctmrg_c4v(env: EnvCTM_c4v,
            ctm_opts_fwd: dict | None = None,
            ctm_opts_fp: dict | None = None, *,
            opts: FixedPointOpts | None = None):
    r"""
    Compute the fixed-point environment for the given state using CTMRG.
    The forward runs CTMRG until convergence. The backward performs one more CTM step at the fixed point,
    finds the gauge transformation under which that step reproduces the environment element-wise, and
    differentiates through the gauge-fixed step.
    Enables backward differentiation through the fixed-point iteration to compute the gradients of the environment tensors 
    with respect to the state parameters, via `Neumann series expansion
    <https://en.wikipedia.org/wiki/Neumann_series>`_ of the fixed-point iteration.

    Parameters
    ----------
    env: EnvCTM_c4v
        C4v-symmetric CTM environment.

    ctm_opts_fwd: dict | None
        Options for the forward CTMRG convergence.
        See :class:`yastn.tn.fpeps.envs.CTMOpts` for the accepted keys.

    ctm_opts_fp: dict | None
        Overrides for the fixed-point CTM step of the backward, applied on top of
        ``ctm_opts_fwd`` which it otherwise inherits -- including ``max_sweeps``
        and ``corner_tol``, which the Neumann backward loop then uses as its
        budget and tolerance.

    opts: FixedPointOpts | None
        The two option dicts above, pre-resolved.

    Returns
    -------
    EnvCTM_c4v
        Environment at the fixed point.
    """
    if opts is None:
        opts = FixedPointOpts.from_legacy_dicts(ctm_opts_fwd, ctm_opts_fp)
    # Order leaves by site2index to match the backward's dA order (see the detailed
    # note in fixed_pt.py:fp_ctmrg). C4v is single-unique-site so this is an identity
    # here, but it keeps the apply-input / returned-gradient layout invariant explicit.
    ket = env.psi.ket
    raw_peps_params= tuple( ket[s]._data for s in sorted(ket.sites(), key=ket.site2index) )
    env_converged, env_t_meta, env_slices, env_1d = FixedPoint_c4v.apply(env, opts, *raw_peps_params)
    env_t_dict = _assemble_dict_from_1d(env_t_meta, env_1d, env_slices)
    env_converged.env = Lattice.from_dict(env_t_dict)
    return env_converged


class FixedPoint_c4v(torch.autograd.Function):
    ctm_log, t_ctm, t_check, ctm_info = None, None, None, None
    step_env_meta = None

    @staticmethod
    def compute_rdms(env):
        rdms = []
        start = time.time()
        for site in env.sites():
            rdms.append(rdm1x1(site, env.psi.ket, env)[0])
            rdms.append(rdm1x2(site, env.psi.ket, env)[0])
            rdms.append(rdm2x1(site, env.psi.ket, env)[0])
            rdms.append(rdm2x1(site, env.psi.ket, env)[0])
            rdms.append(rdm2x2_diagonal(site, env.psi.ket, env)[0])
            rdms.append(rdm2x2_anti_diagonal(site, env.psi.ket, env)[0])
            rdms.append(rdm2x2(site, env.psi.ket, env)[0])
        end = time.time()
        print(f"rdm calculations take {end-start:.1f}s")
        return rdms

    @staticmethod
    def fixed_point_iter(sigma, T_phase, C_phase, opts, env_dict, env_meta, env_slices, psi_meta, env_data, psi_data):
        env_t_dict = _assemble_dict_from_1d(env_meta, env_data, env_slices)
        psi_dict = combine_data_and_meta(psi_data, psi_meta)
        env_dict['env'], env_dict['psi'] = env_t_dict, psi_dict
        env_in = EnvCTM_c4v.from_dict(env_dict)

        env_in.update_(opts=opts.fp)
        if sigma is not None:  # FixedPoint_c4v.backward passes None and solves the step's gauge itself
            _apply_gauge_c4v(env_in, sigma, T_phase, C_phase)
        # The step's own block structure: the backward checks it against the fixed point's.
        env_t_data, FixedPoint_c4v.step_env_meta = split_data_and_meta(env_in.to_dict(level=0)['env'])
        return (_concat_data(env_t_data)[0], )

    def get_converged_env(env, opts: CTMOpts):
        r"""
        Run forward CTMRG to convergence.

        Deliberately separate from :meth:`FixedPoint.get_converged_env`: the c4v
        fixed point is its own algorithm, and detaches before measuring the
        corner spectra.
        """
        t_ctm, t_check = 0.0, 0.0
        converged, conv_history, max_dsv = False, [], None
        check = opts.conv_check if opts.conv_check is not None else opts.corner_tol

        # The inner iterator runs without a convergence test of its own; the
        # test happens below, so that conv_history reaches the caller.
        ctm_itr = env.ctmrg_(opts=replace(opts, corner_tol=None, conv_check=None,
                                          iterator_step=1))

        sweep = 0
        for sweep in range(opts.max_sweeps):
            t0 = time.perf_counter()
            next(ctm_itr)
            t1 = time.perf_counter()
            t_ctm += t1 - t0

            t2 = time.perf_counter()
            converged, max_dsv, conv_history = env.detach().ctm_conv_corner_spec(conv_history, check)
            t_check += time.perf_counter() - t2
            if opts.verbosity > 2:
                log.log(logging.INFO, f"CTM iter {len(conv_history)} |delta_C| {max_dsv} t {t1-t0} [s]")

            if converged:
                break

        # One report for either outcome, with the spectrum of the final corner. The history
        # holds the spectra unless a callable conv_check replaced the corner-spectrum test.
        last = conv_history[-1] if conv_history and isinstance(conv_history[-1], dict) else None
        corner_sv = last if last is not None else env.detach().calculate_corner_svd()
        max_dsv = last['max_dsv'] if last is not None else max_dsv
        info = dict(sweeps=sweep+1 if opts.max_sweeps > 0 else 0, max_sweeps=opts.max_sweeps,
                    t_ctm=t_ctm, t_check=t_check, max_dsv=float('nan') if max_dsv is None else max_dsv,
                    corner_tol=opts.corner_tol, corner_spectra=corner_spectra_summary(corner_sv))
        FixedPoint_c4v.ctm_info = info
        log.info(f"CTM {'converged' if converged else 'not converged'}: sweeps {info['sweeps']}/{opts.max_sweeps},"
                 + f" t_ctm {t_ctm:.1f} [s], t_check {t_check:.1f} [s],"
                 + f" max_dsv {info['max_dsv']:.1e} {'<' if converged else '>'} tol {opts.corner_tol}"
                 + f" | {info['corner_spectra']}"
                 + f" | history {[r['max_dsv'] for r in conv_history if isinstance(r, dict)]}.")

        return env, converged, conv_history, t_ctm, t_check

    @staticmethod
    def forward(ctx, env: EnvCTM_c4v, opts: FixedPointOpts, *state_params):
        r"""
        Compute the fixed-point environment for the given state using CTMRG.
        Run CTMRG until convergence; the backward solves the gauge of the fixed-point step.

        Args:
            env (EnvCTM_c4v): Current environment to converge.
            opts (FixedPointOpts): resolved options. ``opts.fwd`` drives the forward
                convergence; ``opts.fp`` -- which inherits from it -- drives the
                fixed-point step of the backward and its Neumann budget.
            state_params (Sequence[Tensor]): tensors of underlying Peps state

        Returns:
            EnvCTM_c4v: Environment at fixed point.
            Sequence[Tensor]: raw environment data for the backward pass.
        """

        ctm_env_out, converged, *FixedPoint_c4v.ctm_log, FixedPoint_c4v.t_ctm, FixedPoint_c4v.t_check = FixedPoint_c4v.get_converged_env(
            env, opts.fwd,
        )
        if not converged:
            # get_converged_env has logged the progress and the corner spectrum; the message
            # carries the progress to the caller's handlers, ctm_info all of it
            info = FixedPoint_c4v.ctm_info
            err = NoFixedPointError(code=1, message="No fixed point found: CTM forward does not converge!"
                                    + f" sweeps {info['sweeps']}/{info['max_sweeps']}, t_ctm {info['t_ctm']:.1f} [s],"
                                    + f" max_dsv {info['max_dsv']:.1e} > tol {info['corner_tol']}")
            err.ctm_info = info
            raise err

        # The gauge of the fixed-point step is solved in the backward, from the same evaluation of the step
        # that it differentiates (a gauge from another evaluation can differ by a discrete choice, e.g. the
        # phase of a singular vector, and break the gradient).
        ctx.verbosity = opts.verbosity
        # torch.func transforms reject torch_cutensor's ops (torch.library custom ops), so the
        # backward differentiates the fixed-point step with torch.autograd.grad on that backend
        ctx.force_autograd = env.config.backend.BACKEND_ID == "torch_cutensor"
        env_dict = ctm_env_out.to_dict(level=0)
        env_data, env_meta = split_data_and_meta(env_dict)
        ctx.save_for_backward(*env_data)
        ctx.env_meta = env_meta
        ctx.opts = opts

        env_t_data, env_t_meta = split_data_and_meta(env_dict['env'])
        env_1d, env_slices = _concat_data(env_t_data)

        return ctm_env_out, env_t_meta, env_slices, env_1d

    @staticmethod
    def backward(ctx, none0, none1, none2, *grad_env):
        t0_backward = time.perf_counter()
        grads = grad_env

        env_dict = combine_data_and_meta(ctx.saved_tensors, ctx.env_meta)
        _env_data, _env_meta = split_data_and_meta(env_dict['env'])
        _env_ts, _env_slices = _concat_data(_env_data)
        _psi_data, _psi_meta = split_data_and_meta(env_dict['psi'])

        def env_of(data1d):
            return EnvCTM_c4v.from_dict({**env_dict, 'env': _assemble_dict_from_1d(_env_meta, data1d, _env_slices)})

        def step(x, y):
            return FixedPoint_c4v.fixed_point_iter(None, None, None, ctx.opts, env_dict, _env_meta, _env_slices, _psi_meta, x, y)

        # One CTM step at the fixed point under autograd; its gauge is solved from this same evaluation.
        with torch.enable_grad():
            if ctx.force_autograd:
                _env_ts_g = _env_ts.detach().requires_grad_(True)
                _psi_data_g = tuple(p.detach().requires_grad_(True) for p in _psi_data)
                out_raw, = step(_env_ts_g, _psi_data_g)
            else:
                (out_raw,), df_vjp = torch.func.vjp(step, _env_ts, _psi_data)
            if _layout(FixedPoint_c4v.step_env_meta) != _layout(_env_meta):
                raise NoFixedPointError(code=1, message="No fixed point found: the symmetry sectors (block "
                                                        "structure) of the environment change in the fixed-point CTM step!")
            gauge = find_gauge_c4v(env_of(_env_ts.detach()), env_of(out_raw.detach()))
            if gauge is None:
                raise NoFixedPointError(code=1, message="No fixed point found: fail to find the gauge matrix!")
            sigma, T_phase, C_phase = gauge

            def gauge_fix(x):
                env = env_of(x)
                _apply_gauge_c4v(env, sigma, T_phase, C_phase)
                return _concat_data(split_data_and_meta(env.to_dict(level=0)['env'])[0])[0]

            with torch.no_grad():
                res0 = float((gauge_fix(out_raw.detach()) - _env_ts).norm() / _env_ts.norm())
            log.info(f"Fixed_pt_c4v: gauge-fixed step reproduces the fixed point to {res0:.3e} (relative)")

            if ctx.force_autograd:
                _out_t = gauge_fix(out_raw)

                def dfdCA_vjp(x):
                    # Both leaf sets share one graph traversal per cotangent.
                    # Retain the graph for subsequent Neumann iterations.
                    g, = x
                    res = torch.autograd.grad(
                        _out_t, (_env_ts_g,) + _psi_data_g,
                        grad_outputs=g, retain_graph=True, allow_unused=True)
                    dC = res[0] if res[0] is not None else torch.zeros_like(_env_ts_g)
                    dA = tuple(r if r is not None else torch.zeros_like(t)
                               for r, t in zip(res[1:], _psi_data_g))
                    return (dC,), dA
            else:
                _, gauge_fix_vjp = torch.func.vjp(gauge_fix, out_raw.detach())  # linear: sigma and phases are constants

                def dfdCA_vjp(x):
                    dC, dA = df_vjp((gauge_fix_vjp(x[0])[0],))
                    return (dC,), dA

        # As in the generic fixed-point backward, apply both Jacobians to the
        # same Neumann term and accumulate the PEPS-space result directly:
        # S = sum_k (df/dA)^T (df/dC)^(T k) v. No final A-only VJP is needed.
        # Convergence uses the full increment of S, not the C-space cotangent.
        # Keep the estimate with the smallest increment if improvement stalls.
        # Budget and tolerance are inherited from the FP CTM-step options.
        neumann_max_iter, neumann_tol = ctx.opts.fp.max_sweeps, ctx.opts.fp.corner_tol
        patience = ctx.opts.neumann_patience
        best_grad_diff = float('inf')
        best_S = None
        S = None
        prev_grad_tmp = None
        stall = 0
        step, grad_diff, reason = -1, float('nan'), "budget exhausted"
        for step in range(neumann_max_iter):
            nxt, dA_term = dfdCA_vjp(grads)
            S = dA_term if S is None else tuple(a + b for a, b in zip(S, dA_term))
            if best_S is None:
                best_S = S
            grads = nxt

            grad_tmp = torch.cat(S)
            if prev_grad_tmp is not None:
                grad_diff = torch.norm(grad_tmp - prev_grad_tmp).item()
                if grad_diff < neumann_tol:
                    best_grad_diff, best_S = grad_diff, S
                    reason = "converged (|dS| < tol)"
                    break
                if grad_diff < best_grad_diff:
                    best_grad_diff, best_S, stall = grad_diff, S, 0
                else:
                    stall += 1
                    if stall >= patience:
                        reason = f"stalled ({patience} steps without improvement)"
                        break
            prev_grad_tmp = grad_tmp

        # One summary for every exit. |dS| is the increment of the env-mediated part of the
        # gradient; |S| the norms of the returned estimate, i.e. the one with the best |dS|.
        S_best = torch.cat(best_S)
        log.info(f"Fixed_pt_c4v backward: {reason}, steps {step+1}/{neumann_max_iter},"
                 + f" last |dS| {grad_diff:.1e}, best |dS| {best_grad_diff:.1e}, tol {neumann_tol},"
                 + f" |S|_2 {S_best.norm().item():.2e}, |S|_inf {S_best.abs().max().item():.2e},"
                 + f" t {time.perf_counter()-t0_backward:.1f} [s]")

        dA = best_S
        # one grad per forward input: (env, opts, *state_params)
        return None, None, *dA
