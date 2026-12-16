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
""" Test for AD of environments of selected states with complex values"""
import os
import json
import pytest
import yastn
import yastn.tn.fpeps as fpeps
from yastn.tn.fpeps.envs.rdm import rdm1x1


import numpy as np
import warnings
try:
    from yastn.tn.fpeps.envs.fixed_pt import fp_ctmrg, NoFixedPointError
except ImportError:
    warnings.warn("This test requires torch")

@pytest.fixture
def additional_imports(config_kwargs):
    if config_kwargs["backend"] != "torch":
        pytest.skip("torch backend is required")
        return config_kwargs, None, None
    else:
        import torch
        from torch.autograd import gradcheck
    return config_kwargs, torch, gradcheck



def cost_function_f(additional_imports, yastn_cfg, g, A, elems, slices : dict[tuple[int],tuple[slice,slice]], max_sweeps, ctm_init='dl', fix_signs=False,
                    truncate_multiplets_mode='truncate', checkpoint_move=False):
    # For each on-site tensor, corresponding element in slices is a pair,
    # where first entry specified slice in elems 1D-array while second entry specifies slice in target on-site tensor
    #
    tensors_loc = {k: v.clone() for k, v in A.items()}
    for k in tensors_loc.keys():
        if k in slices:
            tensors_loc[k]._data[slices[k][1]] = elems[slices[k][0]]

    psi = fpeps.Peps(g, tensors=tensors_loc)
    chi = 20
    opts_svd = {"D_total": chi,
                "tol": 1e-8,
                "fix_signs": fix_signs}
    if truncate_multiplets_mode == 'expand':
        opts_svd["largest_gap"] = True
    elif truncate_multiplets_mode == 'truncate':
        opts_svd["eps_multiplet"] = 1e-8

    env_leg = yastn.Leg(yastn_cfg, s=1, t=(0, 1), D=(chi // 2, chi // 2))
    env = fpeps.EnvCTM(psi, init=ctm_init, leg=env_leg)

    info = env.ctmrg_(opts_svd=opts_svd, max_sweeps=max_sweeps,
                      corner_tol=1.0e-8, use_qr=False, checkpoint_move=checkpoint_move)
    print(f"CTM {info}")

    # sum of traces of even sectors across 1x1 RDMs
    loss = sum(rdm1x1(c, psi, env)[0][(0, 0)].trace() for c in psi.sites())
    return loss.real

def cost_function_fp(additional_imports, yastn_cfg, g, A, elems, slices : dict[tuple[int],tuple[slice,slice]], max_sweeps,\
                    ctm_init='dl', fix_signs=False,
                    truncate_multiplets_mode='truncate', projector_svd_method='fullrank', checkpoint_move=False,
                    fp_extra=None, devices=None):
    # For each on-site tensor, corresponding element in slices is a pair,
    # where first entry specified slice in elems 1D-array while second entry specifies slice in target on-site tensor
    #
    tensors_loc = {k: v.clone() for k, v in A.items()}
    for k in tensors_loc.keys():
        if k in slices:
            tensors_loc[k]._data[slices[k][1]]= elems[slices[k][0]]

    psi = fpeps.Peps(g, tensors=tensors_loc)
    chi = 20

    env_leg = yastn.Leg(yastn_cfg, s=1, t=(0, 1), D=(chi // 2, chi // 2))
    env = fpeps.EnvCTM(psi, init=ctm_init, leg=env_leg)

    opts_svd = {"policy": projector_svd_method,
                "D_total": chi,
                "tol": 1e-8,
                "fix_signs": fix_signs,
                "svds_thresh": 0.1,
                "verbosity": 3}

    if truncate_multiplets_mode == 'expand':
        opts_svd["largest_gap"] = True
    elif truncate_multiplets_mode == 'truncate':
        opts_svd["eps_multiplet"] = 1e-8

    env = fp_ctmrg(env,
                   ctm_opts_fwd={'opts_svd': opts_svd,
                                 'corner_tol': 1.0e-8,
                                 'max_sweeps': max_sweeps,
                                 'method': "2x2",
                                 'use_qr': False, },
                   ctm_opts_fp={'opts_svd': {'policy': 'fullrank'}, **(fp_extra or {})},
                   devices=devices)
    #
    # sum of traces of even sectors across 1x1 RDMs
    loss = sum(rdm1x1(c, psi, env)[0][(0, 0)].trace() for c in psi.sites())
    return loss.real


def prepare_1x1(additional_imports, cost_f):
    config_kwargs, _, _ = additional_imports
    yastn_cfg_Z2 = yastn.make_config(sym='Z2', fermionic=True, default_dtype="complex128", **config_kwargs)
    json_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'inputs', 'D1_1x1_Z2_spinlessf_honeycomb_complex.json')
    def complex_decoder(dct):
        if "real" in dct and "imag" in dct:
            return complex(dct["real"], dct["imag"])
        return dct

    with open(json_file_path,'r') as f:
        d = json.load(f, object_hook=complex_decoder)

    g = fpeps.RectangularUnitcell(**d['geometry'])
    A = {tuple(d['parameters_key_to_id'][coord]): yastn.from_dict(d_ten, config=yastn_cfg_Z2)
                                 for coord, d_ten in d['parameters'].items()}

    cost_function_1x1 = lambda *args, **kwargs : cost_f(additional_imports, yastn_cfg_Z2,g,A, *args, **kwargs)

    return A, None, cost_function_1x1


def prepare_3x3(additional_imports, cost_f):
    config_kwargs, _, _ = additional_imports
    yastn_cfg_Z2 = yastn.make_config(sym='Z2', fermionic=True, default_dtype='complex128', **config_kwargs)
    json_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'inputs', 'D1_3x3_Z2_spinlessf_honeycomb_complex.json')
    def complex_decoder(dct):
        if "real" in dct and "imag" in dct:
            return complex(dct["real"], dct["imag"])
        return dct

    with open(json_file_path,'r') as f:
        d = json.load(f, object_hook=complex_decoder)

    g = fpeps.RectangularUnitcell(**d['geometry'])
    A = {tuple(d['parameters_key_to_id'][coord]): yastn.from_dict(d_ten, config=yastn_cfg_Z2)
                                 for coord, d_ten in d['parameters'].items()}

    cost_function_3x3 = lambda *args, **kwargs: cost_f(additional_imports, yastn_cfg_Z2,g, A, *args, **kwargs)

    return A, None, cost_function_3x3


##### Z_2 1x1 Spinless fermions honeycomb #####

REF_1x1_D1_Z2_spinlessf_complex_grad=[
  0.00610336-0.00854325j, 0.01105802+0.02787735j,  0.00826395-0.01104103j,
 -0.00944019+0.03006079j, 0.00825207-0.05782752j, -0.02822436-0.06865689j,
 -0.0248587 -0.02942831j,-0.03489552-0.02569632j,  0.00112347+0.02795297j,
 -0.00651136+0.04365782j, 0.01882109-0.0020474j ,  0.01057738+0.00274091j,
  0.00399519+0.02784747j, 0.02313572-0.00322274j, -0.0061573 +0.02352271j,
  0.00665062-0.02051055j, 0.0122168 +0.02189764j, -0.04652818+0.02831279j,
 -0.00701484-0.03090412j,-0.00195805+0.04623103j,  0.00160502+0.04280227j,
  0.0280597 -0.05964317j, 0.01273339+0.0637789j ,  0.01798187-0.0089139j ,
  0.04239365-0.02897299j,-0.02579006+0.0429731j ,  0.03942446-0.0070921j ,
 -0.02887279-0.04164401j,-0.04346859+0.02065776j, -0.01097624-0.0333841j ,
  0.01196544+0.0084767j ,-0.00350575-0.0409068j]

@pytest.mark.skipif( "not config.getoption('long_tests')", reason="long duration tests are skipped" )
@pytest.mark.parametrize("ctm_init", ['dl', 'eye'])
@pytest.mark.parametrize("truncate_multiplets_mode", ["truncate", "expand"])
@pytest.mark.parametrize("tol", [1e-3, 1e-4, 1e-5])
@pytest.mark.parametrize("checkpoint_move", ['nonreentrant',False])
def test_1x1_D1_Z2_spinlessf_conv(ctm_init, truncate_multiplets_mode, tol, checkpoint_move, additional_imports):
    config_kwargs, torch, gradcheck = additional_imports
    A0, _, cost_function = prepare_1x1(additional_imports, cost_function_f)
    test_elems = A0[(0, 0)]._data.clone()
    test_elems.requires_grad_()
    slices = {(0, 0): (slice(0, len(test_elems)), slice(0, len(test_elems)))}

    # It should take 35 steps to converge
    loc_cost_f = lambda x : cost_function(x, slices, 50, ctm_init=ctm_init, fix_signs=True,
                                         truncate_multiplets_mode=truncate_multiplets_mode,
                                         checkpoint_move=checkpoint_move)

    l0 = loc_cost_f(test_elems)
    l0.backward()

    assert np.allclose(np.asarray(REF_1x1_D1_Z2_spinlessf_complex_grad), test_elems.grad.numpy(force=True), rtol=1e-03, atol=1e-05)

@pytest.mark.parametrize("ctm_init", ['dl', 'eye'])
@pytest.mark.parametrize("truncate_multiplets_mode", ["truncate", "expand"])
@pytest.mark.parametrize("projector_svd_method", ["fullrank", "block_arnoldi", "block_propack"])
def test_1x1_D1_Z2_spinlessf_fp(ctm_init, truncate_multiplets_mode, projector_svd_method, additional_imports):
    config_kwargs, torch, gradcheck = additional_imports
    A, A_grad_expected, cost_f = prepare_1x1(additional_imports, cost_function_fp)
    test_elems = A[(0, 0)]._data.clone()
    slices = {(0, 0): (slice(0, len(test_elems)), slice(0, len(test_elems)))}
    test_elems.requires_grad_()

    loc_cost_f = lambda x : cost_f(x, slices, max_sweeps=50, ctm_init=ctm_init, \
        fix_signs=True, truncate_multiplets_mode=truncate_multiplets_mode, projector_svd_method=projector_svd_method)

    l0 = loc_cost_f(test_elems)
    l0.backward()

    assert np.allclose(np.asarray(REF_1x1_D1_Z2_spinlessf_complex_grad), test_elems.grad.numpy(force=True), rtol=1e-03, atol=1e-05)

@pytest.mark.parametrize("stagnation, max_iter", [(0.0, 200), (0.99, 200), (0.0, 3)])
def test_1x1_D1_Z2_spinlessf_fp_gmres_stagnation(stagnation, max_iter, additional_imports, caplog, monkeypatch):
    """GMRES backward: gmres_stagnation=0 (off) solves to tol and reproduces the reference
    gradient; a stagnation threshold no restart cycle can meet stops after the first cycle.
    For every exit (tol, stagnation, VJP budget) the logged VJP count is the number of VJPs
    evaluated: the env-only ones of the cycles and one site VJP after the last cycle."""
    import logging
    config_kwargs, torch, gradcheck = additional_imports
    A, _, cost_f = prepare_1x1(additional_imports, cost_function_fp)
    test_elems = A[(0, 0)]._data.clone()
    slices = {(0, 0): (slice(0, len(test_elems)), slice(0, len(test_elems)))}
    test_elems.requires_grad_()
    fp_extra = {'backward_solver': 'gmres', 'gmres_tol': 1e-12, 'gmres_restart': 2, 'gmres_max_iter': max_iter,
                'gmres_stagnation': stagnation}

    n_vjp = [0]
    vjp = torch.func.vjp
    def counting_vjp(fn, *args, **kwargs):
        out, f = vjp(fn, *args, **kwargs)
        if '_step_gauge' in getattr(fn, '__qualname__', ''):  # the constant gauge map chained to each VJP of the step
            return out, f
        def counted_f(*a):
            n_vjp[0] += 1
            return f(*a)
        return out, counted_f
    monkeypatch.setattr(torch.func, 'vjp', counting_vjp)

    with caplog.at_level(logging.INFO, logger="FixedPoint"):
        cost_f(test_elems, slices, max_sweeps=50, fix_signs=True, fp_extra=fp_extra).backward()
    stopped = [r.getMessage() for r in caplog.records if 'GMRES stagnated' in r.getMessage()]
    cycles = [r for r in caplog.records if 'GMRES cycle' in r.getMessage()]
    n_logged = [int(r.getMessage().split('GMRES backward ')[1].split()[0])
                for r in caplog.records if 'GMRES backward ' in r.getMessage()]
    assert n_logged == [n_vjp[0]]
    assert int(cycles[-1].getMessage().split('GMRES cycle ')[1].split()[0]) + 1 == n_vjp[0]
    if max_iter == 3:  # one cycle: two Krylov steps and the residual, then the site VJP
        assert n_vjp[0] == 4 and len(cycles) == 1
    elif stagnation:
        assert len(stopped) == 1 and len(cycles) == 1
        assert not any('did not reach tol' in r.getMessage() for r in caplog.records)
    else:
        assert not stopped and len(cycles) > 1
        assert np.allclose(np.asarray(REF_1x1_D1_Z2_spinlessf_complex_grad), test_elems.grad.numpy(force=True),
                           rtol=1e-03, atol=1e-05)


@pytest.mark.parametrize("devices", [None, ['cpu']])
def test_1x1_D1_Z2_spinlessf_fp_gmres_env_only(devices, additional_imports, caplog):
    """GMRES backward with env-only Krylov and residual VJPs (torch.func path, and torch.autograd.grad with an
    explicit device): one re-evaluation of the step in the gauge of the first evaluation reproduces the fixed
    point as well as the first, and the gradient from the site VJP at the solution
    equals the Neumann one and the reference."""
    import logging
    config_kwargs, torch, gradcheck = additional_imports
    A, _, cost_f = prepare_1x1(additional_imports, cost_function_fp)
    slices = {(0, 0): (slice(0, A[(0, 0)]._data.numel()), slice(0, A[(0, 0)]._data.numel()))}
    grads = {}
    for solver, extra in (('gmres', {'gmres_tol': 1e-12}), ('neumann', {'max_sweeps': 300, 'corner_tol': 1e-15})):
        elems = A[(0, 0)]._data.clone().requires_grad_()
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="FixedPoint"):
            cost_f(elems, slices, max_sweeps=50, fix_signs=True, devices=devices,
                   fp_extra={'backward_solver': solver, **extra}).backward()
        grads[solver] = elems.grad
    msgs = [r.getMessage() for r in caplog.records]
    assert not any('re-evaluated' in m for m in msgs)  # Neumann: one full linearisation
    assert np.allclose(np.asarray(REF_1x1_D1_Z2_spinlessf_complex_grad), grads['gmres'].numpy(force=True),
                       rtol=1e-03, atol=1e-05)
    assert torch.allclose(grads['gmres'], grads['neumann'], rtol=1e-8, atol=1e-9)


def test_1x1_D1_Z2_spinlessf_fp_gmres_env_only_log(additional_imports, caplog):
    """The env-only GMRES logs its step re-evaluation in the reused gauge and one site VJP at the solution."""
    import logging
    config_kwargs, torch, gradcheck = additional_imports
    A, _, cost_f = prepare_1x1(additional_imports, cost_function_fp)
    slices = {(0, 0): (slice(0, A[(0, 0)]._data.numel()), slice(0, A[(0, 0)]._data.numel()))}
    elems = A[(0, 0)]._data.clone().requires_grad_()
    with caplog.at_level(logging.INFO, logger="FixedPoint"):
        cost_f(elems, slices, max_sweeps=50, fix_signs=True,
               fp_extra={'backward_solver': 'gmres', 'gmres_tol': 1e-12}).backward()
    msgs = [r.getMessage() for r in caplog.records]
    reeval = [m for m in msgs if 're-evaluated' in m]
    assert len(reeval) == 1 and not any('does not match' in m for m in msgs)
    again = float(reeval[0].split('fixed point to ')[1].split()[0])
    first = float(reeval[0].split('first evaluation ')[1].split(')')[0])
    assert again <= 2 * first + 1e-12
    assert len([m for m in msgs if 'site VJP at the solution' in m]) == 1


@pytest.mark.parametrize("extra", [
    {'halves': 'einsum', 'halves_slices': 2, 'absorb': 'einsum', 'absorb_slices': 2, 'slice_devices': ('cpu', 'cpu:0')},
    {'halves': 'einsum', 'halves_slices': 2, 'absorb': 'einsum', 'absorb_slices': 2, 'slice_devices': ('cpu', 'cpu:0'),
     'checkpoint_move': 'nonreentrant'},
    {'halves_checkpoint': True, 'absorb_checkpoint': True},
    {'checkpoint_move': 'nonreentrant'},
    {'checkpoint_move': 'reentrant'}])
def test_1x1_D1_Z2_spinlessf_fp_devices_unset(extra, additional_imports):
    """Gauge-fixing step on the slice pool or under torch checkpoints, with FixedPointOpts.devices unset:
    the backward must not use torch.func.vjp (torch.func rejects the pool's autograd Function and
    checkpoints); the gradient equals that of the plain serial step.
    Two names of the CPU device give a two-worker slice pool on CPU."""
    config_kwargs, torch, gradcheck = additional_imports
    from yastn.tensor._oe_blocksparse_mp import _shutdown_all_pools
    A, _, cost_f = prepare_1x1(additional_imports, cost_function_fp)
    slices = {(0, 0): (slice(0, A[(0, 0)]._data.numel()), slice(0, A[(0, 0)]._data.numel()))}
    gmres = {'backward_solver': 'gmres', 'gmres_tol': 1e-14, 'gmres_restart': 2, 'gmres_max_iter': 3}
    grads = []
    try:
        for extra in ({}, extra):
            elems = A[(0, 0)]._data.clone().requires_grad_()
            cost_f(elems, slices, max_sweeps=50, fix_signs=True, fp_extra={**gmres, **extra}).backward()
            grads.append(elems.grad)
    finally:
        _shutdown_all_pools()
    assert torch.allclose(grads[0], grads[1], rtol=1e-7, atol=1e-9)


def test_1x1_D1_Z2_spinlessf_fp_gmres_site_vjp_checkpointed(additional_imports, monkeypatch):
    """GMRES backward on the slice pool without halves/absorb checkpoints: the env-only step evaluation keeps
    the workers' graphs (sliced contractions without checkpoint_loop), the step re-evaluation for the site VJP
    runs them checkpointed, and the gradient equals that of the plain serial step."""
    config_kwargs, torch, gradcheck = additional_imports
    from yastn.tensor import oe_blocksparse
    from yastn.tensor._oe_blocksparse_mp import _shutdown_all_pools
    calls, contract = [], oe_blocksparse.contract_with_unroll

    def recording(*args, **kwargs):
        if torch.is_grad_enabled() and kwargs.get('unroll'):
            calls.append(bool(kwargs.get('checkpoint_loop')))
        return contract(*args, **kwargs)
    A, _, cost_f = prepare_1x1(additional_imports, cost_function_fp)
    slices = {(0, 0): (slice(0, A[(0, 0)]._data.numel()), slice(0, A[(0, 0)]._data.numel()))}
    gmres = {'backward_solver': 'gmres', 'gmres_tol': 1e-12}
    pool = {'halves': 'einsum', 'halves_slices': 2, 'absorb': 'einsum', 'absorb_slices': 2, 'slice_devices': ('cpu', 'cpu:0')}
    grads = []
    try:
        for extra in ({}, pool):
            if extra:
                monkeypatch.setattr(oe_blocksparse, 'contract_with_unroll', recording)
            elems = A[(0, 0)]._data.clone().requires_grad_()
            cost_f(elems, slices, max_sweeps=50, fix_signs=True, fp_extra={**gmres, **extra}).backward()
            grads.append(elems.grad)
    finally:
        _shutdown_all_pools()
    assert False in calls and True in calls
    first = calls.index(True)
    assert not any(calls[:first]) and all(calls[first:])
    assert torch.allclose(grads[0], grads[1], rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("perturbed, budget", [((3,), 200), ((3, 6), 200), ((3,), 3)])
def test_1x1_D1_Z2_spinlessf_fp_gmres_guard(perturbed, budget, additional_imports, caplog, monkeypatch):
    """GMRES backward with VJPs that do not act as one linear operator: the residual VJP of a cycle (the
    third VJP: two Krylov steps, then the residual) returns a large perturbation. Once: the cycle is discarded,
    repeated, and the solve converges to the unperturbed gradient. In the repeated cycle too: the backward
    raises NoFixedPointError. The true residual and the Arnoldi estimate are logged after each cycle."""
    import logging
    config_kwargs, torch, gradcheck = additional_imports
    A, _, cost_f = prepare_1x1(additional_imports, cost_function_fp)
    slices = {(0, 0): (slice(0, A[(0, 0)]._data.numel()), slice(0, A[(0, 0)]._data.numel()))}
    fp_extra = {'backward_solver': 'gmres', 'gmres_tol': 1e-12, 'gmres_restart': 2, 'gmres_max_iter': budget}

    if budget > 3 and len(perturbed) == 1:
        ref = A[(0, 0)]._data.clone().requires_grad_()
        cost_f(ref, slices, max_sweeps=50, fix_signs=True, fp_extra=fp_extra).backward()

    n_vjp = [0]
    vjp = torch.func.vjp
    def perturbing_vjp(fn, *args, **kwargs):
        out, f = vjp(fn, *args, **kwargs)
        if '_step_gauge' in getattr(fn, '__qualname__', ''):  # the constant gauge map chained to each VJP of the step
            return out, f
        def perturbed_f(*a):
            n_vjp[0] += 1
            res = f(*a)
            if n_vjp[0] in perturbed:
                g = torch.Generator(device=res[0].device).manual_seed(n_vjp[0])
                noise = torch.randn(res[0].shape, dtype=res[0].dtype, device=res[0].device, generator=g)
                res = (res[0] + 1e3 * (res[0].norm() + 1) * noise / noise.norm(),) + tuple(res[1:])
            return res
        return out, perturbed_f
    monkeypatch.setattr(torch.func, 'vjp', perturbing_vjp)

    elems = A[(0, 0)]._data.clone().requires_grad_()
    with caplog.at_level(logging.INFO, logger="FixedPoint"):
        if budget == 3:
            # The discarded cycle consumes the last VJP. Never return the initial iterate.
            with pytest.raises(NoFixedPointError, match="budget"):
                cost_f(elems, slices, max_sweeps=50, fix_signs=True, fp_extra=fp_extra).backward()
            assert n_vjp[0] == budget and elems.grad is None
            return
        if len(perturbed) == 1:
            cost_f(elems, slices, max_sweeps=50, fix_signs=True, fp_extra=fp_extra).backward()
        else:
            with pytest.raises(NoFixedPointError, match="second cycle"):
                cost_f(elems, slices, max_sweeps=50, fix_signs=True, fp_extra=fp_extra).backward()
    msgs = [r.getMessage() for r in caplog.records]
    discarded = [m for m in msgs if 'GMRES discarded a cycle' in m]
    assert len(discarded) == 1
    assert any('Arnoldi estimate' in m for m in msgs)
    if len(perturbed) == 1:
        assert torch.allclose(elems.grad, ref.grad, rtol=1e-7, atol=1e-9)


def test_gmres_cycle_verdict():
    """A restart cycle is kept when its true residual does not rise; a rise up to 10 x its start (a rounding
    floor) restores the previous iterate; a larger or non-finite one discards the cycle."""
    pytest.importorskip("torch")  # fixed_pt imports torch
    from yastn.tn.fpeps.envs.fixed_pt import _gmres_cycle_verdict
    assert _gmres_cycle_verdict(0.5, 1.0) == 'keep'
    assert _gmres_cycle_verdict(1e-9, 1e-9) == 'keep'
    assert _gmres_cycle_verdict(3e-8, 1e-8) == 'restore'
    assert _gmres_cycle_verdict(2e-7, 1e-8) == 'discard'
    assert _gmres_cycle_verdict(float('nan'), 1.0) == 'discard'
    assert _gmres_cycle_verdict(float('inf'), 1.0) == 'discard'


@pytest.mark.parametrize("solver", ['neumann', 'gmres'])
def test_1x1_D1_Z2_spinlessf_fp_no_gauge_raises(solver, additional_imports, monkeypatch):
    """No gauge found for the fixed-point step: loss.backward() raises NoFixedPointError."""
    config_kwargs, torch, gradcheck = additional_imports
    from yastn.tn.fpeps.envs import fixed_pt
    monkeypatch.setattr(fixed_pt, 'find_gauge_multi_sites', lambda *args, **kwargs: None)
    A, _, cost_f = prepare_1x1(additional_imports, cost_function_fp)
    slices = {(0, 0): (slice(0, A[(0, 0)]._data.numel()), slice(0, A[(0, 0)]._data.numel()))}
    elems = A[(0, 0)]._data.clone().requires_grad_()
    loss = cost_f(elems, slices, max_sweeps=50, fix_signs=True, fp_extra={'backward_solver': solver})
    with pytest.raises(NoFixedPointError, match="gauge"):
        loss.backward()


def test_1x1_D1_Z2_spinlessf_fp_sector_change_raises(additional_imports):
    """A fixed-point step that changes the block structure of the environment (here: it truncates to a
    smaller bond than the forward) has no gauge to the fixed point: loss.backward() raises NoFixedPointError."""
    config_kwargs, torch, gradcheck = additional_imports
    A, _, cost_f = prepare_1x1(additional_imports, cost_function_fp)
    slices = {(0, 0): (slice(0, A[(0, 0)]._data.numel()), slice(0, A[(0, 0)]._data.numel()))}
    elems = A[(0, 0)]._data.clone().requires_grad_()
    loss = cost_f(elems, slices, max_sweeps=50, fix_signs=True,
                  fp_extra={'opts_svd': {'policy': 'fullrank', 'D_total': 2}})
    with pytest.raises(NoFixedPointError, match="symmetry sectors"):
        loss.backward()


def test_1x1_D1_Z2_spinlessf_fp_gmres_reevaluation_new_gauge(additional_imports, caplog, monkeypatch):
    """The GMRES re-evaluation of the step (for the site gradient) returns a corner with the opposite sign,
    which the gauge of the first evaluation does not undo: the gauge is solved again from the re-evaluation
    and the gradient equals the unperturbed one."""
    import logging
    config_kwargs, torch, gradcheck = additional_imports
    from yastn.tn.fpeps.envs.fixed_pt import FixedPoint
    A, _, cost_f = prepare_1x1(additional_imports, cost_function_fp)
    slices = {(0, 0): (slice(0, A[(0, 0)]._data.numel()), slice(0, A[(0, 0)]._data.numel()))}
    fp_extra = {'backward_solver': 'gmres', 'gmres_tol': 1e-12}
    ref = A[(0, 0)]._data.clone().requires_grad_()
    cost_f(ref, slices, max_sweeps=50, fix_signs=True, fp_extra=fp_extra).backward()

    def corner_index(meta):  # data index of a corner tensor in the env meta
        for k, v in meta.items():
            if isinstance(v, dict):
                if k == 'tl' and isinstance(v.get('data'), int):
                    return v['data']
                found = corner_index(v)
                if found is not None:
                    return found
        return None

    step, calls = FixedPoint.fixed_point_iter, [0]
    def flipping_step(env_gauge, phase_dict, opts, env_dict, env_meta, env_slices, psi_meta, env_data, psi_data):
        out, = step(env_gauge, phase_dict, opts, env_dict, env_meta, env_slices, psi_meta, env_data, psi_data)
        calls[0] += 1
        if calls[0] == 2:  # the re-evaluation with differentiable site tensors
            start, size = env_slices[corner_index(env_meta)]
            out = torch.cat([out[:start], -out[start:start + size], out[start + size:]])
        return (out,)
    monkeypatch.setattr(FixedPoint, 'fixed_point_iter', staticmethod(flipping_step))

    elems = A[(0, 0)]._data.clone().requires_grad_()
    with caplog.at_level(logging.INFO, logger="FixedPoint"):
        cost_f(elems, slices, max_sweeps=50, fix_signs=True, fp_extra=fp_extra).backward()
    assert calls[0] == 2
    assert any('solving its gauge again' in r.getMessage() for r in caplog.records)
    assert torch.allclose(elems.grad, ref.grad, rtol=1e-7, atol=1e-9)


def test_1x1_D1_Z2_spinlessf_fp_dist_nested_slices(additional_imports, monkeypatch):
    """Distributed CTM (two CPU workers) whose worker slices its halves and new edges over a slice pool of
    its own (recompute): the workers are asked to slice, and the fixed-point gradient equals that of the
    serial path."""
    config_kwargs, torch, gradcheck = additional_imports
    from yastn.tensor._oe_blocksparse_mp import _shutdown_all_pools
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist
    from yastn.tn.fpeps.envs._env_ctm_dist_mp_AD import _shutdown_pool_on_exit
    sliced, submit = [], dist._DistCTMPool.submit

    def recording(self, rank, payload):
        if payload[0] == 'stage12_fwd' and payload[1]:  # autograd jobs: the fixed-point step
            sliced.append(payload[2]['halves'].get('slices'))
        return submit(self, rank, payload)
    monkeypatch.setattr(dist._DistCTMPool, 'submit', recording)
    A, _, cost_f = prepare_1x1(additional_imports, cost_function_fp)
    slices = {(0, 0): (slice(0, A[(0, 0)]._data.numel()), slice(0, A[(0, 0)]._data.numel()))}
    gmres = {'backward_solver': 'gmres', 'gmres_tol': 1e-14, 'gmres_restart': 2, 'gmres_max_iter': 3}
    nested = {'halves': 'einsum', 'halves_slices': 2, 'absorb': 'einsum', 'absorb_slices': 2, 'slice_devices': ('cpu', 'cpu:0'),
              'halves_checkpoint': True, 'absorb_checkpoint': True, 'parallelism': 'sites'}
    grads = []
    try:
        for extra, devices in (({}, None), (nested, ['cpu', 'cpu'])):
            elems = A[(0, 0)]._data.clone().requires_grad_()
            cost_f(elems, slices, max_sweeps=50, fix_signs=True, fp_extra={**gmres, **extra},
                   devices=devices).backward()
            grads.append(elems.grad)
    finally:
        _shutdown_pool_on_exit()
        _shutdown_all_pools()
    assert sliced and all(s == 2 for s in sliced)
    assert torch.allclose(grads[0], grads[1], rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("extra", [{},
                                   {'halves': 'einsum', 'halves_slices': 2, 'absorb': 'einsum', 'absorb_slices': 2,
                                    'slice_devices': ('cpu', 'cpu:0'), 'parallelism': 'sites'},
                                   {'halves': 'einsum', 'halves_slices': 2, 'absorb': 'einsum', 'absorb_slices': 2,
                                    'slice_devices': ('cpu', 'cpu:0'), 'parallelism': 'sites',
                                    'halves_checkpoint': True, 'absorb_checkpoint': True}])
def test_1x1_D1_Z2_spinlessf_fp_dist_gmres_env_only(extra, additional_imports, caplog, monkeypatch):
    """GMRES backward on the distributed CTM path (two CPU workers; workers slicing
    over a slice pool of their own, kept or recomputed graphs): the Krylov and residual VJPs run on a graph whose site tensors the workers
    record as constants, the step is re-evaluated once with differentiable site tensors and a constant env, and
    the gradient equals
    the serial converged-Neumann one."""
    import logging
    config_kwargs, torch, gradcheck = additional_imports
    from yastn.tensor._oe_blocksparse_mp import _shutdown_all_pools
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist
    masks, submit = [], dist._DistCTMPool.submit

    def recording(self, rank, payload):
        if payload[0] == 'stage12_fwd' and payload[1]:  # autograd jobs: the fixed-point step
            masks.append(payload[5])
        return submit(self, rank, payload)
    monkeypatch.setattr(dist._DistCTMPool, 'submit', recording)
    A, _, cost_f = prepare_1x1(additional_imports, cost_function_fp)
    slices = {(0, 0): (slice(0, A[(0, 0)]._data.numel()), slice(0, A[(0, 0)]._data.numel()))}
    grads = {}
    try:
        for solver, fp, devices in (('neumann', {'max_sweeps': 300, 'corner_tol': 1e-15}, None),
                                    ('gmres', {'gmres_tol': 1e-12, **extra}, ['cpu', 'cpu'])):
            elems = A[(0, 0)]._data.clone().requires_grad_()
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="FixedPoint"):
                cost_f(elems, slices, max_sweeps=50, fix_signs=True, devices=devices,
                       fp_extra={'backward_solver': solver, **fp}).backward()
            grads[solver] = elems.grad
    finally:
        dist._shutdown_pool_on_exit()
        _shutdown_all_pools()
    msgs = [r.getMessage() for r in caplog.records]
    assert any('(env-only graph)' in m for m in msgs)
    assert len([m for m in msgs if 're-evaluated' in m]) == 1 and not any('does not match' in m for m in msgs)
    # env-only evaluation: site tensors (the bra/ket data) held constant in every job. Re-evaluation: the env
    # constant, so its first move's jobs get the complementary mask (later moves take env tensors that
    # depend on the site tensors); no job of either evaluation has all inputs differentiable.
    n = len(masks) // 2
    env_masks, site_masks = masks[:n], masks[n:]
    assert n > 0 and len(site_masks) == n and all(m == env_masks[0] for m in env_masks)
    assert any(all(x != y for x, y in zip(env_masks[0], m)) for m in site_masks)
    assert not any(all(m) for m in masks)
    assert torch.allclose(grads['gmres'], grads['neumann'], rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("solver", ['gmres', 'neumann'])
def test_1x1_D1_Z2_spinlessf_fp_project_env_gauge(solver, additional_imports, caplog):
    """project_env_gauge (default) on a gauge-invariant loss: nothing is removed, no gauge share is left,
    and the gradient still matches the reference."""
    import logging
    config_kwargs, torch, gradcheck = additional_imports
    A, _, cost_f = prepare_1x1(additional_imports, cost_function_fp)
    test_elems = A[(0, 0)]._data.clone()
    slices = {(0, 0): (slice(0, len(test_elems)), slice(0, len(test_elems)))}
    test_elems.requires_grad_()
    fp_extra = {'backward_solver': solver, 'gmres_tol': 1e-10}
    with caplog.at_level(logging.INFO, logger="FixedPoint"):
        cost_f(test_elems, slices, max_sweeps=50, fix_signs=True, fp_extra=fp_extra).backward()
    msg = [r.getMessage() for r in caplog.records if 'project_env_gauge removed' in r.getMessage()]
    assert len(msg) == 1
    removed = float(msg[0].split('removed fraction ')[1].split()[0])
    optimality = float(msg[0].split('optimality |L^T w|/(|L||w|) ')[1].split(',')[0])
    assert removed < 1e-6 and optimality < 1e-8
    assert np.allclose(np.asarray(REF_1x1_D1_Z2_spinlessf_complex_grad), test_elems.grad.numpy(force=True),
                       rtol=1e-03, atol=1e-05)


@pytest.mark.parametrize("dtype", ["complex128", "complex64"])
def test_env_gauge_tangent_projection(dtype, additional_imports):
    """EnvGaugeTangent.project leaves a random env vector orthogonal to every gauge direction,
    also for an env whose dtype differs from the config default; a zero vector stays zero."""
    config_kwargs, torch, gradcheck = additional_imports
    from yastn.tn.fpeps.envs.fixed_pt import EnvGaugeTangent
    yastn_cfg = yastn.make_config(sym='Z2', fermionic=True, default_dtype="complex128", **config_kwargs)
    g = fpeps.RectangularUnitcell(pattern=[[0, 1], [1, 0]])
    leg = yastn.Leg(yastn_cfg, s=1, t=(0, 1), D=(1, 1))
    psi = fpeps.Peps(g, tensors={s: yastn.rand(yastn_cfg, legs=[leg, leg, leg.conj(), leg.conj(),
                                                                yastn.Leg(yastn_cfg, s=1, t=(0, 1), D=(1, 1))],
                                               dtype=dtype)
                                 for s in [(0, 0), (0, 1)]})
    env = fpeps.EnvCTM(psi, init='eye', leg=yastn.Leg(yastn_cfg, s=1, t=(0, 1), D=(4, 4)))
    env.ctmrg_(opts_svd={"D_total": 8}, max_sweeps=10)
    # CTMRG can promote the input to the config default. Test an actual converted environment.
    gt = EnvGaugeTangent(env.to(dtype=dtype))
    assert gt.x.dtype == getattr(torch, dtype)
    rdt, dev = gt.to_r(gt.x).dtype, gt.x.device
    eps = 1e-8 if dtype == "complex128" else 1e-3
    torch.manual_seed(0)
    v = torch.randn(2 * gt.x.numel(), dtype=rdt, device=dev)
    w, info = gt.project(v)
    assert info['iters'] < 1000
    assert info['removed'] > 1e-2 and info['optimality'] <= max(1e-12, torch.finfo(rdt).eps)
    for _ in range(3):
        Lz = gt.L(torch.randn(2 * (gt.nX + gt.nt), dtype=rdt, device=dev))
        assert Lz.dtype == rdt
        assert abs(float(w @ Lz)) < eps * float(w.norm() * Lz.norm())
    w0, info0 = gt.project(torch.zeros_like(v))
    assert float(w0.norm()) == 0.0 and info0['removed'] == 0.0


def test_env_gauge_tangent_removes_small_component(additional_imports):
    """EnvGaugeTangent.project leaves a gauge-free vector unchanged and removes a gauge component of
    relative size 1e-6 added to it, to below 1e-10."""
    config_kwargs, torch, gradcheck = additional_imports
    from yastn.tn.fpeps.envs.fixed_pt import EnvGaugeTangent
    yastn_cfg = yastn.make_config(sym='Z2', fermionic=True, default_dtype="complex128", **config_kwargs)
    g = fpeps.RectangularUnitcell(pattern=[[0, 1], [1, 0]])
    leg = yastn.Leg(yastn_cfg, s=1, t=(0, 1), D=(1, 1))
    psi = fpeps.Peps(g, tensors={s: yastn.rand(yastn_cfg, legs=[leg, leg, leg.conj(), leg.conj(),
                                                                yastn.Leg(yastn_cfg, s=1, t=(0, 1), D=(1, 1))])
                                 for s in [(0, 0), (0, 1)]})
    env = fpeps.EnvCTM(psi, init='eye', leg=yastn.Leg(yastn_cfg, s=1, t=(0, 1), D=(4, 4)))
    env.ctmrg_(opts_svd={"D_total": 8}, max_sweeps=10)
    gt = EnvGaugeTangent(env)
    torch.manual_seed(1)
    w, _ = gt.project(torch.randn_like(gt.to_r(gt.x)))
    w1, info = gt.project(w)
    assert info['removed'] < 1e-10 and float((w1 - w).norm()) < 1e-10 * float(w.norm()), info
    Lz = gt.L(w.new_empty(2 * (gt.nX + gt.nt)).normal_())
    u = w + 1e-6 * float(w.norm()) * Lz / float(Lz.norm())
    w2, info = gt.project(u)
    assert 1e-7 < info['removed'] < 1e-5, info
    assert float((w2 - w).norm()) < 1e-10 * float(w.norm())


##### Z_2 3x3 Spinless fermions honeycomb #####
REF_3x3_D1_Z2_spinlessf_complex_grad=[
  0.00188026-0.00492923j,  0.01456902+0.02354232j,  0.01456581-0.01457292j,
 -0.01272293+0.04053106j,  0.00182143-0.03181953j, -0.01484817-0.04201507j,
 -0.03374139-0.04466542j, -0.04566883-0.02616905j,  0.00540566+0.03314856j,
 -0.00510028+0.04632039j,  0.00303227-0.00022976j,  0.00683309-0.00296729j,
  0.00820293+0.04020409j,  0.03173612+0.00050384j, -0.00889259+0.03072661j,
  0.00683112-0.02744609j,  0.0097564 +0.0164851j , -0.04029189+0.02276613j,
 -0.00470488-0.01883683j, -0.00389341+0.02889182j, -0.00024194+0.06182734j,
  0.04589331-0.07419272j,  0.01001529+0.05602292j,  0.01406233-0.00914521j,
  0.02297499-0.01755439j, -0.01538851+0.02703972j,  0.067551  -0.01156464j,
 -0.0481491 -0.06218329j, -0.03639401+0.01535315j, -0.00994877-0.0292396j ,
  0.0084837 +0.00401217j, -0.00530551-0.02984954j,  0.02174539+0.02691292j,
 -0.04655771-0.00494114j, -0.00781318+0.02760002j, -0.01840294+0.02424302j,
 -0.00805603+0.00458183j, -0.00912867+0.02135031j,  0.00827599+0.03772488j,
 -0.03129614-0.02784252j,  0.02393032-0.02527049j,  0.03592369+0.00748281j,
 -0.04754279-0.04189615j,  0.04684527-0.03841735j,  0.01952893-0.00404261j,
 -0.00319402-0.01995072j,  0.00090044-0.00377732j,  0.00599676+0.00224949j,
  0.0826531 +0.03441934j,  0.08023516+0.04723054j, -0.00715485+0.03100564j,
  0.00806316+0.02831259j,  0.00409237-0.03479336j,  0.05179641+0.01093601j,
  0.01400418+0.01378801j, -0.03224005-0.02327652j, -0.0400082 -0.00978357j,
  0.04261898+0.02764139j, -0.03365846-0.05408946j, -0.0131119 +0.00820225j,
  0.01526903-0.03782518j, -0.04081407+0.02884832j,  0.00696432-0.01722945j,
 -0.01918484-0.01343625j,  0.03528819+0.02012563j,  0.02223004-0.01684592j,
  0.03126133+0.06433416j, -0.02227023+0.02358j   ,  0.05323863+0.04801361j,
 -0.03892885+0.0741465j , -0.02153493+0.05576822j, -0.0211492 +0.03636754j,
  0.02921574-0.01743899j, -0.04854692-0.00834195j,  0.0082912 -0.03395765j,
  0.03060664+0.05798254j, -0.06722761-0.03293819j,  0.04520553-0.02827998j,
  0.00022039-0.008339j  ,  0.02403683-0.01916389j, -0.00453763+0.03639279j,
 -0.00063477-0.04341657j, -0.01366741+0.01174952j, -0.01032682-0.00670608j,
 -0.0208541 -0.01330704j, -0.02871179+0.01488267j,  0.02094811-0.01286907j,
 -0.00123146-0.02036243j,  0.00037732+0.02661726j,  0.01759579+0.01863718j,
 -0.00286589-0.00228462j, -0.01082022+0.01415987j,  0.00427502-0.01789228j,
 -0.00012414+0.00955633j,  0.01022139-0.04214995j, -0.01015519-0.04166757j,]

@pytest.mark.skipif( "not config.getoption('long_tests')", reason="long duration tests are skipped" )
@pytest.mark.parametrize("ctm_init", ['dl', 'eye'])
@pytest.mark.parametrize("truncate_multiplets_mode", ["truncate", "expand"])
@pytest.mark.parametrize("checkpoint_move", ['nonreentrant',False])
def test_3x3_D1_Z2_spinlessf_conv(ctm_init, truncate_multiplets_mode, checkpoint_move, additional_imports):
    config_kwargs, torch, gradcheck = additional_imports
    A0, _, cost_function = prepare_3x3(additional_imports, cost_function_f)
    test_elems = torch.cat([A0[loc]._data.clone() for loc in A0.keys()])
    slices, start = {}, 0
    for loc in A0.keys():
        slices[loc] = (slice(start, start + len(A0[loc]._data)), slice(0, len(A0[loc]._data)))
        start += len(A0[loc]._data)
    test_elems.requires_grad_()

    # It should take 35 steps to converge
    loc_cost_f = lambda x : cost_function(x, slices, 50, ctm_init=ctm_init, fix_signs=True,
                                         truncate_multiplets_mode=truncate_multiplets_mode,
                                         checkpoint_move=checkpoint_move)

    l0 = loc_cost_f(test_elems)
    l0.backward()
    assert np.allclose(np.asarray(REF_3x3_D1_Z2_spinlessf_complex_grad), test_elems.grad.numpy(force=True), rtol=1e-03, atol=1e-05)

@pytest.mark.parametrize("ctm_init", ['dl', 'eye'])
@pytest.mark.parametrize("truncate_multiplets_mode", ["truncate", "expand"])
@pytest.mark.parametrize("projector_svd_method", ["fullrank", "block_arnoldi", "block_propack"])
def test_3x3_D1_Z2_spinlessf_fp(ctm_init, truncate_multiplets_mode, projector_svd_method, additional_imports):
    config_kwargs, torch, gradcheck = additional_imports
    A, A_grad_expected, cost_f = prepare_3x3(additional_imports, cost_function_fp)

    test_elems = torch.cat([A[loc]._data.clone() for loc in A.keys()])
    slices, start = {}, 0
    for loc in A.keys():
        slices[loc] = (slice(start, start + len(A[loc]._data)), slice(0, len(A[loc]._data)))
        start += len(A[loc]._data)
    test_elems.requires_grad_()

    loc_cost_f = lambda x : cost_f(x, slices, max_sweeps=50, ctm_init=ctm_init, \
        fix_signs=True, truncate_multiplets_mode=truncate_multiplets_mode, projector_svd_method=projector_svd_method)

    l0 = loc_cost_f(test_elems)
    l0.backward()

    assert np.allclose(np.asarray(REF_3x3_D1_Z2_spinlessf_complex_grad), test_elems.grad.numpy(force=True), rtol=1e-03, atol=1e-05)


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0", "--backend", "torch", "--long_tests"]) #, "--device", "cuda"])
