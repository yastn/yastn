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
""" Multiprocess CTMRG (:mod:`_env_ctm_dist_mp`) against the serial path.

By default torch runs the serial reference and both worker processes on CPU.
Pass --devices cuda:0,cuda:1 to exercise two GPUs (required for cuTENSOR).
"""
import pytest

import yastn
import yastn.tn.fpeps as fpeps


def _needs_torch_mp(config_kwargs):
    if 'torch' not in config_kwargs.get('backend', 'np'):
        pytest.skip("distributed CTM needs the torch backend (config.backend.mp)")


@pytest.fixture
def mp_setup(config_kwargs, request):
    """Keep the reference and workers on like devices for SVD truncation."""
    _needs_torch_mp(config_kwargs)
    import torch

    raw = request.config.getoption("--devices") or "cpu,cpu"
    devices = [d.strip() for d in raw.split(',')][:2]
    if devices == ['cpu', 'cpu']:
        if config_kwargs['backend'] == 'torch_cutensor':
            pytest.skip("cuTENSOR CTM workers require --devices cuda:0,cuda:1")
        yield dict(config_kwargs, default_device='cpu'), devices
    else:
        visible = {f'cuda:{i}' for i in range(torch.cuda.device_count())}
        if len(set(devices)) != 2 or not set(devices) <= visible:
            pytest.skip("distributed CTM needs two distinct visible GPUs or two CPUs")
        with torch.cuda.device(devices[0]):
            yield dict(config_kwargs, default_device=devices[0]), devices


def test_dist_mp_backend_exports_mp(config_kwargs):
    """Check the required backend API even when only one GPU is available."""
    _needs_torch_mp(config_kwargs)
    import torch.multiprocessing as mp

    assert yastn.make_config(**config_kwargs).backend.mp is mp


def _random_peps(config_kwargs, sym, D, seed=7):
    cfg = yastn.make_config(sym=sym, **config_kwargs)
    if hasattr(cfg.backend, 'random_seed'):
        cfg.backend.random_seed(seed=seed)
    geometry = fpeps.CheckerboardLattice()
    if sym == 'U1':
        leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(D // 2, D - D // 2))
        pleg = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))
    else:
        leg = yastn.Leg(cfg, s=1, D=(D,))
        pleg = yastn.Leg(cfg, s=1, D=(2,))
    tensors = {site: yastn.rand(cfg, legs=[leg, leg, leg.conj(), leg.conj(), pleg])
               for site in geometry.sites()}
    return fpeps.Peps(geometry, tensors=tensors)


def _max_env_diff(env_a, env_b):
    """Largest elementwise difference over the environment tensors of two envs."""
    worst = 0.0
    for site in env_a.sites():
        for dirn in ('tl', 'tr', 'bl', 'br', 't', 'l', 'b', 'r'):
            a, b = getattr(env_a[site], dirn), getattr(env_b[site], dirn)
            if a is None or b is None:
                continue
            assert a.get_legs() == b.get_legs(), f"leg mismatch at {site} {dirn}"
            worst = max(worst, (a - b).norm().item())
    return worst


@pytest.mark.parametrize('sym', ['none', 'U1'])
def test_dist_mp_matches_serial(mp_setup, sym):
    """ The multiprocess sweep reproduces the serial one exactly. """
    config_kwargs, devices = mp_setup
    from yastn.tn.fpeps.envs._env_ctm_dist_mp import iterate_D_

    psi = _random_peps(config_kwargs, sym, D=2)
    opts_svd = {'D_total': 8, 'tol': 1e-10}

    serial = fpeps.EnvCTM(psi, init='eye')
    serial.ctmrg_(opts_svd=dict(opts_svd), max_sweeps=3)

    dist = fpeps.EnvCTM(psi, init='eye')
    info = iterate_D_(dist, opts_svd=dict(opts_svd), max_sweeps=3,
                      devices=devices)

    assert info.sweeps == 3
    assert dist.max_D() == serial.max_D()
    assert _max_env_diff(serial, dist) < 1e-12


def test_dist_mp_conj_view_tensors(mp_setup):
    """ PEPS tensors held as lazy conjugate views (torch's conj bit) reach the workers conjugated.

    Sharing a torch tensor between processes rebuilds it from storage, size, stride and offset only,
    so an unresolved conjugate view would arrive unconjugated and the sweep would silently differ.
    """
    config_kwargs, devices = mp_setup
    from yastn.tn.fpeps.envs._env_ctm_dist_mp import iterate_D_

    cfg = yastn.make_config(sym='U1', **config_kwargs)
    cfg.backend.random_seed(seed=11)
    geometry = fpeps.CheckerboardLattice()
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))
    pleg = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))
    # conj() of a tensor with conjugated legs: same legs as usual, data a lazy conjugate view
    tensors = {site: yastn.rand(cfg, legs=[leg.conj(), leg.conj(), leg, leg, pleg.conj()],
                                dtype='complex128').conj()
               for site in geometry.sites()}
    assert all(t._data.is_conj() for t in tensors.values())
    psi = fpeps.Peps(geometry, tensors=tensors)
    opts_svd = {'D_total': 4, 'tol': 1e-10}  # a cut clear of degenerate singular values, so both paths truncate alike

    serial = fpeps.EnvCTM(psi, init='eye')
    serial.ctmrg_(opts_svd=dict(opts_svd), max_sweeps=3)

    dist = fpeps.EnvCTM(psi, init='eye')
    iterate_D_(dist, opts_svd=dict(opts_svd), max_sweeps=3, devices=devices)

    assert _max_env_diff(serial, dist) < 1e-10


def test_dist_mp_partial_svd_policy(mp_setup):
    """ Partial-SVD policies read k_block, which the h-moves never supplied.

    Before both branches predicted into k_block, this raised
    'block_arnoldi policy in svd requires passing argument D_block or k_block'
    inside the workers, and the main loop then blocked on a queue that never
    received results.
    """
    config_kwargs, devices = mp_setup
    from yastn.tn.fpeps.envs._env_ctm_dist_mp import iterate_D_

    psi = _random_peps(config_kwargs, 'U1', D=2)
    opts_svd = {'D_total': 8, 'tol': 1e-10, 'policy': 'block_arnoldi'}

    serial = fpeps.EnvCTM(psi, init='eye')
    serial.ctmrg_(opts_svd=dict(opts_svd), max_sweeps=3)

    dist = fpeps.EnvCTM(psi, init='eye')
    iterate_D_(dist, opts_svd=dict(opts_svd), max_sweeps=3, devices=devices)

    assert _max_env_diff(serial, dist) < 1e-12


def test_dist_mp_does_not_mutate_caller_opts(mp_setup):
    """ The per-sector prediction must not leak into the caller's dict.

    It used to be written into opts_svd between two Queue.put calls, which also
    made it a race: mp.Queue pickles on a background feeder thread.
    """
    config_kwargs, devices = mp_setup
    from yastn.tn.fpeps.envs._env_ctm_dist_mp import iterate_D_

    psi = _random_peps(config_kwargs, 'U1', D=2)
    opts_svd = {'D_total': 8, 'tol': 1e-10}

    env = fpeps.EnvCTM(psi, init='eye')
    iterate_D_(env, opts_svd=opts_svd, max_sweeps=2, devices=devices)

    assert set(opts_svd) == {'D_total', 'tol'}, f"caller's opts_svd was mutated: {opts_svd}"


def test_dist_mp_invalid_devices(config_kwargs):
    _needs_torch_mp(config_kwargs)
    from yastn.tn.fpeps.envs._env_ctm_dist_mp import iterate_D_

    psi = _random_peps(config_kwargs, 'none', D=2)
    env = fpeps.EnvCTM(psi, init='eye')
    with pytest.raises(yastn.YastnError, match='At least two devices'):
        iterate_D_(env, opts_svd={'D_total': 4}, max_sweeps=1, devices=['cpu'])
    with pytest.raises(yastn.YastnError, match='Devices list must be provided'):
        iterate_D_(env, opts_svd={'D_total': 4}, max_sweeps=1)
    for devices in (['cuda:0', 'cuda:0'], ['cpu', 'h:1/cpu']):  # shared GPU, remote worker
        with pytest.raises(yastn.YastnError, match='need the AD pool'):
            iterate_D_(env, opts_svd={'D_total': 4}, max_sweeps=1, devices=devices)



def test_dist_mp_corner_tol_and_iterator(mp_setup):
    """ The distributed loop now shares the serial convergence check.

    It previously re-implemented it inline, which reported max_dsv on a
    different scale and did not accept a callable.
    """
    config_kwargs, devices = mp_setup
    from yastn.tn.fpeps.envs._env_ctm_dist_mp import iterate_D_

    psi = _random_peps(config_kwargs, 'U1', D=2)
    opts_svd = {'D_total': 8, 'tol': 1e-10}

    # numeric corner_tol: max_dsv is reported, and is NaN on the first sweep
    # (no history to compare against) exactly as on the serial path
    env = fpeps.EnvCTM(psi, init='eye')
    info = iterate_D_(env, opts_svd=dict(opts_svd), max_sweeps=4,
                      corner_tol=1e-12, devices=devices)
    assert info.max_dsv is not None

    # generator form yields one CTMRG_out per step
    env = fpeps.EnvCTM(psi, init='eye')
    outs = list(iterate_D_(env, opts_svd=dict(opts_svd), max_sweeps=3,
                           iterator=True, devices=devices))
    assert len(outs) == 3 and outs[-1].sweeps == 3

    # a callable convergence check is accepted, as on the serial path
    seen = []
    def check(e, history):
        seen.append(e.max_D())
        return len(seen) >= 2, history

    env = fpeps.EnvCTM(psi, init='eye')
    info = iterate_D_(env, opts_svd=dict(opts_svd), max_sweeps=5,
                      corner_tol=check, devices=devices)
    assert len(seen) == 2 and info.converged and info.sweeps == 2


def test_dist_mp_rejects_unknown_option(config_kwargs):
    """ A typo no longer rides kwargs into the workers and on into svd. """
    _needs_torch_mp(config_kwargs)
    from yastn.tn.fpeps.envs._env_ctm_dist_mp import iterate_D_

    psi = _random_peps(config_kwargs, 'none', D=2)
    env = fpeps.EnvCTM(psi, init='eye')
    with pytest.raises(yastn.YastnError, match='not recognized'):
        iterate_D_(env, opts_svd={'D_total': 4}, max_sweep=2,
                   devices=['cpu', 'cpu'])


if __name__ == '__main__':
    pytest.main([__file__, '-vs', '--backend', 'torch'])


@pytest.mark.parametrize("use_qr", [False, True])
def test_use_qr_reaches_the_multi_device_forward(config_kwargs, monkeypatch, use_qr):
    """Check the first projector batch without starting workers or running SVDs."""
    _needs_torch_mp(config_kwargs)
    from types import SimpleNamespace
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist, make_ctm_opts
    from yastn.tn.fpeps.envs.fixed_pt import FixedPoint

    class BatchChecked(Exception):
        pass

    def check_batch(pool, stage, jobs, **kwargs):
        assert stage == 'stage12'
        assert jobs
        for _, extra, _ in jobs:
            assert extra['kwargs']['use_qr'] is use_qr
        raise BatchChecked

    monkeypatch.setattr(dist, 'get_or_create_pool', lambda devices, config: SimpleNamespace(n_workers=2))
    monkeypatch.setattr(dist, '_stage_apply_batched', check_batch)
    env = fpeps.EnvCTM(_random_peps(config_kwargs, 'U1', D=2), init='eye')
    opts = make_ctm_opts(opts_svd={'D_total': 8}, use_qr=use_qr, max_sweeps=1)
    with pytest.raises(BatchChecked):
        FixedPoint.get_converged_env(env, opts, devices=['cpu', 'cpu'])


def test_fp_ctmrg_multi_device(mp_setup):
    """ The distributed fixed point, end to end, on two workers.

    Exercises iterate_AD_ for the forward, the distributed FP CTM step, and the
    Neumann backward -- a path that has never had coverage.
    """
    config_kwargs, devices = mp_setup
    from yastn.tn.fpeps.envs.fixed_pt import fp_ctmrg

    # A weakly-entangled state: close to a product state, so CTM converges in a
    # few sweeps. The point is to drive the distributed plumbing, not physics.
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    cfg.backend.random_seed(seed=3)
    geometry = fpeps.CheckerboardLattice()
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))
    pleg = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))
    tensors = {}
    for site in geometry.sites():
        base = yastn.ones(cfg, legs=[leg, leg, leg.conj(), leg.conj(), pleg], n=0)
        noise = yastn.rand(cfg, legs=[leg, leg, leg.conj(), leg.conj(), pleg], n=0)
        tensors[site] = base + 0.05 * noise
    psi = fpeps.Peps(geometry, tensors=tensors)
    for s in psi.sites():
        psi[s]._data.requires_grad_(True)

    env = fpeps.EnvCTM(psi, init='eye')
    # corner_tol is loose on purpose: this test drives plumbing, and the serial
    # path needs ~57 sweeps to reach 1e-8 on this state but only ~30 for 1e-5.
    fwd = {'opts_svd': {'D_total': 6, 'tol': 1e-10}, 'max_sweeps': 40,
           'corner_tol': 1e-5, 'method': '2x2', 'use_qr': False}
    out = fp_ctmrg(env, ctm_opts_fwd=fwd,
                   ctm_opts_fp={'opts_svd': {'policy': 'fullrank'}},
                   devices=devices)
    assert out is not None

    # the gradient must flow back to the PEPS tensors through the Neumann loop
    loss = sum((out[s].tl.norm() for s in out.sites()))
    loss.backward()
    assert any(psi[s]._data.grad is not None and psi[s]._data.grad.abs().sum() > 0
               for s in psi.sites()), "no gradient reached the PEPS tensors"
