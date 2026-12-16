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
"""Small CPU checks for the AD-aware distributed CTM implementation."""

import gc

import pytest

import yastn
import yastn.tn.fpeps as fpeps


pytest.importorskip('torch', reason='AD-aware distributed CTM requires PyTorch')


ENV_FIELDS = ("tl", "t", "tr", "r", "br", "b", "bl", "l")
PROJ_FIELDS = ("hlt", "hlb", "hrt", "hrb", "vtl", "vtr", "vbl", "vbr")


def _make_env(n_sites=1, sym='none'):
    """Return a deterministic, nontrivial 1-by-n environment on CPU."""
    config = yastn.make_config(
        backend="torch", sym=sym, default_device="cpu",
        default_dtype="float64")
    config.backend.random_seed(seed=20261007)

    leg = (yastn.Leg(config, s=1, D=(2,)) if sym == 'none'
           else yastn.Leg(config, s=1, t=(0, 1), D=(1, 1)))
    geometry = fpeps.SquareLattice(dims=(1, n_sites), boundary="infinite")
    tensors = {
        site: yastn.rand(
            config, legs=(leg, leg, leg.conj(), leg.conj()))
        for site in geometry.sites()
    }
    psi = fpeps.Peps(geometry, tensors=tensors)
    return fpeps.EnvCTM(psi, init="rand", leg=leg)


def _input_leaves(env):
    """Make all tensors read by the CTM move independent AD leaves."""
    tensors = [env.psi[site] for site in env.sites()]
    tensors += [getattr(env[site], name)
                for site in env.sites() for name in ENV_FIELDS]
    leaves = [tensor._data for tensor in tensors]
    for leaf in leaves:
        leaf.requires_grad_(True)
    return leaves


def _output_data(env):
    """Collect the environment and nontrivial projectors in fixed order."""
    tensors = [getattr(env[site], name)
               for site in env.sites() for name in ENV_FIELDS]
    tensors += [getattr(env.proj[site], name)
                for site in env.sites() for name in PROJ_FIELDS
                if getattr(env.proj[site], name) is not None]
    return [tensor._data for tensor in tensors]


def _weighted_loss(outputs):
    """A deterministic cotangent that probes every element of every output."""
    torch = pytest.importorskip("torch")
    loss = outputs[0].new_zeros(())
    for tensor_index, tensor in enumerate(outputs, start=1):
        weights = torch.arange(
            1, tensor.numel() + 1, dtype=tensor.dtype,
            device=tensor.device)
        loss = loss + tensor_index * (tensor.reshape(-1) * weights).sum()
    return loss


def _run_update(base_env, *, move, parallelism, devices=("cpu", "cpu")):
    from yastn.tn.fpeps.envs._env_ctm_dist_mp_AD import (
        get_or_create_pool, update_AD_)

    env = base_env.clone()
    leaves = _input_leaves(env)
    devices = list(devices)
    pool = get_or_create_pool(devices, env.config)
    submitted_forward_jobs = {"stage12": [], "stage3": []}
    original_submit = pool.submit

    def recording_submit(rank, payload):
        if payload[0].endswith("_fwd"):
            stage = payload[0].removesuffix("_fwd")
            extra = payload[2]
            job = tuple(extra["pairs"]) if stage == "stage12" else extra["move"]
            submitted_forward_jobs[stage].append((rank, job))
        return original_submit(rank, payload)

    pool.submit = recording_submit
    try:
        update_AD_(
            env,
            opts_svd={"policy": "fullrank", "D_total": 2, "tol": 1e-12,
                      "fix_signs": True},
            moves=move,
            method="2x2",
            devices=devices,
            use_qr=False,
            parallelism=parallelism,
        )
        outputs = _output_data(env)
        _weighted_loss(outputs).backward()
    finally:
        pool.submit = original_submit

    detached_outputs = [tensor.detach().clone() for tensor in outputs]
    assert all(leaf.grad is not None for leaf in leaves)
    gradients = [leaf.grad.detach().clone() for leaf in leaves]
    return detached_outputs, gradients, submitted_forward_jobs


@pytest.mark.parametrize("move", ["h", "v"])
@pytest.mark.parametrize("parallelism", ["auto", "intra_site"])
def test_one_site_intra_site_parallel_cpu_forward_and_backward(
        move, parallelism):
    """Intra-site dispatch preserves one-site CTM outputs and gradients."""
    torch = pytest.importorskip("torch")
    base_env = _make_env()

    # Finish backward before enabling the alternative dispatch.  Dropping the
    # first graph also lets the persistent workers release their saved graphs.
    outputs_ref, gradients_ref, jobs_ref = _run_update(
        base_env, move=move, parallelism="sites")
    gc.collect()

    outputs_parallel, gradients_parallel, jobs_parallel = _run_update(
        base_env, move=move, parallelism=parallelism)

    assert {rank for jobs in jobs_ref.values() for rank, _ in jobs} == {0}
    assert {rank for jobs in jobs_parallel.values() for rank, _ in jobs} == {0, 1}

    assert len(outputs_parallel) == len(outputs_ref)
    for actual, expected in zip(outputs_parallel, outputs_ref):
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)

    assert len(gradients_parallel) == len(gradients_ref)
    for actual, expected in zip(gradients_parallel, gradients_ref):
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)


def test_intra_site_policy_degrades_to_sites_with_one_worker():
    """Do not duplicate the fused halves when no second worker can help."""
    base_env = _make_env()
    _, _, jobs = _run_update(
        base_env, move="h", parallelism="intra_site", devices=("cpu",))

    assert jobs["stage12"] == [(0, ("rh", "lh"))]
    assert jobs["stage3"] == [(0, "l"), (0, "r")]


@pytest.mark.parametrize("move", ["h", "v"])
@pytest.mark.parametrize("parallelism", ["auto", "intra_site"])
def test_two_site_directional_parallel_cpu_forward_and_backward(
        move, parallelism):
    """Directional Stage-3 jobs use spare ranks without changing the map."""
    torch = pytest.importorskip("torch")
    base_env = _make_env(n_sites=2)
    devices = ("cpu", "cpu", "cpu")

    outputs_ref, gradients_ref, jobs_ref = _run_update(
        base_env, move=move, parallelism="sites", devices=devices)
    gc.collect()

    outputs_parallel, gradients_parallel, jobs_parallel = _run_update(
        base_env, move=move, parallelism=parallelism, devices=devices)

    # Site scheduling has one Stage-12 job per site and pins both directional
    # Stage-3 jobs to that rank. Auto splits only enough projector jobs to use
    # the spare worker; intra_site splits both sites into independent pairs.
    pairs = ("rh", "lh") if move == "h" else ("tv", "bv")
    submoves = ("l", "r") if move == "h" else ("t", "b")
    assert jobs_ref["stage12"] == [(0, pairs), (1, pairs)]
    if parallelism == "auto":  # 2 leftover sites need 4 pair jobs > 3 ranks: no split
        assert jobs_parallel["stage12"] == [(0, pairs), (1, pairs)]
    else:
        assert jobs_parallel["stage12"] == [
            (0, (pairs[0],)), (1, (pairs[1],)),
            (2, (pairs[0],)), (0, (pairs[1],)),
        ]
    assert jobs_ref["stage3"] == [
        (0, submoves[0]), (0, submoves[1]),
        (1, submoves[0]), (1, submoves[1]),
    ]
    assert jobs_parallel["stage3"] == [
        (0, submoves[0]), (1, submoves[1]),
        (2, submoves[0]), (0, submoves[1]),
    ]

    assert len(outputs_parallel) == len(outputs_ref)
    for actual, expected in zip(outputs_parallel, outputs_ref):
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)

    assert len(gradients_parallel) == len(gradients_ref)
    for actual, expected in zip(gradients_parallel, gradients_ref):
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize(("n_sites", "n_ranks", "n_split"),
                         [(38, 16, 6), (38, 8, 0), (42, 4, 2), (1, 2, 1), (3, 4, 0)])
def test_assign_jobs_balances_load(n_sites, n_ranks, n_split):
    """'auto' splits the leftover sites only when their pair jobs fit one per
    rank; every rank then holds the same whole-site jobs plus at most one pair
    job, and Stage-3 jobs are dealt evenly."""
    from collections import Counter
    from yastn.tn.fpeps.envs._env_ctm_dist_mp_AD import _assign_jobs

    stage12, stage3 = _assign_jobs(n_sites, n_ranks, "auto")
    assert sorted((i, p) for i, p, _ in stage12 if p is not None) == [
        (i, p) for i in range(n_sites - n_split, n_sites) for p in (0, 1)]
    assert sorted(i for i, p, _ in stage12 if p is None) == list(range(n_sites - n_split))
    whole = Counter(r for _, p, r in stage12 if p is None)
    split = Counter(r for _, p, r in stage12 if p is not None)
    assert max(whole.values(), default=0) - min(whole.get(r, 0) for r in range(n_ranks)) <= (n_split == 0)
    assert max(split.values(), default=0) <= 1
    load3 = Counter(stage3)
    assert len(stage3) == 2 * n_sites and max(load3.values()) - min(load3.get(r, 0) for r in range(n_ranks)) <= 1
    # 'sites' keeps all jobs of a site on one rank.
    stage12, stage3 = _assign_jobs(n_sites, n_ranks, "sites")
    assert [r for _, _, r in stage12] == [stage3[2 * i] for i in range(n_sites)] == [stage3[2 * i + 1] for i in range(n_sites)]


def test_device_multiplier_keeps_repeated_workers():
    """Multipliers expand in place and every entry contributes a rank."""
    from yastn.tn.fpeps.envs._ctm_opts import _normalize_devices
    assert _normalize_devices(["cuda*2", "cuda:1", "cuda:1", "h:1/cuda:0*2", "h:1/cuda"]) == (
        "cuda:0", "cuda:0", "cuda:1", "cuda:1", "h:1/cuda:0", "h:1/cuda:0", "h:1/cuda:0")
    assert _normalize_devices(["cuda:0", "cuda:0*2", "cuda:00"]) == ("cuda:0",) * 4
    assert _normalize_devices(["cpu", "cpu*2", "h:1/cuda", "h:1/cuda:0"]) == ("cpu",) * 3 + ("h:1/cuda:0",) * 2
    with pytest.raises(yastn.YastnError, match="positive"):
        _normalize_devices(["cpu", "cuda:0*0"])


@pytest.mark.parametrize("dev", ["cuda:0", "h:1/cuda:0"])
def test_shared_gpu_survives_fixed_point_dispatch(monkeypatch, dev):
    from types import SimpleNamespace
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist
    from yastn.tn.fpeps.envs._ctm_opts import make_ctm_opts, make_fixed_point_opts
    opts = make_ctm_opts(devices=[dev + "*2"])
    assert make_ctm_opts(opts, max_sweeps=5).devices == (dev, dev)
    fp = make_fixed_point_opts(devices=[dev, "cuda:1", dev])
    seen = []
    monkeypatch.setattr(dist, "update_core_AD_", lambda env, opts, move, devices: seen.append(tuple(devices)))
    dist.fp_update_(SimpleNamespace(), fp.fp, devices=list(fp.devices))
    assert seen == [(dev, "cuda:1", dev)] * len(fp.fp.moves)


def test_non_ad_dist_rejects_remote_and_shared_gpu_devices():
    from yastn.tn.fpeps.envs._env_ctm_dist_mp import _validate_devices_list
    for devices in (["cuda:0", "cuda:0"], ["cpu", "h:1/cpu"]):
        with pytest.raises(yastn.YastnError, match="AD pool"):
            _validate_devices_list(devices)
    _validate_devices_list(["cpu", "cpu"])


def test_pool_construction_failure_leaves_no_worker(monkeypatch):
    """A link failing to start (here: no authkey) shuts down the workers already started."""
    import multiprocessing
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist
    monkeypatch.delenv("YASTN_DIST_CTM_AUTHKEY", raising=False)
    before = set(multiprocessing.active_children())
    with pytest.raises(yastn.YastnError, match="YASTN_DIST_CTM_AUTHKEY"):
        dist._DistCTMPool(("cpu", "localhost:1/cpu"), dist._config_descriptor(_make_env().config))
    assert set(multiprocessing.active_children()) <= before


def test_pool_shutdown_ends_reader_threads():
    """Shutting a pool down ends the reader thread of each of its workers."""
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist
    pool = dist._DistCTMPool(("cpu", "cpu"), dist._config_descriptor(_make_env().config))
    readers = [link.reader for link in pool.links]
    pool.shutdown()
    assert not any(t.is_alive() for t in readers)


def test_channel_failures_are_loud(monkeypatch):
    """A failed reply read raises in wait(); a failed send closes the connection (peer sees EOF)."""
    from multiprocessing import Pipe
    from yastn._mp_logging import stop_parent_log_listener
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist
    monkeypatch.setattr(dist, "_LocalLink", lambda *args: None)
    pool = dist._DistCTMPool(("cpu",), {})
    stop_parent_log_listener(pool.log_listener)
    dist._start_reader(lambda: 1 / 0, pool.inbox, None)
    for _ in range(2):  # sticky
        with pytest.raises(RuntimeError, match="ZeroDivisionError"):
            pool.wait(1)
    a, b = Pipe()
    q = dist._ConnQueue(a)
    try:
        q.put(lambda: 0)  # not picklable
        assert b.poll(30)
        with pytest.raises(EOFError):
            b.recv()
    finally:
        q.close()
        b.close()


def test_remote_payload_ownership():
    """A reconstructed tensor must outlive changes to its receive buffer."""
    from multiprocessing import Pipe
    import torch
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist

    a, b = Pipe()
    sender, receiver = dist._ConnQueue(a), dist._ConnQueue(b)
    try:
        expected = torch.tensor([1 + 2j, 3 + 4j])
        sender.put((expected.conj(), expected.numpy()))
        assert b.poll(5)
        t, array = receiver.get()
        first, second = dist._recv_payload(t), dist._recv_payload(array)
        t.zero_()
        array.fill(0)
        torch.testing.assert_close(first, expected.conj())
        torch.testing.assert_close(second, expected)
    finally:
        sender.close()
        receiver.close()


def test_remote_disconnect_between_frames():
    """A peer disconnecting after metadata must not deliver a partial tensor."""
    from multiprocessing import Pipe
    import torch
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist

    a, b = Pipe()
    receiver = dist._ConnQueue(a)
    try:
        with b:
            meta, data = dist._dumps_portable(torch.tensor([1 + 2j, 3 + 4j]))
            b.send([meta.nbytes, data.nbytes])
            b.send_bytes(meta)
        with pytest.raises(EOFError):
            receiver.get()
    finally:
        receiver.close()


def test_remote_queue_close_unblocks_sender():
    from multiprocessing import Pipe
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist
    for size in (0, 8 * 1024 ** 2):
        a, b = Pipe()
        with b:
            q = dist._ConnQueue(a)
            if size:
                q.put(bytes(size))  # peer never drains the socket
            q.close()
            assert not q.sender.is_alive()
            assert a.closed


def test_workers_sharing_a_gpu_get_an_mps_thread_limit(monkeypatch):
    """W workers on one GPU ('cuda:k*W') each get CUDA_MPS_ACTIVE_THREAD_PERCENTAGE
    = 100/W; a lone worker, a CPU worker or a user-set value is left alone."""
    from yastn._mp_logging import stop_parent_log_listener
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist

    shares = []
    monkeypatch.setattr(dist, "_LocalLink", lambda mctx, rank, dev, args, inbox: shares.append((dev, args[-1])))
    monkeypatch.setattr(dist, "_RemoteLink", lambda addr, rank, dev, args, inbox: shares.append((dev, args[-1])))
    pool = dist._DistCTMPool(("cuda:0", "cuda:0", "cuda:1", "h:1/cuda:0", "h:1/cuda:0", "cpu"), {})
    stop_parent_log_listener(pool.log_listener)
    assert shares == [("cuda:0", 2), ("cuda:0", 2), ("cuda:1", 1), ("cuda:0", 2), ("cuda:0", 2), ("cpu", 1)]
    assert dist._mps_thread_limit("cuda:0", 4, {}) == "25"
    assert dist._mps_thread_limit("cuda:0", 3, {}) == "33"
    assert dist._mps_thread_limit("cuda:0", 1, {}) is None
    assert dist._mps_thread_limit("cpu", 2, {}) is None
    assert dist._mps_thread_limit("cuda:0", 2, {"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "60"}) is None


def test_remote_workers_match_local_forward_and_backward(monkeypatch):
    """A worker reached through serve_workers (here on localhost) gives the
    same outputs and gradients as a local worker; clients that close early,
    use a wrong key or stay silent do not stop the server."""
    import multiprocessing
    import socket
    import time
    from multiprocessing.connection import AuthenticationError, Client
    torch = pytest.importorskip("torch")
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist

    monkeypatch.setenv("YASTN_DIST_CTM_AUTHKEY", "test")
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    server = multiprocessing.get_context("spawn").Process(
        target=dist.serve_workers, args=(port,), kwargs={"auth_timeout": 2})
    server.start()
    silent = None
    try:
        for _ in range(60):  # wait for the server
            try:
                silent = socket.create_connection(("localhost", port))
                break
            except ConnectionRefusedError:
                time.sleep(1)
        socket.create_connection(("localhost", port)).close()
        with pytest.raises((AuthenticationError, EOFError, ConnectionError)):
            Client(("localhost", port), authkey=b"wrong")
        silent.settimeout(6)
        assert silent.recv(4096)  # server challenge
        while silent.recv(4096):  # deadline must close even a silent client
            pass
        base_env = _make_env(n_sites=2)
        outputs_ref, gradients_ref, _ = _run_update(
            base_env, move="h", parallelism="sites")
        gc.collect()
        outputs, gradients, jobs = _run_update(
            base_env, move="h", parallelism="sites",
            devices=("cpu", f"localhost:{port}/cpu"))
        assert {rank for rank, _ in jobs["stage12"]} == {0, 1}
        remote = dist._pool.links[1]
        dist._shutdown_pool_on_exit()
        assert not remote.reader.is_alive()
        assert not remote.q.sender.is_alive()
        for actual, expected in zip(outputs + gradients,
                                    outputs_ref + gradients_ref):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        dist._shutdown_pool_on_exit()
        if silent is not None:
            silent.close()
        server.terminate()
        server.join()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"moves": "l"}, "simultaneous 'h' and 'v' moves"),
        ({"method": "1x2"}, "2x2 projector method"),
        ({"checkpoint_move": "nonreentrant"}, "checkpoint_move"),
    ],
)
def test_distributed_ad_rejects_unsupported_options_before_dispatch(
        kwargs, message):
    """The AD path must not silently ignore serial-only CTM features."""
    from yastn.tn.fpeps.envs._env_ctm_dist_mp_AD import update_AD_

    env = _make_env()
    with pytest.raises(yastn.YastnError, match=message):
        update_AD_(env, devices=["cpu", "cpu"], **kwargs)


def _basis_data(env):
    return [getattr(lattice[site], name)._data
            for lattice in (env.si_X, env.si_Y)
            for site in env.sites() for name in PROJ_FIELDS
            if getattr(lattice[site], name) is not None]


def test_metadata_cache_roundtrips_symmetries_and_statistics():
    """Same-shaped tensors retain their own configuration in worker payloads."""
    from yastn.tn.fpeps.envs._env_ctm_dist_mp_AD import _split_tensor

    for sym, fermionic in (('U1', False), ('Z2', False), ('Z2', True)):
        config = yastn.make_config(backend='torch', sym=sym, fermionic=fermionic)
        leg = yastn.Leg(config, s=1, t=(0, 1), D=(1, 1))
        tensor = yastn.eye(config, legs=leg, isdiag=False)
        data, meta = _split_tensor(tensor)
        restored = yastn.Tensor.from_dict({**meta, 'data': data}, config=config)
        assert (restored - tensor).norm().item() == 0


@pytest.mark.parametrize('use_qr', [False, True])
@pytest.mark.parametrize('recycle_grad', [False, True])
@pytest.mark.parametrize('parallelism', ['sites', 'intra_site', 'auto'])
def test_si_recycled_sweeps_match_serial_outputs_and_gradients(
        use_qr, recycle_grad, parallelism):
    """Recycled bases and their gradients survive worker/rank boundaries."""
    from yastn.tn.fpeps.envs import make_ctm_opts
    from yastn.tn.fpeps.envs._env_ctm_dist_mp_AD import update_AD_

    torch = pytest.importorskip('torch')
    base = _make_env(n_sites=2)
    opts = make_ctm_opts(
        opts_svd={'D_total': 2, 'tol': 1e-12, 'fix_signs': True},
        moves='hv', method='2x2', use_qr=use_qr,
        opts_si={'enabled': True, 'oversampling': 1, 'niter': 2,
                 'tol': 0., 'recycle_grad': recycle_grad})
    # Give both paths identical initial subspaces, independent of worker RNG.
    with torch.no_grad():
        base.update_(opts=opts)

    results = []
    for distributed in (False, True):
        env = base.clone()
        leaves = _input_leaves(env)
        for _ in range(2):
            if distributed:
                update_AD_(env, opts=opts, devices=['cpu'] * 3,
                           parallelism=parallelism)
            else:
                env.update_(opts=opts)
        bases = _basis_data(env)
        assert all(x.requires_grad == recycle_grad for x in bases)
        outputs = _output_data(env)
        loss = _weighted_loss(outputs + (bases if recycle_grad else []))
        # FP Neumann iterations reuse the same saved worker graphs.
        gradients = torch.autograd.grad(loss, leaves, retain_graph=True)
        repeated = torch.autograd.grad(loss, leaves)
        for actual, expected in zip(repeated, gradients):
            torch.testing.assert_close(actual, expected)
        results.append(([x.detach().clone() for x in outputs + bases],
                        gradients, env._si_age.copy()))

    actual, expected = results[1], results[0]
    for a, e in zip(actual[0], expected[0]):
        torch.testing.assert_close(a, e, rtol=1e-9, atol=1e-10)
    for a, e in zip(actual[1], expected[1]):
        torch.testing.assert_close(a, e, rtol=1e-8, atol=1e-9)
    assert actual[2].keys() == expected[2].keys()
    for key, state in actual[2].items():
        reference = expected[2][key]
        assert state.age == reference.age == 3
        assert state.niter == reference.niter
        assert state.rank == reference.rank
        assert state.bases == reference.bases
        assert state.error == pytest.approx(reference.error, abs=1e-12)


def test_si_fresh_bases_and_skip_schedule_in_distributed_iteration():
    """No-grad convergence initializes X/Y and returns diagnostics each sweep."""
    from yastn.tn.fpeps.envs._env_ctm_dist_mp_AD import iterate_AD_, fp_update_
    from yastn.tn.fpeps.envs import make_ctm_opts

    env = _make_env()
    opts = make_ctm_opts(
        opts_svd={'D_total': 2}, devices=['cpu', 'cpu'], max_sweeps=2,
        use_qr=False, opts_si={'enabled': True, 'oversampling': 1,
                              'niter': 2, 'warmup': 0, 'tol': 1e100,
                              'skip_SI_update': True})
    iterator = iterate_AD_(env, opts=opts)
    assert next(iterator).sweeps == 1
    assert len(env._si_age) == 4
    first = env._si_age.copy()
    assert all(s.age == 1 and s.niter > 0 for s in first.values())
    assert all(not x.requires_grad for x in _basis_data(env))
    assert next(iterator).sweeps == 2
    assert all(s.age == 2 and s.niter == 0 for s in env._si_age.values())
    assert all(s.error == first[key].error for key, s in env._si_age.items())
    # The FP dispatcher must honor SI with multiple devices, too.
    fp_update_(env, opts)
    assert all(s.age == 3 for s in env._si_age.values())


@pytest.mark.parametrize('sym', ['Z2', 'U1'])
@pytest.mark.parametrize('use_qr', [False, True])
def test_si_symmetric_redistribution_matches_serial(sym, use_qr):
    """Worker serialization preserves charge sectors and redistribution state."""
    from yastn.tn.fpeps.envs import make_ctm_opts
    from yastn.tn.fpeps.envs._env_ctm_dist_mp_AD import update_AD_

    torch = pytest.importorskip('torch')
    base = _make_env(sym=sym)
    opts = make_ctm_opts(
        opts_svd={'D_total': 2, 'tol': 0}, use_qr=use_qr,
        opts_si={'enabled': True, 'oversampling': 4, 'niter': 3,
                 'tol': 0, 'redistribute_sectors': True,
                 'refinement': 'sector_dimensions',
                 'warmup': 0, 'redistribute_frequency': 1})
    with torch.no_grad():
        base.update_(opts=opts)
        serial, distributed = base.clone(), base.clone()
        for _ in range(2):
            serial.update_(opts=opts)
            update_AD_(distributed, opts=opts, devices=['cpu', 'cpu'])
    assert distributed.is_consistent()
    for actual, expected in zip(_output_data(distributed), _output_data(serial)):
        torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-9)
    for key, state in distributed._si_age.items():
        assert state.age == serial._si_age[key].age == 3
        assert state.rank == serial._si_age[key].rank


def test_fp_si_convergence_uses_distributed_workers(monkeypatch):
    """SI forward convergence must honor an explicit multi-device selection."""
    from yastn.tn.fpeps.envs import make_ctm_opts
    from yastn.tn.fpeps.envs.fixed_pt import FixedPoint

    env = _make_env()
    opts = make_ctm_opts(
        opts_svd={'D_total': 2}, max_sweeps=2, corner_tol=None,
        log_sectors=True, use_qr=False, opts_si={'enabled': True, 'niter': 2})

    def unexpected_serial(*args, **kwargs):
        pytest.fail('SI convergence fell back to serial CTM')

    monkeypatch.setattr(env, 'ctmrg_', unexpected_serial)
    result, _, _, _, _ = FixedPoint.get_converged_env(
        env, opts, devices=['cpu', 'cpu'])
    assert result is env
    assert all(state.age == 2 for state in env._si_age.values())


def test_predict_k_block_reaches_workers_as_serial_prediction(monkeypatch):
    """predict_k_block on: each pair's worker job gets the serial path's
    prediction; off (default): opts_svd reaches the workers unchanged."""
    from yastn.tn.fpeps.envs._env_ctm_dist_mp_AD import (
        get_or_create_pool, update_AD_, _projector_pair_sites)

    opts_svd = {"policy": "randomized", "D_total": 4, "tol": 1e-12, "k_block": 7}
    kw = dict(opts_svd=opts_svd, moves="hv", method="2x2", use_qr=False)
    base = _make_env(n_sites=2, sym='U1')
    base.update_(**kw)  # projector history
    assert all(getattr(base.proj[s], n) is not None for s in base.sites() for n in PROJ_FIELDS)

    serial = {}
    orig_set = fpeps.EnvCTM._set_projector_pair_

    def recording_set(env, site0, name0, site1, name1, r0, r1, opts, k_block=None):
        serial[(site0, name0)] = k_block
        return orig_set(env, site0, name0, site1, name1, r0, r1, opts, k_block=k_block)

    monkeypatch.setattr(fpeps.EnvCTM, "_set_projector_pair_", recording_set)
    base.clone().update_(**kw)
    monkeypatch.undo()
    assert len(serial) == 8 and all(isinstance(k, dict) for k in serial.values())

    devices = ["cpu", "cpu"]
    pool = get_or_create_pool(devices, base.config)
    orig_submit = pool.submit
    for predict in (False, True):
        env, jobs = base.clone(), []

        def recording_submit(rank, payload, jobs=jobs):
            if payload[0] == "stage12_fwd":
                jobs.append(payload[2])
            return orig_submit(rank, payload)

        pool.submit = recording_submit
        try:  # 'sites': one job per site, env.sites() order, per move
            update_AD_(env, devices=devices, parallelism="sites", predict_k_block=predict, **kw)
        finally:
            pool.submit = orig_submit
        assert len(jobs) == 2 * len(env.sites())
        assert all(e['opts_svd']['k_block'] == 7 for e in jobs)
        if not predict:
            assert all('k_blocks' not in e for e in jobs)
            continue
        got = {}
        for site, e in zip(env.sites() * 2, jobs):
            for pair, kb in zip(e['pairs'], e['k_blocks']):
                got[_projector_pair_sites(env, site, pair)[:2]] = kb
        assert got == serial


def test_k_capped_sector_count():
    """A sector counts as k-capped when all k computed values are kept and k < block rank."""
    config = yastn.make_config(backend="torch", sym='U1', default_device="cpu",
                               default_dtype="float64")
    config.backend.random_seed(seed=1)
    leg = yastn.Leg(config, s=1, t=(0, 1, 2), D=(5, 5, 1))
    a = yastn.rand(config, legs=(leg, leg.conj()))
    for k_block, expected in ((2, 2), (10, 0)):  # the D=1 sector is never capped
        kcap = []
        a.svd_with_truncation(axes=(0, 1), policy='randomized', k_block=k_block, kcap_out=kcap)
        assert kcap == [expected]


def test_predict_k_block_capped_pair_falls_back_to_fixed_k(monkeypatch):
    """A predicted k_block that caps a sector is redone at the fixed k_block:
    env and projectors equal the predict-off run, and no capped sector survives."""
    torch = pytest.importorskip("torch")
    from yastn.tn.fpeps.envs._env_ctm_dist_mp_AD import update_AD_

    opts_svd = {"policy": "randomized", "D_total": 4, "tol": 1e-12, "k_block": 7}
    kw = dict(opts_svd=opts_svd, moves="hv", method="2x2", use_qr=False)
    base = _make_env(n_sites=2, sym='U1')
    base.update_(**kw)  # projector history
    devices = ["cpu", "cpu"]

    ref = base.clone()
    update_AD_(ref, devices=devices, **kw)  # predict off: unchanged, nothing redone
    assert ref.k_fallback == 0 and ref.k_capped == 0

    fresh = _make_env(n_sites=2, sym='U1')  # no projector history: already at the fixed k, nothing redone
    update_AD_(fresh, devices=devices, predict_k_block=True, **kw)
    assert fresh.k_fallback == 0

    predict = fpeps.EnvCTM._predict_pair_k_block
    monkeypatch.setattr(fpeps.EnvCTM, "_predict_pair_k_block",  # forces capping
                        lambda *a, **k: {t: 1 for t in predict(*a, **k)})
    env = base.clone()
    update_AD_(env, devices=devices, predict_k_block=True, **kw)
    assert env.k_fallback > 0 and env.k_capped == 0
    for a, b in zip(_output_data(env), _output_data(ref)):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-13)


# Slices inside the workers (CTMOpts.halves_slices / absorb_slices / slice_devices): each worker runs a slice
# pool of its own; two names of the CPU device give two slice workers.
NESTED = {'halves': 'einsum', 'halves_slices': 2, 'absorb': 'einsum', 'absorb_slices': 2, 'slice_devices': ('cpu', 'cpu:0')}
NESTED_SVD = {"policy": "fullrank", "D_total": 6, "tol": 1e-12, "fix_signs": True}


def _dl_env():
    """1x2 fermionic environment with physical legs: DoublePepsTensor sites, which the sliced einsum path covers."""
    config = yastn.make_config(backend="torch", sym='U1', fermionic=True, default_device="cpu")
    config.backend.random_seed(seed=1)
    leg, phys = yastn.Leg(config, s=1, t=(0, 1), D=(2, 2)), yastn.Leg(config, s=1, t=(0, 1), D=(1, 1))
    g = fpeps.SquareLattice(dims=(1, 2), boundary="infinite")
    kets = {s: yastn.rand(config, legs=(leg, leg, leg.conj(), leg.conj(), phys)) for s in g.sites()}
    env_leg = yastn.Leg(config, s=1, t=(-1, 0, 1), D=(2, 3, 2))
    return fpeps.EnvCTM(fpeps.Peps(g, tensors=kets), init="rand", leg=env_leg)


def _n_children(pid):
    """Number of direct child processes of ``pid`` (Linux /proc)."""
    import os
    n = 0
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                with open(f'/proc/{d}/stat') as f:
                    n += int(f.read().rsplit(')', 1)[1].split()[1]) == pid
            except OSError:
                pass
    return n


def _two_sweeps(base, devices=None, record=None, opts_svd=NESTED_SVD, **kwargs):
    """Two 'hv' sweeps (serial without devices); outputs, gradients, and the gradients of a second backward.
    ``record``: a list that collects ``(stage, extra)`` of every stage forward submitted to the workers."""
    torch = pytest.importorskip("torch")
    from yastn.tn.fpeps.envs._env_ctm_dist_mp_AD import update_AD_, get_or_create_pool
    env = base.clone()
    if record is not None:
        pool = get_or_create_pool(list(devices), env.config)
        submit = pool.submit
        def recording_submit(rank, payload):
            if payload[0].endswith("_fwd"):
                record.append((payload[0].removesuffix("_fwd"), payload[2]))
            return submit(rank, payload)
        pool.submit = recording_submit
    ts = [env.psi.ket[s] for s in env.sites()] + [getattr(env[s], n) for s in env.sites() for n in ENV_FIELDS]
    leaves = [t._data.requires_grad_(True) for t in ts]
    for _ in range(2):
        if devices:
            update_AD_(env, opts_svd=opts_svd, moves='hv', method='2x2', devices=list(devices), use_qr=False,
                       parallelism='sites', **kwargs)
        else:
            env.update_(opts_svd=NESTED_SVD, moves='hv', method='2x2', use_qr=False, halves='einsum', **kwargs)
    outputs = _output_data(env)
    loss = _weighted_loss(outputs)
    grads = torch.autograd.grad(loss, leaves, retain_graph=True)
    repeated = torch.autograd.grad(loss, leaves)  # the fixed-point backward applies the same VJP many times
    if record is not None:
        pool.submit = submit
    return [x.detach().clone() for x in outputs], list(grads), list(repeated)


@pytest.mark.parametrize('checkpoint', [False, True])
@pytest.mark.parametrize('svd_devices', [None, ('cpu', 'cpu')])
def test_nested_slice_pool_matches_serial(checkpoint, svd_devices):
    """Workers slicing their halves and new edges over their own slice pools (recompute or keep), with and
    without the block SVDs spread over ``svd_devices``: outputs and gradients equal the unsliced serial sweeps;
    the main process starts no slice pool; the stage-12 jobs carry ``svd_devices`` to the workers."""
    torch = pytest.importorskip("torch")
    from yastn.tensor._oe_blocksparse_mp import _pool_registry
    base = _dl_env()
    ref, gref, _ = _two_sweeps(base)
    pools = set(_pool_registry)
    kw = {**NESTED, 'halves_checkpoint': checkpoint, 'absorb_checkpoint': checkpoint}
    osvd = {**NESTED_SVD, 'svd_devices': svd_devices} if svd_devices else NESTED_SVD
    record = []
    out, grads, repeated = _two_sweeps(base, ('cpu', 'cpu'), record=record, opts_svd=osvd, **kw)
    assert set(_pool_registry) == pools
    # the workers were asked to slice (and to spread their SVDs), not only gave the serial numbers
    s12 = [e for s, e in record if s == 'stage12']
    s3 = [e for s, e in record if s == 'stage3']
    assert s12 and s3
    assert all(e['halves'].get('slices') == 2 and tuple(e['halves'].get('devices')) == NESTED['slice_devices']
               for e in s12)
    assert all(e['absorb'] == 'einsum' and e['absorb_slices'] == 2 for e in s3)
    if svd_devices:
        assert all(tuple(e['opts_svd'].get('svd_devices')) == svd_devices for e in s12)
    assert len(out) == len(ref)
    for a, b in zip(out + grads + repeated, ref + gref + gref):  # summation order differs: rounding
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10 * (b.abs().max().item() or 1.0))


def test_nested_slice_pool_worker_exits_after_shutdown():
    """A worker that started a slice pool of its own exits by itself, with code 0, after 'shutdown'
    (a spawned process joins its non-daemon children before atexit, so the worker shuts its pools down)."""
    import time
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist
    _two_sweeps(_dl_env(), ('cpu', 'cpu'), **NESTED)
    procs = [link.proc for link in dist._pool.links]
    assert all(_n_children(p.pid) >= 2 for p in procs)  # each worker runs its own slice pool
    t0 = time.monotonic()
    dist._shutdown_pool_on_exit()
    assert time.monotonic() - t0 < 9  # a worker still alive is joined for 10 s, then terminated
    assert [p.exitcode for p in procs] == [0, 0]


def test_remote_worker_with_nested_slice_pool(monkeypatch):
    """A worker reached through serve_workers (localhost) slices over a slice pool on its own node:
    outputs and gradients equal the unsliced serial sweeps."""
    import multiprocessing
    import socket
    torch = pytest.importorskip("torch")
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist
    monkeypatch.setenv("YASTN_DIST_CTM_AUTHKEY", "test")
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    server = multiprocessing.get_context("spawn").Process(target=dist.serve_workers, args=(port,))
    server.start()
    try:
        base = _dl_env()
        ref, gref, _ = _two_sweeps(base)
        record = []
        out, grads, _ = _two_sweeps(base, ('cpu', f'localhost:{port}/cpu'), record=record, **NESTED,
                                    halves_checkpoint=True, absorb_checkpoint=True)
        assert any(e['halves'].get('slices') == 2 for s, e in record if s == 'stage12')
        for a, b in zip(out + grads, ref + gref):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-11 * (b.abs().max().item() or 1.0))
        link = dist._pool.links[1]
        dist._shutdown_pool_on_exit()
        assert not link.reader.is_alive()  # the remote worker exited by itself, not by server.terminate()
    finally:
        dist._shutdown_pool_on_exit()
        server.terminate()
        server.join()


def test_host_release_between_sweeps_keeps_the_pool(monkeypatch):
    """release_pool_cache(host=True) (workers and their slice pools drop their host caches) between sweeps:
    every worker is asked for the host release, whose body empties every yastn cache; the same workers stay
    alive and the next sweeps give the same outputs and gradients."""
    torch = pytest.importorskip("torch")
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist
    from yastn.tensor._oe_blocksparse_mp import _release_host_caches
    sent, submit = [], dist._DistCTMPool.submit

    def recording(self, rank, payload):
        sent.append(payload)
        return submit(self, rank, payload)
    monkeypatch.setattr(dist._DistCTMPool, 'submit', recording)
    base = _dl_env()
    try:
        out1, g1, _ = _two_sweeps(base, ('cpu', 'cpu'), **NESTED)
        pool = dist._pool
        sent.clear()
        dist.release_pool_cache(host=True)
        assert [p for p in sent if p[0] == 'empty_cache'] == [('empty_cache', True)] * len(pool.links)
        assert all(link.alive() for link in pool.links)
        a = base.psi.ket[base.sites()[0]]
        a.fuse_legs(axes=((0, 1), 2, 3, 4), mode='hard')   # fills a yastn cache in this process
        assert any(getattr(c, 'currsize', 0) for c in yastn.get_cache_info().values())
        _release_host_caches()
        assert all(getattr(c, 'currsize', 0) == 0 for c in yastn.get_cache_info().values())
        out2, g2, _ = _two_sweeps(base, ('cpu', 'cpu'), **NESTED)
        assert dist._pool is pool and all(link.alive() for link in pool.links)
        for a, b in zip(out2 + g2, out1 + g1):
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-13 * (b.abs().max().item() or 1.0))
    finally:
        dist._shutdown_pool_on_exit()


def test_idle_connection_releases_payloads(monkeypatch):
    """An idle remote connection must release the last completed job."""
    import logging
    from multiprocessing import Pipe
    import queue
    import threading
    import weakref

    import torch
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist

    driver_conn, worker_conn = Pipe()
    driver = dist._ConnQueue(driver_conn)
    inbox = queue.Queue()
    reader = dist._start_reader(driver.get, inbox, None)
    worker = threading.Thread(target=dist._remote_worker_main, args=(worker_conn,), daemon=True)
    released = threading.Event()
    refs = {}

    def watch(name, payload):
        def on_release(_):
            if len(refs) == 3 and all(ref() is None for ref in refs.values()):
                released.set()

        refs[name] = weakref.ref(payload, on_release)

    get, put = dist._ConnQueue.get, dist._ConnQueue.put

    def observe_get(q):
        msg = get(q)
        if q.conn is worker_conn and msg[1] == 'probe_fwd':
            watch('worker input', msg[5][0])  # the data payload; the grad mask follows it
        return msg

    def observe_put(q, msg):
        if q.conn is worker_conn and msg[1] == 'probe_fwd_done':
            watch('worker output', msg[2][0])
        put(q, msg)

    monkeypatch.setattr(dist._ConnQueue, 'get', observe_get)
    monkeypatch.setattr(dist._ConnQueue, 'put', observe_put)
    monkeypatch.setitem(dist._STAGE_COMPUTE, 'probe', lambda args, extra: [args[0] * 2])
    desc = dict(backend='torch', sym='none', default_dtype='float64')
    source = yastn.ones(yastn.make_config(**desc), s=(1, -1), D=(8, 8))
    skeleton, data = dist._serialize_args([source])
    worker.start()
    try:
        driver.put((0, 'cpu', desc, [], False, logging.INFO, {}, 1))
        driver.put((1, 'probe_fwd', False, {}, skeleton, [dist._send_payload(data[0])], (False,)))
        reply = inbox.get(timeout=5)
        assert reply[:2] == (1, 'probe_fwd_done')
        watch('driver reply', reply[2][0])
        torch.testing.assert_close(dist._recv_payload(reply[2][0]), source._data * 2)
        del reply
        gc.collect()
        # Allow the feeder and readers to finish the handoff without sending
        # another command that would overwrite their local variables.
        assert released.wait(5), [key for key, ref in refs.items() if ref() is not None]
    finally:
        driver.put((2, 'shutdown'))
        worker.join(5)
        driver.close()
        reader.join(5)
    assert not worker.is_alive() and not reader.is_alive()


@pytest.mark.parametrize("failure", ["submit", "worker"])
def test_failed_batch_releases_only_its_graphs(failure):
    """Simulate a failing middle job with real CPU worker graphs and queued replies."""
    import torch
    from yastn.tn.fpeps.envs import _env_ctm_dist_mp_AD as dist

    env = _make_env()
    t = env[env.sites()[0]].t
    t._data.requires_grad_(True)

    class Pool:
        def __init__(self):
            self.txn = 0
            self.graphs = [{}, {}]
            self.replies = {}

        def submit(self, rank, payload):
            self.txn += 1
            cmd, *args = payload
            if cmd == 'test_bwd':
                result = dist._stage_bwd_via_saved(args, self.graphs[rank], 'cpu')
                self.replies[self.txn] = ('test_bwd_done', result)
            elif args[1].get("fail"):
                if failure == "submit":
                    raise RuntimeError("injected failure")
                self.replies[self.txn] = ('err', "injected failure")
            else:
                outputs = dist._stage_fwd_worker_impl(
                    t.config, 'cpu', args, lambda tensors, extra: (2 * tensors[0],),
                    self.txn, self.graphs[rank])
                self.replies[self.txn] = ('test_fwd_done', *outputs)
            return self.txn

        def wait(self, txn, total_timeout=None):
            return self.replies.pop(txn)

        def drop_graphs(self, rank, ids):
            for gid in ids:
                self.graphs[rank].pop(gid, None)

    pool = Pool()
    job = (0, {}, [t])
    kept = dist._stage_apply_batched(pool, "test", [job])[0][0]
    for _ in range(3):
        with pytest.raises(RuntimeError, match="injected failure"):
            dist._stage_apply_batched(pool, "test", [job, (1, {"fail": True}, [t]), (1, {}, [t])])
        assert not pool.replies
        assert [set(graphs) for graphs in pool.graphs] == [{1}, set()]
    kept._data.sum().backward()
    torch.testing.assert_close(t._data.grad, torch.full_like(t._data, 2))
