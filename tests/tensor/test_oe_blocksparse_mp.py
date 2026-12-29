"""CPU coverage of the slice worker pool (``_oe_blocksparse_mp``): values and
gradients against the serial contraction.

The public ``contract_with_unroll`` demotes ``devices=['cpu']`` to the serial
path, so these tests call the pool dispatcher directly with two CPU workers.

Cases: single-key with every slice covering the full output in a transposed
layout (shipped without zero-fill), a mix of covering and non-covering slices
(zero-filled fallback in the parent), and an output-unrolled (multi-key)
contraction.

Both pool modes: by default (``keep_graphs``) the workers keep their forward
graphs and repeated backwards of one forward run on them; with
``keep_graphs=False`` or ``checkpoint_loop`` they recompute in every backward
(each slice checkpointed with ``checkpoint_loop``) and keep nothing. Kept graphs
are released with the parent's autograd node and
by ``release_slice_pool_cache``; finalizers queue their drops instead of writing
to the workers' queues.
"""
import gc
import os
import pytest
import yastn

tol = 1e-10

torch_only = pytest.mark.skipif("config.getoption('--backend') != 'torch'",
                                reason="worker pool on cpu requires the torch backend")


@pytest.fixture(scope="module", autouse=True)
def _pool_cleanup():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    yield
    from yastn.tensor._oe_blocksparse_mp import _shutdown_all_pools
    _shutdown_all_pools()


def _legs(cfg):
    leg_i = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    leg_j = yastn.Leg(cfg, s=1, t=(0, 1), D=(4, 4))
    leg_k = yastn.Leg(cfg, s=1, t=(0, 1), D=(3, 2))
    return leg_i, leg_j, leg_k


def _halves(leg):
    """Two slices, each holding half of every sector: each covers all blocks."""
    h = {t: leg[t] // 2 for t in leg.t}
    return [yastn.SlicedLeg(t=list(leg.t), D=[h[t] for t in leg.t],
                            slices={t: slice(0, h[t]) for t in leg.t}),
            yastn.SlicedLeg(t=list(leg.t), D=[leg[t] - h[t] for t in leg.t],
                            slices={t: slice(h[t], leg[t]) for t in leg.t})]


def _mixed(leg):
    """First slice covers all blocks, second only sector (0,)."""
    h = leg[(0,)] // 2
    return [yastn.SlicedLeg(t=[(0,), (1,)], D=[h, leg[(1,)]],
                            slices={(0,): slice(0, h), (1,): slice(0, leg[(1,)])}),
            yastn.SlicedLeg(t=[(0,)], D=[leg[(0,)] - h], slices={(0,): slice(h, leg[(0,)])})]


def _run(cfg, unroll, out_ig, checkpoint):
    from yastn.tensor._oe_blocksparse_mp import _contract_with_sliced_unroll_mp
    leg_i, leg_j, leg_k = _legs(cfg)
    A = yastn.rand(config=cfg, legs=[leg_i, leg_j.conj()], n=0)
    B = yastn.rand(config=cfg, legs=[leg_j, leg_k.conj()], n=0)
    args = (A, ('i', 'j'), B, ('j', 'k'), out_ig)
    path, _ = yastn.get_contraction_path(*args)

    rA, rB = A.clone(), B.clone()
    rA.requires_grad_(True)
    rB.requires_grad_(True)
    ref = yastn.contract_with_unroll(rA, ('i', 'j'), rB, ('j', 'k'), out_ig,
                                     unroll=unroll, optimize=path)
    R = yastn.rand(config=cfg, legs=ref.get_legs(), n=ref.n)
    yastn.vdot(R, ref).backward()

    A.requires_grad_(True)
    B.requires_grad_(True)
    res = _contract_with_sliced_unroll_mp(A, ('i', 'j'), B, ('j', 'k'), out_ig,
                                          unroll=unroll, optimize=path, checkpoint_loop=checkpoint,
                                          keep_graphs=not checkpoint, devices=['cpu'], mp_workers_per_device=2)
    assert float(yastn.norm(res - ref)) < tol
    yastn.vdot(R, res).backward()
    for t, r in ((A, rA), (B, rB)):
        assert float(yastn.norm(t.grad() - r.grad())) < tol
    return res


@torch_only
@pytest.mark.parametrize("checkpoint", [True, False])
@pytest.mark.parametrize("case", ["covering", "mixed", "output_unroll"])
def test_pool_vs_serial(config_kwargs, case, checkpoint):
    cfg = yastn.make_config(sym='U1', **{**config_kwargs, 'default_device': 'cpu'})
    leg_i, leg_j, _ = _legs(cfg)
    out_ig = ('k', 'i')  # differs from the contraction's natural order -> pending transpose
    if case == "covering":
        unroll = {'j': _halves(leg_j)}
    elif case == "mixed":
        unroll = {'j': _mixed(leg_j)}
    else:
        unroll = {'i': yastn.make_sliced_legs(leg_i)}
    res = _run(cfg, unroll, out_ig, checkpoint)
    identity = tuple(range(res.ndim_n))
    if case == "covering":
        assert res.trans != identity, "covering slices should be shipped in their native layout"
    elif case == "mixed":
        assert res.trans == identity, "non-covering slices should fall back to the canonical struct"


def _setup(cfg, case, keep, checkpoint=False):
    """Pool contraction and its serial reference, both differentiable w.r.t.
    fresh copies of the same inputs."""
    from yastn.tensor._oe_blocksparse_mp import _contract_with_sliced_unroll_mp
    leg_i, leg_j, leg_k = _legs(cfg)
    A = yastn.rand(config=cfg, legs=[leg_i, leg_j.conj()], n=0)
    B = yastn.rand(config=cfg, legs=[leg_j, leg_k.conj()], n=0)
    unroll = {'j': _halves(leg_j)} if case == "covering" else {'i': yastn.make_sliced_legs(leg_i)}
    out_ig = ('k', 'i')
    path, _ = yastn.get_contraction_path(A, ('i', 'j'), B, ('j', 'k'), out_ig)
    (a, b), (ra, rb) = [(A.clone(), B.clone()) for _ in range(2)]
    for t in (a, b, ra, rb):
        t.requires_grad_(True)
    res = _contract_with_sliced_unroll_mp(a, ('i', 'j'), b, ('j', 'k'), out_ig, unroll=unroll, optimize=path,
                                          checkpoint_loop=checkpoint, keep_graphs=keep,
                                          devices=['cpu'], mp_workers_per_device=2)
    ref = yastn.contract_with_unroll(ra, ('i', 'j'), rb, ('j', 'k'), out_ig, unroll=unroll, optimize=path)
    return res, ref, (a._data, b._data), (ra._data, rb._data)


def _vjp(out, R, leaves):
    import torch
    return torch.autograd.grad(yastn.vdot(R, out).real, leaves, retain_graph=True)


def _pool():
    from yastn.tensor._oe_blocksparse_mp import _pool_registry
    (pool,) = [p for k, p in _pool_registry.items() if k[0] == ('cpu',) and k[1] == 2]
    return pool


def _assert_close(gs, rs):
    import torch
    for g, r in zip(gs, rs):
        assert float(torch.linalg.norm(g - r)) < tol


@torch_only
@pytest.mark.parametrize("case, keep, checkpoint", [("covering", True, False), ("output_unroll", True, False),
                                                    ("covering", False, False), ("covering", False, True)])
def test_retained_graph_reuse(config_kwargs, case, keep, checkpoint):
    """Several backwards of one forward give the serial gradients. With
    keep_graphs each worker keeps one graph, used by every backward and released
    with the node; by default (also with checkpoint_loop) none is kept."""
    cfg = yastn.make_config(sym='U1', **{**config_kwargs, 'default_device': 'cpu'})
    res, ref, leaves, rleaves = _setup(cfg, case, keep, checkpoint)
    pool = _pool()
    for k in range(3):
        R = yastn.rand(config=cfg, legs=ref.get_legs(), n=ref.n)
        _assert_close(_vjp(res, R, leaves), _vjp(ref, R, rleaves))
        kept = sorted(u for v in pool.retained_graphs().values() for u in v.values())
        assert kept == ([k + 1] * pool.n_workers if keep else []), kept
    del res
    gc.collect()
    assert all(not v for v in pool.retained_graphs().values())


@torch_only
def test_release_slice_pool_cache(config_kwargs):
    """release_slice_pool_cache drops every kept graph while the parent's node is
    alive; a later backward recomputes."""
    from yastn.tensor._oe_blocksparse_mp import release_slice_pool_cache
    cfg = yastn.make_config(sym='U1', **{**config_kwargs, 'default_device': 'cpu'})
    res, ref, leaves, rleaves = _setup(cfg, "output_unroll", keep=True)
    pool = _pool()
    for k in range(2):
        R = yastn.rand(config=cfg, legs=ref.get_legs(), n=ref.n)
        _assert_close(_vjp(res, R, leaves), _vjp(ref, R, rleaves))
        assert all(bool(v) == (k == 0) for v in pool.retained_graphs().values())
        release_slice_pool_cache()
        assert all(not v for v in pool.retained_graphs().values())


@torch_only
def test_finalizer_queues_drops(config_kwargs):
    """Releasing the parent's node does not write to the workers' command queues
    from the finalizer; the queued drops are sent before the next command."""
    cfg = yastn.make_config(sym='U1', **{**config_kwargs, 'default_device': 'cpu'})
    res, ref, leaves, rleaves = _setup(cfg, "covering", keep=True)
    pool = _pool()
    R = yastn.rand(config=cfg, legs=ref.get_legs(), n=ref.n)
    _vjp(res, R, leaves)
    assert any(pool.retained_graphs().values())
    puts = []
    for q in pool.cmd_qs:
        q.put = (lambda put: lambda msg, *a, **k: (puts.append(msg[0]), put(msg, *a, **k))[1])(q.put)
    try:
        del res
        gc.collect()
        assert not puts and len(pool.pending_drops) == pool.n_workers
        assert all(not v for v in pool.retained_graphs().values())
        assert puts.count('drop_graphs') == pool.n_workers and not pool.pending_drops
    finally:
        for q in pool.cmd_qs:
            del q.put


@torch_only
@pytest.mark.parametrize("checkpoint", [True, False])
@pytest.mark.parametrize("case", ["covering", "output_unroll"])
def test_pool_partial_requires_grad(config_kwargs, case, checkpoint):
    """Only A requires grad: the workers make a leaf of A alone (B is plain data there) and the gradient of
    A equals the serial one."""
    from yastn.tensor._oe_blocksparse_mp import _contract_with_sliced_unroll_mp
    cfg = yastn.make_config(sym='U1', **{**config_kwargs, 'default_device': 'cpu'})
    leg_i, leg_j, leg_k = _legs(cfg)
    A = yastn.rand(config=cfg, legs=[leg_i, leg_j.conj()], n=0)
    B = yastn.rand(config=cfg, legs=[leg_j, leg_k.conj()], n=0)
    unroll = {'j': _halves(leg_j)} if case == "covering" else {'i': yastn.make_sliced_legs(leg_i)}
    out_ig = ('k', 'i')
    path, _ = yastn.get_contraction_path(A, ('i', 'j'), B, ('j', 'k'), out_ig)
    a, b, ra, rb = A.clone(), B.clone(), A.clone(), B.clone()
    a.requires_grad_(True)
    ra.requires_grad_(True)
    res = _contract_with_sliced_unroll_mp(a, ('i', 'j'), b, ('j', 'k'), out_ig, unroll=unroll, optimize=path,
                                          checkpoint_loop=checkpoint, keep_graphs=not checkpoint,
                                          devices=['cpu'], mp_workers_per_device=2)
    ref = yastn.contract_with_unroll(ra, ('i', 'j'), rb, ('j', 'k'), out_ig, unroll=unroll, optimize=path)
    assert float(yastn.norm(res - ref)) < tol
    for _ in range(2):  # without checkpoint, the second backward runs on the kept graphs
        R = yastn.rand(config=cfg, legs=ref.get_legs(), n=ref.n)
        _assert_close(_vjp(res, R, (a._data,)), _vjp(ref, R, (ra._data,)))
