"""Non-Abelian contraction policies share the same external tensor structure."""
import pytest

import yastn
from yastn.backend import _recoupling
from yastn.tensor import _contractions, _merging


def test_recoupling_cost_cache(monkeypatch):
    steps = (((1, 0), ((0, 0, (2, 3), 1.),)),)
    outputs = ((0, (3, 2)),)
    yastn.clear_cache()
    for _ in range(2):
        assert _recoupling.can_compose_recoupling(steps, outputs)
        # Repeated packed outputs multiply work, even with identical steps.
        assert not _recoupling.can_compose_recoupling(steps, outputs * 5)
        assert not _recoupling.can_compose_recoupling(
            steps, ((0, 6),) * 5, packed_shapes=((3, 2),) * 5)
    info = yastn.get_cache_info()['recoupling_cost']
    assert (info.hits, info.misses) == (3, 3)
    monkeypatch.setattr(_recoupling, '_UNFUSE_COMPOSITION_MAX_WORK_RATIO', 0)
    assert not _recoupling.can_compose_recoupling(steps, outputs)
    yastn.clear_cache()
    assert yastn.get_cache_info()['recoupling_cost'].currsize == 0


def operands(sym, backend):
    cfg = yastn.make_config(sym=sym, backend=backend)
    assert cfg.tensordot_policy == 'fuse_contracted'
    charges = (0, 1, 2) if sym == 'SU2' else ((0, -1), (0, 1), (1, 0), (2, 0))
    leg = yastn.Leg(cfg, t=charges, D=(2,) + (1,) * (len(charges) - 1))
    a = yastn.rand(cfg, legs=(leg, leg.conj()) * 2, dtype='complex128')
    return a, yastn.rand_like(a)


def contract(a, b, policy):
    cfg = a.config._replace(tensordot_policy=policy)
    return yastn.tensordot(a._replace(config=cfg), b._replace(config=cfg),
                           axes=((0, 3), (1, 2)))


@pytest.mark.parametrize('sym', ['SU2', 'SU2xU1'])
@pytest.mark.parametrize('backend', ['torch', 'np'])
def test_policy_layout_and_gradients(sym, backend, monkeypatch):
    if backend == 'torch':
        torch = pytest.importorskip('torch')
    a, b = operands(sym, backend)
    if backend == 'torch':
        a.requires_grad_()
        b.requires_grad_()
    ranks = []
    kernel = _contractions._tensordot_nf

    def track(x, y, *args):
        ranks.append((x.ndim_n, y.ndim_n))
        return kernel(x, y, *args)

    def forbidden(*args):
        pytest.fail('no_fusion allocated a whole transformed input')

    monkeypatch.setattr(_contractions, '_tensordot_nf', track)
    with monkeypatch.context() as patch:
        patch.setattr(_merging, '_fuse_disjoint_nonabelian_groups', forbidden)
        patch.setattr(_contractions, '_apply_fusion_tree_transpose', forbidden)
        expected = contract(a, b, 'no_fusion')
    assert expected.size > 0 and expected.norm().item() > 0
    if backend == 'torch':
        weight = torch.randn_like(expected.data)
        gradients = torch.autograd.grad(expected.data, (a.data, b.data), weight)
    for policy, rank in (('fuse_contracted', 3), ('fuse_to_matrix', 2)):
        ranks.clear()
        actual = contract(a, b, policy)
        assert ranks == [(rank, rank)]
        assert (actual.struct, actual.hfs, actual.mfs) == (expected.struct, expected.hfs, expected.mfs)
        assert (actual - expected).norm().item() < 1e-10
        if backend == 'torch':
            found = torch.autograd.grad(actual.data, (a.data, b.data), weight)
            for x, y in zip(found, gradients):
                torch.testing.assert_close(x, y, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize('policy', ['no_fusion', 'fuse_contracted', 'fuse_to_matrix'])
def test_policy_native_planner(policy, monkeypatch):
    native = _merging._load_swap_native() if hasattr(_merging, '_load_swap_native') else None
    if not hasattr(native, 'prefix'):
        pytest.skip('Optional C++ fusion extension unavailable')
    a, b = operands('SU2xU1', 'np')
    original = yastn.get_num_threads_cpp()
    try:
        yastn.set_num_threads_cpp(0)
        yastn.clear_cache()
        expected = contract(a, b, policy)
        calls = []
        name = 'plan' if policy == 'no_fusion' else 'prefix'
        function = getattr(native, name)

        def tracked(*args):
            calls.append(name)
            return function(*args)

        monkeypatch.setattr(native, name, tracked)
        yastn.set_num_threads_cpp(1)
        yastn.clear_cache()
        actual = contract(a, b, policy)
        assert calls and expected.norm().item() > 0
        assert actual.struct == expected.struct
        assert (actual - expected).norm().item() < 1e-10
    finally:
        yastn.set_num_threads_cpp(original)
        yastn.clear_cache()


@pytest.mark.parametrize('sym', ['SU2', 'SU2xU1'])
@pytest.mark.parametrize('policy', ['fuse_to_matrix', 'fuse_contracted'])
def test_fusion_with_mask_and_pending_transpose(sym, policy):
    a, b = operands(sym, 'np')
    a = a.remove_random_blocks(number=a.nblocks // 4, keep_legs=True)
    a = a.transpose((2, 3, 0, 1))
    b = b.transpose((2, 3, 0, 1))
    expected = contract(a, b, 'no_fusion')
    actual = contract(a, b, policy)
    assert expected.size > 0 and expected.norm().item() > 0
    assert (actual.struct, actual.hfs, actual.mfs) == (expected.struct, expected.hfs, expected.mfs)
    assert (actual - expected).norm().item() < 1e-10


@pytest.mark.parametrize('sym', ['SU2', 'SU2xU1'])
def test_charged_root_uses_general_gluing(sym, monkeypatch):
    cfg = yastn.make_config(sym=sym, backend='np')
    charges = (0, 1, 2) if sym == 'SU2' else ((0, 0), (1, 1), (2, 2))
    leg = yastn.Leg(cfg, t=charges, D=(1, 2, 1))
    total = (2,) if sym == 'SU2' else (2, 0)
    a = yastn.rand(cfg, legs=(leg, leg.conj()) * 2, n=total)
    b = yastn.rand(cfg, legs=(leg, leg.conj()) * 2)

    def forbidden(*args):
        pytest.fail('A charged root requires general channel gluing')

    monkeypatch.setattr(_merging, '_fuse_disjoint_nonabelian_groups', forbidden)
    axes = ((0, 2, 3), (1, 3, 0))
    expected = yastn.tensordot(a, b, axes)
    assert expected.n == total and expected.norm().item() > 0
    for policy in ('no_fusion', 'fuse_to_matrix'):
        config = cfg._replace(tensordot_policy=policy)
        actual = yastn.tensordot(a._replace(config=config), b._replace(config=config), axes)
        assert actual.struct == expected.struct
        assert (actual - expected).norm().item() < 1e-10


@pytest.mark.parametrize('sym', ['SU2', 'SU2xU1'])
@pytest.mark.parametrize('backend', ['np', 'torch'])
@pytest.mark.parametrize('policy', ['fuse_contracted', 'fuse_to_matrix'])
@pytest.mark.parametrize('overlap', [True, False])
def test_fused_sector_intersection(sym, backend, policy, overlap, monkeypatch):
    """Two spin-halves can couple to 0 or 1, but the exterior legs restrict each side."""
    if backend == 'torch':
        torch = pytest.importorskip('torch')
    cfg = yastn.make_config(sym=sym, backend=backend)

    def leg(*spins):
        charges = spins if sym == 'SU2' else tuple((j, 0) for j in spins)
        return yastn.Leg(cfg, t=charges, D=(2,) * len(spins))

    half = leg(1)
    left = leg(0, 2) if overlap else leg(2)
    a = yastn.rand(cfg, legs=(left, half, half), dtype='complex128')
    b = yastn.rand(cfg, legs=(half.conj(), half.conj(), leg(0)), dtype='complex128')
    if backend == 'torch' and overlap:
        a.requires_grad_()
        b.requires_grad_()

    def evaluate(mode):
        config = cfg._replace(tensordot_policy=mode)
        return yastn.tensordot(a._replace(config=config), b._replace(config=config),
                               axes=((1, 2), (0, 1)))

    expected = evaluate('no_fusion')
    calls = []
    kernel = _contractions._tensordot_nf

    def track(x, y, out_a, in_a, in_b, out_b, threshold):
        calls.append((in_a, in_b))
        return kernel(x, y, out_a, in_a, in_b, out_b, threshold)

    monkeypatch.setattr(_contractions, '_tensordot_nf', track)
    actual = evaluate(policy)
    # A fallback would contract the two original legs a second time.
    assert calls == [((1,), (0,))]
    assert (actual.struct, actual.hfs, actual.mfs) == (expected.struct, expected.hfs, expected.mfs)
    if not overlap:
        assert actual.size == 0
        return
    assert expected.norm().item() > 0
    assert (actual - expected).norm().item() < 1e-10
    if backend == 'torch':
        weight = torch.randn_like(expected.data)
        ref = torch.autograd.grad(expected.data, (a.data, b.data), weight)
        got = torch.autograd.grad(actual.data, (a.data, b.data), weight)
        for x, y in zip(got, ref):
            torch.testing.assert_close(x, y, atol=1e-10, rtol=1e-10)
