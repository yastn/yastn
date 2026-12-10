"""Each ordinary CTMRG half consumes its corners without retaining four of them."""
import weakref
import pytest
import yastn
from yastn.tn import fpeps
from yastn.tn.fpeps.envs import _env_ctm


@pytest.mark.parametrize('sym', ['SU2', 'SU2xU1'])
@pytest.mark.parametrize('move', ['h', 'v', 'l', 'r', 't', 'b'])
@pytest.mark.parametrize('use_qr', [False, True])
def test_corner_pairs_are_released(config_kwargs, sym, move, use_qr, monkeypatch):
    _check_corner_lifetimes(config_kwargs, sym, move, use_qr, False, monkeypatch)


@pytest.mark.parametrize('move', ['h', 'v'])
def test_offloaded_corner_lifetime(config_kwargs, move, monkeypatch):
    _check_corner_lifetimes(config_kwargs, 'SU2', move, True, True, monkeypatch)


def _check_corner_lifetimes(config_kwargs, sym, move, use_qr, offload, monkeypatch):
    ops = yastn.operators.SpinfulFermions_tJ(sym=sym, **config_kwargs)
    charges = (0, 1) if sym == 'SU2' else ((0, 0), (1, 1))
    leg = yastn.Leg(ops.config, s=1, t=charges, D=(1, 1))
    a = yastn.rand(ops.config, legs=(leg, leg, leg.conj(), leg.conj(), ops.I().get_legs(0)))
    psi = fpeps.Peps(fpeps.CheckerboardLattice(), tensors=a)
    env = fpeps.EnvCTM(psi, init='eye')
    original = _env_ctm.corner2x2
    references, names, live = [], [], []

    def record(name, *args, **kwargs):
        live.append(sum(ref() is not None for ref in references))
        result = original(name, *args, **kwargs)
        references.append(weakref.ref(result))
        names.append(name)
        return result

    monkeypatch.setattr(_env_ctm, 'corner2x2', record)
    env.update_(opts_svd={'D_total': 4}, moves=move, use_qr=use_qr, offload_corners=offload)
    assert len(names) == 4 * len(env.sites())
    # A host copy releases the first GPU corner before building its partner.
    transferred = offload and psi[env.sites()[0]].device.startswith('cuda')
    assert max(live) == (0 if transferred else 1)
    assert all(ref() is None for ref in references)
    for offset in range(0, len(names), 4):
        assert set(names[offset:offset + 4]) == {'tl', 'tr', 'bl', 'br'}
    assert all(getattr(env[site], move if move in 'lrtb' else 'l' if move == 'h' else 't').size > 0
               for site in env.sites())


@pytest.mark.parametrize('axes', [(0, 1), (2, 3), (0, 3), (2, 1)])
def test_corner_slices_before_bra_product(config_kwargs, axes, monkeypatch):
    from yastn.tn.fpeps.envs import _env_contractions as ec

    config = yastn.make_config(sym='SU2', **config_kwargs)
    leg = yastn.Leg(config, t=(0, 1), D=(2, 1))
    ket = yastn.rand(config, legs=(leg,) * 5)
    bra = ket.conj()
    vec = yastn.rand(config, legs=(leg.conj(), leg, leg, leg.conj(), leg))
    bra_axes = ((1, 4), axes)
    ket_axes = (axes + (4,), (0, 2, 5))
    expected = yastn.tensordot(ket, yastn.tensordot(vec, bra, bra_axes), ket_axes)
    assert expected.norm().item() > 0
    widths = []

    def record(left, right, axes):
        if right is bra:
            widths.append(min(sum(left.get_legs(ax).D) for ax in (0, 3)))
        return yastn.tensordot(left, right, axes)

    monkeypatch.setattr(ec, 'tensordot', record)
    actual = ec._contract_corner_slices(vec, bra, ket, axes, 1)
    assert widths == [1, 1, 1]
    assert (actual - expected).norm().item() < 1e-10
