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
""" einsum=True (contract_with_unroll) corners / halves vs the default contraction. """
import pytest
import yastn
import yastn.tn.fpeps as fpeps
from yastn.tn.fpeps.envs._env_contractions import corner2x2, halves_4x4_lhr, halves_4x4_tvb


def _patch(sym, config_kwargs):
    """ 16 tensors of a 2x2 patch with distinct ket/bra, ops, charge swaps and a charged corner. """
    if sym == 'U1xU1xZ2':
        ops = yastn.operators.SpinfulFermions(sym=sym, **config_kwargs)
        c, cp = ops.c('u'), ops.cp('d')
        envt, envD = ((0, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 0)), (2, 1, 1, 1)
        q = (1, 0, 1)
    else:
        ops = yastn.operators.SpinlessFermions(sym=sym, **config_kwargs)
        c, cp = ops.c(), ops.cp()
        envt, envD = ((-1, 0, 1), (2, 3, 2)) if sym == 'U1' else ((0, 1), (3, 3))
        q = (1,)
    config = ops.config
    config.backend.random_seed(seed=0)
    phys = ops.space()
    vk = yastn.Leg(config, s=1, t=phys.t, D=(2,) * len(phys.t))
    vb = yastn.Leg(config, s=1, t=phys.t, D=(1,) * len(phys.t))
    env_leg = yastn.Leg(config, s=1, t=envt, D=envD)
    g = fpeps.RectangularUnitcell(pattern=[[0, 1], [2, 3]])
    kets = {s: yastn.rand(config, legs=[vk, vk, vk.conj(), vk.conj(), phys]) for s in g.sites()}
    bras = {s: yastn.rand(config, legs=[vb, vb, vb.conj(), vb.conj(), phys]) for s in g.sites()}
    env = fpeps.EnvCTM(fpeps.Peps(g, tensors=kets), init='rand', leg=env_leg, bra=fpeps.Peps(g, tensors=bras))
    tl, tr, bl, br = (0, 0), (0, 1), (1, 0), (1, 1)
    dpt = {s: fpeps.DoublePepsTensor(bra=bras[s], ket=kets[s]) for s in g.sites()}
    dpt[tl].op, dpt[tr].op, dpt[bl].op = c, cp, c @ cp
    dpt[tl].add_charge_swaps_(q, ['k1', 'b4'])
    dpt[tr].add_charge_swaps_(q, ['k4', 'b0', 'k2'])
    dpt[bl].add_charge_swaps_(q, ['b3', 'k0', 'b4'])
    dpt[br].add_charge_swaps_(q, ['k3'])
    ts = [env[tl].l, env[tl].tl, env[tl].t, dpt[tl],
          env[bl].b, env[bl].bl, env[bl].l, dpt[bl],
          env[tr].t, env[tr].tr, env[tr].r, dpt[tr],
          env[br].r, env[br].br, env[br].b, dpt[br]]
    for i in (5, 9):  # charged corners: exercises the n_vec swaps of tr and bl
        ts[i] = yastn.rand(config, legs=ts[i].get_legs(), n=q)
    leaves = [t for t in ts if isinstance(t, yastn.Tensor)] + list(kets.values()) + list(bras.values())
    return config, ts, leaves


def _flat(res):
    return [x for r in res for x in (r if isinstance(r, tuple) else (r,))]


def _check(old, new):
    assert len(old) == len(new)
    for a, b in zip(old, new):
        # same legs up to zero blocks: the old matmul of fused legs can keep fewer (zero) sectors
        assert a.n == b.n
        assert a.remove_zero_blocks(rtol=0).get_legs() == b.remove_zero_blocks(rtol=0).get_legs()
        assert (a - b).norm() <= 1e-12 * a.norm()


CASES = [False, True]  # checkpoint


@pytest.mark.parametrize('sym', ['U1', 'Z2', 'U1xU1xZ2'])
def test_halves_einsum_forward(sym, config_kwargs):
    config, ts, _ = _patch(sym, config_kwargs)
    torch = 'torch' in config.backend.BACKEND_ID
    ids = {'tl': slice(0, 4), 'bl': slice(4, 8), 'tr': slice(8, 12), 'br': slice(12, 16)}
    for checkpoint in CASES:
        if checkpoint and not torch:
            continue
        kw = {'einsum': True, 'checkpoint': checkpoint}
        _check([corner2x2(i, *ts[s]) for i, s in ids.items()],
               [corner2x2(i, *ts[s], **kw) for i, s in ids.items()])
        for fn in (halves_4x4_lhr, halves_4x4_tvb):
            for implicit in (False, True):
                _check(_flat(fn(ts, implicit=implicit)), _flat(fn(ts, implicit=implicit, **kw)))


@pytest.mark.parametrize('sym', ['U1', 'U1xU1xZ2'])
def test_absorb_edge_einsum(sym, config_kwargs):
    """ absorb_edge_einsum (sliced or not) equals the tensordot absorption for every move and site. """
    from yastn.tn.fpeps.envs._env_ctm import _absorb_edge
    from yastn.tn.fpeps.envs._env_contractions import absorb_edge_einsum
    config, ts, _ = _patch(sym, config_kwargs)
    torch = 'torch' in config.backend.BACKEND_ID
    e = ts[0].get_legs(axes=0)
    ax = {'l': (1, 0, 2), 'r': (3, 2, 0), 't': (0, 1, 3), 'b': (2, 3, 1)}  # site axis of T, P0, P1 mid legs
    for A in ts[3::4]:
        for d, (aT, a0, a1) in ax.items():
            e0, e1 = (e, e.conj()) if d in 'lr' else (e.conj(), e)
            T = yastn.rand(config, legs=(e0, A.get_legs(axes=aT).conj(), e1))
            p0, p1 = (e1, e0) if d in 'lr' else (e0, e1)
            P0 = yastn.rand(config, legs=(p0.conj(), A.get_legs(axes=a0).conj(), e))
            P1 = yastn.rand(config, legs=(p1.conj(), A.get_legs(axes=a1).conj(), e.conj()))
            ref = _absorb_edge(d, T, A, P0, P1)
            for slices in (0, 2):
                for checkpoint in CASES[:1 + torch]:
                    _check([ref], [absorb_edge_einsum(d, T, A, P0, P1, checkpoint=checkpoint, slices=slices)])


def test_slices_by_label(config_kwargs):
    """ Slicing a half or an absorption: int = default leg, {label: n} = named legs, both equal unsliced. """
    from yastn.tn.fpeps.envs._env_contractions import _half_einsum, absorb_edge_einsum
    from yastn.tn.fpeps.envs._ctm_opts import CTMOpts
    _, ts, _ = _patch('U1xU1xZ2', config_kwargs)
    tl, tr = ts[0:4], ts[8:12]
    ref = corner2x2('tl', *tl) @ corner2x2('tr', *tr)
    for slices in (2, {'x1': 2}, {'kl1': 2}, {'y1': 2, 'x1': 2}):
        _check([ref], [_half_einsum('tl', 'tr', tl, tr, slices=slices)])
    with pytest.raises(yastn.YastnError, match="Cannot slice"):
        _half_einsum('tl', 'tr', tl, tr, slices={'q1': 2})
    T, A = ts[0], ts[3]
    e = T.get_legs(axes=0)
    P0 = yastn.rand(T.config, legs=(e, A.get_legs(axes=0).conj(), e))
    P1 = yastn.rand(T.config, legs=(e.conj(), A.get_legs(axes=2).conj(), e.conj()))
    ref = absorb_edge_einsum('l', T, A, P0, P1)
    for slices in (2, {'a': 2}, {'x': 2}):
        _check([ref], [absorb_edge_einsum('l', T, A, P0, P1, slices=slices)])
    opts = CTMOpts(halves='einsum', halves_slices=1, absorb='einsum', absorb_slices={'a': 1, 'x': 3})
    assert opts.halves_slices == 0 and opts.absorb_slices == {'x': 3}
    with pytest.raises(yastn.YastnError):
        CTMOpts(absorb='einsum', absorb_slices={'a': 0})
    with pytest.raises(yastn.YastnError, match="absorb_slices needs absorb='einsum'"):
        CTMOpts(absorb_slices=2)
    with pytest.raises(yastn.YastnError, match="absorb='ncon' not recognized"):
        CTMOpts(absorb='ncon')


def test_halves_einsum_fallback(config_kwargs):
    """ The einsum path takes canonical DoublePepsTensor sites only; others stay on the default path. """
    from yastn.tn.fpeps.envs._env_contractions import _einsum_ok
    _, ts, _ = _patch('U1', config_kwargs)
    a = ts[3]
    assert _einsum_ok(*ts[3::4])
    assert not _einsum_ok(fpeps.DoublePepsTensor(bra=a.bra, ket=a.ket, trans=(1, 2, 3, 0), op=a.op, swaps=a.swaps))
    assert not _einsum_ok(a.ket)  # a plain tensor


@pytest.mark.parametrize('sym', ['U1', 'U1xU1xZ2'])
def test_halves_einsum_vjp(sym, config_kwargs):
    config, ts, leaves = _patch(sym, config_kwargs)
    if 'torch' not in config.backend.BACKEND_ID:
        pytest.skip("VJP needs the torch backend")
    import torch
    for t in leaves:
        t.requires_grad_()
    datas = [t._data for t in leaves]

    def grads(outs, cots):
        loss = sum(yastn.vdot(c, o) for c, o in zip(cots, outs))
        return torch.autograd.grad(loss, datas, allow_unused=True)

    ids = {'tl': slice(0, 4), 'bl': slice(4, 8), 'tr': slice(8, 12), 'br': slice(12, 16)}
    for i, sl in ids.items():  # default-path corner, checkpointed
        out = corner2x2(i, *ts[sl])
        cot = yastn.rand(config, legs=out.get_legs(), n=out.n)
        for a, b in zip(grads([out], [cot]), grads([corner2x2(i, *ts[sl], checkpoint=True)], [cot])):
            assert (a is None and b is None) or (a - b).norm() <= 1e-11 * a.norm()
    for fn in (halves_4x4_lhr, halves_4x4_tvb):
        for implicit in (False, True):
            outs = _flat(fn(ts, implicit=implicit))
            cots = [yastn.rand(config, legs=o.get_legs(), n=o.n) for o in outs]
            g0 = grads(outs, cots)
            for checkpoint in CASES:
                g1 = grads(_flat(fn(ts, implicit=implicit, einsum=True, checkpoint=checkpoint)), cots)
                for a, b in zip(g0, g1):
                    if a is None:
                        assert b is None or b.norm() == 0
                        continue
                    assert (a - b).norm() <= 1e-11 * a.norm()


def test_halves_einsum_wiring():
    """ CTMOpts.halves and CTMOpts.absorb reach the serial path and the distributed AD workers: same env,
    projectors, gradients. """
    torch = pytest.importorskip("torch")
    from yastn.tn.fpeps.envs._env_ctm_dist_mp_AD import get_or_create_pool, update_AD_
    from .test_ctmrg_dist_mp_ad import ENV_FIELDS, _output_data, _weighted_loss
    config = yastn.make_config(backend="torch", sym='U1', fermionic=True, default_device="cpu")
    config.backend.random_seed(seed=1)
    leg, phys = yastn.Leg(config, s=1, t=(0, 1), D=(1, 1)), yastn.Leg(config, s=1, t=(0, 1), D=(1, 1))
    g = fpeps.SquareLattice(dims=(1, 2), boundary="infinite")
    kets = {s: yastn.rand(config, legs=(leg, leg, leg.conj(), leg.conj(), phys)) for s in g.sites()}
    base = fpeps.EnvCTM(fpeps.Peps(g, tensors=kets), init="rand", leg=yastn.Leg(config, s=1, t=(0, 1), D=(2, 1)))

    def _input_leaves(env):
        ts = [env.psi.ket[s] for s in env.sites()] + [getattr(env[s], n) for s in env.sites() for n in ENV_FIELDS]
        for t in ts:
            t._data.requires_grad_(True)
        return [t._data for t in ts]
    opts_svd = {"policy": "fullrank", "D_total": 2, "tol": 1e-12, "fix_signs": True}
    kws = [{'halves': 'default'}, {}, {'halves': 'einsum', 'halves_checkpoint': True},  # {} = the defaults ('default')
           {'halves': 'einsum', 'absorb': 'einsum'}, {'absorb': 'einsum', 'absorb_checkpoint': True}]

    serial = []
    for kw in kws:
        env = base.clone()
        env.ctmrg_(opts_svd=opts_svd, moves='hv', max_sweeps=2, use_qr=False, **kw)
        serial.append([x.detach() for x in _output_data(env)])
    for res in serial[1:]:
        for a, b in zip(res, serial[0]):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-11)

    devices = ["cpu"] * 2
    pool = get_or_create_pool(devices, base.config)
    original_submit, results = pool.submit, []
    for kw in kws:
        flags = []

        def recording_submit(rank, payload):
            if payload[0] == 'stage12_fwd':
                flags.append(payload[2].get('halves'))
            return original_submit(rank, payload)

        env = base.clone()
        leaves = _input_leaves(env)
        pool.submit = recording_submit
        try:
            update_AD_(env, opts_svd=opts_svd, moves="hv", method="2x2", devices=devices, use_qr=False, **kw)
        finally:
            pool.submit = original_submit
        want = {'einsum': kw.get('halves', 'default') == 'einsum', 'checkpoint': kw.get('halves_checkpoint', False)}
        assert flags and all(f == want for f in flags)
        outputs = _output_data(env)
        grads = torch.autograd.grad(_weighted_loss(outputs), leaves)
        results.append([x.detach().clone() for x in outputs] + list(grads))
    for res in results[1:]:
        for a, b in zip(res, results[0]):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-11)


def test_serial_checkpoints_vjp():
    """ Serial update_: halves/absorb checkpoints (default path), einsum absorption (with and without its
    checkpoint) and sliced einsum halves/absorption leave env and gradients unchanged. """
    torch = pytest.importorskip("torch")
    from .test_ctmrg_dist_mp_ad import ENV_FIELDS, _output_data, _weighted_loss
    config = yastn.make_config(backend="torch", sym='U1', fermionic=True, default_device="cpu")
    config.backend.random_seed(seed=1)
    leg, phys = yastn.Leg(config, s=1, t=(0, 1), D=(1, 1)), yastn.Leg(config, s=1, t=(0, 1), D=(1, 1))
    g = fpeps.SquareLattice(dims=(1, 2), boundary="infinite")
    kets = {s: yastn.rand(config, legs=(leg, leg, leg.conj(), leg.conj(), phys)) for s in g.sites()}
    base = fpeps.EnvCTM(fpeps.Peps(g, tensors=kets), init="rand", leg=yastn.Leg(config, s=1, t=(0, 1), D=(2, 1)))
    opts_svd = {"policy": "fullrank", "D_total": 2, "tol": 1e-12, "fix_signs": True}
    results = []
    sliced = {'halves': 'einsum', 'halves_slices': 2, 'absorb': 'einsum', 'absorb_slices': 2}
    for kw in ({}, {'halves_checkpoint': True, 'absorb_checkpoint': True},
               {'absorb': 'einsum'}, {'absorb': 'einsum', 'absorb_checkpoint': True},
               {**sliced, 'halves_checkpoint': True, 'absorb_checkpoint': True}):
        env = base.clone()
        ts = [env.psi.ket[s] for s in env.sites()] + [getattr(env[s], n) for s in env.sites() for n in ENV_FIELDS]
        for t in ts:
            t._data.requires_grad_(True)
        for _ in range(2):
            env.update_(opts_svd=opts_svd, moves='hv', method='2x2', use_qr=False, **{'halves': 'default', **kw})
        outputs = _output_data(env)
        grads = torch.autograd.grad(_weighted_loss(outputs), [t._data for t in ts])
        results.append([x.detach() for x in outputs] + list(grads))
    for res in results[1:]:
        for a, b in zip(res, results[0]):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize('devices', [None, ('cpu', 'cpu:0')])
def test_sliced_dl_env(devices):
    """ Slicing on an init='dl' environment, whose chi legs carry a fusion history: a sliced contracted
    leg (y1 of a half) is sliced with that history dropped, a sliced output leg (x1) is contracted
    unsliced. Same env after a sliced update_ and same half values and gradients as unsliced, serial
    and over the slice worker pool (two CPU devices). """
    torch = pytest.importorskip("torch")
    from yastn.tn.fpeps.envs._env_contractions import _half_einsum, _UNSLICED_WARNED
    from .test_ctmrg_dist_mp_ad import ENV_FIELDS
    config = yastn.make_config(backend="torch", sym='U1', fermionic=True, default_device="cpu")
    config.backend.random_seed(seed=1)
    leg, phys = yastn.Leg(config, s=1, t=(0, 1), D=(1, 1)), yastn.Leg(config, s=1, t=(0, 1), D=(1, 1))
    g = fpeps.SquareLattice(dims=(1, 2), boundary="infinite")
    kets = {s: yastn.rand(config, legs=(leg, leg, leg.conj(), leg.conj(), phys)) for s in g.sites()}
    base = fpeps.EnvCTM(fpeps.Peps(g, tensors=kets), init="dl")
    assert all(base[s].t.get_legs(axes=0).is_fused() for s in base.sites())

    opts_svd = {"policy": "fullrank", "D_total": 3, "tol": 1e-12, "fix_signs": True}
    sliced = {'halves_slices': 2, 'absorb': 'einsum', 'absorb_slices': 2, **({'slice_devices': devices} if devices else {})}
    envs = []
    for kw in ({}, sliced):
        env = base.clone()
        env.update_(opts_svd=opts_svd, moves='hv', method='2x2', use_qr=False, halves='einsum', **kw)
        envs.append(env)
    for s in base.sites():
        _check([getattr(envs[0][s], n) for n in ENV_FIELDS], [getattr(envs[1][s], n) for n in ENV_FIELDS])

    env = base.clone()
    tl, tr = env.sites()
    P = (env[tl].l, env[tl].tl, env[tl].t, env.psi[tl])
    Q = (env[tr].t, env[tr].tr, env[tr].r, env.psi[tr])
    leaves = [t._data.requires_grad_(True) for t in P[:3] + Q[:3] + (env.psi.ket[tl], env.psi.ket[tr])]
    ref = _half_einsum('tl', 'tr', P, Q)
    cot = yastn.rand(config, legs=ref.get_legs(), n=ref.n)
    g0 = torch.autograd.grad(yastn.vdot(cot, ref).real, leaves)
    for slices in (2, {'x1': 2}, {'x1': 2, 'y1': 2}):
        out = _half_einsum('tl', 'tr', P, Q, slices=slices, devices=devices)
        _check([ref], [out])
        for a, b in zip(torch.autograd.grad(yastn.vdot(cot, out).real, leaves), g0):
            assert (a - b).norm() <= 1e-12 * b.norm()
    assert 'x1' in _UNSLICED_WARNED and 'y1' not in _UNSLICED_WARNED
