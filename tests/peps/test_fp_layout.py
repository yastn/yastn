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
""" Fixed-point CTMRG must not depend on how equal environment tensors store their data. """
import json
import os
from dataclasses import replace
import numpy as np
import pytest
import yastn
import yastn.tn.fpeps as fpeps

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    "config.getoption('--backend') not in ('torch', 'torch_cutensor')",
    reason="Backend with AD support is required: [torch, torch_cutensor]")

INPUTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'inputs')


def store_transposed(t):
    """ The same tensor, with its data reordered and a pending transpose that undoes it. """
    axes, inverse = {2: ((1, 0), (1, 0)), 3: ((1, 2, 0), (2, 0, 1))}[t.ndim]
    r = t.transpose(axes=axes).consume_transpose().transpose(axes=inverse)
    assert r.trans != t.trans and r.size == t.size and (r - t).norm() < 1e-12
    return r


def with_transposed_storage(env):
    env = env.copy()
    for site in env.sites():
        for dirn in env.env[site].fields():
            setattr(env.env[site], dirn, store_transposed(getattr(env.env[site], dirn)))
    return env


def prepare(config_kwargs, c4v):
    """
    Module, fixed-point class, initial environment and options for a small complex state
    whose gauge fixing needs nontrivial phases.
    """
    from yastn.tn.fpeps.envs import fixed_pt, fixed_pt_c4v, FixedPointOpts

    name, kwargs = (('D3_1x1_c4v_U1_spin-half.json', {'sym': 'U1'}) if c4v else
                    ('D1_1x1_Z2_spinlessf_honeycomb_complex.json', {'sym': 'Z2', 'fermionic': True}))
    config = yastn.make_config(default_dtype='complex128', **kwargs, **config_kwargs)
    config.backend.random_seed(seed=3)
    decode = lambda d: complex(d['real'], d['imag']) if 'real' in d and 'imag' in d else d
    with open(os.path.join(INPUTS, name), 'r') as f:
        d = json.load(f, object_hook=decode)
    A, = (yastn.from_dict(v, config=config) for v in d['parameters'].values())
    if c4v:  # the stored state is real
        A = symmetrize(A) + 0.3j * symmetrize(yastn.rand(config, legs=A.get_legs(), n=A.n))
    A._data.requires_grad_(True)
    psi = fpeps.Peps(fpeps.RectangularUnitcell(**d['geometry']), tensors={(0, 0): A})
    opts = FixedPointOpts.from_legacy_dicts({
        'opts_svd': {'policy': 'fullrank', 'D_total': 12, 'tol': 1e-8, 'eps_multiplet': 1e-8},
        'corner_tol': 1e-9, 'max_sweeps': 100, 'use_qr': False, 'method': '2x2'}, None)
    if c4v:
        return fixed_pt_c4v, fixed_pt_c4v.FixedPoint_c4v, fpeps.EnvCTM_c4v(psi, init='dl'), opts
    return fixed_pt, fixed_pt.FixedPoint, fpeps.EnvCTM(psi, init='dl'), opts


def symmetrize(A):
    for axes in ((1, 2, 3, 0, 4), (3, 0, 1, 2, 4), (0, 3, 2, 1, 4), (2, 1, 0, 3, 4)):
        A = A + A.transpose(axes=axes)
    return A / A.norm(p='inf')


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_extract_phase_layout(config_kwargs, dtype):
    from yastn.tn.fpeps.envs.fixed_pt import extract_phase

    config = yastn.make_config(sym='U1', **config_kwargs)
    config.backend.random_seed(seed=0)
    leg = yastn.Leg(config, s=1, t=(-1, 0, 1), D=(2, 3, 2))
    b = yastn.rand(config, legs=[leg, leg, leg.conj(), leg.conj()], dtype=dtype)
    factor, phi = (-1, np.pi) if dtype == "float64" else (np.exp(0.7j), 0.7)

    def check(t1, t2):
        assert abs(np.exp(1j * extract_phase(t1, t2).item()) - np.exp(1j * phi)) < 1e-12

    check(factor * b, b)
    # data in different order
    axes = (2, 0, 1, 3)
    check((factor * b).transpose(axes=axes).consume_transpose(), b.transpose(axes=axes))
    check((factor * b).transpose(axes=axes), b.transpose(axes=axes).consume_transpose())
    # different set of blocks
    b[(0, 0, 0, 0)][:] = 0
    c = b.remove_zero_blocks()
    assert c.size < b.size
    check(factor * c, b)
    check(factor * b, c)


@pytest.mark.parametrize("c4v", [False, True], ids=["generic", "c4v"])
def test_fp_map_layout(config_kwargs, c4v):
    """ Gauge and phases found from an environment with transposed storage are correct. """
    module, cls, env, opts = prepare(config_kwargs, c4v)

    def fixed_point_map(env_old, gauge):
        env_dict = env_old.to_dict(level=0)
        env_data, env_meta = yastn.split_data_and_meta(env_dict['env'])
        psi_data, psi_meta = yastn.split_data_and_meta(env_dict['psi'])
        env_1d, slices = module._concat_data(env_data)
        out, = cls.fixed_point_iter(*gauge, opts, env_dict, env_meta, slices, psi_meta, env_1d, psi_data)
        return out, env_1d

    with torch.no_grad():
        env, converged, *_ = cls.get_converged_env(env, opts.fwd)
        assert converged
        env_old = env.copy()
        env.update_(opts=opts.fp)
        env_transposed = with_transposed_storage(env_old)
        find_gauge = module.find_gauge_c4v if c4v else module.find_gauge_multi_sites
        gauge = find_gauge(env_transposed, env)

        out, expected = fixed_point_map(env_old, gauge)
        assert (out - expected).norm() < 1e-5 * expected.norm()


@pytest.mark.parametrize("transposed", [False, True], ids=["same_layout", "transposed"])
@pytest.mark.parametrize("use_autograd", [False, True], ids=["func_vjp", "autograd_grad"])
@pytest.mark.parametrize("c4v", [False, True], ids=["generic", "c4v"])
def test_fp_backward_layout(config_kwargs, monkeypatch, c4v, use_autograd, transposed):
    """ The backward pass raises NoFixedPointError instead of returning a wrong gradient. """
    from yastn.tn.fpeps.envs.fixed_pt import NoFixedPointError

    if config_kwargs['backend'] == 'torch_cutensor' and not use_autograd:
        pytest.skip('torch.func.vjp does not support torch_cutensor custom ops')
    module, cls, env, opts = prepare(config_kwargs, c4v)
    A = env.psi.ket[(0, 0)]
    get_converged_env, forward = cls.get_converged_env, cls.forward

    def converged_env(*args, **kwargs):
        env, *rest = get_converged_env(*args, **kwargs)
        if transposed:
            for site in env.sites():
                for dirn in env.env[site].fields():
                    setattr(env.env[site], dirn, store_transposed(getattr(env.env[site], dirn)))
        return env, *rest

    def forward_c4v(ctx, *args):
        result = forward(ctx, *args)
        ctx.force_autograd = use_autograd
        return result

    monkeypatch.setattr(cls, 'get_converged_env', staticmethod(converged_env))
    if c4v:
        monkeypatch.setattr(cls, 'forward', staticmethod(forward_c4v))
        env = module.fp_ctmrg_c4v(env, opts=opts)
    else:
        if use_autograd:
            opts = replace(opts, devices=(env.config.default_device,))
        env = module.fp_ctmrg(env, opts=opts)
    loss = sum(getattr(env.env[site], dirn).norm() for site in env.sites() for dirn in ('tl', 't'))

    if transposed:
        with pytest.raises(NoFixedPointError, match="block structure"):
            loss.backward()
    else:
        loss.backward()
        assert torch.isfinite(A._data.grad).all() and A._data.grad.norm() > 0


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0", "--backend", "torch"])
