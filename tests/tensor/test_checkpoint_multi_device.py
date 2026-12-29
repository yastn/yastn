#!/usr/bin/env python3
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
"""
Tests of contract_with_unroll distributed over many devices, or many workers per device.
Results and gradients are compared with yastn.einsum on a single device.

Usage via pytest:
    pytest --backend torch --devices cpu:0,cpu tests/tensor/test_checkpoint_multi_device.py
    pytest --backend torch --device cuda:1 --devices cuda:1,cuda:2,cuda:3 tests/tensor/test_checkpoint_multi_device.py
"""
import pytest
import yastn

tol = 1e-10

multidev_test = pytest.mark.skipif(
    "'torch' not in config.getoption('--backend') or config.getoption('--devices') is None",
    reason="Requires --backend torch and --devices cuda:X,cuda:Y,..."
)


@pytest.fixture
def devices(request):
    """Parse --devices into a list of device strings."""
    raw = request.config.getoption("--devices")
    return [d.strip() for d in raw.split(",")]


def _split_leg_intra(leg):
    """ Split the first charge sector of leg in two halves; keep other sectors whole. """
    t0, D0 = leg.t[0], leg.D[0]
    half = D0 // 2
    return [yastn.SlicedLeg(t=[t0], D=[half], slices={t0: slice(0, half)}),
            yastn.SlicedLeg(t=[t0], D=[D0 - half], slices={t0: slice(half, D0)}),
            *yastn.make_sliced_legs(leg)[1:]]


def check_multidev(subscripts, *tensors, swap=None, **kwargs):
    """
    Test contract_with_unroll and its gradients against einsum for the same network, e.g., 'ij,jk->ik'.
    Cost function is linear in the result, with random coefficients, so it is sensitive to the order of elements.
    """
    refs = [x.clone() for x in tensors]
    tensors = [x.clone() for x in tensors]
    for x in refs + tensors:
        x.requires_grad_(True)

    inds, out = subscripts.split('->')
    network = [x for pair in zip(tensors, inds.split(',')) for x in pair]
    result = yastn.contract_with_unroll(*network, out, swap=swap.split(',') if swap else None, **kwargs)
    expected = yastn.einsum(subscripts, *refs, swap=swap)

    assert result.is_consistent()
    assert result.device == expected.device
    assert result.get_legs() == expected.get_legs()  # includes information about fusions
    assert expected.norm() > tol
    assert (result - expected).norm() < tol

    w = yastn.rand_like(expected.detach())
    yastn.vdot(w, result).backward()
    yastn.vdot(w, expected).backward()
    for x, ref in zip(tensors, refs):
        assert ref.grad().norm() > tol
        assert (x.grad() - ref.grad()).norm() < tol


@multidev_test
@pytest.mark.parametrize('checkpoint_loop', [False, True])
@pytest.mark.parametrize('number_devices, workers', [(None, 1), (None, 2), (1, 1), (1, 2), (1, 3)])
def test_multidev_unroll(config_kwargs, devices, number_devices, workers, checkpoint_loop):
    """ Unroll contracted and output indices of a chain, using all devices, or only the first one. """
    kwargs = {'devices': devices[:number_devices], 'mp_workers_per_device': workers, 'checkpoint_loop': checkpoint_loop}
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg_i, leg_j, leg_k, leg_l = (yastn.Leg(cfg, s=1, t=(0, 1), D=D) for D in ((2, 3), (4, 5), (3, 2), (2, 1)))
    A = yastn.rand(config=cfg, legs=[leg_i, leg_j.conj()])
    B = yastn.rand(config=cfg, legs=[leg_j, leg_k.conj()])
    C = yastn.rand(config=cfg, legs=[leg_k, leg_l.conj()])
    sectors_j, sectors_k = yastn.make_sliced_legs(leg_j), yastn.make_sliced_legs(leg_k)
    for unroll in ({'j': sectors_j}, {'j': _split_leg_intra(leg_j)}, {'j': 2}, {'j': sectors_j, 'k': sectors_k},
                   {'i': yastn.make_sliced_legs(leg_i)}, {'i': 2, 'k': 1, 'l': 1}):
        check_multidev('ij,jk,kl->il', A, B, C, unroll=unroll, **kwargs)
    check_multidev('ij,jk,kl->il', A, B, C, unroll={'j': sectors_j}, per_combo_path=True, **kwargs)


@multidev_test
def test_multidev_unroll_symmetries(config_kwargs, devices):
    """ Charges with two components; swap gate in a fermionic network giving a scalar. """
    kwargs = {'devices': devices, 'mp_workers_per_device': 1, 'checkpoint_loop': True}
    cfg = yastn.make_config(sym='U1xU1', **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=[(0, 0), (0, 1), (1, 1)], D=(2, 1, 3))
    A = yastn.rand(config=cfg, legs=[leg, leg.conj()])
    B = yastn.rand(config=cfg, legs=[leg, leg.conj()])
    for label in 'ij':
        check_multidev('ij,jk->ik', A, B, unroll={label: yastn.make_sliced_legs(leg)}, **kwargs)

    cfg = yastn.make_config(sym='Z2', fermionic=True, **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    A = yastn.rand(config=cfg, legs=[leg, leg.conj()])
    B = yastn.rand(config=cfg, legs=[leg, leg.conj()])
    check_multidev('ij,ji->', A, B, swap='ij', unroll={'i': yastn.make_sliced_legs(leg)}, **kwargs)


@multidev_test
@pytest.mark.parametrize('mode', ['meta', 'hard'])
def test_multidev_fused_output_leg(config_kwargs, devices, mode):
    """ Output leg keeps its fusion, also when another output leg is unrolled. """
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    A = yastn.rand(config=cfg, legs=[leg, leg, leg, leg.conj()], n=1).fuse_legs(axes=((0, 1), 2, 3), mode=mode)
    B = yastn.rand(config=cfg, legs=[leg, leg.conj()])
    sectors = yastn.make_sliced_legs(leg)
    for unroll in ({'j': sectors}, {'i': _split_leg_intra(leg), 'j': sectors}):
        check_multidev('pij,jk->pik', A, B, unroll=unroll, devices=devices, mp_workers_per_device=1, checkpoint_loop=True)


@multidev_test
def test_multidev_no_surviving_combos(config_kwargs, devices):
    """The result is a tensor without blocks, as in ncon; also when an output leg is unrolled."""
    cfg = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    leg2 = yastn.Leg(cfg, s=1, t=(2,), D=(2,))
    A = yastn.rand(config=cfg, legs=[leg, leg.conj()])
    B = yastn.rand(config=cfg, legs=[leg2, leg2.conj()])  # charges do not match those of A
    E = yastn.zeros(config=cfg, legs=[leg, leg.conj()]).remove_zero_blocks()  # legs have no charges
    for a, b in [(A, B), (A, E), (E, A)]:
        expected = yastn.ncon([a, b], [(-0, 1), (1, -1)])
        for unroll in [{'i': 1}, {'j': 1}, {'i': 1, 'j': 1}]:
            for _ in range(2):  # the second one uses cached metadata
                result = yastn.contract_with_unroll(a, 'ij', b, 'jk', 'ik', unroll=unroll, optimize=[(0, 1)],
                                                    devices=devices, mp_workers_per_device=1)
                assert result.get_legs() == expected.get_legs()
                assert result.size == 0


@multidev_test
@pytest.mark.parametrize("workers", [1, 2])
def test_backward_multidev_partial_without_blocks(config_kwargs, devices, workers):
    """For u=1, charges of each two tensors match, but not of all three around the loop i-j-k."""
    cfg = yastn.make_config(sym='Z2', **config_kwargs)
    leg = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 3))
    leg_u = yastn.Leg(cfg, s=1, t=(0, 1), D=(1, 1))
    A = yastn.rand(config=cfg, legs=[leg_u, leg, leg])
    B = yastn.rand(config=cfg, legs=[leg.conj(), leg])
    C = yastn.rand(config=cfg, legs=[leg.conj(), leg.conj()])
    D = yastn.rand(config=cfg, legs=[leg_u.conj(), leg])
    check_multidev('uij,jk,ki,up->p', A, B, C, D, unroll={'u': 1}, devices=devices, mp_workers_per_device=workers)


def _check_grad(tensors, refs, label=""):
    """ Compare gradients of tensors with gradients of the reference tensors. """
    for n, (t, ref) in enumerate(zip(tensors, refs)):
        assert yastn.norm(t.grad() - ref.grad()) < tol, f"{label}: gradient mismatch on tensor {n}"


# Complex input that is a lazy conjugate view (the torch backend's conj).
#     Sharing a tensor with a worker process keeps only its storage, so the
#     view has to be resolved before it is sent, in the forward and backward.
@multidev_test
@pytest.mark.parametrize("checkpoint", [False, True])
def test_multidev_conj_view_input(config_kwargs, devices, checkpoint):
    """A conj() input, sliced on an output leg, gives the serial value and gradients."""
    cfg = yastn.make_config(sym='U1', **{**config_kwargs, 'default_dtype': 'complex128'})
    leg_i = yastn.Leg(cfg, s=1, t=(0, 1), D=(4, 4))
    leg_j = yastn.Leg(cfg, s=1, t=(0, 1), D=(3, 3))
    leg_k = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 2))
    A = yastn.rand(config=cfg, legs=[leg_i, leg_j.conj()], n=0)
    B = yastn.rand(config=cfg, legs=[leg_k, leg_j.conj()], n=0)
    assert B.conj()._data.is_conj()  # precondition: conj() is a lazy view

    def run(**kwargs):
        a, b = A.clone(), B.clone()
        a.requires_grad_(True)
        b.requires_grad_(True)
        out = yastn.contract_with_unroll(a, ('i', 'j'), b.conj(), ('k', 'j'), ('i', 'k'),
                                         unroll={'i': yastn.make_sliced_legs(leg_i)},
                                         checkpoint_loop=checkpoint, **kwargs)
        out.norm().backward()
        return out, a, b

    ref, ref_a, ref_b = run()
    out, a, b = run(devices=devices, mp_workers_per_device=1)
    assert out.device == A.device
    assert float(yastn.norm(out - ref)) < tol * float(ref.norm())
    _check_grad([a, b], [ref_a, ref_b], label="conj view")


# devices=[X] with one worker and X not the inputs' device: contracted on X
#     and returned on the inputs' device, value and gradients as serial.
#     cuTENSOR launches on the current device, so under torch_cutensor every
#     kernel (forward, backward, checkpoint replay) must see its operands'
#     device as the current one.
@multidev_test
@pytest.mark.parametrize("checkpoint", [False, True])
def test_single_device_other_than_inputs(config_kwargs, devices, checkpoint, monkeypatch):
    import torch
    cfg = yastn.make_config(sym='U1', **config_kwargs)

    launches = []  # per cuTENSOR kernel launch: was the operands' device current?
    if cfg.backend.BACKEND_ID == 'torch_cutensor':
        class _Spy:
            def __init__(self, op):
                self.op = op
            def __call__(self, *args, **kwargs):
                launches.append(torch.cuda.current_device() == args[0].device.index)
                return self.op(*args, **kwargs)
            @property
            def default(self):
                return self
        ns = torch.ops.tapp_torch
        for name in ('tensordot', 'tensordot_bs', 'tensordot_bs_v2',
                     'tensor_product', 'tensor_product_bs', 'tensor_product_bs_v2'):
            monkeypatch.setattr(ns, name, _Spy(getattr(ns, name)))

    leg_i = yastn.Leg(cfg, s=1, t=(0, 1), D=(4, 4))
    leg_j = yastn.Leg(cfg, s=1, t=(0, 1), D=(3, 3))
    leg_k = yastn.Leg(cfg, s=1, t=(0, 1), D=(2, 2))
    A = yastn.rand(config=cfg, legs=[leg_i, leg_j.conj()], n=0)
    B = yastn.rand(config=cfg, legs=[leg_j, leg_k.conj()], n=0)
    other = next((d for d in devices if d != A.device), None)  # --device can be 'cuda', A.device is 'cuda:0'
    if other is None:
        pytest.skip("needs a device in --devices other than --device")

    def run(**kwargs):
        a, b = A.clone(), B.clone()
        a.requires_grad_(True)
        b.requires_grad_(True)
        out = yastn.contract_with_unroll(a, ('i', 'j'), b, ('j', 'k'), ('i', 'k'),
                                         unroll={'i': yastn.make_sliced_legs(leg_i)},
                                         checkpoint_loop=checkpoint, **kwargs)
        out.norm().backward()
        return out, a, b

    ref, ref_a, ref_b = run()
    out, a, b = run(devices=[other], mp_workers_per_device=1)
    assert out.device == A.device
    assert float(yastn.norm(out - ref)) < tol * float(ref.norm())
    _check_grad([a, b], [ref_a, ref_b], label="single device")
    if cfg.backend.BACKEND_ID == 'torch_cutensor':
        assert launches and all(launches), f"{launches.count(False)}/{len(launches)} launches off-device"


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0", "--backend", "torch", "--devices", "cpu:0,cpu"])
