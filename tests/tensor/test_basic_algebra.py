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
""" test algebraic expressions using magic methods, e.g.: a + 2. * b,  a / 2. - c * 3.,  a + b ** 2"""
import tracemalloc

import numpy as np
import pytest
import yastn

tol = 1e-12  #pylint: disable=invalid-name


def algebra_vs_numpy(f, a, b):
    """
    f is lambda expression using magic methods on a and b tensors
    e.g. f = lambda x, y: x + y
    """
    legs_for_a = dict(enumerate(b.get_legs()))
    legs_for_b = dict(enumerate(a.get_legs()))
    na = a.to_numpy(legs=legs_for_a) # makes sure nparrays have consistent shapes
    nb = b.to_numpy(legs=legs_for_b) # makes sure nparrays have consistent shapes
    nc = f(na, nb)

    c = f(a, b)
    assert c.is_consistent()
    assert all(c.are_independent(x) for x in (a, b))

    cn = c.to_numpy()
    assert np.linalg.norm(cn - nc) < tol
    return c


def combine_tests(a, b):
    """ some standard set of tests """
    r1 = algebra_vs_numpy(lambda x, y: x + 2 * y, a, b)
    r2 = yastn.add(a, b, amplitudes=(None, 2))
    r3 = yastn.add(a, b, b)
    r4 = algebra_vs_numpy(lambda x, y: 2 * x + y, b, a)
    assert all(yastn.norm(r1 - x, p=p) < tol for x in (r2, r3, r4) for p in ('fro', 'inf'))  # == 0.0
    # additionally tests norm


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_algebra_basic(config_kwargs, remove_blocks):
    """ test basic algebra for various symmetries """
    # dense
    config_dense = yastn.make_config(sym='none', **config_kwargs)
    a = yastn.rand(config=config_dense, s=(-1, 1, 1, -1), D=(2, 3, 4, 5), dtype='float64')
    b = yastn.rand(config=config_dense, s=(-1, 1, 1, -1), D=(2, 3, 4, 5), dtype='float64')
    combine_tests(a, b)

    c = yastn.rand(config=config_dense, isdiag=True, D=5, dtype='float64')
    d, e = c.copy(), c.clone()
    r4 = algebra_vs_numpy(lambda x, y: 2. * x - (y + y), c, d)
    r5 = algebra_vs_numpy(lambda x, y: -y + 2. * x - y, c, e)
    assert r4.norm() < tol  # == 0.0
    assert r5.norm() < tol  # == 0.0
    assert all(yastn.are_independent(c, x) for x in (d, e))

    # U1
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg0a = yastn.Leg(config_U1, s=-1, t=(-1, 1, 0), D=(1, 2, 3))
    leg0b = yastn.Leg(config_U1, s=-1, t=(-1, 1, 2), D=(1, 2, 3))
    leg1 = yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(4, 5, 6))
    leg2 = yastn.Leg(config_U1, s=1, t=(-1, 1, 2), D=(7, 8, 9))
    leg3 = yastn.Leg(config_U1, s=-1, t=(-1, 1, 2), D=(10, 11, 12))

    a = yastn.rand(config=config_U1, legs=[leg0a, leg1, leg2, leg3], dtype='float64')
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = yastn.rand(config=config_U1, legs=[leg0b, leg1, leg2, leg3], dtype='float64')
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)
    #
    combine_tests(a, b)
    combine_tests(b, a)
    #
    # test with transpose
    a = a.transpose((3, 1, 0, 2))
    b = b.transpose((3, 1, 0, 2))
    r0 = algebra_vs_numpy(lambda x, y: 2. * x + y, a, b)
    assert r0.trans == (3, 1, 0, 2)
    a = a.consume_transpose()
    r1 = algebra_vs_numpy(lambda x, y: 2. * x + y, a, b)
    assert r1.trans == (0, 1, 2, 3)
    assert (r0 - r1).norm() < tol
    #
    c = yastn.eye(config=config_U1, t=1, D=5)
    d = yastn.eye(config=config_U1, t=2, D=5)
    r4 = algebra_vs_numpy(lambda x, y: 2. * x + y, c, d)
    r5 = algebra_vs_numpy(lambda x, y: x - (2 * y) ** 2 + 2 * y, c, d)
    r6 = algebra_vs_numpy(lambda x, y: x - y / 0.5, d, c)
    assert all(pytest.approx(x.norm().item(), rel=tol) == 5 for x in (r4, r5, r6))
    assert all(pytest.approx(x.norm(p='inf').item(), rel=tol) == 2 for x in (r4, r5, r6))

    e = yastn.ones(config=config_U1, s=(1, -1), n=1, t=(1, 0), D=(5, 5))
    f = yastn.ones(config=config_U1, s=(1, -1), n=1, t=(2, 1), D=(5, 5))
    r7 = algebra_vs_numpy(lambda x, y: x - y / 0.5, e, f)
    assert pytest.approx(r7.norm().item(), rel=tol) == 5 * np.sqrt(5)
    assert pytest.approx(r7.norm(p='inf').item(), rel=tol) == 2

    # Z2xU1
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    leg0a = yastn.Leg(config_Z2xU1, s=-1, t=[(0, 0), (0, 2), (1, 2)], D=[1, 2, 4])
    leg0b = yastn.Leg(config_Z2xU1, s=-1, t=[(0, 0), (0, 1), (1, 2)], D=[1, 3, 4])
    leg1 = yastn.Leg(config_Z2xU1, s=1, t=[(0, -2), (0, 2)], D=[2, 3])
    leg2a = yastn.Leg(config_Z2xU1, s=1, t=[(0, -2), (0, 2), (1, -2), (1, 0), (1, 2)], D=[2, 6, 3, 6, 9])
    leg2b = yastn.Leg(config_Z2xU1, s=1, t=[(0, -2), (0, 0), (0, 2), (1, -2), (1, 0), (1, 2)], D=[2, 4, 6, 3, 6, 9])
    leg3a = yastn.Leg(config_Z2xU1, s=1, t=[(0, 0), (0, 2)], D=[4, 7])
    leg3b = yastn.Leg(config_Z2xU1, s=1, t=[(0, 0)], D=[4])

    a = yastn.randC(config=config_Z2xU1, legs=[leg0a, leg1, leg2a, leg3a])
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)
    b = yastn.randC(config=config_Z2xU1, legs=[leg0b, leg1, leg2b, leg3b])
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)
    combine_tests(a, b)
    combine_tests(b, a)


def test_add_diagonal(config_kwargs):
    """
    Addition of diagonal tensors matches sectorial bond dimensions,
    filling in missing zeros at the end of each sector.
    """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg0 = yastn.Leg(config_U1, s=-1, t=(-1, 0, 1, 3), D=(2, 2, 3, 2))
    leg1 = yastn.Leg(config_U1, s=-1, t=(-1, 0, 1, 2), D=(1, 5, 3, 2))
    a = yastn.eye(config_U1, legs=leg0)
    b = yastn.eye(config_U1, legs=leg1)
    c1 = a + b
    c2 = b + a
    c3 = a - b
    assert pytest.approx(yastn.trace(c1).item(), rel=tol) == 20
    assert pytest.approx(yastn.trace(c2).item(), rel=tol) == 20
    assert pytest.approx(yastn.trace(c3).item(), rel=tol) == -2
    assert all(x.get_legs(axes=0).D == (2, 5, 3, 2, 2) for x in [c1, c2, c3])


def test_algebra_functions(config_kwargs):
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.Tensor(config=config_U1, isdiag=True)
    a.set_block(ts=1, Ds=3, val=[1, 0.01, 0.0001])
    a.set_block(ts=-1, Ds=3, val=[1, 0.01, 0.0001])
    b = yastn.sqrt(a)
    assert pytest.approx(b.norm().item(), rel=tol) == np.sqrt(2.0202)
    b = yastn.rsqrt(a, cutoff=0.004)
    assert pytest.approx(b.norm().item(), rel=tol) == np.sqrt(202)
    b = yastn.reciprocal(a, cutoff=0.001)
    assert pytest.approx(b.norm().item(), rel=tol) == np.sqrt(20002)
    b = yastn.exp(1j * a)
    assert pytest.approx(b.norm().item(), rel=tol) == np.sqrt(6)

    b = yastn.clip(a, a_min=0.005)
    assert pytest.approx(b.norm().item(), rel=tol) == np.sqrt(2 * (1 + 0.01 ** 2 + 0.005 ** 2))
    b = a.clip(a_max=0.05)
    assert pytest.approx(b.norm().item(), rel=tol) == np.sqrt(2 * (0.05 ** 2 + 0.01 ** 2 + 0.0001 ** 2))
    b = a.clip(a_min=0.005, a_max=0.05)
    assert pytest.approx(b.norm().item(), rel=tol) == np.sqrt(2 * (0.05 ** 2 + 0.01 ** 2 + 0.005 ** 2))
    # clip applies only to non-empty blocks; it does not raise structural zeros to a_min
    assert yastn.clip(a, a_min=0.005).to_numpy()[0, 1] == 0.

    c = a * (4j + 3)
    assert yastn.norm(c.imag() - 4 * a) < tol
    assert yastn.norm(c.real() - 3 * a) < tol
    assert yastn.norm(abs(c) - 5 * a) < tol


def test_algebra_fuse_meta(config_kwargs):
    """ test basic algebra on meta-fused tensor. """
    config_Z2 = yastn.make_config(sym='Z2', **config_kwargs)
    a = yastn.rand(config=config_Z2, s=(-1, 1, 1, -1),
                  t=((0, 1), (0,), (0, 1), (1,)), D=((1, 2), (3,), (4, 5), (7,)))
    b = yastn.rand(config=config_Z2, s=(-1, 1, 1, -1),
                  t=((0,), (0, 1), (0, 1), (0, 1)), D=((1,), (3, 4), (4, 5), (6, 7)))
    ma = a.fuse_legs(axes=((0, 3), (2, 1)), mode='meta')
    mb = b.fuse_legs(axes=((0, 3), (2, 1)), mode='meta')
    mc = algebra_vs_numpy(lambda x, y: x + y, ma, mb)
    uc = mc.unfuse_legs(axes=(0, 1)).transpose(axes=(0, 3, 2, 1))
    assert yastn.norm(uc - a - b) < tol


def algebra_hf(f, a, b, hf_axes1=(0, (1, 2), 3)):
    """
    Test operations on a and b combined with application of fuse_legs(..., mode='hard').

    f is lambda expresion using magic methods on a and b tensors.
    hf_axes1 are axes of first hard fusion resulting in 3 legs; without transpose.
    """
    fa = yastn.fuse_legs(a, axes=hf_axes1, mode='hard')
    fb = yastn.fuse_legs(b, axes=hf_axes1, mode='hard')
    ffa = yastn.fuse_legs(fa, axes=(1, (2, 0)), mode='hard')
    ffb = yastn.fuse_legs(fb, axes=(1, (2, 0)), mode='hard')
    fffa = yastn.fuse_legs(ffa, axes=[(0, 1)], mode='hard')
    fffb = yastn.fuse_legs(ffb, axes=[(0, 1)], mode='hard')

    c = algebra_vs_numpy(f, a, b)
    cf = yastn.fuse_legs(c, axes=hf_axes1, mode='hard')
    fc = f(fa, fb)
    fcf = yastn.fuse_legs(fc, axes=(1, (2, 0)), mode='hard')
    ffc = f(ffa, ffb)
    ffcf = yastn.fuse_legs(ffc, axes=[(0, 1)], mode='hard')
    fffc = f(fffa, fffb)
    assert all(yastn.norm(x - y) < tol for x, y in zip((fc, ffc, fffc), (cf, fcf, ffcf)))

    uffc = fffc.unfuse_legs(axes=0)
    uufc = uffc.unfuse_legs(axes=1).transpose(axes=(2, 0, 1))
    uf_axes = tuple(i for i, a in enumerate(hf_axes1) if not isinstance(a, int))
    uuuc = uufc.unfuse_legs(axes=uf_axes)
    assert all(yastn.norm(x - y) < tol for x, y in zip((ffc, fc, c), (uffc, uufc, uuuc)))
    assert all(x.is_consistent() for x in (fc, fcf, ffc, ffcf, fffc, uffc, uufc, uuuc))


@pytest.mark.parametrize('remove_blocks', [0, 5])
def test_algebra_fuse_hard(config_kwargs, remove_blocks):
    """ execute tests of additions after hard fusion for several tensors. """
    # U1 with 4 legs
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)

    a = yastn.rand(config=config_U1, s=(-1, 1, 1, -1),
                t=((0,), (0,), (-1, 0, 1), (-1, 0, 1)),
                D=((2,), (5,), (7, 8, 9), (10, 11, 12)))
    a.set_block(ts=(1, 1, 0, 0), Ds=(3, 6, 8, 11))

    b = yastn.rand(config=config_U1, s=(1, -1, -1, 1),
                t=((-1, 0, 1), (-1, 0, 1), (-1, 0, 1), (-2, 0, 2)),
                D=((1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12)))
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)

    c = yastn.rand(config=config_U1, s=(1, -1, -1, 1),
                t=((1,), (1,), (0, 1), (0, 1)),
                D=((3,), (6,), (8, 9), (11, 12)))
    c = c.remove_random_blocks(number=remove_blocks, keep_legs=True)



    algebra_hf(lambda x, y: x / 0.5 + y * 3, b, c)
    algebra_hf(lambda x, y: x - y ** 2, a.conj(), c)
    algebra_hf(lambda x, y: 0.5 * x + y * 3, a, b.conj())

    # U1 with 6 legs
    t1, t2, t3 = (-1, 0, 1), (-2, 0, 2), (-3, 0, 3)
    Da, Db, Dc = (1, 3, 2), (3, 3, 4), (5, 3, 6)
    a = yastn.rand(config=config_U1, s=(-1, 1, 1, -1, 1, 1),
                t=(t1, t1, t2, t2, t3, t3), D=(Da, Db, Db, Da, Da, Db))
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)

    b = yastn.rand(config=config_U1, s=(-1, 1, 1, -1, 1, 1),
                t=(t2, t2, t3, t3, t1, t1), D=(Db, Dc, Da, Dc, Da, Db))
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)

    algebra_hf(lambda x, y: x / 0.5 + y * 3, a, b, hf_axes1=((0, 1), (2, 3), (4, 5)))
    b.set_block(ts=(2, 2, 1, -2, -3, 0), Ds=(4, 6, 1, 1, 1, 3), val='normal')
    algebra_hf(lambda x, y: x - 3 * y, a, b, hf_axes1=((0, 1), (2, 3), (4, 5)))

    # Z2xU1 with 4 legs
    config_Z2xU1 = yastn.make_config(sym=yastn.sym.sym_Z2xU1, **config_kwargs)
    leg1 = yastn.Leg(config_Z2xU1, s=1, t=[(0, -1), (0, 1), (1, -1), (1, 1)], D=[1, 2, 3, 4])
    leg2 = yastn.Leg(config_Z2xU1, s=1, t=[(0, 0), (0, 1), (1, 1)], D=[5, 2, 4])
    a = yastn.rand(config=config_Z2xU1, legs=[leg2.conj(), leg2, leg1, leg1.conj()])
    a = a.remove_random_blocks(number=remove_blocks, keep_legs=True)

    b = yastn.rand(config=config_Z2xU1, legs=[leg1, leg1.conj(), leg2.conj(), leg2])
    b = b.remove_random_blocks(number=remove_blocks, keep_legs=True)

    algebra_hf(lambda x, y: x / 0.5 + y * 3, a, b.conj())

    a.set_block(ts=((1, 2), (1, 2), (1, 2), (1, 2)), Ds=(6, 6, 6, 6), val='normal')
    a.set_block(ts=((1, -1), (1, -1), (1, -1), (1, -1)), Ds=(3, 3, 3, 3), val='normal')
    algebra_hf(lambda x, y: x - y ** 3, a.conj(), b)


def test_algebra_allclose(config_kwargs):
    # U1 with 4 legs
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    a = yastn.rand(config=config_U1, s=(-1, 1, 1, -1),
                t=((0,), (0,), (-1, 0, 1), (-1, 0, 1)),
                D=((2,), (5,), (7, 8, 9), (10, 11, 12)))

    assert yastn.allclose(a, a) is True
    assert yastn.allclose(a, a.flip_signature()) is False

    b = 0 * a
    b.set_block(ts=(1, 1, 1, 1), Ds=(1, 1, 9, 12), val='zeros')

    c = a + b  # differs from `a` by a single zero block
    assert yastn.allclose(a, c, rtol=1e-13, atol=1e-13) is False
    assert (a - c).norm() < 1e-13


def test_algebra_exceptions(config_kwargs):
    """ test handling exceptions """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg1 = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(2, 3, 4))
    leg2 = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(2, 3, 5))
    leg3 = yastn.Leg(config_U1, s=1, t=(-1, 0), D=(2, 4))

    with pytest.raises(yastn.YastnError,
                       match="Cannot add diagonal tensor to non-diagonal tensor."):
        a = yastn.eye(config=config_U1, legs=[leg1.conj(), leg1])
        b = yastn.ones(config=config_U1, legs=[leg1.conj(), leg1])
        _ = a + b
    with pytest.raises(yastn.YastnError,
                       match="Signatures do not match."):
        a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1, leg2.conj()])
        b = yastn.rand(config=config_U1, legs=[leg1, leg2.conj(), leg1, leg2.conj()])
        _ = a + b
    with pytest.raises(yastn.YastnError,
                       match="Tensors have different number of legs."):
        a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1, leg2.conj()])
        b = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1])
        _ = a + b
    with pytest.raises(yastn.YastnError,
                       match="Bond dimensions of some charges do not match."):
        a = yastn.rand(config=config_U1, legs=[leg1, leg1.conj(), leg1])
        b = yastn.rand(config=config_U1, legs=[leg1, leg2.conj(), leg1])
        _ = a + b
    with pytest.raises(yastn.YastnError,
                       match="Bond dimensions of some charges do not match."):
        a = yastn.rand(config=config_U1, legs=[leg1, leg1.conj(), leg1])
        b = yastn.rand(config=config_U1, legs=[leg1, leg3.conj(), leg1])
        _ = a + b
    with pytest.raises(yastn.YastnError,
                       match="Bond dimensions of some charges do not match."):
        # Here, individual blocks between a na b are consistent, but cannot form consistent sum.
        a = yastn.Tensor(config=config_U1, s=(1, -1, 1, -1))
        a.set_block(ts=(1, 1, 0, 0), Ds=(2, 2, 1, 1), val='normal')
        b = yastn.Tensor(config=config_U1, s=(1, -1, 1, -1))
        b.set_block(ts=(1, 1, 1, 1), Ds=(1, 1, 1, 1), val='normal')
        _ = a + b
    with pytest.raises(yastn.YastnError,
                       match="Indicated axes of two tensors have different number of meta-fused legs or sub-fusions order."):
        a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1, leg2.conj()])
        b = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1, leg2.conj()])
        a = a.fuse_legs(axes=(0, 1, (2, 3)), mode='meta')
        b = b.fuse_legs(axes=((0, 1), 2, 3), mode='meta')
        _ = a + b
    with pytest.raises(yastn.YastnError,
                       match="Tensor charges do not match."):
        a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1], n=0)
        b = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1], n=1)
        _ = a + b
    with pytest.raises(yastn.YastnError,
                       match="Number of tensors and amplitudes do not match."):
        a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1], n=0)
        yastn.add(a, a, a, amplitudes=(1, 1))
    with pytest.raises(yastn.YastnError,
                       match="p should be 'fro', or 'inf'."):
        a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1], n=0)
        _ = yastn.norm(a, p='wrong_order')
    with pytest.raises(yastn.YastnError,
                       match="clip requires at least one of a_min, a_max."):
        a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1])
        _ = yastn.clip(a)
    with pytest.raises(yastn.YastnError,
                       match="clip is not supported for complex tensors."):
        a = yastn.randC(config=config_U1, legs=[leg1.conj(), leg2, leg1])
        _ = yastn.clip(a, a_min=0.)
    with pytest.raises(yastn.YastnError,
                       match="clip is not supported for bool tensors."):
        a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1])
        _ = yastn.clip(a > 0, a_min=0.)



def test_hf_union_exceptions(config_kwargs):
    """ exceptions happening in resolving hard-fusion mismatches. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg1 = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(2, 3, 2))
    leg2 = yastn.Leg(config_U1, s=1, t=(-2, 0, 2), D=(2, 3, 5))
    leg3 = yastn.Leg(config_U1, s=1, t=(-2, 0, 2), D=(2, 5, 2))
    with pytest.raises(yastn.YastnError, match="Bond dimensions of fused legs do not match"):
        a = yastn.Tensor(config=config_U1, s=(1, -1, 1, -1))
        a.set_block(ts=(1, 1, 0, 0), Ds=(2, 2, 1, 1), val='normal')
        b = yastn.Tensor(config=config_U1, s=(1, -1, 1, -1))
        b.set_block(ts=(1, 1, 1, 1), Ds=(1, 1, 1, 1), val='normal')
        a = a.fuse_legs(axes=[(0, 1, 2, 3)], mode='hard')
        b = b.fuse_legs(axes=[(0, 1, 2, 3)], mode='hard')
        _ = a + b
    with pytest.raises(yastn.YastnError, match="Bond dimensions of fused legs do not match"):
        # the same charges and matching dimensions of the fused leg, 2 * 3 == 3 * 2
        a = yastn.Tensor(config=config_U1, s=(1, 1, -1))
        a.set_block(ts=(1, 1, 2), Ds=(2, 3, 1), val='normal')
        b = yastn.Tensor(config=config_U1, s=(1, 1, -1))
        b.set_block(ts=(1, 1, 2), Ds=(3, 2, 1), val='normal')
        a = a.fuse_legs(axes=((0, 1), 2), mode='hard')
        b = b.fuse_legs(axes=((0, 1), 2), mode='hard')
        _ = a + b
    with pytest.raises(yastn.YastnError, match="Legs have inconsistent dimensions"):
        a = yastn.rand(config=config_U1, legs=[leg1, leg1.conj(), leg1])
        b = yastn.rand(config=config_U1, legs=[leg2, leg3.conj(), leg2])
        a = a.fuse_legs(axes=((0, 2), 1), mode='hard')
        b = b.fuse_legs(axes=((0, 2), 1), mode='hard')
        _ = a + b
    with pytest.raises(yastn.YastnError, match="Signatures of hard-fused legs do not match"):
        a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1.conj(), leg2.conj()])
        b = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2.conj(), leg1, leg2.conj()])
        a = a.fuse_legs(axes=((0, 1, 2), 3), mode='hard')
        b = b.fuse_legs(axes=((0, 1, 2), 3), mode='hard')
        _ = a + b
    with pytest.raises(yastn.YastnError, match="different number of hard-fused legs or sub-fusions order"):
        a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1.conj(), leg2.conj()])
        b = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1.conj(), leg2.conj()])
        a = a.fuse_legs(axes=((0, 1), (2, 3)), mode='hard')
        b = b.fuse_legs(axes=((0, 1, 2), 3), mode='hard')
        _ = a + b
    with pytest.raises(yastn.YastnError, match="different number of hard-fused legs or sub-fusions order"):
        # product and direct sum of the same two legs
        a = yastn.rand(config=config_U1, legs=[leg1, leg1, leg1.conj()]).fuse_legs(axes=((0, 1), 2), mode='hard')
        x = yastn.rand(config=config_U1, legs=[leg1, leg1.conj()])
        b = yastn.block({0: x, 1: x}, common_legs=(1,))
        assert a.get_legs(0).hf.tree == b.get_legs(0).hf.tree
        _ = a + b

    test_array = a.config.backend.to_tensor([[1], [2]], device=a.device)
    with pytest.raises(yastn.YastnError, match="Multiplication cannot change data size; broadcasting not supported"):
        a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1.conj(), leg2.conj()])
        _ = a * test_array
    with pytest.raises(yastn.YastnError, match="truediv cannot change data size; broadcasting not supported"):
        a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1.conj(), leg2.conj()])
        _ = a / test_array
    with pytest.raises(yastn.YastnError, match="Exponent cannot change data size; broadcasting not supported"):
        a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1.conj(), leg2.conj()])
        _ = a ** test_array
    with pytest.raises(yastn.YastnError, match="is supported; add was called"):
        a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1.conj(), leg2.conj()])
        _ = np.float64(10) + a
    with pytest.raises(yastn.YastnError, match="Operation requires two yastn.Tensor-s"):
        a = yastn.rand(config=config_U1, legs=[leg1.conj(), leg2, leg1.conj(), leg2.conj()])
        _ = a + 1


def test_auxiliary():
    """ test some auxiliary functions that join slices. """
    # _compress_slices
    slc1 = ((0, 10), (10, 20), (30, 40), (40, 50))
    slc2 = ((0, 10), (10, 20), (20, 30), (40, 50))
    meta = np.column_stack([slc1, slc2])
    meta2 = yastn.tensor._auxiliary._compress_slices(meta)
    ref = np.array([(0, 20, 0, 20), (30, 40, 20, 30), (40, 50, 40, 50)])
    assert np.allclose(meta2, ref)
    #
    slices = np.array([])
    slices2 = yastn.tensor._auxiliary._compress_slices(slices)
    assert slices2.tolist() == []
    slices = np.array([[10, 20], [20, 30]])
    slices2 = yastn.tensor._auxiliary._compress_slices(slices)
    assert slices2.tolist() == [[10, 30]]
    slices = np.array([[0, 10], [20, 30], [30, 40]])
    slices2 = yastn.tensor._auxiliary._compress_slices(slices)
    assert slices2.tolist() == [[0, 10], [20, 40]]


def test_add_lazy_threshold(config_kwargs):
    """ With lazy_threshold, a sum stores only the blocks its terms fill; values are unchanged. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(-1, 0, 1), D=(1, 2, 3))
    x = yastn.rand(config=config_U1, legs=[leg, leg.conj()])
    y = yastn.rand(config=config_U1, legs=[leg, leg.conj()])
    # terms differing in the charge of a neutral pair of one-dimensional legs, as in ncon's parity gadget;
    # the merged legs also allow blocks in which the pair's two charges differ
    a = x.add_leg(axis=2, s=1, t=(0,)).add_leg(axis=3, s=-1, t=(0,))
    b = y.add_leg(axis=2, s=1, t=(1,)).add_leg(axis=3, s=-1, t=(1,))
    dense = yastn.add(a, b, lazy_threshold=0)
    lazy = yastn.add(a, b, lazy_threshold=1)
    assert lazy.size == a.size + b.size < dense.size
    assert (lazy - dense).norm() < tol * dense.norm()
    # operators take lazy_threshold from the config; terms fill 6 out of 10 blocks
    for lazy_threshold, nblocks in ((0, 10), (0.6, 10), (0.7, 6), (1, 6)):
        config_lazy = yastn.make_config(sym='U1', **{**config_kwargs, 'lazy_threshold': lazy_threshold})
        ac, bc = a._replace(config=config_lazy), b._replace(config=config_lazy)
        for r in (ac + bc, ac - (-bc), yastn.add(ac, bc)):
            assert len(r.get_blocks_charge()) == nblocks
            assert (r._replace(config=config_U1) - dense).norm() < tol * dense.norm()


def test_add_amplitudes(config_kwargs):
    """ Data type, and values of linear combinations of tensors with different blocks. """
    config = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config, s=1, t=t, D=D) for t, D in (((-1, 0, 1), (2, 3, 4)), ((0, 1), (3, 4)), ((1, 2), (4, 5)))]
    dtypes = ['float32', 'float64', 'complex64', 'float64']
    tensors = [yastn.rand(config, legs=[leg, legs[0].conj()], dtype=dtype) for leg, dtype in zip(legs + legs[:1], dtypes)]
    copies = [x.copy() for x in tensors]
    ulegs = dict(enumerate(yastn.add(*tensors).get_legs()))
    arrays = [x.to_numpy(legs=ulegs) for x in tensors]
    #
    for num, amplitudes, dtype in ((1, (2,), 'float32'),
                                   (1, (2j,), 'complex64'),
                                   (2, (None, None), 'float64'),
                                   (2, (0.5, 1j), 'complex128'),
                                   (3, (-1, None, 2), 'complex128'),
                                   (4, (0, 0.5, None, -1 + 2j), 'complex128')):
        c = yastn.add(*tensors[:num], amplitudes=amplitudes)
        ref = sum(x if amp is None else amp * x for x, amp in zip(arrays, amplitudes))
        assert c.is_consistent() and c.yastn_dtype == dtype
        assert np.linalg.norm(c.to_numpy(legs=ulegs) - ref) < 1e-6 * np.linalg.norm(ref)
        with yastn.trace_flops():  # shapes and data type, without data
            assert yastn.add(*tensors[:num], amplitudes=amplitudes).yastn_dtype == dtype
    #
    # amplitudes as an array of the backend
    c = yastn.add(tensors[1], tensors[3], amplitudes=config.backend.to_tensor([2, -1j], dtype='complex128',
                                                                              device=tensors[1].device))
    assert np.linalg.norm(c.to_numpy(legs=ulegs) - 2 * arrays[1] + 1j * arrays[3]) < tol
    #
    assert all((x - y).norm() == 0 for x, y in zip(tensors, copies))  # input is not modified


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
