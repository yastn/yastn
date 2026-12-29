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
""" Interface of a vector in Krylov methods: yastn.KrylovVector. """
import numpy as np
import pytest
import yastn
import yastn.tn.mps as mps

tol = 1e-10


class PairVector:
    """ Direct sum of two tensors; has only the members required by yastn.KrylovVector. """

    def __init__(self, a, b):
        self.a, self.b = a, b
        self.config = a.config

    def vdot(self, other):
        return self.a.vdot(other.a) + self.b.vdot(other.b)

    def norm(self):
        return (self.a.norm() ** 2 + self.b.norm() ** 2) ** 0.5

    def add(self, *others, amplitudes=None, **kwargs):
        return PairVector(self.a.add(*(x.a for x in others), amplitudes=amplitudes),
                          self.b.add(*(x.b for x in others), amplitudes=amplitudes))

    def __mul__(self, number):
        return PairVector(self.a * number, self.b * number)

    def __truediv__(self, number):
        return PairVector(self.a / number, self.b / number)


@pytest.mark.parametrize("dtype", ['float64', 'complex128'])
def test_krylov_vector_pair(config_kwargs, dtype):
    """ Krylov methods for a direct sum of two tensors give the same results as for a single tensor. """
    config = yastn.make_config(sym='U1', **config_kwargs)
    legs = [yastn.Leg(config, s=1, t=(-1, 0), D=(2, 3)),
            yastn.Leg(config, s=1, t=(0, 1), D=(4, 1))]
    #
    # operator and vector as blocks, and as single tensors
    As = {(i, j): yastn.rand(config, legs=[legs[i], legs[j].conj()], dtype=dtype) for i in range(2) for j in range(2)}
    vs = {(i,): yastn.rand(config, legs=[legs[i]], dtype=dtype) for i in range(2)}
    A, v, pair = yastn.block(As), yastn.block(vs), PairVector(vs[(0,)], vs[(1,)])
    assert isinstance(v, yastn.KrylovVector) and isinstance(pair, yastn.KrylovVector)

    def close(x, y):  # x is a pair, and y is a tensor
        return (yastn.block({(0,): x.a, (1,): x.b}) - y).norm() < tol * max(1, y.norm())

    for hermitian in (True, False):
        Bs = {(i, j): As[(i, j)] + As[(j, i)].H if hermitian else As[(i, j)] for i, j in As}
        B = A + A.H if hermitian else A
        f = lambda x: B @ x
        fp = lambda x: PairVector(Bs[(0, 0)] @ x.a + Bs[(0, 1)] @ x.b, Bs[(1, 0)] @ x.a + Bs[(1, 1)] @ x.b)
        assert close(fp(pair), f(v))
        #
        for t in (0.5, 0.5j):
            assert close(yastn.expmv(fp, pair, t, hermitian=hermitian), yastn.expmv(f, v, t, hermitian=hermitian))
        #
        for maxiter in (None, 2):
            opts = {'k': 1, 'which': 'LM', 'ncv': 6, 'maxiter': maxiter, 'hermitian': hermitian}
            val, (y,) = yastn.eigs(fp, pair, **opts)
            val_ref, (y_ref,) = yastn.eigs(f, v, **opts)
            assert abs(val[0] - val_ref[0]) < tol * abs(val_ref[0])
            assert abs(abs(yastn.block({(0,): y.a, (1,): y.b}).vdot(y_ref)) - y_ref.norm() ** 2) < tol
        #
        g, gp = lambda x: 20 * x + f(x), lambda x: (x * 20).add(fp(x))  # well-conditioned
        x, res = yastn.lin_solver(gp, pair, pair * 0, ncv=10)
        x_ref, res_ref = yastn.lin_solver(g, v, v * 0, ncv=10)
        assert close(x, x_ref) and res < tol and res_ref < tol


def test_krylov_vector_exceptions(config_kwargs):
    """ An object without the required members is not a KrylovVector, and is rejected by all methods. """
    config = yastn.make_config(sym='none', **config_kwargs)
    v = yastn.rand(config, s=(1,), D=(3,))
    f = lambda x: x
    for bad in (np.ones(3), v.to_dense(), [1., 2., 3.]):
        assert not isinstance(bad, yastn.KrylovVector)
        with pytest.raises(yastn.YastnError, match="expmv: .*yastn.KrylovVector"):
            yastn.expmv(f, bad)
        with pytest.raises(yastn.YastnError, match="eigs: .*yastn.KrylovVector"):
            yastn.eigs(f, bad)
        with pytest.raises(yastn.YastnError, match="lin_solver: .*yastn.KrylovVector"):
            yastn.lin_solver(f, bad, v)
        with pytest.raises(yastn.YastnError, match="lin_solver: .*yastn.KrylovVector"):
            yastn.lin_solver(f, v, bad)


def test_mps_is_not_krylov_vector(config_kwargs):
    """
    Krylov methods assume exact linear combinations of vectors, and MPS have to be truncated.
    Time evolution in a Krylov space of MPS is done by mps.tdvp_(..., method='krylov').
    """
    ops = yastn.operators.Spin12(sym='dense', **config_kwargs)
    I = mps.product_mpo(ops.I(), N=4)
    psi = mps.random_mps(I, D_total=4)
    assert not isinstance(psi, yastn.KrylovVector)
    with pytest.raises(yastn.YastnError, match="expmv: .*yastn.KrylovVector"):
        yastn.expmv(lambda x: I @ x, psi, 0.1)


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
