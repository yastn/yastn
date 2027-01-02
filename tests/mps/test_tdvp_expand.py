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
""" yastn.tn.mps.tdvp_() with method='1site' and bond expansion (opts_expand). """
import pytest
import yastn
import yastn.tn.mps as mps
try:
    from ._model_utils import (heisenberg_nn, heisenberg_long_range, fermions_nn_hopping, ising_transverse,
                               dense_H, dense_state, exact_evolution, fidelity)
except ImportError:  # running the file directly
    from _model_utils import (heisenberg_nn, heisenberg_long_range, fermions_nn_hopping, ising_transverse,
                              dense_H, dense_state, exact_evolution, fidelity)

opts_expmv = {'hermitian': True, 'tol': 1e-12}


@pytest.mark.parametrize("project_right", [True, False])
def test_cbe_heisenberg_chain(config_kwargs, project_right):
    """
    Nearest-neighbour chain from the Neel state: '1site' TDVP with CBE follows the exact evolution with accuracy comparable to
    '2site', while the bond dimension grows from 1 and saturates at D_total.
    """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    N, D = 8, 8
    _, _, H = heisenberg_nn(ops, N)
    psi0 = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=N)
    Hd, leg = dense_H(H)
    v0 = dense_state(psi0, leg)
    times, opts_svd = (0, 0.25, 0.5, 1.0), {'D_total': D, 'tol': 1e-12}

    psi, errs, outs = psi0.copy(), [], []
    opts_expand = {'opts': {'project_right': project_right}}
    for out in mps.tdvp_(psi, H, times=times, dt=0.05, method='1site', opts_svd=opts_svd, opts_expmv=opts_expmv,
                         opts_expand=opts_expand):
        errs.append(1 - fidelity(dense_state(psi, leg), exact_evolution(Hd, v0, out.tf)))
        outs.append(out)
    assert max(psi.get_bond_dimensions()) == D
    assert errs[0] < 1e-8 and errs[-1] < 1e-3
    if project_right:
        psi, errs2 = psi0.copy(), []
        for out in mps.tdvp_(psi, H, times=times, dt=0.05, method='2site', opts_svd=opts_svd, opts_expmv=opts_expmv):
            errs2.append(1 - fidelity(dense_state(psi, leg), exact_evolution(Hd, v0, out.tf)))
        assert all(e < 2 * e2 + 1e-10 for e, e2 in zip(errs, errs2))
    info = outs[0].info
    assert len(info) == outs[0].steps and all(set(x) == {'t', 'expmv', 'expand'} and set(x['expand']) == {'added', 'discarded'} for x in info)
    assert sum(info[0]['expand']['added'].values()) > 0  # the first step expands the bonds of the product state


def test_cbe_long_range_after_krylov(config_kwargs):
    """
    Long-range chain without nearest-neighbour terms: 'krylov' for the initial stage, followed by
    '1site' with CBE, '2site', or '12site', all follow the exact evolution.
    The method is switched with yastn.Method in between snapshots.
    """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    N = 6
    _, _, H = heisenberg_long_range(ops, N, alpha=1.0)
    psi0 = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=N)
    Hd, leg = dense_H(H)
    v0 = dense_state(psi0, leg)
    opts_svd = {'D_total': 6, 'tol': 1e-12}
    opts_krylov = {'opts_svd_k': {'tol': 1e-14}}
    errs = {}
    for second, kwargs in [('2site', {}), ('12site', {}), ('1site', {'opts_expand': {}})]:
        psi, method = psi0.copy(), yastn.Method('krylov')
        errs[second], outs = [], []
        for out in mps.tdvp_(psi, H, times=(0, 0.2, 0.5), dt=0.05, method=method, opts_svd=opts_svd,
                             opts_expmv=opts_expmv, opts_krylov=opts_krylov, **kwargs):
            method.update_(second)
            outs.append(out)
            errs[second].append(1 - fidelity(dense_state(psi, leg), exact_evolution(Hd, v0, out.tf)))
        assert [out.method for out in outs] == ['krylov', second]
        assert all(len(out.info) == out.steps for out in outs)
        assert not any('expand' in info for info in outs[0].info)
        assert all(('expand' in info) == (second == '1site') for info in outs[1].info)
    assert all(e[0] < 1e-5 and e[-1] < 1e-3 for e in errs.values())
    assert errs['1site'][-1] < 2 * errs['2site'][-1]


def test_cbe_fermions_new_sectors(config_kwargs):
    """
    Spinless fermions from a domain-wall product state: CBE adds charge sectors absent on the bonds of the initial state.
    """
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    N = 6
    _, _, H = fermions_nn_hopping(ops, N)
    psi = mps.product_mps([ops.vec_n(1)] * (N // 2) + [ops.vec_n(0)] * (N // 2))
    assert all(len(leg.t) == 1 for leg in psi.get_virtual_legs())
    Hd, leg = dense_H(H)
    v0 = dense_state(psi, leg)
    errs = []
    for out in mps.tdvp_(psi, H, times=(0, 0.1, 0.3), dt=0.05, method='1site', opts_svd={'D_total': 8, 'tol': 1e-12},
                         opts_expmv=opts_expmv, opts_expand={}):
        errs.append(1 - fidelity(dense_state(psi, leg), exact_evolution(Hd, v0, out.tf)))
    assert max(errs) < 1e-6
    assert all(len(leg.t) > 1 for leg in psi.get_virtual_legs()[1:-1])


def test_cbe_conservation(config_kwargs):
    """ Without truncation (D_total above saturation, no tolerance), norm and energy are conserved, as in 1-site TDVP. """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    N = 6
    _, _, H = heisenberg_nn(ops, N)
    psi = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=N)
    E0 = mps.measure_mpo(psi, H, psi)
    outs = list(mps.tdvp_(psi, H, times=(0, 1.0), dt=0.1, method='1site', opts_expand={}, normalize=False,
                          opts_svd={'D_total': 64}, opts_expmv=opts_expmv))
    assert max(psi.get_bond_dimensions()) == 8
    assert all(x['expand']['discarded'] == 0 for x in outs[-1].info)
    assert abs(psi.norm() - 1) < 1e-12
    assert abs(mps.measure_mpo(psi, H, psi) / mps.measure_overlap(psi, psi) - E0) < 1e-12


def test_cbe_no_new_vectors(config_kwargs):
    """ With k_min = 0 and eta = 0, no vectors are added, and the evolution is the same as in plain '1site'. """
    ops = yastn.operators.Spin12(sym='Z2', **config_kwargs)
    I, _, H = ising_transverse(ops, N=6, g=0.5)
    psi1 = mps.random_mps(I, n=0, D_total=4).canonize_(to='first')
    psi2 = psi1.copy()
    opts = {'times': (0, 0.2), 'dt': 0.1, 'method': '1site', 'opts_expmv': opts_expmv}
    list(mps.tdvp_(psi1, H, **opts))
    out = list(mps.tdvp_(psi2, H, opts_svd={'D_total': 8}, opts_expand={'k_min': 0, 'eta': 0}, **opts))[-1]
    assert all(k == 0 for info in out.info for k in info['expand']['added'].values())
    assert (psi1 - psi2).norm() < 1e-10


def test_cbe_env_reuse(config_kwargs):
    """ For time-independent H, the environment is reused between steps; resetting it each step gives the same result. """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    N = 6
    _, _, H = heisenberg_nn(ops, N)
    psi1 = mps.product_mps([ops.vec_z(val=1), ops.vec_z(val=-1)], N=N)
    psi2 = psi1.copy()
    opts = {'times': (0, 0.5), 'dt': 0.1, 'method': '1site', 'opts_expand': {},
            'opts_svd': {'D_total': 4, 'tol': 1e-12}, 'opts_expmv': opts_expmv}
    out1 = list(mps.tdvp_(psi1, H, **opts))[-1]
    out2 = list(mps.tdvp_(psi2, lambda t: H, **opts))[-1]  # time-dependent H resets the environment in each step
    assert out1.time_independent and not out2.time_independent
    assert (psi1 - psi2).norm() < 1e-12


def test_cbe_precompute(config_kwargs):
    """
    precompute=True gives the same evolution as precompute=False, also for H given as a sum of MPOs
    and with new charge sectors on the bonds (spinless fermions from a domain wall).
    """
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    N = 6
    I, hop, Hhop = fermions_nn_hopping(ops, N)
    nn = [mps.Hterm(0.5, [i, i + 1], [ops.n(), ops.n()]) for i in range(N - 1)]
    H = mps.generate_mpo(I, hop + nn)
    Hs = [Hhop, mps.generate_mpo(I, nn)]
    opts = {'times': (0, 0.2), 'dt': 0.05, 'method': '1site', 'opts_expand': {},
            'opts_svd': {'D_total': 6, 'tol': 1e-12}, 'opts_expmv': opts_expmv}
    psi0 = mps.product_mps([ops.vec_n(1)] * (N // 2) + [ops.vec_n(0)] * (N // 2))
    for HH in (H, Hs):
        psis = []
        for precompute in (False, True):
            psi = psi0.copy()
            outs = list(mps.tdvp_(psi, HH, precompute=precompute, **opts))
            assert sum(outs[0].info[0]['expand']['added'].values()) > 0
            psis.append(psi)
        assert (psis[0] - psis[1]).norm() < 1e-10
        assert all(len(leg.t) > 1 for leg in psis[1].get_virtual_legs()[1:-1])


class RandomExpander:
    """ Dummy expander adding random vectors from the null space of the isometry; used to test the extension interface. """
    hook = 'pre_site'

    def candidates(self, env, psi, bd, to, k, opts):
        Q = psi[bd[1]] if to == 'last' else psi[bd[0]]
        ib = 0 if to == 'last' else 2
        lb = Q.get_legs(axes=ib)
        leg = yastn.Leg(Q.config, s=lb.s, t=lb.t, D=(1,) * len(lb.t))
        legs = list(Q.get_legs())
        legs[ib] = leg
        R = yastn.rand(Q.config, legs=legs, n=Q.n)
        if to == 'last':
            R = R - yastn.tensordot(yastn.tensordot(R, Q.conj(), axes=((1, 2), (1, 2))), Q, axes=(1, 0))
            _, S, V = yastn.svd(R, axes=(0, (1, 2)), sU=-Q.s[0])
            return V.unfuse_legs(axes=1), S / max(S.norm(), 1e-300)
        R = R - yastn.tensordot(Q, yastn.tensordot(Q.conj(), R, axes=((0, 1), (0, 1))), axes=(2, 0))
        U, S, _ = yastn.svd(R, axes=((0, 1), 2), sU=Q.s[2])
        return U.unfuse_legs(axes=0), S / max(S.norm(), 1e-300)


def test_expander_interface_and_raise(config_kwargs):
    """ A user-supplied expander runs through tdvp_; invalid input raises. """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    N = 6
    _, _, H = heisenberg_nn(ops, N)
    psi = mps.random_mps(mps.product_mpo(ops.I(), N), n=0, D_total=2).canonize_(to='first')
    E0 = mps.measure_mpo(psi, H, psi)
    outs = list(mps.tdvp_(psi, H, times=(0, 0.2), dt=0.1, method='1site', opts_expmv=opts_expmv,
                          opts_svd={'D_total': 8}, opts_expand={'variant': RandomExpander()}))
    assert max(psi.get_bond_dimensions()) > 2
    assert abs(psi.norm() - 1) < 1e-12 and abs(mps.measure_mpo(psi, H, psi) - E0) < 1e-10  # no truncation
    assert sum(outs[-1].info[-1]['expand']['added'].values()) > 0

    opts = {'method': '1site', 'opts_svd': {'D_total': 8}}
    with pytest.raises(yastn.YastnError, match="TDVP: unknown opts_expand variant"):
        next(mps.tdvp_(psi, H, opts_expand={'variant': 'gse'}, **opts))
    with pytest.raises(yastn.YastnError, match="TDVP: unknown keys in opts_expand"):
        next(mps.tdvp_(psi, H, opts_expand={'k': 2}, **opts))
    with pytest.raises(yastn.YastnError, match="TDVP: expander should have"):
        next(mps.tdvp_(psi, H, opts_expand={'variant': object()}, **opts))
    for hook in ('post_site', 'pre_step'):
        expander = RandomExpander()
        expander.hook = hook
        with pytest.raises(yastn.YastnError, match="TDVP: expander hook .* is reserved"):
            next(mps.tdvp_(psi, H, opts_expand={'variant': expander}, **opts))
    with pytest.raises(yastn.YastnError, match=r"TDVP: unknown keys in opts_expand\['opts'\]"):
        next(mps.tdvp_(psi, H, opts_expand={'opts': {'project_rigth': False}}, **opts))
    for key in ('k_min', 'eta'):
        with pytest.raises(yastn.YastnError, match="TDVP: .* should be non-negative"):
            next(mps.tdvp_(psi, H, opts_expand={key: -1}, **opts))
    for method in ('2site', 'krylov'):
        with pytest.raises(yastn.YastnError, match=f"TDVP: opts_expand .* not supported for method='{method}'"):
            next(mps.tdvp_(psi, H, method=method, opts_svd={'D_total': 8}, opts_expand={}))
    with pytest.raises(yastn.YastnError, match="TDVP: provide opts_svd with opts_expand"):
        next(mps.tdvp_(psi, H, method='1site', opts_expand={}))
    rho = mps.product_mpo(ops.I(), N)
    with pytest.raises(yastn.YastnError, match="TDVP: opts_expand is supported for MPS only"):
        next(mps.tdvp_(rho, H, opts_expand={}, **opts))
    #
    # opts_expand is ignored in steps of other methods, also after switching with yastn.Method
    method = yastn.Method('1site')
    gen = mps.tdvp_(psi, H, times=(0, 0.1, 0.2), method=method, opts_svd={'D_total': 8}, opts_expand={})
    assert 'expand' in next(gen).info[0]  # '1site' with expansion
    method.update_('12site')
    out = next(gen)
    assert out.method == '12site' and 'expand' not in out.info[0]
    out = next(mps.tdvp_(rho, H, method=yastn.Method('krylov'), opts_svd={'D_total': 64}, opts_expand={}))  # no truncation
    assert out.method == 'krylov'
    out = next(mps.tdvp_(rho, H, method=yastn.Method('1site'), opts_svd={'D_total': 8}, opts_expand={}))
    assert out.method == '1site' and 'expand' not in out.info[0]  # no expansion for MPO


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
