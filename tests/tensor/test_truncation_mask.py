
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
""" yastn.truncation_mask() """
import pytest
import yastn

tol = 1e-12


def test_svd_multiplets(config_kwargs):
    #
    # fixing tensor for testing
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    S0 = yastn.Tensor(config_U1, isdiag=True)
    S1 = yastn.Tensor(config_U1, isdiag=True)
    v0  = [1, -1, 0.1001, 0.1000, 0.1000, 0.0999, 0.001001, 0.001000, 0, 0, 0]
    vp1 = [1,  1, 0.1000, 0.1000, 0.0010, 0]
    vm1 = [1, -0.98, 0.1000, -0.0999, 0]
    vm2 = [-0.1000, -0.0998, 0.0010]
    S0.set_block(ts=(0, 0), Ds=11, val=v0)
    S0.set_block(ts=(1, 1), Ds=6, val=vp1)
    S0.set_block(ts=(-1, -1), Ds=5, val=vm1)
    S0.set_block(ts=(-2, -2), Ds=3, val=vm2)
    #
    v0  = [-1, 0.001001, 1, 0.001000, 0, 0, 0, 0.1001, 0.1000, 0.1000, 0.0999]
    vp1 = [1, -0.0999, 0, -0.98, 0.1000]
    vm1 = [1, 0.0010, 1, 0.1000, 0.1000, 0]
    vm2 = [-0.0998, 0.0010, -0.1000]
    S1.set_block(ts=(0, 0), Ds=11, val=v0)
    S1.set_block(ts=(1, 1), Ds=5, val=vp1)
    S1.set_block(ts=(-1, -1), Ds=6, val=vm1)
    S1.set_block(ts=(-2, -2), Ds=3, val=vm2)
    #
    Db0 = {(0,): 3, (1,): 4,  (-2,): 5}
    tb0 = {(0,): 0.01, (-1,): 0.5, (-2,): 0.1}
    Db1 = {(0,): 3, (-1,): 4, (-2,): 5}
    tb1 = {(0,): 0.01, (1,): 0.5,  (-2,): 0.1}

    for S, Db, tb in [(S0, Db0, tb0), (S1, Db1, tb1)]:
        #
        #  D_total
        Smask = yastn.truncation_mask(S, which='LM', D_total=12)
        assert sum(Smask.data) == 12 and abs(sum(Smask.data * S.data).item() - 2.4201) < tol
        Smask = yastn.truncation_mask(S, which='LR', D_total=12)
        assert sum(Smask.data) == 12 and abs(sum(Smask.data * S.data).item() - 4.701001) < tol
        Smask = yastn.truncation_mask(S, which='SM', D_total=13)
        assert sum(Smask.data) == 13 and abs(sum(Smask.data * S.data).item() - 0.004201) < tol
        Smask = yastn.truncation_mask(S, which='SR', D_total=11)
        assert sum(Smask.data) == 11 and abs(sum(Smask.data * S.data).item() + 2.2787) < tol
        #
        #  tol
        Smask = yastn.truncation_mask(S, which='LM', tol=0.09999999)
        assert sum(Smask.data) == 13 and abs(sum(Smask.data * S.data).item() - 2.5201) < tol
        Smask = yastn.truncation_mask(S, which='LR', tol=0.09999999)
        assert sum(Smask.data) == 10 and abs(sum(Smask.data * S.data).item() - 4.6001) < tol
        #
        #  D_block
        Smask = yastn.truncation_mask(S, which='LM', D_block=5)
        assert sum(Smask.data) == 18 and abs(sum(Smask.data * S.data).item() - 2.3224) < tol
        Smask = yastn.truncation_mask(S, which='SR', D_block=Db)
        assert sum(Smask.data) == 10 and abs(sum(Smask.data * S.data).item() + 0.9978) < tol
        #
        #  tol_block
        Smask = yastn.truncation_mask(S, which='LM', tol_block=0.09999999)
        assert sum(Smask.data) == 14 and abs(sum(Smask.data * S.data).item() - 2.4203) < tol
        Smask = yastn.truncation_mask(S, which='LR', tol_block=tb)
        assert sum(Smask.data) == 6 and abs(sum(Smask.data * S.data).item() - 2.4000) < tol
        #
        #  hermitian
        Smask = yastn.truncation_mask(S, which='LR', tol=0.09999999, hermitian=True)
        assert sum(Smask.data) == 8 and abs(sum(Smask.data * S.data).item() - 4.4001) < tol
        #
        #  largest_gap
        Smask = yastn.truncation_mask(S, which='LM', D_total=12, largest_gap=True)
        assert sum(Smask.data) == 16 and abs(sum(Smask.data * S.data).item() - 2.4203) < tol
        Smask = yastn.truncation_mask(S, which='LR', D_total=12, largest_gap=True)
        assert sum(Smask.data) == 15 and abs(sum(Smask.data * S.data).item() - 4.704001) < tol
        Smask = yastn.truncation_mask(S, which='LR', D_total=15, largest_gap=True)
        assert sum(Smask.data) == 15 and abs(sum(Smask.data * S.data).item() - 4.704001) < tol
        #
        #  eps_multiplet
        Smask = yastn.truncation_mask(S, which='LM', D_total=12, eps_multiplet=1e-2)
        assert sum(Smask.data) == 6 and abs(sum(Smask.data * S.data).item() - 2.0200) < tol
        Smask = yastn.truncation_mask(S, which='LM', D_total=6, eps_multiplet=1e-2)
        assert sum(Smask.data) == 6 and abs(sum(Smask.data * S.data).item() - 2.0200) < tol
        Smask = yastn.truncation_mask(S, which='LR', D_total=17, eps_multiplet=1e-6)
        assert sum(Smask.data) == 15 and abs(sum(Smask.data * S.data).item() - 4.704001) < tol
        #
        with pytest.raises(yastn.YastnError,
                        match="Truncation by tolerance with which='SR' or 'SM' is not supported."):
            yastn.truncation_mask(S, which="SR", tol=1e-2)
        #
        with pytest.raises(yastn.YastnError,
                        match="Truncation by tolerance with which='SR' or 'SM' is not supported."):
            yastn.truncation_mask(S, which="SM", tol=1e-2)
        #
        with pytest.raises(yastn.YastnError,
                        match="Truncation by block cannot be used when multiplet-related schmes are invoked."):
            yastn.truncation_mask(S, tol_block=1e-2, largest_gap=True)
        #
        with pytest.raises(yastn.YastnError,
                        match="Only which = 'LM' or 'LR' are supported when multiplet-related schmes are invoked."):
            yastn.truncation_mask(S, which='SR', eps_multiplet=1e-2)
        #
        with pytest.raises(yastn.YastnError,
                        match="Truncation multiplets cannot perform both schemes largest_gap and eps_multiplets simultaneously."):
            yastn.truncation_mask(S, eps_multiplet=1e-2, largest_gap=True)
        #
        with pytest.raises(yastn.YastnError,
                        match="requires S to be diagonal."):
            yastn.truncation_mask(S.diag())


def test_truncation_mask_strongest_criterion(config_kwargs):
    """ criteria are applied independently; only elements that satisfy all of them are kept """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(4, 3))
    S = yastn.zeros(config=config_U1, legs=[leg, leg.conj()], isdiag=True)
    S.set_block(ts=0, Ds=4, val=[8, 7, 6, 5])
    S.set_block(ts=1, Ds=3, val=[4, 2, 1])
    #
    for kwargs, expected in [({'D_total': 4}, [5, 6, 7, 8]),
                             ({'D_block': 3}, [1, 2, 4, 6, 7, 8]),
                             ({'D_block': 3, 'D_total': 4}, [6, 7, 8]),  # 5 is discarded by D_block; 4 by D_total
                             ({'D_block': 3, 'D_total': 5}, [4, 6, 7, 8]),
                             ({'tol_block': 0.7, 'D_total': 5}, [4, 6, 7, 8]),
                             ({'tol_block': 0.7, 'D_total': 4}, [6, 7, 8]),
                             ({'tol': 0.45, 'D_block': 3}, [4, 6, 7, 8]),
                             ({'tol': 0.45, 'D_block': 3, 'D_total': 4}, [6, 7, 8])]:
        Smask = yastn.truncation_mask(S, **kwargs)
        assert sorted(Smask.apply_mask(S, axes=0).data.tolist()) == expected, kwargs


def test_truncation_mask_eps_multiplet(config_kwargs):
    """ partially truncated multiplets are truncated down; a multiplet of the smallest values is kept if nothing is truncated """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    S = yastn.Tensor(config=config_U1, isdiag=True)
    S.set_block(ts=0, Ds=3, val=[4, 1, -1])
    S.set_block(ts=1, Ds=3, val=[4, 2, -1])
    #
    for which, D_total, expected in [('LR', float('inf'), [-1, -1, 1, 2, 4, 4]),
                                     ('LR', 6, [-1, -1, 1, 2, 4, 4]),
                                     ('LR', 5, [1, 2, 4, 4]),
                                     ('LR', 4, [1, 2, 4, 4]),
                                     ('LR', 3, [2, 4, 4]),
                                     ('LR', 2, [4, 4]),
                                     ('LR', 1, [4]),  # cut inside the multiplet of the largest values
                                     ('LM', float('inf'), [-1, -1, 1, 2, 4, 4]),
                                     ('LM', 6, [-1, -1, 1, 2, 4, 4]),
                                     ('LM', 5, [2, 4, 4]),
                                     ('LM', 4, [2, 4, 4]),
                                     ('LM', 3, [2, 4, 4]),
                                     ('LM', 1, [4])]:
        for scale in (1, 1e-6, 1e6):  # eps_multiplet is a relative tolerance
            Smask = yastn.truncation_mask(scale * S, which=which, D_total=D_total, eps_multiplet=1e-3)
            assert sorted(Smask.apply_mask(S, axes=0).data.tolist()) == expected, (which, D_total, scale)
    #
    # a cut inside the multiplet of the largest values keeps exactly D_total values
    T = yastn.Tensor(config=config_U1, isdiag=True)
    T.set_block(ts=0, Ds=3, val=[4, 4, 1])
    T.set_block(ts=1, Ds=2, val=[4, 2])
    for D_total, expected in [(1, [4]), (2, [4, 4]), (3, [4, 4, 4]), (4, [2, 4, 4, 4])]:
        Smask = yastn.truncation_mask(T, D_total=D_total, eps_multiplet=1e-3)
        assert sorted(Smask.apply_mask(T, axes=0).data.tolist()) == expected, D_total
    #
    with pytest.warns(DeprecationWarning, match="use truncation_mask"):
        Smask = yastn.truncation_mask_multiplets(S, tol=float('-inf'), D_total=5)
    assert sorted(Smask.apply_mask(S, axes=0).data.tolist()) == [1, 2, 4, 4]


def test_truncation_mask_zeros(config_kwargs):
    """ default tolerance -inf switches the tolerance off, also for zero blocks and zero tensors; tol >= 0 removes zeros. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(2, 3))
    inf = float('inf')

    for val0, kwargs, expected in [([2, 1], {}, (2, 3)),
                                   ([2, 1], {'D_total': 4}, (2, 2)),
                                   ([2, 1], {'D_block': 10}, (2, 3)),
                                   ([2, 1], {'D_block': 1}, (1, 1)),
                                   ([2, 1], {'D_block': {(0,): 1, (1,): 2}}, (1, 2)),
                                   ([2, 1], {'tol_block': {(0,): 0.6, (1,): -inf}}, (1, 3)),
                                   ([2, 1], {'tol': 0}, (2, 0)),
                                   ([2, 1], {'tol_block': 0}, (2, 0)),
                                   ([0, 0], {}, (2, 3)),
                                   ([0, 0], {'D_total': 10}, (2, 3)),
                                   ([0, 0], {'D_block': 2}, (2, 2)),
                                   ([0, 0], {'tol': 0}, (0, 0)),
                                   ([0, 0], {'tol_block': 0}, (0, 0))]:
        S = yastn.zeros(config=config_U1, legs=[leg, leg.conj()], isdiag=True)
        S.set_block(ts=0, Ds=2, val=val0)
        for which in ['LR', 'LM']:
            Smask = yastn.truncation_mask(S, which=which, **kwargs)
            assert (Smask[(0, 0)].sum().item(), Smask[(1, 1)].sum().item()) == expected, (val0, kwargs)

    # svd_with_truncation keeps the legs if there is no tolerance
    a = yastn.zeros(config=config_U1, legs=[leg, leg.conj()])
    for kwargs in [{}, {'D_total': 10}, {'D_block': 10}]:
        U, S, V = yastn.svd_with_truncation(a, axes=(0, 1), **kwargs)
        assert (U @ S @ V).get_legs() == a.get_legs()


def test_truncation_mask_custom_function(config_kwargs):
    """ mask_f replaces the default truncation; all other truncation parameters are ignored. """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    leg = yastn.Leg(config_U1, s=1, t=(0, 1), D=(4, 3))
    S = yastn.zeros(config=config_U1, legs=[leg, leg.conj()], isdiag=True)
    S.set_block(ts=0, Ds=4, val=[8, 7, 6, 5])
    S.set_block(ts=1, Ds=3, val=[4, 2, 1])
    kwargs = {'mask_f': lambda x: x < 6.5,  # keeps the smallest values
              'D_total': 1, 'D_block': 1, 'tol': 0.9, 'tol_block': 0.9}
    #
    Smask = yastn.truncation_mask(S, **kwargs)
    St = Smask.apply_mask(S, axes=0)
    assert sorted(St.data.tolist()) == [1, 2, 4, 5, 6]
    #
    # hermitian matrix with eigenvalues, and singular values, in S
    Q, _ = yastn.qr(yastn.rand(config_U1, legs=[leg, leg.conj()], dtype='complex128'), axes=(0, 1), sQ=-1)
    a = Q @ S @ Q.H
    Qt = Smask.apply_mask(Q, axes=1)
    at = Qt @ St @ Qt.H
    #
    U, Ssvd, V = yastn.svd_with_truncation(a, axes=(0, 1), **kwargs)
    assert yastn.norm(U @ Ssvd @ V - at) < tol * yastn.norm(a)
    Seig, U = yastn.eigh_with_truncation(a, axes=(0, 1), **kwargs)
    assert yastn.norm(U @ Seig @ U.H - at) < tol * yastn.norm(a)
    for x in (Ssvd, Seig):
        assert x.get_shape() == (5, 5)


def test_truncation_mask_zero_spectrum(config_kwargs):
    """ Without tol, an all-zero spectrum is truncated only by D_total and D_block (no nan from -inf * 0). """
    config_U1 = yastn.make_config(sym='U1', **config_kwargs)
    S = yastn.Tensor(config_U1, isdiag=True)
    S.set_block(ts=(0, 0), Ds=3, val=[0, 0, 0])
    S.set_block(ts=(1, 1), Ds=2, val=[0, 0])
    #
    assert kept(yastn.truncation_mask(S)) == {0: 3, 1: 2}
    assert sum(kept(yastn.truncation_mask(S, D_total=4)).values()) == 4
    assert kept(yastn.truncation_mask(S, D_block=1)) == {0: 1, 1: 1}
    for D_block in ({(0,): 1}, {0: 1}):  # charges can be given as integers; missing blocks are removed
        assert kept(yastn.truncation_mask(S, D_block=D_block)) == {0: 1, 1: 0}
    #
    # with explicit tol, zero values are not above tol * max(S) and are truncated
    assert kept(yastn.truncation_mask(S, tol=1e-12)) == {0: 0, 1: 0}
    assert kept(yastn.truncation_mask(S, D_block=2, tol_block=1e-12)) == {0: 0, 1: 0}


def kept(mask):
    """ Number of elements kept by the mask in each charge sector. """
    leg = mask.apply_mask(mask, axes=0).get_legs(axes=0)
    return {t: dict(zip(leg.t, leg.D)).get((t,), 0) for t, in mask.get_legs(axes=0).t}


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0", "--backend", "torch"])
