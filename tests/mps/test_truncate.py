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
""" Truncation of Mps. """
import warnings
import pytest
import yastn
import yastn.tn.mps as mps
try:
    from ._model_utils import fermions_nn_hopping, heisenberg_ring
except ImportError:  # running the file directly
    from _model_utils import fermions_nn_hopping, heisenberg_ring


def test_truncate(config_kwargs, tol=1e-12):
    """ Test mps.truncate_ on random input states. """

    # initialize random MPO
    N = 14
    Di = 35  # initial D
    Df, svd_tol = 15, 6e-2  # truncation parameters
    for sym, n in [("dense", ()), ("Z2", (0,)), ("Z2", (1,))]:
        ops = yastn.operators.Spin12(sym=sym, **config_kwargs)
        I = mps.product_mpo(ops.I(), N)
        #
        #  truncate MPO keeping the norm;
        #
        psi = 2 * mps.random_mpo(I, D_total=Di)  # extra factor
        assert psi.get_bond_dimensions() == (1, Di, Di, Di, Di, Di, Di, Di, Di, Di, Di, Di, Di, Di, 1)
        psipsi = mps.vdot(psi, psi)
        #
        # canonize psi to the last site; retains the norm in psi.factor for the record
        #
        psi.canonize_(to='last', normalize=False)
        # assert psi.get_bond_dimensions() == (1, 4, 16, Di, Di, Di, Di, Di, Di, Di, Di, Di, Di, Di, 1)
        assert abs(mps.vdot(psi, psi) / psipsi - 1) < tol
        assert psi.is_canonical(to='last', tol=tol)
        #
        # truncate phi while canonizing to the first site;
        # keep the norm of the original state psi in phi.factor
        #
        phi = psi.shallow_copy()
        discarded = phi.truncate_(to='first', opts_svd={'D_total': Df}, normalize=False)
        assert phi.get_bond_dimensions() == (1, 4, Df, Df, Df, Df, Df, Df, Df, Df, Df, Df, Df, 4, 1)
        #
        phiphi = mps.vdot(phi, phi)
        phipsi = mps.vdot(phi, psi)
        #
        assert abs(phiphi / phipsi - 1) < tol
        assert abs(phipsi / psipsi + discarded ** 2 - 1) < tol
        #
        # norm of phi is phi.factor; individual tensors are properly canonized
        assert phi.is_canonical(to='first', tol=tol)

        #
        # truncate MPS forgetting the norm;
        #
        psi = 0.5j * mps.random_mps(I, D_total=Di, n=n)  # extra factor
        assert psi.get_bond_dimensions() == (1, Di, Di, Di, Di, Di, Di, Di, Di, Di, Di, Di, Di, Di, 1)
        psipsi = mps.vdot(psi, psi)
        #
        # canonize psi to the first site; keep track of the norm
        #
        psi.canonize_(to='first', normalize=False)
        assert abs(mps.vdot(psi, psi) / psipsi - 1) < tol
        assert psi.is_canonical(to='first', tol=tol)
        #
        #  truncate phi while canonizing to the last site; truncate based on tolerance
        #
        phi = psi.shallow_copy()
        discarded = phi.truncate_(to='last', opts_svd={'tol': svd_tol})  # normalize=True
        #
        svals = phi.get_Schmidt_values()
        for sval in svals:
            assert min(sval._data) / max(sval.data) > svd_tol * 0.5  # 0.5 as local truncations affect each other
        #
        phiphi = mps.vdot(phi, phi)
        phipsi = mps.vdot(phi, psi)
        assert abs(mps.vdot(phi, phi) - 1) < tol
        assert abs(phipsi ** 2 / psipsi + discarded ** 2 - 1) < tol


def test_zipper(config_kwargs, tol=1e-12):
    """ Test mps.zipper on random input states. """
    N = 13
    for sym, n in [("dense", ()), ("Z2", (0,)), ("Z2", (1,))]:
        #
        #  zipper for MPO @ MPO
        #
        Dai, Dbi = 13, 8  # initial D
        ops = yastn.operators.Spin12(sym=sym, **config_kwargs)
        I = mps.product_mpo(ops.I(), N)
        a = mps.random_mpo(I, D_total=Dai)
        b = mps.random_mpo(I, D_total=Dbi)
        ab = a @ b
        vabab = mps.vdot(ab, ab)
        #
        Df = 31  # final D
        c, discarded = mps.zipper(a, b, opts_svd={'D_total': Df}, normalize=False, return_discarded=True)
        #
        vcc = mps.vdot(c, c)
        vcab = mps.vdot(c, ab)
        assert c.is_canonical(to='first', tol=tol)
        assert abs(vcab / vcc - 1) < tol
        assert abs(vcab / vabab + discarded**2 - 1) < 0.1  # discarded is only an estimate
        assert c.get_bond_dimensions() == (1, Df, Df, Df, Df, Df, Df, Df, Df, Df, Df, 16, 4, 1)

        #
        #  zipper for MPO @ MPS; forgetting the norm
        #
        Dai, Dbi = 17, 11  # initial D
        a = mps.random_mpo(I, D_total=Dai).canonize_(to='last', normalize=False)
        b = mps.random_mps(I, D_total=Dbi, n=n).canonize_(to='first', normalize=False)
        # some random canonization to move norm to .factor
        ab = a @ b
        vabab = mps.vdot(ab, ab)
        #
        c, discarded = mps.zipper(a, b, opts_svd={'tol': 1e-1}, return_discarded=True)  # normalize=True,
        #
        assert c.is_canonical(to='first', tol=tol)
        assert abs(mps.vdot(c, c) - 1) < tol
        #
        vcab = mps.vdot(c, ab)
        assert abs(vcab ** 2 / vabab + discarded**2 - 1) < 0.1  # discarded is only an estimate
        #
        #  default opts_svd truncates only at tol=1e-14, which is exact here
        #
        c = mps.zipper(a, b, normalize=False)
        assert (c - ab).norm() < 1e-10 * ab.norm()


def test_compression(config_kwargs, tol=1e-12):
    """ Test mps.compression on random input states. """
    N = 13
    for sym, n in [("dense", ()), ("Z2", (0,)), ("Z2", (1,))]:
        #
        #  compression for MPO @ MPO; initialize with zipper
        #
        Dai, Dbi = 13, 8  # initial D
        ops = yastn.operators.Spin12(sym=sym, **config_kwargs)
        I = mps.product_mpo(ops.I(), N)
        a = 2.0 * mps.random_mpo(I, D_total=Dai)  # add extra factors
        b = 0.5 * mps.random_mpo(I, D_total=Dbi)
        ab = a @ b
        vabab = mps.vdot(ab, ab)
        #
        Df = 29  # final D
        c = mps.zipper(a, b, opts_svd={'D_total': Df})
        #
        #  optimize overlap
        #
        out = mps.compression_(c, (a, b), method='1site', overlap_tol=1e-4, Schmidt_tol=1e-3,
                               max_sweeps=100, normalize=False)
        #
        vcc = mps.vdot(c, c)
        vcab = mps.vdot(c, ab)
        assert c.is_canonical(to='first', tol=tol)
        assert abs(vcab / vcc - 1) < tol
        assert c.get_bond_dimensions() == (1, 4, 16, Df, Df, Df, Df, Df, Df, Df, Df, 16, 4, 1)
        # converged within desired tolerance
        assert out.doverlap < 1e-4 and out.max_dSchmidt < 1e-3 and out.sweeps < 100
        # absolut convergence is still far from perfect for this Df.
        assert 0.3 < vcab / vabab < 1

        #
        # compression for MPO @ MPS; initialize with zipper
        #
        Dai, Dbi = 17, 11  # initial D
        a = 3.0 * mps.random_mpo(I, D_total=Dai).canonize_(to='last', normalize=False)
        b = mps.random_mps(I, D_total=Dbi, n=n).canonize_(to='first', normalize=False)
        # some random canonization to move norm to .factor
        ab = a @ b
        vabab = mps.vdot(ab, ab)
        #
        c = mps.zipper(a, b, opts_svd={'D_total': 13})  # normalize=True
        #
        #  optimize overlap, testing iterator
        #
        overlap_old, doverlap_old = 0, 1
        for out in mps.compression_(c, (a, b),
                                    method='2site', opts_svd={'D_total': 13},
                                    max_sweeps=2, iterator=True):  # normalize=True
            assert doverlap_old > out.doverlap and overlap_old < out.overlap
            overlap_old, doverlap_old = out.overlap, out.doverlap
            assert out.max_discarded_weight > 0
        #
        assert c.is_canonical(to='first', tol=tol)
        assert abs(mps.vdot(c, c) - 1) < tol

        #
        # compression for MPS; initialize with truncate_
        #
        Dai = 57
        a = mps.random_mps(I, D_total=Dai, n=n).canonize_(to='last', normalize=False)
        c = a.shallow_copy()
        c.truncate_(to='first', opts_svd={'D_total': 13}, normalize=False)
        #
        #  optimize overlap
        #
        out = mps.compression_(c, (a,), method='2site', opts_svd={'D_total': 13},
                               Schmidt_tol=1e-3, max_sweeps=50, normalize=False)
        #
        assert out.max_dSchmidt < 1e-3  # is converged based on Schmidt values
        vaa, vca, vcc = mps.vdot(a, a), mps.vdot(c, a), mps.vdot(c, c)
        assert c.is_canonical(to='first', tol=tol)
        assert abs(vca / vcc - 1) < tol
        assert 0.6 < vca / vaa < 1


def test_compression_raise(config_kwargs):
    ops = yastn.operators.Spin12(sym='dense', **config_kwargs)
    N = 7
    I = mps.product_mpo(ops.I(), N=N)
    H = mps.random_mpo(I, D_total=5)
    psi0 = mps.random_mpo(I, D_total=4)
    psi1 = mps.random_mpo(I, D_total=4)

    with pytest.raises(yastn.YastnError):
        psi1.truncate_()
        # truncate_: provide opts_svd.
    with pytest.raises(yastn.YastnError):
        mps.compression_(psi1, [H, psi0], method='1site', Schmidt_tol=-1)
        # Compression: Schmidt_tol has to be positive or None.
    with pytest.raises(yastn.YastnError):
        mps.compression_(psi1, [H, psi0], method='1site', overlap_tol=-1)
        # Compression: overlap_tol has to be positive or None.
    with pytest.raises(yastn.YastnError):
        mps.compression_(psi1, [H, psi0], method='one-site')
        # Compression: method one-site not recognized.
    with pytest.raises(yastn.YastnError, match="Compression: max_sweeps has to be a positive integer"):
        mps.compression_(psi1, [H, psi0], method='1site', max_sweeps=0)
    with pytest.raises(yastn.YastnError):
        mps.compression_(psi1, [H, psi0], method='2site')
        # Compression: provide opts_svd for 2site method.
    for new, msg in [('2site', "Compression: provide opts_svd for 2site method"),
                     ('one-site', "Compression: method one-site not recognized")]:
        # yastn.Method updated in between sweeps is validated before each sweep
        method = yastn.Method('1site')
        gen = mps.compression_(psi1, [H, psi0], method=method, max_sweeps=3, iterator=True)
        next(gen)
        method.update_(new)
        with pytest.raises(yastn.YastnError, match=msg):
            next(gen)
    with pytest.raises(yastn.YastnError):
        psi_Np1 = mps.Mps(N=N+1)
        mps.zipper(H, psi_Np1)
        #  Zipper: Mpo and Mpo/Mps must have the same number of sites to be multiplied.
    with pytest.raises(yastn.YastnError):
        H_pbc = mps.Mpo(N, periodic=True)
        mps.zipper(H_pbc, psi0)
        # Zipper: Application of MpoPBC on Mpo is currently not supported. Contact developers to add this functionality.

    psi = mps.random_mps(I, D_total=4)
    with pytest.raises(yastn.YastnError, match="Zipper: the first argument should be an MPO"):
        mps.zipper(psi, psi, opts_svd={'tol': 1e-12})
    with pytest.raises(yastn.YastnError, match="Zipper: the first argument should be an MPO"):
        mps.zipper(psi, I, opts_svd={'tol': 1e-12})


def test_compression_sum(config_kwargs, tol=1e-10):
    """ Compression onto sums of targets; small system where bond dimension 4 is exact. """
    ops = yastn.operators.SpinlessFermions(sym='Z2', **config_kwargs)
    N = 5
    I, terms, _ = fermions_nn_hopping(ops, N, t=-1.0)
    terms += [mps.Hterm(0.2 * i, [i], [ops.n()]) for i in range(N)]
    H = mps.generate_mpo(I, terms)
    Dmax = 4  # maximal bond dimension of any state on 5 sites with local dimension 2
    opts_svd = {'D_total': Dmax}
    #
    # sum of targets: H|psi> + 2j|psi> + (-H + 3H)|psi>; the last term is a nested Env_sum
    psi = mps.random_mps(I, n=0, D_total=Dmax)
    target = [[H, psi], [2j * psi], [[-H, 3 * H], psi]]
    ref = 3 * (H @ psi) + 2j * psi
    for method in ('2site', '1site'):
        phi = mps.random_mps(I, n=0, D_total=Dmax)
        mps.compression_(phi, target, method=method, max_sweeps=10, opts_svd=opts_svd, normalize=False)
        assert (phi - ref).norm() < tol * ref.norm()
    #
    # scaled MPS multiplied from the right, as in Krylov vectors; with normalize=True, out.overlap is the norm of the target
    w = mps.random_mps(I, n=0, D_total=2)
    target = [[H, psi], [psi * -0.7], [w * (0.3 - 0.2j)]]
    ref = H @ psi - 0.7 * psi + (0.3 - 0.2j) * w
    phi = mps.zipper(H, psi, opts_svd=opts_svd)
    out = mps.compression_(phi, target, method='2site', max_sweeps=2, opts_svd=opts_svd)
    assert abs(out.overlap - ref.norm()) < tol * ref.norm()
    assert (phi - ref / ref.norm()).norm() < tol
    #
    # the same for MPO; (H - 1)^2 = H H - 2 H + 1
    target = [[H, H], [-2 * H], [I]]
    ref = H @ H - 2 * H + I
    Dmax = 16  # maximal bond dimension of any MPO on 5 sites with local dimension 2
    for method in ('2site', '1site'):
        phi = mps.random_mpo(I, D_total=Dmax)
        mps.compression_(phi, target, method=method, max_sweeps=10, opts_svd={'D_total': Dmax}, normalize=False)
        assert (phi - ref).norm() < tol * ref.norm()
    #
    # H acting on the bra side of the MPO; here, H H is the same
    target = [[H.on_bra(), H], [-2 * H], [I]]
    for method in ('2site', '1site'):
        phi = mps.random_mpo(I, D_total=Dmax)
        mps.compression_(phi, target, method=method, max_sweeps=10, opts_svd={'D_total': Dmax}, normalize=False)
        assert (phi - ref).norm() < tol * ref.norm()


def test_compression_sum_pbc(config_kwargs, tol=1e-10):
    """
    Compression onto targets with MpoPBC. The Heisenberg ring is translation-invariant,
    so its MPO with sites shifted cyclically, i.e., with a non-trivial connecting bond, is the same operator.
    """
    ops = yastn.operators.Spin12(sym='U1', **config_kwargs)
    N = 5
    I, _, H = heisenberg_ring(ops, N)
    HP = mps.Mpo(N, periodic=True)
    for i in range(N):
        HP[(i + N // 2) % N] = H[i].copy()
    assert HP[0].get_shape(axes=0) > 1  # non-trivial connecting bond
    #
    Dmax = 4  # maximal bond dimension of any state on 5 sites with local dimension 2
    opts_svd = {'D_total': Dmax}
    psi = mps.random_mps(I, n=1, D_total=Dmax)
    Hpsi = H @ psi
    phi = mps.zipper(HP, psi, opts_svd={'D_total': 64}, normalize=False)  # no truncation during zipping
    assert (phi - Hpsi).norm() < tol * Hpsi.norm()
    #
    # sum of targets: HP|psi> + 2j|psi> + (-HP + 3HP)|psi>; the last term is a nested Env_sum
    # a random initial state with U1 symmetry can miss charge sectors, so '2site' is used first;
    # '1site' starts from the result for a different target, with the right charge sectors
    target = [[HP, psi], [2j * psi], [[-HP, 3 * HP], psi]]
    ref = 3 * Hpsi + 2j * psi
    phi = mps.random_mps(I, n=1, D_total=Dmax)
    mps.compression_(phi, target, method='2site', max_sweeps=10, opts_svd=opts_svd, normalize=False)
    assert (phi - ref).norm() < tol * ref.norm()
    phi = 3 * Hpsi - 2j * psi
    mps.compression_(phi, target, method='1site', max_sweeps=10, normalize=False)
    assert (phi - ref).norm() < tol * ref.norm()


def test_compression_zero(config_kwargs):
    """ Exactly zero target gives a zero MPS (no NaN from normalization) in zipper and compression_. """
    ops = yastn.operators.SpinlessFermions(sym='Z2', **config_kwargs)
    N = 5
    I, _, H = fermions_nn_hopping(ops, N, t=-1.0)
    H[2] = 0 * H[2]  # H is now exactly zero
    HP = mps.Mpo(N, periodic=True)  # the same, as MpoPBC
    for i in range(N):
        HP[(i + 2) % N] = H[i].copy()
    psi = mps.random_mps(I, n=0, D_total=4)
    opts_svd = {'D_total': 4}
    #
    for normalize in (False, True):
        for op in (H, HP):
            phi = mps.zipper(op, psi, opts_svd=opts_svd, normalize=normalize)
            assert phi.norm() == 0
        for method in ('2site', '1site'):
            phi = mps.random_mps(I, n=0, D_total=4)
            out = mps.compression_(phi, [H, psi], method=method, max_sweeps=2, opts_svd=opts_svd, normalize=normalize)
            assert phi.norm() == 0 and out.overlap == 0


@pytest.mark.parametrize("method", ['1site', '2site'])
@pytest.mark.parametrize("normalize", [True, False])
def test_compression_doverlap(config_kwargs, method, normalize, tol=1e-10):
    """ Changes of the overlap are calculated for normalized psi, also if the initial psi has a norm different from 1. """
    ops = yastn.operators.Spin12(sym='Z2', **config_kwargs)
    I = mps.product_mpo(ops.I(), N=6)
    target = mps.random_mps(I, n=0, D_total=8)
    psi = mps.random_mps(I, n=0, D_total=4).canonize_(to='first')
    overlap_old = mps.vdot(psi, target)
    psi = 3 * psi  # canonical, with the norm in psi.factor
    for out in mps.compression_(psi, target, method=method, max_sweeps=2, iterator=True,
                                opts_svd={'D_total': 4}, normalize=normalize):
        assert abs(out.doverlap - abs((out.overlap - overlap_old) / out.overlap)) < tol
        assert abs(psi.norm() - (1 if normalize else abs(out.overlap))) < tol
        overlap_old = out.overlap


@pytest.mark.parametrize('dtype', ['float64', 'complex128'])
def test_statistics_types(config_kwargs, dtype):
    """ Statistics reported by MPS algorithms are Python numbers, strings, or None, for all backends. """
    ops = yastn.operators.Spin12(sym='Z2', **config_kwargs)
    N, opts_svd = 4, {'D_total': 2}
    I = mps.product_mpo(ops.I(), N=N)
    H = mps.generate_mpo(I, [mps.Hterm(1, [n, n + 1], [ops.x(), ops.x()]) for n in range(N - 1)] +
                            [mps.Hterm(0.5, [n], [ops.z()]) for n in range(N)])

    def psi():
        return mps.random_mps(I, D_total=4, dtype=dtype).canonize_(to='first')

    def check(x, complex_fields=()):
        """ Exact types, as np.float64 is a subclass of float. """
        if hasattr(x, '_fields'):
            x = x._asdict()
        if isinstance(x, dict):
            for k, v in x.items():
                if k in complex_fields and dtype == 'complex128':
                    assert type(v) is complex, k
                else:
                    check(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                check(v)
        else:
            assert type(x) in (int, float, bool, str, type(None)), type(x)

    opts = {'max_sweeps': 2, 'Schmidt_tol': 1e-12, 'opts_svd': opts_svd}
    for method in ('1site', '2site'):
        check(mps.dmrg_(psi(), H, project=[psi()], method=method, energy_tol=1e-12, **opts))
        check(mps.compression_(psi(), [H, psi()], method=method, overlap_tol=1e-12, **opts), complex_fields=('overlap',))
    for method in ('2site', 'krylov'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)  # truncated Krylov vectors
            check(list(mps.tdvp_(psi(), H, times=0.1, method=method, opts_svd=opts_svd)))
    check(list(mps.tdvp_(psi(), H, times=0.1, method='1site', opts_svd=opts_svd, opts_expand={})))
    for norm_method in ('exact', 'compress'):
        check(mps.projection_error(psi(), H, norm_method=norm_method, opts_svd=opts_svd), complex_fields=('E',))
    check(mps.zipper(H, psi(), opts_svd=opts_svd, return_discarded=True)[1])
    check(psi().truncate_(to='last', opts_svd=opts_svd))


if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
