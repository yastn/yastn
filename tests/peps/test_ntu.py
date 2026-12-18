"""NTU boundaries expressed through CTM corners and edges."""
import pytest
import yastn
import yastn.tn.fpeps as fpeps


def random_peps(config_kwargs, fermionic, geometry):
    config = yastn.make_config(sym='Z2' if fermionic else 'none',
                               fermionic=fermionic, **config_kwargs)
    config.backend.random_seed(19)
    kwargs = dict(t=(0, 1), D=(1, 1)) if fermionic else dict(D=(2,))
    leg = yastn.Leg(config, s=1, **kwargs)
    trivial = yastn.Leg(config, s=1, t=(config.sym.zero(),), D=(1,))
    tensors = {}
    for site in geometry.sites():
        legs = [leg if geometry.nn_site(site, d) is not None else trivial for d in 'tlbr']
        legs[0], legs[3] = legs[0].conj(), legs[3].conj()
        tensor = yastn.rand(config, legs=legs + [leg], dtype='complex128')
        tensors[site] = tensor / tensor.norm()
    return fpeps.Peps(geometry, tensors=tensors)


@pytest.mark.parametrize('which', ['NN', 'NN+', 'NN++', 'NNN', 'NNN+', 'NNN++',
                                  'Ladder1', 'Ladder2', 'Ladder3'])
@pytest.mark.parametrize('fermionic', [False, True])
@pytest.mark.parametrize('boundary,dims', [('infinite', (1, 1)), ('obc', (4, 4))])
def test_ntu_to_envctm_bond(config_kwargs, which, fermionic, boundary, dims):
    geometry = fpeps.SquareLattice(dims=dims, boundary=boundary)
    psi = random_peps(config_kwargs, fermionic, geometry)
    ntu = fpeps.EnvNTU(psi, which=which)
    for bond, direction in [(((0, 0), (0, 1)), 'h'), (((0, 0), (1, 0)), 'v')]:
        s0, s1 = bond
        metric = ntu.bond_metric(psi[s0], psi[s1], s0, s1, direction).g
        for ordered_bond in (bond, bond[::-1]):
            env = ntu.to_envctm(ordered_bond)
            assert isinstance(env, fpeps.EnvCTM)
            assert env[s0] is not env[s1]
            converted = env.bond_metric(psi[s0], psi[s1], s0, s1, direction).g
            assert (metric / metric.norm() - converted / converted.norm()).norm() < 1e-11


@pytest.mark.parametrize('which', ['NN', 'NNN', 'NNN+'])
@pytest.mark.parametrize('fermionic', [False, True])
@pytest.mark.parametrize('boundary,dims', [('infinite', (1, 1)), ('infinite', (2, 3)),
                                         ('obc', (3, 3))])
def test_ntu_to_envctm_reusable(config_kwargs, which, fermionic, boundary, dims):
    geometry = fpeps.SquareLattice(dims=dims, boundary=boundary)
    psi = random_peps(config_kwargs, fermionic, geometry)
    ntu = fpeps.EnvNTU(psi, which=which)
    env = ntu.to_envctm()
    ops = (yastn.operators.SpinlessFermions(sym='Z2', **config_kwargs) if fermionic
           else yastn.operators.Spin12(sym='dense', **config_kwargs))
    O, P = (ops.cp(), ops.c()) if fermionic else (ops.sz(), ops.sz())
    for bond, direction in [(((0, 0), (0, 1)), 'h'), (((0, 0), (1, 0)), 'v')]:
        s0, s1 = bond
        metric = ntu.bond_metric(psi[s0], psi[s1], s0, s1, direction).g
        converted = env.bond_metric(psi[s0], psi[s1], s0, s1, direction).g
        assert (metric / metric.norm() - converted / converted.norm()).norm() < 1e-11
        exact_bond = ntu.to_envctm(bond)
        for ordered_bond in (bond, bond[::-1]):
            value = env.measure_nn(O, P, bond=ordered_bond)
            assert abs(value - exact_bond.measure_nn(O, P, bond=ordered_bond)) < 1e-11
            assert abs(value - env.measure_nsite_exact_oe(O, P, sites=ordered_bond, optimizer='greedy')) < 1e-11
    site = (0, 0)
    assert abs(env.measure_1site(ops.I(), site=site) - 1) < 1e-11
    window = [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert abs(env.measure_nsite_exact_oe(*[ops.I()] * 4, sites=window, optimizer='greedy') - 1) < 1e-11


def test_ntu_to_envctm_invalid_bond(config_kwargs):
    psi = random_peps(config_kwargs, False, fpeps.SquareLattice(dims=(1, 1)))
    env = fpeps.EnvNTU(psi)
    for bond in [(0, 0), ((0, 0), (1, 1)), ((0, 0), (0, 0))]:
        with pytest.raises(yastn.YastnError, match='bond|nearest-neighbor'):
            env.to_envctm(bond)
    for which in ['NN+', 'NN++', 'NNN++', 'Ladder2']:
        with pytest.raises(yastn.YastnError, match='requires a bond'):
            fpeps.EnvNTU(psi, which=which).to_envctm()


@pytest.mark.parametrize('which', ['NN', 'NN+', 'NN++', 'NNN', 'NNN+', 'NNN++', 'Ladder2'])
def test_ntu_to_envctm_purification(config_kwargs, which):
    ops = yastn.operators.SpinfulFermions(sym='U1xU1xZ2', **config_kwargs)
    geometry = fpeps.SquareLattice(dims=(2, 2))
    psi = fpeps.product_peps(geometry, ops.I())
    bonds = [((0, 0), (0, 1)), ((0, 0), (1, 0))]
    for bond in bonds:
        gate = fpeps.gates.gate_nn_hopping(1, 0.2j, ops.I(), ops.c('u'), ops.cp('u'), bond=bond)
        psi.apply_gate_(gate)
    ntu = fpeps.EnvNTU(psi, which=which)
    for bond, direction in zip(bonds, ['h', 'v']):
        s0, s1 = bond
        env = ntu.to_envctm(bond)
        original = ntu.bond_metric(psi[s0], psi[s1], s0, s1, direction).g
        converted = env.bond_metric(psi[s0], psi[s1], s0, s1, direction).g
        assert (original / original.norm() - converted / converted.norm()).norm() < 1e-11
        for ordered_bond in (bond, bond[::-1]):
            value = env.measure_nn(ops.cp('u'), ops.c('u'), bond=ordered_bond)
            exact = env.measure_nsite_exact_oe(ops.cp('u'), ops.c('u'), sites=ordered_bond,
                                              optimizer='greedy')
            assert abs(value - exact) < 1e-11
