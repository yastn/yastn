"""Cross-check accelerated SU2xU1 plans and the optional-extension contract."""
from types import SimpleNamespace
import numpy as np
import pytest

import yastn
from yastn.sym import sym_SU2xU1 as sym
from yastn.tensor import _merging as m, _auxiliary as aux
from yastn.tensor._legbasic import LegBasic


@pytest.fixture(autouse=True)
def reset_planning():
    old = yastn.get_num_threads_cpp()
    yastn.clear_cache()
    try:
        yield
    finally:
        yastn.set_num_threads_cpp(old)
        yastn.clear_cache()


def sample(rank=5, sign=1):
    charges = ((0, -1), (0, 1), (1, 0), (2, 0))
    legs = tuple(LegBasic(s=sign*(-1)**i, t=charges, D=(1, 2, 1, 2)) for i in range(rank))
    return aux._struct(legs=legs, n=(1, 1) if rank%2 else (0, 0))


def plans(a):
    t = aux.get_blocks(sym, a)
    assert t.nblocks > 32
    return (m._meta_fusion_tree_transpose(sym, a, (0, 2, 3, 4, 1)),
            m._meta_f_move_12_to_23(sym, a, (1, 2, 0, 3, 4)),
            m._meta_fuse_hard(sym, a, ((0, 1, 2), (3,), (4,))))


@pytest.mark.parametrize('bad', [-1, 1025, True, 1.5, '2'])
def test_validate_threads(bad):
    with pytest.raises(ValueError):
        yastn.set_num_threads_cpp(bad)



def test_defaults_and_overrides(monkeypatch):
    monkeypatch.delenv('YASTN_CPP_THREADS', raising=False)
    monkeypatch.delenv('YASTN_SWAP_THREADS', raising=False)
    monkeypatch.setattr(m, '_load_swap_native', lambda: None)
    assert m._initial_cpp_threads() == 0
    with pytest.warns(RuntimeWarning, match='using Python'):
        yastn.set_num_threads_cpp(4)
    assert yastn.get_num_threads_cpp() == 0
    monkeypatch.setattr(m, '_load_swap_native', lambda: SimpleNamespace(openmp=False))
    assert m._initial_cpp_threads() == 1
    with pytest.warns(RuntimeWarning, match='without OpenMP'):
        yastn.set_num_threads_cpp(4)
    assert yastn.get_num_threads_cpp() == 1
    monkeypatch.setattr(m, '_load_swap_native', lambda: SimpleNamespace(openmp=True))
    assert m._initial_cpp_threads() == 1
    monkeypatch.setenv('YASTN_SWAP_THREADS', '4')
    assert m._initial_cpp_threads() == 4
    monkeypatch.setenv('YASTN_CPP_THREADS', '2')
    assert m._initial_cpp_threads() == 2
    yastn.set_num_threads_cpp(3)
    assert yastn.get_num_threads_cpp() == 3
    monkeypatch.setenv('YASTN_CPP_THREADS', '0')
    monkeypatch.setattr(m, '_load_swap_native', lambda: pytest.fail('Loaded disabled module'))
    assert m._initial_cpp_threads() == 0
    monkeypatch.setenv('YASTN_CPP_THREADS', '-1')
    with pytest.raises(ValueError, match='YASTN_CPP_THREADS'):
        m._initial_cpp_threads()


def test_python_fallback(monkeypatch):
    yastn.set_num_threads_cpp(0)
    def unexpected():
        pytest.fail('Loaded extension while disabled')
    monkeypatch.setattr(m, '_load_swap_native', unexpected)
    a = sample()
    expected = plans(a)
    yastn.clear_cache()
    monkeypatch.setattr(m, '_load_swap_native', lambda: SimpleNamespace(openmp=True))
    yastn.set_num_threads_cpp(2)
    assert plans(a) == expected
    yastn.clear_cache()
    monkeypatch.setattr(m, '_load_swap_native', lambda: None)
    with pytest.warns(RuntimeWarning, match='using Python'):
        yastn.set_num_threads_cpp(2)
    assert plans(a) == expected


@pytest.fixture
def native():
    return pytest.importorskip('yastn.tensor._swap_native')


@pytest.mark.parametrize('sign', [-1, 1])
def test_all_planners(native, monkeypatch, sign):
    yastn.set_num_threads_cpp(0)
    a = sample(sign=sign)
    expected = plans(a)
    reference = aux.get_blocks(sym, a)
    for workers in ((1, 2, 4) if native.openmp else (1,)):
        yastn.clear_cache()
        yastn.set_num_threads_cpp(workers)
        assert yastn.get_num_threads_cpp() == workers
        seen = set()
        def checked(key, fn):
            def run(*args):
                result = fn(*args)
                if key == 'f_move':
                    assert result and result[0]
                elif key != 'compose':
                    assert result is not None
                seen.add(key)
                return result
            return run
        with monkeypatch.context() as patch:
            keys = ('plan', 'compose', 'prefix', 'topology', 'f_move', 'spin_paths')
            for key in keys:
                patch.setattr(native, key, checked(key, getattr(native, key)))
            assert plans(a) == expected
            assert sym.fusion_paths(((1, 1), (1, -2), (2, 2)), (0, 1)) == (((2, -1),),)
            got = aux.get_blocks(sym, a)
            assert got.channels == reference.channels
            np.testing.assert_array_equal(got.t, reference.t)
            np.testing.assert_array_equal(got.slc, reference.slc)
            assert seen == set(keys)


@pytest.mark.parametrize('length', [2, 3, 4])
def test_masked_prefix(native, length):
    a = sample(sign=-1)
    yastn.set_num_threads_cpp(0)
    n = aux.get_blocks(sym, a).nblocks
    a = a.mask_from_ind(n, list(range(1, n, 3)))
    axes = (tuple(range(length)),) + tuple((i,) for i in range(length, 5))
    def run():
        return m._meta_fuse_hard(sym, a, axes, lazy_threshold=1.0)
    expected = run()
    assert len(expected[0]) > 32
    yastn.clear_cache()
    yastn.set_num_threads_cpp(2 if native.openmp else 1)
    assert run() == expected


def test_composition_limits_and_order(native):
    # The first and third entries cancel. Promoting the next multiply to
    # fused multiply-add would also change the last bit for some weights.
    shape = (2, 3)
    a = ((0, 12, shape, 0.1), (0, 6, shape, 1.), (1, 12, shape, -0.1),
         (1, 6, shape, 0.7), (1, 18, shape, 0.4))
    b = ((0, 0, shape, 0.3), (0, 1, shape, 0.3))
    assert m._compose_swap_metadata_python((a, b), 2) is None
    assert len(m._compose_swap_metadata_python((a, b), 3)) == 2
    for tables, budget in (((a, b), 2), ((a, b), 3), ((a, b*10), 3),
                           ((a, ()), 2), (((), b), 2), ((a, b, b), 10)):
        assert native.compose(tables, budget, 2) == m._compose_swap_metadata_python(tables, budget)
    with pytest.raises(ValueError):
        native.compose((a, b), 0, 2)


def test_parallel_ranges(native):
    leg = LegBasic(s=1, t=tuple((j, 0) for j in range(4)), D=(1, 2, 1, 2))
    a = aux._struct(legs=(leg,)*6, n=(0, 0))
    def run():
        topo = aux.get_blocks(sym, a)
        assert topo.nblocks > 4096
        return (topo.channels, m._meta_fusion_tree_transpose(sym, a, (0, 2, 3, 1, 4, 5)),
                m._meta_f_move_12_to_23(sym, a, (1, 2, 0, 3, 4, 5)),
                m._meta_fuse_hard(sym, a, ((0, 1), (2,), (3,), (4,), (5,))))
    yastn.set_num_threads_cpp(0)
    expected = run()
    yastn.clear_cache()
    yastn.set_num_threads_cpp(2 if native.openmp else 1)
    assert run() == expected
    # Exercise the parallel reduction with a successful, nonempty result.
    table = tuple((i, i, (1,), 1.) for i in range(5000))
    assert native.compose((table, table), 5000, 2) == table


def test_topology_signed_order(native):
    rng = np.random.default_rng(42)
    for rank in (3, 4, 5, 6, 8):
        t = rng.integers(0, 4, size=(128, rank, 2), dtype=np.int64)
        # Include a known valid path even for sparse target sectors.
        t[0] = 0
        t[0, 0] = (2, 1)
        signs = tuple((-1)**i for i in range(rank))
        target = (2, 1)
        yastn.set_num_threads_cpp(0)
        ref = [sym.signed_fusion_paths(tuple(map(tuple, row)), target, signs) for row in t]
        counts, paths = native.topology(t, signs, *target, 2)
        assert counts == tuple(map(len, ref))
        assert paths and paths == tuple(tuple(x for charge in path for x in charge)
                                        for row in ref for path in row)
    with pytest.raises(ValueError):
        native.topology(t, (1,), *target, 2)
