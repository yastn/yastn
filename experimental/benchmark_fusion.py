"""Compare uncached SU2xU1 planners with warm lower-level caches."""
import gc
from statistics import median
from time import perf_counter

import yastn
from yastn.sym import sym_SU2xU1 as sym
from yastn.tensor import _auxiliary as aux, _merging as m, _swap_native as native
from yastn.tensor._legbasic import LegBasic


def measure(label, function, repeats=5):
    modes = (0, 1, 2, 4) if native.openmp else (0, 1)
    times = {n: [] for n in modes}
    yastn.set_num_threads_cpp(0)
    reference = function()
    assert len(reference)
    for i in range(repeats+1):
        for n in (modes if i % 2 else reversed(modes)):
            yastn.set_num_threads_cpp(n)
            gc.collect()
            gc.disable()
            try:
                start = perf_counter()
                actual = function()
                elapsed = perf_counter()-start
            finally:
                gc.enable()
            if actual != reference:
                raise AssertionError((label, n))
            del actual
            if i:
                times[n].append(elapsed)
    print(label, 'median_ms', {n: round(1000*median(t), 4) for n, t in times.items()}, flush=True)


def benchmark(rank, nsectors):
    leg = LegBasic(s=1, t=tuple((j, 0) for j in range(nsectors)), D=(12,)*nsectors)
    a = aux._struct(legs=(leg,)*rank, n=(0, 0))
    yastn.clear_cache()
    yastn.set_num_threads_cpp(0)
    blocks = aux.get_blocks(sym, a)
    assert blocks.nblocks > 4096
    print('rank', rank, 'blocks', blocks.nblocks, 'D per sector', leg.D[0])
    args = (sym, (leg.t,)*rank, (1,)*rank, a.n)
    order = (0, 2, 3, 4, 1) + tuple(range(5, rank))
    cyclic = (1, 2, 0) + tuple(range(3, rank))
    axes = ((0, 1),) + tuple((i,) for i in range(2, rank))
    def transpose():
        m._meta_swap_adjacent_fusion_leaves.cache_clear()
        return m._meta_fusion_tree_transpose.__wrapped__(sym, a, order)
    measure('transpose', transpose)
    measure('composition', lambda: m._meta_fusion_tree_transpose.__wrapped__(sym, a, order))
    measure('topology', lambda: aux._get_blocks_topology.__wrapped__(*args)[2])
    measure('f_move', lambda: m._meta_f_move_12_to_23.__wrapped__(sym, a, cyclic))
    measure('prefix', lambda: m._meta_fuse_hard.__wrapped__(sym, a, axes))


if __name__ == '__main__':
    assert all(hasattr(native, name) for name in ('compose', 'prefix', 'topology', 'f_move'))
    for case in ((5, 5), (6, 4)):
        benchmark(*case)
