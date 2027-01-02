"""Replay an uncached SU2xU1 swap against warm block and coefficient tables."""
from statistics import median
from time import perf_counter

from yastn.sym import sym_SU2xU1
from yastn.tensor import _merging as merging, _swap_native
from yastn.tensor._auxiliary import _struct, get_blocks
from yastn.tensor._legbasic import LegBasic


def benchmark(rank, nsectors, repeats=7):
    sectors = tuple((j, 0) for j in range(nsectors))
    leg = LegBasic(s=1, t=sectors, D=(2,) * nsectors)
    struct = _struct(legs=(leg,) * rank, n=(0, 0))
    plan = merging._meta_swap_adjacent_fusion_leaves.__wrapped__
    pos = rank // 2
    count = get_blocks(sym_SU2xU1, struct).nblocks
    modes = (0, 1, 4) if _swap_native.openmp else (0, 1)
    times = {threads: [] for threads in modes}
    saved = merging._SWAP_THREADS
    try:
        merging._SWAP_THREADS = 0
        reference = plan(sym_SU2xU1, struct, pos)
        assert reference[2] and count >= 32
        for trial in range(repeats + 1):
            for threads in (modes if trial % 2 else reversed(modes)):
                merging._SWAP_THREADS = threads
                start = perf_counter()
                result = plan(sym_SU2xU1, struct, pos)
                elapsed = perf_counter() - start
                if result != reference:
                    raise AssertionError(f"Different swap plan with {threads} threads")
                del result
                if trial:
                    times[threads].append(elapsed)
    finally:
        merging._SWAP_THREADS = saved
    print(f"blocks={count} terms={len(reference[2])} median_ms=",
          {n: round(1000 * median(t), 3) for n, t in times.items()}, flush=True)


if __name__ == "__main__":
    for case in ((4, 4), (5, 5), (6, 4), (6, 5)):
        benchmark(*case)
