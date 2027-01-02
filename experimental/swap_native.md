# Optional C++ fusion-tree planners for SU2xU1

## Installation

The default installation works without a compiler. The wheel includes C++
sources and a builder. From a checkout, install in a writable virtual
environment using the Python interpreter that will run the calculation.

```sh
python -m pip install -e ".[fusion]"
python -m yastn.build_fusion --openmp
python -c 'import yastn; print(yastn.get_num_threads_cpp())'
```

For a regular installation use `python -m pip install ".[fusion]"`, change
out of the source directory, then run the same builder. The extra provides
pybind11 headers. The builder also accepts headers bundled with PyTorch.
Use a C++17 compiler with OpenMP on Linux, or Apple Clang and libomp from
PyTorch or Homebrew on macOS. Omit `--openmp` for a serial build. Set `CXX`
to select a compiler. The existing `python experimental/build_swap.py`
entry point works in the checkout.

A build replaces the extension only on success. Restart the interpreter
after building. Rebuild when changing Python ABI, machine architecture or
extension sources. The default install does not run a compiler at import.

## Runtime settings

An importable extension defaults to one thread. Without it the default is
zero (Python). A positive request without an extension warns and uses Python.
A serial build limits positive requests to one thread.

```python
import yastn

print(yastn.get_num_threads_cpp())
yastn.set_num_threads_cpp(4)
yastn.set_num_threads_cpp(1)
yastn.set_num_threads_cpp(0)
```

The setter accepts integers from 0 through 1024. It controls future metadata
cache misses in this process. Call it before starting workers. Existing cache
entries can be reused because the two implementations return equivalent
plans. For a cold comparison use `yastn.clear_cache()` between measurements.
The getter reports the effective limit. Small tables can use fewer threads.
The numerical backend, BLAS, Torch, CPU affinity and Slurm allocation are
configured independently.

Set either variable before importing YASTN. The first spelling takes
precedence when both are present. An explicit setter call overrides both.

```sh
YASTN_CPP_THREADS=4 python simulation.py
YASTN_SWAP_THREADS=4 python simulation.py
YASTN_CPP_THREADS=0 python simulation.py
```

Use a per-task limit on Slurm. For two CPU cores per process, for example,

```sh
#SBATCH --cpus-per-task=2
export YASTN_CPP_THREADS="$SLURM_CPUS_PER_TASK"
srun --cpu-bind=cores python simulation.py
```

## Coverage and fallback

* Only the built-in SU2xU1 symmetry selects the native planners. Each feature
  is checked at runtime. An older extension can still accelerate adjacent
  swaps while unavailable operations use their Python implementations.
* The spin-only path cache shares SU2 paths across U1 sectors. Topology
  batches of at most 4096 external configurations preserve signed U1 sums,
  channel order and the Python channel pool. Large labels, ranks above 32
  and oversized output batches fall back to Python.
* Adjacent swaps and cyclic F moves share indexed row matching and the
  existing spin coefficient functions. Small tables stay in Python.
  An ambiguous masked F move goes through the original Python validation.
* Sparse composition preserves accumulation order, drops exact zeros only
  after enforcing the original budget and retains the sequential plans
  when a combined map would increase work or exceed the budget.
* Hard fusion accelerates the canonical prefix case. It matches both
  decomposition paths and suffix channels. Python handles the general
  layout, ambiguous decompositions, masks and final backend packing.
* OpenMP can parallelize large batches of paths, block matching, independent
  composition rows and prefix lookups. Coefficient callbacks and conversion
  to Python objects still use the GIL.

## Verification

Run the following from the source checkout after building.

```sh
python -m pytest -q tests/tensor/test_fusion_native.py tests/tensor/test_swap_native.py tests/tensor/test_nonabelian_plans.py
PYTHONPATH="$PWD" OMP_WAIT_POLICY=PASSIVE python experimental/benchmark_fusion.py
PYTHONPATH="$PWD" OMP_WAIT_POLICY=PASSIVE python experimental/benchmark_swap.py
```

The fusion benchmark checks exact plan equality before reporting medians
of five alternating trials. It bypasses the selected planner cache and
warms lower-level tables. The transpose case clears adjacent swaps each
time. Composition retains the individual swap plans. Compare end-to-end
runs separately because a cache hit can skip planning altogether.
