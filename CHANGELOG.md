02-01-2027
- new `yastn.tn.mps.evolve_`, an alias of `yastn.tn.mps.tdvp_`.


01-01-2027
- Statistics reported by `yastn.tn.mps.dmrg_`, `tdvp_`, `compression_`, `zipper`, `projection_error`, and `truncate_`, and the discarded weight
returned by `yastn.linalg.svd_with_truncation`, are Python numbers. Some of them were scalars of the backend, e.g., 0-dimensional torch tensors.
- `yastn.tn.mps.tdvp_` and `tdvp_Kraus_`: `TDVP_out.info` has a dict for each time step, also without `method='krylov'` or `opts_expand`; previously, it was `None`.
  A new key `expmv` summarizes calls of `yastn.expmv` in the step (`error`, `tol`, `ncv`, `krylov_steps`). A warning is emitted if `error` is above `10 * tol`.
- `yastn.linalg.svd_with_truncation` with a partial SVD `policy`: if neither `D_block` nor `k_block` is given, `D_total` sets the number of singular values
  computed in each block; previously, it raised an error. It still does for `largest_gap` and `mask_f`, or if `D_total` is not given.
- `yastn.tn.mps.tdvp_` with `method='krylov'`: `opts_krylov['tol_krylov']` is renamed to `opts_krylov['krylov_tol']`. A time step is split into substeps
  only as long as this reduces the error enough; a warning is emitted if `krylov_tol` is not reached.
- `yastn.tn.mps.tdvp_Kraus_`: `opts_svdK` is renamed to `opts_svd_kraus`. New argument `method`, `'2site'` (the default) or `'1site'`, is placed before `opts_expmv`.
  The two sweeps of a time step mirror each other, which makes the method second order in `dt`. `YastnError` is raised if `psi` is not an MPO (purification).
- `yastn.tn.mps.generate_mpo`: argument `f_map` is removed; the fermionic order follows the order of sites.
  Several terms with complex operators and real amplitudes give a complex MPO; previously, they raised an error.
- `yastn.tn.mps.generate_mpo` is much faster and uses less memory for many terms, e.g., for all-to-all 2-site terms and hundreds of sites.
  Terms that vanish, e.g., with a product of two fermionic creation operators at the same site, are allowed; previously, they could raise an error. If all terms vanish or cancel out, the result is a zero MPO with bond dimensions equal to one.
- `yastn.tn.mps.generate_mpo`: new argument `triangular`. With `True`, MPO tensors have a block-triangular form with exact identities in the corners.
- `yastn.tn.mps.mps_from_tensor`: the default is `canonize='first'`, as documented; previously, it was `'last'`.
- `yastn.tn.mps.measure_1site`, `measure_2site`, and `measure_nsite` raise `YastnError` for sites outside of the MPS. `measure_1site` and `measure_2site` also raise it
  if there is no operator for the single requested site or bond; previously, they returned an empty dictionary.
- `yastn.tn.mps.zipper`: `opts_svd=None` truncates with `tol=1e-14`; previously, it raised an error. `YastnError` is raised if the first argument is an MPS.
- `yastn.tn.mps.add` raises `TypeError` for unknown keyword arguments, and `yastn.tn.mps.tdvp_` raises `YastnError` for unknown keys in `opts_expand['opts']`;
  previously, they were silently ignored.
- `yastn.tn.mps.tdvp_` with `normalize=True` and 2-site updates: the final state is normalized also if the initial one is canonical with `factor` different from 1.
- `yastn.tn.mps.dmrg_`: `energy` does not include the penalty terms of `project`; `denergy` of the first sweep is correct for an initial state
  with `factor` different from 1.


31-12-2026
- `yastn.linalg.svd` with `policy='krylov'` respects `Uaxis`, `Vaxis`, `fix_signs`, and `svd_on_cpu`; they were ignored, and signs were always fixed.
- `yastn.svds` and `yastn.linalg.svd` with `policy='krylov'`: for charges missing in a dict `k_block`, the smallest of its values is used,
  as for other partial solvers in `yastn.linalg.svd`; previously, there was no limit.
- `yastn.svds`: new defaults are `tol=1e-12` (previously 0, i.e., machine precision) and `maxiter=100` (previously `None`).
  Unknown keyword arguments, and `k` that is not a positive integer, raise `YastnError`; previously they were silently ignored or gave an empty result.
- `yastn.linalg.svd` with `policy='krylov'` and `yastn.svds`: gradients of blocks decomposed with a dense SVD are regularized, as for `policy='fullrank'`;
  previously, they were nan for low-rank or degenerate blocks.
- `yastn.expmv`: the error is estimated with a safer bound on the growth rate; previously, it could be underestimated for a vector weakly coupled
  to a quickly growing part of the space. `YastnError` is raised if `ncv_max` is so small that it would take thousands of very short time steps.
- `yastn.tn.mps.tdvp_` with `method='krylov'` does not assume a hermitian `H` by default. The default of `opts_krylov['hermitian']`
  is the value in `opts_expmv`, or `False`; it was `True`. Set it to `True` for a hermitian `H`, as it is faster.
- Dictionaries `D_block`, `k_block`, and `tol_block` in truncated decompositions can have integer keys for symmetries with a single charge;
  previously, such keys were silently not matched. Keys of a wrong length raise `YastnError`.
- `yastn.expmv`, `yastn.eigs`, `yastn.lin_solver`, and `yastn.svds` raise `YastnError` if `tol` is negative or nan, or if `ncv`, `ncv_max`, or `maxiter` are not integers.
- `yastn.add` raises `TypeError` for unknown keyword arguments, and so do `yastn.expmv`, `yastn.eigs`, and `yastn.lin_solver`, which pass them to `add`;
  previously they were silently ignored.


30-12-2026
- `yastn.expmv`, `yastn.eigs`, `yastn.lin_solver`, and `yastn.svds` have a common setup of the Krylov space: convergence is tested after each new vector from dimension `ncv`,
  up to dimension `ncv_max` (a new keyword argument). By default, `eigs` has `ncv_max` equal to `ncv`, i.e., it builds the same space as before.
  In `lin_solver`, `ncv` was the largest dimension; use `ncv_max` instead. `info` has new fields `ncv` and `tol`.
- `yastn.expmv`: `ncv` was the initial guess of the size of the Krylov space; the default is now 5, with `ncv_max` equal to 30.
  `info['ncv']` is the largest dimension used, and not a guess for the next call. `info['error']` includes the growth of errors during the evolution
  and rounding errors; `info` has a new field `converged`.
- `yastn.svds`: `ncv` was the dimension of the Krylov space for a restart; use `ncv_max` instead. A diagonal tensor raises `YastnError`.
- `yastn.eigs`: `tol` is relative to the norm of `f`, instead of the eigenvalue.
- `yastn.lin_solver`: the initial guess is optional (`v0=None`, a zero vector). New argument `stagnation` stops restarts that do not reduce
  the residual enough. `info` has new fields `residuals` and `stagnated`.


29-12-2026
- new `yastn.KrylovVector` (a `typing.Protocol`) states what `yastn.expmv`, `yastn.eigs`, and `yastn.lin_solver` need
  from a vector; other objects raise `YastnError`.
- `yastn.Tensor.expand_krylov_space` is removed; it was used only by the Krylov methods.
- new `yastn.Tensor.from_raw_tensor` creates a tensor with no symmetry from an array of the backend, without copying
  its data; the inverse of `yastn.Tensor.to_raw_tensor`.
- `gaussian_leg`, and thus `random_mps` and `random_mpo`, uses cyclic distance between charges for `Z3`; charges 1 and 2 are now equally distant from 0.


28-12-2026
- `rand_like` keeps missing blocks of the tensor (lazy blocks); previously all allowed blocks were filled. Use the new argument `keep_lazy=False` to fill all of them. `rand_like` by default follows `dtype` and `device` of the tensor, instead of defaults from its configuration.
- `contract_with_unroll` and `get_contraction_path` raise `YastnError` for inconsistent labels, as `ncon` and `einsum`;
  previously, a contracted index listed in the output was silently dropped.
- `contract_with_unroll` raises `TypeError` for unknown keyword arguments; previously they were silently ignored.
- `contract_with_unroll` and `get_contraction_path` raise `YastnError` if slices in `unroll` do not cover the leg exactly once;
  previously, the result was a sum over the provided slices.
- `eig`: argument `nU` is removed, as the charge of the tensor has to be zero. `ValueError` is raised if a full set of linearly independent
  eigenvectors is not found, e.g., for a defective matrix; previously, incorrect `U` and `V` were returned.


27-12-2026
- `einsum` raises `YastnError` when an outgoing index is missing after `->`, also for an empty output, e.g., `'ij->'`;
  omit `->` to have outgoing indices filled in automatically. `order` can name only contracted indices, without repetitions.
- `einsum` and `ncon` raise `YastnError` when a contracted index labels more than two legs;
  previously, for an even number of them, legs were contracted in pairs.
- `ncon`: argument `conjs` is removed; `einsum`: `*` in subscripts is removed. Use `Tensor.conj` instead.
- `ncon`: arguments after `inds` are keyword-only.


26-12-2026
- `eigh_with_truncation` supports `eps_multiplet` and `hermitian`, as `svd_with_truncation`; previously they were silently ignored.


25-12-2026
- `Tensor.switch_signature` supports meta-fused legs.
- `eye(isdiag=False)` for hard-fused legs: `n` is the total charge of the tensor, and the result has only charges of the provided legs.


14-12-2026
- new `yastn.tn.mps.mutual_information_2site` calculating mutual information between pairs of sites.

13-12-2026
- new `yastn.tn.mps.rdm_1site` and `yastn.tn.mps.rdm_2site` calculating reduced density matrices for many sites
  or pairs of sites, reusing environments.
- `yastn.tn.mps.rdm` is normalized to unit trace, also when `psi` is not normalized.

02-12-2026
- new `yastn.tn.mps.tdvp_Kraus_` combining 1-site or 2-site TDVP with local Kraus maps to simulate open-system dynamics of a purification.

30-11-2026
- `yastn.linalg.svd_with_truncation` (also `yastn.Tensor.svd_with_truncation`) has a new argument `return_discarded`;
  if `True`, it also returns the discarded weight, i.e., the norm of truncated singular values divided by the norm of all.
- `yastn.tn.mps.MpsMpoOBC.conj` and `conjugate_transpose` have a new argument `keep_virtual_signature`;
  if `True`, signatures of virtual legs are switched back to the original ones, e.g., to allow `H + H.conjugate_transpose(keep_virtual_signature=True)`.

28-11-2026
- `yastn.svds` is rewritten: Golub-Kahan-Lanczos bidiagonalization with thick restarts, done separately in each charge
  sector, with all operations on the backend (numpy or torch).

26-11-2026
- `yastn.lin_solver` supports restarts (restarted GMRES) with new arguments `maxiter` and `return_info`, with `tol`
  the target residual relative to the norm of `b`; Arnoldi iterations with reorthogonalization are used also for
  `hermitian=True` (more accurate for large `ncv`), and the solution is differentiable with respect to `b` with torch.
- `yastn.eigs` supports thick restarts (thick-restart Lanczos for hermitian operators) with `maxiter > 1`,
  converging to `tol` in the relative residual, and a new argument `return_info`; the default `maxiter=None` keeps
  a single Krylov space as before. Invalid `which` or `ncv <= k` now raise `YastnError`.
- `yastn.lin_solver` works for complex problems with the torch backend, returns an initial guess that is already
  the solution instead of raising, and solves the projected problem exactly if the Krylov space becomes invariant.
- `yastn.svds`: the unused argument `rng` is removed, and `v0` other than `None` raises `YastnError` (it was ignored).
- new `yastn.is_full_rank` (also `yastn.Tensor.is_full_rank`) checking if a tensor, as a matrix between two groups of legs,
  spans the space of the legs on one side, including charge sectors allowed by the legs but without blocks in the tensor.

25-11-2026
- `yastn.tn.mps.tdvp_` with `method='12site'` for MPS decides between 1-site and 2-site updates from the part of `H|psi>`
  in the two-site tangent space at a bond, instead of the Schmidt values; bonds now grow also without `opts_svd['tol']`,
  or with a large `tol`, as in `method='2site'`.
- `yastn.expmv` no longer limits the size of the Krylov space by the number of elements of the input vector,
  which did not converge when the linear map adds blocks absent in that vector.

22-11-2026
- `yastn.tn.mps.tdvp_` has a new argument `opts_expand` for bond expansion in `method='1site'`;
  the first variant is controlled bond expansion (CBE). `TDVP_out.info` is also filled for steps with expansion.

19-11-2026
- new `yastn.tn.mps.projection_error` estimating the projection error of 1-site TDVP for MPS and splitting it into
  the part captured by the two-site tangent space and the remainder.
- `yastn.tn.mps.tdvp_` supports `method='krylov'` (global Krylov time step with MPS Krylov vectors), controlled by
  the new argument `opts_krylov`. `TDVP_out` has new trailing fields `method` and `info`, the latter filled for `'krylov'` steps.
- `yastn.tn.mps.tdvp_` reads `method` before each time step, so that `yastn.Method` updated in place in between
  the yielded snapshots switches the method (previously, the method was fixed at the start).

18-11-2026
- remove `yastn.tn.mps.MpsMpoOBC.save_to_hdf5`, as HDF5 is no longer supported; use `to_dict` / `from_dict`.
- `yastn.tn.mps.MpsMpoOBC.virtual_leg` has its argument renamed from `ind` to `to`, and raises `YastnError` for `to`
  other than `'first'` or `'last'` (previously returned `None`).
- `yastn.tn.mps.MpsMpoOBC.from_dict` raises `YastnError` for an unsupported `dict_ver` (previously returned `None`).
- `yastn.truncation_mask` with the default `tol` / `tol_block` (no tolerance) keeps an all-zero spectrum up to
  `D_total` / `D_block`; previously `-inf * 0` gave `nan` (with a numpy `RuntimeWarning`) and all values were truncated.

16-11-2026
- new `yastn.operators.ColorfulFermions` with predefined operators for fermions with three color species
  (`'r'`, `'g'`, `'b'`; 8-dimensional local space) in `Z2`, `U1`, `U1xU1xU1` (distinguishable species) and
  `U1xU1xU1xZ2` (indistinguishable species) symmetries: `I`, `n`, `cp`, `c`, `vec_n`, `space`, `key`,
  Gell-Mann operators `gell_mann(k)` and SU(3) generators `su3(k) = gell_mann(k) / 2`
  (off-diagonal ones only for `Z2` and `U1`).
- new symmetries `yastn.sym.sym_U1xU1xU1` and `yastn.sym.sym_U1xU1xU1xZ2`, available in `make_config`
  as `sym='U1xU1xU1'` and `sym='U1xU1xU1xZ2'`.
- new `yastn.sym.SYMMETRIES` registry mapping names to predefined symmetries; `make_config(sym=<str>)`
  resolves names there, and its error message lists the registered names.

15-11-2026
- new `to_nonsymmetric(native=False, key=None)` for `yastn.tn.mps.MpsMpoOBC` / `MpoPBC`, `yastn.tn.fpeps.Peps`,
  `EnvCTM` and `EnvBoundaryMPS`, converting all tensors with `Tensor.to_nonsymmetric`; not supported for fermionic configs.

10-10-2026
- license changed from Apache-2.0 to GPL-3.0-or-later; LICENSE, package metadata and
  source-file headers updated accordingly.


29-07-2026
- backend-agnostic GPU builder of the cuTensor tensordot metadata: `_meta_tensordot_cutensor_gpu`
  no longer calls torch directly. The array backend is loaded from `backend_id` and injected into
  its helpers, so the GPU meta path can run on any numpy-like backend (torch now; cupy/jax in future).
- new `yastn.backend.import_backend(backend_id)` returning the backend module for a `BACKEND_ID`
  ('np', 'torch', 'torch_cutensor'); `make_config` now uses it to resolve string backends.
- new `make_config` option `meta_tensordot_policy` ('cpu' | 'gpu' | 'auto', default 'auto') selecting
  the algorithm that builds the block-sparsity metadata for `tensordot`; 'auto' uses the GPU builder
  when a GPU device is present, otherwise the CPU builder. Can be overridden with the environment
  variable `YASTN_META_CUTENSOR` = 'GPU' | 'CPU'.
- new `make_config` option `lazy_threshold` (float) controlling lazy initialization of contraction
  outputs — only the blocks actually needed are created instead of all symmetry-allowed blocks —
  based on the fraction of blocks involved; `0` disables lazy evaluation (default for the cuTensor
  backend), values toward `1` enable it more aggressively, and it defaults to `0.5` on other backends.
- backends expose low-level, numpy-aligned array primitives used by the GPU meta:
  `unique`, `searchsorted`, `isin`, `nonzero`, `cumsum`, `concatenate`, `repeat`, `where`,
  `zeros_like`, `full_like`, `arange`; backend `DTYPE` gains `int32` and `int64`.


20-07-2026
- renaming torch_cpp to torch_cutensor backend

24-12-2021
- is_independent for pytorch backend now compares values of pointers

21-12-2021
- `get_blocks_charges` renamed to `get_blocks_charge`, `get_blocks_shapes` renamed to `get_blocks_shape`,
  `print_blocks` renamed to `print_blocks_shape`

19-12-2021
- `move_to_device` in backend is renamed to `move_to` and now handles both device and dtype
  conversions

4-5-2021
- config is now assumed to contain default_dtype and default_device. Property `device` is no
  longer part of the config
- Tensor has a new property `device`. All blocks of a given tensor must reside on the same device.
  This might be changed in the future.
- plain Tensor constructor accepts `device` argument, which overrides config.default_device
- tensor creation ops zeros, rand, randR, randC, ones, eye now accepts `dtype` and `device`
  arguments which override the defaults given in config
- functions `fill_tensor`, `set_block`, and `_set_block` now accept dtype argument overriding
  default specified in config.default_dtype
- functions `set_block` and `_set_block` now accept `device` argument. The `device` argument
  must agree with the `Tensor.device` property
- new auxiliary function `unique_dtype` has been introduced. If all blocks of a given tensor
  share the same dtype it is returned by the function. Otherwise, it returns `False`.
- BUGFIX: tensordot called with diagonal tensor as one of the arguments did not update both
  `Tensor.s` and `Tensor.struct.s` signatures.

18-5-2021
- signature `s` and tensor charge `n` are now a part fo `struct`
- T.s and T.n return `s` and `n` as property.
- struct can be provided in Tensor(), and this overrides `s` and `n` (convinient for internal operations within module)
- There is no property `Tensor.device`
- `device` is in config (because config is inherited by new tensors).
  It cen be overriden when initializing Tensor(), e.g. in initialization functions, or using `Tensor.to_device`
- `set_blocks` and `_set_blocks` do not accept argument `device`
- new function get_device (of a block) in the backend
- new test in function is_consistent, that check if all blocks are on the same device,
  and if it matches device (this can be unwanted test in numpy ...)
- flipping signature of diag tensor in tensordot is commented out (moving toward general signature of diagonal tensor)

24-04-2021
- change syntax of `linalg.expmv` and `linalg.eigs` with support in _krylov

27-5-2021
- `requires_grad_` function added to Tensor interface which allows to turn on operation tracking on all blocks
- property `requires_grad` added to Tensor which returns `True` if any of the blocks has operation tracking enabled
- fix passing dtype to `backend.to_tensor`. The latter always uses specified dtype (without try ... except ...)

04-06-2021
- new function `add_leg` which addes an auxiliary leg with dimension 1, carrying a charge of the tensor (or part of it)

07-06-2021
- option `reverse` added to `to_dense()`, `to_numpy()` and `to_nonsymmetric()` functions allowing for reverse
  ordering of blocks. If `True`, the blocks are ordered by their charges in descending order.

08-06-2021
- refactoring of mps. Moved to folder yamps in the main catalogue.
  It is fully operational, but we still need to add some functionality.

04-07-2021
- fuse_legs has parameter mode = None, 'meta', 'hard', providing support for hard fusion
  None uses default that can be set in config.default_fusion (if not set, default_fusion='meta').
  config.force_fusion overrides mode set in the code
  hard-fusion applied on tensor that have been meta-fused first changes all (!) meta-fusions into hard fusions
- function `fuse_meta_to_hard()` changes all meta fusions into hard fusions;
  and do nothing if there are no meta fusions
- hard fusion keeps the information about history. mismatches in hard-fusions are cought and
  resolved in tensordot (todo: add such support for vdot, trace, norm_diff, _add__, ...)

07-07-2021
- `_leg_struct_truncation` accepts `tol_block` parameter, which truncates spectral values
  in each block individually relative to spectral value of largest magnitude within the block

20-07-2021
- `ncon` numerates dangling legs with indices starting from 0 (or -0) towards negative.
  This allows to match python numbering conventions.
- handling hard-fusion mismatches in `__add__`, `__sub__`, `apxb`, `norm_diff`.
  In the first three also catches a possibility to introduce bond dimension mismatch in the result.

02-11-2021
- new funciton `broadcast(a, b, axis, conj)`.
  Perform broadcasted multiplication of leg axis of tensor a by diagonal tensor b.
  Only axis of tensor a is specified, following convention that diagonal tensor
  has signature (1, -1) or (-1, 1). [for real b, there is no chance for uncatched error of wrong conjugation of b].
  Do not change the order of legs in tensor a (unlike tensordot).
  It is called by tensordot (together with moveaxis) for operations involving diagonal tensor.
- in `set_block` allow to have ts as a tuple of tuples.
  This is more natural syntax when number of symmetry charges is greater than one.
- in `svd` and `eigh` new option `untruncated_S` addtionally returns dict uS with a copy
  (i.e. not a clone) of singular- or eigenvalues. uS also has field `D` with
  truncated bond dimensions.

17-11-2021
- new function `mask(a, b, axis)` where tensor b is diagonal.
  Applies mask based on nonzero elements of b on specified axis of tensor a.
  Results in a new projected tensor with truncated bond dimensions (also possibly removed charges) on leg of a given by axis.
- define magic methods for <, <=, >, >= to create logical tensors -- intended as diagonal masks.
  It passes <, <=, >, >= on the level of backend block tensors.

8-12-2021
- in `load_from_dict` perform checks only after loading all the block; this speeds up loading if there are many blocks.

17-12-2021
- `tensordot` has a new parameter `policy` switching between dot that marges and unmerges effective 2d blocks (`merge`) and direct block by block multiplication (`direct`). Default is `hybrid` that switches between those two based on a simple heuristics. It can be fixed in config files under variable `default_tensordot`.

19-12-2021
- introduce property `tensor.ndim` replacing `tensor.mlegs` and `tensor.ndim_n` replacing `tensor.nlegs`.  Property `tensor.size` replaces `tensor.get_size()`
  property `tensor.s` returns signature of meta-fused legs (i.e. showing only part of native signeture). property `tensor.s_n` return full (native) signature.
  `tensor.s`, `tensor.s_n` and `tensor.n` return tuple. `tensor.get_rank(native)` and `tensor.get_signature(native)` are unified getters.

20-12-2021
- removed flag _check["check_signature"] and _check["check_consistency"]. Performing tests of correctness is fast, so it is not critical to switch it off.

23-12-2021
- add option `force_tensordot` to config, that enforces specific policy used by tensordot
- BUGFIX: fuse_legs(.. mode='hard') was breaking for dense tensor -- this is now fixed (even though using hard fusion for dense tensor does not give anything)
- BUGFIX: fix some issues with passing device to config during initialization

25-12-2021
- add function yastn.clear_cache() to clear caches of all lru_cache employed to speed-up precomputing.

01-01-2022
- remove function `norm_diff(a, b)`. Use `norm(a - b)` instead.
- `svd` got argument `policy` = `fullrank` (default) or `lowrank`.
  `svd_lowrank` calls `svd` with policy = `lowrank`

06-01-2022
- change function names `export_to_dict` to `save_to_dict`, `export_to_hdf5` to `save_to_hdf5`
  `import_from_dict` to `load_from_dict`; `import_from_hdf5` to `load_from_hdf5`
- save/load functions are changed to use 1d data container.
  It is now also more robust, using only native python/numpy data structures, i.e. no NamedTuples used by yastn.
  WARNING: Backward compatibility is broken!

08-01-2022
- New function `remove_leg`
- define `abs` as a magic method `__abs__`. Function `absolut` has been removed.
- define `__matmul__`, giving shorthand a @ b == yastn.tensordot(a, b, axes=(a.ndim - 1, 0))
- BUGFIX: raising exceptions when .diag() cannot be used to create diagonal tensor
- BUGFIX: ncon in some rare special case could ignore content of conjs.
- new function `einsum` (for now a place holder doing nothing).
- new function `move_leg` which is an alias to `moveaxis`

v0.9
  the last version employing dictionary of blocks before the transition to a single 1d data structure

13-03-2022
- Transition to 1d data structure
- dtype and device removed from config
- `unique_dtype` replaced by `get_dtype`
- properties `tensor.dtype`, `tensor.yastn_dtype`, `tensor.device`
- new function '__setitem__()' that gives direct access to change existing blocks
- in rsqrt(x, cutoff) cutoff is done with respect to x, not sqrt(x)
- new function `grad()` that generates gradient yastntensor

07-04-2022
- `apply_mask` replaces function `mask`.
- `apply_mask` and `broadcast` take diagonal tensor (to be use as a mask or to broadcast) as the first argument.
  Previously it was the second argument.
- `apply_mask` and `broadcast` can apply the same mask to a few tensors in a single-line execution.
- `svd` and `eigh` do not support truncation
- new function `truncation_mask` generates a mask tensor that can be used for truncation,
  but this is not the only way such mask can be obtianed.
 - `svd_with_truncation` and `eigh_with_truncation` combine pure `svd` with `truncation_mask` and `apply_mask`
 - `broadcast` does not take conj argument anymore
 - `svd_lowrank` is depreciated. Call it though `policy='lowrank'` in `svd`

01-05-2022
- svd_with_truncation can take mask-generating funcion as an argument
- function `truncation_mask_multiplets` to retain multiplets in generating mask for truncation

30-05-2022
- function `Leg` generates `_Leg` object describing linear space of a single tensor leg.
  It takes, signature `s`, list of charges `t` and corresponding dimensions `D`, as well as symmetry (or config).
- function `yastn.legs_union(*legs)` creates a leg that describes a space being an union of provided spaces/legs.
- tensor has method `.get_legs(axes=None)` outputing `_Leg` (or list of specified legs, of list of all tensor legs for axis=None). It also carries information about fusions.
- Initializing tensor with `yastn.ones`, `yastn.zeors`, `yastn.rand`, `yastn.eye` takes list of a list of legs,(argument `legs`). Old input with `s`, `t`, `D` is supported and providing any of those parameters overrides argument `legs`
- methods `to_numpy`, `to_dense`, `to_nonsymmetric` take dict `legs` specifying how to fill-in zeros to make output consistent with provided `legs` (for now does not work for mismatch in hard fusions). This replaces old argument `leg_structures`.
- `truncation_mask` does not have arguments keep_multiplets and multiplets_eps, as there is specialised function `truncation_mask_multiplets`

17-6-2022
- a new version of `yastn.block` that supports tracking history of blocking; to resolve possible merge conflicts
- `.drop_leg_history(axis=None)` gives a shallow copy of the tensor, where information about fusion/blocking history on some legs (of all for axis=None) is dropped.
- `Leg` got method `.history()` that returns a string representation of the fusion history, with 'o' marking original legs, `s` is for sum, `p` is for product, 'm' is for meta fusion.
- simplify syntax of `yastn.decompose_from_1d(r1d, meta)`. It no longer takes config, that is stored in meta.

20-07-2022
- a new function `yastn.gaussian_leg` that allows that randomly distributes bond dimensions
  according to Gaussian distribution cenered at provided mean charge.

23-07-2022
- In yastn.operators predefine classes that generate sets of a few standard local operators.

16-10-2022
- new function `yastn.bitwise_not()`
- new function `yamps.is_canonical()`
- change order of tenor legs in MPO  (left virtual, ket, right virtual, bra)

01-11-2022
- move mps routines to yastn.tn.mps

28-11-2022
- renamed functions `mps.dmrg_`, `mps.variational_`, `mps.tdvp_`, `psi.canonize_`, `psi.truncate_`.
  `_` is used to indicate that they change mps (first argument) in place.
- `mps.tdvp_` is a genetator iterating over specified time snapshots.
- `mps.dmrg_`, `mps.variational_` can be made into generator by providing `iterator_step` : int, that gives the number of forth-and-back sweeps after which generator yields snapshot.

13-03-2023
- raname `mps.variational_` to `mps.compression_`. New more flexible syntax specifying target state.
- change axis to axes in parameters of all functions that can take multiple axes.

11-2023
- Tensor.transpose() and Tensor.T reverse th order of axes
- make_config  accepts str for predefined symmetries

06-2024
- tag v1.0

07-2024  (v1.01)
- fix engine type consistency for numpy2.0
- consistently use 'U1' for U(1)-symmetry
- allow using **config._asdict() while initializing operator classes
