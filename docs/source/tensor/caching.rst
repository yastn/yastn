Caching
=======

Why there is a cache
--------------------

YASTN separates a tensor operation into two stages: computing the **metadata** — which
blocks of the operands meet, how their charges combine, where each block lands in the
output buffer — and then moving the **data** according to that plan. The metadata stage is
pure Python over the tensor's structural descriptors (``struct``, fusion history ``hfs``,
signatures), which are hashable and, crucially, do *not* depend on the numerical values
inside the blocks.

That makes the metadata stage cacheable. Tensor-network algorithms overwhelmingly repeat
the *same* block structure step after step — DMRG sweeps, CTMRG iterations, or the combo
loop of :ref:`tensor/large_contractions:large contractions` all contract tensors whose
charge sectors are fixed while their entries change. Each metadata builder is therefore
wrapped in :func:`functools.lru_cache` keyed on structure, so the Python bookkeeping is
paid once and every later call with the same structure is a dictionary lookup.

The consequence worth remembering: the cache is what keeps YASTN's Python overhead from
scaling with the number of iterations. If a hot loop shows an unexpectedly low hit rate,
something is perturbing the block structure between steps.

Controlling the caches
----------------------

.. autofunction:: yastn.set_cache_maxsize

.. autofunction:: yastn.clear_cache

.. autofunction:: yastn.get_cache_info

Reading the statistics
----------------------

:func:`yastn.get_cache_info` returns a ``dict`` mapping a short name to that cache's
:class:`functools.CacheInfo` — a named tuple ``(hits, misses, maxsize, currsize)``:

Statistics cover the current process. ``currsize`` and ``maxsize`` count entries,
not bytes. Optional-module entries appear only after those modules are imported;
reading statistics does not import Torch, start workers, or query allocator memory.
The process-pool dictionary caches described below report ``None`` for hits and
misses because they do not track those counters.

.. code-block:: python

    import yastn

    yastn.set_cache_maxsize(maxsize=1024)
    ...  # run a few iterations of your algorithm
    info = yastn.get_cache_info()
    print(info["fuse_hard"])       # CacheInfo(hits=..., misses=..., maxsize=1024, currsize=...)

    # a healthy steady-state loop is dominated by hits
    hits, misses = info["fuse_hard"].hits, info["fuse_hard"].misses
    print(f"hit rate {hits / (hits + misses):.2%}")

A ``currsize`` sitting at ``maxsize`` together with a climbing ``misses`` count means the
cache is thrashing — the working set of distinct structures is larger than the cache, and
raising ``maxsize`` will help. Persistent misses at low ``currsize`` mean the structures
themselves keep changing, which no cache size will fix.

The entries, grouped by the area they serve:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Area
     - Keys
   * - Fusion
     - ``fuse_hard``, ``unfuse_hard``, ``intersect_hfs``, ``combine_leg_structure``
   * - Non-Abelian fusion trees
     - ``fusion_tree_adjacent_swap``, ``fusion_tree_f_move``, ``fusion_tree_s3_rf``,
       ``nonabelian_contraction_coefficient``, ``nonabelian_fusion_coefficient``,
       ``nonabelian_network_contraction``, ``split_channel``, ``oriented_block_charges``,
       ``fusion_intertwiner``, ``nonabelian_intertwiner``, ``contraction_recoupling``
   * - Symmetry
     - ``su2_clebsch_gordan``, ``su2_wigner_6j``, ``su2xu1_fusion_paths``,
       ``signed_fusion_paths``
   * - Contraction planning
     - ``match_legs_tensordot``, ``oe_contraction_path``, ``oe_log_input_mem_size``,
       ``oe_cache_release_level``
   * - Process-pool metadata dictionaries
     - ``ctm_ad_metadata``, ``oe_mp_structure_0``, ``oe_mp_structure_1``, ...
       (one assembly cache per existing pool, in registry order)
   * - Contraction
     - ``tensordot_f2m``, ``tensordot_fc``, ``tensordot_nf``, ``tensordot_cutensor_cpu``,
       ``tensordot_cutensor_gpu``, ``tensordot_nonabelian_cutensor``,
       ``broadcast``, ``mask``, ``trace``, ``vdot``,
       ``swap_gate``, ``swap_gate_charge``, ``ncon``
   * - Algebra
     - ``addition``
   * - Block structure
     - ``get_blocks``, ``get_blocks_charges_all``, ``get_trimmed_struct_engine``,
       ``get_trimmed_struct_engine_gpu``
   * - Torch-based backends
     - ``pack_transpose_and_merge_params``, ``device_merge_parameters``, ``torch_recoupling_plan``, ``torch_fusion_scale``
   * - Non-Abelian cuTENSOR packing
     - ``cutensor_nonabelian_packing``, ``cutensor_nonabelian_coefficients``

The key set depends on the backend
----------------------------------

The tensor-side keys above are always present. Backend-side keys appear only once that
backend has actually been imported: a backend module registers its own caches when it is
loaded, so ``yastn`` itself never has to import a backend — and never forces an optional
dependency such as ``torch`` on users of another backend. Code that inspects a particular
backend key should therefore use ``.get()``:

.. code-block:: python

    fusion_params = yastn.get_cache_info().get("pack_transpose_and_merge_params")
    if fusion_params is not None:      # torch backend is loaded
        ...

:func:`yastn.set_cache_maxsize` still covers backends loaded *later*: the requested size is
remembered and applied at registration time, so the ordering of ``set_cache_maxsize`` and
:func:`yastn.make_config` does not matter.

Memory held by the caches
-------------------------

Most entries are small tuples or NumPy arrays. The Torch fuse/unfuse path caches
block metadata, not full element-sized index maps: ``pack_transpose_and_merge_params``
holds CPU parameters and ``device_merge_parameters`` keeps separate device copies,
with a default capacity of 128 device entries. Storage grows with block count and
rank, rather than the number of elements in fused buffers. The temporary index
maps are bounded by the tile size and recomputed during backward, including in
the hybrid path (see :ref:`tensor/algebra:gpu execution: hybrid scatter/loop`).

:func:`yastn.clear_cache` releases cached metadata that is no longer referenced by
an active autograd graph. This can help between phases with different tensor
structures or when several worker processes each keep their own caches.

Clearing includes symmetry coefficients and fusion paths, contraction plans,
and the metadata dictionaries of process pools already loaded in this process.
It preserves cache capacities and live graphs. Dictionary caches retain their
own capacity policy and are not resized by :func:`yastn.set_cache_maxsize`;
the remaining entries above support both global and per-name resizing.
The backend-module lookup cache is not a computation cache and is excluded.

These APIs operate only in the calling process. Calling ``clear_cache()`` in
the parent does not clear worker caches, run ``gc.collect()``, or flush CPU/CUDA
allocators. It therefore does not guarantee an immediate decrease in RSS or
reserved GPU memory. The existing multi-device ``FixedPoint.forward`` and
``FixedPoint.backward`` release points request CUDA ``empty_cache()`` from CTM
workers; they do not invoke ``yastn.clear_cache()``. Single-device execution
leaves allocator cleanup to the caller.

Non-Abelian fusion-tree plans cache channel matching and recoupling coefficients,
never tensor values. The scalar contraction and fusion coefficient caches each
default to 65536 entries, since many spin networks recur across different charge
sectors and bond multiplicities. ``torch_recoupling_plan`` and
``torch_fusion_scale`` each default to 128 entries and hold compact device metadata
per contribution or block; their element-sized index maps are temporary.
These caches obey :func:`yastn.clear_cache` and :func:`yastn.set_cache_maxsize`.
