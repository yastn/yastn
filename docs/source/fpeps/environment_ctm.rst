Environment CTM
===============

Corner transfer matrix renormalization group (CTMRG) associates a local CTM environment with each lattice site
and the corresponding rank-4 PEPS tensors **a** (potentially, coming from a :ref:`double-layer<fpeps/initialization:Double PEPS Tensor>` contraction of bra and ket PEPSs).
We show it below with the convention for ordering the indices in the CTMRG environment tensors:

::

    ┌──────┐           ┌─────┐           ┌──────┐
    | C_tl ├── 1   0 ──┤ T_t ├── 2   0 ──┤ C_tr |
    └──┬───┘           └──┬──┘           └───┬──┘
       |                  |                  |
       0                  1                  1

       2                  0                  0
       │                  |                  |
    ┌──┴──┐            ┌──┴──┐            ┌──┴──┐
    | T_l ├── 1    1 ──┤  a  ├── 3    1 ──┤ T_r |
    └──┬──┘            └──┬──┘            └──┬──┘
       |                  |                  |
       0                  2                  2

       1                  1                  0
       |                  |                  |
    ┌──┴───┐           ┌──┴──┐           ┌───┴──┐
    | C_bl ├── 0   2 ──┤ T_b ├── 0   1 ──┤ C_br |
    └──────┘           └─────┘           └──────┘

Operations on the CTM environment are supported by :class:`yastn.tn.fpeps.EnvCTM`,
where each local CTM environment :class:`yastn.tn.fpeps.EnvCTM_local` can be accessed specifying site coordinates in :code:`[]`
and PEPS network of rank-4 tensors is available via attribute ``psi``.
The CTM environment class supports CTMRG updates for converging the environment, expectation value calculations,
bond metric, sampling, etc.

A single iteration of the CTMRG update, consisting of horizontal and vertical moves,
is performed with :meth:`yastn.tn.fpeps.EnvCTM.update_`.
Performing multiple updates is automatized in :meth:`yastn.tn.fpeps.EnvCTM.iterate_` (or equivalently :meth:`yastn.tn.fpeps.EnvCTM.ctmrg_`).
One can stop the CTM after a fixed number of iterations or, e.g., convergence of corner singular values.
Stopping criteria can also be set based on the convergence of one or more observables, e.g., total energy.
Once the CTMRG converges, it is straightforward to obtain one-site :meth:`yastn.tn.fpeps.EnvCTM.measure_1site` and
two-site nearest-neighbor observables :meth:`yastn.tn.fpeps.EnvCTM.measure_nn`, or other expectation values of interests.
Products of operators on a rectangular window of sites are contracted exactly by :meth:`yastn.tn.fpeps.EnvCTM.measure_nsite_exact`
and, with contraction-path optimization, bond unrolling and MPO-valued operators, by
:meth:`yastn.tn.fpeps.EnvCTM.measure_nsite_exact_oe`; see :doc:`measurement_oe`.


The CTMRG iteration
-------------------

One :meth:`yastn.tn.fpeps.EnvCTM.update_` performs a single CTMRG iteration. Each *move* in it
builds projectors from enlarged corners and then absorbs a row or column of the network into the
environment tensors:

* ``moves`` is the sequence of moves making up one iteration. ``'hv'`` (the default) updates all
  sites simultaneously in a horizontal and then a vertical move; ``'lrtb'`` executes left, right,
  top and bottom causally, row after row or column after column.
* ``method`` selects how projectors are built. ``'2x2'`` uses enlarged 2x2 corners forming a 4x4
  patch and can *grow* the environment bond dimension; ``'1x2'`` uses smaller 1x2 corners, which is
  considerably faster but less stable and cannot grow the bond dimension.
* ``opts_svd`` fixes the environment bond dimension, and is passed on to
  :meth:`yastn.linalg.svd_with_truncation`.

:meth:`yastn.tn.fpeps.EnvCTM.iterate_` (equivalently :meth:`yastn.tn.fpeps.EnvCTM.ctmrg_`) repeats
the iteration up to ``max_sweeps`` times, stopping early when ``corner_tol`` is met by the change of
corner singular values, or when a custom ``conv_check`` says so. With ``iterator=True`` it returns a
generator yielding after each sweep, so observables can be inspected as the environment converges.

Every option above, and the rest, is described in :doc:`ctm_options`.


Subspace-iteration mode
-----------------------

By default each projector pair comes from a truncated SVD of the enlarged corners, computed from
scratch on every sweep. In **subspace-iteration (SI) mode**
(`arXiv:2607.15158 <https://arxiv.org/abs/2607.15158>`_) the pair is instead obtained from a pair
of recycled range-finder bases :math:`X, Y`, refreshed by a few power iterations and carried over to
the next sweep. Successive CTMRG environments differ little once the iteration settles, so the bases
from the previous sweep are already a good starting guess, and the full decomposition can be
replaced by a much smaller one.

The mode is switched on per call::

    env.ctmrg_(opts_svd={'D_total': chi}, max_sweeps=100, corner_tol=1e-8,
               opts_si={'enabled': True, 'oversampling': 4, 'niter': 2})

The AD-aware distributed CTM path also supports SI for simultaneous ``'h'`` and
``'v'`` moves with a ``'2x2'`` projector method. Recycled bases and per-pair
diagnostics follow the environment across workers; ``recycle_grad`` controls
gradient propagation through the basis history as in serial execution. With
``use_qr=False``, workers apply SI directly to pairs of enlarged corners without
forming the halves. Multi-device fixed-point CTMRG uses this path for both
forward convergence and backward linearization. Move checkpointing remains
unsupported in the distributed AD path.

Alongside the options, each projector pair accumulates its own *state* -- how many times it has been
updated (``age``), the subspace error its bases last reported, and where those bases came from.
That is :class:`yastn.tn.fpeps.envs.SI_state`, and it is what makes the schedule below depend on the
history of the run rather than on the options alone.

The chart below traces a single projector-pair update, naming the :class:`yastn.tn.fpeps.envs.SIOpts`
field that governs each branch.

.. graphviz::
    :caption: How SI options enter one projector-pair update. Diamonds are decisions; the
              italicised names are the options that control them.
    :align: center

    digraph si_update {
        rankdir=TB;
        node [fontname="sans-serif", fontsize=10];
        edge [fontname="sans-serif", fontsize=9];

        start   [shape=oval, label="projector pair\nfor this move"];
        enabled [shape=diamond, style=filled, fillcolor="#eef3fa", label="enabled?"];
        plain   [shape=box, style="rounded,filled", fillcolor="#f3f3f3",
                 label="proj_corners\ntruncated SVD of the corners"];

        due     [shape=diamond, style=filled, fillcolor="#eef3fa",
                 label="inside the\nredistribution window?\nage ≤ warmup, or every\nredistribute_frequency"];
        skip    [shape=diamond, style=filled, fillcolor="#eef3fa",
                 label="skip_SI_update\nand error < tol ?"];
        niter0  [shape=box, style="rounded,filled", fillcolor="#fdf6e3",
                 label="niter = 0\nreuse the bases as they are"];
        niterN  [shape=box, style="rounded,filled", fillcolor="#fdf6e3",
                 label="niter passes requested"];

        rank    [shape=box, style="rounded,filled", fillcolor="#f3f3f3",
                 label="rank = D_total + oversampling\ncapped by shared sector capacity"];
        compat  [shape=diamond, style=filled, fillcolor="#eef3fa",
                 label="recycled bases still\nfit the corners?"];
        rebase  [shape=diamond, style=filled, fillcolor="#eef3fa", label="rebase?"];
        carried [shape=box, style="rounded,filled", fillcolor="#e8f5e9", label="bases = 'rebased'"];
        redrawn [shape=box, style="rounded,filled", fillcolor="#fde8e8", label="bases = 'reinitialized'"];
        reused  [shape=box, style="rounded,filled", fillcolor="#e8f5e9", label="bases = 'reused'"];

        refine  [shape=box, style="rounded,filled", fillcolor="#f3f3f3",
                 label="si_refinement\nredistribute rank between sectors\n(refinement, adaptive_spectrum_iterations)"];
        power   [shape=box, style="rounded,filled", fillcolor="#f3f3f3",
                 label="subspace iteration\nup to niter passes,\nstop once error < tol"];
        trunc   [shape=box, style="rounded,filled", fillcolor="#f3f3f3",
                 label="truncate\n(tol, D_total, D_block, eps_multiplet, …)"];
        grad    [shape=diamond, style=filled, fillcolor="#eef3fa", label="recycle_grad?"];
        keep    [shape=box, style="rounded,filled", fillcolor="#f3f3f3",
                 label="store X, Y for the next sweep\nattached to / detached from the graph"];
        done    [shape=oval, label="projectors p0, p1\nSI_state updated"];

        start -> enabled;
        enabled -> plain    [label="  no  (default)"];
        enabled -> due      [label="  yes"];

        due -> skip         [label="  no"];
        due -> niterN       [label="  yes"];
        skip -> niter0      [label="  yes"];
        skip -> niterN      [label="  no"];

        niter0 -> rank;
        niterN -> rank;
        rank -> compat;

        compat -> reused    [label="  yes"];
        compat -> rebase    [label="  no"];
        rebase -> carried   [label="  yes, and it fits"];
        rebase -> redrawn   [label="  no, or it does not fit"];

        reused  -> refine;
        carried -> refine;
        redrawn -> refine;

        refine -> power     [label="  redistribute_sectors\l  and window open"];
        refine -> power     [label="  otherwise: skipped", style=dashed];
        power -> trunc -> grad -> keep -> done;
        plain -> done;
    }

Two points the chart makes concrete. ``skip_SI_update`` does not skip the projector -- it skips only
the *power iterations*, reusing the incoming bases, and it is deliberately disabled while the
redistribution window is open so a pair is never frozen before its sectors have settled. And
``rebase`` matters whenever the environment bond dimension is still growing: without it, every
change of the corner legs throws the accumulated bases away and redraws them from noise.

Note that the SI path truncates on a narrower set of ``opts_svd`` keys than the default path; the
set is named once, as ``SI_TRUNCATION_KEYS`` in :mod:`yastn.tn.fpeps.envs`.


Memory and devices
------------------

The largest intermediates of a CTM move are the halves of the 2x2-corner projectors and the new
edges. Several :class:`yastn.tn.fpeps.envs.CTMOpts` fields bound their memory, mostly at the cost of
recomputation in the backward pass:

* ``halves='einsum'`` contracts each half (each enlarged corner when the halves stay implicit) as one
  network with :func:`yastn.contract_with_unroll`, letting opt_einsum choose the order. ``'default'``
  (default) contracts corner by corner.
* ``absorb='einsum'`` contracts each new edge, from the old edge, the site and the two projectors, as
  one network in the same way.  ``'default'`` (default) contracts it pairwise.
* ``halves_slices`` and ``absorb_slices`` contract the halves and the new edges in slices of one or
  more legs, so only one slice's intermediates are alive at a time.  They need ``halves='einsum'`` and
  ``absorb='einsum'`` respectively.
* ``slice_devices`` spreads those slices over a pool of worker processes, one per device; each
  worker also runs the backward of its slices. In the AD-aware distributed CTM every worker runs its
  own pool; the non-AD ``iterate_D_`` path does not slice.
* ``halves_checkpoint`` and ``absorb_checkpoint`` keep only the inputs and outputs of each half,
  edge, slice or worker share and recompute it in the backward. ``checkpoint_move`` checkpoints the
  whole move instead and overrides both.
* ``opts_svd['svd_devices']`` spreads the independent per-block SVDs of a full-rank decomposition
  over several devices.

The SVD backward switches to a thin formula when the cotangent involves only a few of the computed
singular triplets, which avoids the dense square matrices of the general formula.

Slicing a half or a new edge
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A sliced contraction cuts one or more legs of the network into ``n`` contiguous pieces and
contracts one piece at a time, so only one slice's intermediates are alive at once.  A cut
*contracted* leg (joining two tensors of the network) gives partial results that are summed; a cut
*output* leg gives pieces of the result that are stacked.  The result is the same up to rounding.

.. figure:: ctm_half_slices.svg
    :width: 640px

    The top half of move ``h`` (corners ``tl`` and ``tr``) as one network.  ``C``, ``T``: corner
    and edge tensors, ``A``: the site (ket and bra).  Every leg carries the label used by
    ``halves_slices``: environment bonds :math:`\chi` are ``x1, a1, a21, y1, a2, a22, y2``; a
    double-layer bond is a ket leg ``k`` and a bra leg ``b`` with a direction ``t, l, b, r`` and the
    corner suffix.  Dashed: output legs.  ``halves_slices=n`` cuts ``y1`` (red), the bond between
    the two corners.  The other halves have the same :math:`\chi` labels, with the corners of that
    half (suffix 1 for the first, 2 for the second).  When the projectors keep the two corners of a
    half separate (implicit halves), each corner is one network and ``n`` cuts its output leg ``x``.

.. figure:: ctm_edge_slices.svg
    :width: 520px

    The new edge of move ``l`` as one network: the old edge ``T`` and the site ``A`` closed by the
    projectors ``P0`` and ``P1`` (``absorb='einsum'``).  ``absorb_slices=n`` cuts the output leg ``y``
    from ``P0`` (red);
    for moves ``t`` and ``b`` the corresponding leg is ``x``.  Named legs (``{'kt': 2}``, ...) take
    these labels without a corner suffix.

The options, on a serial CTM (the same keys go into ``ctm_opts_fwd`` / ``ctm_opts_fp`` of
:func:`yastn.tn.fpeps.envs.fixed_pt.fp_ctmrg`)::

    from yastn.tn.fpeps.envs import make_ctm_opts

    base = make_ctm_opts(opts_svd={'D_total': chi}, max_sweeps=50, corner_tol=1e-10)
    choices = {
        # each half and each new edge as one network; opt_einsum picks the order
        'einsum': make_ctm_opts(base, halves='einsum', absorb='einsum'),
        # 4 slices of the bond y1 between the two corners, each slice checkpointed
        'sliced': make_ctm_opts(base, halves='einsum', halves_slices=4, halves_checkpoint=True),
        # named legs: y1 in 2 and the corner bond a21 in 2, so 4 slices in all
        'named': make_ctm_opts(base, halves='einsum', halves_slices={'y1': 2, 'a21': 2}),
        # each new edge in 4 slices of its leg from P0
        'edges': make_ctm_opts(base, absorb='einsum', absorb_slices=4),
        # halves and new edges in slices spread over three worker processes, one per GPU
        'pool': make_ctm_opts(base, halves='einsum', halves_slices=6, absorb='einsum', absorb_slices=6,
                              slice_devices=('cuda:1', 'cuda:2', 'cuda:3')),
    }
    env.ctmrg_(opts=choices['sliced'])

``halves_slices`` without ``halves='einsum'``, ``absorb_slices`` without ``absorb='einsum'`` and
repeated ``slice_devices`` raise.  A leg that carries
a fusion history cannot be cut; it is contracted whole, with a warning.  Slicing pays off when the
memory of the move is the limit; more slices add contractions of the small parts of the network.

API
---

.. autoclass:: yastn.tn.fpeps.EnvCTM
    :members: to_dict, from_dict, to_nonsymmetric, reset_, bond_metric, update_, update_bond_, iterate_, ctmrg_, measure_1site, measure_nn, 
              sample, measure_2x2, measure_line, measure_nsite, measure_nsite_exact, measure_2site, transfer_matrix_spectrum

.. autoclass:: yastn.tn.fpeps.envs.EnvCTM_local

.. autoclass:: yastn.tn.fpeps.envs.SI_state

.. seealso::

    :doc:`ctm_options` for every option accepted above, and
    :doc:`fixed_point` for the differentiable fixed-point variant.
