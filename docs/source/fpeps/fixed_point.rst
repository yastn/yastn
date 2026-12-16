Fixed-point CTMRG with implicit differentiation
===============================================

Module :mod:`yastn.tn.fpeps.envs.fixed_pt` provides
:func:`yastn.tn.fpeps.envs.fixed_pt.fp_ctmrg`, a CTMRG driver whose output
environment is differentiable with respect to the PEPS tensors through the
fixed-point condition rather than through the unrolled CTMRG iterations.
It requires the ``torch`` backend.

Given a converged CTM environment :math:`C^\ast` of the state :math:`A`, one
CTMRG sweep :math:`f` leaves it invariant, :math:`C^\ast = f(C^\ast, A)`.
The implicit-function theorem then gives the derivative of any observable
:math:`\mathcal{L}(C^\ast, A)` without storing the forward sweeps,

.. math::

    \frac{d\mathcal{L}}{dA}
    = \frac{\partial \mathcal{L}}{\partial A}
    + \frac{\partial \mathcal{L}}{\partial C}
      \Big(1 - \frac{\partial f}{\partial C}\Big)^{-1}
      \frac{\partial f}{\partial A},

where the inverse is applied either as a Neumann series
:math:`\sum_{n \ge 0} (\partial f / \partial C)^n` or by solving the linear system with
GMRES (see `Backward pass`_).  This works only if the
environment converges *element-wise*, which CTMRG alone does not guarantee:
each sweep is free to change the gauge of the environment bonds (a unitary on
each bond and a phase on each tensor).  The gauge is therefore fixed
explicitly before the fixed-point condition is used.

Forward pass
------------

:func:`yastn.tn.fpeps.envs.fixed_pt.fp_ctmrg` wraps the custom autograd
function :class:`yastn.tn.fpeps.envs.fixed_pt.FixedPoint`, whose forward pass
does the following.

1. **Converge.**  :meth:`FixedPoint.get_converged_env` runs
   :meth:`yastn.tn.fpeps.EnvCTM.ctmrg_` until the corner spectra stop changing
   (``corner_tol``) or ``max_sweeps`` is reached.  An optional stall detector
   (``stuck_block``) declares a solve non-convergent when the running minimum
   of the corner change stops improving across blocks of sweeps; with
   ``stuck_max_dC`` > 0 stagnation counts only while that minimum is above
   ``stuck_max_dC``, so a solve slowly approaching ``corner_tol`` is not stopped.
   Importantly, ``max_de`` -- the largest change in environment element moduli
   between consecutive sweeps -- can stay finite while ``max_dsv``, which
   compares corner spectra, has already reached ``corner_tol``.  Both are
   fields of the ``CTMRG_out`` returned by
   :meth:`yastn.tn.fpeps.EnvCTM.iterate_`.
   This is due to residual gauge freedom, which the backward pass fixes (see below).
2. **Save.**  The converged environment is stored for the backward pass; the
   environment tensors are returned as one flat ``torch`` tensor so that autograd
   tracks them.

A :class:`NoFixedPointError` is raised if CTM does not converge.

Backward pass
-------------

:meth:`FixedPoint.backward` first evaluates one CTM step with the options in ``ctm_opts_fp``
(full-rank SVD, so that the step has a well-defined derivative) on the converged environment
and fixes the gauge of its output:

* :func:`find_gauge_multi_sites` finds, for every site and every edge direction, the bond gauge
  ``sigma`` relating the old and new edge tensors ``T`` along a full row or column of the unit
  cell (:func:`fast_env_T_gauge_multi_sites`, the leading-eigenvector method of
  `arXiv:2311.11894 <https://arxiv.org/abs/2311.11894>`_).  The gauges are collected in an
  :class:`EnvGauge` and applied to edges and corners by :func:`apply_sigma`; the residual
  per-tensor U(1) phase is extracted by :func:`U1_phase` and applied with :func:`apply_U1_`.
  The transformed output then equals the converged environment element-wise.
* A precomputed :class:`EnvGauge` can be passed instead (``fp_ctmrg(..., gauge=...)`` or
  ``FixedPointOpts.gauge``); only the U(1) phases are then recomputed.  If the supplied gauge
  leaves any environment tensor further than ``1e-6`` (relative) from the converged one, it is
  discarded with a warning and the gauge is solved for.  For an environment replicated from a smaller unit
  cell, the gauge of the small cell copied site by site is the gauge of the large one, which skips
  the eigen-solves on the large cell.

The gauge is solved from the same evaluation that is linearised, so the gauge-fixed step
reproduces the fixed point whatever gauge choices the step itself makes (for example
singular-vector phases that rounding can flip).  If the block structure (symmetry sectors) of
the environment changes in this step, or no gauge is found, :class:`NoFixedPointError` is raised
from ``loss.backward()``.  The forward does not run this step, so a forward without gradient (e.g.
a line search under ``torch.no_grad()``) can accept an environment whose step then fails in the
next backward.

The CTM step, :meth:`FixedPoint.fixed_point_iter`, is a function of the environment data and the
PEPS data; called by the backward it returns the raw step output, and the gauge transformation is
applied to that output as a constant linear map.  The backward takes the vector-Jacobian products
of this gauge-fixed step.
With :math:`J = \partial f/\partial C`, the backward solves
:math:`(1 - J^T)\,\lambda = g`, where :math:`g` is the cotangent of the
environment, and returns :math:`(\partial f/\partial A)^T \lambda`.
``backward_solver`` selects the method:

``'neumann'``
    The `Neumann series <https://en.wikipedia.org/wiki/Neumann_series>`_ is summed until
    the increment falls below ``corner_tol``, or it has not decreased for ``neumann_patience``
    consecutive steps (the best estimate so far is then kept), or until ``max_sweeps`` steps.
    The series converges only when the spectral radius of :math:`J` is below one, which is not
    guaranteed by the forward convergence.

``'gmres'`` (default)
    Restarted GMRES on the real view of the vector-Jacobian product (the CTM step is not
    holomorphic, so :math:`x \mapsto J^T x` is only R-linear).  It does not need the spectral
    radius of :math:`J` below one, so it can converge where the Neumann series crawls or diverges;
    as any restarted GMRES it is not guaranteed to converge, and a component of :math:`g` outside
    the range of :math:`1 - J^T` (e.g. along the env-gauge directions, see ``project_env_gauge``)
    sets a floor for the residual.  ``gmres_tol`` is the target relative residual,
    ``gmres_restart`` the Krylov dimension of a cycle and ``gmres_max_iter`` the budget of
    vector-Jacobian products (the true residual closing a cycle and the final gradient can add
    up to two more).  With ``gmres_stagnation`` > 0 (default 0.05) the solve stops, and
    returns its current iterate, once a cycle improves the relative residual by less than that
    fraction.  The Krylov iterations apply only the environment part of the vector-Jacobian
    product, with the site tensors detached; after the solve the step is evaluated once more the
    other way round, with differentiable site tensors and a constant environment, in the same gauge
    (solved again if that gauge misses the re-evaluated step), and one site-only product at the
    solution gives the site gradient.  On the ``torch.autograd.grad`` path that re-evaluation is
    checkpointed (``halves_checkpoint`` and ``absorb_checkpoint`` forced on), as it is used once.  After every
    cycle the true residual is computed and logged next to the Arnoldi estimate.  A cycle whose
    true residual ends non-finite or above 10 x the residual it started from is discarded and
    repeated once from the previous iterate if the VJP budget permits. The solver raises
    :class:`NoFixedPointError` if the budget is exhausted before the retry or a second cycle
    fails this check. A smaller increase in the residual also discards the cycle and stops
    the solve as stagnated, with a warning.

With ``project_env_gauge=True`` (default) the cotangent :math:`g` is first projected onto the complement
of the unitary env-bond gauge directions (one anti-Hermitian generator per bond and charge
sector, and a complex scale per env tensor).  The cotangent of a gauge-invariant observable has
no such component, so the projection removes only numerical noise.  It is one least-squares (CGLS)
solve; the removed fraction and the optimality :math:`|L^T w|/(|L|\,|w|)` of the result :math:`w`
(:math:`L`: the map from gauge generators to env tangents) are logged as a check.
The default CGLS stopping tolerance is the larger of :math:`10^{-12}` and machine epsilon
for the real component of the cotangent dtype.

The result is the gradient with respect to the raw PEPS tensors in the order of ``site2index``.


Forward options carry over to the backward
------------------------------------------

``fp_ctmrg`` takes two option sets. **The fixed-point step inherits from the forward one.**

``ctm_opts_fp`` is not an independent configuration. It starts as a copy of ``ctm_opts_fwd`` and
overrides it selectively, with ``opts_svd`` merged key by key rather than replaced. For example::

    env = fp_ctmrg(env,
                   ctm_opts_fwd={'opts_svd': {'D_total': 64, 'tol': 1e-8},
                                 'corner_tol': 1e-8,
                                 'max_sweeps': 100,
                                 'method': '2x2',
                                 'use_qr': False},
                   ctm_opts_fp={'opts_svd': {'policy': 'fullrank'}})

gives a fixed-point step that keeps the forward's ``method``, ``use_qr``, ``max_sweeps`` and
``corner_tol``, and whose ``opts_svd`` is ``{'D_total': 64, 'tol': 1e-8, 'policy': 'fullrank'}`` --
the forward truncation with the full-rank SVD policy merged in. Only what you name in
``ctm_opts_fp`` changes.

That inheritance extends to the backward pass, because ``FixedPoint`` reverses the CTM step by hand:
the Neumann loop takes its iteration budget from the fixed-point step's ``max_sweeps`` and its
gradient tolerance from its ``corner_tol``. Raising the forward sweep budget therefore also allows
the backward series more terms, which is usually what you want; setting them apart is done by naming
them in ``ctm_opts_fp``.

The backward controls have no forward counterpart and so are their own options:

``neumann_patience``
    How many Neumann iterations may pass without the gradient estimate improving before the series
    is judged non-contracting and stopped, returning the best estimate rather than the diverged
    tail. The default is 10.

``backward_solver``, ``gmres_tol``, ``gmres_restart``, ``gmres_max_iter``, ``gmres_stagnation``
    The linear solver of the backward and its controls (see `Backward pass`_).

``project_env_gauge``
    Project the env-gauge directions out of the backward's right-hand side (default ``True``).

``gmres_basis_device``
    Device holding the GMRES vectors (Krylov basis, right-hand side, residual, solution), e.g.
    ``'cpu'``; only the vector entering a vector-Jacobian product and its result visit the GPU.
    ``None`` (default) keeps them on the device of the right-hand side.

The resolved form of this is :class:`yastn.tn.fpeps.envs.FixedPointOpts`, which can be passed
directly as ``opts=`` instead of the two dicts. See :doc:`ctm_options`.


Running on several devices
--------------------------

Requesting more than one worker through ``devices`` routes the forward
convergence, the backward's CTM step and its vector-Jacobian products through the
distributed CTM workers of :mod:`yastn.tn.fpeps.envs._env_ctm_dist_mp_AD`.
The ``parallelism`` option controls their scheduling: ``'sites'`` keeps each
site's work together, ``'intra_site'`` schedules projector branches and
directions independently, and the default ``'auto'`` deals the jobs evenly over the
workers and splits a site's projector branches only where that shortens the busiest
worker.  Thus, a single-site cell can use two workers for its projector branches and
directional updates without a separate device list.
Recycled subspace-iteration projectors also use the distributed workers for
``'2x2'`` methods with simultaneous ``'h'`` and ``'v'`` moves, preserving the
``recycle_grad`` policy across worker boundaries.
Note that ``devices=['cpu', 'cpu']`` is a legitimate configuration and exercises the full multiprocess path.

A device entry can also name

* several workers on one GPU, ``'cuda:k*W'``: ``W`` worker processes share GPU ``k``.  This pays off
  only with NVIDIA MPS running on the node; each such worker limits itself to ``100 // W`` percent of the
  GPU's threads (``CUDA_MPS_ACTIVE_THREAD_PERCENTAGE``) before it initialises CUDA.
  Each entry counts as a worker, including repeated GPU names that earlier versions
  deduplicated. For example, ``['cuda', 'cuda:0']`` and ``['cuda:0*2']`` both request
  two workers on GPU 0. Counts add in list order for local and remote devices.
  The non-AD pool rejects shared GPUs.
* a worker on another node, ``'host:port/cuda:k'``.  The other node runs
  ``serve_workers(port)`` of ``yastn.tn.fpeps.envs._env_ctm_dist_mp_AD``, which spawns one worker
  per connection; both sides share the secret in the environment variable ``YASTN_DIST_CTM_AUTHKEY``.
  The server closes connections that fail to authenticate within 30 seconds.
  Set ``serve_workers(port, auth_timeout=...)`` to change this deadline in seconds.
  The secret authenticates a connection when it opens; the connection then carries plain pickles,
  so use this on a trusted network only.
  Local workers exchange tensors through CUDA IPC, remote ones over the connection.

Example: several nodes
~~~~~~~~~~~~~~~~~~~~~~

The first node of the allocation runs the script; every other node hosts workers.  A Slurm batch
script for 3 nodes with 4 GPUs each::

    #!/bin/bash
    #SBATCH --nodes=3 --ntasks-per-node=1 --gres=gpu:4
    export YASTN_DIST_CTM_AUTHKEY=$(od -An -tx1 -N16 /dev/urandom | tr -d ' \n')  # one secret per job
    PORT=29517
    nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
    export REMOTE=""                                  # 'nid1:29517/cuda:0 ... nid2:29517/cuda:3'
    for n in "${nodes[@]:1}"; do for g in 0 1 2 3; do REMOTE="$REMOTE $n:$PORT/cuda:$g"; done; done

    # worker servers on nodes 1, 2: one worker process per pool connection, until killed
    srun -N $((${#nodes[@]} - 1)) -n $((${#nodes[@]} - 1)) --relative=1 python -c \
        "from yastn.tn.fpeps.envs._env_ctm_dist_mp_AD import serve_workers; serve_workers($PORT)" &
    servers=$!

    srun -N 1 -n 1 --relative=0 python run.py       # main on node 0
    kill $servers

and in ``run.py`` the device list takes the local GPUs and the remote ones::

    import os
    from yastn.tn.fpeps.envs.fixed_pt import fp_ctmrg

    def main():
        ...                                           # config on 'cuda:0', state, options as above
        devices = ['cuda:1', 'cuda:2', 'cuda:3'] + os.environ['REMOTE'].split()
        env = fp_ctmrg(env, ctm_opts_fwd=ctm_opts_fwd, ctm_opts_fp=ctm_opts_fp, devices=devices)
        ...

    if __name__ == '__main__':
        main()

The pool connects to every remote worker when it is created, retrying for 60 s while a server
starts.  If the servers take longer (e.g. a container start), wait for them before starting main,
for instance until each server's log shows a line printed just before ``serve_workers``; a test
connection without the secret is not a readiness check.  Workers beyond the number of jobs of a
stage (one projector job per site of the unit cell) idle for part of every move, so size the
allocation to the unit cell.  The workers use the main process's ``sys.path``; the servers must
import the same yastn.

With a partial-SVD policy, ``predict_k_block=True`` (default, as on the serial path) gives each projector pair its own number of
computed singular values, predicted from that pair's previous projectors; a pair whose prediction
caps a charge sector is recomputed with ``opts_svd``'s own ``k_block``.  The numbers of capped
sectors and of recomputed pairs are logged per sweep.


C4v-symmetric variant
---------------------

:func:`yastn.tn.fpeps.envs.fixed_pt_c4v.fp_ctmrg_c4v` is the counterpart for C4v-symmetric
single-site iPEPS, used with :class:`yastn.tn.fpeps.EnvCTM_c4v`. It takes the same two option dicts
with the same inheritance.

It is a **separate implementation**, not a thin wrapper: the gauge-fixing works on the single
C and T tensor rather than a full unit cell, and its Neumann loop uses a different stopping
heuristic.  As in the general variant, the forward only converges the environment and the backward
solves the gauge (one ``sigma`` and the phases of T and C) from the same CTM step it differentiates. Do not assume a change to one applies to the
other.


Example
-------

A gradient-based optimization with the CTM workers on several GPUs.  The
state, the gauge fixing and the main-side autograd graph live on the
``default_device`` of the yastn config (the *home* device); the CTMRG
stages of the forward convergence, of the fixed-point step and of the
Neumann backward are dispatched to one spawned worker process per entry of
``devices``.  Keeping the home device out of ``devices`` leaves the
:math:`O(\chi^2)` backward graph off the worker GPUs.  The worker pool is
created on the first call and reused by every later ``fp_ctmrg`` call with
the same devices and config, so the spawn cost is paid once per run; it is
shut down at interpreter exit.  Because the workers are spawned, the script
needs the usual ``if __name__ == '__main__'`` guard::

    import torch
    import yastn
    import yastn.tn.fpeps as fpeps
    from yastn.tn.fpeps.envs.fixed_pt import fp_ctmrg, NoFixedPointError

    def main():
        home = 'cuda:0'                                   # state + autograd graph
        devices = ['cuda:1', 'cuda:2', 'cuda:3']          # CTM worker pool
        config = yastn.make_config(backend='torch', sym='U1', fermionic=True,
                                   default_device=home, default_dtype='complex128')

        psi = fpeps.Peps(geometry, tensors=...)           # tensors on `home`
        params = [psi[s]._data.requires_grad_(True) for s in psi.sites()]
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=1, history_size=10)

        chi = 64
        env_leg = yastn.Leg(config, s=1, t=(0,), D=(chi,))
        ctm_opts_fwd = {
            'method': '2x2', 'corner_tol': 1e-8, 'max_sweeps': 200, 'use_qr': False,
            # randomized SVD: at most k_block singular values per charge sector, and
            # predict_k_block sizes each projector pair from its previous projectors
            'opts_svd': {'D_total': chi, 'tol': 1e-10, 'policy': 'randomized', 'k_block': chi,
                         'eps_multiplet': 1e-8, 'truncate_multiplets': True},
            'predict_k_block': True,
            # each half and each new edge as one network, cut into 4 slices that run one
            # after another on the worker's GPU, each slice checkpointed
            'halves': 'einsum', 'halves_slices': 4, 'halves_checkpoint': True,
            'absorb': 'einsum', 'absorb_slices': 4, 'absorb_checkpoint': True,
            'stuck_block': 10, 'verbosity': 0}
        # the fixed-point step and the backward: full SVD, the rest inherited
        ctm_opts_fp = {'opts_svd': {'policy': 'fullrank'}, 'corner_tol': 1e-8,
                       'max_sweeps': 100, 'neumann_patience': 10}
        # or solve the backward with GMRES instead of the Neumann series:
        # ctm_opts_fp |= {'backward_solver': 'gmres', 'gmres_tol': 1e-10}

        env = fpeps.EnvCTM(psi, init='eye', leg=env_leg)

        def closure():
            nonlocal env
            opt.zero_grad()
            try:
                # reuse the previous environment as the starting point
                env = fp_ctmrg(env, ctm_opts_fwd=ctm_opts_fwd,
                               ctm_opts_fp=ctm_opts_fp, devices=devices)
                loss = energy_per_site(psi, env)          # any observable of env
                loss.backward()                           # IFT gradient into `params`
            except NoFixedPointError as e:                # from the forward or the backward
                raise                                     # or perturb psi and retry
            return loss

        for step in range(100):
            loss = opt.step(closure)
            torch.cuda.empty_cache()                      # home device; the pool
            print(step, loss.item())                      # frees its own cache

    if __name__ == '__main__':
        main()

The forward options above show the memory and speed options; none is needed for a small state.
The randomized SVD computes only the singular values the truncation can keep, which is cheaper
than the full SVD when :math:`\chi` is much smaller than the dimension of the halves.  The slices
bound the memory of each half and new edge to one slice at a time, and the checkpoints keep only
each slice's inputs for the backward, at the cost of contracting the slice again there.
``slice_devices`` would spread the slices over further devices instead (see
:doc:`environment_ctm`).

With ``devices=[home]`` (or ``devices=None``) CTM computation remains serial in
the main process without spawning workers.  An explicit one-device list selects
the ordinary ``torch.autograd.grad`` fixed-point linearization; ``None`` keeps
the ``torch.func.vjp`` implementation.

API
---

.. autofunction:: yastn.tn.fpeps.envs.fixed_pt.fp_ctmrg

.. autoclass:: yastn.tn.fpeps.envs.fixed_pt.FixedPoint
    :members: forward, backward, get_converged_env, fixed_point_iter

.. autofunction:: yastn.tn.fpeps.envs.fixed_pt_c4v.fp_ctmrg_c4v

.. autoclass:: yastn.tn.fpeps.envs.fixed_pt.NoFixedPointError

.. autoclass:: yastn.tn.fpeps.envs.fixed_pt.EnvGauge
    :members: to_dict, from_dict

.. autofunction:: yastn.tn.fpeps.envs.fixed_pt.find_gauge_multi_sites
.. autofunction:: yastn.tn.fpeps.envs.fixed_pt.fast_env_T_gauge_multi_sites
.. autofunction:: yastn.tn.fpeps.envs.fixed_pt.apply_sigma
.. autofunction:: yastn.tn.fpeps.envs.fixed_pt.U1_phase
.. autofunction:: yastn.tn.fpeps.envs.fixed_pt.apply_U1_

.. seealso::

    :doc:`environment_ctm` for the CTMRG iteration being differentiated, and
    :doc:`ctm_options` for the option objects.
