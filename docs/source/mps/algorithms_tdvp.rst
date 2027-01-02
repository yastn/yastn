Time-dependent variational principle (TDVP)
===========================================

TDVP algorithm is suitable to perform exponentiation of some operator :math:`\hat H` acting on a state :math:`\Psi(t_0)`,
producing :math:`\Psi(t)=T e^{-u\int^{t}_{t_0} \hat H(w) dw} \Psi(t_0)`, with :math:`T` indicating time ordering.
The algorithm allows to use MPO operator :code:`H`, which can be either hermitian or non-hermitian, and possibly time-dependent.
By default, :code:`H` is not assumed to be hermitian; for a hermitian :code:`H`, pass :code:`opts_expmv={'hermitian': True}`, which is faster.
This applies to all methods described below.
The state :code:`psi` is given as MPS or MPO.

A high-level function organizing TDVP simulations is :code:`yastn.tn.mps.tdvp_()`, also available as :code:`yastn.tn.mps.evolve_()`.
See examples at :ref:`examples/mps/algorithms_tdvp:sudden quench in a free-fermionic model` and
:ref:`examples/mps/algorithms_tdvp:quench across a quantum critical point in a transverse ising chain`.

The TDVP splits the exponentiation into local operation acting on 1 or 2 sites depending on :code:`method='1site'` or :code:`'2site'` similar to
:ref:`DMRG<mps/algorithms_dmrg:Density matrix renormalization group (DMRG)>`, following Suzuki-Trotter decomposition of given :code:`order`.
The :code:`'2site'`, although more expensive, is one of the ways to dynamically expand the MPS virtual dimensions, controlled by :code:`opts_svd`.
We also provide :code:`method='12site'` that performs 2-site operations only for bonds that are expected to grow, i.e., that are below the maximal bond dimension
and for which the part of :math:`\hat H |\psi\rangle` in the two-site tangent space at the bond (see below) would add Schmidt values above the truncation tolerance.

Alternatively, :code:`method='1site'` with :code:`opts_expand` expands the bond dimensions with controlled bond expansion (CBE)
before each site update, at a cost close to the 1-site update.

:code:`method='krylov'` is not a TDVP sweep, but a global Krylov time step: the state is evolved in the span of a few Krylov vectors,
each compressed to an MPS. It is not limited by the projection on the tangent space of the MPS manifold (see below),
which makes it useful for the initial stage of the evolution, e.g., from a product state, when the bond dimension is small.
The method can be changed in between the snapshots yielded by :code:`tdvp_()`, using the mutable :class:`yastn.Method`, e.g.,
switching from :code:`'krylov'` to :code:`'2site'` once the bond dimension has grown.

.. autofunction:: yastn.tn.mps.tdvp_

.. function:: yastn.tn.mps.evolve_(psi, H, ...)

    Alias of :meth:`yastn.tn.mps.tdvp_`, with the same arguments. The name reflects that
    ``method='krylov'`` is a global time step, and not a TDVP sweep.

TDVP with Kraus operators
-------------------------

:code:`yastn.tn.mps.tdvp_Kraus_()` simulates open-system dynamics of a purification, given as MPO with ancilla legs.
It interleaves 1-site or 2-site TDVP updates of real-time evolution with local Kraus maps,
whose index is absorbed into the ancilla legs and truncated with :code:`opts_svd_kraus`.
See the example at :ref:`examples/mps/algorithms_tdvp:amplitude damping in a spin chain`.

.. autofunction:: yastn.tn.mps.tdvp_Kraus_

Projection error
----------------

The accuracy of 1-site TDVP is limited by the projection of :math:`\hat H |\psi\rangle` on the tangent space of the MPS manifold.
:code:`yastn.tn.mps.projection_error()` estimates this error and splits it into the part captured by the two-site tangent space,
which 2-site TDVP can resolve by expanding the bond dimensions, and the remainder, which it cannot.
For instance, for a product state and a Hamiltonian with couplings only at distances :math:`r \geq 2`, the whole error lies outside of the two-site tangent space.

.. autofunction:: yastn.tn.mps.projection_error
