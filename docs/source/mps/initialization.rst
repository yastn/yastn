Creating MPS and MPO
====================

Initializing empty MPS/MPO
--------------------------

MPS and MPO are instances of class :class:`yastn.tn.mps.MpsMpoOBC`.

.. autoclass:: yastn.tn.mps.MpsMpoOBC

One can directly create a new empty MPS of `N` sites using :code:`yastn.tn.mps.Mps(N)`.
Similarly, :code:`yastn.tn.mps.Mpo(N)` initializes MPO.
The new instances start without any tensors defined.

.. autofunction:: yastn.tn.mps.Mps
.. autofunction:: yastn.tn.mps.Mpo

MPO with periodic boundary conditions, created with :code:`yastn.tn.mps.Mpo(N, periodic=True)`,
is a separate class, supported as an operator acting on MPS in a few functions listed below.

.. autoclass:: yastn.tn.mps.MpoPBC


Setting MPS/MPO tensors by hand
-------------------------------

An empty MPS/MPO can be filled with tensors by setting them one by one.

.. code-block:: python

    import yastn
    import yastn.tn.mps as mps

    # create empty MPS over three sites
    psi = mps.Mps(3)

    # create 3x2x3 random dense tensor
    config = yastn.make_config()  # config for dense tensors
    legs = [yastn.Leg(config, s=-1, D=(3,)),
            yastn.Leg(config, s=1, D=(2,)),
            yastn.Leg(config, s=1, D=(3,))]
    A_1 = yastn.rand(config, legs=legs)

    # assign tensor to site 1
    psi[1] = A_1

Tensor should be of the rank expected for :ref:`MPS<theory/mps/basics:Matrix product state (MPS)>` or :ref:`MPO<theory/mps/basics:Matrix product operator (MPO)>`.
The virtual dimensions/spaces of the neighboring MPS/MPO tensors should be consistent, which, however, is not tested during assignment.
For examples showing creation of MPS/MPO by hand, see :ref:`Ground state of Spin-1 AKLT model<examples/mps/build:Ground state of spin-1 AKLT model>`
and :ref:`MPO for hopping model with U(1) symmetry<examples/mps/build:Hamiltonian for nearest-neighbor hopping/XX model>`.


Initializing product MPS/MPO
-----------------------------

.. autofunction:: yastn.tn.mps.product_mps
.. autofunction:: yastn.tn.mps.product_mpo


Initializing random MPS/MPO
-----------------------------

.. autofunction:: yastn.tn.mps.random_mps
.. autofunction:: yastn.tn.mps.random_mpo


Generating MPO using Hterm
--------------------------

See examples at :ref:`examples/mps/build:building mpo using hterm`.

We provide functionality to build MPO representations for a broad class of
operators, e.g., Hamiltonians, given as a sum of products of local (on-site) operators.
They are encoded as a list of :class:`mps.Hterm<yastn.tn.mps.Hterm>`, where each :class:`mps.Hterm<yastn.tn.mps.Hterm>`
represents a product of local operators, including the numerical coefficient (amplitude) in front of that product.

To generate the corresponding MPO use :code:`mps.generate_mpo(I, terms)`,
where ``terms`` is a list of Hterm-s and ``I`` is the identity MPO.
The latter can be conveniently created as shown in :class:`mps.product_mpo<yastn.tn.mps.product_mpo>`.
For an example, see :ref:`MPO for spinless fermions with long-range hopping via Hterms<examples/mps/build:Building MPO using Hterm>`.

.. autoclass:: yastn.tn.mps.Hterm
.. autofunction:: yastn.tn.mps.generate_mpo

**How it works.** An MPO is an MPS in the space of operators. A state vector can be turned into an MPS by consecutive Schmidt decompositions
at all bonds, see G. Vidal, `Phys. Rev. Lett. 91, 147902 (2003) <https://arxiv.org/abs/quant-ph/0301063>`_.
The same can be done for an operator, whose dense form has :math:`d^{2N}` elements for :math:`N` sites of dimension :math:`d`.
For a sum of product operators, however, this dense form is never needed.

Consider a cut of the system at some bond. Each term is a product of a part to the left and a part to the right of the cut, so the sum reads

.. math::
    \sum_{i, j} J_{ij} \, L_i \otimes R_j,

where :math:`R_j` are all distinct products of local operators that appear to the right of the cut, and are stored only as labels.
:math:`L_i` are operators to the left of the cut that are represented by the MPO tensors calculated so far.
:func:`mps.generate_mpo<yastn.tn.mps.generate_mpo>` sweeps from the first site to the last. At each site:

1. Local operators acting at this site are moved from :math:`R_j` to the left part, which gives a matrix of coefficients between :math:`L_i`
   combined with the local operators, and the new, shorter :math:`R_j`. Terms with identical remainders share a column.
2. The matrix is decomposed by SVD, :math:`U S V`, where singular values are truncated according to ``opts_svd``.
   :math:`U` gives the MPO tensor, and :math:`S V` is the matrix :math:`J` at the next bond.

All terms that act only to the right of the cut have the same left part, which is a product of identities. They are combined into a single column of :math:`J`,
with a weight equal to the norm of their amplitudes. This does not change the singular values, and the matrix that is decomposed
stays small also for a large number of terms, e.g., for all-to-all two-site interactions.

**Block-triangular form.** Some algorithms, e.g., constructions of MPOs for time evolution, start with a Hamiltonian MPO of the form

.. math::
    \begin{pmatrix} 1 & C & D \\ 0 & A & B \\ 0 & 0 & 1 \end{pmatrix},

where the first state of the virtual leg means that no operator has been applied yet, and the last one that all operators have been applied.
MPO tensors obtained from the above procedure do not have it, as SVD mixes those states with others.
Use :code:`mps.generate_mpo(I, terms, triangular=True)` to keep them outside the SVD, which then acts only on the terms that cross the bond.
The identities and zeros are then exact, also if the MPO is truncated.
For tensors with symmetries, the two states have, respectively, index 0 and -1 in the sector of zero charge.


Generator class for MPO/MPS (beta)
----------------------------------

A class automating generation of MPOs from LaTeX-like expressions.

See examples at :ref:`examples/mps/build:generator class for mpo/mps`.


.. autoclass:: yastn.tn.mps.Generator

We can directly output identity MPO built from the identity ``I`` from the operator generator class.

.. automethod:: yastn.tn.mps.Generator.I
.. automethod:: yastn.tn.mps.Generator.mpo_from_latex

Generator allows initialization of MPS and MPO filled with random tensors, where local Hilbert spaces are read from the identity operator in the Generator.
It also provides a direct link to a random number generator in the backend to fix the seed.

.. automethod:: yastn.tn.mps.Generator.random_mps
.. automethod:: yastn.tn.mps.Generator.random_mpo
.. automethod:: yastn.tn.mps.Generator.random_seed


Making a copy of MPS/MPO
------------------------

To create an independent copy or clone of MPS/MPO :code:`psi` call :code:`psi.copy()`
or :code:`psi.clone()`, respectively.
It is also possible to make a shallow copy with :code:`psi.shallow_copy()`, where explicit copies of data tensors are not created.

.. automethod:: yastn.tn.mps.MpsMpoOBC.shallow_copy
.. automethod:: yastn.tn.mps.MpsMpoOBC.copy
.. automethod:: yastn.tn.mps.MpsMpoOBC.clone
.. automethod:: yastn.tn.mps.MpsMpoOBC.to_nonsymmetric


Import and export MPS/MPO from/to different formats
---------------------------------------------------

See examples at :ref:`examples/mps/build:save and load mps/mpo`.

MPS/MPO can be serialized to a Python `dict` with :meth:`yastn.tn.mps.MpsMpoOBC.to_dict`
and deserialized back into MPS/MPO with :meth:`yastn.tn.mps.MpsMpoOBC.from_dict`.

.. automethod:: yastn.tn.mps.MpsMpoOBC.to_dict
.. automethod:: yastn.tn.mps.MpsMpoOBC.from_dict


Initializing MPS/MPO from tensor
--------------------------------

For very small systems, it is possible to turn MPS/MPO into a single tensor and
generate MPS/MPO from a tensor.

.. automethod:: yastn.tn.mps.MpsMpoOBC.to_tensor
.. automethod:: yastn.tn.mps.MpsMpoOBC.to_matrix
.. autofunction:: yastn.tn.mps.mps_from_tensor
.. autofunction:: yastn.tn.mps.mpo_from_tensor
