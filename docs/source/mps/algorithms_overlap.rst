Variational overlap maximization
================================

An MPS/MPO can be optimized variationally to maximize its overlap with a target, e.g., another MPS,
an MPO acting on an MPS, or a sum of those. A typical use is to approximate a product of MPO and MPS with a limited bond dimension,
where a good initial guess is given by :meth:`yastn.tn.mps.zipper`.
See examples at :ref:`examples/mps/algebra:Multiplication`.

.. autofunction:: yastn.tn.mps.compression_
