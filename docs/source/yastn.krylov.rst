##############
Krylov methods
##############

********************
Implemented in YASTN
********************

We provide a high-level, backend-agnostic implementation of some Krylov-based algorithms,
to be used in :class:`yastn.tn.mps` and :class:`yastn.tn.fpeps`.
They assume a linear operation acting on a generalized vector, i.e., an instance of any class
that has the members of :class:`yastn.KrylovVector`. An example is :class:`yastn.Tensor`.
The exception is :meth:`yastn.svds`, which decomposes a :class:`yastn.Tensor`.

.. autoclass:: yastn.KrylovVector
    :members: vdot, norm, add, __mul__, __truediv__

.. note::
    Matrix product states are not a ``KrylovVector``. The methods below assume that linear combinations of vectors are exact,
    while MPS have to be truncated, which spoils the orthogonality of the Krylov basis.
    For MPS, use :meth:`yastn.tn.mps.dmrg_` to find eigenstates, and :meth:`yastn.tn.mps.tdvp_` for time evolution.
    The latter supports ``method='krylov'``, which does not assume that the basis is orthogonal.

.. autofunction:: yastn.expmv
.. autofunction:: yastn.eigs
.. autofunction:: yastn.svds
.. autofunction:: yastn.lin_solver

A vector of another kind can be wrapped as a :class:`yastn.Tensor` with :meth:`yastn.Tensor.from_raw_tensor`.
In the following example, a complex array is mapped to a real vector, as the operator is linear only for real coefficients.

.. literalinclude:: /../../tests/krylov/test_lin_solver.py
    :pyobject: test_lin_solver_real_linear

***************
Other libraries
***************
With *NumPy* backend, it is possible to link to algorithms in
`sparse.sparse.linalg <https://docs.scipy.org/doc/scipy/reference/sparse.linalg.html>`_,
employing :meth:`yastn.Tensor.to_dict` and :meth:`yastn.Tensor.from_dict`, combined
with :meth:`yastn.split_data_and_meta` and :meth:`yastn.combine_data_and_meta`.
See an :ref:`example<examples/tensor/decomposition:combining with scipy.sparse.linalg.eigs>`.
