Algorithms: TDVP
================

.. code-block:: python

    import numpy as np
    import yastn
    import yastn.tn.mps as mps
    config_kwargs = {"backend": "np"}

This example employs ``mpo_hopping_Hterm`` function defined in :ref:`examples/mps/build:building mpo using hterm`,
and auxiliary functions defined below.

Sudden quench in a free-fermionic model
---------------------------------------

.. literalinclude:: /../../tests/mps/test_tdvp.py
        :pyobject: test_tdvp_sudden_quench

The example employs a few auxiliary functions to calculate the exact reference results
using the free-fermionic nature of the illustrated setup.

.. literalinclude:: /../../tests/mps/test_tdvp.py
        :pyobject: correlation_matrix_from_mps

.. literalinclude:: /../../tests/mps/test_tdvp.py
        :pyobject: gs_correlation_matrix_exact

.. literalinclude:: /../../tests/mps/test_tdvp.py
        :pyobject: evolve_correlation_matrix_exact


Quench across a quantum critical point in a transverse Ising chain
-----------------------------------------------------------------------

.. literalinclude:: /../../tests/mps/test_tdvp.py
        :pyobject: test_tdvp_KZ_quench


Amplitude damping in a spin chain
---------------------------------

Evolution of a purification with :code:`yastn.tn.mps.tdvp_Kraus_()`, where amplitude damping is given by Kraus operators,
compared with the exact solution of the Lindblad equation.

.. literalinclude:: /../../tests/mps/test_tdvp_Kraus.py
        :pyobject: test_tdvp_Kraus_lindblad

The example employs auxiliary functions to build Kraus operators and the purification,
and to calculate the exact reference for a few sites.

.. literalinclude:: /../../tests/mps/test_tdvp_Kraus.py
        :pyobject: amplitude_damping_channel

.. literalinclude:: /../../tests/mps/test_tdvp_Kraus.py
        :pyobject: purification_from_mps

.. literalinclude:: /../../tests/mps/test_tdvp_Kraus.py
        :pyobject: lindblad_reference
