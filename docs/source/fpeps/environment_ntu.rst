Environment NTU
===============

Neighborhood tensor update environments
---------------------------------------

.. autoclass:: yastn.tn.fpeps.EnvNTU
    :members: bond_metric, to_envctm

CTM measurement interface
-------------------------

The ``NN``, ``NNN`` and ``NNN+`` environments can be represented by reusable
CTM corners and edges, without running CTMRG::

    ntu = fpeps.EnvNTU(psi, which='NN')
    env = ntu.to_envctm()
    local = env.measure_1site(O)
    nearest = env.measure_nn(O, P)
    correlation = env.measure_nsite_exact_oe(O, P, sites=((0, 0), (1, 1)))

Other NTU variants use bond-dependent boundary approximations. Specify a pair
of nearest-neighbor coordinates to preserve their metric exactly::

    ntu = fpeps.EnvNTU(psi, which='NN+')
    bond = ((0, 0), (0, 1))
    env = ntu.to_envctm(bond=bond)
    nearest = env.measure_nn(O, P, bond=bond)

This second form supports only the selected two-site window. Both forms retain
the NTU finite-cluster approximation; they do not produce a converged infinite
environment. Rebuild the boundary after changing the state.


Approximate cluster update
--------------------------

.. autoclass:: yastn.tn.fpeps.EnvApproximate
    :members: bond_metric
