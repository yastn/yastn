# Copyright 2024 The YASTN Authors. All Rights Reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
# ==============================================================================
""" Initialization of MPS and MPO: product states and operators, random states, and conversion from a dense tensor. """
from __future__ import annotations

import numpy as np
from ._mps_obc import Mpo, Mps, MpsMpoOBC
from ...initialize import rand
from ...operators import Qdit
from ...tensor import Leg, YastnError, gaussian_leg


def product_mps(vectors, N=None) -> MpsMpoOBC:
    r"""
    Generate an MPS with bond-dimension 1 from a list of vectors that get assigned to consecutive MPS sites.

    If ``N`` is provided, vectors are cyclically iterated to fill in ``N`` MPS sites.

    Parameters
    ----------
    vectors : Sequence[yastn.Tensor] | yastn.Tensor
        Tensors will be attributed to consecutive MPS sites.
        They can have non-zero charges that will be converted into matching MPS virtual legs.
        Each tensor should have ``ndim=1``.
    N : int | None
        Number of MPS sites. By default, it is equal to the number of provided ``vectors``.

    Returns
    -------
    yastn.tn.mps.MpsMpoOBC
        MPS with bond dimension 1.
    """
    return _product_MpsMpoOBC(vectors, N=N, nr_phys=1)


def product_mpo(operators, N=None) -> MpsMpoOBC:
    r"""
    Generate an MPO with bond-dimension 1 from a list of operators that get assigned to consecutive MPO sites.

    If ``N`` is provided, operators are cyclically iterated to fill in ``N`` MPO sites.

    Parameters
    ----------
    operators : Sequence[yastn.Tensor] | yastn.Tensor
        Tensors will be attributed to consecutive MPO sites.
        They can have non-zero charges, that will be converted into matching MPO virtual legs.
        Fermionic operators are multiplied in the order of the sites, the first acting last,
        as for a single term of :meth:`generate_mpo`.
        Each tensor should have ``ndim=2``.

    N : int | None
        Number of MPO sites. By default, it is equal to the number of provided ``operators``.

    Returns
    -------
    yastn.tn.mps.MpsMpoOBC
        MPO with bond dimension 1.

    Example
    -------

    ::

        # This function can help set up an identity MPO,
        # which is the base ingredient for a few other functions
        # generating more complicated MPOs and MPSs.

        import yastn
        import yastn.tn.mps as mps

        ops = yastn.operators.Spin12(sym='Z2')
        I = mps.product_mpo(ops.I(), N=8)

        # Here, each site has the same local physical Hilbert space
        # of dimension 2, consistent with predefined spin-1/2 operators.
        # The MPO I uniquely identifies those local Hilbert spaces.
    """
    return _product_MpsMpoOBC(operators, N=N, nr_phys=2)


def _product_MpsMpoOBC(vectors, N=None, nr_phys=1) -> MpsMpoOBC:
    """ Handles product MPO and MPS. """
    try:  # handle a single bare Tensor as input
        vectors = list(vectors)
    except TypeError:
        vectors = [vectors]

    if N is None:
        N = len(vectors)

    psi = MpsMpoOBC(N=N, nr_phys=nr_phys)

    if nr_phys == 1 and any(vec.ndim != 1 for vec in vectors):
        raise YastnError("product_mps: vector should have ndim = 1.")
    if nr_phys == 2 and any(vec.ndim != 2 for vec in vectors):
        raise YastnError("product_mpo: operator should have ndim = 2.")

    Nv = len(vectors)
    if Nv != N:
        vectors = [vectors[n % Nv] for n in psi.sweep(to='last')]

    rt = vectors[0].config.sym.zero()
    for n, vec in zip(psi.sweep(to='first'), vectors[::-1]):
        if nr_phys == 2:  # the operators to the right, of total charge rt, act first
            vec = vec.swap_gate(axes=1, charge=rt)
        vec = vec.add_leg(axis=1, s=1, t=rt)
        rt = vec.n
        psi[n] = vec.add_leg(axis=0, s=-1)
    return psi


def random_mps(I, n=None, D_total=8, sigma=1, distribution=(-1, 1), dtype='float64', **kwargs) -> MpsMpoOBC:
    r"""
    Generate a random MPS of total charge ``n`` and bond dimension ``D_total``.

    Local Hilbert spaces are read from ket spaces
    of provided MPS or MPO ``I``. For instance, ``I`` can be an identity MPO.
    The number of sites and Tensor config is also inherited from ``I``.

    Parameters
    ----------
    I : yastn.tn.mps.MpsMpoOBC
        MPS or MPO that defines local Hilbert spaces.
    n : int | tuple[int, ...] | Sequence[Number] | Sequence[tuple[Number, ...]] | None
        Total charge of MPS, which equals the charge on the first virtual leg of MPS.
        Bond dimensions of charge sectors on virtual legs follow a normal distribution with specified mean.
        ``n`` can be a list that provides the means for all ``N + 1`` virtual legs (with zero charge on the last leg).
        If ``n`` is a single charge, the means change linearly along the chain from ``n`` to 0.
        If None, which is the default, the MPS charge is set to zero.
    D_total : int
        Largest bond dimension. Note that due to the local nature of the procedure,
        the desired total bond dimension might not be reached on some bonds, in particular, for higher symmetries.
    sigma : float
        The standard deviation of the normal distribution.
    distribution : tuple[float, float] | str
        Passed to :meth:`yastn.rand`. Range of random numbers, or a string 'normal' for normal distribution.
        The default is (-1, 1).
    dtype : str
        Passed to :meth:`yastn.rand`. Number format, i.e., ``'float64'`` or ``'complex128'``.
    kwargs : dict
        Further parameters passed to :meth:`yastn.gaussian_leg`. By default, bond dimensions of charge sectors
        are repeatable and only tensor elements are random; use ``method='rand'`` to draw them randomly.

    Returns
    -------
    yastn.tn.mps.MpsMpoOBC
        Random MPS (not normalized).

    Example
    -------

    ::

        import numpy as np
        import yastn
        import yastn.tn.mps as mps

        ops = yastn.operators.SpinlessFermions(sym='U1')
        N = 13
        I = mps.product_mpo(ops.I(), N=N)

        psi = mps.random_mps(I, n=6, D_total=8)
        # Random MPS with 13 sites occupied by 6 fermions (fixed by U1 symmetry),
        # and maximal bond dimension 8.

        n_profile = np.cos(np.linspace(0, np.pi / 2, N + 1)) * 7
        phi = mps.random_mps(I, n=n_profile, D_total=32, sigma=2)
        # Here mean virtual charges along the chain are distributed according to n_profile,
        # sigma = 2 gives a broader spread of charges on virtual legs.
        # MPS encodes a state with 7 particles.

    """
    config = I.config

    if n is None:
        n = config.sym.zero()
    an = np.array(n)
    if an.size == config.sym.NSYM:
        n_profile = np.linspace(1, 0, I.N + 1).reshape(-1, 1) * an.reshape(1, config.sym.NSYM)
    elif an.size == config.sym.NSYM * (I.N + 1):
        n_profile = an.reshape(I.N + 1, config.sym.NSYM)
    else:
        raise YastnError("random_mps: wrong number of elements in 'n'. It should be a charge on the first virtual leg, "
                         "or list of charges on all len(I) + 1 virtual legs.")

    nr = tuple(np.round(n_profile[I.N]).astype(np.int64).tolist())
    if nr != config.sym.zero():
        raise YastnError("random_mps: the charge on the last virtual leg should be zero.")
    n0 = np.round(n_profile[0]).astype(np.int64)
    fn0 = config.sym.fuse(n0.reshape(1, 1, config.sym.NSYM), (1,), 1).ravel()
    n0, fn0 = tuple(n0.tolist()), tuple(fn0.tolist())
    if n0 != fn0:
        raise YastnError("random_mps: charge on the first virtual leg is not consistent with tensor symmetry.")

    psi = Mps(I.N)
    _fill_random_(psi, I, n_profile, n0, D_total, sigma, distribution, dtype, **kwargs)
    return psi


def random_mpo(I, D_total=8, sigma=1, distribution=(-1, 1), dtype='float64', **kwargs) -> MpsMpoOBC:
    r"""
    Generate a random MPO with bond dimension ``D_total``.

    The number of sites and local bra and ket spaces of MPO follow
    from provided MPO ``I``, e.g., an identity MPO.
    ``I`` can be an MPS, in which case its ket spaces are used and conjugated for bra spaces.

    Parameters
    ----------
    I : yastn.tn.mps.MpsMpoOBC
        MPS or MPO that defines local spaces.
    D_total : int
        Largest bond dimension. Note that due to the local nature of the procedure,
        the desired total bond dimension might not be reached on some bonds,
        in particular, for higher symmetries.
    sigma : float
        Standard deviation of the normal distribution followed by bond dimensions of charge sectors.
    distribution : tuple[float, float] | str
        Passed to :meth:`yastn.rand`. Range of random numbers, or a string 'normal' for normal distribution.
        The default is (-1, 1).
    dtype : str
        Passed to :meth:`yastn.rand`. Number format, i.e., ``'float64'`` or ``'complex128'``.
    kwargs : dict
        Further parameters passed to :meth:`yastn.gaussian_leg`. By default, bond dimensions of charge sectors
        are repeatable and only tensor elements are random; use ``method='rand'`` to draw them randomly.

    Returns
    -------
    yastn.tn.mps.MpsMpoOBC
        Random MPO with zero total charge.
    """
    n0 = I.config.sym.zero()
    n_profile = [n0] * (I.N + 1)
    psi = Mpo(I.N)
    _fill_random_(psi, I, n_profile, n0, D_total, sigma, distribution, dtype, **kwargs)
    return psi


def _fill_random_(psi, I, n_profile, n0, D_total, sigma, distribution, dtype, **kwargs):
    r"""
    Fill MPS/MPO ``psi`` with random tensors, sweeping from the last site, with physical legs following ``I``.

    The virtual leg on the left of each site is drawn with :meth:`yastn.gaussian_leg` around the mean charge
    ``n_profile[site]``;
    the first virtual leg has charge ``n0`` and the last one zero charge.
    For MPO, bra legs are taken from MPO ``I``, or are conjugated ket legs of MPS ``I``.
    """
    config = I.config
    lr = Leg(config, s=1, t=(config.sym.zero(),), D=(1,))
    for site in psi.sweep(to='first'):
        lp = I[site].get_legs(axes=1)  # ket leg of MPS/MPO
        legs = [lp, lr]
        if psi.nr_phys == 2:
            legs.append(I[site].get_legs(axes=3) if I[site].ndim == 4 else lp.conj())
        if site != psi.first:
            ll = gaussian_leg(config, s=-1, n=n_profile[site], D_total=D_total, sigma=sigma, legs=legs, **kwargs)
        else:
            ll = Leg(config, s=-1, t=(n0,), D=(1,))
        psi.A[site] = rand(config, distribution=distribution, legs=[ll, *legs], dtype=dtype)
        lr = psi.A[site].get_legs(axes=0).conj()
    if sum(lr.D) != 1:
        kind = 'mps' if psi.nr_phys == 1 else 'mpo'
        raise YastnError(f"random_{kind}: random {kind} is a zero state. Check parameters, "
                         "or try running again if this is due to randomness of the initialization.")


# Legacy: random_dense_mps and random_dense_mpo are kept with one-line docstrings and are not in Sphinx.
# Do not expand their docs or mark them as deprecated.
def random_dense_mps(N, D, d, **kwargs) -> MpsMpoOBC:
    r"""Generate random MPS with physical dimension d and virtual dimension D."""
    I = product_mpo(Qdit(d=d, **kwargs).I(), N)
    return random_mps(I, D_total=D)


def random_dense_mpo(N, D, d, **kwargs) -> MpsMpoOBC:
    r"""Generate random MPO with physical dimension d and virtual dimension D."""
    I = product_mpo(Qdit(d=d, **kwargs).I(), N)
    return random_mpo(I, D_total=D)


def mps_from_tensor(ten, nr_phys=1, canonize='first', opts_svd=None) -> MpsMpoOBC:
    r"""
    Generate MPS from a tensor if ``nr_phys=1`` (the default)
    and MPO for ``nr_phys=2``

    ::

        ┌─────────── ... ──────┐
        |                      |  ==>  MPS of N sites
        └──┬─────┬── ... ───┬──┘
           |     |          |
           0     1         N-1

           1     3        2N-1
           |     |          |
        ┌──┴─────┴── ... ───┴──┐
        |                      |  ==>  MPO of N sites
        └──┬─────┬── ... ───┬──┘
           |     |          |
           0     2        2N-2

    Parameters
    ----------
    ten : yastn.Tensor
        Tensor with ``N * nr_phys`` legs. For an MPO, the ket and bra legs of each site are consecutive,
        as in the diagram above.
    nr_phys : int
        Number of physical legs per site: 1 for MPS (the default) or 2 for MPO.
    canonize : str
        ``'first'`` (the default), ``'last'``, or ``'balance'``.
        Canonize to the first or the last site.
        For ``'balance'``, square roots of singular values are attached symmetrically to left and right tensors.
        Note that :meth:`yastn.tn.mps.mpo_from_tensor` uses ``'balance'`` by default.
    opts_svd : dict | None
        Truncate MPS/MPO by passing ``opts_svd`` to :meth:`yastn.linalg.svd_with_truncation`.
        The default is None, which sets truncation tolerance to 1e-14.

    Returns
    -------
    yastn.tn.mps.MpsMpoOBC
        MPS or MPO representing ``ten``.
    """
    if canonize not in ('first', 'last', 'balance'):
        raise YastnError(f"mps_from_tensor: canonize should be 'first', 'last', or 'balance'; got {canonize!r}.")
    N = ten.ndim // nr_phys
    psi = MpsMpoOBC(N, nr_phys=nr_phys)
    ten = ten.add_leg(axis=0, s=-1).add_leg(axis=-nr_phys, s=1)

    if opts_svd is None:
        opts_svd = {'tol': 1e-14}

    for n in psi.sweep(to='last', dl=1):
        axes = (list(range(nr_phys + 1)), list(range(nr_phys + 1, ten.ndim)))
        psi.A[n], S, V = ten.svd_with_truncation(axes=axes, sU=1, Uaxis=2, **opts_svd)
        ten = S @ V

    psi.factor = ten.norm()
    psi.A[psi.last] = ten / psi.factor

    if canonize == 'first':
        psi.canonize_(to='first', normalize=False)
    elif canonize == 'balance':
        psi.absorb_central_(to='first')
        for n in psi.sweep(to='first', df=1):
            psi.orthogonalize_site_(n=n, to='first', normalize=False)
            pC = psi.pC
            U, S, V = psi[pC].svd(axes=(0, 1))
            S2 = S.sqrt()
            psi.A[pC] = S2 @ V
            psi.absorb_central_(to='last')
            psi.pC = pC
            psi.A[pC] = U @ S2
            psi.absorb_central_(to='first')
    return psi


def mpo_from_tensor(ten, canonize='balance', opts_svd=None) -> MpsMpoOBC:
    r"""
    Generate MPO from a tensor.

    Shortcut for :meth:`yastn.tn.mps.mps_from_tensor` with ``nr_phys=2``.
    Note that, unlike there, the default is ``canonize='balance'``.
    """
    return mps_from_tensor(ten, nr_phys=2, canonize=canonize, opts_svd=opts_svd)
