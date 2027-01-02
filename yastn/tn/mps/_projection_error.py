# Copyright 2026 The YASTN Authors. All Rights Reserved.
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
""" Projection error of the time-dependent variational principle (TDVP) for MPS. """
from __future__ import annotations
from typing import NamedTuple, Sequence

from ._env import Env
from ._initialize import product_mpo
from ._measure import measure_overlap
from ._mps_obc import MpsMpoOBC, MpoPBC, add, multiply
from ._expansion import two_site_null_block
from ...initialize import eye
from ...tensor import tensordot, vdot, YastnError


class ProjectionError_out(NamedTuple):
    r""" Output of :meth:`yastn.tn.mps.projection_error`; see there for the description of the fields. """
    eps: float = 0.
    eps_2s: float | None = None
    eps_rest: float | None = None
    E: float | complex = 0.
    variance: float = 0.
    eps2_bonds: Sequence[float] = ()
    eps2: float = 0.
    eps2_2s: float | None = None
    eps2_rest: float | None = None


def projection_error(psi, H, two_site=True, norm_method='exact', opts_svd=None) -> ProjectionError_out:
    r"""
    Projection error of 1-site TDVP and its decomposition into the part captured by the two-site tangent space and the rest.

    With :math:`|\phi\rangle = (H - E)|\psi\rangle`, :math:`E = \langle \psi|H|\psi\rangle` for normalized
    :math:`|\psi\rangle`,
    and :math:`P_{1s}`, :math:`P_{2s}` the projectors on the 1-site and 2-site tangent spaces of :math:`|\psi\rangle`,

    .. math::
        \epsilon^2 = \|(1-P_{1s})\phi\|^2 = \|\phi\|^2 - \sum_n \|(H^{\rm eff}_{1,n} - E) C_n\|^2
        + \sum_b \|(H^{\rm eff}_{0,b} - E) C_b\|^2,

    .. math::
        \epsilon_{2s}^2 = \sum_b \big\| (1 - A_b A_b^\dagger)\, H^{\rm eff}_{2,b}(A_b C_{b+1})\,
        (1 - B_{b+1}^\dagger B_{b+1}) \big\|^2, \qquad
        \epsilon_{\rm rest}^2 = \epsilon^2 - \epsilon_{2s}^2 = \|(1-P_{2s})\phi\|^2.

    Here, :math:`C_n` (:math:`C_b`) is the central site (bond) tensor in the mixed canonical form,
    :math:`A_b` is left-canonical and :math:`B_{b+1}` is right-canonical.
    :math:`\epsilon_{2s}` is the part of the error that 2-site TDVP or controlled bond expansion can capture,
    and :math:`\epsilon_{\rm rest}` is the part that neither can.
    Shifting :math:`H` by :math:`E` does not change :math:`(1 - P)H|\psi\rangle`, as :math:`|\psi\rangle` lies in its own
    tangent space; it removes cancellations of order :math:`E^2` between the terms.

    All terms are of the order of the variance :math:`\|\phi\|^2`, so :math:`\epsilon` and :math:`\epsilon_{\rm rest}` are
    resolved down to about :math:`\sqrt{\textrm{machine precision} \times \textrm{variance}}`,
    which is adequate for thresholds of :math:`10^{-5}` and above.
    Squared values in the output can be slightly negative due to round-off; square roots are clipped at zero.

    Parameters
    ----------
    psi : yastn.tn.mps.MpsMpoOBC
        MPS for which to calculate the projection error. It is not modified; the calculation uses its normalized copy.
    H : yastn.tn.mps.MpsMpoOBC | Sequence[yastn.tn.mps.MpsMpoOBC]
        MPO, or a sum of MPOs given as a list.
    two_site : bool
        Whether to calculate the two-site part :math:`\epsilon_{2s}` and :math:`\epsilon_{\rm rest}`.
        If ``False``, they are returned as ``None``. The default is ``True``.
    norm_method : str
        How to calculate the variance :math:`\|\phi\|^2`.
        For ``'exact'`` (the default), it is calculated as :math:`\langle \psi|(H - E)^\dagger (H - E)|\psi\rangle`,
        with :math:`H - E` written as a single MPO of bond dimension :math:`w + 1`, where :math:`w` is the MPO bond dimension
        (summed over the MPOs in ``H``). The cost scales as :math:`w^2 D^3` for MPS bond dimension :math:`D`.
        For ``'compress'``, :math:`|\phi\rangle` is formed as an MPS of bond dimension :math:`(w + 1) D`
        and truncated with ``opts_svd``. This is cheaper for large :math:`D`,
        but it underestimates the variance by the discarded weight, so that :math:`\epsilon` is then only a lower-bound
        estimate.
    opts_svd : dict | None
        Options passed to :meth:`yastn.tn.mps.MpsMpoOBC.truncate_` for ``norm_method='compress'``.

    Returns
    -------
    ProjectionError_out(NamedTuple)
        NamedTuple with fields:

            * ``eps`` 1-site projection error :math:`\epsilon`.
            * ``eps_2s`` its two-site part :math:`\epsilon_{2s}`.
            * ``eps_rest`` the remainder :math:`\epsilon_{\rm rest}`.
            * ``E`` energy :math:`\langle \psi|H|\psi\rangle` of the normalized state;
              float, or complex for complex tensors.
            * ``variance`` :math:`\|\phi\|^2`.
            * ``eps2_bonds`` list of the two-site terms :math:`\epsilon_{2s}^2` for consecutive bonds.
            * ``eps2``, ``eps2_2s``, ``eps2_rest`` raw squared values.
    """
    if not isinstance(psi, MpsMpoOBC) or psi.nr_phys != 1:
        raise YastnError("projection_error: psi should be an MPS, i.e., MpsMpoOBC with nr_phys=1.")
    Hs = list(H) if isinstance(H, (list, tuple)) else [H]
    if not Hs:
        raise YastnError("projection_error: provide at least one MPO.")
    for h in Hs:
        if isinstance(h, MpoPBC):
            raise YastnError("projection_error: MpoPBC is not supported.")
        if not isinstance(h, MpsMpoOBC) or h.nr_phys != 2:
            raise YastnError("projection_error: H should be an MPO or a list of MPOs.")
    if norm_method not in ('exact', 'compress'):
        raise YastnError("projection_error: norm_method should be 'exact' or 'compress'.")
    if norm_method == 'compress' and opts_svd is None:
        raise YastnError("projection_error: provide opts_svd for norm_method='compress'.")

    phi = psi.copy()
    phi.canonize_(to='first', normalize=True)
    env = Env(phi, [Hs, phi]).setup_(to='first')
    E = env.measure(bd=(-1, 0)).item()

    if norm_method == 'exact':
        variance = _variance_exact(phi, Hs, E)
    else:  # norm_method == 'compress'
        chi = add(*[multiply(h, phi) for h in Hs], phi, amplitudes=[1] * len(Hs) + [-E])
        chi.canonize_(to='first', normalize=False)
        chi.truncate_(to='last', opts_svd=opts_svd, normalize=False)
        variance = float(measure_overlap(chi, chi).real)

    eps2_sites, eps2_bonds0, eps2_bonds = 0., 0., []
    for n in phi.sweep(to='last'):
        C = phi[n]
        tmp = env.Heff1(C, n) - E * C
        eps2_sites += float(vdot(tmp, tmp).real)
        if two_site and n < phi.last:
            tmp, _ = two_site_null_block(env, phi, (n, n + 1), to='last', project_far=True)
            eps2_bonds.append(float(vdot(tmp, tmp).real))
        phi.orthogonalize_site_(n, to='last', normalize=True)
        if n < phi.last:
            bd = (n, n + 1)
            env.clear_site_(n)
            env.update_env_(n, to='last')
            C = phi.A[bd]
            tmp = env.Heff0(C, bd) - E * C
            eps2_bonds0 += float(vdot(tmp, tmp).real)
        phi.absorb_central_(to='last')

    eps2 = variance - eps2_sites + eps2_bonds0
    eps2_2s = sum(eps2_bonds) if two_site else None
    eps2_rest = eps2 - eps2_2s if two_site else None
    sqrt0 = lambda x: max(x, 0.) ** 0.5 if x is not None else None
    return ProjectionError_out(eps=sqrt0(eps2), eps_2s=sqrt0(eps2_2s), eps_rest=sqrt0(eps2_rest), E=E,
                               variance=variance, eps2_bonds=eps2_bonds if two_site else (),
                               eps2=eps2, eps2_2s=eps2_2s, eps2_rest=eps2_rest)


def _variance_exact(phi, Hs, E):
    r"""
    :math:`\|(H - E)|\phi\rangle\|^2` as :math:`\langle \phi|K^\dagger K|\phi\rangle` with the MPO :math:`K = \sum_i H_i - E`,
    contracting the two MPO layers between the MPS layers. Subtracting :math:`E` inside :math:`K` avoids the cancellation
    in :math:`\langle H^\dagger H\rangle - |E|^2`.
    """
    Id = product_mpo([eye(phi.config, legs=[phi[n].get_legs(axes=1)], isdiag=False) for n in phi.sweep()])
    K = add(*Hs, Id, amplitudes=[1] * len(Hs) + [-E])
    nf = phi.first
    ket = tensordot(phi[nf], K[nf], axes=(1, 3))  # (left, right, K left, K out, K right)
    F = tensordot(ket.conj(), ket, axes=((0, 2, 3), (0, 2, 3)))  # (bra right, K* right, ket right, K right)
    for n in phi.sweep(to='last', df=1):
        tmp = tensordot(F, phi[n], axes=(2, 0))  # (bra, K*, K, physical, right)
        tmp = tensordot(tmp, K[n], axes=((2, 3), (0, 3)))  # (bra, K*, right, K out, K right)
        tmp = tensordot(tmp, K[n].conj(), axes=((1, 3), (0, 1)))  # (bra, right, K right, K* right, K* in)
        tmp = tensordot(tmp, phi[n].conj(), axes=((0, 4), (0, 1)))  # (right, K right, K* right, bra right)
        F = tmp.transpose(axes=(3, 2, 0, 1))
    val = F.trace(axes=((0, 1), (2, 3))).to_number() * abs(K.factor * phi.factor) ** 2
    return float(val.real)
