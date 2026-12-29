# Copyright 2025 The YASTN Authors. All Rights Reserved.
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
import logging
import math
import time
import warnings

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh, eigs, ArpackNoConvergence
import torch
from dataclasses import replace

from ._ctm_opts import CTMOpts, FixedPointOpts
from ._env_ctm import corner_spectra_summary
from ._env_dataclasses import Gauge
from .rdm import *
from .._geometry import Lattice
from ....initialize import zeros, eye, rand
from ....tensor import Tensor, tensordot, qr
from ...._split_combine_dict import split_data_and_meta, combine_data_and_meta


log = logging.getLogger(__name__)


class NoFixedPointError(Exception):
    def __init__(self, code, message=None):
        if message is None:
            message = "No fixed point found"
        self.message = message
        super().__init__(self.message)  # Pass message to the base class
        self.code = code          				 # Add a custom attribute for error codes
log = logging.getLogger("FixedPoint")

class EnvGauge():
    def __init__(self, geometry):
        r"""
        Gauge matrices used in fixed-point AD.
        """
        self.geometry = geometry
        for name in ["dims", "sites", "nn_site", "site2index", "Nx", "Ny"]:
            setattr(self, name, getattr(self.geometry, name))
        self.gauge = Lattice(self.geometry, objects={site: Gauge() for site in self.sites()})

    def __getitem__(self, site):
        return self.gauge[site]

    def __setitem__(self, site, obj):
        self.gauge[site] = obj

    def to_dict(self, level=2):
        """ Return a dictionary representation of the object. """
        return {'type': type(self).__name__,
                'dict_ver': 1,
                'gauge': self.gauge.to_dict(level=level)}

    @classmethod
    def from_dict(cls, d, config=None):
        r""" De-serializes EnvGauge from the dictionary ``d``. """
        if d['dict_ver'] == 1:
            if cls.__name__ != d['type']:
                raise YastnError(f"{cls.__name__} does not match d['type'] == {d['type']}")
            gauge = Lattice.from_dict(d['gauge'], config=config)
            g = cls(gauge.geometry)
            g.gauge = gauge
            return g

def _concat_data(env_data):
    '''
    Combine all env raw tensors into a 1d tensor.
    '''
    slice_list = []
    numel = 0
    for t in env_data:
        slice_list.append((numel, len(t)))
        numel += len(t)
    return torch.cat(env_data), slice_list

def _layout(meta):
    '''
    ``meta`` of :func:`split_data_and_meta` without the configs: the block structure that fixes the layout
    of the data.
    '''
    return {k: _layout(v) if isinstance(v, dict) else v for k, v in meta.items() if k != 'config'}


def _gmres_cycle_verdict(relres, start):
    '''
    Fate of a GMRES restart cycle from its true relative residual at the end (``relres``) and at the start
    (``start``): 'discard' a non-finite residual or one above 10 x the start (the cycle's VJPs did not act
    as one linear operator; it is repeated once from the previous iterate), 'restore' the previous iterate
    after a smaller increase (the residual floor of the working precision, where the Arnoldi estimate keeps
    falling while the true residual is rounding noise), 'keep' otherwise.
    '''
    if not math.isfinite(relres) or relres > 10 * start:
        return 'discard'
    return 'restore' if relres > start else 'keep'


def _split_data(data1d, slice_list):
    '''
    Recover a tuple of tensors from a 1d tensor and a given slice_list.
    '''
    env_data = tuple(torch.narrow(data1d, 0, *s) for s in slice_list )
    return env_data

def _assemble_dict_from_1d(meta, data1d, slices):
    ts = _split_data(data1d, slices)
    return combine_data_and_meta(ts, meta)

def extract_dsv_t(t, history):
    max_dsv = max((history[t][k] - history[t+1][k]).norm().item() for k in history[t]) if len(history)>t else float('Nan')
    return max_dsv

def extract_dsv(history):
    max_dsv_history = [extract_dsv_t(t, history) for t in range(len(history) - 1)]
    return max_dsv_history

def running_ave(history, window_size=5):
    cumsum = np.cumsum(np.insert(history, 0, 0))
    return (cumsum[window_size:] - cumsum[:-window_size]) / window_size

# def null_space(A, batch_k=2, maxiter=None, ncv=None):
#     '''
#     Run primme.eigsh sequentially to find the null space of A.

#     Parameters:
#     - A: sparse matrix (hermitian)
#     - batch_k: number of eigenvalues to compute in each run of primme.eigsh
#     - maxiter: maxiter in primme.eigsh
#     - ncv: ncv in primme.eigsh

#     returns:
#     - zero_vs: null space of A
#     '''
#     maxiter = maxiter if maxiter is not None else A.shape[0] * 10
#     zero_vs = np.empty((A.shape[0], 0), dtype=A.dtype)
#     while True:
#         # find eigenvectors that are orthogonal to the current zero_vs
#         w, vs = primme.eigsh(A, k=batch_k, which='SA', v0=None, maxiter=maxiter, ncv=ncv, lock=zero_vs, method="PRIMME_DYNAMIC")
#         zero_vs = np.hstack((zero_vs, vs[:, w < 1e-8]))
#         if len(w[w<1e-8]) < len(w): # if non-zero eigenvalues are found, stop
#             break
#     return zero_vs


def robust_eigsh(A, initial_maxiter, max_maxiter, k=3, retry_factor=3, sigma=None, **kwargs):
    """
    Run eigsh with retries on non-convergence.

    Parameters:
    - A: sparse matrix (symmetric)
    - initial_maxiter: starting maxiter value [typical value: A.shape[0] * 10]
    - max_maxiter: maximum maxiter value
    - retry_factor: multiplier to increase maxiter on retry
    - k: number of eigenvalues
    - sigma: shift for shift-invert
    - kwargs: other args passed to eigsh

    Returns:
    - eigenvalues, eigenvectors
    """
    try:
        return eigsh(A, k=k, sigma=sigma, maxiter=initial_maxiter, **kwargs)
    except ArpackNoConvergence as e:
        # if all zero eigenvalues converge already, no need to retry
        if len(e.eigenvalues [e.eigenvalues < 1e-8]) < len(e.eigenvalues):
            return e.eigenvalues, e.eigenvectors
        elif initial_maxiter > max_maxiter:
            raise e
        else:
            log.log(logging.INFO, f"Eigsh Warning: No convergence after {initial_maxiter} iterations. Retrying with more iterations...")
            return robust_eigsh(A, initial_maxiter * retry_factor, max_maxiter, k=k, retry_factor=retry_factor, sigma=sigma, **kwargs)

# def env_T_gauge_multi_sites(config, T_olds, T_news):
#     #  Robust gauge-fixing from https://arxiv.org/abs/2311.11894
#     #
#     #   --[leg1]--T_new_1...T_new_L--[leg2]--sigma--- == ---sigma--[leg3]---T_old_1...T_old_L ---[leg4]---
#     #               |          |                                              |         |
#     #               |          |                                              |         |

#     # ========full-matrix impl===========
#     # leg1 = T_news[0].get_legs(axes=0)
#     # leg2 = T_news[-1].get_legs(axes=2)
#     # leg3 = T_olds[0].get_legs(axes=0)
#     # leg4 = T_olds[-1].get_legs(axes=2)
#     # # T_old = T_old.transpose(axes=(2, 1, 0)) # exchange the left and right indices

#     # identity1 = diag(eye(config=config, legs=(leg1, leg1.conj())))
#     # identity2 = diag(eye(config=config, legs=(leg2, leg2.conj())))
#     # identity3 = diag(eye(config=config, legs=(leg3, leg3.conj())))
#     # identity4 = diag(eye(config=config, legs=(leg4, leg4.conj())))

#     # M1, M2 = identity1, identity4
#     # M3, M4 = einsum("ji, kl -> ikjl", identity1, identity3), einsum("ij, lk -> ikjl", identity2, identity4)

#     # for i in range(len(T_olds)):
#     #     #     2    0
#     #     #     |    |
#     #     #    M1    |
#     #     #     |    |
#     #     #     \-- T_new_i^*----1
#     #     tmp = tensordot(T_news[i], M1, axes=(0, 0), conj=(1, 0))
#     #     #     /-- T_new_i------1---
#     #     #     |    |
#     #     #    M1    |
#     #     #     |    |
#     #     #     \-- T_new_i^*----0---
#     #     M1 = tensordot(tmp, T_news[i], axes=([0, 2], [1, 0]))

#     #     #          1           2
#     #     #          |           |
#     #     #          |           M2
#     #     #          |           |
#     #     #      0-- T_old_i^*----
#     #     tmp = tensordot(T_olds[-1-i], M2, axes=(2, 0), conj=(1, 0))
#     #     #      1-- T_old_i------
#     #     #          |           |
#     #     #          |           M2
#     #     #          |           |
#     #     #      0-- T_old_i^*----
#     #     M2 = tensordot(tmp, T_olds[-1-i], axes=([1, 2], [1, 2]))

#     #     #   1---        --- 2
#     #     #       \------/
#     #     #       |  M3  |      3
#     #     #       /------\      |
#     #     #  0---/       \-- T_new_i^*----4
#     #     tmp = tensordot(M3, T_news[i], axes=(2, 0), conj=(0, 1))
#     #     #   1---        --- T_old_i-----3
#     #     #       \------/      |
#     #     #       |  M3  |      |
#     #     #       /------\      |
#     #     #  0---/       \-- T_new_i^*----2
#     #     M3 = tensordot(tmp, T_olds[i], axes=([2, 3], [0, 1]))

#     #     #   3---T_new_i---        -----0
#     #     #         |       \------/
#     #     #         |       |  M4  |
#     #     #         4       /------\
#     #     #            2---/       \-----1
#     #     tmp = tensordot(M4, T_news[-1-i], axes=(2, 2))
#     #     #  2----T_new_i---        -----0
#     #     #         |       \------/
#     #     #         |       |  M4  |
#     #     #         |       /------\
#     #     #  3--T_old_i^*--/       \-----1
#     #     M4 = tensordot(tmp, T_olds[-1-i], axes=([2, 4], [2, 1]), conj=(0, 1))

#     # M = einsum("ij, kl -> ikjl", M1.transpose(), identity3) + einsum("ij, kl -> ikjl", identity2, M2.transpose()) - M3 - M4
#     # M = M.fuse_legs(axes=((2, 3), (0, 1)))
#     # s, u = M.eigh(axes=(0, 1))
#     # u = u.unfuse_legs(axes=(0,))
#     # s_zeros = s <= 1e-10
#     # # s_zeros = s <= 1e-14
#     # # s_dense = s.to_dense().diag()
#     # # print(s_dense[s_dense < 1e-6])
#     # modes = u @ s_zeros  # set eigenvectors with non-zero eigenvalues to zero
#     # zero_modes = []
#     # # collect zero eigenvectors
#     # for i in range(modes.get_legs(axes=2).tD[(0,)]):
#     #     zero_mode = zeros(
#     #         config=config, legs=(leg2.conj(), leg3.conj())
#     #     )  # 1 ---sigma--- 2
#     #     non_zero = False
#     #     for charge_sector in modes.get_blocks_charge():
#     #         if charge_sector[-1] == 0:  # the total charge of sigma should be zero
#     #             block = modes[charge_sector]
#     #             if torch.norm(block[:, :, i]) > 1e-8:
#     #                 non_zero = True
#     #                 zero_mode.set_block(ts=charge_sector[:-1], val=block[:, :, i])
#     #     if non_zero:
#     #         zero_modes.append(zero_mode)
#     # =======================================

#     # ========linear-operator impl===========
#     # leg1 = T_news[0].get_legs(axes=0)
#     # leg4 = T_olds[-1].get_legs(axes=2)
#     leg2 = T_news[-1].get_legs(axes=2) # leg1 = leg2.conj()
#     leg3 = T_olds[0].get_legs(axes=0) # leg3 = leg4.conj()

#     v0= zeros(config=T_news[0].config, legs=(leg2.conj(), leg3.conj()), n=T_news[0].config.sym.zero())
#     _, meta= v0.compress_to_1d(meta=None)


#     M1 = diag(eye(config=config, legs=(leg2.conj(), leg2)))
#     M2 = diag(eye(config=config, legs=(leg3.conj(), leg3)))

#     # The matrices M1 and M2 can be precomputed explicitly with a cost of O(chi^3 D^2)
#     for i in range(len(T_olds)):
#         #     2    0
#         #     |    |
#         #    M1    |
#         #     |    |
#         #     \-- T_new_i^*----1
#         tmp = tensordot(T_news[i], M1, axes=(0, 0), conj=(1, 0))
#         #     /-- T_new_i------1---
#         #     |    |
#         #    M1    |
#         #     |    |
#         #     \-- T_new_i^*----0---
#         M1 = tensordot(tmp, T_news[i], axes=([0, 2], [1, 0]))

#         #          1           2
#         #          |           |
#         #          |           M2
#         #          |           |
#         #      0-- T_old_i^*----
#         tmp = tensordot(T_olds[-1-i], M2, axes=(2, 0), conj=(1, 0))
#         #      1-- T_old_i------
#         #          |           |
#         #          |           M2
#         #          |           |
#         #      0-- T_old_i^*----
#         M2 = tensordot(tmp, T_olds[-1-i], axes=([1, 2], [1, 2]))

#     M1 = M1.transpose()
#     M2 = M2.transpose()

#     # take care of negative strides
#     to_tensor= lambda x: T_news[0].config.backend.to_tensor(x if np.sum(np.array(x.strides)<0)==0 else x.copy() , dtype=T_news[0].yastn_dtype, device=T_news[0].device)
#     to_numpy= lambda x: T_news[0].config.backend.to_numpy(x)

#     def mv(v): # Av
#         sigma = decompress_from_1d(to_tensor(v), meta)
#         sigma3, sigma4 = sigma, sigma

#         # Cost: O(chi^3 D^2)
#         for i in range(len(T_olds)):
#             #           ---[1]-> 0
#             #   ------/
#             #  sigma3 |      1
#             #   ------\      |
#             #          [0]-- T_new_i^*----2
#             sigma3 = tensordot(sigma3, T_news[i], axes=(0, 0), conj=(0, 1))

#             #           -- T_old_i-----1
#             #   ------/      |
#             #  sigma3 |      |
#             #   ------\      |
#             #          -- T_new_i^*----0
#             sigma3 = tensordot(sigma3, T_olds[i], axes=([0, 1], [0, 1]))

#             #   1---T_new_i---
#             #         |       \------
#             #         |       | sigma4
#             #         2       /------
#             #            0---/
#             sigma4 = tensordot(sigma4, T_news[-1-i], axes=(0, 2))
#             #  0----T_new_i---
#             #         |       \------
#             #         |       | sigma4
#             #         |       /------
#             #  1--T_old_i^*--/
#             sigma4 = tensordot(sigma4, T_olds[-1-i], axes=([0, 2], [2, 1]), conj=(0, 1))

#         res = tensordot(M1, sigma, axes=(0, 0)) + tensordot(sigma, M2, axes=(1, 0)) -sigma3 - sigma4
#         res_data, res_meta= res.compress_to_1d(meta=meta)
#         return to_numpy(res_data)

#     A = LinearOperator((v0.size, v0.size), matvec=mv)
#     # w, vs= robust_eigsh(A, k=6, which='SA', v0=None, initial_maxiter=v0.size*10, max_maxiter=v0.size*90, ncv=60)
#     # zero_v = vs[:, w<1e-8]
#     zero_v = null_space(A, batch_k=2, maxiter=v0.size*10, ncv=20)
#     zero_modes = [decompress_from_1d(to_tensor(v), meta) for v in zero_v.T]
#     # =======================================

#     return zero_modes


def fast_env_T_gauge_multi_sites(config, T_olds, T_news):
    #  Generic gauge-fixing from https://arxiv.org/abs/2311.11894
    #
    #   ----T_new_1...T_new_L----sigma--- == ---sigma--T_old_1...T_old_L ----
    #          |          |                               |         |
    #          |          |                               |         |

    # TODO check if T_olds and T_news are compatible
    for To, Tn in zip(T_olds, T_news):
        if [l.tD for l in To.get_legs(axes=(0, 2))] != [l.tD for l in Tn.get_legs(axes=(0, 2))]:
            raise NoFixedPointError(code=1, message="No fixed point found: T tensors' symmetry sectors change after a CTM step!")

    leg = T_news[0].get_legs(axes=0)
    eigs_maxiter, ncv = 1000, 40
    def right_leading_eig(Ts, Ms, ncv=40):
        # Compute the leading left eigenvector of the operator
        #   --[leg1]---T_1--... --T_L--[leg2]--
        #               |          |
        #               |          |
        #        ------M_1---...--M_L-------
        v0= zeros(config=Ts[0].config, legs=(leg.conj(), leg), n=Ts[0].config.sym.zero())
        d_L = v0.to_dict(level=0)
        _, meta_L = split_data_and_meta(d_L)

        v1= zeros(config=Ts[0].config, legs=(leg, leg.conj()), n=Ts[0].config.sym.zero())
        d_R = v1.to_dict(level=0)
        _, meta_R = split_data_and_meta(d_R)

        to_tensor= lambda x: Ts[0].config.backend.to_tensor(x if np.sum(np.array(x.strides)<0)==0 else x.copy() , dtype=Ts[0].yastn_dtype, device=Ts[0].device)

        def vm(v):
            rho_d = combine_data_and_meta((to_tensor(v.conj()),), meta_L)
            rho = Tensor.from_dict(rho_d)

            # Cost: O(chi^3 D^2)
            for i in range(len(Ts)):
                #           ---[0]-> 0
                #   ------/
                #   rho   |      1
                #   ------\      |
                #          [1]-- M_i-----2
                rho = tensordot(rho, Ms[i], axes=(1, 0), conj=(0, 1))
                #           -- T_i-----0
                #   ------/      |
                #    rho  |      |
                #   ------\      |
                #          -----M_i----1
                rho = tensordot(Ts[i], rho, axes=([0, 1], [0, 1]))

            # rho_data, rho_meta= rho.compress_to_1d(meta=meta_L)
            d_rho = rho.to_dict(level=2)
            rho_data, _ = split_data_and_meta(d_rho)
            return rho_data[0].conj()

        def mv(v):
            rho_d = combine_data_and_meta((to_tensor(v), ), meta_R)
            rho = Tensor.from_dict(rho_d)

            # Cost: O(chi^3 D^2)
            for i in range(len(Ts)):
                #     1---T_i-----
                #         |       \------
                #         |       | rho
                #         2       /------
                #            0---/
                rho = tensordot(rho, Ts[-1-i], axes=(0, 2))
                #    0----T_i-----
                #         |       \------
                #         |       | rho
                #         |       /------
                #    1----M_i^*--/
                rho = tensordot(rho, Ms[-1-i], axes=([0, 2], [2, 1]), conj=(0, 1))

            # rho_data, rho_meta= rho.compress_to_1d(meta=meta_R)
            d_rho = rho.to_dict(level=2)
            rho_data, _ = split_data_and_meta(d_rho)
            return rho_data[0]

        if v0.size <= 2:
            # ARPACK needs k < N - 1; a product state (D=1) can have a 1-dim env bond.
            # Dense eig of the explicitly built operator instead.
            eye_np = np.eye(v0.size, dtype=complex if Ts[0].is_complex() else float)
            M = np.column_stack([np.asarray(mv(eye_np[:, i])) for i in range(v0.size)])
            ev, V = np.linalg.eig(M)
            i = int(np.argmax(np.abs(ev)))
            w, vs = ev[i:i + 1], V[:, i:i + 1]
        else:
            A = LinearOperator((v0.size, v0.size), matvec=mv, rmatvec=vm)
            w, vs = eigs(A, k=1, which='LM', ncv=ncv, maxiter=eigs_maxiter)
        return w, Tensor.from_dict(combine_data_and_meta((to_tensor(vs[:, 0]),), meta_R))

    def normalize_QR(Q, R):
        # make the diagonal entries of R matrix positive
        R_sign = R.diag()
        d = R_sign._data
        absd = abs(d)
        # Exact zeros can sit on R's diagonal: leg-first materializes every
        # symmetry-allowed block and qr keeps the zero ones (svd/eigh drop them via
        # `nonzero`; _meta_qr has no such filter). A zero has no defined phase -- use
        # 1, not 0, so R_sign stays unitary and Q @ R_sign.H remains an isometry.
        # clamp_min keeps the discarded branch of `where` free of 0/0 = NaN.
        tiny = torch.finfo(absd.dtype).tiny
        phase = torch.where(absd > 0, d.conj() / absd.clamp_min(tiny), torch.ones_like(d))
        R_sign._data = phase
        return Q@R_sign.H, R_sign@R


    retry_cnt, retry_limit = 0, 20
    while True:
        if retry_cnt > retry_limit:
            return []
        # initialize Ms with random tensors
        Ms = []
        for i in range(len(T_news)):
            Ms.append(rand(config=config, legs=T_news[i].get_legs(), n=T_news[i].n))
        try:
            w_old, v_old = right_leading_eig(T_olds, Ms, ncv=ncv)
            w_new, v_new = right_leading_eig(T_news, Ms, ncv=ncv)
        except ArpackNoConvergence:
            ncv = ncv + 20
            eigs_maxiter += 1000
            retry_cnt += 1
            log.log(logging.INFO, f"Eigs Warning: No convergence after {eigs_maxiter} iterations with ncv={ncv:d}. Retrying with a differet M...")
            continue

        Q_old, R_old = qr(v_old, axes=(0, 1), sQ=-v_old.get_signature()[0]) # one in one out R
        Q_new, R_new = qr(v_new, axes=(0, 1), sQ=-v_new.get_signature()[0]) # one in one out R
        Q_old, R_old = normalize_QR(Q_old, R_old)
        Q_new, R_new = normalize_QR(Q_new, R_new)
        sigma = Q_new @ Q_old.H

        # Rerun the procedure with a different random MPS if the leading eigenvalue is not unique
        if (sigma@v_old - v_new).norm(p='inf') < 1e-5:
            break
        retry_cnt += 1

    return [sigma]


def real_to_complex(z):      # real vector of length 2n -> complex of length n
    return z[:len(z)//2] + 1j * z[len(z)//2:]

def complex_to_real(z):      # complex vector of length n -> real of length 2n
    return np.concatenate((np.real(z), np.imag(z)))

def generate_gauge_sigma(env, zero_modes_dict):
    env_gauge = EnvGauge(env.geometry)
    for site in env.sites():
        sigma_list = []
        site_ind = env.site2index(site)
        for dirn in ["t", "l", "b", "r"]:
            sigma_list.append(zero_modes_dict[(site_ind, dirn)][0])
        env_gauge[site] = Gauge(*sigma_list)
    return env_gauge

def apply_sigma(env, env_gauge):
    # Given sigma matrices given by the env_gauge, compute sigma-conjugated env tensors.
    fixed_env = env.copy()
    for site in env.sites():
        site_t, site_l, site_b, site_r = env.nn_site(site, "t"), env.nn_site(site, "l"), env.nn_site(site, "b"), env.nn_site(site, "r")
        sigma1_t, sigma1_l, sigma1_b, sigma1_r = env_gauge[site].t, env_gauge[site].l, env_gauge[site].b, env_gauge[site].r
        sigma2_l, sigma2_b, sigma2_r, sigma2_t = env_gauge[site_t].l, env_gauge[site_l].b, env_gauge[site_b].r, env_gauge[site_r].t
        for dirn in ["t", "l", "b", "r"]:
            T_new = getattr(env[site], dirn)
            sigma1 = getattr(env_gauge[site], dirn)
            if dirn == "t":
                sigma2 = getattr(env_gauge[site_r], dirn)
            elif dirn == "r":
                sigma2 = getattr(env_gauge[site_b], dirn)
            elif dirn == "b":
                sigma2 = getattr(env_gauge[site_l], dirn)
            elif dirn == "l":
                sigma2 = getattr(env_gauge[site_t], dirn)

            fixed_T = tensordot(
                tensordot(sigma1, T_new, axes=(0, 0), conj=(1, 0)),
                sigma2,
                axes=(2, 0),
            )
            setattr(fixed_env[site], dirn, fixed_T)

        for dirn in ["tl", "bl", "br", "tr"]:
            C_new = getattr(env[site], dirn)
            if dirn == "tl":
                fixed_C = tensordot(
                    tensordot(sigma2_l, C_new, axes=(0, 0), conj=(1, 0)),
                    sigma1_t,
                    axes=(1, 0),
                )
            if dirn == "bl":
                fixed_C = tensordot(
                    tensordot(sigma2_b, C_new, axes=(0, 0), conj=(1, 0)),
                    sigma1_l,
                    axes=(1, 0),
                )
            if dirn == "br":
                fixed_C = tensordot(
                    tensordot(sigma2_r, C_new, axes=(0, 0), conj=(1, 0)),
                    sigma1_b,
                    axes=(1, 0),
                )
            if dirn == "tr":
                fixed_C = tensordot(
                    tensordot(sigma2_t, C_new, axes=(0, 0), conj=(1, 0)),
                    sigma1_r,
                    axes=(1, 0),
                )
            setattr(fixed_env[site], dirn, fixed_C)

    return fixed_env

class EnvGaugeTangent:
    r"""
    Gauge directions of a CTM environment, as a linear map L from generators to env-space tangents.

    Generators: an anti-Hermitian (unitary-gauge tangent) X on every env bond, block-diagonal in the
    charge sectors, entering as ``apply_sigma(env, I + X)`` to first order; plus one complex scale
    (phase and modulus) per env tensor. An exactly gauge-invariant loss has a cotangent orthogonal to
    the range of L (real inner product Re <a, b>), so :meth:`project` removes that component.
    Built from env contractions only, no CTM step.
    """

    def __init__(self, env):
        self.env = env
        self.keys = [(s, d) for s in env.sites() for d in "tlbr"]
        self.I, self.R = {}, {}
        for k in self.keys:
            edge = getattr(env[k[0]], k[1])
            leg = edge.get_legs(axes=0)
            # A converted environment can differ from its config defaults.
            opts = dict(legs=(leg, leg.conj()), dtype=edge.yastn_dtype, device=edge.device)
            self.I[k] = eye(env.config, isdiag=False, **opts)
            self.R[k] = zeros(env.config, **opts)  # block structure of X
        self.x, self.slices = self._flat(env)
        self.cplx = self.x.is_complex()
        self.nX = sum(t._data.numel() for t in self.R.values())
        self.nt = len(self.slices)

    @staticmethod
    def _flat(env):
        data, _ = split_data_and_meta(env.to_dict(level=0)["env"])
        return _concat_data(data)

    def to_r(self, v):
        return (torch.view_as_real(v) if self.cplx else v).reshape(-1)

    def _from_r(self, v):
        return torch.view_as_complex(v.reshape(-1, 2)) if self.cplx else v

    def L(self, z):
        """real generator vector z (X data, then one scale per env tensor) -> real env tangent."""
        zc = self._from_r(z)
        gp, gm = EnvGauge(self.env.geometry), EnvGauge(self.env.geometry)
        X, off = {}, 0
        for k in self.keys:
            t = self.R[k].copy()
            nb = t._data.numel()
            t._data = zc[off:off + nb]
            off += nb
            X[k] = t - t.H
        for site in self.env.sites():
            gp[site] = Gauge(*[self.I[(site, d)] + X[(site, d)] for d in "tlbr"])
            gm[site] = Gauge(*[self.I[(site, d)] - X[(site, d)] for d in "tlbr"])
        # apply_sigma is bilinear in the gauges: the central difference is exactly the linear part
        out = 0.5 * (self._flat(apply_sigma(self.env, gp))[0] - self._flat(apply_sigma(self.env, gm))[0])
        theta = zc[off:]
        scale = torch.cat([theta[i].expand(n) for i, (_, n) in enumerate(self.slices)])
        return self.to_r(out + scale * self.x)

    def LT(self, v):
        n = (2 if self.cplx else 1) * (self.nX + self.nt)
        with torch.enable_grad():
            z = torch.zeros(n, dtype=v.dtype, device=v.device, requires_grad=True)
            return torch.autograd.grad(torch.dot(self.L(z), v), z)[0]

    def _lsq(self, v, tol, max_iter):
        """
        min_z |v - L z| by CGLS; returns (L z, iterations, |L^T s| / (|L| |s|) at the stop). CGLS, not CG on the normal equations: the
        generator parametrization is redundant (L^T L is singular), and on an already gauge-free v
        (L^T v at round-off) normal-equation CG is unstable. Stops when
        |L^T s| <= tol |L| |s| (LSQR rule, |L| estimated on the fly), s = v - L z.
        """
        s = v.clone()
        r = self.LT(s)
        p, gam, normL, it = r.clone(), float(r @ r), 0.0, 0
        while it < max_iter and gam > 0.0:
            q = self.L(p)
            qq = float(q @ q)
            normL = max(normL, math.sqrt(qq / float(p @ p)))
            if math.sqrt(gam) <= tol * normL * float(s.norm()) or qq == 0.0:
                break
            alpha = gam / qq
            s = s - alpha * q
            r = self.LT(s)
            gn = float(r @ r)
            p, gam = r + (gn / gam) * p, gn
            it += 1
        scale = normL * float(s.norm())
        return v - s, it, (math.sqrt(gam) / scale if scale > 0.0 else 0.0)

    def project(self, v, tol=None, max_iter=1000):
        """
        v (real view of an env cotangent) -> (v minus its gauge component, info). info: removed fraction
        |P v|/|v|, iterations, and the optimality |L^T w| / (|L| |w|) of the result w (0 when w has no
        gauge component left).
        """
        if tol is None:
            tol = max(1e-12, torch.finfo(v.dtype).eps)
        vn = float(v.norm())
        if vn == 0.0:
            return v, {'removed': 0.0, 'optimality': 0.0, 'iters': 0}
        gv, it, opt = self._lsq(v, tol, max_iter)
        return v - gv, {'removed': float(gv.norm()) / vn, 'optimality': opt, 'iters': it}


def extract_phase(v1, v2):
    # Given v1 = v2 e^{1j * phi}, find phi.
    v1, v2 = torch.as_tensor(v1, dtype=torch.complex128), torch.as_tensor(v2, dtype=torch.complex128)
    c = torch.dot(v1, v2.conj())
    return torch.angle(c)

def U1_phase(env_old, fixed_env):
    phases_dict = {}
    for site in env_old.sites():
        for dirn in ["tl", "bl", "br", "tr", "t", "l", "b", "r"]:
            v1, v2 = getattr(env_old[site], dirn)._data, getattr(fixed_env[site], dirn)._data
            phase = extract_phase(v1, v2)
            phases_dict[(env_old.site2index(site), dirn)] = phase
    return phases_dict

def apply_U1_(env, phases_dict):
    for site in env.sites():
        site_ind = env.site2index(site)
        for dirn in ["tl", "bl", "br", "tr", "t", "l", "b", "r"]:
            phase = phases_dict[(site_ind, dirn)]
            t = getattr(env[site], dirn)
            t._data = t._data * torch.exp(1j*phase).to(t._data.dtype)
            setattr(env[site], dirn, t)

def find_gauge_multi_sites(env_old, env, verbose=False, gauge=None):
    # gauge: a precomputed EnvGauge of env (e.g. copied from a smaller unit cell) used in place of the
    # eigen-solves; only the U(1) phases are recomputed. If it leaves any T or C tensor further than
    # 1e-6 (relative) from env_old, it is discarded and the gauge is solved for. None (default) solves for it.
    if gauge is None:
        zero_modes_dict = {}
        for site in env.sites():
            site_ind = env.site2index(site)
            for k, (N, d) in zip(["t", "l", "b", "r"], [(env.Ny, "r"), (env.Nx, "t"), (env.Ny, "l"), (env.Nx, "b")]):
                tmp_site = site
                T_olds, T_news = [], []
                for _ in range(N):
                    T_olds.append(getattr(env_old[tmp_site], k))
                    T_news.append(getattr(env[tmp_site], k))
                    tmp_site = env.nn_site(tmp_site, d)

                zero_modes = fast_env_T_gauge_multi_sites(env.psi.config, T_olds, T_news)
                if len(zero_modes) == 0:
                    return None
                zero_modes_dict[(site_ind, k)] = zero_modes
        env_gauge = generate_gauge_sigma(env, zero_modes_dict)
    else:
        env_gauge = gauge
    fixed_env = apply_sigma(env, env_gauge)
    phase_dict = U1_phase(env_old, fixed_env)
    apply_U1_(fixed_env, phase_dict)
    if gauge is not None:
        miss = max(((getattr(fixed_env[s], d) - getattr(env_old[s], d)).norm() / getattr(env_old[s], d).norm()).item()
                   for s in fixed_env.sites() for d in ("t", "l", "b", "r", "tl", "bl", "br", "tr"))
        if not miss <= 1e-6:   # also catches NaN
            log.warning(f"supplied gauge misses the fixed point by {miss:.2e} (> 1e-6); solving for the gauge")
            return find_gauge_multi_sites(env_old, env, verbose=verbose, gauge=None)

    if verbose:
        cardinal = ("t", "l", "b", "r")          # 4 legs  (order fixed)
        corner   = ("tl", "bl", "br", "tr")      # 4 corners (order fixed)
        for s in fixed_env.sites():
            for dirn in cardinal:
                print("T diff:", (getattr(fixed_env[s], dirn) - getattr(env_old[s], dirn)).norm() / getattr(env_old[s], dirn).norm())
            for dirn in corner:
                print("C diff:", (getattr(fixed_env[s], dirn) - getattr(env_old[s], dirn)).norm() / getattr(env_old[s], dirn).norm())

    return env_gauge, phase_dict


def fp_ctmrg(env: EnvCTM,
            ctm_opts_fwd: dict | None = None,
            ctm_opts_fp: dict | None = None,
            devices=None, *,
            opts: FixedPointOpts | None = None, gauge=None) -> EnvCTM:
    r"""
    Compute the fixed-point environment for the given state using CTMRG.
    The forward runs CTMRG until convergence. The backward performs one more CTM step at the fixed point,
    finds the gauge transformation under which that step reproduces the environment element-wise, and
    differentiates through the gauge-fixed step, solving the linear system of the implicit-function theorem
    with a `Neumann series <https://en.wikipedia.org/wiki/Neumann_series>`_ or GMRES (``backward_solver``).

    Parameters
    ----------
    env: EnvCTM
        CTM environment.

    ctm_opts_fwd: dict | None
        Options for the forward CTMRG convergence.
        See :class:`yastn.tn.fpeps.envs.CTMOpts` for the accepted keys.

    ctm_opts_fp: dict | None
        Overrides for the gauge-fixing CTM step. Applied on top of
        ``ctm_opts_fwd``, which it otherwise inherits -- including ``max_sweeps``
        and ``corner_tol``, which the Neumann backward loop then uses as its
        iteration budget and gradient tolerance.

    devices: list[str] | None
        Device list controlling CTM dispatch and fixed-point differentiation.
        With ``None``, CTM computation is serial and the backward uses
        ``torch.func.vjp``, or ``torch.autograd.grad`` when the gauge-fixing
        step sets ``slice_devices``. One explicit device keeps CTM computation serial but
        selects the ``torch.autograd.grad`` backward. With two or more devices,
        the forward convergence, fixed-point CTM step, and Neumann backward use
        the AD-aware distributed dispatch on those devices.

    opts: FixedPointOpts | None
        The two option dicts above, pre-resolved. Takes precedence when given.

    gauge: EnvGauge | None
        Precomputed gauge of the fixed point, used in place of the gauge eigen-solves; only the U(1)
        phases are recomputed. If it does not map the CTM step onto the fixed point (relative miss
        above 1e-6 on any tensor), it is discarded with a warning and the gauge is solved for.
        Overrides ``opts.gauge``.

    Returns
    -------
    EnvCTM
        Environment at the fixed point.
    """
    if opts is None:
        opts = FixedPointOpts.from_legacy_dicts(ctm_opts_fwd, ctm_opts_fp, devices)
    elif devices is not None:
        opts = replace(opts, devices=tuple(devices))
    if gauge is not None:
        opts = replace(opts, gauge=gauge)
    # NOTE order MUST match the backward's gradient order. FixedPoint.backward
    # returns dA in the order of _psi_data = split_data_and_meta(env.to_dict()['psi']),
    # which walks _site_data with sorted() keys, i.e. sorted by site2index (the unique
    # tensor label). ket.sites() instead yields the unique-site *coordinate* order. The
    # two coincide only when the sorted representatives already run in label order; for
    # patterns where they don't (e.g. 3x3_2_3_N9_second_shift2) the gradient tuple would
    # be permuted relative to these leaves -- crashing on a shape mismatch when a permuted
    # pair differs in block size, or (worse) silently mis-assigning grads when it doesn't.
    # Order the leaves by site2index so apply-inputs and returned dA are the same layout.
    ket = env.psi.ket
    raw_peps_params= tuple( ket[s]._data for s in sorted(ket.sites(), key=ket.site2index) )
    env, env_t_meta, env_slices, env_1d = FixedPoint.apply(env, opts, *raw_peps_params)
    env_t_dict = _assemble_dict_from_1d(env_t_meta, env_1d, env_slices)
    env.env = Lattice.from_dict(env_t_dict)
    return env


def _step_gauge(out, env_ts, env_dict, env_meta, env_slices, gauge=None):
    r"""
    Gauge of one CTM step at the fixed point: solve the gauge (sigma per bond, U(1) phase per tensor) that maps
    the step's output ``out`` onto the fixed point ``env_ts`` (both flat env data) and return it as a constant
    linear map on flat env data. Solved from the same evaluation of the step that is linearised, so the map
    absorbs any gauge choice of that evaluation (e.g. phases of singular vectors fixed by an argmax pivot, which
    rounding-level differences between two evaluations can flip). ``gauge``: see find_gauge_multi_sites.
    Returns the map and the relative distance of the gauge-fixed ``out`` from ``env_ts``.
    """
    def env_of(data1d):
        return EnvCTM.from_dict({**env_dict, 'env': _assemble_dict_from_1d(env_meta, data1d, env_slices)})

    t0 = time.perf_counter()
    _gauge = find_gauge_multi_sites(env_of(env_ts.detach()), env_of(out.detach()), gauge=gauge)
    if _gauge is None:
        raise NoFixedPointError(code=1, message="No fixed point found: fail to find the gauge matrix!")
    env_gauge, phase_dict = _gauge

    def apply(x):
        fixed = apply_sigma(env_of(x), env_gauge)
        apply_U1_(fixed, phase_dict)
        return _concat_data(split_data_and_meta(fixed.to_dict(level=0)['env'])[0])[0]

    with torch.no_grad():
        res = float((apply(out.detach()) - env_ts).norm() / env_ts.norm())
    log.info(f"Fixed_pt: gauge of the fixed-point step solved in {time.perf_counter() - t0:.2f} [s]; "
             f"gauge-fixed step reproduces the fixed point to {res:.3e} (relative)")
    return apply, res


class FixedPoint(torch.autograd.Function):
    ctm_log, t_ctm, t_check, ctm_info = None, None, None, None
    step_si_age = None
    step_env_meta = None

    @staticmethod
    def compute_rdms(env):
        rdms = []
        start = time.time()
        for site in env.sites():
            rdms.append(rdm1x1(site, env.psi.ket, env)[0])
            rdms.append(rdm1x2(site, env.psi.ket, env)[0])
            rdms.append(rdm2x1(site, env.psi.ket, env)[0])
            rdms.append(rdm2x1(site, env.psi.ket, env)[0])
            rdms.append(rdm2x2_diagonal(site, env.psi.ket, env)[0])
            rdms.append(rdm2x2_anti_diagonal(site, env.psi.ket, env)[0])
            rdms.append(rdm2x2(site, env.psi.ket, env)[0])
        end = time.time()
        print(f"rdm calculations take {end-start:.1f}s")
        return rdms

    @staticmethod
    def fixed_point_iter(env_gauge, phase_dict, opts, env_dict, env_meta, env_slices, psi_meta, env_data, psi_data):
        env_t_dict = _assemble_dict_from_1d(env_meta, env_data, env_slices)
        psi_dict = combine_data_and_meta(psi_data, psi_meta)
        env_dict['env'], env_dict['psi'] = env_t_dict, psi_dict
        env_in = EnvCTM.from_dict(env_dict)
        # No device or one explicit device keeps the fixed-point map serial.
        # Two or more devices use the AD-aware worker implementation. The
        # backward's choice between torch.func.vjp and torch.autograd.grad is
        # independent of this compute routing and is made below.
        if opts.devices and len(opts.devices) >= 2:
            from ._env_ctm_dist_mp_AD import fp_update_
            fp_update_(env_in, opts.fp, devices=list(opts.devices))
        else:
            env_in.update_(opts=opts.fp)
        # SI ages after this step: the backward compares them with the input's to find the pairs it used.
        FixedPoint.step_si_age = {key: state.age for key, state in env_in._si_age.items()}
        if env_gauge is not None:  # FixedPoint.backward passes None and solves the step's gauge itself
            env_in = apply_sigma(env_in, env_gauge)
            apply_U1_(env_in, phase_dict)
        # The step's own block structure: the backward checks it against the fixed point's.
        env_t_data, FixedPoint.step_env_meta = split_data_and_meta(env_in.to_dict(level=0)['env'])
        return (_concat_data(env_t_data)[0], )


    def get_converged_env(env, opts: CTMOpts, devices=None,
                          stuck_block=0, stuck_window=3, stuck_factor=2.0, stuck_min_sweeps=60,
                          stuck_max_dC=0.0):
        r"""
        Run the forward CTMRG loop until the corner spectra stop changing
        (``corner_tol``) or ``max_sweeps`` is reached.

        **Early no-fixed-point detection** (``stuck_block > 0``).
        A CTM solve that will never converge is not distinguishable from a slow
        one by ``|delta_C|`` alone: on marginal states ``|delta_C|`` oscillates over a
        decade sweep-to-sweep, so the raw running minimum is pinned by lucky
        outliers. What DOES separate them is the running minimum over BLOCKS of
        sweeps: a converging solve drives it down geometrically, a stuck one
        leaves it flat (or rising).

        The rule: after ``stuck_min_sweeps``, at the end of every block of
        ``stuck_block`` sweeps, the block minimum must have improved by at least
        a factor ``stuck_factor`` relative to ``stuck_window`` blocks earlier.
        If it has not, the solve is declared non-convergent and the loop stops,
        leaving ``converged=False`` -- which the caller turns into
        ``NoFixedPointError``, and the optimizer's existing handler recovers by
        perturbing the state. ``stuck_block=0`` disables the check entirely.

        Parameters
        ----------
        env: yastn.tn.fpeps.EnvCTM
            Current environment to converge.

        opts: CTMOpts
            Options driving the forward convergence, i.e. the ``fwd`` field of the
            resolved :class:`yastn.tn.fpeps.envs.FixedPointOpts`. Its ``corner_tol``
            (or ``conv_check``, when given) is the convergence test applied here, and
            its ``max_sweeps`` bounds the loop.

        devices: list[str] | None
            Device list for the CTM step. With one device everything runs serially.

        stuck_block: int
            Number of sweeps per block for the stuck-block check. 0 disables the check.

        stuck_window: int
            Number of blocks to look back for the stuck-block check.

        stuck_factor: float
            Minimum improvement factor for the stuck-block check.

        stuck_min_sweeps: int
            Minimum number of sweeps before the stuck-block check is applied.

        stuck_max_dC: float
            If > 0, stagnation only counts while the block minimum is ABOVE this value: a solve already
            below it is nearly converged and runs on to ``corner_tol`` or ``max_sweeps``. This keeps
            slowly but steadily converging solves near ``corner_tol`` from being stopped, while
            solves that stall far from convergence are still caught. 0 (default) keeps the ungated
            rule.

        Returns
        -------
        env: yastn.tn.fpeps.EnvCTM
            The converged environment.

        converged: bool
            Whether the convergence test was met. ``False`` also when the stuck-block
            check stopped the loop; the caller turns this into ``NoFixedPointError``.

        conv_history: list
            Per-sweep ``CTMRG_out`` records of the forward loop.

        t_ctm: float
            Seconds spent in the CTM sweeps.

        t_check: float
            Seconds spent in the convergence test.
        """
        t_ctm, t_check = 0.0, 0.0
        converged, conv_history, max_dsv = False, [], None
        blk_mins, blk_count = [], 0
        check = opts.conv_check if opts.conv_check is not None else opts.corner_tol
        if devices is None:
            devices = [env.config.default_device]
        if len(devices) == 1:
            ctm_itr = env.ctmrg_(opts=replace(opts, corner_tol=None, conv_check=None,
                                              iterator_step=1))
        else:
            # Use AD module's persistent-pool generator for the multi-device
            # forward convergence loop. Saves the spawn-per-call cost of
            # a fresh worker pool across many fp_ctmrg invocations.
            # Forward settings -- method, moves, use_qr -- come from the caller
            # here, as on every other path.
            from ._env_ctm_dist_mp_AD import iterate_AD_
            ctm_itr = iterate_AD_(env, opts=opts, devices=devices)

        sweep = 0
        prev_sectors = None
        stuck = False
        for sweep in range(opts.max_sweeps):
            t0 = time.perf_counter()
            itr_out= next(ctm_itr)
            t1 = time.perf_counter()
            t_ctm += t1-t0

            t2 = time.perf_counter()
            converged, max_dsv, conv_history = env.ctm_conv_corner_spec(conv_history, check)
            t_check += time.perf_counter()-t2

            # Charge-sector structure of the environment legs.
            env_dims = env._corner_sector_dims() if opts.log_sectors else None
            if env_dims is not None and env_dims != prev_sectors:
                log.log(logging.INFO, f"CTM SECTORS iter {len(conv_history)} {env_dims}")
                prev_sectors = env_dims
            if opts.verbosity > 2:
                extra = (f" env_dims {[sum(d for _, d in lg) for lg in env_dims]}"
                         if env_dims is not None else "")
                log.log(logging.INFO, f"CTM iter {len(conv_history)} |delta_C| {max_dsv} max_de {itr_out.max_de}{extra} t {t1-t0} [s]")

            if converged:
                break

            # Early no-fixed-point detection (see docstring). max_dsv is NaN on
            # the first sweep (no history to diff against) -- skip it so it
            # cannot poison a block minimum.
            if stuck_block and max_dsv == max_dsv:
                if blk_count % stuck_block == 0:
                    blk_mins.append(max_dsv)
                else:
                    blk_mins[-1] = min(blk_mins[-1], max_dsv)
                blk_count += 1
                if (blk_count % stuck_block == 0 and len(blk_mins) > stuck_window
                        and len(conv_history) >= stuck_min_sweeps):
                    ref = blk_mins[-1 - stuck_window]
                    if blk_mins[-1] > ref / stuck_factor and blk_mins[-1] > stuck_max_dC:
                        log.log(logging.INFO,
                                f"CTM STUCK: block-min |delta_C| {blk_mins[-1]:.3e} vs "
                                f"{ref:.3e} {stuck_window * stuck_block} sweeps earlier "
                                f"(< {stuck_factor}x improvement) at sweep {len(conv_history)}; "
                                f"declaring no fixed point.")
                        converged, stuck = False, True
                        break

        # The history holds the corner spectra unless a callable conv_check replaced the
        # corner-spectrum test.
        last = conv_history[-1] if conv_history and isinstance(conv_history[-1], dict) else None
        corner_sv = last if last is not None else env.calculate_corner_svd()
        max_dsv = last['max_dsv'] if last is not None else max_dsv
        info = dict(sweeps=sweep+1 if opts.max_sweeps > 0 else 0, max_sweeps=opts.max_sweeps,
                    t_ctm=t_ctm, t_check=t_check, max_dsv=float('nan') if max_dsv is None else max_dsv,
                    corner_tol=opts.corner_tol, stuck=stuck, corner_spectra=corner_spectra_summary(corner_sv))
        FixedPoint.ctm_info = info
        log.info(f"CTM: convergence: {converged}, sweeps {info['sweeps']}/{opts.max_sweeps}, t_ctm {t_ctm} [s], t_check {t_check} [s],"
                +f" max_dsv {info['max_dsv']:.1e} {'<' if converged else '>'} tol {opts.corner_tol}\n"
                +f"max_de {itr_out.max_de} max_si_error {env.max_si_error()} history {[r['max_dsv'] for r in conv_history if isinstance(r, dict)]}.\n"
                +info['corner_spectra'])

        return env, converged, conv_history, t_ctm, t_check

    @staticmethod
    def forward(ctx, env: EnvCTM, opts: FixedPointOpts, *state_params):
        r"""
        Converge the environment for the given state using CTMRG. The gauge transformation guaranteeing
        element-wise convergence is found in the backward (see ``_step_gauge``).

        Parameters
        ----------
        env: yastn.tn.fpeps.EnvCTM
            Current environment to converge.

        opts: FixedPointOpts
            Resolved options. ``opts.fwd`` drives the forward convergence;
            ``opts.fp`` -- which inherits from ``opts.fwd`` -- drives the
            gauge-fixing step and, through its ``max_sweeps`` / ``corner_tol``,
            the Neumann backward loop.

        state_params: Sequence[torch.Tensor]
            Tensors of the underlying Peps state.

        Returns
        -------
        env_converged: yastn.tn.fpeps.EnvCTM
            The converged environment.

        env_t_meta: Sequence
            Metadata needed to rebuild the environment tensors.

        env_slices: Sequence[slice]
            Slices locating each environment tensor within ``env_1d``.

        env_1d: torch.Tensor
            The environment data as one flat tensor, the output autograd tracks.
        """

        # Pin main-process current CUDA device to where the ENV TENSORS live
        # (env.config.default_device), NOT devices[0]. The MP workers each set
        # their own current device; the main process also runs CUDA ops here
        # (gauge-fixing fp CTM step, etc.), and tapp_torch (torch_cutensor backend)
        # launches kernels on the current device -- a mismatch causes "illegal
        # memory access". When the main/home device is decoupled from the CTM
        # worker pool (e.g. env on cuda:0, workers on cuda:1-3), devices[0] is
        # NOT the env device, so we must pin to the env's own device. When they
        # coincide (default) this is identical to the old devices[0] pin.
        # An unindexed "cuda" already refers to the current device.
        env_device = torch.device(env.config.default_device)
        if env_device.type == "cuda" and env_device.index is not None:
            torch.cuda.set_device(env_device)

        # 1. Converge the environment using CTMRG
        devices = list(opts.devices) if opts.devices else None
        ctm_env_out, converged, *FixedPoint.ctm_log, FixedPoint.t_ctm, FixedPoint.t_check = FixedPoint.get_converged_env(
            env, opts.fwd, devices=devices, **opts.stuck_kwargs,
        )
        if not converged:
            # get_converged_env has logged the progress and the corner spectra; the message
            # carries the progress to the caller's handlers, ctm_info all of it
            info = FixedPoint.ctm_info
            err = NoFixedPointError(code=1, message="No fixed point found: CTM forward does not converge!"
                                    + (" Stopped by the stuck-block check." if info['stuck'] else "")
                                    + f" sweeps {info['sweeps']}/{info['max_sweeps']}, t_ctm {info['t_ctm']:.1f} [s],"
                                    + f" max_dsv {info['max_dsv']:.1e} > tol {info['corner_tol']}")
            err.ctm_info = info
            raise err

        # The gauge under which the environment converges element-wise is solved in the backward, from the
        # same evaluation of the CTM step that the backward linearises (see _step_gauge).
        ctx.verbosity = opts.verbosity
        env_converged = ctm_env_out.copy()

        # Keep the X/Y basis errors of the converged environment: serialization resets these
        # per-update diagnostics. The backward reports those of the pairs its CTM step uses.
        ctx.si_errors_all = {key: state.error for key, state in ctm_env_out._si_age.items()}
        ctx.si_errors = {}

        env_dict = env_converged.to_dict(level=0)
        env_data, env_meta = split_data_and_meta(env_dict)
        ctx.save_for_backward(*env_data)
        ctx.env_meta = env_meta
        ctx.opts = opts

        # Distributed workers retain their own allocator caches. Release them
        # after the forward to prepare space for the energy evaluation. Serial
        # zero/one-device execution creates no CTM worker pool.
        if opts.devices and len(opts.devices) >= 2:
            try:
                from ._env_ctm_dist_mp_AD import release_pool_cache
                release_pool_cache()
            except Exception:
                pass

        # Note: one of the ouput of forward must be torch tensor to trigger backward
        env_t_data, env_t_meta = split_data_and_meta(env_dict['env'])
        env_1d, env_slices = _concat_data(env_t_data)
        return env_converged, env_t_meta, env_slices, env_1d

    @staticmethod
    def backward(ctx, none0, none1, none2, *grad_env):
        t0_backward = time.perf_counter()
        verbosity = ctx.verbosity
        grads = grad_env

        env_data = ctx.saved_tensors
        env_dict = combine_data_and_meta(env_data, ctx.env_meta)
        gauge_dict = dict(env_dict)  # fixed_point_iter overwrites env_dict's 'env' and 'psi' entries
        si_age_in = {(tuple(x['index']) if isinstance(x['index'], list) else x['index'], x['pair']): x['age']
                     for x in env_dict.get('si_age', ())}

        _env_data, _env_meta = split_data_and_meta(env_dict['env'])
        _env_ts, _env_slices = _concat_data(_env_data)
        _psi_data, _psi_meta = split_data_and_meta(env_dict['psi'])

        prev_grad_tmp = None

        if ctx.opts.project_env_gauge and grads[0] is not None:
            # A loss evaluated in finite precision is env-gauge invariant only up to that precision, and
            # the gauge component of g can set a floor for the GMRES residual. Remove it; exactly
            # invariant losses lose nothing.
            _t = time.perf_counter()
            _gt = EnvGaugeTangent(EnvCTM.from_dict(combine_data_and_meta(
                tuple(t.detach() for t in env_data), ctx.env_meta)))
            _w, _info = _gt.project(_gt.to_r(grads[0].detach()))
            grads = (_gt._from_r(_w).reshape(grads[0].shape),) + tuple(grads[1:])
            log.info(f"Fixed_pt: project_env_gauge removed fraction {_info['removed']:.3e} of |g| "
                     f"(CGLS {_info['iters']} iterations, optimality |L^T w|/(|L||w|) {_info['optimality']:.3e}, "
                     f"{time.perf_counter() - _t:.2f} [s])")
            del _gt

        backward_opts = ctx.opts
        if ctx.opts.fp.si_enabled and ctx.opts.fp.opts_si.skip_SI_update:
            si_opts = ctx.opts.fp.opts_si
            # X/Y are constants in this VJP, so neither power iterations nor
            # sector redistribution may adjust their subspaces. Derive local
            # options even when saved errors are unavailable or unconverged.
            backward_opts = replace(ctx.opts, fp=replace(
                ctx.opts.fp, opts_si=replace(
                    si_opts, niter=0, redistribute_sectors=False)))

        # An explicit device selection uses regular autograd for the fixed-point
        # linearization. In particular, devices=['cuda:0'] is the single-device
        # torch_cutensor workaround: CTM computation remains serial, while
        # torch.autograd.grad avoids applying torch.func.vjp to custom operators
        # registered through torch.library.register_autograd. With two or more
        # devices, ordinary tensors are also required because worker processes
        # cannot pickle functorch TensorWrappers. The gauge-fixing step also
        # needs regular autograd when it runs on the slice pool (slice_devices;
        # its autograd Function is rejected by torch.func), and so does a
        # checkpointed step (torch.func does not run torch checkpoints).
        # Otherwise retain the serial torch.func.vjp path. retain_graph=True lets
        # regular autograd reuse the captured graph across the Neumann iterations.
        fp = ctx.opts.fp
        _use_autograd_grad = bool(ctx.opts.devices or fp.slice_devices or fp.checkpoint_move
                                  or fp.halves_checkpoint or fp.absorb_checkpoint)
        if fp.checkpoint_move == 'reentrant':
            # A reentrant checkpoint does not support torch.autograd.grad; the non-reentrant one
            # recomputes the same move and keeps the same tensors.
            backward_opts = replace(backward_opts, fp=replace(backward_opts.fp, checkpoint_move='nonreentrant'))
        _use_distributed = bool(
            ctx.opts.devices and len(ctx.opts.devices) >= 2)

        # GMRES needs only the env part J^T x of its Krylov and residual products; the site part
        # (df/dA)^T x is needed once, at the solution. It therefore linearises the step with the site
        # tensors held constant: autograd (custom operators and the slice pool included) then skips every
        # site-tensor branch, whose need for a gradient is fixed when the graph is recorded. After the
        # solve the step is evaluated once more, the other way round (site tensors differentiable, env
        # constant), for the site VJP (df/dA)^T x at the solution: J^T x is not needed there, and the
        # env-constant graph skips every env branch, so it is about as large as the env-only one. On the
        # distributed path the CTM workers (and their slice pools) receive which inputs require grad and
        # record the others as constants. Neumann needs both parts every step.
        env_only = ctx.opts.backward_solver == 'gmres'

        def _gauge_of(out_raw, reuse):
            """Gauge map of the step output ``out_raw`` and its distance from the fixed point. ``reuse``:
            (map, distance) of an earlier evaluation, kept unless it misses this evaluation by more than
            twice that distance; the gauge is then solved from this evaluation (the gauge-fixed step is the
            same map, so a solution of the linear system stays valid)."""
            if reuse is not None:
                gauge_fix, res0 = reuse
                with torch.no_grad():
                    fix_res = float((gauge_fix(out_raw.detach()) - _env_ts).norm() / _env_ts.norm())
                if fix_res <= 2 * res0 + 1e-12:
                    return gauge_fix, fix_res
                log.warning(f"Fixed_pt: the re-evaluated step misses the fixed point by {fix_res:.3e} in the gauge "
                            f"of the first evaluation ({res0:.3e}); solving its gauge again.")
            return _step_gauge(out_raw, _env_ts, gauge_dict, _env_meta, _env_slices, gauge=ctx.opts.gauge)

        def _linearise(env_grad, psi_grad, reuse=None, step_opts=None):
            """One gauge-fixed CTM step at the fixed point under autograd. Returns its VJP
            x -> ((J^T x,), (df/dA)^T x), whose env part is None without ``env_grad`` (env constant) and
            site part None without ``psi_grad`` (site tensors constant), the gauge map (see ``_gauge_of``)
            and the relative distance of the gauge-fixed output from the fixed point. ``step_opts`` replaces
            ``backward_opts`` for this evaluation."""
            step_opts = step_opts or backward_opts
            with torch.enable_grad():
                if _use_autograd_grad:
                    env_g = _env_ts.detach().requires_grad_(env_grad)
                    psi_g = tuple(p.detach().requires_grad_(psi_grad) for p in _psi_data)
                    out_raw = FixedPoint.fixed_point_iter(
                        None, None, step_opts, env_dict,
                        _env_meta, _env_slices, _psi_meta, env_g, psi_g)[0]
                elif env_grad and psi_grad:
                    (out_raw,), f_vjp = torch.func.vjp(lambda x, y: FixedPoint.fixed_point_iter(None, None, step_opts, env_dict, _env_meta, _env_slices, _psi_meta, x, y), _env_ts, _psi_data)
                elif psi_grad:
                    env_c = _env_ts.detach()
                    (out_raw,), f_vjp = torch.func.vjp(lambda y: FixedPoint.fixed_point_iter(None, None, step_opts, env_dict, _env_meta, _env_slices, _psi_meta, env_c, y), _psi_data)
                else:
                    psi_c = tuple(p.detach() for p in _psi_data)
                    (out_raw,), f_vjp = torch.func.vjp(lambda x: FixedPoint.fixed_point_iter(None, None, step_opts, env_dict, _env_meta, _env_slices, _psi_meta, x, psi_c), _env_ts)
                if _layout(FixedPoint.step_env_meta) != _layout(_env_meta):
                    raise NoFixedPointError(code=1, message="No fixed point found: the symmetry sectors (block "
                                                            "structure) of the environment change in the fixed-point CTM step!")
                gauge_fix, fix_res = _gauge_of(out_raw, reuse)
                if _use_autograd_grad:
                    out_t = gauge_fix(out_raw)
                    leaves = ((env_g,) if env_grad else ()) + (psi_g if psi_grad else ())

                    def vjp(x):
                        # BOTH VJPs from ONE traversal of the shared graph: the
                        # env-space (df/dC)^T g that advances the Neumann series,
                        # and the A-space (df/dA)^T g that accumulates the answer.
                        # autograd.grad takes a tuple of inputs and backprops once,
                        # scattering into every requested leaf; asking for the two
                        # leaf sets separately walks the same CTM-step graph twice.
                        g, = x
                        res = torch.autograd.grad(
                            out_t, leaves, grad_outputs=g, retain_graph=True, allow_unused=True)
                        dC = (res[0] if res[0] is not None else torch.zeros_like(env_g)) if env_grad else None
                        dA = tuple(r if r is not None else torch.zeros_like(t)
                                   for r, t in zip(res[int(env_grad):], psi_g)) if psi_grad else None
                        return (dC,), dA
                else:
                    _, gauge_fix_vjp = torch.func.vjp(gauge_fix, out_raw.detach())  # linear: sigma and phases are constants

                    def vjp(x):
                        outs = f_vjp(gauge_fix_vjp(x[0]))
                        return (outs[0] if env_grad else None,), (outs[-1] if psi_grad else None)
            # The step evaluation leaves main's allocator cache on the pool GPUs (projector pairs, SVD blocks);
            # return it so the slice workers' VJPs can use that memory.
            if ctx.opts.fp.slice_devices and torch.cuda.is_available():
                torch.cuda.empty_cache()
            return vjp, gauge_fix, fix_res

        def _release_caches():
            # The CTM worker pool (distributed path) and the slice workers hold this backward's peak in
            # their allocator caches, and slice workers may keep forward graphs for its repeated VJPs;
            # none is reused after it. Return that memory, so that the next forward (CTM convergence and
            # the loss, in other processes sharing these GPUs) does not run out of it.
            try:
                if _use_distributed:
                    from ._env_ctm_dist_mp_AD import release_pool_cache
                    release_pool_cache()
                if ctx.opts.fp.slice_devices:
                    from ....tensor._oe_blocksparse_mp import release_slice_pool_cache
                    release_slice_pool_cache()
            except Exception as e:  # do not mask an error of the backward
                log.warning(f"Fixed_pt: releasing the worker caches failed: {e!r}")

        def _gmres_solve(g0):
            """x with (1 - J^T) x = g0, by restarted GMRES on the REAL view of g0 (the CTM step is not
            holomorphic, so x -> J^T x is only R-linear), with the env-only VJPs of ``dfdCA_vjp``.
            Returns x (shaped as g0), the number of VJPs, the relative residual, the VJP time and whether
            the solve stopped on stagnation.

            After each cycle the true residual |b - A x| (one extra VJP) is logged next to the Arnoldi
            estimate of the cycle; see ``_gmres_cycle_verdict`` for a cycle that ends above the residual
            it started from."""
            cplx, shape = g0.is_complex(), g0.shape

            def to_r(v):
                return (torch.view_as_real(v) if cplx else v).reshape(-1)

            def from_r(v):
                v = v.reshape(tuple(shape) + ((2,) if cplx else ()))
                return torch.view_as_complex(v.contiguous()) if cplx else v

            t_vjp = [0.0]

            def apply_A(xr):
                _t = time.perf_counter()
                (jt,), _ = dfdCA_vjp((from_r(xr),))
                t_vjp[0] += time.perf_counter() - _t
                return xr - to_r(jt)

            tol, m, maxit = ctx.opts.gmres_tol, ctx.opts.gmres_restart, ctx.opts.gmres_max_iter
            b = to_r(g0).detach().clone()
            # GMRES vectors (Krylov basis, b, r, x) on gmres_basis_device (e.g. host memory): only the
            # vector entering a VJP and the VJP result live on the device of g0
            bdev, gdev = ctx.opts.gmres_basis_device, b.device
            store = (lambda v: v.to(bdev)) if bdev else (lambda v: v)
            load = (lambda v: v.to(gdev)) if bdev else (lambda v: v)
            b = store(b)
            bnorm = float(b.norm())
            x = torch.zeros_like(b)
            r, n, relres, stagnated = b.clone(), 0, 1.0, False
            n_discarded = 0
            while n < maxit:
                beta = float(r.norm())
                relres = beta / bnorm
                if relres <= tol:
                    break
                V = [store(r / beta)]
                H = torch.zeros(m + 1, m, dtype=torch.float64)          # small: kept on CPU
                y = None
                for j in range(m):
                    w = apply_A(load(V[j])); n += 1
                    wnorm0 = float(w.norm())                             # column scale for the breakdown test
                    for i in range(j + 1):
                        vi = load(V[i])
                        H[i, j] = float(torch.dot(w, vi))
                        w = w - H[i, j].item() * vi
                    del vi
                    H[j + 1, j] = float(w.norm())
                    e1 = torch.zeros(j + 2, 1, dtype=torch.float64); e1[0, 0] = beta
                    y = torch.linalg.lstsq(H[:j + 2, :j + 1], e1).solution[:, 0]
                    relres = float((H[:j + 2, :j + 1] @ y - e1[:, 0]).norm()) / bnorm
                    if relres <= tol or n >= maxit or H[j + 1, j].item() <= 1e-14 * wnorm0:
                        break
                    V.append(store(w / H[j + 1, j].item()))
                est = relres                                             # Arnoldi estimate at the end of the cycle
                x_prev, r_prev = x, r
                x = x + sum(float(y[i]) * V[i] for i in range(len(y)))   # x and V on the same device
                r = b - store(apply_A(load(x))); n += 1                  # true residual after a cycle
                del V, w
                relres = float(r.norm()) / bnorm
                log.info(f"Fixed_pt: GMRES cycle {n} VJPs, relative residual {relres:.3e} (Arnoldi estimate "
                         f"{est:.3e}, |x|/|b| {float(x.norm()) / bnorm:.3e}, max|H| {float(H.abs().max()):.3e}, "
                         f"tol {tol:g})")
                verdict = _gmres_cycle_verdict(relres, beta / bnorm)
                if verdict == 'discard':
                    worse, x, r, relres = relres, x_prev, r_prev, beta / bnorm
                    n_discarded += 1
                    if n_discarded > 1:
                        raise NoFixedPointError(code=1, message=(
                            f"GMRES backward: a second cycle ended with a true residual {worse:.3e}, non-finite or "
                            f"above 10 x its start {relres:.3e} (Arnoldi estimate {est:.3e}); the VJPs do not act "
                            f"as one linear operator."))
                    if n >= maxit:
                        raise NoFixedPointError(code=1, message=(
                            f"GMRES backward: discarded a cycle with true residual {worse:.3e} "
                            f"but the VJP budget ({maxit}) is exhausted."))
                    log.warning(f"Fixed_pt: GMRES discarded a cycle: true residual {worse:.3e}, non-finite or above "
                                f"10 x its start {relres:.3e} (Arnoldi estimate {est:.3e}); repeating it once from "
                                f"the previous iterate.")
                    continue
                if verdict == 'restore':
                    log.warning(f"Fixed_pt: GMRES: true residual {relres:.3e} after the last cycle, above its "
                                f"start {beta / bnorm:.3e} (Arnoldi estimate {est:.3e}): the residual floor of "
                                f"this precision; returning the previous iterate as stagnated.")
                    x, r, relres, stagnated = x_prev, r_prev, beta / bnorm, True
                    break
                if relres <= tol:
                    break
                # Stagnation stop: a restart cycle that no longer buys a factor (1 - gmres_stagnation)
                # in the residual will not buy it later either (restarted GMRES on a floor).
                if ctx.opts.gmres_stagnation > 0 and relres > (1.0 - ctx.opts.gmres_stagnation) * beta / bnorm:
                    stagnated = True
                    log.warning(f"Fixed_pt: GMRES stagnated at relative residual {relres:.3e} after {n} VJPs "
                             f"(cycle improvement {1.0 - relres * bnorm / beta:.2%} < "
                             f"{ctx.opts.gmres_stagnation:.2%}); returning the current iterate.")
                    break
            return from_r(load(x)), n, relres, t_vjp[0], stagnated

        time0 = time.perf_counter()
        try:
            dfdCA_vjp, _gauge_fix, _fix_res0 = _linearise(True, not env_only)
            time1 = time.perf_counter()
            log.info(f"{type(ctx).__name__}.backward t_vjp {time1-time0} [s]" + (" (env-only graph)" if env_only else ""))

            if ctx.opts.fp.si_enabled and ctx.opts.fp.opts_si.skip_SI_update:
                # Pairs whose SI age the step advanced are the ones it used; report their errors from the forward.
                ctx.si_errors = {key: ctx.si_errors_all.get(key, float('inf'))
                                 for key, age in (FixedPoint.step_si_age or {}).items() if age > si_age_in.get(key, 0)}
                unconverged = [(key, error) for key, error in ctx.si_errors.items()
                               if not (math.isfinite(error) and error < si_opts.tol)]
                if unconverged:
                    errors = ", ".join(f"{key!r}: error={error!r}"
                                       for key, error in unconverged)
                    warnings.warn(
                        "fixed-point gradient step attempted with unconverged X,Y "
                        f"projectors (requested tolerance={si_opts.tol!r}; {errors}). "
                        "Cached X/Y subspaces remain frozen (niter=0, "
                        "redistribute_sectors=False).",
                        RuntimeWarning, stacklevel=2)

            solver = ctx.opts.backward_solver
            time0 = time.perf_counter()
            if solver == 'gmres':
                g0, = grads
                if float(g0.norm()) == 0.0:
                    dA, n_gmres = tuple(torch.zeros_like(p) for p in _psi_data), 0
                else:
                    x, n_gmres, res_gmres, t_vjp_gmres, stagnated = _gmres_solve(g0)
                    # Site gradient: one site VJP at the solution, from the step evaluated once more with
                    # differentiable site tensors and a constant env, in the gauge of the first evaluation.
                    _t = time.perf_counter()
                    dfdCA_vjp = None  # drops the env-only graph (and with it the CTM workers' saved graphs)
                    _release_caches()
                    # The site VJP runs once per backward: its step re-evaluation is checkpointed (halves and
                    # absorption recomputed in the backward, one slice at a time on the slice pool), which keeps
                    # it below the memory of the env-only products whose graphs are kept for reuse. torch.func
                    # (serial path) cannot run torch checkpoints.
                    site_opts = replace(backward_opts, fp=replace(
                        backward_opts.fp, halves_checkpoint=True, absorb_checkpoint=True)) if _use_autograd_grad else None
                    dfdCA_vjp, _, fix_res = _linearise(False, True, reuse=(_gauge_fix, _fix_res0), step_opts=site_opts)
                    t_reeval = time.perf_counter() - _t
                    log.info(f"Fixed_pt: GMRES: step re-evaluated with differentiable site tensors in {t_reeval:.2f} [s]; "
                             f"it reproduces the fixed point to {fix_res:.3e} (first evaluation {_fix_res0:.3e})")
                    _t = time.perf_counter()
                    _, dA = dfdCA_vjp((x,))
                    dt = time.perf_counter() - _t
                    t_vjp_gmres += dt
                    n_gmres += 1
                    log.info(f"Fixed_pt: GMRES: site VJP at the solution {dt:.2f} [s]")
                    t_gmres = time.perf_counter() - time0
                    log.info(f"Fixed_pt: GMRES backward {n_gmres} VJPs, relative residual {res_gmres:.3e} "
                             f"(tol {ctx.opts.gmres_tol:g}) in {t_gmres:.2f} [s]: VJPs {t_vjp_gmres:.2f} [s] "
                             f"({t_vjp_gmres / n_gmres:.3f} [s] each, the last one the site VJP), step re-evaluation "
                             f"{t_reeval:.2f} [s], GMRES overhead {t_gmres - t_vjp_gmres - t_reeval:.2f} [s]")
                    if res_gmres > ctx.opts.gmres_tol and not stagnated:
                        log.warning(f"Fixed_pt: GMRES did not reach tol {ctx.opts.gmres_tol:g} in "
                                    f"{ctx.opts.gmres_max_iter} VJPs (relative residual {res_gmres:.3e}).")
            else:
            # Neumann series for the implicit-function-theorem gradient. It
            # converges only when the spectral radius of df/dC is < 1; we monitor
            # the increment grad_diff = ||grad_tmp_k - grad_tmp_{k-1}|| of the
            # running A-space gradient estimate S.
            #
            # Track the smallest grad_diff seen and the estimate
            # that produced it; once grad_diff fails to improve for `patience`
            # consecutive steps the series is no longer contracting -> stop and
            # return that best estimate, not the diverged tail.
            # Budget and tolerance are the FP step's, carried over from the forward
            # by design: this loop reverses that CTM step.
            #
            # The answer is (df/dA)^T sum_k (df/dC)^(T k) v. Because (df/dA)^T is
            # LINEAR it commutes with the sum, so instead of accumulating the
            # series in env space and re-applying (df/dA)^T to the whole partial
            # sum every step (which was then thrown away -- it only fed grad_diff
            # -- and recomputed once more after the loop), accumulate S, the sum of
            # (df/dA)^T applied to each individual term. Both VJPs then act on the
            # SAME cotangent and come out of one dfdCA_vjp pass: N traversals
            # instead of 2N+1, and S is the answer, no final apply.
            #
            # Consequence to remember when comparing runs: S after step s equals
            # the old grad_tmp at step s-1, so the convergence test reads the same
            # sequence one index earlier and the recorded step count shifts by one.
                neumann_max_iter, neumann_tol = ctx.opts.fp.max_sweeps, ctx.opts.fp.corner_tol
                patience = ctx.opts.neumann_patience
                best_grad_diff = float('inf')
                best_S = None
                S = None
                stall = 0
                step, grad_diff, reason = -1, float('nan'), "budget exhausted"
                for step in range(neumann_max_iter):
                    _t = time.perf_counter()
                    nxt, dA_term = dfdCA_vjp(grads)
                    log.debug(f"Fixed_pt: Neumann VJP {step + 1} {time.perf_counter() - _t:.2f} [s]")
                    S = dA_term if S is None else tuple(a + b for a, b in zip(S, dA_term))
                    if best_S is None:
                        best_S = S
                    grads = nxt

                    grad_tmp = torch.cat(S)
                    if prev_grad_tmp is not None:
                        grad_diff = torch.norm(grad_tmp - prev_grad_tmp).item()
                        if verbosity > 2:
                            log.log(logging.INFO, f"Fixed_pt backward: step {step+1} full grad diff {grad_diff}")
                        if grad_diff < neumann_tol:
                            best_grad_diff, best_S = grad_diff, S
                            reason = "converged (|dS| < tol)"
                            break

                        if grad_diff < best_grad_diff:
                            best_grad_diff, best_S, stall = grad_diff, S, 0
                        else:
                            stall += 1
                            if stall >= patience:
                                reason = f"stalled ({patience} steps without improvement)"
                                break

                    prev_grad_tmp = grad_tmp

                dA = best_S
                # One summary for every exit. |dS| is the increment of the env-mediated part of the
                # gradient; |S| the norms of the returned estimate, i.e. the one with the best |dS|.
                S_best = torch.cat(best_S)
                log.info(f"Fixed_pt backward: {reason}, steps {step+1}/{neumann_max_iter},"
                         + f" last |dS| {grad_diff:.1e}, best |dS| {best_grad_diff:.1e}, tol {neumann_tol},"
                         + f" |S|_2 {S_best.norm().item():.2e}, |S|_inf {S_best.abs().max().item():.2e}")
            log.info(f"{type(ctx).__name__}.backward t_gradsum {time.perf_counter()-time0:.1f} [s], "
                     + (f"GMRES {n_gmres} VJPs" if solver == "gmres" else f"steps {step+1}")
                     + f", t {time.perf_counter()-t0_backward:.1f} [s]")
        finally:
            dfdCA_vjp = None
            _release_caches()

        # one grad per forward input: (env, opts, *state_params)
        return None, None, *dA
