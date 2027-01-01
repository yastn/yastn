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
"""Support of numpy as a data structure used by yastn."""
from functools import reduce
import warnings
import numpy as np
import scipy.linalg
import scipy.sparse.linalg


# non-deterministic initialization of random number generator
rng = {'rng': np.random.default_rng(None)}  # initialize random number generator
BACKEND_ID = "np"
DTYPE = {'float32': np.float32,
         'float64': np.float64,
         'complex64': np.complex64,
         'complex128': np.complex128,
         'int32': np.int32,
         'int64': np.int64,
         'bool': bool}


def cuda_is_available():
    return False


def get_dtype(t):
    return t.dtype


def get_yastn_dtype(t):
    return t.dtype.name


def is_complex(x):
    return np.iscomplexobj(x)


def get_device(x):
    return 'cpu'


def is_cpu_device(device) -> bool:
    """ NumPy arrays live on the host; unset/cpu device counts as CPU. """
    return not device or 'cpu' in str(device).lower()


def random_seed(seed):
    rng['rng'] = np.random.default_rng(seed)


def grad(x):  # pragma: no cover
    warnings.warn("backend_np does not support automatic differentiation.", Warning)
    return None


###################################
#     single tensor operations    #
###################################


def detach(x):  # pragma: no cover
    return x


def detach_(x):  # pragma: no cover
    return x


def clone(x):
    return x.copy()


def copy(x):
    return x.copy()


def to_numpy(x):
    return x if isinstance(x, (int, float, complex)) else x.copy()


def get_shape(x):
    return x.shape


def get_size(x):
    return x.size


def get_strides(x):
    return x.strides


def is_contiguous(x):
    return x.flags.c_contiguous


def diag_create(x, p=0):
    return np.diag(x, k=p)


def diag_get(x):
    return np.diag(x).copy()


def real(x):
    return np.real(x)


def imag(x):
    return np.imag(x)


def max_abs(x):
    return np.abs(x).max() if x.size > 0 else 0


def norm_matrix(x):
    return np.linalg.norm(x)


def delete(x, sl):
    return np.delete(x, slice(*sl))


def insert(x, start, values):
    return np.insert(x, start, values)


def expm(x):
    # double precision, as scipy.linalg.expm may never finish for a float32 matrix with a large norm
    # complex, as for a real matrix with a norm above 1, scipy.linalg.expm has rounding errors larger by an order of magnitude
    F = scipy.linalg.expm(x.astype(np.complex128))
    return (F if np.iscomplexobj(x) else F.real).astype(x.dtype)


def permute_dims(x, old_shape, axes):
    return np.transpose(x.reshape(old_shape), axes)


#########################
#    output numbers     #
#########################


def first_element(x):
    return x.ravel()[0]


def item(x):
    return x.item()


def sum_elements(data):
    """ sum of all elements of all tensors in A """
    return data.sum().reshape(1)


def norm(data, p):
    """ 'fro' for Frobenius; 'inf' for max(abs(A)) """
    if p == 'fro':
        return np.linalg.norm(data)
    return np.abs(data).max() if len(data) > 0 else np.float64(0.)


def entropy(data, alpha, tol):
    """ von Neuman or Renyi entropy from data describing probability distribution."""
    data = real(data)  # probabilities are real; dtype might be complex, e.g., for spectrum from eig
    Snorm = np.sum(data)
    if Snorm > 0:
        data = data / Snorm
        data = data[data > tol]
        if alpha == 1:
            return -1 * np.sum(data * np.log2(data))
        return np.log2(np.sum(data ** alpha)) / (1 - alpha)
    return 0.


##########################
#     setting values     #
##########################


def zeros(D, dtype='float64', **kwargs):
    return np.zeros(D, dtype=DTYPE[dtype])


def ones(D, dtype='float64', **kwargs):
    return np.ones(D, dtype=DTYPE[dtype])


def rand(D, dtype='float64', distribution=(0, 1), **kwargs):
    if dtype == 'bool':
        return rng['rng'].random(D) > 0.5
    if distribution == 'normal' and ('float' in dtype or 'bool' in dtype):
        out = rng['rng'].normal(size=D)
    elif distribution == 'normal' and 'complex' in dtype:
        out = (rng['rng'].normal(size=D) + 1j * rng['rng'].normal(size=D)) / (2. ** 0.5)
    elif ('float' in dtype or 'bool' in dtype):  # uniform distribution
        out = rng['rng'].random(D)
        if distribution != (0, 1):
            out = (distribution[1] - distribution[0]) * out + distribution[0]
    else:  # dtype == 'complex128':
        out = rng['rng'].random(D) + 1j * rng['rng'].random(D)
        if distribution != (0, 1):
            out = (distribution[1] - distribution[0]) * out + distribution[0] * (1 + 1j)
    return out.astype(dtype=DTYPE[dtype])


def randint(low, high):
    return rng['rng'].integers(low, high)


def to_tensor(val, Ds=None, dtype='float64', **kwargs):
    T = np.array(val, dtype=DTYPE[dtype])
    return T if Ds is None else T.reshape(Ds)


def to_mask(val):
    return val.nonzero()[0].ravel()


def square_matrix_from_dict(H, D=None, **kwargs):
    dtype = reduce(np.promote_types, (a.dtype for a in H.values()))
    T = np.zeros((D, D), dtype=dtype)
    for (i, j), v in H.items():
        if i < D and j < D:
            T[i, j] = v
    return T


def requires_grad_(data, requires_grad=True):  # pragma: no cover
    pass


def requires_grad(data):  # pragma: no cover
    return False


def move_to(data, dtype, **kwargs):
    return data.astype(dtype=DTYPE[dtype]) if dtype in DTYPE else data


def conj(data):
    return data.conj()


def trace(data, order, meta, Dsize):
    newdata = np.zeros(Dsize, dtype=data.dtype)
    for (sln, slo, Do, Drsh) in meta:
        newdata[sln] += np.trace(data[slo].reshape(Do).transpose(order).reshape(Drsh))
    return newdata


def rsqrt(data, cutoff=0):
    res = np.zeros_like(data)
    ind = np.abs(data) > cutoff
    res[ind] = 1. / np.sqrt(data[ind])
    return res


def reciprocal(data, cutoff=0):
    res = np.zeros_like(data)
    ind = np.abs(data) > cutoff
    res[ind] = 1. / data[ind]
    return res


def exp(data, step):
    return np.exp(step * data)


def sqrt(data):
    return np.sqrt(data)


def absolute(data):
    return np.abs(data)


def bitwise_not(data):
    return np.bitwise_not(data)


def clip(data, a_min=None, a_max=None):
    return np.clip(data, a_min, a_max)

##############################################################
#   low-level integer/index array primitives (numpy-aligned) #
#   backend-agnostic building blocks for the GPU meta path   #
##############################################################


def unique(x, return_inverse=False, return_counts=False):
    return np.unique(x, return_inverse=return_inverse, return_counts=return_counts)


def searchsorted(a, v):
    return np.searchsorted(a, v)


def isin(a, b):
    return np.isin(a, b)


def nonzero(x):
    """ numpy-aligned: tuple of index arrays, one per dimension. """
    return np.nonzero(x)


def cumsum(x, axis=0):
    return np.cumsum(x, axis=axis)


def concatenate(seq, axis=0):
    return np.concatenate(tuple(seq), axis=axis)


def repeat(x, repeats):
    return np.repeat(x, repeats)


def where(condition, x, y):
    return np.where(condition, x, y)


def zeros_like(x):
    return np.zeros_like(x)


def full_like(x, fill_value):
    return np.full_like(x, fill_value)


def arange(*args, device='cpu'):
    return np.arange(*args)


def safe_svd(a):
    try:
        U, S, V = scipy.linalg.svd(a, full_matrices=False)  # , lapack_driver='gesdd'
    except scipy.linalg.LinAlgError:  # pragma: no cover
        U, S, V = scipy.linalg.svd(a, full_matrices=False, lapack_driver='gesvd')
    return U, S, V


def svd_lowrank(data, meta, sizes, **kwargs):
    return svds_scipy(data, meta, sizes, None, 'arpack', **kwargs)


def nonzero_blocks(data, slcs):
    """ Per-slice flags: whether data[slice] has any nonzero element. """
    return tuple(bool(data[slice(*sl)].any()) for sl in slcs)


def dtype_to_complex(data):
    """ type promotion to complex. """
    tmp = 1j * np.array(1, dtype=data.dtype)
    return tmp.dtype


def svds_scipy(data, meta, sizes, thresh=None, solver='arpack', **kwargs):
    real_dtype = data.real.dtype if np.iscomplexobj(data) else data.dtype
    Udata = np.empty((sizes[0],), dtype=data.dtype)
    Sdata = np.empty((sizes[1],), dtype=real_dtype)
    Vdata = np.empty((sizes[2],), dtype=data.dtype)
    for (sl, D, slU, DU, slS, slV, DV) in meta:
        k = slS.stop - slS.start
        # Is block too small for iterative svd ?
        # Without thresh, use heuristic estimate when performing dense svd should be faster.
        use_partial = D[0] * D[1] > 5000 if thresh is None else min(D) * thresh >= k
        if use_partial and k < min(D) - 1:  # arpack requires k < ncv < min(D)
            if solver == 'arpack':
                try:
                    U, S, V = scipy.sparse.linalg.svds(data[sl].reshape(D), k=k, ncv=min(5 * k, min(D) - 1),
                                                    which='LM', maxiter=20 * min(D), solver='arpack')
                except scipy.sparse.linalg.ArpackError:
                    U, S, V = scipy.sparse.linalg.svds(data[sl].reshape(D), k=k,
                                                    which='LM', maxiter=20 * k, solver='propack')
            if solver == 'propack':
                U, S, V = scipy.sparse.linalg.svds(data[sl].reshape(D), k=k,
                                                    which='LM', maxiter=20 * k, solver='propack')
            ord = np.argsort(-S)
            U, S, V = U[:, ord], S[ord], V[ord, :]
        else:
            U, S, V = safe_svd(data[sl].reshape(D))
        Udata[slU].reshape(DU)[:] = U[:, :k]
        Sdata[slS] = S[:k]
        Vdata[slV].reshape(DV)[:] = V[:k, :]
    return Udata, Sdata, Vdata


def svd(data, meta=None, sizes=None, **kwargs):
    if meta is None:  # a single dense matrix; reduced SVD
        return safe_svd(data)
    real_dtype = data.real.dtype if np.iscomplexobj(data) else data.dtype
    Udata = np.empty((sizes[0],), dtype=data.dtype)
    Sdata = np.empty((sizes[1],), dtype=real_dtype)
    Vdata = np.empty((sizes[2],), dtype=data.dtype)
    for slo, Do, slU, DU, slS, slV, DV in meta:
        U, S, V = safe_svd(data[slo].reshape(Do))
        Udata[slU].reshape(DU)[:] = U
        Sdata[slS] = S
        Vdata[slV].reshape(DV)[:] = V
    return Udata, Sdata, Vdata


def eig_lowrank(data, meta, sizes, **kwargs):
    which = kwargs.get('which', 'LM')
    dtype = dtype_to_complex(data)
    Udata = np.empty((sizes[0],), dtype=dtype)
    Sdata = np.empty((sizes[1],), dtype=dtype)
    Vdata = np.empty((sizes[2],), dtype=dtype)
    for (sl, D, slU, DU, slS, slV, DV) in meta:
        k = slS.stop - slS.start
        if k < min(D) - 1 and D[0] * D[1] > 5000:
            # the second condition is heuristic estimate when performing dense eig should be faster.
            try:
                S, U = scipy.sparse.linalg.eigs(data[sl].reshape(D), k=k, M=None, sigma=None,
                    which=which, v0=None, ncv=None, maxiter=None, tol=0, return_eigenvectors=True, Minv=None, OPinv=None, OPpart=None)
            except scipy.sparse.linalg.ArpackError as e:
                raise e
        else:
            S, V, U = scipy.linalg.eig(data[sl].reshape(D), left=True, right=True)
        Udata[slU].reshape(DU)[:] = U[:, :k]
        Sdata[slS] = S[:k]
        Vdata[slV].reshape(DV)[:] = V[:k, :]
    return Udata, Sdata, Vdata


def eig(data, meta=None, sizes=(1, 1), biorth_tol=None, **kwargs):
    if meta is None:
        return np.linalg.eig(data)  # S, U
    dtype = dtype_to_complex(data)  # Assume worst case ?
    eps = np.finfo(data.dtype).eps
    Udata = np.empty((sizes[0],), dtype=dtype)
    Sdata = np.empty((sizes[1],), dtype=dtype)
    Vdata = np.empty((sizes[2],), dtype=dtype)
    for slo, Do, slU, DU, slS, slV, DV in meta:
        M = data[slo].reshape(Do)
        S, U = scipy.linalg.eig(M)
        #
        # Columns of U are normalized right eigenvectors, M @ U = U * S; in general, they are not orthogonal.
        # Rows of V are left eigenvectors, V @ M = S * V, fixed by biorthogonality V @ U = I, i.e., V = U^{-1}.
        # Left eigenvectors provided by LAPACK are not used: for a repeated eigenvalue they are not biorthogonal to U.
        Id = np.eye(len(S), dtype=U.dtype)
        try:
            V = np.linalg.solve(U.conj().T, Id).conj().T
        except np.linalg.LinAlgError as e:
            raise ValueError("eig: could not find a full set of linearly independent eigenvectors.") from e

        err = np.max(np.abs(V @ U - Id))
        if err > 8 * eps:
            # V <- V + (I - V @ U) @ V; two matmuls, error is squared so a single step suffices (Newton-Schulz refinement)
            V = V + (Id - V @ U) @ V
            err = np.max(np.abs(V @ U - Id))

        # U is close to singular for a matrix without a full set of eigenvectors (defective, or numerically close to it);
        # sometimes also for a repeated eigenvalue of a diagonalizable matrix, e.g., 4x4 matrix of ones.
        # Then V @ U or U @ S @ V, or both, are wrong. Condition is negated to catch also nan.
        tol = biorth_tol if biorth_tol is not None else np.sqrt(eps)
        err_M = np.max(np.abs((U * S) @ V - M))
        if not (err <= tol and err_M <= tol * np.max(np.abs(M))):
            raise ValueError("eig: could not find a full set of linearly independent eigenvectors: "
                             f"max|V @ U - 1| = {err:.1e}, max|U @ S @ V - M| = {err_M:.1e}.")

        s_order = argsort_which(S, which=kwargs.get('which', 'LM'))
        Udata[slU].reshape(DU)[:] = U[:,s_order]
        Sdata[slS] = S[s_order]
        Vdata[slV].reshape(DV)[:] = V[s_order,:]
    return Udata, Sdata, Vdata


def eigvals(data, meta, sizeS, **kwargs):
    dtype = dtype_to_complex(data)
    Sdata = np.empty((sizeS,), dtype=dtype)
    for (sl, D, _, _, slS, _, _) in meta:
        S = scipy.linalg.eigvals(data[sl].reshape(D), b=None, overwrite_a=False,
                                     check_finite=True, homogeneous_eigvals=False)
        Sdata[slS]= S[argsort_which(S, which=kwargs.get('which', 'LM'))]
    return Sdata


def svdvals(data, meta, sizeS, **kwargs):
    real_dtype = data.real.dtype if np.iscomplexobj(data) else data.dtype
    Sdata = np.empty((sizeS,), dtype=real_dtype)
    for (sl, D, _, _, slS, _, _) in meta:
        try:
            S = scipy.linalg.svd(data[sl].reshape(D), full_matrices=False, compute_uv=False)
        except scipy.linalg.LinAlgError:  # pragma: no cover
            S = scipy.linalg.svd(data[sl].reshape(D), full_matrices=False, compute_uv=False, lapack_driver='gesvd')
        Sdata[slS] = S
    return Sdata


def fix_svd_signs(Udata, Vdata, meta):
    Uamp = (abs(Udata) * (2 ** 40)).astype(np.int64)
    for (_, _, slU, DU, _, slV, DV) in meta:
        Utemp = Udata[slU].reshape(DU)
        Vtemp = Vdata[slV].reshape(DV)
        Utemp_amp = Uamp[slU].reshape(DU)
        ii = np.argmax(Utemp_amp, axis=0).reshape(1, -1)
        phase = np.take_along_axis(Utemp, ii, axis=0)
        phase /= abs(phase)
        Utemp *= phase.conj().reshape(1, -1)
        Vtemp *= phase.reshape(-1, 1)
    return Udata, Vdata


def eigh(data, meta=None, sizes=(1, 1)):
    real_dtype = data.real.dtype if np.iscomplexobj(data) else data.dtype
    Sdata = np.zeros((sizes[0],), dtype=real_dtype)
    Udata = np.zeros((sizes[1],), dtype=data.dtype)
    if meta is not None:
        for slo, Do, slU, DU, slS in meta:
            try:
                S, U = scipy.linalg.eigh(data[slo].reshape(Do))
            except scipy.linalg.LinAlgError:  # pragma: no cover
                S, U = np.linalg.eigh(data[slo].reshape(Do))
            Sdata[slS] = S
            Udata[slU].reshape(DU)[:] = U
        return Sdata, Udata
    return np.linalg.eigh(data)  # S, U


def eigh_lowrank(data, meta, sizes, thresh=None, **kwargs):
    # TODO user-defined threshold
    _which_map= {'LM': 'LM', 'SM': 'SM', 'LR': 'LA',  'SR': 'SA'}
    _which = kwargs.get('which', 'LM')
    real_dtype = data.real.dtype if np.iscomplexobj(data) else data.dtype
    Sdata = np.zeros((sizes[0],), dtype=real_dtype)
    Udata = np.zeros((sizes[1],), dtype=data.dtype)
    for (sl, D, slU, DU, slS) in meta:
        k = slS.stop - slS.start
        n = D[0]
        block = data[sl].reshape(D)
        if k < n - 1 and n * n > 5000:
            try:
                S, U = scipy.sparse.linalg.eigsh(block, k=k, which=_which_map[_which],
                    M=None, sigma=None, v0=None, ncv=None, maxiter=None, tol=0,
                    return_eigenvectors=kwargs.get("return_eigenvectors", True),
                    Minv=None, OPinv=None, mode='normal',) #rng=None)
            except scipy.sparse.linalg.ArpackError as e:
                raise e
                # S, U = scipy.linalg.eigh(block)
        else:
            S, U = scipy.linalg.eigh(block) # always returns result sorted in ascending order ('SA')
        # sort in case of non-default order
        # see https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.eigsh.html
        if not (_which in ['SR'] and  kwargs.get("return_eigenvectors", True)):
            arg_b = argsort_which(S, _which)
            S,U = S[arg_b[:k]], U[:,arg_b[:k]]
        else:
            S,U = S[:k], U[:,:k]
        Sdata[slS] = S
        Udata[slU].reshape(DU)[:] = U
    return Sdata, Udata


def qr(data, meta=None, sizes=None):
    if meta is None:  # a single dense matrix; reduced QR
        return scipy.linalg.qr(data, mode='economic')
    Qdata = np.empty((sizes[0],), dtype=data.dtype)
    Rdata = np.empty((sizes[1],), dtype=data.dtype)
    for slo, Do, slQ, DQ, slR, DR in meta:
        Q, R = scipy.linalg.qr(data[slo].reshape(Do), mode='economic')
        sR = np.sign(np.real(np.diag(R)))
        sR[sR == 0] = 1
        Qdata[slQ].reshape(DQ)[:] = Q * sR  # positive diag of R
        Rdata[slR].reshape(DR)[:] = sR.reshape([-1, 1]) * R
    return Qdata, Rdata


def pinv(a, rcond=None, hermitian=False, out=None, atol=None, rtol=None):
    return np.linalg.pinv(a, rcond=rtol if rtol is not None else rcond, hermitian=hermitian)

def flip(data):
    return np.flip(data.ravel(), axis=0)

def argmax(data):
    return np.argmax(data)

def argsort(data):
    return np.argsort(data)

def maximum(x1, x2):
    return np.maximum(x1, x2)

def argsort_which(val, which):
    if which == 'LR':
        return (-val.real).argsort()
    if which == 'LM':
        return (-abs(val)).argsort()
    if which == 'SM':
        return abs(val).argsort()
    # elif which == 'SR':
    return (val.real).argsort()


################################
#     two dicts operations     #
################################


def allclose(Adata, Bdata, rtol, atol):
    return np.allclose(Adata, Bdata, rtol=rtol, atol=atol)


def add(datas, metas, Dsize, amplitudes=None):
    """ Linear combination of datas; amplitude can be None. Scaled block by block, to limit memory for temporary arrays. """
    if amplitudes is None:
        amplitudes = [None] * len(datas)
    dtypes = (data.dtype if amp is None else (data[:0] * amp).dtype for data, amp in zip(datas, amplitudes))
    newdata = np.zeros(Dsize, dtype=reduce(np.promote_types, dtypes))
    for data, meta, amp in zip(datas, metas, amplitudes):
        for sln, slo in meta:
            newdata[sln] += data[slo] if amp is None else data[slo] * amp
    return newdata


def sub(Adata, Bdata, meta, Dsize):
    dtype = np.promote_types(Adata.dtype, Bdata.dtype)
    newdata = np.zeros(Dsize, dtype=dtype)
    for sl_c, sl_a in meta[0]:
        newdata[sl_c] += Adata[sl_a]
    for sl_c, sl_b in meta[1]:
        newdata[sl_c] -= Bdata[sl_b]
    return newdata


def vdot(Adata, Bdata, meta):
    dtype = np.promote_types(Adata.dtype, Bdata.dtype)
    tmp = np.empty(len(meta), dtype=dtype)
    for ii, (sla, slb) in enumerate(meta):
        tmp[ii] = np.dot(Adata[sla], Bdata[slb])
    return np.sum(tmp)


def dot(Adata, Bdata, meta_dot, Dsize):
    dtype = np.promote_types(Adata.dtype, Bdata.dtype)
    newdata = np.zeros(Dsize, dtype=dtype)
    for slc, Dc, sla, Da, slb, Db in meta_dot:
        np.dot(Adata[sla].reshape(Da),
               Bdata[slb].reshape(Db),
               out=newdata[slc].reshape(Dc))
    return newdata


def transpose_dot_sum(Adata, Bdata, meta_dot, Areshape, Breshape, Aorder, Border, Dsize):
    dtype = np.promote_types(Adata.dtype, Bdata.dtype)
    newdata = np.zeros(Dsize, dtype=dtype)
    Ad = {ii: Adata[slo].reshape(Do).transpose(Aorder).reshape(Dl, Dr) for ii, (slo, Do, Dl, Dr) in enumerate(Areshape)}
    Bd = {ii: Bdata[slo].reshape(Do).transpose(Border).reshape(Dl, Dr) for ii, (slo, Do, Dl, Dr) in enumerate(Breshape)}
    for sln, Dn, ta, tb in meta_dot:
        newdata[sln].reshape(Dn)[:] += np.dot(Ad[ta], Bd[tb])
    return newdata


def dot_diag(Adata, Bdata, meta, Dsize, axis, a_ndim):
    dim = [1] * a_ndim
    dim[axis] = -1
    dtype = np.promote_types(Adata.dtype, Bdata.dtype)
    newdata = np.empty(Dsize, dtype=dtype)
    for sln, slb, Db, sla in meta:
        newdata[sln].reshape(Db)[:] = Adata[sla].reshape(dim) * Bdata[slb].reshape(Db)
    return newdata


def negate_blocks(Adata, slices):
    newdata = Adata.copy()
    for slc in slices:
        newdata[slice(*slc)] *= -1
    return newdata


def gather_slices(Adata, slices):
    return np.concatenate([Adata[slice(*slc)] for slc in slices])


#####################################################
#     block merging, truncations and un-merging     #
#####################################################


def apply_mask(Adata, mask, meta, Dsize, axis, a_ndim):
    slc1 = (slice(None),) * axis
    slc2 = (slice(None),) * (a_ndim - (axis + 1))
    newdata = np.empty(Dsize, dtype=Adata.dtype)
    for sln, Dn, sla, Da, tm in meta:
        slcs = slc1 + (mask[tuple(tm)],) + slc2
        newdata[slice(*sln)].reshape(Dn)[:] = Adata[slice(*sla)].reshape(Da)[slcs]
    return newdata


def embed_mask(Adata, mask, meta, Dsize, axis, a_ndim):
    slc1 = (slice(None),) * axis
    slc2 = (slice(None),) * (a_ndim - (axis + 1))
    newdata = np.zeros(Dsize, dtype=Adata.dtype)
    for sln, Dn, sla, Da, tm in meta:
        slcs = slc1 + (mask[tuple(tm)],) + slc2
        newdata[slice(*sln)].reshape(Dn)[slcs] = Adata[slice(*sla)].reshape(Da)
    return newdata


def embed_transpose(data, axes, meta_transpose, size):
    newdata = np.zeros(size, dtype=data.dtype)
    for sln, Dn, slo, Do in meta_transpose:
        newdata[sln].reshape(Dn)[:] = data[slo].reshape(Do).transpose(axes)
    return newdata


def embed_slices(data, meta, size):
    newdata = np.zeros(size, dtype=data.dtype)
    for sln, slo in meta:
        newdata[sln] = data[slo]
    return newdata


def transpose_and_merge(data, order, meta_mrg, size):
    newdata = np.zeros(size, dtype=data.dtype)
    for sln, Dn, slo, Do, ssln, Drsh in meta_mrg:
        newdata[sln].reshape(Dn)[ssln] = data[slo].reshape(Do).transpose(order).reshape(Drsh)
    return newdata


def unmerge(data, meta, size):
    newdata = np.zeros(size, dtype=data.dtype)
    for sln, Dn, slo, Do, sslo in meta:
        newdata[sln].reshape(Dn)[:] = data[slo].reshape(Do)[sslo]
    return newdata


def merge_to_dense(data, Dtot, meta):
    newdata = np.zeros(Dtot, dtype=data.dtype)
    for (slo, Dss) in meta:
        newdata[tuple(slice(*Ds) for Ds in Dss)] = data[slice(*slo)].reshape(tuple(Ds[1] - Ds[0] for Ds in Dss))
    return newdata.reshape(-1)


def merge_super_blocks(pos_tens, meta, size):
    dtype = reduce(np.promote_types, (a._data.dtype for a in pos_tens.values()))
    newdata = np.zeros(size, dtype=dtype)
    for sln, Dn, pa, slo, Do, Dslcs in meta:
        slcs = tuple(slice(*x) for x in Dslcs)
        newdata[slice(*sln)].reshape(Dn)[slcs] = pos_tens[pa]._data[slice(*slo)].reshape(Do)
    return newdata


def diag_1dto2d(Adata, meta, Dsize):
    newdata = np.zeros(Dsize, dtype=Adata.dtype)
    for sln, slo in meta:
        newdata[sln] = np.diag(Adata[slo]).ravel()
    return newdata


def diag_2dto1d(Adata, meta, Dsize):
    newdata = np.zeros(Dsize, dtype=Adata.dtype)
    for sln, slo, Do in meta:
        newdata[sln] = np.diag(Adata[slo].reshape(Do))
    return newdata


#############
#   tests   #
#############


def is_independent(x, y):
    """
    check if two arrays are identical, or share the same view.
    """
    return (x is not y) and (x.base is not y) and (x is not y.base)
