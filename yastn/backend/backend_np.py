# Copyright 2024 The YASTN Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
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


def recouple_sequence(data, steps, size):
    from ._recoupling import recoupling_sequence_plan, composed_recoupling_blocks
    plan = recoupling_sequence_plan(steps)
    result = np.zeros(size, dtype=data.dtype)
    for destination, terms in composed_recoupling_blocks(plan):
        for source, shape, coefficient in terms:
            count = int(np.prod(shape))
            permuted = tuple(shape[i] for i in plan[0])
            target = result[destination:destination + count].reshape(permuted)
            values = data[source:source + count].reshape(shape).transpose(plan[0])
            with np.nditer([values, target], flags=['external_loop', 'buffered', 'zerosize_ok'],
                           op_flags=[['readonly'], ['readwrite']], buffersize=1 << 20) as it:
                for incoming, output in it:
                    output += coefficient * incoming
    return result


def recouple(data, order, meta, size):
    """Apply a cached sparse fusion-tree basis change and axis permutation."""
    result = np.zeros(size, dtype=data.dtype)
    for destination, source, shape, coefficient in meta:
        count = int(np.prod(shape))
        block = data[source:source + count].reshape(shape).transpose(order).reshape(-1)
        result[destination:destination + count] += coefficient * block
    return result


def scale_blocks(data, weights, lengths, inverse=False):
    weights = np.asarray(weights, dtype=data.dtype)
    if inverse:
        weights = 1 / weights
    return data * np.repeat(weights, lengths)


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
    return scipy.linalg.expm(x)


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
    return max(np.abs(data)) if len(data) > 0 else np.float64(0.)


def entropy(data, alpha, tol):
    """ von Neuman or Renyi entropy from data describing probability distribution."""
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
    for (sln, slo, Do, Drsh, coef) in meta:
        newdata[sln] += coef * np.trace(data[slo].reshape(Do).transpose(order).reshape(Drsh))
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
        # TODO user defined threshold
        # the second condition is heuristic estimate when performing dense svd should be faster.
        if (k < min(D) - 1 and D[0] * D[1] > 5000) or (not(thresh is None) and min(D) * thresh > k):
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


def svd(data, meta, sizes, **kwargs):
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
    # NOTE Unlike backend_torch.eig, which has access to right eigenvectors only and thus
    # takes V = U^{-1} leaving U as normalized by the eigensolver, here LAPACK provides both
    # left and right eigenvectors. They are scaled symmetrically, U -> U / sqrt(d) and
    # V -> V / conj(sqrt(d)). The two backends hence differ in how the overall scale is split
    # between U and V, while the product U @ diag(S) @ V agrees.
    dtype = dtype_to_complex(data)  # Assume worst case ?
    eps = np.finfo(data.dtype).eps
    Udata = np.empty((sizes[0],), dtype=dtype)
    Sdata = np.empty((sizes[1],), dtype=dtype)
    Vdata = np.empty((sizes[2],), dtype=dtype)
    for slo, Do, slU, DU, slS, slV, DV in meta:
        S, V, U = scipy.linalg.eig(data[slo].reshape(Do), left=True, right=True)
        #
        # in general diag(U.H @ U) = 1 but not U.H @ U = I, i.e. right eigenvectors are not orthogonal
        # same is true for left eigenvectors V, diag(V.H @ V) = 1 but not V.H @ V = I
        #
        # The solutions satisfy
        # M @ U / U = S (as cols)
        # V.H @ M / V.H = S (as rows)
        #
        # However, in general V and U are not biorthogonal, i.e. V.H @ U != I
        #
        # One can enforce biorthogonality by replacing V -> V @ (V.H @ U)^{-1}
        # TODO
        # If matrix has repeated/clustered eigenvalues or is defective, plain diagonal rescaling may be ill‑conditioned.

        overlap_tol = 1e-12 if np.iscomplexobj(data) else 1e-14
        try:
            # Column-wise overlaps d_j = v_j^H u_j
            d = np.sum(np.conjugate(V) * U, axis=0)

            # Guard against (near-)defective cases where an overlap is ~0
            # (cannot biorthonormalize a pair with zero overlap via diagonal scaling).
            # |d_j| <= 1 by Cauchy-Schwarz for the unit-norm columns returned by LAPACK,
            # so an absolute floor is meaningful here.
            if np.any(np.abs(d) < overlap_tol):
                raise ValueError("At least one left/right eigenvector pair has ~zero overlap; "
                            "biorthonormalization by simple scaling is ill-conditioned. "
                            "Matrix may be defective or numerically close to defective.")

            # Symmetric scaling: divide V by sqrt(d), and U by conj(sqrt(d)),
            # so that (U')^H V' has ones on the diagonal.
            s = np.sqrt(d)
            _U = U / s
            _V = (V / np.conjugate(s)).conj().T
        except ValueError as e:
            try:
                # V.H @ U != I -> solve U.H @ V = I for V
                _V = scipy.linalg.solve(U.conj().T, np.eye(len(S)), lower=False, overwrite_a=False, overwrite_b=False,
                                    check_finite=True, assume_a='gen', transposed=False)
                _U, _V = U, _V.conj().T
            except (scipy.linalg.LinAlgError, np.linalg.LinAlgError) as e:
                raise ValueError("Biorthonormalization of left/right eigenvector pairs failed.") from e

        err = np.max(np.abs(np.sum(_V.T * _U, axis=0) - 1))
        if err > 8 * eps:
            # V <- V + (I - V @ U) @ V; two matmuls, error is squared so a single step suffices (Newton-Schulz refinement)
            _V = _V + (np.eye(len(S), dtype=_V.dtype) - _V @ _U) @ _V
            err = np.max(np.abs(np.sum(_V.T * _U, axis=0) - 1))

        # The attainable residual is O(eps * cond(U)) -- no amount of refinement beats it.
        # ||U||_1 ||V||_1 upper-bounds cond(U) in O(n^2), reusing the pair computed above.
        tol = biorth_tol if biorth_tol is not None else \
              10 * eps * np.linalg.norm(_U, 1) * np.linalg.norm(_V, 1)
        if err > tol:
            raise ValueError("Biorthonormalization of left/right eigenvector pairs failed: residual "
                            f"{err:.3e} exceeds tolerance {float(tol):.3e}. The matrix of right "
                            "eigenvectors is numerically singular (defective or nearly-defective input).")

        s_order = argsort_which(S, which=kwargs.get('which', 'LM'))
        Udata[slU].reshape(DU)[:] = _U[:,s_order]
        Sdata[slS] = S[s_order]
        Vdata[slV].reshape(DV)[:] = _V[s_order,:]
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


def qr(data, meta, sizes, compute_q=True):
    Qdata = np.empty((sizes[0],), dtype=data.dtype) if compute_q else None
    Rdata = np.empty((sizes[1],), dtype=data.dtype)
    for slo, Do, slQ, DQ, slR, DR in meta:
        if compute_q:
            Q, R = scipy.linalg.qr(data[slo].reshape(Do), mode='economic')
        else:
            R = scipy.linalg.qr(data[slo].reshape(Do), mode='r')[0][:DR[0]]
        sR = np.sign(np.real(np.diag(R)))
        sR[sR == 0] = 1
        if compute_q:
            Qdata[slQ].reshape(DQ)[:] = Q * sR  # positive diag of R
            del Q
        Rdata[slR].reshape(DR)[:] = sR.reshape([-1, 1]) * R
        del R, sR
    return Qdata, Rdata


def pinv(a, rcond=None, hermitian=False, out=None, atol=None, rtol=None):
    return np.linalg.pinv(a, rcond=rtol if not rtol is None else rcond, hermitian=hermitian)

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


def add(datas, metas, Dsize):
    dtype = reduce(np.promote_types, (data.dtype for data in datas))
    newdata = np.zeros(Dsize, dtype=dtype)
    for data, meta in zip(datas, metas):
        for sln, slo in meta:
            newdata[sln] += data[slo]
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


def recouple_dot_sum(Adata, Bdata, meta_dot, Areshape, Breshape, Asteps, Bsteps, Dsize):
    """Apply F/R maps only to the two reduced blocks needed by each product."""
    from ._recoupling import recoupling_sequence_plan, composed_recoupling_terms

    dtype = np.promote_types(Adata.dtype, Bdata.dtype)

    def operand(data, layout, steps):
        plan = recoupling_sequence_plan(steps) if steps else None

        def block(index):
            sl, shape, rows, cols = layout[index]
            if plan is None:
                return data[sl].reshape(rows, cols)
            result = np.zeros(shape, dtype=dtype)
            for source, old_shape, coef in composed_recoupling_terms(plan, sl.start):
                values = data[source:source + result.size].reshape(old_shape)
                result += coef * values.transpose(plan[0])
            return result.reshape(rows, cols)
        return block

    left = operand(Adata, Areshape, Asteps)
    right = operand(Bdata, Breshape, Bsteps)
    result = np.zeros(Dsize, dtype=dtype)
    for sl, shape, ia, ib, weight in meta_dot:
        target = result[sl].reshape(shape)
        target += weight * np.dot(left(ia), right(ib))
    return result


def transpose_dot_sum(Adata, Bdata, meta_dot, Areshape, Breshape, Aorder, Border, Dsize):
    dtype = np.promote_types(Adata.dtype, Bdata.dtype)
    newdata = np.zeros(Dsize, dtype=dtype)
    Ad = {ii: Adata[slo].reshape(Do).transpose(Aorder).reshape(Dl, Dr) for ii, (slo, Do, Dl, Dr) in enumerate(Areshape)}
    Bd = {ii: Bdata[slo].reshape(Do).transpose(Border).reshape(Dl, Dr) for ii, (slo, Do, Dl, Dr) in enumerate(Breshape)}
    for record in meta_dot:
        sln, Dn, ta, tb = record[:4]
        coef = record[4] if len(record) > 4 else 1
        # In-place accumulation through the view avoids the extra slice-assignment
        # copy that ``newdata[sln].reshape(Dn)[:] += ...`` performs.
        view = newdata[sln].reshape(Dn)
        view += coef * np.dot(Ad[ta], Bd[tb])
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
