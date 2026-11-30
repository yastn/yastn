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
""" examples for addition of the Mps-s """
import pytest
import numpy as np
import yastn
import yastn.tn.mps as mps


def test_sample_mps(config_kwargs):
    """ Test mps.sample() on an mps being uperposition of a few product states. """
    #
    # Create a state to sample from.
    #
    ops = yastn.operators.Spin1(sym='dense', **config_kwargs)
    ops.random_seed(seed=0)  # Fix seed for testing.
    #
    # Eigenvectors of local Sz spin-1 operator.
    vecs = {v: ops.vec_z(val=v) for v in [-1, 0, 1]}
    #
    # Set three classical product states
    states = np.array([[-1, 0,-1, 0, 1, 1,-1,-1],
                       [-1, 0, 1, 1,-1,-1, 0, 0],
                       [ 0, 1, 0, 0, 0, 1,-1,-1]])
    psis = [mps.product_mps([vecs[v] for v in st]) for st in states]
    amplitudes = [5, 4, 3]  # unnormalized amplitudes
    psi = mps.add(psis[0], psis[1], psis[2], amplitudes=amplitudes)
    # psi is a superposition of three product states with different weights.
    #
    # Sample local states in vecs from state psi.
    #
    number = 400  # number of samples
    samples, probabiliies = mps.sample(psi, projectors=vecs, number=number, return_probabilities=True)
    #
    # Check if the results match what is expected for sampling from state psi.
    #
    unique, inds, counts = np.unique(samples, axis=0, return_counts=True, return_inverse=True)
    probs = [a ** 2 for a in amplitudes]  # amplitudes to probabilities
    probs = [pr / sum(probs) for pr in probs]  # normalize
    for cnt, pr in zip(counts, probs):
        assert abs(cnt / number - pr) < 2 * number ** -0.5
        # number of occurances in samples is wihin the expected standard deviation.
    assert np.allclose(unique, states)
    assert all(abs(pr - probs[ind]) < 1e-10 for pr, ind in zip(probabiliies, inds))
    #
    # psi already canonical to the first site is sampled directly
    psi.canonize_(to='first')
    samples = mps.sample(psi, projectors=vecs, number=50)
    assert all(any((sample == state).all() for state in states) for sample in samples)


def test_sample_mps_purification(config_kwargs):
    """ Test mps.sample() on purification and matrix projectors. """
    #
    # pure state + matrix projectors
    #
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    ops.random_seed(seed=0)  # fix seed for testing
    #
    vecs = {v: ops.vec_n(val=v) for v in [0, 1]}
    #
    states = np.array([[0, 1, 0, 1, 0, 1],
                       [0, 1, 1, 0, 1, 1]])
    psis = [mps.product_mps([vecs[v] for v in st]) for st in states]
    amplitudes = [1, 2]  # unnormalized amplitudes
    psi = mps.add(psis[0], psis[1], amplitudes=amplitudes)
    # psi is a superposition of three product states with different weights
    #
    # perform sampling
    #
    number = 100  # number of samples
    projectors = [ops.I()-ops.n(), ops.n()]  # here use projector-operators.
    samples, probabiliies = mps.sample(psi, projectors=projectors, number=number, return_probabilities=True)
    #
    # check if the results match what is expected for sampling from state psi
    unique, inds, counts = np.unique(samples, axis=0, return_counts=True, return_inverse=True)
    probs = [a ** 2 for a in amplitudes]  # amplitudes to probabilities
    probs = [pr / sum(probs) for pr in probs]  # normalize
    for cnt, pr in zip(counts, probs):
        assert abs(cnt / number - pr) < number ** -0.5  # number of occurances in samples is wihin the expected standard deviation.
    assert np.allclose(unique, states)
    assert all(abs(pr - probs[ind]) < 1e-10 for pr, ind in zip(probabiliies, inds))
    #
    # purification + vector states to project on
    #
    vecs = [ops.c() @ ops.cp(), ops.cp() @ ops.c()]
    #
    # set three classical product states
    states = np.array([[0, 1, 1, 0, 1, 1],
                       [1, 0, 1, 0, 0, 1]])
    psis = [mps.product_mpo([vecs[v] for v in st]) for st in states]
    amplitudes = [1, 2]  # unnormalized amplitudes
    psi = mps.add(psis[0], psis[1], amplitudes=amplitudes)
    #
    # perform sampling
    #
    samples = mps.sample(psi, projectors=vecs, number=number, return_probabilities=False)
    #
    # check if the results match what is expected for sampling from state psi
    unique, inds, counts = np.unique(samples, axis=0, return_counts=True, return_inverse=True)
    probs = [a ** 2 for a in amplitudes]  # amplitudes to probabilities
    probs = [pr / sum(probs) for pr in probs]  # normalize
    for cnt, pr in zip(counts, probs):
        assert abs(cnt / number - pr) < number ** -0.5  # number of occurances in samples is wihin the expected standard deviation.
    assert np.allclose(unique, states)
    #
    # perform sampling
    #
    vecs = [ops.vec_n(0), ops.vec_n(1)]
    samples = mps.sample(psi, projectors=vecs, number=number, return_probabilities=False)
    #
    # check if the results match what is expected for sampling from state psi
    unique, inds, counts = np.unique(samples, axis=0, return_counts=True, return_inverse=True)
    probs = [a ** 2 for a in amplitudes]  # amplitudes to probabilities
    probs = [pr / sum(probs) for pr in probs]  # normalize
    for cnt, pr in zip(counts, probs):
        assert abs(cnt / number - pr) < number ** -0.5  # number of occurances in samples is wihin the expected standard deviation.
    assert np.allclose(unique, states)
    #
    # psi is not affected by mps.sample; copy of psi is made vefor canonization .
    assert not psi.is_canonical()


def test_sample_mps_raises(config_kwargs):
    ops = yastn.operators.SpinlessFermions(sym='U1', **config_kwargs)
    v0, v1 = ops.vec_n(0), ops.vec_n(1)
    v1101 = mps.product_mps([v1, v1, v0, v1])
    v0111 = mps.product_mps([v0, v1, v1, v1])
    psi = v1101 + v0111
    #
    with pytest.raises(yastn.YastnError,
                       match="sample: projectors not defined for some sites."):
        vecs = {v: ops.vec_n(val=v) for v in [0, 1]}
        mps.sample(psi, projectors={0: vecs, 2: vecs})
    #
    with pytest.raises(yastn.YastnError,
                       match="sample: use integer numbers for projector keys."):
        vecs = {'n0': ops.vec_n(val=0), 'n1': ops.vec_n(val=1)}
        mps.sample(psi, projectors=vecs)
    #
    with pytest.raises(yastn.YastnError,
                       match="sample: local states to project on should be normalized."):
        vecs = [2 * ops.vec_n(val=0)]
        mps.sample(psi, projectors=vecs)
    #
    with pytest.raises(yastn.YastnError,
                       match="sample: matrix projectors should be projectors, P @ P == P."):
        vecs = [ops.c()]
        mps.sample(psi, projectors=vecs)
    #
    with pytest.raises(yastn.YastnError,
                       match="sample: matrix projectors should be projectors, P @ P == P."):
        vecs = [2 * ops.n()]
        mps.sample(psi, projectors=vecs)
    with pytest.raises(yastn.YastnError,
                       match="sample: projectors should consist of vectors with ndim=1 or matrices with ndim=2."):
        vecs = [yastn.ncon([v0, v0, v0], [[-0], [-1], [-2]])]
        mps.sample(psi, projectors=vecs)

if __name__ == '__main__':
    pytest.main([__file__, "-vs", "--durations=0"])
