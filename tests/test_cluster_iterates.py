"""Iterates on three-site clusters against a direct NumPy transcription.

The reference implementation covers two-site clusters only, so for larger
clusters Algorithm 2 of the paper is written out here with explicit Kronecker
products and partial traces, sharing no code with the kernel.
"""

import numpy as np
from conftest import random_hermitian

from gsemp import Problem


def gibbs(matrix, beta):
    w, v = np.linalg.eigh(matrix)
    weights = np.exp(-beta * (w - w[0]))
    z = weights.sum()
    return (v * (weights / z)) @ v.conj().T, w[0] - np.log(z) / beta


def trace_first(rho):  # 8x8 -> 4x4, trace out the first of three qubits
    return np.einsum("abcaef->bcef", rho.reshape([2] * 6)).reshape(4, 4)


def trace_last(rho):  # 8x8 -> 4x4, trace out the last of three qubits
    return np.einsum("abcdec->abde", rho.reshape([2] * 6)).reshape(4, 4)


def numpy_smooth(n, edge_terms, iters, beta, lipschitz):
    """Algorithm 2 on the triples (i, i+1, i+2) and their overlaps (i+1, i+2)."""
    eye = np.eye(2)
    count = n - 2
    h = [np.zeros((8, 8), dtype=complex) for _ in range(count)]
    for i, term in enumerate(edge_terms):  # edge (i, i+1) goes in the first triple holding it
        if i < count:
            h[i] += np.kron(term, eye)
        else:
            h[count - 1] += np.kron(eye, term)
    # down[i]: triple i -> overlap i (its last two sites)
    # up[i]:   triple i + 1 -> overlap i (its first two sites)
    zero = lambda: [np.zeros((4, 4), dtype=complex) for _ in range(count - 1)]
    nu_down, nu_up, zeta_down, zeta_up = zero(), zero(), zero(), zero()
    theta = 1.0
    history = []
    for _ in range(iters):
        eta_down = [(1 - theta) * a + theta * b for a, b in zip(nu_down, zeta_down)]
        eta_up = [(1 - theta) * a + theta * b for a, b in zip(nu_up, zeta_up)]
        value = 0.0
        rho_triple = []
        for i in range(count):
            effective = h[i].copy()
            if i < count - 1:
                effective -= np.kron(eye, eta_down[i])
            if i > 0:
                effective -= np.kron(eta_up[i - 1], eye)
            rho, free = gibbs(effective, beta)
            rho_triple.append(rho)
            value += free
        rho_pair = []
        for i in range(count - 1):
            rho, free = gibbs(eta_down[i] + eta_up[i], beta)
            rho_pair.append(rho)
            value += free
        history.append(value)
        for i in range(count - 1):
            zeta_down[i] = zeta_down[i] + (rho_pair[i] - trace_first(rho_triple[i])) / (theta * lipschitz)
            zeta_up[i] = zeta_up[i] + (rho_pair[i] - trace_last(rho_triple[i + 1])) / (theta * lipschitz)
            nu_down[i] = (1 - theta) * nu_down[i] + theta * zeta_down[i]
            nu_up[i] = (1 - theta) * nu_up[i] + theta * zeta_up[i]
        theta = (np.sqrt(theta**4 + 4 * theta**2) - theta**2) / 2
    return np.array(history)


def test_three_site_clusters_match_numpy_transcription():
    n, iters, beta, lipschitz = 8, 300, 40.0, 150.0
    rng = np.random.default_rng(8)
    edge_terms = [random_hermitian(4, rng) for _ in range(n - 1)]
    problem = Problem.chain(n, edge_terms, cluster=3)

    result = problem.solve("smooth", iters + 1, beta=beta, lipschitz=lipschitz)
    expected = numpy_smooth(n, edge_terms, iters, beta, lipschitz)

    # entry zero of the history is the plain dual at the start
    np.testing.assert_allclose(result.dual_vals[1:], expected, rtol=0, atol=1e-10)
