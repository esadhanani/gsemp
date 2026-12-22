"""Properties of the solver that do not depend on the reference implementation."""

import numpy as np
import pytest
from conftest import random_hermitian

from gsemp import Problem, _core
from gsemp.sdp import solve_sdp


def exact_ground_energy(n, terms):
    """Smallest eigenvalue of a sum of terms, each (sites, matrix), by dense algebra."""
    total = np.zeros((2**n, 2**n), dtype=complex)
    for sites, h in terms:
        k = len(sites)
        tensor = h.reshape([2] * (2 * k))
        full = np.eye(2**n, dtype=complex).reshape([2] * (2 * n))
        # apply h on the listed sites of the identity
        full = np.tensordot(tensor, full, axes=(list(range(k, 2 * k)), list(sites)))
        full = np.moveaxis(full, list(range(k)), list(sites))
        total += full.reshape(2**n, 2**n)
    return float(np.linalg.eigvalsh(total)[0])


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 8, 16, 32])
def test_eigh_matches_lapack(dim):
    rng = np.random.default_rng(dim)
    a = random_hermitian(dim, rng)
    w, v = _core.eigh(a)
    np.testing.assert_allclose(w, np.linalg.eigvalsh(a), rtol=0, atol=1e-12)
    np.testing.assert_allclose(a @ v, v * w, rtol=0, atol=1e-12)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(dim), rtol=0, atol=1e-12)


def test_eigh_degenerate_and_diagonal():
    for a in (np.zeros((4, 4)), np.diag([3.0, -1.0, -1.0, 2.0]), np.kron(np.eye(2), [[0, 1j], [-1j, 0]])):
        w, v = _core.eigh(np.asarray(a, dtype=complex))
        np.testing.assert_allclose(w, np.linalg.eigvalsh(a), rtol=0, atol=1e-13)
        np.testing.assert_allclose(a @ v, v * w, rtol=0, atol=1e-13)


@pytest.mark.parametrize("method", ["smooth", "1", "2", "3", "momentum"])
def test_lower_bound_is_certified(instance, method):
    """The reported bound is reproduced by NumPy and sits below the exact energy."""
    edges, edge_terms, node_terms = instance
    problem = Problem.two_local(edges, edge_terms, node_terms)
    result = problem.solve(method, 300, eps=0.1, step_size=0.02)

    assert problem.dual(result.multipliers) == pytest.approx(result.lower_bound, abs=1e-10)
    assert result.lower_bound == pytest.approx(result.lower_bounds.max(), abs=0)
    assert result.lower_bound >= result.best_dual - 1e-12

    nodes = sorted({v for e in edges for v in e})
    label = {v: k for k, v in enumerate(nodes)}
    terms = [((label[i], label[j]), h) for (i, j), h in zip(edges, edge_terms)]
    terms += [((label[v],), h) for v, h in zip(nodes, node_terms)]
    assert result.lower_bound <= exact_ground_energy(len(nodes), terms) + 1e-10


def test_smooth_method_reaches_the_sdp_optimum(instance):
    problem = Problem.two_local(*instance)
    optimum = solve_sdp(problem)
    eps = 0.02
    result = problem.solve("smooth", 60000, eps=eps, stop_tol=1e-9, stop_patience=200)

    assert result.lower_bound <= optimum + 1e-6
    assert optimum - result.lower_bound <= eps


def test_states_at_the_bound_are_nearly_consistent(instance):
    problem = Problem.two_local(*instance)
    result = problem.solve("smooth", 20000, eps=0.02)
    beta = 2 * problem.log_dim / 0.02
    _, states, gradient = problem.evaluate(result.multipliers, beta=beta)

    for state in states:
        assert np.trace(state).real == pytest.approx(1.0, abs=1e-12)
        assert np.linalg.eigvalsh(state)[0] >= -1e-12
    assert max(np.linalg.norm(g) for g in gradient) < 2e-2


@pytest.mark.parametrize(("cluster", "n"), [(3, 7), (4, 5)])
def test_interval_clusters_on_a_chain(cluster, n):
    """Larger clusters: against the SDP, the exact energy and the smaller clusters."""
    rng = np.random.default_rng(cluster)
    edge_terms = [random_hermitian(4, rng) for _ in range(n - 1)]
    node_terms = [random_hermitian(2, rng) for _ in range(n)]
    problem = Problem.chain(n, edge_terms, node_terms, cluster=cluster)
    scs = dict(solver="SCS", eps_abs=1e-7, eps_rel=1e-7, max_iters=200000)
    optimum = solve_sdp(problem, **scs)
    eps = 0.02
    result = problem.solve("smooth", 100000, eps=eps, stop_tol=1e-9, stop_patience=200)

    assert problem.dual(result.multipliers) == pytest.approx(result.lower_bound, abs=1e-10)
    assert result.lower_bound <= optimum + 1e-5
    assert optimum - result.lower_bound <= eps

    terms = [((i, i + 1), h) for i, h in enumerate(edge_terms)]
    terms += [((i,), h) for i, h in enumerate(node_terms)]
    assert optimum <= exact_ground_energy(n, terms) + 1e-5
    smaller = solve_sdp(Problem.chain(n, edge_terms, node_terms, cluster=cluster - 1), **scs)
    assert optimum >= smaller - 1e-5


def test_full_cluster_is_exact():
    n = 5
    rng = np.random.default_rng(0)
    edge_terms = [random_hermitian(4, rng) for _ in range(n - 1)]
    problem = Problem.chain(n, edge_terms, cluster=n)
    exact = exact_ground_energy(n, [((i, i + 1), h) for i, h in enumerate(edge_terms)])

    assert problem.solve("1", 2).lower_bound == pytest.approx(exact, abs=1e-10)


def test_site_order_inside_a_region_is_respected():
    """An edge listed as (b, a) puts b first in the tensor product."""
    rng = np.random.default_rng(5)
    h01, h12 = random_hermitian(4, rng), random_hermitian(4, rng)
    swap = np.eye(4)[[0, 2, 1, 3]]
    forward = Problem.two_local([(0, 1), (1, 2)], [h01, h12])
    flipped = Problem.two_local([(1, 0), (1, 2)], [swap @ h01 @ swap, h12])

    a = forward.solve("smooth", 500, eps=0.05)
    b = flipped.solve("smooth", 500, eps=0.05)
    np.testing.assert_allclose(a.dual_vals, b.dual_vals, rtol=0, atol=1e-10)


@pytest.mark.parametrize("method", ["smooth", "1", "momentum"])
def test_threads_do_not_change_the_result(method):
    n = 700  # large enough for the kernel to split the work across threads
    rng = np.random.default_rng(n)
    problem = Problem.chain(n, [random_hermitian(4, rng) for _ in range(n - 1)])
    one = problem.solve(method, 60, eps=1.0, threads=1)
    four = problem.solve(method, 60, eps=1.0, threads=4)

    assert np.array_equal(one.dual_vals, four.dual_vals)
    for a, b in zip(one.final_multipliers, four.final_multipliers):
        assert np.array_equal(a, b)


def test_reusing_eigenvectors_changes_only_rounding(instance):
    problem = Problem.two_local(*instance)
    warm = problem.solve("smooth", 400, eps=0.1)
    cold = problem.solve("smooth", 400, eps=0.1, warm_start=False)

    np.testing.assert_allclose(warm.dual_vals, cold.dual_vals, rtol=0, atol=1e-9)


def test_warm_start_and_history_length(instance):
    problem = Problem.two_local(*instance)
    first = problem.solve("smooth", 300, eps=0.1)
    again = problem.solve("smooth", 5, eps=0.1, init=first.multipliers)

    assert len(again.dual_vals) == 5
    assert again.dual_vals[0] == pytest.approx(first.lower_bound, abs=1e-10)
    assert problem.solve("1", 1).lower_bound == pytest.approx(problem.dual(), abs=1e-10)


def test_invalid_input_is_rejected():
    h = np.eye(4)
    with pytest.raises(ValueError, match="not Hermitian"):
        Problem.two_local([(0, 1)], [np.triu(np.ones((4, 4)))])
    with pytest.raises(ValueError, match="shape"):
        Problem.two_local([(0, 1)], [np.eye(2)])
    with pytest.raises(ValueError, match="proper subset"):
        Problem([(0, 1), (2,)], [h, None], [(0, 1)])
    with pytest.raises(ValueError, match="unknown method"):
        Problem.two_local([(0, 1)], [h]).solve("newton")
    with pytest.raises(ValueError, match="one multiplier per message"):
        Problem.two_local([(0, 1)], [h]).solve("1", 3, init=[np.eye(2)])


def test_thread_requests_are_capped_at_the_core_count():
    import os

    from gsemp import _core
    from gsemp.problem import _threads

    cores = os.cpu_count() or 1
    for requested in (-3, 0, 1, cores, 20_000, 2**31, 2**40):
        assert 1 <= _core.effective_threads(requested) <= cores
    for requested in (-3, 0, 1, cores, 20_000, 2**31):
        assert 1 <= _threads(requested) <= cores

    # Only reached once both caps are known to hold.
    rng = np.random.default_rng(0)
    problem = Problem.chain(6, [random_hermitian(4, rng) for _ in range(5)])
    capped = problem.solve("smooth", 50, eps=0.1, threads=20_000)
    single = problem.solve("smooth", 50, eps=0.1, threads=1)
    np.testing.assert_array_equal(capped.dual_vals, single.dual_vals)


@pytest.mark.parametrize("scale", [1e-200, 1e-150, 1.0, 1e150, 1e200])
def test_eigensolver_is_accurate_at_any_scale(scale):
    rng = np.random.default_rng(11)
    for dim in (2, 4, 8, 16):
        matrix = random_hermitian(dim, rng)
        values, vectors = _core.eigh(matrix * scale)
        np.testing.assert_allclose(values / scale, np.linalg.eigvalsh(matrix), rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            vectors.conj().T @ matrix @ vectors, np.diag(values / scale), rtol=0, atol=1e-12
        )


def test_eigensolver_rejects_entries_that_are_not_finite():
    matrix = np.eye(4, dtype=complex)
    matrix[1, 2] = matrix[2, 1] = np.nan
    with pytest.raises(RuntimeError, match="finite"):
        _core.eigh(matrix)


def test_bound_holds_for_very_large_and_very_small_hamiltonians():
    rng = np.random.default_rng(12)
    terms = [random_hermitian(4, rng) for _ in range(2)]
    exact = np.linalg.eigvalsh(np.kron(terms[0], np.eye(2)) + np.kron(np.eye(2), terms[1]))[0]
    for scale in (1e-180, 1e154):
        result = Problem.chain(3, [term * scale for term in terms]).solve("1", 20)
        assert result.lower_bound / scale <= exact + 1e-9


def test_inputs_must_be_hermitian_and_are_copied():
    rng = np.random.default_rng(13)
    term = random_hermitian(4, rng)
    skewed = term.copy()
    skewed[0, 1] += 1e-5
    with pytest.raises(ValueError, match="not Hermitian"):
        Problem.chain(2, [skewed])

    problem = Problem.chain(2, [term])
    before = problem.solve("smooth", 50, eps=0.1).lower_bound
    term *= 3  # the problem keeps its own copy
    assert problem.solve("smooth", 50, eps=0.1).lower_bound == before
    assert problem.dual() == pytest.approx(np.linalg.eigvalsh(term / 3)[0], abs=1e-12)


def test_invalid_arguments_are_rejected():
    rng = np.random.default_rng(14)
    terms = [random_hermitian(4, rng) for _ in range(4)]
    node = random_hermitian(2, rng)
    with pytest.raises(ValueError, match="unknown nodes"):
        Problem.two_local([(0, 1)], terms[:1], {0: node, 7: node})
    with pytest.raises(ValueError, match="one entry per site"):
        Problem.chain(5, terms, [node] * 3, cluster=3)
    problem = Problem.chain(5, terms)
    with pytest.raises(ValueError, match="stop_patience"):
        problem.solve("smooth", 10, stop_tol=1e-3, stop_patience=0)
    with pytest.raises(ValueError, match="beta"):
        problem.evaluate(beta=-5.0)
