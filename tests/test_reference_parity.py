"""Iterates of the compiled solver against the authors' Python implementation.

Needs the reference package, which is not on PyPI:
    pip install git+https://github.com/rick1924/gse-message-passing@c4197b0
"""

import numpy as np
import pytest

from gsemp import Problem

graph_mp = pytest.importorskip("mp.graph_mp", reason="reference implementation not installed")


def reference_graph(instance):
    edges, edge_terms, node_terms = instance
    return graph_mp.InteractionGraph(
        edges, [h.copy() for h in edge_terms], [h.copy() for h in node_terms]
    )


def reference_start(instance, kind: str, seed: int):
    """The starting multipliers the reference draws, in message order."""
    graph = reference_graph(instance)
    graph.initialize_multipliers(kind, multiplier_rng=np.random.default_rng(seed))
    start = []
    for edge in graph.edges:
        start += [edge.multipliers[edge.i.id].copy(), edge.multipliers[edge.j.id].copy()]
    return start


@pytest.mark.parametrize("eps", [0.3, 0.02])
def test_smooth_method_matches_every_iteration(instance, eps):
    iters = 600
    best, best_iter, _, history = reference_graph(instance).solve(iters, "smooth", smooth_eps=eps)
    result = Problem.two_local(*instance).solve("smooth", iters, eps=eps)

    assert len(history) == len(result.dual_vals) == iters
    np.testing.assert_allclose(result.dual_vals, history, rtol=0, atol=1e-10)
    assert result.best_iter == best_iter
    assert result.best_dual == pytest.approx(best, abs=1e-10)


@pytest.mark.parametrize(
    ("method", "step"), [("1", 0.05), ("2", 0.01), ("3", 0.5), ("momentum", 0.05)]
)
def test_subgradient_methods_match_early_iterations(instance, method, step):
    """Agreement over a short horizon.

    These methods move along ground-state projectors, which jump when two
    eigenvalues cross, so a difference of one rounding error can grow by many
    orders of magnitude. The reference run twice from starts 1e-15 apart
    separates in the same way (``test_reference_is_sensitive_to_rounding``).
    """
    iters = 40
    _, _, _, history = reference_graph(instance).solve(
        iters, method, step_size=step, multiplier_rng=np.random.default_rng(3)
    )
    start = reference_start(instance, "sparse", 3)
    result = Problem.two_local(*instance).solve(method, iters, step_size=step, init=start)

    np.testing.assert_allclose(result.dual_vals, history, rtol=0, atol=1e-8)


def test_reference_is_sensitive_to_rounding():
    """The reference, run twice from starts 1e-15 apart, separates by far more."""
    edges = [(i, i + 1) for i in range(11)]
    rng = np.random.default_rng(1)
    edge_terms = [graph_mp.random_hermitian_dense(4, rng) for _ in edges]
    node_terms = [graph_mp.random_hermitian_dense(2, rng) for _ in range(12)]

    def run(shift):
        graph = reference_graph((edges, edge_terms, node_terms))
        graph.initialize_multipliers("sparse", multiplier_rng=np.random.default_rng(7))
        edge = graph.edges[3]
        edge.multipliers[edge.i.id] = edge.multipliers[edge.i.id] + shift * np.eye(2)
        values = [graph._compute_dual_value()]
        for k in range(1, 400):
            values.append(graph.update_multipliers_choose_grad(0.05, "1", k))
        return np.array(values)

    assert np.abs(run(0.0) - run(1e-15)).max() > 1e-6


def test_stopping_rule_matches(instance):
    kwargs = dict(stop_tol=1e-3, stop_patience=50)
    _, _, _, history = reference_graph(instance).solve(5000, "smooth", smooth_eps=0.3, **kwargs)
    result = Problem.two_local(*instance).solve("smooth", 5000, eps=0.3, **kwargs)

    assert result.stopped_early
    assert len(result.dual_vals) == len(history) < 5000
