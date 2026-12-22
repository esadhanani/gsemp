import numpy as np
import pytest


def random_hermitian(dim: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    return (a + a.conj().T) / 2


CHAIN = [(i, i + 1) for i in range(9)]
GRID = [(3 * r + c, 3 * r + c + 1) for r in range(3) for c in range(2)] + [
    (3 * r + c, 3 * r + c + 3) for r in range(2) for c in range(3)
]
# Unsorted, non-contiguous labels, a triangle and nodes of degree one to four.
IRREGULAR = [(7, 2), (2, 11), (11, 7), (11, 4), (4, 30), (2, 30), (30, 5)]
GRAPHS = {"chain": CHAIN, "grid": GRID, "irregular": IRREGULAR}


@pytest.fixture(params=sorted(GRAPHS))
def instance(request):
    """A random two-local Hamiltonian: (edges, edge terms, node terms)."""
    edges = GRAPHS[request.param]
    rng = np.random.default_rng(len(edges))
    nodes = sorted({v for e in edges for v in e})
    return (
        edges,
        [random_hermitian(4, rng) for _ in edges],
        [random_hermitian(2, rng) for _ in nodes],
    )
