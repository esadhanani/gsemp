"""Problem description and solver front end."""

from __future__ import annotations

import os
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

from . import _core

_ALIASES = {
    "constant_step": "1",
    "constant_length": "2",
    "diminishing": "3",
}
_METHODS = ("1", "2", "3", "momentum", "smooth")


def _index_map(parent: tuple, child: tuple) -> np.ndarray:
    """Basis index of the parent for each (child index, index of the rest).

    The first site of a region is the most significant bit of its basis index,
    as in ``np.kron(first, second)``.
    """
    k = len(parent)
    position = {site: k - 1 - i for i, site in enumerate(parent)}  # bit of each site
    child_bits = [position[site] for site in child]
    rest_bits = [position[site] for site in parent if site not in child]
    out = np.empty(2**k, dtype=np.int64)
    n_rest = 2 ** len(rest_bits)
    for c in range(2 ** len(child_bits)):
        for r in range(n_rest):
            index = 0
            for j, bit in enumerate(child_bits):
                index |= ((c >> (len(child_bits) - 1 - j)) & 1) << bit
            for j, bit in enumerate(rest_bits):
                index |= ((r >> (len(rest_bits) - 1 - j)) & 1) << bit
            out[c * n_rest + r] = index
    return out


def _threads(requested) -> int:
    """Clamp a thread request to the cores this machine has (at least one)."""
    return max(1, min(int(requested), os.cpu_count() or 1, 64))


def _hermitian(matrix, dim: int, what: str) -> np.ndarray:
    """Return a private, exactly Hermitian copy of ``matrix``."""
    a = np.array(matrix, dtype=complex)
    if a.shape != (dim, dim):
        raise ValueError(f"{what} must have shape ({dim}, {dim}), got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{what} has entries that are not finite")
    if np.abs(a - a.conj().T).max(initial=0.0) > 1e-12 * max(1.0, np.abs(a).max(initial=0.0)):
        raise ValueError(f"{what} is not Hermitian")
    return (a + a.conj().T) / 2


@dataclass(frozen=True)
class Result:
    """Outcome of :meth:`Problem.solve`.

    Attributes:
        lower_bound: The largest value of the dual function seen. It is a lower
            bound on the optimum of the relaxation, and so on the ground-state
            energy, whether or not the method has converged.
        lower_bound_iter: The iteration that produced ``lower_bound``.
        multipliers: The multipliers at which ``lower_bound`` holds, one matrix
            per message. :meth:`Problem.dual` recomputes the bound from them.
        states: The region states at those multipliers, one matrix per region.
        dual_vals: The objective tracked by the method at each iteration: the
            dual function, or the smoothed dual function for ``"smooth"``. Entry
            zero is the dual function at the starting point, and entry ``k`` is
            evaluated before update ``k``, as in the reference implementation,
            so the multipliers after the last update are not evaluated.
        best_dual: The largest entry of ``dual_vals``.
        best_iter: The position of ``best_dual`` in ``dual_vals``.
        lower_bounds: The dual function at the point each iteration evaluates,
            which for ``"smooth"`` is the extrapolated point of the accelerated
            scheme. Every entry is a valid lower bound.
        final_multipliers: The multipliers after the last update.
        stopped_early: Whether the stopping rule ended the run.
    """

    lower_bound: float
    lower_bound_iter: int
    multipliers: list[np.ndarray]
    states: list[np.ndarray]
    dual_vals: np.ndarray
    best_dual: float
    best_iter: int
    lower_bounds: np.ndarray
    final_multipliers: list[np.ndarray]
    stopped_early: bool


class Problem:
    """A local relaxation of the ground-state energy of a qubit Hamiltonian.

    Args:
        regions: The clusters of sites, each a tuple of site labels. The first
            site of a region is the first tensor factor of its matrices.
        potentials: One Hermitian matrix per region, of size ``2**len(region)``,
            or ``None`` for zero. Their sum over regions is the Hamiltonian.
        messages: Pairs ``(parent, child)`` of region indices. Each requires the
            state of ``parent`` to reduce to the state of ``child``, whose sites
            must be a proper subset of the sites of ``parent``.
        lipschitz_factor: The default Lipschitz bound of the smooth method is
            ``beta * lipschitz_factor``. By default the factor is half the
            constant of Theorem 7 of the paper.
    """

    def __init__(
        self,
        regions: Sequence[Sequence[Hashable]],
        potentials: Sequence[np.ndarray | None],
        messages: Sequence[tuple[int, int]],
        lipschitz_factor: float | None = None,
    ) -> None:
        self.regions = [tuple(region) for region in regions]
        if len(potentials) != len(self.regions):
            raise ValueError("need one potential per region")
        for region in self.regions:
            if len(set(region)) != len(region) or not region:
                raise ValueError(f"region {region} is empty or repeats a site")
        self.dims = [2 ** len(region) for region in self.regions]
        self.potentials = [
            np.zeros((d, d), dtype=complex) if h is None else _hermitian(h, d, f"potential {r}")
            for r, (h, d) in enumerate(zip(potentials, self.dims))
        ]
        self.messages = [(int(p), int(c)) for p, c in messages]
        maps = []
        for parent, child in self.messages:
            if not (0 <= parent < len(self.regions) and 0 <= child < len(self.regions)):
                raise ValueError(f"message ({parent}, {child}) refers to an unknown region")
            if not set(self.regions[child]) < set(self.regions[parent]):
                raise ValueError(
                    f"region {self.regions[child]} is not a proper subset of {self.regions[parent]}"
                )
            maps.append(_index_map(self.regions[parent], self.regions[child]))
        self._maps = maps
        self._message_dims = [self.dims[child] for _, child in self.messages]
        self._offsets = np.concatenate(([0], np.cumsum([d * d for d in self._message_dims])))
        self._region_offsets = np.concatenate(([0], np.cumsum([d * d for d in self.dims])))
        flat = (
            np.concatenate([h.ravel() for h in self.potentials])
            if self.potentials
            else np.zeros(0, dtype=complex)
        )
        self._core = _core.Core(
            self.dims,
            flat,
            [p for p, _ in self.messages],
            [c for _, c in self.messages],
            maps,
        )
        #: Sum of the logarithms of the region dimensions (Gamma in the paper).
        self.log_dim = float(sum(np.log(d) for d in self.dims))
        if lipschitz_factor is None:
            lipschitz_factor = self._theorem_7_constant() / 2
        self.lipschitz_factor = float(lipschitz_factor)

    def _theorem_7_constant(self) -> float:
        """max over messages e -> f of m_f + m_e D_e / D_f, with m the degree."""
        degree = [0] * len(self.regions)
        for parent, child in self.messages:
            degree[parent] += 1
            degree[child] += 1
        return max(
            (
                degree[c] + degree[p] * self.dims[p] / self.dims[c]
                for p, c in self.messages
            ),
            default=1.0,
        )

    @classmethod
    def two_local(
        cls,
        edges: Sequence[tuple[Hashable, Hashable]],
        edge_potentials: np.ndarray | Sequence[np.ndarray],
        node_potentials: np.ndarray | Sequence[np.ndarray] | dict | None = None,
    ) -> Problem:
        """First level of the hierarchy: one state per edge and one per node.

        The arguments follow ``InteractionGraph`` of the reference
        implementation: a single matrix is used for every edge or node, and a
        list of node potentials is matched to the sorted node labels.

        Regions are the edges in the given order, then the nodes in sorted
        order. Messages ``2 * e`` and ``2 * e + 1`` go from edge ``e`` to its
        first and second node. The default Lipschitz bound is the one the
        reference implementation uses, ``beta * (max degree + 2)``. That is twice
        the constant of Theorem 5 of the paper, so the default step is half the
        one the theorem allows; pass ``lipschitz`` to :meth:`solve` to change it.
        The general constructor uses the constant of Theorem 7 instead.
        """
        edges = [tuple(edge) for edge in edges]
        nodes = sorted({node for edge in edges for node in edge})
        if isinstance(edge_potentials, np.ndarray) and edge_potentials.ndim == 2:
            edge_potentials = [edge_potentials] * len(edges)
        if node_potentials is None:
            node_list = [None] * len(nodes)
        elif isinstance(node_potentials, dict):
            if unknown := set(node_potentials) - set(nodes):
                raise ValueError(f"node potentials given for unknown nodes {sorted(map(repr, unknown))}")
            node_list = [node_potentials.get(node) for node in nodes]
        elif isinstance(node_potentials, np.ndarray) and node_potentials.ndim == 2:
            node_list = [node_potentials] * len(nodes)
        else:
            node_list = list(node_potentials)
        if len(edge_potentials) != len(edges) or len(node_list) != len(nodes):
            raise ValueError("need one potential per edge and per node")
        position = {node: len(edges) + k for k, node in enumerate(nodes)}
        messages = []
        degree = dict.fromkeys(nodes, 0)
        for e, (i, j) in enumerate(edges):
            messages += [(e, position[i]), (e, position[j])]
            degree[i] += 1
            degree[j] += 1
        problem = cls(
            edges + [(node,) for node in nodes],
            list(edge_potentials) + node_list,
            messages,
            lipschitz_factor=max(degree.values(), default=0) + 2,
        )
        problem.nodes = nodes
        problem.edges = edges
        return problem

    @classmethod
    def chain(
        cls,
        n: int,
        edge_potentials: np.ndarray | Sequence[np.ndarray],
        node_potentials: np.ndarray | Sequence[np.ndarray] | None = None,
        cluster: int = 2,
    ) -> Problem:
        """Open chain of ``n`` qubits with clusters of ``cluster`` consecutive sites.

        ``cluster=2`` is :meth:`two_local` on the chain. For larger clusters the
        regions are the intervals of ``cluster`` sites and the overlaps of
        neighbouring intervals, and each Hamiltonian term is placed in the first
        interval that contains it.
        """
        if isinstance(edge_potentials, np.ndarray) and edge_potentials.ndim == 2:
            edge_potentials = [edge_potentials] * (n - 1)
        if isinstance(node_potentials, np.ndarray) and node_potentials.ndim == 2:
            node_potentials = [node_potentials] * n
        if len(edge_potentials) != n - 1:
            raise ValueError("need one potential per edge of the chain")
        if node_potentials is not None and (
            isinstance(node_potentials, dict) or len(node_potentials) != n
        ):
            raise ValueError("node potentials of a chain must be a list with one entry per site")
        if cluster == 2:
            return cls.two_local([(i, i + 1) for i in range(n - 1)], edge_potentials, node_potentials)
        if not 3 <= cluster <= n:
            raise ValueError("cluster must be between 2 and n")
        t = cluster
        count = n - t + 1
        big = [np.zeros((2**t, 2**t), dtype=complex) for _ in range(count)]
        for i, h in enumerate(edge_potentials):
            start = min(i, count - 1)
            left, right = i - start, t - (i - start) - 2
            big[start] += np.kron(np.kron(np.eye(2**left), _hermitian(h, 4, f"edge {i}")), np.eye(2**right))
        if node_potentials is not None:
            for i, h in enumerate(node_potentials):
                start = min(i, count - 1)
                left, right = i - start, t - (i - start) - 1
                big[start] += np.kron(np.kron(np.eye(2**left), _hermitian(h, 2, f"node {i}")), np.eye(2**right))
        regions = [tuple(range(i, i + t)) for i in range(count)]
        regions += [tuple(range(i + 1, i + t)) for i in range(count - 1)]
        messages = []
        for i in range(count - 1):
            messages += [(i, count + i), (i + 1, count + i)]
        return cls(regions, big + [None] * (count - 1), messages)

    # ------------------------------------------------------------------ helpers

    def _pack(self, multipliers) -> np.ndarray:
        if multipliers is None:
            return np.zeros(int(self._offsets[-1]), dtype=complex)
        if len(multipliers) != len(self.messages):
            raise ValueError("need one multiplier per message")
        parts = [
            _hermitian(nu, d, f"multiplier {m}").ravel()
            for m, (nu, d) in enumerate(zip(multipliers, self._message_dims))
        ]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=complex)

    def _unpack(self, flat: np.ndarray, offsets: np.ndarray, dims: list[int]) -> list[np.ndarray]:
        return [
            flat[offsets[k] : offsets[k + 1]].reshape(d, d).copy() for k, d in enumerate(dims)
        ]

    def evaluate(self, multipliers=None, beta: float | None = None, threads: int = 1):
        """Dual value, region states and gradient at the given multipliers.

        With ``beta`` the smoothed dual function is used and the states are Gibbs
        states at inverse temperature ``beta``; otherwise they are ground-state
        projectors and the gradient is a subgradient.

        Returns:
            ``(value, states, gradient)``, with one state per region and one
            gradient matrix per message.
        """
        if beta is not None and beta < 0:
            raise ValueError("beta must not be negative")
        value, _, mu, grad = self._core.evaluate(
            self._pack(multipliers), beta or 0.0, _threads(threads)
        )
        return (
            value,
            self._unpack(mu, self._region_offsets, self.dims),
            self._unpack(grad, self._offsets, self._message_dims),
        )

    def dual(self, multipliers=None) -> float:
        """The dual function, computed with NumPy only.

        For any Hermitian multipliers this is a lower bound on the optimum of the
        relaxation. It does not use the compiled kernel, so it checks a bound
        returned by :meth:`solve` independently.
        """
        nus = [np.asarray(nu, dtype=complex) for nu in multipliers] if multipliers is not None else [
            np.zeros((d, d), dtype=complex) for d in self._message_dims
        ]
        total = 0.0
        effective = [h.copy() for h in self.potentials]
        for m, (parent, child) in enumerate(self.messages):
            nu = 0.5 * (nus[m] + nus[m].conj().T)
            effective[child] += nu
            idx = self._maps[m].reshape(self.dims[child], -1)
            for rest in range(idx.shape[1]):
                effective[parent][np.ix_(idx[:, rest], idx[:, rest])] -= nu
        for matrix in effective:
            total += float(np.linalg.eigvalsh(matrix)[0])
        return total

    def solve(
        self,
        method: str = "smooth",
        num_iters: int = 1000,
        *,
        step_size: float = 0.2,
        momentum_coeff: float = 0.9,
        momentum_exp: float = 0.5,
        eps: float = 1e-2,
        beta: float | None = None,
        lipschitz: float | None = None,
        stop_tol: float | None = None,
        stop_patience: int = 100,
        init: Sequence[np.ndarray] | None = None,
        threads: int = 1,
        warm_start: bool = True,
    ) -> Result:
        """Maximise the dual function by message passing.

        Args:
            method: ``"smooth"`` for accelerated gradient ascent on the
                entropy-smoothed dual (Algorithm 2 of the paper); ``"1"`` or
                ``"constant_step"``, ``"2"`` or ``"constant_length"``, ``"3"`` or
                ``"diminishing"`` for the subgradient method with that step rule
                (Algorithm 1); ``"momentum"`` for the heavy-ball variant.
            num_iters: Length of the returned history. The starting point counts
                as the first entry, so ``num_iters - 1`` updates are made.
            step_size: Step of the subgradient and momentum methods.
            momentum_coeff: Weight of the previous step in ``"momentum"``.
            momentum_exp: ``"momentum"`` scales the step by ``1 / k**momentum_exp``.
            eps: Target error of the smooth method on the total energy. Sets
                ``beta = 2 * log_dim / eps`` unless ``beta`` is given.
            beta: Inverse temperature of the smoothing.
            lipschitz: Lipschitz bound of the smooth method. Defaults to
                ``beta * lipschitz_factor``.
            stop_tol: Stop once the tracked objective has moved by less than this
                over the last ``stop_patience`` iterations.
            stop_patience: Window of the stopping rule.
            init: Starting multipliers, one Hermitian matrix per message. Zero by
                default.
            threads: Number of threads, capped at the number of cores. The result
                does not depend on it.
            warm_start: Start each eigendecomposition from the eigenvectors of
                the previous iteration. Faster; changes results only at the
                level of rounding.
        """
        method = _ALIASES.get(method, method)
        if method not in _METHODS:
            raise ValueError(f"unknown method {method!r}")
        if num_iters < 1:
            raise ValueError("num_iters must be at least 1")
        if stop_patience < 1:
            raise ValueError("stop_patience must be at least 1")
        if beta is not None and beta <= 0:
            raise ValueError("beta must be positive")
        if method == "smooth":
            if beta is None:
                beta = 2 * self.log_dim / eps
            if lipschitz is None:
                lipschitz = beta * self.lipschitz_factor
        out = self._core.solve(
            method,
            int(num_iters),
            float(step_size),
            float(momentum_coeff),
            float(momentum_exp),
            float(beta or 0.0),
            float(lipschitz or 0.0),
            stop_tol,
            int(stop_patience),
            self._pack(init),
            _threads(threads),
            bool(warm_start),
        )
        return Result(
            lower_bound=out["lower_bound"],
            lower_bound_iter=out["lower_bound_iter"],
            multipliers=self._unpack(out["multipliers"], self._offsets, self._message_dims),
            states=self._unpack(out["states"], self._region_offsets, self.dims),
            dual_vals=out["dual_vals"],
            best_dual=out["best_dual"],
            best_iter=out["best_iter"],
            lower_bounds=out["lower_bounds"],
            final_multipliers=self._unpack(
                out["final_multipliers"], self._offsets, self._message_dims
            ),
            stopped_early=out["stopped_early"],
        )
