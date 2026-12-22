"""Time to a target accuracy: message passing against CVXPY and the reference.

    python bench/benchmark.py --out bench/results.csv

What is measured, per instance (random two-qubit terms on a chain or a grid):

* CVXPY with Clarabel and with SCS at their default tolerances. Three times are
  reported separately: building the program, CVXPY compiling it, and the time
  the solver itself reports. Clarabel's value is taken as the optimum f*.
* gsemp, smooth method, one thread. The target is a certified lower bound
  within ``density * sites`` of f*. The number of iterations needed is found
  first; the reported time is then a fresh run of exactly that many iterations,
  including construction of the problem. The stopping point uses f*, which in
  practice is not known: read the gsemp column as time-to-accuracy, not as the
  time a user would wait without an oracle.
* The reference implementation (if installed, and if projected to finish within
  ``--reference-limit`` seconds), through its public ``InteractionGraph.solve``
  with the same parameters and the same number of iterations.

Rows where the starting point already meets the target are reported as
"trivial" and not timed.
"""

from __future__ import annotations

import argparse
import csv
import platform
import time
import warnings

import numpy as np

from gsemp import Problem
from gsemp.sdp import solve_sdp_timed

try:
    from mp.graph_mp import InteractionGraph
except ImportError:  # the reference implementation is optional
    InteractionGraph = None


def chain_edges(n):
    return [(i, i + 1) for i in range(n - 1)]


def grid_edges(side):
    horizontal = [(side * r + c, side * r + c + 1) for r in range(side) for c in range(side - 1)]
    vertical = [(side * r + c, side * (r + 1) + c) for r in range(side - 1) for c in range(side)]
    return horizontal + vertical


def random_terms(edges, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in edges:
        a = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        out.append((a + a.conj().T) / 2)
    return out


def instances(sizes_chain, sizes_grid):
    for n in sizes_chain:
        edges = chain_edges(n)
        yield f"chain n={n}", n, edges, random_terms(edges, n)
    for side in sizes_grid:
        edges = grid_edges(side)
        yield f"grid {side}x{side}", side * side, edges, random_terms(edges, side * side)


def timed(fn):
    start = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - start


def reference(edges, terms, nodes, iterations, eps):
    zero = [np.zeros((2, 2), dtype=complex) for _ in nodes]
    graph = InteractionGraph(edges, [h.copy() for h in terms], zero)
    (_, _, _, history), seconds = timed(lambda: graph.solve(iterations, "smooth", smooth_eps=eps))
    return seconds, np.asarray(history)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--chain", type=int, nargs="*", default=[16, 64, 256, 1024])
    parser.add_argument("--grid", type=int, nargs="*", default=[4, 8, 16])
    parser.add_argument("--density", type=float, nargs="*", default=[1e-2, 1e-3])
    parser.add_argument("--max-iters", type=int, default=40000)
    parser.add_argument("--reference-limit", type=float, default=60.0)
    parser.add_argument("--out", default="bench/results.csv")
    args = parser.parse_args()

    rows = []
    for name, n, edges, terms in instances(args.chain, args.grid):
        nodes = sorted({v for e in edges for v in e})
        problem = Problem.two_local(edges, terms)
        clarabel = solve_sdp_timed(problem, solver="CLARABEL")
        with warnings.catch_warnings():  # SCS may stop at its default accuracy
            warnings.simplefilter("ignore")
            scs = solve_sdp_timed(problem, solver="SCS")
        optimum = clarabel["value"]
        for density in args.density:
            eps = density * n
            target = optimum - eps
            probe = problem.solve("smooth", args.max_iters, eps=eps)
            reached = np.flatnonzero(probe.lower_bounds >= target)
            row = dict(
                instance=name, sites=n, density=density, sdp_optimum=optimum,
                scs_error_per_site=abs(scs["value"] - optimum) / n,
                clarabel_build_s=clarabel["build_s"], clarabel_compile_s=clarabel["compile_s"],
                clarabel_solve_s=clarabel["solve_s"], scs_compile_s=scs["compile_s"],
                scs_solve_s=scs["solve_s"], iterations=None, gsemp_s=None,
                gsemp_gap_per_site=None, reference_s=None, note="",
            )
            if reached.size == 0:
                row["note"] = f"target not reached in {args.max_iters} iterations"
            elif reached[0] == 0:
                row["note"] = "trivial: the starting point meets the target"
            else:
                iterations = int(reached[0]) + 1

                def run():
                    fresh = Problem.two_local(edges, terms)
                    return fresh.solve("smooth", iterations, eps=eps)

                result, seconds = timed(run)
                # certificate: the bound recomputed with NumPy from the multipliers
                assert abs(problem.dual(result.multipliers) - result.lower_bound) < 1e-8
                assert target <= result.lower_bound <= optimum + 1e-6 * n
                row.update(
                    iterations=iterations, gsemp_s=seconds,
                    gsemp_gap_per_site=(optimum - result.lower_bound) / n,
                )
                if InteractionGraph is not None:
                    few = min(iterations, 10)
                    try:
                        few_s, _ = reference(edges, terms, nodes, few, eps)
                    except RecursionError:  # its deep copy of a large graph
                        row["note"] = "reference: RecursionError"
                    else:
                        if few_s * iterations / few <= args.reference_limit:
                            ref_s, history = reference(edges, terms, nodes, iterations, eps)
                            assert np.allclose(history, result.dual_vals, rtol=0, atol=1e-8)
                            row["reference_s"] = ref_s
                        else:
                            row["note"] = "reference: over the time limit"
            rows.append(row)

            def fmt(x):
                return "     n/a" if x is None else f"{x:8.4f}"

            print(
                f"{name:12s} {density:<6g} iters {row['iterations']!s:>6} | Clarabel solve"
                f" {clarabel['solve_s']:8.4f} (+compile {clarabel['compile_s']:7.3f})"
                f" | SCS solve {scs['solve_s']:8.4f} | reference {fmt(row['reference_s'])}"
                f" | gsemp {fmt(row['gsemp_s'])} {row['note']}",
                flush=True,
            )

    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{platform.platform()}, {platform.processor()}; wrote {args.out}")


if __name__ == "__main__":
    main()
