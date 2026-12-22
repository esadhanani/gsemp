"""The same relaxation as a semidefinite program, solved with CVXPY.

This is the baseline that the message passing methods are compared against. It
needs the optional dependency ``cvxpy``.
"""

from __future__ import annotations

import numpy as np

from .problem import Problem


def _program(problem: Problem):
    """One Hermitian variable per region, positive semidefinite with unit trace,
    and one partial-trace constraint per message."""
    import cvxpy as cp

    states = [cp.Variable((d, d), hermitian=True) for d in problem.dims]
    constraints = []
    for state in states:
        constraints += [state >> 0, cp.real(cp.trace(state)) == 1]
    for m, (parent, child) in enumerate(problem.messages):
        dim = problem.dims[child]
        idx = problem._maps[m].reshape(dim, -1)
        reduced = sum(states[parent][idx[:, r], :][:, idx[:, r]] for r in range(idx.shape[1]))
        constraints.append(reduced == states[child])
    energy = sum(
        cp.real(cp.trace(h @ state))
        for h, state in zip(problem.potentials, states)
        if np.any(h)
    )
    return cp.Problem(cp.Minimize(energy), constraints)


def solve_sdp(problem: Problem, solver: str = "CLARABEL", **solver_kwargs) -> float:
    """Optimal value of the relaxation described by ``problem``."""
    program = _program(problem)
    program.solve(solver=solver, **solver_kwargs)
    return float(program.value)


def solve_sdp_timed(problem: Problem, solver: str = "CLARABEL", **solver_kwargs) -> dict:
    """Like :func:`solve_sdp`, with the time CVXPY spent in each stage.

    Returns the optimal value, the seconds to build the program, the seconds
    CVXPY took to compile it for the solver, and the seconds the solver reports
    for the solve itself.
    """
    import time

    start = time.perf_counter()
    program = _program(problem)
    build = time.perf_counter() - start
    program.solve(solver=solver, **solver_kwargs)
    return {
        "value": float(program.value),
        "build_s": build,
        "compile_s": float(program.compilation_time or 0.0),
        "solve_s": float(program.solver_stats.solve_time or 0.0),
    }
