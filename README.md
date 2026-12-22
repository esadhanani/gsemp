# gsemp

A compiled implementation of the message passing algorithms of

> S.-K. Lin, R. Rivera Cardoso, R. Bondesan, *Local Relaxation Hierarchies for
> Quantum Ground State Energies: Convergence Guarantees and Message Passing
> Algorithms*, [arXiv:2609.40336](https://arxiv.org/abs/2609.40336).

The algorithms are theirs. This package is a C++17 kernel with a Python front
end. It reproduces the iterates of the authors'
[Python implementation](https://github.com/rick1924/gse-message-passing) and
runs 52 to 66 times faster on one thread in the timings below. It also covers the cluster relaxations
of Section 4.2 of the paper, for qubits.

```python
import numpy as np
from gsemp import Problem

XX = np.kron([[0, 1], [1, 0]], [[0, 1], [1, 0]]).astype(complex)
problem = Problem.chain(64, XX)            # or Problem.two_local(edges, terms)
result = problem.solve("smooth", 2000, eps=0.064)
result.lower_bound                         # certified lower bound on the energy
problem.dual(result.multipliers)           # the same bound, recomputed with NumPy
```

`pip install .` needs a C++17 compiler; `pip install ".[test]"` adds what the
tests use. The parity tests also need the authors' package.

## What the tests establish

- **Parity.** The smooth method matches the authors' implementation at every
  iteration to 1e-10 over 600 iterations, on a chain, a grid and an irregular
  graph. The subgradient variants match for the first 40 iterations only: after
  that both codes amplify rounding differences, and the authors' code run twice
  from starts 1e-15 apart separates in the same way.
- **Certificates.** Every reported bound is recomputed with NumPy from the
  returned multipliers, and checked against exact diagonalisation and against
  the same relaxation solved as a semidefinite program with CVXPY.
- **Clusters.** Iterates on three-site clusters match a separate NumPy
  transcription of Algorithm 2 to 1e-10, and clusters of 3 and 4 sites come
  within the smoothing tolerance of the SDP optimum.

## Timings

`python bench/benchmark.py`: random two-qubit terms, one thread, Apple M1 Max.
Seconds until the certified bound is within the target of the SDP optimum (the
optimum is needed to know when to stop, so this is time to accuracy).

| instance | target per site | gsemp | authors' code | Clarabel, solve only (CVXPY compile) |
| :-- | :-- | --: | --: | --: |
| chain, 64 sites | 1e-2 | 0.037 | 1.92 | 0.081 (1.04) |
| chain, 64 sites | 1e-3 | 0.203 | 11.3 | 0.081 (1.04) |
| chain, 1024 sites | 1e-3 | 3.51 | not timed | 1.67 (21.1) |
| grid, 8 x 8 | 1e-2 | 0.133 | 7.29 | 0.167 (1.52) |
| grid, 8 x 8 | 1e-3 | 0.623 | 40.8 | 0.167 (1.52) |

All 14 rows are in `bench/results.csv`. Against Clarabel's own solve time, which
reaches about 1e-8, gsemp is level to 2.6 times faster at 1e-2 per site and 2 to
5 times slower at 1e-3. Step sizes and smoothing were not tuned. The authors'
code was timed up to 64 sites; at 256 its deep copy hits Python's recursion limit.

## Limits

- Qubits only. The eigensolver is a Jacobi method meant for small regions;
  clusters of four or more sites work but are slow, and CVXPY is faster there.
- No GPU. Threads help only above about 500 regions.
- `Problem.two_local` uses the same default step as the authors' code.

Written with an AI coding assistant; no code from the authors' repository is
included. To cite the method, cite the paper (see `CITATION.cff`). MIT licence.
