# PAFiD-LS

This repository contains the Python code used to produce the numerical
experiments of the paper

> **[Paper title]**
> [Authors]
> [Journal / arXiv identifier, year]

PAFiD-LS is a derivative-free proximal gradient method for composite problems
of the form

$$\min_{x \in \mathbb{R}^n} \; F(x) = f(x) + g(x),$$

where $f$ is smooth but only available through function evaluations and $g$ is
convex, possibly nonsmooth, with an easily computable proximal operator. The
gradient of $f$ is approximated by forward finite differences, and the step is
computed by a line search along the proximal direction. The code compares
PAFiD-LS with the direct-search solver [NOMAD](https://github.com/bbopt/nomad)
on a benchmark of CUTEst problems.

## Method

At iteration $k$, given the finite-difference step $h$, PAFiD-LS

1. computes the forward-difference approximation $d$ of $\nabla f(x_k)$;
2. computes the proximal point
   $\tilde x = \mathrm{prox}_{\alpha g}(x_k - \alpha d)$ and the direction
   $p = \tilde x - x_k$;
3. stops if $\|p\|^2 < 10^{-10}$;
4. reduces $h \leftarrow \eta h$ if $h > c\,\|p\|$ (refinement step);
5. otherwise performs a backtracking line search with sufficient decrease
   condition $F(x_k + \lambda p) \le F(x_k) - \sigma \lambda \|p\|^2$, with an
   expansion phase when the initial step is accepted. If the line search
   fails, $h$ and the minimum step size are reduced and the direction is
   recomputed.

All parameter values are listed in `ALG_PARAMS` in `config.py`.

NOMAD (version 4) is run through its Python interface PyNomad as a pure MADS
poll method (`ORTHO 2N` directions), with all search steps disabled.

## Test problems

The smooth part $f$ is taken from 25 unconstrained
[CUTEst](https://github.com/ralna/CUTEst) problems:

| Problem    | $n$ | Problem    | $n$ | Problem    | $n$ |
|------------|----:|------------|----:|------------|----:|
| ARGLINA    |  10 | FMINSURF   |  16 | QUARTC     |  25 |
| CHNROSNB   |  25 | HILBERTA   |  10 | SPARSQUR   |  10 |
| CHNRSNBM   |  25 | NCB20B     |  21 | STRTCHDV   |  10 |
| CRAGGLVY   |  10 | NONDIA     |  20 | TQUARTIC   |  10 |
| DIXMAANA1  |  15 | OSCIGRAD   |  15 | TRIDIA     |  20 |
| DIXMAANB   |  15 | PENALTY1   |  10 | VANDANMSLS |  22 |
| DIXON3DQ   |  10 | PENALTY2   |  10 | VARDIM     |  10 |
| DQDRTIC    |  10 | POWELLSG   |  16 |            |     |
| DQRTIC     |  10 | POWER      |  20 |            |     |

The nonsmooth part $g = w\,\phi$ is one of

| `g_variant` | $\phi(x)$ |
|-------------|-----------|
| `L1Norm`    | $\lVert x \rVert_1$ |
| `LinfNorm`  | $\lVert x \rVert_\infty$ |
| `Huber`     | $\sum_i \phi_\delta(x_i)$, Huber function with $\delta = 1$ |

with weight $w \in \{0.1, 1, 10\}$, for a total of $25 \times 3 \times 3 = 225$
problem instances. The starting point is the standard CUTEst one, and the SIF
parameters used for each problem are listed in `problems.py`.

## Requirements

The experiments were run with

- Python 3.14
- NumPy 2.5, pandas 3.0, Matplotlib 3.11
- [PyCUTEst](https://jfowkes.github.io/pycutest/) 1.8 (requires CUTEst,
  SIFDecode and the MASTSIF problem collection)
- [PyNomad](https://github.com/bbopt/nomad) 4.6 (`pip install PyNomadBBO`)

Any Python version >= 3.10 should work. PyCUTEst stores the compiled problems
in the directory given by the environment variable `PYCUTEST_CACHE`, which
defaults to `~/cutest_cache`.

## Reproducing the experiments

```bash
python main.py
```

runs PAFiD-LS and NOMAD on all 225 instances and produces the performance and
data profiles. Both solvers have the same budget of `MAX_FEV = 10000` function
evaluations, where each evaluation of $f$ or of $F$ counts as one. All settings
(budget, algorithm parameters, $g$ variants and weights, profile accuracies)
are in `config.py`.

## Output

Each run writes to `results/run_<timestamp>_seed<seed>_fev<budget>/`:

```
config.txt            configuration and list of the problems used
records.pkl           list of ExperimentRecord objects, one per (problem, g, solver)
analysis/
  summary.csv         one row per (problem, g, solver)
  pp_acc<tau>.jpg     performance profiles
  dp_acc<tau>.jpg     data profiles
```

Profiles follow Moré and Wild [1] and are produced for
$\tau = 10^{-1}, \dots, 10^{-8}$. A solver solves a problem when it finds a
point $x$ with

$$F(x) \le F_{\text{best}} + \tau \bigl(F(x_0) - F_{\text{best}}\bigr),$$

where $F_{\text{best}}$ is the lowest value found by either solver. In the data
profiles the budget is measured in simplex gradients,
$\kappa = \text{evaluations} / (n + 1)$.

In `summary.csv`, `final_p_norm`, `final_rho` and `final_lambda_min` are
$\|p\|$, the finite-difference step and the minimum line-search step of the
last inner iteration of PAFiD-LS. They are not defined for NOMAD.

## Repository structure

| File | Content |
|------|---------|
| `main.py` | Entry point: runs the experiments and the analysis |
| `config.py` | All experimental settings |
| `PAFiD_LS.py` | The PAFiD-LS algorithm |
| `nomad_solver.py` | NOMAD interface |
| `problems.py` | CUTEst test problems |
| `g_functions.py` | Nonsmooth terms $g$ and their proximal operators |
| `test_framework.py` | Runs every solver on every (problem, $g$) pair |
| `experiment_record.py` | Data structure for a single run |
| `results_io.py` | Saving of results and summary table |
| `performance_profiles.py` | Performance and data profiles |

## Citation

If you use this code, please cite

```bibtex
@article{PAFiDLS,
  title   = {[Paper title]},
  author  = {[Authors]},
  journal = {[Journal]},
  year    = {[Year]}
}
```

## References

[1] J. J. Moré and S. M. Wild, *Benchmarking derivative-free optimization
algorithms*, SIAM Journal on Optimization, 20(1):172–191, 2009.
