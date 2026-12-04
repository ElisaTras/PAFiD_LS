# PAFiD-LS

Proximal adaptive finite-difference method with line search.

## General Information

Implementation of the PAFiD-LS method proposed in

> Matteo Lapucci, Marco Sciandrone, Elisa Trasatti, *A Derivative-Free Proximal Gradient Method with Adaptive Finite-Difference Control*, [arXiv:2612.05823v1](https://arxiv.org/abs/2612.05823v1), 2026.

PAFiD-LS is designed to find stationary points of problems of the form

```
   minimize    F(x) = f(x) + g(x)
               x ∈ Rⁿ
```

where `f` is smooth but can only be accessed through function evaluations, and
`g` is convex, possibly nonsmooth, with an easily computable proximal operator.
At each iteration the gradient of `f` is approximated by forward finite
differences, a search direction is obtained from the proximal gradient step,
and the new iterate is computed by a backtracking line search with a sufficient
decrease condition. The finite-difference step is reduced adaptively, both when
it is too large compared to the length of the direction and when the line
search fails.

The repository contains the code to reproduce the numerical experiments of
the paper, where PAFiD-LS is compared with the direct-search solver
[NOMAD](https://github.com/bbopt/nomad) on a benchmark of CUTEst problems.

## Citation

If you have used our code for research purposes, please cite the publication
mentioned above. We provide the BibTeX entry:

```bibtex
@misc{lapucci2026derivativefreeproximalgradientmethod,
      title={A Derivative-Free Proximal Gradient Method with Adaptive Finite-Difference Control}, 
      author={Matteo Lapucci and Marco Sciandrone and Elisa Trasatti},
      year={2026},
      eprint={2612.05823},
      archivePrefix={arXiv},
      primaryClass={math.OC},
      url={https://arxiv.org/abs/2612.05823}, 
}
```

## Installation

The experiments were run in a [conda](https://docs.conda.io/) environment.

The packages are listed in [requirements.txt](requirements.txt). Open a
terminal in the project root folder and execute

```bash
conda create -n pafidls python=3.14
conda activate pafidls
pip install -r requirements.txt
```

PyCUTEst also requires a working installation of CUTEst, SIFDecode and the
MASTSIF problem collection, which are not Python packages: follow the
[PyCUTEst installation guide](https://jfowkes.github.io/pycutest/_build/html/install.html).

## Usage

To reproduce the experiments of the paper, run

```bash
python main.py
```

from the project root folder. The script runs PAFiD-LS and NOMAD on all
problem instances, saves the results and produces the performance and data
profiles. All settings are collected in [config.py](config.py).

Both solvers have the same budget of function evaluations; each evaluation of
`f` (finite differences) or of `F` (line search) counts as one. NOMAD (version
4) is run as a pure MADS poll method with `ORTHO 2N` directions, with all search
steps disabled.

### Output

Each run writes its results to `results/run_<timestamp>_seed<seed>_fev<budget>/`:

```
config.txt              snapshot of config.py and list of the problems used
records.pkl             list of ExperimentRecord objects, one per (problem, g, solver)
analysis/
  summary.csv           one row per (problem, g, solver)
  pp_acc<tau>.pdf       performance profiles
  dp_acc<tau>.pdf       data profiles
```

## Repository Structure

| File | Content |
|------|---------|
| [main.py](main.py) | Entry point: runs the experiments and the analysis |
| [requirements.txt](requirements.txt) | Python dependencies with the versions used in the paper |
| [config.py](config.py) | All experimental settings |
| [PAFiD_LS.py](PAFiD_LS.py) | The PAFiD-LS algorithm |
| [nomad_solver.py](nomad_solver.py) | Interface to NOMAD |
| [problems.py](problems.py) | CUTEst test problems |
| [g_functions.py](g_functions.py) | Nonsmooth terms `g` and their proximal operators |
| [test_framework.py](test_framework.py) | Runs every solver on every (problem, `g`) pair |
| [experiment_record.py](experiment_record.py) | Data structure for a single run |
| [results_io.py](results_io.py) | Saving of the results and summary table |
| [performance_profiles.py](performance_profiles.py) | Performance and data profiles |

## Contact

If you have any question, feel free to contact me:

Elisa Trasatti<br>
Dipartimento di Ingegneria Informatica, Automatica e Gestionale "Antonio Ruberti" ([DIAG](https://www.diag.uniroma1.it/))<br>
Sapienza University of Rome<br>
Email: elisa dot trasatti at uniroma1 dot it
