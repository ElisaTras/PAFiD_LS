from __future__ import annotations
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# MODIFICA: formatter per etichette 1, 2, 4, ... sull'asse log2 dei performance profile
from matplotlib.ticker import FormatStrFormatter

from experiment_record import ExperimentRecord
from config import PERFORMANCE_PROFILE_PARAMS

ACCURACIES: list[float] = PERFORMANCE_PROFILE_PARAMS["accuracies"]
R_MAX: float = PERFORMANCE_PROFILE_PARAMS["r_max"]
ALPHA_MAX: float = PERFORMANCE_PROFILE_PARAMS["alpha_max"]
ALPHA_NUM_POINTS: int = PERFORMANCE_PROFILE_PARAMS["alpha_num_points"]

SOLVER_STYLES: dict[str, dict] = {
    "PAFiD-LS":     {"color": "#000fb7", "ls": "-",  "lw": 2.2, "marker": "o"},
    "NOMAD":        {"color": "#fa0202", "ls": ":",  "lw": 2.0, "marker": "s"},
}


def _solve_costs(records: list[ExperimentRecord],
                 tau_acc: float
                 ) -> tuple[list[tuple], list[str], dict[tuple, int | None]]:
    groups: dict[tuple, list[ExperimentRecord]] = defaultdict(list)
    for r in records:
        groups[(r.problem_name, r.g_name)].append(r)

    problem_keys = sorted(groups)
    solvers = sorted({r.solver for r in records})
    cost: dict[tuple, int | None] = {}

    for key, group in groups.items():
        F_values = [r.F_opt for r in group if np.isfinite(r.F_opt)]
        if not F_values:
            continue
        F_best = min(F_values)
        for r in group:
            gap_total = r.F_x0 - F_best
            threshold = F_best + tau_acc * gap_total if gap_total > 0 else r.F_x0
            ev_solved = None
            if r.F_opt <= threshold:
                for Fh, eh in zip(r.history_F, r.history_evals):
                    if Fh <= threshold:
                        ev_solved = eh
                        break
                if ev_solved is None:
                    ev_solved = r.n_evals
            cost[(key[0], key[1], r.solver)] = ev_solved

    return problem_keys, solvers, cost


def compute_performance_profile(records: list[ExperimentRecord],
                                tau_acc: float
                                ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    problem_keys, solvers, cost = _solve_costs(records, tau_acc)
    ratios: dict[str, list[float]] = defaultdict(list)

    for pname, gname in problem_keys:
        costs = [cost.get((pname, gname, s)) for s in solvers]
        solved = [c for c in costs if c is not None]
        min_cost = min(solved) if solved else None
        for s, c in zip(solvers, costs):
            if c is None or not min_cost:
                ratios[s].append(np.inf)
            else:
                ratios[s].append(c / min_cost)

    # MODIFICA: griglia geometrica (punti uniformi su asse log) invece di lineare
    # alpha = np.linspace(1.0, R_MAX, 500)
    alpha = np.geomspace(1.0, R_MAX, ALPHA_NUM_POINTS)
    return {s: (alpha, np.array([np.mean(np.array(ratios[s]) <= a) for a in alpha]))
            for s in solvers}


def plot_performance_profiles(profiles: dict[str, tuple[np.ndarray, np.ndarray]],
                              out_path: str,
                              tau_acc: float) -> str:
    fig, ax = plt.subplots(figsize=(7, 5))
    for solver, (alpha, rho) in sorted(profiles.items()):
        st = SOLVER_STYLES[solver]
        ax.step(alpha, rho, where="post", label=solver, color=st["color"],
                linestyle=st["ls"], linewidth=st["lw"], marker=st["marker"],
                markevery=50, markersize=5)
    # MODIFICA: asse x in scala logaritmica base 2 (Dolan-Moré)
    # ax.set_xlabel(r"Performance ratio, $\alpha$", fontsize=12)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.set_xlabel(r"Performance ratio, $\alpha$ (log scale)", fontsize=12)
    ax.set_title(rf"$\tau = 10^{{{round(np.log10(tau_acc))}}}$", fontsize=11)
    ax.set_xlim(1.0, R_MAX)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=PERFORMANCE_PROFILE_PARAMS["profile_dpi"], bbox_inches="tight")
    plt.close(fig)
    return out_path


def compute_data_profile(records: list[ExperimentRecord],
                         tau_acc: float
                         ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    problem_keys, solvers, cost = _solve_costs(records, tau_acc)
    n_of: dict[tuple, int] = {(r.problem_name, r.g_name): r.n for r in records}
    n_probs = len(problem_keys)

    alpha = np.linspace(0.0, ALPHA_MAX, ALPHA_NUM_POINTS)
    profiles = {}
    for s in solvers:
        norm_costs = [cost.get((pname, gname, s)) / (n_of[(pname, gname)] + 1)
                      for pname, gname in problem_keys
                      if cost.get((pname, gname, s)) is not None]
        norm_costs = np.array(norm_costs)
        d = np.array([np.sum(norm_costs <= a) / n_probs for a in alpha])
        profiles[s] = (alpha, d)
    return profiles


def plot_data_profiles(profiles: dict[str, tuple[np.ndarray, np.ndarray]],
                       out_path: str,
                       tau_acc: float) -> str:
    fig, ax = plt.subplots(figsize=(7, 5))
    for solver, (alpha, d) in sorted(profiles.items()):
        st = SOLVER_STYLES[solver]
        ax.step(alpha, d, where="post", label=solver, color=st["color"],
                linestyle=st["ls"], linewidth=st["lw"], marker=st["marker"],
                markevery=100, markersize=5)
    ax.set_xlabel(r"Number of simplex gradients, $\kappa$", fontsize=12)
    ax.set_title(rf"$\tau = 10^{{{round(np.log10(tau_acc))}}}$", fontsize=11)
    ax.set_xlim(0.0, ALPHA_MAX)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=PERFORMANCE_PROFILE_PARAMS["profile_dpi"], bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_profiles(records: list[ExperimentRecord],
                      out_dir: str) -> None:
    for tau_acc in ACCURACIES:
        tag = f"{tau_acc:.0e}"
        pp = compute_performance_profile(records, tau_acc)
        plot_performance_profiles(
            pp, os.path.join(out_dir, f"pp_acc{tag}.pdf"), tau_acc)
        dp = compute_data_profile(records, tau_acc)
        plot_data_profiles(
            dp, os.path.join(out_dir, f"dp_acc{tag}.pdf"), tau_acc)


def run_analysis(records: list[ExperimentRecord],
                 run_dir: str) -> str:
    analysis_dir = os.path.join(run_dir, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    generate_profiles(records, analysis_dir)

    return analysis_dir
