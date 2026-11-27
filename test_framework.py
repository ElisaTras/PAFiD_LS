from __future__ import annotations
import time
import numpy as np

from experiment_record import ExperimentRecord
from config import ALG_PARAMS, NOMAD_PARAMS, RANDOM_SEED
from problems import ProblemWrapper
from g_functions import build_g_variants, GFunction
from PAFiD_LS import pafid_ls, AlgorithmResult
from nomad_solver import run_nomad


def _run_single(prob:    ProblemWrapper,
                g_name:  str,
                gf:      GFunction,
                max_fev: int) -> list[ExperimentRecord]:
    x0   = prob.x0.copy()
    F_x0 = prob.f(x0) + gf.g(x0)

    def F_composite(x: np.ndarray) -> float:
        return prob.f(x) + gf.g(x)

    runners = [
        ("PAFiD-LS",
         lambda: pafid_ls(prob.f, gf.g, gf.prox, x0, max_fev),
         {**ALG_PARAMS, "max_fev": max_fev}),
        ("NOMAD",
         lambda: run_nomad(F_composite, x0, max_fev),
         {**NOMAD_PARAMS, "max_fev": max_fev}),
    ]

    records = []
    for name, run, params in runners:
        t0 = time.perf_counter()
        try:
            res: AlgorithmResult = run()
        except Exception as exc:
            # run fallito: registrato con F_opt = nan (non risolto nei profili)
            msg = f"ERRORE: {type(exc).__name__}: {exc}"
            print(f"  [FAIL] {prob.name} {g_name} {name}: {msg}")
            res = AlgorithmResult(
                x_opt=x0.copy(), F_opt=np.nan, n_iter=0,
                n_f_calls=0, n_F_calls=0, total_evals=0,
                converged=False, budget_reached=False, msg=msg,
            )

        records.append(ExperimentRecord(
            problem_name     = prob.name,
            n                = prob.n,
            g_name           = g_name,
            solver           = name,
            x0               = x0.copy(),
            x_opt            = res.x_opt,
            F_x0             = F_x0,
            F_opt            = res.F_opt,
            n_evals          = res.total_evals,
            n_f_evals        = res.n_f_calls,
            n_F_evals        = res.n_F_calls,
            n_iter           = res.n_iter,
            elapsed_s        = time.perf_counter() - t0,
            converged        = res.converged,
            budget_reached   = res.budget_reached,
            msg              = res.msg,
            p_norm           = res.norm_p_final,
            rho_final        = res.rho_final,
            lambda_min_final = res.lambda_min_final,
            history_F        = list(res.history_F),
            history_evals    = list(res.history_evals),
            seed             = RANDOM_SEED,
            params           = {**params, "g_weight": gf.weight},
        ))
    return records


def run_all_tests(problems:   list[ProblemWrapper],
                  max_fev:    int,
                  g_variants: list[str]) -> list[ExperimentRecord]:
    all_records: list[ExperimentRecord] = []

    for prob in problems:
        g_map = build_g_variants(g_variants)
        for g_name, gf in g_map.items():
            recs = _run_single(prob, g_name, gf, max_fev)
            all_records.extend(recs)

    _update_f_gaps(all_records)
    print(f"\nTest completati: {len(all_records)} record totali.\n")
    return all_records


def _update_f_gaps(records: list[ExperimentRecord]) -> None:
    best: dict[tuple, float] = {}
    for r in records:
        key = (r.problem_name, r.g_name)
        if np.isfinite(r.F_opt) and r.F_opt < best.get(key, np.inf):
            best[key] = r.F_opt
    for r in records:
        ref = best.get((r.problem_name, r.g_name))
        r.F_gap = r.F_opt - ref if ref is not None else np.nan
