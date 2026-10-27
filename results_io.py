from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd

from experiment_record import ExperimentRecord

RECORDS_PKL_FILENAME = "records.pkl"

SUMMARY_COLUMNS = [
    "problem", "n", "g_variant", "algorithm",
    "final_objective",
    "final_p_norm",
    "function_evaluations",
    "final_rho",
    "final_lambda_min",
    "converged", "budget_reached",
    "F_x0", "F_gap", "elapsed_s", "msg",
]

_PRINT_COLUMNS = ["problem", "g_variant", "algorithm", "final_objective",
                  "final_p_norm", "function_evaluations", "final_rho",
                  "final_lambda_min", "converged", "budget_reached"]


def summary_table(records: list[ExperimentRecord]) -> pd.DataFrame:
    rows = [{
        "problem":              r.problem_name,
        "n":                    r.n,
        "g_variant":            r.g_name,
        "algorithm":            r.solver,
        "final_objective":      r.F_opt,
        "final_p_norm":         r.p_norm,
        "function_evaluations": r.n_evals,
        "final_rho":            r.rho_final,
        "final_lambda_min":     r.lambda_min_final,
        "converged":            r.converged,
        "budget_reached":       r.budget_reached,
        "F_x0":                 r.F_x0,
        "F_gap":                r.F_gap,
        "elapsed_s":            r.elapsed_s,
        "msg":                  r.msg,
    } for r in records]
    df = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    return df.sort_values(["problem", "g_variant", "algorithm"]).reset_index(drop=True)


def save_summary_csv(records: list[ExperimentRecord], path: str) -> str:
    summary_table(records).to_csv(path, index=False, float_format="%.10g")
    return path


def print_summary_table(records: list[ExperimentRecord]) -> None:
    def sci(v: float) -> str:
        return f"{v:.3e}" if np.isfinite(v) else "N/A"

    df = summary_table(records)[_PRINT_COLUMNS]
    print(f"\n{'='*120}")
    print(df.to_string(index=False, na_rep="N/A", formatters={
        "final_objective":  lambda v: f"{v:.6e}",
        "final_p_norm":     sci,
        "final_rho":        sci,
        "final_lambda_min": sci,
    }))
    print(f"{'='*120}\n")


def save_run_results(records: list[ExperimentRecord],
                     run_dir: str) -> dict[str, str]:
    os.makedirs(run_dir, exist_ok=True)

    pkl_path = os.path.join(run_dir, RECORDS_PKL_FILENAME)
    with open(pkl_path, "wb") as fh:
        pickle.dump(records, fh, protocol=pickle.HIGHEST_PROTOCOL)

    return {"records": pkl_path}
