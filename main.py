from __future__ import annotations
import os
import time

from config import (MAX_FEV, G_VARIANTS,
                    get_run_dir, save_config_snapshot)
from problems import load_problems
from test_framework import run_all_tests
from results_io import save_run_results, print_summary_table, save_summary_csv
from performance_profiles import run_analysis


def main() -> None:
    t_start = time.time()

    run_dir = get_run_dir()

    problems = load_problems(verbose=True)

    config_path = save_config_snapshot(run_dir, problems=problems)
    print(f"Configurazione salvata in: {config_path}")

    records = run_all_tests(problems=problems, max_fev=MAX_FEV,
                            g_variants=G_VARIANTS)

    print_summary_table(records)

    saved = save_run_results(records, run_dir)
    for kind, path in saved.items():
        print(f"  [{kind.upper()}]  {path}")

    analysis_dir = run_analysis(records, run_dir)
    csv_path = save_summary_csv(records, os.path.join(analysis_dir, "summary.csv"))
    print(f"  [CSV]  {csv_path}")

    elapsed = time.time() - t_start
    print(f"Esperimento completato in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
