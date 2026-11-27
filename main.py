from __future__ import annotations
import os
import time

from config import (MAX_FEV, G_VARIANTS,
                    get_run_dir, save_config_snapshot)
from problems import load_problems
from test_framework import run_all_tests
from results_io import save_run_results, print_summary_table, save_summary_csv
from performance_profiles import run_analysis

# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
# >>> AGGIUNTA [versione NEW: config_new.py + PAFiD_LS_new.py (PAFiD-LS)]     >>>
# >>> Per tornare alla versione precedente eliminare tutto il blocco.        >>>
# USE_NEW_VERSION = True  -> PAFiD_LS_new.pafid_ls con i parametri di config_new
#                            (risultati in results/run_..._new)
# USE_NEW_VERSION = False -> comportamento originale (PAFiD_LS.py + config.py)
USE_NEW_VERSION = True

if USE_NEW_VERSION:
    import config_new
    import PAFiD_LS_new
    import test_framework
    import g_functions
    import nomad_solver
    import performance_profiles

    # nomi importati da config in main.py
    MAX_FEV, G_VARIANTS = config_new.MAX_FEV, config_new.G_VARIANTS
    get_run_dir, save_config_snapshot = (config_new.get_run_dir,
                                         config_new.save_config_snapshot)
    # algoritmo e parametri usati da test_framework.py
    test_framework.pafid_ls     = PAFiD_LS_new.pafid_ls
    test_framework.ALG_PARAMS   = config_new.ALG_PARAMS
    test_framework.NOMAD_PARAMS = config_new.NOMAD_PARAMS
    test_framework.RANDOM_SEED  = config_new.RANDOM_SEED
    # altri moduli che leggono da config.py
    g_functions.get_weights      = config_new.get_weights
    nomad_solver.NOMAD_PARAMS    = config_new.NOMAD_PARAMS
    nomad_solver.RANDOM_SEED     = config_new.RANDOM_SEED
    performance_profiles.PERFORMANCE_PROFILE_PARAMS = config_new.PERFORMANCE_PROFILE_PARAMS
    print("[main] Versione NEW: PAFiD_LS_new.py + config_new.py")
# <<< FINE AGGIUNTA [versione NEW]                                           <<<
# <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<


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
