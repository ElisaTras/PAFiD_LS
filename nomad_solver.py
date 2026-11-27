from __future__ import annotations
import numpy as np
from typing import Callable
from PAFiD_LS import AlgorithmResult
from config import NOMAD_PARAMS, RANDOM_SEED
import PyNomad

_NONFINITE_F = 1e20


def run_nomad(F_obj:      Callable[[np.ndarray], float],
              x0:         np.ndarray,
              max_fev:    int) -> AlgorithmResult:

    x0 = np.asarray(x0, dtype=float)
    n = len(x0)
    history_F: list[float] = []
    history_evals: list[int] = []
    n_evals = [0]
    best_F  = [np.inf]
    best_x  = [x0.copy()]

    def bb(x_nomad) -> bool:
        x = np.array([x_nomad.get_coord(i) for i in range(n)], dtype=float)
        val = float(F_obj(x))
        if not np.isfinite(val):
            val = _NONFINITE_F
        n_evals[0] += 1
        if val < best_F[0]:
            best_F[0] = val
            best_x[0] = x.copy()
        history_F.append(val)
        history_evals.append(n_evals[0])
        x_nomad.setBBO(str(val).encode("UTF-8"))
        return True


    params = [
        "BB_INPUT_TYPE * R",
        f"DIMENSION {n}",
        "BB_OUTPUT_TYPE OBJ",
        f"MAX_BB_EVAL {int(max_fev)}",
        f"DISPLAY_DEGREE {NOMAD_PARAMS['display_degree']}",
        "LH_SEARCH 0 0",
        f"X0 ( {' '.join(repr(float(v)) for v in x0)} )",
        f"DIRECTION_TYPE {NOMAD_PARAMS['poll_direction_type']}",
        "SPECULATIVE_SEARCH false",
        "NM_SEARCH false",
        "QUAD_MODEL_SEARCH false",
        "SGTELIB_MODEL_SEARCH false",
        f"EVAL_QUEUE_SORT {NOMAD_PARAMS['eval_queue_sort']}",
    ]

    PyNomad.setSeed(RANDOM_SEED)
    result = PyNomad.optimize(bb, [], [], [], params)

    x_raw = result.get("x_single_best", result.get("x_best", []))
    F_out = float(result.get("f_single_best", result.get("f_best", np.inf)))
    x_out = np.array(x_raw, dtype=float) if len(x_raw) == n else best_x[0].copy()
    run_flag = result.get("run_flag")
    if not np.isfinite(F_out) or best_F[0] < F_out:
        x_out, F_out = best_x[0], best_F[0]

    return AlgorithmResult(
        x_opt          = x_out,
        F_opt          = F_out,
        n_iter         = 0,
        n_f_calls      = 0,
        n_F_calls      = n_evals[0],
        total_evals    = n_evals[0],
        converged      = (run_flag == 1),
        budget_reached = (n_evals[0] >= max_fev),
        msg            = f"NOMAD: {result.get('stop_reason', '')} (run_flag={run_flag})",
        history_F      = history_F,
        history_evals  = history_evals,
    )
