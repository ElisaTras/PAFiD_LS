from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass
class ExperimentRecord:
    problem_name:   str
    n:              int
    g_name:         str
    solver:         str

    x0:             np.ndarray
    x_opt:          np.ndarray
    F_x0:           float
    F_opt:          float

    n_evals:        int
    n_f_evals:      int
    n_F_evals:      int
    n_iter:         int
    elapsed_s:      float

    converged:      bool
    budget_reached: bool
    msg:            str

    p_norm:           float
    rho_final:        float
    lambda_min_final: float

    history_F:      list[float] = field(default_factory=list)
    history_evals:  list[int]   = field(default_factory=list)

    F_gap:          float = np.nan

    seed:           int | None = None
    params:         dict[str, Any] = field(default_factory=dict)
