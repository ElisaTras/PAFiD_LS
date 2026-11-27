from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Callable

from config import ALG_PARAMS


class MaxFevReached(Exception):
    pass


class FunctionEvaluator:
    def __init__(self,
                 f: Callable[[np.ndarray], float],
                 g: Callable[[np.ndarray], float],
                 max_fev: int):
        self._f = f
        self._g = g
        self.max_fev = int(max_fev)
        self.n_f_calls: int = 0
        self.n_F_calls: int = 0
        self.history_F: list[float] = []
        self.history_evals: list[int] = []

    @property
    def total_evals(self) -> int:
        return self.n_f_calls + self.n_F_calls

    def _check_budget(self) -> None:
        if self.total_evals >= self.max_fev:
            raise MaxFevReached(
                f"Budget esaurito: {self.total_evals}/{self.max_fev} valutazioni.")

    def eval_f(self, x: np.ndarray) -> float:
        self._check_budget()
        val = float(self._f(np.asarray(x, dtype=float)))
        self.n_f_calls += 1
        return val

    def eval_F(self, x: np.ndarray) -> float:
        self._check_budget()
        x = np.asarray(x, dtype=float)
        val = float(self._f(x)) + float(self._g(x))
        self.n_F_calls += 1
        self.history_F.append(val)
        self.history_evals.append(self.total_evals)
        return val


@dataclass
class AlgorithmResult:
    x_opt:          np.ndarray
    F_opt:          float
    n_iter:         int
    n_f_calls:      int
    n_F_calls:      int
    total_evals:    int
    converged:      bool
    budget_reached: bool
    msg:            str
    history_F:      list[float] = field(default_factory=list)
    history_evals:  list[int]   = field(default_factory=list)
    norm_p_final:     float = np.nan
    rho_final:        float = np.nan
    lambda_min_final: float = np.nan


def _fd_gradient(ev: FunctionEvaluator,
                 x: np.ndarray,
                 f_x: float,
                 rho: float) -> np.ndarray:
    n = len(x)
    d = np.empty(n, dtype=float)
    for i in range(n):
        x_pert = x.copy()
        x_pert[i] += rho
        d[i] = (ev.eval_f(x_pert) - f_x) / rho
    return d


def _line_search(ev: FunctionEvaluator,
                 x: np.ndarray,
                 F_x: float,
                 p: np.ndarray,
                 norm_p_sq: float,
                 lambda0: float,
                 l_min: float,
                 beta: float,
                 sigma: float,
                 tau: float) -> tuple[float, float] | tuple[None, None]:
    def accepted(F_trial: float, lam: float) -> bool:
        return F_trial <= F_x - sigma * lam * norm_p_sq

    lam = lambda0
    F_trial = ev.eval_F(x + lam * p)

    while not accepted(F_trial, lam) and lam > l_min:
        lam *= beta
        F_trial = ev.eval_F(x + lam * p)

    if not accepted(F_trial, lam):
        return None, None
    """
    if lam == lambda0:
        #MODIFICA
        global EXTRAP_COUNT
        #MODIFICA
        EXTRAP_COUNT += 1
        try:
            lam_ext = tau * lam
            F_ext = ev.eval_F(x + lam_ext * p)
            while accepted(F_ext, lam_ext):
                lam, F_trial = lam_ext, F_ext
                lam_ext = tau * lam
                F_ext = ev.eval_F(x + lam_ext * p)
        except MaxFevReached:
            pass
    """
   

    return lam, F_trial


def pafid_ls(f_obj:   Callable[[np.ndarray], float],
            g_obj:   Callable[[np.ndarray], float],
            prox_g:  Callable[[np.ndarray, float], np.ndarray],
            x0:      np.ndarray,
            max_fev: int) -> AlgorithmResult:
    p = ALG_PARAMS

    alpha       = float(p["alpha"])
    sigma       = float(p["sigma"])
    lambda0     = float(p["lambda0"])
    beta        = float(p["beta"])
    tau         = float(p["tau"])
    gamma_ls    = float(p["gamma_ls"])
    eta         = float(p["eta"])
    lam_min_k   = float(p["lambda_min_init"])
    h_k         = float(p["h0"])
    max_iter    = int(p["max_iter"])
    max_inner   = int(p["max_inner_iter"])
    stat_tol_sq = float(p["stationarity_tol_sq"])
    warm_boost  = float(p["lambda_warm_boost"])
    ref_c       = float(p["refinement_c"])

    x_k = np.asarray(x0, dtype=float).copy()
    ev  = FunctionEvaluator(f_obj, g_obj, max_fev)

    converged      = False
    budget_reached = False
    msg            = "max_iter raggiunto"
    k              = -1

    norm_p_last  = np.nan
    rho_last     = np.nan
    lam_min_last = np.nan

    lam_prev = lambda0

    F_k = ev.eval_F(x_k)

    for k in range(max_iter):
        rho_j  = h_k
        l_j    = lam_min_k
        lam0_k = min(lambda0, warm_boost * lam_prev)

        try:
            f_k = F_k - float(g_obj(x_k))

            for j in range(max_inner):
                d_j = _fd_gradient(ev, x_k, f_k, rho_j)
                x_tilde = prox_g(x_k - alpha * d_j, alpha)
                p_j = x_tilde - x_k
                norm_p_sq = float(np.dot(p_j, p_j))

                norm_p_last  = float(np.sqrt(norm_p_sq))
                rho_last     = rho_j
                lam_min_last = l_j

                if norm_p_sq < stat_tol_sq:
                    converged = True
                    msg = (f"Stazionarietà: ||p|| < {stat_tol_sq ** 0.5:.1e} "
                           f"(iter={k}, j={j})")
                    break

                if rho_j > ref_c * norm_p_last:
                    rho_j = eta * rho_j
                    continue

                lam_k, F_new = _line_search(ev, x_k, F_k, p_j, norm_p_sq,
                                            lam0_k, l_j, beta, sigma, tau)

                if lam_k is not None:
                    x_k = x_k + lam_k * p_j
                    F_k = F_new
                    lam_prev = lam_k
                    h_k = rho_j
                    #lam_min_k = l_j
                    lam_min_k = float(p["lambda_min_init"])
                    break

                rho_j  = eta * rho_j
                lam0_k = l_j
                l_j    = gamma_ls * l_j

            else:
                h_k = rho_j
                lam_min_k = l_j

        except MaxFevReached:
            budget_reached = True
            msg = f"Budget di valutazioni esaurito (iter={k})."
            break

        if converged:
            break

    return AlgorithmResult(
        x_opt            = x_k,
        F_opt            = F_k,
        n_iter           = k + 1,
        n_f_calls        = ev.n_f_calls,
        n_F_calls        = ev.n_F_calls,
        total_evals      = ev.total_evals,
        converged        = converged,
        budget_reached   = budget_reached,
        msg              = msg,
        history_F        = ev.history_F,
        history_evals    = ev.history_evals,
        norm_p_final     = norm_p_last,
        rho_final        = rho_last,
        lambda_min_final = lam_min_last,
    )
