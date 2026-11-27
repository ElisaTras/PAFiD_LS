import numpy as np
from dataclasses import dataclass, field
from typing import Callable

from config_new import ALG_PARAMS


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


def _check_params(alpha: float, sigma: float, beta: float, gamma: float,
                  eta: float, lambda0: float, l_min: float, l_max: float,
                  eps: float, C: float, c_prime: float) -> None:
    errors = []
    if not alpha > 0:
        errors.append("alpha > 0")
    if not 0 < sigma < 1.0 / alpha:
        errors.append("sigma in (0, 1/alpha)")
    for name, val in (("beta", beta), ("gamma", gamma), ("eta", eta)):
        if not 0 < val < 1:
            errors.append(f"{name} in (0, 1)")
    if not lambda0 > l_max >= l_min > 0:
        errors.append("lambda0 > l_max >= l_min > 0")
    if not (eps > 0 and C > 0 and c_prime > 0):
        errors.append("eps, C, c' > 0  (h_0 > 0, c_r > 0)")
    if errors:
        raise ValueError("Parametri PAFiD-LS non validi: " + "; ".join(errors))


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
                 lam: float,
                 l_j: float,
                 beta: float,
                 sigma: float) -> tuple[float, float] | tuple[None, None]:
    while lam >= l_j:
        F_trial = ev.eval_F(x + lam * p)
        if F_trial <= F_x - sigma * lam * norm_p_sq:
            return lam, F_trial
        lam *= beta
    return None, None


def pafid_ls(f_obj:   Callable[[np.ndarray], float],
            g_obj:   Callable[[np.ndarray], float],
            prox_g:  Callable[[np.ndarray, float], np.ndarray],
            x0:      np.ndarray,
            max_fev: int) -> AlgorithmResult:
    p = ALG_PARAMS

    alpha      = float(p["alpha"])
    sigma      = float(p["sigma"])
    lambda0    = float(p["lambda0"])
    warm_boost = float(p["lambda_warm_boost"])
    beta       = float(p["beta"])
    gamma      = float(p["gamma"])
    eta        = float(p["eta"])
    l_min      = float(p["l_min"])
    l_max      = float(p["l_max"])
    eps        = float(p["eps"])
    C          = float(p["C"])
    c_prime    = float(p["c_prime"])
    max_iter   = int(p["max_iter"])

    _check_params(alpha, sigma, beta, gamma, eta, lambda0,
                  l_min, l_max, eps, C, c_prime)

    x_k = np.asarray(x0, dtype=float).copy()
    n   = x_k.size
    ev  = FunctionEvaluator(f_obj, g_obj, max_fev)

    h0     = C * eps / np.sqrt(n)        
    c_r    = c_prime / np.sqrt(n)        
    eps_sq = eps ** 2

    converged      = False
    budget_reached = False
    msg            = "max_iter raggiunto"
    k              = -1

    norm_p_last  = np.nan
    rho_last     = np.nan
    lam_min_last = np.nan

    h_k      = h0          
    lam_prev = lambda0

    F_k = ev.eval_F(x_k)

    for k in range(max_iter):                                   # outer loop
        rho_j = h_k                                             
        l_j   = l_max                                            
        lam_try = min(lambda0, warm_boost * lam_prev)

        try:
            f_k = F_k - float(g_obj(x_k))

            accepted = False
            while not accepted:                                 # inner loop

                # SEARCH DIRECTION(x_k, rho_j)
                d_j = _fd_gradient(ev, x_k, f_k, rho_j)
                x_tilde = prox_g(x_k - alpha * d_j, alpha)
                p_j = x_tilde - x_k
                norm_p_sq = float(np.dot(p_j, p_j))

                norm_p_last  = float(np.sqrt(norm_p_sq))
                rho_last     = rho_j
                lam_min_last = l_j

                # stopping criterion
                if norm_p_sq < eps_sq:
                    converged = True
                    msg = (f"Stazionarietà: ||p|| < {eps:.1e} (iter={k})")
                    break

                # refinement step
                if rho_j > c_r * norm_p_last:
                    rho_j = eta * rho_j
                    continue

                # line search
                lam_start = max(lam_try, l_j, l_min)

                lam_k, F_new = _line_search(ev, x_k, F_k, p_j, norm_p_sq,
                                            lam_start, l_j, beta, sigma)

                if lam_k is not None:
                    accepted = True
                    x_k      = x_k + lam_k * p_j                # x_{k+1}
                    F_k      = F_new
                    lam_prev = lam_k
                    h_k      = rho_j                            # h_{k+1} = rho_k <= h_0
                else:
                    # line search failure
                    lam_try = l_j
                    rho_j   = eta * rho_j                       # rho_{j+1} <- eta rho_j
                    l_j     = gamma * l_j                       # l_{j+1}   <- gamma l_j

            if not accepted:
                break   

        except MaxFevReached:
            budget_reached = True
            msg = f"Budget di valutazioni esaurito (iter={k})."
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
