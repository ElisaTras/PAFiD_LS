import os
from datetime import datetime

_project_dir = os.path.dirname(os.path.abspath(__file__))


RANDOM_SEED = 42


MAX_FEV = 10000


ALG_PARAMS = {
    "alpha": 1.0,              
    "sigma": 1e-4,              
    "lambda0": 1.0,             
    "lambda_warm_boost": 4.0,   
    "beta": 0.5,                
    "gamma": 0.5,               
    "eta": 0.5,                 
    "l_min": 1e-12,             
    "l_max": 1e-6,              
    "eps": 1e-5,                
    "C": 10.0,                  
    "c_prime": 1e-2,            
    "max_iter": 10000,          
}


NOMAD_PARAMS = {
    "display_degree": 0,
    "poll_direction_type": "ORTHO 2N",
    "eval_queue_sort": "DIR_LAST_SUCCESS",
}


G_VARIANTS = ["L1Norm", "LinfNorm", "Huber"]

WEIGHT = {
    "L1Norm":   [0.1, 1.0, 10.0],
    "LinfNorm": [0.1, 1.0, 10.0],
    "Huber":    [0.1, 1.0, 10.0],
}


def get_weights(g_name: str) -> list[float]:
    return [float(w) for w in WEIGHT.get(g_name, [])]


PERFORMANCE_PROFILE_PARAMS = {
    "accuracies": [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8],
    "r_max": 512.0,
    "alpha_max": 1000.0,
    "alpha_num_points": 1000,
    "profile_dpi": 150,
}


RESULTS_BASE_DIR = os.path.join(_project_dir, "results")


def get_run_dir() -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_BASE_DIR,
                           f"run_{timestamp}_seed{RANDOM_SEED}_fev{MAX_FEV}_new")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


_CONFIG_SECTIONS = [
    "RANDOM_SEED",
    "MAX_FEV",
    "ALG_PARAMS",
    "NOMAD_PARAMS",
    "G_VARIANTS",
    "WEIGHT",
    "PERFORMANCE_PROFILE_PARAMS",
    "RESULTS_BASE_DIR",
]


def _format_value(value, indent: str = "    ") -> str:
    if isinstance(value, dict):
        if not value:
            return "{}"
        lines = ["{"]
        for k, v in value.items():
            lines.append(f"{indent}{k!r}: {v!r},")
        lines.append("}")
        return "\n".join(lines)
    return repr(value)


def format_problem_list(problems) -> list[str]:
    lines = [f"Problemi effettivamente usati in questa run: {len(problems)}", ""]
    lines.append(f"{'#':<4} {'Nome':<14} {'n':>5}  {'f(x0)':>16}")
    lines.append("-" * 44)
    for i, p in enumerate(problems, 1):
        lines.append(f"{i:<4} {p.name:<14} {p.n:>5}  {p.f(p.x0):>16.6g}")
    lines.append("")
    lines.append("Elenco dei nomi: " + ", ".join(p.name for p in problems))
    return lines


def save_config_snapshot(run_dir: str,
                         problems=None) -> str:
    module = globals()
    lines = [
        "Configurazione usata per questa run (versione NEW: config_new.py + PAFiD_LS_new.py)",
        "=" * 60,
        f"Generato: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    if problems is not None:
        lines.append("── Problemi usati in questa run (da problems.py) ───────")
        lines.extend(format_problem_list(problems))
        lines.append("")

    lines.append("── Contenuto completo di config_new.py ─────────────────")
    for name in _CONFIG_SECTIONS:
        lines.append(f"\n{name} = {_format_value(module[name])}")

    out_path = os.path.join(run_dir, "config.txt")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return out_path
