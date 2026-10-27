from __future__ import annotations
import os
import warnings
import numpy as np

os.environ.setdefault("PYCUTEST_CACHE",os.path.expanduser("~/cutest_cache"))
warnings.filterwarnings("ignore", category=RuntimeWarning)

import pycutest

class ProblemWrapper:
    def __init__(self, cutest_prob, sif_params: dict | None = None):
        self._prob     = cutest_prob
        self.name      = cutest_prob.name
        self.n         = cutest_prob.n
        self.x0        = cutest_prob.x0.copy()
        self.sif_params = sif_params or {}

    def f(self, x: np.ndarray) -> float:
        return float(self._prob.obj(np.asarray(x, dtype=float)))


def _try_import(name: str,sif_params: dict | None) -> ProblemWrapper:
    if sif_params:
        prob = pycutest.import_problem(name, sifParams=sif_params)
    else:
        prob = pycutest.import_problem(name)

    return ProblemWrapper(prob, sif_params)



PROBLEMS_CONFIG = [
    ("DQDRTIC",   {"N": 10}),
    ("HILBERTA",  {"N": 10}),
    ("TRIDIA",    {"N": 20}),
    ("DIXON3DQ",  {"N": 10}),
    ("ARGLINA",   {"N": 10, "M": 20}),
    ("POWER",     {"N": 20}),
    ("DQRTIC",    {"N": 10}),
    ("SPARSQUR",  {"N": 10}),
    ("VARDIM",    {"N": 10}),
    ("POWELLSG",   {"N": 16}),
    ("FMINSURF",   {"P": 4}),
    ("VANDANMSLS", None),
    ("QUARTC",     {"N": 25}),
    ("CRAGGLVY",  {"M": 4}),
    ("DIXMAANB",  {"M": 5}),
    ("CHNRSNBM",  {"N": 25}),
    ("STRTCHDV",  {"N": 10}),
    ("TQUARTIC",  {"N": 10}),
    ("PENALTY1",  {"N": 10}),
    ("PENALTY2",  {"N": 10}),
    ("DIXMAANA1",  {"M": 5}),
    ("OSCIGRAD",   {"N": 15, "RHO": 1.0}),
    ("NONDIA",     {"N": 20}),
    ("NCB20B",     {"N": 21}),
    ("CHNROSNB",   {"N": 25}),
]


def load_problems(verbose: bool = True) -> list[ProblemWrapper]:
    problems = []
    
    for name, sif_params in PROBLEMS_CONFIG:
        
        wrapper = _try_import(name, sif_params)
        problems.append(wrapper)
           
    if verbose:
        print(f"\n{len(problems)}/{len(PROBLEMS_CONFIG)} problemi caricati.")

    return problems

