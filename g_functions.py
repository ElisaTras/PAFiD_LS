from __future__ import annotations
import numpy as np

from config import get_weights


class GFunction:

    def g(self, x: np.ndarray) -> float:
        raise NotImplementedError

    def prox(self, v: np.ndarray, alpha: float) -> np.ndarray:
        raise NotImplementedError


class GNorm1(GFunction):

    def __init__(self, weight: float):
        self.weight = weight

    def g(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        return self.weight * float(np.sum(np.abs(x)))

    def prox(self, v: np.ndarray, alpha: float) -> np.ndarray:
        gamma = alpha * self.weight
        v = np.asarray(v, dtype=float)
        return np.sign(v) * np.maximum(np.abs(v) - gamma, 0.0)


def _proj_l1_ball(v: np.ndarray, radius: float) -> np.ndarray:
    v = np.asarray(v, dtype=float).ravel()
    if radius <= 0.0:
        return np.zeros_like(v)

    abs_v = np.abs(v)
    if abs_v.sum() <= radius:
        return v.copy()

    s  = np.sort(abs_v)[::-1]
    cs = np.cumsum(s)
    j  = np.arange(1, v.size + 1)

    rho   = np.nonzero(s * j > cs - radius)[0][-1]
    theta = (cs[rho] - radius) / (rho + 1.0)

    return np.sign(v) * np.maximum(abs_v - theta, 0.0)


class GNormInf(GFunction):

    def __init__(self, weight: float):
        self.weight = weight

    def g(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        return self.weight * float(np.max(np.abs(x)))

    def prox(self, v: np.ndarray, alpha: float) -> np.ndarray:
        v = np.asarray(v, dtype=float).ravel()
        gamma = alpha * self.weight
        return v - _proj_l1_ball(v, gamma)


class GHuber(GFunction):
    w = 1.0

    def __init__(self, weight: float):
        self.weight = weight

    def g(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        ax = np.abs(x)
        vals = np.where(ax <= self.w,
                        0.5 * x ** 2,
                        self.w * ax - 0.5 * self.w ** 2)
        return self.weight * float(np.sum(vals))

    def prox(self, v: np.ndarray, alpha: float) -> np.ndarray:
        gamma = alpha * self.weight
        v = np.asarray(v, dtype=float)
        return np.where(np.abs(v) <= self.w * (gamma + 1.0),
                        v / (1.0 + gamma),
                        v - gamma * self.w * np.sign(v))


G_CLASSES: dict[str, type[GFunction]] = {
    "L1Norm":   GNorm1,
    "LinfNorm": GNormInf,
    "Huber":    GHuber,
}


def g_label(g_name: str, weight: float) -> str:
    return f"{g_name}_w{weight:g}"


def build_g_variants(g_variants: list[str]) -> dict[str, GFunction]:

    variants: dict[str, GFunction] = {}
    for g_name in g_variants:
        cls = G_CLASSES.get(g_name)
        for weight in get_weights(g_name):
            variants[g_label(g_name, weight)] = cls(weight=weight)
    return variants

