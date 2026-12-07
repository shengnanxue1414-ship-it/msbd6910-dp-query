"""R2T equations (7),(8) with the SJA LP in section 6; multiple roots in §8.

Weights and thresholds use dollars. The LP proof also holds for nonnegative real
weights: feasible-set inclusion and sensitivity arguments do not use integrality.
"""
import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


@dataclass
class Contributions:
    customers: np.ndarray
    suppliers: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        self.customers = np.asarray(self.customers, dtype=np.int64)
        self.suppliers = np.asarray(self.suppliers, dtype=np.int64)
        self.weights = np.asarray(self.weights, dtype=float)
        if not (self.customers.ndim == self.suppliers.ndim == self.weights.ndim == 1):
            raise ValueError("Contributions must be one-dimensional")
        if not (len(self.customers) == len(self.suppliers) == len(self.weights)):
            raise ValueError("Mismatched contribution lengths")
        if not np.all(np.isfinite(self.weights)) or np.any(self.weights < 0):
            raise ValueError("Only finite nonnegative SUM/COUNT weights supported")
        _, ci = np.unique(self.customers, return_inverse=True)
        _, si = np.unique(self.suppliers, return_inverse=True)
        nc = int(ci.max()) + 1 if ci.size else 0
        ns = int(si.max()) + 1 if si.size else 0
        columns = np.arange(len(self.weights))
        # Separate row namespaces prevent customer ID 1 and supplier ID 1 merging.
        self.incidence = coo_matrix(
            (np.ones(2 * len(columns)),
             (np.concatenate([ci, si + nc]), np.tile(columns, 2))),
            shape=(nc + ns, len(columns)),
        ).tocsr()

    @property
    def true_answer(self):
        return float(self.weights.sum())

    @property
    def entity_totals(self):
        return np.asarray(self.incidence @ self.weights).ravel()


def truncate_lp(data, tau):
    """Return LP optimum and diagnostics; no data-dependent bypass of LP solving."""
    if not math.isfinite(tau) or tau < 0:
        raise ValueError("tau must be finite and nonnegative")
    start = time.perf_counter()
    if not len(data.weights) or tau == 0:
        return 0.0, {"seconds": time.perf_counter() - start, "iterations": 0,
                     "max_violation": 0.0}
    # Normalize to improve conditioning across geometrically spaced thresholds.
    scale = max(1.0, float(data.weights.max()))
    result = linprog(-np.ones(len(data.weights)), A_ub=data.incidence,
                     b_ub=np.full(data.incidence.shape[0], tau / scale),
                     bounds=np.column_stack([np.zeros(len(data.weights)),
                                             data.weights / scale]), method="highs")
    if not result.success:
        raise RuntimeError("LP solver failed: " + result.message)
    solution = result.x * scale
    violation = max(0.0, float(np.max(data.incidence @ solution - tau)),
                    float(np.max(solution - data.weights)), float(-solution.min()))
    if violation > 1e-5 * max(1.0, tau):
        raise RuntimeError("LP solution exceeds feasibility tolerance")
    return float(solution.sum()), {"seconds": time.perf_counter() - start,
                                  "iterations": int(result.nit),
                                  "max_violation": violation}


def thresholds(delta_bound):
    if not math.isfinite(delta_bound) or delta_bound < 2:
        raise ValueError("Public sensitivity bound must be a power of two >= 2")
    m = int(round(math.log2(delta_bound)))
    if not math.isclose(2.0 ** m, delta_bound, rel_tol=1e-12):
        raise ValueError("Use an explicit public power-of-two bound")
    return 2.0 ** np.arange(1, m + 1)


def sample_r2t(optima, taus, epsilon, beta, rng, repetitions):
    if not math.isfinite(epsilon) or epsilon <= 0 or not 0 < beta < 1:
        raise ValueError("Require epsilon > 0 and 0 < beta < 1")
    taus = np.asarray(taus, dtype=float)
    optima = np.asarray(optima, dtype=float)
    if taus.ndim != 1 or len(taus) == 0 or optima.shape != taus.shape:
        raise ValueError("One LP optimum required for each threshold")
    m = len(taus)
    scales = m * taus / epsilon
    candidates = optima + rng.laplace(0, scales, size=(repetitions, m))
    candidates -= scales * math.log(m / beta)
    return np.maximum(0, candidates.max(axis=1))


def check_domain(data, delta_bound):
    """Benchmark diagnostic, NOT a mechanism to privately enforce a domain.

    The DP claim is restricted to databases whose per-root total is <= Δ.
    Do not release this check or its outcome on sensitive databases.
    """
    if np.any(data.entity_totals > delta_bound + 1e-6):
        raise ValueError("Benchmark outside the declared public bounded domain")
