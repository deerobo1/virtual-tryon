"""Inverse problem: find shape parameters whose body has the requested measurements.

We minimise, over the parameters p in [-1, 1],

    sum_i (w_i * (m_i(V(p)) - target_i))^2  +  sum_j (prior_j * p_j)^2

where m_i are the tape-measure functions from measure.py evaluated on the
deformed mesh V(p). The small prior keeps unused directions at the average body
and makes "weight" the cheap way to grow every girth at once, so a larger person
gets fuller arms and legs too instead of three locally inflated rings.

Solver: the measurements are almost linear in p, so we precompute a sensitivity
matrix J (how many cm each parameter adds to each measurement) once per sex and
run a few Gauss-Newton steps with that fixed J, each a bounded linear
least-squares problem costing one mesh evaluation. If that does not converge we
fall back to SciPy's full nonlinear trust-region solver.

Parameters passed as `fixed` (e.g. a body-shape preset chosen by shape.py) are
held at their value while the free parameters are solved around them, so the
preset changes how fat is distributed but the measurements are still met.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares, lsq_linear

from .body_model import BodyModel, ShapeParams
from .measure import MEASUREMENTS, measure

FIT_PARAMS = ("height", "weight", "bust", "waist", "belly", "hips", "shoulders", "leg_length")
# Parameters that mainly control each measurement. Local parameters are only
# optimised when their measurement was given; height and weight are always free.
DRIVERS = {"height": (), "bust": ("bust",), "waist": ("waist", "belly"), "navel_waist": ("waist", "belly"),
           "hips": ("hips",), "shoulder_width": ("shoulders",), "inseam": ("leg_length",)}
ALWAYS_FREE = ("height", "weight")
# Prior strength in "cm of error per unit of parameter". The belly target is the
# most expensive: it only kicks in for waists beyond what waist + weight can reach.
PRIOR = {"height": 0.1, "weight": 0.3, "bust": 1.0, "waist": 1.0, "belly": 3.0, "hips": 1.0,
         "shoulders": 1.0, "leg_length": 1.0}
# Height is matched more strictly than girths: a wrong height is very visible.
RESIDUAL_WEIGHT = {"height": 3.0}

TOLERANCE_CM = 0.5
SECANT_STEP = 0.5


@dataclass
class FitResult:
    params: ShapeParams
    targets: dict[str, float]
    achieved: dict[str, float]
    method: str
    evaluations: int
    seconds: float
    fixed: dict[str, float] = field(default_factory=dict)

    @property
    def errors(self) -> dict[str, float]:
        return {k: self.achieved[k] - v for k, v in self.targets.items()}

    @property
    def within_tolerance(self) -> bool:
        return all(abs(e) <= TOLERANCE_CM for e in self.errors.values())

    @property
    def at_limit(self) -> list[str]:
        """Solved parameters pinned at +-1: the request is outside what the model can represent."""
        return [k for k, v in self.params.values.items() if abs(v) > 0.999 and k not in self.fixed]

    def to_dict(self) -> dict:
        return {
            "params": self.params.to_dict(),
            "targets": self.targets,
            "achieved": {k: round(v, 2) for k, v in self.achieved.items()},
            "errors": {k: round(v, 2) for k, v in self.errors.items()},
            "within_tolerance": self.within_tolerance,
            "at_limit": self.at_limit,
            "method": self.method,
            "evaluations": self.evaluations,
            "seconds": round(self.seconds, 3),
        }


@lru_cache(maxsize=8)
def sensitivities(model: BodyModel, sex: float) -> tuple[np.ndarray, np.ndarray]:
    """Secant slopes d(measurement)/d(param) in cm per unit, for p > 0 and p < 0.

    Shapes are (len(MEASUREMENTS), len(FIT_PARAMS)). Signed parameters switch
    between an "incr" and a "decr" target at 0, so each side gets its own slope.
    """
    def m(values: dict) -> np.ndarray:
        got = measure(model, model.vertices(ShapeParams(sex, values), body_only=True))
        return np.array([got[k] for k in MEASUREMENTS])

    base = m({})
    up = np.column_stack([(m({p: SECANT_STEP}) - base) / SECANT_STEP for p in FIT_PARAMS])
    down = np.column_stack([(base - m({p: -SECANT_STEP})) / SECANT_STEP for p in FIT_PARAMS])
    return up, down


def fit_measurements(model: BodyModel, sex: float, targets: dict[str, float], max_steps: int = 8,
                     fixed: dict[str, float] | None = None) -> FitResult:
    """Solve for the body of the given sex (0 female .. 1 male) matching `targets` (cm).

    `targets` must contain "height"; any of bust, waist, navel_waist, hips,
    shoulder_width and inseam may be added. Measurements that are left out keep
    their average value. `fixed` parameters are applied but not optimised.
    """
    unknown = set(targets) - set(MEASUREMENTS)
    if unknown:
        raise ValueError(f"unknown measurements: {sorted(unknown)}")
    if "height" not in targets:
        raise ValueError("height is required")
    fixed = {k: v for k, v in (fixed or {}).items() if k not in FIT_PARAMS and v != 0.0}

    start = time.perf_counter()
    names = tuple(targets)
    free = list(dict.fromkeys(list(ALWAYS_FREE) + [p for m in names for p in DRIVERS[m]]))
    goal = np.array([targets[m] for m in names])
    w = np.array([RESIDUAL_WEIGHT.get(m, 1.0) for m in names])
    prior = np.array([PRIOR[p] for p in free])
    evaluations = 0

    def params_of(x: np.ndarray) -> ShapeParams:
        return ShapeParams(sex=sex, values={**fixed, **dict(zip(free, map(float, x)))})

    def measured(x: np.ndarray) -> np.ndarray:
        nonlocal evaluations
        evaluations += 1
        got = measure(model, model.vertices(params_of(x), body_only=True), names)
        return np.array([got[m] for m in names])

    # Stage 1: Gauss-Newton with the precomputed sensitivity matrix.
    rows = [MEASUREMENTS.index(m) for m in names]
    cols = [FIT_PARAMS.index(p) for p in free]
    up, down = (s[np.ix_(rows, cols)] for s in sensitivities(model, round(sex, 3)))
    A_prior = np.diag(prior)
    x = np.zeros(len(free))
    got = measured(x)
    method = "gauss-newton"
    for _ in range(max_steps):
        # Use the slope of the side each parameter is currently on (average at exactly 0).
        J = np.where(x > 0, up, np.where(x < 0, down, 0.5 * (up + down)))
        A = np.vstack([w[:, None] * J, A_prior])
        b = np.concatenate([w * (goal - got + J @ x), np.zeros(len(free))])
        x_new = lsq_linear(A, b, bounds=(-1.0, 1.0)).x
        step = np.abs(x_new - x).max()
        x, got = x_new, measured(x_new)
        if step < 1e-4:
            break

    # Stage 2 (rare): exact nonlinear solve if the linear model was not good enough.
    if not np.all(np.abs(got - goal) <= TOLERANCE_CM):
        def residuals(x: np.ndarray) -> np.ndarray:
            r = w * (measured(x) - goal)
            return np.concatenate([np.where(np.isfinite(r), r, 100.0), prior * x])

        x = least_squares(residuals, x, bounds=(-1.0, 1.0), method="trf", diff_step=1e-3, max_nfev=100).x
        method = "trust-region"

    params = params_of(x)
    achieved = measure(model, model.vertices(params))
    return FitResult(params=params, targets=dict(targets), achieved=achieved, method=method,
                     evaluations=evaluations, seconds=time.perf_counter() - start, fixed=fixed)
