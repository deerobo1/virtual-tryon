"""Measurement predictor: estimate the measurements a user does not know.

Trained on ANSUR II, the 2012 US Army anthropometric survey (4,082 men and 1,986
women, public domain), by scripts/train_predictor.py. For each sex the vector

    x = log [height, weight, bust, navel_waist, hips, shoulder_width, inseam]

is modelled as a multivariate Gaussian N(mu, Sigma). Taking logs makes the
relations multiplicative (a girth grows roughly like sqrt(weight / height)) and
the spread proportional to size. Given any set K of known values, the unknown
rest U follows the conditional Gaussian

    mu_U|K    = mu_U + Sigma_UK Sigma_KK^-1 (x_K - mu_K)
    Sigma_U|K = Sigma_UU - Sigma_UK Sigma_KK^-1 Sigma_KU

so every measurement the user does know is kept exactly and also sharpens the
estimate of everything else. We report exp(mu_U|K) (the median) together with
the half-width of the conditional +-1 sigma band.

ANSUR II takes its waist girth at the navel, so the predictor's waist is
`navel_waist`; the avatar is measured at the same level (see measure.py).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT_PREDICTOR_PATH = Path(__file__).resolve().parents[1] / "data" / "ansur_predictor.json"

# Our measurement name -> (ANSUR II column, factor to cm / kg). ANSUR stores
# lengths in mm and weight in units of 0.1 kg.
ANSUR_COLUMNS = {
    "height": ("stature", 0.1),
    "weight": ("weightkg", 0.1),
    "bust": ("chestcircumference", 0.1),
    "navel_waist": ("waistcircumference", 0.1),
    "hips": ("buttockcircumference", 0.1),
    "shoulder_width": ("biacromialbreadth", 0.1),
    "inseam": ("crotchheight", 0.1),
}
VARIABLES = tuple(ANSUR_COLUMNS)


@dataclass
class Gaussian:
    mean: np.ndarray   # (d,)
    cov: np.ndarray    # (d, d)

    @classmethod
    def fit(cls, X: np.ndarray) -> Gaussian:
        """Maximum-likelihood mean and (unbiased) covariance of the rows of X."""
        return cls(X.mean(axis=0), np.cov(X, rowvar=False))

    def condition(self, known: dict[int, float]) -> tuple[list[int], np.ndarray, np.ndarray]:
        """Indices of the unknown variables, their conditional mean and covariance."""
        k = list(known)
        u = [i for i in range(len(self.mean)) if i not in known]
        if not k:
            return u, self.mean.copy(), self.cov.copy()
        S_kk = self.cov[np.ix_(k, k)]
        S_uk = self.cov[np.ix_(u, k)]
        gain = np.linalg.solve(S_kk, S_uk.T).T                  # Sigma_UK Sigma_KK^-1
        mu = self.mean[u] + gain @ (np.array(list(known.values())) - self.mean[k])
        return u, mu, self.cov[np.ix_(u, u)] - gain @ S_uk.T


@dataclass
class Prediction:
    value: float   # cm (kg for weight)
    sd: float      # half-width of the +-1 sigma band, same unit

    def to_dict(self) -> dict:
        return {"value": round(self.value, 1), "sd": round(self.sd, 1)}


class MeasurementPredictor:
    def __init__(self, path: str | Path = DEFAULT_PREDICTOR_PATH):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run `python scripts/train_predictor.py` first")
        data = json.loads(path.read_text())
        assert tuple(data["variables"]) == VARIABLES, "predictor file was trained on other variables"
        self.meta = {k: data[k] for k in ("source", "subjects")}
        self.evaluation = data["evaluation"]
        self.models = {sex: Gaussian(np.array(m["mean"]), np.array(m["cov"])) for sex, m in data["models"].items()}

    def predict(self, sex: str, known: dict[str, float]) -> dict[str, Prediction]:
        """Predict every variable that is not in `known` (cm / kg) for sex "female" or "male"."""
        unknown = set(known) - set(VARIABLES)
        if unknown:
            raise ValueError(f"the predictor does not know {sorted(unknown)}")
        if any(v <= 0 for v in known.values()):
            raise ValueError("measurements must be positive")
        idx = {VARIABLES.index(k): float(np.log(v)) for k, v in known.items()}
        u, mu, cov = self.models[sex].condition(idx)
        sigma = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        return {VARIABLES[i]: Prediction(float(np.exp(m)), float(np.exp(m) * np.sinh(s)))
                for i, m, s in zip(u, mu, sigma)}


@lru_cache(maxsize=1)
def get_predictor() -> MeasurementPredictor:
    return MeasurementPredictor()


def complete_targets(sex: str, given: dict[str, float], weight: float,
                     predictor: MeasurementPredictor | None = None) -> tuple[dict[str, float], dict[str, Prediction]]:
    """Fill the measurements missing from `given` with predictions from height, weight and the rest.

    `given` uses the fitting names (height, bust, waist, hips, ...). The user's
    `waist` is the natural waist, which ANSUR does not measure, so it is not used
    as evidence; it does replace the predicted navel waist as the fitting target.
    Returns (targets for fit_measurements, the predictions that were used).
    """
    predictor = predictor or get_predictor()
    known = {k: v for k, v in given.items() if k in VARIABLES} | {"weight": weight}
    predicted = predictor.predict(sex, known)
    if "waist" in given:
        predicted.pop("navel_waist", None)
    return {**given, **{k: p.value for k, p in predicted.items()}}, predicted
