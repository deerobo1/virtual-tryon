"""From user input to a fitted body, used by the API and the command line.

  1. predict the measurements left empty from height + weight (predict.py, ANSUR II);
  2. fit the shape parameters to all targets (fit.py);
  3. classify the body shape from the fitted girths (shape.py) and, if bust, a
     waist and hips were given or predicted, refit with the matching MakeHuman
     preset held fixed, so the preset changes where the body carries its volume
     while the measurements still match.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .body_model import BODY_SHAPES, BodyModel
from .fit import FitResult, fit_measurements
from .predict import MeasurementPredictor, Prediction, complete_targets
from .shape import classify_body_shape

SEX = {"female": 0.0, "male": 1.0}


@dataclass
class BodyFit:
    result: FitResult
    body_shape: dict
    predicted: dict[str, Prediction] = field(default_factory=dict)
    weight: float | None = None

    def to_dict(self) -> dict:
        out = {**self.result.to_dict(), "body_shape": self.body_shape}
        if self.weight is not None:
            out["weight"] = self.weight
            out["predicted"] = {k: p.to_dict() for k, p in self.predicted.items()}
        return out


def fit_body(model: BodyModel, sex: str, given: dict[str, float], weight: float | None = None,
             body_shape: bool = True, shape_strength: float = 0.5,
             predictor: MeasurementPredictor | None = None) -> BodyFit:
    """`given` holds measurements in cm (height required); raises ValueError on bad input."""
    targets, predicted = dict(given), {}
    if weight is not None:
        targets, predicted = complete_targets(sex, given, weight, predictor)
    result = fit_measurements(model, SEX[sex], targets)

    got = result.achieved
    shape = classify_body_shape(sex, got["bust"], got["waist"], got["hips"]).to_dict()
    informed = {"bust", "hips"} <= set(targets) and bool({"waist", "navel_waist"} & set(targets))
    has_preset = sex in BODY_SHAPES.get(shape["shape"], {})
    shape["applied"] = body_shape and informed and has_preset and shape_strength > 0
    if shape["applied"]:
        shape["amount"] = shape_strength
        result = fit_measurements(model, SEX[sex], targets, fixed={shape["shape"]: shape_strength})
    return BodyFit(result, shape, predicted, weight)
