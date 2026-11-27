"""Train and evaluate the ANSUR II measurement predictor (see tryon/predict.py).

The official CSV links (openlab.psu.edu) currently serve an HTML page instead of
the data, so we download from a GitHub mirror pinned to a fixed commit and check
the files' SHA-256. Two independent mirrors were compared cell by cell before
pinning this one; their measurement columns are identical.

Evaluation: 5-fold cross-validation per sex. Each scenario says which values are
known; we report the mean absolute error (cm) on the held-out subjects for every
measurement that had to be predicted, and how often the truth falls inside the
predicted +-1 sigma band (68% if the uncertainty is calibrated).

Writes data/ansur_predictor.json (model + evaluation) and docs/img/phase2_predictor.png.

Usage (from the backend/ folder):
    python scripts/train_predictor.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from tryon.predict import ANSUR_COLUMNS, VARIABLES, Gaussian  # noqa: E402

MIRROR_COMMIT = "da756f4cf2561eb049459232f5fe376f214f8c0a"
MIRROR = f"https://raw.githubusercontent.com/senihberkay/US-Army-ANSUR-II/{MIRROR_COMMIT}"
FILES = {
    "female": ("ANSUR II FEMALE Public.csv", "ed7e800aa97a4d42f8286b988be2fe1883a2e789588169db959864b707d1757a"),
    "male": ("ANSUR II MALE Public.csv", "0547aea0170e5293de519389981135e75803f02e6d40c77ace740decc0caac64"),
}
RAW_DIR = BACKEND / "data" / "raw" / "ansur"
OUT_FILE = BACKEND / "data" / "ansur_predictor.json"
FIGURE = BACKEND.parent / "docs" / "img" / "phase2_predictor.png"

TARGETS = ("bust", "navel_waist", "hips", "shoulder_width", "inseam")
SCENARIOS = {
    "population average": (),
    "height only": ("height",),
    "height + weight": ("height", "weight"),
    "height + weight (raw cm)": ("height", "weight"),   # ablation: Gaussian on cm instead of log cm
    "height + weight + bust": ("height", "weight", "bust"),
}
MAIN = "height + weight"
FOLDS = 5


def download(name: str, sha256: str) -> Path:
    dest = RAW_DIR / name
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {name}")
        with urllib.request.urlopen(f"{MIRROR}/{urllib.parse.quote(name)}", timeout=60) as resp:
            dest.write_bytes(resp.read())
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"{dest} has SHA-256 {digest}, expected {sha256} - delete it and retry")
    return dest


def load(path: Path) -> np.ndarray:
    """(subjects, len(VARIABLES)) array in cm / kg."""
    with path.open(newline="", encoding="latin-1") as f:
        rows = list(csv.DictReader(f))
    return np.array([[float(r[col]) * scale for col, scale in ANSUR_COLUMNS.values()] for r in rows])


def predict(model: Gaussian, X: np.ndarray, known: tuple[str, ...], log: bool) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Conditional prediction for every row of X. Returns (unknown indices, values, +-1 sigma half-widths)."""
    k = [VARIABLES.index(n) for n in known]
    Z = np.log(X) if log else X
    values, sds = [], []
    for z in Z:
        u, mu, cov = model.condition({i: z[i] for i in k})
        sigma = np.sqrt(np.diag(cov))
        values.append(np.exp(mu) if log else mu)
        sds.append(np.exp(mu) * np.sinh(sigma) if log else sigma)
    return u, np.array(values), np.array(sds)


def cross_validate(X: np.ndarray, rng: np.random.Generator) -> dict:
    folds = np.array_split(rng.permutation(len(X)), FOLDS)
    errors = {s: {t: [] for t in TARGETS} for s in SCENARIOS}
    inside = []
    for f, test in enumerate(folds):
        train = np.concatenate([folds[g] for g in range(FOLDS) if g != f])
        models = {True: Gaussian.fit(np.log(X[train])), False: Gaussian.fit(X[train])}
        for scenario, known in SCENARIOS.items():
            log = "raw cm" not in scenario
            u, pred, sd = predict(models[log], X[test], known, log)
            for j, i in enumerate(u):
                if VARIABLES[i] in TARGETS:
                    err = np.abs(pred[:, j] - X[test, i])
                    errors[scenario][VARIABLES[i]].extend(err)
                    if scenario == MAIN:
                        inside.extend(err <= sd[:, j])
    return {
        "mae_cm": {s: {t: round(float(np.mean(e)), 2) for t, e in per.items() if e} for s, per in errors.items()},
        "within_1sd": round(float(np.mean(inside)), 3),
    }


def plot(evaluation: dict, path: Path) -> None:
    """Grouped bars: held-out MAE per measurement, one panel per sex."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = ("population average", "height only", "height + weight")
    colors = ("#2a78d6", "#eb6834", "#1baf7a")          # categorical slots 1-3 (validated all-pairs)
    ink, muted, grid = "#0b0b0b", "#52514e", "#e1e0d9"
    labels = {"bust": "Bust", "navel_waist": "Waist\n(at navel)", "hips": "Hips",
              "shoulder_width": "Shoulder\nwidth", "inseam": "Inseam"}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, facecolor="#fcfcfb")
    x = np.arange(len(TARGETS))
    width = 0.26
    for ax, sex in zip(axes, ("female", "male")):
        ax.set_facecolor("#fcfcfb")
        mae = evaluation[sex]["mae_cm"]
        for k, (scenario, color) in enumerate(zip(shown, colors)):
            vals = [mae[scenario][t] for t in TARGETS]
            bars = ax.bar(x + (k - 1) * width, vals, width * 0.9, color=color, label=scenario, zorder=2)
            if scenario == MAIN:   # label only the series the story is about
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.1f}", ha="center", va="bottom",
                            fontsize=8, color=ink)
        n = evaluation[sex]["subjects"]
        ax.set_title(f"{sex.capitalize()} (n = {n:,})", loc="left", fontsize=11, color=ink)
        ax.set_xticks(x, [labels[t] for t in TARGETS], fontsize=9, color=muted)
        ax.tick_params(axis="y", colors=muted, labelsize=9)
        ax.tick_params(length=0)
        ax.grid(axis="y", color=grid, linewidth=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
    axes[0].set_ylabel("Mean absolute error (cm), 5-fold CV", fontsize=9, color=muted)
    axes[1].legend(frameon=False, fontsize=9, loc="upper right", labelcolor=ink)
    fig.suptitle("ANSUR II measurement predictor: error on held-out subjects", x=0.01, ha="left",
                 fontsize=12, color=ink, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    print(f"ANSUR II @ mirror commit {MIRROR_COMMIT[:10]}")
    rng = np.random.default_rng(0)
    models, evaluation, subjects = {}, {}, {}
    for sex, (name, sha256) in FILES.items():
        X = load(download(name, sha256))
        subjects[sex] = len(X)
        evaluation[sex] = {"subjects": len(X), **cross_validate(X, rng)}
        g = Gaussian.fit(np.log(X))                       # final model: all subjects
        models[sex] = {"mean": g.mean.tolist(), "cov": g.cov.tolist()}

    print(f"\nMean absolute error on held-out subjects (cm), {FOLDS}-fold cross-validation")
    for sex in FILES:
        mae = evaluation[sex]["mae_cm"]
        print(f"\n{sex} (n={subjects[sex]})".ljust(30) + "".join(f"{t:>15}" for t in TARGETS))
        for scenario, per in mae.items():
            print(f"  {scenario:<28}" + "".join(f"{per[t]:15.2f}" if t in per else f"{'(given)':>15}" for t in TARGETS))
        print(f"  truth inside the +-1 sigma band ({MAIN}): {evaluation[sex]['within_1sd']:.1%}")

    OUT_FILE.write_text(json.dumps({
        "source": f"ANSUR II public data (US Army, 2012; public domain) via github.com/senihberkay/"
                  f"US-Army-ANSUR-II @ {MIRROR_COMMIT[:10]}",
        "subjects": subjects,
        "variables": list(VARIABLES),
        "space": "log of cm / kg",
        "models": models,
        "evaluation": {"folds": FOLDS, "main_scenario": MAIN, "targets": list(TARGETS),
                       "scenarios": {s: list(k) for s, k in SCENARIOS.items()}, **evaluation},
    }, indent=1))
    plot(evaluation, FIGURE)
    print(f"\nwrote {OUT_FILE.relative_to(BACKEND)} and {FIGURE.relative_to(BACKEND.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
