"""Evaluate the garment pipeline on museum photos it has never seen.

Downloads CC0 garment photos from the Smithsonian Open Access API (National Museum
of African American History and Culture), labels them by keywords in their
museum titles (single garments only, no ensembles; the demo samples excluded),
and reports
  * CLIP zero-shot garment-type accuracy, per class, and the confusion matrix
    (the majority-class baseline for comparison);
  * how often the CV pipeline succeeds: segmentation -> landmarks -> cut -> textures
    (with the true garment type, so CLIP errors do not count here).
Writes docs/notes/phase3_eval.json and docs/img/phase3_clip_confusion.png.

Usage (from backend/; needs the models from scripts/download_models.py):
    python scripts/eval_garments.py [--per-class 15]
Set SI_API_KEY to your api.data.gov key if the shared DEMO_KEY is rate-limited.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from tryon.body_model import BodyModel  # noqa: E402
from tryon.garment.process import analyse_photo, make_garment  # noqa: E402
from tryon.garment.shell import KINDS  # noqa: E402

API = "https://api.si.edu/openaccess/api/v1.0/search"
RAW = BACKEND / "data" / "raw" / "eval"
OUT_JSON = BACKEND.parent / "docs" / "notes" / "phase3_eval.json"
FIGURE = BACKEND.parent / "docs" / "img" / "phase3_clip_confusion.png"
QUERIES = {"tshirt": "t-shirt", "tanktop": "tank top OR sleeveless top", "shirt": "blouse OR shirt", "dress": "dress",
           "skirt": "skirt", "shorts": "shorts", "pants": "pants OR trousers", "kurta": "kurta", "palazzo": "palazzo", "peplum": "peplum top",
           "straight_pants": "straight leg trousers"}
LABELS = {"tshirt": "T-shirt", "tanktop": "Tank top", "shirt": "Shirt / blouse", "dress": "Dress", "skirt": "Skirt",
          "shorts": "Shorts", "pants": "Trousers", "kurta": "Kurta", "palazzo": "Palazzo", "peplum": "Peplum top",
          "straight_pants": "Straight trousers"}


def label_of(title: str) -> str | None:
    """Garment type from a museum title; None for ensembles, accessories and anything unclear."""
    t = title.lower()
    if " and " in t or " with matching " in t or "set" in t.split() or re.search(r"tintype|photograph|portrait", t):
        return None
    if "t-shirt" in t or "tee shirt" in t:
        return "tshirt"
    if "tank top" in t or "sleeveless top" in t or "camisole" in t:
        return "tanktop"
    if re.search(r"\bshorts\b", t):
        return "shorts"
    if re.search(r"\b(pants|trousers|slacks|jeans)\b", t) and "jumpsuit" not in t:
        return "pants"
    if "skirt" in t and "dress" not in t:
        return "skirt"
    if re.search(r"\bdress\b", t) and not re.search(r"dress (shirt|form|uniform|coat|shoe)|headdress|dressing", t):
        return "dress"
    if ("blouse" in t or re.search(r"\bshirt\b", t)) and "sweatshirt" not in t:
        return "shirt"
    return None


def fetch_candidates(kind: str, key: str, exclude: set[str]) -> list[dict]:
    """The labelled photos of one class; cached in data/raw/eval/<kind>.json so re-runs are offline."""
    cache = RAW / f"{kind}.json"
    if cache.exists():
        return [c for c in json.loads(cache.read_text()) if c["id"] not in exclude and label_of(c["title"]) == kind]
    q = f"{QUERIES[kind]} AND unit_code:NMAAHC AND online_media_type:Images"
    url = f"{API}?{urllib.parse.urlencode({'q': q, 'rows': 100, 'api_key': key})}"
    with urllib.request.urlopen(url, timeout=60) as resp:
        rows = json.load(resp)["response"]["rows"]
    out = []
    for r in rows:
        media = r.get("content", {}).get("descriptiveNonRepeating", {}).get("online_media", {}).get("media", [])
        media = [m for m in media if m.get("usage", {}).get("access") == "CC0" and m.get("type") == "Images"]
        if not media or label_of(r["title"]) != kind:
            continue
        mid = media[0].get("idsId") or media[0]["content"].split("id=")[-1]
        if mid not in exclude:
            out.append({"id": mid, "title": r["title"], "kind": kind,
                        "image": f"https://ids.si.edu/ids/deliveryService?id={mid}&max=640"})
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=1))
    return out


def download(item: dict) -> bytes:
    path = RAW / item["kind"] / f"{item['id']}.jpg"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(item["image"], timeout=60) as resp:
            path.write_bytes(resp.read())
    return path.read_bytes()


def plot_confusion(matrix: np.ndarray, path: Path, accuracy: float, n: int) -> None:
    """Rows: true classes that have photos; columns: every class CLIP could answer."""
    present = [i for i in range(len(KINDS)) if matrix[i].sum() or matrix[:, i].sum()]
    matrix = matrix[np.ix_(present, present)]
    kinds = [KINDS[i] for i in present]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.4, 4.6), facecolor="#fcfcfb")
    ax.imshow(rows, cmap="Blues", vmin=0, vmax=1)
    names = [LABELS[k] for k in kinds]
    ax.set_xticks(range(len(kinds)), names, fontsize=9, color="#52514e", rotation=20)
    ax.set_yticks(range(len(kinds)), names, fontsize=9, color="#52514e")
    for i in range(len(kinds)):
        for j in range(len(kinds)):
            if matrix[i, j]:
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=10,
                        color="white" if rows[i, j] > 0.55 else "#0b0b0b")
    ax.set_xlabel("CLIP zero-shot prediction", fontsize=9, color="#52514e")
    ax.set_ylabel("museum title", fontsize=9, color="#52514e")
    ax.set_title(f"Garment type, {n} unseen museum photos\nCLIP zero-shot: {accuracy:.0%} correct",
                 fontsize=10, color="#0b0b0b", loc="left")
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=15)
    args = ap.parse_args()
    key = os.environ.get("SI_API_KEY", "DEMO_KEY")
    samples = json.loads((BACKEND / "data" / "samples" / "samples.json").read_text())["samples"]
    exclude = {s["url"].rsplit("_", 1)[0] for s in samples} | {
        "NMAAHC-46E181D69FD42_5001", "NMAAHC-2007_3_158_001", "NMAAHC-2007_3_380_001",
        "NMAAHC-2007_3_5_001", "NMAAHC-2007_3_56_2_001", "NMAAHC-2007_3_647_001", "NMAAHC-2007_3_610_2_001"}

    items = []
    for kind in KINDS:
        found = fetch_candidates(kind, key, exclude)[: args.per_class]
        print(f"{kind}: {len(found)} photos")
        items += found

    model = BodyModel()
    results = []
    for item in items:
        record = {k: item[k] for k in ("id", "title", "kind")}
        t = time.perf_counter()
        try:
            photo = analyse_photo(download(item))
            scores = photo.scores["kind"]
            record["predicted"] = max(scores, key=scores.get)
            record["p_true"] = scores[item["kind"]]
            make_garment(model, photo, item["kind"])
            record["pipeline_ok"] = True
        except Exception as exc:   # noqa: BLE001 - every failure is a data point here
            record.setdefault("predicted", None)
            record["pipeline_ok"] = False
            record["error"] = f"{type(exc).__name__}: {exc}"
        record["seconds"] = round(time.perf_counter() - t, 2)
        results.append(record)
        mark = "ok " if record["pipeline_ok"] else "ERR"
        print(f"  {mark} {item['kind']:7s} -> {str(record['predicted']):7s} {item['title'][:70]}")

    classified = [r for r in results if r["predicted"]]
    idx = {k: i for i, k in enumerate(KINDS)}
    matrix = np.zeros((len(KINDS), len(KINDS)), int)
    for r in classified:
        matrix[idx[r["kind"]], idx[r["predicted"]]] += 1
    accuracy = float(np.trace(matrix) / max(matrix.sum(), 1))
    majority = float(matrix.sum(axis=1).max() / max(matrix.sum(), 1))
    per_class = {k: float(matrix[i, i] / matrix[i].sum()) for k, i in idx.items() if matrix[i].sum()}
    pipeline = float(np.mean([r["pipeline_ok"] for r in results]))
    summary = {
        "photos": len(results), "clip_accuracy": round(accuracy, 3), "majority_baseline": round(majority, 3),
        "per_class_accuracy": {k: round(v, 3) for k, v in per_class.items()},
        "confusion": {"order": list(KINDS), "matrix": matrix.tolist()},
        "pipeline_success": round(pipeline, 3),
        "median_seconds": float(np.median([r["seconds"] for r in results])),
        "source": "Smithsonian Open Access (NMAAHC), CC0; labels from museum titles", "results": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=1))
    plot_confusion(matrix, FIGURE, accuracy, int(matrix.sum()))
    print(f"\nCLIP zero-shot accuracy {accuracy:.1%} on {matrix.sum()} photos (majority class {majority:.1%})")
    print("per class:", {k: f"{v:.0%}" for k, v in per_class.items()})
    print(f"pipeline success (segment -> landmarks -> cut -> texture): {pipeline:.1%}")
    print(f"wrote {OUT_JSON.relative_to(BACKEND.parent)} and {FIGURE.relative_to(BACKEND.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
