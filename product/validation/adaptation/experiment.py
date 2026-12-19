"""Cross-fit a four-person device calibration panel against frozen UCI forecasts."""

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from activity import model, transfer

PINS = {
    "data/features.csv.gz": "5b51117c511ace281dc17dc92b6bfb89779d930ec6a42f58f1893bf7a6a6d8c6",
    "data/motionsense-acceleration.csv.gz": "070a80bd41a25b083db00631c31bebcc8d62e50c04c24189c6f2b2893af2e681",
}
FEATURES = ("invariant", "all")
METHODS = ("source", "pool", "local")
ACTIVITIES = ("walking", "upstairs", "downstairs", "sitting", "standing")
CLASSES = transfer.CLASSES
FOLDS = 6
SIZE = 4
PRIMARY = (1, 2, 3, 4, 5, 0)
DRAWS = 20000


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load():
    for name, sha in PINS.items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name)
    panels, acceleration = model.read_features(ROOT / "data/features.csv.gz")
    people, y, x = panels["train"]
    keep = np.isin(y, CLASSES)
    require(len(set(people[keep])) == 21 and keep.sum() == 5945, "UCI cohort")
    target = transfer.external()
    require(target[2].shape == (9829, 14), "MotionSense feature matrix")
    return (x[keep][:, acceleration], y[keep]), target


def groups(people):
    # Sort by an ID-only hash before opening labels or scores.
    order = sorted(
        set(map(int, people)),
        key=lambda i: hashlib.sha256(f"motion/{i}".encode()).digest(),
    )
    require(len(order) == FOLDS * SIZE, "Expected 24 distinct phone participants")
    return np.asarray(order).reshape(FOLDS, SIZE)


def correct_by_person(ids, people, y, correct):
    cells = (people[None, :, None] == ids[:, None, None]) & (y[:, None] == CLASSES)
    return np.count_nonzero(cells & correct[:, None], axis=1)


def predict(train, labels, query):
    cols = np.ones(train.shape[1], dtype=bool)
    guess, margin = model.predict(
        "acc_logistic", train, labels, query, cols, classes=CLASSES
    )
    require(
        np.isfinite(margin).all() and np.isin(guess, CLASSES).all(),
        "Nonfinite output or unrecognised activity",
    )
    return guess


def classify(source, target, split, start):
    """Store integer sufficient statistics. The train=test diagonal stays invalid."""
    sx, sy = source
    people, truth, tx = target
    sx, tx = sx[:, start:], tx[:, start:]
    frozen = predict(sx, sy, tx)
    out = np.full((len(METHODS), FOLDS, FOLDS, SIZE, len(CLASSES)), -1, dtype=int)
    for donor, calibration in enumerate(split):
        train = np.isin(people, calibration)
        test = ~train
        ids = np.delete(split, donor, axis=0).ravel()
        require(
            set(people[test]) == set(ids) and not np.isin(ids, calibration).any(),
            "A calibration participant reached scoring",
        )
        # Only calibration labels enter either fit. A fresh scaler is fitted each time.
        pooled = predict(np.vstack((sx, tx[train])), np.r_[sy, truth[train]], tx[test])
        local = predict(tx[train], truth[train], tx[test])
        other = np.arange(FOLDS) != donor
        for k, guess in enumerate((frozen[test], pooled, local)):
            counts = correct_by_person(
                ids, people[test], truth[test], guess == truth[test]
            )
            out[k, donor, other] = counts.reshape(FOLDS - 1, SIZE, -1)
    return out


def select(table, donors):
    """One scoring pass per person. Each calibration group is used exactly once."""
    require(
        sorted(donors) == list(range(FOLDS))
        and all(donor != test for test, donor in enumerate(donors)),
        "Invalid assignment",
    )
    counts = table[:, list(donors), np.arange(FOLDS)].reshape(
        len(METHODS), -1, len(CLASSES)
    )
    require(np.all(counts >= 0), "Missing out-of-fold counts")
    return counts


def person_scores(hits, denominators):
    require(
        np.all(denominators > 0) and np.all(hits >= 0) and np.all(hits <= denominators),
        "Invalid activity counts",
    )
    return 100 * hits.sum(axis=-1) / denominators.sum(axis=-1)


def summary(hits, n):
    accuracy = person_scores(hits, n)
    counts = hits.sum(axis=0)
    recall = 100 * counts / n.sum(axis=0)
    return {
        "mean_person_accuracy_pct": round(float(accuracy.mean()), 6),
        "balanced_recall_pct": round(float(recall.mean()), 6),
        "correct": int(counts.sum()),
        "recall_pct": recall.round(6).tolist(),
        "hits": counts.tolist(),
    }


def compare(counts, n):
    return {name: summary(v, n) for name, v in zip(METHODS, counts, strict=True)}


def sensitivity(table, n):
    assignment_scores = []
    for order in itertools.permutations(range(FOLDS)):
        if all(a != b for a, b in enumerate(order)):
            assignment_scores.append(
                person_scores(select(table, order), n).mean(axis=1)
            )
    scores = np.array(assignment_scores)
    require(len(scores) == 265 and np.ptp(scores[:, 0]) < 1e-10, "Assignment audit")
    return {
        "assignments": len(scores),
        "mean_person_accuracy_pct_range": {
            name: np.array([col.min(), col.max()]).round(6).tolist()
            for name, col in zip(METHODS, scores.T, strict=True)
        },
        "local_beats_pool": int((scores[:, 2] > scores[:, 1]).sum()),
        "local_beats_source": int((scores[:, 2] > scores[:, 0]).sum()),
    }


def fixed_panel(table, n):
    # Condition on a single calibration panel. Only the 20 remaining people are resampled.
    counts = table[:, 0, 1:].reshape(len(METHODS), -1, len(CLASSES))
    held = n[SIZE:]
    scores = person_scores(counts, held)
    indices = np.random.default_rng(731).integers(len(held), size=(DRAWS, len(held)))
    contrasts = {}
    for i, j in ((1, 0), (2, 0), (2, 1)):
        diff = scores[i] - scores[j]
        lo, hi = np.quantile(diff[indices].mean(axis=1), [0.025, 0.975])
        contrasts[f"{METHODS[i]}_minus_{METHODS[j]}"] = {
            "delta_pp": round(float(diff.mean()), 6),
            "ci95_pp": [round(float(lo), 6), round(float(hi), 6)],
        }
    return {
        "participants": len(held),
        "windows": int(held.sum()),
        "calibration_windows": int(n[:SIZE].sum()),
        "draws": DRAWS,
        "results": compare(counts, held),
        "paired": contrasts,
    }


def verify_original(split, n, source_hits, feature):
    rows = json.loads((ROOT / "site/transfer.json").read_text())
    frozen = {
        (r["person"], r["activity"]): (r["windows"], r[feature])
        for r in rows
        if r["cohort"] == "MotionSense"
    }
    observed = {
        (person, c): (n[i, j], source_hits[i, j])
        for i, person in enumerate(split.ravel())
        for j, c in enumerate(CLASSES)
    }
    require(
        len(frozen) == 120 and frozen == observed,
        "Baseline differs from frozen evidence",
    )


def study():
    source, target = load()
    people, truth, _ = target
    split = groups(people)
    n = correct_by_person(
        split.ravel(), people, truth, np.ones(len(people), dtype=bool)
    )
    require(n.sum() == len(people) and np.all(n > 0), "Incomplete evaluation panel")
    primary, alternate, fixed = {}, {}, {}
    with threadpool_limits(limits=1):
        for name, start in zip(FEATURES, (6, 0), strict=True):
            table = classify(source, target, split, start)
            counts = select(table, PRIMARY)
            verify_original(split, n, counts[0], "axes" if start == 0 else "invariant")
            primary[name] = compare(counts, n)
            alternate[name] = sensitivity(table, n)
            fixed[name] = fixed_panel(table, n)
    return {
        "participants": len(split.ravel()),
        "windows": len(people),
        "calibration_people": SIZE,
        "folds": FOLDS,
        "source_people": 21,
        "source_windows": len(source[1]),
        "features": list(FEATURES),
        "methods": list(METHODS),
        "activities": list(ACTIVITIES),
        "windows_by_activity": n.sum(axis=0).tolist(),
        "windows_by_fold": n.reshape(FOLDS, SIZE, -1).sum(axis=(1, 2)).tolist(),
        "primary": primary,
        "assignment_sensitivity": alternate,
        "fixed_panel": fixed,
        "sha256": PINS,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = study()
    output = HERE / "results.json"
    if args.write:
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        require(
            json.loads(output.read_text()) == result, "Calibration evidence changed"
        )
    for name in FEATURES:
        print(
            name,
            [
                row["mean_person_accuracy_pct"]
                for row in result["primary"][name].values()
            ],
        )
