"""Compare the same five-activity classifiers across co-carried HHAR phones."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import model, transfer
from .phone_source import (
    DATA,
    FAMILIES,
    FEATURE_HEADER,
    KEYS,
    PANEL_HEADER,
    PEOPLE,
    PHONES,
    devices,
    require,
)

BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / "results/hhar"
MODES = ("majority", "axes", "invariant")
GRIDS = (0, 1280)
GAPS = (60, 100, 200)
BLOCKS_SHA = "3274f12904dbce5917a704baf519ea300632ec2844398a8a4591151ad9960109"
VALUES_SHA = "9a0d7ad42a40bfa4eed004d1f42581895fa8f7604471bfc99ec8b68e8a4f58b1"


def read():
    text = (DATA / "blocks.csv").read_bytes()
    with gzip.open(DATA / "readings.csv.gz", "rb") as f:
        raw = f.read()
    require(
        hashlib.sha256(text).hexdigest() == BLOCKS_SHA
        and hashlib.sha256(raw).hexdigest() == VALUES_SHA,
        "HHAR input mismatch",
    )
    matrix = csv.reader(io.StringIO(text.decode()))
    require(next(matrix) == KEYS + [PANEL_HEADER], "reference header")
    labels = [r for r in matrix]
    index = {tuple(r[:4]): i for i, r in enumerate(labels)}
    require(len(index) == len(labels), "duplicate opportunity")
    group = np.array(
        [(int(g), PEOPLE.index(u), int(y), int(m)) for g, u, _, y, m in labels]
    )
    require(
        set(group[:, 0]) == set(GRIDS)
        and set(group[:, 2]) == set(range(1, 6))
        and np.all((group[:, 3] > 0) & (group[:, 3] < (1 << 17))),
        "activity or eligibility",
    )
    reader = csv.reader(io.StringIO(raw.decode()))
    require(next(reader) == FEATURE_HEADER, "signal header")
    rows = list(reader)
    loc = np.array([(index[tuple(r[:4])], PHONES.index(r[4]), int(r[5])) for r in rows])
    require(
        len(np.unique(loc[:, :2], axis=0)) == len(rows)
        and np.all((loc[:, 2] > 0) & (loc[:, 2] <= 200)),
        "duplicate or bad signal",
    )
    x = np.asarray([r[6:] for r in rows], dtype=float)
    require(x.shape == (len(rows), 14) and np.isfinite(x).all(), "bad feature matrix")
    return labels, group, loc, x


def classify(x):
    train, acc = model.read_features(BASE / "data/features.csv.gz")
    _, y, matrix = train["train"]
    valid = np.isin(y, transfer.CLASSES)
    tr = matrix[valid][:, acc]
    preds = []
    with threadpool_limits(limits=1):
        for method, start in [
            ("majority", 0),
            ("acc_logistic", 0),
            ("acc_logistic", 6),
        ]:
            pred, _ = model.predict(
                method,
                tr[:, start:],
                y[valid],
                x[:, start:],
                np.ones(tr.shape[1] - start, dtype=bool),
                classes=transfer.CLASSES,
            )
            preds.append(pred)
    return np.column_stack(preds)


def cube(group, loc, guesses, origin, limit):
    """Block by phone by classifier. A zero output means abstention."""
    grid = group[:, 0] == origin
    valid = loc[:, 2] <= limit
    all_predictions = np.zeros((len(group), 8, 3), dtype=np.int8)
    i, j = loc[valid, :2].T
    all_predictions[i, j] = guesses[valid]
    return group[grid, 1:], all_predictions[grid]


def rates(groups, preds, panel):
    """Average across windows within activity within person. Never drop a failed call."""
    use = groups[:, 2] & (1 << panel) != 0
    user, y, _ = groups[use].T
    take = [PHONES.index(name) for name in devices(panel)]
    p = preds[use][:, take, :]
    cells = user * 5 + y - 1
    n = np.bincount(cells, minlength=45)
    require(len(n) == 45 and np.min(n) > 0, "missing person/activity cell")
    count = np.zeros((45, len(take), 4), dtype=int)
    np.add.at(
        count,
        cells,
        np.concatenate(((p[:, :, 0:1] > 0), p == y[:, None, None]), axis=2).astype(int),
    )
    require(np.all(count[:, :, 1:] <= count[:, :, :1]), "correct exceeds returned")
    return n.reshape(9, 5), count.reshape(9, 5, len(take), 4)


def coverage(count, n):
    return (count / n[:, :, None, None]).mean(axis=1)


def candidates(person_rates):
    """Eight fixed options in family then classifier order. Exclude majority from selection."""
    return (
        np.repeat(person_rates[:, :, 0], 2, axis=1),
        person_rates[:, :, 2:].reshape(len(person_rates), 8),
    )


def select(emitted, correct, policy):
    require(
        emitted.shape == correct.shape
        and emitted.ndim == 2
        and len(emitted) > 0
        and np.all((correct >= 0) & (correct <= emitted + 1e-12))
        and np.all(emitted <= 1 + 1e-12),
        "invalid training rates",
    )
    cov, hits = emitted.mean(axis=0), correct.mean(axis=0)
    if policy == "answered":
        objective = np.divide(hits, cov, out=np.full_like(hits, -np.inf), where=cov > 0)
    elif policy == "opportunity":
        objective = hits
    else:
        raise ValueError("unknown policy")
    require(np.any(cov > 0), "no arrivals")
    return int(np.argmax(objective))


def run_folds(panels):
    rows = []
    for panel in range(16):
        train = candidates(panels[panel])
        test = candidates(panels[15 - panel])
        for person in range(9):
            keep = np.arange(9) != person
            row = {"panel": panel, "person": PEOPLE[person]}
            for policy in ["answered", "opportunity"]:
                choice = select(train[0][keep], train[1][keep], policy)
                row[policy + "_family"] = FAMILIES[choice // 2]
                row[policy + "_method"] = MODES[1 + choice % 2]
                row[policy + "_returned"] = float(test[0][person, choice])
                row[policy + "_correct"] = float(test[1][person, choice])
            row["uniform"] = float(test[1][person].mean())
            rows.append(row)
    return rows


def rnd(x):
    return round(float(x), 10)


def compare(rows):
    a = np.array([r["answered_correct"] for r in rows])
    b = np.array([r["opportunity_correct"] for r in rows])
    delta = b - a
    people = delta.reshape(16, 9).mean(axis=0)
    changed = sum(
        (r["answered_family"], r["answered_method"])
        != (r["opportunity_family"], r["opportunity_method"])
        for r in rows
    )
    return {
        "choices": len(rows),
        "switched": changed,
        "answered": rnd(a.mean()),
        "opportunity": rnd(b.mean()),
        "uniform": rnd(np.mean([r["uniform"] for r in rows])),
        "difference": rnd(delta.mean()),
        "by_person": [rnd(x) for x in people],
        "by_panel": [rnd(x) for x in delta.reshape(16, 9).mean(axis=1)],
        "omitted_person_range": [
            rnd(x)
            for x in (
                (people.sum() - people.max()) / 8,
                (people.sum() - people.min()) / 8,
            )
        ],
        "improved": int((delta > 1e-12).sum()),
        "worse": int((delta < -1e-12).sum()),
        "selections": {
            rule: dict(
                sorted(
                    Counter(
                        r[rule + "_family"] + "/" + r[rule + "_method"] for r in rows
                    ).items()
                )
            )
            for rule in ("answered", "opportunity")
        },
    }


def describe(n, counts, panel, preds):
    values = coverage(counts, n)
    result = []
    for j, name in enumerate(PHONES):
        p = values[:, j, :].mean(axis=0)
        item = {
            "phone": name,
            "returned": int(counts[:, :, j, 0].sum()),
            "coverage": rnd(p[0]),
        }
        for m, method in enumerate(MODES):
            item[method] = {
                "correct": int(counts[:, :, j, 1 + m].sum()),
                "effective": rnd(p[m + 1]),
                "answered": rnd(p[m + 1] / p[0]) if p[0] else None,
            }
        result.append(item)
    overlap = []
    for j in range(0, 8, 2):
        x, y = preds[:, j, 2], preds[:, j + 1, 2]
        a, b = x == panel[:, 1], y == panel[:, 1]
        both = (x > 0) & (y > 0)
        overlap.append(
            {
                "family": FAMILIES[j // 2],
                "shared": int(both.sum()),
                "disagree": int(((x != y) & both).sum()),
                "shared_first": int((a & both).sum()),
                "shared_second": int((b & both).sum()),
                "alone_first": int((a & ~both).sum()),
                "alone_second": int((b & ~both).sum()),
            }
        )
    return result, overlap


def rows_csv(rows):
    stream = io.StringIO()
    csvout = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
    csvout.writeheader()
    csvout.writerows(rows)
    return stream.getvalue()


def run():
    _labels, group, loc, x = read()
    guesses = classify(x)
    panels = []
    folds = []
    slices = []
    for origin in GRIDS:
        for gap in GAPS:
            key = {"origin_ms": origin, "max_gap_ms": gap}
            meta, pred = cube(group, loc, guesses, origin, gap)
            samples = [
                coverage(count, n)
                for n, count in (rates(meta, pred, j) for j in range(16))
            ]
            trial = run_folds(samples)
            folds.extend(
                {
                    **key,
                    **{
                        k: (rnd(v) if isinstance(v, float) else v) for k, v in r.items()
                    },
                }
                for r in trial
            )
            n, counts = rates(meta, pred, 16)
            valid = (meta[:, 2] & (1 << 16)) != 0
            stats, overlap = describe(n, counts, meta[valid], pred[valid])
            for i, user in enumerate(PEOPLE):
                for c in range(5):
                    for d, device in enumerate(PHONES):
                        emitted, *correct = map(int, counts[i, c, d])
                        slices.append(
                            dict(
                                **key,
                                person=user,
                                activity=c + 1,
                                device=device,
                                reference=int(n[i, c]),
                                returned=emitted,
                                **dict(zip(MODES, correct, strict=True)),
                            )
                        )
            panels.append(
                dict(
                    **key,
                    opportunities=int(n.sum()),
                    all_eight=int((pred[valid, :, 0] > 0).all(axis=1).sum()),
                    devices=stats,
                    paired=overlap,
                    selection=compare(trial),
                )
            )
    return {
        "summary.json": json.dumps(panels, sort_keys=True, indent=2) + "\n",
        "held-out.csv": rows_csv(folds),
        "activity.csv": rows_csv(slices),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    for name, text in run().items():
        if args.write:
            RESULTS.mkdir(exist_ok=True, parents=True)
            (RESULTS / name).write_text(text)
        else:
            require((RESULTS / name).read_text() == text, name + " differs from rerun")
        print(name, len(text.splitlines()), "lines")


if __name__ == "__main__":
    main()
