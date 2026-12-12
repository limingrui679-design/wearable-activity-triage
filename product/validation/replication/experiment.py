"""One fusion decision per five windows, transferred to a second device cohort."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

# isort: split
from rotation import ARCHIVE, SHA, SOURCE, rebuild, require

HERE = Path(__file__).resolve().parent
INPUTS = {
    "data/features.csv.gz": "5b51117c511ace281dc17dc92b6bfb89779d930ec6a42f58f1893bf7a6a6d8c6",
    "data/motionsense-acceleration.csv.gz": "070a80bd41a25b083db00631c31bebcc8d62e50c04c24189c6f2b2893af2e681",
    "activity/model.py": "3cc56f59cbb71a24b9283bda3fc03d5cfafee60b6fb24932b8499b7009941b9f",
    "activity/prepare.py": "136ad753d0d31e650eb509f4b32cad7640b2302ef93ec1d9f5b410bacb980bf7",
}
ROTATION_SHA = "3dc30f4a9a6c3c21bff4dd2f260bbc300e6357473a12c0d1dd0fc1e0353e556a"
LABELS = np.arange(1, 6)
METHODS = (
    "Acceleration",
    "Random expectation",
    "Margin trigger",
    "Learned stopping",
    "Block hindsight",
    "Always fuse",
)
WIDTH = 5


def load_external(root, raw, suffixes):
    require(
        hashlib.sha256(raw).hexdigest() == ROTATION_SHA, "unrecognized rotation release"
    )
    with gzip.open(root / "data/motionsense-acceleration.csv.gz", "rt") as f:
        acc = list(csv.DictReader(f))
    gyro = list(csv.DictReader(io.StringIO(raw.decode("ascii"))))
    require(len(acc) == len(gyro) == 9829, "missing external rows")
    metadata = ("person", "activity", "trial", "window")
    keys, matrix = [], []
    for a, b in zip(acc, gyro, strict=True):
        key = tuple(int(a[k]) for k in metadata)
        require(key == tuple(int(b[k]) for k in metadata), "sensor pairing changed")
        keys.append(key)
        matrix.append([float(row[k]) for row in (a, b) for k in suffixes[6:]])
    people, labels, trial, window = np.array(keys).T
    sessions = people * 100 + trial
    rows = np.asarray(matrix)
    require(
        len(np.unique(people)) == 24 and np.isfinite(rows).all(),
        "invalid external panel",
    )
    for session in np.unique(sessions):
        mask = sessions == session
        require(
            np.array_equal(window[mask], np.arange(mask.sum())), "trial order changed"
        )
    return people, labels, rows, sessions


def uci_panel(panel):
    people, labels, values = panel
    ok = np.isin(labels, LABELS)
    # Eight orientation-invariant summaries for each sensor.
    x = np.column_stack([values[:, 6:14], values[:, 20:28]])
    return people[ok], labels[ok], x[ok], people[ok]


def pred(model, training_x, training_y, x):
    first, margin = model.predict(
        "acc_logistic", training_x, training_y, x, np.arange(16) < 8, classes=LABELS
    )
    extra, _ = model.predict(
        "fused_logistic", training_x, training_y, x, np.arange(16) < 8, classes=LABELS
    )
    # Round at a fixed reporting precision to stabilise ties across linear algebra builds.
    return np.column_stack((first, np.round(margin, 6), extra))


def blocks(sessions, offset=0, stride=1):
    out = []
    for session in np.unique(sessions):
        idx = np.flatnonzero(sessions == session)[offset::stride]
        out.extend(idx[: len(idx) // WIDTH * WIDTH].reshape(-1, WIDTH))
    batch = np.array(out)
    require(
        len(np.unique(batch)) == batch.size
        and np.all(sessions[batch] == sessions[batch[:, :1]]),
        "invalid block",
    )
    return batch


def state(signals, grid):
    band = np.searchsorted(grid, signals[:, 1], side="right")
    return (signals[:, 0].astype(int) - 1) * 5 + band


def train_rule(model, train):
    """Estimate immediate gain and the value of waiting on out-of-fold predictions."""
    people, labels, x, sessions = train
    logits = np.empty((len(labels), 3))
    seen = np.zeros(len(labels), dtype=int)
    for fit, valid in model.participant_folds(people):
        require(not len(np.intersect1d(people[fit], people[valid])), "person leakage")
        logits[valid] = pred(model, x[fit], labels[fit], x[valid])
        seen[valid] += 1
    require(np.all(seen == 1), "incorrect fold coverage")
    grid = np.quantile(logits[:, 1], [0.2, 0.4, 0.6, 0.8])
    groups = state(logits, grid)
    gain = (logits[:, 2] == labels).astype(int) - (logits[:, 0] == labels).astype(int)
    # Partial pooling protects small predicted-class and confidence cells.
    freq = np.bincount(groups, minlength=25)
    now = (np.bincount(groups, weights=gain, minlength=25) + 25 * gain.mean()) / (
        freq + 25
    )
    batch = blocks(sessions)
    actions = np.ones((WIDTH, 25), dtype=bool)
    future = gain[batch[:, -1]]
    for j in range(WIDTH - 2, -1, -1):
        g = groups[batch[:, j]]
        counts = np.bincount(g, minlength=25)
        wait = (np.bincount(g, weights=future, minlength=25) + 25 * future.mean()) / (
            counts + 25
        )
        actions[j] = now >= wait
        future = np.where(actions[j, g], gain[batch[:, j]], future)
    return grid, actions


def select_positions(first, batch, rule):
    """Act on the first qualifying window. Only the hindsight comparator sees future margins."""
    grid, policy = rule
    groups = state(first, grid)[batch]
    trigger = first[batch, 1] <= grid[0]
    trigger[:, -1] = True
    stop = policy[np.arange(WIDTH)[None, :], groups]
    require(stop[:, -1].all(), "unspent fusion opportunity")
    chosen = np.argmax(stop, axis=1)
    # Independently replay every learned decision from a stream of observed states.
    streamed = [next(j for j, g in enumerate(row) if policy[j, g]) for row in groups]
    require(np.array_equal(streamed, chosen), "future information changed a decision")
    return [np.argmax(trigger, axis=1), chosen, np.argmin(first[batch, 1], axis=1)]


def intervals(deltas):
    rng = np.random.default_rng(170)
    people = len(deltas)
    bootstrap = deltas[rng.integers(0, people, size=(20000, people))].mean(axis=1)
    return {
        "difference_pp": round(float(deltas.mean()), 5),
        "participant_bootstrap_95_pp": np.quantile(bootstrap, [0.025, 0.975])
        .round(5)
        .tolist(),
        "wins_ties_losses": [
            int(np.count_nonzero(op(deltas, 1e-8)))
            for op in (
                np.greater,
                lambda arr, tol: abs(arr) <= tol,
                lambda arr, tol: arr < -tol,
            )
        ],
        "leave_one_out_range_pp": [
            round(float((sum(deltas) - d) / (people - 1)), 5)
            for d in (max(deltas), min(deltas))
        ],
    }


def evaluate(scope, output, rule, offset=0, stride=1, full=True):
    people, labels, _, sessions = scope
    b = blocks(sessions, offset=offset, stride=stride)
    picks = select_positions(output[:, :2], b, rule)
    a = (labels[b] == output[b, 0]).astype(float)
    f = (labels[b] == output[b, 2]).astype(float)
    gain = f - a
    random = a + gain / WIDTH
    totals = [a, random]
    for ids in picks:
        choose = ids[:, None] == np.arange(WIDTH)
        require(np.all(choose.sum(axis=1) == 1), "fusion budget breached")
        totals.append(np.where(choose, f, a))
    totals.append(f)
    scores = np.array(totals)
    participants = np.unique(people)
    per_person = (
        np.array([scores[:, people[b] == p].mean(axis=1) for p in participants]) * 100
    )
    # Alternative random baseline, averaging over all five fixed sensor positions.
    check = np.mean(
        [np.where(np.arange(WIDTH) == j, f, a) for j in range(WIDTH)], axis=0
    )
    require(np.allclose(check, random), "random expectation differs")
    result = {
        "n_people": len(participants),
        "windows": int(b.size),
        "slots": len(b),
        "mean_person_accuracy_pct": dict(
            zip(METHODS, per_person.mean(axis=0).round(6).tolist(), strict=True)
        ),
    }
    if full:
        result["correct_by_method"] = dict(
            zip(METHODS, scores.sum(axis=(1, 2)).round(2).tolist(), strict=True)
        )
        result["learned_vs"] = {
            method: intervals(per_person[:, 3] - per_person[:, j])
            for j, method in enumerate(METHODS)
            if j != 3
        }
        result["margin_vs"] = {
            method: intervals(per_person[:, 2] - per_person[:, j])
            for j, method in enumerate(METHODS)
            if j in (0, 1)
        }
        result["recall_by_activity_pct"] = {
            str(c): (100 * scores[:, labels[b] == c].mean(axis=1)).round(4).tolist()
            for c in LABELS
        }
        # Include all residual trial tails in a separate descriptive sensitivity check.
        # Budgeted policies leave these windows on the acceleration path.
        all_scores = np.repeat(
            (labels == output[:, 0])[None, :], len(METHODS), axis=0
        ).astype(float)
        all_scores[-1] = labels == output[:, 2]
        all_scores[:, b] = scores
        complete = (
            np.array([all_scores[:, people == p].mean(axis=1) for p in participants])
            * 100
        )
        result["with_incomplete_tails"] = {
            "windows": len(labels),
            "mean_person_accuracy_pct": dict(
                zip(METHODS, complete.mean(axis=0).round(6).tolist(), strict=True)
            ),
        }
        # Bracket attainable utility when restricted to exactly one fusion per block.
        high = (a.sum(axis=1) + gain.max(axis=1)) / WIDTH
        ceiling = [high[people[b[:, 0]] == p].mean() * 100 for p in participants]
        require(
            np.all(np.array(ceiling)[:, None] + 1e-9 >= per_person[:, 1:5]),
            "oracle bound violated",
        )
        result["label_oracle_mean_person_accuracy_pct"] = round(
            float(np.mean(ceiling)), 6
        )
        result["windows_by_activity"] = np.bincount(labels[b].ravel(), minlength=6)[
            1:
        ].tolist()
        result["learned_stop_counts"] = np.bincount(picks[1], minlength=WIDTH).tolist()
        result["per_person_pct"] = per_person.round(4).tolist()
        result["corrections_and_reversals"] = {
            METHODS[j]: [int((scores[j] > a).sum()), int((scores[j] < a).sum())]
            for j in (2, 3, 4, 5)
        }
    return result


def study(root, raw):
    for rel, sha in INPUTS.items():
        require(
            hashlib.sha256((root / rel).read_bytes()).hexdigest() == sha,
            f"input changed: {rel}",
        )
    sys.path.insert(0, str(root))
    from activity import model, prepare

    panels, _ = model.read_features(root / "data/features.csv.gz")
    fit, test = (uci_panel(panels[k]) for k in ("train", "test"))
    transfer = load_external(root, raw, prepare.SUFFIXES)
    require((len(set(fit[0])), len(set(test[0]))) == (21, 9), "unexpected split")
    with threadpool_limits(limits=1):
        rule = train_rule(model, fit)
        native, external = [
            pred(model, fit[2], fit[1], scope[2]) for scope in (test, transfer)
        ]
    internal = evaluate(test, native, rule)
    primary = evaluate(transfer, external, rule)
    details = {
        "uci_training_windows": len(fit[1]),
        "input_sha256": INPUTS,
        "motionsense_raw_sha256": SHA,
        "rotation_rows_sha256": ROTATION_SHA,
        "margin_cuts": rule[0].round(7).tolist(),
        "stop_cells_by_position": [np.flatnonzero(row).tolist() for row in rule[1]],
        "uci": internal,
        "motion": primary,
        "uci_stride_two": evaluate(test, native, rule, stride=2, full=False),
        "motion_offset_checks": [
            evaluate(transfer, external, rule, offset=i, full=False)
            for i in range(1, 5)
        ],
    }
    return details


def report(details):
    panel = details["motion"]
    reference = details["uci"]["mean_person_accuracy_pct"]
    scores = panel["mean_person_accuracy_pct"]
    rows = []
    for name in METHODS:
        rate = "All" if name == METHODS[5] else "No" if name == METHODS[0] else "20% of"
        rows.append(
            [
                name,
                scores[name],
                f"{rate} windows fused · UCI holdout {reference[name]:.2f}%",
            ]
        )
    details["method_order"] = list(METHODS)
    return {
        "title": "Which windows merit a second sensor on a new phone?",
        "answer": f"Across 24 MotionSense participants, a simple trigger scored {scores[METHODS[2]]:.2f}% "
        f"versus {scores[METHODS[3]]:.2f}% for learned stopping with one fusion per five windows. "
        "Neither policy identified a single standing window.",
        "metric": "Average participant accuracy on MotionSense (%)",
        "unit": "%",
        "digits": 2,
        "rows": rows,
        "method": "We trained two classifiers and a stopping rule on 21 UCI participants. Frozen models "
        f"scored {panel['windows']:,} paired windows from raw MotionSense phone recordings. "
        "Every budgeted rule selected one window per block. Random selection is an exact "
        "expectation and hindsight uses all five margins.",
        "boundary": "This replay prices fusion calls on recorded signals. Battery life was unmeasured. "
        "The paired 95% interval for learned stopping versus the trigger includes zero.",
        "source": "UCI HAR and MotionSense · paired acceleration and rotation rate",
        "sourceUrl": SOURCE,
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.record and not args.cache:
        parser.error("--record requires --cache")
    root = args.root.resolve()
    raw = (
        rebuild(root, args.cache.resolve())
        if args.record
        else gzip.decompress(ARCHIVE.read_bytes())
    )
    results = report(study(root, raw))
    path = HERE / "results.json"
    if args.check:
        require(json.loads(path.read_text()) == results, "published results differ")
    else:
        if args.record:
            ARCHIVE.write_bytes(gzip.compress(raw, mtime=0))
        path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
    print(results["answer"])


if __name__ == "__main__":
    main()
