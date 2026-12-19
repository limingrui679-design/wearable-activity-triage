"""Label more windows or recruit more people? Hold the test panel fixed throughout."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import sys
import warnings
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import experiment as base

BUDGETS = (40, 80, 160)
SIZES = (1, 2, 4, 8)
ORDERS = ("hash", "prefix")
REPEATS = tuple(f"hash_{i}" for i in range(1, 16))
DRAWS = 20_000
SEED = 373


@contextmanager
def report_repeated_warnings():
    """On macOS, show each distinct matrix warning with its count across refits."""
    if sys.platform != "darwin" or sys.warnoptions:
        yield
        return
    counts = Counter()
    with warnings.catch_warnings():
        previous = warnings.showwarning

        def report(message, category, filename, lineno, file=None, line=None):
            if category is RuntimeWarning and str(message).endswith(
                "encountered in matmul"
            ):
                key = (str(message), filename, lineno)
                counts[key] += 1
                if counts[key] > 1:
                    return
            previous(message, category, filename, lineno, file, line)

        warnings.showwarning = report
        try:
            yield
        finally:
            for (message, source, line), count in counts.items():
                if count > 1:
                    print(
                        f"{source}:{line}: {message} ({count} occurrences)",
                        file=sys.stderr,
                    )


def ranked_windows(key, donors, order):
    """Order each donor/activity once so larger samples retain the smaller ones."""
    base.require(
        order in ORDERS + REPEATS and len(set(donors)) == len(donors), "Invalid design"
    )
    base.require(
        len(key) == len(set(map(tuple, key[:, [0, 2, 3]]))), "Duplicate window"
    )
    groups = {}

    def sorting_key(i):
        p, a, trial, window = key[i]
        if order == "prefix":
            return (trial, window)
        salt = "" if order == "hash" else order + "/"
        return hashlib.sha256(
            f"budget/{salt}{p}/{a}/{trial}/{window}".encode()
        ).digest()

    for person in donors:
        for activity in base.CLASSES:
            rows = np.flatnonzero((key[:, 0] == person) & (key[:, 1] == activity))
            groups[person, activity] = sorted(rows, key=sorting_key)
    return groups


def allocate(ranks, panel, budget):
    """Each donor supplies the same number of windows from each activity."""
    base.require(panel and len(set(panel)) == len(panel), "Invalid panel")
    size, remainder = divmod(budget, len(panel) * len(base.CLASSES))
    base.require(size > 0 and not remainder, "Unbalanced budget")
    indices = []
    for person in panel:
        for label in base.CLASSES:
            rows = ranks.get((person, label), ())
            base.require(len(rows) >= size, "Insufficient donor windows")
            indices.extend(rows[:size])
    base.require(len(set(indices)) == budget, "Repeated training window")
    return np.asarray(indices)


def local_fit(key, x, query, held_out, panel, budget, ranks):
    train = allocate(ranks, panel, budget)
    base.require(
        set(key[train, 0]) == set(panel) and not set(panel).intersection(held_out),
        "Participant leakage",
    )
    return base.predict(x[train], key[train, 1], query)


def rounded(x):
    return round(float(x), 6)


def report(hits, n):
    """Average over panels, weighting people equally for accuracy."""
    accuracy = base.person_scores(hits, n).mean(axis=1)
    recall = 100 * hits.mean(axis=0).sum(axis=0) / n.sum(axis=0)
    return {
        "panels": len(hits),
        "mean_person_accuracy_pct": rounded(accuracy.mean()),
        "panel_range_pct": [rounded(accuracy.min()), rounded(accuracy.max())],
        "recall_pct": [rounded(v) for v in recall],
        "balanced_recall_pct": rounded(recall.mean()),
    }


def paired(delta, n, draws):
    """Average over panels, then resample the 16 test people together across methods."""
    person = 100 * delta.sum(axis=-1) / n.sum(axis=-1)
    gains = person.mean(axis=1)
    mean_by_person = person.mean(axis=0)
    bounds = np.quantile(mean_by_person[draws].mean(axis=1), [0.025, 0.975])
    activity = 100 * delta.mean(axis=0).sum(axis=0) / n.sum(axis=0)
    return {
        "mean_person_delta_pp": rounded(gains.mean()),
        "conditional_ci95_pp": [rounded(v) for v in bounds],
        "pair_range_pp": [rounded(gains.min()), rounded(gains.max())],
        "pairs_improved": int(np.sum(gains > 1e-10)),
        "pairs_tied": int(np.sum(np.abs(gains) <= 1e-10)),
        "test_people_improved_on_average": int(np.sum(mean_by_person > 1e-10)),
        "recall_delta_pp": [rounded(v) for v in activity],
    }


def expansion(table, n, draws, size, budget):
    """Both expanded fits retain the exact initial labels and add the same number."""
    pairs = [
        (p, q)
        for p in table[size, budget]
        for q in table[2 * size, 2 * budget]
        if set(p).issubset(q)
    ]
    initial = np.array([table[size, budget][p] for p, _ in pairs])
    deeper = np.array([table[size, 2 * budget][p] for p, _ in pairs])
    wider = np.array([table[2 * size, 2 * budget][q] for _, q in pairs])
    return {
        "initial_people": size,
        "initial_windows": budget,
        "additional_windows": budget,
        "nested_pairs": len(pairs),
        "more_windows_minus_initial": paired(deeper - initial, n, draws),
        "more_people_minus_initial": paired(wider - initial, n, draws),
        "more_people_minus_more_windows": paired(wider - deeper, n, draws),
    }


def evaluate():
    source, (people, labels, x) = base.load()
    key = np.loadtxt(
        base.ROOT / "data/motionsense-acceleration.csv.gz",
        dtype=int,
        delimiter=",",
        skiprows=1,
        usecols=(0, 1, 2, 3),
    )
    base.require(np.array_equal(key[:, :2], np.c_[people, labels]), "Key alignment")
    order = base.groups(people).ravel().tolist()
    donors, test_ids = order[:8], order[8:]
    fit = np.isin(people, donors)
    base.require(set(people[~fit]) == set(test_ids), "Invalid test partition")
    training_key, training_x = key[fit], x[fit]
    query, truth = x[~fit], labels[~fit]
    test_ids = np.array(test_ids)
    n = base.correct_by_person(test_ids, people[~fit], truth, np.ones(len(truth), bool))
    base.require(
        n.shape == (16, 5) and n.sum() == len(truth) and np.all(n > 0), "Test panel"
    )
    draws = np.random.default_rng(SEED).integers(len(n), size=(DRAWS, len(n)))
    details = io.StringIO()
    writer = csv.writer(details, lineterminator="\n")
    writer.writerow(
        [
            "order",
            "budget",
            "donor_mask",
            "person_accuracy_pct",
            *base.ACTIVITIES,
            "prediction_sha256",
        ]
    )
    results = {
        "sha256": base.PINS,
        "donor_pool": len(donors),
        "held_out_people": len(n),
        "held_out_windows": int(n.sum()),
        "activities": list(base.ACTIVITIES),
        "test_windows_by_activity": n.sum(axis=0).tolist(),
        "bootstrap": {"unit": "held-out person", "seed": SEED, "draws": DRAWS},
        "frozen_uci": {},
        "selection": {},
    }

    def score(predictions):
        return base.correct_by_person(
            test_ids, people[~fit], truth, predictions == truth
        )

    sx, sy = source
    for feature, start in (("all", 0), ("invariant", 6)):
        hits = score(base.predict(sx[:, start:], sy, query[:, start:]))
        results["frozen_uci"][feature] = base.summary(hits, n)
    final_differences = {}
    for name in ORDERS + REPEATS:
        ranks = ranked_windows(training_key, donors, name)
        table, cells = {}, []
        for budget, size in itertools.product(BUDGETS, SIZES):
            if name in REPEATS and (budget != 160 or size < 4):
                continue
            by_panel = {}
            for panel in itertools.combinations(donors, size):
                pred = local_fit(
                    training_key, training_x, query, test_ids, panel, budget, ranks
                )
                hits = score(pred)
                by_panel[panel] = hits
                mask = sum(1 << donors.index(p) for p in panel)
                writer.writerow(
                    [
                        name,
                        budget,
                        mask,
                        f"{base.person_scores(hits, n).mean():.6f}",
                        *hits.sum(axis=0),
                        hashlib.sha256(pred.astype("u1").tobytes()).hexdigest(),
                    ]
                )
            table[size, budget] = by_panel
            cells.append(
                {
                    "people": size,
                    "windows": budget,
                    **report(np.array(list(by_panel.values())), n),
                }
            )
        final_differences[name] = table[8, 160][tuple(donors)] - np.array(
            list(table[4, 160].values())
        )
        if name in REPEATS:
            continue
        results["selection"][name] = {
            "cells": cells,
            "expansions": [
                expansion(table, n, draws, size, budget)
                for budget, size in itertools.product(BUDGETS[:-1], SIZES[:-1])
            ],
        }
    differences = [final_differences[k] for k in ("hash",) + REPEATS]
    gains = [paired(d, n, draws)["mean_person_delta_pp"] for d in differences]
    average = np.mean(differences, axis=0)
    results["window_sensitivity_8_vs_4_at_160"] = {
        "order_delta_pp": gains,
        "average_over_orders": paired(average, n, draws),
        "average_minus_prefix": paired(average - final_differences["prefix"], n, draws),
    }
    return results, details.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1), report_repeated_warnings():
        results, csv_text = evaluate()
    for name, text in (
        ("results.json", json.dumps(results, indent=2, allow_nan=False) + "\n"),
        ("panels.csv", csv_text),
    ):
        path = HERE / name
        if args.write:
            path.write_text(text)
        else:
            base.require(path.read_text() == text, f"Evidence changed in {name}")
    print(
        f"{len(csv_text.splitlines()) - 1} fits across two selection rules and {results['held_out_windows']} held-out windows."
    )
