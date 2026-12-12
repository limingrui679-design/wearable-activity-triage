"""Learn when fused predictions improve over acceleration, using cross-fitted training windows."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import groupby

from .cascade import BUDGETS, evaluate
from .policy import (
    ACTIVITIES,
    ROOT,
    read_predictions,
    require,
    serialize,
    source_labels,
)


def fit(acc, fused):
    require(set(acc) == set(fused) and bool(acc), "unpaired training windows")
    margins = sorted(r.margin for r in acc.values())
    edges = [margins[(len(margins) * q + 4) // 5 - 1] for q in range(1, 5)]
    counts, sums = Counter(), Counter()
    for i, row in acc.items():
        second = fused[i]
        require(
            (row.subject, row.actual) == (second.subject, second.actual),
            "unaligned labels",
        )
        gain = int(second.predicted == row.actual) - int(row.predicted == row.actual)
        band = bisect_left(edges, row.margin)
        for key in [(band, row.predicted), (band, None), (None, None)]:
            counts[key] += 1
            sums[key] += gain
    gains = {}
    for band in range(5):
        parent = (band, None) if counts[band, None] else (None, None)
        prior = Fraction(sums[parent], counts[parent])
        for activity in ACTIVITIES:
            gains[band, activity] = (sums[band, activity] + 25 * prior) / (
                counts[band, activity] + 25
            )
    return edges, gains


def rank_key(row, rule):
    edges, gains = rule
    return -gains[bisect_left(edges, row.margin), row.predicted], row.margin


def cutoff(scores, percent):
    require(0 <= percent <= 100 and bool(scores), "invalid calibration budget")
    remaining = len(scores) * percent // 100
    threshold = None
    for score, items in groupby(sorted(scores)):
        size = sum(1 for _ in items)
        if size > remaining:
            break
        threshold = score
        remaining -= size
    return threshold


def select(test, rule, threshold, percent):
    if percent == 100:
        return set(test)
    return {
        i
        for i, r in test.items()
        if threshold is not None and rank_key(r, rule) <= threshold
    }


def reports(train, test):
    acc, fused = test["acc_logistic"], test["fused_logistic"]
    training = train["acc_logistic"]
    require(
        {r.subject for r in training.values()}.isdisjoint(
            r.subject for r in acc.values()
        ),
        "training and test participants overlap",
    )
    rule = fit(training, train["fused_logistic"])
    scores = [rank_key(row, rule) for row in training.values()]
    people = defaultdict(list)
    for row in acc.values():
        people[row.subject].append(row)
    summary, by_subject = [], []
    for budget in BUDGETS:
        routed = select(acc, rule, cutoff(scores, budget), budget)
        matched = set()
        for batch in people.values():
            n = sum(row.index in routed for row in batch)
            ordered = sorted(batch, key=lambda row: (row.margin, row.index))
            matched.update(row.index for row in ordered[:n])
        for policy, selection in [
            ("learned_gain", routed),
            ("matched_margin", matched),
        ]:
            account, subjects = evaluate(acc, fused, selection)
            keys = {"training_budget": budget, "selector": policy}
            summary.append({**keys, **account})
            by_subject.extend({**keys, **s} for s in subjects)
    return {
        "acquisition.csv": serialize(summary),
        "acquisition-subject.csv": serialize(by_subject),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    truth = source_labels(ROOT / "data")
    train, test = (
        read_predictions(ROOT / "results" / file, split, truth[split])
        for split, file in [
            ("train", "validation.csv.gz"),
            ("test", "predictions.csv.gz"),
        ]
    )
    for file, text in reports(train, test).items():
        path = ROOT / "results" / file
        if args.write:
            path.write_text(text)
        else:
            require(path.read_text() == text, f"{file} differs")


if __name__ == "__main__":
    main()
