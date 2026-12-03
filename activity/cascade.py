"""Use the second sensor only when the acceleration classifier is uncertain."""

import argparse
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from .policy import (
    ROOT,
    hash_order,
    read_predictions,
    require,
    serialize,
    source_labels,
)

BUDGETS = (0, 5, 10, 20, 40, 100)


def cutoff_for_budget(margins, percent):
    """Largest observed cutoff whose entire tie group fits the calibration budget."""
    if not 0 <= percent <= 100 or not margins:
        raise ValueError("A nonempty calibration sample and a percentage are required")
    if percent == 100:
        return 1_000_000
    remain = len(margins) * percent // 100
    cutoff = -1
    for value, group in groupby(sorted(margins)):
        width = sum(1 for _ in group)
        if width > remain:
            break
        remain -= width
        cutoff = value
    return cutoff


def evaluate(acc, fused, invoked):
    by_person = defaultdict(Counter)
    for index, a in acc.items():
        b = fused[index]
        require(
            (a.subject, a.actual) == (b.subject, b.actual), "inconsistent sensor pair"
        )
        c = by_person[a.subject]
        c["n"] += 1
        base_correct = a.predicted == a.actual
        use_gyro = index in invoked
        c["gyro"] += use_gyro
        correct = (b if use_gyro else a).predicted == a.actual
        c["correct"] += correct
        c["fixed"] += correct and not base_correct
        c["introduced"] += base_correct and not correct
    totals = sum(by_person.values(), Counter())
    overall = {
        "windows": len(acc),
        "gyro_windows": len(invoked),
        "gyro_share": f"{len(invoked) / len(acc):.8f}",
        "correct": totals["correct"],
        "errors_fixed": totals["fixed"],
        "errors_introduced": totals["introduced"],
        "accuracy": f"{totals['correct'] / len(acc):.8f}",
        "participant_macro_accuracy": f"{sum(c['correct'] / c['n'] for c in by_person.values()) / len(by_person):.8f}",
    }
    return overall, [
        {
            "subject": subject,
            "windows": c["n"],
            "gyro_windows": c["gyro"],
            "correct": c["correct"],
            "errors_fixed": c["fixed"],
            "errors_introduced": c["introduced"],
            "accuracy": f"{c['correct'] / c['n']:.8f}",
        }
        for subject, c in sorted(by_person.items())
    ]


def budget_table(training, acc, fused):
    require(
        set(acc) == set(fused) and bool(acc), "both sensors require identical windows"
    )
    margins = [row.margin for row in training]
    ranked = hash_order(list(acc.values()))
    rows, by_subject = [], []
    for percent in BUDGETS:
        cutoff = cutoff_for_budget(margins, percent)
        routed = {i for i, row in acc.items() if row.margin <= cutoff}
        for name, invoked in [
            ("margin_gate", routed),
            ("hash_matched", set(ranked[: len(routed)])),
        ]:
            summary, people = evaluate(acc, fused, invoked)
            label = {"calibration_budget_percent": percent, "policy": name}
            rows.append(
                {
                    **label,
                    "max_acc_margin_millionths": cutoff
                    if name == "margin_gate"
                    else "",
                    **summary,
                }
            )
            by_subject.extend({**label, **person} for person in people)
    return {
        "sensor-budget.csv": serialize(rows),
        "sensor-subject.csv": serialize(by_subject),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    truth = source_labels(args.data)
    train = read_predictions(
        args.results / "validation.csv.gz", "train", truth["train"]
    )
    test = read_predictions(args.results / "predictions.csv.gz", "test", truth["test"])
    content = budget_table(
        train["acc_logistic"].values(), test["acc_logistic"], test["fused_logistic"]
    )
    for name, table in content.items():
        path = args.results / name
        if args.write:
            path.write_text(table, encoding="utf-8")
        else:
            require(table == path.read_text(encoding="utf-8"), f"{name} differs")


if __name__ == "__main__":
    main()
