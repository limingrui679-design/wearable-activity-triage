"""Compare frozen policies against exact within-person, within-predicted-activity budgets."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .cascade import BUDGETS, cutoff_for_budget
from .policy import (
    MODELS,
    ROOT,
    choose_threshold,
    read_predictions,
    require,
    serialize,
    source_labels,
)


@dataclass
class Cell:
    windows: int = 0
    selected: int = 0
    score_all: int = 0
    score_selected: int = 0

    @property
    def expected(self):
        # Each window has inclusion probability selected / windows under a uniform draw.
        return Fraction(self.selected * self.score_all, self.windows)


def number(value):
    return f"{float(value):.8f}"


def compare(rows, outcome, selected, experiment):
    """Group by information observable when the policy chooses its action."""
    require(
        set(rows) == set(outcome) and selected <= rows.keys(), "unaligned window IDs"
    )
    groups = defaultdict(lambda: defaultdict(Cell))
    for index, window in rows.items():
        c = groups[window.subject][window.predicted]
        c.windows += 1
        c.score_all += outcome[index]
        if index in selected:
            c.selected += 1
            c.score_selected += outcome[index]

    require(len(groups) >= 2, "omission check requires two participants")
    people, rates = [], []
    expected_total = Fraction(0)
    observed_total = 0
    details = []
    for subject, cells in sorted(groups.items()):
        expected = sum(c.expected for c in cells.values())
        observed = sum(c.score_selected for c in cells.values())
        n = sum(c.windows for c in cells.values())
        per100 = 100 * (observed - expected) / n
        rates.append(per100)
        expected_total += expected
        observed_total += observed
        people.append(
            {
                **experiment,
                "subject": subject,
                "windows": n,
                "selected": sum(c.selected for c in cells.values()),
                "observed": observed,
                "matched_expected": number(expected),
                "advantage_per_100_windows": number(per100),
            }
        )
        for label, c in sorted(cells.items()):
            details.append(
                {
                    **experiment,
                    "subject": subject,
                    "predicted_activity": label,
                    "windows": c.windows,
                    "selected": c.selected,
                    "score_all": c.score_all,
                    "observed": c.score_selected,
                    "matched_expected": number(c.expected),
                }
            )
    total_rate = sum(rates)
    omitted = [(total_rate - rate) / (len(rates) - 1) for rate in rates]
    return (
        {
            **experiment,
            "subjects": len(people),
            "windows": len(rows),
            "selected": len(selected),
            "observed": observed_total,
            "matched_expected": number(expected_total),
            "macro_advantage_per_100_windows": number(total_rate / len(people)),
            "subjects_positive": sum(r > 0 for r in rates),
            "subjects_tied": sum(r == 0 for r in rates),
            "subjects_negative": sum(r < 0 for r in rates),
            "omit_one_min": number(min(omitted)),
            "omit_one_max": number(max(omitted)),
        },
        people,
        details,
    )


def reports(validation, test):
    experiments = []
    for model in MODELS:
        rows = test[model]
        cutoff = choose_threshold(r.margin for r in validation[model].values())
        selected = {i for i, r in rows.items() if r.margin < cutoff}
        outcome = {i: int(r.predicted != r.actual) for i, r in rows.items()}
        experiments.append(
            compare(
                rows,
                outcome,
                selected,
                {
                    "decision": "review",
                    "model": model,
                    "training_budget_pct": 10,
                },
            )
        )
    base, fused = test["acc_logistic"], test["fused_logistic"]
    require(base.keys() == fused.keys(), "unpaired sensor windows")
    net = {}
    for i, a in base.items():
        b = fused[i]
        require(
            (a.subject, a.actual) == (b.subject, b.actual), "inconsistent sensor pair"
        )
        net[i] = int(b.predicted == b.actual) - int(a.predicted == a.actual)
    calibration = [r.margin for r in validation["acc_logistic"].values()]
    for budget in BUDGETS:
        cutoff = cutoff_for_budget(calibration, budget)
        selected = {i for i, r in base.items() if r.margin <= cutoff}
        experiments.append(
            compare(
                base,
                net,
                selected,
                {
                    "decision": "second_sensor",
                    "model": "acc_logistic",
                    "training_budget_pct": budget,
                },
            )
        )

    return {
        "matched-summary.csv": serialize([s for s, _, _ in experiments]),
        "matched-subject.csv": serialize([r for _, p, _ in experiments for r in p]),
        "matched-cells.csv": serialize([r for _, _, d in experiments for r in d]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    truth = source_labels(args.data_dir)
    val = read_predictions(
        args.results_dir / "validation.csv.gz", "train", truth["train"]
    )
    test = read_predictions(
        args.results_dir / "predictions.csv.gz", "test", truth["test"]
    )
    for name, content in reports(val, test).items():
        path = args.results_dir / name
        if args.write:
            path.write_text(content, encoding="utf-8")
        else:
            require(path.read_text(encoding="utf-8") == content, f"{name} differs")


if __name__ == "__main__":
    main()
