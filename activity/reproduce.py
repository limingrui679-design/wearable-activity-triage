"""Recompute models, then replay decision policies from the fresh predictions."""

import tempfile
from pathlib import Path

from . import acquisition, cascade, matched, model, policy


def decisions(calibration, test):
    decisions_by_rule = {}
    for method in policy.MODELS:
        cutoff = policy.choose_threshold(r.margin for r in calibration[method].values())
        decisions_by_rule[method, "auto"] = {
            i for i, r in test[method].items() if r.margin >= cutoff
        }
    acc = "acc_logistic"
    margins = [r.margin for r in calibration[acc].values()]
    for percent in cascade.BUDGETS:
        cutoff = cascade.cutoff_for_budget(margins, percent)
        decisions_by_rule[acc, percent] = {
            i for i, r in test[acc].items() if r.margin <= cutoff
        }
    return decisions_by_rule


def load_predictions(root, truth):
    return (
        policy.read_predictions(root / "validation.csv.gz", "train", truth["train"]),
        policy.read_predictions(root / "predictions.csv.gz", "test", truth["test"]),
    )


def main():
    root = model.ROOT
    files = root / "results"
    data, acc = model.read_features(root / "data/features.csv.gz")
    truth = policy.source_labels(root / "data")
    original = load_predictions(files, truth)
    with tempfile.TemporaryDirectory() as folder:
        fresh = Path(folder)
        for name, (fields, rows) in model.evaluate(data, acc).items():
            model.check_file(files / name, fields, rows)
            model.save_file(fresh / name, fields, rows)
        retuned = load_predictions(fresh, truth)
        if decisions(*retuned) != decisions(*original):
            raise ValueError(
                "Fresh fits assigned different test windows to review or sensor routing"
            )
        reports = policy.reports(*retuned)
        reports.update(matched.reports(*retuned))
        reports.update(acquisition.reports(*retuned))
        train, test = retuned
        reports.update(
            cascade.budget_table(
                train["acc_logistic"].values(),
                test["acc_logistic"],
                test["fused_logistic"],
            )
        )
        for name, report in reports.items():
            if (files / name).read_text() != report:
                raise ValueError(f"Freshly retrained models changed {name}")
    print(
        "Fresh-model labels, per-window policy decisions, thresholds and all policy reports match."
    )


if __name__ == "__main__":
    main()
