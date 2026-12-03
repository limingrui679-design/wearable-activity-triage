"""Replay a train-calibrated review policy on previously unseen HAR participants."""

import argparse
import csv
import gzip
import hashlib
import io
import re
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("acc_logistic", "fused_logistic")
ALL_MODELS = {"majority", "acc_centroid", *MODELS}
ACTIVITIES = {
    1: "walking",
    2: "walking_upstairs",
    3: "walking_downstairs",
    4: "sitting",
    5: "standing",
    6: "laying",
}


class Window(NamedTuple):
    subject: int
    index: int
    actual: int
    predicted: int
    margin: int


def require(condition, message):
    if not condition:
        raise ValueError(message)


def margin_units(text):
    """Use the precision stored in the predictions for exact tie handling."""
    require(re.fullmatch(r"(?:0\.[0-9]{6}|1\.000000)", text), "invalid margin")
    whole, decimal = text.split(".")
    return int(whole) * 1_000_000 + int(decimal)


def format_margin(value):
    return f"{value // 1_000_000}.{value % 1_000_000:06}"


def source_labels(data):
    truth = {"train": {}, "test": {}}
    people = {"train": set(), "test": set()}
    with gzip.open(data / "features.csv.gz", "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            split = row["split"]
            index, subject, actual = (
                int(row[k]) for k in ("window", "subject", "activity")
            )
            require(
                split in truth and actual in ACTIVITIES,
                "unexpected source label or split",
            )
            require(
                index > 0 and index not in truth[split],
                "invalid or duplicate source window",
            )
            truth[split][index] = (subject, actual)
            people[split].add(subject)
    require(
        all(people.values()) and people["train"].isdisjoint(people["test"]),
        "participant overlap or empty split",
    )
    return truth


def read_predictions(path, split, truth):
    all_windows = defaultdict(dict)
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            model, index = row["model"], int(row["window"])
            subject, actual, predicted = (
                int(row[k]) for k in ("subject", "activity", "prediction")
            )
            require(
                row["split"] == split and model in ALL_MODELS, "invalid model or split"
            )
            require(
                predicted in ACTIVITIES and truth.get(index) == (subject, actual),
                "window attribution differs from source",
            )
            require(index not in all_windows[model], "duplicate model-window decision")
            all_windows[model][index] = Window(
                subject, index, actual, predicted, margin_units(row["margin"])
            )
    require(set(all_windows) == ALL_MODELS, "missing prediction model")
    require(
        all(rows.keys() == truth.keys() for rows in all_windows.values()),
        "missing prediction window",
    )
    return all_windows


def choose_threshold(margins):
    """Highest observed cutoff retaining at least 9/10 of validation windows."""
    ordered = sorted(margins, reverse=True)
    require(ordered, "empty calibration data")
    required = (9 * len(ordered) + 9) // 10
    return ordered[required - 1]


def hash_order(rows):
    """Stable label-free ordering for a matched review budget in the test split."""

    def key(row):
        key_bytes = f"har-review-v1:test:{row.subject}:{row.index}".encode("ascii")
        return hashlib.sha256(key_bytes).digest(), row.index

    return [row.index for row in sorted(rows, key=key)]


def ratio(a, b):
    return f"{a / b:.8f}" if b else ""


def metrics(rows, retained):
    n = len(rows)
    kept = correct = errors = swaps = swaps_kept = 0
    for r in rows:
        keep = r.index in retained
        error = r.predicted != r.actual
        swap = {r.actual, r.predicted} == {4, 5}
        kept += keep
        errors += error
        correct += keep and not error
        swaps += swap
        swaps_kept += keep and swap
    kept_errors = kept - correct
    return {
        "windows": n,
        "retained": kept,
        "reviewed": n - kept,
        "coverage": ratio(kept, n),
        "errors_all": errors,
        "errors_retained": kept_errors,
        "retained_error_rate": ratio(kept_errors, kept),
        "errors_in_review": errors - kept_errors,
        "review_error_rate": ratio(errors - kept_errors, n - kept),
        "fraction_errors_in_review": ratio(errors - kept_errors, errors),
        "sit_stand_swaps_all": swaps,
        "sit_stand_swaps_retained": swaps_kept,
    }


def serialize(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def reports(validation, holdout):
    overall, subject_rows, activity_rows = [], [], []
    for model in MODELS:
        train = list(validation[model].values())
        test = list(holdout[model].values())
        cutoff = choose_threshold(r.margin for r in train)
        accepted = {r.index for r in test if r.margin >= cutoff}
        matched = set(hash_order(test)[: len(accepted)])
        by_subject, by_activity = defaultdict(list), defaultdict(list)
        for row in test:
            by_subject[row.subject].append(row)
            by_activity[row.actual].append(row)
        # Preserve each person's realized review workload to control for between-person variation.
        matched_by_subject = set()
        for subset in by_subject.values():
            quota = sum(r.index in accepted for r in subset)
            matched_by_subject.update(hash_order(subset)[:quota])
        policies = {
            "always_predict": {r.index for r in test},
            "validation_margin": accepted,
            "hash_matched_coverage": matched,
            "hash_matched_subject": matched_by_subject,
        }
        for policy, retained in policies.items():
            key = {"model": model, "policy": policy}
            calibrated = policy == "validation_margin"
            overall.append(
                {
                    **key,
                    "threshold": format_margin(cutoff) if calibrated else "",
                    "validation_windows": len(train) if calibrated else "",
                    "validation_retained": sum(r.margin >= cutoff for r in train)
                    if calibrated
                    else "",
                    "subjects": len(by_subject),
                    **metrics(test, retained),
                }
            )
            for subject, subset in sorted(by_subject.items()):
                subject_rows.append(
                    {**key, "subject": subject, **metrics(subset, retained)}
                )
            for activity, subset in sorted(by_activity.items()):
                activity_rows.append(
                    {
                        **key,
                        "activity": activity,
                        "activity_name": ACTIVITIES[activity],
                        **metrics(subset, retained),
                    }
                )
    return {
        "policy.csv": serialize(overall),
        "subject-policy.csv": serialize(subject_rows),
        "activity-policy.csv": serialize(activity_rows),
    }


def run(data, results, write=False):
    truth = source_labels(data)
    val = read_predictions(results / "validation.csv.gz", "train", truth["train"])
    test = read_predictions(results / "predictions.csv.gz", "test", truth["test"])
    for filename, content in reports(val, test).items():
        path = results / filename
        if write:
            path.write_text(content, encoding="utf-8")
        else:
            require(
                path.read_text(encoding="utf-8") == content,
                f"published output differs: {filename}",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    run(args.data_dir, args.results_dir, write=args.write)
    print(
        "Verified train/test identities, coverage rule, and three review-policy reports."
    )


if __name__ == "__main__":
    main()
