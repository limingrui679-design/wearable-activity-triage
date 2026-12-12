"""Compare four activity classifiers on the original participant split."""

import argparse
import csv
import gzip
import io
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CLASSES = np.arange(1, 7)
MODELS = ("majority", "acc_centroid", "acc_logistic", "fused_logistic")
PREDICTION_FIELDS = (
    "split",
    "subject",
    "window",
    "activity",
    "model",
    "prediction",
    "margin",
)
SUMMARY_FIELDS = (
    "split",
    "model",
    "subjects",
    "windows",
    "accuracy",
    "subject_macro_accuracy",
    "balanced_recall",
)


def read_features(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        if columns[:4] != ["split", "subject", "window", "activity"]:
            raise ValueError("Unexpected metadata columns in feature table")
        features = columns[4:]
        acc = np.array([name.startswith("acc_") for name in features], dtype=bool)
        if (
            not acc.any()
            or not (~acc).any()
            or not all(name.startswith(("acc_", "gyro_")) for name in features)
        ):
            raise ValueError("Expected accelerometer and gyroscope features")
        if len(set(features)) != len(features):
            raise ValueError("Duplicate feature columns")
        rows = {"train": [], "test": []}
        for row in reader:
            rows[row["split"]].append(
                (
                    int(row["window"]),
                    int(row["subject"]),
                    int(row["activity"]),
                    [float(row[name]) for name in features],
                )
            )

    result = {}
    for split, entries in rows.items():
        entries.sort(key=lambda row: row[0])
        if not entries:
            raise ValueError(f"{split} is empty")
        windows, subjects, labels, values = map(np.asarray, zip(*entries, strict=True))
        if not np.array_equal(windows, np.arange(1, len(windows) + 1)):
            raise ValueError(f"{split} window IDs must run consecutively from 1")
        if (
            not np.isin(labels, CLASSES).all()
            or (subjects < 1).any()
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid activity, subject or feature in {split}")
        result[split] = (subjects, labels, values)
    if np.intersect1d(result["train"][0], result["test"][0]).size:
        raise ValueError("Participant overlap between official splits")
    return result, acc


def participant_folds(subjects):
    """Sorted participant IDs, dealt round-robin to three validation folds."""
    ids = np.unique(subjects)
    if len(ids) < 3:
        raise ValueError("At least three training subjects are required")
    for i in range(3):
        validation = np.isin(subjects, ids[i::3])
        yield ~validation, validation


def predict(model, train, labels, held, acc, classes=CLASSES):
    """Return a predicted activity and top-two score margin per held-out window."""
    if not np.array_equal(np.unique(labels), classes):
        expected = (
            "all six activity classes"
            if np.array_equal(classes, CLASSES)
            else "every requested activity class"
        )
        raise ValueError(f"Each training fold must contain {expected}")
    if model == "majority":
        priors = np.bincount(labels, minlength=int(max(classes)) + 1)[classes] / len(
            labels
        )
        scores = np.broadcast_to(priors, (len(held), len(classes)))
    else:
        if model not in MODELS:
            raise ValueError(f"Unknown classifier {model!r}")
        if model != "fused_logistic":
            train, held = train[:, acc], held[:, acc]
        scaler = StandardScaler().fit(train)
        train, held = scaler.transform(train), scaler.transform(held)
        if model == "acc_centroid":
            centers = np.stack(
                [train[labels == label].mean(axis=0) for label in classes]
            )
            # Fixed unit variance gives distance-based scores with the same
            # ordering as nearest centroid. These scores have no calibration fit.
            distances = ((held[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            scores = softmax(-0.5 * distances, axis=1)
        else:
            # The direct Hessian solve targets the same multinomial L2 objective
            # and converges to reproducible six-decimal margins on this small panel.
            estimator = LogisticRegression(
                C=1.0, penalty="l2", solver="newton-cholesky", max_iter=100, tol=1e-11
            )
            estimator.fit(train, labels)
            if np.any(estimator.n_iter_ >= estimator.max_iter):
                raise RuntimeError("Logistic optimisation reached its iteration limit")
            scores = estimator.predict_proba(held)
    best = np.argmax(scores, axis=1)
    ordered = np.sort(scores, axis=1)
    return classes[best], ordered[:, -1] - ordered[:, -2]


def metrics(subjects, truth, predictions):
    correct = truth == predictions
    people = np.unique(subjects)
    if not np.array_equal(np.unique(truth), CLASSES):
        raise ValueError("Balanced recall requires all six true activities")
    return (
        len(people),
        len(truth),
        correct.mean(),
        np.mean([correct[subjects == s].mean() for s in people]),
        np.mean([correct[truth == c].mean() for c in CLASSES]),
    )


def evaluate(data, acc):
    train_subjects, y, x = data["train"]
    test_subjects, test_y, test_x = data["test"]
    folds = list(participant_folds(train_subjects))
    predictions = {"train": [], "test": []}
    summary = []
    # Small dense matrices; one BLAS thread also minimises hardware-dependent reductions.
    with threadpool_limits(limits=1):
        for model in MODELS:
            oof_labels = np.empty_like(y)
            oof_margins = np.empty(len(y))
            for fit, valid in folds:
                oof_labels[valid], oof_margins[valid] = predict(
                    model, x[fit], y[fit], x[valid], acc
                )
            final_labels, final_margins = predict(model, x, y, test_x, acc)
            for split, subjects, truth, labels, margins in (
                ("train", train_subjects, y, oof_labels, oof_margins),
                ("test", test_subjects, test_y, final_labels, final_margins),
            ):
                predictions[split].extend(
                    (
                        split,
                        int(subject),
                        window,
                        int(label),
                        model,
                        int(prediction),
                        f"{margin:.6f}",
                    )
                    for window, (subject, label, prediction, margin) in enumerate(
                        zip(subjects, truth, labels, margins, strict=True), start=1
                    )
                )
                n_subjects, n_windows, acc_all, acc_subject, recall = metrics(
                    subjects, truth, labels
                )
                summary.append(
                    (
                        split,
                        model,
                        n_subjects,
                        n_windows,
                        f"{acc_all:.8f}",
                        f"{acc_subject:.8f}",
                        f"{recall:.8f}",
                    )
                )
    return {
        "predictions.csv.gz": (PREDICTION_FIELDS, predictions["test"]),
        "validation.csv.gz": (PREDICTION_FIELDS, predictions["train"]),
        "model-summary.csv": (SUMMARY_FIELDS, summary),
    }


def check_file(path, fields, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        if next(reader, None) != list(fields):
            raise ValueError(f"{path.name}: CSV schema differs")
        for index, (stored, expected) in enumerate(
            zip(reader, rows, strict=True), start=2
        ):
            expected = tuple(map(str, expected))
            if stored != list(expected):
                differing = [
                    f"{name}: stored={old}, recomputed={new}"
                    for name, old, new in zip(fields, stored, expected, strict=True)
                    if old != new
                ]
                raise ValueError(f"{path.name}:{index}: " + ", ".join(differing))


def save_file(path, fields, rows):
    content = io.StringIO(newline="")
    writer = csv.writer(content, lineterminator="\n")
    writer.writerow(fields)
    writer.writerows(rows)
    data = content.getvalue().encode("utf-8")
    if path.suffix == ".gz":
        with (
            path.open("wb") as file,
            gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as out,
        ):
            out.write(data)
    else:
        path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "data/features.csv.gz")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--write", action="store_true", help="replace output tables (default: verify)"
    )
    options = parser.parse_args()
    data, acc = read_features(options.features)
    outputs = evaluate(data, acc)
    if options.write:
        options.results.mkdir(parents=True, exist_ok=True)
    for name, (fields, rows) in outputs.items():
        (save_file if options.write else check_file)(
            options.results / name, fields, rows
        )
        print(f"{name}: {len(rows):,} rows")


if __name__ == "__main__":
    main()
