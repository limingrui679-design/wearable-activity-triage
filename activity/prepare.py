"""Derive window features from UCI HAR inertial signals and verify the published table."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import shutil
import subprocess
import tempfile
import urllib.request
from collections import Counter
from http.client import IncompleteRead
from pathlib import Path
from zipfile import ZipFile

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
CACHE = Path.home() / ".cache/portfolio-benchmarks/wearable-activity-triage/uci.zip"
URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
ARCHIVE_SHA256 = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
INNER = "UCI HAR Dataset.zip"
ROOT = "UCI HAR Dataset"
HZ = 50
WIDTH = 128
SUFFIXES = (
    "mean_x",
    "mean_y",
    "mean_z",
    "sd_x",
    "sd_y",
    "sd_z",
    "mag_rms",
    "mag_sd",
    "mag_iqr",
    "diff_rms",
    "motion_rms",
    "lag16_corr",
    "band_0p5_3hz",
    "band_3_8hz",
)
SENSORS = {"acc": "total_acc", "gyro": "body_gyro"}
COLUMNS = ["split", "subject", "window", "activity"] + [
    f"{sensor}_{s}" for sensor in SENSORS for s in SUFFIXES
]
CLASS = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}
SPLIT_N = {"train": 7352, "test": 2947}


def digest(path):
    with path.open("rb") as fp:
        h = hashlib.sha256()
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def download(url, stage):
    # libcurl negotiates the transfer and follows redirects; the caller checks the complete digest.
    if client := shutil.which("curl"):
        subprocess.run(
            [
                client,
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--connect-timeout",
                "15",
                "--output",
                str(stage),
                url,
            ],
            check=True,
        )
        return
    request = urllib.request.Request(
        url, headers={"User-Agent": "public-benchmark-data/1"}
    )
    with (
        urllib.request.urlopen(request, timeout=120) as source,
        stage.open("wb") as out,
    ):
        shutil.copyfileobj(source, out)


def fetch(path):
    if path.exists():
        if digest(path) == ARCHIVE_SHA256:
            return
        if path != CACHE:
            raise ValueError("The supplied file differs from the pinned UCI archive")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
        stage = Path(fp.name)
    try:
        for attempt in range(2):
            try:
                download(URL, stage)
                if digest(stage) != ARCHIVE_SHA256:
                    raise ValueError("Downloaded UCI archive checksum mismatch")
                stage.replace(path)
                return
            except (OSError, IncompleteRead, ValueError, subprocess.CalledProcessError):
                if attempt == 1:
                    raise
    finally:
        stage.unlink(missing_ok=True)


def ratio(num, denom):
    return np.divide(num, denom, out=np.zeros_like(num), where=denom > 0)


def features(values):
    """One row per (128 samples, 3 axes) window in the published column order."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (WIDTH, 3) or not np.isfinite(x).all():
        raise ValueError("Expected finite 128-sample, three-axis windows")
    mean = x.mean(axis=1)
    relative = x - x[:, :1]
    centered = relative - relative.mean(axis=1, keepdims=True)
    sd = np.sqrt((centered**2).mean(axis=1))
    mag = np.linalg.norm(x, axis=2)
    q25, q75 = np.quantile(mag, [0.25, 0.75], axis=1)
    diff = HZ * np.diff(x, axis=1)
    a, b = centered[:, :-16], centered[:, 16:]
    lag = ratio(
        (a * b).sum(axis=(1, 2)),
        np.sqrt((a * a).sum(axis=(1, 2)) * (b * b).sum(axis=(1, 2))),
    )
    # One-sided, rectangular-window spectrum of the demeaned tri-axial signal.
    # Double interior bins to account for their negative-frequency partners.
    power = (abs(np.fft.rfft(centered, axis=1)) ** 2).sum(axis=2)
    power[:, 1:-1] *= 2
    power[:, 0] = 0
    freqs = np.fft.rfftfreq(WIDTH, d=1 / HZ)
    total_power = power.sum(axis=1)
    bands = [
        ratio(power[:, (freqs >= lo) & (freqs < hi)].sum(axis=1), total_power)
        for lo, hi in ((0.5, 3.0), (3.0, 8.0))
    ]
    return np.column_stack(
        (
            mean,
            sd,
            np.sqrt((mag**2).mean(axis=1)),
            mag.std(axis=1),
            q75 - q25,
            np.sqrt((diff**2).sum(axis=2).mean(axis=1)),
            np.sqrt((centered**2).sum(axis=2).mean(axis=1)),
            lag,
            *bands,
        )
    )


def load_array(zipped, path, dtype):
    with zipped.open(f"{ROOT}/{path}") as fp:
        return np.loadtxt(fp, dtype=dtype)


def split_features(zipped, split):
    n = SPLIT_N[split]
    subject = load_array(zipped, f"{split}/subject_{split}.txt", int)
    label = load_array(zipped, f"{split}/y_{split}.txt", int)
    if subject.shape != (n,) or label.shape != (n,):
        raise ValueError(f"Unexpected metadata dimensions in {split}")
    sensor_tables = []
    for series in SENSORS.values():
        axes = [
            load_array(
                zipped, f"{split}/Inertial Signals/{series}_{axis}_{split}.txt", float
            )
            for axis in "xyz"
        ]
        if any(x.shape != (n, WIDTH) for x in axes):
            raise ValueError(f"Unexpected signal dimensions for {series} in {split}")
        values = np.stack(axes, axis=2)
        # Bound working memory by processing windows independently in batches.
        sensor_tables.append(
            np.vstack([features(values[i : i + 256]) for i in range(0, n, 256)])
        )
    return subject, label, np.column_stack(sensor_tables)


def split_stats(subjects, labels):
    return {
        "windows": len(subjects),
        "subjects": sorted(set(map(int, subjects))),
        "class_counts": {
            str(k): n for k, n in sorted(Counter(map(int, labels)).items())
        },
    }


def check_split(stats):
    sets = {k: set(v["subjects"]) for k, v in stats.items()}
    if sets["train"] & sets["test"] or sets["train"] | sets["test"] != set(
        range(1, 31)
    ):
        raise ValueError("Official participant isolation invariant failed")
    if len(sets["train"]) != 21 or len(sets["test"]) != 9:
        raise ValueError("Unexpected participant counts")
    for k, count in SPLIT_N.items():
        if stats[k]["windows"] != count or set(
            map(int, stats[k]["class_counts"])
        ) != set(CLASS):
            raise ValueError(f"Unexpected activity coverage in {k}")


def rebuild(path):
    if digest(path) != ARCHIVE_SHA256:
        raise ValueError("UCI source archive checksum mismatch")
    with ZipFile(path) as outer:
        inner = outer.read(INNER)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    stats = {}
    with ZipFile(io.BytesIO(inner)) as archive:
        with archive.open(f"{ROOT}/activity_labels.txt") as label_file:
            labels = {
                int(code): name
                for code, name in (line.decode("ascii").split() for line in label_file)
            }
            if labels != CLASS:
                raise ValueError("Unexpected upstream activity identifiers")
        for split in SPLIT_N:
            subjects, labels, matrix = split_features(archive, split)
            stats[split] = split_stats(subjects, labels)
            for i, (sub, label, row) in enumerate(zip(subjects, labels, matrix), 1):
                writer.writerow(
                    [split, sub, i, label, *(format(v, ".7g") for v in row)]
                )
    check_split(stats)
    content = out.getvalue().encode("ascii")
    manifest = {
        "source": "Human Activity Recognition Using Smartphones",
        "doi": "10.24432/C54S4K",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "authors": [
            "Jorge Reyes-Ortiz",
            "Davide Anguita",
            "Alessandro Ghio",
            "Luca Oneto",
            "Xavier Parra",
        ],
        "units": {"acc": "standard gravity (g)", "gyro": "rad/s"},
        "archive_url": URL,
        "archive_sha256": ARCHIVE_SHA256,
        "inner_member": INNER,
        "inner_sha256": hashlib.sha256(inner).hexdigest(),
        "csv_sha256": hashlib.sha256(content).hexdigest(),
        "sample_rate_hz": HZ,
        "window_samples": WIDTH,
        "window_overlap_fraction": 0.5,
        "signal_files": SENSORS,
        "features": COLUMNS[4:],
        "activities": {str(k): v for k, v in CLASS.items()},
        "splits": stats,
        "format": "ASCII CSV, LF, seven significant digits",
    }
    return content, manifest


def verify(directory):
    manifest = json.loads((directory / "source.json").read_text())
    with gzip.open(directory / "features.csv.gz", "rb") as fp:
        content = fp.read()
    if (
        hashlib.sha256(content).hexdigest() != manifest["csv_sha256"]
        or manifest["archive_sha256"] != ARCHIVE_SHA256
        or manifest["features"] != COLUMNS[4:]
    ):
        raise ValueError("Published feature digest or schema disagrees with manifest")
    rows = csv.reader(io.StringIO(content.decode("ascii")))
    if next(rows) != COLUMNS:
        raise ValueError("Unexpected CSV header")
    stats = {}
    for k, n in SPLIT_N.items():
        people, activities = [], []
        for i in range(1, n + 1):
            line = next(rows, [])
            if (
                len(line) != len(COLUMNS)
                or line[0] != k
                or int(line[2]) != i
                or not np.isfinite(np.array(line[4:], dtype=float)).all()
            ):
                raise ValueError(f"Invalid {k} window {i}")
            people.append(int(line[1]))
            activities.append(int(line[3]))
        stats[k] = split_stats(people, activities)
    check_split(stats)
    if next(rows, None) is not None or stats != manifest["splits"]:
        raise ValueError("Split metadata differs from the CSV contents")
    return content, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="obtain and reconstruct the complete UCI source",
    )
    parser.add_argument(
        "--raw", type=Path, help="use a local copy of the official outer archive"
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="write a reconstructed feature table and manifest",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA)
    args = parser.parse_args()
    if args.write and not (args.fetch or args.raw):
        parser.error("--write requires --raw or --fetch")
    if args.fetch or args.raw:
        path = args.raw or CACHE
        if args.fetch:
            fetch(path)
        content, manifest = rebuild(path)
        if args.write:
            args.data_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=args.data_dir) as staging:
                temp = Path(staging)
                with (
                    (temp / "features.csv.gz").open("wb") as dest,
                    gzip.GzipFile(filename="", fileobj=dest, mode="wb", mtime=0) as gz,
                ):
                    gz.write(content)
                (temp / "source.json").write_text(
                    json.dumps(manifest, indent=2, sort_keys=True) + "\n"
                )
                verify(temp)
                for name in ("features.csv.gz", "source.json"):
                    (temp / name).replace(args.data_dir / name)
        if (content, manifest) != verify(args.data_dir):
            raise ValueError("Reconstruction differs from published feature table")
    else:
        _, manifest = verify(args.data_dir)
    print(
        f"Verified {len(COLUMNS) - 4} features, 7,352 train and 2,947 test windows; "
        f"30 disjoint participants across splits. CSV SHA-256 {manifest['csv_sha256']}"
    )


if __name__ == "__main__":
    main()
