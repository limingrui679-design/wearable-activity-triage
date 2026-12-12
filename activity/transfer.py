"""Frozen, cross-device activity classification from waist-mounted to pocket phones."""

import argparse
import csv
import gzip
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from . import model, prepare

ROOT = model.ROOT
ARCHIVE = "bc632abddbb1e92db31daa7b740710bc8f756f90febe385e6f1dc32ff8d92285"
PIN = "261cb0d60611a049ab38127738e42cc510ed50f4"
URL = f"https://raw.githubusercontent.com/mmalekzadeh/motion-sense/{PIN}/data/A_DeviceMotion_data.zip"
DATA = ROOT / "data/motionsense-acceleration.csv.gz"
ACTIVITIES = {"wlk": 1, "ups": 2, "dws": 3, "sit": 4, "std": 5}
CLASSES = np.array(sorted(ACTIVITIES.values()))


def archive_features(path):
    if prepare.digest(path) != ARCHIVE:
        raise ValueError("MotionSense archive digest mismatch")
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["person", "activity", "trial", "window", *prepare.SUFFIXES])
    with ZipFile(path) as source:
        for member in sorted(source.namelist()):
            found = re.fullmatch(
                r"A_DeviceMotion_data/([a-z]+)_(\d+)/sub_(\d+)\.csv", member
            )
            if not found or found[1] not in ACTIVITIES:
                continue
            with source.open(member) as stream:
                rows = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
                signal = [
                    [
                        float(r["gravity." + axis])
                        + float(r["userAcceleration." + axis])
                        for axis in "xyz"
                    ]
                    for r in rows
                ]
            count = len(signal) // prepare.WIDTH
            sample = np.asarray(signal[: count * prepare.WIDTH]).reshape(
                count, prepare.WIDTH, 3
            )
            for window, row in enumerate(prepare.features(sample)):
                writer.writerow(
                    [
                        int(found[3]),
                        ACTIVITIES[found[1]],
                        int(found[2]),
                        window,
                        *(format(v, ".8g") for v in row),
                    ]
                )
    return output.getvalue().encode()


def external():
    with gzip.open(DATA, "rt") as stream:
        rows = list(csv.DictReader(stream))
    keys = {(r["person"], r["trial"], r["window"]) for r in rows}
    participants = np.array([int(r["person"]) for r in rows])
    labels = np.array([int(r["activity"]) for r in rows])
    values = np.array([[float(r[k]) for k in prepare.SUFFIXES] for r in rows])
    if (
        len(keys) != len(rows)
        or len(set(participants)) != 24
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "Duplicate windows, missing participants or nonfinite features"
        )
    if any(
        not np.array_equal(np.unique(labels[participants == p]), CLASSES)
        for p in set(participants)
    ):
        raise ValueError("Participant does not cover the five shared activities")
    return participants, labels, values


def rows_for_study():
    features, acceleration = model.read_features(ROOT / "data/features.csv.gz")
    _, y, x = features["train"]
    train_mask = np.isin(y, CLASSES)
    y, x = y[train_mask], x[train_mask][:, acceleration]
    ids, truth, values = features["test"]
    mask = np.isin(truth, CLASSES)
    panels = {
        "UCI": (ids[mask], truth[mask], values[mask][:, acceleration]),
        "MotionSense": external(),
    }
    rows = []
    with threadpool_limits(limits=1):
        for name, (people, labels, held) in panels.items():
            predictions = {}
            for method, start in [("majority", 0), ("axes", 0), ("invariant", 6)]:
                algo = "majority" if method == "majority" else "acc_logistic"
                predictions[method] = model.predict(
                    algo,
                    x[:, start:],
                    y,
                    held[:, start:],
                    np.ones(x.shape[1] - start, dtype=bool),
                    classes=CLASSES,
                )[0]
            for person in sorted(set(people)):
                for act in CLASSES:
                    select = (people == person) & (labels == act)
                    rows.append(
                        {
                            "cohort": name,
                            "person": int(person),
                            "activity": int(act),
                            "windows": int(select.sum()),
                            **{
                                k: int((v[select] == act).sum())
                                for k, v in predictions.items()
                            },
                        }
                    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Rebuild or verify the derived external feature file",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download the pinned MotionSense release to --archive",
    )
    parser.add_argument("--write", action="store_true")
    opts = parser.parse_args()
    if opts.fetch:
        if opts.archive is None:
            parser.error("--fetch requires --archive")
        if not opts.archive.exists():
            prepare.download(URL, opts.archive)
    if opts.archive:
        raw = archive_features(opts.archive)
        if opts.write:
            DATA.write_bytes(gzip.compress(raw, mtime=0))
        elif gzip.decompress(DATA.read_bytes()) != raw:
            raise ValueError("Derived MotionSense features differ")
    result = json.dumps(rows_for_study(), separators=(",", ":")) + "\n"
    site = ROOT / "site/transfer.json"
    if opts.write:
        site.write_text(result)
    elif site.read_text() != result:
        raise ValueError("Frozen external comparison changed")


if __name__ == "__main__":
    main()
