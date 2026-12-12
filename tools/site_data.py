"""Export measured windows and policy comparisons for the interactive study."""

import argparse
import csv
import gzip
import json
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def table(name):
    with (ROOT / "results" / name).open() as stream:
        return [
            {
                k: int(v)
                if k
                in {
                    "correct",
                    "errors_fixed",
                    "errors_introduced",
                    "windows",
                    "gyro_windows",
                    "subject",
                    "training_budget",
                }
                else v
                for k, v in row.items()
            }
            for row in csv.DictReader(stream)
        ]


def traces():
    with gzip.open(ROOT / "data/features.csv.gz", "rt") as stream:
        windows = [r for r in csv.DictReader(stream) if r["split"] == "test"]
    panels = {}
    for (activity, subject), rows in groupby(
        windows, key=lambda r: (r["activity"], r["subject"])
    ):
        group = list(rows)
        if activity in panels or len(group) < 24:
            continue
        selected = group[:24]
        panels[activity] = {
            "subject": subject,
            "first": int(selected[0]["window"]),
            "last": int(selected[-1]["window"]),
            "rms": [float(r["acc_mag_rms"]) for r in selected],
        }
    if len(panels) != 6:
        raise ValueError("each activity needs 24 consecutive source windows")
    return panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = {
        "traces": traces(),
        "totals": table("acquisition.csv"),
        "subjects": table("acquisition-subject.csv"),
    }
    content = json.dumps(data, separators=(",", ":"), sort_keys=True) + "\n"
    path = ROOT / "site" / "analysis.json"
    if args.write:
        path.write_text(content)
    elif path.read_text() != content:
        raise SystemExit("site export differs from source measurements")


if __name__ == "__main__":
    main()
