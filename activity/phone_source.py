"""Reconstruct shared activity windows from the public HHAR phone recording."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import prepare

URL = "https://archive.ics.uci.edu/static/public/344/heterogeneity+activity+recognition.zip"
RAW_DIGEST = "d56abf2b26077cd6661100812eec9bf8d6bf109685c617e2697ea8482610307c"
OUTER_DIGEST = "8c9f8dd5f50074feaad2c5cec5d927a4fc8366324de26079629a3de3aef0e124"
CSV_MEMBER = "Activity recognition exp/Phones_accelerometer.csv"
FAMILIES = ("nexus4", "s3", "s3mini", "samsungold")
PHONES = tuple(f"{f}_{i}" for f in FAMILIES for i in (1, 2))
PEOPLE = tuple("abcdefghi")
ACTIVITY = {"walk": 1, "stairsup": 2, "stairsdown": 3, "sit": 4, "stand": 5}
DATA = prepare.DATA / "hhar"
TICK = 2560
GRID = np.arange(10, TICK, 20, dtype=np.int64)
G = 9.80665
MAX_GAP = 200
PANEL_HEADER = "eligible_panels"
KEYS = ["origin_ms", "participant", "block", "label"]
FEATURE_HEADER = KEYS + ["phone", "largest_gap_ms", *prepare.SUFFIXES]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def signals(t, xyz, labels):
    """Collapse simultaneous arrivals before interpolation, flag conflicting labels."""
    require(
        len(t) > 0
        and xyz.shape == (len(t), 3)
        and len(t) == len(labels)
        and np.isfinite(xyz).all(),
        "bad shape or nonfinite sample",
    )
    require(np.all(np.diff(t) >= 0), "arrival clock reversed")
    starts = np.r_[0, np.flatnonzero(np.diff(t)) + 1]
    repeated = np.diff(np.r_[starts, len(t)])
    means = np.add.reduceat(xyz, starts, axis=0) / repeated[:, None]
    lo = np.minimum.reduceat(labels, starts)
    hi = np.maximum.reduceat(labels, starts)
    return t[starts], means, np.where(lo == hi, lo, 0)


def windows(t, xyz, labels, begins, targets):
    """Reject extrapolation, activity transitions and outages. Return accepted indices."""
    first = np.searchsorted(t, begins + GRID[0], side="right") - 1
    last = np.searchsorted(t, begins + GRID[-1], side="left")
    indices = []
    gaps = []
    samples = []
    for i, (a, b) in enumerate(zip(first, last, strict=True)):
        if a < 0 or b >= len(t) or a >= b:
            continue
        sl = slice(a, b + 1)
        if not np.all(labels[sl] == targets[i]):
            continue
        gap = int(np.max(np.diff(t[sl])))
        if gap > MAX_GAP:
            continue
        times = t[sl] - begins[i]
        samples.append(
            np.column_stack([np.interp(GRID, times, col) for col in xyz[sl].T]) / G
        )
        indices.append(i)
        gaps.append(gap)
    return indices, gaps, np.asarray(samples, dtype=float).reshape(-1, prepare.WIDTH, 3)


def devices(panel):
    """Use exactly one unit per family. XOR 15 selects its unseen sisters."""
    require(type(panel) is int and 0 <= panel <= 16, "bad panel")
    if panel == 16:
        return PHONES
    return tuple(PHONES[2 * j + ((panel >> j) & 1)] for j in range(4))


def arrival_grid(times, origin):
    """Use timestamps only. Zero for no arrival and 201 for a failed bracket or outage."""
    cells = {}
    for name, t in times.items():
        require(len(t) > 0 and np.all(np.diff(t) > 0), "invalid arrival series")
        keys = np.unique((t - origin) // TICK)
        first = np.searchsorted(t, keys * TICK + origin + GRID[0], side="right") - 1
        last = np.searchsorted(t, keys * TICK + origin + GRID[-1])
        for k, a, b in zip(keys, first, last, strict=True):
            value = MAX_GAP + 1
            if 0 <= a < b < len(t):
                value = min(value, int(np.diff(t[a : b + 1]).max()))
            cells.setdefault(int(k), {})[name] = value
    return [[v.get(name, 0) for name in PHONES] for _, v in sorted(cells.items())]


def votes(traces, origin):
    """A device votes once per occupied grid cell. 0 vetoes a mixed cell."""
    records = {}
    for name, (t, _, labels) in traces.items():
        segment = (t - origin) // TICK
        start = np.r_[0, np.flatnonzero(np.diff(segment)) + 1]
        for block, lo, hi in zip(
            segment[start],
            np.minimum.reduceat(labels, start),
            np.maximum.reduceat(labels, start),
            strict=True,
        ):
            records.setdefault(int(block), {})[name] = int(lo) if lo == hi else 0
    return records


def eligible(by_phone, panel):
    observed = [(u.split("_")[0], by_phone[u]) for u in devices(panel) if u in by_phone]
    labels = {label for _, label in observed}
    if len({family for family, _ in observed}) < 2 or len(labels) != 1:
        return 0
    return labels.pop()


def reference(traces, origin):
    # Each bit is decided solely by its own panel. In particular, future test
    # phones cannot veto a training example through an occasional clock error.
    current = []
    for block, by_phone in sorted(votes(traces, origin).items()):
        valid = Counter()
        for panel in range(17):
            label = eligible(by_phone, panel)
            if label:
                valid[label] |= 1 << panel
        current.extend(
            (block * TICK + origin, label, mask)
            for label, mask in sorted(valid.items())
        )
    require(current, "empty panel")
    return tuple(np.asarray(c, dtype=np.int64) for c in zip(*current, strict=True))


def rebuild(raw, dest):
    """pandas is only needed for the 13-million-reading raw rebuild."""
    import pandas as pd

    require(prepare.digest(raw) == RAW_DIGEST, "phone CSV checksum")
    frame = pd.read_csv(
        raw,
        usecols=["Arrival_Time", "x", "y", "z", "gt", "Device", "User"],
        dtype={
            "Arrival_Time": "int64",
            "x": "float64",
            "y": "float64",
            "z": "float64",
            "Device": "category",
            "User": "category",
            "gt": "category",
        },
        keep_default_na=False,
    )
    require(
        set(frame.User) == set(PEOPLE)
        and set(frame.Device) == set(PHONES)
        and set(frame["gt"]) == set(ACTIVITY) | {"bike", "null"},
        "unexpected HHAR schema",
    )
    dest.mkdir(exist_ok=True, parents=True)
    counts = {}
    clock_rows = []
    with (dest / "blocks.csv").open("w", newline="") as universe, (
        dest / "readings.csv"
    ).open("w", newline="") as features:
        first = csv.writer(universe, lineterminator="\n")
        feature = csv.writer(features, lineterminator="\n")
        first.writerow([*KEYS, PANEL_HEADER])
        feature.writerow(FEATURE_HEADER)
        for person, g in frame.groupby("User", observed=True, sort=True):
            traces = {}
            for device, part in g.groupby("Device", observed=True, sort=True):
                t = part.Arrival_Time.to_numpy()
                v = part[["x", "y", "z"]].to_numpy()
                labels = np.array(
                    [ACTIVITY.get(s, 0) for s in part["gt"].cat.categories]
                )[part["gt"].cat.codes]
                traces[device] = signals(t, v, labels)
                counts[person + "/" + device] = [len(t), len(traces[device][0])]
            for offset in [0, TICK // 2]:
                for k, cell in enumerate(
                    arrival_grid({u: s[0] for u, s in traces.items()}, offset)
                ):
                    clock_rows.append((offset, person, k, *cell))
                starts, targets, masks = reference(traces, offset)
                require(len(starts) > 0, "no labelled opportunities")
                ids = [
                    (offset, person, int((start - starts[0]) // TICK), int(y))
                    for start, y in zip(starts, targets, strict=True)
                ]
                first.writerows(
                    [*key, int(mask)] for key, mask in zip(ids, masks, strict=True)
                )
                for device in sorted(traces):
                    indices, gaps, x = windows(*traces[device], starts, targets)
                    if not indices:
                        continue
                    for k, gap, row in zip(
                        indices, gaps, prepare.features(x), strict=True
                    ):
                        feature.writerow(
                            [*ids[k], device, gap, *(format(f, ".8g") for f in row)]
                        )
    with (dest / "timing.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["origin_ms", "participant", "index", *PHONES])
        writer.writerows(clock_rows)
    text = (dest / "readings.csv").read_bytes()
    (dest / "readings.csv.gz").write_bytes(gzip.compress(text, mtime=0))
    (dest / "readings.csv").unlink()
    manifest = {
        "readings": len(frame),
        "rows_and_unique_arrivals": counts,
        "csv_member": CSV_MEMBER,
        "sha256": RAW_DIGEST,
        "archive": URL,
        "archive_sha256": OUTER_DIGEST,
        "features": len(text.splitlines()) - 1,
    }
    (dest / "source.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    )


def extract(path, work):
    require(prepare.digest(path) == OUTER_DIGEST, "HHAR archive checksum")
    inner = work / "experiment.zip"
    raw = work / "phone.csv"
    for archive, member, target in [
        (path, "Activity recognition exp.zip", inner),
        (inner, CSV_MEMBER, raw),
    ]:
        with ZipFile(archive) as z, z.open(member) as f, target.open("wb") as out:
            shutil.copyfileobj(f, out)
    return raw


def check_features(dest):
    require(
        (DATA / "timing.csv").read_bytes() == (dest / "timing.csv").read_bytes(),
        "changed arrival timing",
    )
    require(
        (DATA / "blocks.csv").read_bytes() == (dest / "blocks.csv").read_bytes(),
        "changed target opportunities",
    )
    require(
        (DATA / "source.json").read_bytes() == (dest / "source.json").read_bytes(),
        "changed source or clock counts",
    )
    with gzip.open(DATA / "readings.csv.gz", "rt") as a, gzip.open(
        dest / "readings.csv.gz", "rt"
    ) as b:
        left, right = csv.reader(a), csv.reader(b)
        require(next(left) == next(right) == FEATURE_HEADER, "schema")
        x = []
        y = []
        for u, v in zip(left, right, strict=True):
            require(u[:6] == v[:6], "signal key or gap mismatch")
            x.append(u[6:])
            y.append(v[6:])
        np.testing.assert_allclose(
            np.asarray(x, float), np.asarray(y, float), rtol=2e-7, atol=1e-10
        )
        print(len(x), "feature vectors reproduced")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        dest = work / "rebuild"
        rebuild(extract(args.archive, work), dest)
        if args.write:
            DATA.mkdir(exist_ok=True, parents=True)
            for f in dest.iterdir():
                shutil.copyfile(f, DATA / f.name)
        check_features(dest)


if __name__ == "__main__":
    main()
