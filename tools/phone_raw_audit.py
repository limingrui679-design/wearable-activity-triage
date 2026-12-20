"""Alternative HHAR clock and feature extraction. Optional pandas 2.2.3 audit."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

ROOT = Path(__file__).resolve().parents[1] / "data/hhar"
DEVICES = [
    f"{family}_{unit}"
    for family in ["nexus4", "s3", "s3mini", "samsungold"]
    for unit in (1, 2)
]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def independent_features(x):
    # Two-sided FFT and direct norms instead of the production one-sided spectrum.
    baseline = x.mean(axis=1)
    z = x - baseline[:, None, :]
    static = (x == x[:, 0:1, :]).all(axis=1)
    z = np.where(static[:, None, :], 0, z)

    def safe(a, b):
        return np.divide(a, b, where=b > 0, out=np.zeros(len(b)))

    magnitude = np.sqrt(np.sum(x * x, axis=2))
    a, b = z[:, :112], z[:, 16:]
    cross = safe(
        np.sum(a * b, axis=(1, 2)),
        np.linalg.norm(a, axis=(1, 2)) * np.linalg.norm(b, axis=(1, 2)),
    )
    f = np.abs(np.fft.fftfreq(128, 0.02))
    energy = (np.abs(np.fft.fft(z, axis=1)) ** 2).sum(axis=2)
    bands = [
        safe(energy[:, (f >= lo) & (f < hi)].sum(axis=1), energy[:, 1:].sum(axis=1))
        for lo, hi in [(0.5, 3), (3, 8)]
    ]
    return np.column_stack(
        [
            baseline,
            np.linalg.norm(z, axis=1) / 128**0.5,
            np.linalg.norm(magnitude, axis=1) / 128**0.5,
            magnitude.std(axis=1),
            np.percentile(magnitude, 75, axis=1) - np.percentile(magnitude, 25, axis=1),
            np.linalg.norm(np.diff(x, axis=1), axis=(1, 2)) * 50 / 127**0.5,
            np.linalg.norm(z, axis=(1, 2)) / 128**0.5,
            cross,
            *bands,
        ]
    )


def inspect(person, g, origin, clock, expected, features):
    start = g.Arrival_Time.to_numpy()
    bins = np.floor_divide(start - origin, 2560)
    # A bit of evidence per device per cell, including transitions as vetoes.
    seen = np.unique(bins)
    flags = np.full((len(seen), 8), -1, dtype=int)
    measured = np.zeros_like(flags)
    trace = {}
    for phone, v in g.groupby("Device", observed=True):
        num = DEVICES.index(phone)
        t = v.Arrival_Time.to_numpy()
        domains = (t - origin) // 2560
        y = (
            v["gt"]
            .map(
                {
                    "walk": 1,
                    "stairsup": 2,
                    "stairsdown": 3,
                    "sit": 4,
                    "stand": 5,
                    "null": 0,
                    "bike": 0,
                }
            )
            .to_numpy(dtype=int)
        )
        bucket = pd.DataFrame(
            {"t": t, "label": y, "x": v.x.values, "y": v.y.values, "z": v.z.values}
        )
        counts = bucket.groupby(domains)["label"].agg(["min", "max"])
        flags[np.searchsorted(seen, counts.index), num] = np.where(
            counts["min"] == counts["max"], counts["min"], 0
        )
        same = bucket.groupby("t", sort=True)
        val = same[["x", "y", "z"]].mean()
        lo = same.label.min().to_numpy()
        hi = same.label.max().to_numpy()
        trace[num] = (val.index.to_numpy(), val.to_numpy(), np.where(lo == hi, lo, 0))
        tt = trace[num][0]
        for j in np.flatnonzero(flags[:, num] >= 0):
            left = seen[j] * 2560 + origin
            i0 = np.searchsorted(tt, left + 11) - 1
            i1 = np.searchsorted(tt, left + 2550)
            measured[j, num] = (
                201
                if i0 < 0 or i1 == len(tt)
                else min(201, int(max(np.diff(tt[i0 : i1 + 1]))))
            )
    np.testing.assert_array_equal(measured, clock[DEVICES].to_numpy())
    masks = np.zeros(len(seen), dtype=np.int64)
    labels = np.zeros(len(seen), dtype=np.int32)
    for bit in range(17):
        use = (
            list(range(8))
            if bit == 16
            else [i * 2 + (bit // (2**i)) % 2 for i in range(4)]
        )
        chosen = flags[:, use]
        voters = chosen >= 0
        maximum = chosen.max(axis=1)
        good = (
            (voters.reshape(len(seen), 4, -1).any(axis=2).sum(axis=1) >= 2)
            & (maximum > 0)
            & ((~voters) | (chosen == maximum[:, None])).all(axis=1)
        )
        check(
            np.all((labels[good] == 0) | (labels[good] == maximum[good])),
            "contradictory panel references",
        )
        labels[good] = maximum[good]
        masks[good] += 1 << bit
    active = np.flatnonzero(masks)
    relative = seen - seen[active[0]]
    np.testing.assert_array_equal(
        expected[["block", "label", "eligible_panels"]].values,
        np.column_stack([relative[active], labels[active], masks[active]]),
    )
    checked = 0
    for d, (t, val, y) in trace.items():
        take = []
        query = []
        for j in active:
            if not 1 <= measured[j, d] <= 200:
                continue
            start = seen[j] * 2560 + origin
            a = np.searchsorted(t, start + 11) - 1
            b = np.searchsorted(t, start + 2550)
            if (y[a : b + 1] != labels[j]).any():
                continue
            take.append(j)
            query.append(start + np.linspace(10, 2550, 128))
        part = features.loc[features.phone == DEVICES[d]]
        idx = np.array(take, dtype=int)
        np.testing.assert_array_equal(
            part[["block", "label", "largest_gap_ms"]].values,
            np.column_stack([relative[idx], labels[idx], measured[idx, d]]),
        )
        if not take:
            continue
        shifted = (
            interp1d(t - t[0], val, axis=0, assume_sorted=True)(
                np.asarray(query) - t[0]
            )
            / 9.80665
        )
        truth = independent_features(shifted)
        np.testing.assert_allclose(
            part.iloc[:, 6:].to_numpy(),
            truth,
            rtol=3e-7,
            atol=2e-10,
            err_msg=person + DEVICES[d],
        )
        checked += len(take)
    check(checked == len(features), "unaccounted for feature row")
    return checked


def audit(raw):
    with raw.open("rb") as f:
        check(
            hashlib.file_digest(f, "sha256").hexdigest()
            == json.loads((ROOT / "source.json").read_text())["sha256"],
            "source",
        )
    frame = pd.read_csv(
        raw,
        keep_default_na=False,
        usecols=["User", "Device", "Arrival_Time", "x", "y", "z", "gt"],
        dtype={"User": "category", "Device": "category", "gt": "category"},
    )
    data = [
        pd.read_csv(ROOT / name)
        for name in ("timing.csv", "blocks.csv", "readings.csv.gz")
    ]
    total = 0
    for who, g in frame.groupby("User", observed=True):
        for origin in [0, 1280]:
            total += inspect(
                who,
                g,
                origin,
                *(
                    df[(df.participant == who) & (df.origin_ms == origin)]
                    for df in data
                ),
            )
    check(total == len(data[-1]) and len(frame) == 13062475, "row totals")
    print(
        len(frame),
        "raw arrivals,",
        len(data[0]),
        "time bins,",
        len(data[1]),
        "labelled opportunities across both grids,",
        total,
        "feature vectors independently checked",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = args.archive
        for member, file in [
            ("Activity recognition exp.zip", "inner.zip"),
            ("Activity recognition exp/Phones_accelerometer.csv", "raw.csv"),
        ]:
            dest = Path(tmp) / file
            with ZipFile(path) as z, z.open(member) as source, dest.open("wb") as f:
                shutil.copyfileobj(source, f)
            path = dest
        audit(path)


if __name__ == "__main__":
    main()
