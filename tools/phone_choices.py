"""Recompute HHAR decisions with the separate SciPy solver and direct set joins."""

import csv
import gzip
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "data/hhar"
OUT = ROOT / "results/hhar"
sys.path.insert(0, str(ROOT / "product/validation/adaptation/budget"))
from refit import fit

FAMILIES = ["nexus4", "s3", "s3mini", "samsungold"]
UNITS = [f"{family}_{i}" for family in FAMILIES for i in [1, 2]]
METHODS = ["axes", "invariant"]
KEY = [f"{f}_{m}" for f in FAMILIES for m in METHODS]
PEOPLE = "abcdefghi"


def require(ok, key):
    if not ok:
        raise ValueError(key)


def close(a, b):
    if abs(float(a) - float(b)) > 2e-9 or not np.isfinite(float(a) - float(b)):
        raise ValueError((a, b))


def solve():
    train = np.loadtxt(
        ROOT / "data/features.csv.gz", dtype=str, delimiter=",", skiprows=1
    )
    data = train[(train[:, 0] == "train") & (train[:, 3] != "6"), 3:18].astype(float)
    with gzip.open(IN / "readings.csv.gz", "rt") as f:
        rows = list(csv.reader(f))[1:]
    x = np.array([r[6:] for r in rows], dtype=float)
    with threadpool_limits(limits=1):
        y1 = fit(data, x)
        y2 = fit(data[:, [0, *range(7, 15)]], x[:, 6:])
    return {
        (int(r[0]), r[1], int(r[2]), int(r[3]), r[4]): (int(r[5]), int(a), int(b))
        for r, a, b in zip(rows, y1, y2, strict=True)
    }


def csv_rows(f):
    with f.open() as inp:
        return list(csv.DictReader(inp))


def aggregate(rows, pred, offset, gap):
    # Each observation votes within one activity. No label is inferred on a failed reading.
    metrics = defaultdict(dict)
    ledger = {}
    outcomes = defaultdict(list)
    for r in rows:
        if int(r["origin_ms"]) != offset:
            continue
        panel = int(r["eligible_panels"])
        pid, activity = r["participant"], int(r["label"])
        key = (offset, pid, int(r["block"]), activity)
        case = []
        for unit in UNITS:
            d, a, b = pred.get(key + (unit,), (201, 0, 0))
            case.append(
                (d <= gap, d <= gap and a == activity, d <= gap and b == activity)
            )
        outcomes[pid, activity].append((panel, case))
    for (pid, activity), entries in outcomes.items():
        masks, cases = zip(*entries)
        for bit in range(17):
            valid = np.asarray(cases)[(np.asarray(masks) >> bit) & 1 == 1]
            if bit == 16:
                for unit, counts in zip(UNITS, valid.sum(0), strict=True):
                    ledger[pid, activity, unit] = [len(valid), *map(int, counts)]
            metrics[bit, pid][activity] = valid.mean(axis=0)
    return {k: sum(v.values()) / 5 for k, v in metrics.items()}, ledger


def candidates(mask):
    return [2 * i + int(c) for i, c in enumerate(format(mask, "04b")[::-1])]


def arrivals(rows, mask, offset, gap):
    out = []
    for pid in PEOPLE:
        values = np.array([r for p, r in rows[offset] if p == pid])[:, candidates(mask)]
        total = (values != 0).sum(1) > 1
        a = ((values != 0) & (values <= gap))[total].mean(0)
        out.append(np.repeat(a, 2))
    return np.array(out)


def choose(q, v, s):
    # Return the first maximum of each score vector, in the documented order.
    a = np.divide(q, v, out=np.full(8, -1.0), where=v > 0)
    return [
        a.argmax(),
        q.argmax(),
        np.where(v > 0, a * s, -1.0).argmax(),
        2 * s[::2].argmax() + 1,
    ]


def main():
    raw = solve()
    blocks = csv_rows(IN / "blocks.csv")
    timing = defaultdict(list)
    for r in csv_rows(IN / "timing.csv"):
        timing[int(r["origin_ms"])].append(
            (r["participant"], list(map(int, map(r.get, UNITS))))
        )
    tests = csv_rows(OUT / "held-out.csv")
    audits = csv_rows(OUT / "screen.csv")
    counts = csv_rows(OUT / "activity.csv")
    require(
        (len(raw), len(counts), len(audits), len(tests)) == (59130, 2160, 864, 864),
        "schedule dimensions",
    )
    ref = {}
    history = {}
    for r in tests:
        ref[int(r["origin_ms"]), int(r["max_gap_ms"]), int(r["panel"]), r["person"]] = r
    for r in audits:
        history[
            int(r["origin_ms"]), int(r["max_gap_ms"]), int(r["panel"]), r["test_person"]
        ] = r
    rules = ["answered", "opportunity", "screen", "clock_only"]
    for shift, gap in itertools.product([0, 1280], [60, 100, 200]):
        results, ledger = aggregate(blocks, raw, shift, gap)
        for r in counts:
            if int(r["origin_ms"]) != shift or int(r["max_gap_ms"]) != gap:
                continue
            y = int(r["activity"])
            require(
                ledger.pop((r["person"], y, r["device"]))
                == [int(r[k]) for k in ("reference", "returned", "axes", "invariant")],
                r,
            )
            require(int(r["majority"]) == (int(r["returned"]) if y == 5 else 0), r)
        require(not ledger, "missing activity counts")
        for panel in range(16):

            def axes(m, results=results):
                return np.stack([results[m, p][candidates(m)] for p in PEOPLE])

            source = axes(panel)
            target = axes(15 - panel)
            v = source[:, :, 0].repeat(2, axis=1)
            q = source[:, :, 1:].reshape(9, 8)
            a = arrivals(timing, 15 - panel, shift, gap)
            for u, pid in enumerate(PEOPLE):
                key = (shift, gap, panel, pid)
                test = ref.pop(key)
                check = history.pop(key)
                reward = target[u, :, 1:].reshape(8)
                peers = [i for i in range(9) if i != u]
                top = choose(q[peers].mean(0), v[peers].mean(0), np.ones(8))
                for name, k in zip(rules[:2], top[:2], strict=True):
                    require(
                        FAMILIES[k // 2] == test[name + "_family"]
                        and METHODS[k % 2] == test[name + "_method"],
                        test,
                    )
                    close(test[name + "_correct"], reward[k])
                    close(test[name + "_returned"], target[u, k // 2, 0])
                for name, val in zip(KEY, reward, strict=True):
                    close(check[name], val)
                close(check["uniform"], reward.mean())
                close(check["invariant"], reward[1::2].mean())
                records = []
                for probe in itertools.combinations(peers, 4):
                    train = [p for p in peers if p not in probe]
                    records.append(
                        choose(
                            q[train].mean(0), v[train].mean(0), a[list(probe)].mean(0)
                        )
                    )
                picks = np.array(records)
                for j, rule in enumerate(rules):
                    hist = np.bincount(picks[:, j], minlength=8)
                    require(
                        list(map(int, check[rule + "_selections"].split()))
                        == hist.tolist(),
                        (key, rule),
                    )
                    close(hist @ reward / 70, check[rule])
                diff = reward[picks[:, 2]] - reward[picks[:, 1]]
                require(
                    sum(diff > 1e-12) == int(check["clock_wins"])
                    and sum(diff < -1e-12) == int(check["clock_losses"])
                    and sum(picks[:, 1] != picks[:, 2]) == int(check["clock_changes"]),
                    key,
                )
        print(
            shift,
            gap,
            "verified 144 swaps and 10,080 four-person clock splits",
            flush=True,
        )
    require(not ref and not history, "unverified folds")
    summaries = json.loads((OUT / "screen.json").read_text())
    for item in summaries:
        group = [
            r
            for r in audits
            if all(int(r[k]) == item[k] for k in ("origin_ms", "max_gap_ms"))
        ]
        for k in [*rules, "uniform", "invariant"]:
            close(item[k], sum(float(t[k]) for t in group) / 144)
    print(
        "Verified independent refit, full activity ledger, 864 unseen-person choices and 60,480 clock splits."
    )


if __name__ == "__main__":
    main()
