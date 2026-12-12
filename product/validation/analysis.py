"""Paired participant-level sensitivity of two gyroscope allocation rules."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
from bisect import bisect_left
from collections import Counter, defaultdict, namedtuple
from fractions import Fraction
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PIN = "1b6779dbdb14452a98195df10d42af8c5d827d7d"
HASHES = {
    "acquisition-subject.csv": "d3b26256b7d14cada6309831f38741ee07dad42988fedaa8481a676b277e8da4",
    "predictions.csv.gz": "ae8c6695a2303b7d5a56950582bebe802c12698a06631922aba271fb26114511",
    "validation.csv.gz": "46d804a23f5394a78730e57aa83f0e1b8d009d3b4dc31ee9cac7adbd99728a87",
}
Window = namedtuple("Window", "subject index label pred margin baseline gain")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(root, name):
    raw = (root / "results" / name).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == HASHES[name], name)
    if name.endswith(".gz"):
        raw = gzip.decompress(raw)
    return list(csv.DictReader(raw.decode().splitlines()))


def windows(rows, split, n):
    models = {}
    for model in ["acc_logistic", "fused_logistic"]:
        records = [r for r in rows if r["model"] == model]
        models[model] = {int(r["window"]): r for r in records}
        require(
            len(records) == n and set(models[model]) == set(range(1, n + 1)),
            "window coverage",
        )
    out = []
    for i, r in models["acc_logistic"].items():
        f = models["fused_logistic"][i]
        require(
            r["split"] == f["split"] == split
            and r["activity"] == f["activity"]
            and r["subject"] == f["subject"],
            "pairing",
        )
        good = int(r["prediction"] == r["activity"])
        out.append(
            Window(
                r["subject"],
                i,
                int(r["activity"]),
                int(r["prediction"]),
                round(1e6 * float(r["margin"])),
                good,
                int(f["prediction"] == r["activity"]) - good,
            )
        )
    return out


def fit(rows):
    margins = sorted(r.margin for r in rows)
    edges = [margins[math.ceil(len(rows) * i / 5) - 1] for i in range(1, 5)]
    bands = defaultdict(list)
    for r in rows:
        b = bisect_left(edges, r.margin)
        bands[b, None].append(r.gain)
        bands[b, r.pred].append(r.gain)
    gains = {}
    for b in range(5):
        ref = bands[b, None]
        for label in range(1, 7):
            cell = bands[b, label]
            gains[b, label] = (sum(cell) + 25 * Fraction(sum(ref), len(ref))) / (
                len(cell) + 25
            )
    return lambda r: (-gains[bisect_left(edges, r.margin), r.pred], r.margin)


def weights(n):
    # Each multiset of n people represents n! / product(m_i!) ordered draws.
    out = []
    for draw in itertools.combinations_with_replacement(range(n), n):
        count = math.factorial(n) // math.prod(
            math.factorial(v) for v in Counter(draw).values()
        )
        out.append((draw, count))
    require(sum(c for _, c in out) == n**n, "bootstrap mass")
    return out


def summary(delta, boot):
    vals = sorted(
        (sum(delta[i] for i in draw) / len(delta), count) for draw, count in boot
    )

    def q(p):
        target = math.ceil(len(delta) ** len(delta) * p)
        cum = 0
        for v, c in vals:
            cum += c
            if cum >= target:
                return round(v, 4)

    omit = [(sum(delta) - v) / (len(delta) - 1) for v in delta]
    return {
        "macro_pp": round(mean(delta), 4),
        "bootstrap95_pp": [q(0.025), q(0.975)],
        "leave_one_out_pp": [round(min(omit), 4), round(max(omit), 4)],
        "worst_pp": round(min(delta), 4),
        "better": sum(x > 0 for x in delta),
        "tied": delta.count(0),
        "worse": sum(x < 0 for x in delta),
    }


def run(root):
    train = windows(read(root, "validation.csv.gz"), "train", 7352)
    test = windows(read(root, "predictions.csv.gz"), "test", 2947)
    ref = {
        (int(r["training_budget"]), r["selector"], r["subject"]): tuple(
            int(r[k])
            for k in [
                "windows",
                "gyro_windows",
                "correct",
                "errors_fixed",
                "errors_introduced",
            ]
        )
        for r in read(root, "acquisition-subject.csv")
    }
    groups = defaultdict(list)
    for r in test:
        groups[r.subject].append(r)
    require(
        len(groups) == 9
        and len({r.subject for r in train}) == 21
        and not set(groups) & {r.subject for r in train},
        "participant split",
    )
    rank = fit(train)
    scores = sorted(map(rank, train))
    boot = weights(len(groups))
    rows = []
    for budget in [0, 5, 10, 20, 40, 100]:
        k = len(train) * budget // 100
        while 0 < k < len(train) and scores[k] == scores[k - 1]:
            k -= 1
        for mode in ["training_cutoff", "person_cap"]:
            if mode == "person_cap" and budget in (0, 100):
                continue
            people = []
            by_label = defaultdict(list)
            for person, g in groups.items():
                if mode == "person_cap":
                    learned = sorted(g, key=lambda r: (rank(r), r.index))[
                        : len(g) * budget // 100
                    ]
                else:
                    learned = [
                        r
                        for r in g
                        if budget == 100 or (k and rank(r) <= scores[k - 1])
                    ]
                m = sorted(g, key=lambda r: (r.margin, r.index))[: len(learned)]
                baseline = sum(r.baseline for r in g)

                def counts(selected, g=g, baseline=baseline):
                    return (
                        len(g),
                        len(selected),
                        baseline + sum(r.gain for r in selected),
                        sum(r.gain > 0 for r in selected),
                        sum(r.gain < 0 for r in selected),
                    )

                a, b = counts(learned), counts(m)
                if mode == "training_cutoff":
                    require(
                        a == ref[budget, "learned_gain", person]
                        and b == ref[budget, "matched_margin", person],
                        "reference panel",
                    )
                a_set, b_set = set(learned), set(m)
                for r in g:
                    by_label[r.label].append(r.gain * ((r in a_set) - (r in b_set)))
                people.append(
                    {
                        "n": len(g),
                        "calls": a[1],
                        "baseline": baseline,
                        "learned": a[2],
                        "margin": b[2],
                        "fixed": a[3],
                        "introduced": a[4],
                        "swaps": len(a_set - b_set),
                    }
                )
            total = {key: sum(v[key] for v in people) for key in people[0]}
            diff = [100 * (v["learned"] - v["margin"]) / v["n"] for v in people]
            change = [100 * (v["learned"] - v["baseline"]) / v["n"] for v in people]
            by_activity = [
                {
                    "activity": i,
                    "n": len(x),
                    "extra": sum(x),
                    "delta_pp": round(100 * mean(x), 4),
                }
                for i, x in sorted(by_label.items())
            ]
            require(
                sum(x["extra"] for x in by_activity)
                == total["learned"] - total["margin"],
                "group totals",
            )
            rows.append(
                dict(
                    budget=budget,
                    mode=mode,
                    **total,
                    vs_margin=summary(diff, boot),
                    vs_acceleration=summary(change, boot),
                    worst_activity=min(by_activity, key=lambda x: x["delta_pp"]),
                    call_range_pct=[
                        round(f(100 * v["calls"] / v["n"] for v in people), 3)
                        for f in [min, max]
                    ],
                    **(
                        {
                            "activities": by_activity,
                            "people": sorted(people, key=lambda v: v["n"]),
                        }
                        if budget == 20
                        else {}
                    ),
                )
            )
    require(len(ref) == 108, "reference count")
    return {
        "revision": PIN,
        "training_people": 21,
        "test_people": 9,
        "bootstrap_multisets": len(boot),
        "labels": ["walking", "upstairs", "downstairs", "sitting", "standing", "lying"],
        "settings": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=next(
            (
                d
                for d in HERE.parents
                if (d / "results/acquisition-subject.csv").is_file()
            ),
            Path.cwd(),
        ),
    )
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    out = run(args.root)
    dest = HERE / "results.json"
    if args.check:
        require(json.loads(dest.read_text()) == out, "result drift")
    else:
        dest.write_text(json.dumps(out, indent=2) + "\n")
    print(
        [
            {k: v for k, v in r.items() if k not in ("activities", "people")}
            for r in out["settings"]
            if r["budget"] == 20
        ]
    )
