"""Test an unlabelled check of a replacement handset's arrival clock."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from itertools import combinations

import numpy as np

from .phone_pairs import (
    DATA,
    GAPS,
    GRIDS,
    RESULTS,
    candidates,
    classify,
    coverage,
    cube,
    rates,
    read,
    rnd,
    rows_csv,
)
from .phone_source import PEOPLE, PHONES, devices, require

TIMING_SHA = "5d56a991e7cba4de37035d37b59bd9fe5a787f8bc475d4f6998cfc637bad3223"
FIXED = [
    f"{name}_{method}"
    for name in ("nexus4", "s3", "s3mini", "samsungold")
    for method in ("axes", "invariant")
]
POLICIES = ("answered", "opportunity", "screen", "clock_only")


def timing():
    raw = (DATA / "timing.csv").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == TIMING_SHA, "timestamp digest")
    stream = csv.reader(io.StringIO(raw.decode()))
    require(
        next(stream) == ["origin_ms", "participant", "index", *PHONES], "timing fields"
    )
    return np.array(
        [[int(g), PEOPLE.index(p), *map(int, values)] for g, p, _, *values in stream],
        dtype=int,
    )


def uptime(clocks, origin, limit, panel):
    # No labels, acceleration values, or information from the other four units.
    use = clocks[:, 0] == origin
    ids = clocks[use, 1]
    x = clocks[use][:, [2 + PHONES.index(device) for device in devices(panel)]]
    usable = (x > 0) & (x <= limit)
    valid = (x > 0).sum(axis=1) >= 2
    return np.array([usable[valid & (ids == u)].mean(axis=0) for u in range(9)])


def split(who):
    other = sorted(set(range(9)) - {who})
    train = np.array(list(combinations(other, 4)))
    probe = np.array([sorted(set(other) - set(row)) for row in train])
    return train, probe


def decisions(delivery, correct, arrival):
    """Each row contains four persons' averages, one column per family/model pair."""
    require(
        delivery.shape == correct.shape == arrival.shape and delivery.shape[1] == 8,
        "option grid",
    )
    require(
        np.all((arrival >= 0) & (arrival <= 1))
        and np.all((correct >= 0) & (correct <= delivery + 1e-12))
        and np.all((delivery >= 0) & (delivery <= 1))
        and np.all(delivery.max(axis=1) > 0),
        "bad rate",
    )
    quality = np.divide(
        correct, delivery, out=np.full_like(correct, -1.0), where=delivery > 0
    )
    screened = np.where(delivery > 0, quality * arrival, -1.0)
    return np.column_stack(
        [
            quality.argmax(axis=1),
            correct.argmax(axis=1),
            screened.argmax(axis=1),
            2 * arrival[:, ::2].argmax(axis=1) + 1,
        ]
    )


def counts(panel_rates, clocks):
    decisions_by_group = []
    for source in range(16):
        target = source ^ 15
        delivery, hits = candidates(panel_rates[source])
        _, reward = candidates(panel_rates[target])
        for person in range(9):
            train, probe = split(person)
            fraction = np.repeat(clocks[target][probe].mean(axis=1), 2, axis=1)
            picks = decisions(
                delivery[train].mean(axis=1), hits[train].mean(axis=1), fraction
            )
            test = reward[person][picks]
            # Archive aggregate decisions only. The exact 70 choices are reconstructible.
            record = {
                "panel": source,
                "test_person": PEOPLE[person],
                "uniform": rnd(reward[person].mean()),
                "invariant": rnd(reward[person, 1::2].mean()),
                "clock_changes": int(np.count_nonzero(picks[:, 1] != picks[:, 2])),
                "clock_wins": int((test[:, 2] > test[:, 1] + 1e-12).sum()),
                "clock_losses": int((test[:, 2] < test[:, 1] - 1e-12).sum()),
            }
            record.update({k: rnd(reward[person, j]) for j, k in enumerate(FIXED)})
            for k, rule in enumerate(POLICIES):
                record[rule] = rnd(test[:, k].mean())
                record[rule + "_selections"] = " ".join(
                    map(str, np.bincount(picks[:, k], minlength=8))
                )
            decisions_by_group.append(record)
    return decisions_by_group


def summary(rows):
    def values(k):
        return np.array([row[k] for row in rows])

    delta = (values("screen") - values("opportunity")).reshape(16, 9)
    return dict(
        splits=len(rows) * 70,
        fixed={k: rnd(values(k).mean()) for k in FIXED},
        chosen={
            rule: np.sum(
                [list(map(int, row[rule + "_selections"].split())) for row in rows],
                axis=0,
            ).tolist()
            for rule in POLICIES
        },
        **{k: rnd(values(k).mean()) for k in (*POLICIES, "uniform", "invariant")},
        **{
            k: int(values(k).sum())
            for k in ("clock_changes", "clock_wins", "clock_losses")
        },
        screen_minus_opportunity=rnd(delta.mean()),
        by_person=[rnd(x) for x in delta.mean(axis=0)],
        by_panel=[rnd(x) for x in delta.mean(axis=1)],
    )


def run():
    _, group, locations, x = read()
    guesses = classify(x)
    stamps = timing()
    rows = []
    totals = []
    for origin in GRIDS:
        for gap in GAPS:
            g, outputs = cube(group, locations, guesses, origin, gap)
            panels = [
                coverage(c, n)
                for n, c in (rates(g, outputs, panel) for panel in range(16))
            ]
            clocks = [uptime(stamps, origin, gap, panel) for panel in range(16)]
            trial = counts(panels, clocks)
            key = {"origin_ms": origin, "max_gap_ms": gap}
            rows.extend({**key, **row} for row in trial)
            totals.append({**key, **summary(trial)})
    return {
        "screen.csv": rows_csv(rows),
        "screen.json": json.dumps(totals, sort_keys=True, indent=2) + "\n",
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    for name, text in run().items():
        if args.write:
            (RESULTS / name).write_text(text)
        else:
            require((RESULTS / name).read_text() == text, name + " changed")
        print(name, len(text.splitlines()), "lines")


if __name__ == "__main__":
    main()
