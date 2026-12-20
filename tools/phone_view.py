"""Bundle the two phone experiments for file:// use and a tidy six-setting download."""

import argparse
import csv
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/hhar"
OUTPUT = ROOT / "product/public"
KEYS = ("origin_ms", "max_gap_ms")
RULES = ("answered", "opportunity", "screen", "clock_only", "uniform", "invariant")


def assets():
    pairs = json.loads((INPUT / "summary.json").read_text())
    screen = json.loads((INPUT / "screen.json").read_text())
    joined = []
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow([*KEYS, "people", "assignments", "rule", "mean_correct_fraction"])
    for p, s in zip(pairs, screen, strict=True):
        if any(p[k] != s[k] for k in KEYS) or len(s["by_person"]) != 9:
            raise ValueError("Mismatched cohorts")
        joined.append({**p, "experiment": s})
        options = {k: s[k] for k in RULES}
        options.update({"fixed_" + k: v for k, v in s["fixed"].items()})
        for k, v in options.items():
            writer.writerow([s["origin_ms"], s["max_gap_ms"], 9, s["splits"], k, v])
    grids = {(p["origin_ms"], p["max_gap_ms"]) for p in joined}
    if len(joined) != 6 or grids != {(i, j) for i in [0, 1280] for j in [60, 100, 200]}:
        raise ValueError("Incomplete sensitivity grid")
    bundle = json.dumps(joined, sort_keys=True, separators=(",", ":"))
    return {
        "phone-data.js": "window.phoneStudy = " + bundle + ";\n",
        "phone-rules.csv": table.getvalue(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, text in assets().items():
        path = OUTPUT / name
        if args.write:
            path.write_text(text)
        if path.read_bytes() != text.encode():
            raise ValueError("Rebuild " + name + " with --write")
        print(name, "verified against both analysis outputs")


if __name__ == "__main__":
    main()
