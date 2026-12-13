"""Generate the public comparison module directly from the verified results."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(data):
    core = {k: v for k, v in data.items() if k not in ("details", "rows")}
    d = data["details"]
    views = []

    def add(title, caption, rows=None, metric=None, unit=None, digits=None):
        active = rows if rows is not None else data["rows"]
        if len({r[0] for r in active}) != len(active) or len(active) < 2:
            raise ValueError(title)
        for r in active:
            if len(r) == 4 and not r[3][0] <= r[1] <= r[3][1]:
                raise ValueError(r)
        views.append(
            {
                "name": title,
                "note": caption,
                "rows": active,
                "metric": metric or data["metric"],
                "unit": data["unit"] if unit is None else unit,
                "digits": data["digits"] if digits is None else digits,
            }
        )

    tag, teaser, button = (
        "624 final windows",
        "Carrying unused sensor calls forward caught just one of 2,367 standing windows.",
        "Check trial ends",
    )
    add(
        "All windows",
        "An expired block uses fewer calls. Compare rollover to proportional credit for an equal total of 1,957. Accuracy is averaged by person.",
    )
    for col, label, metric, why in [
        (
            "tail_calls",
            "Extra readings",
            "Calls on residual windows",
            "Only incomplete groups are counted here. Extra readings can correct errors or overturn correct predictions.",
        ),
        (
            "tail_correct",
            "Residual accuracy",
            "Correct predictions on 624 residual windows",
            "Select a baseline to see how much the last few windows changed.",
        ),
        (
            "standing_hits",
            "Standing",
            "Standing windows recognized out of 2,367",
            "Only rollover detected a standing window, once with each trigger. A small average change can conceal failure on an entire class.",
        ),
    ]:
        add(
            label,
            why,
            [
                [
                    name,
                    v[col],
                    f"{v['tail_fixes']} tail corrections and {v['tail_reversals']} reversals",
                ]
                for name, v in d["methods"].items()
            ],
            metric,
            "",
            0,
        )
    for order, values in d["trial_order_sensitivity"].items():
        add(
            ("Source" if order == "source" else "Reverse") + " order",
            "Window order within trials is fixed. Only the sequence of trials changes. The size and direction of the difference depend on this assumption.",
            [
                [
                    name,
                    v["accuracy_pct"],
                    f"{v['tail_calls']} extra calls at trial ends",
                ]
                for name, v in values.items()
            ],
        )
    core.update(
        {
            "key": "wear",
            "tag": tag,
            "teaser": teaser,
            "action": button,
            "filter": "Measure",
            "code": "https://github.com/limingrui679-design/wearable-activity-triage/tree/main/product/validation/extension",
            "views": views,
        }
    )
    return core


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--public", type=Path, default=(HERE / "../../public").resolve()
    )
    a = parser.parse_args()
    src = HERE / "results.json"
    module = build(json.loads(src.read_text(encoding="utf-8")))
    text = (
        "// Generated from product/validation/extension/results.json by views.py.\nexport default "
        + json.dumps(module, ensure_ascii=False, indent=2, allow_nan=False)
        + ";\n"
    )
    js = a.public / "extension.js"
    raw = a.public / "extension.json"
    if a.check:
        if (
            js.read_text(encoding="utf-8") != text
            or raw.read_bytes() != src.read_bytes()
        ):
            raise SystemExit("The public views or the machine-readable results changed")
    else:
        js.write_text(text, encoding="utf-8")
        raw.write_bytes(src.read_bytes())
    print(
        len(module["views"]),
        "public views checked" if a.check else "public views generated",
    )


if __name__ == "__main__":
    main()
