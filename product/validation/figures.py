"""Translate checked study outputs into public comparison views."""

import json
import math
import sys
from pathlib import Path


def row(name, val, note, ci=None):
    return [name, val, *(ci or [None, None]), note]


def chart(
    label,
    axis,
    unit,
    note,
    question,
    read,
    rows,
    goal=0,
    step=0.1,
    precision=2,
    lower=False,
):
    assert rows and len({r[0] for r in rows}) == len(rows)
    assert all(math.isfinite(r[1]) and (r[2] is None or r[3] >= r[2]) for r in rows)
    return dict(
        id=label.lower().replace(" ", "-"),
        label=label,
        axis=axis,
        unit=unit,
        note=note,
        question=question,
        read=read,
        rows=rows,
        goal=goal,
        step=step,
        precision=precision,
        direction="le" if lower else "ge",
    )


def story(tag, title, lead, source, method, scope, views):
    return dict(
        tag=tag,
        title=title,
        lead=lead,
        source=source,
        method=method,
        scope=scope,
        views=views,
    )


def build(x):
    caps = [s for s in x["settings"] if s["mode"] == "person_cap"]
    z = next(s for s in caps if s["budget"] == 20)
    assert z["learned"] == 2617 and z["margin"] == 2627

    def compare(key):
        return [
            row(
                f"{t['budget']}% per person",
                t[key]["macro_pp"],
                f"{t['calls']} calls · {t[key]['better']} of 9 people improved",
                t[key]["bootstrap95_pp"],
            )
            for t in caps
        ]

    note = "Mean difference across nine people. Whiskers show 95% bootstrap intervals."
    return story(
        "UCI HAR · 2,947 test windows",
        "Does the second sensor help everyone?",
        "Give each person a 20% gyroscope budget. Both rules spend 585 calls, yet the learned rule gets ten fewer windows right than the simple margin rule. Standing accounts for twenty lost classifications.",
        "UCI Human Activity Recognition Using Smartphones · 21 training and 9 test participants",
        "Rank each person’s windows with two rules. Retain the same number for a second sensor in both runs. Enumerate the 24,310 possible person-count vectors in a paired bootstrap, weighting each by its multinomial probability.",
        "The per-person limit assumes a batch of windows is available. Streaming thresholds allow the number of calls to vary. People are the units of uncertainty here. The six activity summaries instead count windows.",
        [
            chart(
                "Against margin",
                "Learned minus margin accuracy",
                "percentage points",
                note,
                "Is the learned rule worth its complexity?",
                "At a 20% limit, two people improved, four tied and three lost accuracy. The interval spans zero. A simple margin rule remains a strong comparator.",
                compare("vs_margin"),
            ),
            chart(
                "Against one sensor",
                "Learned minus acceleration-only accuracy",
                "percentage points",
                note,
                "Does adding a sensor help?",
                "At a 20% limit every participant improves over acceleration alone. That gain answers a different question from whether a learned selector beats a margin rule.",
                compare("vs_acceleration"),
            ),
            chart(
                "Activities",
                "Extra correct classifications at a 20% limit",
                "extra correct",
                "Learned rule minus margin rule. Each row counts windows.",
                "Which activity changes the decision?",
                "The overall difference hides a loss for standing and a gain for upstairs. Consider which errors matter before choosing a policy.",
                [
                    row(
                        x["labels"][s["activity"] - 1].capitalize(),
                        s["extra"],
                        f"{s['n']} windows · {s['delta_pp']:+.2f} pp",
                    )
                    for s in z["activities"]
                ],
                0,
                1,
                0,
            ),
            chart(
                "Participants",
                "Individual accuracy differences at 20%",
                "percentage points",
                "Anonymous test participants. Each comparison has the same call limit.",
                "How large is the individual downside?",
                "Set the smallest tolerable change. Small average gains can hide concentrated losses. Each row corresponds to one test participant.",
                [
                    row(
                        "Person " + str(i + 1),
                        100 * (p["learned"] - p["margin"]) / p["n"],
                        f"{p['calls']} calls · {p['n']} windows",
                    )
                    for i, p in enumerate(z["people"])
                ],
            ),
        ],
    )


HERE = Path(__file__).resolve().parent
MODEL = {
    "name": "Wearable Triage",
    "key": "wear",
    "ink": "#493794",
    "pale": "#eeebff",
    "bg": "#271f51",
    "accent": "#d4c3ff",
    "headline": "Who needs another sensor?",
    "context": "9 people  /  585 gyroscope calls",
    "cap": "Correct windows versus a margin rule",
    "nav": "Sensor budget",
    "repo": "https://github.com/limingrui679-design/wearable-activity-triage/tree/main/product/validation",
}


def payload():
    base = json.loads((HERE / "results.json").read_text())
    return dict(**MODEL, **build(base))


if __name__ == "__main__":
    data = payload()
    out = HERE / "evidence.json"
    if "--check" in sys.argv:
        if data != json.loads(out.read_text()):
            raise SystemExit("Public view differs from the study")
    else:
        out.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    print(data["key"], len(data["views"]), "comparisons")
