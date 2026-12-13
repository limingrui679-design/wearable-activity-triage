"""Retain every recorded window while changing how unfinished groups are settled."""

import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PINS = {
    "experiment.py": "cada3e0616a6cb756a12fd07ef07198747f95cdf14b7c133d3a3b4e44fe31a27",
    "rotation.py": "0504e64285f6adafa247970481cb16c353040d7c6f73fc21a3ce6d646c3666e3",
    "rotation.csv.gz": "24b6c8b4c41dcd476ca09c2fcedfe925f90abd69c63ded793c6b219dbd0f3582",
    "results.json": "0399b268024edd8390715050646096cf37879b349503c66e2b1ccd9ea3a8ac98",
}
MODES = ("Expire", "Roll over", "Proportional")
TRIGGERS = ("Margin", "Learned")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(root):
    folder = root / "product/validation/replication"
    for name, sha in PINS.items():
        require(hashlib.sha256((folder / name).read_bytes()).hexdigest() == sha, name)
    sys.path[:0] = [str(folder), str(root)]
    spec = importlib.util.spec_from_file_location("original", folder / "experiment.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for name, sha in m.INPUTS.items():
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == sha, name)
    from activity import model, prepare

    original = json.loads((folder / "results.json").read_text())["details"]
    fit = m.uci_panel(model.read_features(root / "data/features.csv.gz")[0]["train"])
    people, truth, x, sessions = m.load_external(
        root, gzip.decompress(m.ARCHIVE.read_bytes()), prepare.SUFFIXES
    )
    with threadpool_limits(limits=1):
        rule = m.train_rule(model, fit)
        preds = m.pred(model, fit[2], fit[1], x)
    require(rule[0].round(7).tolist() == original["margin_cuts"], "threshold drift")
    require(
        [np.flatnonzero(a).tolist() for a in rule[1]]
        == original["stop_cells_by_position"],
        "stopping rule drift",
    )
    return m, original, people, truth, sessions, preds, rule


def sequences(people, sessions, order):
    streams = []
    for p in np.unique(people):
        ids, first = np.unique(sessions[people == p], return_index=True)
        if order == "source":
            ids = ids[np.argsort(first)]
        elif order == "reverse":
            ids = ids[::-1]
        trials = [np.flatnonzero(sessions == i) for i in ids]
        require(
            all(np.all(people[t] == p) and np.all(np.diff(t) == 1) for t in trials),
            "trial order",
        )
        streams.append(trials)
    return streams


def groups_for(trials, mode):
    """Return eligible groups in issue order. Counters reset for every person."""
    unspent = 0
    pending = []
    calls = 0
    seen = 0
    history = []
    for trial in trials:
        for k in trial:
            pending.append(int(k))
            seen += 1
            if len(pending) == 5:
                history.append(pending)
                pending = []
                calls += 1
            require(calls <= seen // 5, "borrowed credit")
        if mode == "Proportional":
            unspent += len(pending)
            if unspent >= 5:
                history.append(pending)
                calls += 1
                unspent -= 5
            pending = []
        elif mode == "Expire":
            pending = []
        if mode != "Expire":
            require(calls == seen // 5, "lost residual credit")
    n = sum(map(len, trials))
    expected = sum(len(t) // 5 for t in trials) if mode == "Expire" else n // 5
    require(
        len(history) == expected and all(1 <= len(b) <= 5 for b in history),
        "budget accounting",
    )
    return history


def route(streams, mode, trigger, margin, states, rule):
    chosen = np.zeros(len(margin), dtype=bool)
    baseline = np.zeros(len(margin))
    for trials in streams:
        for g in groups_for(trials, mode):
            require(not baseline[g].any(), "overlap")
            baseline[g] = 1 / len(g)
            pick = g[-1]
            for j, k in enumerate(g):
                accept = (
                    margin[k] <= rule[0][0]
                    if trigger == "Margin"
                    else rule[1][5 - len(g) + j, states[k]]
                )
                if accept:
                    pick = k
                    break
            chosen[pick] = True
    require(np.isclose(baseline.sum(), chosen.sum()), "random reference budget")
    return chosen, baseline


def analyze(root):
    m, reference, people, truth, sessions, predictions, rule = load(root)
    primary = sequences(people, sessions, "trial")
    ends = np.concatenate(
        [t[5 * (len(t) // 5) :] for trials in primary for t in trials]
    )
    tail = np.zeros(len(people), dtype=bool)
    tail[ends] = True
    require(len(ends) == tail.sum() == 624 and len(people) == 9829, "missing tail")
    base, margin, fused = predictions.T
    state = m.state(predictions[:, :2], rule[0])
    participants = np.unique(people)

    def person_avg(score):
        return np.array([score[people == p].mean() * 100 for p in participants])

    def macro(score):
        return round(float(person_avg(score).mean()), 6)

    def summarize(picks):
        output = np.where(picks, fused, base)
        correct = output == truth
        standing = truth == 5
        orig = base == truth
        return {
            "calls": int(picks.sum()),
            "tail_calls": int(picks[tail].sum()),
            "accuracy_pct": macro(correct),
            "correct": int(correct.sum()),
            "tail_correct": int(correct[tail].sum()),
            "tail_fixes": int(np.count_nonzero(correct & ~orig & tail)),
            "tail_reversals": int(np.count_nonzero(~correct & orig & tail)),
            "standing_hits": int(correct[standing].sum()),
            "standing_windows": int(standing.sum()),
            "standing_recall_pct": round(float(correct[standing].mean() * 100), 6),
            "standing_tail_hits": int(correct[standing & tail].sum()),
            "standing_tail_windows": int((standing & tail).sum()),
            "per_person_calls": [int(picks[people == p].sum()) for p in participants],
            "per_person_correct": [
                int(correct[people == p].sum()) for p in participants
            ],
        }

    none = summarize(np.zeros(len(people), bool))
    all_on = summarize(np.ones(len(people), bool))
    scores = {}
    sensitivity = {}
    rows = []
    deltas = {}
    for order in ("trial", "source", "reverse"):
        streams = sequences(people, sessions, order)
        for trigger in TRIGGERS:
            tracked = {}
            for mode in MODES:
                picks, uniform = route(streams, mode, trigger, margin, state, rule)
                label = f"{trigger} · {mode}"
                result = summarize(picks)
                if order != "trial":
                    sensitivity.setdefault(order, {})[label] = {
                        k: result[k]
                        for k in (
                            "accuracy_pct",
                            "standing_hits",
                            "tail_calls",
                            "tail_correct",
                        )
                    }
                    continue
                if mode == "Expire":
                    old = reference["motion"]["with_incomplete_tails"][
                        "mean_person_accuracy_pct"
                    ]
                    require(
                        old[
                            "Margin trigger"
                            if trigger == "Margin"
                            else "Learned stopping"
                        ]
                        == result["accuracy_pct"]
                        and result["tail_calls"] == 0
                        and result["calls"] == 1841,
                        "replication drift",
                    )
                else:
                    expected = [int((people == p).sum() // 5) for p in participants]
                    require(
                        result["per_person_calls"] == expected, "person budget mismatch"
                    )
                random = (1 - uniform) * (base == truth) + uniform * (fused == truth)
                result["uniform_expected_accuracy_pct"] = macro(random)
                correct = np.where(picks, fused, base) == truth
                tracked[mode] = (picks, correct)
                scores[label] = result
                rows.append(
                    [
                        label,
                        result["accuracy_pct"],
                        f"{result['calls']:,} calls · {result['tail_calls']} on tails · standing {result['standing_hits']}/{result['standing_windows']:,}",
                    ]
                )
            if order == "trial":
                for first, second in (
                    ("Roll over", "Expire"),
                    ("Proportional", "Expire"),
                    ("Proportional", "Roll over"),
                ):
                    x, c = tracked[first]
                    y, d = tracked[second]
                    if second == "Roll over":
                        require(x.sum() == y.sum(), "unmatched total")
                    if first == "Proportional" and second == "Expire":
                        require(
                            np.array_equal(x[~tail], y[~tail]),
                            "changed complete groups",
                        )
                    deltas[f"{trigger} {first} vs {second}"] = {
                        **m.intervals(person_avg(c) - person_avg(d)),
                        "selection_changes": int(np.count_nonzero(x != y)),
                        "net_tail_correct": int(c[tail].sum() - d[tail].sum()),
                        "net_other_correct": int(c[~tail].sum() - d[~tail].sum()),
                    }
    extra = scores["Margin · Proportional"]["calls"]
    return {
        "title": "What happens to unused sensor credits at trial boundaries?",
        "answer": f"On 9,829 windows at {extra:,} calls, margin routing reached {rows[1][1]:.2f}% with group rollover "
        f"and {rows[2][1]:.2f}% with fractional credit. Only rollover recognized any standing windows "
        "(1 of 2,367).",
        "metric": "Average participant accuracy across all windows (%)",
        "unit": "%",
        "digits": 3,
        "rows": rows,
        "method": "Replay all 624 residual windows alongside the original 9,205. At each trial end, expire the "
        "unfinished group, carry it into the next trial, or keep fractional credit and spend each earned "
        "call within the current trial. Both rules were trained on UCI participants.",
        "boundary": "Window order is observed within each trial. Numeric trial order between sessions is a replay assumption. "
        "Calls use buffered signals and do not measure energy savings.",
        "source": "MotionSense · sensor transfer from UCI HAR",
        "sourceUrl": "https://github.com/mmalekzadeh/motion-sense/tree/261cb0d60611a049ab38127738e42cc510ed50f4",
        "details": {
            "pins": PINS,
            "people": len(participants),
            "trials": sum(map(len, primary)),
            "tail_windows": len(ends),
            "base": none,
            "always_fuse": all_on,
            "methods": scores,
            "contrasts": deltas,
            "trial_order_sensitivity": sensitivity,
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    results = analyze(args.root.resolve())
    dst = HERE / "results.json"
    if args.check:
        require(json.loads(dst.read_text()) == results, "published statistics differ")
    else:
        dst.write_text(
            json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
    print(results["answer"])
