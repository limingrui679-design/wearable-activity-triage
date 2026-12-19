"""Rebuild each label schedule and refit it using the independent SciPy solver."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3] / "data"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def fit(train, query):
    """Minimise penalised softmax loss, fixing the fifth intercept at zero."""
    values = train[:, 1:]
    mu, sd = values.mean(axis=0), values.std(axis=0)
    check(np.all(sd > 0), "Zero-variance feature")
    x = np.c_[(values - mu) / sd, np.ones(len(values))]
    q = np.c_[(query - mu) / sd, np.ones(len(query))]
    y = np.eye(5)[train[:, 0].astype(int) - 1]

    def coefficients(w):
        return np.append(w, 0.0).reshape(-1, 5)

    def objective(w):
        beta = coefficients(w)
        z = log_softmax(np.einsum("nd,dc->nc", x, beta), axis=1)
        gradient = np.einsum("nd,nc->dc", x, np.exp(z) - y)
        gradient[:-1] += beta[:-1]
        loss = -(z * y).sum() + 0.5 * np.square(beta[:-1]).sum()
        return loss, gradient.ravel()[:-1]

    result = minimize(
        objective,
        np.zeros(x.shape[1] * 5 - 1),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    check(result.success, result.message)
    # Tiny logit gaps can change a hard label after L-BFGS stops on loss.
    # Polish to a score-equation residual, independent of the archived answers.
    w = result.x
    for _ in range(4):
        _, g = objective(w)
        if np.max(np.abs(g)) < 1e-10:
            break
        p = softmax(np.einsum("nd,dc->nc", x, coefficients(w)), axis=1)
        covariance = np.einsum("na,ab->nab", p, np.eye(5)) - np.einsum(
            "na,nb->nab", p, p
        )
        h = np.einsum("ni,nj,nab->iajb", x, x, covariance).reshape(
            w.size + 1, w.size + 1
        )
        h[:-5, :-5] += np.eye(w.size - 4)
        w -= np.linalg.solve(h[:-1, :-1], g)
    check(np.max(np.abs(objective(w)[1])) < 1e-9, "Unresolved gradient")
    scores = np.einsum("nd,dc->nc", q, coefficients(w))
    check(np.isfinite(scores).all(), "Nonfinite logits")
    return 1 + scores.argmax(axis=1)


def main():
    summary = json.loads((HERE / "results.json").read_text())
    data = np.loadtxt(
        DATA / "motionsense-acceleration.csv.gz", delimiter=",", skiprows=1
    )
    people = sorted(
        range(1, 25), key=lambda p: hashlib.sha256(f"motion/{p}".encode()).hexdigest()
    )
    held = np.isin(data[:, 0], people[8:])
    phone = data[held, 4:]
    truth = data[held, 1].astype(int)
    ids = np.searchsorted(np.unique(data[held, 0]), data[held, 0])
    denom = np.bincount(ids)
    check(len(denom) == 16 and denom.sum() == 6539, "Holdout")
    check(
        np.bincount(truth)[1:].tolist() == summary["test_windows_by_activity"],
        "Class totals",
    )
    source = np.loadtxt(DATA / "features.csv.gz", dtype=str, delimiter=",", skiprows=1)
    uci = source[(source[:, 0] == "train") & (source[:, 3] != "6"), 3:18].astype(float)

    def stats(pred):
        good = pred == truth
        person_scores = 100 * np.bincount(ids[good], minlength=16) / denom
        return person_scores, np.bincount(truth[good], minlength=6)[1:].tolist()

    for method, first in (("all", 0), ("invariant", 6)):
        labels = fit(np.c_[uci[:, 0], uci[:, 1 + first :]], phone[:, first:])
        acc, hits = stats(labels)
        frozen = summary["frozen_uci"][method]
        check(
            abs(acc.mean() - frozen["mean_person_accuracy_pct"]) < 5.01e-7
            and hits == frozen["hits"],
            "Source comparison",
        )

    records = {}
    with (HERE / "panels.csv").open() as f:
        for rule, budget, mask, score, *rest in list(csv.reader(f))[1:]:
            k = rule, int(budget), int(mask)
            check(k not in records, "Repeated panel")
            records[k] = (float(score), list(map(int, rest[:-1])), rest[-1])

    buckets = {}
    for i in np.flatnonzero(~held):
        pid, activity, trial, window = map(int, data[i, :4])
        buckets.setdefault((people.index(pid), activity), []).append((trial, window, i))

    def choose(rule):
        ranked = {}
        for (bit, a), bucket in buckets.items():
            if rule == "prefix":
                indices = sorted(bucket)
            else:
                prefix = "budget" if rule == "hash" else "budget/" + rule

                def rank(row, prefix=prefix, bit=bit, a=a):
                    trial, window, _ = row
                    return hashlib.sha256(
                        f"{prefix}/{people[bit]}/{a}/{trial}/{window}".encode()
                    ).hexdigest()

                indices = sorted(bucket, key=rank)
            ranked[bit, a] = [row[-1] for row in indices]
        return ranked

    rules = ["prefix", "hash"] + [f"hash_{i}" for i in range(1, 16)]
    differences = []
    for rule in rules:
        ordered = choose(rule)
        final = {}
        sizes = (1, 2, 4, 8) if rule in ("prefix", "hash") else (4, 8)
        for budget in (40, 80, 160) if len(sizes) == 4 else (160,):
            for mask in range(1, 256):
                if mask.bit_count() not in sizes:
                    continue
                expected, expected_hits, digest = records.pop((rule, budget, mask))
                quota = budget // (5 * mask.bit_count())
                rows = sorted(
                    i
                    for (bit, _), v in ordered.items()
                    if mask & (1 << bit)
                    for i in v[:quota]
                )
                check(
                    len(rows) == budget and not held[rows].any(),
                    "Allocation or data leakage",
                )
                # Fit in original file order. The production implementation groups by donor and class.
                labels = fit(data[rows][:, [1] + list(range(4, 18))], phone)
                acc, hits = stats(labels)
                check(
                    hits == expected_hits and abs(acc.mean() - expected) < 5.01e-7,
                    (rule, budget, mask),
                )
                check(
                    hashlib.sha256(bytes(labels.tolist())).hexdigest() == digest,
                    "Prediction mismatch",
                )
                if budget == 160 and mask.bit_count() >= 4:
                    final[mask] = acc
        differences.append(
            np.array([final[255] - final[m] for m in sorted(final) if m != 255])
        )
    check(not records, "Extra panels")
    values = np.array(differences)
    expected = summary["window_sensitivity_8_vs_4_at_160"]
    check(values.shape == (17, 70, 16), "Sensitivity grid")
    np.testing.assert_allclose(
        values[1:].mean(axis=(1, 2)), expected["order_delta_pp"], rtol=0, atol=5.01e-7
    )
    # Restore hash order only for the paired bootstrap, whose random indices refer to that order.
    indices = np.random.default_rng(373).integers(16, size=(20000, 16))
    ordering = [sorted(people[8:]).index(p) for p in people[8:]]
    mean = values[1:].mean(axis=0)
    for d, row in [
        (
            values[0],
            summary["selection"]["prefix"]["expansions"][-1][
                "more_people_minus_more_windows"
            ],
        ),
        (
            values[1],
            summary["selection"]["hash"]["expansions"][-1][
                "more_people_minus_more_windows"
            ],
        ),
        (mean, expected["average_over_orders"]),
        (mean - values[0], expected["average_minus_prefix"]),
    ]:
        check(abs(d.mean() - row["mean_person_delta_pp"]) < 5.01e-7, "Panel contrast")
        check(np.count_nonzero(d.mean(axis=1) > 1e-10) == row["pairs_improved"], "Wins")
        interval = np.percentile(
            d.mean(axis=0)[ordering][indices].mean(axis=1), [2.5, 97.5]
        )
        np.testing.assert_allclose(
            interval, row["conditional_ci95_pp"], atol=5.01e-7, rtol=0
        )
    print(
        "SciPy matched 1,707 local prediction vectors, both UCI baselines, and four paired intervals."
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
