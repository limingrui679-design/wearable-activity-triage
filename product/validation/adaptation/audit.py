"""Refit from CSV columns with an explicit penalised softmax loss and SciPy L-BFGS."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "data"


def fit(train, query):
    x = train[:, 1:]
    y = np.eye(5)[train[:, 0].astype(int) - 1]
    mean, sd = x.mean(axis=0), x.std(axis=0)
    x = np.column_stack(((x - mean) / sd, np.ones(len(x))))
    q = np.column_stack(((query - mean) / sd, np.ones(len(query))))

    def objective(flat):
        w = flat.reshape(x.shape[1], 5)
        logp = log_softmax(np.einsum("ij,jk->ik", x, w), axis=1)
        loss = -(y * logp).sum() + 0.5 * np.square(w[:-1]).sum()
        grad = np.einsum("ij,ik->jk", x, np.exp(logp) - y)
        grad[:-1] += w[:-1]  # C=1, intercept unpenalised
        return loss, grad.ravel()

    result = minimize(
        objective,
        np.zeros(x.shape[1] * 5),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-9},
    )
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(result.message)
    scores = np.einsum("ij,jk->ik", q, result.x.reshape(x.shape[1], 5))
    if not np.isfinite(scores).all():
        raise ValueError("Invalid independent classifier scores")
    return 1 + np.argmax(scores, axis=1)


def main():
    raw = np.loadtxt(DATA / "features.csv.gz", dtype=str, delimiter=",", skiprows=1)
    uci = raw[(raw[:, 0] == "train") & (raw[:, 3] != "6"), 3:18].astype(float)
    target = np.loadtxt(
        DATA / "motionsense-acceleration.csv.gz", delimiter=",", skiprows=1
    )
    ids, labels = target[:, :2].astype(int).T
    ordered = sorted(
        np.unique(ids), key=lambda i: hashlib.sha256(f"motion/{i}".encode()).digest()
    )
    ranks = np.array([ordered.index(pid) // 4 for pid in ids])
    published = json.loads((HERE / "results.json").read_text())["primary"]
    for name, start in (("invariant", 6), ("all", 0)):
        source = np.column_stack((uci[:, 0], uci[:, 1 + start :]))
        phone = target[:, 4 + start :]
        fitted = {
            "source": fit(source, phone),
            "local": np.zeros_like(labels),
            "pool": np.zeros_like(labels),
        }
        for fold in range(6):
            held = ranks == fold
            donor = ranks == (fold + 1) % 6
            panel = np.column_stack((labels[donor], phone[donor]))
            fitted["local"][held] = fit(panel, phone[held])
            fitted["pool"][held] = fit(np.vstack((source, panel)), phone[held])
        for method, guesses in fitted.items():
            hits = np.bincount(labels[guesses == labels], minlength=6)[1:].tolist()
            accuracy = (
                np.mean(
                    [(guesses[ids == k] == labels[ids == k]).mean() for k in ordered]
                )
                * 100
            )
            ref = published[name][method]
            if (
                ref["hits"] != hits
                or abs(ref["mean_person_accuracy_pct"] - accuracy) > 5.01e-7
            ):
                raise ValueError(f"Independent audit differs for {name} / {method}")
    print("Independent refit matched 30 activity counts and six participant means.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
