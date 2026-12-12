"""Derive browser-ready UCI HAR windows and reproduce fitted logistic models."""

import gzip
import hashlib
import io
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
OUT = BASE / "public"
ROOT = BASE / ".inputs" / "wearable-activity-triage"
PIN = "09a1c49ae1ae09954050397b18e14302f5834b48"
sys.path.insert(0, str(ROOT))
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from activity import acquisition, model, policy, prepare, transfer


def packed(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":"))


def model_export(x, y, test, archived):
    scaler = StandardScaler().fit(x)
    estimator = LogisticRegression(
        C=1.0, penalty="l2", solver="newton-cholesky", max_iter=100, tol=1e-11
    )
    estimator.fit(scaler.transform(x), y)
    probabilities = estimator.predict_proba(scaler.transform(test))
    assert estimator.n_iter_.max() < estimator.max_iter and np.allclose(
        probabilities.sum(axis=1), 1
    )
    for i, p in enumerate(probabilities, start=1):
        assert np.argmax(p) + 1 == archived[i].predicted
        s = sorted(p)
        assert round((s[-1] - s[-2]) * 1_000_000) == archived[i].margin
    return (
        dict(
            center=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            coef=estimator.coef_.tolist(),
            intercept=estimator.intercept_.tolist(),
        ),
        probabilities,
    )


def batches_for(acc):
    selected = set()
    batches = []

    def add(name, description, indices):
        assert len(indices) == 12 and len(set(indices)) == 12 and not set(indices) & selected
        selected.update(indices)
        batches.append(dict(id=len(batches), name=name, description=description, ids=indices))

    def order(seq, seed):
        return sorted(
            seq, key=lambda i: hashlib.sha256(f"har-workbench-v1|{seed}|{i}".encode()).digest()
        )

    add(
        "Mixed motion",
        "Curated across all six activities to show repairs, new errors and unchanged predictions.",
        [1506, 1470, 313, 2359, 1106, 511, 1644, 2445, 856, 303, 1341, 1123],
    )

    def pick(label, desc, condition, key):
        eligible = [i for i, r in acc.items() if i not in selected and condition(r)]
        sample = sorted(eligible, key=key)[:12]
        add(label, desc, order(sample, label))

    pick(
        "Close calls",
        "The smallest top-two acceleration margins among the remaining windows.",
        lambda r: True,
        lambda i: acc[i].margin,
    )
    pick(
        "Stairs and walking",
        "Low-margin walking and stair predictions selected using acceleration alone.",
        lambda r: r.predicted <= 3,
        lambda i: acc[i].margin,
    )
    pick(
        "Still postures",
        "Low-margin sitting and standing predictions selected using acceleration alone.",
        lambda r: r.predicted in (4, 5),
        lambda i: acc[i].margin,
    )
    for k in [1, 2]:
        add(
            f"Blind sample {k}",
            "A fixed hash sample of twelve remaining test windows, selected without labels.",
            order([i for i in acc if i not in selected], str(k))[:12],
        )
    return batches, sorted(selected)


def build():
    assert (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() == PIN
    )
    archive = BASE / "uci.zip"
    source = json.loads((ROOT / "data/source.json").read_text())
    with TemporaryDirectory(dir=BASE) as temporary:
        if not archive.is_file():
            archive = Path(temporary) / "uci.zip"
            prepare.fetch(archive)
        assert prepare.digest(archive) == source["archive_sha256"]
        with ZipFile(archive) as outer:
            raw = outer.read(source["inner_member"])
    assert hashlib.sha256(raw).hexdigest() == source["inner_sha256"]
    table = ROOT / "data/features.csv.gz"
    assert hashlib.sha256(gzip.decompress(table.read_bytes())).hexdigest() == source["csv_sha256"]
    data, accmask = model.read_features(table)
    _, y, x = data["train"]
    subjects, truth, testx = data["test"]
    signals = {}
    with ZipFile(io.BytesIO(raw)) as z:
        for split, (s, l, xc) in data.items():
            original_s, original_l, rawx = prepare.split_features(z, split)
            assert np.array_equal(s, original_s) and np.array_equal(l, original_l)
            rounded = np.array([[float(format(v, ".7g")) for v in row] for row in rawx])
            assert np.array_equal(xc, rounded)
        for name, prefix in prepare.SENSORS.items():
            signals[name] = np.stack(
                [
                    prepare.load_array(z, f"test/Inertial Signals/{prefix}_{a}_test.txt", float)
                    for a in "xyz"
                ],
                axis=1,
            )
    print("UCI archive hashes, labels, splits and all 288372 feature values matched.")
    rawtruth = policy.source_labels(ROOT / "data")
    train, test = (
        policy.read_predictions(ROOT / "results" / file, s, rawtruth[s])
        for file, s in [("validation.csv.gz", "train"), ("predictions.csv.gz", "test")]
    )
    acc, fused = test["acc_logistic"], test["fused_logistic"]
    with threadpool_limits(limits=1):
        am, ap = model_export(x[:, accmask], y, testx[:, accmask], acc)
        fm, fp = model_export(x, y, testx, fused)
        for file, (fields, values) in model.evaluate(data, accmask).items():
            model.check_file(ROOT / "results" / file, fields, values)
    print(
        "Both logistic models refit. All 5894 top labels and margins matched. Four-model validation and test tables matched."
    )
    for name, text in acquisition.reports(train, test).items():
        assert (ROOT / "results" / name).read_text() == text
    rule = acquisition.fit(train["acc_logistic"], train["fused_logistic"])
    scores = [acquisition.rank_key(v, rule) for v in train["acc_logistic"].values()]
    thresholds = [acquisition.cutoff(scores, p) for p in range(101)]
    panel = defaultdict(list)
    for i, r in acc.items():
        key = acquisition.rank_key(r, rule)
        first = next(
            p for p, cut in enumerate(thresholds) if p == 100 or cut is not None and key <= cut
        )
        panel[r.subject].append([r.actual, r.predicted, r.margin, fused[i].predicted, first])
    gains = [[float(rule[1][band, c]) for c in range(1, 7)] for band in range(5)]
    batches, ids = batches_for(acc)
    traces = {}
    oracle = {}
    for i in ids:
        traces[i] = dict(
            acc=signals["acc"][i - 1].tolist(),
            gyro=signals["gyro"][i - 1].tolist(),
            truth=acc[i].actual,
        )
        oracle[i] = dict(
            probabilities=ap[i - 1].tolist(),
            fused=fp[i - 1].tolist(),
            features=testx[i - 1].tolist(),
            gain=-float(acquisition.rank_key(acc[i], rule)[0]),
        )
    transfer_rows = transfer.rows_for_study()
    assert transfer_rows == json.loads((ROOT / "site/transfer.json").read_text())
    transfer_data = {}
    for cohort in ["UCI", "MotionSense"]:
        people = defaultdict(list)
        for row in transfer_rows:
            if row["cohort"] == cohort:
                people[row["person"]].append(
                    [row[k] for k in ("windows", "majority", "axes", "invariant")]
                )
        transfer_data[cohort] = list(people.values())
    print(
        f"Verified {len(transfer_rows)} transfer cells and {len(ids)} six-axis windows. No participant IDs exported."
    )
    audit = dict(
        commit=PIN,
        archive=source["archive_sha256"],
        features=source["csv_sha256"],
        doi=source["doi"],
        archiveUrl=source["archive_url"],
        license=source["license_url"],
        authors=source["authors"],
        motionArchive=transfer.ARCHIVE,
        motionCommit=transfer.PIN,
    )
    payload = dict(
        credits=audit,
        batches=batches,
        traces=traces,
        acc=am,
        fused=fm,
        edges=rule[0],
        gains=gains,
        study=list(panel.values()),
        transfer=transfer_data,
    )
    (OUT / "wear-data.js").write_text(
        "// Adapted UCI HAR windows, CC BY 4.0. See wear-credits.txt for attribution and changes.\nexport default "
        + packed(payload)
        + ";\n"
    )
    (BASE / "probability-checks.json").write_text(packed(oracle) + "\n")
    credit = """Human Activity Recognition Using Smartphones (2013)
Jorge Reyes-Ortiz, Davide Anguita, Alessandro Ghio, Luca Oneto and Xavier Parra
UCI Machine Learning Repository
https://doi.org/10.24432/C54S4K
Creative Commons Attribution 4.0 International
https://creativecommons.org/licenses/by/4.0/

Changes made for this interactive study
The demo extracts 72 of the published 128-sample test windows, preserving three total-acceleration and three body-gyroscope channels. It computes features, activity probabilities and routing comparisons. The full test panel supplies grouped prediction counts and simulator inputs. No participant identifiers are included.

MotionSense
Mohammad Malekzadeh, Richard G. Clegg, Andrea Cavallaro and Hamed Haddadi
Mobile Sensor Data Anonymization, IoTDI 2019
https://doi.org/10.1145/3302505.3310068
https://github.com/mmalekzadeh/motion-sense/tree/261cb0d60611a049ab38127738e42cc510ed50f4
The cross-study comparison uses counts derived from non-overlapping acceleration windows.

"""
    credit += (
        (ROOT / "data/MotionSense-LICENSE.txt").read_text()
        + "\nWearable Activity Triage\nhttps://github.com/limingrui679-design/wearable-activity-triage/tree/"
        + PIN
        + "\n\n"
        + (ROOT / "LICENSE").read_text()
    )
    (OUT / "wear-credits.txt").write_text(credit)


if __name__ == "__main__":
    build()
