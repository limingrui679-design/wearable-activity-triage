"""Recompute paired MotionSense rotation-rate features while checking window alignment."""

import csv
import gzip
import hashlib
import io
import re
import sys
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np

PIN = "261cb0d60611a049ab38127738e42cc510ed50f4"
SOURCE = f"https://github.com/mmalekzadeh/motion-sense/tree/{PIN}"
URL = f"https://raw.githubusercontent.com/mmalekzadeh/motion-sense/{PIN}/data/A_DeviceMotion_data.zip"
SHA = "bc632abddbb1e92db31daa7b740710bc8f756f90febe385e6f1dc32ff8d92285"
ARCHIVE = Path(__file__).with_name("rotation.csv.gz")
ACTIVITIES = {"wlk": 1, "ups": 2, "dws": 3, "sit": 4, "std": 5}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def rebuild(root, cache):
    sys.path.insert(0, str(root))
    from activity import prepare

    cache.mkdir(exist_ok=True, parents=True)
    path = cache / "motion.zip"
    if not path.is_file():
        with urllib.request.urlopen(URL, timeout=120) as stream:
            source = stream.read()
        require(hashlib.sha256(source).hexdigest() == SHA, "download mismatch")
        path.write_bytes(source)
    require(prepare.digest(path) == SHA, "raw archive checksum mismatch")
    suffixes = prepare.SUFFIXES
    buf = io.StringIO()
    output = csv.writer(buf, lineterminator="\n")
    output.writerow(["person", "activity", "trial", "window", *suffixes[6:]])
    with (
        ZipFile(path) as z,
        gzip.open(root / "data/motionsense-acceleration.csv.gz", "rt") as acc,
    ):
        reference = csv.DictReader(acc)
        tested = 0
        for entry in sorted(z.namelist()):
            match = re.fullmatch(
                r"A_DeviceMotion_data/([a-z]+)_(\d+)/sub_(\d+)\.csv", entry
            )
            if not match or match[1] not in ACTIVITIES:
                continue
            with z.open(entry) as stream:
                header = stream.readline().decode("utf-8-sig").strip().split(",")
                require(
                    header[4:13]
                    == [
                        f"{kind}.{axis}"
                        for kind in ("gravity", "rotationRate", "userAcceleration")
                        for axis in "xyz"
                    ],
                    "unexpected sensor columns",
                )
                rows = np.loadtxt(stream, delimiter=",", usecols=range(4, 13))
            n = len(rows) // prepare.WIDTH
            cuts = rows[: n * prepare.WIDTH].reshape(n, prepare.WIDTH, 9)
            feat_a = prepare.features(cuts[:, :, :3] + cuts[:, :, 6:])
            feat_r = prepare.features(cuts[:, :, 3:6])
            require(np.isfinite(feat_r).all(), "nonfinite gyroscope feature")
            for j, (aa, rr) in enumerate(zip(feat_a, feat_r, strict=True)):
                row = next(reference)
                ids = [int(match[3]), ACTIVITIES[match[1]], int(match[2]), j]
                require(
                    ids
                    == [
                        int(row[name])
                        for name in ("person", "activity", "trial", "window")
                    ],
                    "window alignment failure",
                )
                require(
                    np.allclose(
                        [float(row[name]) for name in suffixes],
                        aa,
                        atol=1e-12,
                        rtol=1e-7,
                    ),
                    "accelerometer cross-check failed",
                )
                # Independent direct RMS check on the raw angular velocity.
                rms = np.linalg.norm(cuts[j, :, 3:6]) / np.sqrt(prepare.WIDTH)
                require(abs(rr[6] - rms) < 1e-10, "gyroscope RMS mismatch")
                output.writerow([*ids, *(format(v, ".7g") for v in rr[6:])])
                tested += 1
        require(
            tested == 9829 and next(reference, None) is None, "unexpected window total"
        )
    print(f"Verified {tested} aligned windows and {tested * 14} acceleration features")
    return buf.getvalue().encode("ascii")
