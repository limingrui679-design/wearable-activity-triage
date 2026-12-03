import csv
import gzip
import io
import os
import unittest
from zipfile import ZipFile

import numpy as np

from activity.prepare import DATA, HZ, SUFFIXES, WIDTH, features


class FeatureTests(unittest.TestCase):
    def test_constant_orientation_and_zero_motion(self):
        const = np.repeat(np.array([[[1.1, -0.5, 2.3]]]), WIDTH, axis=1)
        row = dict(zip(SUFFIXES, features(const)[0]))
        self.assertAlmostEqual(row["mean_y"], -0.5)
        self.assertAlmostEqual(row["mag_rms"], np.linalg.norm(const[0, 0]))
        for key in (
            "sd_z",
            "mag_iqr",
            "diff_rms",
            "motion_rms",
            "lag16_corr",
            "band_0p5_3hz",
            "band_3_8hz",
        ):
            self.assertEqual(row[key], 0, key)

    def test_rotations_and_independent_frequency_oracle(self):
        # Two DFT-bin-centred waves with amplitudes 1 and 2 have power shares 1:4.
        t = np.arange(WIDTH)
        x = np.column_stack(
            (
                3 + np.cos(2 * np.pi * 5 * t / WIDTH),
                np.sin(2 * np.pi * 13 * t / WIDTH) * 2,
                np.ones(WIDTH),
            )
        )
        rotation, _ = np.linalg.qr(
            np.array([[2.0, 3.0, 1.0], [4.0, -1.0, 2.0], [1.0, 3.0, 0.0]])
        )
        normal, turned = features(np.stack((x, x @ rotation)))
        np.testing.assert_allclose(normal[6:], turned[6:], atol=1e-10)
        self.assertFalse(np.allclose(normal[:6], turned[:6]))
        self.assertAlmostEqual(normal[-2], 0.2)
        self.assertAlmostEqual(normal[-1], 0.8)
        self.assertAlmostEqual(normal[SUFFIXES.index("motion_rms")], np.sqrt(2.5))
        target = np.sqrt(np.mean([np.dot(y, y) for y in np.diff(x, axis=0)])) * HZ
        self.assertAlmostEqual(normal[SUFFIXES.index("diff_rms")], target)

    def test_rejects_bad_signals(self):
        for x in (np.zeros((2, 127, 3)), np.full((1, 128, 3), np.nan)):
            with self.assertRaises(ValueError):
                features(x)


class ParticipantTests(unittest.TestCase):
    def test_participant_overlap_is_rejected(self):
        from activity.prepare import CLASS, SPLIT_N, check_split

        stats = {
            k: {
                "windows": n,
                "subjects": list(range(1, 22) if k == "train" else range(22, 31)),
                "class_counts": {str(i): 1 for i in CLASS},
            }
            for k, n in SPLIT_N.items()
        }
        check_split(stats)
        stats["test"]["subjects"][0] = stats["train"]["subjects"][0]
        with self.assertRaisesRegex(ValueError, "isolation"):
            check_split(stats)


class DownloadTests(unittest.TestCase):
    def test_incomplete_response_is_retried_before_cache_is_installed(self):
        import hashlib
        import io
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from activity import prepare

        archive = b"complete fixture"
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                prepare, "ARCHIVE_SHA256", hashlib.sha256(archive).hexdigest()
            ),
            patch.object(prepare.shutil, "which", return_value=None),
            patch.object(
                prepare.urllib.request,
                "urlopen",
                side_effect=[io.BytesIO(archive[:3]), io.BytesIO(archive)],
            ) as retrieve,
        ):
            cache = Path(directory) / "source.zip"
            prepare.fetch(cache)
            prepare.fetch(cache)
            self.assertEqual(cache.read_bytes(), archive)
            self.assertEqual(retrieve.call_count, 2)
            self.assertEqual(list(Path(directory).iterdir()), [cache])


def reference_window(axes):
    """Compute one window independently with SciPy's spectrum, distances, and IQR."""
    from scipy.signal import periodogram
    from scipy.spatial.distance import cosine
    from scipy.stats import iqr

    mean = np.average(axes, axis=1)
    magnitude = np.hypot.reduce(axes)
    centered = axes - mean[:, None]
    velocity = 50 * np.hypot.reduce(np.diff(axes, axis=1))
    frequencies, power = periodogram(axes, fs=50, window="boxcar", detrend="constant")
    energy = np.sum(power, axis=0)
    energy[0] = 0
    bands = [
        np.sum(energy[(frequencies >= lo) & (frequencies < hi)]) / sum(energy)
        for lo, hi in [(0.5, 3), (3, 8)]
    ]
    return [
        *mean,
        *np.std(axes, axis=1),
        np.linalg.norm(magnitude) / np.sqrt(128),
        np.std(magnitude),
        iqr(magnitude),
        np.linalg.norm(velocity) / np.sqrt(127),
        np.linalg.norm(centered) / np.sqrt(128),
        1 - cosine(centered[:, :-16].ravel(), centered[:, 16:].ravel()),
        *bands,
    ]


@unittest.skipUnless(
    os.environ.get("HAR_AUDIT_ARCHIVE"),
    "set HAR_AUDIT_ARCHIVE for original signal cross-check",
)
class SourceParityTests(unittest.TestCase):
    def test_independent_table_reconstruction_sample(self):
        with gzip.open(DATA / "features.csv.gz", "rt") as fp:
            rows = list(csv.DictReader(fp))
        with ZipFile(os.environ["HAR_AUDIT_ARCHIVE"]) as outer:
            inner = io.BytesIO(outer.read("UCI HAR Dataset.zip"))
        rng = np.random.default_rng(2657198)
        with ZipFile(inner) as archive:
            for split in ("train", "test"):
                prefix = f"UCI HAR Dataset/{split}/"
                group = [r for r in rows if r["split"] == split]
                ids = np.fromstring(
                    archive.read(prefix + f"subject_{split}.txt").decode(),
                    sep=" ",
                    dtype=int,
                )
                labels = np.fromstring(
                    archive.read(prefix + f"y_{split}.txt").decode(), sep=" ", dtype=int
                )
                np.testing.assert_array_equal([int(r["subject"]) for r in group], ids)
                np.testing.assert_array_equal(
                    [int(r["activity"]) for r in group], labels
                )
                np.testing.assert_array_equal(
                    [int(r["window"]) for r in group], np.arange(1, len(group) + 1)
                )
                indices = [
                    i
                    for cls in range(1, 7)
                    for i in rng.choice(
                        np.flatnonzero(labels == cls), size=5, replace=False
                    )
                ]
                for sensor, series in (("acc", "total_acc"), ("gyro", "body_gyro")):
                    signals = [
                        archive.read(
                            prefix + f"Inertial Signals/{series}_{axis}_{split}.txt"
                        ).splitlines()
                        for axis in "xyz"
                    ]
                    for i in indices:
                        axes = np.array(
                            [
                                np.fromstring(lines[i].decode(), sep=" ")
                                for lines in signals
                            ]
                        )
                        observed = [
                            float(group[i][sensor + "_" + col]) for col in SUFFIXES
                        ]
                        np.testing.assert_allclose(
                            observed, reference_window(axes), rtol=5.1e-7, atol=1e-12
                        )
