# Smartphone inertial-window features

Reyes-Ortiz, Anguita, Ghio, Oneto and Parra recorded six activities with a waist-mounted smartphone worn by 30 volunteers. UCI distributes their *Human Activity Recognition Using Smartphones* dataset under CC BY 4.0. The source provides filtered 50 Hz signals in 128-sample windows (2.56 seconds) with 50% overlap. This project calculates 28 features from the three total-acceleration and three body-gyroscope channels of each published window. [UCI catalogue](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) · [DOI](https://doi.org/10.24432/C54S4K) · [Original archive](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## File and partition

The first four columns of `features.csv.gz` preserve the original split (`train` or `test`), anonymous participant number (`subject`), one-based row number within the split (`window`) and original integer activity label (`activity`). The six labels, in order, are walking, walking upstairs, walking downstairs, sitting, standing and lying down. Both split and window are needed to recover a source row. The row number represents the sequence within the supplied file, with multiple people and recordings per file.

The official train split has 7,352 windows from 21 people. The test split has 2,947 windows from nine other people. Each person belongs to exactly one split. Neighbouring windows can share 64 samples, so model selection and uncertainty estimation need to respect participant groups. Training inputs are the 28 sensor features; split, participant, window and activity identify or label a row. The project derives all features directly from the six signal files for each partition.

## Feature definitions

Each feature is computed within one window and one sensor. Prefixes `acc_` and `gyro_` refer to total acceleration (g, including gravity) and body angular velocity (rad/s). Let **x** be the three-component signal at one time, **u** the same signal minus its window mean, and **m** its Euclidean length. RMS means the square root of a mean of squares. All standard deviations use divisor 128.

| Suffix | Measurement | Orientation |
| --- | --- | --- |
| `mean_x`, `mean_y`, `mean_z` | Mean of each original device axis | Device axes |
| `sd_x`, `sd_y`, `sd_z` | Standard deviation of each axis | Device axes |
| `mag_rms`, `mag_sd`, `mag_iqr` | RMS, standard deviation, and 75th minus 25th percentile of m (linear quantile interpolation) | Rotation invariant |
| `diff_rms` | RMS length of 50 × consecutive vector differences over 127 steps. Units are g/s for acceleration and rad/s² for angular velocity. | Rotation invariant |
| `motion_rms` | RMS length of the centered three-axis signal **u** | Rotation invariant |
| `lag16_corr` | Sum of inner products between **u** at either end of a 16-sample (0.32-second) lag, divided by the product of the two segment norms | Rotation invariant |
| `band_0p5_3hz`, `band_3_8hz` | Fraction of total non-DC spectral energy between 0.5 and 3 Hz, or between 3 and 8 Hz (lower endpoint included). One-sided rectangular-window DFT of **u** on each axis; sum axis powers, double interior bins, retain the Nyquist bin once. | Rotation invariant |

An exactly constant input has zero centered motion, lag score and band fractions. The norm-based and spectral columns are unchanged by a common orthogonal change of axis coordinates within a window. Orientation features retain posture information from the original mounting.

## Source checks

A separate direct read of the official files matched every published participant number, window number and activity label across all 10,299 windows. A second numerical implementation used Python statistics and the SciPy periodogram to recompute all 28 features for five windows per class per split (60 windows, 1,680 scalar comparisons). All values agreed at the published precision. Run the included independent source test with a copy of the official archive.

```sh
HAR_AUDIT_ARCHIVE=/path/to/uci.zip python -m unittest discover -s tests -p test_prepare.py -v
```

## Reproduce

From the repository root, run the first command to verify the CSV hash, feature order, row sequence, finite values, class counts and participant isolation. The second command downloads the original outer ZIP into a user cache, verifies its pinned SHA-256, extracts the official nested signal archive, regenerates every feature from source and compares against the published table and manifest.

```sh
python -m activity.prepare
python -m activity.prepare --fetch
```

Use `--raw /path/to/uci.zip` for an existing copy of the outer archive. Add `--write --data-dir /path/to/rebuild` to produce a separate feature release. The CSV serializes each feature to seven significant digits. [Archive hashes, participant IDs, per-class counts and derived CSV digest](source.json)

## MotionSense transfer cohort

Malekzadeh, Clegg, Cavallaro and Haddadi, *Mobile Sensor Data Anonymization*, IoTDI 2019, [DOI](https://doi.org/10.1145/3302505.3310068). The [publisher repository](https://github.com/mmalekzadeh/motion-sense/tree/261cb0d60611a049ab38127738e42cc510ed50f4) supplies the iPhone recordings. The [MIT licence](MotionSense-LICENSE.txt) accompanies the derived features. The archive SHA-256 is `bc632abddbb1e92db31daa7b740710bc8f756f90febe385e6f1dc32ff8d92285`. The feature table retains a study subject code, trial, label and window index. Jogging has no corresponding UCI class; UCI lying has no corresponding MotionSense trial.

To check the published features against the raw archive, run `python -m activity.transfer --archive /tmp/motionsense-device.zip --fetch`. The standard verification command refits both UCI models and scores both panels using the archived features.

## Eight phones carried together

Blunck, H., Bhattacharya, S., Prentow, T., Kjærgaard, M., & Dey, A. (2015). [Heterogeneity Activity Recognition](https://doi.org/10.24432/C5689X). UCI Machine Learning Repository. The HHAR data and the derivatives in [hhar/](hhar/) are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Data catalogue](https://archive.ics.uci.edu/dataset/344/heterogeneity+activity+recognition) · [Collection protocol, section 4.1](https://pure.au.dk/ws/files/93103132/sen099_stisenAT3.pdf)

This project uses only the phone accelerometer recordings. The archive contains 13,062,475 such readings from nine people and 71 observed person-unit traces. The first Galaxy S3 has no trace for participant F. Each family has two physical phones. Both remain in the evaluation even if a particular participant has no readings on one of them.

The derived files replace original timestamps with participant-relative indices. We average simultaneous samples, align windows, flag mixed activities, compute per-unit coverage, interpolate and extract 14 signal features. Both grids together contain 59,130 feature vectors. The two grids overlap, so these counts cannot be interpreted as independent observations. [Manifest with archive and file digests](hhar/source.json) · [Window masks, gap rules and commands](../results/hhar/README.md)
