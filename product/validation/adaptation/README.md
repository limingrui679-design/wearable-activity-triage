# Can four labelled participants recover standing recognition?

The [frozen transfer study](../../../TRANSFER.md) missed all 2,367 standing windows after the move from waist to pocket. This follow-up asks what a small local training panel buys. It keeps the original estimates and adds two supervised fits on exactly the same test windows. Each participant contributes **one** held-out prediction per window, with no calibration on that person's data.

| Acceleration features | Training data | Mean accuracy by person | Mean recall across activities | Standing hits | Downstairs hits |
|---|---|---:|---:|---:|---:|
| 8 invariant | UCI only | 52.23% | 42.28% | 0 | 202 |
| 8 invariant | UCI + four local people | 56.01% | 52.82% | 358 | 406 |
| 8 invariant | Four local people | 70.18% | 65.54% | 1,767 | 375 |
| 14 including axes | UCI only | 36.88% | 40.19% | 0 | 958 |
| 14 including axes | UCI + four local people | 69.74% | 64.77% | 2,049 | 395 |
| 14 including axes | Four local people | **76.72%** | **71.20%** | **2,331** | 407 |

The value of retaining axis orientation changed with the training data. With only UCI labels, invariant features led by 15.35 percentage points. With local labels, keeping the axes led by 6.53 points. For the 14-feature model the local fit recovered standing recognition at a cost. It correctly classified 407 of 997 downstairs windows, down from 958. A deployment that depends on stair recognition would need a separate acceptance threshold for that activity.

## Data and comparison

The [UCI HAR source](https://doi.org/10.24432/C54S4K) provides 5,945 windows from the 21 official training participants after removing lying. The [MotionSense release](https://github.com/mmalekzadeh/motion-sense/tree/261cb0d60611a049ab38127738e42cc510ed50f4) supplies 9,829 non-overlapping 128-sample windows from 24 people after removing jogging. Both studies sampled at 50 Hz. The five shared activities have 2,655 walking, 1,190 upstairs, 997 downstairs, 2,620 sitting and 2,367 standing windows on the target phone. See the [feature definitions and attribution](../../../data/README.md).

1. Sort MotionSense participants by the SHA-256 of `motion/<decimal participant ID>`. Divide the ordered list into six groups of four. Test group 1 receives calibration group 2, group 2 receives group 3 and so on, with group 6 receiving group 1. All windows for a person stay together. Each fit sees four local participants at most. Collecting the whole cross-fit required the labelled 24-person archive.
2. Fit multinomial logistic regression with L2 regularisation and C = 1 using the same training-only standardisation and solver as the original study. Compare UCI alone (`source`), UCI and the four local participants with equal weight per training window (`pool`), and the four local participants alone (`local`). Calibration here means refitting the classifier and scaler with labelled examples. Test labels enter scoring only. Neither trial ID nor person ID is a feature.
3. Compute accuracy within each participant and average those 24 fractions equally. Activity recall pools hits within an activity and divides by its window count. Balanced recall averages the five activity recalls. Each method uses acceleration alone. This study measures recognition across cohorts in which device, placement and protocol change together.

## How sensitive is the result to choosing a panel?

[Holding the label count fixed](budget/README.md) separates the number of donors from the amount of data. Its 1,707 local fits reserve 16 people for testing throughout and compare two ways to select windows.

**Exact group reassignment.** Keep the six groups fixed. Enumerate all 265 ways each group can supply calibration once and receive it once without scoring its own fit. The local fit beat both alternatives on mean person accuracy in all 265 assignments for each feature set. The local model ranged from 66.32% to 71.51% with eight features and from 72.72% to 82.20% with fourteen. These ranges describe sensitivity within one partition. Every assignment uses the same 24 people.

**Fixed-panel check.** Train with the first four participants' 1,636 windows, then evaluate the remaining 20 people on 8,193 windows. Draw 20,000 paired bootstrap samples of 20 whole test participants using NumPy seed 731. With 14 features, the local model led the pooled model by 6.43 percentage points (95% percentile interval +0.98 to +13.38). With eight features, the gain was 12.21 points (+6.02 to +18.19). These intervals condition on the first panel and the fitted models. They apply only to this fixed-panel comparison. The cross-fit reuses participants across roles, so its main scores carry no independent-fold interval.

## Verify or download

[Aggregate results and input digests](results.json) · [Analysis](experiment.py) · [Independent fit](audit.py) · [Regression tests](test_adaptation.py)

From the repository root, install the pinned dependencies with Python 3.12 and run the checks. All three run offline on the released feature files. The repository's `make verify` target runs them on every push and pull request.

```sh
python -m pip install -r requirements.txt
python -B product/validation/adaptation/test_adaptation.py
python -B product/validation/adaptation/experiment.py --check
python -B product/validation/adaptation/audit.py
```

The analysis verifies both feature files and compares the two frozen baselines with all 120 participant-by-activity cells in the original release. A separate program reads the CSVs directly, constructs the standardisation and penalised softmax loss, optimises it with SciPy L-BFGS and checks all 30 activity hit counts and six mean accuracies. The regression suite exercises isolation, unique scoring, participant weighting, arithmetic and the assignment count.

To independently reconstruct the inputs from the [UCI archive](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip) and [MotionSense archive](https://raw.githubusercontent.com/mmalekzadeh/motion-sense/261cb0d60611a049ab38127738e42cc510ed50f4/data/A_DeviceMotion_data.zip), use the existing source readers. Both readers verify the archive digest.

```sh
python -m activity.prepare --fetch --raw .cache/uci.zip
HAR_AUDIT_ARCHIVE=.cache/uci.zip python -m unittest discover -s tests -p test_prepare.py
python -m activity.transfer --fetch --archive .cache/motion.zip
```
