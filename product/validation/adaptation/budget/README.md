# Should the next 80 labels come from new people?

**The answer changed with the choice of windows.** Starting with 80 labelled windows from four pocket-phone users, a team can request 80 more from those same people or recruit four others. We tried both choices on every four-person subset of an eight-person pool. Both options preserve the first 80 labels. The same 16 other people supply all 6,539 evaluation windows.

| Rule for drawing 160 training windows | Four people, 40 each | Eight people, 20 each | Change in accuracy | Conditional 95% interval |
|---|---:|---:|---:|---:|
| Sample across recordings, mean of 16 hash orders | 74.91% | 78.98% | +4.07 pp | +1.88 to +6.40 |
| Take the first windows by trial and index | 70.29% | 68.04% | −2.25 pp | −5.62 to +0.91 |

Accuracy weights test participants equally. After averaging over the 16 hash orders, recruitment won for **61 of 70** possible starting panels. Each of the 16 order-specific average changes was positive, ranging from +2.72 to +5.62 percentage points. With the trial-prefix rule, recruitment won for **22 of 70** panels. Its interval includes zero. Pairing the two rules on the same panels and test people gives a 6.32-point difference in the recruitment advantage (interval +2.34 to +10.05).

[All panel results](panels.csv) · [Contrasts and intervals](results.json) · [Reproduction](study.py) · [Independent refit](refit.py) · [Tests](test_budget.py)

## What changed for individual activities?

With the prefix rule, eight people supply only four windows each per activity. Those samples all come from the start of the first available trial for that activity. Walking recall dropped by 22.43 points while downstairs recall rose by 12.77. With the hash orders both improved on average. These data support checking how the windows are collected before spending a fixed label allowance on wider recruitment.

| At 160 windows | Walking | Upstairs | Downstairs | Sitting | Standing |
|---|---:|---:|---:|---:|---:|
| Frozen UCI model, 14 features, zero local labels | 0.00% | 8.27% | 96.63% | 99.51% | 0.00% |
| Frozen UCI model, 8 invariant features, zero local labels | 80.41% | 5.81% | 20.37% | 99.67% | 0.00% |
| Hash orders, four people | 62.87% | 60.94% | 40.23% | 84.04% | 97.91% |
| Hash orders, eight people | 66.78% | 61.47% | 44.69% | 92.45% | 98.06% |
| Trial prefix, four people | 43.01% | 61.03% | 43.89% | 85.76% | 97.12% |
| Trial prefix, eight people | 20.58% | 61.63% | 56.66% | 93.31% | 98.27% |
| Held-out windows | 1,725 | 774 | 653 | 1,824 | 1,563 |

Each activity column divides correct windows by the corresponding held-out total and averages across fits. The 14-feature source model rarely predicted the right walking or standing label, yet its downstairs recall remained well ahead of any local row in this table. A team relying on stair recognition should evaluate that trade-off separately.

## Holding the label count fixed

The original [four-person transfer experiment](../README.md) used all available labels for its local participants. Here we sample the same number of windows per person and activity to separate the effect of recruitment from the amount of labelled data. These are secondary analyses of the same [MotionSense archive](../../../../data/README.md#motionsense-transfer-cohort). Device, placement, protocol and population change together across studies. The test participants have appeared in earlier research on this archive. In this analysis none of their rows enters sampling, fitting or standardisation.

1. Use the earlier SHA-256 ordering of `motion/<person>`. Reserve the first eight people as possible donors and the remaining sixteen for testing. Freeze the two UCI models using 5,945 training windows and score them on the identical held-out panel. They achieve 38.28% mean person accuracy with all features and 51.71% with invariant features.
2. Enumerate the 8 singletons, 28 pairs, 70 subsets of four and one set of eight donors. For each choice and each total of 40, 80 or 160 windows, draw equal numbers from each donor and each of the five recorded activities. A window contains 128 samples at 50 Hz. The budget counts labelled windows in a controlled recording protocol. It excludes recruiting, waiting for an activity and reviewing unlabelled footage.
3. For the first ordering, sort within each donor and activity by the SHA-256 digest of `budget/<person>/<activity>/<trial>/<window>`, using decimal integers. For the second, sort by numeric trial ID and then window number. Trial ID here defines file order, with no assumption about the actual recording date. Use the leading quota in each list. When the allowance doubles, compare each initial panel with **every** twice-as-large panel containing it. Both options retain the exact original windows. At the last expansion all 70 four-person panels expand to the same eight-person set.
4. Fit the same 14-feature standardised multinomial logistic model with C = 1 on that panel alone. Each prediction vector covers all test rows in release order. Keep every result, including regressions. The local model sees only its allocated examples, and UCI supplies separate zero-local-label benchmarks.
5. Repeat the final four-versus-eight comparison with 15 more orderings by inserting `hash_1/` through `hash_15/` immediately after `budget/`. This adds 15 × 71 fits to the initial 2 × 3 × 107 for **1,707 fits**. All hash estimates in the tables give each ordering equal weight. The first two grids also provide comparisons at smaller budgets.

For the first hash order, mean person accuracy was 73.34% at four people and 80 labels. It reached 74.14% after adding windows from the same people and 78.17% after adding people. In the trial-prefix grid the same sequence was 65.47%, 70.29% and 68.04%. The sensitivity analysis above checks how much the initial hash order matters.

## Reading the uncertainty

For each comparison, compute the accuracy difference for each test person and average that difference over the eligible nested panel pairs. For the repeated hash check also average over all 16 orderings. Resample the 16 paired person averages 20,000 times with replacement and report the 2.5th and 97.5th percentiles, using NumPy seed 373. The contrast between selection rules subtracts the prefix difference before resampling. The intervals condition on this donor pool, the selected orderings and the fitted models. The many refits share test observations. They provide sensitivity checks, with 16 independent scoring units at most. The exploratory intervals are pointwise.

## Reproduce the comparisons

From the repository root with the [pinned dependencies](../../../../requirements.txt) installed, run the following or use `make verify`.

```sh
python -B product/validation/adaptation/budget/test_budget.py
python -B product/validation/adaptation/budget/study.py --check
python -B product/validation/adaptation/budget/refit.py
```

In the CSV, bit zero of `donor_mask` represents the first person in the donor ordering. Its population count is the number of donors. The five activity columns contain correct counts. For the hash rows of the first table, filter to budget 160 and orders beginning with `hash`, then average `person_accuracy_pct` within each panel size. The `prediction_sha256` field hashes one unsigned byte per label in held-out CSV order.

The independent check reads both CSV files directly, rebuilds donor masks, fits in a different row order and evaluates a separately implemented penalised softmax loss. L-BFGS alone once changed a near-tied class prediction. The check now follows L-BFGS with analytic Hessian steps and requires the largest absolute score-equation residual below 10⁻⁹ before examining any stored output. It checks the full prediction hash for every local fit, both source benchmarks, all 16 ordering contrasts and four paired intervals. On macOS the main replay prints repeated matrix multiplication warnings once per location with counts. Any nonfinite margins or discrepancies fail verification.
