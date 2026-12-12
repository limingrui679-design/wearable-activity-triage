# Wearable Activity Triage

**When should an activity tracker use a second sensor, and which predictions deserve a second look?** This project replays six daily activities recorded with a waist-mounted smartphone. It tests both decisions on nine people who never appear in training. Two windows can share half their sensor readings, so the split follows people throughout training, calibration and testing.

On **2,947 held-out windows**, using acceleration alone classified **2,523** correctly. Calling the dual-sensor classifier on the **611 most uncertain windows selected by a frozen training threshold** increased the total to **2,633**. Selecting the same number of windows by a label-independent hash gave **2,555** correct. Using both sensors on every window gave **2,663** correct. [Sensor budget replay](results/sensor-budget.csv) · [Results by participant](results/sensor-subject.csv)

![Participant-averaged recognition accuracy versus observed use of gyroscope features](results/sensor-budget.png)

## Recognising the six activities

UCI HAR supplies 50 Hz acceleration and angular-velocity signals in 2.56-second windows. The feature pipeline derives 14 measurements per sensor directly from those signals, including changes in motion, lagged correlation and energy in two frequency bands. Eight features per sensor are invariant to rigid rotation of the three axes. Standardisation and model fitting use only the training participants available in each fold. [Data and feature definitions](data/README.md) · [Study protocol](PROTOCOL.md)

| Model | Test accuracy | Accuracy, equal weight per person | Mean recall over six activities |
| --- | ---: | ---: | ---: |
| Majority activity in training | 18.22% | 18.19% | 16.67% |
| Nearest activity centroid, acceleration | 78.35% | 77.89% | 77.42% |
| Logistic regression, acceleration | 85.61% | 84.84% | 85.16% |
| Logistic regression, acceleration and gyroscope | **90.36%** | **89.88%** | **89.98%** |

Each of 21 training participants belongs to one of three validation folds. The confidence margin is the difference between the two highest predicted class probabilities. Both logistic models use the same L2 penalty. The reproducibility check refits the models, recalibrates the thresholds and verifies which individual test windows go to review or use the second sensor. [All validation and test metrics](results/model-summary.csv) · [Training implementation](activity/model.py)

## When does a second sensor help?

The first classifier sees acceleration alone. At a training budget of 20%, its cutoff sent **20.73%** of test windows to the classifier with gyroscope features. The second pass corrected **134** acceleration errors and introduced **24** new ones. At the 40% training budget, it used the second model on **43.06%** of test windows and recognised **2,657 of 2,947** activities correctly, six fewer than always using both sensors. The experiment counts feature invocations on recorded signals. Measuring power consumption would require hardware measurements. [Six budget settings and matched controls](results/sensor-budget.csv) · [Routing rule](activity/cascade.py)

## Which predictions merit review?

A separate experiment starts from the dual-sensor classifier. A cutoff chosen to retain at least 90% of **training out-of-fold** windows automatically retained **2,687 of 2,947** test windows. The other **260** went into a simulated review queue.

| Selection of 260 windows for review | Known classifier errors in queue | Error rate among 2,687 retained windows |
| --- | ---: | ---: |
| Smallest prediction margins under the frozen cutoff | **104** | **6.70%** |
| Hash order, same total review workload | 26 | 9.60% |
| Hash order, same review workload for every participant as the margin rule | 29 | 9.49% |

The 104 are windows where the model disagreed with the recorded activity label. Individual performance varied. For participant 10, the system retained 279 windows and misclassified 69, including 43 sitting/standing swaps. A pooled retained error rate of 6.70% conceals a **24.73%** error rate for this person. Other participants' retained error rates went as low as zero. [Review results](results/policy.csv) · [Participant breakdown](results/subject-policy.csv) · [Activity breakdown](results/activity-policy.csv)

## Does the margin help within the same activity and person?

A follow-up replay gives a comparison rule exactly as many review slots in each **participant and predicted activity** as the margin rule used. For example, if the rule sends five of one person's predicted sitting windows to review, the comparator draws five from those same windows. We compute the average over every possible draw. This accounts for differences in how difficult each participant's activities were and which groups received more attention.

| Decision with a matched workload | Observed result | Matched expected result | Participants above / tied / below expectation |
| --- | ---: | ---: | ---: |
| Dual-sensor review, 260 windows | 104 known errors in queue | 37.35 known errors in queue | 8 / 1 / 0 |
| Conditional second sensor, 20% training budget, 611 windows | 110 net corrections | 44.34 net corrections | 9 / 0 / 0 |

For review, the advantage was **2.30 additional errors found per 100 original windows**, averaging people equally. Omitting each test participant in turn gave a range of **2.08–2.59**. At the 20% sensor budget the corresponding gain was **2.25 net corrections per 100**, with an omission range of **2.05–2.50**. The 5% and 10% budgets each fell below matched expectation for one participant. These ranges describe the nine people in the test panel. [All budgets](results/matched-summary.csv) · [Paired participant results](results/matched-subject.csv) · [Exact quotas and outcome totals](results/matched-cells.csv)

## Reproduce the study

The repository includes the derived features, reference labels and predictions. With Python 3.12, install the pinned libraries and run the checks from the repository root.

```sh
python -m pip install -r requirements.txt
make verify PYTHON=python
```

The checks reconstruct the four models, validate participant boundaries, match test windows to source labels, replay both policies and verify the published results. The data guide explains how to regenerate the feature table from the official archive. To redraw the optional figure, install Matplotlib and run `python tools/plot_budget.py`. [Source reconstruction](data/README.md) · [Window-level test predictions](results/predictions.csv.gz) · [Out-of-fold training predictions](results/validation.csv.gz)

Code is available under the [MIT License](LICENSE). The feature table is derived from *Human Activity Recognition Using Smartphones*, distributed by UCI under CC BY 4.0. [Source and attribution](data/README.md)
