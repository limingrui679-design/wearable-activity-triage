# Wearable Activity Triage

**[Live Demo · Sensor trial](https://wearable-triage.limingrui2.chatgpt.site/#triage)**  ·  [Source](product/public/)  ·  [Architecture & walkthrough](product/README.md)  ·  [Test runs](https://github.com/limingrui679-design/wearable-activity-triage/actions/workflows/product.yml)

Spend a limited gyroscope budget on recorded movements, then check where a second reading helps or hurts.

**[Which phone would you choose?](https://wearable-triage.limingrui2.chatgpt.site/phones.html)** Nine participants carried eight phones together. On one unit, accuracy fell from 57.19% on returned windows to 1.87% when every eligible window counted. In a separate replacement test, combining historical accuracy with new arrival times raised the score from 32.78% to 39.21%. Timing alone with invariant features reached 42.05%, matching a fixed choice. [Check all six timing settings and the individual results](results/hhar/README.md).

<details>
<summary>Preview on desktop and mobile</summary>

[![Wearable Activity Triage · Sensor trial on desktop](product/screens/desktop.png)](https://wearable-triage.limingrui2.chatgpt.site/#triage)

[Mobile view](product/screens/mobile.png) · [Reproduce these results](product/README.md#verification)

</details>

**When is a second motion sensor worth using?** Replay six activities from waist-mounted smartphones and compare which readings two acquisition rules send to a gyroscope. Twenty-one participants supply training predictions. Nine different people supply the 2,947 test windows.

[**Explore the motion traces and sensor budgets →**](https://limingrui679-design.github.io/wearable-activity-triage/) · [Study design](ACQUISITION.md) · [Data and licence](data/README.md)

![Extra correct windows with learned routing compared with uncertainty routing, for the same number of test calls per participant. Differences for the six budgets are 0, +12, +12, −1, −14 and 0.](results/acquisition.png)

At the 20% training budget both rules used the gyroscope 646 times on the test panel. The learned rule reached **2,636 correct classifications** and the margin comparator reached **2,637**. At the two smaller nonzero budgets, learning when the second sensor helped gained twelve correct classifications each. [Participant results](results/acquisition-subject.csv)

| Explore | Question |
| --- | --- |
| [Transfer to pocket phones](TRANSFER.md) | Which activities still work when the study population and phone position change? |
| [Recognition models](STUDY.md#recognising-the-six-activities) | What changes when gyroscope features are available for every window? |
| [Uncertainty and review](STUDY.md#which-predictions-merit-review) | Which people and activities account for the errors sent for review? |
| [Workload-matched comparisons](STUDY.md#does-the-margin-help-within-the-same-activity-and-person) | Does ranking by uncertainty find more errors within the same person and predicted activity? |
| [Learned sensor acquisition](ACQUISITION.md) | Can a training estimate of repairs and newly introduced errors improve routing at the same workload? |

## External phone validation

On the original nine UCI test participants, average accuracy per person was 81.11% using all features and 82.17% using the rotation-invariant subset. On 9,829 non-overlapping MotionSense windows from 24 people, those figures fell to 36.88% and 52.23%. The frozen majority rule reached 24.12% externally. The two models both missed all 2,367 external standing windows; the invariant features recovered 2,240 of 2,655 walking windows, while identifying fewer downstairs windows (202 rather than 958). Different placements, devices, protocols and populations change together, so this comparison estimates transfer across studies.

[Compare both studies by person and activity](https://limingrui679-design.github.io/wearable-activity-triage/#new-evidence) · [Protocol and calculations](TRANSFER.md)

### How much does a four-person calibration panel change the result?

The frozen models missed every standing window. After refitting the 14-feature model on four labelled pocket-phone participants per fold, it recognised **2,331 of 2,367 standing windows** and averaged **76.72% accuracy per person**. Pooling those labels with the original training set reached 69.74%. The local model also lost 551 correct downstairs predictions relative to the frozen model. Each of the 24 people contributed one held-out result.

[Compare all six models and 265 panel assignments](product/validation/adaptation/README.md) · [Download aggregate results](product/validation/adaptation/results.json) · [Check the independent fit](product/validation/adaptation/audit.py)

### Should the next 80 labels come from new people?

At 160 labelled windows, moving from four to eight donors raised accuracy from **74.91% to 78.98%** when sampling across recordings. Taking windows in trial order reversed the comparison, from **70.29% to 68.04%**. All 1,707 fits scored the same 16 other people. The way a team selects training windows can change which recruitment plan looks better.

[Compare the label budgets and activity trade-offs](product/validation/adaptation/budget/README.md) · [Download panel scores](product/validation/adaptation/budget/panels.csv)

## Reproduce

With Python 3.12, run the following from the repository root.

```sh
python -m pip install -r requirements.txt
make verify PYTHON=python
```

[Raw source and attribution](data/README.md) · [Full study](STUDY.md) · [MIT licence](LICENSE)
