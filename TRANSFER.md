# Transferring recognition to a different phone and placement

[Matched device comparison](https://wearable-triage.limingrui2.chatgpt.site/phones.html) · [HHAR methods and results](results/hhar/README.md)

The HHAR experiment holds the person and waist placement in common across eight simultaneously carried phones. It measures both output availability and correctness, and tests handset selection on a held-out person. Its five-activity, person-balanced scores use a different denominator from the MotionSense results below.

Fit on UCI HAR training participants and freeze all choices before evaluating MotionSense. Score the five shared activities (walking, stairs up, stairs down, sitting, standing). Use the same five possible labels for training, internal holdout and external evaluation. Exclude jogging and lying from this common-label experiment. The six-class sensor-budget study is a separate task.

Compare acceleration-only logistic regression using all 14 original features with the same estimator using the eight rotation-invariant features (magnitude, derivatives, correlation and spectral bands). Add a majority-class reference fitted on the same training windows. Standardise from UCI training rows only. MotionSense uses an iPhone in a front pocket, sampled at 50 Hz. Add gravity to user acceleration, form non-overlapping 128-sample windows inside each trial, and keep the original recording axes. Use no external examples to select features or normalise the signals. Report correct counts, recall by activity, and accuracy averaged equally over people for each dataset. Check the external result by person and activity.

## Results

On the original nine UCI test participants, average accuracy per person was 81.11% using all features and 82.17% using the rotation-invariant subset. On 9,829 non-overlapping MotionSense windows from 24 people, those figures fell to 36.88% and 52.23%. The frozen majority rule reached 24.12% externally. The two models both missed all 2,367 external standing windows; the invariant features recovered 2,240 of 2,655 walking windows, while identifying fewer downstairs windows (202 rather than 958). Different placements, devices, protocols and populations change together, so this comparison estimates transfer across studies.

[Compare both studies by person and activity](https://limingrui679-design.github.io/wearable-activity-triage/#new-evidence) · [Window-level source and licence](data/README.md)

## What could local labels add?

The [four-person panel study](product/validation/adaptation/README.md) compares the frozen models above with local and pooled fits. The [fixed label budget experiment](product/validation/adaptation/budget/README.md) reserves the same 16 people for every comparison and asks whether the next 80 labels should come from more donors. The sign of the accuracy difference changes when the team takes windows in trial order. Both follow-ups use supervised local training.
