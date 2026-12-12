# Can scarce fusion calls travel between devices?

With one fusion call per five windows, the simple margin rule reached **53.95%** mean participant accuracy on MotionSense. Learned stopping reached **53.83%**. Their paired difference, learned minus simple, was −0.119 percentage points (95% participant-bootstrap interval −0.263 to +0.027). The learned rule won for three people, tied for 13 and lost for eight. Its deficit persisted when the block start moved by one, two, three or four windows.

The margin trigger corrected 109 acceleration errors and introduced 27. Learned stopping corrected 92 and introduced 21. Both missed all **2,275 standing windows** in the complete blocks. Even fusing every window recovered only one of these. This failure is much larger than the difference between allocation policies.

### Data and separation

- **Source cohort.** The [UCI HAR release](https://doi.org/10.24432/C54S4K) by Reyes-Ortiz, Anguita, Ghio, Oneto and Parra provides the official 21-person training and nine-person test split. Use the project’s [pinned inputs](https://github.com/limingrui679-design/wearable-activity-triage/tree/9bd6d178b45956817e0a772be6ba1534408edd9f/data) and its validated feature extractor. Keep the five activities common to both cohorts. In table order these are walking, ascending stairs, descending stairs, sitting and standing. The training set has 5,945 windows.
- **External cohort.** Malekzadeh, Clegg, Cavallaro and Haddadi, [Mobile Sensor Data Anonymization](https://doi.org/10.1145/3302505.3310068), [MotionSense source and licence](https://github.com/mmalekzadeh/motion-sense/tree/261cb0d60611a049ab38127738e42cc510ed50f4). The [MIT notice](MotionSense-LICENSE.txt) accompanies the derived rotation table. The raw [device motion archive](https://raw.githubusercontent.com/mmalekzadeh/motion-sense/261cb0d60611a049ab38127738e42cc510ed50f4/data/A_DeviceMotion_data.zip) supplies acceleration and angular velocity for the same 24 participants. The rebuild verifies its SHA-256, pairs all 9,829 non-overlapping 128-sample windows by participant, trial and index, checks 137,606 acceleration features against the original release and independently recomputes every angular velocity RMS. The compressed table adds eight rotation features per window. No new measurements were collected from users.
- **Target.** Score full blocks of five within each MotionSense trial and within each UCI test participant in original file order. Each full block gets one fusion call under every budgeted rule. That gives 1,841 calls for 9,205 external windows and 478 calls for 2,390 UCI windows. The raw accelerometer and gyroscope streams are already recorded. A call pays for evaluating the fused classifier. This replay does not measure sensor energy or physical sampling latency.

### Frozen rules

Each sensor contributes eight orientation-invariant summaries, starting at magnitude RMS in the source schema. Using the project’s logistic implementation, standardise on training data and fit acceleration-only and combined predictors. Obtain out-of-fold predictions from three participant-disjoint folds. Fit the rules there and retrain the two classifiers on all training participants. Both cohorts use the frozen rules without threshold changes.

1. **Random expectation.** Evaluate the exact expected score from one uniform position in each block. A second calculation averages all five fixed positions.
2. **Margin trigger.** Use the first acceleration margin at or below the training 20th percentile. If none qualifies, select the fifth window.
3. **Learned stopping.** Form 25 states from predicted activity and confidence quintile. Estimate the gain from fusing now using paired correctness changes. Shrink each estimate towards the overall mean with 25 pseudo-observations. Work backwards from a forced final call, estimating the value of waiting in each state from the later decisions in the training blocks. Take the first state whose estimated immediate gain meets or exceeds the continuation value. A separate sequential implementation verifies every selected position. At evaluation, each decision uses only the current acceleration prediction, its margin and the block position.
4. **Block hindsight.** Select the lowest acceleration margin across the full block. This comparator needs future margins. A separate, label-informed ceiling selects the largest realised gain within each block and checks that no budgeted policy exceeds it for any person.

### Robustness and limits

Average accuracy equally over participants. The paired bootstrap uses 20,000 whole-person resamples, preserving overlapping UCI windows. Intervals condition on the frozen models and extracted features. Results include leave-one-person-out ranges, class recalls, a stride-two UCI check, and all four alternative block offsets on MotionSense. Restoring 624 residual external windows with acceleration alone for the budgeted rules gives 53.05% for the trigger and 52.94% for learned stopping. Training and transfer differ in placement, device, signal processing and study population. The comparison cannot isolate one cause.

### Reproduce

From the wearable repository root use the pinned requirements. The first command refits the classifiers and stopping policy and recomputes all results offline. The second also checks the raw MotionSense archive and regenerates the paired feature table in memory.

```sh
python3 -B product/validation/replication/experiment.py --root . --check
python3 -B product/validation/replication/experiment.py --root . --cache "$(mktemp -d)" --record --check
```
