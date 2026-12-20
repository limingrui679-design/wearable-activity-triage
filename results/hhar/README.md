# Choosing a replacement handset

[Try six timing settings](https://wearable-triage.limingrui2.chatgpt.site/phones.html) · [Download the rule comparison](../../product/public/phone-rules.csv) · [Source and attribution](../../data/README.md#eight-phones-carried-together)

One Galaxy S3 mini produced 158 predictions across 5,038 eligible 2.56-second windows. Its partner produced 3,884. With orientation-invariant features, the sparse unit scored 57.19% on returned windows and 1.87% over all opportunities after balancing activities within people. Restricting the analysis to windows usable by every handset would retain only 58 of 5,038. That filter changes the question substantially.

## What can be learned before switching?

Four pairs of physical phones were carried together. Choose one phone from each pair, then replace all four with their partners. This gives 16 possible starting sets. Keep one person out of the decision. Use four others to estimate historical accuracy and the remaining four to measure the availability of readings on the replacement units. For this last group only arrival times enter the choice. The test person supplies neither historical scores nor timing.

Each row below scores the selected family and classifier on the held-out person using the replacement unit. A missing prediction earns zero. We average 70 ways to divide the eight remaining people, then average over nine held-out people and 16 starting sets. **The 10,080 assignments per row reuse the same nine people.** The recording is concurrent. The swap models a change of handset, with no claim about a later deployment.

| Window shift | Gap limit | Returned only | Old coverage included | Updated coverage | Timing only | Random pair | Best fixed in hindsight |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 60 ms | 27.00% | 23.79% | 36.91% | 36.80% | 31.44% | 38.62% |
| **0** | **100 ms** | **25.50%** | **32.78%** | **39.21%** | **42.05%** | **34.05%** | **42.05%** |
| 0 | 200 ms | 25.62% | 36.88% | 41.09% | 43.33% | 34.69% | 44.07% |
| 1.28 s | 60 ms | 27.10% | 23.41% | 36.90% | 36.57% | 31.43% | 38.40% |
| 1.28 s | 100 ms | 25.61% | 33.10% | 39.15% | 41.83% | 34.06% | 41.83% |
| 1.28 s | 200 ms | 25.69% | 36.91% | 41.12% | 43.15% | 34.71% | 44.18% |

* **Returned only** selects the highest historical accuracy conditional on an output. **Old coverage included** instead counts misses when ranking the same eight options.
* **Updated coverage** multiplies conditional accuracy by the fraction of windows with usable timing for the replacement phone. **Timing only** picks the most available family and always uses the invariant classifier. Both use timing from the four separate participants, including periods outside the scored activities. For each of them we count bins with arrivals on at least two replacement units and average the resulting shares equally over people.
* **Random pair** takes the exact mean over all eight options. The invariant-only random family scored 35.89% in the primary setting. **Best fixed** uses the test scores to describe the strongest constant option in hindsight. It cannot be selected prospectively from these scores. Ties in the decision rules take the first maximum in the family order below, with all features before invariant features.

### Where a simple rule wins

At 100 ms without a shift, updating coverage changed 4,814 decisions. Scores rose in 3,468 and fell in 1,346. The average change was +6.43 percentage points, ranging from +3.12 to +9.57 across held-out people and positive for 15 of 16 starting sets. Across the six overlapping grids the average change ranged from +4.21 to +13.49 points.

The timing-only rule scored higher at 100 ms. It always chose the Galaxy S+ with invariant features, exactly matching that fixed choice. The best fixed option changed to Nexus 4 with invariant features at 60 ms and Galaxy S+ with all features at 200 ms. The results make a case for checking continuity on the actual units and comparing with a constant rule before fitting a selector. Arrival timing can reflect buffering, logging, or collection gaps, so it cannot establish a hardware defect or a general ranking of brands.

### Separate comparison without new timing data

Using all eight remaining people for historical estimates yields 144 decisions per setting. In the primary setting, selecting by conditional accuracy scored 23.91%, counting misses reached 31.49%, and random choice reached 34.05%. The advantage of counting misses reversed at 60 ms. Keep this test separate from the four-person historical estimates in the table.

## Reconstructing the comparison

1. Fit two standardised L2 logistic regressions on the 5,945 UCI HAR training windows for walking, stairs up, stairs down, sitting and standing. Use 14 acceleration features or the eight invariant ones. Fit scaling on training records only. The models and feature definitions stay fixed for HHAR. A third prediction uses the UCI training majority as a reference.
2. Use HHAR phone accelerometer arrival times in milliseconds. Average readings tied on time and veto conflicting labels. Construct a fixed 2.56 s grid with either zero or 1.28 s offset. For each panel separately, require arrivals on at least two distinct phone families and agreement among all observed labels in that window on one shared activity. Unused handsets cannot veto the panel. Window eligibility precedes any gap filter.
3. Within a phone, bracket 128 sample centres at 10, 30, …, 2,550 ms without extrapolation. Check labels throughout that bracket, enforce the maximum interarrival gap, interpolate each axis linearly and divide by 9.80665 to express acceleration in g. If the bracket fails, the phone earns no credit for that window. Arrival times approximate alignment across phones and can differ from physical sampling times.
4. For each person and activity divide the number correct and number returned separately by the number eligible. Average the five fractions equally within each person, then average over people. Conditional accuracy divides the weighted correct fraction by the weighted returned fraction. This explains why dividing raw counts from the device table will give a different answer.
5. [activity.csv](activity.csv) gives raw counts on the all-eight grid. [summary.json](summary.json) includes simultaneous results for each same-model pair under invariant features and the separate [eight-person selection](held-out.csv). [screen.csv](screen.csv) retains outcomes and selection counts for every combination of setting, starting set and test person. [screen.json](screen.json) records all eight fixed choices and the mean change for each person and starting set.

Panel numbers 0 through 15 select units using bits from low to high in Nexus 4, S3, S3 mini, S+ order. A set bit chooses unit 2. Flipping all four bits forms the replacement set. The additional bit at position 16 in the block mask records eligibility for the all-device comparison. Window identifiers are relative to each participant and grid. The timing table uses a separate index, with no activity labels. Zero marks no arrival and 201 marks an unbracketed window or gap over 200 ms.

## Verification

Run from the repository root after installing the pinned requirements. The first two commands regenerate predictions and decisions in memory and compare them to the checked-in files. The third refits with a separate SciPy implementation and recomputes activity counts, swaps and person splits. The last checks the browser data and CSV against the results.

```sh
python -B -m activity.phone_pairs
python -B -m activity.phone_screen
python -B tools/phone_choices.py
python -B tools/phone_view.py
```

The optional raw path needs pandas 2.2.3 and space for the archive and the extracted accelerometer file. Use the [UCI download](https://archive.ics.uci.edu/static/public/344/heterogeneity+activity+recognition.zip) as `hhar.zip`. Run `python -B -m activity.phone_source hhar.zip` and `python -B tools/phone_raw_audit.py hhar.zip`. The second implementation rechecks timing, eligibility and features using independent grouping, interpolation and a two-sided Fourier transform. To intentionally regenerate the released files, use `--write` on the source, analysis and view commands in order, then refresh the product checksums and run the full test suite.
