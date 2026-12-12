# What does a 20% gyroscope budget mean for each person?

A threshold learned on training windows spent between **8.40% and 44.44%** of each test participant’s windows. Limiting each person to 20% changed the comparison between two ways of allocating those calls.

| Allocation | Calls per rule | Learned correct | Margin correct | Mean paired difference across people | 95% bootstrap interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training cutoff | 646 | 2,636 | 2,637 | −0.0197 pp | −0.2494 to +0.2514 pp |
| Per-person cap | 585 | 2,617 | 2,627 | −0.4060 pp | −1.9129 to +0.7203 pp |

With the cap, the learned rule improved accuracy over acceleration alone for all nine participants. Compared with margin routing it did better for two people, tied for four and did worse for three. The largest individual drop was 5.56 percentage points. Standing accounted for 20 fewer correct classifications across 532 windows. Improvements on other activities offset part of that deficit. Both intervals include zero.

### Reconstruct the routing decisions

The acceleration and fused logistic models supply paired, prerecorded predictions. The script checks the training and test participants are disjoint and matches predictions by split, window, activity and person. It estimates the change in correctness from adding the gyroscope using 7,352 out-of-fold windows from 21 training participants. For each of five acceleration-margin bands and six initial predicted activities, the estimated gain is shrunk toward its band mean with 25 reference windows. Only the initial prediction and margin enter the score.

The original threshold includes entire tied score groups up to the requested training budget. The alternative ranks all windows within each test participant and takes the floor of the budget share times their window count. In both cases the margin comparator gets exactly as many calls for each person, starting with the smallest acceleration margins. The test label only enters scoring. The capped strategy and comparator require a batch of windows.

The script matches counts for all 108 published participant rows before reporting the alternative. The 20% panels show per-person totals sorted by window count and all six activity contrasts. Other budgets are sensitivity checks. The worst observed activity is selected descriptively.

### Uncertainty and limits

A participant contributes one paired accuracy difference regardless of window count. The bootstrap resamples whole participants, retaining paired decisions and overlapping windows. It enumerates all 24,310 multisets of nine draws, weighting each by its multiplicity among 387,420,489 ordered samples. The reported endpoints are weighted percentile estimates. Leave-one-person-out ranges show the effect of removing one test participant without refitting.

The small panel limits generalization. Intervals condition on the archived fitted models and omit training uncertainty. These are simulated acquisition choices on recorded signals. The data provide no direct measurement of battery life or real-time performance.

### Reproduce

Use the standard library in Python 3.9+. Run from this directory with the [pinned wearable checkout](https://github.com/limingrui679-design/wearable-activity-triage/tree/1b6779dbdb14452a98195df10d42af8c5d827d7d). The script verifies SHA-256 on both prediction files and the acquisition table. Drop `--check` to rebuild [results.json](results.json).

```sh
python3 analysis.py --root /path/to/wearable-activity-triage --check
```

Reyes-Ortiz, Anguita, Ghio, Oneto and Parra provided [UCI Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This analysis derives paired routing contrasts from the project’s processed predictions.

### Inspect the published figures

[Open the interactive study](https://wearable-triage.limingrui2.chatgpt.site/?study=against-margin). The target control changes the decision threshold on a fixed comparison. The values in the table and downloaded chart use the same rows. From this directory, run `python3 figures.py --check` to compare computed results with the published panels. Run `node cover.mjs preview.png` with Chrome installed after installing the product’s pinned Playwright dependency to render the social preview. The readout uses the same numeric data as the study. The main experiment retains its own settings when the study closes.
