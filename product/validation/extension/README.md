# What happens to short trials in a one-in-five fusion budget?

The previous [cross-device study](../replication/README.md) selected one fusion call per complete block of five. Here all **9,829** recorded windows contribute to every score, including **624** windows left at the ends of 312 trials. Only group rollover recognized a single standing window out of 2,367. None of the policies resolved the main classification failure.

| Trigger | Trial-end policy | Calls | Calls on residual windows | Correct residual windows | Mean person accuracy | Standing recall |
|---|---|---:|---:|---:|---:|---:|
| Margin | Expire | 1,841 | 0 | 253 | 53.052% | 0 / 2,367 |
| Margin | Roll over | 1,957 | 116 | 256 | 53.037% | 1 / 2,367 |
| Margin | Proportional | 1,957 | 116 | 258 | 53.104% | 0 / 2,367 |
| Learned | Expire | 1,841 | 0 | 253 | 52.940% | 0 / 2,367 |
| Learned | Roll over | 1,957 | 123 | 257 | 53.010% | 1 / 2,367 |
| Learned | Proportional | 1,957 | 116 | 257 | 52.981% | 0 / 2,367 |

## Time and budget

Replay each participant separately. The order of windows inside each trial follows the original recording. During the primary replay, trial IDs increase numerically. File order and descending trial IDs provide sensitivity checks because the archive does not supply absolute times connecting sessions.

Each window earns one fifth of a call. Calls evaluate a fused classifier on buffered signals. At each complete group of five, select one buffered window with the learned rule or a low-margin trigger. The other windows retain acceleration predictions.

- **Expire.** Drop the unused credit at the end of each trial. The residual windows still receive acceleration predictions. This exactly reproduces the earlier all-window sensitivity check.
- **Roll over.** Retain up to four unfinished windows and complete the group in the same participant’s next trial. This can move calls on subsequent complete groups. Outstanding predictions may wait through a session break.
- **Proportional.** Close the buffer at every trial boundary. Retain only fractional credit. If accumulated fractions earn a whole call at that boundary, select one window in the current short tail. For a tail of length m, the learned rule uses the last m decision stages. The margin rule takes the first qualifying window or the last available one. Both approaches use the already observed buffer and never borrow against future windows.

The latter two policies use the same floor of 20% of each person’s total windows. The script checks the budget after each arrival and trial settlement, and also scores exact uniform assignment within the same eligible groups. Unused credit at the end of a person’s data expires. Expiration spends 116 fewer calls, so the cleanest equal-budget contrast is proportional versus rollover.

## What changes

For the margin trigger, proportional allocation repaired six errors on the original tails and introduced one. Rollover gained three correct tail windows but lost five elsewhere. The equal-budget accuracy difference was +0.067 percentage points for proportional allocation, with a 95% paired participant-bootstrap interval of −0.096 to +0.261. Reversing trial IDs also reversed the advantage. The learned rule's difference was −0.029 points (−0.229 to +0.193). Neither comparison establishes a robust ranking. The 92 standing windows in the tails are included in the per-class check.

## Reproduce

Run in the wearable-activity-triage repository with the pinned requirements. The offline command checks SHA-256 digests of both feature releases, the prior source and output. It retrains the two classifiers and decision policies on 21 UCI training participants, verifies the learned thresholds and stopping states, then scores all 24 external participants. The 20,000 paired bootstrap draws resample whole people. Intervals condition on the trained models. A replay of buffered signals cannot measure battery consumption.

```sh
python3 -B product/validation/extension/experiment.py --root . --check
```

Data come from [UCI HAR](https://doi.org/10.24432/C54S4K) by Reyes-Ortiz, Anguita, Ghio, Oneto and Parra and [MotionSense](https://github.com/mmalekzadeh/motion-sense/tree/261cb0d60611a049ab38127738e42cc510ed50f4) by Malekzadeh, Clegg, Cavallaro and Haddadi. See the [source reconstruction](../replication/README.md) and [MIT notice](../replication/MotionSense-LICENSE.txt). This extension distributes aggregate comparisons only.
