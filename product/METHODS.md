# Sensor acquisition engine

Serve only the files in `public/`. Keep `wear-credits.txt` with the modules and link to it from the visible study credits. The two ES modules run without any server or package dependencies.

```js
import {batches, labels, replay, trial, panel, study, transfer, source} from './wear.js'
const next = replay({batch:0, budget:3, choices:[true,false]})
const audit = trial({batch:0, budget:3, selected:[0,1,2], reveal:true})
const original = panel(20)
```

## Manual replay

Six batches each contain twelve real UCI test windows. `batches` identifies their selection rules. The first batch deliberately includes examples where acquiring the gyroscope helps or hurts. Three batches illustrate small acceleration margins. Two are deterministic hash samples from the remaining windows. The examples are for demonstration. Use `study` for the complete six-class test panel.

`replay` processes one boolean per window in order. A true choice spends one call to use the recorded gyroscope. A false choice retains the acceleration prediction. `budget` is an integer count from 0 to 12. A decision reveals that window's true activity. `trial` instead accepts a set of zero-based positions in `selected`. Only purchased windows reveal gyroscope signals before scoring. Preserve purchases until reset to enforce the budget in the interface. `reveal:true` scores the entire batch and opens both sensors for audit. These visibility rules are pedagogical. Anyone can inspect public source data.

- `rows` and `current` expose the local zero-based `index`, original one-based test `id`, sensor arrays, predictions, probabilities, uncertainty margin and gain rank. `acc` and `gyro` use three arrays in x, y, z order, each with 128 samples at 50 Hz. Acceleration is in g, including gravity. Angular velocity is in rad/s. A window lasts 2.56 seconds. A batch combines windows from different recordings. Its traces do not form a continuous recording.
- `initial` and `probabilities` come from the acceleration classifier. `fused` and `fusedProbabilities` use both sensors. `labels` maps the six probabilities in order. These are logistic model probabilities with no separate calibration fit. `prediction` is the result of the user's decision. `margin` subtracts the next-highest probability from the highest. `gain` is the smoothed signed change in correctness learned from cross-fitted training rows. Rankings begin at 1.
- `truth`, `correct` and `delta` are null before a decision. A scored `delta` of +1 means an error repaired, −1 a newly introduced error, and 0 unchanged correctness. `effect` compares fusion against acceleration for that window even if fusion was skipped, once disclosed for final review.
- `manual` and `baseline` count decided windows. `learned`, `margin` and `full` score after the batch completes. Learned and margin rankings use exactly the number of calls the user spent. Their orders follow expected gain then margin, or margin alone, with source row as the final tie breaker. Both are batch comparisons. `full` uses both sensors on every window.
- Each score reports n, calls, correct, fixed, introduced, fraction correct and selected indexes. Unscored accuracy is null. The module rejects malformed choices and budget overruns.

## Original panel and transfer

`study` contains the original training budgets of 0%, 5%, 10%, 20%, 40% and 100%. `panel(k)` accepts any integer percentage. Each test row stores the first integer calibration percentage whose training cutoff includes it. The browser applies this threshold, allocates the comparator's calls within each participant by ascending margin, and counts correct predictions, repairs and new errors. A training cutoff can produce a higher or lower test share. `macro` gives equal weight to each participant. Confusion matrices are indexed by true activity row, predicted activity column.

`transfer.UCI` and `transfer.MotionSense` report a separate five-class, acceleration-only experiment. Top-level `majority`, `axes` and `invariant` are mean accuracy fractions over people. The corresponding fields inside `activities` are counts of correct classifications, with denominators in `n`. The shared-label comparison omits lying and jogging. It changes recording setup, hardware, participants and protocol together. The data do not isolate any one cause of the transfer difference.

## Reproduction and attribution

Use `python3 build.py` with [the research dependencies](https://github.com/limingrui679-design/wearable-activity-triage/blob/09a1c49ae1ae09954050397b18e14302f5834b48/requirements.txt), then `node test.mjs` with Node 22. The source checkout belongs at `.inputs/wearable-activity-triage`. The builder checks the UCI outer and inner archive hashes, all raw split labels and 288,372 derived feature values. It fits both models, verifies archived prediction labels and margins, reproduces the four-model and acquisition tables, and checks the stored MotionSense features against published transfer results. The browser recreates each window's 28 features and logistic probabilities directly from the signals. Tests compare these to the Python predictions, including 864 probabilities over the 72 selected windows. Run `npm test` for the comparison report.

The demo uses selected, filtered [UCI HAR windows](https://doi.org/10.24432/C54S4K), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The public credits retain the authors, transformation notices, [MotionSense](https://doi.org/10.1145/3302505.3310068) attribution and both MIT notices. No names or identifiers for study participants are exported.
