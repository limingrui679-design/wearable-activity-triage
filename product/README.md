# Wearable Activity Triage · Interactive edition

[Compare eight phones](https://wearable-triage.limingrui2.chatgpt.site/phones.html) · [Study and raw checks](../results/hhar/README.md)

The handset comparison runs from local files. Open `public/phones.html` to change the gap limit and window alignment, inspect the held-out participants and download the six-setting CSV. Run `python tools/phone_view.py` at the repository root to reconcile both browser exports with the two studies. The original sensor trial retains its own pinned source revisions.

[Sensor trial](https://wearable-triage.limingrui2.chatgpt.site/#triage)  ·  [Test panel](https://wearable-triage.limingrui2.chatgpt.site/#study)  ·  [Across studies](https://wearable-triage.limingrui2.chatgpt.site/#transfer)

Spend a limited gyroscope budget on recorded movements, then check where a second reading helps or hurts.

[![Sensor trial · desktop screenshot](screens/desktop.png)](https://wearable-triage.limingrui2.chatgpt.site/#triage)

## Try it

Spend three extra readings on the mixed-motion batch, then open the test panel. At the 20% training budget the two policies each request 646 readings. The learned rule gets 2,636 windows right, one fewer than the margin rule. Check the activity breakdown before changing the budget.

The handpicked batches illustrate difficult cases. Study-level results use the held-out panel. MotionSense measures a separate transfer setting.

<details>
<summary>Mobile view</summary>

<a href="https://wearable-triage.limingrui2.chatgpt.site/#triage"><img src="screens/mobile.png" alt="Sensor trial on a phone" width="315"></a>

</details>

## Architecture

```mermaid
flowchart TD
  A["Accelerometer and gyroscope windows"] --> B["Select cases for another reading"]
  B --> C["Compare matched sensor budgets"]
  C --> D["Examine per-person and transfer errors"]
  D --> E["Save locally, compare runs or export JSON"]
```

| Component | Responsibility |
| --- | --- |
| [Release manifest](release.json) | Maps each experiment to its research revision and records SHA-256 for every publicly served file. |
| [Engine](public/wear.js) | Runs the calculations used in the experiment. |
| [Screen logic](public/app.js) | Maps input and scenario selections to the results shown on screen. |
| [Browser controls](public/studio.js) | Handles navigation, reset, local run history, comparisons, source links and export. |
| [Interaction tests](exercise.cjs) | Exercises this product’s controls and checks exported values. |

Open the [entry view](https://wearable-triage.limingrui2.chatgpt.site/#triage) and change one setting. Use **Save** to keep a run in this browser, then **Compare** to inspect a second configuration. **Export report** downloads settings, results and research revisions. The header’s **GitHub** link follows the active experiment.

## Verification

Rebuild 864 probabilities from 72 sensor windows, compare the 2,947-window held-out panel at 101 budget settings and check 165 cross-study cells. The participant tables contain 108 reference rows.

[Algorithm checks](test.mjs) · [Technical notes](METHODS.md) · [Browser checks](browser.cjs) · [GitHub Actions](https://github.com/limingrui679-design/wearable-activity-triage/actions/workflows/product.yml)

From the repository root, start the app with the Python standard library. Serve the public directory only.

```sh
python3 -m http.server 8080 --bind 127.0.0.1 --directory product/public
```

Open [the local experiment](http://127.0.0.1:8080/#triage). The static site runs without an application server. For verification use Node.js 22 or later and Chrome in a separate terminal.

```sh
cd product
npm test
npm ci --ignore-scripts --no-audit --no-fund
npm run test:browser
```

`npm test` works offline with the checked-in references. Browser tests launch a temporary loopback server, check five widths from 320 to 1,440 pixels and open each tab in a fresh 414-pixel context. They exercise exports, saved runs and repository links. The [workflow](../.github/workflows/product.yml) runs on pull requests and pushes to `main`. Run `npm run verify:live` after deployment to repeat the browser checks and compare every published file with this snapshot.

## Rebuild the research inputs

The full release is already in [public/](public/). To regenerate research data, run `python3 restore.py` from this directory in a clean working copy. It checks out the revisions below into the ignored `.inputs/` directory, using the local Git object store when possible. Additional repositories or missing revisions require access to GitHub.

- [wearable-activity-triage at `09a1c49a`](https://github.com/limingrui679-design/wearable-activity-triage/tree/09a1c49ae1ae09954050397b18e14302f5834b48)

Install the versions in the research `requirements.txt`. Run `python3 -B build.py` to fetch the UCI archive, verify checksums, refit the sensor models and regenerate the example windows.

Review any regenerated data and reference changes before running `npm run record`. Rerun both local checks before publishing the contents of `public/`. The checksum file identifies the release under test. Updating it does not publish a site.

## How to compare runs

Save a baseline in the relevant view, change one input and open **Compare**. Each saved column shows current minus saved for eligible measurements. Percentages use percentage points. A change in the comparison scope suppresses the arithmetic while retaining both observations. The exported JSON includes the reading guide, the relevant input changes and the signed differences.

- **Which second reading earns its place?** On the same batch, keep the call budget fixed and move a reading to a different window. Reveal both runs. A repair counts only if an earlier error became correct.
- **How many new mistakes offset the repairs?** Save one call rate, then raise it. Compare fixes and errors introduced on the same held-out windows. Also check whether the margin rule is competitive at that budget.
- **Whose accuracy moves?** Read the participant mean alongside the count for a single activity. A new study changes the people and recording conditions. Keep the activity fixed when inspecting that shift.

## Does the second sensor help everyone?

Give each person a 20% gyroscope budget. Both rules spend 585 calls, yet the learned rule gets ten fewer windows right than the simple margin rule. Standing accounts for twenty lost classifications.

[Open the comparison](https://wearable-triage.limingrui2.chatgpt.site/?study=against-margin) · [Data and method](validation/README.md) · [Recomputed results](validation/results.json)

## Which windows merit a second sensor on a new phone?

Across 24 MotionSense participants, a simple trigger scored 53.95% versus 53.83% for learned stopping with one fusion per five windows. Neither policy identified a single standing window.

We trained two classifiers and a stopping rule on 21 UCI participants. Frozen models scored 9,205 paired windows from raw MotionSense phone recordings. Every budgeted rule selected one window per block. Random selection is an exact expectation and hindsight uses all five margins.

This replay prices fusion calls on recorded signals. Battery life was unmeasured. The paired 95% interval for learned stopping versus the trigger includes zero.

[Compare the results](https://wearable-triage.limingrui2.chatgpt.site/?replica=0.0) · [Reproduce the check](validation/replication/README.md) · [Aggregate results](validation/replication/results.json)

## What happens to unused sensor credits at trial boundaries?

On 9,829 windows at 1,957 calls, margin routing reached 53.04% with group rollover and 53.10% with fractional credit. Only rollover recognized any standing windows (1 of 2,367).

Replay all 624 residual windows alongside the original 9,205. At each trial end, expire the unfinished group, carry it into the next trial, or keep fractional credit and spend each earned call within the current trial. Both rules were trained on UCI participants.

Window order is observed within each trial. Numeric trial order between sessions is a replay assumption. Calls use buffered signals and do not measure energy savings.

[Explore all 6 comparisons](https://wearable-triage.limingrui2.chatgpt.site/?test=0.0) · [Run the experiment](validation/extension/README.md) · [Inspect the results](validation/extension/results.json)

Run `python3 product/validation/extension/views.py --check` from the repository root with Python 3.11+ to compare every chart with the checked results. Omit `--check` to rebuild the views.

## Checking the published response

Run `npm run verify:live` in this directory. The browser report records both the source SHA-256 and the SHA-256 received over HTTPS for every file. Local checks always require exact bytes. The hosting service can add a script immediately before the final closing body tag of a live HTML page. The checker verifies both surrounding byte ranges and pins the 1,114-byte script template, allowing only its request identifier and timestamp to vary. A changed template, a shifted insertion or any other difference fails verification.
