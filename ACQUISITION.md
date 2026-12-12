# Which readings benefit from a second sensor?

A first-stage classifier can be uncertain even when the gyroscope would change nothing. Estimate the signed value of a second classifier on a training window as the difference between the correctness of its prediction and that of acceleration alone. A fix is +1, a newly introduced error is −1 and an unchanged correctness indicator is 0.

## Design

Use predictions generated out of fold across 21 training people. Divide accelerometer margins into five training-frequency bands and cross them with its six predicted activities. For each cell, smooth its signed gain toward its margin-band mean using 25 reference windows. These settings are fixed before scoring the new rule. A zero-count band uses the global training mean. Rank by decreasing expected gain, breaking ties by increasing uncertainty margin. Freeze the training score cutoff at each of the existing budget settings. Keep exact score ties together and never exceed the requested calibration count. On a test window only its initial prediction and margin enter routing.

Evaluate on the original nine held-out people. The primary comparison uses the 20% training budget. As a diagnostic give margin-only routing exactly as many slots within each test person as the new policy consumed, breaking equal margins by window number. This second comparator can see the batch of initial margins. Count repairs, new errors, actual sensor calls and people with positive/equal/negative net differences. Also publish all six budgets and participant-level results. Results quantify second-model use with prerecorded sensors.
