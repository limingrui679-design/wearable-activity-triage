# Evaluation design

**Decision.** A person wears a waist-mounted phone. A recognition system assigns a daily activity to each sensor window and routes uncertain windows for review. Compare sensor choices at a common review target. The reference activities were recorded during structured study sessions.

1. Preserve UCI HAR's original participant-disjoint training and test split. Use overlapping windows in their original order under each split. Generate all training validation predictions out of fold. Assign sorted training subject identifiers cyclically to three folds and fit all preprocessing on each fitting fold.
2. Use the total acceleration and body angular-velocity window signals. Derive features within one window. Compare the training majority, standardized acceleration centroids, acceleration-only logistic regression, and acceleration plus gyroscope logistic regression. Fix model parameters before examining held-out outcomes.
3. For each logistic model choose its largest observed confidence-margin threshold that retains at least 90% of pooled out-of-fold training windows, keeping all ties. Then refit on all official training subjects and apply that threshold once on the official test subjects.
4. Report test coverage, retained errors, errors among deferred windows, and coverage and error by subject and by activity. Compare always-predict and label-independent hash ordering retaining the same number of test windows. This latter comparator uses the achieved count to equalize the review workload in retrospect.
5. Reproduce the test results and check accounting identities and group separation. Windows overlap by 50%; counts describe windows and results should also be read by participant. A deferred window has a known reference activity in this replay; no reviewer accuracy or downstream health outcome is assumed.

## Conditional use of the second sensor

Before evaluating held-out predictions, specify five gyroscope-feature budgets of 0%, 5%, 10%, 20%, 40%, plus the always-fused 100% reference. Identify the lowest acceleration-only margins on training out-of-fold predictions, keeping whole tie groups within each budget. On test, invoke the fused classifier below or at this frozen cutoff. Compare the resulting corrections and regressions with a label-independent hash ordering that invokes the fused classifier on exactly the same number of test windows. Also sum accuracy gains with each test participant weighted equally. These are model invocations on prerecorded sensors. The data contain no battery measurements.

## Follow-up audit of participant and activity mix

After the primary experiment, freeze all predictions, thresholds, test participants, and budgets. For each participant and each activity predicted by the model making the routing decision, count the windows selected by the rule. Compare the rule with drawing exactly that many windows uniformly within each group. This retrospective comparator has the same workload for each person and predicted activity. Use the exact average over possible draws, including groups where all or no windows are selected.

For review, score the number of known classifier errors sent to review. For second-sensor routing, score net corrections relative to acceleration alone, allowing a second-sensor invocation to introduce an error. Report per-person differences per 100 original windows, the equal-person mean, the numbers of positive, tied and negative differences, and its range after omitting each held-out participant in turn. The omission range describes sensitivity within this test panel. Keep all classifiers and thresholds frozen for these omissions.
