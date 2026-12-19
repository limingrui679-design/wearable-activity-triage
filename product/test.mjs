import "./check-comparison.mjs";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  features,
  panel,
  study,
  transfer,
  trial,
  replay,
  batches,
  labels,
  source,
} from "./public/wear.js";
import data from "./public/wear-data.js";

const root = new URL("../", import.meta.url);
assert.deepEqual(readFileSync("public/training.json"), readFileSync("validation/adaptation/results.json"));
const read = (p) => readFileSync(new URL(p, root), "utf8");
const csv = (p) => {
  const [head, ...rows] = read(p).trim().split(/\r?\n/);
  return rows.map((r) => Object.fromEntries(r.split(",").map((v, i) => [head.split(",")[i], v])));
};
const ref = JSON.parse(readFileSync(new URL("./probability-checks.json", import.meta.url)));
const near = (a, b, e = 1e-10) => assert.ok(Math.abs(a - b) < e, `${a} differs from ${b}`);
const sum = (v) => v.reduce((s, x) => s + x, 0);
const known = new Set();
let maxDiff = 0,
  comparisons = 0,
  scoreChecks = 0;
for (const { id: batch, n } of batches) {
  assert.equal(n, 12);
  const r = trial({ batch, reveal: true });
  for (const row of r.rows) {
    const v = ref[row.id];
    assert.ok(!known.has(row.id));
    known.add(row.id);
    const x = [...features(row.acc), ...features(row.gyro)];
    x.forEach((value, i) => near(value, v.features[i], 1e-9));
    near(row.gain, v.gain);
    for (const [model, values, pred] of [
      ["probabilities", row.probabilities, row.initial],
      ["fused", row.fusedProbabilities, row.fused],
    ]) {
      values.forEach((value, i) => {
        near(value, v[model][i], 1e-8);
        maxDiff = Math.max(maxDiff, Math.abs(value - v[model][i]));
        comparisons++;
      });
      near(sum(values), 1);
      assert.equal(labels[values.indexOf(Math.max(...values))], pred);
    }
    const probs = row.probabilities.slice().sort((a, b) => b - a);
    near(row.margin, probs[0] - probs[1], 5.00001e-7);
    assert.equal(row.effect, Number(row.truth === row.fused) - Number(row.truth === row.initial));
  }
  const start = replay({ batch });
  assert.equal(start.manual.n, 0);
  assert.equal(start.current.truth, null);
  assert.ok(start.rows.every((v) => !v.gyro && !v.fused && !v.truth && !v.fusedProbabilities));
  for (let budget = 0; budget <= n; budget++) {
    const choices = Array.from({ length: n }, (_, i) => i < budget);
    const order = Array.from({ length: budget }, (_, i) => i);
    const result = replay({ batch, budget, choices });
    assert.deepEqual(result, trial({ batch, budget, selected: order, reveal: true }));
    assert.equal(result.used, budget);
    assert.equal(result.remaining, 0);
    for (const p of [result.manual, result.learned, result.margin, result.full, result.baseline]) {
      const expected = trial({ batch, budget: 12, selected: p.selected, reveal: true }).manual;
      assert.equal(expected.correct, p.correct);
      assert.equal(expected.fixed, p.fixed);
      assert.equal(expected.introduced, p.introduced);
      near(expected.accuracy, p.accuracy);
      assert.equal(p.correct, result.baseline.correct + p.fixed - p.introduced);
      scoreChecks++;
    }
    assert.equal(result.margin.calls, budget);
    assert.equal(result.learned.calls, budget);
    const pending = replay({ batch, budget, choices: choices.slice(0, 6) });
    for (const row of pending.rows) {
      assert.equal(row.truth === null, row.index >= 6);
      assert.equal(row.gyro === null, !row.selected);
      assert.equal(row.fused === null, !row.selected);
    }
  }
}
assert.equal(known.size, source.traceWindows);
const tables = csv("results/acquisition.csv");
for (const row of tables) {
  const p = study.find((v) => v.budget === +row.training_budget);
  const q = row.selector === "learned_gain" ? p.learned : p.margin;
  near(q.n, +row.windows);
  near(q.calls, +row.gyro_windows);
  near(q.correct, +row.correct);
  near(q.fixed, +row.errors_fixed);
  near(q.introduced, +row.errors_introduced);
  near(q.accuracy, +row.accuracy, 5.01e-9);
  near(q.macro, +row.participant_macro_accuracy, 5.01e-9);
  near(sum(q.confusion.flat()), p.n);
  near(sum(q.confusion.map((r, i) => r[i])), q.correct);
}
const people = csv("results/acquisition-subject.csv");
for (const row of people) {
  const cohort = people.filter(
    (r) => r.training_budget === row.training_budget && r.selector === row.selector,
  );
  const subject = study.find((p) => p.budget === +row.training_budget).participants[
    cohort.indexOf(row)
  ];
  const q = row.selector === "learned_gain" ? subject.learned : subject.margin;
  near(q.n, +row.windows);
  near(q.correct, +row.correct);
  near(q.fixed, +row.errors_fixed);
  near(q.calls, +row.gyro_windows);
  near(q.introduced, +row.errors_introduced);
  near(q.accuracy, +row.accuracy, 5.01e-9);
}
let lastCalls = 0;
for (let k = 0; k <= 100; k++) {
  const p = panel(k);
  assert.ok(p.calls >= lastCalls && p.learned.calls === p.margin.calls);
  assert.equal(p.n, 2947);
  for (const participant of p.participants)
    assert.equal(participant.learned.calls, participant.margin.calls);
  lastCalls = p.calls;
}
const transferTruth = JSON.parse(read("site/transfer.json"));
for (const [name, cohort] of Object.entries(transfer)) {
  const values = transferTruth.filter((r) => r.cohort === name);
  const allPeople = [...new Set(values.map((r) => r.person))];
  assert.equal(cohort.people, allPeople.length);
  assert.equal(cohort.n, sum(values.map((r) => r.windows)));
  for (const key of ["axes", "invariant", "majority"]) {
    const macro =
      sum(
        allPeople.map((p) => {
          const person = values.filter((r) => r.person === p);
          return sum(person.map((r) => r[key])) / sum(person.map((r) => r.windows));
        }),
      ) / allPeople.length;
    near(cohort[key], macro);
    cohort.activities.forEach((r, i) => {
      const act = values.filter((v) => v.activity === i + 1);
      assert.equal(r[key], sum(act.map((v) => v[key])));
      assert.equal(r.n, sum(act.map((v) => v.windows)));
    });
  }
}
assert.equal(transfer.MotionSense.n, 9829);
const standing = transfer.MotionSense.activities[4];
assert.deepEqual([standing.n, standing.axes, standing.invariant], [2367, 0, 0]);
for (const bad of [
  { batch: -1 },
  { batch: "2" },
  { budget: 13 },
  { budget: -1 },
  { budget: 3, selected: [0, 1, 2, 3] },
  { selected: [2, 2] },
  { selected: ["2"] },
  { selected: [12] },
  { selected: [-1] },
  { reveal: "no" },
]) {
  assert.throws(() => trial(bad), RangeError);
}
for (const bad of [[true, true, true, true], [false, "t"], Array(13).fill(false)])
  assert.throws(() => replay({ choices: bad }), RangeError);
for (const bad of [-1, 5.5, 101, "20"]) assert.throws(() => panel(bad), RangeError);
assert.throws(() => features([[NaN], [], []]), RangeError);
console.log({
  windows: known.size,
  samples: known.size * 3 * 128 * 2,
  comparisons,
  maxDiff,
  scoreChecks,
  budgets: 101,
  checkedAggregateRows: tables.length,
  checkedParticipantRows: people.length,
  transferCells: transferTruth.length,
});
console.log({
  heldout: study.map((v) => [v.budget, v.calls, v.learned.correct, v.margin.correct]),
  external: [transfer.MotionSense.axes, transfer.MotionSense.invariant],
  standing,
});
