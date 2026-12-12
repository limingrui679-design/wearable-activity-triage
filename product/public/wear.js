// UCI HAR prerecorded sensor acquisition. Attribution and changes in wear-credits.txt.
import data from "./wear-data.js";

export const labels = Object.freeze([
  "Walking",
  "Upstairs",
  "Downstairs",
  "Sitting",
  "Standing",
  "Lying down",
]);
export const batches = Object.freeze(
  data.batches.map(({ id, name, description, ids }) => ({ id, name, description, n: ids.length })),
);
export const source = Object.freeze({
  ...data.credits,
  repository:
    "https://github.com/limingrui679-design/wearable-activity-triage/tree/" + data.credits.commit,
  uci: "https://doi.org/10.24432/C54S4K",
  motion: "https://doi.org/10.1145/3302505.3310068",
  attribution: "wear-credits.txt",
  sampleRate: 50,
  samples: 128,
  duration: 2.56,
  overlap: 0.5,
  axes: ["X", "Y", "Z"],
  accUnits: "g",
  gyroUnits: "rad/s",
  trainWindows: 7352,
  trainPeople: 21,
  testWindows: 2947,
  testPeople: 9,
  traceWindows: Object.keys(data.traces).length,
  note: "Recorded smartphone windows. A call reveals a prerecorded gyroscope stream. Model probabilities have no separate calibration fit.",
});
const sum = (x) => x.reduce((a, b) => a + b, 0);
const average = (x) => sum(x) / x.length;
const norm2 = (x) => sum(x.map((v) => v * v));
const powerTable = Array.from({ length: 20 }, (_, i) => {
  const w = (2 * Math.PI * (i + 1)) / 128;
  return Array.from({ length: 128 }, (_, k) => [Math.cos(w * k), Math.sin(w * k)]);
});
function quartile(sorted, p) {
  const i = (sorted.length - 1) * p,
    k = Math.floor(i);
  return sorted[k] + (sorted[k + 1] - sorted[k]) * (i - k);
}

// Recreate the same fourteen 50 Hz features per sensor as activity.prepare.
// Parseval's identity gives total centered power with no full FFT dependency.
export function features(axes) {
  if (
    !Array.isArray(axes) ||
    axes.length !== 3 ||
    !Array.from(axes).every(
      (x) => Array.isArray(x) && x.length === 128 && Array.from(x).every(Number.isFinite),
    )
  )
    throw new RangeError("Expected three axes of 128 finite samples each.");
  const means = axes.map(average);
  const centered = axes.map((a) => {
    const avg = average(a.map((v) => v - a[0]));
    return a.map((v) => v - a[0] - avg);
  });
  const sd = centered.map((a) => Math.sqrt(norm2(a) / 128));
  const mag = axes[0].map((_, t) => Math.sqrt(axes[0][t] ** 2 + axes[1][t] ** 2 + axes[2][t] ** 2));
  const magMean = average(mag),
    ordered = mag.slice().sort((a, b) => a - b);
  let diff = 0,
    cross = 0,
    left = 0,
    right = 0;
  for (let j = 0; j < 3; j++) {
    for (let t = 1; t < 128; t++) diff += ((axes[j][t] - axes[j][t - 1]) * 50) ** 2;
    for (let t = 0; t < 112; t++) {
      const x = centered[j][t],
        y = centered[j][t + 16];
      cross += x * y;
      left += x * x;
      right += y * y;
    }
  }
  const power = sum(centered.map(norm2)),
    bands = [0, 0];
  for (let k = 2; k <= 20; k++) {
    const basis = powerTable[k - 1];
    for (const a of centered) {
      let re = 0,
        im = 0;
      for (let t = 0; t < 128; t++) {
        re += a[t] * basis[t][0];
        im += a[t] * basis[t][1];
      }
      bands[k <= 7 ? 0 : 1] += 2 * (re * re + im * im);
    }
  }
  return [
    ...means,
    ...sd,
    Math.sqrt(norm2(mag) / 128),
    Math.sqrt(norm2(mag.map((x) => x - magMean)) / 128),
    quartile(ordered, 0.75) - quartile(ordered, 0.25),
    Math.sqrt(diff / 127),
    Math.sqrt(power / 128),
    left * right ? cross / Math.sqrt(left * right) : 0,
    ...bands.map((x) => (power ? x / (128 * power) : 0)),
  ].map((x) => Number(x.toPrecision(7)));
}

function classify(model, values) {
  const z = values.map((v, i) => (v - model.center[i]) / model.scale[i]);
  const logits = model.coef.map((row, i) => model.intercept[i] + sum(row.map((w, j) => w * z[j])));
  const maximum = Math.max(...logits),
    exp = logits.map((x) => Math.exp(x - maximum)),
    denom = sum(exp);
  const probs = exp.map((x) => x / denom),
    ordered = probs.slice().sort((a, b) => b - a);
  const label = probs.indexOf(ordered[0]),
    margin = Math.round((ordered[0] - ordered[1]) * 1e6);
  return { label, probs, margin };
}
const initialScores = new Map(),
  fusedScores = new Map();
function acceleration(id) {
  if (!initialScores.has(id)) {
    const x = features(data.traces[id].acc),
      result = classify(data.acc, x);
    const band = data.edges.filter((c) => result.margin > c).length;
    initialScores.set(id, { ...result, x, gain: data.gains[band][result.label] });
  }
  return initialScores.get(id);
}
function fusion(id) {
  if (!fusedScores.has(id)) {
    const x = [...acceleration(id).x, ...features(data.traces[id].gyro)];
    fusedScores.set(id, classify(data.fused, x));
  }
  return fusedScores.get(id);
}

const fresh = () => ({
  n: 0,
  calls: 0,
  correct: 0,
  fixed: 0,
  introduced: 0,
  accuracy: null,
  selected: [],
});
function count(s, index, truth, initial, prediction, acquired) {
  s.n++;
  s.correct += Number(truth === prediction);
  if (acquired) {
    s.calls++;
    if (index !== null) s.selected.push(index);
    s.fixed += Number(truth !== initial && truth === prediction);
    s.introduced += Number(truth === initial && truth !== prediction);
  }
  s.accuracy = s.correct / s.n;
}
function run(batch, budget, selected, decided) {
  if (!Number.isInteger(batch) || !batches[batch]) throw new RangeError("Unknown batch.");
  const { ids } = data.batches[batch],
    n = ids.length;
  if (!Number.isInteger(budget) || budget < 0 || budget > n)
    throw new RangeError("Invalid sensor budget.");
  if (
    !Array.isArray(selected) ||
    selected.length > budget ||
    new Set(selected).size !== selected.length ||
    !Array.from(selected).every((i) => Number.isInteger(i) && i >= 0 && i < n)
  )
    throw new RangeError("Invalid or over-budget selection.");
  const complete = decided === n,
    used = selected.length;
  const acc = ids.map(acceleration),
    order = ids.map((_, i) => i);
  const byMargin = (i, j) => acc[i].margin - acc[j].margin || ids[i] - ids[j];
  const learnedOrder = order.slice().sort((i, j) => acc[j].gain - acc[i].gain || byMargin(i, j));
  const marginOrder = order.slice().sort(byMargin);
  const manual = fresh(),
    baseline = fresh(),
    learned = fresh(),
    margin = fresh(),
    full = fresh();
  const rows = ids.map((id, index) => {
    const t = data.traces[id],
      a = acc[index],
      bought = selected.includes(index);
    const known = index < decided,
      b = bought || complete ? fusion(id) : null;
    const prediction = bought ? b.label : a.label;
    const rank = learnedOrder.indexOf(index) + 1,
      marginRank = marginOrder.indexOf(index) + 1;
    const actual = known ? t.truth - 1 : null;
    if (known) {
      count(manual, index, actual, a.label, prediction, bought);
      count(baseline, index, actual, a.label, a.label, false);
    }
    if (complete) {
      count(learned, index, actual, a.label, rank <= used ? b.label : a.label, rank <= used);
      count(
        margin,
        index,
        actual,
        a.label,
        marginRank <= used ? b.label : a.label,
        marginRank <= used,
      );
      count(full, index, actual, a.label, b.label, true);
    }
    return {
      index,
      id,
      acc: t.acc.map((axis) => axis.slice()),
      gyro: b ? t.gyro.map((axis) => axis.slice()) : null,
      initial: labels[a.label],
      prediction: labels[prediction],
      truth: known ? labels[actual] : null,
      probabilities: a.probs.slice(),
      fused: b ? labels[b.label] : null,
      fusedProbabilities: b ? b.probs.slice() : null,
      margin: a.margin / 1e6,
      gain: a.gain,
      rank,
      marginRank,
      selected: bought,
      decided: known,
      correct: known ? prediction === actual : null,
      delta: known ? Number(prediction === actual) - Number(a.label === actual) : null,
      effect: known && b ? Number(b.label === actual) - Number(a.label === actual) : null,
    };
  });
  return {
    batch,
    budget,
    n,
    used,
    remaining: budget - used,
    decided,
    complete,
    rows,
    current: complete ? null : rows[decided],
    manual,
    baseline,
    learned,
    margin,
    full,
    learnedOrder,
    marginOrder,
  };
}
export function replay({ batch = 0, budget = 3, choices = [] } = {}) {
  if (
    !Array.isArray(choices) ||
    choices.length > 12 ||
    !Array.from(choices).every((v) => typeof v === "boolean")
  )
    throw new RangeError("Use up to twelve boolean choices.");
  return run(
    batch,
    budget,
    choices.flatMap((v, i) => (v ? [i] : [])),
    choices.length,
  );
}
export function trial({ batch = 0, budget = 3, selected = [], reveal = false } = {}) {
  if (typeof reveal !== "boolean") throw new RangeError("Expected a boolean reveal option.");
  return run(batch, budget, selected, reveal ? 12 : 0);
}

// The training rule sets a score cutoff, so the test share may exceed the training percentage.
// Match the number of calls separately within each held-out participant.
export function panel(budget) {
  if (!Number.isInteger(budget) || budget < 0 || budget > 100)
    throw new RangeError("Use a whole percentage between 0 and 100.");
  const learned = fresh(),
    margin = fresh(),
    participants = [];
  const confusion = () => Array.from({ length: 6 }, () => Array(6).fill(0));
  learned.confusion = confusion();
  margin.confusion = confusion();
  for (const group of data.study) {
    const n = group.filter((r) => r[4] <= budget).length;
    const matched = new Set(
      group
        .map((_, i) => i)
        .sort((i, j) => group[i][2] - group[j][2] || i - j)
        .slice(0, n),
    );
    const a = fresh(),
      b = fresh();
    for (const [index, [truth, initial, , second, first]] of group.entries()) {
      for (const [global, local, bought] of [
        [learned, a, first <= budget],
        [margin, b, matched.has(index)],
      ]) {
        const output = bought ? second : initial;
        count(global, null, truth, initial, output, bought);
        count(local, null, truth, initial, output, bought);
        global.confusion[truth - 1][output - 1]++;
      }
    }
    participants.push({ n: group.length, calls: n, learned: a, margin: b });
  }
  learned.macro = average(participants.map((v) => v.learned.accuracy));
  margin.macro = average(participants.map((v) => v.margin.accuracy));
  return {
    budget,
    n: learned.n,
    calls: learned.calls,
    learned,
    margin,
    participants,
    delta: learned.correct - margin.correct,
  };
}
export const study = [0, 5, 10, 20, 40, 100].map(panel);

function transferPanel(groups) {
  const methods = ["majority", "axes", "invariant"];
  const activities = labels.slice(0, 5).map((label, i) => {
    const result = { label, n: sum(groups.map((rows) => rows[i][0])) };
    methods.forEach((name, j) => {
      result[name] = sum(groups.map((rows) => rows[i][j + 1]));
    });
    return result;
  });
  const participants = groups.map((rows) => {
    const result = { n: sum(rows.map((r) => r[0])) };
    methods.forEach((name, j) => {
      result[name] = sum(rows.map((r) => r[j + 1])) / result.n;
    });
    return result;
  });
  const info = {
    people: groups.length,
    n: sum(activities.map((r) => r.n)),
    activities,
    participants,
  };
  methods.forEach((name) => {
    info[name] = average(participants.map((r) => r[name]));
  });
  return info;
}
export const transfer = {
  UCI: transferPanel(data.transfer.UCI),
  MotionSense: transferPanel(data.transfer.MotionSense),
};
