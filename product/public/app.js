import {
  start,
  $,
  all,
  e,
  f,
  pct,
  delta,
  sum,
  clamp,
  valid,
  num,
  b,
  sel,
  inp,
  seg,
  stats,
  table,
  bar,
  svg,
  chart,
  intro,
  get,
  toast,
  download,
} from "./studio.js";

import { batches, labels, trial, panel, study, transfer, source } from "./wear.js";
const colors = ["#5965ce", "#047765", "#b74829"];
function wave(a) {
  const paths = a
    .map((arr, i) => {
      let mid = 34 + i * 64,
        min = Math.min(...arr),
        max = Math.max(...arr),
        axis = mid + ((min + max) / 2) * 0;
      return `<path d="M23 ${mid}H535" stroke="#d9deeb"/><text x="0" y="${mid + 5}">${"XYZ"[i]}</text><polyline class="signal" pathLength="1000" points="${arr.map((v, k) => [25 + k * 4, mid + 24 - (48 * (v - min)) / (max - min || 1)].join(",")).join(" ")}" fill="none" stroke="${colors[i]}" stroke-width="2.3" stroke-linejoin="round"/><text x="553" y="${mid - 12}" text-anchor="start">${f(max, 2)}</text><text x="553" y="${mid + 20}">${f(min, 2)}</text>`;
    })
    .join("");
  return svg(
    629,
    229,
    paths +
      '<text x="25" y="219">0 s</text><text x="467" y="219">2.56 s</text><path class="sweep" d="M25 6V191" stroke="#9890b9"/>',
    "Three independently scaled sensor channels. Extrema at right.",
  );
}
function pose(l) {
  let i = labels.indexOf(l);
  const d = [
    "M52 30L45 57 29 82M45 57L67 82M34 50L52 34 67 53",
    "M53 30L47 55 25 81M47 55L70 51 74 68M34 48L52 34 63 44 75 30",
    "M50 30L50 55 31 69M50 55L68 63 70 84M30 51L50 33 70 43",
    "M41 30V57H69V82M42 34L51 48H67",
    "M50 31V54L39 82M50 54L61 82M34 54L38 35 50 33 62 35 66 54",
    "M31 58L58 58 87 58M35 58L53 48 61 58",
  ][i];
  let [x, y] = [
    [55, 17],
    [56, 17],
    [50, 17],
    [41, 17],
    [50, 17],
    [17, 58],
  ][i];
  return svg(
    100,
    96,
    `<circle cx="${x}" cy="${y}" r="8" fill="currentColor"/><path d="${d}" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="7"/><path d="${["M16 88H84", "M18 87H51V72H86", "M20 74H52V89H87", "M26 41V64H56M30 65V86", "M21 88H79", "M10 71H92"][i]}" stroke="#b4a8ee" stroke-width="4" fill="none"/>`,
    l,
  );
}
const scoreRows = (r) =>
  table(
    ["Selection", "Calls", "Correct", "Fixed", "New errors"],
    [
      ["Yours", r.manual],
      ["Expected gain", r.learned],
      ["Low margin", r.margin],
      ["Acceleration", r.baseline],
      ["Always both", r.full],
    ].map(([t, y]) => [t, y.calls, y.correct + " / 12", y.fixed, y.introduced]),
  );
function triage(s) {
  const r = trial(s),
    w = r.rows[s.focus],
    has = w.selected,
    p = w.prediction,
    probs = has ? w.fusedProbabilities : w.probabilities,
    conf = [...probs].sort((a, b) => b - a),
    gap = conf[0] - conf[1];
  return {
    html: `<div class="head"><div>${intro("Activity recognition · UCI HAR", "Which motion needs a second sensor?", "Spend a limited number of gyroscope readings on uncertain predictions. Reveal all 12 labels when you’re ready.")}</div>${sel(
      "Sample batch",
      "batch",
      s.batch,
      batches.map((x) => [x.id, x.name]),
    )}</div>
 <div class="choices"><div class="apart"><h2>${s.reveal ? r.manual.correct + " / 12 correct" : r.remaining + " of " + r.budget + " calls left"}</h2>${seg("New run · calls available", "budget", s.budget, [0, 1, 3, 6, 12])}</div>
 <div class="samples">${r.rows.map((x, i) => b(i + 1 + `<span>${s.reveal ? (x.correct ? "✓" : "×") : x.selected ? "A+G" : "A"}</span>`, "focus", i, (x.selected ? "used " : "") + (x.correct === false ? "wrong " : "") + (i === s.focus ? "chosen" : ""), 'aria-pressed="' + (i === s.focus) + '" title="Sample ' + (i + 1) + ", " + e(x.prediction) + '"')).join("")}</div>
 <small>A · accelerometer &nbsp; A+G · both sensors. ${e(r.batch.description || batches[s.batch].description)}</small></div>
 <div class="studio"><section class="panel reading"><div class="apart"><span class="eyebrow">Window ${s.focus + 1} · #${w.id}</span><small>128 samples · 50 Hz</small></div><div class="pose">${pose(p)}<div><small>${has ? "Both sensors" : "Accelerometer"}</small><h2>${p}</h2><b>${pct(conf[0])} probability</b></div></div>
 ${labels.map((x, i) => bar(x, probs[i], 1, pct(probs[i]), x === p ? "#5a45c4" : "#a8a1db")).join("")}
 <p>${f(gap * 100, 1)} points separate the top two labels. ${s.reveal ? "Recorded activity · <b>" + w.truth + "</b>" : "Estimated benefit rank · " + w.rank + " of 12"}</p>
 <div class="actions">${s.reveal ? b("Start over", "clear", "", "primary") : b(has ? "Gyroscope acquired" : "Use one call", "acquire", "", "primary", has || !r.remaining ? "disabled" : "") + b("Score batch", "score")}</div></section>
 <section class="panel stack"><div class="apart"><h2>Acceleration</h2><code>g · including gravity</code></div>${wave(w.acc)}
 <div class="apart"><h2>Angular velocity</h2><code>rad/s</code></div>${w.gyro ? wave(w.gyro) : `<div class="off">${has ? "Reading…" : "Use a call to unlock the gyroscope for this window."}</div>`}<small>Each axis uses its own scale. These are recorded windows from different sessions.</small></section></div>
 ${
   s.reveal
     ? `<section class="panel stack"><h2>Did the extra information help?</h2>${scoreRows(r)}<p>At the same ${r.used} calls, the margin rule chose the closest contests. The learned rule estimated where adding the second sensor could repair a mistake.</p>
 ${table(
   ["Window", "Initial", "Both", "Recorded", "Your choice", "Fusion effect"],
   r.rows.map((x, i) => [
     b("#" + (i + 1), "focus", i, "quiet"),
     x.initial,
     x.fused,
     x.truth,
     x.selected ? "Both" : "A only",
     x.effect === 1 ? "Repaired" : x.effect === -1 ? "New error" : "No change",
   ]),
 )}${b("See the full test panel", "_tab", "study")}</section>`
     : ""
 }`,
    label: batches[s.batch].name + " · " + r.used + " calls",
    metrics: {
      Batch: batches[s.batch].name,
      Used: r.used,
      Budget: r.budget,
      Correct: s.reveal ? r.manual.correct : "Hidden",
      Repairs: s.reveal ? r.manual.fixed : "Hidden",
    },
    report: r,
  };
}
function whole(s) {
  let r = panel(s.rate),
    m = r[s.rule],
    l = r.learned,
    g = r.margin;
  return {
    html:
      intro(
        "Held-out study · 2,947 windows",
        "Where does another reading help?",
        "Tune a cutoff on training data. The test panel applies that cutoff and gives the low-margin rule exactly the same number of calls for each participant.",
      ) +
      `<div class="stack">
 <div class="panel stack">${inp("Training budget · " + s.rate + "%", "rate", s.rate, 'type="range" min="0" max="100"')}${stats(
   [
     ["Calls", r.calls, pct(r.calls / r.n) + " of test windows"],
     ["Expected gain", l.correct + " right", pct(l.accuracy, 2)],
     ["Low margin", g.correct + " right", pct(g.accuracy, 2)],
     ["Learned advantage", delta(l.correct - g.correct), "Correct windows"],
   ],
 )}
 ${table(
   ["Rule", "Fixed", "New errors", "Equal-person accuracy"],
   [
     ["Expected gain", l],
     ["Low margin", g],
   ].map(([t, x]) => [t, x.fixed, x.introduced, pct(x.macro, 2)]),
 )}</div>
 <section class="panel stack"><div class="apart"><h2>Which labels are confused?</h2>${seg(
   "Show prediction matrix",
   "rule",
   s.rule,
   [
     ["learned", "Expected gain"],
     ["margin", "Low margin"],
   ],
 )}</div>
 ${table(
   ["Actual / predicted", ...labels],
   m.confusion.map((row, i) => [
     labels[i],
     ...row.map(
       (v, j) =>
         `<b class="tile" style="background:rgba(${i === j ? "62,177,147" : "239,151,83"},${(0.58 * v) / sum(row)})">${v}</b>`,
     ),
   ]),
 )}<small>Counts by true activity, shaded by row share. Green marks correct decisions.</small></section>
 <details class="panel"><summary>Six reference budgets and test accuracy</summary>${table(
   ["Training %", "Calls", "Expected gain", "Low margin"],
   study.map((x) => [x.budget, x.calls, pct(x.learned.accuracy, 2), pct(x.margin.accuracy, 2)]),
 )}</details></div>`,
    label: s.rate + "% training",
    metrics: {
      Calls: r.calls,
      Learned: l.correct,
      Margin: g.correct,
      Repairs: l.fixed,
      Errors: l.introduced,
    },
    report: r,
  };
}
function external(s) {
  let m = transfer[s.cohort],
    act = m.activities[s.activity],
    compare = Object.entries(transfer);
  return {
    html:
      intro(
        "External validation · five shared activities",
        "Does the model travel?",
        "Compare acceleration features across UCI HAR and MotionSense. The device, participants and protocol all change together. Each person contributes equally to the summary.",
      ) +
      '<p class="adaptation-link"><a href="./phones.html">Compare eight phones carried by the same nine participants</a></p>' +
      '<p class="adaptation-link"><a href="./training.html">Test the effect of adding four local participants</a></p>' +
      `<div class="stack"><div class="two">${compare.map(([name, t]) => `<div class="panel stack"><span class="eyebrow">${name} · ${t.people} participants</span><h2>${pct(t.axes, 2)} to ${pct(t.invariant, 2)}</h2>${bar("Majority", t.majority, 1, pct(t.majority), "#9995ae") + bar("XYZ axes", t.axes, 1, pct(t.axes)) + bar("Invariant", t.invariant, 1, pct(t.invariant), "#067465")}<small>${f(t.n)} windows · mean accuracy across people</small></div>`).join("")}</div><div class="panel stack"><div class="apart">${seg("Study", "cohort", s.cohort, ["UCI", "MotionSense"])}${sel(
        "True activity",
        "activity",
        s.activity,
        m.activities.map((x, i) => [i, x.label]),
      )}</div>
 <div class="pose">${pose(act.label)}<div><h2>${f(act.invariant)} of ${f(act.n)} ${act.label.toLowerCase()} windows recognized</h2><p>${act.invariant === 0 ? "The invariant model missed every window in this group. An average gain can conceal a complete failure on a single activity." : "The invariant model changed correct classifications by " + delta(act.invariant - act.axes) + " windows for this activity."}</p></div></div>
 ${table(
   ["Activity", "Windows", "Axis recall", "Invariant recall", "Correct count Δ"],
   m.activities.map((x) => [
     x.label,
     f(x.n),
     pct(x.axes / x.n),
     pct(x.invariant / x.n),
     delta(x.invariant - x.axes),
   ]),
 )}
 <small>Five-label acceleration study. Lying down and jogging are excluded. Per-activity recall pools windows within each activity.</small></div></div>`,
    label: s.cohort + " / " + act.label,
    metrics: {
      Study: s.cohort,
      Activity: act.label,
      Recognized: act.invariant,
      Total: act.n,
      "Person mean": pct(m.invariant, 2),
    },
    report: { transfer, focus: act },
  };
}
// Validate the complete public scenario before restoring a link.
function canRestore(s, int, object) {
  const group = batches.find((t) => t.id === s.batch);
  return (
    Boolean(group) &&
    [0, 1, 3, 6, 12].includes(s.budget) &&
    int(s.focus, 0, group.n - 1) &&
    Array.isArray(s.selected) &&
    new Set(s.selected).size === s.selected.length &&
    s.selected.length <= s.budget &&
    s.selected.every((x) => int(x, 0, group.n - 1)) &&
    typeof s.reveal === "boolean" &&
    int(s.rate, 0, 100) &&
    ["learned", "margin"].includes(s.rule) &&
    Object.hasOwn(transfer, s.cohort) &&
    int(s.activity, 0, transfer[s.cohort].activities.length - 1)
  );
}
start({
  canRestore,
  brand: "Wearable Triage",
  icon: svg(
    34,
    34,
    '<rect width="34" height="34" rx="12" fill="#5a45c4"/><path d="M3 18H9L14 8 20 26 25 18H31" stroke="white" stroke-width="3" fill="none"/>',
    "Signal",
  ),
  defaults: {
    tab: "triage",
    batch: 0,
    budget: 3,
    focus: 0,
    selected: [],
    reveal: false,
    rate: 20,
    rule: "learned",
    cohort: "MotionSense",
    activity: 4,
  },
  tabs: [
    ["triage", "Sensor trial"],
    ["study", "Test panel"],
    ["transfer", "Across studies"],
  ],
  method:
    "Curated UCI trial. Full test panel uses training cutoffs. Cross-study comparisons use five shared activities and person-level means.",
  sources:
    '<p>Anguita et al. · <a href="https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones">UCI Human Activity Recognition Using Smartphones</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Adapted signals and logistic model outputs. See <a href="wear-credits.txt">dataset credits, transformations and MotionSense provenance</a>. Probabilities are model outputs without a second calibration step.</p>',
  render(s) {
    return s.tab === "triage" ? triage(s) : s.tab === "study" ? whole(s) : external(s);
  },
  act(s, k, v) {
    if (k === "acquire") {
      if (s.selected.length >= s.budget || s.selected.includes(s.focus) || s.reveal)
        throw Error("Select an unused window or restart.");
      s.selected.push(s.focus);
    } else if (k === "score") {
      s.reveal = true;
      setTimeout(() => $(".reading")?.scrollIntoView(), 90);
    } else if (["budget", "batch", "clear"].includes(k)) {
      if (k !== "clear") s[k] = +v;
      s.reveal = false;
      s.selected = [];
      s.focus = 0;
    } else s[k] = ["cohort", "rule"].includes(k) ? v : +v;
  },
});
