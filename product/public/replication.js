import nextTest from "./extension.js";
// Read-only study. A link encodes only a slice and a reference row.
// Public study data is independent of any notes or live workspace inputs.
const spec = {
  title: "Which windows merit a second sensor on a new phone?",
  answer:
    "Across 24 MotionSense participants, a simple trigger scored 53.95% versus 53.83% for learned stopping with one fusion per five windows. Neither policy identified a single standing window.",
  metric: "Mean participant accuracy (%)",
  unit: "%",
  digits: 2,
  method:
    "We trained two classifiers and a stopping rule on 21 UCI participants. Frozen models scored 9,205 paired windows from raw MotionSense phone recordings. Every budgeted rule selected one window per block. Random selection is an exact expectation and hindsight uses all five margins.",
  boundary:
    "This replay prices fusion calls on recorded signals. Battery life was unmeasured. The paired 95% interval for learned stopping versus the trigger includes zero.",
  source: "UCI HAR and MotionSense · paired acceleration and rotation rate",
  sourceUrl:
    "https://github.com/mmalekzadeh/motion-sense/tree/261cb0d60611a049ab38127738e42cc510ed50f4",
  tag: "24 participants",
  teaser: "Two sensor policies missed every standing window on a different phone.",
  action: "Inspect transfer",
  filter: "Evaluation group",
  accent: "#523790",
  tint: "#efeaff",
  reading:
    "Only the middle four rules share the 20% budget. Block hindsight needs the whole block. Compare the two online rules on the same people.",
  key: "wear",
  code: "https://github.com/limingrui679-design/wearable-activity-triage/tree/main/product/validation/replication",
  views: [
    {
      name: "MotionSense · all",
      rows: [
        ["Acceleration", 53.075381, "No windows fused · UCI holdout 82.13%"],
        ["Random expectation", 53.671157, "20% of windows fused · UCI holdout 83.15%"],
        ["Margin trigger", 53.950077, "20% of windows fused · UCI holdout 83.92%"],
        ["Learned stopping", 53.831095, "20% of windows fused · UCI holdout 83.83%"],
        ["Block hindsight", 54.068694, "20% of windows fused · UCI holdout 83.67%"],
        ["Always fuse", 56.054262, "All windows fused · UCI holdout 87.23%"],
      ],
      note: "",
    },
    {
      name: "UCI · holdout",
      rows: [
        ["Acceleration", 82.13017, "9 people · 2,390 windows"],
        ["Random expectation", 83.150241, "9 people · 2,390 windows"],
        ["Margin trigger", 83.922455, "9 people · 2,390 windows"],
        ["Learned stopping", 83.829069, "9 people · 2,390 windows"],
        ["Block hindsight", 83.668734, "9 people · 2,390 windows"],
        ["Always fuse", 87.230529, "9 people · 2,390 windows"],
      ],
      note: "",
    },
    {
      name: "UCI · alternate windows",
      rows: [
        ["Acceleration", 81.946924, "9 people · 1,190 windows"],
        ["Random expectation", 82.902988, "9 people · 1,190 windows"],
        ["Margin trigger", 83.742448, "9 people · 1,190 windows"],
        ["Learned stopping", 83.185034, "9 people · 1,190 windows"],
        ["Block hindsight", 83.454536, "9 people · 1,190 windows"],
        ["Always fuse", 86.727242, "9 people · 1,190 windows"],
      ],
      note: "",
    },
    {
      name: "MotionSense · offset 1",
      rows: [
        ["Acceleration", 53.669688, "24 people · 8,895 windows"],
        ["Random expectation", 54.251866, "24 people · 8,895 windows"],
        ["Margin trigger", 54.55334, "24 people · 8,895 windows"],
        ["Learned stopping", 54.475339, "24 people · 8,895 windows"],
        ["Block hindsight", 54.70063, "24 people · 8,895 windows"],
        ["Always fuse", 56.580579, "24 people · 8,895 windows"],
      ],
      note: "",
    },
    {
      name: "MotionSense · offset 2",
      rows: [
        ["Acceleration", 54.140014, "24 people · 8,605 windows"],
        ["Random expectation", 54.700641, "24 people · 8,605 windows"],
        ["Margin trigger", 54.842195, "24 people · 8,605 windows"],
        ["Learned stopping", 54.837595, "24 people · 8,605 windows"],
        ["Block hindsight", 55.126717, "24 people · 8,605 windows"],
        ["Always fuse", 56.943151, "24 people · 8,605 windows"],
      ],
      note: "",
    },
    {
      name: "MotionSense · offset 3",
      rows: [
        ["Acceleration", 54.509475, "24 people · 8,250 windows"],
        ["Random expectation", 55.076811, "24 people · 8,250 windows"],
        ["Margin trigger", 55.324431, "24 people · 8,250 windows"],
        ["Learned stopping", 55.278764, "24 people · 8,250 windows"],
        ["Block hindsight", 55.551139, "24 people · 8,250 windows"],
        ["Always fuse", 57.346155, "24 people · 8,250 windows"],
      ],
      note: "",
    },
    {
      name: "MotionSense · offset 4",
      rows: [
        ["Acceleration", 54.810696, "24 people · 7,965 windows"],
        ["Random expectation", 55.382901, "24 people · 7,965 windows"],
        ["Margin trigger", 55.694023, "24 people · 7,965 windows"],
        ["Learned stopping", 55.538171, "24 people · 7,965 windows"],
        ["Block hindsight", 55.906613, "24 people · 7,965 windows"],
        ["Always fuse", 57.671722, "24 people · 7,965 windows"],
      ],
      note: "",
    },
    {
      name: "Recall · Walking",
      rows: [
        ["Acceleration", 84.2857, "2,520 walking windows · No windows fused"],
        ["Random expectation", 85.5079, "2,520 walking windows · 20% of windows fused"],
        ["Margin trigger", 86.5079, "2,520 walking windows · 20% of windows fused"],
        ["Learned stopping", 86.0714, "2,520 walking windows · 20% of windows fused"],
        ["Block hindsight", 86.6667, "2,520 walking windows · 20% of windows fused"],
        ["Always fuse", 90.3968, "2,520 walking windows · All windows fused"],
      ],
      note: "Here the denominator is all 2520 walking windows in full blocks. Each value measures the percentage correctly identified.",
      metric: "Recall for walking (%)",
    },
    {
      name: "Recall · Upstairs",
      rows: [
        ["Acceleration", 6.9856, "1,045 upstairs windows · No windows fused"],
        ["Random expectation", 9.2249, "1,045 upstairs windows · 20% of windows fused"],
        ["Margin trigger", 9.5694, "1,045 upstairs windows · 20% of windows fused"],
        ["Learned stopping", 9.9522, "1,045 upstairs windows · 20% of windows fused"],
        ["Block hindsight", 9.9522, "1,045 upstairs windows · 20% of windows fused"],
        ["Always fuse", 18.1818, "1,045 upstairs windows · All windows fused"],
      ],
      note: "Here the denominator is all 1045 upstairs windows in full blocks. Each value measures the percentage correctly identified.",
      metric: "Recall for upstairs (%)",
    },
    {
      name: "Recall · Downstairs",
      rows: [
        ["Acceleration", 19.7605, "835 downstairs windows · No windows fused"],
        ["Random expectation", 19.8802, "835 downstairs windows · 20% of windows fused"],
        ["Margin trigger", 19.6407, "835 downstairs windows · 20% of windows fused"],
        ["Learned stopping", 19.1617, "835 downstairs windows · 20% of windows fused"],
        ["Block hindsight", 19.7605, "835 downstairs windows · 20% of windows fused"],
        ["Always fuse", 20.3593, "835 downstairs windows · All windows fused"],
      ],
      note: "Here the denominator is all 835 downstairs windows in full blocks. Each value measures the percentage correctly identified.",
      metric: "Recall for downstairs (%)",
    },
    {
      name: "Recall · Sitting",
      rows: [
        ["Acceleration", 99.7233, "2,530 sitting windows · No windows fused"],
        ["Random expectation", 99.7233, "2,530 sitting windows · 20% of windows fused"],
        ["Margin trigger", 99.7233, "2,530 sitting windows · 20% of windows fused"],
        ["Learned stopping", 99.7233, "2,530 sitting windows · 20% of windows fused"],
        ["Block hindsight", 99.7233, "2,530 sitting windows · 20% of windows fused"],
        ["Always fuse", 99.7233, "2,530 sitting windows · All windows fused"],
      ],
      note: "Here the denominator is all 2530 sitting windows in full blocks. Each value measures the percentage correctly identified.",
      metric: "Recall for sitting (%)",
    },
    {
      name: "Recall · Standing",
      rows: [
        ["Acceleration", 0.0, "2,275 standing windows · No windows fused"],
        ["Random expectation", 0.0088, "2,275 standing windows · 20% of windows fused"],
        ["Margin trigger", 0.0, "2,275 standing windows · 20% of windows fused"],
        ["Learned stopping", 0.0, "2,275 standing windows · 20% of windows fused"],
        ["Block hindsight", 0.044, "2,275 standing windows · 20% of windows fused"],
        ["Always fuse", 0.044, "2,275 standing windows · All windows fused"],
      ],
      note: "Here the denominator is all 2275 standing windows in full blocks. Each value measures the percentage correctly identified.",
      metric: "Recall for standing (%)",
    },
    {
      name: "MotionSense · participant 01",
      rows: [
        ["Acceleration", 57.0, "No windows fused"],
        ["Random expectation", 57.15, "20% of windows fused"],
        ["Margin trigger", 57.0, "20% of windows fused"],
        ["Learned stopping", 57.5, "20% of windows fused"],
        ["Block hindsight", 58.0, "20% of windows fused"],
        ["Always fuse", 57.75, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 02",
      rows: [
        ["Acceleration", 60.4938, "No windows fused"],
        ["Random expectation", 60.4938, "20% of windows fused"],
        ["Margin trigger", 60.4938, "20% of windows fused"],
        ["Learned stopping", 60.4938, "20% of windows fused"],
        ["Block hindsight", 60.0, "20% of windows fused"],
        ["Always fuse", 60.4938, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 03",
      rows: [
        ["Acceleration", 35.8537, "No windows fused"],
        ["Random expectation", 37.4634, "20% of windows fused"],
        ["Margin trigger", 37.8049, "20% of windows fused"],
        ["Learned stopping", 37.8049, "20% of windows fused"],
        ["Block hindsight", 37.8049, "20% of windows fused"],
        ["Always fuse", 43.9024, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 04",
      rows: [
        ["Acceleration", 58.2857, "No windows fused"],
        ["Random expectation", 58.4571, "20% of windows fused"],
        ["Margin trigger", 58.2857, "20% of windows fused"],
        ["Learned stopping", 58.2857, "20% of windows fused"],
        ["Block hindsight", 58.8571, "20% of windows fused"],
        ["Always fuse", 59.1429, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 05",
      rows: [
        ["Acceleration", 35.493, "No windows fused"],
        ["Random expectation", 38.3662, "20% of windows fused"],
        ["Margin trigger", 38.3099, "20% of windows fused"],
        ["Learned stopping", 38.3099, "20% of windows fused"],
        ["Block hindsight", 39.7183, "20% of windows fused"],
        ["Always fuse", 49.8592, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 06",
      rows: [
        ["Acceleration", 55.4667, "No windows fused"],
        ["Random expectation", 55.8933, "20% of windows fused"],
        ["Margin trigger", 56.5333, "20% of windows fused"],
        ["Learned stopping", 56.5333, "20% of windows fused"],
        ["Block hindsight", 56.2667, "20% of windows fused"],
        ["Always fuse", 57.6, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 07",
      rows: [
        ["Acceleration", 50.0, "No windows fused"],
        ["Random expectation", 52.15, "20% of windows fused"],
        ["Margin trigger", 53.25, "20% of windows fused"],
        ["Learned stopping", 54.0, "20% of windows fused"],
        ["Block hindsight", 54.0, "20% of windows fused"],
        ["Always fuse", 60.75, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 08",
      rows: [
        ["Acceleration", 50.2564, "No windows fused"],
        ["Random expectation", 52.1026, "20% of windows fused"],
        ["Margin trigger", 52.8205, "20% of windows fused"],
        ["Learned stopping", 52.3077, "20% of windows fused"],
        ["Block hindsight", 53.0769, "20% of windows fused"],
        ["Always fuse", 59.4872, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 09",
      rows: [
        ["Acceleration", 56.4865, "No windows fused"],
        ["Random expectation", 57.1892, "20% of windows fused"],
        ["Margin trigger", 58.3784, "20% of windows fused"],
        ["Learned stopping", 58.3784, "20% of windows fused"],
        ["Block hindsight", 58.6486, "20% of windows fused"],
        ["Always fuse", 60.0, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 10",
      rows: [
        ["Acceleration", 59.7468, "No windows fused"],
        ["Random expectation", 59.5949, "20% of windows fused"],
        ["Margin trigger", 59.7468, "20% of windows fused"],
        ["Learned stopping", 59.7468, "20% of windows fused"],
        ["Block hindsight", 59.4937, "20% of windows fused"],
        ["Always fuse", 58.9873, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 11",
      rows: [
        ["Acceleration", 52.9114, "No windows fused"],
        ["Random expectation", 52.9114, "20% of windows fused"],
        ["Margin trigger", 52.9114, "20% of windows fused"],
        ["Learned stopping", 52.9114, "20% of windows fused"],
        ["Block hindsight", 52.9114, "20% of windows fused"],
        ["Always fuse", 52.9114, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 12",
      rows: [
        ["Acceleration", 54.4118, "No windows fused"],
        ["Random expectation", 54.5294, "20% of windows fused"],
        ["Margin trigger", 54.4118, "20% of windows fused"],
        ["Learned stopping", 54.4118, "20% of windows fused"],
        ["Block hindsight", 55.0, "20% of windows fused"],
        ["Always fuse", 55.0, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 13",
      rows: [
        ["Acceleration", 52.1212, "No windows fused"],
        ["Random expectation", 52.2424, "20% of windows fused"],
        ["Margin trigger", 52.7273, "20% of windows fused"],
        ["Learned stopping", 52.1212, "20% of windows fused"],
        ["Block hindsight", 52.4242, "20% of windows fused"],
        ["Always fuse", 52.7273, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 14",
      rows: [
        ["Acceleration", 61.6438, "No windows fused"],
        ["Random expectation", 61.863, "20% of windows fused"],
        ["Margin trigger", 61.6438, "20% of windows fused"],
        ["Learned stopping", 61.6438, "20% of windows fused"],
        ["Block hindsight", 61.9178, "20% of windows fused"],
        ["Always fuse", 62.7397, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 15",
      rows: [
        ["Acceleration", 49.1139, "No windows fused"],
        ["Random expectation", 49.519, "20% of windows fused"],
        ["Margin trigger", 50.1266, "20% of windows fused"],
        ["Learned stopping", 49.6203, "20% of windows fused"],
        ["Block hindsight", 49.8734, "20% of windows fused"],
        ["Always fuse", 51.1392, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 16",
      rows: [
        ["Acceleration", 53.4884, "No windows fused"],
        ["Random expectation", 53.8605, "20% of windows fused"],
        ["Margin trigger", 54.4186, "20% of windows fused"],
        ["Learned stopping", 53.7209, "20% of windows fused"],
        ["Block hindsight", 54.6512, "20% of windows fused"],
        ["Always fuse", 55.3488, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 17",
      rows: [
        ["Acceleration", 56.9444, "No windows fused"],
        ["Random expectation", 56.9444, "20% of windows fused"],
        ["Margin trigger", 56.9444, "20% of windows fused"],
        ["Learned stopping", 56.9444, "20% of windows fused"],
        ["Block hindsight", 56.6667, "20% of windows fused"],
        ["Always fuse", 56.9444, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 18",
      rows: [
        ["Acceleration", 62.75, "No windows fused"],
        ["Random expectation", 63.15, "20% of windows fused"],
        ["Margin trigger", 62.25, "20% of windows fused"],
        ["Learned stopping", 62.0, "20% of windows fused"],
        ["Block hindsight", 62.25, "20% of windows fused"],
        ["Always fuse", 64.75, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 19",
      rows: [
        ["Acceleration", 51.9588, "No windows fused"],
        ["Random expectation", 53.0309, "20% of windows fused"],
        ["Margin trigger", 54.2268, "20% of windows fused"],
        ["Learned stopping", 53.6082, "20% of windows fused"],
        ["Block hindsight", 53.4021, "20% of windows fused"],
        ["Always fuse", 57.3196, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 20",
      rows: [
        ["Acceleration", 48.4507, "No windows fused"],
        ["Random expectation", 48.8451, "20% of windows fused"],
        ["Margin trigger", 49.2958, "20% of windows fused"],
        ["Learned stopping", 49.0141, "20% of windows fused"],
        ["Block hindsight", 49.2958, "20% of windows fused"],
        ["Always fuse", 50.4225, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 21",
      rows: [
        ["Acceleration", 52.809, "No windows fused"],
        ["Random expectation", 52.8539, "20% of windows fused"],
        ["Margin trigger", 52.809, "20% of windows fused"],
        ["Learned stopping", 53.0337, "20% of windows fused"],
        ["Block hindsight", 53.2584, "20% of windows fused"],
        ["Always fuse", 53.0337, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 22",
      rows: [
        ["Acceleration", 52.5, "No windows fused"],
        ["Random expectation", 52.5, "20% of windows fused"],
        ["Margin trigger", 52.5, "20% of windows fused"],
        ["Learned stopping", 52.5, "20% of windows fused"],
        ["Block hindsight", 52.5, "20% of windows fused"],
        ["Always fuse", 52.5, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 23",
      rows: [
        ["Acceleration", 52.0, "No windows fused"],
        ["Random expectation", 53.2, "20% of windows fused"],
        ["Margin trigger", 54.0, "20% of windows fused"],
        ["Learned stopping", 53.1429, "20% of windows fused"],
        ["Block hindsight", 53.4286, "20% of windows fused"],
        ["Always fuse", 58.0, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
    {
      name: "MotionSense · participant 24",
      rows: [
        ["Acceleration", 53.6232, "No windows fused"],
        ["Random expectation", 53.7971, "20% of windows fused"],
        ["Margin trigger", 53.913, "20% of windows fused"],
        ["Learned stopping", 53.913, "20% of windows fused"],
        ["Block hindsight", 54.2029, "20% of windows fused"],
        ["Always fuse", 54.4928, "All windows fused"],
      ],
      note: "One participant at a time in the same evaluation order. Changes between participants describe variation within this sample.",
    },
  ],
};
const guide = {
  label: "Inspect transfer at a fixed sensor budget",
  actions: [
    [1, 2, "UCI holdout"],
    [0, 2, "New phone"],
    [11, 2, "Standing"],
    [12, 2, "By person"],
  ],
  data: null,
  groups: [
    ["Datasets", 0, 3],
    ["Offset checks", 3, 7],
    ["Activity recall", 7, 12],
    ["Participants 01–12", 12, 24],
    ["Participants 13–24", 24, 36],
  ],
};

function explorer(spec, guide, route) {
  let digits = spec.digits;
  const enc = (s) =>
    String(s).replace(
      /[&<>"']/g,
      (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
    );
  const num = (v, d = digits) =>
    v
      .toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d })
      .replace(/^-/, "−");
  const signed = (x) => (x > 0 ? "+" : "") + num(x) + (unit === "%" ? " pp" : unit);
  let unit = spec.unit,
    metric = spec.metric;
  const value = (v) => num(v) + unit;
  const dom = (root, q) => root.querySelector(q);
  const viewUrl = (a, b) => {
    const u = new URL(location.pathname, location.origin);
    u.searchParams.set(route, a + "." + b);
    return u;
  };
  function chart(rows, reference, width, standalone = false, slice = "") {
    const narrow = width < 600,
      left = narrow ? 9 : Math.max(182, Math.min(245, width * 0.26));
    const right = narrow ? width - 10 : width - 108;
    const W = right - left;
    const spans = rows.some((r) => r[3]);
    const values = rows.flatMap((r) => [r[1], ...(r[3] || [])]);
    const lo = Math.min(0, ...values),
      hi = Math.max(0, ...values);
    const x = (v) => left + (W * (v - lo)) / (hi - lo || 1);
    const zero = x(0);
    const stack =
      narrow && rows.some(([label, n]) => (label.length + value(n).length) * 7.7 + 25 > width);
    const step = stack ? 95 : narrow ? 78 : 59,
      header = standalone ? 115 : 0;
    const H = header + step * rows.length + 29 + (standalone ? 70 : 0);
    const ink = "#122635",
      accent = spec.accent;
    const text = (x, y, s, sz, weight = 500, anchor = "start", color = ink) =>
      `<text x="${x}" y="${y}" font-size="${sz}" font-weight="${weight}" text-anchor="${anchor}" fill="${color}">${enc(s)}</text>`;
    const line = (a, b, c, d, color, stroke = 1, dash = "") =>
      `<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="${color}" stroke-width="${stroke}" stroke-dasharray="${dash}"/>`;
    const pieces = [
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${H}" width="${width}" height="${H}" role="img" aria-label="${enc(metric + ". " + slice + ". " + rows.map((r) => r[0] + " " + value(r[1]) + (r[3] ? " interval " + r[3].map((v) => num(v)).join(" to ") : "")).join(". "))}" font-family="Arial, sans-serif"><rect width="100%" height="100%" fill="white"/>`,
    ];
    if (standalone)
      pieces.push(
        text(12, 32, spec.title, 23, 700),
        text(12, 63, metric + "   /   " + slice, 17, 600),
        text(
          12,
          90,
          (spans ? "Whiskers show 95% intervals. " : "") +
            "Diamond marks the reference. Bars start at zero.",
          15,
        ),
      );
    rows.forEach((row, i) => {
      const [name, v, , ci] = row;
      const top = header + i * step,
        y = top + (stack ? 64 : narrow ? 47 : 29),
        at = x(v);
      const col = i === reference ? ink : accent;
      if (i === reference)
        pieces.push(
          `<rect x="0" y="${top + 2}" width="100%" height="${step - 4}" rx="6" fill="#edf3f6"/>`,
        );
      const ty = narrow ? top + 23 : y + 5;
      pieces.push(
        text(9, ty, name, narrow ? 13 : 14, i === reference ? 700 : 500),
        text(width - 9, stack ? ty + 18 : ty, value(v), narrow ? 13 : 15, 700, "end", col),
        line(left, y, right, y, "#ced9dd", 2),
        line(zero, y - 15, zero, y + 15, "#5d6c76", 1.1),
        line(zero, y, at, y, col, ci ? 7 : 11),
      );
      if (ci)
        pieces.push(
          line(x(ci[0]), y, x(ci[1]), y, ink, 1.7),
          ...ci.map((v) => line(x(v), y - 7, x(v), y + 7, ink, 1.8)),
        );
      pieces.push(
        i === reference
          ? `<path d="M${at} ${y - 8} l8 8 -8 8 -8 -8Z" stroke="white" stroke-width="1.5" fill="${col}"/>`
          : `<circle cx="${at}" cy="${y}" r="5.8" stroke="white" stroke-width="1.6" fill="${col}"/>`,
      );
    });
    const lowEnd = H - (standalone ? 70 : 0);
    const ticks = [
      [lo, left, "start"],
      [hi, right, "end"],
    ];
    if (lo < 0 && hi > 0 && Math.min(zero - left, right - zero) > 80)
      ticks.push([0, zero, "middle"]);
    for (const [v, at, a] of ticks)
      pieces.push(text(at, lowEnd - 8, num(v, v === 0 ? 0 : digits), 12, 600, a, "#485866"));
    if (standalone)
      pieces.push(text(12, lowEnd + 24, spec.source, 15), text(12, lowEnd + 49, spec.code, 14));
    return pieces.join("") + "</svg>";
  }
  function download(name, type, data) {
    const u = URL.createObjectURL(new Blob([data], { type })),
      a = document.createElement("a");
    a.href = u;
    a.download = spec.key + (route === "test" ? "-test-" : "-") + name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(u), 2000);
  }
  function mount(origin, idx = 0, ref = 0) {
    if (document.querySelector("dialog[open]")) return;
    const d = document.createElement("dialog");
    d.id = "replica";
    d.dataset.studyRoute = route;
    d.setAttribute("aria-labelledby", "replica-title");
    d.style.setProperty("--rp", spec.accent);
    document.body.append(d);
    const options = (labels) =>
      labels.map((v, i) => `<option value="${i}">${enc(v)}</option>`).join("");
    const viewOptions = guide.groups.length
      ? guide.groups
          .map(
            ([label, from, to]) =>
              `<optgroup label="${enc(label)}">${spec.views
                .slice(from, to)
                .map((v, n) => `<option value="${n + from}">${enc(v.name)}</option>`)
                .join("")}</optgroup>`,
          )
          .join("")
      : options(spec.views.map((v) => v.name));
    d.innerHTML = `<div class="rp-head"><span>${enc(spec.tag)}</span><button type="button" data-rp="close" autofocus>Close <span aria-hidden="true">×</span></button></div>
 <div class="rp-body">
 <h2 id="replica-title">${enc(spec.title)}</h2><p class="rp-find">${enc(spec.answer)}</p>
 <div class="rp-jumps" role="group" aria-label="${enc(guide.label)}">
 <strong>${enc(guide.label)}</strong>
 ${guide.actions.map(([, , name], i) => `<button type="button" data-jump="${i}">${enc(name)}</button>`).join("")}</div>
 <div class="rp-tools">
 <label ${spec.views.length < 2 ? "hidden" : ""}>${enc(spec.filter)}<select data-rp="slice">${viewOptions}</select></label>
 <label>Compare against<select data-rp="ref"></select></label>
 <button data-rp="reset" type="button">Reset comparison</button>
 </div>
 <div class="rp-cue" role="status" aria-atomic="true"><strong></strong><span></span></div>
 <div class="rp-results">
 <section aria-labelledby="rp-caption"><h3 id="rp-caption">${enc(spec.metric)}</h3>
 <p class="rp-key"></p>
 <div data-rp="plot"></div><p class="rp-reading"></p><div class="rp-filings rp-links"></div></section>
 <section aria-labelledby="rp-caption2"><h3 id="rp-caption2">Difference from <span data-rp="base"></span></h3>
 <div data-rp="list"></div></section></div>
 <div class="rp-controls">
 <button type="button" data-rp="share">Copy comparison link</button>
 <button type="button" data-rp="image">Save chart (SVG)</button>
 <button type="button" data-rp="csv">Download CSV</button></div>
 <p role="status" class="rp-msg"></p>
 <div class="rp-context"><div><h3>How we tested it</h3><p>${enc(spec.method)}</p></div>
 <div><h3>Reading the result</h3><p>${enc(spec.boundary)}</p></div></div>
 <div class="rp-links"><a target="_blank" rel="noopener noreferrer" href="${enc(spec.sourceUrl)}">${enc(spec.source)} ↗</a>
 <a target="_blank" rel="noopener noreferrer" href="${enc(spec.code)}">Reproduce on GitHub ↗</a>
 <a href="${enc(new URL(route === "test" ? "extension.json" : "replication.json", import.meta.url).href)}" download="${spec.key}-results.json">Full results (JSON)</a></div></div>`;
    if (!guide.actions.length) {
      dom(d, ".rp-jumps").hidden = true;
      dom(d, ".rp-cue").hidden = true;
    }
    const el = (n) => dom(d, '[data-rp="' + n + '"]');
    const select = el("slice"),
      pick = el("ref"),
      plot = el("plot"),
      note = dom(d, ".rp-msg");
    let cur, rows;
    const draw = () => {
      if (plot.clientWidth > 0)
        plot.innerHTML = chart(rows, ref, plot.clientWidth, false, cur.name);
    };
    const fmt = (x, n) => (x > 0 ? "+" : "") + num(x, n);
    function describePair() {
      if (route === "test") return [cur.name, cur.note];

      const v = rows[3][1] - rows[2][1];
      return [
        cur.name + " · learned minus trigger",
        (idx >= 7 && idx <= 11 ? "Recall" : "Mean accuracy") +
          " difference " +
          fmt(v, 2) +
          " pp. " +
          (idx === 11
            ? "Neither rule recognised a standing window. Both draw exactly one extra reading every five windows."
            : "Each rule can add rotation data once per five windows. The benchmark with all readings spends five times as much."),
      ];
    }
    const jumps = [...d.querySelectorAll("[data-jump]")];
    jumps.forEach(
      (b, i) =>
        (b.onclick = () => {
          const [slice, base] = guide.actions[i];
          update(slice, base);
        }),
    );
    function update(index, choice) {
      idx = index;
      cur = spec.views[idx];
      digits = cur.digits ?? spec.digits;
      rows = cur.rows;
      metric = cur.metric || spec.metric;
      unit = cur.unit ?? spec.unit;
      dom(d, "#rp-caption").textContent = metric;
      dom(d, ".rp-filings").innerHTML = (cur.filings || [])
        .map(
          ([name, url]) =>
            `<a href="${enc(url)}" target="_blank" rel="noopener noreferrer">${enc(name)} ↗</a>`,
        )
        .join(" ");

      ref = choice >= 0 && choice < rows.length ? choice : 0;
      select.value = String(idx);
      pick.innerHTML = options(rows.map((r) => r[0]));
      pick.value = String(ref);
      const [label, base] = rows[ref];
      const [headline, reading] = describePair();
      dom(d, ".rp-cue strong").textContent = headline;
      dom(d, ".rp-cue span").textContent = reading;
      jumps.forEach((b, i) => {
        const [slice, base] = guide.actions[i];
        b.setAttribute("aria-pressed", String(idx === slice && ref === base));
      });
      el("base").textContent = label;
      el("list").innerHTML = rows
        .map(
          ([name, v, hint], i) =>
            `<div class="rp-pair"><div><strong>${enc(name)}</strong><b>${i === ref ? "Reference" : enc(signed(v - base))}</b></div><span>${enc(hint)}</span></div>`,
        )
        .join("");
      dom(d, ".rp-key").textContent =
        cur.name +
        " · ◆ Reference" +
        (rows.some((r) => r[3]) ? " · Whiskers show 95% intervals" : "");
      dom(d, ".rp-reading").textContent = cur.note || spec.reading;
      note.textContent = "";
      draw();
      const u = new URL(location.href);
      u.searchParams.set(route, idx + "." + ref);
      history.replaceState(history.state, "", u);
      if (idx || ref) note.textContent = "Showing " + cur.name + " compared with " + label + ".";
    }
    function exportRows() {
      const csv = [
        [
          "Slice",
          "Measure",
          "Group",
          "Value",
          "Low 95%",
          "High 95%",
          "Reference",
          "Difference",
          "Difference unit",
          "Details",
          "Source",
        ],
        ...rows.map(([name, v, detail, ci]) => [
          cur.name,
          metric,
          name,
          v,
          ci?.[0],
          ci?.[1],
          rows[ref][0],
          +(v - rows[ref][1]).toFixed(9),
          unit === "%" ? "pp" : unit.trim(),
          detail,
          spec.sourceUrl,
        ]),
      ];
      return (
        csv
          .map((row) => row.map((v) => '"' + String(v ?? "").replaceAll('"', '""') + '"').join(","))
          .join("\r\n") + "\r\n"
      );
    }
    const prior = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    d.showModal();
    update(idx, ref);
    const observer = new ResizeObserver(draw);
    observer.observe(plot);
    select.onchange = () => update(Number(select.value), ref);
    pick.onchange = () => update(idx, Number(pick.value));
    el("reset").onclick = () => {
      update(0, 0);
      note.textContent = "Original comparison restored.";
    };
    el("close").onclick = () => d.close();
    d.onclose = () => {
      observer.disconnect();
      d.remove();
      document.body.style.overflow = prior;
      const u = new URL(location.href);
      u.searchParams.delete(route);
      history.replaceState(history.state, "", u);
      if (origin?.isConnected) origin.focus({ preventScroll: true });
    };
    el("share").onclick = async () => {
      const link = viewUrl(idx, ref).href;
      try {
        await navigator.clipboard.writeText(link);
        note.textContent = "Comparison link copied. Includes only this slice and reference.";
      } catch {
        note.textContent = "Copy this link · " + link;
      }
    };
    el("csv").onclick = () => {
      download("comparison.csv", "text/csv;charset=utf-8", exportRows());
      note.textContent = "Saved the comparison and its source.";
    };
    el("image").onclick = () => {
      download(
        "comparison.svg",
        "image/svg+xml;charset=utf-8",
        chart(rows, ref, 1160, true, cur.name),
      );
      note.textContent = "Saved the chart with labels and source.";
    };
  }

  return mount;
}
const emptyGuide = { groups: [], actions: [], label: "" };
function start() {
  const host = document.querySelector("#follow-up");
  if (!host || host.childElementCount) return;
  const latest = { ...nextTest, accent: spec.accent };
  host.style.setProperty("--rp", spec.accent);
  host.style.setProperty("--rp-bg", spec.tint);
  const group = document.createElement("div");
  group.className = "checks";
  group.setAttribute("role", "region");
  group.setAttribute("aria-label", "Explore the evidence");
  const tagline = document.createElement("span");
  tagline.className = "rp-tag";
  tagline.textContent = latest.tag;
  const claim = document.createElement("span");
  claim.className = "rp-topic";
  claim.textContent = latest.teaser;
  group.append(tagline, claim);
  const actions = document.createElement("div");
  actions.className = "check-actions";
  group.append(actions);
  host.append(group);
  function link(key, route, description, config) {
    const open = explorer(description, config, route);
    const button = document.createElement("button");
    button.type = "button";
    button.dataset[key] = "open";
    button.setAttribute("aria-haspopup", "dialog");
    button.textContent = description.action;
    button.title = description.title;
    button.onclick = () => open(button);
    actions.append(button);
    return () => {
      const m = new URL(location.href).searchParams.get(route)?.match(/^(\d{1,3})\.(\d{1,3})$/);
      if (!m || !description.views[Number(m[1])]?.rows[Number(m[2])]) return false;
      open(button, Number(m[1]), Number(m[2]));
      return true;
    };
  }
  const current = link("new", "test", latest, emptyGuide);
  const earlier = link("rp", "replica", spec, guide);
  function enter() {
    if (new URL(location.href).searchParams.has("study")) return;
    if (!current()) earlier();
  }
  if (document.readyState === "complete") enter();
  else window.addEventListener("load", enter, { once: true });
}
start();
