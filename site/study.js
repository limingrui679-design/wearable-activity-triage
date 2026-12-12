"use strict";
const byId = (id) => document.getElementById(id);
const signed = (n) => (n > 0 ? "+" + n : String(n));
function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function motion(data) {
  const trace = data.traces[byId("activity").value];
  const canvas = byId("signal");
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * ratio);
  canvas.height = Math.round(h * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const values = Object.values(data.traces).flatMap((t) => t.rms);
  const min = Math.floor(Math.min(...values) * 20) / 20;
  const max = Math.ceil(Math.max(...values) * 20) / 20;
  const left = 40,
    right = w - 7,
    top = 10,
    bottom = h - 18;
  const y = (value) => bottom - ((value - min) / (max - min)) * (bottom - top);
  ctx.font = "11px monospace";
  for (let tick = 0; tick <= 4; tick++) {
    const value = min + ((max - min) * tick) / 4;
    ctx.fillStyle = "#cbdbd7";
    ctx.fillText(value.toFixed(2), 0, y(value) + 4);
    ctx.strokeStyle = "#365453";
    ctx.beginPath();
    ctx.moveTo(left, y(value));
    ctx.lineTo(right, y(value));
    ctx.stroke();
  }
  const points = trace.rms.map((v, i) => [
    left + (i * (right - left)) / (trace.rms.length - 1),
    y(v),
  ]);
  ctx.beginPath();
  points.forEach(([x, v], i) => (i ? ctx.lineTo(x, v) : ctx.moveTo(x, v)));
  ctx.strokeStyle = "#b6ecaa";
  ctx.lineWidth = 2.5;
  ctx.stroke();
  ctx.lineTo(right, bottom);
  ctx.lineTo(left, bottom);
  ctx.closePath();
  const fade = ctx.createLinearGradient(0, top, 0, bottom);
  fade.addColorStop(0, "rgba(171,234,153,.30)");
  fade.addColorStop(1, "rgba(171,234,153,.02)");
  ctx.fillStyle = fade;
  ctx.fill();
  ctx.fillStyle = "#cbded5";
  ctx.fillText(trace.first, left, h - 2);
  ctx.textAlign = "right";
  ctx.fillText(trace.last, right, h - 2);
  byId("tracecaption").textContent =
    "Participant " +
    trace.subject +
    " · 24 consecutive test windows · " +
    Math.min(...trace.rms).toFixed(3) +
    "–" +
    Math.max(...trace.rms).toFixed(3) +
    " g";
}
function resultBars(row, name, max) {
  const block = element("div", undefined, "bars");
  block.append(element("strong", name));
  for (const [key, label] of [
    ["errors_fixed", "Corrected"],
    ["errors_introduced", "New error"],
  ]) {
    const line = element("div", undefined, "barrow"),
      track = element("div", undefined, "track");
    const fill = element(
      "div",
      undefined,
      key === "errors_fixed" ? "fill" : "fill harm",
    );
    fill.style.width = (100 * row[key]) / max + "%";
    line.setAttribute("aria-label", label + ": " + row[key]);
    track.append(fill);
    line.append(track, element("span", row[key]));
    block.append(line);
  }
  return block;
}
function replay(data) {
  const budget = Number(byId("budget").value);
  const rows = data.totals.filter((r) => r.training_budget === budget);
  const learned = rows.find((r) => r.selector === "learned_gain"),
    matched = rows.find((r) => r.selector === "matched_margin");
  byId("usage").textContent =
    learned.gyro_windows.toLocaleString("en-US") +
    " gyroscope calls for each rule · " +
    ((100 * learned.gyro_windows) / learned.windows).toFixed(1) +
    "% of test windows";
  const max = Math.max(...data.totals.map((r) => r.errors_fixed), 1);
  byId("bars").replaceChildren(
    resultBars(learned, "Learned gain", max),
    resultBars(matched, "Smallest margin", max),
  );
  const persons = data.subjects.filter((r) => r.training_budget === budget);
  const tiles = [];
  for (const a of persons.filter((r) => r.selector === "learned_gain")) {
    const b = persons.find(
      (r) => r.selector === "matched_margin" && r.subject === a.subject,
    );
    const diff = a.correct - b.correct;
    const tile = element("div", undefined, "person");
    tile.append(
      element("b", signed(diff), diff > 0 ? "up" : diff < 0 ? "down" : "same"),
      element("small", "P" + a.subject),
    );
    tile.title =
      "Participant " +
      a.subject +
      " · " +
      a.gyro_windows +
      " calls · " +
      a.correct +
      " vs " +
      b.correct +
      " correct";
    tiles.push(tile);
  }
  byId("participants").replaceChildren(...tiles);
  byId("net").textContent =
    learned.correct.toLocaleString("en-US") +
    " vs " +
    matched.correct.toLocaleString("en-US") +
    " correct across all nine people.";
}
async function start() {
  const response = await fetch("analysis.json");
  if (!response.ok) throw Error("Study data unavailable");
  const data = await response.json();
  byId("activity").addEventListener("change", () => motion(data));
  byId("budget").addEventListener("change", () => replay(data));
  new ResizeObserver(() => motion(data)).observe(byId("signal"));
  motion(data);
  replay(data);
}
start().catch(() => {
  byId("usage").textContent =
    "Study data could not be loaded. The downloadable results are linked below.";
});
