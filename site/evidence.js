(async () => {
  "use strict";

  const panel = document.getElementById("new-evidence");
  const get = (id) => panel.querySelector("#" + id);
  const asText = (id, value) => {
    get(id).textContent = value;
  };
  function options(id, values) {
    get(id).replaceChildren(
      ...values.map((value) => {
        const item = document.createElement("option");
        const pair = Array.isArray(value) ? value : [value, value];
        [item.value, item.textContent] = pair;
        return item;
      }),
    );
  }
  function table(id, labels, rows) {
    const node = document.createElement("table");
    const heading = node.createTHead().insertRow();
    for (const label of labels) {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = label;
      heading.append(cell);
    }
    const body = node.createTBody();
    for (const row of rows) {
      const line = body.insertRow();
      for (const value of row) line.insertCell().textContent = value;
    }
    get(id).replaceChildren(node);
  }
  function plot(title, entries) {
    const area = get("ev-plot");
    const heading = document.createElement("h3");
    heading.textContent = title;
    const max = Math.max(...entries.map((r) => Math.abs(r[1])), 1e-12);
    area.replaceChildren(heading);
    for (const [label, n] of entries) {
      const line = document.createElement("div");
      line.className = "ev-bar";
      const text = document.createElement("span");
      text.textContent = label;
      const track = document.createElement("span");
      track.className = "ev-track";
      const fill = document.createElement("i");
      fill.style.width = (Math.abs(n) / max) * 100 + "%";
      fill.style.background = n < 0 ? "#a14d32" : "var(--ev-ink)";
      const value = document.createElement("b");
      value.textContent = Number(n.toFixed(2)).toLocaleString("en-US");
      track.append(fill);
      line.append(text, track, value);
      area.append(line);
    }
  }
  const avg = (values) => values.reduce((a, b) => a + b, 0) / values.length;
  const fixed = (value, digits = 2) => Number(value).toFixed(digits);

  const data = await (await fetch("transfer.json")).json();
  options("wset", [
    ["MotionSense", "MotionSense · phone in pocket"],
    ["UCI", "UCI · phone at waist"],
  ]);
  options("wactivity", [
    [0, "All five activities"],
    [1, "Walking"],
    [2, "Stairs up"],
    [3, "Stairs down"],
    [4, "Sitting"],
    [5, "Standing"],
  ]);
  const methods = [
    ["majority", "Training majority"],
    ["axes", "All acceleration features"],
    ["invariant", "Rotation-invariant features"],
  ];
  function render() {
    const cohort = get("wset").value,
      activity = Number(get("wactivity").value);
    const rows = data.filter(
      (r) => r.cohort === cohort && (!activity || r.activity === activity),
    );
    const ids = [...new Set(rows.map((r) => r.person))];
    const sum = (items, k) => items.reduce((total, r) => total + r[k], 0);
    const pct = (x) => fixed(x * 100, 1) + "%";
    const nums = methods.map(([key, name]) => [
      name,
      sum(rows, key),
      avg(
        ids.map((id) => {
          const sub = rows.filter((r) => r.person === id);
          return sum(sub, key) / sum(sub, "windows");
        }),
      ),
    ]);
    asText(
      "ev-result",
      cohort +
        " · " +
        ids.length +
        " participants · " +
        sum(rows, "windows").toLocaleString("en-US") +
        " evaluation windows. Giving each person equal weight, the all-feature and rotation-invariant models scored " +
        pct(nums[1][2]) +
        " and " +
        pct(nums[2][2]) +
        ".",
    );
    plot(
      "Accuracy (%) with each participant weighted equally",
      nums.map((r) => [r[0], 100 * r[2]]),
    );
    table(
      "ev-comparison",
      [
        "Classifier",
        "Correct windows",
        "Window accuracy",
        "Person-average accuracy",
      ],
      nums.map((r) => [
        r[0],
        r[1],
        pct(r[1] / sum(rows, "windows")),
        pct(r[2]),
      ]),
    );
    asText(
      "ev-note",
      "Percentages below compare the same held-out windows within each person. The external study was never used to fit either classifier.",
    );
    table(
      "ev-record",
      ["Participant", "Windows", "All features", "Rotation-invariant"],
      ids.map((id) => {
        const sub = rows.filter((r) => r.person === id),
          n = sum(sub, "windows");
        return [
          id,
          n,
          pct(sum(sub, "axes") / n),
          pct(sum(sub, "invariant") / n),
        ];
      }),
    );
  }
  get("wset").onchange = get("wactivity").onchange = render;
  render();
})().catch((error) => {
  document.getElementById("ev-result").textContent =
    "The evidence file could not be loaded. Use the linked records below.";
  console.error(error);
});
