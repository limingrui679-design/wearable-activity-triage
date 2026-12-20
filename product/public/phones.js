"use strict";

const get = (id) => document.getElementById(id);
const show = (id, text) => {
  get(id).textContent = text;
};
const percent = (x) => (x == null ? "—" : (100 * x).toFixed(2) + "%");
const signed = (x) => (x > 0 ? "+" : "") + (100 * x).toFixed(2);
const fmt = (x) => x.toLocaleString("en-US");
const label = { nexus4: "Nexus 4", s3: "Galaxy S3", s3mini: "S3 mini", samsungold: "Galaxy S+" };
const rules = [
  ["answered", "Old accuracy on returned windows", ""],
  ["opportunity", "Old score including misses", "base"],
  ["screen", "Old accuracy × new availability", "test"],
  ["clock_only", "Timing only · invariant features", ""],
  ["uniform", "Random phone and classifier", ""],
  ["invariant", "Random phone · invariant features", ""],
];

function display() {
  const data = new FormData(get("comparison"));
  const grid = window.phoneStudy.find(
    (x) => x.max_gap_ms === Number(data.get("gap")) && x.origin_ms === Number(data.get("offset")),
  );
  const s = grid.experiment;
  const sorted = Object.entries(s.fixed).sort((a, b) => b[1] - a[1]);
  const [family, model] = sorted[0][0].split("_");
  const best = label[family] + (model === "invariant" ? " with invariant features" : " with all features");
  show("accuracy", signed(s.screen_minus_opportunity));
  show("overall", "percentage points");
  show(
    "change",
    "Replacing old coverage with availability on the new phones moves the score from " +
      percent(s.opportunity) +
      " to " +
      percent(s.screen) +
      ".",
  );
  const chosen = s.chosen.clock_only;
  const fixed = chosen[7] === s.splits;
  show(
    "contrast",
    "Timing alone with invariant features scores " +
      percent(s.clock_only) +
      ". " +
      (fixed
        ? "It picks the Galaxy S+ in every split, so simply fixing that choice gives the same result."
        : "At this stricter cutoff, it selects the Galaxy S3 in " +
          fmt(chosen[3]) +
          " assignments and the Galaxy S+ in the rest."),
  );
  const ruleNodes = rules.map(([key, name, cls]) => {
    const row = document.createElement("div");
    row.className = cls;
    row.dataset.rule = key;
    row.innerHTML =
      '<div class="item"><span></span><strong></strong></div><div class="track" aria-hidden="true"><i></i></div>';
    row.querySelector("span").textContent = name;
    row.querySelector("strong").textContent = percent(s[key]);
    row.querySelector("i").style.width = percent(s[key]);
    return row;
  });
  get("rules").replaceChildren(...ruleNodes);
  show(
    "fixed",
    "Best fixed choice in hindsight · " +
      best +
      " scored " +
      percent(sorted[0][1]) +
      ". This comparison uses all test results to identify the leader among eight fixed choices.",
  );
  const nPeople = s.by_person.filter((x) => x > 0).length;
  const nPanels = s.by_panel.filter((x) => x > 0).length;
  show(
    "reach",
    "Adding the timing check improved the mean score for " +
      nPeople +
      " of 9 people and " +
      nPanels +
      " of 16 starting sets of phones, relative to the old score including misses.",
  );
  const same = s.clock_changes - s.clock_wins - s.clock_losses;
  show(
    "wins",
    "The selected phone or classifier changed in " +
      fmt(s.clock_changes) +
      " assignments. The score rose in " +
      fmt(s.clock_wins) +
      " and fell in " +
      fmt(s.clock_losses) +
      (same ? ", with " + fmt(same) + " ties." : "."),
  );
  get("people").replaceChildren(
    ...s.by_person.map((x, i) => {
      const box = document.createElement("div");
      box.append("ABCDEFGHI"[i]);
      const b = document.createElement("b");
      b.textContent = signed(x);
      box.append(b);
      return box;
    }),
  );
  const mode = get("features").value;
  const pair = grid.devices[5];
  show(
    "missing",
    "The second Galaxy S3 mini returned " +
      fmt(pair.returned) +
      " predictions in " +
      fmt(grid.opportunities) +
      " windows. It scored " +
      percent(pair[mode].answered) +
      " on returned windows and " +
      percent(pair[mode].effective) +
      " overall. The other S3 mini returned " +
      fmt(grid.devices[4].returned) +
      ".",
  );
  show(
    "pair-title",
    fmt(grid.all_eight) +
      " of " +
      fmt(grid.opportunities) +
      " eligible windows had usable signals from all eight phones.",
  );
  get("devices").replaceChildren(
    ...grid.devices.map((d) => {
      const [f, unit] = d.phone.split("_");
      const tr = document.createElement("tr"),
        th = document.createElement("th");
      th.scope = "row";
      th.textContent = label[f];
      const number = document.createElement("span");
      number.textContent = " #" + unit;
      th.append(number);
      tr.append(th);
      for (const value of [fmt(d.returned), percent(d[mode].answered), percent(d[mode].effective)]) {
        tr.insertCell().textContent = value;
      }
      return tr;
    }),
  );
  const swap = grid.selection;
  show(
    "swaps",
    "In a separate test with eight people informing the choice and no replacement timing data, selecting by old accuracy on returned windows scored " +
      percent(swap.answered) +
      " overall. Counting misses during selection scored " +
      percent(swap.opportunity) +
      " across the same 144 swaps.",
  );
}
get("comparison").addEventListener("change", display);
get("features").addEventListener("change", display);
window.addEventListener("pageshow", display);
display();
