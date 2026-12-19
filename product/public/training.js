const by = id => document.getElementById(id);
const pct = n => n.toFixed(2) + "%";
const signed = n => (n > 0 ? "+" : "") + n.toFixed(2);
const names = {source:"Original", pool:"Pooled"};
const labels = ["Walking","Upstairs","Downstairs","Sitting","Standing"];
const number = n => n.toLocaleString("en-US");
function add(box, tag, text = "", cls = "") {
  const item = document.createElement(tag);
  item.textContent = text;
  if (cls) item.className = cls;
  box.append(item);
  return item;
}

function show(data) {
  const form = new FormData(document.querySelector("form"));
  const f = form.get("features");
  const key = form.get("basis");
  const a = data.primary[f][key], b = data.primary[f].local;
  const diff = b.mean_person_accuracy_pct - a.mean_person_accuracy_pct;
  by("accuracy").textContent = pct(b.mean_person_accuracy_pct);
  by("overall").textContent = "Local only · " + signed(diff) + " points";
  by("reference").textContent = names[key] + " training reached " + pct(a.mean_person_accuracy_pct) + ".";
  by("baseline").textContent = names[key];
  by("column").textContent = names[key];
  by("counts").replaceChildren();
  by("chart").replaceChildren();
  const differences = b.recall_pct.map((n,i)=>n-a.recall_pct[i]);
  const best = differences.indexOf(Math.max(...differences));
  const worst = differences.indexOf(Math.min(...differences));
  by("contrast").textContent = `${labels[best]} gained the most (${signed(differences[best])} points). ${labels[worst]} changed by ${signed(differences[worst])} points.`;
  labels.forEach((title,i) => {
    const group = add(by("chart"),"div");
    const heading = add(group,"div","","item");
    add(heading,"span",title);
    add(heading,"strong",pct(a.recall_pct[i]) + " vs " + pct(b.recall_pct[i]));
    for (const r of [a,b]) {
      const track = add(group,"div","","track");
      track.setAttribute("aria-hidden","true");
      add(track,"i").style.width = r.recall_pct[i] + "%";
    }
    const tr = add(by("counts"),"tr");
    add(tr,"th",title).scope = "row";
    for (const v of [a.hits[i], b.hits[i], data.windows_by_activity[i]]) add(tr,"td",number(v));
  });
  const trials = data.assignment_sensitivity[f];
  const range = trials.mean_person_accuracy_pct_range.local;
  const point = data.fixed_panel[f].paired["local_minus_"+key];
  by("context").textContent = (f==="all"
    ? "This set retains acceleration along each phone axis."
    : "These eight features remove the effect of rotating the phone.") +
    " The chart counts windows within each activity. The overall score averages individual accuracies.";
  by("turns").textContent = `Local accuracy ranged from ${pct(range[0])} to ${pct(range[1])}. Local training beat ${names[key].toLowerCase()} training in ${trials["local_beats_"+key]} of ${trials.assignments} assignments.`;
  by("fixed").textContent = `Local training gained ${signed(point.delta_pp)} percentage points over ${names[key].toLowerCase()} training. The interval runs from ${signed(point.ci95_pp[0])} to ${signed(point.ci95_pp[1])} points.`;
}

try {
  const response = await fetch("./training.json");
  if (!response.ok) throw Error("Missing study");
  const data = await response.json();
  if (data.participants !== 24 || data.windows !== 9829 || data.activities.join() !== "walking,upstairs,downstairs,sitting,standing") throw Error("Unexpected study");
  for (const f of ["all","invariant"]) {
    for (const method of ["local","pool","source"]) {
      const r = data.primary[f][method];
      if (r.hits.length!==5 || r.hits.reduce((x,y)=>x+y,0)!==r.correct ||
          r.hits.some((v,i)=>!Number.isInteger(v)||v<0||v>data.windows_by_activity[i]||
          !(Math.abs(100*v/data.windows_by_activity[i]-r.recall_pct[i])<0.000001))) throw Error("Check results");
    }
  }
  show(data);
  document.querySelector("form").onchange = () => show(data);
  by("notice").hidden = true;
  by("choose").hidden = by("robustness").hidden = false;
} catch {
  by("notice").textContent = "Results could not be loaded. Read the methods and tables using the link below.";
}
