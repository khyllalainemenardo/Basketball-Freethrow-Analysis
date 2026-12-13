"use strict";
const params = new URLSearchParams(location.search);
const run = params.get("run");
const evaluation = params.get("evaluation");
const el = (id) => document.getElementById(id);
const node = (tag, value) => {
  const n = document.createElement(tag);
  n.textContent = value ?? "";
  return n;
};
const round = (value) => Math.round(value * 10) / 10;
function estimate(row) {
  if (row.estimate == null) return "NA";
  return round(row.estimate) + (row.unit === "deg" ? "°" : "");
}
function approved(row) {
  if (row.reference_min == null || row.reference_max == null) return "NA";
  return round(row.reference_min) + "–" + round(row.reference_max) + "°";
}
function comparison(row) {
  if (row.within_reference === true) return "Within approved range";
  if (row.within_reference === false) return "Outside approved range";
  return "NA";
}
function table(rows) {
  const t = node("table");
  const head = t.createTHead().insertRow();
  for (const label of [
    "Phase",
    "Measure",
    "Estimate",
    "Approved range",
    "Comparison",
  ])
    head.append(node("th", label));
  const body = t.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const value of [
      row.phase,
      row.measure,
      estimate(row),
      approved(row),
      comparison(row),
    ])
      tr.insertCell().textContent = value;
  }
  return t;
}
function render(data) {
  el("context").textContent = [
    data.clip,
    data.hand + " hand",
    data.model,
    data.view,
    data.analysed_fps + " FPS",
  ].join(" · ");
  const p = el("report");
  p.replaceChildren(
    node("p", data.disclaimer),
    node("p", "NA means the model could not measure that phase or joint reliably."),
  );
  if (data.benchmark) {
    p.append(
      node("h2", "Optional approved reference ranges"),
      node(
        "p",
        "Experimental comparison only. " +
          (data.benchmark.citations ?? []).join("; ") +
          ". Not an ideal form and not an approved SRS baseline.",
      ),
    );
  }
  p.append(node("h2", "Measurements by phase"));
  p.append(table(data.measurements ?? []));
  p.append(node("h2", "Limitations"));
  const list = node("ul");
  for (const item of data.limitations ?? []) list.append(node("li", item));
  p.append(list);
  const print = node("button", "Print report / save PDF");
  print.onclick = () => window.print();
  p.append(print);
}
(async () => {
  if (!run || !evaluation)
    throw Error("Open this page from a saved evaluation report.");
  const response = await fetch(
    "/api/research/" +
      encodeURIComponent(run) +
      "/coach-report?evaluation=" +
      encodeURIComponent(evaluation),
  );
  if (!response.ok) {
    const detail = (await response.json()).detail;
    throw Error(typeof detail === "string" ? detail : "Report unavailable");
  }
  render(await response.json());
})().catch((error) => {
  el("notice").textContent = error.message;
});
