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
    "Difference from reviewed angle",
    "Published range",
    "Literature comparison",
  ])
    head.append(node("th", label));
  const body = t.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const value of [
      row.phase,
      row.measure.replaceAll("_", " "),
      estimate(row),
      row.error == null ? "NA" : round(row.error) + "°",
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
  const container = node("div");
  container.className="coach-table";
  container.append(table(data.measurements ?? []));
  p.append(container);
  if (data.assessment) {
    const a = data.assessment, primary = a.timing[0];
    p.append(node("h2", "Release and elbow height"), node("p", a.limitation),
      node("p", primary.estimated_frame == null ? "The model found no unique release candidate."
        : "Estimated release at frame " + primary.estimated_frame + ". Reviewed frame: " + (primary.reviewed_frame ?? "NA") + "."));
    for (const row of a.observations.filter(r => r.run_id === primary.run_id && r.measure === "normalized_elbow_height"))
      p.append(node("p", row.phase.replaceAll("_", " ") + ": elbow height " + (row.estimate == null ? "NA" : Math.round(row.estimate * 100) + "% of standing height above the floor")));
    const viewer = node("a", "Review the shooting arm frame by frame");
    viewer.href = "/#run=" + encodeURIComponent(run);
    if(data.can_view_video)p.append(viewer);
  }
  p.append(node("h2", "Limitations"));
  const list = node("ul");
  for (const item of data.limitations ?? []) list.append(node("li", item));
  p.append(list);
  const print = node("button", "Print report / save PDF");
  print.onclick = () => window.print();
  p.append(print);
}
async function listReports() {
  const response = await fetch("/api/tasks");
  if (response.status === 401) {
    location.replace("/workstation.html");
    return;
  }
  if (!response.ok) throw Error("Your reports could not be loaded.");
  const tasks = await response.json();
  el("report-list").hidden = false;
  el("reports").replaceChildren(
    ...tasks.map((task) => {
      const item = node("li"), link = node("a", task.label);
      link.href = task.url;
      item.append(link);
      return item;
    }),
  );
  if (!tasks.length) el("reports").replaceChildren(node("li", "No reports have been shared with you yet."));
}

// Sign out from this page too, then return to the sign-in page.
document.getElementById("logout").onclick = async () => {
  await fetch("/api/logout", { method: "POST" });
  location.assign("/workstation.html");
};
(async () => {
  if (!run || !evaluation) return listReports();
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
