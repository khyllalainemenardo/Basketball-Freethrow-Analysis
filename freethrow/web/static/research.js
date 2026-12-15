"use strict";
const el = (id) => document.getElementById(id);
const run = new URLSearchParams(location.search).get("run");
const base = "/api/research/" + encodeURIComponent(run);
const benchBase = "/api/benchmarks";
const backHref = run ? "index.html#run=" + encodeURIComponent(run) : "index.html";
const backLink = document.getElementById("back-to-run");
const backLinkInline = document.getElementById("back-to-run-inline");
if (backLink) backLink.href = backHref;
if (backLinkInline) backLinkInline.href = backHref;
const drafts = {};
let data;
const node = (tag, value) => {
  const n = document.createElement(tag);
  n.textContent = value ?? "";
  return n;
};
function options(id, items) {
  el(id).replaceChildren(
    ...items.map(([value, label]) => new Option(label, value)),
  );
}
async function request(path = "", method = "GET", body) {
  const opts = { method };
  if (body instanceof FormData) opts.body = body;
  else if (body) {
    opts.headers = { "Content-Type": "application/json" };
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(base + path, opts);
  if (!res.ok) {
    const detail = (await res.json()).detail;
    throw Error(typeof detail === "string" ? detail : "Invalid request");
  }
  return res.json();
}
async function benchRequest(path = "", method = "GET", body) {
  const opts = { method };
  if (body instanceof FormData) opts.body = body;
  if (method === "POST") {
    opts.headers = { "X-Range-Import-Key": el("range-key").value };
    el("range-key").value = "";
  }
  const res = await fetch(benchBase + path, opts);
  if (!res.ok) {
    const detail = (await res.json()).detail;
    throw Error(typeof detail === "string" ? detail : "Invalid request");
  }
  return res.json();
}
function action(id, fn) {
  el(id).onclick = async () => {
    el(id).disabled = true;
    try {
      el("notice").textContent = "";
      await fn();
    } catch (e) {
      el("notice").textContent = e.message;
    } finally {
      el(id).disabled = false;
    }
  };
}
async function refresh() {
  data = await request();
  const blind = data.role === "annotator";
  const benches = blind ? [] : await benchRequest();
  if (blind || data.role === "reviewer") {
    for (const section of document.querySelectorAll("main section")) {
      const title = section.querySelector("h2")?.textContent || "";
      const allowed = blind ? ["Independent annotation"] : ["Reference versions","Annotator agreement"];
      section.hidden = !allowed.includes(title);
    }
  }
  // The server records annotators and reviewers under their own account.
  if (blind || data.role === "reviewer") {
    for (const id of ["rater", "code"]) { el(id).value = data.actor; el(id).readOnly = true; }
  }

  const s = data.settings;
  el("context").textContent = [
    s.clip,
    s.hand + " hand",
    s.model,
    s.analysed_fps ? s.analysed_fps + " FPS" : "",
  ].filter(Boolean).join(" · ");
  options(
    "others",
    data.candidates.map((c) => [
      c.job,
      c.model + " · " + c.fps + " FPS · " + c.job,
    ]),
  );
  el("agreements").replaceChildren(
    ...data.agreements.map((id) => {
      const li = node("li"),
        a = node("a", "Agreement " + id.slice(0, 8) + " · JSON");
      a.href = base + "/agreements/" + id;
      li.append(a);
      return li;
    }),
  );
  const refs = data.references.map((r) => [
    r.id,
    r.code + " · " + r.id.slice(0, 8),
  ]);
  for (const [id, kind] of [
    ["first", "independent"],
    ["second", "independent"],
    ["reviewed", "reviewed"],
  ])
    options(
      id,
      refs.filter((_, i) => data.references[i].kind === kind),
    );
  el("second").selectedIndex = Math.min(1, el("second").length - 1);
  options(
    "saved",
    data.reports.map((id) => [id, id.slice(0, 12)]),
  );
  options("review-agreement",[["","External reviewed source"],...data.agreements.map(id=>[id,id.slice(0,12)])]);
  options("benchmark", [
    ["", "No approved ranges"],
    ...benches.map((meta) => [
      meta.id,
      (meta.citations[0] ?? "approved ranges") + " · " + meta.id.slice(0, 8),
    ]),
  ]);
  el("benches").replaceChildren(
    ...benches.map((meta) => {
      const li = node(
        "li",
        `${meta.ranges} range(s) · ${meta.citations.join("; ")} · `,
      );
      const a = node("a", "CSV");
      a.href = benchBase + "/" + meta.id + "/ranges.csv";
      li.append(a);
      return li;
    }),
  );
  el("refs").replaceChildren(
    ...data.references.map((r) => {
      const li = node("li", r.kind + " · ");
      const a = node("a", r.code + " · " + r.id.slice(0, 8) + " CSV");
      a.href = base + "/references/" + r.id;
      li.append(a);
      return li;
    }),
  );
}
function selected() {
  return drafts[el("phase").value];
}
function marks() {
  const values = Object.entries(selected()?.points ?? {});
  el("points").replaceChildren(
    ...values.map(([joint, [x, y]]) => {
      const point = node("span");
      point.title = joint;
      point.style.left = (100 * x) / data.settings.width + "%";
      point.style.top = (100 * y) / data.settings.height + "%";
      return point;
    }),
  );
  el("marked").textContent = Object.entries(selected()?.points ?? {})
    .map(([k, v]) => k + " (" + v.join(", ") + ")")
    .join(" · ");
}
function displayFrame() {
  el("plain").src = base + "/frame/" + Number(el("frame").value);
  marks();
}
el("phase").onchange = () => {
  el("frame").value = selected()?.frame ?? Number(el("frame").min);
  displayFrame();
};
el("frame").onchange = () => {
  const d = selected();
  if (d && d.frame !== Number(el("frame").value))
    delete drafts[el("phase").value];
  displayFrame();
};
el("plain").onclick = (e) => {
  const img = e.target,
    frame = Number(el("frame").value);
  if (
    !img.complete ||
    !img.naturalWidth ||
    !img.currentSrc.endsWith("/frame/" + frame)
  )
    return;
  const box = img.getBoundingClientRect(),
    phase = el("phase").value;
  if (!drafts[phase] || drafts[phase].frame !== frame)
    drafts[phase] = { frame, points: {} };
  drafts[phase].points[el("joint").value] = [
    Math.floor(((e.clientX - box.left) * img.naturalWidth) / box.width),
    Math.floor(((e.clientY - box.top) * img.naturalHeight) / box.height),
  ];
  marks();
};
el("mark-phase").onclick = () => {
  const phase = el("phase").value,
    frame = Number(el("frame").value);
  if (!drafts[phase] || drafts[phase].frame !== frame)
    drafts[phase] = { frame, points: {} };
  marks();
  el("notice").textContent = "Selected frame " + frame + " for " + phase;
};
el("clear").onclick = () => {
  if (selected()) delete selected().points[el("joint").value];
  marks();
};
async function store(file, kind, code) {
  if (!file || !code)
    throw Error("Select a file and enter a coded identifier.");
  const form = new FormData();
  form.append("file", file, "labels.csv");
  form.append("kind", kind);
  if (kind === "reviewed") {form.append("decision", el("decision").value);form.append("agreement_id",el("review-agreement").value); }
  form.append("code", code);
  const r = await request("/references", "POST", form);
  await refresh();
  el("notice").textContent = "Saved version " + r.id;
}
action("save", async () => {
  const s = data.settings,
    cols = [
      "clip",
      "phase",
      "source_frame",
      ...data.joints.flatMap((j) => [j + "_x", j + "_y"]),
      "source_sha256",
      "width",
      "height",
      "hand",
    ];
  const rows = Object.entries(drafts).map(([phase, d]) => [
    s.clip,
    phase,
    d.frame,
    ...data.joints.flatMap((j) => d.points[j] ?? ["", ""]),
    s.source_sha256,
    s.width,
    s.height,
    s.hand,
  ]);
  if (!rows.length) throw Error("Mark a phase first.");
  const csv = [cols, ...rows]
    .map((row) =>
      row.map((v) => '"' + String(v).replaceAll('"', '""') + '"').join(","),
    )
    .join("\n");
  await store(new Blob([csv]), "independent", el("rater").value);
  for (const key of Object.keys(drafts)) delete drafts[key];
  marks();
});
action("import", () =>
  store(el("csv").files[0], el("kind").value, el("code").value),
);
action("import-bench", async () => {
  const file = el("bench-csv").files[0];
  if (!file) throw Error("Select an approved-reference CSV.");
  const form = new FormData();
  form.append("file", file, "ranges.csv");
  const saved = await benchRequest("", "POST", form);
  await refresh();
  el("notice").textContent = "Saved approved ranges " + saved.id;
});
function table(parent, rows, columns, bar) {
  const t = node("table"),
    head = t.createTHead().insertRow();
  for (const k of columns) head.append(node("th", k.replaceAll("_", " ")));
  const body = t.createTBody();
  for (const r of rows) {
    const tr = body.insertRow();
    for (const k of columns) {
      const td = tr.insertCell(),
        v = r[k];
      td.textContent =
        typeof v === "number" ? String(Math.round(v * 100) / 100) : (v ?? "NA");
      if (k === bar && v != null) {
        const meter = node("meter");
        meter.min = 0;
        meter.max = Math.max(
          1,
          ...rows
            .filter((x) => x.unit === r.unit)
            .map((x) => Math.abs(x[k] ?? 0)),
        );
        meter.value = Math.abs(v);
        td.append(" ", meter);
      }
    }
  }
  parent.append(t);
}
action("agree", async () => {
  const r = await request("/agreement", "POST", {
    first: el("first").value,
    second: el("second").value,
    max_pixels: el("max-px").value === "" ? null : Number(el("max-px").value),
    max_degrees:
      el("max-deg").value === "" ? null : Number(el("max-deg").value),
  });
  await refresh();
  el("differences").replaceChildren(node("p",r.scope));
  table(el("differences"),Object.entries(r.statistics).map(([measure,stats])=>({measure,...stats})),["measure","n","icc_a1","bias","lower_loa","upper_loa"]);
  table(el("differences"), r.differences, [
    "phase",
    "measure",
    "first",
    "second",
    "size",
    "unit",
    "note",
  ]);
});
function render(r) {
  const p = el("report");
  p.replaceChildren(
    node("h2", "Accuracy report"),
    node(
      "p",
      r.settings.model +
        " · Reviewed version " +
        r.reference.id +
        " · " +
        r.limitation,
    ),
  );
  if (r.assessment) {
    const a = r.assessment;
    p.append(node("h3", "Shooting assessment"), node("p", a.limitation),
      node("p", "Each phase uses the reviewed frame unless marked estimated release. A range describes the cited study. NA means the required points, view or scale were unavailable."));
    table(p, a.observations, ["model", "phase", "frame", "measure", "estimate", "unit", "context", "low", "high", "source", "limitations"]);
    p.append(node("h3", "Experimental release timing"), node("p", a.release_rule));
    table(p, a.timing, ["model", "estimated_frame", "reviewed_frame", "signed_frames", "absolute_ms", "analysed_intervals", "status"]);
  }
  p.append(node("p", r.recommendation));
  p.append(
    node(
      "p",
      "MAE, RMSE and bias use available pairs per run. Common metrics use identical measured observations in every selected run. Pixel errors are distances. Confidence thresholds are specific to each model.",
    ),
  );
  p.append(node("h3", "Configurations"));
  table(p, r.runs, [
    "model",
    "view",
    "hand",
    "analysed_fps",
    "min_confidence",
    "inference_seconds",
    "processing_seconds",
  ]);
  p.append(node("h3", "Errors on common observations"));
  table(
    p,
    r.summary,
    [
      "model",
      "fps",
      "measure",
      "unit",
      "common_n",
      "common_mae",
      "common_rmse",
      "common_bias",
    ],
    "common_mae",
  );
  p.append(node("h3", "Available-pair errors"));
  table(p, r.summary, [
    "model",
    "fps",
    "measure",
    "unit",
    "measured",
    "mean_normalized_pixel_error",
    "mae",
    "rmse",
    "bias",
  ]);
  p.append(node("h3", "Coverage by measurement"));
  table(p, r.summary, [
    "model",
    "fps",
    "measure",
    "eligible",
    "sampled",
    "measured",
    "skipped",
    "unavailable",
    "overall_percent",
    "sampled_percent",
  ]);
  p.append(node("h3", "Approved reference comparison (optional)"));
  if (!r.benchmark) {
    p.append(
      node(
        "p",
        "No approved ranges were selected. Existing accuracy metrics are unchanged.",
      ),
    );
  } else {
    p.append(
      node(
        "p",
        "Experimental ranges · " +
          (r.benchmark.citations ?? []).join("; ") +
          ". Within/outside is descriptive only and is not an ideal-form score.",
      ),
    );
    table(
      p,
      r.rows.filter((row) => row.within_reference != null),
      [
        "model",
        "fps",
        "phase",
        "measure",
        "estimate",
        "reference_min",
        "reference_max",
        "within_reference",
      ],
    );
    p.append(node("h3", "Approved-reference counts"));
    table(p, r.summary, [
      "model",
      "fps",
      "measure",
      "reference_n",
      "within_reference_n",
      "outside_reference_n",
    ]);
  }
  p.append(node("h3", "Shooting phases"));
  const filter = node("select"),
    phaseTable = node("div");
  filter.setAttribute("aria-label", "Filter shooting phase");
  filter.append(
    new Option("All phases", ""),
    ...Array.from(
      new Set(r.rows.map((row) => row.phase)),
      (v) => new Option(v, v),
    ),
  );
  p.append(filter, phaseTable);
  const draw = () => {
    phaseTable.replaceChildren();
    table(
      phaseTable,
      r.rows.filter((row) => !filter.value || row.phase === filter.value),
      [
        "model",
        "fps",
        "common_pair",
        "phase",
        "frame",
        "measure",
        "unit",
        "reference",
        "estimate",
        "error",
        "status",
      ],
      "error",
    );
  };
  filter.onchange = draw;
  draw();
  for (const name of ["pairs.csv", "summary.csv", "report.json", ...(r.assessment ? ["assessment.csv", "timing.csv"] : [])]) {
    const a = node("a", name);
    a.href = base + "/evaluations/" + r.id + "/" + name;
    p.append(a, " ");
  }
  const print = node("button", "Print report / save PDF");
  print.onclick = () => window.print();
  const coach = node("a", "Coach report");
  coach.href =
    "/coach.html?run=" +
    encodeURIComponent(run) +
    "&evaluation=" +
    encodeURIComponent(r.id);
  p.append(print, " ", coach);
}
action("evaluate", async () => {
  const result = await request("/evaluations", "POST", {
    reference: el("reviewed").value,
    participant_height_px: el("participant-height").value === "" ? null : Number(el("participant-height").value),
    floor_y_px: el("floor-line").value === "" ? null : Number(el("floor-line").value),
    additional_runs: Array.from(el("others").selectedOptions, (o) => o.value),
    benchmark: el("benchmark").value || null,
  });
  await refresh();
  render(result);
});
action("load", async () =>
  render(await request("/evaluations/" + el("saved").value + "/report.json")),
);
(async () => {
  await refresh();
  options(
    "joint",
    data.joints.map((j) => [j, j]),
  );
  options(
    "phase",
    data.phases.map((p) => [p, p.replaceAll("_", " ")]),
  );
  el("frame").min = data.settings.first_frame ?? 0;
  el("frame").max = data.settings.last_frame ?? data.frame_count - 1;
  el("frame").value=el("frame").min;
  displayFrame();
})().catch((e) => (el("notice").textContent = e.message));

// Sign out from this page too, then return to the sign-in page.
document.getElementById("logout").onclick = async () => {
  await fetch("/api/logout", { method: "POST" });
  location.assign("/workstation.html");
};
