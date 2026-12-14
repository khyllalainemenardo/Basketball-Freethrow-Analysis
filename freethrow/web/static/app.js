"use strict";

const $ = (id) => document.getElementById(id);

const ANGLES = {
  knee_flexion: ["Knee bend", "0° is a straight leg.", ["hip", "knee", "ankle"]],
  hip_flexion: ["Hip bend", "0° is standing upright.", ["shoulder", "hip", "knee"]],
  elbow_angle: ["Elbow angle", "180° is a straight arm.", ["shoulder", "elbow", "wrist"]],
  shoulder_angle: ["Shoulder angle", "0° is the arm hanging down.", ["hip", "shoulder", "elbow"]],
  forearm_from_vertical: ["Forearm tilt", "0° is pointing straight up.", ["elbow", "wrist"]],
};
const BONES = [["shoulder", "elbow"], ["elbow", "wrist"], ["shoulder", "hip"], ["hip", "knee"], ["knee", "ankle"]];

// Text is always set with textContent, so a file name can never act as HTML.
function make(tag, text, className) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function svg(parent, tag, attributes) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  parent.append(element);
  return element;
}

async function api(path, options) {
  let response;
  try {
    response = await fetch(`/api/runs${path}`, options);
  } catch {
    throw new Error("The website has stopped. Start it again with: uv run freethrow web");
  }
  if (response.status === 204) return null;
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : "Please check the form and try again");
  }
  return body;
}

function show(id, message) {
  $(id).textContent = message;
  $(id).hidden = !message;
}

/* ---------- Home page ---------- */

// Joints MediaPipe returned for the sample photo, as fractions of its width and height.
const PHOTO = {
  right: { shoulder: [.4394, .4971], elbow: [.4501, .4616], wrist: [.449, .4286], hip: [.4358, .6139], knee: [.4305, .6992], ankle: [.4403, .7745] },
  left: { shoulder: [.4029, .5119], elbow: [.3955, .568], wrist: [.3984, .6093], hip: [.4129, .614], knee: [.4106, .697], ankle: [.3991, .7744] },
};

function drawPhotoPose() {
  const picture = $("photo-pose");
  const lines = [];
  for (const side of Object.values(PHOTO)) for (const [a, b] of BONES) lines.push([side[a], side[b]]);
  for (const joint of ["shoulder", "hip"]) lines.push([PHOTO.left[joint], PHOTO.right[joint]]);
  for (const [colour, width] of [["#1d1a1b", 11], ["#ffd23f", 6]]) {
    for (const [a, b] of lines) {
      svg(picture, "line", { x1: a[0] * 1600, y1: a[1] * 900, x2: b[0] * 1600, y2: b[1] * 900, stroke: colour, "stroke-width": width, "stroke-linecap": "round" });
    }
  }
  for (const side of Object.values(PHOTO)) for (const [x, y] of Object.values(side)) {
    svg(picture, "circle", { cx: x * 1600, cy: y * 900, r: 8, fill: "#fff", stroke: "#1d1a1b", "stroke-width": 3 });
  }
}

function drawAngleList() {
  const body = { wrist: [70, 16], elbow: [84, 52], shoulder: [52, 62], hip: [44, 112], knee: [66, 146], ankle: [50, 184] };
  const list = $("angle-list");
  const dots = $("angles-dots");
  const entries = Object.values(ANGLES);
  entries.forEach(([name, meaning, joints]) => {
    const item = make("li", null, "angle-card");
    const picture = svg(item, "svg", { viewBox: "20 0 90 195", "aria-hidden": "true", focusable: "false" });
    svg(picture, "circle", { cx: 58, cy: 36, r: 12, fill: "#cfc6c8" });
    svg(picture, "path", { d: "M50 184h16", stroke: "#cfc6c8", "stroke-width": 8, "stroke-linecap": "round" });
    const used = ([a, b]) => joints.includes(a) && joints.includes(b);
    for (const bone of [...BONES].sort((a, b) => used(a) - used(b))) {
      const [[x1, y1], [x2, y2]] = bone.map((joint) => body[joint]);
      svg(picture, "line", { x1, y1, x2, y2, stroke: used(bone) ? "#a12a45" : "#cfc6c8", "stroke-width": 8, "stroke-linecap": "round" });
    }
    if (joints.length === 2) {
      svg(picture, "line", { x1: 84, y1: 52, x2: 84, y2: 4, stroke: "#1d1a1b", "stroke-width": 1.5, "stroke-dasharray": "4 3" });
    }
    const [cx, cy] = body[joints.length === 2 ? "elbow" : joints[1]];
    svg(picture, "circle", { cx, cy, r: 6, fill: "#ffd23f", stroke: "#1d1a1b", "stroke-width": 2 });
    item.append(make("h3", name), make("p", meaning));
    list.append(item);
  });

  const track = $("angles-carousel");
  if (!track) return;

  const cards = () => [...list.children];
  const gap = () => parseFloat(getComputedStyle(list).columnGap || getComputedStyle(list).gap || "20") || 20;
  const step = () => {
    const card = cards()[0];
    return card ? card.getBoundingClientRect().width + gap() : track.clientWidth;
  };
  const maxIndex = () => {
    const cardW = step() - gap();
    const visible = cardW > 0 ? Math.max(1, Math.round((track.clientWidth + gap()) / (cardW + gap()))) : 1;
    return Math.max(0, cards().length - visible);
  };
  const activeIndex = () => {
    const s = step();
    return s > 0 ? Math.max(0, Math.min(maxIndex(), Math.round(track.scrollLeft / s))) : 0;
  };
  function buildDots() {
    dots.replaceChildren();
    const count = maxIndex() + 1;
    for (let i = 0; i < count; i++) {
      const dot = make("button", null, "carousel-dot");
      dot.type = "button";
      dot.setAttribute("aria-label", `Go to position ${i + 1}`);
      dot.addEventListener("click", () => { stop(); scrollToAngle(i); start(); });
      dots.append(dot);
    }
  }
  const update = () => {
    const index = activeIndex();
    [...dots.children].forEach((dot, i) => {
      const on = i === index;
      dot.classList.toggle("active", on);
      dot.setAttribute("aria-current", on ? "true" : "false");
    });
  };
  function scrollToAngle(index) {
    const s = step();
    const last = maxIndex();
    const target = last < 0 ? 0 : ((index % (last + 1)) + (last + 1)) % (last + 1);
    track.scrollTo({ left: target * s, behavior: "smooth" });
  }

  let autoTimer = 0;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  const stop = () => { clearInterval(autoTimer); autoTimer = 0; };
  const start = () => {
    stop();
    if (reduced.matches || maxIndex() <= 0) return;
    autoTimer = setInterval(() => {
      const next = activeIndex() + 1;
      scrollToAngle(next > maxIndex() ? 0 : next);
    }, 3500);
  };

  track.addEventListener("scroll", () => window.requestAnimationFrame(update), { passive: true });
  window.addEventListener("resize", () => { buildDots(); update(); start(); });
  track.addEventListener("mouseenter", stop);
  track.addEventListener("mouseleave", start);
  track.addEventListener("focusin", stop);
  track.addEventListener("focusout", start);
  track.addEventListener("touchstart", stop, { passive: true });
  track.addEventListener("touchend", start, { passive: true });
  track.tabIndex = 0;
  track.setAttribute("role", "region");
  track.setAttribute("aria-label", "Angle cards");
  track.addEventListener("keydown", (event) => {
    if (event.key === "ArrowRight") { event.preventDefault(); stop(); scrollToAngle(activeIndex() + 1); }
    if (event.key === "ArrowLeft") { event.preventDefault(); stop(); scrollToAngle(activeIndex() - 1); }
  });
  reduced.addEventListener?.("change", start);
  buildDots();
  update();
  start();
}

const STATES = { waiting: "Waiting", done: "Ready", failed: "Failed" };
const stateText = (run) => STATES[run.state] ?? `Analysing, ${Math.round(run.progress * 100)}%`;
const aboutText = (run) => `${run.model} · ${run.view} · ${run.hand === "right" ? "Right" : "Left"}-handed shot, added ${new Date(run.added).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}`;
const stateClass = (run) => run.state === "done" ? "is-done" : run.state === "failed" ? "is-failed" : "is-running";

async function drawRuns() {
  let runs;
  try {
    runs = await api("");
  } catch (error) {
    $("no-runs").textContent = error.message;
    $("no-runs").hidden = false;
    if ($("runs-count")) $("runs-count").textContent = "";
    return;
  }
  $("runs").replaceChildren(...runs.map((run) => {
    const item = make("li", null, "run-card");

    const main = make("a", null, "run-main");
    main.href = `#run=${run.id}`;
    main.append(make("span", run.name, "run-name"), make("span", aboutText(run), "run-meta"));

    const side = make("div", null, "run-side");
    side.append(make("span", stateText(run), `run-state ${stateClass(run)}`));
    if (run.state === "done") {
      const annotate = make("a", "Annotate plain frames", "run-annotate");
      annotate.href = "research.html?run=" + run.id;
      side.append(annotate);
    }

    item.append(main, side);
    return item;
  }));
  $("no-runs").hidden = runs.length > 0;
  if ($("runs-count")) $("runs-count").textContent = runs.length ? `${runs.length} saved` : "";
  if (runs.some((run) => run.state === "running" || run.state === "waiting")) timer = setTimeout(drawRuns, 2000);
}

function showFile() {
  const file = $("file").files[0];
  $("file-name").textContent = file ? file.name : "Choose a video";
  $("file-info").textContent = file ? `${(file.size / 1024 ** 2).toFixed(1)} MB` : "MP4 or MOV, up to 500 MB";
}

$("file").addEventListener("change", showFile);
for (const [event, over] of [["dragover", true], ["dragleave", false], ["drop", false]]) {
  $("file").addEventListener(event, () => $("file").parentElement.classList.toggle("over", over));
}
$("show-pose").addEventListener("change", (event) => { $("photo-pose").style.display = event.target.checked ? "" : "none"; });
// The page still works if the photo is not there.
$("photo").querySelector("img").addEventListener("error", () => { $("photo").hidden = true; });

fetch("/api/models").then(r=>r.json()).then(m=>{ $("movenet").disabled=!m.movenet; if(!m.movenet)$("model-hint").textContent="Enable MoveNet with uv sync --extra movenet"; }).catch(()=>{});

$("add").addEventListener("submit", async (event) => {
  event.preventDefault();
  show("add-error", "");
  $("submit").disabled = true;
  $("submit").textContent = "Adding the clip…";
  try {
    const form = new FormData(event.target);
    const models = form.getAll("models");
    if (!models.length) throw Error("Select at least one model.");
    const runs = [];
    for (const model of models) {
      form.set("model", model);
      form.set("min_confidence", $("cut-"+model).value);
      runs.push(await api("", {method:"POST", body:form}));
    }
    const run = runs[0];
    event.target.reset(); // also clears the consent box, so it is confirmed for every clip
    showFile();
    location.hash = `run=${run.id}`;
  } catch (error) {
    show("add-error", error.message);
  }
  $("submit").disabled = false;
  $("submit").textContent = "Analyse clip";
});

/* ---------- Result page ---------- */

const video = $("video");
const canvas = $("skeleton");
const preview = $("frame-preview");
let frameMode = false;
let timer = 0;
let opened = null; // id of the clip on screen
let frames = [];
let current = 0; // index in frames
let charts = [];

async function openRun(id) {
  let run;
  try {
    run = await api(`/${id}`);
    if (id !== opened) return;
    const busy = run.state === "running" || run.state === "waiting";
    $("r-name").textContent = run.name;
    $("r-about").textContent = aboutText(run);
    $("r-wait").hidden = !busy;
    $("r-state").textContent = run.state === "waiting" ? "Waiting for another clip to finish" : stateText(run);
    $("r-progress").value = run.progress;
    $("delete").hidden = busy;
    show("r-error", run.state === "failed" ? `This clip could not be analysed. ${run.error}` : "");
    if (busy) timer = setTimeout(openRun, 1000, id);
    if (run.state === "done") {
      const result = await api(`/${id}/result`);
      if (id === opened) showResult(id, result);
    }
  } catch (error) {
    $("r-wait").hidden = true;
    show("r-error", error.message);
  }
}

function showResult(id, result) {
  $("research-link").href = "research.html?run=" + id;
  const s = result.settings;
  $("r-about").textContent = [s.model, s.hand+" hand", s.view, s.analysed_fps+" FPS",
    "threshold "+s.min_confidence, s.processing_seconds == null ? "" : s.processing_seconds.toFixed(2)+" s processing"].filter(Boolean).join(" · ");
  frames = result.frames;
  current = 0;
  canvas.width = result.settings.width;
  canvas.height = result.settings.height;
  $("r-done").hidden = false;
  $("video-error").hidden = true;
  frameMode = false;
  video.hidden = false;
  preview.hidden = true;
  canvas.hidden = false;
  $("play").disabled = false;
  video.src = `/api/runs/${id}/clip`;
  $("get-angles").href = `/api/runs/${id}/measurements.csv`;
  $("get-joints").href = `/api/runs/${id}/keypoints.csv`;
  $("numbers").open = false;
  $("table").replaceChildren();
  $("seek").max = frames.length - 1;
  buildCharts();
  showFrame(0);
}

function nearest(time) {
  let low = 0, high = frames.length - 1;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (frames[middle].time_ms < time) low = middle + 1; else high = middle;
  }
  return low > 0 && time - frames[low - 1].time_ms < frames[low].time_ms - time ? low - 1 : low;
}

const degrees = (value) => (value == null ? "No value" : `${Math.round(value)}°`);

function showFrame(index) {
  current = index;
  const frame = frames[index];
  $("position").textContent = `Frame ${frame.frame}, ${(frame.time_ms / 1000).toFixed(2)} s`;
  $("seek").value = index;
  $("prev").disabled = index === 0;
  $("next").disabled = index === frames.length - 1;

  if (frameMode) {
    const path = `/api/runs/${opened}/frames/${frame.frame}.jpg`;
    if (preview.getAttribute("src") !== path) {
      preview.hidden = true;
      canvas.hidden = true;
      preview.src = path;
    }
  }
  const pen = canvas.getContext("2d");
  pen.clearRect(0, 0, canvas.width, canvas.height);
  if ($("show-skeleton").checked) {
    const size = Math.max(canvas.width, canvas.height) / 320;
    pen.lineCap = "round";
    for (const [colour, width] of [["#1d1a1b", 2.2 * size], ["#ffd23f", 1.2 * size]]) {
      pen.strokeStyle = colour;
      pen.lineWidth = width;
      for (const [a, b] of BONES) {
        if (!frame.joints[a] || !frame.joints[b]) continue;
        pen.beginPath();
        pen.moveTo(...frame.joints[a]);
        pen.lineTo(...frame.joints[b]);
        pen.stroke();
      }
    }
    pen.lineWidth = size / 2;
    pen.strokeStyle = "#1d1a1b";
    pen.fillStyle = "#fff";
    for (const [x, y] of Object.values(frame.joints)) {
      pen.beginPath();
      pen.arc(x, y, 1.6 * size, 0, 2 * Math.PI);
      pen.fill();
      pen.stroke();
    }
  }
  for (const chart of charts) chart.mark(index);
}

function seek(index) {
  index = Math.max(0, Math.min(frames.length - 1, index));
  video.pause();
  // Aim slightly inside the frame, because seeking to its exact start can show the one before.
  if (!frameMode) video.currentTime = frames[index].time_ms / 1000 + 0.002;
  showFrame(index);
}

// Keep the joints on the picture that is really on screen.
if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
  const onFrame = (_, { mediaTime }) => {
    if (!frameMode && frames.length) showFrame(nearest(mediaTime * 1000));
    video.requestVideoFrameCallback(onFrame);
  };
  video.requestVideoFrameCallback(onFrame);
} else {
  video.addEventListener("timeupdate", () => { if (!frameMode && frames.length) showFrame(nearest(video.currentTime * 1000)); });
}
video.addEventListener("error", () => {
  if (!opened || !frames.length || video.getAttribute("src") !== `/api/runs/${opened}/clip`) return;
  frameMode = true;
  video.hidden = true;
  $("play").disabled = true;
  show("video-error", "Video playback is unavailable. Use the frame controls to review the available estimates.");
  showFrame(current);
});
preview.addEventListener("load", () => {
  if (!frameMode || !opened || !frames.length) return;
  preview.hidden = false;
  canvas.hidden = false;
  show("video-error", "Frame review mode. Use the frame controls to inspect each estimate.");
});
preview.addEventListener("error", () => {
  if (!frameMode) return;
  preview.hidden = true;
  canvas.hidden = true;
  show("video-error", "This frame could not be displayed. Its available estimates are listed below.");
});
$("play").addEventListener("click", () => (video.paused ? video.play().catch(() => {}) : video.pause()));
for (const event of ["play", "pause", "emptied"]) {
  video.addEventListener(event, () => { $("play").textContent = video.paused ? "Play" : "Pause"; });
}
$("seek").addEventListener("input", (event) => seek(Number(event.target.value)));
$("prev").addEventListener("click", () => seek(current - 1));
$("next").addEventListener("click", () => seek(current + 1));
$("show-skeleton").addEventListener("change", () => showFrame(current));

// Five charts with the same time axis and the same 0-180 degree scale, so they can be compared.
const LEFT = 34, RIGHT = 8, TOP = 8, BOTTOM = 84;

function buildCharts() {
  const start = frames[0].time_ms;
  const length = Math.max(1, frames.at(-1).time_ms - start);
  charts = [];
  $("charts").replaceChildren(...Object.entries(ANGLES).map(([metric, [name]]) => {
    const box = make("div", null, "chart");
    const top = make("div");
    const reading = make("b");
    top.append(make("span", name), reading);
    box.append(top);
    const picture = svg(box, "svg", { role: "img", "aria-label": `${name} in degrees over time` });
    let width = 0, dot, playhead, hover = null;
    const x = (index) => LEFT + (frames[index].time_ms - start) / length * (width - LEFT - RIGHT);
    const y = (value) => BOTTOM - value / 180 * (BOTTOM - TOP);

    const mark = (index) => {
      if (!width) return;
      const at = hover ?? index;
      const value = frames[at].angles[metric];
      reading.textContent = degrees(value);
      playhead.setAttribute("transform", `translate(${x(at)})`);
      dot.setAttribute("visibility", value == null ? "hidden" : "visible");
      if (value != null) dot.setAttribute("transform", `translate(${x(at)} ${y(value)})`);
    };
    const draw = () => {
      width = picture.clientWidth;
      if (!width) return;
      picture.replaceChildren();
      for (const value of [0, 90, 180]) {
        svg(picture, "line", { x1: LEFT, x2: width - RIGHT, y1: y(value), y2: y(value), stroke: value ? "#e7e2e3" : "#bdb5b7" });
        svg(picture, "text", { x: LEFT - 6, y: y(value) + 4, "text-anchor": "end" }).textContent = value;
      }
      let path = "", pen = false;
      frames.forEach(({ angles }, index) => {
        const value = angles[metric];
        // Repeating the first point makes a single measured frame visible as a dot.
        if (value != null) path += pen ? `L${x(index)} ${y(value)}` : `M${x(index)} ${y(value)}L${x(index)} ${y(value)}`;
        pen = value != null;
      });
      playhead = svg(picture, "line", { y1: TOP, y2: BOTTOM, stroke: "#1d1a1b" });
      svg(picture, "path", { d: path, fill: "none", stroke: "#a12a45", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
      dot = svg(picture, "circle", { r: 5, fill: "#a12a45", stroke: "#fff", "stroke-width": 2 });
      mark(current);
    };
    const under = (event) => nearest(start + (event.clientX - picture.getBoundingClientRect().left - LEFT) / (width - LEFT - RIGHT) * length);
    const setHover = (index) => { for (const chart of charts) chart.hover(index); };
    picture.addEventListener("pointermove", (event) => setHover(under(event)));
    picture.addEventListener("pointerleave", () => setHover(null));
    picture.addEventListener("click", (event) => seek(under(event)));
    charts.push({ mark, draw, hover: (index) => { hover = index; mark(current); } });
    return box;
  }));
  for (const chart of charts) chart.draw();
}
new ResizeObserver(() => { for (const chart of charts) chart.draw(); }).observe($("charts"));

$("numbers").addEventListener("toggle", () => {
  if (!$("numbers").open || $("table").rows.length) return;
  const head = $("table").createTHead().insertRow();
  for (const title of ["Frame", "Time (s)", ...Object.values(ANGLES).map(([name]) => name)]) head.append(make("th", title));
  const body = $("table").createTBody();
  for (const frame of frames) {
    const row = body.insertRow();
    const angles = Object.keys(ANGLES).map((metric) => frame.angles[metric]?.toFixed(1) ?? "NA");
    for (const value of [frame.frame, (frame.time_ms / 1000).toFixed(3), ...angles]) row.append(make("td", value));
  }
});

function closeVideo() {
  frameMode = false;
  preview.removeAttribute("src");
  preview.hidden = true;
  video.pause();
  video.removeAttribute("src");
  video.load(); // lets go of the file, so Windows can delete it
}

$("delete").addEventListener("click", async () => {
  if (!confirm("Delete this video and its results from this computer? This cannot be undone.")) return;
  const id = opened;
  closeVideo();
  try {
    await api(`/${id}`, { method: "DELETE" });
    location.hash = "clips";
  } catch (error) {
    show("r-error", error.message);
  }
});

/* ---------- Which page to show ---------- */

function route() {
  clearTimeout(timer);
  const id = location.hash.match(/^#run=([0-9a-f]{12})$/)?.[1] ?? null;
  const changed = id !== opened;
  opened = id;
  $("home").hidden = id !== null;
  $("result").hidden = id === null;
  if (id === null) {
    if (changed) closeVideo();
    drawRuns();
    // The section was hidden when the browser tried to scroll to it.
    if (changed && location.hash.length > 1) document.getElementById(location.hash.slice(1))?.scrollIntoView();
    return;
  }
  frames = [];
  charts = [];
  for (const part of ["r-done", "r-wait", "r-error", "delete"]) $(part).hidden = true;
  $("r-name").textContent = "";
  $("r-about").textContent = "";
  scrollTo(0, 0);
  openRun(id);
}

drawPhotoPose();
drawAngleList();
addEventListener("hashchange", route);
route();
