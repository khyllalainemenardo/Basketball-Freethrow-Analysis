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

// Joints MediaPipe returned for each sample photo, as fractions of its width and height.
const PHOTOS = {};
PHOTOS["hero.jpg"] = {
  right: { shoulder: [.4394, .4971], elbow: [.4501, .4616], wrist: [.449, .4286], hip: [.4358, .6139], knee: [.4305, .6992], ankle: [.4403, .7745] },
  left: { shoulder: [.4029, .5119], hip: [.4129, .614], knee: [.4106, .697], ankle: [.3991, .7744] },
  // MediaPipe put the left elbow and wrist on the teammate behind him (elbow
  // 91%, wrist 48% confidence); these two points are a hand label, drawn dashed.
  manual: { left: { elbow: [.4319, .4639], wrist: [.4391, .4322] } },
};
// Found on the unblurred photo; the face blur changes none of these joints.
PHOTOS["freethrow.jpg"] = {
  right: { shoulder: [.2667, .3014], elbow: [.2934, .2149], wrist: [.3609, .1217], hip: [.2773, .5595], knee: [.2352, .7534], ankle: [.1513, .9207] },
  left: { shoulder: [.4467, .3081], elbow: [.5604, .2315], wrist: [.4578, .1236], hip: [.4017, .5636], knee: [.3994, .7525], ankle: [.3574, .9159] },
};

function drawPhotoPose() {
  const picture = $("photo-pose");
  const image = $("photo").querySelector("img");
  const PHOTO = PHOTOS[image.getAttribute("src")];
  if (!PHOTO) return;
  const W = Number(image.getAttribute("width")), H = Number(image.getAttribute("height"));
  const scale = Math.max(W / 1600, .95); // a small photo still needs visible lines
  // Model joints are solid; hand-labelled ones (if any) are dashed.
  const model = { left: PHOTO.left, right: PHOTO.right };
  const manual = PHOTO.manual ?? {};
  const at = (side, joint) => model[side][joint] ?? manual[side]?.[joint];
  const isManual = (side, joint) => !model[side][joint] && manual[side]?.[joint] != null;
  const lines = [];
  for (const side of ["left", "right"]) for (const [a, b] of BONES) {
    if (at(side, a) && at(side, b)) lines.push([at(side, a), at(side, b), isManual(side, a) || isManual(side, b)]);
  }
  for (const joint of ["shoulder", "hip"]) lines.push([at("left", joint), at("right", joint), false]);
  for (const [colour, width] of [["#1d1a1b", 11], ["#ffd23f", 6]]) {
    for (const [a, b, dashed] of lines) {
      const line = { x1: a[0] * W, y1: a[1] * H, x2: b[0] * W, y2: b[1] * H, stroke: colour, "stroke-width": width * scale, "stroke-linecap": dashed ? "butt" : "round" };
      if (dashed) line["stroke-dasharray"] = `${10 * scale} ${7 * scale}`;
      svg(picture, "line", line);
    }
  }
  for (const side of ["left", "right"]) for (const joint of ["shoulder", "elbow", "wrist", "hip", "knee", "ankle"]) {
    const point = at(side, joint);
    if (!point) continue;
    const hand = isManual(side, joint);
    svg(picture, "circle", { cx: point[0] * W, cy: point[1] * H, r: 8 * scale, fill: hand ? "#ffd23f" : "#fff", stroke: "#1d1a1b", "stroke-width": 3 * scale });
  }
}

// Angle cards; on a page with #angles-carousel they also scroll as a carousel.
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

$("show-pose").addEventListener("change", (event) => { $("photo-pose").style.display = event.target.checked ? "" : "none"; });
// The page still works if the photo is not there.
$("photo").querySelector("img").addEventListener("error", () => { $("photo").hidden = true; });


drawPhotoPose();
drawAngleList();
