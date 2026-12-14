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
  for (const [name, meaning, joints] of Object.values(ANGLES)) {
    const item = make("li");
    const picture = svg(item, "svg", { viewBox: "20 0 90 195", "aria-hidden": "true" });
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
    $("angle-list").append(item);
  }
}

$("show-pose").addEventListener("change", (event) => { $("photo-pose").style.display = event.target.checked ? "" : "none"; });
// The page still works if the photo is not there.
$("photo").querySelector("img").addEventListener("error", () => { $("photo").hidden = true; });


drawPhotoPose();
drawAngleList();
