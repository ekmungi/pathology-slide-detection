// The page's behaviour: choose a slide and a model, draw a region, count, and show the results.
// Text from models and files is always set with textContent, never as HTML.

const $ = (id) => document.getElementById(id);
const state = { image: null, models: {}, selection: null, drawing: false, runSeq: 0, running: false, result: null, hidden: new Set() };
const REMEMBER = { image: "viewer.image", model: "viewer.model" }; // the last choices, kept between visits
const INFLAMMATORY = new Set(["lymphocyte", "plasma", "neutrophil", "eosinophil", "inflammatory"]);
const number = (n) => n.toLocaleString("en-GB");

const viewer = OpenSeadragon({
  id: "viewer",
  showNavigationControl: false,
  showNavigator: true,
  navigatorPosition: "BOTTOM_LEFT",
  maxZoomPixelRatio: 2,
  zoomPerScroll: 1.4,
  imageLoaderLimit: 8,
});
const dots = new DotLayer(viewer, $("dots"));
const progress = new ProgressView({ box: $("progress"), text: $("progress-text"), time: $("progress-time"), bar: $("progress-bar") });

/** GET or POST JSON; throws an Error carrying the server's message on failure. */
async function api(path, body) {
  const options = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    throw new Error("The viewer's server is not answering. Check that the window running it is still open, then reload this page.");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : `The server could not do this (error ${response.status}).`);
  return data;
}

function setStatus(text) { $("status").textContent = text; }
function setError(text) { $("error").textContent = text || ""; }

/** Fill a <select> with options {value, text, disabled}, or groups {group, options}. */
function fillSelect(select, options) {
  const make = (o) => {
    if (o.options) {
      const group = document.createElement("optgroup");
      group.label = o.group;
      group.append(...o.options.map(make));
      return group;
    }
    const option = document.createElement("option");
    option.value = o.value;
    option.textContent = o.text;
    option.disabled = !!o.disabled;
    return option;
  };
  select.replaceChildren(...options.map(make));
}

function modelLabel(m) {
  if (!m.available) return `${m.name} (weights not downloaded)`;
  return m.slow ? `${m.name} (slow: about a minute per mm²)` : m.name;
}

async function loadLists() {
  const [images, models, status, tiles] = await Promise.all([
    api("/api/images"), api("/api/models"), api("/api/progress"), truthOptions().catch(() => []),
  ]);
  state.models = Object.fromEntries(models.map((m) => [m.id, m]));
  const slides = images.map((i) => ({ value: i.id, text: i.name }));
  fillSelect($("image"), tiles.length
    ? [{ group: "Slides", options: slides }, { group: "Labelled tiles, with the pathologists' marks", options: tiles }]
    : slides);
  fillSelect($("model"), models.map((m) => ({ value: m.id, text: modelLabel(m), disabled: !m.available })));
  const remembered = state.models[localStorage.getItem(REMEMBER.model)];
  const firstReady = models.find((m) => m.available && !m.slow && m.id !== "classic") || models.find((m) => m.available);
  const model = remembered && remembered.available ? remembered : firstReady;
  if (model) $("model").value = model.id;
  showAbout();
  const sources = [...slides, ...tiles].map((o) => o.value);
  if (!sources.length) {
    setStatus("No slides found. Put slides or pictures in the viewer's data folder, then reload this page.");
    return;
  }
  const last = localStorage.getItem(REMEMBER.image);
  await chooseSource(sources.includes(last) ? last : sources[0]);
  // The server prepares the first models at start-up; show that until it is done.
  if (status.stage !== "idle" && !state.running) progress.start(() => setStatus(readyText()));
}

function readyText() {
  return state.image && state.image.mpp_assumed
    ? `This picture has no resolution; the viewer assumes ${state.image.mpp} µm per pixel.`
    : "";
}

async function openImage(id) {
  forgetRun();
  clearResults();
  clearSelection();
  $("image").value = id;
  state.image = await api(`/api/images/${id}`);
  localStorage.setItem(REMEMBER.image, id);
  viewer.open(`/dz/${id}.dzi`);
  setStatus(readyText());
  updateHint();
}

function showAbout() {
  const model = state.models[$("model").value];
  $("about").textContent = model ? model.description : "";
}

// ---- Region selection -------------------------------------------------------------------

function clearSelection() {
  state.selection = null;
  viewer.clearOverlays();
  updateHint();
}

/** Show the selection rectangle (image pixels) as a dashed overlay. */
function drawSelection(rect) {
  viewer.clearOverlays();
  const element = document.createElement("div");
  element.className = "selection";
  viewer.addOverlay(element, viewer.viewport.imageToViewportRectangle(rect.x, rect.y, rect.w, rect.h));
}

function setDrawing(on) {
  state.drawing = on;
  $("select").classList.toggle("active", on);
  $("viewer").classList.toggle("drawing", on);
  updateHint();
}

/** The hint at the foot of the slide says what to do next, and disappears once there is a result. */
function updateHint() {
  const hint = $("hint");
  if (state.drawing) hint.textContent = "Drag on the slide to draw the region. Press Esc to stop drawing.";
  else hint.textContent = "Draw a region on the slide, or press Count cells to count what is on screen.";
  hint.hidden = inTruthMode() || (!state.drawing && (!!state.selection || !!state.result || state.running));
}

let dragStart = null;
viewer.addHandler("canvas-press", (e) => {
  if (inTruthMode() || !(state.drawing || e.originalEvent.shiftKey)) return; // a tile is scored whole
  dragStart = viewer.viewport.viewerElementToImageCoordinates(e.position);
});
viewer.addHandler("canvas-drag", (e) => {
  if (!dragStart) return;
  e.preventDefaultAction = true; // stop the viewer from panning while a rectangle is drawn
  const now = viewer.viewport.viewerElementToImageCoordinates(e.position);
  state.selection = {
    x: Math.round(Math.min(dragStart.x, now.x)), y: Math.round(Math.min(dragStart.y, now.y)),
    w: Math.round(Math.abs(now.x - dragStart.x)), h: Math.round(Math.abs(now.y - dragStart.y)),
  };
  drawSelection(state.selection);
});
viewer.addHandler("canvas-release", () => {
  if (!dragStart) return;
  dragStart = null;
  setDrawing(false);
  if (state.selection && (state.selection.w < 4 || state.selection.h < 4)) clearSelection();
  else if (state.selection) { forgetRun(); clearResults(); drawSelection(state.selection); setStatus("Region drawn. Press Count cells."); }
});
viewer.addHandler("canvas-click", (e) => {
  if (state.drawing || e.originalEvent.shiftKey) e.preventDefaultAction = true; // no zoom on click
});

/** The visible part of the image, in image pixels. */
function visibleRegion() {
  const bounds = viewer.viewport.viewportToImageRectangle(viewer.viewport.getBounds(true));
  return { x: Math.round(bounds.x), y: Math.round(bounds.y), w: Math.round(bounds.width), h: Math.round(bounds.height) };
}

/** Keep the region inside the image so the server never gets negative coordinates. */
function clampToImage(r) {
  const x = Math.max(0, r.x), y = Math.max(0, r.y);
  return { x, y, w: Math.max(1, Math.min(r.w - (x - r.x), state.image.width - x)), h: Math.max(1, Math.min(r.h - (y - r.y), state.image.height - y)) };
}

// ---- Running, cancelling and showing results ----------------------------------------------

const BUSY_DELAY_MS = 250; // a run that ends sooner shows no progress bar, so a fast tile never flickers

/** The main button's label when nothing runs: count a region, or score every tile of the split. */
function idleLabel() {
  return inTruthMode() ? `Score all ${number(truth.names.length)} tiles` : "Count cells";
}

function setRunning(on) {
  const began = performance.now();
  state.running = on;
  clearTimeout(state.busyTimer);
  const showBusy = () => {
    $("run").textContent = "Cancel";
    $("run").classList.add("cancel");
    progress.start(undefined, began);
  };
  if (on) state.busyTimer = setTimeout(showBusy, BUSY_DELAY_MS);
  else {
    $("run").textContent = idleLabel();
    $("run").classList.remove("cancel");
    progress.stop();
  }
  updateHint();
}

async function run() {
  if (state.running) { cancelRun(); return; }
  if (inTruthMode()) { scoreSplit(); return; }
  if (!state.image) return;
  const seq = ++state.runSeq; // a newer run makes this one stale; the server cancels it too
  const region = state.selection || visibleRegion();
  const model = $("model").value;
  setError("");
  setStatus("");
  setRunning(true);
  try {
    const result = await api("/api/detect", { image: state.image.id, model, ...clampToImage(region) });
    if (seq !== state.runSeq) return;
    if (result.cancelled) { setStatus("Run cancelled."); return; }
    state.result = { ...result, modelInfo: state.models[model] };
    // Classes that are not targets start hidden; their rows can show them.
    const targets = state.models[model].target_classes;
    state.hidden = new Set(Object.keys(result.counts).filter((c) => !targets.includes(c)));
    showResults();
  } catch (error) {
    if (seq === state.runSeq) setError(error.message);
  } finally {
    if (seq === state.runSeq) setRunning(false);
  }
}

function cancelRun() {
  fetch("/api/cancel", { method: "POST" }).catch(() => {});
  setStatus("Cancelling…");
}

/** Make any run still in progress stale, so its result is not drawn over a new image or model. */
function forgetRun() {
  state.runSeq++;
  if (state.running) {
    fetch("/api/cancel", { method: "POST" }).catch(() => {});
    setRunning(false);
  }
}

function clearResults() {
  state.result = null;
  dots.clear();
  $("counts").querySelector("tbody").replaceChildren();
  $("result").hidden = true;
  updateHint();
}

function headlineNoun(targets, total) {
  if (targets.every((c) => INFLAMMATORY.has(c))) return total === 1 ? "inflammatory cell" : "inflammatory cells";
  if (targets.length === 1 && targets[0] === "nucleus") return total === 1 ? "nucleus" : "nuclei";
  return total === 1 ? "target cell" : "target cells";
}

function showResults() {
  const { counts, area_mm2: area, cells, modelInfo, region, seconds } = state.result;
  const targets = modelInfo.target_classes;
  const others = Object.keys(counts).filter((c) => !targets.includes(c));
  const total = targets.reduce((sum, c) => sum + (counts[c] || 0), 0);
  const colors = {};
  const rows = [];
  [...targets, ...others].forEach((name, index) => {
    const look = classLook(name, modelInfo.colors, index);
    colors[name] = look.color;
    if (name === others[0]) rows.push(splitRow("Other nuclei, not counted above"));
    rows.push(tableRow(name, look, counts[name] || 0, area, targets.includes(name) ? total : 0));
  });
  $("counts").querySelector("tbody").replaceChildren(...rows);
  dots.show(cells, colors, new Set([...targets, ...others].filter((c) => !state.hidden.has(c))), state.image.mpp);
  if (!state.selection) drawSelection({ x: region[0], y: region[1], w: region[2], h: region[3] });

  $("total").textContent = number(total);
  $("total-label").textContent = headlineNoun(targets, total);
  $("density").textContent = `in ${area.toFixed(area < 0.1 ? 3 : 2)} mm², ${number(Math.round(total / area))} per mm²`;
  $("run-info").textContent = `${modelInfo.name}, ${number(cells.length)} nuclei in all, counted in ${seconds.toFixed(1)} s.`;
  $("result").hidden = false;
  updateHint();
}

function splitRow(text) {
  const row = document.createElement("tr");
  row.className = "split";
  const td = document.createElement("td");
  td.colSpan = 4;
  td.textContent = text;
  row.append(td);
  return row;
}

/** One class: show/hide box, colour and name (with its share of the targets), count and density. */
function tableRow(name, look, count, area, targetTotal) {
  const row = document.createElement("tr");
  row.classList.toggle("other", !targetTotal);
  row.classList.toggle("off", state.hidden.has(name));
  const toggle = document.createElement("input");
  toggle.type = "checkbox";
  toggle.checked = !state.hidden.has(name);
  toggle.setAttribute("aria-label", `Show ${look.label} on the slide`);
  toggle.addEventListener("change", () => {
    if (toggle.checked) state.hidden.delete(name); else state.hidden.add(name);
    showResults();
  });
  const box = document.createElement("td");
  box.className = "toggle";
  box.append(toggle);
  const label = document.createElement("td");
  label.className = "label";
  const swatch = document.createElement("span");
  swatch.className = "swatch";
  swatch.style.background = look.color;
  label.append(swatch, look.label);
  if (targetTotal) {
    const share = document.createElement("span");
    share.className = "share";
    share.style.background = look.color;
    share.style.right = `calc(4px + ${100 - (100 * count) / targetTotal}% )`;
    label.append(share);
  }
  const countCell = document.createElement("td");
  countCell.className = "num";
  countCell.textContent = number(count);
  const density = document.createElement("td");
  density.className = "num";
  density.textContent = area > 0 ? number(Math.round(count / area)) : "–";
  row.append(box, label, countCell, density);
  return row;
}

// ---- Wiring ---------------------------------------------------------------------------------

$("image").addEventListener("change", (e) => chooseSource(e.target.value).catch((err) => setError(err.message)));
$("model").addEventListener("change", () => {
  const model = state.models[$("model").value];
  localStorage.setItem(REMEMBER.model, model.id);
  showAbout();
  forgetRun();
  clearResults();
  setError("");
  if (inTruthMode()) { truthModelChanged(model); return; }
  setStatus(model.slow ? `${model.name} takes about a minute per mm². Draw a small region first.` : readyText());
  if (state.selection) drawSelection(state.selection);
});
$("select").addEventListener("click", () => setDrawing(!state.drawing));
$("visible").addEventListener("click", () => { forgetRun(); clearResults(); clearSelection(); setDrawing(false); setStatus(readyText()); });
$("run").addEventListener("click", run);
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if (state.drawing) setDrawing(false); else if (state.running) cancelRun();
});

wireTruth();
loadLists().catch((error) => setError(error.message));
