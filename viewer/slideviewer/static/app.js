// The page's layout and choices: tasks and images, one, two or four panes that move together, and
// the region drawn on any pane. count.js runs the models and starts the page.
// Text from models and files is always set with textContent, never as HTML.

const $ = (id) => document.getElementById(id);
const REMEMBER = { task: "viewer.task", image: "viewer.image", layout: "viewer.layout" }; // kept between visits
const LAYOUTS = [1, 2, 4];
// The default line-up: the marks, our tuned detector, then the two community models to compare with.
const LINE_UP = [TRUTH, "exp-003-run-001", "kongnet-conic", "hovernet-pannuke"];
const BUSY_DELAY_MS = 250; // a run that ends sooner shows no Cancel button, so a fast tile never flickers
const state = {
  tasks: [], task: null, images: [], image: null, models: {}, layout: 4, selection: null, drawing: false,
  runSeq: 0, running: 0, group: null, splitTiles: 0, leader: null, counted: null, cancelling: false, busyTimer: null,
  cases: new Map(), // image id -> the case's view when it was left (cases.js)
  taskSeq: 0, imageSeq: 0, // which click on a task or an image is the latest; an older one's answer is dropped
};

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

function setNotice(text) { $("notice").textContent = text || ""; }
function setError(text) { $("error").textContent = text || ""; }

const panel = new Panel({ onTask: (id) => openTask(id).catch(fail), onImage: (id) => openImage(id).catch(fail), onOptions: redrawAll, onColors: redrawAll });
const panes = [];
// The hooks call through arrows: scorePooled lives in count.js, which loads after this file.
const paneHooks = { onModel: (p, id) => modelChosen(p, id), onPooled: (p) => scorePooled(p), options: () => panel.options(), splitTiles: () => state.splitTiles };
for (let i = 0; i < LAYOUTS[LAYOUTS.length - 1]; i++) panes.push(new Pane(i, $("panes"), paneHooks));
const shownPanes = () => panes.slice(0, state.layout);
const fail = (error) => setError(error.message);

function redrawAll() { panes.forEach((p) => p.render()); }

// ---- Tasks, images and the panes' models ----------------------------------------------------

/** The active task's models, in the server's order. */
const taskModels = () => Object.values(state.models).filter((m) => m.task === state.task);

/** A model for a pane whose choice cannot be shown: the first ready model no other pane shows. */
function standIn(pane, models) {
  const taken = new Set(shownPanes().filter((p) => p !== pane).map((p) => p.wanted)); // the others' own choices
  return (models.find((m) => m.available && !taken.has(m.id)) || models.find((m) => m.available) || { id: "" }).id;
}

/** The default line-up for the task: the marks, then the named models, then the task's other models. */
function lineUp(models) {
  const ready = models.filter((m) => m.available && !m.slow && m.id !== "classic").map((m) => m.id);
  const named = LINE_UP.slice(1).filter((id) => models.some((m) => m.id === id && m.available));
  return unique([TRUTH, ...named, ...ready, ...models.map((m) => m.id)]);
}

/** Give every pane its list and its shown model for the open image. */
function fillPaneChoices() {
  const models = taskModels(), labelled = !!(state.image && state.image.labelled);
  panes.forEach((p) => { p.setChoices(models, labelled, standIn(p, models)); });
}

/** The active task's protocol file, or an empty one. */
const taskProtocol = () => (state.tasks.find((t) => t.id === state.task) || {}).protocol || {};

/** The task's hanging protocol, for a case opened for the first time: its panes, the model in each, whether the marks show. */
function applyProtocol() {
  const protocol = taskProtocol();
  if (typeof protocol.marks === "boolean") $("show-marks").checked = protocol.marks;
  const named = (protocol.line_up || []).filter((m) => m === TRUTH || (state.models[m] && state.models[m].task === state.task));
  const line = unique([...named, ...lineUp(taskModels())]);
  panes.forEach((p, i) => { p.wanted = line[i] || line[line.length - 1] || TRUTH; });
  if (protocol.panes) setLayout(protocol.panes);
}

/**
 * Open a task: list its images and open the last one seen, or the first. Nothing changes until the
 * list arrives, so a list that fails leaves the open task as it was, and only the latest click counts.
 */
async function openTask(id) {
  const seq = ++state.taskSeq;
  panel.showTasks(state.tasks, id);
  let images;
  try {
    images = await api(`/api/images?task=${encodeURIComponent(id)}`);
  } catch (error) {
    if (seq === state.taskSeq) panel.showTasks(state.tasks, state.task);
    throw error;
  }
  if (seq !== state.taskSeq) return; // a later click on another task won
  state.task = id;
  state.images = images;
  localStorage.setItem(REMEMBER.task, id);
  setProtocolColors(taskProtocol().colors);
  const models = taskModels();
  panel.showColors(unique([...models.flatMap((m) => m.classes), "lymphocyte", "plasma", "neutrophil", "eosinophil", "epithelial", "connective"]));
  const last = localStorage.getItem(REMEMBER.image);
  panel.showImages(images, null);
  if (!images.length) { closeCase(); return; }
  await openImage(images.some((i) => i.id === last) ? last : images[0].id);
}

/** Show no image, for a task that has none yet; the case on screen is kept first. */
function closeCase() {
  keepCase();
  forgetRuns();
  clearSelection();
  state.counted = null;
  state.image = null;
  panes.forEach((p) => p.close());
  applyProtocol();
  fillPaneChoices();
  setNotice("");
  updateHint();
}

/**
 * Open a case: as it was left when it was open before, otherwise as the task's protocol says. The
 * case on screen stays as it is until the new image's details arrive, and only the latest click counts,
 * so a double click or two quick clicks never keep a half-cleared case or open the wrong image.
 */
async function openImage(id) {
  const seq = ++state.imageSeq;
  const image = await api(`/api/images/${encodeURIComponent(id)}`);
  if (seq !== state.imageSeq) return; // a later click on another image won
  keepCase();
  forgetRuns(); // also drops the results of runs started while the details were on their way
  clearSelection();
  setError("");
  state.counted = null;
  state.image = image;
  localStorage.setItem(REMEMBER.image, id);
  panel.markImage(id);
  const saved = state.cases.get(id);
  if (saved) panes.forEach((p, i) => { p.wanted = saved.panes[i].wanted; });
  else applyProtocol();
  fillPaneChoices();
  panes.forEach((p) => p.open(state.image, saved ? saved.view : null));
  if (saved) {
    setLayout(saved.layout);
    restoreCase(saved);
  }
  setNotice(state.image.mpp_assumed && !countsInPixels() ? `This picture has no resolution; the viewer assumes ${state.image.mpp} µm per pixel.` : "");
  updateHint();
}

/** True when every model of the task counts in pixels, so a picture's missing resolution does not matter. */
const countsInPixels = () => taskModels().length > 0 && taskModels().every((m) => m.units === "pixels");

/** A pane's list changed: remember the choice and show the new choice on the region last counted. */
function modelChosen(pane, id) {
  pane.wanted = id;
  pane.shown = id;
  pane.token = null; // a run still going for the old model no longer lands here
  pane.pending = false;
  pane.clear();
  const model = state.models[id];
  if (model && model.slow) pane.setState(`${model.name} is slow: about a minute per mm²`);
  pane.region = state.counted;
  if (id === TRUTH) pane.render();
  else if (state.counted) runPane(pane, state.counted);
}

// ---- Split view: layout and linked pan and zoom -----------------------------------------------

function setLayout(count) {
  state.layout = count;
  localStorage.setItem(REMEMBER.layout, String(count));
  $("panes").dataset.count = String(count);
  panes.forEach((p, i) => { p.el.hidden = i >= count; p.expanded = count === 1; });
  document.querySelectorAll("#layout button").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.count) === count)));
  fillPaneChoices();
  redrawAll();
  requestAnimationFrame(() => follow(state.leader && !state.leader.el.hidden ? state.leader : panes[0]));
}

let following = false; // set while the other panes copy the leader's view, so they do not lead in turn
/**
 * Give every shown pane the leader's target zoom and centre. The followers animate along with the
 * leader, unless immediately is true; all panes are the same size, so equal zoom means equal scale.
 */
function follow(leader, immediately = true) {
  if (following || !leader.viewer.world.getItemCount()) return;
  following = true;
  const zoom = leader.viewer.viewport.getZoom(), centre = leader.viewer.viewport.getCenter();
  shownPanes().forEach((p) => {
    if (p === leader || !p.viewer.world.getItemCount()) return;
    p.viewer.viewport.zoomTo(zoom, null, immediately);
    p.viewer.viewport.panTo(centre, immediately);
  });
  following = false;
}

// ---- Region selection, drawn on any pane and shown on all of them ----------------------------

function clearSelection() {
  state.selection = null;
  panes.forEach((p) => p.viewer.clearOverlays());
  updateHint();
}

/** Show a region (image pixels) as a dashed rectangle on every pane. */
function drawSelection(rect) {
  panes.forEach((p) => {
    p.viewer.clearOverlays();
    if (!p.viewer.world.getItemCount()) return;
    p.viewer.addOverlay(make("div", "selection"), p.viewer.viewport.imageToViewportRectangle(rect.x, rect.y, rect.w, rect.h));
  });
}

function setDrawing(on) {
  state.drawing = on;
  $("select").classList.toggle("active", on);
  $("panes").classList.toggle("drawing", on);
  updateHint();
}

/** The hint under the panes says what to do next, and disappears once something is counted. */
function updateHint() {
  const hint = $("hint");
  hint.textContent = state.drawing ? "Drag on any pane to draw the region. Press Esc to stop drawing."
    : "Draw a region, or press Count cells to count what is on screen.";
  hint.hidden = !state.drawing && (!!state.selection || state.running > 0 || panes.some((p) => p.result));
}

/** Connect a pane's viewer: it leads the others while the pointer is on it, and it can draw the region. */
function wirePane(pane) {
  const viewer = pane.viewer;
  ["pointerenter", "pointerdown", "wheel"].forEach((e) => pane.view.addEventListener(e, () => { state.leader = pane; }, { passive: true }));
  // "zoom" and "pan" fire on every change, from the mouse or from code, with the target view.
  const lead = (e) => { if (state.leader === pane) follow(pane, !!e.immediately); };
  viewer.addHandler("zoom", lead);
  viewer.addHandler("pan", lead);
  // Opening an image removes the overlays, so a region drawn before the pane finished opening is drawn again.
  viewer.addHandler("open", () => { if (state.selection) drawSelection(state.selection); });
  let start = null;
  viewer.addHandler("canvas-press", (e) => {
    if (state.drawing || e.originalEvent.shiftKey) start = viewer.viewport.viewerElementToImageCoordinates(e.position);
  });
  viewer.addHandler("canvas-drag", (e) => {
    if (!start) return;
    e.preventDefaultAction = true; // stop the viewer from panning while a rectangle is drawn
    const now = viewer.viewport.viewerElementToImageCoordinates(e.position);
    state.selection = {
      x: Math.round(Math.min(start.x, now.x)), y: Math.round(Math.min(start.y, now.y)),
      w: Math.round(Math.abs(now.x - start.x)), h: Math.round(Math.abs(now.y - start.y)),
    };
    drawSelection(state.selection);
  });
  viewer.addHandler("canvas-release", () => {
    if (!start) return;
    start = null;
    setDrawing(false);
    if (state.selection && (state.selection.w < 4 || state.selection.h < 4)) clearSelection();
    else if (state.selection) { forgetRuns(); clearCounts(); drawSelection(state.selection); setNotice("Region drawn. Press Count cells."); }
  });
  viewer.addHandler("canvas-click", (e) => { if (state.drawing || e.originalEvent.shiftKey) e.preventDefaultAction = true; });
}

/** The visible part of the image in the leading pane, in image pixels. */
function visibleRegion() {
  const viewer = (state.leader || panes[0]).viewer;
  const bounds = viewer.viewport.viewportToImageRectangle(viewer.viewport.getBounds(true));
  return { x: Math.round(bounds.x), y: Math.round(bounds.y), w: Math.round(bounds.width), h: Math.round(bounds.height) };
}

/** Keep the region inside the image so the server never gets negative coordinates. */
function clampToImage(r) {
  const x = Math.max(0, r.x), y = Math.max(0, r.y);
  return { x, y, w: Math.max(1, Math.min(r.w - (x - r.x), state.image.width - x)), h: Math.max(1, Math.min(r.h - (y - r.y), state.image.height - y)) };
}
