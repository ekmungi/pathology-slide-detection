// The page's behaviour: choose an image and a model, select a region, run, and show counts.
// Text from models and files is always set with textContent, never as HTML.

const $ = (id) => document.getElementById(id);
const state = { image: null, models: {}, selection: null, drawing: false, runSeq: 0, result: null, hidden: new Set() };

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

/** GET or POST JSON; throws an Error carrying the server's message on failure. */
async function api(path, body) {
  const options = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof data.detail === "string" ? data.detail : "the request was not valid";
    throw new Error(detail);
  }
  return data;
}

function setStatus(text, running = false) {
  $("status").textContent = text;
  $("status").classList.toggle("running", running);
}

function setError(text) {
  $("error").textContent = text || "";
}

/** Fill a <select> with options {value, text, disabled}. */
function fillSelect(select, options) {
  select.replaceChildren(...options.map((o) => {
    const option = document.createElement("option");
    option.value = o.value;
    option.textContent = o.text;
    option.disabled = !!o.disabled;
    return option;
  }));
}

async function loadLists() {
  const [images, models] = await Promise.all([api("/api/images"), api("/api/models")]);
  state.models = Object.fromEntries(models.map((m) => [m.id, m]));
  fillSelect($("image"), images.map((i) => ({ value: i.id, text: i.name })));
  fillSelect($("model"), models.map((m) => ({ value: m.id, text: m.available ? m.name : `${m.name} (not downloaded)`, disabled: !m.available })));
  const firstReady = models.find((m) => m.available && m.id !== "classic") || models.find((m) => m.available);
  if (firstReady) $("model").value = firstReady.id;
  showAbout();
  if (images.length) await openImage(images[0].id);
  else setStatus("No images found. Put slides or pictures in the data folder and reload.");
}

async function openImage(id) {
  forgetRun();
  clearResults();
  clearSelection();
  state.image = await api(`/api/images/${id}`);
  viewer.open(`/dz/${id}.dzi`);
  setStatus(state.image.mpp_assumed
    ? `Resolution unknown; assuming ${state.image.mpp} µm per pixel. Choose a region, then press Run.`
    : "Choose a region, then press Run.");
}

function showAbout() {
  const model = state.models[$("model").value];
  $("about").textContent = model ? model.description : "";
}

// ---- Region selection -------------------------------------------------------------------

function clearSelection() {
  state.selection = null;
  viewer.clearOverlays();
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
}

let dragStart = null;
viewer.addHandler("canvas-press", (e) => {
  if (!(state.drawing || e.originalEvent.shiftKey)) return;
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
});
viewer.addHandler("canvas-click", (e) => {
  if (state.drawing || e.originalEvent.shiftKey) e.preventDefaultAction = true; // no zoom on click
});

/** The visible part of the image, in image pixels. */
function visibleRegion() {
  const bounds = viewer.viewport.viewportToImageRectangle(viewer.viewport.getBounds(true));
  return { x: Math.round(bounds.x), y: Math.round(bounds.y), w: Math.round(bounds.width), h: Math.round(bounds.height) };
}

// ---- Running and showing results ----------------------------------------------------------

async function run() {
  if (!state.image) return;
  const seq = ++state.runSeq; // a newer run makes this one stale; the server cancels it too
  const region = state.selection || visibleRegion();
  const model = $("model").value;
  setError("");
  const started = performance.now();
  setStatus("Running…", true);
  const ticker = setInterval(() => {
    if (seq === state.runSeq) setStatus(`Running… ${((performance.now() - started) / 1000).toFixed(1)} s`, true);
  }, 200);
  try {
    const result = await api("/api/detect", { image: state.image.id, model, ...clampToImage(region) });
    if (seq !== state.runSeq || result.cancelled) return;
    state.result = { ...result, modelInfo: state.models[model] };
    // Classes that are not targets start hidden; the legend can show them.
    const targets = state.models[model].target_classes;
    state.hidden = new Set(Object.keys(result.counts).filter((c) => !targets.includes(c)));
    showResults();
    setStatus(`Done in ${result.seconds.toFixed(1)} s (${((performance.now() - started) / 1000).toFixed(1)} s with display).`);
  } catch (error) {
    if (seq === state.runSeq) { setError(error.message); setStatus("The run did not finish."); }
  } finally {
    clearInterval(ticker);
  }
}

/** Keep the region inside the image so the server never gets negative coordinates. */
function clampToImage(r) {
  const x = Math.max(0, r.x), y = Math.max(0, r.y);
  return { x, y, w: Math.max(1, Math.min(r.w - (x - r.x), state.image.width - x)), h: Math.max(1, Math.min(r.h - (y - r.y), state.image.height - y)) };
}

/** Make any run still in progress stale, so its result is not drawn over a new image or model. */
function forgetRun() {
  state.runSeq++;
  setStatus("Choose a region, then press Run.");
}

function clearResults() {
  state.result = null;
  dots.clear();
  $("counts").querySelector("tbody").replaceChildren();
  $("summary").textContent = "";
}

function showResults() {
  const { counts, area_mm2: area, cells, modelInfo, region } = state.result;
  const order = [...modelInfo.target_classes, ...Object.keys(counts).filter((c) => !modelInfo.target_classes.includes(c))];
  const colors = {};
  const rows = order.map((name, index) => {
    const look = classLook(name, modelInfo.colors, index);
    colors[name] = look.color;
    return tableRow(name, look, counts[name] || 0, area, modelInfo.target_classes.includes(name));
  });
  $("counts").querySelector("tbody").replaceChildren(...rows);
  const shown = new Set(order.filter((c) => !state.hidden.has(c)));
  dots.show(cells, colors, shown, modelInfo.mpp);
  if (!state.selection) drawSelection({ x: region[0], y: region[1], w: region[2], h: region[3] });
  const targets = modelInfo.target_classes.reduce((sum, c) => sum + (counts[c] || 0), 0);
  $("summary").textContent = `${targets} target cells of ${cells.length} found in ${area.toFixed(3)} mm² with ${modelInfo.name}.`;
}

function tableRow(name, look, count, area, isTarget) {
  const row = document.createElement("tr");
  row.classList.toggle("hidden-class", state.hidden.has(name));
  const toggle = document.createElement("input");
  toggle.type = "checkbox";
  toggle.checked = !state.hidden.has(name);
  toggle.title = "Show or hide this class on the slide";
  toggle.addEventListener("change", () => {
    if (toggle.checked) state.hidden.delete(name); else state.hidden.add(name);
    showResults();
  });
  const swatch = document.createElement("span");
  swatch.className = "swatch";
  swatch.style.background = look.color;
  const label = document.createElement("td");
  label.append(swatch, ` ${look.label}${isTarget ? "" : " (not a target)"}`);
  const cells = [toggle, null, String(count), area > 0 ? (count / area).toFixed(0) : "–"];
  const tds = cells.map((content, i) => {
    if (i === 1) return label;
    const td = document.createElement("td");
    if (i >= 2) td.className = "num";
    if (content instanceof Node) td.append(content); else td.textContent = content;
    return td;
  });
  row.append(...tds);
  return row;
}

// ---- Wiring ---------------------------------------------------------------------------------

$("image").addEventListener("change", (e) => openImage(e.target.value).catch((err) => setError(err.message)));
$("model").addEventListener("change", () => { showAbout(); forgetRun(); clearResults(); });
$("select").addEventListener("click", () => setDrawing(!state.drawing));
$("visible").addEventListener("click", () => { clearSelection(); setDrawing(false); });
$("run").addEventListener("click", run);
document.addEventListener("keydown", (e) => { if (e.key === "Escape") setDrawing(false); });

loadLists().catch((error) => setError(`Could not reach the server: ${error.message}`));
