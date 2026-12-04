// Counting: one press runs every pane's model on the same region. The graphics card runs one model at
// a time, so the panes queue and each fills in when its model finishes. This file also starts the page.

const watcher = new RunWatcher(showProgress);

/** A new group id: the runs of one region selection, which queue behind each other on the server. */
const newGroup = () => `count-${Date.now().toString(36)}-${state.runSeq}`;

/** Count one more or one fewer run in flight; the main button offers Cancel while any runs. */
function setRunning(change) {
  state.running = Math.max(0, state.running + change);
  clearTimeout(state.busyTimer);
  if (state.running) {
    watcher.start();
    state.busyTimer = setTimeout(() => {
      if (!state.running) return;
      $("run").textContent = "Cancel";
      $("run").classList.add("cancel");
    }, BUSY_DELAY_MS);
  } else {
    $("run").textContent = "Count cells";
    $("run").classList.remove("cancel");
    if (state.cancelling) { state.cancelling = false; setNotice(""); }
  }
  updateHint();
}

/** Each waiting or running pane says what its model is doing, or that it waits for the card. */
function showProgress(status) {
  shownPanes().forEach((p) => {
    if (!p.pending) return;
    if (status.stage !== "idle" && status.model === p.shown) p.setState(stageText(status), stageFraction(status), true);
    else if ((status.waiting || []).includes(p.shown)) p.setState(WAITING_TEXT, null, true);
  });
  $("warmup").hidden = status.stage !== "warming";
  $("warmup-text").textContent = stageText(status);
  if (!state.running && status.stage === "idle") watcher.stop();
}

/**
 * Run one request for a pane; done(result) shows the result unless the run went stale meanwhile
 * (a new image, region or model). The server queues it with the other runs of the current group.
 */
async function paneRun(pane, path, body, done) {
  const seq = state.runSeq, token = Symbol("run"), model = state.models[body.model];
  const current = () => seq === state.runSeq && pane.token === token;
  pane.token = token;
  pane.pending = true;
  pane.setState("Queued", null, true);
  setRunning(+1);
  try {
    const result = await api(path, { ...body, group: state.group });
    if (!current()) return;
    if (result.cancelled) { pane.setState("Cancelled"); return; }
    done({ ...result, modelInfo: model });
  } catch (error) {
    if (current()) pane.setState(error.message, null, false, true);
  } finally {
    if (current()) pane.pending = false;
    if (seq === state.runSeq) setRunning(-1);
  }
}

/** Run a pane's model on a region and show its cells (and, on a labelled picture, its scores). */
function runPane(pane, region) {
  if (!state.models[pane.shown]) return;
  pane.region = region;
  pane.result = null;
  pane.render();
  paneRun(pane, "/api/detect", { image: state.image.id, model: pane.shown, ...region }, (result) => {
    pane.result = result;
    pane.setState(`Counted in ${result.seconds.toFixed(1)} s`);
    pane.render();
    updateHint();
  });
}

/** Score a pane's model on every tile of the development split: the pooled score to quote. */
function scorePooled(pane) {
  if (!state.group) state.group = newGroup();
  paneRun(pane, "/api/score-split", { split: "dev", model: pane.shown }, (result) => {
    pane.pooled = result;
    pane.setState(`Scored ${number(result.tiles)} tiles in ${result.seconds.toFixed(1)} s`);
    pane.render();
  });
}

/** True when two regions in image pixels are the same rectangle. */
const sameRegion = (a, b) => !!a && !!b && a.x === b.x && a.y === b.y && a.w === b.w && a.h === b.h;

/** Count the drawn region while it is on screen, or else what is on screen, with every shown pane. */
function countAll() {
  if (state.running) { cancelRuns(); return; }
  if (!state.image) return;
  forgetRuns();
  setError("");
  const { region, fromView, replaced } = regionToCount();
  setNotice(replaced ? "Counted what is on screen, because part of the region was off screen." : "");
  if (fromView) state.selection = null; // a region off screen gives way to the area counted
  state.counted = region;
  setStale(false);
  drawOutline();
  updateHint();
  state.group = newGroup();
  shownPanes().forEach((p) => {
    if (p.shown === TRUTH) { p.region = region; p.render(); } else runPane(p, region);
  });
}

function cancelRuns() {
  fetch("/api/cancel", { method: "POST" }).catch(() => {});
  state.cancelling = true;
  setNotice("Cancelling…");
}

/** Make every run in flight stale, so no result lands on a new image or region; the server stops them too. */
function forgetRuns() {
  state.runSeq++;
  if (state.running) fetch("/api/cancel", { method: "POST" }).catch(() => {});
  state.running = 0;
  panes.forEach((p) => { if (p.pending) { p.pending = false; p.setState(""); } });
  setRunning(0);
}

/** Forget every pane's counts, as when a new region is drawn. */
function clearCounts() {
  state.counted = null;
  setStale(false);
  panes.forEach((p) => { p.region = null; p.clear(); });
  updateHint();
}

// ---- Wiring and start-up ------------------------------------------------------------------------

panes.forEach(wirePane);
document.querySelectorAll("#layout button").forEach((b) => b.addEventListener("click", () => {
  const before = state.layout;
  setLayout(Number(b.dataset.count));
  // Panes that come into view count the region the others counted, so all panes stay comparable;
  // a pane that already holds results for that region keeps them instead of running again.
  if (state.counted) panes.slice(before, state.layout).forEach((p) => {
    if (p.shown === TRUTH) { p.region = state.counted; p.render(); } else if (!(p.result && sameRegion(p.region, state.counted))) runPane(p, state.counted);
  });
}));
$("select").addEventListener("click", () => setDrawing(!state.drawing));
$("run").addEventListener("click", countAll);
document.querySelectorAll("#add [data-kind]").forEach((b) => b.addEventListener("click", () => addImages(b.dataset.kind).catch(fail)));
// The add menu closes on a click anywhere else, as a menu does.
document.addEventListener("click", (e) => { if ($("add").open && !$("add").contains(e.target)) $("add").open = false; });
document.addEventListener("keydown", (e) => {
  if (removeRegionKey(e)) { e.preventDefault(); return; }
  if (e.key !== "Escape") return;
  if (state.drawing) setDrawing(false); else if (state.running) cancelRuns();
});

async function startPage() {
  const [tasks, models, tiles] = await Promise.all([
    api("/api/tasks"), api("/api/models"), api("/api/tiles").catch(() => ({ available: false })),
  ]);
  state.models = Object.fromEntries(models.map((m) => [m.id, m]));
  state.tasks = tasks;
  state.splitTiles = tiles.available && tiles.splits.dev ? tiles.splits.dev.count : 0;
  const saved = Number(localStorage.getItem(REMEMBER.layout));
  setLayout(LAYOUTS.includes(saved) ? saved : LAYOUTS[LAYOUTS.length - 1]);
  watcher.start(); // shows the start-up warm-up until the server is idle
  if (!tasks.length) {
    setNotice("No tasks found. Put images in a task folder under data, such as data/inflammation, then reload this page.");
    return;
  }
  const last = localStorage.getItem(REMEMBER.task);
  await openTask(tasks.some((t) => t.id === last) ? last : tasks[0].id);
}

startPage().catch(fail);
