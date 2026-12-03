// Labelled CoNIC tiles: browse the development and training tiles, see the cells the pathologists
// marked (rings) next to the model's (dots), and score one tile or a whole split with the training
// code's rules. Loaded before app.js, whose globals (state, viewer, dots, api...) it uses only inside
// functions, which run after both files have loaded.

const TILE_PREFIX = "tile:"; // the server's image id for a labelled tile
const SPLIT_PREFIX = "split:"; // the Slide list's value for a labelled split
const ANY_NUCLEUS = "any nucleus"; // the server's row that ignores class (labelled.ANY)
const FEW_CELLS = 10; // below this many marked cells a class's scores are greyed: too few to trust
const FEW_TITLE = `Fewer than ${FEW_CELLS} marked cells: too few for a reliable score`;
const SPLIT_LABEL = { dev: "development", train: "training" };
const TILE_ZOOM = 8, SLIDE_ZOOM = 2; // a 256-pixel tile may be enlarged to fill the screen; a slide may not
const truth = { split: null, names: [], index: 0, tile: null, pooled: null };

function inTruthMode() { return truth.split !== null; }

/** Slide-list entries for the labelled splits; none when the release is not on this computer. */
async function truthOptions() {
  const info = await api("/api/tiles");
  if (!info.available) return [];
  return Object.entries(info.splits).map(([split, s]) => ({
    value: SPLIT_PREFIX + split, text: `${SPLIT_LABEL[split][0].toUpperCase()}${SPLIT_LABEL[split].slice(1)} split (${number(s.count)} tiles)`,
  }));
}

/** Open a slide, or a labelled split at its first tile, from the Slide list's value. */
function chooseSource(value) {
  if (value.startsWith(SPLIT_PREFIX)) return openSplit(value.slice(SPLIT_PREFIX.length));
  if (inTruthMode()) { truth.split = null; setTruthChrome(false); clearTruth(); }
  return openImage(value);
}

async function openSplit(split) {
  forgetRun();
  clearResults();
  clearSelection();
  setDrawing(false);
  truth.names = await api(`/api/tiles/${split}`);
  truth.split = split;
  $("image").value = SPLIT_PREFIX + split;
  localStorage.setItem(REMEMBER.image, SPLIT_PREFIX + split);
  setTruthChrome(true);
  clearTruth();
  await openTile(0);
}

/** Show the tile buttons in place of the region buttons, and widen the panel for the score table. */
function setTruthChrome(on) {
  document.body.classList.toggle("truth-mode", on);
  $("region-group").hidden = on;
  $("tile-nav").hidden = !on;
  $("tile-pos").hidden = !on;
  viewer.viewport.maxZoomPixelRatio = on ? TILE_ZOOM : SLIDE_ZOOM;
  setRunning(state.running);
}

function clearTruth() {
  truth.tile = null;
  truth.pooled = null;
  $("tile-result").hidden = true;
  $("split-result").hidden = true;
  dots.clear();
}

async function openTile(index) {
  const count = truth.names.length;
  truth.index = ((index % count) + count) % count;
  const name = truth.names[truth.index];
  forgetRun();
  truth.tile = null;
  $("tile-result").hidden = true;
  dots.clear();
  setError("");
  state.image = await api(`/api/images/${TILE_PREFIX}${name}`);
  viewer.open(`/dz/${TILE_PREFIX}${name}.dzi`);
  $("tile-pos").textContent = `Tile ${number(truth.index + 1)} of ${number(count)}`;
  await scoreTile();
}

/** Run a scoring request with the page's run handling; returns the result, or null if stale or failed. */
async function scoreRun(path, body) {
  const seq = ++state.runSeq;
  setError("");
  setStatus("");
  setRunning(true);
  try {
    const result = await api(path, body);
    if (seq !== state.runSeq) return null;
    if (result.cancelled) { setStatus("Scoring cancelled."); return null; }
    return { ...result, modelInfo: state.models[body.model] };
  } catch (error) {
    if (seq === state.runSeq) setError(error.message);
    return null;
  } finally {
    if (seq === state.runSeq) setRunning(false);
  }
}

async function scoreTile() {
  const result = await scoreRun("/api/score", { image: TILE_PREFIX + truth.names[truth.index], model: $("model").value });
  if (result) { truth.tile = result; renderTile(); }
}

async function scoreSplit() {
  const result = await scoreRun("/api/score-split", { split: truth.split, model: $("model").value });
  if (result) {
    truth.pooled = result;
    renderPooled();
    $("split-result").scrollIntoView({ behavior: "smooth", block: "nearest" }); // it lands below the tile's table
  }
}

/** A new model: forget both scores and score the open tile again. */
function truthModelChanged(model) {
  clearTruth();
  // Measured: HoVer-Net takes about 0.9 s per tile on the demonstration computer's graphics card
  const minutes = Math.ceil(truth.names.length / 60);
  if (model.slow) setStatus(`${model.name} is slow: about a second per tile, so all ${number(truth.names.length)} tiles take about ${minutes} minutes.`);
  scoreTile();
}

/** One colour per class, shared by the rings, the dots and the table's swatches. */
function truthColors(result) {
  const names = [...new Set([...result.modelInfo.classes, ...result.truth.map((t) => t.cls), ...result.rows.map((r) => r.name)])];
  return Object.fromEntries(names.map((name, i) => [name, classLook(name, result.modelInfo.colors, i).color]));
}

function renderTile() {
  const r = truth.tile;
  const any = r.rows.find((row) => row.name === ANY_NUCLEUS);
  const extra = any.found - any.tp;
  $("tile-title").textContent = `${SPLIT_LABEL[r.split][0].toUpperCase()}${SPLIT_LABEL[r.split].slice(1)} split, tile ${r.image.slice(TILE_PREFIX.length)}`;
  $("tile-found").textContent = any.true ? `${number(any.tp)} of ${number(any.true)}` : "0";
  $("tile-found-label").textContent = any.true ? "marked cells found by the model" : "cells marked on this tile";
  $("tile-extra").textContent = extra === 1 ? "1 cell found that no pathologist marked"
    : `${number(extra)} cells found that no pathologist marked`;
  $("pairing-rule").textContent = `A dot pairs with a ring within ${(r.pairing.radius * state.image.mpp).toFixed(0)} µm, the ring's radius`
    + (r.pairing.by_class ? ", when both are the same class." : ", whatever its class.");
  const missed = r.truth.filter((t) => !t.matched).length, wrong = r.cells.filter((c) => !c.matched).length;
  $("mistakes-count").textContent = `(${number(missed)} rings and ${number(wrong)} dots without a partner)`;
  const colors = truthColors(r);
  const few = fillScoreTable($("tile-table"), r.rows, r.modelInfo, colors, true);
  $("tile-few").textContent = few ? `Grey scores rest on fewer than ${FEW_CELLS} marked cells. Score the whole split for numbers worth quoting.` : "";
  $("tile-note").textContent = r.note + trainedOnConic(r.modelInfo, "this tile");
  drawTruth();
  $("tile-result").hidden = false;
}

function drawTruth() {
  const r = truth.tile;
  if (!r) return;
  const colors = truthColors(r);
  dots.show(r.cells, colors, new Set(Object.keys(colors)), state.image.mpp, {
    truth: $("show-marks").checked ? r.truth : [], ringRadius: r.pairing.radius, onlyMistakes: $("only-mistakes").checked,
  });
}

function trainedOnConic(model, what) {
  return model.id.startsWith("kongnet") ? ` KongNet was trained on CoNIC data, which may include ${what}.` : "";
}

function renderPooled() {
  const p = truth.pooled;
  const info = p.modelInfo;
  const pick = (name) => p.rows.find((r) => r.name === name);
  let value = p.mean_f1_target, label = "mean F1 over the model's target classes";
  if (value !== null && info.target_classes.every((c) => INFLAMMATORY.has(c))) label = "mean F1 over the four inflammatory cell types";
  else if (value === null && pick("inflammatory")) { value = pick("inflammatory").f1; label = "F1 for inflammatory cells, the four types together"; }
  else if (value === null) { value = pick(ANY_NUCLEUS).f1; label = "F1 for finding nuclei (this model gives no cell types)"; }
  $("split-title").textContent = `Whole ${SPLIT_LABEL[p.split]} split`;
  $("split-value").textContent = value === null ? "–" : value.toFixed(3);
  $("split-label").textContent = label;
  $("split-info").textContent = `${info.name}, ${number(p.tiles)} tiles, scored in ${p.seconds.toFixed(1)} s.`;
  fillScoreTable($("split-table"), p.rows, info, truthColors({ ...p, truth: [] }), false);
  $("split-note").textContent = `This pooled score is the one to quote. ${p.note}${trainedOnConic(info, "these tiles")}`;
  $("split-result").hidden = false;
}

/** Rows in reading order: the model's target classes, the other classes, then all nuclei together. */
function orderedRows(rows, info, perTile) {
  const rank = (name) => (name === ANY_NUCLEUS ? 2 : info.target_classes.includes(name) ? 0 : 1);
  const at = (name) => info.target_classes.indexOf(name);
  return rows
    .filter((r) => !perTile || r.name === ANY_NUCLEUS || r.true || r.found) // a tile lists only the classes on it
    .sort((a, b) => rank(a.name) - rank(b.name) || at(a.name) - at(b.name));
}

/** Fill a score table; returns whether any row's scores are greyed for having too few marked cells. */
function fillScoreTable(table, rows, info, colors, perTile) {
  let few = false;
  table.querySelector("tbody").replaceChildren(...orderedRows(rows, info, perTile).map((row) => {
    const tr = document.createElement("tr");
    const label = document.createElement("td");
    label.className = "label";
    if (row.name === ANY_NUCLEUS) {
      tr.className = "sum";
      label.textContent = "All nuclei, any type";
    } else {
      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.background = colors[row.name];
      label.append(swatch, classLook(row.name, info.colors, 0).label);
    }
    const scarce = row.true < FEW_CELLS;
    few = few || scarce;
    const score = (v) => scoreCell(v === null ? "–" : v.toFixed(2), scarce);
    tr.append(label, scoreCell(number(row.true)), scoreCell(number(row.found)), score(row.precision), score(row.recall), score(row.f1));
    return tr;
  }));
  return few;
}

function scoreCell(text, scarce = false) {
  const td = document.createElement("td");
  td.className = scarce ? "num few" : "num";
  if (scarce) td.title = FEW_TITLE;
  td.textContent = text;
  return td;
}

/** Connect the tile buttons and the two display boxes; app.js calls this once it has loaded. */
function wireTruth() {
  const go = (index) => openTile(index).catch((e) => setError(e.message));
  $("tile-prev").addEventListener("click", () => go(truth.index - 1));
  $("tile-next").addEventListener("click", () => go(truth.index + 1));
  $("tile-random").addEventListener("click", () => go(Math.floor(Math.random() * truth.names.length)));
  $("show-marks").addEventListener("change", drawTruth);
  $("only-mistakes").addEventListener("change", drawTruth);
}
