// One pane of the split view: its own viewer, its own choice of model, its marks and a results card.
// All panes show the same image, move together and count the same region; each runs its own model.

const TRUTH = "truth"; // the pane choice that shows the pathologists' marks instead of a model
const RING_RADIUS = 6; // the pairing distance in image pixels (3 µm at 0.5 µm per pixel), as the server pairs
const TILE_ZOOM = 8, SLIDE_ZOOM = 2; // a small picture may be enlarged to fill the pane; a slide may not
const SMALL_PICTURE = 2048; // pixels: a picture no wider or taller than this is a tile, not a slide

/** Fill a <select> with options {value, text, disabled}. */
function fillSelect(select, options) {
  select.replaceChildren(...options.map((o) => {
    const option = make("option", "", o.text);
    option.value = o.value;
    option.disabled = !!o.disabled;
    if (o.title) option.title = o.title;
    return option;
  }));
}

function modelLabel(m) {
  if (!m.available) return `${m.name} (weights not downloaded)`;
  return m.slow ? `${m.name} (slow)` : m.name;
}

// What a case file may say about a model and a picture, as the pane's mark shows it.
const SEEN_TEXT = { "seen": "Seen in training", "not seen": "Not seen in training", "may have been seen": "May have been seen" };
const SEEN_TITLE = {
  "seen": "This model learned from this picture, so its score here is not a fair test.",
  "not seen": "This model never trained on this picture.",
  "may have been seen": "This model may have trained on this picture; its training data is not fully published.",
};
const SEEN_CLASS = { "seen": "seen-yes", "not seen": "seen-no", "may have been seen": "seen-maybe" };
const unique = (names) => [...new Set(names)];
const inside = (mark, region) => !region
  || (mark.x >= region.x && mark.y >= region.y && mark.x < region.x + region.w && mark.y < region.y + region.h);
const areaText = (mm2) => `${mm2.toFixed(mm2 < 0.1 ? 3 : 2)} mm²`;

class Pane {
  /**
   * @param index the pane's place, from 0
   * @param host the element the pane is added to
   * @param hooks {onModel(pane, id), onPooled(pane), options() -> {marks, onlyMistakes}, splitTiles() -> count}
   */
  constructor(index, host, hooks) {
    this.index = index;
    this.hooks = hooks;
    this.wanted = null; // the choice made in this pane's list: a model id or TRUTH
    this.shown = null; // what the pane shows: the choice, or a stand-in model when the image has no marks
    this.models = [];
    this.image = null;
    this.opened = null; // the image id open in this pane's viewer
    this.region = null; // the region last counted, in image pixels; null for the whole picture
    this.result = null;
    this.pooled = null;
    this.pending = false;
    this.expanded = false;
    this.hidden = new Set();
    this.build(host);
  }

  build(host) {
    this.el = make("section", "pane");
    const bar = make("header", "pane-bar");
    this.select = make("select");
    this.select.setAttribute("aria-label", `What pane ${this.index + 1} shows`);
    this.select.addEventListener("change", () => this.hooks.onModel(this, this.select.value));
    this.seen = make("span", "seen");
    this.seen.hidden = true;
    this.stateText = make("span", "pane-state");
    this.fill = make("div", "fill");
    this.track = make("div", "track");
    this.track.append(this.fill);
    this.track.hidden = true;
    bar.append(this.select, this.seen, this.stateText, this.track);
    this.view = make("div", "pane-view");
    const canvas = make("canvas", "dots");
    this.card = make("div", "card");
    this.card.hidden = true;
    this.view.append(canvas, this.card);
    this.el.append(bar, this.view);
    host.append(this.el);
    this.viewer = OpenSeadragon({
      element: this.view, showNavigationControl: false, showNavigator: this.index === 0,
      navigatorPosition: "BOTTOM_LEFT", maxZoomPixelRatio: SLIDE_ZOOM, zoomPerScroll: 1.4, imageLoaderLimit: 4,
    });
    this.dots = new DotLayer(this.viewer, canvas);
  }

  get model() { return this.models.find((m) => m.id === this.shown); }

  /** Fill the pane's list with the marks (usable on a labelled image) and the task's models. */
  setChoices(models, labelled, standIn) {
    this.models = models;
    fillSelect(this.select, [
      { value: TRUTH, text: labelled ? "Pathologists' marks" : "Pathologists' marks (none here)", disabled: !labelled },
      ...models.map((m) => ({ value: m.id, text: modelLabel(m), disabled: !m.available, title: m.description })),
    ]);
    this.shown = this.wanted === TRUTH && !labelled ? standIn : this.wanted;
    this.select.value = this.shown;
  }

  /**
   * Show a new image: forget the results and open it, unless it is already open. view {zoom, x, y}
   * (viewport coordinates, the same in every pane) is where to look once it is open; null for the
   * whole image.
   */
  open(image, view = null) {
    this.image = image;
    this.region = null;
    this.token = null; // a run still going for the image before no longer lands here
    this.clear();
    if (this.opened === image.id) {
      if (view) this.showView(view);
      return;
    }
    this.opened = image.id;
    this.viewer.viewport.maxZoomPixelRatio = Math.max(image.width, image.height) <= SMALL_PICTURE ? TILE_ZOOM : SLIDE_ZOOM;
    // The check matters when images are switched quickly: only this image's opening takes the view.
    if (view) this.viewer.addOnceHandler("open", () => { if (this.opened === image.id) this.showView(view); });
    this.viewer.open(`/dz/${encodeURIComponent(image.id)}.dzi`);
  }

  /** Show no image and no results, for a task that has no images yet. */
  close() {
    this.image = null;
    this.opened = null;
    this.region = null;
    this.token = null;
    this.result = null;
    this.pooled = null;
    this.pending = false;
    this.setState("");
    this.seen.hidden = true;
    this.card.hidden = true;
    this.dots.clear();
    this.viewer.close();
  }

  /** Move straight to a zoom and centre, in viewport coordinates. */
  showView(view) {
    this.viewer.viewport.zoomTo(view.zoom, null, true);
    this.viewer.viewport.panTo(new OpenSeadragon.Point(view.x, view.y), true);
  }

  /** What this pane holds for the open case, so that going back to the case can show it again. */
  snapshot() {
    return {
      wanted: this.wanted, shown: this.shown, region: this.region, result: this.result, pooled: this.pooled,
      hidden: [...this.hidden], expanded: this.expanded, stopped: this.pending,
    };
  }

  /** Show what snapshot() kept, unless the pane now shows another model, whose results these are not. */
  restore(saved) {
    if (!saved || saved.shown !== this.shown) return;
    this.region = saved.region;
    this.result = saved.result;
    this.pooled = saved.pooled;
    this.hidden = new Set(saved.hidden);
    this.expanded = saved.expanded;
    if (saved.stopped && !saved.result) this.setState("Stopped when you left this case. Count cells runs it again.");
    this.render();
  }

  /** Forget the run's results and the pooled score; the marks of a ground-truth pane stay. */
  clear() {
    this.result = null;
    this.pooled = null;
    this.pending = false;
    this.hidden = new Set();
    this.setState("");
    this.render();
  }

  /**
   * Show what the pane's run is doing: text; how far it is (0 to 1, or null when unknown); busy shows
   * the bar; failed marks the text as an error.
   */
  setState(text, fraction = null, busy = false, failed = false) {
    this.stateText.textContent = text;
    this.stateText.title = text;
    this.stateText.classList.toggle("failed", failed);
    this.track.hidden = !busy;
    this.fill.classList.toggle("unknown", fraction === null);
    this.fill.style.width = fraction === null ? "" : `${Math.round(100 * fraction)}%`;
  }

  /** Draw the marks and fill the card for what the pane holds. */
  render() {
    if (!this.image) return;
    const model = this.model;
    // Hovering over the list shows what the model is: its training, its classes, its licence.
    this.select.title = model ? model.description || model.name : "The cells the pathologists marked";
    this.showSeen();
    if (this.shown === TRUTH) this.renderTruth();
    else if (this.result) this.renderResult();
    else { this.dots.clear(); this.card.hidden = true; }
  }

  /** The mark saying whether the pane's model has seen this picture in training, from its case file. */
  showSeen() {
    const said = this.shown === TRUTH ? "" : (this.image.case.seen[this.shown] || "");
    this.seen.hidden = !said;
    this.seen.textContent = SEEN_TEXT[said] || "";
    this.seen.className = `seen ${SEEN_CLASS[said] || ""}`;
    this.seen.title = said ? `${SEEN_TITLE[said]} ${this.image.case.note}`.trim() : "";
  }

  renderTruth() {
    const marks = this.image.truth.filter((t) => inside(t, this.region));
    const counts = {};
    marks.forEach((t) => { counts[t.cls] = (counts[t.cls] || 0) + 1; });
    const names = Object.keys(counts).sort((a, b) => counts[b] - counts[a]);
    const colors = Object.fromEntries(names.map((n, i) => [n, classColor("marked", n, null, i)]));
    const visible = new Set(names.filter((n) => !this.hidden.has(n)));
    this.dots.show([], colors, visible, this.image.mpp, { truth: marks, ringRadius: RING_RADIUS, truthColors: colors });
    const area = this.region ? (this.region.w * this.region.h * this.image.mpp ** 2) / 1e6 : 0;
    const table = this.countTable(counts, names, colors, area);
    this.fillCard(number(marks.length), marks.length === 1 ? "cell marked by pathologists" : "cells marked by pathologists",
      this.region ? `in the region, ${areaText(area)}` : "on the whole picture", [table, make("p", "note small", this.image.truth_note)]);
  }

  renderResult() {
    const r = this.result, model = r.modelInfo;
    const names = unique([...model.classes, ...Object.keys(r.counts), ...(r.rows || []).map((x) => x.name)]).filter((n) => n !== ANY_NUCLEUS);
    const colors = Object.fromEntries(names.map((n, i) => [n, classColor("found", n, model.colors, i)]));
    if (r.rows) this.renderScored(r, model, names, colors);
    else this.renderCounted(r, model, names, colors);
  }

  /** A run on a labelled picture: dots and rings, how many marked cells were found, and the score table. */
  renderScored(r, model, names, colors) {
    const options = this.hooks.options();
    const marked = unique(r.truth.map((t) => t.cls));
    const truthColors = Object.fromEntries(marked.map((n, i) => [n, classColor("marked", n, null, i)]));
    const visible = new Set([...names, ...marked].filter((n) => !this.hidden.has(n)));
    this.dots.show(r.cells, colors, visible, this.image.mpp, {
      truth: options.marks ? r.truth : [], ringRadius: r.pairing.radius, onlyMistakes: options.onlyMistakes, truthColors,
    });
    const any = r.rows.find((row) => row.name === ANY_NUCLEUS);
    const extra = any.found - any.tp;
    const scores = scoreRows(r.rows, model.target_classes, colors, this.hidden, (name, shown) => this.toggleClass(name, shown));
    const table = make("table", "scores");
    const head = make("tr");
    ["", "Class", "Marked", "Found", "Precision", "Recall", "F1"].forEach((t, i) => head.append(make("th", i > 1 ? "num" : i ? "" : "toggle", t)));
    table.append(make("thead"), make("tbody"));
    table.tHead.append(head);
    table.tBodies[0].append(...scores.rows);
    const missed = r.truth.filter((t) => !t.matched).length, wrong = r.cells.filter((c) => !c.matched).length;
    const rule = `A dot pairs with a ring within ${(r.pairing.radius * this.image.mpp).toFixed(0)} µm`
      + (r.pairing.by_class ? ", when both are the same class." : ", whatever its class.");
    this.fillCard(any.true ? `${number(any.tp)} of ${number(any.true)}` : "0", any.true ? "marked cells found" : "cells marked here",
      extra === 1 ? "1 found that no pathologist marked" : `${number(extra)} found that no pathologist marked`, [
        table,
        make("p", "muted small", scores.few ? `Grey scores rest on fewer than ${FEW_CELLS} marked cells.` : ""),
        make("p", "muted small", `${rule} ${number(missed)} rings and ${number(wrong)} dots have no partner.`),
        make("p", "note small", r.truth_note),
        this.pooledPart(model),
        make("p", "muted small", model.description || ""),
      ]);
  }

  /** A run on an unlabelled image: the count of the model's target classes, and the count table. */
  renderCounted(r, model, names, colors) {
    const visible = new Set(names.filter((n) => !this.hidden.has(n)));
    this.dots.show(r.cells, colors, visible, this.image.mpp);
    const targets = model.target_classes;
    const total = targets.reduce((sum, c) => sum + (r.counts[c] || 0), 0);
    // A model counted in pixels has no physical scale, so it gets no area and no density.
    const pixels = model.units === "pixels";
    const table = this.countTable(r.counts, targets, colors, pixels ? null : r.area_mm2, model.count_label);
    const where = this.region ? "in the region" : "on the whole picture";
    this.fillCard(number(total), headlineNoun(targets, total, model.count_label),
      pixels ? where : `in ${areaText(r.area_mm2)}, ${number(Math.round(total / r.area_mm2))} per mm²`,
      [table, make("p", "muted small", `${number(r.cells.length)} ${model.count_label ? "found" : "nuclei"} in all.`), this.pooledPart(model),
        make("p", "muted small", model.description || "")]);
  }

  /**
   * The count table, whose boxes show and hide each class on the image. area is null for a model
   * counted in pixels, which drops the density column; label is the model's own word for what it counts.
   */
  countTable(counts, targets, colors, area, label = "") {
    const table = make("table");
    const head = make("tr");
    const columns = [["toggle", ""], ["", "Class"], ["num", label ? "Count" : "Cells"], ...(area === null ? [] : [["num", "per mm²"]])];
    columns.forEach(([c, t]) => head.append(make("th", c, t)));
    table.append(make("thead"), make("tbody"));
    table.tHead.append(head);
    table.tBodies[0].append(...countRows(counts, targets, colors, area, this.hidden, (name, shown) => this.toggleClass(name, shown)));
    return table;
  }

  /** Show or hide one class's dots and rings in this pane. */
  toggleClass(name, shown) {
    this.hidden = new Set(shown ? [...this.hidden].filter((n) => n !== name) : [...this.hidden, name]);
    this.render();
  }

  /** The whole development split's pooled score, or the button that computes it (CoNIC models only). */
  pooledPart(model) {
    const tiles = this.hooks.splitTiles();
    if (!tiles || model.task !== "inflammation") return make("span");
    if (this.pooled) {
      const head = pooledHeadline(this.pooled, model);
      return make("p", "pooled small", `Whole development split, ${number(this.pooled.tiles)} tiles: `
        + `${head.value === null ? "–" : head.value.toFixed(3)} ${head.label}. This is the score to quote.`);
    }
    const button = make("button", "pooled-button", `Score all ${number(tiles)} development tiles`);
    button.type = "button";
    if (model.slow) button.title = `${model.name} takes about a second per tile.`;
    button.addEventListener("click", () => this.hooks.onPooled(this));
    return button;
  }

  /** Fill the card: a headline (number and label), one line under it, and the details shown when open. */
  fillCard(big, label, line, details) {
    const top = make("button", "card-top");
    top.type = "button";
    top.setAttribute("aria-expanded", String(this.expanded));
    top.title = this.expanded ? "Hide the details" : "Show the details per class";
    top.append(make("span", "big num", big), make("span", "card-label", label), make("span", "card-line", line));
    top.addEventListener("click", () => { this.expanded = !this.expanded; this.render(); });
    const body = make("div", "card-body");
    body.hidden = !this.expanded;
    body.append(...details);
    this.card.replaceChildren(top, body);
    this.card.hidden = false;
  }
}
