// The region: drawn on any pane and shown on all of them. Once drawn, it can be moved by dragging it
// and resized by dragging its edges or corners; an edit marks the counts out of date. Count cells
// counts the region while it is on screen, and what is on screen otherwise (count.js).

const HANDLE_PX = 8;          // how near an edge or corner, in screen pixels, a press grabs it
const MIN_REGION_PX = 4;      // a region thinner than this, in image pixels, is a slip of the mouse
const ON_SCREEN_SHARE = 0.9;  // the share of a region on screen for Count cells to count it, not the view
const CURSORS = { n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize", nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize", move: "move" };
const HINTS = {
  drawing: "Drag on any pane to draw the region. Press Esc to stop drawing.",
  region: "Drag the region to move it, or its edges to resize it. Count cells counts it while it is on screen; Delete removes it.",
  view: "Count cells counts what is on screen. To count a smaller area, draw a region.",
};

/** The rectangle shown on the panes: the region drawn, or else the area last counted. */
const outline = () => state.selection || state.counted;

/** The outline's element on a pane, made once, with its eight handles for resizing. */
function outlineElement(pane) {
  if (!pane.outline) {
    pane.outline = make("div", "selection");
    ["nw", "n", "ne", "e", "se", "s", "sw", "w"].forEach((side) => pane.outline.append(make("span", `handle ${side}`)));
  }
  return pane.outline;
}

/**
 * Show the outline on every pane where an image is open, or take it away when there is none. Only a
 * drawn region has handles and can be edited; the outline of an area counted without one only shows
 * what was counted, so a drag on it pans the image.
 */
function drawOutline() {
  const rect = outline();
  panes.forEach((p) => {
    const element = outlineElement(p), placed = !!p.viewer.getOverlayById(element);
    element.classList.toggle("editable", !!state.selection);
    if (!rect || !p.viewer.world.getItemCount()) { if (placed) p.viewer.removeOverlay(element); return; }
    const where = p.viewer.viewport.imageToViewportRectangle(rect.x, rect.y, rect.w, rect.h);
    if (placed) p.viewer.updateOverlay(element, where); else p.viewer.addOverlay(element, where);
  });
}

function clearSelection() {
  state.selection = null;
  drawOutline();
  updateHint();
}

function setDrawing(on) {
  state.drawing = on;
  panes.forEach((p) => { p.view.style.cursor = ""; }); // the crosshair of drawing mode shows, not a resize cursor
  $("select").classList.toggle("active", on);
  $("panes").classList.toggle("drawing", on);
  updateHint();
}

/** Mark the counts as out of date (the region changed after they were made) or as current. */
function setStale(on) {
  state.stale = on;
  $("panes").classList.toggle("stale", on);
}

/** The hint under the panes says what to do next; it goes once the counts on screen are current. */
function updateHint() {
  const hint = $("hint");
  hint.textContent = state.drawing ? HINTS.drawing : state.selection ? HINTS.region : HINTS.view;
  const counted = state.running > 0 || panes.some((p) => p.result);
  hint.hidden = !state.drawing && counted && !state.stale;
}

/** The outline's box in a pane's screen pixels. */
function boxOnScreen(viewer, rect) {
  const vp = viewer.viewport;
  const a = vp.imageToViewerElementCoordinates(new OpenSeadragon.Point(rect.x, rect.y));
  const b = vp.imageToViewerElementCoordinates(new OpenSeadragon.Point(rect.x + rect.w, rect.y + rect.h));
  return { left: a.x, top: a.y, right: b.x, bottom: b.y };
}

/** The part of the drawn region under a point in a pane, as geometry.partAt names it, or null. */
function grabbed(pane, point) {
  const rect = state.selection; // an area counted without a drawn region cannot be grabbed
  if (!rect || !state.image || !pane.viewer.world.getItemCount()) return null;
  const size = { width: pane.view.clientWidth, height: pane.view.clientHeight };
  return geometry.partAt(boxOnScreen(pane.viewer, rect), point, size, HANDLE_PX);
}

/** After a region is drawn: its counts start afresh. */
function regionDrawn() {
  if (state.selection.w < MIN_REGION_PX || state.selection.h < MIN_REGION_PX) {
    clearSelection(); // a slip of the mouse: the area counted shows again, with its counts current
    setStale(false);
    return;
  }
  forgetRuns();
  clearCounts();
  drawOutline();
  setNotice("Region drawn. Press Count cells.");
}

/** After a region is moved or resized: the counts stay on screen, marked out of date. */
function regionEdited() {
  forgetRuns();
  const counts = panes.some((p) => p.result || p.region);
  setStale(counts);
  setNotice(counts ? "The region changed. Press Count cells to count it again." : "Region changed. Press Count cells.");
  updateHint();
}

/** Let a pane draw a region (in drawing mode, or with Shift held) and move or resize the one shown. */
function wireRegion(pane) {
  const viewer = pane.viewer;
  let drag = null; // {part: "draw" or the part grabbed, from: image point, start: the region before, moved}
  let pressedOnRegion = false; // a quick edit of the region must not also count as a click that zooms
  viewer.addHandler("canvas-press", (e) => {
    const from = viewer.viewport.viewerElementToImageCoordinates(e.position);
    if (state.drawing || e.originalEvent.shiftKey) { drag = { part: "draw", from }; return; }
    const part = grabbed(pane, e.position);
    drag = part ? { part, from, start: state.selection } : null;
    pressedOnRegion = !!part;
  });
  viewer.addHandler("canvas-drag", (e) => {
    if (!drag) return;
    e.preventDefaultAction = true; // the viewer does not pan while a region is drawn or edited
    drag.moved = true;
    const now = viewer.viewport.viewerElementToImageCoordinates(e.position);
    if (drag.part === "draw") state.selection = geometry.spanned(drag.from, now);
    else {
      const next = geometry.edited(drag.start, drag.part, now.x - drag.from.x, now.y - drag.from.y, state.image);
      if (next.w < MIN_REGION_PX || next.h < MIN_REGION_PX) return; // a region is never resized away
      state.selection = next;
    }
    drawOutline();
  });
  viewer.addHandler("canvas-release", () => {
    if (!drag) return;
    const { part, start, moved } = drag;
    drag = null;
    if (part === "draw") setDrawing(false);
    if (!moved) return; // a press without a drag changes nothing
    if (part === "draw") regionDrawn();
    else if (!sameRegion(state.selection, start)) regionEdited();
  });
  viewer.addHandler("canvas-click", (e) => {
    if (state.drawing || e.originalEvent.shiftKey || pressedOnRegion) e.preventDefaultAction = true;
  });
  // The pointer shows what a drag would do: resize at an edge or corner, move inside the region.
  pane.view.addEventListener("pointermove", (e) => {
    if (drag || state.drawing) return;
    const box = pane.view.getBoundingClientRect();
    const part = e.shiftKey ? null : grabbed(pane, { x: e.clientX - box.left, y: e.clientY - box.top });
    pane.view.style.cursor = CURSORS[part] || "";
  }, { passive: true });
}

/**
 * Delete or Backspace removes the drawn region, unless the focus is in a list or a field. The outline
 * of the area last counted stays, without handles, to show what the counts on screen cover.
 */
function removeRegionKey(e) {
  if ((e.key !== "Delete" && e.key !== "Backspace") || !state.selection) return false;
  if (e.target.closest && e.target.closest("input, select, textarea")) return false;
  clearSelection();
  setStale(false); // the area counted is shown again, so its counts are current again
  drawOutline();
  setNotice("");
  return true;
}

/** The visible part of the image in the leading pane (the first pane when the leader is hidden), in image pixels. */
function visibleRegion() {
  const viewer = (state.leader && !state.leader.el.hidden ? state.leader : panes[0]).viewer;
  const bounds = viewer.viewport.viewportToImageRectangle(viewer.viewport.getBounds(true));
  return { x: Math.round(bounds.x), y: Math.round(bounds.y), w: Math.round(bounds.width), h: Math.round(bounds.height) };
}

/** Keep the region inside the image so the server never gets negative coordinates. */
function clampToImage(r) {
  const x = Math.max(0, r.x), y = Math.max(0, r.y);
  return { x, y, w: Math.max(1, Math.min(r.w - (x - r.x), state.image.width - x)), h: Math.max(1, Math.min(r.h - (y - r.y), state.image.height - y)) };
}

/**
 * What Count cells counts: the drawn region while most of it is on screen, otherwise what is on
 * screen, so zooming in on part of a region and pressing Count cells counts what you see.
 */
function regionToCount() {
  const view = visibleRegion();
  if (state.selection && geometry.shareOnScreen(state.selection, view) >= ON_SCREEN_SHARE) return { region: clampToImage(state.selection), fromView: false };
  return { region: clampToImage(view), fromView: true, replaced: !!state.selection };
}
