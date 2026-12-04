// Each case (one image) keeps its own view while the page is open: the layout, each pane's model,
// results and class filter, the zoom and centre, the region drawn and the region counted, and whether
// the counts were out of date. Going back
// to a case shows it as it was left. snapshot() gathers the viewer's whole state in one place, which
// is what a saved session would store.

const MAX_CASES = 12; // cases kept with their results; the least recently used is dropped beyond this

/** The open case's view, or null when no image is open. */
function caseView() {
  if (!state.image) return null;
  const lead = state.leader && !state.leader.el.hidden ? state.leader : panes[0];
  const viewport = lead.viewer.viewport;
  const open = lead.viewer.world.getItemCount() > 0 && lead.opened === state.image.id;
  const centre = open ? viewport.getCenter() : null;
  return {
    image: state.image.id,
    layout: state.layout,
    selection: state.selection,
    counted: state.counted,
    stale: state.stale,
    view: open ? { zoom: viewport.getZoom(), x: centre.x, y: centre.y } : null,
    panes: panes.map((p) => p.snapshot()),
  };
}

/** Keep the open case's view, so that going back to the case shows it as it was left. */
function keepCase() {
  const current = caseView();
  if (!current) return;
  const before = state.cases.get(current.image);
  // A case left before its picture finished opening has no view of its own: keep the one it had.
  const view = current.view || !before ? current : { ...current, view: before.view };
  state.cases.delete(view.image); // set again below, so the Map's order is the order of use
  state.cases.set(view.image, view);
  while (state.cases.size > MAX_CASES) state.cases.delete(state.cases.keys().next().value);
}

/** Show a case as it was left: its region drawn, the region counted, and each pane's results. */
function restoreCase(saved) {
  state.selection = saved.selection;
  state.counted = saved.counted;
  drawOutline(); // panes still opening draw it when they open
  panes.forEach((p, i) => p.restore(saved.panes[i]));
  setStale(!!saved.stale);
  updateHint();
}

/**
 * The viewer's whole state in one place: the task, the cases open and the active one, and for each
 * case its layout, its panes (model, results, hidden classes) and its view, plus the colours and the
 * display options. A saved session would store this.
 */
function snapshot() {
  keepCase();
  return {
    task: state.task,
    active: state.image ? state.image.id : null,
    cases: [...state.cases.values()],
    colors: chosenColors(),
    options: panel.options(),
  };
}
