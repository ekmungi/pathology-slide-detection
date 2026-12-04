// Tests for the region geometry in static/geometry.js: drawing, moving and resizing a region, which
// part of a region a press grabs, and how much of a region is on screen. Run with `node --test`.

const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const geo = require(path.join(__dirname, "..", "..", "slideviewer", "static", "geometry.js"));

const IMAGE = { width: 1000, height: 800 };

test("a drag spans a region whichever way it goes", () => {
  assert.deepEqual(geo.spanned({ x: 50.4, y: 80 }, { x: 10, y: 20.6 }), { x: 10, y: 21, w: 40, h: 59 });
});

test("moving keeps the size and stays inside the image", () => {
  const start = { x: 100, y: 100, w: 200, h: 100 };
  assert.deepEqual(geo.edited(start, "move", 30, -20, IMAGE), { x: 130, y: 80, w: 200, h: 100 });
  assert.deepEqual(geo.edited(start, "move", 5000, -5000, IMAGE), { x: 800, y: 0, w: 200, h: 100 });
});

test("dragging a corner or an edge moves only that side", () => {
  const start = { x: 100, y: 100, w: 200, h: 100 };
  assert.deepEqual(geo.edited(start, "se", 50, 20, IMAGE), { x: 100, y: 100, w: 250, h: 120 });
  assert.deepEqual(geo.edited(start, "nw", -50, 30, IMAGE), { x: 50, y: 130, w: 250, h: 70 });
  assert.deepEqual(geo.edited(start, "e", 10, 99, IMAGE), { x: 100, y: 100, w: 210, h: 100 });
  assert.deepEqual(geo.edited(start, "n", 99, -10, IMAGE), { x: 100, y: 90, w: 200, h: 110 });
});

test("dragging an edge past the other side flips the region instead of making it negative", () => {
  const start = { x: 100, y: 100, w: 200, h: 100 };
  assert.deepEqual(geo.edited(start, "e", -300, 0, IMAGE), { x: 0, y: 100, w: 100, h: 100 });
});

test("a resized edge stops at the image's border", () => {
  const start = { x: 100, y: 100, w: 200, h: 100 };
  assert.deepEqual(geo.edited(start, "sw", -500, 5000, IMAGE), { x: 0, y: 100, w: 300, h: 700 });
});

test("a press near an edge or a corner grabs it, inside moves, outside grabs nothing", () => {
  const box = { left: 100, top: 100, right: 300, bottom: 200 };
  const pane = { width: 800, height: 600 };
  assert.equal(geo.partAt(box, { x: 102, y: 103 }, pane, 8), "nw");
  assert.equal(geo.partAt(box, { x: 299, y: 150 }, pane, 8), "e");
  assert.equal(geo.partAt(box, { x: 200, y: 205 }, pane, 8), "s");
  assert.equal(geo.partAt(box, { x: 200, y: 150 }, pane, 8), "move");
  assert.equal(geo.partAt(box, { x: 50, y: 150 }, pane, 8), null);
});

test("inside a region that fills the pane a drag pans, but its edges can still be grabbed", () => {
  const box = { left: -10, top: -10, right: 900, bottom: 700 };
  const pane = { width: 800, height: 600 };
  assert.equal(geo.partAt(box, { x: 400, y: 300 }, pane, 8), null);
  const edgeOnScreen = { left: 20, top: -10, right: 900, bottom: 700 };
  assert.equal(geo.partAt(edgeOnScreen, { x: 22, y: 300 }, pane, 8), "w");
  assert.equal(geo.partAt(edgeOnScreen, { x: 400, y: 300 }, pane, 8), "move");
});

test("the share on screen is the part of the region inside the view", () => {
  const region = { x: 0, y: 0, w: 100, h: 100 };
  assert.equal(geo.shareOnScreen(region, { x: 0, y: 0, w: 500, h: 500 }), 1);
  assert.equal(geo.shareOnScreen(region, { x: 50, y: 0, w: 500, h: 500 }), 0.5);
  assert.equal(geo.shareOnScreen(region, { x: 200, y: 200, w: 50, h: 50 }), 0);
  assert.equal(geo.shareOnScreen({ x: 0, y: 0, w: 0, h: 0 }, region), 0);
});

test("a box that fills the pane to within a pixel or two still counts as filling it", () => {
  const pane = { width: 800, height: 600 };
  const rounded = { left: 0.6, top: -0.2, right: 799.4, bottom: 600.3 }; // a counted view, rounded to image pixels
  assert.equal(geo.partAt(rounded, { x: 400, y: 300 }, pane, 8), null);
});
