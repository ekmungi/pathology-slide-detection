// Draws one dot per detected cell on a canvas laid over the OpenSeadragon viewer, and on labelled
// tiles one ring per cell the pathologists marked. The canvas is redrawn once per frame while the view
// moves, so the marks stay on their cells while zooming. The dots of one class are drawn as one path,
// filled and outlined once: with 20,000 cells on screen that took 32 ms a frame against 63 ms for
// drawing each circle on its own. Rings are fewer and stay one circle at a time, which measured faster.

class DotLayer {
  /**
   * @param viewer the OpenSeadragon viewer
   * @param canvas the canvas element covering the viewer
   */
  constructor(viewer, canvas) {
    this.viewer = viewer;
    this.canvas = canvas;
    this.cells = [];
    this.truth = [];
    this.colors = {};
    this.truthColors = {};
    this.visible = new Set();
    this.mpp = 0.5;
    this.ringRadius = 6;
    this.onlyMistakes = false;
    this.version = 0; // counts changes to the marks, so a redraw with nothing changed can be skipped
    this.drawn = "";  // the view and marks the canvas shows now
    // "update-viewport" fires once per frame in which the viewer draws, which covers every animation
    // frame; "animation" fires in the same frames, so listening to it too would draw twice per frame.
    const redraw = () => this.draw();
    ["update-viewport", "resize", "open"].forEach((e) => viewer.addHandler(e, redraw));
  }

  /**
   * Replace the marks. colors maps class to colour, visible is the set of classes to show.
   * extra (labelled tiles only): truth, the marked cells; ringRadius, the pairing distance in image
   * pixels, which is the ring's size; onlyMistakes, which hides every mark that found a partner;
   * truthColors, the rings' colours by class (the dots' colours when absent).
   */
  show(cells, colors, visible, mpp, extra = {}) {
    this.cells = cells;
    this.colors = colors;
    this.visible = visible;
    this.mpp = mpp;
    this.truth = extra.truth || [];
    this.ringRadius = extra.ringRadius || 6;
    this.onlyMistakes = !!extra.onlyMistakes;
    this.truthColors = extra.truthColors || colors;
    this.version++;
    this.draw();
  }

  clear() {
    this.show([], {}, new Set(), this.mpp);
  }

  /** Whether a mark is drawn: its class is shown, and it is a mistake when only mistakes are shown. */
  shows(mark) {
    return this.visible.has(mark.cls) && !(this.onlyMistakes && mark.matched);
  }

  /** Redraw all visible marks for the current view, unless the view and the marks are as last drawn. */
  draw() {
    const canvas = this.canvas;
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    const open = this.viewer.world.getItemCount() > 0;
    // One affine transform from image pixels to screen pixels (the viewer never rotates here).
    const vp = this.viewer.viewport;
    const origin = open ? vp.imageToViewerElementCoordinates(new OpenSeadragon.Point(0, 0)) : { x: 0, y: 0 };
    const unit = open ? vp.imageToViewerElementCoordinates(new OpenSeadragon.Point(1000, 0)) : { x: 0, y: 0 };
    const scale = (unit.x - origin.x) / 1000;
    // Tiles arriving make the viewer draw without moving; then the marks are already right.
    const key = `${this.version} ${width} ${height} ${ratio} ${origin.x} ${origin.y} ${scale}`;
    if (key === this.drawn) return;
    this.drawn = key;
    if (canvas.width !== width * ratio || canvas.height !== height * ratio) {
      canvas.width = width * ratio;
      canvas.height = height * ratio;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    if ((!this.cells.length && !this.truth.length) || !open) return;

    // A dot about 3 µm across (mpp is the slide's µm per pixel), kept between 2.5 and 8 screen pixels.
    const radius = Math.max(2.5, Math.min(8, (1.5 / this.mpp) * scale));
    const ring = Math.max(radius + 3, this.ringRadius * scale);
    const onScreen = (x, y, r) => x > -r && y > -r && x < width + r && y < height + r;

    for (const mark of this.truth) { // rings first, so the dots sit on top
      const x = origin.x + mark.x * scale, y = origin.y + mark.y * scale;
      if (!this.shows(mark) || !onScreen(x, y, ring)) continue;
      ctx.beginPath();
      ctx.arc(x, y, ring, 0, Math.PI * 2);
      ctx.lineWidth = 4.5;
      ctx.strokeStyle = "rgba(0,0,0,0.7)"; // a dark halo keeps a pale ring visible on pale stain
      ctx.stroke();
      ctx.lineWidth = 2;
      ctx.strokeStyle = this.truthColors[mark.cls] || "#ffffff";
      ctx.stroke();
    }

    const paths = new Map(); // class -> one path holding every dot of that class on screen
    for (const cell of this.cells) {
      const x = origin.x + cell.x * scale, y = origin.y + cell.y * scale;
      if (!this.shows(cell) || !onScreen(x, y, radius)) continue;
      let path = paths.get(cell.cls);
      if (!path) paths.set(cell.cls, (path = new Path2D()));
      path.moveTo(x + radius, y); // start each circle on its own edge, so no line joins it to the one before
      path.arc(x, y, radius, 0, Math.PI * 2);
    }
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(0,0,0,0.85)";
    paths.forEach((path, cls) => {
      ctx.fillStyle = this.colors[cls] || "#ffffff";
      ctx.fill(path);
      ctx.stroke(path);
    });
  }
}
