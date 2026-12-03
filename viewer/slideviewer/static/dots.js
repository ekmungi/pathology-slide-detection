// Draws one dot per detected cell on a canvas laid over the OpenSeadragon viewer, and on labelled
// tiles one ring per cell the pathologists marked. The canvas is redrawn whenever the view moves,
// so the marks stay on their cells while zooming.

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
    const redraw = () => this.draw();
    ["animation", "update-viewport", "resize", "open"].forEach((e) => viewer.addHandler(e, redraw));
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
    this.draw();
  }

  clear() {
    this.show([], {}, new Set(), this.mpp);
  }

  /** Whether a mark is drawn: its class is shown, and it is a mistake when only mistakes are shown. */
  shows(mark) {
    return this.visible.has(mark.cls) && !(this.onlyMistakes && mark.matched);
  }

  /** Redraw all visible marks for the current view: rings first, so the dots sit on top. */
  draw() {
    const canvas = this.canvas;
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (canvas.width !== width * ratio || canvas.height !== height * ratio) {
      canvas.width = width * ratio;
      canvas.height = height * ratio;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    if ((!this.cells.length && !this.truth.length) || !this.viewer.world.getItemCount()) return;

    // One affine transform from image pixels to screen pixels (the viewer never rotates here).
    const vp = this.viewer.viewport;
    const origin = vp.imageToViewerElementCoordinates(new OpenSeadragon.Point(0, 0));
    const unit = vp.imageToViewerElementCoordinates(new OpenSeadragon.Point(1000, 0));
    const scale = (unit.x - origin.x) / 1000;
    // A dot about 3 µm across (mpp is the slide's µm per pixel), kept between 2.5 and 8 screen pixels.
    const radius = Math.max(2.5, Math.min(8, (1.5 / this.mpp) * scale));
    const ring = Math.max(radius + 3, this.ringRadius * scale);
    const onScreen = (x, y, r) => x > -r && y > -r && x < width + r && y < height + r;

    for (const mark of this.truth) {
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
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(0,0,0,0.85)";
    for (const cell of this.cells) {
      const x = origin.x + cell.x * scale, y = origin.y + cell.y * scale;
      if (!this.shows(cell) || !onScreen(x, y, radius)) continue;
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = this.colors[cell.cls] || "#ffffff";
      ctx.fill();
      ctx.stroke();
    }
  }
}
