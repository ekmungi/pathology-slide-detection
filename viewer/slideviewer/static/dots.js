// Draws one dot per detected cell on a canvas laid over the OpenSeadragon viewer.
// The canvas is redrawn whenever the view moves, so dots stay on their cells while zooming.

class DotLayer {
  /**
   * @param viewer the OpenSeadragon viewer
   * @param canvas the canvas element covering the viewer
   */
  constructor(viewer, canvas) {
    this.viewer = viewer;
    this.canvas = canvas;
    this.cells = [];
    this.colors = {};
    this.visible = new Set();
    this.mpp = 0.5;
    const redraw = () => this.draw();
    ["animation", "update-viewport", "resize", "open"].forEach((e) => viewer.addHandler(e, redraw));
  }

  /** Replace the cells; colors maps class to colour, visible is the set of classes to show. */
  show(cells, colors, visible, mpp) {
    this.cells = cells;
    this.colors = colors;
    this.visible = visible;
    this.mpp = mpp;
    this.draw();
  }

  clear() {
    this.show([], {}, new Set(), this.mpp);
  }

  /** Redraw all visible dots for the current view. */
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
    if (!this.cells.length || !this.viewer.world.getItemCount()) return;

    // One affine transform from image pixels to screen pixels (the viewer never rotates here).
    const vp = this.viewer.viewport;
    const origin = vp.imageToViewerElementCoordinates(new OpenSeadragon.Point(0, 0));
    const unit = vp.imageToViewerElementCoordinates(new OpenSeadragon.Point(1000, 0));
    const scale = (unit.x - origin.x) / 1000;
    // A dot about 3 µm across (mpp is the slide's µm per pixel), kept between 2.5 and 8 screen pixels.
    const radius = Math.max(2.5, Math.min(8, (1.5 / this.mpp) * scale));

    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(0,0,0,0.85)";
    for (const cell of this.cells) {
      if (!this.visible.has(cell.cls)) continue;
      const x = origin.x + cell.x * scale, y = origin.y + cell.y * scale;
      if (x < -radius || y < -radius || x > width + radius || y > height + radius) continue;
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = this.colors[cell.cls] || "#ffffff";
      ctx.fill();
      ctx.stroke();
    }
  }
}
