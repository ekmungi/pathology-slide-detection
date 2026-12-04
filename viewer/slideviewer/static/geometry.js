// The region's geometry, kept free of the page so it can be tested on its own: drawing a region,
// moving and resizing it, which part of it a press grabs, and how much of it is on screen.
// Regions are {x, y, w, h} in image pixels; boxes are {left, top, right, bottom} in screen pixels.

const geometry = (() => {
  const clamp = (value, low, high) => Math.min(Math.max(value, low), high);

  /** The region a drag spans from one image point to another, whichever way the drag went. */
  function spanned(a, b) {
    return {
      x: Math.round(Math.min(a.x, b.x)), y: Math.round(Math.min(a.y, b.y)),
      w: Math.round(Math.abs(b.x - a.x)), h: Math.round(Math.abs(b.y - a.y)),
    };
  }

  /**
   * The region after one part of it was dragged by (dx, dy) image pixels. part is "move" or the sides
   * grabbed, such as "n" or "se". A moved region keeps its size and stays inside the image; a dragged
   * side stops at the image's border, and a side dragged past the opposite one flips the region.
   */
  function edited(start, part, dx, dy, image) {
    if (part === "move") {
      return {
        x: Math.round(clamp(start.x + dx, 0, Math.max(0, image.width - start.w))),
        y: Math.round(clamp(start.y + dy, 0, Math.max(0, image.height - start.h))),
        w: start.w, h: start.h,
      };
    }
    let left = start.x, top = start.y, right = start.x + start.w, bottom = start.y + start.h;
    if (part.includes("w")) left = clamp(left + dx, 0, image.width);
    if (part.includes("e")) right = clamp(right + dx, 0, image.width);
    if (part.includes("n")) top = clamp(top + dy, 0, image.height);
    if (part.includes("s")) bottom = clamp(bottom + dy, 0, image.height);
    return spanned({ x: left, y: top }, { x: right, y: bottom });
  }

  /**
   * Which part of a region's box a press at point grabs: a corner such as "nw" or a side such as "e"
   * within reach pixels of it, "move" inside, or null outside. Inside a box that covers the whole pane
   * (to within reach pixels, since a region's edges are whole image pixels) a press grabs nothing, so the
   * drag pans the image instead of moving a region whose edges are off screen.
   */
  function partAt(box, point, pane, reach) {
    const near = (value, edge) => Math.abs(value - edge) <= reach;
    const within = point.x >= box.left - reach && point.x <= box.right + reach
      && point.y >= box.top - reach && point.y <= box.bottom + reach;
    if (!within) return null;
    const vertical = near(point.y, box.top) ? "n" : near(point.y, box.bottom) ? "s" : "";
    const horizontal = near(point.x, box.left) ? "w" : near(point.x, box.right) ? "e" : "";
    if (vertical || horizontal) return vertical + horizontal;
    const fillsPane = box.left <= reach && box.top <= reach && box.right >= pane.width - reach && box.bottom >= pane.height - reach;
    return fillsPane ? null : "move";
  }

  /** The share of a region (0 to 1) that lies inside the view, both in image pixels. */
  function shareOnScreen(region, view) {
    const area = region.w * region.h;
    if (area <= 0) return 0;
    const w = Math.min(region.x + region.w, view.x + view.w) - Math.max(region.x, view.x);
    const h = Math.min(region.y + region.h, view.y + view.h) - Math.max(region.y, view.y);
    return w > 0 && h > 0 ? (w * h) / area : 0;
  }

  return { spanned, edited, partAt, shareOnScreen };
})();

if (typeof module !== "undefined") module.exports = geometry; // for the tests, which run in Node
