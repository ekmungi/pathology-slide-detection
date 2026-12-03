// Shows what the server is doing during a run (or while it prepares models at start-up), by
// asking /api/progress a few times a second and turning the stage into a sentence and a bar.

const STAGE_TEXT = {
  waiting: () => "Waiting for the previous run to stop",
  warming: (p) => `Preparing ${p.detail || "the model"} for the first count`,
  running: () => "Starting",
  loading: (p) => `Loading ${p.detail || "the model"} onto the graphics card`,
  reading: () => "Reading the region from the slide",
  finding: (p) => (p.total ? `Finding cells: ${p.done} of ${p.total} patches` : "Finding cells"),
};

class ProgressView {
  /** @param elements {box, text, time, bar}: the progress section and its parts */
  constructor(elements) {
    this.el = elements;
    this.timer = null;
    this.started = 0;
  }

  /** Start polling; onIdle is called once the server reports it is idle (for the start-up check). */
  start(onIdle) {
    this.stop();
    this.started = performance.now();
    this.el.box.hidden = false;
    this.render({ stage: "running" });
    const poll = async () => {
      try {
        const status = await fetch("/api/progress").then((r) => r.json());
        if (status.stage === "idle" && onIdle) { this.stop(); onIdle(); return; }
        this.render(status);
      } catch (error) { /* the run itself reports a lost server; keep polling quietly */ }
    };
    poll();
    this.timer = setInterval(poll, 250);
  }

  stop() {
    clearInterval(this.timer);
    this.timer = null;
    this.el.box.hidden = true;
  }

  render(status) {
    const say = STAGE_TEXT[status.stage];
    if (!say) return; // "idle" between the run's end and the page receiving its result
    this.el.text.textContent = say(status);
    this.el.time.textContent = `${((performance.now() - this.started) / 1000).toFixed(1)} s`;
    const known = status.stage === "finding" && status.total > 0;
    this.el.bar.classList.toggle("unknown", !known);
    this.el.bar.style.width = known ? `${Math.round((100 * status.done) / status.total)}%` : "";
  }
}
