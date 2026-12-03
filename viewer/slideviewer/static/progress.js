// Follows what the server is doing during runs (and while it prepares models at start-up), by asking
// /api/progress a few times a second. The server runs one model at a time, so while one pane's model
// runs the others wait; each pane turns the status into its own sentence.

const formatCount = (n) => n.toLocaleString("en-GB"); // 3,431 rather than 3431
const POLL_MS = 250; // four times a second: smooth enough for the bar, light on the server
const STAGE_TEXT = {
  waiting: () => "Waiting for the graphics card",
  warming: (p) => `Preparing ${p.detail || "the model"} for the first count`,
  running: () => "Starting",
  loading: (p) => `Loading ${p.detail || "the model"} onto the graphics card`,
  reading: () => "Reading the region from the slide",
  finding: (p) => (p.total ? `Finding cells: ${formatCount(p.done)} of ${formatCount(p.total)} patches` : "Finding cells"),
  scoring: (p) => (p.total ? `Scoring tiles: ${formatCount(p.done)} of ${formatCount(p.total)}` : "Scoring tiles"),
  pairing: () => "Pairing the model's cells with the marked cells",
};
const COUNTED_STAGES = new Set(["finding", "scoring"]); // the stages that report how far they are
const WAITING_TEXT = "Waiting: the graphics card runs one model at a time";

/** The sentence for a status, or "" for idle. */
function stageText(status) {
  const say = STAGE_TEXT[status.stage];
  return say ? say(status) : "";
}

/** How far the stage is, between 0 and 1, or null when the stage does not report it. */
function stageFraction(status) {
  return COUNTED_STAGES.has(status.stage) && status.total > 0 ? status.done / status.total : null;
}

class RunWatcher {
  /** @param onStatus called with each status the server reports while watching */
  constructor(onStatus) {
    this.onStatus = onStatus;
    this.timer = null;
  }

  /** Start polling, unless already polling. */
  start() {
    if (this.timer) return;
    const poll = async () => {
      try {
        this.onStatus(await fetch("/api/progress").then((r) => r.json()));
      } catch (error) { /* each run reports a lost server itself; keep polling quietly */ }
    };
    poll();
    this.timer = setInterval(poll, POLL_MS);
  }

  stop() {
    clearInterval(this.timer);
    this.timer = null;
  }
}
