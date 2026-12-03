// Display names and colours for cell classes, chosen to stand out on pink and purple H&E stain.
// The colours can be changed on the page; the changes are kept in this browser between visits.
const CLASS_LOOK = {
  lymphocyte: { label: "Lymphocyte", color: "#22d3ee" },
  plasma: { label: "Plasma cell", color: "#facc15" },
  neutrophil: { label: "Neutrophil", color: "#4ade80" },
  eosinophil: { label: "Eosinophil", color: "#f97316" },
  inflammatory: { label: "Inflammatory cell (all four types)", color: "#22d3ee" },
  epithelial: { label: "Epithelial cell", color: "#e5e7eb" },
  connective: { label: "Connective-tissue cell", color: "#a78bfa" },
  neoplastic: { label: "Neoplastic cell", color: "#f472b6" },
  dead: { label: "Dead cell", color: "#94a3b8" },
  nucleus: { label: "Nucleus (no class)", color: "#facc15" },
};

// Colours for classes that a model brings and the table above does not know.
const SPARE_COLORS = ["#fb7185", "#34d399", "#60a5fa", "#fbbf24", "#c084fc", "#2dd4bf"];
const COLOR_STORE = "viewer.colors"; // {found: {class: "#rrggbb"}, marked: {...}}: the colours chosen on the page
let protocolColors = { found: {}, marked: {} }; // the active task's colours, from its protocol.json

/** Use a task's protocol colours, {found, marked}, under the colours chosen on the page. */
function setProtocolColors(colors) {
  protocolColors = { found: (colors && colors.found) || {}, marked: (colors && colors.marked) || {} };
}

/** The colours chosen on the page, by kind ("found" for the model's dots, "marked" for the rings). */
function chosenColors() {
  try {
    const saved = JSON.parse(localStorage.getItem(COLOR_STORE) || "{}");
    return { found: saved.found || {}, marked: saved.marked || {} };
  } catch (error) {
    return { found: {}, marked: {} }; // a damaged entry falls back to the standard colours
  }
}

function saveColor(kind, name, color) {
  const colors = chosenColors();
  colors[kind] = { ...colors[kind], [name]: color };
  localStorage.setItem(COLOR_STORE, JSON.stringify(colors));
}

function resetColors() { localStorage.removeItem(COLOR_STORE); }

/** The label of a class, from the table above or its own name. */
function classLabel(name) {
  return (CLASS_LOOK[name] || {}).label || name.charAt(0).toUpperCase() + name.slice(1);
}

/** The standard colour of a class: the model's own, the table's, or a spare one. */
function standardColor(name, modelColors, index = 0) {
  return (modelColors && modelColors[name]) || (CLASS_LOOK[name] || {}).color || SPARE_COLORS[index % SPARE_COLORS.length];
}

/** The colour to draw a class in: chosen on the page, else the task's protocol, else the standard one. */
function classColor(kind, name, modelColors, index = 0) {
  return chosenColors()[kind][name] || protocolColors[kind][name] || standardColor(name, kind === "found" ? modelColors : null, index);
}

/** Kept for the parts of the page that ask for both at once: {label, color} of a model's class. */
function classLook(name, modelColors, index) {
  return { label: classLabel(name), color: classColor("found", name, modelColors, index) };
}
