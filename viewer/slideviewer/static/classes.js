// Display names and colours for cell classes, chosen to stand out on pink and purple H&E stain.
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

/** Return {label, color} for a class name, using the model's own colour when it gives one. */
function classLook(name, modelColors, index) {
  const known = CLASS_LOOK[name] || {};
  return {
    label: known.label || name.charAt(0).toUpperCase() + name.slice(1),
    color: (modelColors && modelColors[name]) || known.color || SPARE_COLORS[index % SPARE_COLORS.length],
  };
}
