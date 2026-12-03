// Tables for a pane's results: counts per class on any image, and scores against the pathologists'
// marks on a labelled picture. Text from models and files is always set with textContent.

const ANY_NUCLEUS = "any nucleus"; // the server's row that ignores class (labelled.ANY)
const FEW_CELLS = 10; // below this many marked cells a class's scores are greyed: too few to trust
const FEW_TITLE = `Fewer than ${FEW_CELLS} marked cells: too few for a reliable score`;
const INFLAMMATORY = new Set(["lymphocyte", "plasma", "neutrophil", "eosinophil", "inflammatory"]);
const number = (n) => n.toLocaleString("en-GB");

/** Make an element with a class name and text. */
function make(tag, className = "", text = "") {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text) element.textContent = text;
  return element;
}

/** A table cell with a number; scarce greys it for resting on too few marked cells. */
function numberCell(text, scarce = false) {
  const td = make("td", scarce ? "num few" : "num", text);
  if (scarce) td.title = FEW_TITLE;
  return td;
}

/** The box that shows or hides a class on the image; onToggle(name, shown) is called when it changes. */
function toggleCell(name, hidden, onToggle) {
  const box = make("input");
  box.type = "checkbox";
  box.checked = !hidden.has(name);
  box.setAttribute("aria-label", `Show ${classLabel(name)} on the image`);
  box.addEventListener("change", () => onToggle(name, box.checked));
  const cell = make("td", "toggle");
  cell.append(box);
  return cell;
}

/** A class's name cell, with its colour swatch. */
function labelCell(name, color) {
  const td = make("td", "label");
  const swatch = make("span", "swatch");
  swatch.style.background = color;
  td.append(swatch, classLabel(name));
  return td;
}

/** The noun for a count of the model's target classes: the model's own label, or "inflammatory cells", "nuclei"... */
function headlineNoun(targets, total, label = "") {
  if (label) return label;
  if (targets.length && targets.every((c) => INFLAMMATORY.has(c))) return total === 1 ? "inflammatory cell" : "inflammatory cells";
  if (targets.length === 1 && targets[0] === "nucleus") return total === 1 ? "nucleus" : "nuclei";
  return total === 1 ? "target cell" : "target cells";
}

/** Score rows in reading order: target classes, other classes on the picture, then all nuclei. */
function orderedRows(rows, targets) {
  const rank = (name) => (name === ANY_NUCLEUS ? 2 : targets.includes(name) ? 0 : 1);
  return rows
    .filter((r) => r.name === ANY_NUCLEUS || r.true || r.found) // only the classes on this picture
    .sort((a, b) => rank(a.name) - rank(b.name) || targets.indexOf(a.name) - targets.indexOf(b.name));
}

/**
 * Score table rows (show box, Class, Marked, Found, Precision, Recall, F1). A class's box hides its
 * dots and its rings. Returns {rows, few}: few says whether any row is greyed for resting on fewer
 * than FEW_CELLS marked cells.
 */
function scoreRows(rows, targets, colors, hidden, onToggle) {
  let few = false;
  const built = orderedRows(rows, targets).map((row) => {
    const sum = row.name === ANY_NUCLEUS;
    const tr = make("tr", sum ? "sum" : "");
    tr.classList.toggle("off", hidden.has(row.name));
    tr.append(sum ? make("td", "toggle") : toggleCell(row.name, hidden, onToggle));
    const label = row.name === ANY_NUCLEUS ? make("td", "label", "All nuclei, any type") : labelCell(row.name, colors[row.name]);
    const scarce = row.true < FEW_CELLS;
    few = few || scarce;
    const score = (v) => numberCell(v === null ? "–" : v.toFixed(2), scarce);
    tr.append(label, numberCell(number(row.true)), numberCell(number(row.found)), score(row.precision), score(row.recall), score(row.f1));
    return tr;
  });
  return { rows: built, few };
}

/**
 * Count table rows (show box, Class, Cells, per mm²). area is in mm², or null for a model counted in
 * pixels, whose rows have no density. hidden is the set of classes not drawn; onToggle(name, shown)
 * is called when a box changes. Classes that are not targets come last.
 */
function countRows(counts, targets, colors, area, hidden, onToggle) {
  const others = Object.keys(counts).filter((c) => !targets.includes(c));
  return [...targets, ...others].map((name) => {
    const tr = make("tr", targets.includes(name) ? "" : "other");
    tr.classList.toggle("off", hidden.has(name));
    const count = counts[name] || 0;
    tr.append(toggleCell(name, hidden, onToggle), labelCell(name, colors[name]), numberCell(number(count)));
    if (area !== null) tr.append(numberCell(area > 0 ? number(Math.round(count / area)) : "–"));
    return tr;
  });
}

/** The pooled score to quote for a model, with its label, from a whole-split result. */
function pooledHeadline(result, model) {
  const pick = (name) => result.rows.find((r) => r.name === name);
  if (result.mean_f1_target !== null) {
    const inflammatory = model.target_classes.every((c) => INFLAMMATORY.has(c));
    return { value: result.mean_f1_target, label: inflammatory ? "mean F1, four inflammatory types" : "mean F1, target classes" };
  }
  if (pick("inflammatory")) return { value: pick("inflammatory").f1, label: "F1, inflammatory cells together" };
  return { value: pick(ANY_NUCLEUS).f1, label: "F1, finding nuclei (no cell types)" };
}
