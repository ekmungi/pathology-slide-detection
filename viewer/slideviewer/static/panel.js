// The panel on the right: one tab per task, the task's images as thumbnails (one click opens an
// image), the display options and the class colours, which are kept in this browser.

class Panel {
  /** @param hooks {onTask(id), onImage(id), onOptions(), onColors()} */
  constructor(hooks) {
    this.hooks = hooks;
    this.tabs = document.getElementById("tasks");
    this.thumbs = document.getElementById("images");
    this.colorRows = document.getElementById("color-rows");
    this.marks = document.getElementById("show-marks");
    this.mistakes = document.getElementById("only-mistakes");
    [this.marks, this.mistakes].forEach((box) => box.addEventListener("change", () => hooks.onOptions()));
    document.getElementById("reset-colors").addEventListener("click", () => {
      resetColors();
      this.showColors(this.colorNames);
      hooks.onColors();
    });
    this.colorNames = [];
  }

  /** The display options: whether the models' panes show the marks, and whether only mistakes. */
  options() { return { marks: this.marks.checked, onlyMistakes: this.mistakes.checked }; }

  /** One tab per task; the active one is pressed. */
  showTasks(tasks, active) {
    this.tabs.replaceChildren(...tasks.map((task) => {
      const tab = make("button", "tab", task.name);
      tab.type = "button";
      tab.setAttribute("role", "tab");
      tab.setAttribute("aria-selected", String(task.id === active));
      tab.title = `${number(task.images)} images, ${number(task.models)} models`;
      tab.addEventListener("click", () => this.hooks.onTask(task.id));
      return tab;
    }));
  }

  /** The task's images as thumbnails; a labelled picture carries a mark saying so. */
  showImages(images, active) {
    document.getElementById("image-count").textContent = images.length === 1 ? "1 image" : `${images.length} images`;
    if (!images.length) {
      this.thumbs.replaceChildren(make("p", "muted small", "No images for this task yet. Press + to add a folder or pictures."));
      return;
    }
    this.thumbs.replaceChildren(...images.map((image) => {
      const button = make("button", "thumb");
      button.type = "button";
      button.dataset.id = image.id;
      button.title = image.name;
      const picture = make("img");
      picture.src = `/api/images/${encodeURIComponent(image.id)}/thumbnail`;
      picture.alt = "";
      picture.loading = "lazy";
      const name = make("span", "thumb-name", image.name.replace(/^.*\//, "").replace(/\.[^.]+$/, ""));
      button.append(picture, name);
      const split = image.case.split ? image.case.split.charAt(0).toUpperCase() + image.case.split.slice(1) : "";
      const tag = [split, image.labelled ? (split ? "marked" : "Marked") : ""].filter(Boolean).join(", ");
      if (tag) button.append(make("span", "thumb-tag", tag));
      button.addEventListener("click", () => this.hooks.onImage(image.id));
      return button;
    }));
    this.markImage(active);
  }

  /** Show which thumbnail is open. */
  markImage(id) {
    this.thumbs.querySelectorAll(".thumb").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === id)));
  }

  /** One row per class with two colour pickers: the models' dots and the pathologists' rings. */
  showColors(names) {
    this.colorNames = names;
    this.colorRows.replaceChildren(...names.map((name, index) => {
      const row = make("tr");
      row.append(make("td", "label", classLabel(name)));
      ["found", "marked"].forEach((kind) => {
        const picker = make("input");
        picker.type = "color";
        picker.value = classColor(kind, name, null, index);
        picker.setAttribute("aria-label", `${classLabel(name)}: colour of the ${kind === "found" ? "models' dots" : "pathologists' rings"}`);
        picker.addEventListener("input", () => { saveColor(kind, name, picker.value); this.hooks.onColors(); });
        const cell = make("td", "pick");
        cell.append(picker);
        row.append(cell);
      });
      return row;
    }));
  }
}
