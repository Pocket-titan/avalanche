// Snowpack layer editor. The simulator is the source of truth: after every change the list is
// re-read from it, so per-resolution minimum thicknesses are always reflected.

import {
  type Simulator,
  layerKindColor,
  layerKindIsWeak,
  layerKindList,
  layerKindName,
  scenarioCount,
  scenarioName,
} from "./wasm/sim_wasm.js";

/** Short explanations for the help dialog, by layer kind id (see sim-model LayerKind). */
const KIND_HELP: Record<number, string> = {
  3: "New snow: light and barely bonded. Mostly sluffs on its own; becomes a slab once it settles or the wind packs it.",
  4: "Wind-packed snow: dense, stiff and very cohesive. Carries cracks well, which makes it the most dangerous slab.",
  2: "Rounded, well-bonded grains. A typical slab, or a stable layer when there is no weak layer below.",
  5: "Melt-freeze or rain crust: very hard and slippery. A typical bed surface; weak facets often grow on top of it.",
  1: "Buried surface hoar or near-surface facets: fragile crystals that bond poorly and stay weak for weeks.",
  6: "Large, sugary facets at the base of the snowpack. Releases are deep, large and hard to predict.",
  0: "Old, dense, well-bonded snow near the ground.",
};

export class LayerEditor {
  private list: HTMLElement;
  private onChange: () => void;

  constructor(
    private sim: Simulator,
    list: HTMLElement,
    scenario: HTMLSelectElement,
    addButton: HTMLButtonElement,
    onChange: () => void = () => {},
  ) {
    this.list = list;
    this.onChange = onChange;
    for (let i = 0; i < scenarioCount(); i++) scenario.add(new Option(scenarioName(i), String(i)));
    scenario.add(new Option("Custom", "custom"));
    scenario.addEventListener("change", () => {
      if (scenario.value === "custom") return;
      this.loadScenario(Number(scenario.value));
    });
    this.scenario = scenario;
    addButton.addEventListener("click", () => {
      const { kinds, thick } = this.read();
      if (kinds.length >= this.sim.maxLayers()) return;
      kinds.push(3); // fresh snow on top
      thick.push(0.3);
      this.apply(kinds, thick);
    });
    this.addButton = addButton;
    this.render();
  }

  private scenario: HTMLSelectElement;
  private addButton: HTMLButtonElement;

  private read() {
    return { kinds: Array.from(this.sim.layerKinds()), thick: Array.from(this.sim.layerThickness()) };
  }

  private apply(kinds: number[], thick: number[]) {
    this.sim.setLayers(Uint8Array.from(kinds), Float32Array.from(thick));
    this.scenario.value = "custom";
    this.render();
  }

  /** Rebuild the list from the simulator (top layer first, as in a snow profile). */
  render() {
    const { kinds, thick } = this.read();
    const colors = this.sim.layerColors();
    const n = kinds.length;
    this.list.replaceChildren();
    for (let row = 0; row < n; row++) {
      const i = n - 1 - row; // bottom-to-top index
      const el = document.createElement("div");
      el.className = "layer" + (layerKindIsWeak(kinds[i]) ? " weak" : "");

      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.background = colors[i];
      swatch.title = i === n - 1 ? "Top layer (always drawn white)" : "";

      const kind = document.createElement("select");
      for (const k of layerKindList()) kind.add(new Option(layerKindName(k), String(k), false, k === kinds[i]));
      kind.addEventListener("change", () => {
        kinds[i] = Number(kind.value);
        this.apply(kinds, thick);
      });

      const t = document.createElement("input");
      t.type = "number";
      t.step = "0.05";
      t.min = this.sim.minThickness(kinds[i]).toFixed(2);
      t.max = "3";
      t.value = thick[i].toFixed(2);
      t.title = `Thickness (m), at least ${t.min} m at this resolution`;
      t.addEventListener("change", () => {
        thick[i] = Number(t.value);
        this.apply(kinds, thick);
      });

      const ops = document.createElement("span");
      ops.className = "ops";
      const button = (label: string, title: string, enabled: boolean, fn: () => void) => {
        const b = document.createElement("button");
        b.textContent = label;
        b.title = title;
        b.disabled = !enabled;
        b.addEventListener("click", fn);
        ops.append(b);
      };
      const swap = (a: number, b: number) => {
        [kinds[a], kinds[b]] = [kinds[b], kinds[a]];
        [thick[a], thick[b]] = [thick[b], thick[a]];
        this.apply(kinds, thick);
      };
      button("↑", "Move up", i < n - 1, () => swap(i, i + 1));
      button("↓", "Move down", i > 0, () => swap(i, i - 1));
      button("×", "Remove layer", n > 1, () => {
        kinds.splice(i, 1);
        thick.splice(i, 1);
        this.apply(kinds, thick);
      });

      el.append(swatch, kind, t, ops);
      this.list.append(el);
    }
    this.addButton.disabled = n >= this.sim.maxLayers();
    this.onChange();
  }

  /** Select a scenario in the dropdown and load it (with its suggested weak-layer strength). */
  loadScenario(id: number) {
    this.scenario.value = String(id);
    this.sim.setScenario(id);
    this.render();
    this.onScenario(this.sim.weakStrength());
  }

  /** Called with the scenario's weak-layer strength (kPa) after a scenario is loaded. */
  onScenario: (kpa: number) => void = () => {};
}

/** Fill the help dialog's list of layer kinds. */
export function fillKindHelp(dl: HTMLElement) {
  dl.replaceChildren();
  for (const k of layerKindList()) {
    const dt = document.createElement("dt");
    const sw = document.createElement("span");
    sw.style.background = layerKindColor(k);
    dt.append(sw, layerKindName(k));
    const dd = document.createElement("dd");
    dd.textContent = KIND_HELP[k] ?? "";
    dl.append(dt, dd);
  }
}
