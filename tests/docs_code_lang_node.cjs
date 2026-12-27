// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const [head, switchPath, tabsPath] = process.argv.slice(2);
const switchScript = fs.readFileSync(switchPath, "utf8");
const tabsScript = fs.readFileSync(tabsPath, "utf8");
const languageKey = "cudaq-pulse.lang";
const targetKey = "sphinx-design-tab-id-target";

class HTMLElement {
  constructor(attrs = {}, classes = []) {
    this.attributes = new Map(Object.entries(attrs));
    this.classList = { contains: (name) => classes.includes(name) };
    this.events = {};
    this.visible = true;
    this.hidden = false;
  }

  getAttribute(name) { return this.attributes.get(name) ?? null; }
  setAttribute(name, value) { this.attributes.set(name, value); }
  addEventListener(event, listener) { this.events[event] = listener; }
  getClientRects() { return this.visible ? [{}] : []; }
  contains() { return false; }
  append(element) { element.parentElement = this; }
}

class HTMLInputElement extends HTMLElement {
  constructor(value) {
    super();
    this.value = value;
    this.checked = false;
  }
}

function page(query, store, { blocked = false, mobile = false } = {}) {
  const root = new HTMLElement();
  const targets = ["transmons", "cat-qubits"].map((name) => new HTMLInputElement(name));
  const labels = targets.map((input) => {
    const label = new HTMLElement({
      "data-sync-group": "target",
      "data-sync-id": input.value,
      for: input.value,
    });
    input.nextElementSibling = label;
    return label;
  });
  const inputs = ["python", "rust"].map((name) => new HTMLInputElement(name));
  const status = new HTMLElement();
  const control = new HTMLElement();
  control.querySelectorAll = () => inputs;
  control.querySelector = () => status;
  const template = { content: { firstElementChild: { cloneNode: () => control } } };
  const slots = [new HTMLElement(), new HTMLElement()];
  slots[0].visible = !mobile;
  slots[1].visible = false;
  const variants = [
    new HTMLElement({}, ["pulse-lang-python"]),
    new HTMLElement({}, ["pulse-lang-rust"]),
    new HTMLElement({}, ["pulse-lang-python", "pulse-lang-fallback"]),
  ];
  const documentEvents = {};
  const windowEvents = {};
  const document = {
    documentElement: root,
    currentScript: null,
    activeElement: null,
    getElementById(id) {
      if (id === "pulse-code-lang-template") return template;
      return targets.find((input) => input.value === id) || null;
    },
    querySelectorAll(selector) {
      if (selector === ".sd-tab-label") return labels;
      if (selector === "[data-pulse-code-lang-slot]") return slots;
      return variants;
    },
    addEventListener(event, listener) { documentEvents[event] = listener; },
  };
  const window = {
    location: { search: query, hash: "" },
    get localStorage() {
      if (blocked) throw new Error("Storage disabled");
      return {
        getItem: (key) => store.get(key) ?? null,
        setItem: (key, value) => store.set(key, value),
      };
    },
    addEventListener(event, listener) { windowEvents[event] = listener; },
  };
  const context = vm.createContext({
    URLSearchParams, document, window, HTMLElement, HTMLInputElement,
  });
  for (const script of [head, tabsScript, switchScript]) vm.runInContext(script, context);
  documentEvents.DOMContentLoaded();
  return { root, control, inputs, status, slots, variants, targets, windowEvents };
}

const storage = new Map([[languageKey, "python"], [targetKey, "transmons"]]);
const selected = page("?lang=rust&target=cat-qubits", storage);
assert.equal(storage.get(languageKey), "rust");
assert.equal(storage.get(targetKey), "cat-qubits");
assert.equal(selected.root.getAttribute("data-pulse-lang"), "rust");
assert.equal(selected.inputs[1].checked, true);
assert.deepEqual(selected.variants.map((variant) => variant.hidden), [true, false, false]);
assert.equal(selected.targets[1].checked, true);
assert.equal(selected.control.parentElement, selected.slots[0]);

selected.inputs[0].checked = true;
selected.control.events.change({ target: selected.inputs[0] });
assert.equal(selected.root.getAttribute("data-pulse-lang"), "python");
assert.equal(selected.status.textContent, "Code shown in Python");
assert.equal(storage.get(languageKey), "python");
assert.equal(storage.get(targetKey), "cat-qubits");
assert.deepEqual(selected.variants.map((variant) => variant.hidden), [false, true, false]);

const later = page("", storage, { mobile: true });
assert.equal(later.root.getAttribute("data-pulse-lang"), "python");
assert.equal(later.targets[1].checked, true);
assert.equal(later.control.parentElement, later.slots[1]);
later.slots[0].visible = true;
later.windowEvents.resize();
assert.equal(later.control.parentElement, later.slots[0]);

const untouched = page("?lang=invalid", new Map());
assert.equal(untouched.root.getAttribute("data-pulse-lang"), "python");
assert.equal(untouched.root.getAttribute("data-pulse-lang-choice"), null);
const privateMode = page("?lang=rust", new Map(), { blocked: true });
assert.equal(privateMode.root.getAttribute("data-pulse-lang"), "rust");
