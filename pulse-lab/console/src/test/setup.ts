import "@testing-library/jest-dom";

// Node 25+ defines its own localStorage global, which hides jsdom's. Restore
// jsdom's so tests that spy on Storage.prototype see every write.
const jsdomStorage = (globalThis as { jsdom?: { window: Window } }).jsdom?.window.localStorage;
if (typeof globalThis.localStorage?.getItem !== "function" && jsdomStorage) {
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: jsdomStorage,
  });
} else if (typeof globalThis.localStorage?.getItem !== "function") {
  const items = new Map<string, string>();
  const storage: Storage = {
    get length() { return items.size; },
    clear() { items.clear(); },
    getItem(key) { return items.get(String(key)) ?? null; },
    key(index) { return [...items.keys()][index] ?? null; },
    removeItem(key) { items.delete(String(key)); },
    setItem(key, value) { items.set(String(key), String(value)); },
  };

  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: storage,
  });
}

// jsdom has no layout or CSS transform matrices. React Flow reads m22 for its zoom.
if (!window.DOMMatrixReadOnly) {
  Object.defineProperty(window, "DOMMatrixReadOnly", { value: class { readonly m22 = 1; } });
}
