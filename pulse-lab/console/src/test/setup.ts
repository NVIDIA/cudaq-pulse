import "@testing-library/jest-dom";

// jsdom has no layout or CSS transform matrices. React Flow reads m22 for its zoom.
if (!window.DOMMatrixReadOnly) {
  Object.defineProperty(window, "DOMMatrixReadOnly", { value: class { readonly m22 = 1; } });
}
