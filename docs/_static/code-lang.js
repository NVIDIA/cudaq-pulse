// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

(() => {
  const root = document.documentElement;
  const template = document.getElementById("pulse-code-lang-template");
  const slots = Array.from(document.querySelectorAll("[data-pulse-code-lang-slot]"));
  if (!template || !slots.length) return;

  const control = template.content.firstElementChild.cloneNode(true);
  const inputs = Array.from(control.querySelectorAll('input[type="radio"]'));
  const status = control.querySelector("[aria-live]");
  const variants = document.querySelectorAll(".pulse-lang-python, .pulse-lang-rust");

  // PyData places navbar_end in the header and in the mobile navigation.
  // Move one control between those locations instead of duplicating a group.
  function mount() {
    const slot = slots.find((candidate) => candidate.getClientRects().length) || slots.at(-1);
    if (control.parentElement === slot) return;
    const focused = control.contains(document.activeElement) ? document.activeElement : null;
    slot.append(control);
    focused?.focus({ preventScroll: true });
  }

  function apply(language) {
    root.setAttribute("data-pulse-lang", language);
    for (const input of inputs) input.checked = input.value === language;
    for (const variant of variants) {
      variant.hidden =
        !variant.classList.contains("pulse-lang-fallback") &&
        !variant.classList.contains(`pulse-lang-${language}`);
    }
  }

  control.addEventListener("change", (event) => {
    if (!inputs.includes(event.target) || !event.target.checked) return;
    const language = event.target.value;
    root.setAttribute("data-pulse-lang-choice", "");
    try {
      window.localStorage.setItem("cudaq-pulse.lang", language);
    } catch {
      // The selection still works while browser storage is unavailable.
    }
    apply(language);
    status.textContent = language === "rust" ? "Code shown in Rust" : "Code shown in Python";
  });

  apply(root.getAttribute("data-pulse-lang") === "rust" ? "rust" : "python");
  mount();
  window.addEventListener("resize", mount);
})();
