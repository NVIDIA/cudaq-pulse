// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const word = /(?<word>[A-Za-z_]\w*)/;
const doubleQuoted = /(?<string>"(?:\\.|[^"\\\n])*(?:"|$))/;
const slashComment = /(?<comment>\/\/[^\n]*|\/\*[\s\S]*?(?:\*\/|$))/;

function tokenizer(patterns, flags = "g") {
  return new RegExp(patterns.map(pattern => pattern.source).join("|"), flags);
}

const lexers = {
  python: {
    tokens: tokenizer([
      /(?<comment>#[^\n]*)/,
      /(?<string>(?:[rubf]{1,2})?(?:"""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|"(?:\\.|[^"\\\n])*(?:"|$)|'(?:\\.|[^'\\\n])*(?:'|$)))/,
      /(?<attribute>@[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)/,
      /(?<number>\b(?:0[xob][\da-f_]+|\d[\d_]*(?:\.[\d_]*)?(?:e[+-]?[\d_]+)?j?)\b)/,
      word,
    ], "gi"),
    keywords: new Set("and as assert async await break case class continue def del elif else except finally for from global if import in is lambda match nonlocal not or pass raise return try while with yield".split(" ")),
    types: new Set("bool bytes complex dict float int list object set str tuple type None True False".split(" ")),
  },
  rust: {
    tokens: tokenizer([
      slashComment,
      /(?<string>b?r(?<hashes>#+)?"[\s\S]*?"\k<hashes>|b?"(?:\\.|[^"\\])*"|b?'(?:\\.|[^'\\\n])')/,
      /(?<attribute>#!?\[[A-Za-z_]\w*)/,
      /(?<number>\b(?:0[xXoObB][\da-fA-F_]+|\d[\d_]*(?:\.[\d_]*)?(?:[eE][+-]?[\d_]+)?)(?:[iuf](?:8|16|32|64|128|size))?\b)/,
      word,
    ]),
    keywords: new Set("as async await break const continue crate dyn else enum extern fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait type unsafe use where while".split(" ")),
    types: new Set("bool char f32 f64 i8 i16 i32 i64 i128 isize str u8 u16 u32 u64 u128 usize false true".split(" ")),
  },
  mlir: {
    tokens: tokenizer([
      /(?<comment>\/\/[^\n]*)/,
      doubleQuoted,
      /(?<attribute>[!#][\w.]+)/,
      /(?<symbol>[%@^][\w.$-]+)/,
      /(?<number>\b(?:\d[\d_]*(?:\.[\d_]*)?(?:e[+-]?[\d_]+)?)\b)/,
      /(?<word>[A-Za-z_][\w.]*)/,
    ], "gi"),
    keywords: new Set("affine_map attributes dense func index loc memref module none opaque sparse strided tensor type vector".split(" ")),
    types: new Set(["index", "none"]),
  },
  json: {
    tokens: tokenizer([
      slashComment,
      /(?<symbol>"(?:\\.|[^"\\\n])*"(?=\s*:))/,
      doubleQuoted,
      /(?<number>-?\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)/,
      /(?<word>\b(?:true|false|null)\b)/,
    ]),
    keywords: new Set(["true", "false", "null"]),
    types: new Set(),
  },
};

const indentUnit = "    ";
const maxHighlightedLength = 160_000;

function languageFor(path) {
  const extension = path?.toLowerCase().split(".").at(-1);
  return {py: "python", pyi: "python", rs: "rust", mlir: "mlir", json: "json", jsonc: "json"}[extension];
}

function textFragment(document, value, language) {
  const fragment = document.createDocumentFragment();
  const lexer = lexers[language];
  let offset = 0;
  if (lexer && value.length < maxHighlightedLength) {
    for (const token of value.matchAll(lexer.tokens)) {
      const {comment, string, attribute, symbol, number, word} = token.groups;
      let kind;
      if (comment) kind = "comment";
      else if (string) kind = "string";
      else if (attribute) kind = "attribute";
      else if (symbol) kind = "symbol";
      else if (number) kind = "number";
      else if (word) {
        const next = token.index + word.length;
        if (lexer.keywords.has(word)) kind = "keyword";
        else if (lexer.types.has(word) || (language === "mlir" && /^([suf]?i|bf?|f)\d+$/.test(word))) kind = "type";
        else if ((language === "mlir" && word.includes(".")) || value[next] === "(" || value[next] === "!") kind = "operation";
      }
      if (!kind) continue;
      fragment.append(value.slice(offset, token.index));
      const span = document.createElement("span");
      span.className = "editor-token-" + kind;
      span.textContent = token[0];
      fragment.append(span);
      offset = token.index + token[0].length;
    }
  }
  fragment.append(value.slice(offset) + "\n");
  return fragment;
}

function makeButton(document, label, action, tooltip = label) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "button small subtle";
  button.textContent = label;
  button.title = tooltip;
  button.setAttribute("aria-label", tooltip);
  button.addEventListener("click", action);
  return button;
}

export function installSourceEditor(editor) {
  const document = editor.ownerDocument;
  const environment = document.defaultView;
  const wrap = editor.parentElement;
  const panel = editor.closest(".source-panel");
  const overlay = document.createElement("div");
  const code = document.createElement("pre");
  overlay.className = "source-highlight";
  overlay.setAttribute("aria-hidden", "true");
  overlay.append(code);
  wrap.prepend(overlay);
  wrap.classList.add("has-source-highlight");
  editor.wrap = "off";
  editor.setAttribute("aria-describedby", "source-editor-shortcuts");
  const instructions = document.createElement("span");
  instructions.id = "source-editor-shortcuts";
  instructions.className = "editor-visually-hidden";
  instructions.textContent = "Control or Command F finds text. Tab indents. Press Escape before Tab to move focus.";
  panel.append(instructions);

  const find = document.createElement("form");
  find.id = "source-find";
  find.className = "source-find";
  find.setAttribute("role", "search");
  find.setAttribute("aria-label", "Find in source");
  find.hidden = true;
  const query = document.createElement("input");
  query.type = "search";
  query.autocomplete = "off";
  query.spellcheck = false;
  query.placeholder = "Find in source";
  query.setAttribute("aria-label", "Find in source");
  const count = document.createElement("output");
  count.className = "editor-find-count quiet mono";
  count.setAttribute("aria-live", "polite");
  const previous = makeButton(document, "↑", () => selectMatch(-1), "Previous match");
  const next = makeButton(document, "↓", () => selectMatch(1), "Next match");
  const close = makeButton(document, "×", closeFind, "Close find");
  find.append(query, count, previous, next, close);
  wrap.before(find);
  const toggle = makeButton(document, "Find", openFind, "Find in source");
  toggle.setAttribute("aria-controls", find.id);
  toggle.setAttribute("aria-expanded", "false");
  const controls = panel.querySelector("[data-source-editor-tools]") ?? panel.querySelector(".panel-header");
  controls?.append(toggle);

  let language;
  let matches = [];
  let match = -1;
  let tabMoves = false;
  let redrawPending = false;
  const highlightName = "pulse-source-find";

  function paintSelection() {
    const highlights = environment.CSS?.highlights;
    if (!highlights || !environment.Highlight) return;
    highlights.delete(highlightName);
    const selected = matches[match];
    if (find.hidden || !selected) return;
    const walker = document.createTreeWalker(code, environment.NodeFilter.SHOW_TEXT);
    const range = document.createRange();
    let offset = 0;
    let hasStart = false;
    for (let child = walker.nextNode(); child; child = walker.nextNode()) {
      const end = offset + child.length;
      if (!hasStart && selected.start < end) {
        range.setStart(child, selected.start - offset);
        hasStart = true;
      }
      if (hasStart && selected.end <= end) {
        range.setEnd(child, selected.end - offset);
        highlights.set(highlightName, new environment.Highlight(range));
        return;
      }
      offset = end;
    }
  }

  function syncScroll() {
    code.style.transform = "translate(" + -editor.scrollLeft + "px, " + -editor.scrollTop + "px)";
  }

  function render() {
    code.replaceChildren(textFragment(document, editor.value, language));
    syncScroll();
    paintSelection();
  }

  function scheduleRender() {
    if (redrawPending) return;
    redrawPending = true;
    const onFrame = () => {
      redrawPending = false;
      render();
    };
    if (environment.requestAnimationFrame) environment.requestAnimationFrame(onFrame);
    else environment.setTimeout(onFrame, 0);
  }

  function updateMatchCount() {
    count.value = !query.value ? "" : !matches.length ? "No matches" : (match + 1) + " / " + matches.length;
    previous.disabled = next.disabled = !matches.length;
  }

  function selectMatch(direction, fromSelection = false) {
    if (!matches.length) return;
    if (fromSelection) {
      match = matches.findIndex(item => item.start >= editor.selectionStart);
      if (match === -1) match = 0;
    } else if (match === -1) {
      match = direction < 0 ? matches.length - 1 : 0;
    } else {
      match = (match + direction + matches.length) % matches.length;
    }
    const selected = matches[match];
    editor.setSelectionRange(selected.start, selected.end);
    const position = editor.value.slice(0, selected.start).split("\n");
    const lineHeight = Number.parseFloat(environment.getComputedStyle(editor).lineHeight) || 20.8;
    const top = (position.length - 1) * lineHeight;
    if (top < editor.scrollTop || top + lineHeight * 2 > editor.scrollTop + editor.clientHeight) {
      editor.scrollTop = Math.max(0, top - lineHeight * 3);
    }
    // Measure columns in the same monospaced layout as the editable layer.
    const line = position.at(-1);
    const visualColumn = line.replace(/\t/g, "    ").length;
    const fontSize = Number.parseFloat(environment.getComputedStyle(editor).fontSize) || 13;
    const left = visualColumn * fontSize * 0.6;
    if (left < editor.scrollLeft || left > editor.scrollLeft + editor.clientWidth - fontSize * 4) {
      editor.scrollLeft = Math.max(0, left - fontSize * 5);
    }
    updateMatchCount();
    syncScroll();
    paintSelection();
  }

  function collectMatches(select) {
    const literal = query.value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    matches = literal ? Array.from(editor.value.matchAll(new RegExp(literal, "giu")), result => ({
      start: result.index,
      end: result.index + result[0].length,
    })) : [];
    match = -1;
    if (select && matches.length) {
      selectMatch(0, true);
    } else {
      match = matches.findIndex(item => item.start <= editor.selectionStart && item.end > editor.selectionStart);
      updateMatchCount();
      paintSelection();
    }
  }

  function openFind() {
    if (editor.disabled) return;
    const selected = editor.value.slice(editor.selectionStart, editor.selectionEnd);
    if (selected.length && !selected.includes("\n")) query.value = selected;
    find.hidden = false;
    toggle.setAttribute("aria-expanded", "true");
    collectMatches(true);
    query.focus();
    query.select();
  }

  function closeFind(focus = true) {
    find.hidden = true;
    toggle.setAttribute("aria-expanded", "false");
    if (focus) editor.focus();
    paintSelection();
  }

  function replaceRange(value, start, end, selectionStart, selectionEnd = selectionStart) {
    editor.setSelectionRange(start, end);
    const inserted = document.execCommand?.(value ? "insertText" : "delete", false, value);
    if (!inserted) {
      editor.setRangeText(value, start, end);
      editor.dispatchEvent(new environment.Event("input", {bubbles: true}));
    }
    editor.setSelectionRange(selectionStart, selectionEnd);
    editor.dispatchEvent(new environment.Event("select", {bubbles: true}));
  }

  function indent(outdent) {
    const {value, selectionStart: start, selectionEnd: end} = editor;
    if (start === end && !outdent) {
      replaceRange(indentUnit, start, end, start + indentUnit.length);
      return;
    }
    const first = start ? value.lastIndexOf("\n", start - 1) + 1 : 0;
    const last = end > start && value[end - 1] === "\n" ? end - 1 : end;
    const boundary = value.indexOf("\n", last);
    const limit = boundary === -1 ? value.length : boundary;
    const original = value.slice(first, limit);
    const indentChange = line => outdent ? line.replace(/^(?:\t| {1,4})/, "") : indentUnit + line;
    const lines = original.split("\n");
    const shifted = lines.map(indentChange).join("\n");
    if (shifted === original) return;
    const startDelta = indentChange(lines[0]).length - lines[0].length;
    const selectionStart = Math.max(first, start + startDelta);
    const selectionEnd = start === end ? selectionStart : Math.max(selectionStart, end + shifted.length - original.length);
    replaceRange(shifted, first, limit, selectionStart, selectionEnd);
  }

  find.addEventListener("submit", event => {
    event.preventDefault();
    selectMatch(1);
  });
  find.addEventListener("keydown", event => {
    if (event.key === "Escape") {
      event.preventDefault();
      closeFind();
    } else if (event.target === query && event.key === "Enter" && event.shiftKey) {
      event.preventDefault();
      selectMatch(-1);
    }
  });
  query.addEventListener("input", () => collectMatches(true));
  editor.addEventListener("scroll", syncScroll);
  editor.addEventListener("input", () => {
    if (!find.hidden) collectMatches(false);
    scheduleRender();
  });
  editor.addEventListener("keydown", event => {
    if ((event.ctrlKey || event.metaKey) && !event.altKey && event.key.toLowerCase() === "f") {
      event.preventDefault();
      openFind();
      return;
    }
    if (event.key === "Escape") {
      if (!find.hidden) closeFind();
      tabMoves = true;
      return;
    }
    if (!editor.readOnly && event.key === "Tab" && !tabMoves && !event.ctrlKey && !event.metaKey && !event.altKey) {
      event.preventDefault();
      indent(event.shiftKey);
    }
    tabMoves = false;
  });
  toggle.disabled = editor.disabled;
  render();

  return {
    refresh(path) {
      language = languageFor(path);
      toggle.disabled = editor.disabled;
      closeFind(false);
      render();
    },
  };
}
