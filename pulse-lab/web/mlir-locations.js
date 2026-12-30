// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const symbolCharacter = /[\w.$!#%@^\-]/;
const locationAlias = /^(\s*)#[\w.$-]+\s*=\s*$/;

function stringEnd(text, start) {
  let index = start + 1;
  while (index < text.length) {
    if (text[index] === '"') return index + 1;
    index += text[index] === "\\" ? 2 : 1;
  }
  return text.length;
}

function locationEnd(text, opening) {
  let depth = 1;
  let index = opening + 1;
  while (index < text.length) {
    if (text[index] === '"') {
      index = stringEnd(text, index);
      continue;
    }
    if (text.startsWith("//", index)) return undefined;
    if (text[index] === "(") depth++;
    if (text[index] === ")" && --depth === 0) return index + 1;
    index++;
  }
  return undefined;
}

/** Hide MLIR locations in a display line while retaining the original artifact separately. */
export function hideMlirLocations(line) {
  if (!line.includes("loc")) return line;
  let index = 0;
  let cursor = 0;
  let display = "";
  while (index < line.length) {
    if (line[index] === '"') {
      index = stringEnd(line, index);
      continue;
    }
    if (line.startsWith("//", index)) break;
    if (!line.startsWith("loc", index) || (index && symbolCharacter.test(line[index - 1]))) {
      index++;
      continue;
    }
    let opening = index + 3;
    while (opening < line.length && /\s/.test(line[opening])) opening++;
    if (line[opening] !== "(") {
      index += 3;
      continue;
    }
    const end = locationEnd(line, opening);
    if (end === undefined) break;

    const prefix = line.slice(cursor, index);
    const after = line.slice(end);
    const alias = cursor === 0 && locationAlias.exec(prefix);
    if (alias) {
      if (!after.trim()) return null;
      if (after.trimStart().startsWith("//")) return alias[1] + after.trimStart();
    }

    // Keep the existing separator if the next token would otherwise join the
    // preceding one, and remove padding left behind at the end of a line.
    const separatorProvided = !after || /^[\s,)\]}]/.test(after);
    display += separatorProvided ? prefix.trimEnd() : prefix;
    cursor = index = end;
  }
  return cursor ? display + line.slice(cursor) : line;
}
