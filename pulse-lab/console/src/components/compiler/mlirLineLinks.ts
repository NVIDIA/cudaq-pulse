// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const functionName = /^\s*func\.func(?:\s+(?:private|public|nested))?\s+@("[^"]+"|[\w.$-]+)\s*\(/;
const operationName = /^\s*(?:%[\w.$#-]+(?::\s*\d+)?(?:\s*,\s*%[\w.$#-]+(?::\s*\d+)?)*\s*=\s*)?(?:"([\w.-]+)"|([\w-]+\.[\w.-]+))(?=\s|\(|$)/;

function indexOperations(lines: string[]) {
  const operations = new Map<string, number>();
  const functions = new Set<string>();
  let scope = "";
  lines.forEach((text, index) => {
    const name = functionName.exec(text)?.[1];
    if (name) {
      scope = name;
      if (functions.has(scope)) {
        for (const key of operations.keys()) if (key.startsWith(scope + "\0")) operations.set(key, 0);
        scope = "";
      } else functions.add(name);
      return;
    }
    if (!scope) return;
    if (/^\s*module\b/.test(text)) {
      scope = "";
      return;
    }
    const match = operationName.exec(text);
    const operation = match?.[1] ?? match?.[2];
    if (!operation) return;
    const key = scope + "\0" + operation;
    operations.set(key, operations.has(key) ? 0 : index + 1);
  });
  return { operations, functions };
}

/** Match unique operations in corresponding functions. The scheduler can normalize the selected entry to main. */
export function uniqueMlirOperationLines(source: string, output: string[], entry?: string) {
  const sourceIndex = indexOperations(source.split(/\r?\n/));
  const outputIndex = indexOperations(output);
  const renamedEntry = entry && sourceIndex.functions.has(entry) && !outputIndex.functions.has(entry) &&
    outputIndex.functions.size === 1 && outputIndex.functions.has("main") ? entry : undefined;
  const result = new Map<number, number>();
  for (const [operation, outputLine] of outputIndex.operations) {
    const sourceKey = renamedEntry ? renamedEntry + operation.slice(operation.indexOf("\0")) : operation;
    const sourceLine = sourceIndex.operations.get(sourceKey);
    if (outputLine && sourceLine) result.set(outputLine, sourceLine);
  }
  return result;
}
