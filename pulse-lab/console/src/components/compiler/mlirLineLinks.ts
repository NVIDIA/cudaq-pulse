// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const functionName = /^\s*func\.func(?:\s+(?:private|public|nested))?\s+@("[^"]+"|[\w.$-]+)\s*\(/;
const operationName = /^\s*(?:(%[\w.$-]+(?::\s*\d+)?(?:\s*,\s*%[\w.$-]+(?::\s*\d+)?)*)\s*=\s*)?(?:"([\w.-]+)"|([\w-]+\.[\w.-]+))(?=\s|\(|$)/;
type Operation = { name: string; line: number; operands: string[]; shape: string };
type Definition = { operation: Operation; slot: number };
type FunctionBody = { operations: Operation[]; definitions: Map<string, Definition | null>; floatArguments: Set<string> };

const valueName = /%[\w.$-]+(?:#\d+)?/g;
const timing = /\s*<\{(?:\s*(?:start_cycles|duration_cycles)\s*=\s*-?\d+\s*:\s*i64\s*,?)+\}>/;
const fileLocation = /\s+loc\("(?:[^"\\]|\\.)+":\d+:\d+\)\s*$/;

function indexOperations(lines: string[]) {
  const functions = new Map<string, FunctionBody | null>();
  let scope: FunctionBody | null = null;
  lines.forEach((text, index) => {
    const name = functionName.exec(text)?.[1];
    if (name) {
      const floatArguments = new Set(Array.from(text.matchAll(/(%[\w.$-]+)\s*:\s*f64\b/g), argument => argument[1]));
      scope = functions.has(name) ? null : { operations: [], definitions: new Map(), floatArguments };
      functions.set(name, scope);
      return;
    }
    if (/^\s*module\b/.test(text)) scope = null;
    if (!scope) return;
    const match = operationName.exec(text);
    if (!match) return;
    const body = text.slice(match[0].length);
    const operation = {
      name: match[2] ?? match[3],
      line: index + 1,
      operands: body.split(/[{:]/, 1)[0].match(valueName) ?? [],
      shape: body.replace(fileLocation, "").replace(timing, "").replace(valueName, "%").replace(/\s+/g, " ").trim(),
    };
    scope.operations.push(operation);
    const define = (value: string, slot: number) => scope?.definitions.set(value,
      scope.definitions.has(value) ? null : { operation, slot });
    let slot = 0;
    for (const [, name, count] of (match[1] ?? "").matchAll(/(%[\w.$-]+)(?::\s*(\d+))?/g)) {
      define(name, slot);
      if (count) {
        const size = Math.min(Number(count), 64);
        for (let result = 0; result < size; result++) define(name + "#" + result, slot + result);
        slot += size;
      } else slot++;
    }
  });
  return functions;
}

function uniqueOperations(operations: Operation[], key: (operation: Operation) => string | undefined) {
  const indexed = new Map<string, Operation | null>();
  for (const operation of operations) {
    const id = key(operation);
    if (id !== undefined) indexed.set(id, indexed.has(id) ? null : operation);
  }
  return indexed;
}

function operandSignature(operation: Operation, body: FunctionBody) {
  const producers = operation.operands.map(value => body.definitions.get(value));
  if (!producers.some(item => item?.operation.name.startsWith("pulse.")) || !producers.every(Boolean)) return;
  return JSON.stringify([operation.name, producers.map(item => [item!.operation.name, item!.slot])]);
}

/** Match Pulse operations within corresponding functions, without assuming the compiler preserves their order. */
export function uniqueMlirOperationLines(source: string, output: string[], entry?: string) {
  const sourceIndex = indexOperations(source.split(/\r?\n/));
  const outputIndex = indexOperations(output);
  const renamedEntry = entry && sourceIndex.has(entry) && !outputIndex.has(entry) &&
    outputIndex.size === 1 && outputIndex.has("main") ? entry : undefined;
  const result = new Map<number, number>();
  for (const [name, after] of outputIndex) {
    const before = sourceIndex.get(renamedEntry ?? name);
    if (!before || !after) continue;
    const pairs = new Map<Operation, Operation>();
    const taken = new Set<Operation>();
    const inputOps = before.operations.filter(operation => operation.name.startsWith("pulse."));
    const outputOps = after.operations.filter(operation => operation.name.startsWith("pulse."));
    const match = (inputKey: (op: Operation) => string | undefined, outputKey: (op: Operation) => string | undefined) => {
      const inputs = uniqueOperations(inputOps, inputKey);
      for (const [key, output] of uniqueOperations(outputOps, outputKey)) {
        const input = inputs.get(key);
        if (input && output && !pairs.has(output) && !taken.has(input)) {
          pairs.set(output, input);
          taken.add(input);
        }
      }
    };
    match(operation => operation.name, operation => operation.name);
    match(operation => operandSignature(operation, before), operation => operandSignature(operation, after));

    // When both consumers are mapped, their operand slots can identify a renamed
    // waveform producer even when the compiler specialized its scalar inputs.
    const candidates = new Map<Operation, Set<Operation>>();
    for (const [output, input] of pairs) {
      if (output.operands.length !== input.operands.length) continue;
      output.operands.forEach((value, slot) => {
        const left = before.definitions.get(input.operands[slot]);
        const right = after.definitions.get(value);
        if (!left || !right || left.slot !== right.slot || left.operation.name !== right.operation.name ||
            !right.operation.name.startsWith("pulse.") || pairs.has(right.operation) || taken.has(left.operation)) return;
        const choices = candidates.get(right.operation) ?? new Set<Operation>();
        choices.add(left.operation);
        candidates.set(right.operation, choices);
      });
    }
    const counts = new Map<Operation, number>();
    for (const choices of candidates.values()) for (const input of choices) counts.set(input, (counts.get(input) ?? 0) + 1);
    for (const [output, choices] of candidates) {
      const [input] = choices;
      if (choices.size === 1 && counts.get(input) === 1) pairs.set(output, input);
    }
    for (const [output, input] of pairs) result.set(output.line, input.line);
  }
  return result;
}

/** Trace straightforward scheduled instructions back through their packed Python MLIR data dependencies. */
export function uniqueScheduledPythonLines(captured: string, scheduled: string[]) {
  const beforeFunctions = indexOperations(captured.split(/\r?\n/));
  const afterFunctions = indexOperations(scheduled);
  const result = new Map<number, number>();
  const supported = /^pulse\.(?:get_drive_line|get_readout_line|drive|probe|readout|acquire|(?:set|shift)_(?:phase|frequency)|square|gaussian|drag|cosine|gaussian_square|tanh_ramp)$/;
  const retained = /^(?:scf\.|cf\.|pulse\.(?:call|if|schedule_block)\b)/;

  for (const [name, after] of afterFunctions) {
    const before = beforeFunctions.get(name);
    if (!before || !after || [before, after].some(body => body.operations.length > 768 ||
        body.operations.some(op => retained.test(op.name)))) continue;
    const { definitions: inputDefinitions, floatArguments } = before;
    const { definitions: outputDefinitions } = after;
    const cache = new Map<string, boolean>();
    const matches = (input: Operation, output: Operation): boolean => {
      if (input.name !== output.name || input.shape !== output.shape || input.operands.length !== output.operands.length) return false;
      const key = `${input.line}:${output.line}`;
      const known = cache.get(key);
      if (known !== undefined) return known;
      cache.set(key, false);
      const sameInputs = input.operands.every((value, index) => {
        const left = inputDefinitions.get(value);
        const right = outputDefinitions.get(output.operands[index]);
        if (!left && floatArguments.has(value)) {
          return right?.operation.name === "arith.constant" && /:\s*f64$/.test(right.operation.shape);
        }
        return Boolean(left && right && left.slot === right.slot && matches(left.operation, right.operation));
      });
      cache.set(key, sameInputs);
      return sameInputs;
    };
    const candidates = new Map<Operation, Operation[]>();
    const counts = new Map<Operation, number>();
    const inputs = before.operations.filter(op => supported.test(op.name));
    for (const output of after.operations.filter(op => supported.test(op.name))) {
      const matchesForOutput = inputs.filter(input => matches(input, output));
      candidates.set(output, matchesForOutput);
      for (const input of matchesForOutput) counts.set(input, (counts.get(input) ?? 0) + 1);
    }
    for (const [output, [input, ...others]] of candidates) {
      if (input && !others.length && counts.get(input) === 1) result.set(output.line, input.line);
    }
  }
  return result;
}
