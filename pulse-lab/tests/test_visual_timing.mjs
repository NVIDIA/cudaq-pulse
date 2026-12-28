import assert from "node:assert/strict";
import { test } from "node:test";
import { draftLaneTiming, snappedTiming } from "../web/visual.js";

const channels = [{id: "drive"}, {id: "other"}];
const describe = op => ({label: op.kind, fields: []});
const touched = op => op.channel ? [op.channel] : op.channels ?? [];
const plan = ops => draftLaneTiming(ops, channels, 2.5, describe, touched);

test("start edits use a literal preceding wait without rewriting the pulse", () => {
  const delay = {id: "delay", kind: "wait", channel: "drive", duration_ns: 4};
  const pulse = {id: "pulse", kind: "square", channel: "drive", duration_ns: 8, amplitude: "amplitude"};
  const [, timed] = plan([delay, pulse]);
  assert.equal(timed.start, 10);
  assert.equal(timed.length, 20);
  assert.equal(timed.priorDelay.op, delay);
  assert.equal(snappedTiming(timed, "start", 13), 13);
  assert.equal(snappedTiming(timed, "start", -20), 1);
  assert.equal(snappedTiming(timed, "duration", 24), 24);
  assert.equal(pulse.amplitude, "amplitude");
});

test("synchronization stops a start edit from crossing another lane's timing", () => {
  const operations = [
    {kind: "wait", channel: "other", duration_ns: 8},
    {kind: "wait", channel: "drive", duration_ns: 4},
    {kind: "sync", channels: ["drive", "other"]},
    {kind: "square", channel: "drive", duration_ns: 4},
  ];
  const timed = plan(operations).at(-1);
  assert.equal(timed.start, 20);
  assert.equal(timed.priorDelay, undefined);
  assert.equal(snappedTiming(timed, "start", 5), 20);
});

test("parameterized timing stays out of direct edits and shared envelopes cannot be resized", () => {
  const operations = [
    {kind: "square", channel: "drive", duration_ns: "duration"},
    {kind: "square", channel: "drive", duration_ns: 4},
    {kind: "waveform", shape: "square", result: "shared", duration_ns: 8},
    {kind: "drive_waveform", channel: "other", waveform: "shared"},
  ];
  const [timed] = plan(operations);
  assert.equal(plan(operations).length, 1);
  assert.equal(timed.start, 0);
  assert.equal(timed.length, 20);
  assert.equal(timed.resizable, false);
  assert.equal(snappedTiming(timed, "duration", 50), 20);
});
