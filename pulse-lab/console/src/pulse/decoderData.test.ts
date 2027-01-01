// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { decoderBranchCalls, decoderDiagnostics, decoderMetrics, decoderSummary, isDecoderArtifact } from "./decoderData";

describe("recorded decoder telemetry", () => {
  it("reads named decoder calls while ignoring unrelated feedback and decoder setup", () => {
    const calls = decoderBranchCalls([{
      probability: 0.75,
      calls: [
        { function: "cudaq_qec.qec.get_corrections", start_ns: 20, in_time: false, inputs: [0, 1], answer: [0] },
        { function: "surfaceCodeDecoder", start_ns: 25, in_time: true },
        { function: "cudaq_qec.qec.reset_decoder", start_ns: 10, in_time: true },
        { function: "my_feedback_callback", start_ns: 30, in_time: true },
      ],
    }]);
    expect(calls.map(call => call.name)).toEqual(["cudaq_qec.qec.get_corrections", "surfaceCodeDecoder"]);
    expect(calls[0]).toMatchObject({ branchIndex: 0, branchProbability: 0.75, startNs: 20, inTime: false, answer: [0] });
    expect(decoderSummary(calls)).toEqual({ onTime: 1, late: 1, unknown: 0, median: undefined, latencyCount: 0 });
  });

  it("uses only supplied observations for deadline outcomes and real duration for latency", () => {
    const diagnostics = decoderDiagnostics(JSON.stringify({
      version: 1, decoder: "registered-decoder", status: "Operational",
      metrics: { rounds: 30, error_count: 0 },
      calls: [
        { start_ns: 100, latency_ns: 4, deadline_ns: 103, in_time: false },
        { function: "round", start_ns: 150, end_ns: 152, in_time: true },
        { function: "round", start_ns: 200, end_ns: 199 },
      ],
    }));
    expect(diagnostics.status).toBe("Operational");
    expect(diagnostics.metrics).toEqual([["rounds", 30], ["error_count", 0]]);
    expect(diagnostics.calls[0]).toMatchObject({ name: "registered-decoder", startNs: 100, latencyNs: 4, deadlineNs: 103 });
    expect(diagnostics.calls[2].latencyNs).toBeUndefined();
    expect(decoderSummary(diagnostics.calls)).toEqual({ onTime: 1, late: 1, unknown: 1, median: 3, latencyCount: 2 });
  });

  it("filters generic point metrics and rejects unsupported telemetry formats", () => {
    expect(isDecoderArtifact("decoder_diagnostics")).toBe(true);
    expect(isDecoderArtifact("qec-decoder-telemetry.json")).toBe(true);
    expect(isDecoderArtifact("measurement_branches")).toBe(false);
    expect(decoderMetrics({ decoder_latency_ns: 25, "qec.rounds": 15, population: 0.5, decoder_bad: Infinity }))
      .toEqual([["decoder_latency_ns", 25], ["qec.rounds", 15]]);
    expect(() => decoderDiagnostics('{"version":2}')).toThrow("schema version 1");
  });
});
