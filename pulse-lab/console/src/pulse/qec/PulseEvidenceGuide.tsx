// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Link } from "react-router-dom";
import Panel from "../../components/common/Panel";
import { browserRuntime } from "../runtimeMode";

const link = "text-[var(--pl-accent-fg)] underline underline-offset-2";
const muted = "text-[var(--pl-fg-muted)]";

export default function PulseEvidenceGuide({ runPoint, mappingSearch }: {
  runPoint?: string;
  mappingSearch?: string;
}) {
  return <Panel title="Connect a Pulse experiment" actions={
    <Link className="pl-button pl-button--sm" to={runPoint ?? "/run#run"}>
      {runPoint ? "Inspect recorded point" : "Open Run"}
    </Link>
  }>
    <div className="space-y-2 text-xs">
      <dl className="grid gap-2 sm:grid-cols-2 sm:gap-4">
        <div>
          <dt className="font-semibold">Detector changes</dt>
          <dd className={muted}>
            Record classified shots across repeated stabilizer checks.{" "}
            {mappingSearch ? <Link className={link} to={{ search: mappingSearch, hash: "qec-readout-mapping" }}>
              Map this point’s readouts
            </Link> : "On a recorded point with retained shots, open Map recorded readouts."}{" "}
            Assign each check and round to an acquisition, save, then run the experiment again.
          </dd>
        </div>
        <div>
          <dt className="font-semibold">Decoder health</dt>
          <dd className={muted}>Select a run and point to inspect named decoder calls, response latency, deadline outcomes, and recorded metrics.</dd>
        </div>
      </dl>
      <details className="border-t border-[var(--pl-line)] pt-2">
        <summary className="cursor-pointer font-semibold">Set up a decoder or check code</summary>
        <div className={`mt-2 space-y-2 ${muted}`}>
          <p>Save your stabilizer checks in <code>qec/memory.json</code> in <Link className={link} to="/">Compiler</Link>. The mapping editor uses those checks to interpret the recorded bits.</p>
          <p>For Pulse MLIR simulation, open <strong>Edit experiment → Classical handlers</strong> in Compiler to configure replies for the callable named in the Pulse source.</p>
          {browserRuntime
            ? <p>On a local Lab host, the hardware adapter supplies classified <code>shot_records</code> and per-point <code>decoder_diagnostics</code>.</p>
            : <p>For hardware, set up the decoder in your control stack and configure its link in{" "}
              <Link className={link} to="/device#control-composition">Control electronics</Link>. Have the{" "}
              <Link className={link} to="/device#adapters">hardware adapter</Link> return classified <code>shot_records</code> and per-point <code>decoder_diagnostics</code>. Review and start hardware execution in Run.</p>}
        </div>
      </details>
    </div>
  </Panel>;
}
