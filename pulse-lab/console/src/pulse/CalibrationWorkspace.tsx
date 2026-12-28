// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useState } from "react";
import SweepsTab from "../components/sweeps/SweepsTab";
import CalibrationDatabase from "./CalibrationDatabase";
import PulseCalibration from "./PulseCalibration";
import type { ToolchainAccess } from "./ToolchainReadiness";
import type { Workspace } from "./Workspace";

export default function CalibrationWorkspace({ workspace, toolchain, recipeRevision, onRecipeSaved }: {
  workspace: Workspace; toolchain: ToolchainAccess; recipeRevision?: number; onRecipeSaved: () => void;
}) {
  const [archiveVersion, setArchiveVersion] = useState(0);

  return (
    <div className="min-w-0 space-y-5">
      <header className="pl-page-head">
        <div className="min-w-0">
          <h1 className="pl-page-head__title">Calibration</h1>
          <p className="pl-page-head__lede">Inspect qubit calibrations and fit new measurements from sweeps.</p>
        </div>
      </header>
      <SweepsTab embedded toolchain={toolchain} recipeRevision={recipeRevision}
        onCalibrationChange={() => setArchiveVersion(version => version + 1)}
        beforeBuilder={<CalibrationDatabase workspace={workspace}
          recipeRevision={recipeRevision} onRecipeSaved={onRecipeSaved} />} />
      <PulseCalibration refreshKey={archiveVersion} />
    </div>
  );
}
