// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useState } from "react";
import { Link, useLocation } from "react-router-dom";
import LearnButton from "../components/common/LearnButton";
import { scrollToSection } from "../components/common/SectionNav";
import SweepsTab from "../components/sweeps/SweepsTab";
import CalibrationDatabase from "./CalibrationDatabase";
import PulseCalibration from "./PulseCalibration";
import type { ToolchainAccess } from "./ToolchainReadiness";
import type { Workspace } from "./Workspace";

export default function CalibrationWorkspace({ workspace, toolchain, recipeRevision, onRecipeSaved }: {
  workspace: Workspace; toolchain: ToolchainAccess; recipeRevision?: number; onRecipeSaved: () => void;
}) {
  const [archiveVersion, setArchiveVersion] = useState(0);
  const { search, hash } = useLocation();

  return (
    <div className="min-w-0 space-y-5">
      <header className="pl-page-head">
        <div className="min-w-0">
          <h1 className="pl-page-head__title">Calibration</h1>
          <p className="pl-page-head__lede">Inspect device calibrations or run a parameter sweep to measure and fit a response.</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Link className="pl-button pl-button--primary" to={{ search, hash: "builder" }} onClick={event => {
            if (hash === "#builder" && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) {
              event.preventDefault();
              scrollToSection("builder", true);
            }
          }}>Set up a calibration</Link>
          <LearnButton topic="pulse_lab_calibration" compact />
        </div>
      </header>
      <SweepsTab calibration embedded defaultCalibrationRecipe={workspace.default_calibration_recipe} toolchain={toolchain} recipeRevision={recipeRevision}
        onCalibrationChange={() => setArchiveVersion(version => version + 1)}
        beforeBuilder={<CalibrationDatabase workspace={workspace}
          recipeRevision={recipeRevision} onRecipeSaved={onRecipeSaved} />} />
      <PulseCalibration refreshKey={archiveVersion} />
    </div>
  );
}
