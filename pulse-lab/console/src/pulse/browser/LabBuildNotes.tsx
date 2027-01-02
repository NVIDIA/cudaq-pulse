// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { buildSource, labBuild, type LabBuild } from "./labBuild";

const short = (revision: string) => revision.slice(0, 9);
const link = "underline decoration-dotted underline-offset-2 hover:text-[var(--accent)]";

function Build({ build }: { build: LabBuild }) {
  return <>
    Lab <a className={`${link} font-mono`} href={buildSource(build.lab)} target="_blank" rel="noreferrer">{short(build.lab)}</a>,
    compiler <a className={`${link} font-mono`} href={buildSource(build.compiler)} target="_blank" rel="noreferrer">{short(build.compiler)}</a>,
    C ABI {build.abi}
  </>;
}

/** Names both builds when a share was made with a Lab build other than this one. */
export function SharedBuildBanner({ build }: { build: LabBuild }) {
  const current = labBuild();
  return <p role="status" aria-label="Shared from another build"
    className="mx-3 my-2 break-words rounded border border-[var(--border)] p-2 text-xs">
    This share was made with another Pulse Lab build, so it may compile or run differently here.
    Made with: <Build build={build} />. {current ? <>This Lab: <Build build={current} />.</> : "This Lab has no build stamp."}
  </p>;
}

/** This Lab's build, for the settings panel. */
export function AboutBuild() {
  const current = labBuild();
  return <section className="pl-setting text-xs" aria-label="About this build">
    <h2 className="pl-setting__title">About this build</h2>
    <p className="text-[var(--muted)]">{current ? <Build build={current} /> : "A development build without a build stamp."}</p>
  </section>;
}
