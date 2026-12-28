// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { CSSProperties, DragEvent } from "react";
import type { PartKind } from "./controlComposition";
import { PartGlyph, partAccent, partGroups, partHints } from "./partCatalog";

export default function PartPalette({ busy, dragType, onAdd }: {
  busy: boolean; dragType: string; onAdd: (kind: PartKind) => void;
}) {
  function startDrag(event: DragEvent<HTMLButtonElement>, kind: PartKind) {
    event.dataTransfer.setData(dragType, kind);
    event.dataTransfer.effectAllowed = "copy";
  }
  return <div className="control-palette" role="group" aria-label="Add parts">
    {partGroups.map(([group, kinds]) => <div key={group} className="control-palette__group" role="group" aria-label={group}>
      <h4 className="pl-eyebrow" aria-hidden="true">{group}</h4>
      <div className="control-palette__tiles">
        {kinds.map(kind => <button type="button" key={kind} className="control-palette__tile" aria-label={`Add ${kind} part`}
          title={`${partHints[kind]} · click to add, or drag onto the wiring canvas`} disabled={busy} draggable={!busy}
          style={{ "--part-accent": partAccent(kind) } as CSSProperties}
          onDragStart={event => startDrag(event, kind)} onClick={() => onAdd(kind)}>
          <span className="control-palette__glyph"><PartGlyph kind={kind} /></span>
          <span className="control-palette__text">
            <span className="control-palette__name">{kind}</span>
            <span className="control-palette__hint">{partHints[kind]}</span>
          </span>
        </button>)}
      </div>
    </div>)}
  </div>;
}
