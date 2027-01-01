// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useId, type CSSProperties, type DragEvent } from "react";
import type { PartKind } from "./controlComposition";
import { PartGlyph, partAccent, partGroups, partHints } from "./partCatalog";

export default function PartPalette({ busy, dragType, onAdd }: {
  busy: boolean; dragType: string; onAdd: (kind: PartKind) => void;
}) {
  const hintId = useId();

  function startDrag(event: DragEvent<HTMLButtonElement>, kind: PartKind) {
    event.dataTransfer.setData(dragType, kind);
    event.dataTransfer.effectAllowed = "copy";
  }
  return <div className="control-palette" role="group" aria-label="Add parts">
    {partGroups.map(([group, kinds]) => <div key={group} className="control-palette__group" role="group" aria-label={group}>
      <h4 className="pl-eyebrow" aria-hidden="true">{group}</h4>
      <div className="control-palette__tiles">
        {kinds.map(kind => <div key={kind} className="control-palette__tile" data-disabled={busy || undefined}
          style={{ "--part-accent": partAccent(kind) } as CSSProperties}>
          <span className="control-palette__glyph"><PartGlyph kind={kind} /></span>
          <div className="control-palette__text">
            <button type="button" className="control-palette__name"
              aria-label={`${kind}, add part`} aria-describedby={`${hintId}-${kind}`}
              title={`${partHints[kind]} · click to add, or drag onto the wiring canvas`} disabled={busy} draggable={!busy}
              onDragStart={event => startDrag(event, kind)} onClick={() => onAdd(kind)}>
              {kind}
            </button>
            <span id={`${hintId}-${kind}`} className="control-palette__hint">{partHints[kind]}</span>
          </div>
        </div>)}
      </div>
    </div>)}
  </div>;
}
