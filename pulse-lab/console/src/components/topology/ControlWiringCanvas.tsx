// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useRef, useState, type CSSProperties, type DragEvent, type KeyboardEvent, type TouchEvent } from "react";
import ReactFlow, {
  Background, BackgroundVariant, Handle, MarkerType, Position, useNodes, useNodesInitialized, useReactFlow, useUpdateNodeInternals,
  type Connection, type Dimensions, type Edge, type HandleType, type Node, type NodeProps, type OnNodesChange, type ReactFlowInstance, type XYPosition,
} from "reactflow";
import "reactflow/dist/style.css";
import "./controlWiring.css";
import { Field, controlButton, controlInput, controlMuted } from "./ControlCompositionFields";
import { lineLabels, partFields, partKinds, type Composition, type Part, type PartKind } from "./controlComposition";
import { applyConnection, carrierNode, connectionIntent, lineEnds, partNode, wireEnds, wiringPort, type WiringSelection } from "./controlWiring";
import PartPalette from "./PartPalette";
import { dacBadge, partAccent } from "./partCatalog";

type Port = {
  id: string; label: string; type: "source" | "target"; position: Position; offset: string;
  signal: "drive" | "readout" | "feedback" | "reference";
};
type NodeData = {
  title: string; role: string; tone: string; ports: Port[]; note?: string; carrier?: number; accent?: string;
  fresh?: boolean; hints?: Record<string, "valid" | "invalid">; unreachable?: boolean; activeHandle?: string;
  activatePort?: (port: ActivePort) => void;
};
type EdgeData = WiringSelection;
type ActivePort = { node: string; handle: string; type: HandleType };

const analogPorts: Record<string, Port[]> = {
  Output: [
    { id: wiringPort.analogOut, label: "Signal out", type: "source", position: Position.Right, offset: "52%", signal: "drive" },
    { id: wiringPort.feedbackIn, label: "Feedback in", type: "target", position: Position.Bottom, offset: "25%", signal: "feedback" },
  ],
  Input: [
    { id: wiringPort.returnIn, label: "Return in", type: "target", position: Position.Left, offset: "52%", signal: "readout" },
    { id: wiringPort.feedbackOut, label: "Feedback out", type: "source", position: Position.Bottom, offset: "53%", signal: "feedback" },
  ],
  Sequencer: [
    { id: wiringPort.feedbackIn, label: "Feedback in", type: "target", position: Position.Bottom, offset: "54%", signal: "feedback" },
  ],
  Discriminator: [
    { id: wiringPort.feedbackOut, label: "Feedback out", type: "source", position: Position.Bottom, offset: "55%", signal: "feedback" },
  ],
};
const carrierPorts: Port[] = [
  { id: wiringPort.drive, label: "Drive", type: "target", position: Position.Left, offset: "51%", signal: "drive" },
  { id: wiringPort.probe, label: "Probe", type: "target", position: Position.Left, offset: "86%", signal: "readout" },
  { id: wiringPort.returnOut, label: "Return", type: "source", position: Position.Right, offset: "68%", signal: "readout" },
];
const referenceOut: Port = { id: wiringPort.referenceOut, label: "Provides component",
  type: "source", position: Position.Right, offset: "88%", signal: "reference" };
const referenceIn: Port = { id: wiringPort.referenceIn, label: "Uses component",
  type: "target", position: Position.Left, offset: "16%", signal: "reference" };
const providerKinds = new Set(Object.values(partFields).flatMap(fields => fields.flatMap(field =>
  field.type === "ref" || field.type === "refs" ? field.kinds : [])));
function componentPorts(kind: PartKind): Port[] {
  return [
    ...(providerKinds.has(kind) ? [referenceOut] : []),
    ...(partFields[kind].some(field => field.type === "ref" || field.type === "refs") ? [referenceIn] : []),
  ];
}
const fitOptions = { padding: 0.14, maxZoom: 1 };
const compactColumn = 188;
const portColors = {
  drive: "var(--pl-sig-drive)", readout: "var(--pl-sig-probe)", feedback: "var(--pl-sig-feedback)", reference: "var(--pl-fg-subtle)",
};
const dragType = "application/x-pulse-electronics";
const formatNs = (value: number) => `${Number(value.toPrecision(6))} ns`;

function WiringNode({ id, data, selected, isConnectable }: NodeProps<NodeData>) {
  const carrier = data.carrier !== undefined;
  const portIds = data.ports.map(port => port.id).join(",");
  const updateNodeInternals = useUpdateNodeInternals();
  useEffect(() => { updateNodeInternals(id); }, [id, portIds, updateNodeInternals]);
  return <div className={`control-wiring__node control-wiring__node--${data.tone}${selected ? " is-selected" : ""}${data.fresh ? " is-fresh" : ""}${data.unreachable ? " is-unreachable" : ""}`}
    style={data.accent ? { "--card-signal": data.accent } as CSSProperties : undefined}>
    <button type="button" className="control-wiring__node-select" disabled={!isConnectable}
      aria-label={carrier ? data.note ? `${data.title}, qudit ${data.carrier}` : data.title : `${data.role} ${data.title}`}>
      <span className="control-wiring__role">{data.role}{carrier && data.note ? ` · ${data.note}` : ""}</span>
      <span className="control-wiring__name" title={data.title}>{data.title}</span>
      {!carrier && data.note && <span className="control-wiring__note" title={data.note}>{data.note}</span>}
    </button>
    {carrier && <><span className="control-wiring__port-label control-wiring__port-label--drive">Drive</span>
      <span className="control-wiring__port-label control-wiring__port-label--probe">Probe</span>
      <span className="control-wiring__port-label control-wiring__port-label--return">Return</span></>}
    {data.ports.map(port => {
      const horizontalSide = port.position === Position.Right || port.position === Position.Left;
      const style = { "--port-color": portColors[port.signal], [horizontalSide ? "top" : "left"]: port.offset } as CSSProperties;
      const hint = data.hints?.[port.id];
      const active = data.activeHandle === port.id;
      const activate = () => data.activatePort?.({ node: id, handle: port.id, type: port.type });
      return <Handle className={`control-wiring__port${port.signal === "reference" ? " control-wiring__port--reference" : ""}${
        active ? " is-start" : hint === "valid" ? " is-compatible" : hint === "invalid" ? " is-dimmed" : ""}`}
        key={port.id} id={port.id} style={style} type={port.type} position={port.position}
        role="button" tabIndex={isConnectable ? 0 : -1} aria-disabled={!isConnectable} aria-pressed={active}
        title={port.label} aria-label={`${data.title}: ${port.label}`} isConnectable={isConnectable}
        onClick={event => {
          event.stopPropagation();
          if (isConnectable) activate();
        }}
        onKeyDown={event => {
          if (!isConnectable || (event.key !== "Enter" && event.key !== " ")) return;
          event.preventDefault();
          event.stopPropagation();
          if (!event.repeat) activate();
        }} />;
    })}
  </div>;
}

const nodeTypes = { wiring: WiringNode };

function FitAddedNodes({ request, nodeIds }: { request: number; nodeIds: ReadonlySet<string> }) {
  const initialized = useNodesInitialized();
  const measured = useNodes();
  const ready = initialized && measured.length === nodeIds.size && measured.every(node => nodeIds.has(node.id));
  const { fitView } = useReactFlow();
  const fitted = useRef(0);
  useEffect(() => {
    if (!ready || request === fitted.current) return;
    const frame = requestAnimationFrame(() => {
      fitted.current = request;
      void fitView(fitOptions);
    });
    return () => cancelAnimationFrame(frame);
  }, [ready, request, fitView]);
  return null;
}

function partNote(part: Part) {
  if (part.kind === "DAC") return dacBadge(part.fields);
  for (const [name, unit] of [["rate_ghz", "GHz"], ["clock_ghz", "GHz"], ["ghz", "GHz"], ["latency_ns", "ns"], ["delay_ns", "ns"]]) {
    const value = part.fields[name];
    if (typeof value === "number") return `${value} ${unit}`;
  }
  return typeof part.fields.sequencer === "string" ? part.fields.sequencer : undefined;
}

function partTone(part: Part) {
  if (part.kind === "Output") return "drive";
  if (part.kind === "Input") return "readout";
  return part.kind === "Sequencer" || part.kind === "Discriminator" ? "feedback" : "component";
}

function edgeStyle(signal: keyof typeof portColors, caption: string, compact: boolean) {
  const color = portColors[signal];
  const reference = signal === "reference";
  return {
    type: "smoothstep" as const, ariaLabel: caption,
    interactionWidth: compact ? 32 : 20,
    style: { stroke: color, strokeWidth: reference ? 1.2 : 1.9, opacity: reference ? 0.48 : 1,
      ...(reference || signal === "feedback" ? { strokeDasharray: reference ? "2 5" : "7 4" } : {}) },
    ...(signal === "feedback" ? { pathOptions: { offset: compact ? 24 : 132, borderRadius: 8 } } : {}),
    ...(reference ? {} : { markerEnd: { type: MarkerType.ArrowClosed, color, width: 14, height: 14 } }),
  };
}

function allCarriers(document: Composition, known: number[], manual: number[], showAll: boolean) {
  const fromLines = document.lines.flatMap(line => line.carrier === null ? [] : [line.carrier]);
  const selected = [...new Set([...fromLines, ...manual, ...(showAll ? known : [])])];
  return (selected.length ? selected : [known[0] ?? 0]).sort((left, right) => left - right);
}

function graph(document: Composition, carriers: number[], showParts: boolean, positions: Record<string, XYPosition>,
  compact: boolean, selection?: WiringSelection, quditLabels?: Record<number, string>) {
  const active = new Set(document.wires.flatMap(wire => [wire.source, wire.target]));
  const outputs = document.parts.filter(part => part.kind === "Output");
  const inputs = document.parts.filter(part => part.kind === "Input");
  const control = document.parts.filter(part => part.kind === "Sequencer" || (part.kind === "Discriminator" && active.has(part.id)));
  const main = [...control, ...outputs, ...inputs];
  const support = showParts ? document.parts.filter(part => !main.includes(part)) : [];
  const compactBottom = Math.max(outputs.length, carriers.length) * 112 + 36;
  const supportY = compact ? compactBottom + Math.max(control.length, inputs.length) * 112 + 28
    : Math.max(245, Math.max(control.length, outputs.length, carriers.length, inputs.length) * 112 + 30);
  function rack(parts: Part[], x: number, offsetY = 0): Node<NodeData>[] {
    return parts.map((part, index) => partAsNode(part, { x, y: index * 112 + offsetY }));
  }
  function partAsNode(part: Part, placement: XYPosition): Node<NodeData> {
    const id = partNode(part.id);
    return {
      id, type: "wiring", position: positions[id] ?? placement,
      selected: selection?.kind === "parts" && selection.id === part.id,
      data: { title: part.id, role: part.kind, tone: partTone(part), note: partNote(part), accent: partAccent(part.kind),
        ports: [...(analogPorts[part.kind] ?? []), ...(showParts ? componentPorts(part.kind) : [])] },
    };
  }
  const nodes = [
    ...rack(control, 0, compact ? compactBottom : 0),
    ...rack(outputs, compact ? 0 : 224), ...rack(inputs, compact ? compactColumn : 740, compact ? compactBottom : 0),
    ...carriers.map((carrier, index): Node<NodeData> => ({
      id: carrierNode(carrier), type: "wiring", position: positions[carrierNode(carrier)]
        ?? { x: compact ? compactColumn : 476, y: index * 112 + (compact ? 14 : 0) },
      data: { title: quditLabels?.[carrier] ?? `Qudit ${carrier}`, role: "Physical qudit", tone: "carrier", ports: carrierPorts, carrier,
        ...(quditLabels?.[carrier] && { note: `ID ${carrier}` }) },
    })),
    ...support.map((part, index) => partAsNode(part, {
      x: (index % (compact ? 2 : 4)) * (compact ? compactColumn : 224), y: supportY + Math.floor(index / (compact ? 2 : 4)) * 102,
    })),
  ];
  const visible = new Map(nodes.map(node => [node.id, node.data.title]));
  const edges: Edge<EdgeData>[] = [];
  function add(ends: ReturnType<typeof lineEnds>, signal: keyof typeof portColors, caption: string, type: WiringSelection, edgeId: string) {
    if (!ends || !visible.has(ends[0].node) || !visible.has(ends[1].node)) return;
    const [source, target] = ends;
    const selected = type.kind === selection?.kind && type.id === selection.id;
    const description = `${caption} · ${visible.get(source.node)} → ${visible.get(target.node)}`;
    edges.push({ ...edgeStyle(signal, description, compact), id: edgeId, data: type, selected,
      source: source.node, sourceHandle: source.handle, target: target.node, targetHandle: target.handle,
      ...(selected ? { zIndex: 1 } : {}) });
  }
  for (const line of document.lines) {
    add(lineEnds(line), line.kind === "drive" ? "drive" : "readout",
      line.stages.length ? `${lineLabels[line.kind]} · ${line.stages.join(" / ")}` : lineLabels[line.kind],
      { kind: "lines", id: line.id }, `line:${line.id}`);
  }
  const delays = new Map(document.measurements.flatMap(measurement =>
    measurement.kind === "wire" && typeof measurement.ns === "number" ? [[measurement.wire, measurement.ns] as const] : []));
  for (const wire of document.wires) {
    const delay = delays.get(wire.id);
    const caption = ["Feedback", ...(wire.via ? [wire.via] : []), ...(delay === undefined ? [] : [formatNs(delay)])].join(" · ");
    add(wireEnds(wire), "feedback", caption, { kind: "wires", id: wire.id }, `wire:${wire.id}`);
  }
  if (showParts) for (const part of document.parts) {
    for (const field of partFields[part.kind]) {
      if (field.type !== "ref" && field.type !== "refs") continue;
      const value = part.fields[field.name];
      const ids = typeof value === "string" ? [value] : Array.isArray(value) ? value : [];
      ids.forEach((id, index) => {
        if (typeof id !== "string") return;
        add([{ node: partNode(id), handle: wiringPort.referenceOut }, { node: partNode(part.id), handle: wiringPort.referenceIn }],
          "reference", "Component reference", { kind: "parts", id: part.id }, `reference:${part.id}:${field.name}:${index}`);
      });
    }
  }
  return { nodes, edges };
}

function portConnection(first: ActivePort, second: ActivePort): Connection | undefined {
  if (first.type === second.type) return undefined;
  const [source, target] = first.type === "source" ? [first, second] : [second, first];
  return { source: source.node, sourceHandle: source.handle, target: target.node, targetHandle: target.handle };
}

function withPortHints(nodes: Node<NodeData>[], document: Composition, carriers: number[], active?: ActivePort) {
  if (!active) return nodes;
  return nodes.map(node => {
    const hints = Object.fromEntries(node.data.ports.flatMap(port => {
      if (node.id === active.node && port.id === active.handle) return [];
      const candidate = portConnection(active, { node: node.id, handle: port.id, type: port.type });
      const valid = candidate && connectionIntent(document, carriers, candidate);
      return [[port.id, valid ? "valid" : "invalid"] as const];
    }));
    const unreachable = node.id !== active.node && !Object.values(hints).includes("valid");
    return { ...node, data: { ...node.data, hints, unreachable,
      activeHandle: node.id === active.node ? active.handle : undefined } };
  });
}

export default function ControlWiringCanvas({
  document, knownCarriers, quditLabels, selection, busy, onAddPart, onRemovePart, onSelect, onCarrier, onConnect,
}: {
  document: Composition; knownCarriers: number[]; quditLabels?: Record<number, string>; selection?: WiringSelection; busy: boolean;
  onAddPart: (kind: PartKind) => string; onRemovePart: (id: string) => void; onSelect: (selection: WiringSelection) => void;
  onCarrier: (carrier: number) => void; onConnect: (document: Composition, selection: WiringSelection) => void;
}) {
  const [positions, setPositions] = useState<{ compact: Record<string, XYPosition>; wide: Record<string, XYPosition> }>({ compact: {}, wide: {} });
  const [dimensions, setDimensions] = useState<Record<string, Dimensions>>({});
  const [showParts, setShowParts] = useState(false);
  const [kind, setKind] = useState<PartKind>("Sequencer");
  const [newCarrier, setNewCarrier] = useState("");
  const [extraCarriers, setExtraCarriers] = useState<number[]>([]);
  const [showAllCarriers, setShowAllCarriers] = useState(false);
  const [dragPort, setDragPort] = useState<ActivePort>();
  const [chosenPort, setChosenPort] = useState<ActivePort>();
  const activePort = dragPort ?? chosenPort;
  const [fresh, setFresh] = useState("");
  const [fitRequest, setFitRequest] = useState(0);
  const [compact, setCompact] = useState(() => window.innerWidth < 640);
  const [coarsePointer, setCoarsePointer] = useState(() => Boolean(window.matchMedia?.("(pointer: coarse)").matches));
  const [panning, setPanning] = useState(false);
  const [hoveredEdge, setHoveredEdge] = useState<string>();
  const touchControls = compact || coarsePointer;
  const panEnabled = !touchControls || panning;
  const arrangement = compact ? "compact" : "wide";
  const holder = useRef<HTMLDivElement>(null);
  const lastCompact = useRef(compact);
  const manualView = useRef(false);
  const flow = useRef<ReactFlowInstance<NodeData, EdgeData>>();
  const wiredCarriers = useMemo(() => allCarriers(document, knownCarriers, extraCarriers, false),
    [document, knownCarriers, extraCarriers]);
  const carriers = useMemo(() => showAllCarriers ? allCarriers(document, knownCarriers, extraCarriers, true) : wiredCarriers,
    [document, extraCarriers, knownCarriers, showAllCarriers, wiredCarriers]);
  const canShowAll = knownCarriers.some(carrier => !wiredCarriers.includes(carrier));
  const layout = useMemo(() => graph(document, carriers, showParts, positions[arrangement], compact, selection, quditLabels),
    [document, carriers, showParts, positions, arrangement, compact, selection, quditLabels]);
  const edges = layout.edges;
  const pathDetails = (edges.find(edge => edge.id === hoveredEdge) ?? edges.find(edge => edge.selected))?.ariaLabel;
  const nodeIds = useMemo(() => new Set(layout.nodes.map(node => node.id)), [layout.nodes]);

  function connect(connection: Connection) {
    if (busy) return false;
    const intent = connectionIntent(document, carriers, connection);
    if (!intent) return false;
    const next = applyConnection(document, intent);
    setChosenPort(undefined);
    onConnect(next.document, next.selection);
    return true;
  }

  function activatePort(port: ActivePort) {
    if (busy) return;
    if (!chosenPort) {
      setChosenPort(port);
      return;
    }
    if (chosenPort.node === port.node && chosenPort.handle === port.handle) {
      setChosenPort(undefined);
      return;
    }
    const candidate = portConnection(chosenPort, port);
    if (candidate) connect(candidate);
  }

  const nodes = withPortHints(layout.nodes, document, carriers, activePort)
    .map(node => ({ ...node, ...dimensions[node.id], data: { ...node.data, fresh: node.id === fresh, activatePort } }));

  useEffect(() => {
    if (chosenPort && (busy || !layout.nodes.some(node => node.id === chosenPort.node &&
      node.data.ports.some(port => port.id === chosenPort.handle)))) {
      setChosenPort(undefined);
    }
  }, [busy, layout.nodes, chosenPort]);
  const addedCarrier = newCarrier.trim() ? Number(newCarrier) : NaN;
  const canAddCarrier = Number.isSafeInteger(addedCarrier) && addedCarrier >= 0 && !carriers.includes(addedCarrier);

  useEffect(() => {
    const media = window.matchMedia?.("(pointer: coarse)");
    if (!media) return;
    const update = () => setCoarsePointer(media.matches);
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    if (!holder.current) return;
    let previousSize: Dimensions | undefined;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      if (width <= 0 || height <= 0) return;
      const narrow = width < 540;
      const changed = previousSize && (Math.abs(width - previousSize.width) > 1 || Math.abs(height - previousSize.height) > 1);
      previousSize = { width, height };
      if (narrow !== lastCompact.current) {
        lastCompact.current = narrow;
        setCompact(narrow);
        setFitRequest(request => request + 1);
      } else if (changed && !manualView.current) setFitRequest(request => request + 1);
    });
    observer.observe(holder.current);
    return () => { observer.disconnect(); };
  }, []);

  function position(newPositions: Record<string, XYPosition>) {
    setPositions(previous => ({ ...previous, [arrangement]: { ...previous[arrangement], ...newPositions } }));
  }

  const onNodesChange: OnNodesChange = changes => {
    const moved = changes.flatMap(change => change.type === "position" && change.position ? [[change.id, change.position] as const] : []);
    if (moved.length) position(Object.fromEntries(moved));
    // Keep React Flow's measurements when updating a controlled node's port hints.
    const measured = changes.flatMap(change => change.type === "dimensions" && change.dimensions ? [[change.id, change.dimensions] as const] : []);
    if (measured.length) setDimensions(previous => measured.some(([id, size]) =>
      previous[id]?.width !== size.width || previous[id]?.height !== size.height)
      ? { ...previous, ...Object.fromEntries(measured) } : previous);
  };

  function addPart(kind: PartKind, at?: XYPosition) {
    const id = onAddPart(kind);
    setFresh(partNode(id));
    if (kind !== "Sequencer" && kind !== "Input" && kind !== "Output") setShowParts(true);
    if (at) position({ [partNode(id)]: at });
    else setFitRequest(request => request + 1);
  }

  function handleCanvasKey(event: KeyboardEvent<HTMLDivElement>) {
    if (event.key === "Escape" && chosenPort) {
      event.stopPropagation();
      setChosenPort(undefined);
      return;
    }
    if (busy || (event.key !== "Delete" && event.key !== "Backspace") || selection?.kind !== "parts") return;
    if (event.target instanceof Element && event.target.closest("input, select, textarea, [contenteditable='true']")) return;
    const id = selection.id;
    if (!document.parts.some(part => part.id === id)) return;
    event.preventDefault();
    onRemovePart(id);
  }

  function startDrag(event: DragEvent<HTMLButtonElement>) {
    event.dataTransfer.setData(dragType, kind);
    event.dataTransfer.effectAllowed = "copy";
  }

  function drop(event: DragEvent<HTMLDivElement>) {
    if (busy || !flow.current) return;
    const carried = partKinds.find(kind => kind === event.dataTransfer.getData(dragType));
    if (!carried) return;
    event.preventDefault();
    const at = flow.current.screenToFlowPosition({ x: event.clientX, y: event.clientY });
    addPart(carried, at);
  }

  function zoom(direction: "in" | "out") {
    manualView.current = true;
    if (direction === "in") void flow.current?.zoomIn();
    else void flow.current?.zoomOut();
  }

  function scrollPastCanvas(event: TouchEvent<HTMLDivElement>) {
    if (!panEnabled && event.target instanceof Element && event.target.classList.contains("react-flow__pane")) {
      event.stopPropagation();
    }
  }

  return <section className="control-wiring min-w-0" aria-label="Signal wiring">
    <div className="control-wiring__frame">
      <div className="control-wiring__bar">
        <h3 className="text-xs font-semibold">Signal wiring</h3>
        <div className="flex min-w-0 flex-wrap items-center gap-1" role="group" aria-label="Wiring view controls">
          <button type="button" className={`${controlButton} pl-button--sm`} aria-label="Zoom out wiring" onClick={() => zoom("out")}>−</button>
          <button type="button" className={`${controlButton} pl-button--sm`} aria-label="Zoom in wiring" onClick={() => zoom("in")}>+</button>
          <button type="button" className={`${controlButton} pl-button--sm`} onClick={() => {
            manualView.current = false;
            void flow.current?.fitView(fitOptions);
          }}>Fit wiring</button>
          {touchControls && <button type="button" className={`${controlButton} pl-button--sm`}
            aria-pressed={panning} onClick={() => setPanning(previous => !previous)}>Pan wiring</button>}
          {(canShowAll || showAllCarriers) && <button type="button" className={`${controlButton} pl-button--sm`}
            aria-pressed={showAllCarriers} onClick={() => {
              setShowAllCarriers(previous => !previous);
              setFitRequest(request => request + 1);
            }}>Show all qudits</button>}
        </div>
      </div>
      <div ref={holder} className={`control-wiring__canvas${compact ? " control-wiring__canvas--compact" : ""}${
        touchControls ? ` control-wiring__canvas--${panning ? "pan" : "scroll"}` : ""}${activePort ? " is-connecting" : ""}`}
        role="region" aria-label="Wiring canvas" onKeyDown={handleCanvasKey}
        onTouchStartCapture={scrollPastCanvas} onTouchMoveCapture={scrollPastCanvas}
        onDragOver={event => { if (!busy && event.dataTransfer.types.includes(dragType)) event.preventDefault(); }} onDrop={drop}>
        <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} onInit={instance => { flow.current = instance; }}
          fitView fitViewOptions={fitOptions} connectOnClick={false} zoomOnScroll={false} nodeDragThreshold={4} deleteKeyCode={null} minZoom={0.18} maxZoom={2}
          panOnDrag={panEnabled} zoomOnPinch={panEnabled} zoomOnDoubleClick={panEnabled} preventScrolling={false}
          onMoveStart={event => { if (event) manualView.current = true; }}
          nodesDraggable={!busy && (!coarsePointer || panning)} nodesConnectable={!busy} nodesFocusable={false}
          edgesUpdatable={false} onNodesChange={onNodesChange}
          isValidConnection={connection => !busy && Boolean(connectionIntent(document, carriers, connection))}
          onConnectStart={(_event, { nodeId, handleId, handleType }) => setDragPort(nodeId && handleId && handleType
            ? { node: nodeId, handle: handleId, type: handleType } : undefined)}
          onConnectEnd={() => setDragPort(undefined)}
          onConnect={connect}
          onPaneClick={() => setChosenPort(undefined)}
          onNodeClick={(_event, node) => {
            if (busy) return;
            if (node.data.carrier !== undefined) onCarrier(node.data.carrier);
            else onSelect({ kind: "parts", id: node.data.title });
          }}
          onEdgeMouseEnter={(_event, edge) => setHoveredEdge(edge.id)}
          onEdgeMouseLeave={() => setHoveredEdge(undefined)}
          onEdgeClick={(_event, edge) => { if (!busy && edge.data) onSelect(edge.data); }}>
          <Background color="var(--pl-line-strong)" variant={BackgroundVariant.Dots} gap={18} size={1} />
          <FitAddedNodes request={fitRequest} nodeIds={nodeIds} />
        </ReactFlow>
      </div>
      <div className="control-wiring__bar control-wiring__bar--foot">
        <ul className="flex flex-wrap gap-x-4 gap-y-1" aria-label="Signal types">
          <li className="control-wiring__key control-wiring__key--drive">Drive</li>
          <li className="control-wiring__key control-wiring__key--readout">Probe / return</li>
          <li className="control-wiring__key control-wiring__key--feedback">Feedback</li>
          {showParts && <li className="control-wiring__key control-wiring__key--reference">Component reference</li>}
        </ul>
        <p role="status">{dragPort ? "Release on a highlighted port." : chosenPort
          ? touchControls ? "Tap a highlighted port to connect." : "Choose a highlighted port. Escape cancels the connection."
          : panning ? "Drag the background to pan. Turn off Pan wiring to scroll the page."
            : touchControls ? "Tap two ports or drag between them." : "Drag between ports or select two ports to connect."}</p>
        {edges.length > 0 && <p className="w-full break-words" role="note" aria-label="Signal path details">
          {pathDetails || "Select a wire to inspect its signal path."}
        </p>}
      </div>
    </div>
    <PartPalette busy={busy} dragType={dragType} onAdd={next => addPart(next)} />
    <div className="control-inventory">
      <h4 className="pl-eyebrow">Inventory</h4>
      <Field label="Control unit constructor" className="min-w-[8rem]">
        <select className={controlInput} value={kind} onChange={event => setKind(event.target.value as PartKind)}>
          {partKinds.map(item => <option key={item}>{item}</option>)}
        </select>
      </Field>
      <button type="button" className={controlButton} draggable={!busy} onDragStart={startDrag} onClick={() => addPart(kind)}
        title="Click to add, or drag onto the wiring canvas"><span aria-hidden="true">+ </span>Add control unit</button>
      <Field label="Physical qudit ID" className="w-[8rem]">
        <input className={controlInput} value={newCarrier} inputMode="numeric" placeholder={String(carriers[0] ?? 0)}
          onChange={event => setNewCarrier(event.target.value)} />
      </Field>
      <button type="button" className={controlButton} disabled={!canAddCarrier} onClick={() => {
        setExtraCarriers(previous => [...previous, addedCarrier]);
        setNewCarrier("");
        setFitRequest(request => request + 1);
      }}><span aria-hidden="true">+ </span>Add qudit</button>
      <button type="button" className={controlButton} aria-pressed={showParts} onClick={() => {
        setShowParts(previous => !previous);
        setFitRequest(request => request + 1);
      }}>
        {showParts ? "Hide component references" : "Show component references"}
      </button>
    </div>
    {document.parts.length === 0 && <p className={controlMuted}>Add a control unit or load the feedback example to start wiring.</p>}
  </section>;
}
