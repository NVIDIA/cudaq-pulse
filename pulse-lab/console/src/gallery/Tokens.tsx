// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useLayoutEffect, useRef, type CSSProperties, type ReactNode } from "react";
import { colorGroups, radii, spaces, textSizes, toHex, toPx } from "./tokenValues";

/** One token: a sample drawn with it, its name, and the value the browser computed in this column. */
function Token({ name, kind, property, format, children }: {
  name: string; kind: string; property: "backgroundColor" | "fontSize" | "width" | "borderTopLeftRadius";
  format: (value: string) => string; children?: ReactNode;
}) {
  const sample = useRef<HTMLSpanElement>(null);
  const value = useRef<HTMLSpanElement>(null);

  useLayoutEffect(() => {
    if (sample.current && value.current) value.current.textContent = format(getComputedStyle(sample.current)[property]);
  });
  return <li className={`gallery-token gallery-token--${kind}`}>
    <span ref={sample} className="gallery-token__sample" aria-hidden="true"
      style={{ [property]: `var(${name})` } as CSSProperties}>{children}</span>
    <code>{name}</code>
    <span ref={value} className="gallery-token__value" />
  </li>;
}

export function Colors() {
  return <>{colorGroups.map(({ title, tokens }) => <div key={title}>
    <h4>{title}</h4>
    <ul>{tokens.map(name => <Token key={name} name={name} kind="color" property="backgroundColor" format={toHex} />)}</ul>
  </div>)}</>;
}

export function TypeScale() {
  return <ul>{textSizes.map(name =>
    <Token key={name} name={name} kind="text" property="fontSize" format={toPx}>Pulse</Token>)}</ul>;
}

export function Spacing() {
  return <ul>{spaces.map(name => <Token key={name} name={name} kind="space" property="width" format={toPx} />)}</ul>;
}

export function Radii() {
  return <ul>{radii.map(name =>
    <Token key={name} name={name} kind="radius" property="borderTopLeftRadius" format={toPx} />)}</ul>;
}
