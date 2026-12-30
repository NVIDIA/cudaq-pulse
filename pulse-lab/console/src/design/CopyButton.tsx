// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef, useState, type ComponentProps, type RefObject } from "react";

type CopyButtonProps = Pick<ComponentProps<"button">, "className" | "disabled" | "title" | "aria-label"> & {
  text: string | (() => string);
  label?: string;
  target?: RefObject<HTMLElement>;
};

function selectText(element: HTMLElement | null | undefined, value: string) {
  if (!element) return false;
  element.focus();
  if (element instanceof HTMLInputElement) {
    element.select();
    return true;
  }
  const selection = window.getSelection();
  selection?.selectAllChildren(element);
  // Selecting a rendered block can drop its final newline.
  return selection?.toString() === value;
}

export default function CopyButton({ text, label = "Copy", target, ...props }: CopyButtonProps) {
  const [result, setResult] = useState<"copied" | "manual">();
  const [manualText, setManualText] = useState<string>();
  const timer = useRef<number>();
  const request = useRef<symbol>();

  useEffect(() => {
    setResult(undefined);
    setManualText(undefined);
    return () => {
      request.current = undefined;
      window.clearTimeout(timer.current);
    };
  }, [text]);

  async function copy() {
    const id = Symbol();
    request.current = id;
    const value = typeof text === "function" ? text() : text;
    let copied = false;
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(value);
        copied = true;
      }
    } catch {
      // A permissions denial needs the same fallback as an unavailable clipboard.
    }
    if (id !== request.current) return;
    // Badges and filtered compiler output don't display the full copy value.
    if (!copied && !selectText(target?.current, value)) setManualText(value);
    setResult(copied ? "copied" : "manual");
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setResult(undefined), 2000);
  }

  const shortcut = /Mac|iPhone|iPad|iPod/.test(navigator.platform) ? "⌘C" : "Ctrl+C";
  return <>
    <button type="button" {...props} onClick={() => void copy()}>
      {result === "copied" ? "Copied" : label}
    </button>
    <span role="status" aria-live="polite" className={result === "manual" ? "text-xs" : "sr-only"}>
      {result === "copied" ? "Copied" : result === "manual" ? `Couldn't copy. Press ${shortcut} to copy the selected text.` : ""}
    </span>
    {manualText !== undefined && <textarea readOnly autoFocus rows={1} aria-label="Text to copy"
      className="min-w-0 max-w-full rounded border border-[var(--pl-line)] bg-[var(--pl-surface-0)] p-1 font-mono text-xs"
      value={manualText} onFocus={event => event.currentTarget.select()} onBlur={() => setManualText(undefined)} />}
  </>;
}
