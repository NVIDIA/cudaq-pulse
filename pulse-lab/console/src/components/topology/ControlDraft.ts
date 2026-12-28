// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { createContext, createElement, useContext, useState, type Dispatch, type ReactNode, type SetStateAction } from "react";
import { blankComposition, defaultCompositionPath, type Composition } from "./controlComposition";

export type ControlDraft = {
  document: Composition;
  path: string;
  starterDismissed?: boolean;
  preset?: { path: string; contents: string };
  saved?: { path: string; revision: string; contents: string };
};

type EditorState = [ControlDraft, Dispatch<SetStateAction<ControlDraft>>];
const ControlDraftContext = createContext<EditorState | undefined>(undefined);
const newDraft = () => ({ document: blankComposition(), path: defaultCompositionPath });

export function ControlDraftProvider({ children }: { children: ReactNode }) {
  const draft = useState<ControlDraft>(newDraft);
  return createElement(ControlDraftContext.Provider, { value: draft }, children);
}

export function useControlDraft() {
  const workspace = useContext(ControlDraftContext);
  const local = useState<ControlDraft>(newDraft);
  return workspace ?? local;
}
