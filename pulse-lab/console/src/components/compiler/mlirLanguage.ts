// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type * as Monaco from "monaco-editor";
import { registerPulseEditorTheme } from "../../pulse/monacoTheme";

export function configurePulseEditor(monaco: typeof Monaco) {
  registerPulseEditorTheme(monaco);
  if (monaco.languages.getLanguages().some((language) => language.id === "mlir")) return;
  monaco.languages.register({ id: "mlir", extensions: [".mlir"] });
  monaco.languages.setMonarchTokensProvider("mlir", {
    tokenizer: {
      root: [
        [/\/\/.*$/, "comment"],
        [/"([^"\\]|\\.)*"/, "string"],
        [/[!#][\w.$-]+/, "type"],
        [/[%@^][\w.$-]+/, "variable"],
        [/\b(?:module|return|attributes|loc)\b/, "keyword"],
        [/\b\w+(?:\.\w+)+\b/, "keyword"],
        [/[+-]?\b(?:0x[\da-fA-F]+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b/, "number"],
        [/[{}()[\]]/, "@brackets"],
      ],
    },
  });
}

export const monacoLanguage = (path: string) => {
  const extension = path.split(".").pop()?.toLowerCase();
  switch (extension) {
    case "py": return "python";
    case "rs": return "rust";
    case "mlir": return "mlir";
    case "json": return "json";
    case "c": case "cpp": case "cc": case "h": case "hpp": return "cpp";
    case "sh": return "shell";
    case "js": return "javascript";
    case "ts": return "typescript";
    default: return "plaintext";
  }
};
