// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export const compilerWrapColumn = 81;

export const compilerWordWrap = {
  wordWrap: "bounded",
  wordWrapColumn: compilerWrapColumn,
  wrappingIndent: "same",
} as const;
