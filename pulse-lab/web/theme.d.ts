// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export type Theme = "nvidia" | "nvidia-light" | "nvidia-retro";

export function readTheme(): Theme | null;
export function saveTheme(theme: Theme): void;
export function readWorkbenchTheme(): "dark" | "light";
export function saveWorkbenchTheme(appearance: "dark" | "light"): Theme;
