// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export const browserRuntime = import.meta.env.VITE_PULSE_RUNTIME === "browser";

export function labRoot() {
  return browserRuntime ? new URL(import.meta.env.BASE_URL, window.location.href).pathname : "/";
}
