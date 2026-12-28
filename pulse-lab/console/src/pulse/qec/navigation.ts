// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export function showQecOverview(search: URLSearchParams) {
  return search.get("overview") === "1" || (!search.has("run") && !search.has("point"));
}
