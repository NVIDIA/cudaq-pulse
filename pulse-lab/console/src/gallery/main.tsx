// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Development only: `npm run dev` serves this page at /console/gallery.html. Builds leave it out.
import React from "react";
import ReactDOM from "react-dom/client";
import "../index.css";
import "./gallery.css";
import Gallery from "./Gallery";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <Gallery />
  </React.StrictMode>
);
