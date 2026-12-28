// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import Panel from "../../components/common/Panel";
import { rpc } from "../rpc";

const extension = (name: string) => name === "scheduled_mlir" ? "mlir" : "json";

export default function BrowserArtifact() {
  const [search] = useSearchParams();
  const id = search.get("id") ?? "";
  const name = search.get("name") ?? "";
  const index = search.get("index");
  const [url, setUrl] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    let object = "";
    setUrl("");
    setError("");
    void rpc<{ text: string }>("read_artifact", { id, name, ...(index === null ? {} : { index: Number(index) }) })
      .then(artifact => {
        if (!active) return;
        object = URL.createObjectURL(new Blob([artifact.text], { type: "text/plain;charset=utf-8" }));
        setUrl(object);
      }, issue => { if (active) setError(issue instanceof Error ? issue.message : String(issue)); });
    return () => { active = false; if (object) URL.revokeObjectURL(object); };
  }, [id, name, index]);
  return <Panel title="Recorded artifact">
    <div className="space-y-3 text-sm">
      {error ? <p role="alert">{error}</p> : url
        ? <a href={url} download={`${name}.${extension(name)}`} className="block text-[var(--accent)] hover:underline">Download {name}</a>
        : <p role="status">Opening artifact…</p>}
      <Link to={`/run?${new URLSearchParams({ run: id })}`} className="block hover:underline">Back to recorded run</Link>
    </div>
  </Panel>;
}
