// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef, useState, type FormEvent } from "react";
import Panel from "../components/common/Panel";
import { rpc } from "./rpc";

type Chat = {
  phase: "connecting" | "sign_in" | "ready" | "disconnected";
  busy: boolean;
  sign_in_url: string | null;
  error: string | null;
  draft: { tool: string; summary?: string; path?: string } | null;
  messages: Array<{ id: string; role: "user" | "assistant"; text: string }>;
  proposals: Array<{ id: string; summary: string }>;
};

const muted = "text-xs text-[var(--pl-fg-muted)]";
const errorText = (error: unknown) => error instanceof Error ? error.message : String(error);

function closeChat(id: string) {
  void rpc("assistant_chat_close", { id }).catch(() => {});
}

export default function CodexChat({ recipe, run, point, onReview }: {
  recipe: string; run?: string; point?: number; onReview: (id: string) => void;
}) {
  const [id, setId] = useState<string>();
  const [state, setState] = useState<Chat>();
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [acting, setActing] = useState(false);
  const current = useRef<string>();
  const request = useRef(0);
  const pending = useRef(false);
  const latest = useRef<HTMLDivElement>(null);
  const active = state?.busy || state?.phase === "sign_in" && Boolean(state.sign_in_url);

  useEffect(() => () => {
    request.current++;
    if (current.current) closeChat(current.current);
    current.current = undefined;
  }, []);

  useEffect(() => {
    if (!id || !active) return;
    let open = true;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      if (!pending.current) {
        const generation = request.current;
        try {
          const next = await rpc<Chat>("assistant_chat_status", { id });
          if (open && generation === request.current) setState(next);
        } catch (reason) {
          if (open) setError(errorText(reason));
          return;
        }
      }
      if (open) timer = setTimeout(() => void poll(), 500);
    }
    timer = setTimeout(() => void poll(), 500);
    return () => { open = false; clearTimeout(timer); };
  }, [id, active]);

  const lastText = state?.messages[state.messages.length - 1]?.text;
  useEffect(() => {
    if (latest.current) latest.current.scrollTop = latest.current.scrollHeight;
  }, [lastText]);

  async function act(action: (generation: number) => Promise<void>) {
    if (pending.current) return;
    pending.current = true;
    const generation = ++request.current;
    setActing(true);
    setError("");
    try { await action(generation); }
    catch (reason) { if (generation === request.current) setError(errorText(reason)); }
    finally {
      pending.current = false;
      if (generation === request.current) setActing(false);
    }
  }

  function connect() {
    void act(async generation => {
      const opened = await rpc<Chat & { id: string }>("assistant_chat_open", { recipe, run, point });
      if (generation !== request.current) {
        closeChat(opened.id);
        return;
      }
      current.current = opened.id;
      setId(opened.id);
      setState(opened);
    });
  }

  function disconnect() {
    if (id) closeChat(id);
    request.current++;
    current.current = undefined;
    setId(undefined);
    setState(undefined);
    setActing(false);
    setError("");
  }

  function change(method: string, params: Record<string, unknown> = {}, clear = false) {
    if (!id) return;
    void act(async generation => {
      const next = await rpc<Chat>(method, { id, ...params });
      if (generation === request.current) {
        setState(next);
        if (clear) setMessage("");
      }
    });
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    if (message.trim() && !active) change("assistant_chat_send", { message }, true);
  }

  return <Panel title="Codex chat" actions={id && <button type="button" className="pl-button" onClick={disconnect}>Disconnect</button>}>
    <div className="min-w-0 space-y-3">
      <p className={muted}>Sign-in and usage are managed by OpenAI. Chat sends the selected experiment and linked run data to your ChatGPT account.</p>
      {!id && <button type="button" className="pl-button" onClick={connect} disabled={acting || !recipe}>
        {acting ? "Connecting…" : "Connect Codex"}
      </button>}
      {state?.phase === "sign_in" && (state.sign_in_url
        ? <a className="pl-button" href={state.sign_in_url} target="_blank" rel="noreferrer">Continue to OpenAI</a>
        : <button type="button" className="pl-button" disabled={acting} onClick={() => change("assistant_chat_login")}>Sign in with ChatGPT</button>)}
      {state?.phase === "connecting" && <p className={muted} role="status">Connecting to Codex…</p>}
      {state?.phase === "disconnected" && <p className={muted}>Codex disconnected. Disconnect this chat and reconnect to continue.</p>}
      {(error || state?.error) && <p role="alert" className="break-words text-xs text-[var(--pl-danger-fg)]">{error || state?.error}</p>}
      {!!state?.messages.length && <div ref={latest} className="max-h-72 space-y-2 overflow-y-auto" role="log" aria-label="Codex conversation">
        {state.messages.map(entry => <div key={entry.id} className="rounded border border-[var(--pl-line)] p-2 text-xs">
          <span className="font-semibold">{entry.role === "user" ? "You" : "Codex"}</span>
          <p className="mt-1 whitespace-pre-wrap break-words">{entry.text}</p>
        </div>)}
      </div>}
      {state?.draft && <div className="space-y-2 rounded border border-[var(--pl-line)] p-2 text-xs">
        <p className="font-semibold">Codex requests permission to prepare a draft</p>
        {state.draft.summary && <p className="break-words">{state.draft.summary}</p>}
        {state.draft.path && <p className={`${muted} break-all`}>{state.draft.path}</p>}
        <div className="flex flex-wrap gap-2">
          <button type="button" className="pl-button" disabled={acting} onClick={() => change("assistant_chat_decide", { approve: true })}>Prepare draft</button>
          <button type="button" className="pl-button" disabled={acting} onClick={() => change("assistant_chat_decide", { approve: false })}>Dismiss draft</button>
        </div>
      </div>}
      {state?.proposals.map(proposal => <div key={proposal.id} className="flex flex-wrap items-center gap-2 text-xs">
        <p className="min-w-0 break-words">{proposal.summary}</p>
        <button type="button" className="pl-button" onClick={() => onReview(proposal.id)}>Review Codex proposal</button>
      </div>)}
      {state?.phase === "ready" && <form className="space-y-2" onSubmit={submit}>
        <label className={`block ${muted}`}>Message Codex
          <textarea className="w-full rounded border border-[var(--pl-line)] bg-[var(--pl-surface-1)] p-2 text-xs"
            rows={3} value={message} maxLength={4000} onChange={event => setMessage(event.target.value)} />
        </label>
        <div className="flex flex-wrap gap-2">
          <button className="pl-button" disabled={acting || Boolean(active) || !message.trim()}>Send message</button>
          {state.busy && <button type="button" className="pl-button" disabled={acting} onClick={() => change("assistant_chat_interrupt")}>Stop response</button>}
        </div>
      </form>}
    </div>
  </Panel>;
}
