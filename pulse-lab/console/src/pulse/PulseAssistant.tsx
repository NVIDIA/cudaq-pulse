// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState, type FormEvent, type MouseEvent } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import Panel from "../components/common/Panel";
import CodexChat from "./CodexChat";
import { rpc } from "./rpc";
import { browserRuntime } from "./runtimeMode";

type Recipe = { path: string; name: string; kind?: string };
type Proposal = {
  id: string;
  path: string;
  experiment_path?: string;
  state: string;
  summary: string;
  diff: string;
  recipe?: { backend?: string };
  visual_program?: unknown;
  applied_revision?: string;
  preflight?: { point_count?: number; backend?: string; target?: string; check?: string };
};
type SavedProposal = Pick<Proposal, "id" | "path" | "state" | "summary">;

const input = "w-full rounded-md border border-[var(--border)] bg-[var(--bg)] p-2 text-xs";
const button = "rounded-md border border-[var(--border)] px-3 py-2 text-xs font-semibold hover:border-[var(--accent)] disabled:opacity-50";
const primaryButton = button + " bg-[var(--accent)] text-[var(--on-accent,#101600)]";

function ProposalDiff({ diff }: { diff: string }) {
  return <pre aria-label="Change diff" className="my-3 max-h-64 overflow-auto rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1.5 text-[11px]">
    {diff.trimEnd().split("\n").map((line, index) => (
      <span key={index} className={line.startsWith("@@") || line.startsWith("+++ ") || line.startsWith("--- ")
        ? "text-[var(--muted)]" : line.startsWith("+") ? "text-[var(--accent-text,var(--accent))]" : line.startsWith("-") ? "text-[var(--danger)]" : ""}>
        {line}{"\n"}
      </span>
    ))}
  </pre>;
}

export default function PulseAssistant({ defaultRecipe, requestedProposal, onApplied, onNavigate }: {
  defaultRecipe?: string;
  requestedProposal?: string;
  onApplied: () => void;
  onNavigate: () => void;
}) {
  const location = useLocation();
  const navigate = useNavigate();
  const [recipes, setRecipes] = useState<Recipe[]>([]);
  const [recipe, setRecipe] = useState(defaultRecipe ?? "");
  const [mode, setMode] = useState<"proposal" | "codex">("proposal");
  const [recordedRecipe, setRecordedRecipe] = useState<{ id: string; path?: string }>();
  const [prompt, setPrompt] = useState("");
  const [externalId, setExternalId] = useState("");
  const [proposal, setProposal] = useState<Proposal>();
  const [savedProposals, setSavedProposals] = useState<SavedProposal[]>([]);
  const [listRevision, refreshList] = useState(0);
  const [reviewedLink, setReviewedLink] = useState<string>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const params = new URLSearchParams(location.search);
  const run = params.get("run");
  const point = params.get("point");
  const routeRecipe = params.get("recipe");
  const chatRun = run && recordedRecipe?.id === run && recordedRecipe.path === recipe ? run : undefined;
  const chatPoint = chatRun && point && /^\d+$/.test(point) && Number.isSafeInteger(Number(point)) ? Number(point) : undefined;
  const loadingProposal = Boolean(requestedProposal && reviewedLink !== requestedProposal);
  const isVisual = recipes.find(entry => entry.path === recipe)?.kind === "visual";
  const sweepExample = "Set detuning from -5 to 5 with 7 points";
  const pulseExample = "Set operation pulse amplitude to 0.12";

  useEffect(() => {
    let active = true;
    async function load() {
      try {
        const available = await rpc<Recipe[]>("list_recipes");
        const recorded = run ? await rpc<{ recipe_path?: string }>("get_run", { id: run }).catch(() => null) : null;
        if (active) {
          setRecipes(available);
          setRecordedRecipe(run ? { id: run, path: recorded?.recipe_path } : undefined);
          const preferred = routeRecipe ?? recorded?.recipe_path ?? defaultRecipe;
          setRecipe(path => available.find(entry => entry.path === preferred)?.path ??
            available.find(entry => entry.path === path)?.path ?? available[0]?.path ?? "");
        }
      } catch (cause) {
        if (active) setError(cause instanceof Error ? cause.message : String(cause));
      }
    }
    void load();
    return () => { active = false; };
  }, [defaultRecipe, routeRecipe, run]);

  useEffect(() => {
    let active = true;
    rpc<SavedProposal[]>("agent_list").then(items => {
      if (active) setSavedProposals(items);
    }).catch(cause => {
      if (active) setError(cause instanceof Error ? cause.message : String(cause));
    });
    return () => { active = false; };
  }, [listRevision]);

  useEffect(() => {
    if (!requestedProposal || requestedProposal === reviewedLink) return;
    let active = true;
    setProposal(undefined);
    setError("");
    rpc<Proposal>("agent_status", { id: requestedProposal }).then(result => {
      if (active) setProposal(result);
    }).catch(cause => {
      if (active) setError(cause instanceof Error ? cause.message : String(cause));
    }).finally(() => {
      if (active) setReviewedLink(requestedProposal);
    });
    return () => { active = false; };
  }, [requestedProposal, reviewedLink]);

  async function act(action: () => Promise<void>) {
    if (busy || loadingProposal) return;
    setBusy(true);
    setError("");
    try { await action(); }
    catch (cause) { setError(cause instanceof Error ? cause.message : String(cause)); }
    finally { setBusy(false); }
  }

  function proposalLink(id: string) {
    const query = new URLSearchParams(location.search);
    query.set("proposal", id);
    return { pathname: location.pathname, search: query.toString(), hash: location.hash };
  }

  function openProposal(current: Proposal) {
    setProposal(current);
    setReviewedLink(current.id);
    navigate(proposalLink(current.id), { replace: true });
  }

  function propose(event: FormEvent) {
    event.preventDefault();
    if (mode !== "proposal") return;
    void act(async () => {
      setProposal(undefined);
      const current = await rpc<{ revision: string }>("read_recipe", { path: recipe });
      const recorded = run && point !== null ? await rpc<{ recipe_path?: string }>("get_run", { id: run }) : null;
      const context = recorded?.recipe_path === recipe && point !== null && /^\d+$/.test(point)
        ? { run_id: run, point_index: Number(point) }
        : {};
      const result = await rpc<Proposal>("agent_propose", { path: recipe, revision: current.revision, prompt, ...context });
      openProposal(result);
      refreshList(revision => revision + 1);
    });
  }

  function apply(current: Proposal) {
    void act(async () => {
      const saved = await rpc<{ revision: string }>("agent_apply", { id: current.id });
      setProposal({ ...current, state: "applied", applied_revision: saved.revision });
      refreshList(revision => revision + 1);
      onApplied();
    });
  }

  function simulate(current: Proposal) {
    if (!current.applied_revision) return;
    void act(async () => {
      const result = browserRuntime
        ? await rpc<{ id: string }>("agent_simulate", { id: current.id })
        : await rpc<{ id: string }>("submit", { path: current.path, revision: current.applied_revision, action: "run" });
      onNavigate();
      navigate({ pathname: "/run", search: new URLSearchParams({ recipe: current.experiment_path ?? current.path, run: result.id }).toString() });
    });
  }

  const checkpoint = proposal?.preflight;
  const backend = checkpoint?.backend ?? proposal?.recipe?.backend ?? "simulator";
  const canSimulate = proposal?.state === "applied" && Boolean(proposal.recipe || (browserRuntime && proposal.visual_program));

  function followLink(event: MouseEvent<HTMLAnchorElement>) {
    if (!event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) onNavigate();
  }

  return (
    <div className="space-y-3">
      {!browserRuntime && <div role="group" aria-label="Assistant mode" className="flex flex-wrap gap-2">
        <button type="button" className="pl-button" aria-pressed={mode === "proposal"} onClick={() => setMode("proposal")}>Sweep proposal</button>
        <button type="button" className="pl-button" aria-pressed={mode === "codex"} onClick={() => setMode("codex")}>Codex chat</button>
      </div>}
      <Panel title="Experiment">
        <form className="space-y-2" onSubmit={propose}>
          <label className="block text-xs text-[var(--muted)]">Experiment
            <select className={input} value={recipe} onChange={event => setRecipe(event.target.value)} disabled={!recipes.length || busy}>
              {recipes.map(item => <option key={item.path} value={item.path}>{item.name}</option>)}
            </select>
          </label>
          {mode === "proposal" && <><label className="block text-xs text-[var(--muted)]">{browserRuntime ? "Describe a change" : "Propose a sweep change"}
            <textarea className={input} rows={3} maxLength={4000} required value={prompt}
              onChange={event => setPrompt(event.target.value)} placeholder={browserRuntime && isVisual ? pulseExample : sweepExample} />
          </label>
          {browserRuntime && <details className="text-xs text-[var(--muted)]">
            <summary className="cursor-pointer">Supported commands</summary>
            <ul className="mt-2 space-y-2 pl-3">
              <li>Set a numeric sweep range and point count. <button type="button" className="text-[var(--accent)] underline" onClick={() => setPrompt(sweepExample)}>Use sweep example</button></li>
              <li>Narrow a sweep around a selected result point or the current midpoint.</li>
              {isVisual && <li>Edit a square or Gaussian pulse amplitude or duration using its operation ID. <button type="button" className="text-[var(--accent)] underline" onClick={() => setPrompt(pulseExample)}>Use pulse example</button></li>}
            </ul>
          </details>}
          <button className={browserRuntime ? primaryButton : button} disabled={!recipe || busy || loadingProposal}>Prepare proposal</button></>}
        </form>
      </Panel>
      {!browserRuntime && mode === "codex" && <CodexChat key={JSON.stringify([recipe, chatRun, chatPoint])}
        recipe={recipe} run={chatRun} point={chatPoint} onReview={id => {
          refreshList(revision => revision + 1);
          navigate(proposalLink(id), { replace: true });
        }} />}
      {error && <p className="text-xs text-rose-400" role="alert">{error}</p>}
      {loadingProposal && <p role="status" className="text-xs text-[var(--muted)]">Loading proposal…</p>}
      {proposal && !loadingProposal && (
        <Panel title="Review proposal">
          <p className="break-words text-xs">{proposal.summary}</p>
          <p className="mt-1 break-words text-[11px] text-[var(--muted)]">
            {[proposal.path, checkpoint?.target, checkpoint?.backend, checkpoint?.check,
              checkpoint?.point_count !== undefined ? `${checkpoint.point_count} points` : null].filter(Boolean).join(" · ")}
          </p>
          <p className="mt-1 break-all text-[11px] text-[var(--muted)]">
            Proposal ID <code>{proposal.id}</code>
          </p>
          <ProposalDiff diff={proposal.diff} />
          {proposal.state === "applied" && <p role="status" className="mb-2 text-xs text-[var(--accent)]">Proposal applied</p>}
          <div className="flex flex-wrap items-center gap-2">
            {proposal.state === "prepared" && <button type="button" className={browserRuntime ? primaryButton : button} disabled={busy}
              onClick={() => apply(proposal)}>Apply reviewed change</button>}
            {canSimulate && backend === "simulator" && proposal.applied_revision && (
              <button type="button" className={browserRuntime ? primaryButton : button} disabled={busy} onClick={() => simulate(proposal)}>
                {browserRuntime && proposal.visual_program ? "Simulate updated program" : "Simulate updated recipe"}
              </button>
            )}
            {canSimulate && backend.startsWith("hardware:") && (
              <Link className={button} onClick={followLink} to={{
                pathname: "/run", search: new URLSearchParams({ recipe: proposal.path }).toString(), hash: "run",
              }}>Open hardware run review</Link>
            )}
            {proposal.recipe ? (
              <Link className={button} onClick={followLink} to={{
                pathname: "/calibration", search: new URLSearchParams({ recipe: proposal.path }).toString(), hash: "builder",
              }}>Open sweep builder</Link>
            ) : (
              <Link className={button} onClick={followLink} to={{
                pathname: "/", search: new URLSearchParams({ source: proposal.path }).toString(),
              }}>{proposal.visual_program ? "Open visual program" : "Open source"}</Link>
            )}
          </div>
        </Panel>
      )}
      <details className="rounded-md border border-[var(--border)] p-2 text-xs"
        onToggle={event => { if (event.currentTarget.open) refreshList(revision => revision + 1); }}>
        <summary className="cursor-pointer">Saved proposals</summary>
        {savedProposals.length ? <ul className="mt-2 divide-y divide-[var(--border)]">
          {savedProposals.map(item => <li key={item.id}>
            <Link className="flex items-start justify-between gap-2 py-2 hover:text-[var(--accent)]" to={proposalLink(item.id)}>
              <span className="min-w-0 break-words">
                {item.summary}
                <span className="block text-[var(--muted)]">{item.path}</span>
                <code className="break-all text-[var(--muted)]">{item.id}</code>
              </span>
              <span className="shrink-0 text-[var(--muted)]">{item.state === "applied" ? "Applied" : "Prepared"}</span>
            </Link>
          </li>)}
        </ul> : <p className="mt-2 text-[var(--muted)]">Prepared changes appear here.</p>}
      </details>
      {!browserRuntime && <details className="rounded-md border border-[var(--border)] p-2 text-xs">
        <summary>Review an MCP proposal</summary>
        <form className="mt-2 flex flex-wrap gap-2" onSubmit={event => {
          event.preventDefault();
          void act(async () => openProposal(await rpc<Proposal>("agent_status", { id: externalId.trim() })));
        }}>
          <input className={input} aria-label="MCP proposal ID" value={externalId} required pattern="[a-f0-9]{32}"
            onChange={event => setExternalId(event.target.value)} />
          <button className={button} disabled={busy || loadingProposal}>Open proposal</button>
        </form>
      </details>}
    </div>
  );
}
