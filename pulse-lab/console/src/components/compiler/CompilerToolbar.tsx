import { Link } from "react-router-dom";
import type { RecipeItem } from "./pulseCompiler";

type ToolbarProps = {
  onCompile: () => void;
  onCancel: () => void;
  canCompile: boolean;
  isCompiling: boolean;
  canCancel: boolean;
  autoCompile: boolean;
  setAutoCompile: (on: boolean) => void;
  recipe: string;
  point: number;
  points: number;
  onPoint: (index: number) => void;
  dirty: boolean;
  requiresSave: boolean;
};

const CompilerToolbar = ({
  onCompile, onCancel, canCompile, isCompiling, canCancel, autoCompile, setAutoCompile,
  recipe, point, points, onPoint, dirty, requiresSave,
}: ToolbarProps) => {
  return (
    <div role="group" aria-label="Compile controls"
      className="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-[var(--pl-line)] bg-[var(--pl-surface-1)] px-3 py-1.5">
      <button type="button" onClick={onCompile} disabled={!canCompile || isCompiling}
        title="Compile (Ctrl or Command + Enter)" aria-keyshortcuts="Control+Enter Meta+Enter"
        data-command="compile" data-command-label="Compile the current experiment" data-command-shortcut="⌘ ↵"
        className="pl-button pl-button--sm pl-button--primary">
        {isCompiling ? "Compiling" : "Compile"}
      </button>
      {isCompiling && <button type="button" disabled={!canCancel} onClick={onCancel} className="pl-button pl-button--sm">Cancel</button>}
      <label className="flex cursor-pointer items-center gap-1.5 text-xs text-[var(--muted)] hover:text-[var(--text)]">
        <input type="checkbox" aria-label="Auto compile" checked={autoCompile} disabled={!canCompile} onChange={(e) => setAutoCompile(e.target.checked)}
          className="h-3.5 w-3.5 rounded border-[var(--border)] accent-[var(--accent)]" />
        Auto
      </label>
      {recipe && points > 1 && (
        <label className="flex items-center gap-1.5 text-xs font-medium text-[var(--muted)]">
          Point
          <input type="number" min={1} max={points} value={point + 1}
            onChange={(event) => {
              const value = event.currentTarget.valueAsNumber;
              if (Number.isSafeInteger(value) && value >= 1 && value <= points) onPoint(value - 1);
            }}
            className="w-16 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-xs text-[var(--text)]" />
        </label>
      )}
      {recipe && dirty && <span role="status" className="text-xs text-[var(--muted)]">
        {requiresSave ? "Save the working source to compile and run it." : "Save this draft to run your changes."}
      </span>}
    </div>
  );
};
export default CompilerToolbar;

export function CompilerExperimentActions({ recipe, recipes, onRecipe, onNew, onEdit, ready }: {
  recipe?: string; recipes: RecipeItem[]; onRecipe: (path: string) => void;
  onNew: () => void; onEdit: () => void; ready: boolean;
}) {
  return <div className="space-y-2">
    {recipes.length > 1 && <label className="grid min-w-0 gap-1 text-[var(--pl-fg-muted)]">
      Experiment for this file
      <select value={recipe ?? ""} onChange={event => onRecipe(event.target.value)}
        className="min-w-0 rounded border border-[var(--pl-line-input)] bg-[var(--pl-surface-1)] px-2 py-1.5 text-[var(--pl-fg)]">
        <option value="" disabled>Choose an experiment</option>
        {recipes.map(item => <option key={item.path} value={item.path}>{item.name}</option>)}
      </select>
    </label>}
    <div className="flex flex-wrap gap-1">
      {recipe
        ? <button type="button" className="pl-button pl-button--sm" onClick={onEdit} data-command="edit-experiment">Edit experiment</button>
        : <button type="button" className="pl-button pl-button--sm" onClick={onNew} data-command="new-experiment">New experiment</button>}
      {recipe && ready && <Link className="pl-button pl-button--sm"
        to={{ pathname: "/run", search: new URLSearchParams({ recipe }).toString() }}>Open in Run</Link>}
      {recipe && <button type="button" className="pl-button pl-button--sm pl-button--quiet" onClick={onNew} data-command="new-experiment">New experiment</button>}
    </div>
  </div>;
}
