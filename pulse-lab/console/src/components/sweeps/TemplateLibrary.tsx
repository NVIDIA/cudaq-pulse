import { useMemo, useState } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { useSweepStore, type SweepTemplate } from "../../stores/sweepStore";
import { useExperimentStore, type ArchitectureType } from "../../stores/experimentStore";
import { ALL_TEMPLATES, ESSENTIAL_TEMPLATES } from "../../config/sweepTemplates";

function matchesArchitecture(template: SweepTemplate, current: ArchitectureType): boolean {
  const arch = template.architecture;
  if (!arch || arch === "generic") return true;
  if (Array.isArray(arch)) return arch.includes(current);
  return arch === current;
}

const TemplateLibrary = () => {
  const activeTemplate = useSweepStore((state) => state.activeTemplate);
  const applyTemplate = useSweepStore((state) => state.applyTemplate);
  const architecture = useExperimentStore((state) => state.architecture);
  const [showAll, setShowAll] = useState<boolean>(false);

  const templates = showAll ? ALL_TEMPLATES : ESSENTIAL_TEMPLATES;

  const { specific, generic } = useMemo(() => {
    const s: SweepTemplate[] = [];
    const g: SweepTemplate[] = [];
    for (const t of templates) {
      if (!matchesArchitecture(t, architecture)) continue;
      if (!t.architecture || t.architecture === "generic") g.push(t);
      else s.push(t);
    }
    return { specific: s, generic: g };
  }, [architecture, templates]);

  const renderCard = (template: SweepTemplate) => (
    <button
      key={template.name}
      onClick={() => applyTemplate(template)}
      className={`rounded-md border px-3 py-2 text-left transition-all ${
        activeTemplate?.name === template.name
          ? "border-[var(--accent)] bg-[var(--accent)]/10 shadow-lg"
          : "border-[var(--border)] hover:border-[var(--accent)]/60 hover:bg-[var(--accent)]/5"
      }`}
    >
      <div className="flex items-center justify-between">
        <div className="text-sm font-semibold text-[var(--text)]">
          {template.name}
        </div>
        <span
          className={`text-[10px] px-2 py-0.5 rounded-full border ${
            template.tags?.includes("qec")
              ? "border-amber-400 text-amber-400"
              : "border-[var(--border)] text-[var(--muted)]"
          }`}
        >
          {template.tags?.includes("qec") ? "QEC" : "Cal"}
        </span>
      </div>
      <div className="text-[var(--muted)]">{template.description}</div>
      <div className="mt-1 grid grid-cols-2 gap-1 text-[10px]">
        <div>
          Sweep: <span className="text-[var(--text)]">{template.sweep}</span>
        </div>
        <div>
          Fit: <span className="text-[var(--text)]">{template.fit}</span>
        </div>
      </div>
      <div className="mt-1 text-[10px]">
        {template.tags?.map((tag) => (
          <span
            key={tag}
            className="mr-1 rounded-full border border-[var(--border)] px-2 py-0.5"
          >
            {tag}
          </span>
        ))}
      </div>
    </button>
  );

  return (
    <Panel title="Experiment Templates" actions={<LearnButton topic="rabi_oscillation" />}>
      <button
        onClick={() => setShowAll((v) => !v)}
        className="text-xs text-[var(--muted)] hover:text-[var(--text)] cursor-pointer"
      >
        {showAll ? "Show essential only \u2190" : "Show all templates \u2192"}
      </button>
      {specific.length > 0 && (
        <>
          <div className="text-[10px] uppercase tracking-wider text-[var(--muted)] mb-1">
            {architecture} templates
          </div>
          <div className="grid gap-2 text-xs text-[var(--muted)] md:grid-cols-2 mb-4">
            {specific.map(renderCard)}
          </div>
        </>
      )}
      {generic.length > 0 && (
        <>
          <div className="text-[10px] uppercase tracking-wider text-[var(--muted)] mb-1">
            General
          </div>
          <div className="grid gap-2 text-xs text-[var(--muted)] md:grid-cols-2">
            {generic.map(renderCard)}
          </div>
        </>
      )}
      {activeTemplate && (
        <div className="mt-3 text-[10px] text-[var(--muted)]">
          Template loaded: <span className="text-[var(--accent)]">{activeTemplate.name}</span>
        </div>
      )}
    </Panel>
  );
};

export default TemplateLibrary;
