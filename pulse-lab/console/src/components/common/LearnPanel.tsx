import { getGlossaryEntry } from "../../config/educationGlossary";
import { useExperimentStore } from "../../stores/experimentStore";
import { renderToString } from "katex";
import ReactMarkdown from 'react-markdown';
import 'katex/dist/katex.min.css';

const SectionLabel = ({ children }: { children: React.ReactNode }) => (
  <div className="text-[10px] uppercase tracking-wide text-[var(--accent)] mt-5 mb-2 border-b border-[var(--border)] pb-1">
    {children}
  </div>
);

const LearnPanel = () => {
  const topic = useExperimentStore((s) => s.learnPanelTopic);
  const setTopic = useExperimentStore((s) => s.setLearnPanelTopic);

  if (!topic) return null;

  const entry = getGlossaryEntry(topic);
  if (!entry) {
    return (
      <div className="fixed top-0 right-0 z-40 h-full w-[420px] max-w-[90vw] bg-[var(--panel)] border-l border-[var(--border)] shadow-2xl flex flex-col">
        <div className="flex items-center justify-between px-4 py-3 border-b border-[var(--border)]">
          <span className="text-sm font-semibold text-[var(--text)]">Learn</span>
          <button onClick={() => setTopic(null)} className="text-[var(--muted)] hover:text-[var(--text)] text-lg leading-none px-1" aria-label="Close learn panel">&times;</button>
        </div>
        <div className="flex-1 p-4 text-sm text-[var(--muted)]">
          No entry found for &ldquo;{topic}&rdquo;.
        </div>
      </div>
    );
  }

  return (
    <div className="fixed top-0 right-0 z-40 h-full w-[420px] max-w-[90vw] bg-[var(--panel)] border-l border-[var(--border)] shadow-2xl flex flex-col">
      <div className="flex items-center justify-between px-4 py-3 border-b border-[var(--border)] bg-[var(--panel)]/80">
        <span className="text-sm font-bold text-[var(--text)]">Learn: {entry.term}</span>
        <button onClick={() => setTopic(null)} className="text-[var(--muted)] hover:text-[var(--text)] text-lg leading-none px-1" aria-label="Close learn panel">&times;</button>
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-1 text-xs leading-relaxed">
        <div className="text-sm font-semibold text-[var(--accent)]">{entry.shortDefinition}</div>

        <div className="mt-3 text-[var(--text)] prose prose-invert prose-sm max-w-none prose-p:my-1 prose-ul:my-1 prose-li:my-0.5">
          <ReactMarkdown>{entry.deepDefinition}</ReactMarkdown>
        </div>

        {entry.labContext && (
          <>
            <SectionLabel>Why This Matters in the Lab</SectionLabel>
            <div className="text-[var(--text)] prose prose-invert prose-sm max-w-none prose-p:my-1 prose-ul:my-1 prose-li:my-0.5">
              <ReactMarkdown>{entry.labContext}</ReactMarkdown>
            </div>
          </>
        )}

        {entry.keyEquations && entry.keyEquations.length > 0 && (
          <>
            <SectionLabel>Key Equations</SectionLabel>
            <div className="space-y-1.5 bg-[var(--bg)] rounded-md border border-[var(--border)] p-3">
              {entry.keyEquations.map((equation, i) => (
                <div key={i} className="text-[var(--accent)] overflow-x-auto overflow-y-hidden">
                  <div dangerouslySetInnerHTML={{ __html: renderToString(equation, {
                    displayMode: true, throwOnError: false, trust: false,
                  }) }} />
                </div>
              ))}
            </div>
          </>
        )}

        {entry.typicalValues && (
          <>
            <SectionLabel>Typical Values</SectionLabel>
            <div className="text-[var(--text)] prose prose-invert prose-sm max-w-none prose-p:my-1 prose-ul:my-1 prose-li:my-0.5">
              <ReactMarkdown>{entry.typicalValues}</ReactMarkdown>
            </div>
          </>
        )}

        {entry.commonPitfalls && (
          <>
            <SectionLabel>Common Pitfalls</SectionLabel>
            <div className="text-[var(--text)] bg-[var(--danger)]/5 border border-[var(--danger)]/20 rounded-md p-3 prose prose-invert prose-sm max-w-none prose-p:my-1 prose-ul:my-1 prose-li:my-0.5">
              <ReactMarkdown>{entry.commonPitfalls}</ReactMarkdown>
            </div>
          </>
        )}

        {entry.relatedConcepts.length > 0 && (
          <>
            <SectionLabel>Related Concepts</SectionLabel>
            <div className="flex flex-wrap gap-1.5">
              {entry.relatedConcepts.map((key) => {
                const related = getGlossaryEntry(key);
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setTopic(key)}
                    className="rounded-md border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-[10px] text-[var(--muted)] hover:text-[var(--accent)] hover:border-[var(--accent)]/40 transition"
                  >
                    {related?.term ?? key}
                  </button>
                );
              })}
            </div>
          </>
        )}

        {entry.references && entry.references.length > 0 && (
          <>
            <SectionLabel>References</SectionLabel>
            <div className="space-y-1.5">
              {entry.references.map((ref, i) => (
                <div key={i} className="text-[var(--muted)]">
                  {ref.url ? (
                    <a href={ref.url} target="_blank" rel="noopener noreferrer" className="hover:text-[var(--accent)] underline underline-offset-2">
                      {ref.label} ↗
                    </a>
                  ) : (
                    <span>{ref.label}</span>
                  )}
                </div>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
};

export default LearnPanel;
