import { GLOSSARY_TERMS } from "../../config/glossaryTerms";
import { useExperimentStore } from "../../stores/experimentStore";

interface LearnButtonProps {
  topic: string;
}

const LearnButton = ({ topic }: LearnButtonProps) => {
  const setLearnPanelTopic = useExperimentStore((s) => s.setLearnPanelTopic);
  const label = GLOSSARY_TERMS[topic] ?? topic;

  return (
    <button
      type="button"
      onClick={() => setLearnPanelTopic(topic)}
      className="rounded-md border border-[var(--border)] bg-[var(--bg)] px-2 py-2.5 min-h-[44px] text-[10px] text-[var(--muted)] hover:text-[var(--accent)] hover:border-[var(--accent)]/40 transition cursor-pointer whitespace-nowrap"
      aria-label={`Learn about ${label}`}
    >
      Learn: {label}
    </button>
  );
};

export default LearnButton;
