import { GLOSSARY_TERMS } from "../../config/glossaryTerms";
import { useExperimentStore } from "../../stores/experimentStore";

interface LearnButtonProps {
  topic: string;
  compact?: boolean;
}

const LearnButton = ({ topic, compact = false }: LearnButtonProps) => {
  const setLearnPanelTopic = useExperimentStore((s) => s.setLearnPanelTopic);
  const label = GLOSSARY_TERMS[topic] ?? topic;

  return (
    <button
      type="button"
      onClick={event => {
        event.currentTarget.focus({ preventScroll: true });
        setLearnPanelTopic(topic);
      }}
      className={compact ? "pl-button" : "pl-button min-h-[44px]"}
      aria-label={`Learn about ${label}`}
      aria-haspopup="dialog"
      data-learn-topic={topic}
    >
      {compact ? "Learn" : `Learn: ${label}`}
    </button>
  );
};

export default LearnButton;
