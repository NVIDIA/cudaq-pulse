import InfoTooltip from "./InfoTooltip";
import { getGlossaryEntry } from "../../config/educationGlossary";

interface GlossaryTipProps {
  term: string;
}

const GlossaryTip = ({ term }: GlossaryTipProps) => {
  const entry = getGlossaryEntry(term);
  if (!entry) return null;
  return (
    <InfoTooltip term={entry.term}>
      <div>{entry.shortDefinition}</div>
      <div className="mt-2 text-[var(--muted)]">{entry.deepDefinition}</div>
    </InfoTooltip>
  );
};

export default GlossaryTip;
