interface SectionHeaderProps {
  label: string;
  title: string;
  description?: string;
}

const SectionHeader = ({ label, title, description }: SectionHeaderProps) => {
  return (
    <div className="pl-section-head">
      <div className="pl-eyebrow">{label}</div>
      <div className="pl-section-title">{title}</div>
      {description && <div className="pl-section-head__description">{description}</div>}
    </div>
  );
};

export default SectionHeader;
