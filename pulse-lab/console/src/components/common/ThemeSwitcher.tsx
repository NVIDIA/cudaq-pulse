import { useEffect } from "react";
import { useExperimentStore } from "../../stores/experimentStore";

const themes = [
  { id: "nvidia", label: "NVIDIA Dark", desc: "Modern dark" },
  { id: "nvidia-light", label: "NVIDIA Light", desc: "Presentation mode" },
  { id: "nvidia-retro", label: "NVIDIA Retro", desc: "Classic 90s Web" },
];

/**
 * Dropdown control for selecting the active UI theme.
 *
 * @returns Theme selection control.
 */
const ThemeSwitcher = () => {
  const theme = useExperimentStore((state) => state.theme);
  const setTheme = useExperimentStore((state) => state.setTheme);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  return (
    <select
      aria-label="Select theme"
      value={theme}
      onChange={(event) => setTheme(event.target.value as typeof theme)}
      className="rounded-md border border-[var(--border)] bg-[var(--panel)] px-3 py-1 text-xs"
    >
      {themes.map((item) => (
        <option key={item.id} value={item.id}>
          {item.label}
        </option>
      ))}
    </select>
  );
};

export default ThemeSwitcher;
