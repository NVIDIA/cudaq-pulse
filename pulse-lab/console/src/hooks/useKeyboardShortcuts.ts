import { useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { NAV_TABS, workspaceRecipeSearch } from "../config/navigation";
import { useExperimentStore } from "../stores/experimentStore";

/** Navigate among the console tabs when focus is outside an editor or form control. */
export function useKeyboardShortcuts() {
  const navigate = useNavigate();
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      if (!(event.target instanceof HTMLElement) ||
        event.target.closest("input, textarea, select, [contenteditable='true'], [role='textbox']")) return;
      const index = /^Digit([1-9])$/.exec(event.code);
      const tab = index && NAV_TABS[Number(index[1]) - 1];
      if (!tab) return;
      event.preventDefault();
      const { workspaceRecipe, compilerExperiment } = useExperimentStore.getState();
      navigate({ pathname: tab.to, search: workspaceRecipeSearch(tab.to, workspaceRecipe, compilerExperiment?.path) });
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [navigate]);
}
