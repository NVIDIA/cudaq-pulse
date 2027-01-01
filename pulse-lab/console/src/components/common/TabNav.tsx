import type { ReactNode } from "react";
import { NavLink, useLocation } from "react-router-dom";
import { NAV_TABS, workspaceRecipeSearch } from "../../config/navigation";
import { Icon } from "../../design/icons";
import { useExperimentStore } from "../../stores/experimentStore";

/**
 * Primary navigation. A labelled icon rail at tablet widths and up; a bottom tab bar on phones.
 * The digit shortcuts 1–5 follow the same order.
 *
 * @returns The main navigation rail.
 */
const TabNav = ({ utilities }: { utilities?: ReactNode }) => {
  const location = useLocation();
  const recipe = useExperimentStore(state => state.workspaceRecipe);
  const compilerRecipe = useExperimentStore(state => state.compilerExperiment?.path);
  return <nav aria-label="Main navigation" className="pl-rail">
    <ul className="pl-rail__tabs">
      {NAV_TABS.map((tab, index) => <li key={tab.to}>
        <NavLink
          to={{ pathname: tab.to, search: workspaceRecipeSearch(tab.to, recipe, compilerRecipe, location) }}
          className={({ isActive }) => `pl-rail__tab${isActive ? " is-active" : ""}`}
          title={`${tab.hint} · ${index + 1}`}
          end={tab.to === "/"}>
          <span className="pl-rail__icon"><Icon name={tab.icon} size={20} /></span>
          <span className="pl-rail__label">{tab.label}</span>
        </NavLink>
      </li>)}
    </ul>
    {utilities && <div className="pl-rail__utilities">{utilities}</div>}
  </nav>;
};

export default TabNav;
