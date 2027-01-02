import { lazy, Suspense, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type MouseEvent, type RefObject } from "react";
import { HashRouter, Navigate, Route, Routes, useLocation, useNavigate, useParams } from "react-router-dom";
import { ControlDraftProvider } from "./components/topology/ControlDraft";
import ThemeSwitcher from "./components/common/ThemeSwitcher";
import ErrorBoundary from "./components/common/ErrorBoundary";
import ErrorToast from "./components/common/ErrorToast";
import LayoutFrame from "./components/common/LayoutFrame";
import { scrollToSection } from "./components/common/SectionNav";
import { restoreSweepDrafts } from "./components/sweeps/sweepDrafts";
import ProjectEnvironment from "./pulse/ProjectEnvironment";
import StarterIqRecording, { StarterIqRecordingProvider } from "./pulse/StarterIqRecording";
import WorkspacePicker, { WorkspaceDialog } from "./pulse/WorkspacePicker";
import { rpc, scopedUrl, workspaceId } from "./pulse/rpc";
import { usePulseWorkspace, workspaceUrl } from "./pulse/Workspace";
import { browserRuntime } from "./pulse/runtimeMode";
import { sharedRunHash } from "./pulse/browser/portable";
import { starterExampleTitle } from "./pulse/starterExampleTitles";
import { useKeyboardShortcuts } from "./hooks/useKeyboardShortcuts";
import { useExperimentStore, type FontScale } from "./stores/experimentStore";
import { DEVICE_CATEGORIES, deviceCategorySearch, legacyQecLocation, NAV_TABS,
  SECTION_NAV, workspaceRecipeSearch } from "./config/navigation";
import CommandPalette, { ShortcutSheet, type PaletteItem } from "./design/CommandPalette";
import Toaster from "./design/Toaster";
import { Icon } from "./design/icons";
import { history, useHistory } from "./design/history";
import { useMotionPreference, type MotionPreference } from "./design/motion";
import type { TourContext, TourExit } from "./design/WorkspaceTour";

type SearchRecipe = { path: string; name: string; kind?: string; source?: string; target?: string };

const viewLoaders = {
  "/": () => import("./components/compiler/CompilerTab"),
  "/run": () => import("./pulse/RunWorkspace"),
  "/device": () => import("./pulse/DeviceWorkspace"),
  "/calibration": () => import("./pulse/CalibrationWorkspace"),
};
const RunWorkspace = lazy(viewLoaders["/run"]);
const DeviceWorkspace = lazy(viewLoaders["/device"]);
const CalibrationWorkspace = lazy(viewLoaders["/calibration"]);
const CompilerTab = lazy(viewLoaders["/"]);
const PulseAssistant = lazy(() => import("./pulse/PulseAssistant"));
const LearnPanel = lazy(() => import("./components/common/LearnPanel"));
const BrowserArtifact = lazy(() => import("./pulse/browser/Artifact"));
const BrowserShare = lazy(() => import("./pulse/browser/ShareExperiment"));
const WorkspaceTour = lazy(() => import("./design/WorkspaceTour"));
const tourPreference = "cudaq-pulse:workspace-tour:v1";
function shouldInviteToTour() {
  try { return !localStorage.getItem(tourPreference); }
  catch { return true; }
}
const deviceAnchors = new Set(["#device", "#target", "#topology", "#resources", "#control-composition", "#adapters"]);
const legacyRunAnchors = new Set(["#program", "#pulse-timeline", "#board", "#registers", "#instructions", "#schedule", "#readout"]);
const THEMES = [
  { id: "nvidia", label: "Dark" }, { id: "nvidia-light", label: "Light" }, { id: "nvidia-retro", label: "Retro" },
] as const;
const SIZES: Array<[FontScale, string]> = [[0.875, "Compact"], [1, "Standard"], [1.125, "Large"]];

function preloadView(route: string) {
  const load = viewLoaders[route as keyof typeof viewLoaders];
  if (load) void load().catch(() => undefined);
}

function LegacyRoute({ to, anchor }: { to: string; anchor?: string }) {
  const { search, hash } = useLocation();
  const parameters = new URLSearchParams(search);
  parameters.delete("mode");
  const section = hash || (parameters.get("view") === "measurements" ? "#measurements" : anchor);
  return <Navigate replace to={{ pathname: to, search: parameters.toString(), hash: section }} />;
}

/** A versioned share link, #/s/<version>/<data>, opens in the Run view like a link made before versions. */
function SharedLinkRoute() {
  const { version = "", data = "" } = useParams();
  const { search } = useLocation();
  const shared = sharedRunHash(`#/s/${version}/${data}`);
  if (!shared) return <Navigate replace to="/" />;
  const parameters = new URLSearchParams(search);
  new URLSearchParams(shared.split("?")[1]).forEach((value, key) => parameters.set(key, value));
  return <Navigate replace to={{ pathname: "/run", search: parameters.toString() }} />;
}

function isTextTarget(target: EventTarget | null) {
  return target instanceof HTMLElement &&
    Boolean(target.closest("input, textarea, select, [contenteditable='true'], [role='textbox'], .monaco-editor"));
}

const assistantDockQuery = "(min-width: 1280px)";

function usePanelDialog(open: boolean, fallback: RefObject<HTMLButtonElement | null>, dockQuery?: string) {
  const ref = useRef<HTMLDialogElement>(null);
  const opener = useRef<HTMLElement | null>(null);
  useLayoutEffect(() => {
    const panel = ref.current;
    if (!panel) return;
    if (!open) {
      if (panel.open) {
        const restoreFocus = panel.contains(document.activeElement) || panel.matches(":modal");
        panel.close();
        if (restoreFocus) {
          opener.current?.focus({ preventScroll: true });
          if (document.activeElement !== opener.current) fallback.current?.focus({ preventScroll: true });
        }
      }
      opener.current = null;
      return;
    }

    const dock = dockQuery ? window.matchMedia(dockQuery) : undefined;
    function sync() {
      if (!panel) return;
      const modal = !dock?.matches;
      if (panel.open && panel.matches(":modal") === modal) return;
      const focused = document.activeElement;
      if (panel.open) panel.close();
      else if (focused instanceof HTMLElement && focused !== document.body) opener.current = focused;
      if (modal) panel.showModal();
      else panel.show();
      if (focused instanceof HTMLElement && panel.contains(focused)) focused.focus({ preventScroll: true });
    }
    sync();
    dock?.addEventListener("change", sync);
    return () => dock?.removeEventListener("change", sync);
  }, [open, fallback, dockQuery]);
  return ref;
}

function isBackdropClick(event: MouseEvent<HTMLDialogElement>) {
  const panel = event.currentTarget;
  if (event.target !== panel || !panel.matches(":modal")) return false;
  const { left, right, top, bottom } = panel.getBoundingClientRect();
  return event.clientX < left || event.clientX >= right || event.clientY < top || event.clientY >= bottom;
}

function focusTourRun() {
  const content = document.getElementById("main-content");
  if (!content) return;
  const runAction = () => content.querySelector<HTMLButtonElement>('#run [data-command="run"]:enabled');
  const initial = runAction();
  if (initial) {
    initial.focus();
    return;
  }
  content.focus({ preventScroll: true });
  if (document.activeElement !== content) return;
  const observer = new MutationObserver(() => {
    const action = runAction();
    if (action) {
      stop();
      action.focus();
    }
  });
  const timer = window.setTimeout(stop, 5000);
  function stop() {
    observer.disconnect();
    window.clearTimeout(timer);
    content?.removeEventListener("blur", stop);
  }
  content.addEventListener("blur", stop, { once: true });
  observer.observe(content, { childList: true, subtree: true, attributes: true, attributeFilter: ["disabled"] });
}

const AppShell = () => {
  const location = useLocation();
  const { pathname, search, hash } = location;
  const navigate = useNavigate();
  const compilerActive = pathname === "/";
  const [compilerOpened, setCompilerOpened] = useState(compilerActive);
  const routeParams = useMemo(() => new URLSearchParams(search), [search]);
  const sharedLink = browserRuntime ? routeParams.get("share") ?? undefined : undefined;
  const { workspace, entries, loading, error, refresh } = usePulseWorkspace(sharedLink);
  const theme = useExperimentStore((state) => state.theme);
  const setTheme = useExperimentStore((state) => state.setTheme);
  const fontScale = useExperimentStore((state) => state.fontScale);
  const setFontScale = useExperimentStore((state) => state.setFontScale);
  const copilotOpen = useExperimentStore((state) => state.copilotOpen);
  const setCopilotOpen = useExperimentStore((state) => state.setCopilotOpen);
  const workspaceRecipe = useExperimentStore((state) => state.workspaceRecipe);
  const compilerRecipe = useExperimentStore((state) => state.compilerExperiment?.path);
  const learnTopic = useExperimentStore((state) => state.learnPanelTopic);
  const setLearnTopic = useExperimentStore((state) => state.setLearnPanelTopic);
  const [assistantMounted, setAssistantMounted] = useState(copilotOpen);
  const assistantToggle = useRef<HTMLButtonElement>(null);
  const settingsToggle = useRef<HTMLButtonElement>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const settingsPanelRef = usePanelDialog(settingsOpen, settingsToggle);
  const assistantPanelRef = usePanelDialog(assistantMounted && copilotOpen && Boolean(workspace), assistantToggle, assistantDockQuery);
  const [settingsField, setSettingsField] = useState<string>();
  const [environmentVersion, setEnvironmentVersion] = useState(0);
  const [recipeRevision, setRecipeRevision] = useState(0);
  const [workspaceDialogOpen, setWorkspaceDialogOpen] = useState(false);
  const [starterIqOpen, setStarterIqOpen] = useState(false);
  const openStarterIq = useCallback(() => setStarterIqOpen(true), []);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [paletteFiles, setPaletteFiles] = useState<string[]>([]);
  const [paletteLoading, setPaletteLoading] = useState(false);
  const [paletteIncomplete, setPaletteIncomplete] = useState(false);
  const [learnTerms, setLearnTerms] = useState<Array<{ topic: string; term: string; keywords?: string }>>([]);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [tourInvitation, setTourInvitation] = useState(shouldInviteToTour);
  const [tour, setTour] = useState<TourContext>();
  const [recipes, setRecipes] = useState<SearchRecipe[]>([]);
  const [motion, setMotion] = useMotionPreference();
  const undoState = useHistory();
  const workspaceEntry = entries.find(entry => entry.root === workspace?.root);
  const starter = workspaceEntry?.starter;
  const hasStarterIq = browserRuntime && starter === "transmons";
  const proposalId = routeParams.get("proposal") ?? undefined;
  const workspaceReady = Boolean(workspace);
  const connectionLabel = error ? "Workspace unavailable" : workspace ? (browserRuntime ? "Browser CPU" : "Connected") : loading ? "Connecting" : "No workspace open";
  const statusTone = error ? "danger" : workspace ? "success" : "warning";
  const currentRecipe = workspaceRecipe || workspace?.default_recipe || "";

  const dismissTourInvitation = useCallback(() => {
    setTourInvitation(false);
    try { localStorage.setItem(tourPreference, "seen"); }
    catch { /* Keep the preference for this page if browser storage is unavailable. */ }
  }, []);

  const startTour = useCallback((opener?: HTMLElement | null) => {
    if (!workspaceReady) return;
    dismissTourInvitation();
    setSettingsOpen(false);
    setCopilotOpen(false);
    setPaletteOpen(false);
    setLearnTopic(null);
    setTour({ location, recipe: currentRecipe, compilerRecipe, scrollTop: window.scrollY,
      opener: opener ?? (document.activeElement instanceof HTMLElement ? document.activeElement : null) });
  }, [compilerRecipe, currentRecipe, dismissTourInvitation, location, setCopilotOpen, setLearnTopic, workspaceReady]);

  function finishTour(exit?: TourExit) {
    if (!tour) return;
    setTour(undefined);
    if (exit?.kind === "run") {
      requestAnimationFrame(focusTourRun);
      return;
    }
    if (exit?.kind === "learn") {
      requestAnimationFrame(() => {
        const button = [...document.querySelectorAll<HTMLElement>("[data-learn-topic]")]
          .find(node => node.dataset.learnTopic === exit.topic && node.getClientRects().length);
        (button ?? settingsToggle.current)?.focus({ preventScroll: true });
        setLearnTopic(exit.topic);
      });
      return;
    }
    navigate(tour.location, { replace: true, state: tour.location.state });
    requestAnimationFrame(() => {
      window.scrollTo({ top: tour.scrollTop, behavior: "instant" });
      const opener = tour.opener?.isConnected ? tour.opener : settingsToggle.current;
      opener?.focus({ preventScroll: true });
    });
  }

  useKeyboardShortcuts();
  useEffect(restoreSweepDrafts, []);
  useEffect(() => {
    if (browserRuntime && workspaceId !== "") preloadView(pathname);
  }, [pathname]);
  useLayoutEffect(() => {
    document.documentElement.style.setProperty("--pulse-font-scale", String(fontScale));
  }, [fontScale]);
  useEffect(() => {
    if (compilerActive) setCompilerOpened(true);
  }, [compilerActive]);
  useEffect(() => {
    if (!workspaceReady || !proposalId) return;
    setAssistantMounted(true);
    setSettingsOpen(false);
    setCopilotOpen(true);
  }, [workspaceReady, proposalId, setCopilotOpen]);
  const closeAssistant = useCallback(() => {
    setCopilotOpen(false);
    if (proposalId) {
      const next = new URLSearchParams(search);
      next.delete("proposal");
      navigate({ pathname, search: next.toString(), hash }, { replace: true });
    }
  }, [hash, navigate, pathname, proposalId, search, setCopilotOpen]);

  const openAssistant = useCallback(() => {
    setAssistantMounted(true);
    setSettingsOpen(false);
    setCopilotOpen(true);
  }, [setCopilotOpen]);

  const openSettings = useCallback((field?: string) => {
    setSettingsField(field);
    setCopilotOpen(false);
    setSettingsOpen(true);
  }, [setCopilotOpen]);

  useEffect(() => {
    function close(event: KeyboardEvent) {
      if (event.key !== "Escape" || event.defaultPrevented || workspaceDialogOpen || paletteOpen || shortcutsOpen) return;
      if (event.target instanceof Element && event.target.closest("dialog:modal")) return;
      if (copilotOpen && !settingsOpen && !assistantPanelRef.current?.matches(":modal")) closeAssistant();
    }
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [copilotOpen, closeAssistant, settingsOpen, workspaceDialogOpen, paletteOpen, shortcutsOpen, assistantPanelRef]);

  useEffect(() => {
    function paletteShortcut(event: KeyboardEvent) {
      if (!(event.metaKey || event.ctrlKey) || event.altKey || event.shiftKey || event.key.toLowerCase() !== "k") return;
      if (event.target instanceof Element && event.target.closest('dialog:modal:not([aria-label="Command palette"])')) return;
      event.preventDefault();
      event.stopPropagation();
      setPaletteOpen(open => !open);
    }
    window.addEventListener("keydown", paletteShortcut, true);
    return () => window.removeEventListener("keydown", paletteShortcut, true);
  }, []);

  useEffect(() => {
    function global(event: KeyboardEvent) {
      const mod = event.metaKey || event.ctrlKey;
      if (event.defaultPrevented || isTextTarget(event.target) ||
          event.target instanceof Element && event.target.closest("dialog:modal")) return;
      if (mod && !event.altKey && event.key.toLowerCase() === "z") {
        event.preventDefault();
        if (event.shiftKey) history.redo();
        else history.undo();
      } else if (mod && !event.altKey && event.key.toLowerCase() === "y") {
        event.preventDefault();
        history.redo();
      } else if (event.key === "?" && !mod) {
        event.preventDefault();
        setShortcutsOpen(true);
      }
    }
    window.addEventListener("keydown", global);
    return () => window.removeEventListener("keydown", global);
  }, []);

  const toolchain = {
    version: environmentVersion,
    openSettings: (field = "") => openSettings(field),
  };

  // Build the search index on demand and expose partial results as each source arrives.
  useEffect(() => {
    if (!paletteOpen) return;
    let current = true;
    setPaletteLoading(true);
    setPaletteIncomplete(false);
    const load = [import("./config/educationGlossary").then(({ GLOSSARY }) => {
      if (current) setLearnTerms(Object.entries(GLOSSARY).map(([topic, { term, keywords }]) => ({ topic, term, keywords })));
    })];
    if (workspace) {
      load.push(
        rpc<Array<{ path: string }>>("list_files", browserRuntime ? { paths_only: true } : undefined).then(files => {
          if (current) setPaletteFiles(files.map(file => file.path).filter(path => !/\.(?:lab|pulsemap)\.json$/i.test(path)));
        }),
        rpc<SearchRecipe[]>("list_recipes").then(list => { if (current) setRecipes(list); }),
      );
    }
    void Promise.allSettled(load).then(results => {
      if (!current) return;
      setPaletteLoading(false);
      setPaletteIncomplete(results.some(result => result.status === "rejected"));
    });
    return () => { current = false; };
  }, [paletteOpen, workspace, recipeRevision]);

  const paletteItems = useMemo<PaletteItem[]>(() => {
    if (!paletteOpen) return [];
    const items: PaletteItem[] = [];
    if (workspace) {
      NAV_TABS.forEach((tab, index) => items.push({
        id: `nav:${tab.to}`, group: "Go to", label: tab.label, hint: tab.hint, keywords: tab.keywords, icon: tab.icon, shortcut: [String(index + 1)],
        run: () => navigate({ pathname: tab.to, search: workspaceRecipeSearch(tab.to, workspaceRecipe, compilerRecipe, location) }),
      }));
      items.push({ id: "guided-tour", group: "Help", label: "Start guided tour", icon: "chevronRight",
        keywords: "onboarding getting started start here help first steps walkthrough", run: () => startTour() });
      const recordedDevice = pathname === "/device" && Boolean(routeParams.get("run"));
      for (const category of DEVICE_CATEGORIES) items.push({
        id: `device:${category.id}`, group: "Sections", label: `Device › ${category.label}`,
        keywords: category.keywords, icon: category.icon,
        run: () => navigate({ pathname: "/device",
          search: deviceCategorySearch(pathname === "/device" ? search : workspaceRecipeSearch("/device", workspaceRecipe), category.id) }),
      });
      for (const route of new Set([pathname, "/run", ...Object.keys(SECTION_NAV)])) {
        const tab = NAV_TABS.find(item => item.to === route);
        for (const section of SECTION_NAV[route] ?? []) {
          if (browserRuntime && section.id === "adapters") continue;
          if (recordedDevice && (section.id === "control-composition" || section.id === "adapters")) continue;
          items.push({
            id: `section:${route}#${section.id}`, group: "Sections", label: `${tab?.label} › ${section.label}`,
            keywords: section.keywords, aliases: section.aliases, icon: tab?.icon,
            run: () => {
              if (pathname === route && hash === `#${section.id}` && scrollToSection(section.id, true)) return;
              navigate({ pathname: route,
                search: pathname === route ? search : workspaceRecipeSearch(route, workspaceRecipe, compilerRecipe, location),
                hash: section.id });
            },
          });
        }
      }
      const orderedRecipes = [...recipes].sort((left, right) =>
        Number(right.path === currentRecipe) - Number(left.path === currentRecipe));
      for (const recipe of orderedRecipes) items.push({
        id: `recipe:${recipe.path}`, group: "Experiments", label: recipe.name, hint: recipe.path, icon: "wave",
        keywords: [recipe.kind, recipe.source, recipe.target].filter(Boolean).join(" "),
        run: () => {
          navigate({ pathname: "/", search: new URLSearchParams({ recipe: recipe.path }).toString() });
        },
      });
      if (hasStarterIq) items.push({
        id: "example:iq", group: "Examples", label: "Simulated I/Q recording", icon: "wave",
        keywords: "iq scatter plot readout measurement shot samples active reset",
        run: openStarterIq,
      });
      items.push({ id: "assistant", group: "Workspace", label: "Open experiment assistant", icon: "assistant", run: openAssistant });
      items.push({ id: "switch", group: "Workspace", label: "Switch workspace", icon: "folder", run: () => setWorkspaceDialogOpen(true) });
      if (!browserRuntime) items.push({ id: "environment", group: "Workspace", label: "Edit project environment", icon: "settings", run: () => openSettings("") });
      for (const path of paletteFiles) {
        const example = starterExampleTitle(path, starter);
        const suffix = path.endsWith(".pulse.json") ? "Pulse graph" : path.match(/\.[^.]+$/)?.[0];
        items.push({
          id: `file:${path}`, group: example ? "Examples" : "Files", label: example ? `${example} · ${suffix}` : path.split("/").pop() ?? path,
          hint: path, keywords: suffix === ".py" ? "python script" : undefined, icon: "compiler",
          run: () => navigate({ pathname: "/", search: new URLSearchParams({ source: path }).toString() }),
        });
      }
    }
    for (const entry of entries) if (entry.root !== workspace?.root) items.push({
      id: `workspace:${entry.id}`, group: "Workspaces", label: `Open ${entry.name}`, hint: entry.starter ? "Simulated" : entry.root,
      keywords: [entry.id, entry.starter, "switch workspace"].filter(Boolean).join(" "), icon: "folder",
      run: () => window.location.assign(workspaceUrl(entry, workspace ? { pathname, search, hash } : undefined)),
    });
    for (const { topic, term, keywords } of learnTerms) items.push({
      id: `learn:${topic}`, group: "Learn", label: `Learn: ${term}`, icon: "assistant",
      keywords,
      run: () => setLearnTopic(topic),
    });
    if (undoState.canUndo) items.push({ id: "undo", group: "Edit", label: `Undo ${undoState.undoLabel}`, icon: "undo", shortcut: ["⌘", "Z"], run: () => history.undo() });
    if (undoState.canRedo) items.push({ id: "redo", group: "Edit", label: `Redo ${undoState.redoLabel}`, icon: "redo", shortcut: ["⇧", "⌘", "Z"], run: () => history.redo() });
    for (const option of THEMES) items.push({
      id: `theme:${option.id}`, group: "Appearance", label: `Theme: ${option.label}`, icon: option.id === "nvidia" ? "moon" : "sun",
      hint: option.id === theme ? "Current" : undefined, run: () => setTheme(option.id),
    });
    for (const [scale, label] of SIZES) items.push({
      id: `size:${scale}`, group: "Appearance", label: `Text size: ${label}`, icon: "settings",
      hint: scale === fontScale ? "Current" : undefined, run: () => setFontScale(scale),
    });
    items.push({ id: "motion", group: "Appearance", label: motion === "reduce" ? "Motion: follow system" : "Motion: reduce", icon: "wave",
      run: () => setMotion(motion === "reduce" ? "system" : "reduce") });
    items.push({ id: "settings", group: "Help", label: "Open settings", icon: "settings", run: () => openSettings() });
    items.push({ id: "shortcuts", group: "Help", label: "Keyboard shortcuts", icon: "keyboard", shortcut: ["?"], run: () => setShortcutsOpen(true) });
    return items;
  }, [paletteOpen, workspace, recipes, entries, location, pathname, routeParams, search, hash, navigate, workspaceRecipe, currentRecipe, openAssistant, openSettings, openStarterIq, hasStarterIq, undoState, theme, setTheme, fontScale, setFontScale, motion, setMotion,
    paletteFiles, learnTerms, setLearnTopic, starter, compilerRecipe, startTour]);

  const assistantControl = <button ref={assistantToggle} type="button" className="pl-topbar__button"
    aria-label="Assistant" aria-haspopup="dialog" aria-controls="pulse-assistant" aria-expanded={copilotOpen}
    onClick={() => { if (copilotOpen) closeAssistant(); else openAssistant(); }}>
    <Icon name="assistant" size={16} /><span className="pl-topbar__label">Assistant</span>
  </button>;

  const assistantPanel = assistantMounted && (
    <dialog ref={assistantPanelRef} id="pulse-assistant" className="pl-assistant" aria-labelledby="pulse-assistant-title"
      onCancel={event => { event.preventDefault(); closeAssistant(); }}
      onClick={event => { if (isBackdropClick(event)) closeAssistant(); }}>
      <div className="pl-assistant__head">
        <h2 id="pulse-assistant-title" className="text-sm font-semibold">Experiment assistant</h2>
        <button type="button" onClick={closeAssistant} className="pl-icon-button"
          aria-label="Close experiment assistant"><Icon name="close" size={16} /></button>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto p-3">
        {browserRuntime ? <section aria-labelledby="pulse-assistant-construction"
          className="space-y-1 rounded-md border border-[var(--pl-line)] bg-[var(--pl-surface-1)] px-3 py-2">
          <h3 id="pulse-assistant-construction" className="text-sm font-semibold">Under construction</h3>
          <p className="text-xs text-[var(--muted)]">The experiment assistant is available in the local Pulse Lab.</p>
        </section> : <Suspense fallback={<p role="status" className="text-xs text-[var(--muted)]">Loading experiment assistant…</p>}>
          <ErrorBoundary view="Experiment assistant" resetKey={pathname}>
            <PulseAssistant defaultRecipe={currentRecipe || undefined} requestedProposal={proposalId}
              onApplied={() => setRecipeRevision(revision => revision + 1)} onNavigate={() => setCopilotOpen(false)} />
          </ErrorBoundary>
        </Suspense>}
      </div>
    </dialog>
  );

  const brand = <div className="pl-brand">
    <img src={import.meta.env.BASE_URL + (theme === "nvidia-retro" ? "nvidia-retro-logo.jpg" : "nvidia-modern-logo.jpg")} alt="NVIDIA"
      className="pl-brand__logo" />
    <span className="pl-brand__name"><span className="pl-brand__accent">Pulse</span> Lab</span>
  </div>;

  const settingsButton = <button ref={settingsToggle}
    type="button"
    onClick={() => { if (settingsOpen) setSettingsOpen(false); else openSettings(undefined); }}
    className="pl-icon-button pl-topbar__icon"
    aria-label="Settings"
    aria-haspopup="dialog"
    aria-controls="pulse-settings"
    aria-expanded={settingsOpen}
  >
    <Icon name="settings" size={17} />
  </button>;

  const themeToggle = <button type="button" className="pl-icon-button pl-topbar__icon pl-hide-phone"
    aria-label={theme === "nvidia" ? "Switch to the light theme" : "Switch to the dark theme"}
    onClick={() => setTheme(theme === "nvidia" ? "nvidia-light" : "nvidia")}>
    <Icon name={theme === "nvidia" ? "sun" : "moon"} size={17} />
  </button>;

  const searchButton = <button type="button" className="pl-search" onClick={event => {
    event.currentTarget.focus({ preventScroll: true });
    setPaletteOpen(true);
  }} aria-haspopup="dialog"
    aria-label="Search workspace ⌘K" aria-keyshortcuts="Meta+K Control+K">
    <Icon name="search" size={15} />
    <span className="pl-search__text">Search workspace</span>
    {' '}<span className="pl-search__keys" aria-hidden="true"><kbd>⌘</kbd><kbd>K</kbd></span>
  </button>;

  const topbar = <header className="pl-topbar">
    {brand}
    {workspace && <button type="button" aria-haspopup="dialog" onClick={() => setWorkspaceDialogOpen(true)} className="pl-context"
      aria-label={`${workspace.name}${starter ? " Simulated" : ""}. Switch workspace`}>
      <Icon name="folder" size={15} />
      <span className="pl-context__text"><span className="pl-context__name">{workspace.name}</span>
        {' '}{starter && <span className="pl-badge">Simulated</span>}</span>
      <Icon name="chevronDown" size={14} />
    </button>}
    <div className="pl-topbar__actions">
      {searchButton}
      {browserRuntime && workspace && <Suspense><BrowserShare path={currentRecipe || undefined} /></Suspense>}
      {workspace && assistantControl}
      {themeToggle}
      {settingsButton}
    </div>
  </header>;

  const railUtilities = <>
    <button type="button" className="pl-rail__utility" onClick={() => history.undo()} disabled={!undoState.canUndo}
      aria-label={undoState.canUndo ? `Undo ${undoState.undoLabel}` : "Nothing to undo"} title={undoState.canUndo ? `Undo ${undoState.undoLabel} · ⌘Z` : "Nothing to undo"}>
      <Icon name="undo" size={18} />
    </button>
    <button type="button" className="pl-rail__utility" onClick={() => history.redo()} disabled={!undoState.canRedo}
      aria-label={undoState.canRedo ? `Redo ${undoState.redoLabel}` : "Nothing to redo"} title={undoState.canRedo ? `Redo ${undoState.redoLabel} · ⇧⌘Z` : "Nothing to redo"}>
      <Icon name="redo" size={18} />
    </button>
    <button type="button" className="pl-rail__utility" onClick={() => setShortcutsOpen(true)} aria-label="Keyboard shortcuts" title="Keyboard shortcuts · ?">
      <Icon name="keyboard" size={18} />
    </button>
  </>;

  return <StarterIqRecordingProvider open={hasStarterIq ? openStarterIq : undefined}>
    <div className="min-h-screen bg-[var(--bg)] text-[var(--text)]">
      <a href="#main-content" className="skip-link" onClick={event => {
        event.preventDefault();
        document.getElementById("main-content")?.focus();
      }}>Skip to main content</a>
      {workspace ? <LayoutFrame topbar={topbar} railUtilities={railUtilities} inspector={assistantPanel}>
        {tourInvitation && compilerActive && <aside className="pl-tour-invitation" aria-label="Welcome to Pulse Lab">
          <p>Your first experiment</p>
          <button type="button" className="pl-button pl-button--primary" onClick={() => startTour(settingsToggle.current)}>Take the tour</button>
          <button type="button" className="pl-icon-button" aria-label="Dismiss guided tour invitation" onClick={dismissTourInvitation}>
            <Icon name="close" size={16} />
          </button>
        </aside>}
        {routeParams.has("share") && workspace.share_error && <p role="alert"
          className="mx-3 my-2 break-words rounded border border-[var(--border)] p-2 text-xs text-[var(--danger)]">
          Could not open the shared experiment. {workspace.share_error}
        </p>}
        <Suspense
          fallback={
            <div className="space-y-4 p-2" role="status" aria-label="Loading view">
              <div className="pl-skeleton h-7 w-56" />
              <div className="grid grid-cols-12 gap-4">
                <div className="pl-skeleton col-span-12 h-64 md:col-span-4" />
                <div className="pl-skeleton col-span-12 h-64 md:col-span-8" />
              </div>
            </div>
          }
        >
          {(compilerOpened || compilerActive) && <div hidden={!compilerActive}>
            <ErrorBoundary view="Compiler" resetKey={pathname}>
              <CompilerTab active={compilerActive} toolchain={toolchain} savedRevision={recipeRevision} starter={starter} />
            </ErrorBoundary>
          </div>}
          <ControlDraftProvider key={workspace.root}>
            <Routes>
              <Route path="/" element={null} />
              {browserRuntime && <Route path="/s/:version/:data" element={<SharedLinkRoute />} />}
              <Route path="/device" element={<ErrorBoundary view="Device" resetKey={pathname}>
                <DeviceWorkspace workspace={workspace} starter={starter}
                  recipeRevision={recipeRevision} refreshWorkspace={refresh} />
              </ErrorBoundary>} />
              <Route path="/calibration" element={<ErrorBoundary view="Calibration" resetKey={pathname}>
                <CalibrationWorkspace workspace={workspace} toolchain={toolchain}
                  recipeRevision={recipeRevision} onRecipeSaved={() => setRecipeRevision(revision => revision + 1)} />
              </ErrorBoundary>} />
              <Route path="/run" element={deviceAnchors.has(hash) ? <LegacyRoute to="/device" />
                : legacyRunAnchors.has(hash)
                  ? <Navigate replace to={{ pathname, search, hash: hash === "#readout" ? "measurements" : "recorded-run" }} />
                  : <ErrorBoundary key={sharedLink} view="Run" resetKey={pathname}>
                    <RunWorkspace toolchain={toolchain} recipeRevision={recipeRevision}
                      starter={starter} workspaceId={workspaceEntry?.id} />
                  </ErrorBoundary>} />
              {browserRuntime && <Route path="/artifact" element={<ErrorBoundary view="Artifact" resetKey={pathname}>
                <BrowserArtifact />
              </ErrorBoundary>} />}
              {/* Legacy redirects */}
              <Route path="/qec/*" element={<Navigate to={legacyQecLocation(search)} replace />} />
              <Route path="/compiler" element={<LegacyRoute to="/" />} />
              <Route path="/hardware" element={<LegacyRoute to="/device" anchor="#adapters" />} />
              <Route path="/topology" element={<LegacyRoute to="/device" anchor="#topology" />} />
              <Route path="/controller" element={<LegacyRoute to="/run" anchor="#recorded-run" />} />
              <Route path="/experiment" element={<LegacyRoute to="/run" />} />
              <Route path="/acquisition" element={<LegacyRoute to="/run" anchor="#measurements" />} />
              <Route path="/sweeps" element={<LegacyRoute to="/calibration" anchor="#builder" />} />
              <Route path="/history" element={<LegacyRoute to="/calibration" anchor="#archive" />} />
              <Route path="/pulse-lab" element={<LegacyRoute to="/calibration" />} />
              <Route path="/settings" element={<Navigate to="/" replace />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </ControlDraftProvider>
        </Suspense>
      </LayoutFrame> : (
        <div className="pl-hub">
          <div className="pl-shell__head pl-hub__head">{topbar}</div>
          <main id="main-content" tabIndex={-1} className="pl-hub__main">
            <div className="pl-hub__intro">
              <h1 className="pl-hub__title">Choose a workspace</h1>
              {loading ? <p role="status" className="text-sm text-[var(--muted)]">Connecting to Pulse Lab…</p> : (
                <p className="pl-hub__lede">Start with a simulated QPU and a ready-to-run experiment, or open a project folder you already have.</p>
              )}
            </div>
            {loading ? <div className="grid gap-3 sm:grid-cols-3" aria-hidden="true">
              {[0, 1, 2].map(index => <div key={index} className="pl-skeleton h-44" />)}
            </div> : (
              <>
                {error && <p className="mb-4 break-words text-sm text-danger" role="alert">{error}</p>}
                <WorkspacePicker entries={entries} launcherError={error} onChanged={refresh} />
              </>
            )}
          </main>
        </div>
      )}
      {workspaceDialogOpen && (
        <WorkspaceDialog entries={entries} currentRoot={workspace?.root} onChanged={refresh} onClose={() => setWorkspaceDialogOpen(false)} />
      )}
      <ErrorToast />
      <Toaster />
      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} items={paletteItems}
        loading={paletteLoading} incomplete={paletteIncomplete} />
      {hasStarterIq && starterIqOpen && <StarterIqRecording onClose={() => setStarterIqOpen(false)} />}
      <ShortcutSheet open={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />
      {tour && <Suspense fallback={null}><WorkspaceTour context={tour} onFinish={finishTour} /></Suspense>}

      {/* Learn Panel Slide-over: its glossary and KaTeX chunks load on first use. */}
      {learnTopic && <Suspense fallback={null}>
        <ErrorBoundary view="Learn" resetKey={pathname} onDismiss={() => setLearnTopic(null)}>
          <LearnPanel />
        </ErrorBoundary>
      </Suspense>}

      {/* Settings Slide-over */}
      <dialog ref={settingsPanelRef} id="pulse-settings" className="pl-drawer" aria-labelledby="pulse-settings-title"
        onCancel={event => { event.preventDefault(); setSettingsOpen(false); }}
        onClick={event => { if (isBackdropClick(event)) setSettingsOpen(false); }}>
        <div className="pl-drawer__head">
          <h2 id="pulse-settings-title" className="text-sm font-semibold text-[var(--text)]">Settings</h2>
          <button type="button" onClick={() => setSettingsOpen(false)} className="pl-icon-button" aria-label="Close settings"><Icon name="close" size={16} /></button>
        </div>
        <div className="pl-drawer__body">
          <section className="pl-setting">
            <h2 className="pl-setting__title">Theme</h2>
            <ThemeSwitcher />
          </section>
          <section className="pl-setting">
            <label htmlFor="pulse-font-scale" className="pl-setting__title">Text size</label>
            <select id="pulse-font-scale" value={fontScale} onChange={(event) => setFontScale(Number(event.target.value) as FontScale)}
              className="min-h-9 max-w-full rounded-md border border-[var(--border)] bg-[var(--panel)] px-3 py-1 text-sm">
              <option value={0.875}>Compact</option>
              <option value={1}>Standard</option>
              <option value={1.125}>Large</option>
            </select>
          </section>
          <section className="pl-setting">
            <label htmlFor="pulse-motion" className="pl-setting__title">Motion</label>
            <select id="pulse-motion" value={motion} onChange={event => setMotion(event.target.value as MotionPreference)}
              className="min-h-9 max-w-full rounded-md border border-[var(--border)] bg-[var(--panel)] px-3 py-1 text-sm">
              <option value="system">Follow the system setting</option>
              <option value="reduce">Reduce motion</option>
            </select>
          </section>
          <section className="pl-setting text-xs">
            <h2 className="pl-setting__title">Pulse Lab workspace</h2>
            <p className="text-[var(--muted)]">Use a laptop or desktop for more room to edit code, wire controllers, and compare plots.</p>
            {workspace && <button type="button" className="pl-button" onClick={() => startTour(settingsToggle.current)}>Start guided tour</button>}
            <p style={{ color: `var(--pl-${statusTone}-fg)` }}>{connectionLabel}</p>
            {workspace && <><strong className="text-sm">{workspace.name}</strong><p className="break-all font-mono text-[var(--muted)]">{workspace.root}</p></>}
            {error && <p role="alert" className="text-danger">{error}</p>}
            {workspace && !browserRuntime && <a href={scopedUrl("/lab")} className="pl-link-row">Open advanced workbench <Icon name="chevronRight" size={14} /></a>}
          </section>
          {workspace && !browserRuntime && <ProjectEnvironment visible={settingsOpen} focusField={settingsField}
            onSaved={() => {
              setEnvironmentVersion(version => version + 1);
              void refresh();
            }} />}
        </div>
      </dialog>

    </div>
  </StarterIqRecordingProvider>;
};

/**
 * Root application component with routing and global error handling.
 *
 * @returns The Pulse Lab application shell.
 */
const App = () => (
  <HashRouter>
    <ErrorBoundary>
      <AppShell />
    </ErrorBoundary>
  </HashRouter>
);

export default App;
