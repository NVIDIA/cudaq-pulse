import { useEffect, useLayoutEffect, useRef, type ReactNode } from "react";
import { useLocation } from "react-router-dom";
import TabNav from "./TabNav";
import SectionNav, { scrollToSection } from "./SectionNav";
import DeviceCategoryNavigation from "../topology/DeviceCategoryNavigation";
import { NAV_TABS, resolveDeviceCategory, SECTION_NAV } from "../../config/navigation";

interface LayoutFrameProps {
  children: ReactNode;
  topbar: ReactNode;
  railUtilities?: ReactNode;
  inspector?: ReactNode;
}

/**
 * The heading of the view now shown in `main`, or `main` itself while the
 * view is still loading. The Compiler stays mounted while hidden, so headings
 * inside a hidden element are skipped.
 */
function viewFocusTarget(main: HTMLElement): HTMLElement {
  const heading = Array.from(main.querySelectorAll<HTMLElement>("h1"))
    .find(element => !element.closest("[hidden]"));
  if (!heading) return main;
  if (!heading.hasAttribute("tabindex")) heading.setAttribute("tabindex", "-1");
  return heading;
}

const LayoutFrame = ({ children, topbar, railUtilities, inspector }: LayoutFrameProps) => {
  const { pathname, search, hash } = useLocation();
  const head = useRef<HTMLDivElement>(null);
  const focusedAnchor = useRef("");
  const shownPath = useRef<string | null>(null);
  const baseTitle = useRef(document.title);
  const view = NAV_TABS.find(tab => tab.to === pathname)?.label;
  const isDevice = pathname === "/device";
  const recordedDevice = isDevice && Boolean(new URLSearchParams(search).get("run"));
  const deviceCategory = isDevice ? resolveDeviceCategory(search, hash) : undefined;
  const sections = isDevice ? [] : SECTION_NAV[pathname] ?? [];

  useEffect(() => {
    if (deviceCategory && !hash) window.scrollTo({ top: 0, behavior: "instant" });
  }, [deviceCategory, hash]);

  useEffect(() => {
    document.title = view ? `${view} · Pulse Lab` : baseTitle.current;
  }, [view]);

  useEffect(() => {
    const title = baseTitle.current;
    return () => { document.title = title; };
  }, []);

  // A move to another view puts focus on its heading, or on main while it loads,
  // once; the first render and a change of query alone leave focus where it is.
  // A link to a section moves focus on to that section once it appears (below),
  // and keeps it on the view when the section is not there.
  useEffect(() => {
    const previous = shownPath.current;
    shownPath.current = pathname;
    if (previous === null || previous === pathname) return;
    const main = document.getElementById("main-content");
    if (main) viewFocusTarget(main).focus({ preventScroll: true });
  }, [pathname]);

  useLayoutEffect(() => {
    const element = head.current;
    if (!element) return;
    const root = document.documentElement;
    const measure = () => root.style.setProperty("--pulse-tabs-height", `${element.offsetHeight}px`);
    const observer = new ResizeObserver(measure);
    measure();
    observer.observe(element);
    return () => {
      observer.disconnect();
      root.style.removeProperty("--pulse-tabs-height");
    };
  }, []);

  useEffect(() => {
    if (!hash) {
      focusedAnchor.current = "";
      return;
    }
    const main = document.getElementById("main-content");
    if (!main) return;
    const section = hash.slice(1);
    const anchor = pathname + hash;
    let focusFrame = 0;
    const align = () => {
      const found = scrollToSection(section);
      if (found && focusedAnchor.current !== anchor && !focusFrame) {
        focusFrame = requestAnimationFrame(() => {
          focusFrame = 0;
          if (scrollToSection(section, true)) focusedAnchor.current = anchor;
        });
      }
      return found;
    };
    const layout = new ResizeObserver(align);
    const content = new MutationObserver(() => {
      if (align()) content.disconnect();
    });
    const interaction = new AbortController();
    function stop() {
      layout.disconnect();
      content.disconnect();
      interaction.abort();
      cancelAnimationFrame(focusFrame);
    }
    if (!align()) content.observe(main, { childList: true, subtree: true });
    // Sections can move as the recipe, profile, and recorded data arrive.
    layout.observe(main);
    if (head.current) layout.observe(head.current);
    for (const event of ["pointerdown", "wheel", "touchstart", "keydown"]) {
      window.addEventListener(event, stop, { passive: true, signal: interaction.signal });
    }
    return stop;
  }, [pathname, search, hash]);

  return (
    <div className="pl-shell">
      <TabNav utilities={railUtilities} />
      <div className="pl-shell__body">
        <div ref={head} className="pl-shell__head">
          {topbar}
          {isDevice ? <DeviceCategoryNavigation recorded={recordedDevice} />
            : sections.length > 0 && <SectionNav sections={sections} />}
        </div>
        <div className="pl-shell__content">
          <main id="main-content" tabIndex={-1} className="min-w-0 flex-1">{children}</main>
          {inspector}
        </div>
      </div>
    </div>
  );
};

export default LayoutFrame;
