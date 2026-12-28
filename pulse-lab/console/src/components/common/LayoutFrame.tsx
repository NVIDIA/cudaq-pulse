import { useEffect, useLayoutEffect, useRef, type ReactNode } from "react";
import { Link, useLocation } from "react-router-dom";
import TabNav from "./TabNav";
import SectionNav, { scrollToSection } from "./SectionNav";
import { DEVICE_CATEGORIES, deviceCategorySearch, resolveDeviceCategory, SECTION_NAV } from "../../config/navigation";

interface LayoutFrameProps {
  children: ReactNode;
  topbar: ReactNode;
  railUtilities?: ReactNode;
  inspector?: ReactNode;
}

const LayoutFrame = ({ children, topbar, railUtilities, inspector }: LayoutFrameProps) => {
  const { pathname, search, hash } = useLocation();
  const head = useRef<HTMLDivElement>(null);
  const focusedAnchor = useRef("");
  const isDevice = pathname === "/device";
  const deviceCategory = isDevice ? resolveDeviceCategory(search, hash) : undefined;
  const sections = SECTION_NAV[pathname] ?? [];

  useEffect(() => {
    if (deviceCategory && !hash) window.scrollTo({ top: 0, behavior: "instant" });
  }, [deviceCategory, hash]);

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
          {isDevice ? <nav aria-label="Device categories" className="pl-sections">
            {DEVICE_CATEGORIES.map(category => <Link key={category.id}
              to={{ pathname, search: deviceCategorySearch(search, category.id) }}
              aria-current={deviceCategory === category.id ? "page" : undefined}
              data-in-view={deviceCategory === category.id || undefined} className="pl-sections__chip">
              {category.label}
            </Link>)}
          </nav> : sections.length > 0 && <SectionNav sections={sections} />}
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
