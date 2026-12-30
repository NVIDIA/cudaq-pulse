import { useEffect, useState } from "react";
import { Link, useLocation } from "react-router-dom";

interface SectionNavItem {
  id: string;
  label: string;
}

interface SectionNavProps {
  sections: SectionNavItem[];
}

export function scrollToSection(id: string, focus = false) {
  const element = document.getElementById(id);
  if (!element) return false;
  let details = element.closest("details");
  while (details) {
    details.open = true;
    details = details.parentElement?.closest("details") ?? null;
  }
  if (focus) {
    const headings = "summary, h1, h2, h3, h4, h5, h6, [role='heading']";
    const heading = element.matches(headings) ? element : element.querySelector<HTMLElement>(headings);
    const target = heading?.getClientRects().length ? heading : element;
    if (!target.hasAttribute("tabindex")) target.tabIndex = -1;
    target.focus({ preventScroll: true });
  }
  element.scrollIntoView({ behavior: "instant", block: "start" });
  return true;
}

/** Track which section is under the sticky header so the chip row reflects scroll position. */
function useSectionInView(key: string) {
  const [current, setCurrent] = useState<{ key: string; id?: string }>();
  useEffect(() => {
    const main = document.getElementById("main-content");
    const head = document.querySelector(".pl-shell__head");
    if (!main || !head) return;
    const ids = key.split("|");
    let frame = 0;
    function update() {
      frame = 0;
      const headerBottom = head?.getBoundingClientRect().bottom ?? 0;
      const sections = ids.flatMap(id => {
        const element = document.getElementById(id);
        if (!element?.getClientRects().length) return [];
        const { top, bottom } = element.getBoundingClientRect();
        const scrollMargin = parseFloat(getComputedStyle(element).scrollMarginTop) || 0;
        return [{ id, top, bottom, guide: Math.max(headerBottom, scrollMargin) + 2 }];
      }).sort((a, b) => a.top - b.top);
      const id = sections.filter(section => section.top <= section.guide && section.bottom > headerBottom).pop()?.id
        ?? sections.find(section => section.bottom > headerBottom)?.id ?? sections[sections.length - 1]?.id;
      setCurrent(previous => previous?.id === id && previous?.key === key ? previous : { key, id });
    }
    function schedule() {
      if (!frame) frame = requestAnimationFrame(update);
    }
    const resize = new ResizeObserver(schedule);
    const content = new MutationObserver(schedule);
    resize.observe(main);
    resize.observe(head);
    content.observe(main, { childList: true, subtree: true });
    window.addEventListener("scroll", schedule, { passive: true });
    schedule();
    return () => {
      resize.disconnect();
      content.disconnect();
      window.removeEventListener("scroll", schedule);
      cancelAnimationFrame(frame);
    };
  }, [key]);
  return current?.key === key ? current.id : undefined;
}

/**
 * Contextual sub-navigation for in-page sections: a single scrollable chip row at every width,
 * with the chip for the section in view highlighted.
 *
 * @param props - Section navigation configuration.
 * @returns Sub-navigation list.
 */
const SectionNav = ({ sections }: SectionNavProps) => {
  const { pathname, search, hash } = useLocation();
  const inView = useSectionInView(sections.map(section => section.id).join("|"));
  if (sections.length === 0) {
    return null;
  }
  const current = inView ?? hash.slice(1);

  return (
    <nav aria-label="Section navigation" className="pl-sections">
      {sections.map((section) => (
        <Link
          key={section.id}
          to={{ pathname, search, hash: section.id }}
          aria-current={current === section.id ? "location" : undefined}
          data-in-view={current === section.id || undefined}
          onClick={(e) => {
            if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
            if (hash === `#${section.id}`) {
              e.preventDefault();
              scrollToSection(section.id, true);
            }
          }}
          className="pl-sections__chip"
        >
          {section.label}
        </Link>
      ))}
    </nav>
  );
};

export default SectionNav;
