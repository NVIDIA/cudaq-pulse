// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { DEVICE_CATEGORIES, deviceCategorySearch, resolveDeviceCategory, type DeviceCategory } from "../../config/navigation";
import { Icon } from "../../design/icons";
import { browserRuntime } from "../../pulse/runtimeMode";
import { scrollToSection } from "../common/SectionNav";
import "./device-category-navigation.css";

const sectionsId = (category: DeviceCategory) => `device-${category}-links`;

export default function DeviceCategoryNavigation({ recorded }: { recorded: boolean }) {
  const { pathname, search, hash, key } = useLocation();
  const view = resolveDeviceCategory(search, hash);
  const nav = useRef<HTMLElement>(null);
  const [expanded, setExpanded] = useState<DeviceCategory>();

  useEffect(() => setExpanded(undefined), [key]);
  useEffect(() => {
    if (!expanded) return;
    function closeOutside(event: PointerEvent) {
      if (event.target instanceof Node && !nav.current?.contains(event.target)) setExpanded(undefined);
    }
    document.addEventListener("pointerdown", closeOutside);
    return () => document.removeEventListener("pointerdown", closeOutside);
  }, [expanded]);

  const showBoth = view !== "all" && <Link
    to={{ pathname, search: deviceCategorySearch(search, "all") }}
    onClick={event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      setExpanded(undefined);
      nav.current?.querySelector<HTMLElement>(".device-category__select")?.focus({ preventScroll: true });
    }}>Show both</Link>;

  return <nav ref={nav} className="device-category-nav" aria-label="Device categories"
    onBlur={event => {
      if (!event.currentTarget.contains(event.relatedTarget)) setExpanded(undefined);
    }}
    onKeyDown={event => {
      if (event.key !== "Escape" || !expanded) return;
      event.stopPropagation();
      document.getElementById(sectionsId(expanded) + "-toggle")?.focus();
      setExpanded(undefined);
    }}>
    {DEVICE_CATEGORIES.map(category => {
      const open = expanded === category.id;
      const selected = view === category.id;
      const sections = category.sections.filter(section =>
        !(recorded && (section.id === "control-composition" || section.id === "adapters")) &&
        !(browserRuntime && section.id === "adapters"));
      const sectionSearch = deviceCategorySearch(search, view === "all" ? "all" : category.id);
      return <div key={category.id} className="device-category" data-category={category.id} data-selected={selected || undefined}>
        <Link className="device-category__select" aria-current={selected ? "page" : undefined}
          to={{ pathname, search: deviceCategorySearch(search, category.id) }}
          onClick={() => setExpanded(undefined)}>
          <Icon name={category.icon} size={21} />
          {category.label}
        </Link>
        <button id={sectionsId(category.id) + "-toggle"} type="button" className="device-category__toggle"
          aria-label={`${category.label} sections`} aria-expanded={open} aria-controls={sectionsId(category.id)}
          onClick={() => setExpanded(open ? undefined : category.id)}>
          <Icon name="chevronDown" size={16} />
        </button>
        <ul id={sectionsId(category.id)} className="device-category__links" hidden={!open}>
          {sections.map(section => <li key={section.id}>
            <Link to={{ pathname, search: sectionSearch, hash: section.id }} onClick={event => {
              if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
              setExpanded(undefined);
              if (hash === `#${section.id}` && new URLSearchParams(search).toString() === sectionSearch) {
                event.preventDefault();
                scrollToSection(section.id, true);
              }
            }}>{section.label}</Link>
          </li>)}
          {showBoth && <li className="device-category__show-both-menu">{showBoth}</li>}
        </ul>
      </div>;
    })}
    {showBoth && <div className="device-category__show-both">{showBoth}</div>}
  </nav>;
}
