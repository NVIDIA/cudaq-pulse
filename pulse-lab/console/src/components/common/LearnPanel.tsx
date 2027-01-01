// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { memo, useEffect, useId, useMemo, useRef, useState } from "react";
import { renderToString } from "katex";
import ReactMarkdown from "react-markdown";
import { GLOSSARY, getGlossaryEntry } from "../../config/educationGlossary";
import { Icon } from "../../design/icons";
import { useExperimentStore } from "../../stores/experimentStore";
import "katex/dist/katex.min.css";
import "./LearnPanel.css";

const katexCache = new Map<string, string>();
function renderEquation(equation: string): string {
  let html = katexCache.get(equation);
  if (html === undefined) {
    html = renderToString(equation, { displayMode: true, throwOnError: false, trust: false });
    if (katexCache.size >= 128) {
      const oldest = katexCache.keys().next().value;
      if (oldest !== undefined) katexCache.delete(oldest);
    }
    katexCache.set(equation, html);
  }
  return html;
}

const MarkdownCopy = memo(function MarkdownCopy({ children }: { children: string }) {
  return <div className="pl-learn__copy"><ReactMarkdown>{children}</ReactMarkdown></div>;
});

type TopicLink = { key: string; term: string; description: string };
const resultLimit = 6;
const searchWords = (value: string): string[] => value.toLowerCase().replace(/\bi\s*\/\s*q\b/g, "iq").match(/[\p{L}\p{N}]+/gu) ?? [];
const searchTopics = Object.entries(GLOSSARY).filter(([key]) => key.startsWith("pulse_lab_")).map(([key, entry]) => ({
  key, term: entry.term, description: entry.shortDefinition,
  titleWords: searchWords(entry.term), descriptionWords: searchWords([entry.shortDefinition, entry.keywords].filter(Boolean).join(" ")),
}));

function findTopics(words: string[]) {
  if (!words.length) return [];
  return searchTopics.flatMap(topic => {
    let relevance = 0;
    for (const word of words) {
      if (topic.titleWords.includes(word)) relevance += 3;
      else if (topic.titleWords.some(title => title.startsWith(word))) relevance += 2;
      else if (topic.descriptionWords.some(description => description.startsWith(word))) relevance++;
      else return [];
    }
    return [{ ...topic, relevance }];
  }).sort((first, second) => second.relevance - first.relevance);
}

function TopicList({ topics, id, onOpen }: { topics: TopicLink[]; id: string; onOpen: (key: string) => void }) {
  return <ul className="pl-learn__topics">
    {topics.map(({ key, term, description }) => {
      const titleId = `${id}-${key}`;
      const detailId = `${titleId}-description`;
      return <li key={key}>
        <button type="button" className="pl-button pl-learn__topic" onClick={() => onOpen(key)}
          aria-labelledby={titleId} aria-describedby={detailId}>
          <span id={titleId}>{term}</span>
          <span id={detailId} className="pl-learn__topic-description">{description}</span>
        </button>
      </li>;
    })}
  </ul>;
}

export default function LearnPanel() {
  const topic = useExperimentStore(state => state.learnPanelTopic);
  const setTopic = useExperimentStore(state => state.setLearnPanelTopic);
  const [history, setHistory] = useState<string[]>([]);
  const [query, setQuery] = useState("");
  const panelRef = useRef<HTMLDialogElement>(null);
  const bodyRef = useRef<HTMLDivElement>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const headingId = useId();
  const words = useMemo(() => searchWords(query), [query]);
  const finding = words.length > 0;
  const results = useMemo(() => findTopics(words), [words]);
  const capped = results.length > resultLimit;
  const entry = useMemo(() => topic ? getGlossaryEntry(topic) : undefined, [topic]);
  const previousTopic = history[history.length - 1];
  const previous = previousTopic ? getGlossaryEntry(previousTopic) : undefined;
  const workflows = useMemo(() => entry?.workflowTopics?.flatMap(key => {
    const concept = getGlossaryEntry(key);
    return concept ? [{ key, term: concept.term, description: concept.shortDefinition }] : [];
  }), [entry]);
  const related = useMemo(() => entry?.relatedConcepts.flatMap(key => {
    const concept = getGlossaryEntry(key);
    return concept && !entry.workflowTopics?.includes(key) ? [{ key, term: concept.term }] : [];
  }), [entry]);

  function openTopic(key: string) {
    setQuery("");
    if (topic === key) {
      headingRef.current?.focus({ preventScroll: true });
      bodyRef.current?.scrollTo({ top: 0, behavior: "instant" });
      return;
    }
    if (topic) setHistory(current => [...current, topic]);
    setTopic(key);
  }

  function goBack() {
    setQuery("");
    setHistory(current => current.slice(0, -1));
    setTopic(previousTopic);
  }

  useEffect(() => {
    const panel = panelRef.current;
    if (!panel) return;
    const opener = document.activeElement;
    panel.showModal();
    return () => {
      panel.close();
      if (opener instanceof HTMLElement && opener.isConnected) opener.focus({ preventScroll: true });
    };
  }, []);

  useEffect(() => {
    bodyRef.current?.scrollTo({ top: 0, behavior: "instant" });
    headingRef.current?.focus({ preventScroll: true });
  }, [topic]);

  return <dialog ref={panelRef} className="pl-drawer pl-learn" aria-labelledby={headingId}
    onCancel={event => { event.preventDefault(); setTopic(null); }}
    onClick={event => { if (event.target === event.currentTarget) setTopic(null); }}>
    <div className="pl-drawer__head">
      <h2 id={headingId} ref={headingRef} tabIndex={-1} className="min-w-0 break-words font-semibold">
        {entry?.term ?? "Learn"}
      </h2>
      <button type="button" className="pl-icon-button shrink-0" aria-label="Close learn panel"
        onClick={() => setTopic(null)}><Icon name="close" size={16} /></button>
    </div>

    <form className="pl-learn__search" role="search" aria-label="Learn topics" onSubmit={event => {
      event.preventDefault();
      if (results[0]) openTopic(results[0].key);
    }}>
      <Icon name="search" size={15} />
      <input type="search" aria-label="Find a Learn topic" placeholder="Find a Learn topic" value={query}
        autoComplete="off" enterKeyHint="search" onChange={event => {
          setQuery(event.target.value);
          bodyRef.current?.scrollTo({ top: 0, behavior: "instant" });
        }} />
    </form>

    <div className="pl-drawer__body pl-learn__body" ref={bodyRef}>
      {previous && <button type="button" className="pl-button pl-learn__back" onClick={goBack}>Back to {previous.term}</button>}
      <p role="status" className={finding && (!results.length || capped) ? "pl-learn__search-status" : "sr-only"}>
        {finding && (capped ? `Showing ${resultLimit} of ${results.length} matching topics.` :
          results.length ? `${results.length} ${results.length === 1 ? "topic matches" : "topics match"}.` : "No matching topics.")}
      </p>
      {finding ? (results.length > 0 && <section aria-label="Matching Learn topics">
        <TopicList topics={results.slice(0, resultLimit)} id={headingId} onOpen={openTopic} />
      </section>) : entry ? <>
        <p className="pl-learn__definition">{entry.shortDefinition}</p>
        {workflows && workflows.length > 0 && <section>
          <h3>Topics</h3>
          <TopicList topics={workflows} id={headingId} onOpen={openTopic} />
        </section>}
        <MarkdownCopy>{entry.deepDefinition}</MarkdownCopy>
        {entry.labContext && <section>
          <h3>In the lab</h3>
          <MarkdownCopy>{entry.labContext}</MarkdownCopy>
        </section>}
        {entry.academicResources && entry.academicResources.length > 0 && <section aria-labelledby={`${headingId}-academic`}>
          <h3 id={`${headingId}-academic`}>CUDA-Q Academic</h3>
          <ul className="pl-learn__references">
            {entry.academicResources.map(resource => <li key={resource.url}>
              <a href={resource.url} target="_blank" rel="noopener noreferrer">{resource.label}</a>
            </li>)}
          </ul>
        </section>}
        {entry.keyEquations && entry.keyEquations.length > 0 && <section>
          <h3>Key equations</h3>
          <div className="pl-learn__equations">
            {entry.keyEquations.map((equation, index) => <div key={index}
              dangerouslySetInnerHTML={{ __html: renderEquation(equation) }} />)}
          </div>
        </section>}
        {entry.typicalValues && <section>
          <h3>Typical values</h3>
          <MarkdownCopy>{entry.typicalValues}</MarkdownCopy>
        </section>}
        {entry.commonPitfalls && <section>
          <h3>Common pitfalls</h3>
          <MarkdownCopy>{entry.commonPitfalls}</MarkdownCopy>
        </section>}
        {related && related.length > 0 && <section>
          <h3>Related concepts</h3>
          <ul className="flex flex-wrap gap-2">
            {related.map(({ key, term }) => <li key={key}>
              <button type="button" className="pl-button" onClick={() => openTopic(key)}>{term}</button>
            </li>)}
          </ul>
        </section>}
        {entry.references && entry.references.length > 0 && <section>
          <h3>References</h3>
          <ul className="pl-learn__references">
            {entry.references.map(({ label, url }) => <li key={label}>
              {url ? <a href={url} target="_blank" rel="noopener noreferrer">{label}</a> : label}
            </li>)}
          </ul>
        </section>}
      </> : <p>No help is available for this topic.</p>}
    </div>
  </dialog>;
}
