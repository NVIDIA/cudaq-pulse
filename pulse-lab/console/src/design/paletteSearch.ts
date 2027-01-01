// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

type SearchItem = { label: string; group: string; hint?: string; keywords?: string; aliases?: readonly string[] };

function normalize(value = "") {
  return value.toLowerCase().normalize("NFKD").replace(/\p{M}/gu, "")
    .replace(/\bi\s*\/\s*q\b/g, "iq")
    .replace(/(\p{L})['’]s\b/gu, "$1")
    .replace(/(\p{L})(\p{N})/gu, "$1 $2").replace(/(\p{N})(\p{L})/gu, "$1 $2")
    .replace(/[^\p{L}\p{N}]+/gu, " ").trim();
}

function closeWord(word: string, term: string) {
  if (term.length < 4 || Math.abs(word.length - term.length) > 1) return false;
  let index = 0;
  while (index < term.length && word[index] === term[index]) index++;
  if (word.length > term.length) return word.slice(index + 1) === term.slice(index);
  if (word.length < term.length) return word.slice(index) === term.slice(index + 1);
  return word.slice(index + 1) === term.slice(index + 1) ||
    (word[index] === term[index + 1] && word[index + 1] === term[index] && word.slice(index + 2) === term.slice(index + 2));
}

function wordScore(words: string[], term: string, weight: number) {
  if (words.includes(term)) return weight;
  if (words.some(word => word.startsWith(term))) return weight - 8;
  if (term.length >= 3 && words.some(word => word.includes(term))) return weight - 17;
  if (words.some(word => closeWord(word, term))) return weight - 25;
  return 0;
}

export function searchPalette<T extends SearchItem>(items: T[], query: string) {
  const text = normalize(query);
  const needle = text.replace(/^(?:how (?:do|can) i|where (?:do|can) i(?: find| see)?|show(?: me)?|take me to|find) /, "")
    .replace(/\b(?:a|an|the) (?=\p{L})/gu, "");
  if (!needle) return items.slice(0, 60);
  const terms = [...new Set(needle.split(" "))];
  return items.map(item => {
    const label = normalize(item.label);
    const hint = normalize(item.hint);
    const words = label.split(" ");
    const metadata = normalize([item.hint, item.keywords, ...(item.aliases ?? [])].filter(Boolean).join(" ")).split(" ");
    const group = normalize(item.group).split(" ");
    let score = 0;
    for (const term of terms) {
      const match = Math.max(wordScore(words, term, 80), wordScore(metadata, term, 50), wordScore(group, term, 32));
      if (!match) return { item, score: 0 };
      score += match;
    }
    if (label === needle) score += 120;
    else if (hint === needle) score += 110;
    else if (label.startsWith(needle)) score += 40;
    if (item.aliases?.includes(needle)) score += 70;
    return { item, score };
  }).filter(entry => entry.score > 0).sort((left, right) => right.score - left.score).slice(0, 60).map(entry => entry.item);
}
