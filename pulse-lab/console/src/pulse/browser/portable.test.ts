// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import golden from "./__fixtures__/share-links.json";
import plaquette from "./__fixtures__/plaquette-share.json";
import { decodeShare, encodeShare, portableExperiment, shareLinkLimit, shareRoute, sharedRunHash,
  starterExampleShare } from "./portable";

async function deflate(bytes: Uint8Array) {
  const stream = new ReadableStream<Uint8Array>({ start(controller) { controller.enqueue(bytes); controller.close(); } })
    .pipeThrough(new CompressionStream("deflate-raw") as TransformStream<Uint8Array, Uint8Array>);
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function base64url(bytes: Uint8Array) {
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

const utf8 = (text: string) => new TextEncoder().encode(text);

const payloadOf = (hash: string) => new URLSearchParams((sharedRunHash(hash) ?? hash).split("?")[1]).get("share")!;

describe("share links", () => {
  it.each(golden.links)("opens the golden link: $name", async ({ hash, document }) => {
    const opened = JSON.parse(await decodeShare(payloadOf(hash)));
    expect(opened).toEqual(document);
    expect(portableExperiment(opened).recipe.name).toBe(document.recipe.name);
  });

  it("writes a compressed, versioned link that opens to the same document", async () => {
    const document = JSON.stringify(golden.links[0].document);
    const link = (await encodeShare(document))!;
    expect(link).toMatch(/^2\.[A-Za-z0-9_-]+$/);
    // About half the length of the same document in a link made before versions.
    expect(link.length).toBeLessThan(0.6 * base64url(utf8(document)).length);
    expect(await decodeShare(link)).toBe(document);
    expect(shareRoute(link)).toBe(`/s/2/${link.slice(2)}`);
    expect(sharedRunHash(`#${shareRoute(link)}`)).toBe(`#/run?share=${link}`);
  });

  it("links a 5.3 KB plaquette document in under 1,600 characters", async () => {
    const document = JSON.stringify(plaquette.document);
    expect(document.length).toBeGreaterThan(5_200);
    expect(document.length).toBeLessThan(5_500);
    const link = (await encodeShare(document))!;
    expect(link.length).toBeLessThan(1_600);
    expect(await decodeShare(link)).toBe(document);
  });

  it("keeps non-ASCII text exact", async () => {
    const document = JSON.stringify({ note: "Ω · 50 µs · ✓" });
    expect(await decodeShare((await encodeShare(document))!)).toBe(document);
  });

  it("writes no link past the length limit", async () => {
    let state = 1;
    const noise = Array.from({ length: 20_000 }, () => (state = (state * 48271) % 2147483647).toString(36)).join("");
    expect(await encodeShare(JSON.stringify({ noise }))).toBeUndefined();
    await expect(decodeShare(`2.${"A".repeat(shareLinkLimit)}`)).rejects.toThrow("The Pulse Lab share link is invalid.");
  });

  it("refuses a link that expands past the bundle limit", async () => {
    const bomb = base64url(await deflate(new Uint8Array(6 * 1024 * 1024).fill(32)));
    expect(bomb.length).toBeLessThan(shareLinkLimit);
    await expect(decodeShare(`2.${bomb}`)).rejects.toThrow("expands past the 5 MiB bundle limit");
  });

  it("names a link format from a newer Lab", async () => {
    await expect(decodeShare("3.AAAA")).rejects.toThrow("uses link format 3. Open it in a newer Pulse Lab.");
  });

  it("checks the length before reading a version, and never echoes a long one", async () => {
    const huge = `${"9".repeat(shareLinkLimit)}.AAAA`;
    const error = await decodeShare(huge).catch((reason: Error) => reason);
    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).toBe("The Pulse Lab share link is invalid.");
    await expect(decodeShare("99999.AAAA")).rejects.toThrow("The Pulse Lab share link is invalid.");
  });

  it.each([
    ["characters outside base64url", async () => "2.abc+def"],
    ["a truncated stream", async () =>
      "2." + base64url((await deflate(utf8(JSON.stringify(golden.links[0].document)))).subarray(0, 200))],
    ["invalid UTF-8", async () => "2." + base64url(await deflate(new Uint8Array([0xff, 0xfe])))],
    ["an old link that is too long", async () => "A".repeat(8001)],
    ["an old link that is not base64url", async () => "not/base64"],
    ["a version before the first versioned format", async () => "1.AAAA"],
    ["a version number of more than three digits", async () => "0002.AAAA"],
    ["a dotted value that is not a version", async () => "abc.def"],
  ])("refuses %s", async (_, payload) => {
    await expect(decodeShare(await payload())).rejects.toThrow("The Pulse Lab share link is invalid.");
  });

  it("routes only versioned share hashes to the Run view", () => {
    expect(sharedRunHash("#/s/2/abc_-9")).toBe("#/run?share=2.abc_-9");
    expect(sharedRunHash("#/s/2/abc/")).toBe("#/run?share=2.abc");
    expect(sharedRunHash("#/run?share=abc")).toBeUndefined();
    expect(sharedRunHash("#/s/two/abc")).toBeUndefined();
    expect(sharedRunHash("#/s/2/a.b")).toBeUndefined();
    expect(shareRoute(starterExampleShare)).toBe("/run?share=starter-example");
  });
});
