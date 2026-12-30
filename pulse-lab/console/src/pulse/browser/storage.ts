// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { WorkspaceRecord } from "../workspaceTransfer";

// Increment when the saved history projection changes.
const runSummaryDirectory = "job-summary/1/";

function result<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

let connection: Promise<IDBDatabase> | undefined;
function database() {
  connection ??= Promise.resolve().then(() => {
    const request = indexedDB.open("cudaq-pulse-lab", 1);
    request.onupgradeneeded = () => request.result.createObjectStore("documents");
    return result(request);
  }).then(db => {
    db.onversionchange = () => { db.close(); connection = undefined; };
    db.onclose = () => { connection = undefined; };
    return db;
  }).catch(error => { connection = undefined; throw error; });
  return connection;
}

type WorkspaceFile = { path: string; revision: string };
type ExpectedFile = { path: string; revision: string | null; conflict: () => never };

export class BrowserStore {
  private readonly base: string;
  private readonly prefix: string;
  private readonly scope?: string;

  constructor(scope?: string) {
    this.base = new URL(import.meta.env.BASE_URL, location.href).pathname + "\0";
    this.prefix = this.base + (scope ? scope + "\0" : "");
    this.scope = scope;
  }

  async get<T>(key: string): Promise<T | undefined> {
    const db = await database();
    return result(db.transaction("documents").objectStore("documents").get(this.prefix + key));
  }

  async getMany<T>(keys: string[]): Promise<Array<T | undefined>> {
    const db = await database();
    const store = db.transaction("documents").objectStore("documents");
    return Promise.all(keys.map(key => result<T | undefined>(store.get(this.prefix + key))));
  }

  async list<T>(directory: string, matches?: (name: string) => boolean): Promise<T[]> {
    const db = await database();
    const prefix = this.prefix + directory;
    const store = db.transaction("documents").objectStore("documents");
    const range = IDBKeyRange.bound(prefix, prefix + "\uffff");
    if (!matches) return result(store.getAll(range));
    const keys = await result(store.getAllKeys(range));
    return Promise.all(keys.filter(key => matches(String(key).slice(prefix.length))).map(key => result<T>(store.get(key))));
  }

  async keys(directory: string) {
    const db = await database();
    const prefix = this.prefix + directory;
    const keys = await result(db.transaction("documents").objectStore("documents")
      .getAllKeys(IDBKeyRange.bound(prefix, prefix + "\uffff")));
    return keys.map(key => String(key).slice(prefix.length));
  }

  async projectSnapshot<T, F>(id = this.scope) {
    const db = await database();
    const store = db.transaction("documents").objectStore("documents");
    const prefix = this.base + (id ? id + "\0" : "");
    const range = (directory: string) => IDBKeyRange.bound(prefix + directory, prefix + directory + "\uffff");
    const [entry, files, calibration, ...history] = await Promise.all([
      id?.startsWith("project-") ? result<T | undefined>(store.get(this.base + "workspace/" + id)) : undefined,
      result<F[]>(store.getAll(range("file/"))),
      result<unknown>(store.get(prefix + "calibrations")),
      ...["job/", "archive/", "archive-artifact/", "source-capture/"].map(async directory => {
        const [keys, values] = await Promise.all([result(store.getAllKeys(range(directory))), result(store.getAll(range(directory)))]);
        return keys.map((key, index): WorkspaceRecord => ({ key: String(key).slice(prefix.length), value: values[index] }));
      }),
    ]);
    const records = history.flat();
    if (calibration !== undefined) records.push({ key: "calibrations", value: calibration });
    return { entry, files, records };
  }

  private async write<T>(apply: (store: IDBObjectStore) => Promise<T> | T): Promise<T> {
    const db = await database();
    const transaction = db.transaction("documents", "readwrite");
    const completed = new Promise<void>((resolve, reject) => {
      transaction.oncomplete = () => resolve();
      transaction.onabort = () => reject(transaction.error);
    });
    try {
      const value = await apply(transaction.objectStore("documents"));
      await completed;
      return value;
    } catch (error) {
      try { transaction.abort(); }
      catch { /* A failed request may already have aborted the transaction. */ }
      await completed.catch(() => undefined);
      throw error;
    }
  }

  private async requireWorkspace(store: IDBObjectStore) {
    if (this.scope?.startsWith("project-") && !await result(store.get(`${this.base}workspace/${this.scope}`))) {
      throw new Error("This browser workspace was removed.");
    }
  }

  update<T>(key: string, change: (current: T | undefined) => T): Promise<T> {
    return this.write(async store => {
      await this.requireWorkspace(store);
      const updated = change(await result(store.get(this.prefix + key)));
      store.put(updated, this.prefix + key);
      return updated;
    });
  }

  runSummaries<T>() {
    return this.list<T>(runSummaryDirectory);
  }

  cacheRunSummaries<T extends { id: string }>(summaries: T[]) {
    return this.write(async store => {
      await this.requireWorkspace(store);
      for (const summary of summaries) store.put(summary, this.prefix + runSummaryDirectory + summary.id);
    });
  }

  private async replaceFiles(store: IDBObjectStore, expected: ExpectedFile[], files: WorkspaceFile[]) {
    const saved = await Promise.all(expected.map(input => result<WorkspaceFile | undefined>(store.get(this.prefix + "file/" + input.path))));
    expected.forEach((input, index) => {
      if ((saved[index]?.revision ?? null) !== input.revision) input.conflict();
    });
    for (const file of files) store.put(file, this.prefix + "file/" + file.path);
  }

  writeFiles<T extends WorkspaceFile>(expected: ExpectedFile[], files: T[]) {
    return this.write(async store => {
      await this.requireWorkspace(store);
      await this.replaceFiles(store, expected, files);
    });
  }

  updateWithFiles<T, F extends WorkspaceFile>(
    key: string, change: (current: T | undefined) => T, expected: ExpectedFile[], files: F[],
  ): Promise<T> {
    return this.write(async store => {
      await this.requireWorkspace(store);
      const entry = change(await result(store.get(this.prefix + key)));
      await this.replaceFiles(store, expected, files);
      store.put(entry, this.prefix + key);
      return entry;
    });
  }

  seedFiles<T extends WorkspaceFile>(files: T[], options?: { requireMatch: true; capture?: { key: string; value: unknown } }) {
    return this.write(async store => {
      await this.requireWorkspace(store);
      const keys = files.map(file => this.prefix + "file/" + file.path);
      const records = await Promise.all(keys.map(key => result<WorkspaceFile | undefined>(store.get(key))));
      if (options?.requireMatch && records.some(Boolean) &&
          records.some((record, index) => record?.revision !== files[index].revision)) return false;
      files.forEach((file, index) => {
        if (records[index] === undefined) store.add(file, keys[index]);
      });
      const capture = options?.capture;
      if (capture) {
        const key = this.prefix + capture.key;
        if (await result(store.get(key)) === undefined) store.add(capture.value, key);
      }
      return true;
    });
  }

  createWorkspace(entry: { id: string }, files: Array<{ path: string }>, history: WorkspaceRecord[] = []) {
    return this.write(store => {
      store.add(entry, `${this.base}workspace/${entry.id}`);
      const prefix = `${this.base}${entry.id}\0`;
      for (const file of files) store.add(file, prefix + "file/" + file.path);
      for (const { key, value } of history) store.add(value, prefix + key);
    });
  }

  saveRecording<T>(id: string, metadata: T, artifact: { text: string; revision: string }) {
    return this.write(async store => {
      await this.requireWorkspace(store);
      const key = this.prefix + "archive/" + id;
      if (await result(store.get(key))) return;
      store.add(metadata, key);
      store.add(artifact, this.prefix + "archive-artifact/" + id);
    });
  }

  removeWorkspace(id: string) {
    const key = `${this.base}workspace/${id}`;
    const prefix = `${this.base}${id}\0`;
    return this.write(async store => {
      if (!await result(store.get(key))) return false;
      store.delete(IDBKeyRange.bound(prefix, prefix + "\uffff"));
      store.delete(key);
      return true;
    });
  }
}
