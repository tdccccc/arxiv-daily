import { describe, expect, it, vi } from "vitest";
import type { StorageAdapter, StorageEntry } from "../src/core/adapters";
import {
  FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION,
  createFullTextKnowledgeBasePaperPath,
  type FullTextKnowledgeBaseManifest,
  type FullTextPaperDocument,
  type FullTextPaperKnowledgeRecord,
} from "../src/library/fulltext/knowledge-base";
import {
  FullTextKnowledgeBaseFileStore,
  FullTextKnowledgeBaseStoreError,
} from "../src/library/fulltext/knowledge-base-store";
import { indexPersonalLibraryFullText } from "../src/library/fulltext/index-orchestration";
import { buildFullTextGeneration, type GenerationObjectSpool } from "../src/library/fulltext/generation-index-builder";
import { blockObjectChecksum } from "../src/library/fulltext/generation-index-format";
import { createEmptyPersonalLibraryCatalog } from "../src/library/personal-library-catalog";
import { DEFAULT_SETTINGS } from "../src/settings/defaults";

const scope = `sha256:${"a".repeat(64)}`;
const identification = `sha256:${"b".repeat(64)}`;
const otherScope = `sha256:${"c".repeat(64)}`;
const textHash = `sha256:${"e".repeat(64)}`;
const firstTime = new Date("2026-08-05T09:00:00.000Z");
const secondTime = new Date("2026-08-05T10:00:00.000Z");
const directory = `arxiv-daily/.index/personal-library-knowledge-base/${"a".repeat(64)}/${"b".repeat(64)}`;
const manifestPath = `${directory}/manifest.json`;
const manifestBackupPath = `${manifestPath}.backup`;
const papersDirectory = `${directory}/papers`;

function makeStorage(atomic = true) {
  const files: Record<string, string> = {};
  const dirs = new Set<string>();
  let atomicImplementation: ((path: string, content: string) => Promise<void>) | null = null;
  const normalizePath = vi.fn((path: string) => path.replace(/\\/g, "/")
    .replace(/\/+/g, "/").replace(/^\/+|\/+$/g, ""));
  const writeTextAtomic = vi.fn(async (path: string, content: string) => {
    if (atomicImplementation) return await atomicImplementation(path, content);
    files[path] = content;
  });
  const list = vi.fn(async (dir: string): Promise<StorageEntry[]> => {
    const prefix = dir.endsWith("/") ? dir : `${dir}/`;
    const entries = new Map<string, StorageEntry>();
    for (const path of dirs) {
      if (path.startsWith(prefix)) {
        const segment = path.slice(prefix.length).split("/")[0];
        if (segment) entries.set(`${dir}/${segment}`, { path: `${dir}/${segment}`, type: "folder" });
      }
    }
    for (const path of Object.keys(files)) {
      if (path.startsWith(prefix)) {
        const rest = path.slice(prefix.length);
        if (rest.includes("/")) {
          const segment = rest.split("/")[0]!;
          entries.set(`${dir}/${segment}`, { path: `${dir}/${segment}`, type: "folder" });
        } else {
          entries.set(path, { path, type: "file" });
        }
      }
    }
    return [...entries.values()];
  });
  const storage: StorageAdapter = {
    normalizePath,
    readText: vi.fn(async (path) => {
      if (!(path in files)) throw new Error(`unreadable ${path}`);
      return files[path]!;
    }),
    writeText: vi.fn(async (path, content) => { files[path] = content; }),
    ...(atomic ? { writeTextAtomic } : {}),
    exists: vi.fn(async (path) => path in files || dirs.has(path)),
    mkdir: vi.fn(async (path) => { dirs.add(path); }),
    remove: vi.fn(async (path) => { delete files[path]; dirs.delete(path); }),
    rename: vi.fn(async (from, to) => { files[to] = files[from]!; delete files[from]; }),
    list,
  };
  return {
    files, storage, writeTextAtomic,
    setAtomicImplementation(value: typeof atomicImplementation) { atomicImplementation = value; },
  };
}

function store(
  storage: StorageAdapter,
  now = () => secondTime,
  onWarning?: (message: string, error?: unknown) => void,
) {
  return new FullTextKnowledgeBaseFileStore(
    storage, DEFAULT_SETTINGS.output, scope, identification, { now, onWarning },
  );
}

function readyRecord(paperKey: string): FullTextPaperKnowledgeRecord {
  return {
    paperKey,
    status: "ready",
    modelId: "multilingual-e5-small-q8",
    dimension: 384,
    textHash,
    filePaths: ["library/paper.pdf"],
    observationFingerprints: [scope],
    chunkCount: 2,
    updatedAt: firstTime.toISOString(),
  };
}

function manifest(overrides: Partial<FullTextKnowledgeBaseManifest> = {}): FullTextKnowledgeBaseManifest {
  return {
    schemaVersion: FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION,
    revision: 99,
    scopeFingerprint: scope,
    identificationFingerprint: identification,
    modelId: "multilingual-e5-small-q8",
    dimension: 384,
    updatedAt: firstTime.toISOString(),
    papers: {},
    ...overrides,
  };
}

function paperDocument(overrides: Partial<FullTextPaperDocument> = {}): FullTextPaperDocument {
  return {
    schemaVersion: FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION,
    paperKey: "arxiv:2403.19236",
    modelId: "multilingual-e5-small-q8",
    dimension: 4,
    textHash,
    filePaths: ["library/paper.pdf"],
    observationFingerprints: [scope],
    chunks: [
      { index: 0, page: 1, text: "First chunk" },
      { index: 1, page: 1, text: "Second chunk" },
    ],
    vectors: new Float32Array([0.1, -0.2, 0.3, 0.4, 1.0, 2.0, -3.0, 4.5]),
    updatedAt: firstTime.toISOString(),
    ...overrides,
  };
}

function parse<T>(raw: string | undefined): T {
  if (!raw) throw new Error("missing document");
  return JSON.parse(raw) as T;
}

function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => { resolve = done; });
  return { promise, resolve };
}

describe("construction and identity binding", () => {
  it("validates bound fingerprints before path normalization or I/O", () => {
    const memory = makeStorage();
    expect(() => new FullTextKnowledgeBaseFileStore(
      memory.storage, DEFAULT_SETTINGS.output, "bad", identification,
    )).toThrow(expect.objectContaining({ code: "invalid" }));
    expect(() => new FullTextKnowledgeBaseFileStore(
      memory.storage, DEFAULT_SETTINGS.output, scope, "sha256:not-hex",
    )).toThrow(expect.objectContaining({ code: "invalid", name: "FullTextKnowledgeBaseStoreError" }));
    expect(memory.storage.normalizePath).not.toHaveBeenCalled();
  });

  it("exposes the sharded paths bound to the constructed identity", () => {
    const memory = makeStorage();
    expect(store(memory.storage).paths).toEqual({
      directory,
      manifest: { directory, documentPath: manifestPath, backupPath: manifestBackupPath },
      papersDirectory,
    });
  });

  it("rejects a manifest bound to a different identity as invalid", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    await expect(kb.replaceManifest({ ...manifest(), scopeFingerprint: otherScope }, 0))
      .rejects.toMatchObject({ code: "invalid" });
    await expect(kb.replaceManifest({ ...manifest(), identificationFingerprint: otherScope }, 0))
      .rejects.toMatchObject({ code: "invalid" });
    expect(memory.files).toEqual({});
  });
});

describe("manifest lifecycle", () => {
  it("returns an unpersisted empty manifest and first replace writes revision one", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    const empty = await kb.loadManifest();
    expect(empty).toEqual({
      schemaVersion: FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION,
      revision: 0,
      scopeFingerprint: scope,
      identificationFingerprint: identification,
      modelId: "",
      dimension: 0,
      updatedAt: secondTime.toISOString(),
      papers: {},
    });
    expect(memory.files).toEqual({});
    const saved = await kb.replaceManifest(
      { ...empty, modelId: "multilingual-e5-small-q8", dimension: 384 }, 0,
    );
    expect(saved).toMatchObject({
      revision: 1,
      modelId: "multilingual-e5-small-q8",
      dimension: 384,
      papers: {},
    });
    expect(memory.writeTextAtomic.mock.calls.map(([path]) => path)).toEqual([
      manifestBackupPath, manifestPath,
    ]);
    await expect(kb.loadManifest()).resolves.toEqual(saved);
  });

  it("rejects an empty modelId or dimension in the first replace", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    await expect(kb.replaceManifest(manifest({ modelId: "", dimension: 0 }), 0))
      .rejects.toMatchObject({ code: "invalid" });
    await expect(kb.replaceManifest(manifest({ modelId: "model-x" }), -1))
      .rejects.toMatchObject({ code: "invalid" });
    expect(memory.files).toEqual({});
  });

  it("rejects stale replacements with currentRevision and succeeds after correction", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    await kb.replaceManifest(manifest(), 0);
    const next = manifest({ papers: { "arxiv:2403.19236": readyRecord("arxiv:2403.19236") } });
    const caught = await kb.replaceManifest(next, 0).catch((caught) => caught);
    expect(caught).toBeInstanceOf(FullTextKnowledgeBaseStoreError);
    expect(caught).toMatchObject({
      code: "stale", expectedRevision: 0, currentRevision: 1, name: "FullTextKnowledgeBaseStoreError",
    });
    const saved = await kb.replaceManifest(next, 1);
    expect(saved).toMatchObject({ revision: 2 });
    await expect(kb.loadManifest()).resolves.toEqual(saved);
  });

  it("accepts stale equal replay idempotently without incrementing or writing", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    const first = await kb.replaceManifest(manifest(), 0);
    memory.writeTextAtomic.mockClear();
    const replayed = await kb.replaceManifest(
      { ...first, revision: 0, updatedAt: "2000-01-01T00:00:00.000Z" }, 0,
    );
    expect(replayed).toEqual(first);
    expect(memory.writeTextAtomic).not.toHaveBeenCalled();
    await expect(kb.loadManifest()).resolves.toEqual(first);
  });

  it("makes a committed-then-thrown first replace retry idempotent", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    memory.setAtomicImplementation(async (path, content) => {
      memory.files[path] = content;
      if (path === manifestPath) throw new Error("response lost");
    });
    await expect(kb.replaceManifest(manifest(), 0)).rejects.toMatchObject({ code: "save-failed" });
    memory.setAtomicImplementation(null);
    memory.writeTextAtomic.mockClear();
    await expect(kb.replaceManifest(manifest(), 0)).resolves.toMatchObject({ revision: 1 });
    expect(memory.writeTextAtomic).not.toHaveBeenCalled();
  });

  it("makes a committed-then-thrown second replace retry idempotent", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    const first = await kb.replaceManifest(manifest(), 0);
    const requested = manifest({ papers: { "arxiv:2403.19236": readyRecord("arxiv:2403.19236") } });
    memory.setAtomicImplementation(async (path, content) => {
      memory.files[path] = content;
      if (path === manifestPath) throw new Error("response lost");
    });
    await expect(kb.replaceManifest(requested, first.revision)).rejects.toMatchObject({ code: "save-failed" });
    memory.setAtomicImplementation(null);
    memory.writeTextAtomic.mockClear();
    await expect(kb.replaceManifest(requested, first.revision)).resolves.toMatchObject({ revision: 2 });
    expect(memory.writeTextAtomic).not.toHaveBeenCalled();
  });

  it("rotates the prior primary into the backup and never resurrects it as primary", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    const first = await kb.replaceManifest(manifest(), 0);
    const second = await kb.replaceManifest(
      manifest({ papers: { "arxiv:2403.19236": readyRecord("arxiv:2403.19236") } }), 1,
    );
    expect(parse<FullTextKnowledgeBaseManifest>(memory.files[manifestBackupPath])).toEqual(first);
    expect(parse<FullTextKnowledgeBaseManifest>(memory.files[manifestPath])).toEqual(second);
  });

  it("keeps updatedAt monotonic across a backward clock", async () => {
    const memory = makeStorage();
    let now = secondTime;
    const kb = store(memory.storage, () => now);
    const first = await kb.replaceManifest(manifest(), 0);
    now = new Date("2020-01-01T00:00:00.000Z");
    const second = await kb.replaceManifest(
      manifest({ papers: { "arxiv:2403.19236": readyRecord("arxiv:2403.19236") } }), 1,
    );
    expect(second.updatedAt).toBe(first.updatedAt);
  });

  it("rejects a model switch while papers exist and allows it after removeAll", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    await kb.replaceManifest(
      manifest({ papers: { "arxiv:2403.19236": readyRecord("arxiv:2403.19236") } }), 0,
    );
    const switched = manifest({
      modelId: "other-model-q8",
      papers: { "arxiv:2403.19236": { ...readyRecord("arxiv:2403.19236"), modelId: "other-model-q8" } },
    });
    await expect(kb.replaceManifest(switched, 1)).rejects.toMatchObject({ code: "invalid" });
    await kb.removeAll();
    const rebuilt = await kb.replaceManifest({ ...manifest(), modelId: "other-model-q8" }, 0);
    expect(rebuilt).toMatchObject({ revision: 1, modelId: "other-model-q8" });
  });

  it("stages a different model without changing the committed paper until manifest promotion", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    const oldDocument = paperDocument();
    const key = oldDocument.paperKey;
    const oldRecord = { ...readyRecord(key), dimension: oldDocument.dimension };
    await kb.savePaper(oldDocument);
    await kb.replaceManifest(manifest({ dimension: 4, papers: { [key]: oldRecord } }), 0);
    const oldManifestBytes = memory.files[manifestPath];
    const oldManifest = await kb.loadManifest();
    const newDocument = { ...oldDocument, modelId: "other-model", dimension: 8, vectors: new Float32Array(16) };

    await kb.savePaper(newDocument);

    // Cancellation or failure before promotion must leave the old model usable.
    expect(memory.files[manifestPath]).toBe(oldManifestBytes);
    expect((await kb.loadPaper(key))?.modelId).toBe(oldDocument.modelId);
    const switched = await kb.replaceManifest(manifest({
      modelId: newDocument.modelId,
      dimension: 8,
      paperStorage: "model-scoped",
      papers: { [key]: { ...oldRecord, modelId: newDocument.modelId, dimension: 8 } },
    }), 1);
    expect(switched.modelId).toBe("other-model");
    expect((await store(memory.storage).loadPaper(key))?.dimension).toBe(8);
    expect((await kb.loadPaper(key, oldManifest))?.dimension).toBe(4);
    expect(memory.files[manifestBackupPath]).toBe(oldManifestBytes);
  });

  it("reports an unknown future manifest version as incompatible without repairing or overwriting", async () => {
    const memory = makeStorage();
    memory.files[manifestPath] = `${JSON.stringify({ ...manifest(), schemaVersion: 3 }, null, 2)}\n`;
    await expect(store(memory.storage).loadManifest())
      .rejects.toMatchObject({ code: "incompatible" });
    expect(memory.writeTextAtomic).not.toHaveBeenCalled();
  });

  it("rejects a persisted manifest with a different identity as incompatible", async () => {
    const memory = makeStorage();
    memory.files[manifestPath] = `${JSON.stringify({ ...manifest(), scopeFingerprint: otherScope }, null, 2)}\n`;
    await expect(store(memory.storage).loadManifest())
      .rejects.toMatchObject({ code: "incompatible" });
  });
});

describe("manifest durability and recovery", () => {
  it("repairs a corrupt primary from a valid backup and warns", async () => {
    const memory = makeStorage();
    const saved = { ...manifest({ revision: 3 }),
      papers: { "arxiv:2403.19236": readyRecord("arxiv:2403.19236") } };
    memory.files[manifestPath] = "corrupt";
    memory.files[manifestBackupPath] = `${JSON.stringify(saved, null, 2)}\n`;
    const onWarning = vi.fn();
    const loaded = await store(memory.storage, () => secondTime, onWarning).loadManifest();
    expect(loaded).toEqual(saved);
    expect(parse<FullTextKnowledgeBaseManifest>(memory.files[manifestPath])).toEqual(saved);
    expect(onWarning).toHaveBeenCalledTimes(1);
    expect(onWarning.mock.calls[0]![0]).toContain("recovered from backup");
  });

  it("treats corrupt primary and backup as corrupt-or-unreadable", async () => {
    const memory = makeStorage();
    memory.files[manifestPath] = "bad";
    memory.files[manifestBackupPath] = "also bad";
    await expect(store(memory.storage).loadManifest())
      .rejects.toMatchObject({ code: "corrupt-or-unreadable" });
  });

  it("rejects a valid incompatible backup and fails repairs with repair-failed", async () => {
    const incompatible = makeStorage();
    incompatible.files[manifestPath] = "corrupt";
    incompatible.files[manifestBackupPath] = `${JSON.stringify({ ...manifest(), scopeFingerprint: otherScope }, null, 2)}\n`;
    await expect(store(incompatible.storage).loadManifest())
      .rejects.toMatchObject({ code: "incompatible" });

    const repair = makeStorage();
    repair.files[manifestBackupPath] = `${JSON.stringify(manifest({ revision: 1 }), null, 2)}\n`;
    repair.setAtomicImplementation(async () => { throw new Error("repair failed"); });
    await expect(store(repair.storage).loadManifest())
      .rejects.toMatchObject({ code: "repair-failed" });
  });

  it("fails closed without atomic write support", async () => {
    const memory = makeStorage(false);
    const kb = store(memory.storage);
    await expect(kb.replaceManifest(manifest(), 0))
      .rejects.toMatchObject({ code: "atomic-write-unsupported" });
    await expect(kb.savePaper(paperDocument()))
      .rejects.toMatchObject({ code: "atomic-write-unsupported" });
  });
});

describe("per-paper documents", () => {
  it("round-trips paper documents including title metadata and float vectors", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    const derivation = {
      parser: { id: "fixture-parser", version: "2" },
      chunkerVersion: 2,
      embeddingInputVersion: 1,
    } as const;
    const document = paperDocument({ title: "Extracted Paper Title", titleVersion: 1, derivation });
    await kb.savePaper(document);
    const path = createFullTextKnowledgeBasePaperPath(memory.storage, kb.paths, document.paperKey);
    expect(path).toContain(`${papersDirectory}/`);
    expect(memory.files[path]).toBeDefined();
    const loaded = await kb.loadPaper(document.paperKey);
    expect(loaded).not.toBeNull();
    expect(loaded!.paperKey).toBe(document.paperKey);
    expect(loaded!.title).toBe(document.title);
    expect(loaded!.titleVersion).toBe(document.titleVersion);
    expect(loaded!.derivation).toEqual(derivation);
    expect(loaded!.chunks.map(({ index, page, text }) => ({ index, page, text }))).toEqual(document.chunks);
    expect(loaded!.chunks.every((chunk) => chunk.id && chunk.locator && chunk.derivation)).toBe(true);
    expect(loaded!.vectors).toBeInstanceOf(Float32Array);
    expect(Array.from(loaded!.vectors)).toEqual(Array.from(document.vectors));
    expect(loaded!.updatedAt).toBe(document.updatedAt);
  });

  it("refuses to overwrite a future-schema paper inside the per-paper queue", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    const document = paperDocument();
    const path = createFullTextKnowledgeBasePaperPath(memory.storage, kb.paths, document.paperKey);
    const future = `${JSON.stringify({ schemaVersion: 3, sentinel: "keep" }, null, 2)}\n`;
    memory.files[path] = future;
    await expect(kb.savePaper(document)).rejects.toMatchObject({ code: "incompatible" });
    expect(memory.files[path]).toBe(future);
    expect(memory.writeTextAtomic).not.toHaveBeenCalled();
  });

  it("checks future-schema protection after an earlier queued write completes", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    const document = paperDocument();
    const path = createFullTextKnowledgeBasePaperPath(memory.storage, kb.paths, document.paperKey);
    const gate = deferred();
    let firstWrite = true;
    memory.setAtomicImplementation(async (target, content) => {
      if (target === path && firstWrite) {
        firstWrite = false;
        await gate.promise;
        memory.files[target] = `${JSON.stringify({ schemaVersion: 3, sentinel: "concurrent" }, null, 2)}\n`;
        return;
      }
      memory.files[target] = content;
    });
    const first = kb.savePaper(document);
    const second = kb.savePaper({ ...document, updatedAt: secondTime.toISOString() });
    gate.resolve();
    await first;
    await expect(second).rejects.toMatchObject({ code: "incompatible" });
    expect(parse<any>(memory.files[path])).toMatchObject({ schemaVersion: 3, sentinel: "concurrent" });
  });

  it("writes idempotently without touching the manifest", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    await kb.savePaper(paperDocument());
    memory.writeTextAtomic.mockClear();
    await kb.savePaper(paperDocument({ updatedAt: secondTime.toISOString() }));
    expect(memory.writeTextAtomic).toHaveBeenCalledTimes(1);
    expect(memory.files[manifestPath]).toBeUndefined();
    expect(memory.files[manifestBackupPath]).toBeUndefined();
  });

  it("rejects invalid paper documents without writing", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    const wrongLength = paperDocument();
    wrongLength.vectors = new Float32Array(3);
    await expect(kb.savePaper(wrongLength)).rejects.toMatchObject({ code: "invalid" });
    const reordered = paperDocument();
    reordered.chunks = [{ index: 1, page: 1, text: "Second first" },
      { index: 0, page: 1, text: "First second" }];
    await expect(kb.savePaper(reordered)).rejects.toMatchObject({ code: "invalid" });
    expect(memory.files).toEqual({});
  });

  it("reports an unknown future paper version as incompatible", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    const path = createFullTextKnowledgeBasePaperPath(memory.storage, kb.paths, "arxiv:2403.19236");
    memory.files[path] = `${JSON.stringify({ schemaVersion: 3 }, null, 2)}\n`;
    await expect(kb.loadPaper("arxiv:2403.19236"))
      .rejects.toMatchObject({ code: "incompatible" });
  });

  it("throws a rebuildable corrupt error for an unreadable paper document", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    memory.files[createFullTextKnowledgeBasePaperPath(memory.storage, kb.paths, "arxiv:2403.19236")] = "corrupt";
    const caught = await kb.loadPaper("arxiv:2403.19236").catch((caught) => caught);
    expect(caught).toBeInstanceOf(FullTextKnowledgeBaseStoreError);
    expect(caught).toMatchObject({ code: "corrupt-or-unreadable" });
    expect(String(caught.message)).toContain("rebuild");
  });

  it("returns null for missing papers and removes idempotently", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    await expect(kb.loadPaper("arxiv:9999.99999")).resolves.toBeNull();
    const document = paperDocument();
    await kb.savePaper(document);
    await kb.removePaper(document.paperKey);
    await expect(kb.loadPaper(document.paperKey)).resolves.toBeNull();
    await expect(kb.removePaper(document.paperKey)).resolves.toBeUndefined();
    await expect(kb.removePaper("arxiv:9999.99999")).resolves.toBeUndefined();
  });
});

describe("removeAll", () => {
  it("clears papers and manifest so the store returns to its empty state", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    await kb.replaceManifest(
      manifest({ papers: { "arxiv:2403.19236": readyRecord("arxiv:2403.19236") } }), 0,
    );
    await kb.savePaper(paperDocument());
    await kb.savePaper(paperDocument({ paperKey: "arxiv:2309.11425" }));
    expect(memory.files[manifestPath]).toBeDefined();
    expect(memory.files[manifestBackupPath]).toBeDefined();
    await kb.removeAll();
    expect(memory.files).toEqual({});
    const empty = await kb.loadManifest();
    expect(empty).toMatchObject({ revision: 0, papers: {}, modelId: "", dimension: 0 });
    await expect(kb.loadPaper("arxiv:2403.19236")).resolves.toBeNull();
  });

  it("clears paper files through the manifest fallback when list is unsupported", async () => {
    const memory = makeStorage();
    delete memory.storage.list;
    const kb = store(memory.storage);
    await kb.replaceManifest(
      manifest({ dimension: 4, papers: { "arxiv:2403.19236": { ...readyRecord("arxiv:2403.19236"), dimension: 4 } } }), 0,
    );
    await kb.savePaper(paperDocument());
    await kb.removeAll();
    expect(memory.files).toEqual({});
    await expect(kb.loadPaper("arxiv:2403.19236")).resolves.toBeNull();
  });

  it("tolerates directory removal failure while still removing every file", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    await kb.replaceManifest(manifest(), 0);
    await kb.savePaper(paperDocument());
    memory.storage.remove = vi.fn(async (path) => {
      if (path === papersDirectory || path === directory) return; // host refuses dir removal
      delete memory.files[path];
    });
    await kb.removeAll();
    expect(memory.files).toEqual({});
  });
});

describe("concurrency", () => {
  it("serializes concurrent replacements on the same manifest path without losing updates", async () => {
    const memory = makeStorage();
    const gate = deferred();
    let block = true;
    memory.setAtomicImplementation(async (path, content) => {
      if (path === manifestPath && block) { block = false; await gate.promise; }
      memory.files[path] = content;
    });
    const first = store(memory.storage);
    const second = store(memory.storage);
    const updateA = manifest({ papers: { "arxiv:2403.19236": readyRecord("arxiv:2403.19236") } });
    const updateB = manifest({ papers: { "arxiv:2309.11425": readyRecord("arxiv:2309.11425") } });
    const saving = first.replaceManifest(updateA, 0);
    const concurrent = second.replaceManifest(updateB, 0);
    await Promise.resolve();
    gate.resolve();
    const results = await Promise.allSettled([saving, concurrent]);
    expect(results.filter((result) => result.status === "fulfilled")).toHaveLength(1);
    expect(results.filter((result) => result.status === "rejected")).toHaveLength(1);
    const winner = results.find((result) => result.status === "fulfilled")!;
    expect(winner.value).toMatchObject({ revision: 1 });
    const loser = results.find((result) => result.status === "rejected")!;
    expect(loser.reason).toMatchObject({ code: "stale", expectedRevision: 0, currentRevision: 1 });
    const loaded = await first.loadManifest();
    expect(loaded).toEqual(winner.value);
    expect(Object.keys(loaded.papers)).toEqual(Object.keys(winner.value.papers));
  });

  it("keeps queued operations isolated per path", async () => {
    const memory = makeStorage();
    const kb = store(memory.storage);
    await kb.savePaper(paperDocument());
    await kb.savePaper(paperDocument({ paperKey: "arxiv:2309.11425" }));
    expect(Object.keys(memory.files).filter((path) => path.startsWith(papersDirectory))).toHaveLength(2);
    const a = await kb.loadPaper("arxiv:2403.19236");
    const b = await kb.loadPaper("arxiv:2309.11425");
    expect(a!.paperKey).toBe("arxiv:2403.19236");
    expect(b!.paperKey).toBe("arxiv:2309.11425");
  });
});


describe("model-switch rebuilds with the real file store", () => {
  function fixture() {
    const memory = makeStorage();
    const kb = store(memory.storage);
    const catalog = createEmptyPersonalLibraryCatalog(scope, identification);
    for (const path of ["library/a.pdf", "library/b.pdf"]) catalog.files[path] = {
      path, status: "unresolved", reason: "unrecognized-filename", observationFingerprint: scope,
      updatedAt: firstTime.toISOString(),
    };
    const source = {
      inventory: async () => ({ entries: [], truncated: false }),
      readBinary: async (path: string) => new TextEncoder().encode(path).buffer,
    };
    const extractor = {
      provenance: { id: "fixture", version: "1" },
      extractPdfText: async () => ({ pages: ["Scientific Paper Title\nAbstract\n" + "A scientific abstract with usable text. ".repeat(20)] }),
    };
    const model = (modelId: string, dimension: number) => ({
      modelId, dimension, prefixPolicy: "none" as const,
      embed: async (texts: readonly string[]) => texts.map(() => new Float32Array(dimension).fill(1)),
    });
    const run = (modelId: string, dimension: number, signal?: AbortSignal) => indexPersonalLibraryFullText({
      catalog, source, extractor, embedding: model(modelId, dimension), store: kb, signal,
    });
    return { memory, kb, run };
  }

  it("rebuilds for model and dimension changes, including switching back", async () => {
    const { kb, run } = fixture();
    await run("remote-model", 8);
    for (const [id, dimension] of [["local-model", 4], ["local-model", 6], ["remote-model", 8]] as const) {
      expect(await run(id, dimension)).toMatchObject({ indexed: 2, reused: 0, failed: 0 });
      const current = await kb.loadManifest();
      expect(current).toMatchObject({ modelId: id, dimension, paperStorage: "model-scoped" });
      for (const key of Object.keys(current.papers)) {
        expect(await kb.loadPaper(key, current)).toMatchObject({ modelId: id, dimension });
      }
      expect(await run(id, dimension)).toMatchObject({ indexed: 0, reused: 2, failed: 0 });
    }
  });

  it.each(["cancel", "commit-failure"] as const)("preserves the current index after %s during a model switch", async (failure) => {
    const { memory, kb, run } = fixture();
    await run("remote-model", 8);
    const previous = await kb.loadManifest();
    const bytesBefore = memory.files[manifestPath];
    const controller = new AbortController();
    memory.setAtomicImplementation(async (path, content) => {
      if (failure === "commit-failure" && path === manifestPath) throw new Error("disk full");
      memory.files[path] = content;
      if (failure === "cancel" && path.includes("/models/")) controller.abort("cancel model rebuild");
    });

    await expect(run("local-model", 4, controller.signal)).rejects.toThrow();

    expect(memory.files[manifestPath]).toBe(bytesBefore);
    expect((await kb.loadManifest()).modelId).toBe("remote-model");
    for (const key of Object.keys(previous.papers)) {
      expect(await kb.loadPaper(key, previous)).toMatchObject({ modelId: "remote-model", dimension: 8 });
    }
    memory.setAtomicImplementation(null);
    expect(await run("local-model", 4)).toMatchObject({ indexed: failure === "cancel" ? 1 : 0, reused: failure === "cancel" ? 1 : 2, failed: 0 });
  });
});

describe("same-model update atomicity before manifest CAS (ADR 0013)", () => {
  function memorySpool(): GenerationObjectSpool {
    const objects = new Map<string, Uint8Array>();
    return {
      async put(seed, bytes) {
        const copy = new Uint8Array(bytes);
        objects.set(seed.path, copy);
        return { ...seed, byteLength: copy.byteLength, checksum: blockObjectChecksum(copy) };
      },
      async read(ref) {
        const bytes = objects.get(ref.path);
        if (!bytes) throw new Error(`missing spool ${ref.path}`);
        return new Uint8Array(bytes);
      },
      async removeAll() { objects.clear(); },
    };
  }

  const INDEX_DERIVATION = {
    builderVersion: 1, denseCenteringVersion: 1, tokenizerVersion: 1, postingsVersion: 1,
  } as const;

  it.each(["cancel", "cas-failure"] as const)(
    "preserves the committed paper and passes validateSourceBinding after %s on a same-model update",
    async (failure) => {
      const memory = makeStorage();
      let now = new Date("2026-08-05T09:00:00.000Z");
      const kb = store(memory.storage, () => now);
      const makeCatalog = (fp: string) => {
        const catalog = createEmptyPersonalLibraryCatalog(scope, identification);
        catalog.files["library/a.pdf"] = {
          path: "library/a.pdf",
          status: "ready",
          paperKey: "arxiv:2403.19236",
          arxivId: "2403.19236",
          observationFingerprint: fp,
          updatedAt: now.toISOString(),
        };
        catalog.papers["arxiv:2403.19236"] = {
          paperKey: "arxiv:2403.19236",
          source: "arxiv",
          externalId: "2403.19236",
          title: "Original Paper Title",
          authors: ["A. Author"],
          abstract: "Original abstract.",
          published: "2024-03-28T00:00:00.000Z",
          updated: "2024-03-28T00:00:00.000Z",
          primaryCategory: "cs.AI",
          categories: ["cs.AI"],
          evidenceDepth: "metadata-and-abstract",
          filePaths: ["library/a.pdf"],
        };
        return catalog;
      };
      let extractedText = "Original Paper Title\nAbstract\n" + "Original scientific abstract content. ".repeat(15);
      const source = {
        inventory: async () => ({ entries: [], truncated: false }),
        readBinary: async (path: string) => new TextEncoder().encode(path).buffer,
      };
      const extractor = {
        provenance: { id: "fixture", version: "1" },
        extractPdfText: async () => ({ pages: [extractedText] }),
      };
      const embedCalls = vi.fn(async (texts: readonly string[]) => texts.map(() => new Float32Array(4).fill(1)));
      const embedding = {
        modelId: "same-model",
        dimension: 4,
        prefixPolicy: "none" as const,
        embed: embedCalls,
      };

      // Initial commit at revision 1
      await indexPersonalLibraryFullText({
        catalog: makeCatalog(`sha256:${"1".repeat(64)}`),
        source, extractor, embedding, store: kb, now: () => now,
      });
      const committedManifest = await kb.loadManifest();
      const committedDocBefore = await kb.loadPaper("arxiv:2403.19236", committedManifest);
      expect(committedDocBefore).not.toBeNull();

      // Update the PDF with same model/dimension, then cancel or fail CAS after savePaper
      now = new Date("2026-08-05T10:00:00.000Z");
      extractedText = "Updated Paper Title\nAbstract\n" + "Updated scientific abstract content. ".repeat(15);
      const controller = new AbortController();
      embedCalls.mockClear();
      await expect(indexPersonalLibraryFullText({
        catalog: makeCatalog(`sha256:${"2".repeat(64)}`),
        source, extractor, embedding, store: kb, now: () => now,
        signal: controller.signal,
        beforeManifestCommit: () => {
          if (failure === "cancel") {
            controller.abort("user cancelled");
            return;
          }
          throw new Error("CAS conflict");
        },
      })).rejects.toThrow();

      // Committed manifest and live committed paper file must remain 100% consistent
      expect(await kb.loadManifest()).toEqual(committedManifest);
      expect(await kb.loadPaper("arxiv:2403.19236")).toEqual(committedDocBefore);
      expect(await kb.loadPaper("arxiv:2403.19236", committedManifest)).toEqual(committedDocBefore);

      // Generation builder's validateSourceBinding must succeed against the committed KB
      const builtBeforeRetry = await buildFullTextGeneration({
        manifest: committedManifest,
        loadPaper: (paperKey) => kb.loadPaper(paperKey, committedManifest),
        generationId: "gen-committed",
        indexDerivation: INDEX_DERIVATION,
        spool: memorySpool(),
      });
      expect(builtBeforeRetry.descriptor.corpusStats.indexedPaperCount).toBe(1);
      await builtBeforeRetry.dispose();

      // Retrying the interrupted same-model update reuses the staged paper without re-embedding
      embedCalls.mockClear();
      const retried = await indexPersonalLibraryFullText({
        catalog: makeCatalog(`sha256:${"2".repeat(64)}`),
        source, extractor, embedding, store: kb, now: () => new Date("2026-08-05T11:00:00.000Z"),
      });
      expect(retried).toMatchObject({ indexed: 0, reused: 1, failed: 0 });
      expect(embedCalls).not.toHaveBeenCalled();

      const updatedManifest = await kb.loadManifest();
      expect(updatedManifest.revision).toBe(2);
      const updatedDoc = await kb.loadPaper("arxiv:2403.19236", updatedManifest);
      expect(updatedDoc?.textHash).not.toBe(committedDocBefore?.textHash);
      expect(updatedDoc?.updatedAt).toBe(updatedManifest.papers["arxiv:2403.19236"]?.updatedAt);

      // Generation builder also succeeds against the updated manifest
      const builtAfterRetry = await buildFullTextGeneration({
        manifest: updatedManifest,
        loadPaper: (paperKey) => kb.loadPaper(paperKey, updatedManifest),
        generationId: "gen-updated",
        indexDerivation: INDEX_DERIVATION,
        spool: memorySpool(),
      });
      expect(builtAfterRetry.descriptor.corpusStats.indexedPaperCount).toBe(1);
      await builtAfterRetry.dispose();
    },
  );

  it("preserves committed fallback paper on cancelled rename and cleans superseded versions on later commits", async () => {
    const memory = makeStorage();
    let now = new Date("2026-08-05T09:00:00.000Z");
    const kb = store(memory.storage, () => now);
    const pdfBytes = "stable-fallback-pdf-content";
    const source = {
      inventory: async () => ({ entries: [], truncated: false }),
      readBinary: async () => new TextEncoder().encode(pdfBytes).buffer,
    };
    let parserVersion = "1";
    const extractor = {
      get provenance() { return { id: "fixture", version: parserVersion }; },
      extractPdfText: async () => ({
        pages: ["Fallback Paper Title\nAbstract\n" + "Detailed scientific abstract body text. ".repeat(15)],
      }),
    };
    const embedding = {
      modelId: "same-model",
      dimension: 4,
      prefixPolicy: "none" as const,
      embed: async (texts: readonly string[]) => texts.map(() => new Float32Array(4).fill(1)),
    };
    const makeCatalog = (path: string, fp: string) => {
      const catalog = createEmptyPersonalLibraryCatalog(scope, identification);
      catalog.files[path] = {
        path, status: "unresolved", reason: "unrecognized-filename",
        observationFingerprint: fp, updatedAt: now.toISOString(),
      };
      return catalog;
    };

    // Rev 1: initial fallback paper
    await indexPersonalLibraryFullText({
      catalog: makeCatalog("library/v1.pdf", `sha256:${"1".repeat(64)}`),
      source, extractor, embedding, store: kb, now: () => now,
    });
    const rev1 = await kb.loadManifest();
    const paperKey = Object.keys(rev1.papers)[0]!;
    const rev1Doc = await kb.loadPaper(paperKey, rev1);
    expect(rev1Doc?.filePaths).toEqual(["library/v1.pdf"]);

    // Rename fallback paper, then cancel before manifest commit
    now = new Date("2026-08-05T10:00:00.000Z");
    await expect(indexPersonalLibraryFullText({
      catalog: makeCatalog("library/v2.pdf", `sha256:${"2".repeat(64)}`),
      source, extractor, embedding, store: kb, now: () => now,
      beforeManifestCommit: () => { throw new Error("cancelled before commit"); },
    })).rejects.toThrow("cancelled before commit");

    // Live committed document still matches Rev 1 (filePaths === ["library/v1.pdf"])
    expect((await kb.loadPaper(paperKey))?.filePaths).toEqual(["library/v1.pdf"]);
    const builtRev1 = await buildFullTextGeneration({
      manifest: rev1,
      loadPaper: (key) => kb.loadPaper(key, rev1),
      generationId: "gen-rev1",
      indexDerivation: INDEX_DERIVATION,
      spool: memorySpool(),
    });
    await builtRev1.dispose();

    // Commit Rev 2 (renamed), then Rev 3 (derivation rebuild)
    await indexPersonalLibraryFullText({
      catalog: makeCatalog("library/v2.pdf", `sha256:${"2".repeat(64)}`),
      source, extractor, embedding, store: kb, now: () => now,
    });
    const rev2 = await kb.loadManifest();
    expect((await kb.loadPaper(paperKey, rev2))?.filePaths).toEqual(["library/v2.pdf"]);

    now = new Date("2026-08-05T11:00:00.000Z");
    parserVersion = "2";
    await indexPersonalLibraryFullText({
      catalog: makeCatalog("library/v2.pdf", `sha256:${"2".repeat(64)}`),
      source, extractor, embedding, store: kb, now: () => now,
    });
    const rev3 = await kb.loadManifest();
    expect((await kb.loadPaper(paperKey, rev3))?.derivation?.parser.version).toBe("2");
    // Backup (rev2) remains readable alongside current (rev3), while obsolete base file is cleaned up
    expect((await kb.loadPaper(paperKey, rev2))?.derivation?.parser.version).toBe("1");
    expect(memory.files[createFullTextKnowledgeBasePaperPath(memory.storage, kb.paths, paperKey)]).toBeUndefined();
    const versionFiles = Object.keys(memory.files).filter((path) => path.includes("/versions/"));
    expect(versionFiles).toHaveLength(2);
  });
});
