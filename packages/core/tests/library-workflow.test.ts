import { describe, expect, it, vi } from "vitest";
import { deflate } from "pako";
import type { StorageAdapter } from "../src/core/adapters";
import type { DocumentParser } from "../src/documents/parsed-document";
import type { EmbeddingModel } from "../src/library/fulltext/ports";
import { FullTextGenerationIndexStore } from "../src/library/fulltext/generation-index-store";
import { FullTextKnowledgeBaseFileStore } from "../src/library/fulltext/knowledge-base-store";
import { LibraryWorkflow, type LibraryTopicSettingsSnapshot, type LibraryWorkflowOptions } from "../src/library/library-workflow";
import { authorizeLibraryConnection, createLibraryConnection } from "../src/library/library-connection";
import { decodePersonalLibraryCatalog, PersonalLibraryCatalogStore } from "../src/library/personal-library-catalog";
import { accountedPaperKeysOf, decodePersonalLibraryDirectionProposal } from "../src/library/personal-library-interest-profile";
import { PersonalLibraryDirectionProposalStore } from "../src/library/personal-library-proposal-store";
import { DEFAULT_SETTINGS } from "../src/settings/defaults";
import { PDF_IDENTIFICATION_HEAD_BYTES, PDF_IDENTIFICATION_TAIL_BYTES } from "../src/library/pdf-library-file-identifier";
import { resetArxivRequestCoordinatorForTests } from "../src/pipeline/arxiv-fetcher";
import { Logger } from "../src/services/logger";

function memoryStorage() {
  const text = new Map<string, string>();
  const binary = new Map<string, Uint8Array>();
  const dirs = new Set<string>();
  const storage: StorageAdapter = {
    normalizePath: (path) => path.replace(/\\/g, "/").replace(/\/+/g, "/").replace(/^\/+|\/+$/g, ""),
    readText: async (path) => { if (!text.has(path)) throw new Error(`missing ${path}`); return text.get(path)!; },
    writeText: async (path, value) => { text.set(path, value); },
    writeTextAtomic: vi.fn(async (path, value) => { text.set(path, value); }),
    createTextExclusive: async (path, value) => {
      if (await storage.exists(path)) return false;
      text.set(path, value); return true;
    },
    exists: async (path) => text.has(path) || binary.has(path) || dirs.has(path),
    mkdir: async (path) => { dirs.add(path); },
    remove: async (path) => {
      for (const map of [text, binary, dirs]) {
        for (const key of map.keys()) if (key === path || key.startsWith(`${path}/`)) map.delete(key);
      }
    },
    rename: async (from, to) => { text.set(to, await storage.readText(from)); text.delete(from); },
    writeBinary: async (path, bytes) => { binary.set(path, new Uint8Array(bytes).slice()); },
    readBinary: async (path) => { if (!binary.has(path)) throw new Error(`missing ${path}`); return binary.get(path)!.slice().buffer; },
    list: async (directory) => {
      const entries = new Map<string, "file" | "folder">();
      for (const path of [...text.keys(), ...binary.keys(), ...dirs]) {
        if (!path.startsWith(`${directory}/`)) continue;
        const [head, ...rest] = path.slice(directory.length + 1).split("/");
        if (head) entries.set(`${directory}/${head}`, rest.length || dirs.has(`${directory}/${head}`) ? "folder" : "file");
      }
      return [...entries].map(([path, type]) => ({ path, type }));
    },
  };
  return { storage, text, binary };
}

function fixture(overrides: Partial<LibraryWorkflowOptions> = {}) {
  const memory = memoryStorage();
  const documents = new Map(Array.from({ length: 6 }, (_, i) => [
    `2610.${String(i + 1).padStart(5, "0")}.pdf`, new TextEncoder().encode(`${i < 3 ? "agents" : "vision"} paper ${i + 1}: meaningful experimental evidence. `.repeat(30)),
  ]));
  let id = 0;
  const parser: DocumentParser = {
    capabilities: ["page-text"], provenance: { id: "fixture", version: "1" },
    parse: vi.fn(async (bytes) => ({ mediaType: "application/pdf", blocks: [{ kind: "page", text: new TextDecoder().decode(bytes), locator: { page: 1, block: 0 } }] })),
  };
  const embedding: EmbeddingModel = {
    modelId: "fixture", dimension: 2, prefixPolicy: "none",
    embed: vi.fn(async (texts) => texts.map((text) => new Float32Array(text.includes("agents") ? [1, 0] : [0, 1]))),
  };
  let topicState: LibraryTopicSettingsSnapshot = { topics: [], acceptances: [] };
  const options: LibraryWorkflowOptions = {
    topicSettings: { read: async () => structuredClone(topicState), change: async compute => { topicState = structuredClone(await compute(structuredClone(topicState))); } },
    storage: memory.storage, output: DEFAULT_SETTINGS.output,
    connection: createLibraryConnection("/readonly/papers", "1:42"),
    source: {
      inventory: vi.fn(async () => ({ entries: [...documents].map(([path, bytes]) => ({ path, type: "file" as const, size: bytes.length, mtimeMs: 1 })), truncated: false })),
      readBinary: vi.fn(async (path, opts) => documents.get(path)!.slice(opts?.start ?? 0, opts?.end).buffer),
    },
    http: { request: vi.fn(async () => { throw new Error("unexpected HTTP"); }) },
    arxivFetcher: { fetchMetadataByIds: vi.fn(async (ids) => new Map(ids.map((key) => [key, {
      id: key, title: `Paper ${key}`, authors: "Researcher", authorNames: ["Researcher"], abstract: `Evidence for ${key}`,
      published: "2026-10-01T00:00:00Z", updated: "2026-10-01T00:00:00Z", primaryCategory: "cs.AI", categories: ["cs.AI"],
    }]))) },
    createParser: vi.fn(async () => ({ parser })), createEmbedding: vi.fn(async () => embedding),
    llm: { call: vi.fn(async (messages) => {
      const raw = /<paper_data>\n([\s\S]*)\n<\/paper_data>/.exec(messages.find((m) => m.role === "user")!.content)![1]!;
      const parsed = JSON.parse(raw) as { groups: {id: string; papers: {paperKey: string}[]}[] };
      return JSON.stringify({ topics: parsed.groups.map((group, index) => ({
        suggestedName: `Research topic ${index + 1}`,
        directions: [{ text: `Research direction ${index + 1}`, discoveryCues: ["methods", "evaluation"], groupIds: [group.id], representativePaperKeys: group.papers.slice(0, 3).map(p => p.paperKey) }],
      })) });
    }) },
    assertCurrent: vi.fn(), assertAuthorized: vi.fn(), createId: () => `workflow-id-${++id}`,
    now: () => new Date("2026-10-01T12:00:00.000Z"), ...overrides,
  };
  return { ...memory, documents, parser, embedding, options, workflow: new LibraryWorkflow(options) };
}

async function prepareDirections() {
  const f = fixture();
  await f.workflow.scan();
  await f.workflow.index();
  const proposal = await f.workflow.propose();
  const candidate = proposal.topics[0]!.directions[0]!;
  const confirmInput = { candidateId: candidate.id, status: "active" as const, draft: {
    text: candidate.text, discoveryCues: candidate.discoveryCues,
    representativePaperKeys: candidate.representatives.map((p) => p.paperKey),
  } };
  return { ...f, proposal, candidate, confirmInput };
}

function addPapers(f: ReturnType<typeof fixture>, serials: number[]): string[] {
  for (const serial of serials) {
    f.documents.set(`2610.${String(serial).padStart(5, "0")}.pdf`,
      new TextEncoder().encode(`agents paper ${serial}: meaningful experimental evidence. `.repeat(30)));
  }
  return serials.map(serial => `arxiv:2610.${String(serial).padStart(5, "0")}`);
}

/** A reviewed baseline: proposal accepted into settings, then three new papers indexed. */
async function prepareLibraryChange() {
  const f = await prepareDirections();
  await f.workflow.confirm(f.confirmInput);
  const added = addPapers(f, [7, 8, 9]);
  await f.workflow.scan();
  await f.workflow.index();
  return { ...f, added };
}

type SentGroup = { id: string; papers: { paperKey: string }[] };
function paperGroups(messages: { role: string; content: string }[]): SentGroup[] {
  const content = messages.find(message => message.role === "user")!.content;
  return (JSON.parse(/<paper_data>\n([\s\S]*)\n<\/paper_data>/.exec(content)![1]!) as { groups: SentGroup[] }).groups;
}
/** Answers any organization request with one new topic that holds every group. */
async function oneNewTopic(messages: { role: string; content: string }[]): Promise<string> {
  const groups = paperGroups(messages);
  return JSON.stringify({ topics: [{
    suggestedName: "Fresh arrivals",
    directions: [{ text: "Whatever these papers have in common", discoveryCues: ["new"], groupIds: groups.map(group => group.id),
      representativePaperKeys: [groups[0]!.papers[0]!.paperKey] }],
  }] });
}
function sentGroups(f: { options: LibraryWorkflowOptions }): SentGroup[] {
  const calls = vi.mocked(f.options.llm.call).mock.calls;
  return paperGroups(calls[calls.length - 1]![0]);
}

describe("LibraryWorkflow library change", () => {
  it("reports the papers no scan has accounted for in the review snapshot", async () => {
    const f = await prepareDirections();
    expect((await f.workflow.review()).newPaperKeys).toEqual([]);
    const added = addPapers(f, [7, 8, 9]);
    await f.workflow.scan();
    await f.workflow.index();
    const review = await f.workflow.review();
    expect([...review.newPaperKeys!].sort()).toEqual(added);
    const fresh = fixture();
    await fresh.workflow.scan();
    expect((await fresh.workflow.review()).newPaperKeys).toBeNull();
  });

  it("sends only the new papers on a new-papers update and carries the accounted set forward", async () => {
    const f = await prepareLibraryChange();
    const before = (await f.workflow.review()).proposal!;
    vi.mocked(f.options.llm.call).mockImplementationOnce(oneNewTopic);
    const saved = await f.workflow.propose({ scope: "new-papers" });
    expect(sentGroups(f).flatMap(group => group.papers.map(paper => paper.paperKey)).sort()).toEqual(f.added);
    expect(saved.catalogInputPapers.map(paper => paper.paperKey)).toEqual(f.added);
    expect(saved.revision).toBe(before.revision + 1);
    expect(accountedPaperKeysOf(saved)).toHaveLength(9);
    const review = await f.workflow.review();
    expect(review.proposal!.proposalId).toBe(saved.proposalId);
    expect(review.newPaperKeys).toEqual([]);
  });

  it("keeps the full scan as the default and lets a full rescan carry earlier accounted papers", async () => {
    const f = await prepareLibraryChange();
    // A ready paper with no vectors is never scan input but an earlier scan accounted for it.
    const { catalog, proposal } = await f.workflow.review();
    const knowledgeBase = new FullTextKnowledgeBaseFileStore(f.storage, f.options.output, catalog.scopeFingerprint, catalog.identificationFingerprint);
    const manifest = await knowledgeBase.loadManifest();
    const extra = `file:sha256:${"7".repeat(64)}`;
    await knowledgeBase.replaceManifest({ ...manifest, revision: manifest.revision + 1, papers: { ...manifest.papers, [extra]: {
      paperKey: extra, status: "ready", modelId: manifest.modelId, dimension: manifest.dimension, filePaths: ["extra.pdf"],
      observationFingerprints: [`sha256:${"e".repeat(64)}`], textHash: `sha256:${"d".repeat(64)}`, chunkCount: 0, title: "Earlier accounted local report", updatedAt: manifest.updatedAt,
    } } }, manifest.revision);
    await new PersonalLibraryDirectionProposalStore(f.storage, f.options.output, catalog.scopeFingerprint, catalog.identificationFingerprint)
      .replace({ ...proposal!, accountedPaperKeys: [...accountedPaperKeysOf(proposal!), extra].sort() }, proposal!.revision);
    vi.mocked(f.options.llm.call).mockImplementation(oneNewTopic);
    const rescanned = await f.workflow.propose();
    expect(rescanned.catalogInputPapers).toHaveLength(9);
    expect(accountedPaperKeysOf(rescanned)).toContain(extra);
    const explicit = await f.workflow.propose({ scope: "full" });
    expect(explicit.catalogInputPapers).toHaveLength(9);
    expect(accountedPaperKeysOf(explicit)).toContain(extra);
  });

  it("reports no-baseline without a proposal or topics and nothing-new when nothing changed", async () => {
    const f = fixture();
    await f.workflow.scan(); await f.workflow.index();
    await expect(f.workflow.propose({ scope: "new-papers" })).rejects.toMatchObject({ code: "no-baseline" });
    await f.workflow.propose();
    // A proposal exists but no topic is accepted into settings yet.
    await expect(f.workflow.propose({ scope: "new-papers" })).rejects.toMatchObject({ code: "no-baseline" });
    expect(vi.mocked(f.options.llm.call)).toHaveBeenCalledTimes(1);
    const accepted = await prepareDirections();
    await accepted.workflow.confirm(accepted.confirmInput);
    await expect(accepted.workflow.propose({ scope: "new-papers" })).rejects.toMatchObject({ code: "nothing-new" });
    expect(vi.mocked(accepted.options.llm.call)).toHaveBeenCalledTimes(1);
  });

  it("requires model authorization for a new-papers update and saves nothing when denied", async () => {
    const f = await prepareLibraryChange();
    const before = (await f.workflow.review()).proposal!;
    const calls = vi.mocked(f.options.llm.call).mock.calls.length;
    vi.mocked(f.options.assertAuthorized).mockImplementation(() => { throw new Error("authorization required"); });
    await expect(f.workflow.propose({ scope: "new-papers" })).rejects.toThrow("authorization required");
    expect(vi.mocked(f.options.llm.call)).toHaveBeenCalledTimes(calls);
    expect((await f.workflow.review()).proposal!.revision).toBe(before.revision);
  });
});

describe("shared LibraryWorkflow", () => {
  it("scans, indexes and accepts proposals into normal topic settings with a durable receipt", async () => {
    const f = await prepareDirections();
    const before = [...f.documents].map(([path, bytes]) => [path, [...bytes]]);
    const initial = await f.workflow.review();
    expect(decodePersonalLibraryCatalog(initial.catalog)).not.toBeNull();
    expect(initial.catalog.lastScan?.papers).toBe(6);
    expect(decodePersonalLibraryDirectionProposal(f.proposal)).not.toBeNull();
    expect(f.proposal.topics).toHaveLength(2);
    expect(initial.topics).toHaveLength(0);
    const confirmed = await f.workflow.confirm(f.confirmInput);
    expect(confirmed.topics).toHaveLength(1);
    expect(confirmed.topics[0]!.directions[0]!.text).toBe(f.candidate.text);
    expect(confirmed.acceptances[0]!.processedCandidateIds).toContain(f.candidate.id);
    expect((await new LibraryWorkflow(f.options).review()).topics).toEqual(confirmed.topics);
    expect([...f.documents].map(([path, bytes]) => [path, [...bytes]])).toEqual(before);
    expect([...f.text.keys()].some(path => path.includes("interest-profile.json"))).toBe(false);
    const generationStore = new FullTextGenerationIndexStore(f.storage, f.options.output, initial.catalog.scopeFingerprint, initial.catalog.identificationFingerprint);
    const current = await generationStore.openCurrent();
    expect(current).not.toBeNull();
    await current?.close();
  });

  it("reuses unchanged PDFs and never calls direction generation during indexing", async () => {
    const f = fixture();
    await f.workflow.scan(); await f.workflow.index();
    const count = vi.mocked(f.parser.parse).mock.calls.length;
    expect(await f.workflow.index()).toMatchObject({ indexed: 0, reused: 6 });
    expect(f.parser.parse).toHaveBeenCalledTimes(count);
    expect(f.options.llm.call).not.toHaveBeenCalled();
    expect(vi.mocked(f.parser.parse).mock.calls[0]![1]).toMatchObject({ maxPages: 2 });
  });

  it("requires model authorization before proposals and remote embedding, while local indexing remains available", async () => {
    const denied = vi.fn(() => { throw new Error("authorization required"); });
    const f = fixture({ assertAuthorized: denied });
    await f.workflow.scan(); await f.workflow.index();
    await expect(f.workflow.propose()).rejects.toThrow("authorization required");
    expect(f.options.llm.call).not.toHaveBeenCalled();

    const remote = new LibraryWorkflow({ ...f.options, embeddingRequiresAuthorization: true });
    const calls = vi.mocked(f.options.createEmbedding).mock.calls.length;
    await expect(remote.index()).rejects.toThrow("authorization required");
    expect(f.options.createEmbedding).toHaveBeenCalledTimes(calls);
  });

  it("does not persist a scan after its host connection becomes stale", async () => {
    const f = fixture();
    vi.mocked(f.options.arxivFetcher.fetchMetadataByIds).mockImplementationOnce(async () => {
      vi.mocked(f.options.assertCurrent).mockImplementation(() => { throw new Error("connection changed"); });
      return new Map();
    });
    await expect(f.workflow.scan()).rejects.toThrow("connection changed");
    expect(f.storage.writeTextAtomic).not.toHaveBeenCalled();
  });

  it("retains per-paper failures and supports the existing migration fallback store", async () => {
    const f = fixture();
    delete f.storage.writeBinary;
    vi.mocked(f.embedding.embed).mockRejectedValueOnce(new Error("embedding failed for one paper"));
    await f.workflow.scan();
    expect(await f.workflow.index()).toMatchObject({ indexed: 5, failed: 1 });
    const { catalog } = await f.workflow.review();
    const kb = new FullTextKnowledgeBaseFileStore(f.storage, f.options.output, catalog.scopeFingerprint, catalog.identificationFingerprint);
    expect(Object.values((await kb.loadManifest()).papers).filter((p) => p.status === "failed")).toHaveLength(1);
  });

  it("retries the arXiv lookup for files it failed for, on the next index run of an unchanged folder", async () => {
    const f = fixture();
    const lookup = vi.mocked(f.options.arxivFetcher.fetchMetadataByIds);
    lookup.mockRejectedValueOnce(new Error("arXiv unavailable"));
    const first = await f.workflow.scan();
    expect(first.files["2610.00001.pdf"]).toMatchObject({ status: "failed", reason: "metadata-fetch-failed" });
    expect(Object.keys(first.papers)).toEqual([]);

    await f.workflow.index();

    // The folder did not change, yet the failed lookup was asked again and the papers are ready now.
    expect(lookup).toHaveBeenCalledTimes(2);
    expect([...lookup.mock.calls[1]![0]].sort()).toEqual([...lookup.mock.calls[0]![0]].sort());
    const retried = await f.workflow.scan();
    expect(retried.files["2610.00001.pdf"]).toMatchObject({ status: "ready", arxivId: "2610.00001" });
    expect(Object.keys(retried.papers)).toHaveLength(6);
    expect(lookup).toHaveBeenCalledTimes(2);

    // Nothing is waiting any more: indexing again asks arXiv nothing.
    await f.workflow.index();
    expect(lookup).toHaveBeenCalledTimes(2);
  });

  it("identifies a renamed large PDF with bounded reads and the independent title witness when authorized", async () => {
    const authorizedConnection = authorizeLibraryConnection(
      createLibraryConnection("/readonly/papers", "1:42"),
      { llmBaseUrl: "https://api.example/v1" },
      new Date("2026-10-01T12:00:00.000Z"),
    );
    const f = fixture({ connection: authorizedConnection });
    f.documents.clear();
    const compressed = deflate("(arXiv:2610.00001v1 [cs.AI] 1 Oct 2026) Tj");
    const prefix = new TextEncoder().encode(`%PDF-1.4\n1 0 obj\n<< /Length ${compressed.length} /Filter /FlateDecode >>\nstream\n`);
    const suffix = new TextEncoder().encode("\nendstream\nendobj\n2 0 obj\n<< /Title (Reliable Scientific Agents With Evidence) >>\nendobj\n");
    const pdf = new Uint8Array(10 * 1024 * 1024);
    pdf.set(prefix, 0);
    pdf.set(compressed, prefix.length);
    pdf.set(suffix, prefix.length + compressed.length);
    f.documents.set("renamed.pdf", pdf);
    vi.mocked(f.options.http.request).mockResolvedValue({ status: 200, headers: {}, bodyText: "<feed><entry><id>https://arxiv.org/abs/2610.00002</id><title>Reliable Scientific Agents With Evidence</title></entry></feed>" });
    const catalog = await f.workflow.scan();
    expect(catalog.files["renamed.pdf"]).toMatchObject({ status: "ready", arxivId: "2610.00002" });
    expect(f.options.source.readBinary).toHaveBeenCalledTimes(2);
    expect(f.options.source.readBinary).toHaveBeenCalledWith("renamed.pdf", expect.objectContaining({ start: 0, end: PDF_IDENTIFICATION_HEAD_BYTES }));
    expect(f.options.source.readBinary).toHaveBeenCalledWith("renamed.pdf", expect.objectContaining({ start: pdf.length - PDF_IDENTIFICATION_TAIL_BYTES, end: pdf.length }));
    expect(f.parser.parse).not.toHaveBeenCalled();
  });

  it("trusts an Info-dict /arXivID without querying arXiv by title", async () => {
    const authorizedConnection = authorizeLibraryConnection(
      createLibraryConnection("/readonly/papers", "1:42"),
      { llmBaseUrl: "https://api.example/v1" },
      new Date("2026-10-01T12:00:00.000Z"),
    );
    const f = fixture({ connection: authorizedConnection });
    f.documents.clear();
    const pdf = new TextEncoder().encode("%PDF-1.4\n1 0 obj\n<< /arXivID (https://arxiv.org/abs/2610.00001v1) /Title (Reliable Scientific Agents With Evidence) >>\nendobj\n");
    f.documents.set("renamed.pdf", pdf);
    const catalog = await f.workflow.scan();
    expect(catalog.files["renamed.pdf"]).toMatchObject({ status: "ready", arxivId: "2610.00001" });
    expect(f.options.http.request).not.toHaveBeenCalled();
  });

  describe("entries whose names the catalog cannot hold", () => {
    const unsafe = ["old\\2610.00009.pdf", "A:b 2610.00010.pdf"];
    const withUnsafeEntries = () => {
      const logger = new Logger("warn");
      const warn = vi.spyOn(logger, "warn").mockImplementation(() => undefined);
      const f = fixture({ logger });
      const listed = vi.mocked(f.options.source.inventory).getMockImplementation()!;
      vi.mocked(f.options.source.inventory).mockImplementation(async (options) => {
        const inventory = await listed(options);
        return {
          ...inventory,
          entries: [
            ...inventory.entries,
            ...unsafe.map((path) => ({ path, type: "file" as const, size: 1, mtimeMs: 1 })),
            { path: "bad\\folder", type: "ignored" as const, ignoredReason: "unsafe-name" as const },
          ],
        };
      });
      return { ...f, warn };
    };

    it("scans the rest of the library and names the first skipped entries in the log", async () => {
      const f = withUnsafeEntries();
      const catalog = await f.workflow.scan();

      expect(Object.keys(catalog.papers)).toHaveLength(6);
      expect(Object.keys(catalog.files)).not.toContain(unsafe[0]);
      expect(catalog.lastScan).toMatchObject({ ready: 6, skipped: 3 });
      expect(f.warn).toHaveBeenCalledTimes(1);
      expect(f.warn.mock.calls[0]![0]).toMatch(/3 entries/);
      expect(f.warn.mock.calls[0]![0]).toContain(unsafe[0]);
    });

    it("does not take them for changes when indexing right after the scan", async () => {
      const f = withUnsafeEntries();
      await f.workflow.scan();
      const onFolderChange = vi.fn();
      await f.workflow.index({ onFolderChange });
      expect(onFolderChange).not.toHaveBeenCalled();
    });

    it("stays quiet when nothing was skipped", async () => {
      const logger = new Logger("warn");
      const warn = vi.spyOn(logger, "warn").mockImplementation(() => undefined);
      await fixture({ logger }).workflow.scan();
      expect(warn).not.toHaveBeenCalled();
    });
  });

  describe("a PDF whose name carries no id and whose title is searched on arXiv", () => {
    const title = "Reliable Scientific Agents With Evidence";
    const authorizedConnection = () => authorizeLibraryConnection(
      createLibraryConnection("/readonly/papers", "1:42"),
      { llmBaseUrl: "https://api.example/v1" },
      new Date("2026-10-01T12:00:00.000Z"),
    );
    const withTitle = (overrides: Partial<LibraryWorkflowOptions> = {}) => {
      const f = fixture({ connection: authorizedConnection(), ...overrides });
      f.documents.clear();
      f.documents.set("renamed.pdf", new TextEncoder().encode(`%PDF-1.4\n1 0 obj\n<< /Title (${title}) >>\nendobj\n`));
      return f;
    };
    const feed = (...entries: string[]) => ({ status: 200, headers: {}, bodyText: `<feed>${entries.join("")}</feed>` });
    const found = feed(`<entry><id>https://arxiv.org/abs/2610.00002</id><title>${title}</title></entry>`);

    it("does not leak private PDF titles during an unconsented local scan, and re-identifies once authorized", async () => {
      await resetArxivRequestCoordinatorForTests();
      const unconsented = withTitle({ connection: createLibraryConnection("/readonly/papers", "1:42") });
      const request = vi.mocked(unconsented.options.http.request);
      request.mockResolvedValue(found);

      const localScan = await unconsented.workflow.scan();
      expect(localScan.files["renamed.pdf"]).toMatchObject({ status: "unresolved" });
      expect(request).not.toHaveBeenCalled();

      // Once remote authorization is granted, scanning re-evaluates the previously
      // skipped file automatically because the identifier version advances.
      const authorizedWorkflow = new LibraryWorkflow({
        ...unconsented.options,
        connection: authorizedConnection(),
      });
      const authorizedScan = await authorizedWorkflow.scan();
      expect(authorizedScan.files["renamed.pdf"]).toMatchObject({ status: "ready", arxivId: "2610.00002" });
      expect(request).toHaveBeenCalledTimes(1);
    });

    it("is identified by the next scan after a failed lookup, and then left alone", async () => {
      await resetArxivRequestCoordinatorForTests();
      const f = withTitle();
      const request = vi.mocked(f.options.http.request);
      request.mockResolvedValueOnce({ status: 503, headers: {}, bodyText: "" }).mockResolvedValue(found);

      const first = await f.workflow.scan();
      expect(first.files["renamed.pdf"]).toMatchObject({ status: "unresolved" });
      expect(first.files["renamed.pdf"]).not.toHaveProperty("contentIdentificationVersion");
      expect(first.lastScan).toMatchObject({ ready: 0, unresolved: 1, failed: 0 });

      await resetArxivRequestCoordinatorForTests();
      const second = await f.workflow.scan();
      expect(second.files["renamed.pdf"]).toMatchObject({ status: "ready", arxivId: "2610.00002" });
      expect(request).toHaveBeenCalledTimes(2);

      const third = await f.workflow.scan();
      expect(third.files["renamed.pdf"]).toEqual(second.files["renamed.pdf"]);
      expect(request).toHaveBeenCalledTimes(2);
    });

    it("retries an unjudged unresolved file automatically before indexing an unchanged folder", async () => {
      await resetArxivRequestCoordinatorForTests();
      const f = withTitle();
      const request = vi.mocked(f.options.http.request);
      request.mockResolvedValueOnce({ status: 503, headers: {}, bodyText: "" }).mockResolvedValue(found);

      const first = await f.workflow.scan();
      expect(first.files["renamed.pdf"]).toMatchObject({ status: "unresolved" });
      expect(first.files["renamed.pdf"]).not.toHaveProperty("contentIdentificationVersion");

      await resetArxivRequestCoordinatorForTests();
      await f.workflow.index();
      expect(request).toHaveBeenCalledTimes(2);
      const after = await f.workflow.review();
      expect(after.catalog.files["renamed.pdf"]).toMatchObject({ status: "ready", arxivId: "2610.00002" });

      // Once judged, subsequent indexing on the unchanged folder asks arXiv nothing more.
      await f.workflow.index();
      expect(request).toHaveBeenCalledTimes(2);
    });

    it("is not looked up again once arXiv has said nothing matches", async () => {
      await resetArxivRequestCoordinatorForTests();
      const f = withTitle();
      const request = vi.mocked(f.options.http.request);
      request.mockResolvedValue(feed());

      const first = await f.workflow.scan();
      expect(first.files["renamed.pdf"]).toMatchObject({ status: "unresolved", contentIdentificationVersion: expect.any(Number) });
      const second = await f.workflow.scan();
      expect(second.files["renamed.pdf"]).toEqual(first.files["renamed.pdf"]);
      expect(request).toHaveBeenCalledTimes(1);
    });
  });

  it("preserves the committed title-and-abstract index when generation synchronization fails", async () => {
    const f = fixture();
    await f.workflow.scan();
    f.storage.writeBinary = async () => { throw new Error("generation disk failure"); };
    await expect(f.workflow.index()).rejects.toThrow("failed to spool or verify generation object");
    const review = await f.workflow.review();
    const kb = new FullTextKnowledgeBaseFileStore(f.storage, f.options.output, review.catalog.scopeFingerprint, review.catalog.identificationFingerprint);
    expect((await kb.loadManifest()).revision).toBe(1);
    expect(f.options.llm.call).not.toHaveBeenCalled();
  });

  it("rejects a stale proposal when its catalog changes during the model step", async () => {
    const f = fixture();
    await f.workflow.scan(); await f.workflow.index();
    const call = f.options.llm.call;
    let updated = false;
    f.options.llm = { call: async (messages, opts) => {
      if (!updated) {
        updated = true;
        const { catalog } = await f.workflow.review();
        catalog.papers["arxiv:2610.00001"]!.title = "New evidence";
        await new PersonalLibraryCatalogStore(f.storage, f.options.output).replace(catalog);
      }
      return call(messages, opts);
    } };
    await expect(f.workflow.propose()).rejects.toThrow("catalog changed");
    expect((await f.workflow.review()).proposal).toBeNull();
  });

  it("honors cancellation before reading the library or writing records", async () => {
    const f = fixture();
    const controller = new AbortController(); controller.abort();
    await expect(f.workflow.scan({ signal: controller.signal })).rejects.toThrow();
    await expect(f.workflow.index({ signal: controller.signal })).rejects.toThrow();
    expect(f.options.source.inventory).not.toHaveBeenCalled();
    expect(f.storage.writeTextAtomic).not.toHaveBeenCalled();
  });

  it("rejects stale proposal acceptance and edits", async () => {
    const f = await prepareDirections();
    await expect(f.workflow.confirm({ ...f.confirmInput, expectedProposalRevision: f.proposal.revision + 1 })).rejects.toThrow("revision");
    const result = await f.workflow.updateCandidate({ candidateId: f.candidate.id, patch: { text: "Reviewed direction" }, expectedProposalRevision: f.proposal.revision });
    expect(result.proposal?.topics[0]!.directions[0]!.text).toBe("Reviewed direction");
    await expect(f.workflow.updateCandidate({ candidateId: f.candidate.id, patch: { text: "Stale" }, expectedProposalRevision: f.proposal.revision })).rejects.toThrow("revision");
    expect(result.topics).toHaveLength(0);
  });

  it("saves topics and receipts together and preserves edits on repeated acceptance", async () => {
    const f = await prepareDirections();
    const input = { topicIds: [f.proposal.topics[0]!.id], candidateIds: [f.candidate.id], expectedProposalRevision: f.proposal.revision };
    const accepted = await f.workflow.acceptTopics(input);
    await f.options.topicSettings!.change(async current => ({ ...current, topics: current.topics.map(topic => ({ ...topic, directions: [] })) }));
    const repeated = await f.workflow.acceptTopics(input);
    expect(repeated.topics[0]!.directions).toHaveLength(0);
    expect(repeated.acceptances).toEqual(accepted.acceptances);
  });

  it("does not publish acceptance when the settings transaction fails", async () => {
    const f = await prepareDirections();
    const read = f.options.topicSettings!.read;
    f.options.topicSettings = { read, change: async compute => { await compute(await read()); throw new Error("disk full"); } };
    await expect(f.workflow.acceptTopics({ topicIds: [f.proposal.topics[0]!.id] })).rejects.toThrow("disk full");
    const snapshot = await f.workflow.review();
    expect(snapshot.topics).toEqual([]);
    expect(snapshot.acceptances).toEqual([]);
    expect(snapshot.proposal).toEqual(f.proposal);
  });

  it("requires a host settings transaction and rejects disabled legacy profiles", async () => {
    const f = await prepareDirections();
    await expect(f.workflow.confirm({ ...f.confirmInput, status: "disabled" })).rejects.toThrow("retired");
    delete f.options.topicSettings;
    await expect(f.workflow.confirm(f.confirmInput)).rejects.toThrow("transactional topic settings");
    expect((await f.workflow.review()).proposal).toEqual(f.proposal);
  });
});


describe("library proposal review application operations", () => {
 it("renames, moves and removes candidates with revisions while leaving research topics untouched", async () => {
  const f=await prepareDirections();
  const rename={topicId:f.proposal.topics[0]!.id,suggestedName:'Reviewed topic',expectedProposalRevision:f.proposal.revision};
  await expect(f.workflow.renameTopic({...rename,expectedProposalRevision:999})).rejects.toThrow('revision');
  const renamed=await f.workflow.renameTopic(rename);
  expect(renamed.proposal!.topics.find(t=>t.id===rename.topicId)!.suggestedName).toBe('Reviewed topic');
  const moved=await f.workflow.moveDirection({candidateId:f.candidate.id,targetTopicId:null,suggestedName:'New destination',expectedProposalRevision:renamed.proposal!.revision});
  const destination=moved.proposal!.topics.find(t=>t.suggestedName==='New destination')!;
  expect(destination.id).not.toBe(rename.topicId);
  expect(destination.directions[0]).toEqual(f.candidate);
  await expect(f.workflow.removeCandidate({candidateId:f.candidate.id,expectedProposalRevision:renamed.proposal!.revision})).rejects.toThrow('revision');
  const removed=await f.workflow.removeCandidate({candidateId:f.candidate.id,expectedProposalRevision:moved.proposal!.revision});
  expect(removed.proposal!.topics.flatMap(t=>t.directions).some(d=>d.id===f.candidate.id)).toBe(false);
  expect(removed.topics).toEqual([]);
  expect(removed.acceptances).toEqual([]);
 });

 it("previews only indexed selected evidence without writing and checks revision and consent", async () => {
  const f=await prepareDirections();
  const input={candidateId:f.candidate.id,categories:['astro-ph'],expectedProposalRevision:f.proposal.revision};
  const call=vi.fn(async()=>JSON.stringify({papers:f.candidate.representatives.map((_,i)=>({id:`sample-${i+1}`,category:'preview',directions:['preview#1'],relevanceScore:90}))}));
  f.options.llm={call};
  const before=new Map(f.text);
  await expect(f.workflow.previewDirection({...input,expectedProposalRevision:999})).rejects.toThrow('revision');
  expect(call).not.toHaveBeenCalled();
  vi.mocked(f.options.assertAuthorized).mockImplementationOnce(()=>{throw new Error('consent required');});
  await expect(f.workflow.previewDirection(input)).rejects.toThrow('consent required');
  expect(call).not.toHaveBeenCalled();
  const result=await f.workflow.previewDirection(input);
  expect(result.papers.map(p=>p.paperKey)).toEqual(f.candidate.representatives.map(p=>p.paperKey));
  expect(result.missingCategories).toEqual(['cs.AI']);
  expect(f.text).toEqual(before);
  expect((await f.workflow.review()).indexedPapers).toHaveLength(6);
  await expect(f.workflow.previewDirection({...input,paperKeys:['arxiv:9999.99999']})).rejects.toThrow(/indexed|evidence/i);
 });

 it("does not let edits turn processed candidates back into suggestions", async () => {
  const f=await prepareDirections();
  await f.workflow.acceptTopics({topicIds:[f.proposal.topics[0]!.id],candidateIds:[f.candidate.id]});
  const input={candidateId:f.candidate.id,expectedProposalRevision:f.proposal.revision};
  await expect(f.workflow.updateCandidate({...input,patch:{text:'Changed'}})).rejects.toThrow(/accepted|processed/i);
  await expect(f.workflow.confirm(f.confirmInput)).rejects.toThrow(/accepted|processed/i);
  await expect(f.workflow.moveDirection({...input,targetTopicId:null,suggestedName:'Again'})).rejects.toThrow(/accepted|processed/i);
  await expect(f.workflow.removeCandidate(input)).rejects.toThrow(/accepted|processed/i);
  await expect(f.workflow.renameTopic({topicId:f.proposal.topics[0]!.id,suggestedName:'Again',expectedProposalRevision:f.proposal.revision})).rejects.toThrow(/accepted|processed/i);
 });

 it("rejects stale host state after a preview and cancelled mutations before writes", async () => {
  const f=await prepareDirections();
  const before=new Map(f.text);
  f.options.llm={call:async()=>{vi.mocked(f.options.assertCurrent).mockImplementation(()=>{throw new Error('connection changed');});return JSON.stringify({papers:[]});}};
  await expect(f.workflow.previewDirection({candidateId:f.candidate.id,categories:['cs.AI'],expectedProposalRevision:f.proposal.revision})).rejects.toThrow('connection changed');
  expect(f.text).toEqual(before);
  const aborted=new AbortController();aborted.abort();
  await expect(f.workflow.removeCandidate({candidateId:f.candidate.id,signal:aborted.signal})).rejects.toThrow();
  expect(f.text).toEqual(before);
 });
});


it("projects and previews fallback-indexed papers without inventing arXiv metadata", async () => {
 const f=await prepareDirections();
 const catalog=(await f.workflow.review()).catalog;
 const store=new FullTextKnowledgeBaseFileStore(f.storage,f.options.output,catalog.scopeFingerprint,catalog.identificationFingerprint);
 const manifest=await store.loadManifest();
 const key=`file:sha256:${'a'.repeat(64)}`;
 manifest.papers[key]={...Object.values(manifest.papers)[0]!,paperKey:key,contentHash:`sha256:${'a'.repeat(64)}`,title:'Independent local paper',abstract:'A local abstract',filePaths:['local.pdf']};
 await store.replaceManifest(manifest,manifest.revision);
 const snapshot=await f.workflow.review();
 expect(snapshot.catalog.papers[key]).toBeUndefined();
 expect(snapshot.indexedPapers.find(p=>p.paperKey===key)).toEqual({paperKey:key,title:'Independent local paper',abstract:'A local abstract',categories:[]});
 f.options.llm={call:async()=>JSON.stringify({papers:[{id:'sample-1',category:'preview',directions:['preview#1'],relevanceScore:90}]})};
 const before=new Map(f.text);
 const result=await f.workflow.previewDirection({candidateId:f.candidate.id,paperKeys:[key],categories:['cs.AI'],expectedProposalRevision:f.proposal.revision});
 expect(result.papers[0]).toMatchObject({paperKey:key,categoryCoverage:'unknown',matched:true});
 expect(f.text).toEqual(before);
});
