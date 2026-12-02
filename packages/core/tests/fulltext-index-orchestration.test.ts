import { describe, expect, it } from "vitest";
import {
  indexPersonalLibraryFullText,
  searchFullTextKnowledgeBase,
  TITLE_EXTRACTION_VERSION,
} from "../src/library/fulltext/index-orchestration";
import { chunkFullText } from "../src/library/fulltext/chunking";
import type {
  FullTextKnowledgeBaseManifest,
  FullTextKnowledgeBaseStore,
  FullTextPaperDocument,
} from "../src/library/fulltext/knowledge-base";
import {
  FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION,
  decodeFullTextKnowledgeBaseManifest,
  decodeFullTextPaperDocument,
  serializeFullTextPaperDocument,
} from "../src/library/fulltext/knowledge-base";
import type { EmbeddingModel, PdfExtractionOptions, PdfTextExtractor } from "../src/library/fulltext/ports";
import { FullTextKnowledgeBaseStoreError } from "../src/library/fulltext/knowledge-base-store";
import type { ScopedLibrarySource } from "../src/library/scoped-library-source";
import type { PersonalLibraryCatalog } from "../src/library/personal-library-catalog";
import { sha256Hex } from "../src/utils/digest";
import { RunCancelledError } from "../src/services/cancellation";

const SCOPE = `sha256:${"a".repeat(64)}`;
const IDENTIFICATION = `sha256:${"b".repeat(64)}`;
const NOW = "2026-08-05T00:00:00.000Z";

function fingerprint(seed: string): string {
  return `sha256:${seed.padEnd(64, "0").slice(0, 64)}`;
}

function fallbackPaperKey(content: string): string {
  return `file:sha256:${sha256Hex(content)}`;
}

/** In-memory store fake with the same CAS semantics the real store enforces. */
class MemoryStore implements FullTextKnowledgeBaseStore {
  paths = { directory: "kb", manifest: { directory: "kb", documentPath: "kb/manifest.json", backupPath: "kb/manifest.json.backup" }, papersDirectory: "kb/papers" };
  manifest: FullTextKnowledgeBaseManifest;
  private readonly papers = new Map<string, FullTextPaperDocument>();
  removed = new Set<string>();

  constructor(modelId = "fake-e5-q8", dimension = 4) {
    this.manifest = {
      schemaVersion: FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION,
      revision: 0,
      scopeFingerprint: SCOPE,
      identificationFingerprint: IDENTIFICATION,
      modelId,
      dimension,
      updatedAt: NOW,
      papers: {},
    };
  }

  async loadManifest(): Promise<FullTextKnowledgeBaseManifest> {
    // Round-trip through the strict decoder, mirroring the real store.
    const decoded = decodeFullTextKnowledgeBaseManifest(JSON.parse(JSON.stringify(this.manifest)));
    if (!decoded) throw new Error("manifest failed strict decode");
    return decoded;
  }

  async replaceManifest(
    next: FullTextKnowledgeBaseManifest,
    expectedRevision: number,
  ): Promise<FullTextKnowledgeBaseManifest> {
    if (expectedRevision !== this.manifest.revision) {
      throw new Error(`stale revision: expected ${expectedRevision}, current ${this.manifest.revision}`);
    }
    if (Object.keys(this.manifest.papers).length > 0 && this.manifest.modelId !== next.modelId
      && next.paperStorage !== "model-scoped") {
      throw new Error("model switch requires separately staged papers");
    }
    const decoded = decodeFullTextKnowledgeBaseManifest(JSON.parse(JSON.stringify(next)));
    if (!decoded) throw new Error("manifest failed strict decode");
    decoded.revision = this.manifest.revision + 1;
    this.manifest = decoded;
    return this.loadManifest();
  }

  async loadPaper(paperKey: string): Promise<FullTextPaperDocument | null> {
    const document = this.papers.get(paperKey);
    if (!document) return null;
    // Mirror the real store's per-paper serialization/decode round-trip.
    const decoded = decodeFullTextPaperDocument(JSON.parse(serializeFullTextPaperDocument(document)));
    if (!decoded) throw new Error("paper document failed strict decode");
    return decoded;
  }

  async savePaper(document: FullTextPaperDocument): Promise<void> {
    const decoded = decodeFullTextPaperDocument(JSON.parse(serializeFullTextPaperDocument(document)));
    if (!decoded) throw new Error("paper document failed strict decode");
    this.papers.set(document.paperKey, decoded);
  }

  async removePaper(paperKey: string): Promise<void> {
    this.papers.delete(paperKey);
    this.removed.add(paperKey);
  }

  async removeAll(): Promise<void> {
    this.papers.clear();
    this.manifest.revision = 0;
  }
}

class FakeSource implements ScopedLibrarySource {
  constructor(private readonly contents: Readonly<Record<string, string>> = {}) {}

  async inventory(): Promise<never> {
    throw new Error("not used in this test");
  }

  async readBinary(path: string): Promise<ArrayBuffer> {
    return new TextEncoder().encode(this.contents[path] ?? path).buffer as ArrayBuffer;
  }
}

class FakeExtractor implements PdfTextExtractor {
  calls = 0;
  failFor = new Set<string>();
  readonly provenance: { readonly id: string; readonly version: string };

  constructor(private readonly texts: Record<string, string[]>, version = "1") {
    this.provenance = { id: "fixture-extractor", version };
  }

  async extractPdfText(bytes: Uint8Array): Promise<{ pages: readonly string[] }> {
    this.calls += 1;
    const path = new TextDecoder().decode(bytes);
    if (this.failFor.has(path)) throw new Error("extraction boom");
    return { pages: this.texts[path] ?? ["fallback page with enough text content"] };
  }
}

/**
 * Records how many pages were actually opened.
 *
 * The saving ADR 0013 promises is *unparsed pages*, so "only the leading pages
 * are read" has to be observable on its own. An implementation that parses the
 * whole document and then slices would satisfy any chunk-count assertion while
 * doing all of the work it was supposed to avoid.
 */
class PagedExtractor implements PdfTextExtractor {
  calls = 0;
  openedPages = 0;
  readonly provenance = { id: "paged-extractor", version: "1" } as const;

  constructor(private readonly pages: readonly string[]) {}

  async extractPdfText(_bytes: Uint8Array, options?: PdfExtractionOptions) {
    this.calls += 1;
    const opened = this.pages.slice(0, options?.maxPages ?? this.pages.length);
    this.openedPages = Math.max(this.openedPages, opened.length);
    return { pages: opened };
  }
}

class FakeEmbedding implements EmbeddingModel {
  readonly modelId = "fake-e5-q8";
  readonly dimension = 4;
  readonly prefixPolicy = "e5" as const;
  calls = 0;

  constructor(
    private readonly vectors: Readonly<Record<string, Float32Array>> = {},
    /**
     * Passage vectors chosen by a distinctive token the text contains.
     *
     * The indexed text is derived (title + abstract), so a fixture cannot spell
     * out the exact chunk string without restating the extraction rules — which
     * would make these retrieval tests fail whenever those rules change, for
     * reasons that have nothing to do with retrieval.
     */
    private readonly byToken: Readonly<Record<string, Float32Array>> = {},
  ) {}

  async embed(texts: readonly string[]): Promise<readonly Float32Array[]> {
    this.calls += 1;
    return texts.map((text) => {
      const exact = this.vectors[text];
      if (exact) return exact;
      const matched = Object.entries(this.byToken).find(([token]) => text.includes(token));
      return matched?.[1] ?? new Float32Array(this.dimension);
    });
  }
}

function makeCatalog(
  papers: Array<{ paperKey: string; filePaths: string[]; fingerprint: string }>,
  unresolved: Array<{ path: string; fingerprint: string }> = [],
  titleOverrides: Record<string, string> = {},
): PersonalLibraryCatalog {
  const files: PersonalLibraryCatalog["files"] = Object.create(null);
  const paperRecords: PersonalLibraryCatalog["papers"] = Object.create(null);
  for (const paper of papers) {
    for (const path of paper.filePaths) {
      files[path] = {
        path,
        status: "ready",
        observationFingerprint: paper.fingerprint,
        paperKey: paper.paperKey,
        arxivId: paper.paperKey.slice("arxiv:".length),
        updatedAt: NOW,
      };
    }
    paperRecords[paper.paperKey] = {
      paperKey: paper.paperKey,
      source: "arxiv",
      externalId: paper.paperKey.slice("arxiv:".length),
      title: titleOverrides[paper.paperKey] ?? `Title of ${paper.paperKey}`,
      authors: ["A. Author"],
      abstract: "Abstract text.",
      published: "2026-01-01T00:00:00.000Z",
      updated: "2026-01-01T00:00:00.000Z",
      primaryCategory: "cs.LG",
      categories: ["cs.LG"],
      evidenceDepth: "metadata-and-abstract",
      filePaths: [...paper.filePaths],
    };
  }
  for (const file of unresolved) {
    files[file.path] = {
      path: file.path,
      status: "unresolved",
      observationFingerprint: file.fingerprint,
      updatedAt: NOW,
    };
  }
  return {
    schemaVersion: 1,
    revision: 1,
    scopeFingerprint: SCOPE,
    identificationFingerprint: IDENTIFICATION,
    updatedAt: NOW,
    lastScan: null,
    files,
    papers: paperRecords,
  };
}

/**
 * A realistic leading page: title line, authors, then a marked abstract.
 *
 * Retrieval fixtures need pages the index can actually derive text from — the
 * index covers title and abstract, so a bare keyword line yields nothing to
 * search and would make these tests fail for extraction reasons rather than
 * retrieval ones.
 */
function leadingPage(title: string, abstract: string): string {
  return `${title}\n\nJ. Doe and A. Author\n\nABSTRACT\n${abstract}`;
}

const LONG_ALPHA = Array.from({ length: 600 }, () => "alpha").join(" ");
const LONG_BETA = Array.from({ length: 600 }, () => "beta").join(" ");

describe("full-text indexing orchestration", () => {
  /**
   * The detail string is prose — a paper key, a fraction and an ETA in one
   * sentence — which is the wrong shape for a caller that wants to put "5/120"
   * on a button. The counts ride alongside it rather than replacing it, so the
   * status bar keeps the sentence it has always shown.
   */
  it("reports its position in numbers as well as in words", async () => {
    const catalog = makeCatalog([
      { paperKey: "arxiv:2403.19236", filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") },
      { paperKey: "arxiv:2403.19237", filePaths: ["lib/b.pdf"], fingerprint: fingerprint("f2") },
    ]);
    const reports: Array<{ detail: string; progress?: { phase: string; completed: number; total: number } }> = [];

    await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor: new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA], "lib/b.pdf": [LONG_BETA] }),
      embedding: new FakeEmbedding(),
      store: new MemoryStore(),
      now: () => new Date(NOW),
      onProgress: (detail, progress) => reports.push({ detail, ...(progress ? { progress } : {}) }),
    });

    const indexing = reports.filter((report) => report.progress?.phase === "indexing");
    expect(indexing.map((report) => report.progress)).toEqual([
      { phase: "indexing", completed: 1, total: 2 },
      { phase: "indexing", completed: 2, total: 2 },
    ]);
    // Every count is emitted with the sentence it summarizes, never instead of it.
    for (const report of indexing) {
      expect(report.detail).toContain(`(${report.progress!.completed}/${report.progress!.total})`);
    }
  });

  /**
   * "Did last night's run finish, and what can I search now" is answered from
   * the manifest the run committed, so the answer cannot outlive the index.
   */
  it("reports what the committed manifest holds, not what the run touched", async () => {
    const catalog = makeCatalog([{
      paperKey: "arxiv:2403.19236",
      filePaths: ["lib/a.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();
    const run = {
      catalog,
      source: new FakeSource(),
      extractor: new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] }),
      embedding: new FakeEmbedding(),
      store,
      now: () => new Date(NOW),
    };

    const first = await indexPersonalLibraryFullText(run);
    expect(first.indexed).toBe(1);
    expect(first.searchablePapers).toBe(1);
    expect(first.manifestUpdatedAt).toBe((await store.loadManifest()).updatedAt);

    // A second run indexes nothing new, and the paper is still searchable.
    const second = await indexPersonalLibraryFullText(run);
    expect(second.indexed).toBe(0);
    expect(second.searchablePapers).toBe(1);
  });

  it("indexes every paper on the first run and persists per-paper documents", async () => {
    const catalog = makeCatalog([{
      paperKey: "arxiv:2403.19236",
      filePaths: ["lib/a.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();
    const extractor = new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] });
    const embedding = new FakeEmbedding();

    const summary = await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor,
      embedding,
      store,
      now: () => new Date(NOW),
    });

    expect(summary.indexed).toBe(1);
    expect(summary.reused).toBe(0);
    expect(summary.failed).toBe(0);
    expect(summary.pruned).toBe(0);
    expect(summary.manifestRevision).toBe(1);
    const document = await store.loadPaper("arxiv:2403.19236");
    expect(document).not.toBeNull();
    expect(document!.chunks.length).toBeGreaterThan(0);
    expect(document!.vectors.length).toBe(document!.chunks.length * 4);
    expect(document!.textHash).toMatch(/^sha256:[a-f0-9]{64}$/);
    const manifest = await store.loadManifest();
    expect(manifest.papers["arxiv:2403.19236"]!.status).toBe("ready");
    expect(manifest.papers["arxiv:2403.19236"]!.chunkCount).toBe(document!.chunks.length);
  });

  // Three parser-path assertions were removed here when the index moved to the
  // extractor (ADR 0013). Each was checked for a surviving home first:
  // heading/locator propagation is covered in fulltext-structured-chunking (the
  // locator assertion verbatim), sidecar-failure fallback identity in
  // sidecar-document-parser-client, and rebuild-on-engine-change by the
  // extractor twin directly below.

  it("re-indexes unchanged content when extractor provenance changes", async () => {
    // Swapping the extraction engine changes the indexed text, so the stored
    // vectors are stale. Without a provenance on the extractor port the swap
    // is invisible and the index silently mixes text from two engines.
    const catalog = makeCatalog([{
      paperKey: "arxiv:2403.19236",
      filePaths: ["lib/a.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();
    const embedding = new FakeEmbedding();
    const texts = { "lib/a.pdf": [LONG_ALPHA] };

    await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor: new FakeExtractor(texts, "1"),
      embedding,
      store,
      now: () => new Date(NOW),
    });

    const second = new FakeExtractor(texts, "2");
    const embeddingCallsBefore = embedding.calls;
    const summary = await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor: second,
      embedding,
      store,
      now: () => new Date(NOW),
    });

    expect(summary.indexed).toBe(1);
    expect(summary.reused).toBe(0);
    expect(second.calls).toBe(1);
    expect(embedding.calls).toBe(embeddingCallsBefore + 1);
    expect((await store.loadPaper("arxiv:2403.19236"))?.derivation?.parser)
      .toEqual({ id: "fixture-extractor", version: "2" });
  });

  // Libraries already on disk were built with chunkerVersion 2 and
  // embeddingInputVersion 1, and ADR 0013 §3 requires those to be rebuilt
  // rather than migrated. The worst outcome is a mixed index — some papers
  // holding full text, others a title and abstract — where nothing errors and
  // maxChunkCosine quietly favours the full-text ones.
  //
  // The literal old numbers matter: reading CHUNK_DERIVATION_VERSIONS here
  // would make these assertions move with the constant and protect nothing.
  // Each field is aged on its own, because ageing both at once still passes
  // when one of them has been dropped from the reuse comparison.
  for (const [field, aged] of [
    ["chunkerVersion", { chunkerVersion: 2 }],
    ["embeddingInputVersion", { embeddingInputVersion: 1 }],
  ] as const) {
    it(`re-indexes a paper whose stored ${field} predates ADR 0013`, async () => {
      const paperKey = "arxiv:2403.19236";
      const catalog = makeCatalog([{
        paperKey,
        filePaths: ["lib/a.pdf"],
        fingerprint: fingerprint("f1"),
      }]);
      const store = new MemoryStore();
      const extractor = new FakeExtractor({
        "lib/a.pdf": [
          "A Survey of Galaxy Clusters\n\nABSTRACT\nWe derive the cluster mass "
          + "function from weak lensing measurements across a wide survey area.",
        ],
      });
      const embedding = new FakeEmbedding();
      const run = () => indexPersonalLibraryFullText({
        catalog, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW),
      });

      await run();

      // Fingerprints, model and title version stay current, so this one
      // derivation field is the single reason left to rebuild.
      const stored = (await store.loadPaper(paperKey))!;
      const derivation = { ...stored.derivation!, ...aged };
      stored.derivation = derivation;
      await store.savePaper(stored);
      store.manifest.papers[paperKey]!.derivation = derivation;

      const summary = await run();

      expect(summary.indexed).toBe(1);
      expect(summary.reused).toBe(0);
    });
  }

  it("reuses an unchanged extractor-built paper when its provenance is unchanged", async () => {
    const catalog = makeCatalog([{
      paperKey: "arxiv:2403.19236",
      filePaths: ["lib/a.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();
    const embedding = new FakeEmbedding();
    const texts = { "lib/a.pdf": [LONG_ALPHA] };

    await indexPersonalLibraryFullText({
      catalog, source: new FakeSource(), extractor: new FakeExtractor(texts, "1"),
      embedding, store, now: () => new Date(NOW),
    });

    const second = new FakeExtractor(texts, "1");
    const summary = await indexPersonalLibraryFullText({
      catalog, source: new FakeSource(), extractor: second,
      embedding, store, now: () => new Date(NOW),
    });

    expect(summary.reused).toBe(1);
    expect(second.calls).toBe(0);
  });

  it("indexes only the title and abstract, opening just the leading pages", async () => {
    const abstract = "We present a catalogue of 212 galaxy clusters drawn from a wide-field survey "
      + "and derive their mass function from weak lensing measurements calibrated on simulations.";
    const pages = [
      `A Wide-Field Survey of Galaxy Clusters\n\nJ. Doe and A. Author\n\nABSTRACT\n${abstract}`,
      "1. INTRODUCTION\nThe study of clusters has a long history in observational cosmology.",
      ...Array.from(
        { length: 38 },
        (_, index) => `BODY-PAGE-${index + 3} carries a great deal of body prose that would chunk heavily.`,
      ),
    ];
    const catalog = makeCatalog([{
      paperKey: "arxiv:2403.19236",
      filePaths: ["lib/a.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();
    const extractor = new PagedExtractor(pages);

    await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor,
      embedding: new FakeEmbedding(),
      store,
      now: () => new Date(NOW),
    });

    // The load-bearing assertion: page 3 is never opened. Chunk count alone
    // could be faked by truncating after a full parse.
    expect(extractor.openedPages).toBeLessThanOrEqual(2);
    const document = await store.loadPaper("arxiv:2403.19236");
    expect(document!.chunks.length).toBeGreaterThanOrEqual(1);
    expect(document!.chunks.length).toBeLessThanOrEqual(2);
    const text = document!.chunks.map((chunk) => chunk.text).join(" ");
    expect(text).toContain("weak lensing measurements");
    expect(text).not.toContain("BODY-PAGE-3");
  });

  it("still indexes a paper whose leading pages yield only a short title", async () => {
    // 3.3% of the frozen corpus has no usable abstract (scanned pages, mostly).
    // Those papers must stay retrievable by title: a ready manifest record with
    // zero chunks matches nothing and reports no problem while doing it.
    const catalog = makeCatalog([{
      paperKey: "arxiv:2403.19236",
      filePaths: ["lib/a.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();

    await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor: new PagedExtractor(["Short Title"]),
      embedding: new FakeEmbedding(),
      store,
      now: () => new Date(NOW),
    });

    const document = await store.loadPaper("arxiv:2403.19236");
    expect(document!.chunks.length).toBe(1);
    expect(document!.chunks[0]!.text).toContain("Short Title");
    expect(store.manifest.papers["arxiv:2403.19236"]?.chunkCount).toBe(1);
  });

  it("fails a fallback paper whose leading pages yield neither title nor abstract", async () => {
    // Storing it ready with zero chunks would leave a record search can never
    // match, reporting nothing wrong. A failure is visible in the run summary
    // and costs only two pages of parsing to retry.
    const path = "lib/scanned-book.pdf";
    const paperKey = fallbackPaperKey(path);
    const catalog = makeCatalog([], [{ path, fingerprint: fingerprint("f1") }]);
    const store = new MemoryStore();

    const summary = await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      // A cover page with no title line and no abstract — the shape scanned
      // books and stray non-papers take.
      extractor: new PagedExtractor(["   \n\n  \n"]),
      embedding: new FakeEmbedding(),
      store,
      now: () => new Date(NOW),
    });

    expect(summary.failed).toBe(1);
    expect(summary.indexed).toBe(0);
    const record = (await store.loadManifest()).papers[paperKey];
    expect(record?.status).toBe("failed");
    expect(record?.error).toContain("no indexable text");
    expect(await store.loadPaper(paperKey)).toBeNull();
  });

  it("falls back to authoritative arXiv catalog title and abstract when local PDF is scanned or fails extraction", async () => {
    const scannedKey = "arxiv:2403.19236";
    const brokenKey = "arxiv:2403.19237";
    const catalog = makeCatalog(
      [
        { paperKey: scannedKey, filePaths: ["lib/scanned.pdf"], fingerprint: fingerprint("f1") },
        { paperKey: brokenKey, filePaths: ["lib/corrupt.pdf"], fingerprint: fingerprint("f2") },
      ],
      [],
      {
        [scannedKey]: "Scanned Cosmology Survey",
        [brokenKey]: "Unreadable Font Cosmology Study",
      },
    );
    catalog.papers[scannedKey]!.abstract = "Authoritative arXiv abstract for the scanned PDF.";
    catalog.papers[brokenKey]!.abstract = "Authoritative arXiv abstract for the corrupt PDF.";
    const store = new MemoryStore();
    const extractor = new FakeExtractor({ "lib/scanned.pdf": ["   \n\n  \n"] });
    extractor.failFor.add("lib/corrupt.pdf");

    const summary = await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor,
      embedding: new FakeEmbedding(),
      store,
      now: () => new Date(NOW),
    });

    expect(summary).toMatchObject({ indexed: 2, failed: 0, searchablePapers: 2 });
    const scannedDoc = await store.loadPaper(scannedKey);
    expect(scannedDoc?.chunks[0]?.text).toContain("Scanned Cosmology Survey");
    expect(scannedDoc?.chunks[0]?.text).toContain("Authoritative arXiv abstract for the scanned PDF.");
    const brokenDoc = await store.loadPaper(brokenKey);
    expect(brokenDoc?.chunks[0]?.text).toContain("Unreadable Font Cosmology Study");
    expect(brokenDoc?.chunks[0]?.text).toContain("Authoritative arXiv abstract for the corrupt PDF.");
  });

  it("tries secondary duplicate filePaths when filePaths[0] fails extraction", async () => {
    const paperKey = "arxiv:2403.19236";
    const catalog = makeCatalog([{
      paperKey,
      filePaths: ["lib/copy-a-corrupt.pdf", "lib/copy-b-healthy.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();
    const extractor = new FakeExtractor({
      "lib/copy-b-healthy.pdf": [leadingPage("Healthy Duplicate Paper Title", "We extract the abstract from the healthy duplicate copy after the first copy fails.")],
    });
    extractor.failFor.add("lib/copy-a-corrupt.pdf");

    const summary = await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor,
      embedding: new FakeEmbedding(),
      store,
      now: () => new Date(NOW),
    });

    expect(summary).toMatchObject({ indexed: 1, failed: 0 });
    const doc = await store.loadPaper(paperKey);
    expect(doc?.title).toBe("Healthy Duplicate Paper Title");
    expect(doc?.abstract).toContain("healthy duplicate copy");
  });

  it("extracts a title for catalog-identified papers, not only fallback ones", async () => {
    // Only 1.4% of the frozen corpus yields catalog metadata, so a title that
    // only fallback papers receive leaves the rest of the library untitled.
    const catalog = makeCatalog([{
      paperKey: "arxiv:2403.19236",
      filePaths: ["lib/a.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();
    const abstract = "We measure the clustering of luminous red galaxies across a wide redshift range "
      + "and compare the result against a suite of cosmological simulations.";

    await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor: new PagedExtractor([
        `Clustering of Luminous Red Galaxies\n\nJ. Doe\n\nABSTRACT\n${abstract}`,
        "1. INTRODUCTION\nBody text.",
      ]),
      embedding: new FakeEmbedding(),
      store,
      now: () => new Date(NOW),
    });

    const document = await store.loadPaper("arxiv:2403.19236");
    expect(document?.title).toBe("Clustering of Luminous Red Galaxies");
    expect(document?.titleVersion).toBe(TITLE_EXTRACTION_VERSION);
  });

  it("rebuilds an unchanged promoted v1 paper before using the abstract index", async () => {
    const catalog = makeCatalog([{
      paperKey: "arxiv:2403.19236",
      filePaths: ["lib/a.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();
    const extractor = new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] });
    const embedding = new FakeEmbedding();
    await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW) });
    const stored = await store.loadPaper("arxiv:2403.19236");
    expect(stored).not.toBeNull();
    stored!.derivation = undefined;
    await store.savePaper(stored!);
    const record = store.manifest.papers["arxiv:2403.19236"]!;
    record.derivation = undefined;
    const callsBefore = embedding.calls;
    const summary = await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW) });
    expect(summary).toMatchObject({ indexed: 1, reused: 0 });
    expect(embedding.calls).toBe(callsBefore + 1);
    expect((await store.loadPaper("arxiv:2403.19236"))?.derivation).toBeDefined();
  });

  it("resumes eight persisted papers after cancelling the ninth embedding", async () => {
    const catalog = makeCatalog(Array.from({ length: 10 }, (_, i) => ({
      paperKey: `arxiv:2403.${String(10000 + i)}`, filePaths: [`lib/${i}.pdf`], fingerprint: fingerprint(`f${i}`),
    })));
    const store = new MemoryStore();
    const extractor = new FakeExtractor(Object.fromEntries(Array.from({ length: 10 }, (_, i) => [`lib/${i}.pdf`, [LONG_ALPHA]])));
    const embedding = new FakeEmbedding();
    const controller = new AbortController();
    const embed = embedding.embed.bind(embedding);
    embedding.embed = async texts => {
      if (embedding.calls === 8) { controller.abort(); throw new RunCancelledError(); }
      return embed(texts);
    };
    const args = { catalog, source: new FakeSource(), extractor, embedding, store };
    await expect(indexPersonalLibraryFullText({ ...args, signal: controller.signal })).rejects.toThrow();
    expect((await store.loadManifest()).revision).toBe(0);
    expect(Object.keys((await store.loadManifest()).papers)).toHaveLength(0);
    embedding.embed = embed;
    expect(await indexPersonalLibraryFullText(args)).toMatchObject({ indexed: 2, reused: 8 });
    expect(embedding.calls).toBe(10);
    expect(await indexPersonalLibraryFullText({ ...args, now: () => new Date("2026-10-25T00:00:00Z") })).toMatchObject({ indexed: 0, reused: 10 });
    expect(embedding.calls).toBe(10);
  });

  it("keeps committed paper documents when a rebuild fails before the manifest commits", async () => {
    const key = "arxiv:2403.19236";
    const catalog = makeCatalog([{ paperKey: key, filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") }]);
    const store = new MemoryStore(), embedding = new FakeEmbedding();
    const extractor = new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] });
    const args = { catalog, store, embedding, extractor, source: new FakeSource(), now: () => new Date(NOW) };
    await indexPersonalLibraryFullText(args);
    expect(await store.loadPaper(key)).not.toBeNull();

    // A changed observation forces a rebuild; the rebuild fails and the final
    // CAS never happens, so the committed document must still be there.
    extractor.failFor.add("lib/a.pdf");
    const changed = makeCatalog([{ paperKey: key, filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f2") }]);
    await expect(indexPersonalLibraryFullText({
      ...args, catalog: changed, beforeManifestCommit: () => { throw new Error("cancelled"); },
    })).rejects.toThrow("cancelled");
    expect(store.removed.has(key)).toBe(false);
    expect(await store.loadPaper(key)).not.toBeNull();
  });

  it("preserves the previous model's documents when a model switch indexes nothing", async () => {
    const key = "arxiv:2403.19236";
    const catalog = makeCatalog([{ paperKey: key, filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") }]);
    const store = new MemoryStore(), embedding = new FakeEmbedding();
    const extractor = new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] });
    await indexPersonalLibraryFullText({
      catalog, store, embedding, extractor, source: new FakeSource(), now: () => new Date(NOW),
    });
    const previous = await store.loadManifest();

    const failingEmbedding = {
      modelId: "remote-other-model",
      dimension: 8,
      prefixPolicy: "e5" as const,
      embed: async () => { throw new Error("remote embedding unavailable"); },
    };
    await expect(indexPersonalLibraryFullText({
      catalog, store, embedding: failingEmbedding, extractor, source: new FakeSource(),
    })).rejects.toThrow(/previous index was preserved/);
    expect((await store.loadManifest()).modelId).toBe(previous.modelId);
    expect(store.removed.has(key)).toBe(false);
    expect(await store.loadPaper(key)).not.toBeNull();
  });

  it("reuses a staged paper after a failed final CAS without bypassing its next guard", async () => {
    const catalog = makeCatalog([{ paperKey: "arxiv:2403.19236", filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") }]);
    const store = new MemoryStore(), embedding = new FakeEmbedding();
    const args = { catalog, source: new FakeSource(), extractor: new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] }), embedding, store };
    await expect(indexPersonalLibraryFullText({ ...args, beforeManifestCommit: () => { store.manifest.revision++; } })).rejects.toThrow(/stale revision/);
    expect(Object.keys((await store.loadManifest()).papers)).toHaveLength(0);
    await expect(indexPersonalLibraryFullText({ ...args, beforeManifestCommit: () => { throw new Error("guard closed"); } })).rejects.toThrow("guard closed");
    expect(embedding.calls).toBe(1);
    expect(await indexPersonalLibraryFullText(args)).toMatchObject({ indexed: 0, reused: 1 });
  });

  it("resumes a newly saved paper over a failed record at the same timestamp", async () => {
    const path = "lib/a.pdf";
    const catalog = makeCatalog([], [{ path, fingerprint: fingerprint("f1") }]);
    const store = new MemoryStore(), embedding = new FakeEmbedding();
    const extractor = new FakeExtractor({ [path]: [LONG_ALPHA] });
    const args = { catalog, store, embedding, extractor, source: new FakeSource(), now: () => new Date(NOW) };
    extractor.failFor.add(path);
    expect(await indexPersonalLibraryFullText(args)).toMatchObject({ failed: 1 });
    extractor.failFor.clear();
    await expect(indexPersonalLibraryFullText({ ...args, beforeManifestCommit: () => { throw new Error("disk full"); } })).rejects.toThrow();
    expect(await indexPersonalLibraryFullText(args)).toMatchObject({ indexed: 0, reused: 1 });
    expect(embedding.calls).toBe(1);
  });

  it("does not recover a staged fallback when reading its source fails", async () => {
    const key = "arxiv:2403.19236", fp = fingerprint("f1");
    const store = new MemoryStore(), embedding = new FakeEmbedding();
    const extractor = new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] });
    await expect(indexPersonalLibraryFullText({
      catalog: makeCatalog([{ paperKey: key, filePaths: ["lib/a.pdf"], fingerprint: fp }]),
      store, embedding, extractor, source: new FakeSource(),
      beforeManifestCommit: () => { throw new Error("interrupted"); },
    })).rejects.toThrow();
    const document = (await store.loadPaper(key))!;
    document.paperKey = `file:${fp}`;
    await store.savePaper(document);
    const source = new FakeSource();
    source.readBinary = async () => { throw new Error("source unavailable"); };
    expect(await indexPersonalLibraryFullText({
      catalog: makeCatalog([], [{ path: "lib/a.pdf", fingerprint: fp }]),
      store, embedding, extractor, source,
    })).toMatchObject({ reused: 0, failed: 1 });
  });

  it.each(["model", "dimension", "fingerprint", "paths", "derivation", "title-version"])(
    "does not resume a staged paper with a different %s", async mismatch => {
      const key = "arxiv:2403.19236";
      const catalog = makeCatalog([{ paperKey: key, filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") }]);
      const store = new MemoryStore(), embedding = new FakeEmbedding();
      const args = { catalog, source: new FakeSource(), extractor: new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] }), embedding, store };
      await expect(indexPersonalLibraryFullText({ ...args, beforeManifestCommit: () => { throw new Error("disk full"); } })).rejects.toThrow();
      const document = (await store.loadPaper(key))!;
      if (mismatch === "model") document.modelId = "another-model";
      if (mismatch === "dimension") { document.dimension = 8; document.vectors = new Float32Array(document.chunks.length * 8); }
      if (mismatch === "fingerprint") document.observationFingerprints = [fingerprint("f2")];
      if (mismatch === "paths") document.filePaths = ["lib/other.pdf"];
      if (mismatch === "derivation") document.derivation = { ...document.derivation!, parser: { id: "other", version: "1" } };
      if (mismatch === "title-version") document.titleVersion = 1;
      await store.savePaper(document);
      expect(await indexPersonalLibraryFullText(args)).toMatchObject({ indexed: 1, reused: 0 });
      expect(embedding.calls).toBe(2);
    },
  );

  it("reuses unchanged papers without re-extracting", async () => {
    const catalog = makeCatalog([{
      paperKey: "arxiv:2403.19236",
      filePaths: ["lib/a.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();
    const extractor = new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] });
    const embedding = new FakeEmbedding();

    await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW) });
    expect(extractor.calls).toBe(1);
    const summary = await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW) });

    expect(summary.reused).toBe(1);
    expect(summary.indexed).toBe(0);
    expect(extractor.calls).toBe(1); // no re-extraction
    expect((await store.loadManifest()).revision).toBe(2);
  });

  it("re-indexes only the paper whose observation fingerprint changed", async () => {
    const unchanged = makeCatalog([{
      paperKey: "arxiv:2403.19236",
      filePaths: ["lib/a.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();
    const extractor = new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] });
    const embedding = new FakeEmbedding();
    await indexPersonalLibraryFullText({ catalog: unchanged, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW) });

    const changed = makeCatalog([
      {
        paperKey: "arxiv:2403.19236",
        filePaths: ["lib/a.pdf"],
        fingerprint: fingerprint("f2"),
      },
      {
        paperKey: "arxiv:2309.11425",
        filePaths: ["lib/b.pdf"],
        fingerprint: fingerprint("f3"),
      },
    ]);
    const changedExtractor = new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA], "lib/b.pdf": [LONG_BETA] });
    const summary = await indexPersonalLibraryFullText({ catalog: changed, source: new FakeSource(), extractor: changedExtractor, embedding, store, now: () => new Date(NOW) });

    expect(summary.indexed).toBe(2);
    expect(summary.reused).toBe(0);
    const manifest = await store.loadManifest();
    expect(manifest.papers["arxiv:2309.11425"]!.status).toBe("ready");
  });

  it("aborts without deleting or downgrading a ready paper when a normal save rejects a future schema", async () => {
    const paperKey = "arxiv:2403.19236";
    const initial = makeCatalog([{ paperKey, filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") }]);
    const store = new MemoryStore();
    const embedding = new FakeEmbedding();
    await indexPersonalLibraryFullText({
      catalog: initial, source: new FakeSource(), extractor: new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] }),
      embedding, store, now: () => new Date(NOW),
    });
    const readyBefore = structuredClone(store.manifest.papers[paperKey]!);
    const originalSave = store.savePaper.bind(store);
    store.savePaper = async (document) => {
      if (document.paperKey === paperKey) {
        throw new FullTextKnowledgeBaseStoreError("future paper schema", "incompatible");
      }
      return originalSave(document);
    };

    await expect(indexPersonalLibraryFullText({
      catalog: makeCatalog([{ paperKey, filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f2") }]),
      source: new FakeSource(), extractor: new FakeExtractor({ "lib/a.pdf": [LONG_BETA] }),
      embedding, store, now: () => new Date(NOW),
    })).rejects.toMatchObject({ code: "incompatible" });

    expect(store.removed.has(paperKey)).toBe(false);
    expect(store.manifest.papers[paperKey]).toEqual(readyBefore);
    expect(store.manifest.papers[paperKey]?.status).toBe("ready");
  });

  it("records a failed paper without failing the run", async () => {
    const badPath = "lib/bad.pdf";
    const badKey = fallbackPaperKey(badPath);
    const catalog = makeCatalog(
      [
        {
          paperKey: "arxiv:2403.19236",
          filePaths: ["lib/good.pdf"],
          fingerprint: fingerprint("f1"),
        },
      ],
      [{ path: badPath, fingerprint: fingerprint("f2") }],
    );
    const store = new MemoryStore();
    const extractor = new FakeExtractor({ "lib/good.pdf": [LONG_ALPHA], [badPath]: [LONG_BETA] });
    extractor.failFor.add(badPath);
    const embedding = new FakeEmbedding();

    const summary = await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW) });

    expect(summary.indexed).toBe(1);
    expect(summary.failed).toBe(1);
    const manifest = await store.loadManifest();
    expect(manifest.papers[badKey]!.status).toBe("failed");
    expect(manifest.papers[badKey]!.error).toContain("extraction boom");
    expect(manifest.papers["arxiv:2403.19236"]!.status).toBe("ready");
    expect(await store.loadPaper(badKey)).toBeNull();
  });

  it("retries a failed paper on the next run", async () => {
    const path = "lib/a.pdf";
    const key = fallbackPaperKey(path);
    const catalog = makeCatalog([], [{ path, fingerprint: fingerprint("f1") }]);
    const store = new MemoryStore();
    const extractor = new FakeExtractor({ [path]: [LONG_ALPHA] });
    const embedding = new FakeEmbedding();
    extractor.failFor.add(path);
    await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW) });
    expect((await store.loadManifest()).papers[key]!.status).toBe("failed");

    extractor.failFor.clear();
    const summary = await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW) });
    expect(summary.indexed).toBe(1);
    expect((await store.loadManifest()).papers[key]!.status).toBe("ready");
  });

  it("rejects non-finite embedding vectors cleanly without poisoning the knowledge base", async () => {
    const catalog = makeCatalog([{
      paperKey: "arxiv:2403.19236",
      filePaths: ["lib/a.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();
    const badEmbedding: EmbeddingModel = {
      modelId: "fake-e5-q8",
      dimension: 4,
      prefixPolicy: "e5",
      async embed(texts) {
        return texts.map(() => new Float32Array([1, Number.NaN, 0, Number.POSITIVE_INFINITY]));
      },
    };
    const summary = await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor: new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] }),
      embedding: badEmbedding,
      store,
      now: () => new Date(NOW),
    });
    expect(summary).toMatchObject({ indexed: 0, failed: 1, searchablePapers: 0 });
    expect((await store.loadManifest()).papers["arxiv:2403.19236"]?.status).toBe("failed");
    expect((await store.loadManifest()).papers["arxiv:2403.19236"]?.error).toMatch(/non-finite/i);
    expect(await store.loadPaper("arxiv:2403.19236")).toBeNull();
  });

  it("prunes papers that left the catalog and their documents", async () => {
    const catalog = makeCatalog([{
      paperKey: "arxiv:2403.19236",
      filePaths: ["lib/a.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();
    const extractor = new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] });
    const embedding = new FakeEmbedding();
    await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW) });

    const shrunk = makeCatalog([]);
    const summary = await indexPersonalLibraryFullText({ catalog: shrunk, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW) });

    expect(summary.pruned).toBe(1);
    expect(store.removed.has("arxiv:2403.19236")).toBe(true);
    expect(await store.loadPaper("arxiv:2403.19236")).toBeNull();
    expect((await store.loadManifest()).papers).toEqual({});
  });

  it.each([false, true])("repairs a manifest whose ready paper file was overwritten (fallback: %s)", async (fallback) => {
    const path = "lib/a.pdf";
    const key = fallback ? fallbackPaperKey(path) : "arxiv:2403.19236";
    const catalog = fallback
      ? makeCatalog([], [{ path, fingerprint: fingerprint("f1") }])
      : makeCatalog([{ paperKey: key, filePaths: [path], fingerprint: fingerprint("f1") }]);
    const store = new MemoryStore();
    const extractor = new FakeExtractor({ [path]: [LONG_ALPHA] });
    const embedding = new FakeEmbedding();
    await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store });
    const previous = (await store.loadPaper(key))!;
    // Reproduce the real snapshot: current abstract manifest, but an older
    // full-text document at the same paper path.
    previous.titleVersion = TITLE_EXTRACTION_VERSION - 1;
    previous.derivation = { ...previous.derivation!, chunkerVersion: 2, embeddingInputVersion: 1 };
    previous.textHash = fingerprint("aa");
    await store.savePaper(previous);
    const callsBefore = extractor.calls;

    const summary = await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store });

    expect(summary).toMatchObject({ indexed: 1, reused: 0, failed: 0 });
    expect(extractor.calls).toBe(callsBefore + 1);
    const repaired = (await store.loadPaper(key))!;
    expect(repaired.textHash).toBe(store.manifest.papers[key]?.textHash);
    expect(repaired.derivation).toEqual(store.manifest.papers[key]?.derivation);
    expect(repaired.titleVersion).toBe(TITLE_EXTRACTION_VERSION);
  });

  it("rebuilds a populated knowledge base when the embedding model changes", async () => {
    const catalog = makeCatalog([{
      paperKey: "arxiv:2403.19236",
      filePaths: ["lib/a.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();
    const extractor = new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] });
    await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding: new FakeEmbedding(), store, now: () => new Date(NOW) });

    const otherModel = new FakeEmbedding();
    (otherModel as unknown as { modelId: string }).modelId = "other-model";
    const switched = await indexPersonalLibraryFullText({
      catalog, source: new FakeSource(), extractor, embedding: otherModel, store, now: () => new Date(NOW),
    });
    expect(switched).toMatchObject({ indexed: 1, reused: 0, failed: 0 });
    expect((await store.loadManifest()).modelId).toBe("other-model");
    expect((await store.loadPaper("arxiv:2403.19236"))?.modelId).toBe("other-model");
  });

  it("rejects a store bound to different fingerprints", async () => {
    const catalog = makeCatalog([{
      paperKey: "arxiv:2403.19236",
      filePaths: ["lib/a.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();
    store.manifest.scopeFingerprint = `sha256:${"c".repeat(64)}`;
    await expect(indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor: new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] }),
      embedding: new FakeEmbedding(),
      store,
      now: () => new Date(NOW),
    })).rejects.toThrow(/do not match/);
  });

  it("searches with explainable hit evidence", async () => {
    const catalog = makeCatalog([{
      paperKey: "arxiv:2403.19236",
      filePaths: ["lib/a.pdf"],
      fingerprint: fingerprint("f1"),
    }]);
    const store = new MemoryStore();
    const extractor = new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA, LONG_BETA] });
    // Build the embedding map from the real chunk texts so the fixture is
    // robust to chunk-boundary decisions: the alpha page becomes one chunk
    // (page 1), the beta page another (page 2).
    const chunks = chunkFullText([LONG_ALPHA, LONG_BETA]);
    const alphaChunk = chunks.find((chunk) => chunk.text.includes("alpha"))!;
    const betaChunk = chunks.find((chunk) => chunk.text.includes("beta"))!;
    const alpha = new Float32Array([1, 0, 0, 0]);
    const beta = new Float32Array([0, 1, 0, 0]);
    const embedding = new FakeEmbedding({
      [`query: ${alphaChunk.text}`]: alpha,
      [`passage: ${alphaChunk.text}`]: alpha,
      [`passage: ${betaChunk.text}`]: beta,
    });
    await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW) });

    const matches = await searchFullTextKnowledgeBase({
      store,
      embedding,
      queryText: alphaChunk.text,
    });

    expect(matches.length).toBe(1);
    expect(matches[0]!.paperKey).toBe("arxiv:2403.19236");
    expect(matches[0]!.hits[0]!.text).toContain("alpha");
    expect(matches[0]!.hits[0]!.page).toBe(1);
    expect(matches[0]!.score).toBeCloseTo(1, 5);
    expect(matches[0]!.rankingScore).toBeCloseTo(2 / 61, 12);
  });

  it("fuses lexical title matches into ranking without extra embedding calls", async () => {
    const catalog = makeCatalog([
      { paperKey: "arxiv:2403.19236", filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") },
      { paperKey: "arxiv:2501.00001", filePaths: ["lib/b.pdf"], fingerprint: fingerprint("f2") },
    ]);
    const store = new MemoryStore();
    const extractor = new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA], "lib/b.pdf": [LONG_BETA] });
    // The alpha chunk scores 0.9 against the query; the second paper's title
    // matches the query exactly ("Title of arxiv:2501.00001"), so the lexical
    // fusion must outrank the chunk evidence.
    const alphaChunk = chunkFullText([LONG_ALPHA]).find((chunk) => chunk.text.includes("alpha"))!;
    const betaChunk = chunkFullText([LONG_BETA]).find((chunk) => chunk.text.includes("beta"))!;
    const queryVec = new Float32Array([1, 0, 0, 0]);
    const nearQuery = new Float32Array([0.9, Math.sqrt(1 - 0.9 * 0.9), 0, 0]);
    const unrelated = new Float32Array([0, 1, 0, 0]);
    const embedding = new FakeEmbedding({
      [`query: ${alphaChunk.text}`]: queryVec,
      [`passage: ${alphaChunk.text}`]: nearQuery,
      [`passage: ${betaChunk.text}`]: unrelated,
    });
    await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW) });

    const callsBeforeSearch = embedding.calls;
    const matches = await searchFullTextKnowledgeBase({
      store,
      embedding,
      queryText: "Title of arxiv:2501.00001",
      titles: new Map([
        ["arxiv:2403.19236", "Title of arxiv:2403.19236"],
        ["arxiv:2501.00001", "Title of arxiv:2501.00001"],
      ]),
    });

    expect(matches.length).toBe(2);
    expect(matches[0]!.paperKey).toBe("arxiv:2501.00001");
    expect(matches[0]!.score).toBeCloseTo(1, 5);
    expect(matches[0]!.rankingScore).toBeCloseTo(1 / 62 + 1 / 61, 12);
    expect(matches[1]!.paperKey).toBe("arxiv:2403.19236");
    // Lexical fusion adds no extra embedding calls: exactly one for the query.
    expect(embedding.calls).toBe(callsBeforeSearch + 1);
  });

  it("rejects a search before embedding when the knowledge base was built with a different model", async () => {
    const catalog = makeCatalog([
      { paperKey: "arxiv:2403.19236", filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") },
    ]);
    const store = new MemoryStore();
    const extractor = new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] });
    const embedding = new FakeEmbedding();
    await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW) });

    // Same dimension, different modelId: cross-model cosine is meaningless and
    // the query embedding must not be spent before the guard rejects.
    let embedCalls = 0;
    const otherModel: EmbeddingModel = {
      modelId: "other-model",
      dimension: 4,
      prefixPolicy: "e5",
      async embed(texts: readonly string[]) {
        embedCalls += texts.length;
        return texts.map(() => new Float32Array(4));
      },
    };

    await expect(
      searchFullTextKnowledgeBase({ store, embedding: otherModel, queryText: "anything" }),
    ).rejects.toThrow(/built with model fake-e5-q8/);
    expect(embedCalls).toBe(0);

    // Lexical-only BM25 search never invokes the embedding model and must still
    // work even when the configured embedding model changed.
    const lexical = await searchFullTextKnowledgeBase({
      store,
      embedding: otherModel,
      queryText: "alpha",
      mode: "lexical",
    });
    expect(lexical.map((match) => match.paperKey)).toEqual(["arxiv:2403.19236"]);
    expect(embedCalls).toBe(0);
  });

  describe("search cancellation", () => {
    async function indexedStore(): Promise<MemoryStore> {
      const catalog = makeCatalog([
        { paperKey: "arxiv:2403.19236", filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") },
      ]);
      const store = new MemoryStore();
      const extractor = new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] });
      await indexPersonalLibraryFullText({
        catalog, source: new FakeSource(), extractor, embedding: new FakeEmbedding(), store, now: () => new Date(NOW),
      });
      return store;
    }

    it("rejects with a cancellation before embedding when the signal is already aborted", async () => {
      const store = await indexedStore();
      const embedding = new FakeEmbedding();
      const controller = new AbortController();
      controller.abort("superseded by a newer query");

      const search = searchFullTextKnowledgeBase({
        store, embedding, queryText: "alpha", signal: controller.signal,
      });
      await expect(search).rejects.toBeInstanceOf(RunCancelledError);
      await expect(search).rejects.toThrow("superseded by a newer query");
      expect(embedding.calls).toBe(0);
    });

    it("passes the signal to the query embedding and rejects when aborted mid-flight", async () => {
      const store = await indexedStore();
      const controller = new AbortController();
      let seen: AbortSignal | undefined;
      const embedding: EmbeddingModel = {
        modelId: "fake-e5-q8",
        dimension: 4,
        prefixPolicy: "e5",
        embed(_texts, options) {
          seen = options?.signal;
          return new Promise((_resolve, reject) => {
            options?.signal?.addEventListener("abort", () => reject(new Error("embed aborted")), { once: true });
          });
        },
      };

      const search = searchFullTextKnowledgeBase({
        store, embedding, queryText: "alpha", signal: controller.signal,
      });
      const outcome = expect(search).rejects.toThrow("embed aborted");
      await Promise.resolve();
      await new Promise((resolve) => setTimeout(resolve, 0));
      expect(seen).toBe(controller.signal);
      controller.abort();
      await outcome;
    });

    it("still reports cancellation when the embedder ignores the signal", async () => {
      const store = await indexedStore();
      const controller = new AbortController();
      const embedding: EmbeddingModel = {
        modelId: "fake-e5-q8",
        dimension: 4,
        prefixPolicy: "e5",
        async embed(texts) {
          controller.abort("superseded");
          return texts.map(() => new Float32Array(4));
        },
      };

      await expect(searchFullTextKnowledgeBase({
        store, embedding, queryText: "alpha", signal: controller.signal,
      })).rejects.toBeInstanceOf(RunCancelledError);
    });
  });

  it("indexes unresolved files with content-addressed keys and extracted titles", async () => {
    const catalog = makeCatalog(
      [{ paperKey: "arxiv:2403.19236", filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") }],
      [{ path: "lib/local.pdf", fingerprint: fingerprint("f2") }],
    );
    const store = new MemoryStore();
    const extractor = new FakeExtractor({
      "lib/a.pdf": [LONG_ALPHA],
      "lib/local.pdf": ["Attention Local Paper\nAbstract body of the local paper."],
    });
    const embedding = new FakeEmbedding();
    const summary = await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor,
      embedding,
      store,
      now: () => new Date(NOW),
    });

    expect(summary.indexed).toBe(2);
    const fallbackKey = fallbackPaperKey("lib/local.pdf");
    const manifest = await store.loadManifest();
    expect(manifest.papers[fallbackKey]?.status).toBe("ready");
    expect(manifest.papers[fallbackKey]?.title).toBe("Attention Local Paper");
    expect(manifest.papers[fallbackKey]?.filePaths).toEqual(["lib/local.pdf"]);
    const document = await store.loadPaper(fallbackKey);
    expect(document?.title).toBe("Attention Local Paper");
    expect(document?.chunks.length).toBeGreaterThan(0);
    // arXiv papers keep their catalog title and no extracted title.
    expect(manifest.papers["arxiv:2403.19236"]?.title).toBeUndefined();
  });

  it("reuses unchanged unresolved files and prunes removed ones", async () => {
    const makeCatalogWithLocal = (present: boolean) => makeCatalog(
      [{ paperKey: "arxiv:2403.19236", filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") }],
      present ? [{ path: "lib/local.pdf", fingerprint: fingerprint("f2") }] : [],
    );
    const run = async (catalog: PersonalLibraryCatalog, store: MemoryStore) => {
      const extractor = new FakeExtractor({
        "lib/a.pdf": [LONG_ALPHA],
        "lib/local.pdf": ["Attention Local Paper\nAbstract body."],
      });
      return indexPersonalLibraryFullText({
        catalog,
        source: new FakeSource(),
        extractor,
        embedding: new FakeEmbedding(),
        store,
        now: () => new Date(NOW),
      });
    };
    const store = new MemoryStore();
    await run(makeCatalogWithLocal(true), store);
    // Unchanged file reuses; nothing new indexed.
    const second = await run(makeCatalogWithLocal(true), store);
    expect(second.indexed).toBe(0);
    expect(second.reused).toBe(2);
    // Removed file prunes its fallback document.
    const third = await run(makeCatalogWithLocal(false), store);
    expect(third.pruned).toBe(1);
    const manifest = await store.loadManifest();
    expect(manifest.papers[fallbackPaperKey("lib/local.pdf")]).toBeUndefined();
  });

  it("rebuilds legacy observation-key fallback documents with unknown derivation", async () => {
    const path = "lib/legacy.pdf";
    const pdfBytes = "legacy-pdf-bytes";
    const observation = fingerprint("c3");
    const legacyKey = `file:${observation}`;
    const contentKey = fallbackPaperKey(pdfBytes);
    const source = new FakeSource({ [path]: pdfBytes });
    const store = new MemoryStore();
    const legacyDocument: FullTextPaperDocument = {
      schemaVersion: FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION,
      paperKey: legacyKey,
      modelId: "fake-e5-q8",
      dimension: 4,
      textHash: fingerprint("d4"),
      title: "Legacy Local Paper",
      titleVersion: TITLE_EXTRACTION_VERSION,
      filePaths: [path],
      observationFingerprints: [observation],
      chunks: [{ index: 0, page: 1, text: "legacy chunk" }],
      vectors: new Float32Array([1, 2, 3, 4]),
      updatedAt: NOW,
    };
    await store.savePaper(legacyDocument);
    await store.replaceManifest({
      ...(await store.loadManifest()),
      papers: { [legacyKey]: {
        paperKey: legacyKey,
        status: "ready",
        modelId: legacyDocument.modelId,
        dimension: legacyDocument.dimension,
        textHash: legacyDocument.textHash,
        title: legacyDocument.title,
        titleVersion: legacyDocument.titleVersion,
        filePaths: legacyDocument.filePaths,
        observationFingerprints: legacyDocument.observationFingerprints,
        chunkCount: legacyDocument.chunks.length,
        updatedAt: NOW,
      } },
    }, 0);
    const extractor = new FakeExtractor({ [pdfBytes]: [LONG_BETA] });
    const embedding = new FakeEmbedding();

    const summary = await indexPersonalLibraryFullText({
      catalog: makeCatalog([], [{ path, fingerprint: observation }]),
      source,
      extractor,
      embedding,
      store,
      now: () => new Date(NOW),
    });

    expect(summary).toMatchObject({ indexed: 1, reused: 0, failed: 0 });
    expect(extractor.calls).toBe(1);
    expect(embedding.calls).toBe(1);
    const manifest = await store.loadManifest();
    expect(manifest.papers[legacyKey]).toBeUndefined();
    expect(manifest.papers[contentKey]).toMatchObject({
      status: "ready",
      contentHash: `sha256:${sha256Hex(pdfBytes)}`,
      filePaths: [path],
      observationFingerprints: [observation],
    });
    expect((await store.loadPaper(contentKey))!.chunks.some((chunk) => chunk.text.includes("legacy chunk"))).toBe(false);
    expect((await store.loadPaper(contentKey))!.derivation).toBeDefined();
  });

  it.each(["missing", "outdated", "current"] as const)(
    "quarantines obsolete migration sources after rebuild failure (%s derivation)",
    async (version) => {
      const path = "lib/legacy.pdf";
      const bytes = "migration-failure-pdf";
      const observation = fingerprint("c3");
      const legacyKey = `file:${observation}`;
      const contentKey = fallbackPaperKey(bytes);
      const source = new FakeSource({ [path]: bytes });
      const store = new MemoryStore();
      const catalog = makeCatalog([], [{ path, fingerprint: observation }]);
      const extractor = new FakeExtractor({ [bytes]: [LONG_ALPHA] });
      const embedding = new FakeEmbedding();
      await indexPersonalLibraryFullText({ catalog, source, extractor, embedding, store });
      const document = (await store.loadPaper(contentKey))!;
      document.paperKey = legacyKey;
      document.contentHash = undefined;
      if (version === "missing") document.derivation = undefined;
      if (version === "outdated") document.derivation = {
        ...document.derivation!, chunkerVersion: 2, embeddingInputVersion: 1,
      };
      await store.savePaper(document);
      const record = store.manifest.papers[contentKey]!;
      store.manifest.papers = { [legacyKey]: {
        ...record, paperKey: legacyKey, contentHash: undefined, derivation: document.derivation,
      } };
      await store.removePaper(contentKey);
      const originalSave = store.savePaper.bind(store);
      store.savePaper = async (next) => {
        if (next.paperKey === contentKey) throw new Error("disk full");
        await originalSave(next);
      };

      const summary = await indexPersonalLibraryFullText({ catalog, source, extractor, embedding, store });

      expect(summary.failed).toBe(1);
      expect(summary.searchablePapers).toBe(version === "current" ? 1 : 0);
      expect(store.manifest.papers[legacyKey]?.status).toBe(version === "current" ? "ready" : "failed");
      // Retain the old document on disk; quarantine only its search eligibility.
      expect(await store.loadPaper(legacyKey)).not.toBeNull();
      expect(store.removed.has(legacyKey)).toBe(false);

      store.savePaper = originalSave;
      const retry = await indexPersonalLibraryFullText({ catalog, source, extractor, embedding, store });
      expect(retry.failed).toBe(0);
      expect(retry.searchablePapers).toBe(1);
      expect(store.manifest.papers[legacyKey]).toBeUndefined();
      expect(store.manifest.papers[contentKey]?.status).toBe("ready");
    },
  );

  it("does not search an obsolete same-path record after its rebuild fails", async () => {
    const paperKey = "arxiv:2403.19236";
    const catalog = makeCatalog([{ paperKey, filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") }]);
    const store = new MemoryStore();
    const extractor = new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] });
    const embedding = new FakeEmbedding();
    await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store });
    store.manifest.papers[paperKey]!.derivation = undefined;
    const obsolete = (await store.loadPaper(paperKey))!;
    obsolete.derivation = undefined;
    await store.savePaper(obsolete);
    const failingEmbedding: EmbeddingModel = {
      modelId: embedding.modelId,
      dimension: embedding.dimension,
      prefixPolicy: embedding.prefixPolicy,
      async embed() { throw new Error("embedding backend failed"); },
    };
    const summary = await indexPersonalLibraryFullText({
      catalog, source: new FakeSource(), extractor, embedding: failingEmbedding, store,
    });
    expect(summary).toMatchObject({ failed: 1, searchablePapers: 0 });
    expect(store.manifest.papers[paperKey]?.status).toBe("failed");
  });

  it("aborts without deleting or downgrading a fallback when rebind save rejects a future schema", async () => {
    const oldPath = "lib/original.pdf";
    const newPath = "lib/renamed.pdf";
    const bytes = "same-future-protected-pdf";
    const paperKey = fallbackPaperKey(bytes);
    const source = new FakeSource({ [oldPath]: bytes, [newPath]: bytes });
    const store = new MemoryStore();
    const embedding = new FakeEmbedding();
    await indexPersonalLibraryFullText({
      catalog: makeCatalog([], [{ path: oldPath, fingerprint: fingerprint("a1") }]), source,
      extractor: new FakeExtractor({ [bytes]: [LONG_ALPHA] }), embedding, store, now: () => new Date(NOW),
    });
    const readyBefore = structuredClone(store.manifest.papers[paperKey]!);
    store.savePaper = async () => {
      throw new FullTextKnowledgeBaseStoreError("future fallback schema", "incompatible");
    };

    await expect(indexPersonalLibraryFullText({
      catalog: makeCatalog([], [{ path: newPath, fingerprint: fingerprint("a2") }]), source,
      extractor: new FakeExtractor({ [bytes]: [LONG_ALPHA] }), embedding, store, now: () => new Date(NOW),
    })).rejects.toMatchObject({ code: "incompatible" });

    expect(store.removed.has(paperKey)).toBe(false);
    expect(store.manifest.papers[paperKey]).toEqual(readyBefore);
    expect(store.manifest.papers[paperKey]?.status).toBe("ready");
  });

  it("does not content-reuse a v2 fallback when extractor derivation changes", async () => {
    const path = "lib/local.pdf";
    const pdfBytes = "stable-fallback-bytes";
    const source = new FakeSource({ [path]: pdfBytes });
    const store = new MemoryStore();
    const calls = { first: 0, second: 0 };
    const engine = (version: string, key: keyof typeof calls): PdfTextExtractor => ({
      provenance: { id: "fallback-extractor", version },
      async extractPdfText() {
        calls[key] += 1;
        return { pages: [LONG_ALPHA] };
      },
    });
    const embedding = new FakeEmbedding();
    await indexPersonalLibraryFullText({
      catalog: makeCatalog([], [{ path, fingerprint: fingerprint("a1") }]),
      source,
      extractor: engine("1", "first"),
      embedding,
      store,
      now: () => new Date(NOW),
    });
    const before = embedding.calls;
    const summary = await indexPersonalLibraryFullText({
      catalog: makeCatalog([], [{ path, fingerprint: fingerprint("a2") }]),
      source,
      extractor: engine("2", "second"),
      embedding,
      store,
      now: () => new Date(NOW),
    });
    expect(summary).toMatchObject({ indexed: 1, reused: 0 });
    expect(calls.second).toBe(1);
    expect(embedding.calls).toBe(before + 1);
  });

  it("does not reuse a v2 migration source when extractor derivation changes", async () => {
    const path = "lib/legacy.pdf";
    const bytes = "migration-pdf-bytes";
    const observation = fingerprint("c1");
    const legacyKey = `file:${observation}`;
    const source = new FakeSource({ [path]: bytes });
    const store = new MemoryStore();
    const legacyDocument: FullTextPaperDocument = {
      schemaVersion: FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION,
      paperKey: legacyKey,
      modelId: "fake-e5-q8",
      dimension: 4,
      textHash: fingerprint("c2"),
      titleVersion: TITLE_EXTRACTION_VERSION,
      filePaths: [path],
      observationFingerprints: [observation],
      derivation: { parser: { id: "old-parser", version: "1" }, chunkerVersion: 2, embeddingInputVersion: 1 },
      chunks: [{ index: 0, page: 1, text: "legacy chunk" }],
      vectors: new Float32Array([1, 2, 3, 4]),
      updatedAt: NOW,
    };
    await store.savePaper(legacyDocument);
    await store.replaceManifest({
      ...(await store.loadManifest()),
      papers: { [legacyKey]: {
        paperKey: legacyKey, status: "ready", modelId: legacyDocument.modelId,
        dimension: legacyDocument.dimension, textHash: legacyDocument.textHash,
        filePaths: legacyDocument.filePaths, observationFingerprints: legacyDocument.observationFingerprints,
        derivation: legacyDocument.derivation, chunkCount: 1, titleVersion: TITLE_EXTRACTION_VERSION, updatedAt: NOW,
      } },
    }, 0);
    let parseCalls = 0;
    const extractor: PdfTextExtractor = {
      provenance: { id: "new-extractor", version: "2" },
      async extractPdfText() {
        parseCalls += 1;
        return { pages: [LONG_BETA] };
      },
    };
    const embedding = new FakeEmbedding();
    const summary = await indexPersonalLibraryFullText({
      catalog: makeCatalog([], [{ path, fingerprint: observation }]), source, extractor, embedding, store,
      now: () => new Date(NOW),
    });
    expect(summary).toMatchObject({ indexed: 1, reused: 0 });
    expect(parseCalls).toBe(1);
    expect(embedding.calls).toBe(1);
  });

  it.each([false, true])("rebuilds a fallback with missing derivation (renamed: %s)", async (renamed) => {
    const oldPath = "lib/old-name.pdf";
    const newPath = renamed ? "lib/renamed.pdf" : oldPath;
    const bytes = "same-pdf-bytes";
    const source = new FakeSource({ [oldPath]: bytes, [newPath]: bytes });
    const store = new MemoryStore();
    const extractor = new FakeExtractor({ [bytes]: [LONG_ALPHA] });
    const embedding = new FakeEmbedding();
    await indexPersonalLibraryFullText({
      catalog: makeCatalog([], [{ path: oldPath, fingerprint: fingerprint("a1") }]),
      source, extractor, embedding, store, now: () => new Date(NOW),
    });
    const paperKey = fallbackPaperKey(bytes);
    const stored = (await store.loadPaper(paperKey))!;
    stored.derivation = undefined;
    await store.savePaper(stored);
    store.manifest.papers[paperKey]!.derivation = undefined;
    const callsBefore = embedding.calls;

    const summary = await indexPersonalLibraryFullText({
      catalog: makeCatalog([], [{ path: newPath, fingerprint: fingerprint(renamed ? "b2" : "a1") }]),
      source, extractor, embedding, store, now: () => new Date(NOW),
    });

    expect(summary).toMatchObject({ indexed: 1, reused: 0 });
    expect(embedding.calls).toBe(callsBefore + 1);
    expect((await store.loadPaper(paperKey))?.derivation).toBeDefined();
  });

  it("keeps a fallback paper key and vectors when the PDF is renamed", async () => {
    const oldPath = "lib/old-name.pdf";
    const newPath = "lib/renamed.pdf";
    const pdfBytes = "same-pdf-bytes";
    const source = new FakeSource({ [oldPath]: pdfBytes, [newPath]: pdfBytes });
    const store = new MemoryStore();
    const firstExtractor = new FakeExtractor({
      [pdfBytes]: ["Stable Local Paper Title\nAbstract body."],
    });
    const firstEmbedding = new FakeEmbedding();
    const first = await indexPersonalLibraryFullText({
      catalog: makeCatalog([], [{ path: oldPath, fingerprint: fingerprint("a1") }]),
      source,
      extractor: firstExtractor,
      embedding: firstEmbedding,
      store,
      now: () => new Date(NOW),
    });
    const paperKey = fallbackPaperKey(pdfBytes);
    expect(first.indexed).toBe(1);
    expect((await store.loadManifest()).papers[paperKey]?.filePaths).toEqual([oldPath]);

    const secondExtractor = new FakeExtractor({
      [pdfBytes]: ["Stable Local Paper Title\nAbstract body."],
    });
    const secondEmbedding = new FakeEmbedding();
    const second = await indexPersonalLibraryFullText({
      catalog: makeCatalog([], [{ path: newPath, fingerprint: fingerprint("b2") }]),
      source,
      extractor: secondExtractor,
      embedding: secondEmbedding,
      store,
      now: () => new Date(NOW),
    });

    expect(second.indexed).toBe(0);
    expect(second.reused).toBe(1);
    expect(secondExtractor.calls).toBe(0);
    expect(secondEmbedding.calls).toBe(0);
    expect((await store.loadManifest()).papers[paperKey]?.filePaths).toEqual([newPath]);
    expect((await store.loadPaper(paperKey))?.filePaths).toEqual([newPath]);
  });

  describe("identical unresolved PDFs in several folders", () => {
    // The first differing character sorts one way by code unit and the other by
    // locale (uppercase before lowercase, accents). Stored path arrays must follow
    // code-unit order whatever the host locale does.
    it.each([
      [["Zotero/x.pdf", "arXiv/x.pdf"], ["Zotero/x.pdf", "arXiv/x.pdf"]],
      [["a/x.pdf", "B/x.pdf"], ["B/x.pdf", "a/x.pdf"]],
      [["cosmology/a.pdf", "Reviews/a.pdf"], ["Reviews/a.pdf", "cosmology/a.pdf"]],
      [["é.pdf", "z.pdf"], ["z.pdf", "é.pdf"]],
    ])("merges %j into one paper listing its files as %j", async (paths, expected) => {
      const bytes = "same-pdf-bytes";
      const source = new FakeSource({ [paths[0]!]: bytes, [paths[1]!]: bytes });
      const store = new MemoryStore();
      const fingerprints: Record<string, string> = {
        [paths[0]!]: fingerprint("a1"),
        [paths[1]!]: fingerprint("b2"),
      };
      const run = () => indexPersonalLibraryFullText({
        catalog: makeCatalog([], paths.map((path) => ({ path, fingerprint: fingerprints[path]! }))),
        source,
        extractor: new FakeExtractor({ [bytes]: ["Stable Local Paper Title\nAbstract body."] }),
        embedding: new FakeEmbedding(),
        store,
        now: () => new Date(NOW),
      });

      const first = await run();
      expect(first).toMatchObject({ indexed: 1, reused: 0, failed: 0 });
      const record = (await store.loadManifest()).papers[fallbackPaperKey(bytes)];
      expect(record).toMatchObject({ status: "ready", filePaths: expected });
      expect(record?.observationFingerprints).toEqual(expected.map((path) => fingerprints[path]));

      const second = await run();
      expect(second).toMatchObject({ indexed: 0, reused: 1, failed: 0 });
    });
  });

  it("records an unsavable paper's files in stored order so the manifest still commits", async () => {
    // A catalog entry that lists its files out of order cannot be stored as a
    // paper document. That paper must fail alone: its failed record is written
    // in the order the manifest decoder demands, files and fingerprints paired.
    const catalog = makeCatalog([
      { paperKey: "arxiv:2403.19236", filePaths: ["lib/b.pdf", "lib/a.pdf"], fingerprint: fingerprint("f1") },
      { paperKey: "arxiv:2501.00001", filePaths: ["lib/c.pdf"], fingerprint: fingerprint("f2") },
    ]);
    catalog.files["lib/a.pdf"]!.observationFingerprint = fingerprint("aa");
    catalog.files["lib/b.pdf"]!.observationFingerprint = fingerprint("bb");
    const store = new MemoryStore();

    const summary = await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor: new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA], "lib/b.pdf": [LONG_ALPHA], "lib/c.pdf": [LONG_BETA] }),
      embedding: new FakeEmbedding(),
      store,
      now: () => new Date(NOW),
    });

    expect(summary).toMatchObject({ indexed: 1, failed: 1 });
    const manifest = await store.loadManifest();
    expect(manifest.papers["arxiv:2501.00001"]?.status).toBe("ready");
    expect(manifest.papers["arxiv:2403.19236"]).toMatchObject({
      status: "failed",
      filePaths: ["lib/a.pdf", "lib/b.pdf"],
      observationFingerprints: [fingerprint("aa"), fingerprint("bb")],
    });
  });

  it("fails only the affected fallback paper when its stored document is corrupt", async () => {
    const oldPath = "lib/old-name.pdf";
    const newPath = "lib/renamed.pdf";
    const pdfBytes = "same-pdf-bytes";
    const source = new FakeSource({ [oldPath]: pdfBytes, [newPath]: pdfBytes });
    const store = new MemoryStore();
    const first = await indexPersonalLibraryFullText({
      catalog: makeCatalog([], [{ path: oldPath, fingerprint: fingerprint("a1") }]),
      source,
      extractor: new FakeExtractor({ [pdfBytes]: ["Stable Local Paper Title\nAbstract body."] }),
      embedding: new FakeEmbedding(),
      store,
      now: () => new Date(NOW),
    });
    const paperKey = fallbackPaperKey(pdfBytes);
    expect(first.indexed).toBe(1);

    // The stored document for the fallback paper is now corrupt.
    const originalLoadPaper = store.loadPaper.bind(store);
    store.loadPaper = async (key: string) => {
      if (key === paperKey) throw new Error("corrupt-or-unreadable");
      return originalLoadPaper(key);
    };

    const second = await indexPersonalLibraryFullText({
      catalog: makeCatalog(
        [{ paperKey: "arxiv:2403.19236", filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") }],
        [{ path: newPath, fingerprint: fingerprint("b2") }],
      ),
      source,
      extractor: new FakeExtractor({ "lib/a.pdf": [LONG_ALPHA] }),
      embedding: new FakeEmbedding(),
      store,
      now: () => new Date(NOW),
    });

    // The corrupt fallback paper fails alone; the arXiv paper still indexes.
    expect(second.failed).toBe(1);
    expect(second.indexed).toBe(1);
    const manifest = await store.loadManifest();
    expect(manifest.papers[paperKey]?.status).toBe("failed");
    expect(manifest.papers["arxiv:2403.19236"]?.status).toBe("ready");
    // The overwritten ready document leaves no orphan behind.
    expect(store.removed.has(paperKey)).toBe(true);
  });

  it("skips a corrupt ready document during search instead of failing the query", async () => {
    const catalog = makeCatalog([
      { paperKey: "arxiv:2403.19236", filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") },
    ], [
      { path: "lib/local.pdf", fingerprint: fingerprint("f2") },
    ]);
    const store = new MemoryStore();
    const extractor = new FakeExtractor({
      "lib/a.pdf": [LONG_ALPHA],
      "lib/local.pdf": ["Local Paper Title\nAbstract body of the local paper."],
    });
    const embedding = new FakeEmbedding();
    await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW) });
    const paperKey = fallbackPaperKey("lib/local.pdf");

    const originalLoadPaper = store.loadPaper.bind(store);
    store.loadPaper = async (key: string) => {
      if (key === paperKey) throw new Error("corrupt-or-unreadable");
      return originalLoadPaper(key);
    };

    const matches = await searchFullTextKnowledgeBase({
      store,
      embedding,
      queryText: "alpha",
    });
    expect(matches.length).toBe(1);
    expect(matches[0]!.paperKey).toBe("arxiv:2403.19236");
  });

  it("ranks a literal token hit above misleading chunk similarity", async () => {
    const catalog = makeCatalog(
      [
        { paperKey: "arxiv:2403.19236", filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") },
        { paperKey: "arxiv:2501.00001", filePaths: ["lib/b.pdf"], fingerprint: fingerprint("f2") },
        { paperKey: "arxiv:2601.00001", filePaths: ["lib/c.pdf"], fingerprint: fingerprint("f3") },
        { paperKey: "arxiv:2601.00002", filePaths: ["lib/d.pdf"], fingerprint: fingerprint("f4") },
      ],
      [],
      { "arxiv:2403.19236": "The Pan-STARRS Survey" },
    );
    const store = new MemoryStore();
    const alphaPage = "Pan-STARRS survey. Pan-STARRS data. Pan-STARRS imaging.";
    const alphaChunk = chunkFullText([alphaPage]).find((chunk) => chunk.text.includes("Pan-STARRS"))!;
    const betaChunk = chunkFullText([LONG_BETA]).find((chunk) => chunk.text.includes("beta"))!;
    const extractor = new FakeExtractor({
      "lib/a.pdf": [alphaPage],
      "lib/b.pdf": [LONG_BETA],
      "lib/c.pdf": [LONG_ALPHA],
      "lib/d.pdf": [LONG_ALPHA],
    });
    // Only the alpha paper literally contains the query token; the beta chunk
    // scores 0.9 against the query, so the lexical hit must win. Four papers
    // keep the token's document frequency under the common-word cutoff.
    const queryVec = new Float32Array([1, 0, 0, 0]);
    const nearQuery = new Float32Array([0.9, Math.sqrt(1 - 0.9 * 0.9), 0, 0]);
    const unrelated = new Float32Array([0, 1, 0, 0]);
    const embedding = new FakeEmbedding({
      [`query: panstarrs`]: queryVec,
      [`passage: ${alphaChunk.text}`]: unrelated,
      [`passage: ${betaChunk.text}`]: nearQuery,
    });
    await indexPersonalLibraryFullText({ catalog, source: new FakeSource(), extractor, embedding, store, now: () => new Date(NOW) });

    const matches = await searchFullTextKnowledgeBase({
      store,
      embedding,
      queryText: "panstarrs",
      titles: new Map([
        ["arxiv:2403.19236", "The Pan-STARRS Survey"],
        ["arxiv:2501.00001", "Title of arxiv:2501.00001"],
        ["arxiv:2601.00001", "Title of arxiv:2601.00001"],
        ["arxiv:2601.00002", "Title of arxiv:2601.00002"],
      ]),
    });

    expect(matches[0]!.paperKey).toBe("arxiv:2403.19236");
    expect(matches[0]!.scoreKind).toBe("cosine");
    expect(matches[0]!.rankingScore).toBeCloseTo(1 / 62 + 1 / 61, 12);
    expect(matches[1]!.paperKey).toBe("arxiv:2501.00001");
  });

  it("ignores body-token fusion for long title+abstract queries so vector ranking wins", async () => {
    const catalog = makeCatalog(
      [
        { paperKey: "arxiv:2101.00001", filePaths: ["lib/theme.pdf"], fingerprint: fingerprint("a1") },
        { paperKey: "arxiv:2101.00002", filePaths: ["lib/token.pdf"], fingerprint: fingerprint("a2") },
        { paperKey: "arxiv:2101.00003", filePaths: ["lib/c.pdf"], fingerprint: fingerprint("a3") },
        { paperKey: "arxiv:2101.00004", filePaths: ["lib/d.pdf"], fingerprint: fingerprint("a4") },
      ],
      [],
    );
    const store = new MemoryStore();
    const themePage = "Theme-aligned methods and results for deep surveys of galaxies.";
    const tokenPage = "This paper mentions galaxies once while discussing unrelated instrumentation.";
    const themeChunk = chunkFullText([themePage])[0]!;
    const tokenChunk = chunkFullText([tokenPage])[0]!;
    const fillerChunk = chunkFullText([LONG_ALPHA])[0]!;
    const extractor = new FakeExtractor({
      "lib/theme.pdf": [themePage],
      "lib/token.pdf": [tokenPage],
      "lib/c.pdf": [LONG_ALPHA],
      "lib/d.pdf": [LONG_ALPHA],
    });
    const longQuery = [
      "Deep galaxy surveys with wide-field imaging",
      "",
      "We present a study of galaxies, surveys, imaging, photometry, and redshift",
      "measurements across a wide field. Methods include calibration, catalogs,",
      "and multi-band photometry of galaxies in deep fields.",
    ].join("\n");
    const queryVec = new Float32Array([1, 0, 0, 0]);
    const themeVec = new Float32Array([0.95, Math.sqrt(1 - 0.95 * 0.95), 0, 0]);
    const weakVec = new Float32Array([0.2, Math.sqrt(1 - 0.2 * 0.2), 0, 0]);
    const embedding = new FakeEmbedding({
      [`query: ${longQuery}`]: queryVec,
      [`passage: ${themeChunk.text}`]: themeVec,
      [`passage: ${tokenChunk.text}`]: weakVec,
      [`passage: ${fillerChunk.text}`]: weakVec,
    });
    await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor,
      embedding,
      store,
      now: () => new Date(NOW),
    });

    const matches = await searchFullTextKnowledgeBase({
      store,
      embedding,
      queryText: longQuery,
      titles: new Map([
        ["arxiv:2101.00001", "Theme paper"],
        ["arxiv:2101.00002", "Token paper"],
        ["arxiv:2101.00003", "Filler C"],
        ["arxiv:2101.00004", "Filler D"],
      ]),
    });

    expect(matches[0]!.paperKey).toBe("arxiv:2101.00001");
    expect(matches[0]!.score).toBeGreaterThan(matches.find((match) => match.paperKey === "arxiv:2101.00002")!.score);
  });

  it("scores titles against the first paragraph of a title+abstract query", async () => {
    const catalog = makeCatalog(
      [
        { paperKey: "arxiv:2102.00001", filePaths: ["lib/target.pdf"], fingerprint: fingerprint("b1") },
        { paperKey: "arxiv:2102.00002", filePaths: ["lib/other.pdf"], fingerprint: fingerprint("b2") },
        { paperKey: "arxiv:2102.00003", filePaths: ["lib/c.pdf"], fingerprint: fingerprint("b3") },
        { paperKey: "arxiv:2102.00004", filePaths: ["lib/d.pdf"], fingerprint: fingerprint("b4") },
      ],
      [],
    );
    const store = new MemoryStore();
    const extractor = new FakeExtractor({
      "lib/target.pdf": [LONG_ALPHA],
      "lib/other.pdf": [LONG_BETA],
      "lib/c.pdf": [LONG_ALPHA],
      "lib/d.pdf": [LONG_ALPHA],
    });
    const queryText = "The Pan-STARRS1 Surveys\n\nWe describe the surveys, data products, and calibration.";
    const queryVec = new Float32Array([0, 1, 0, 0]);
    const weakVec = new Float32Array([1, 0, 0, 0]);
    const alphaChunk = chunkFullText([LONG_ALPHA])[0]!;
    const betaChunk = chunkFullText([LONG_BETA])[0]!;
    const embedding = new FakeEmbedding({
      [`query: ${queryText}`]: queryVec,
      [`passage: ${alphaChunk.text}`]: weakVec,
      [`passage: ${betaChunk.text}`]: weakVec,
    });
    await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor,
      embedding,
      store,
      now: () => new Date(NOW),
    });

    const matches = await searchFullTextKnowledgeBase({
      store,
      embedding,
      queryText,
      titles: new Map([
        ["arxiv:2102.00001", "The Pan-STARRS1 Surveys"],
        ["arxiv:2102.00002", "Unrelated Instrumentation Paper"],
        ["arxiv:2102.00003", "Filler C"],
        ["arxiv:2102.00004", "Filler D"],
      ]),
    });

    expect(matches[0]!.paperKey).toBe("arxiv:2102.00001");
    expect(matches[0]!.rankingScore).toBeCloseTo(1 / 61, 12);
  });

  it("stores the abstract of a fallback-indexed file beside its title", async () => {
    // A fallback file has no catalog record, so the index is the only place its
    // abstract can come from when a proposal is built from it later.
    const catalog = makeCatalog(
      [],
      [{ path: "lib/local.pdf", fingerprint: fingerprint("f2") }],
    );
    const store = new MemoryStore();
    await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor: new FakeExtractor({
        "lib/local.pdf": [leadingPage("Local Title", "The measured abstract body of this local document, long enough to clear the extractor's minimum length.")],
      }),
      embedding: new FakeEmbedding(),
      store,
      now: () => new Date(NOW),
    });
    const key = fallbackPaperKey("lib/local.pdf");
    const document = await store.loadPaper(key);
    expect(document?.title).toBe("Local Title");
    expect(document?.abstract).toContain("The measured abstract body of this local document");
    expect((await store.loadManifest()).papers[key]?.abstract).toBe(document?.abstract);
  });

  it("refreshes fallback titles when the extraction rules advanced", async () => {
    const catalog = makeCatalog(
      [],
      [{ path: "lib/local.pdf", fingerprint: fingerprint("f2") }],
    );
    const store = new MemoryStore();
    const run = async (firstPage: string, abstract = "Abstract body.") => indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor: new FakeExtractor({ "lib/local.pdf": [`${firstPage}\n${abstract}`] }),
      embedding: new FakeEmbedding(),
      store,
      now: () => new Date(NOW),
    });
    const fallbackKey = fallbackPaperKey("lib/local.pdf");

    await run("Old Title Line");
    expect((await store.loadManifest()).papers[fallbackKey]?.title).toBe("Old Title Line");

    // Simulate a knowledge base indexed before the version field existed.
    const manifest = await store.loadManifest();
    const record = { ...manifest.papers[fallbackKey]! };
    delete record.titleVersion;
    const oldDocument = (await store.loadPaper(fallbackKey))!;
    delete oldDocument.titleVersion;
    await store.savePaper(oldDocument);
    await store.replaceManifest(
      { ...manifest, papers: { ...manifest.papers, [fallbackKey]: record } },
      manifest.revision,
    );

    // The same file re-runs; the title refresh re-reads the first page.
    const second = await run("New Title Line", "ABSTRACT\nRefreshed abstract body of this local document, long enough to clear the extractor's minimum length.");
    expect(second.titlesRefreshed).toBe(1);
    expect(second.reused).toBe(1);
    const refreshed = await store.loadPaper(fallbackKey);
    expect(refreshed?.title).toBe("New Title Line");
    // The refresh already parsed these pages, so it must pick the abstract up
    // too — that is how a document indexed before abstracts existed gets one.
    expect(refreshed?.abstract).toContain("Refreshed abstract body of this local document");
    expect(refreshed?.derivation).toBeDefined();
    expect((await store.loadManifest()).papers[fallbackKey]?.derivation).toEqual(refreshed?.derivation);
    expect(refreshed?.chunks.length).toBeGreaterThan(0);

    // A further run is a plain reuse (no re-read, no refresh).
    const third = await run("New Title Line");
    expect(third.titlesRefreshed).toBe(0);
    expect(third.reused).toBe(1);
  });

  it("defaults to hybrid and supports dense/lexical diagnostic modes", async () => {
    const catalog = makeCatalog([
      { paperKey: "arxiv:2403.19236", filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") },
      { paperKey: "arxiv:2501.00001", filePaths: ["lib/b.pdf"], fingerprint: fingerprint("f2") },
    ]);
    const store = new MemoryStore();
    const exactPage = leadingPage(
      "Rarelexeme Studies in Cosmology",
      "We examine rarelexeme rarelexeme rarelexeme across a wide sample of galaxies "
      + "and report the resulting distribution in detail.",
    );
    const semanticPage = leadingPage(
      "Neighbouring Concept Structure",
      "We explore semantic neighboring concept structure across a broad corpus "
      + "and report the resulting distribution in detail.",
    );
    const query = new Float32Array([1, 0, 0, 0]);
    const embedding = new FakeEmbedding(
      { "query: rarelexeme": query },
      { rarelexeme: new Float32Array([0, 1, 0, 0]), semantic: query },
    );
    await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor: new FakeExtractor({ "lib/a.pdf": [exactPage], "lib/b.pdf": [semanticPage] }),
      embedding,
      store,
      now: () => new Date(NOW),
    });

    const dense = await searchFullTextKnowledgeBase({ store, embedding, queryText: "rarelexeme", mode: "dense" });
    const callsBeforeLexical = embedding.calls;
    const lexical = await searchFullTextKnowledgeBase({ store, embedding, queryText: "rarelexeme", mode: "lexical" });
    expect(embedding.calls).toBe(callsBeforeLexical);
    const hybrid = await searchFullTextKnowledgeBase({ store, embedding, queryText: "rarelexeme" });
    expect(dense[0]!.paperKey).toBe("arxiv:2501.00001");
    expect(lexical[0]!.paperKey).toBe("arxiv:2403.19236");
    expect(hybrid[0]!.paperKey).toBe("arxiv:2403.19236");
  });

  it("uses explicit lexicalQueryText while dense embeds the complete title and abstract", async () => {
    const catalog = makeCatalog([
      { paperKey: "arxiv:2403.19236", filePaths: ["lib/a.pdf"], fingerprint: fingerprint("f1") },
      { paperKey: "arxiv:2501.00001", filePaths: ["lib/b.pdf"], fingerprint: fingerprint("f2") },
    ]);
    const store = new MemoryStore();
    const lexicalPage = leadingPage(
      "Laterterm Evidence Survey",
      "We collect laterterm laterterm evidence from a broad survey and describe "
      + "the resulting catalogue in detail.",
    );
    const semanticPage = leadingPage(
      "Analysis of a Semantic Target",
      "We analyse the semantic target across many observing contexts and describe "
      + "the resulting catalogue in detail.",
    );
    const queryText = `Unrelated heading\n\n${"background ".repeat(30)}laterterm`;
    const queryVector = new Float32Array([1, 0, 0, 0]);
    const embedding = new FakeEmbedding(
      { [`query: ${queryText}`]: queryVector },
      { laterterm: new Float32Array([0, 1, 0, 0]), "semantic target": queryVector },
    );
    await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor: new FakeExtractor({ "lib/a.pdf": [lexicalPage], "lib/b.pdf": [semanticPage] }),
      embedding,
      store,
      now: () => new Date(NOW),
    });

    const ordinary = await searchFullTextKnowledgeBase({ store, embedding, queryText });
    const findSimilar = await searchFullTextKnowledgeBase({
      store,
      embedding,
      queryText,
      lexicalQueryText: "Unrelated heading",
    });
    expect(ordinary[0]!.paperKey).toBe("arxiv:2403.19236");
    expect(findSimilar[0]!.paperKey).toBe("arxiv:2501.00001");
  });

  it("does not store unclassified leading-text body prose in document or manifest abstracts", async () => {
    const catalog = makeCatalog(
      [],
      [{ path: "lib/private-notes.pdf", fingerprint: fingerprint("a1") }],
    );
    const store = new MemoryStore();
    const bodyText = "Confidential Q4 budget notes and internal salary deliberations without any abstract marker. ".repeat(10);
    await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor: new FakeExtractor({
        "lib/private-notes.pdf": [`Private Internal Planning Memo\n${bodyText}`],
      }),
      embedding: new FakeEmbedding(),
      store,
      now: () => new Date(NOW),
    });
    const key = fallbackPaperKey("lib/private-notes.pdf");
    const document = await store.loadPaper(key);
    expect(document?.title).toBe("Private Internal Planning Memo");
    expect(document?.abstract).toBeUndefined();
    expect((await store.loadManifest()).papers[key]?.abstract).toBeUndefined();
  });

  it("refuses to transmit non-paper PDFs without an Abstract marker to remote embedding endpoints", async () => {
    const catalog = makeCatalog(
      [{ paperKey: "arxiv:2403.19236", filePaths: ["lib/arxiv.pdf"], fingerprint: fingerprint("b1") }],
      [
        { path: "lib/private-notes.pdf", fingerprint: fingerprint("b2") },
        { path: "lib/journal-paper.pdf", fingerprint: fingerprint("b3") },
      ],
    );
    catalog.papers["arxiv:2403.19236"]!.abstract = "Public catalog abstract from arXiv API.";
    const sentTexts: string[] = [];
    const remoteEmbedding: EmbeddingModel = {
      modelId: "remote:text-embedding-3-small:4",
      dimension: 4,
      prefixPolicy: "none",
      remote: true,
      embed: async (texts) => {
        sentTexts.push(...texts);
        return texts.map(() => new Float32Array([1, 0, 0, 0]));
      },
    };
    const store = new MemoryStore(remoteEmbedding.modelId, remoteEmbedding.dimension);
    const privateBody = "Top-secret grant budget and personnel review that must never leave the device. ".repeat(10);
    const summary = await indexPersonalLibraryFullText({
      catalog,
      source: new FakeSource(),
      extractor: new FakeExtractor({
        "lib/arxiv.pdf": [`ArXiv Paper Title\n${"Unmarked page-one body prose from PDF. ".repeat(10)}`],
        "lib/private-notes.pdf": [`Confidential Budget Memo\n${privateBody}`],
        "lib/journal-paper.pdf": [leadingPage("Measured Galaxy Clusters", "We measure cluster mass distributions across a representative sample of nearby galaxy systems.")],
      }),
      embedding: remoteEmbedding,
      store,
      now: () => new Date(NOW),
    });

    expect(summary.indexed).toBe(2);
    expect(summary.failed).toBe(1);
    const privateKey = fallbackPaperKey("lib/private-notes.pdf");
    const privateRecord = (await store.loadManifest()).papers[privateKey];
    expect(privateRecord?.status).toBe("failed");
    expect(privateRecord?.error).toMatch(/Abstract marker/i);
    expect(await store.loadPaper(privateKey)).toBeNull();

    // Neither the private PDF's title nor its body prose was sent remotely.
    expect(sentTexts.join("\n")).not.toContain("Confidential Budget Memo");
    expect(sentTexts.join("\n")).not.toContain("Top-secret grant budget");
    // The arXiv paper without a PDF Abstract marker used its public arXiv catalog
    // abstract instead of raw page-1 PDF body text.
    expect(sentTexts.join("\n")).not.toContain("Unmarked page-one body prose");
    expect(sentTexts.join("\n")).toContain("Public catalog abstract from arXiv API.");
    // The real non-arXiv paper with an Abstract marker indexed cleanly.
    expect(sentTexts.join("\n")).toContain("We measure cluster mass distributions");
  });

  it("searches an empty knowledge base to an empty result", async () => {
    const store = new MemoryStore();
    const matches = await searchFullTextKnowledgeBase({
      store,
      embedding: new FakeEmbedding(),
      queryText: "anything",
    });
    expect(matches).toEqual([]);
    expect((new FakeEmbedding()).calls).toBe(0);
  });
});
