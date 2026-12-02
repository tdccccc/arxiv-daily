import { describe, expect, it, vi } from "vitest";
import {
  createEmptyPersonalLibraryCatalog,
  decodePersonalLibraryCatalog,
  createPersonalLibraryIdentificationFingerprint,
  createPersonalLibraryScopeFingerprint,
} from "../src/library/personal-library-catalog";
import {
  createLibraryFileObservationFingerprint,
  identifyModernArxivIdFromFilename,
  reconcilePersonalLibraryCatalog,
  type PersonalLibraryMetadataResolver,
  type PersonalLibraryResolvedMetadata,
} from "../src/library/personal-library-reconciliation";
import type { LibraryInventory, LibrarySourceEntry } from "../src/library/scoped-library-source";
import { isCancellationError } from "../src/services/cancellation";

const scopeFingerprint = createPersonalLibraryScopeFingerprint({
  rootIdentity: "1:2",
  eligibleExtensions: [".pdf"],
});
const identificationFingerprint = createPersonalLibraryIdentificationFingerprint([".pdf"]);
const now = new Date("2026-08-03T12:00:00.000Z");

function file(path: string, size = 100, mtimeMs = 1_754_224_800_000): LibrarySourceEntry {
  return { path, type: "file", size, mtimeMs };
}

function metadata(arxivId: string): PersonalLibraryResolvedMetadata {
  return {
    arxivId,
    title: `Paper ${arxivId}`,
    authors: ["A. Author"],
    abstract: "Abstract.",
    published: "2026-08-01T00:00:00.000Z",
    updated: "2026-08-02T00:00:00.000Z",
    primaryCategory: "cs.AI",
    categories: ["cs.AI"],
  };
}

function resolver(
  values: PersonalLibraryResolvedMetadata[],
): PersonalLibraryMetadataResolver & { resolve: ReturnType<typeof vi.fn> } {
  return {
    resolve: vi.fn(async (ids: string[]) => new Map(
      values.filter((value) => ids.includes(value.arxivId)).map((value) => [value.arxivId, value]),
    )),
  };
}

function emptyCatalog() {
  return createEmptyPersonalLibraryCatalog(scopeFingerprint, identificationFingerprint, now);
}

async function reconcile(
  inventory: LibraryInventory,
  metadataValues: PersonalLibraryResolvedMetadata[] = [],
  current = emptyCatalog(),
  metadataResolver = resolver(metadataValues),
) {
  return await reconcilePersonalLibraryCatalog({
    current,
    inventory,
    eligibleExtensions: [".pdf"],
    resolver: metadataResolver,
    now,
  });
}

describe("identifyModernArxivIdFromFilename", () => {
  it.each([
    ["2608.00001.pdf", "2608.00001"],
    ["papers/arxiv-2608.00001v3-final.PDF", "2608.00001"],
    ["papers/[2608.12345] title.pdf", "2608.12345"],
    ["0704.0001.pdf", "0704.0001"],
    ["1412.9999.pdf", "1412.9999"],
    ["1501.00001.pdf", "1501.00001"],
    ["2012.01234.pdf", "2012.01234"],
    ["10.48550_arXiv.2401.12345.pdf", "2401.12345"],
    ["arXiv.2401.12345.pdf", "2401.12345"],
  ])("identifies %s", (path, expected) => {
    expect(identifyModernArxivIdFromFilename(path)).toBe(expected);
  });

  it.each([
    "paper.pdf",
    "hep-th-9901001.pdf",
    "2608.00001-and-2608.00002.pdf",
    "2608.00001version.pdf",
    "2608.00001v2v3.pdf",
    "x12608.00001.pdf",
    "10.1109_CVPR52729.2023.00123.pdf",
    "10.1109_CVPR.2012.01234.pdf",
    "10.1145_3544548.2012.01234.pdf",
    "CVPR.2012.01234.pdf",
    "report_2024.0512.pdf",
    "report_2012.0512.pdf",
    "notes_0612.1234.pdf",
    "notes_2413.12345.pdf",
    "paper_2012.01234.01.pdf",
  ])("leaves %s unresolved", (path) => {
    expect(identifyModernArxivIdFromFilename(path)).toBeNull();
  });

  it("falls through to content identification for DOI-named PDFs instead of attaching an unrelated arXiv ID", async () => {
    const identifyFile = { version: 1, identify: vi.fn(async () => null) };
    const metadataResolver = resolver([metadata("2012.01234")]);
    const result = await reconcilePersonalLibraryCatalog({
      current: emptyCatalog(),
      inventory: {
        entries: [file("10.1109_CVPR.2012.01234.pdf"), file("report_2024.0512.pdf")],
        truncated: false,
      },
      eligibleExtensions: [".pdf"],
      resolver: metadataResolver,
      identifyFile,
      now,
    });
    expect(identifyFile.identify).toHaveBeenCalledTimes(2);
    expect(metadataResolver.resolve).not.toHaveBeenCalled();
    expect(result.catalog.files["10.1109_CVPR.2012.01234.pdf"]?.status).toBe("unresolved");
    expect(result.catalog.files["report_2024.0512.pdf"]?.status).toBe("unresolved");
    expect(result.catalog.papers).toEqual({});
  });
});

describe("reconcilePersonalLibraryCatalog", () => {
  it("isolates unrelated, unresolved, and missing metadata while keeping ready papers", async () => {
    const result = await reconcile({
      entries: [
        file("papers/2608.00001v2.pdf"),
        file("papers/2608.00002.pdf"),
        file("papers/unknown.pdf"),
        file("notes/draft.md"),
        { path: "folders", type: "folder" },
        { path: "linked", type: "ignored", ignoredReason: "symbolic-link" },
      ],
      truncated: false,
    }, [metadata("2608.00001")]);

    expect(result.resolvedArxivIds).toEqual(["2608.00001", "2608.00002"]);
    expect(result.catalog.lastScan).toEqual({
      ready: 1,
      unresolved: 1,
      unrelated: 1,
      failed: 1,
      papers: 1,
      truncated: false,
    });
    expect(result.catalog.files["papers/2608.00001v2.pdf"]).toMatchObject({
      status: "ready",
      paperKey: "arxiv:2608.00001",
    });
    expect(result.catalog.files["papers/2608.00002.pdf"]).toMatchObject({
      status: "failed",
      reason: "metadata-unavailable",
    });
    expect(result.catalog.papers["arxiv:2608.00001"]?.filePaths)
      .toEqual(["papers/2608.00001v2.pdf"]);
    expect(decodePersonalLibraryCatalog(result.catalog)).toEqual(result.catalog);
  });

  it("maps duplicate PDFs to one paper and resolves the ID once", async () => {
    const metadataResolver = resolver([metadata("2608.00001")]);
    const result = await reconcile({
      entries: [file("a/2608.00001.pdf"), file("b/2608.00001v2.pdf")],
      truncated: false,
    }, [], emptyCatalog(), metadataResolver);

    expect(metadataResolver.resolve).toHaveBeenCalledWith(["2608.00001"], undefined);
    expect(Object.keys(result.catalog.papers)).toEqual(["arxiv:2608.00001"]);
    expect(result.catalog.papers["arxiv:2608.00001"]?.filePaths)
      .toEqual(["a/2608.00001.pdf", "b/2608.00001v2.pdf"]);
  });

  it("reuses unchanged records without resolving metadata again", async () => {
    const first = await reconcile({ entries: [file("2608.00001.pdf")], truncated: false }, [
      metadata("2608.00001"),
    ]);
    const metadataResolver = resolver([]);
    const second = await reconcile(
      { entries: [file("2608.00001.pdf")], truncated: false },
      [],
      first.catalog,
      metadataResolver,
    );

    expect(second.reusedFileCount).toBe(1);
    expect(second.resolvedArxivIds).toEqual([]);
    expect(metadataResolver.resolve).not.toHaveBeenCalled();
    expect(second.catalog.papers).toEqual(first.catalog.papers);
  });

  it("reprocesses changed files but preserves prior usable metadata on resolver failure", async () => {
    const first = await reconcile({ entries: [file("2608.00001.pdf")], truncated: false }, [
      metadata("2608.00001"),
    ]);
    const failingResolver: PersonalLibraryMetadataResolver = {
      resolve: vi.fn(async () => { throw new Error("offline"); }),
    };
    const second = await reconcile(
      { entries: [file("2608.00001.pdf", 101)], truncated: false },
      [],
      first.catalog,
      failingResolver,
    );

    expect(second.catalog.files["2608.00001.pdf"]?.status).toBe("ready");
    expect(second.catalog.papers).toEqual(first.catalog.papers);
  });

  it("removes missing files only after a complete inventory", async () => {
    const first = await reconcile({
      entries: [file("2608.00001.pdf"), file("unknown.pdf")],
      truncated: false,
    }, [metadata("2608.00001")]);
    const complete = await reconcile({ entries: [], truncated: false }, [], first.catalog);
    const truncated = await reconcile({ entries: [], truncated: true }, [], first.catalog);

    expect(complete.catalog.files).toEqual({});
    expect(complete.catalog.papers).toEqual({});
    expect(truncated.catalog.files).toEqual(first.catalog.files);
    expect(truncated.catalog.papers).toEqual(first.catalog.papers);
  });

  it("retries failed files and preserves cancellation without returning a catalog", async () => {
    const first = await reconcile({ entries: [file("2608.00001.pdf")], truncated: false });
    expect(first.catalog.files["2608.00001.pdf"]?.status).toBe("failed");
    const metadataResolver = resolver([metadata("2608.00001")]);
    const retried = await reconcile(
      { entries: [file("2608.00001.pdf")], truncated: false },
      [],
      first.catalog,
      metadataResolver,
    );
    expect(retried.catalog.files["2608.00001.pdf"]?.status).toBe("ready");

    const controller = new AbortController();
    controller.abort("stop");
    await expect(reconcilePersonalLibraryCatalog({
      current: retried.catalog,
      inventory: { entries: [], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: metadataResolver,
      signal: controller.signal,
    })).rejects.toSatisfy(isCancellationError);
  });

  it("preserves prototype-sensitive paths during complete and truncated scans", async () => {
    const prototypePaths = ["__proto__", "constructor", "toString"];
    const first = await reconcile({
      entries: prototypePaths.map((path) => file(path)),
      truncated: false,
    });
    for (const path of prototypePaths) {
      expect(Object.hasOwn(first.catalog.files, path)).toBe(true);
      expect(first.catalog.files[path]).toMatchObject({ path, status: "unrelated" });
    }

    const truncated = await reconcile({ entries: [], truncated: true }, [], first.catalog);
    for (const path of prototypePaths) {
      expect(Object.hasOwn(truncated.catalog.files, path)).toBe(true);
    }
  });

  it("isolates metadata that cannot produce a strictly decodable catalog", async () => {
    const invalid = metadata("2608.00001");
    invalid.published = "2026-08-01";
    invalid.categories = ["cs.AI", "cs.AI"];
    const result = await reconcile({
      entries: [file("2608.00001.pdf")],
      truncated: false,
    }, [invalid]);

    expect(result.catalog.files["2608.00001.pdf"]).toMatchObject({
      status: "failed",
      reason: "metadata-unavailable",
    });
    expect(result.catalog.papers).toEqual({});
  });

  it("binds observations to path, metadata, and identification strategy", () => {
    const entry = file("2608.00001.pdf");
    expect(createLibraryFileObservationFingerprint(entry, identificationFingerprint))
      .not.toBe(createLibraryFileObservationFingerprint({ ...entry, size: 101 }, identificationFingerprint));
    expect(createLibraryFileObservationFingerprint(entry, identificationFingerprint))
      .not.toBe(createLibraryFileObservationFingerprint({ ...entry, path: "copy.pdf" }, identificationFingerprint));
  });
});

describe("entries whose names the catalog cannot hold", () => {
  // Legal on macOS and Linux, never stored: a path with a backslash, or one that
  // starts like a drive ("A:b"), fails the catalog's strict path decoding.
  const unsafeFiles = ["old\\2301.00002.pdf", "notes\\todo.docx", "A:b 2301.00003.pdf", "dir\\sub/2301.00004.pdf"];

  it("skips them, counts them, and still scans the rest of the library", async () => {
    const metadataResolver = resolver([metadata("2610.00001")]);
    const result = await reconcile({
      entries: [
        file("papers/2610.00001.pdf"),
        ...unsafeFiles.map((path) => file(path)),
        { path: "bad\\folder", type: "ignored", ignoredReason: "unsafe-name" },
        file("notes/draft.md"),
      ],
      truncated: false,
    }, [], emptyCatalog(), metadataResolver);

    expect(Object.keys(result.catalog.files).sort()).toEqual(["notes/draft.md", "papers/2610.00001.pdf"]);
    expect(result.skippedPaths).toEqual([...unsafeFiles, "bad\\folder"]);
    expect(result.catalog.files["papers/2610.00001.pdf"]).toMatchObject({ status: "ready" });
    expect(result.catalog.lastScan).toEqual({
      ready: 1, unresolved: 0, unrelated: 1, failed: 0, papers: 1, truncated: false, skipped: 5,
    });
    // The id in a skipped file's name is never looked up.
    expect(metadataResolver.resolve).toHaveBeenCalledWith(["2610.00001"], undefined);
    expect(decodePersonalLibraryCatalog(result.catalog)).toEqual(result.catalog);
  });

  it("reports no skipped count when nothing was skipped", async () => {
    const result = await reconcile({ entries: [file("papers/2610.00001.pdf")], truncated: false }, [metadata("2610.00001")]);
    expect(result.catalog.lastScan).not.toHaveProperty("skipped");
    expect(result.skippedPaths).toEqual([]);
  });

  it("does not identify a skipped file from its content either", async () => {
    const identifyFile = { version: 1, identify: vi.fn(async (_path: string) => null) };
    await reconcilePersonalLibraryCatalog({
      current: emptyCatalog(),
      inventory: { entries: [file("old\\paper.pdf"), file("kept.pdf")], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([]),
      identifyFile,
      now,
    });
    expect(identifyFile.identify.mock.calls.map(([path]) => path)).toEqual(["kept.pdf"]);
  });

  it("keeps scanning the same way on later scans", async () => {
    const inventory = { entries: [file("papers/2610.00001.pdf"), file("old\\2301.00002.pdf")], truncated: false };
    const first = await reconcile(inventory, [metadata("2610.00001")]);
    const second = await reconcile(inventory, [], first.catalog);
    expect(second.reusedFileCount).toBe(1);
    expect(second.catalog.lastScan).toEqual(first.catalog.lastScan);
    expect(second.catalog.files).toEqual(first.catalog.files);
    expect(decodePersonalLibraryCatalog(second.catalog)).toEqual(second.catalog);
  });
});

describe("content-based file identification (strategy v2)", () => {
  it("identifies unresolved files through the injected identifier", async () => {
    const identifyFile = {
      version: 1,
      identify: vi.fn(async (path: string) =>
        path.endsWith("Wadekar2023.pdf") ? "2001.04385" : null),
    };
    const result = await reconcilePersonalLibraryCatalog({
      current: emptyCatalog(),
      inventory: { entries: [file("Wadekar2023.pdf")], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([metadata("2001.04385")]),
      identifyFile,
      now,
    });
    expect(identifyFile.identify).toHaveBeenCalledWith("Wadekar2023.pdf", undefined, 100);
    const record = Object.values(result.catalog.files)[0]!;
    expect(record.status).toBe("ready");
    expect(result.catalog.papers["arxiv:2001.04385"]).toBeDefined();
  });

  it("keeps files unresolved when content identification fails or throws", async () => {
    const identifyFile = { version: 1, identify: vi.fn(async () => {
      throw new Error("read failed");
    }) };
    const result = await reconcilePersonalLibraryCatalog({
      current: emptyCatalog(),
      inventory: { entries: [file("scan.pdf")], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([]),
      identifyFile,
      now,
    });
    const record = Object.values(result.catalog.files)[0]!;
    expect(record.status).toBe("unresolved");
  });

  it("does not remember an identification that failed, so the next scan identifies the file again", async () => {
    const path = "paper-without-an-id.pdf";
    const failing = { version: 4, identify: vi.fn(async () => { throw new Error("arXiv unreachable"); }) };
    const first = await reconcilePersonalLibraryCatalog({
      current: emptyCatalog(),
      inventory: { entries: [file(path)], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([]),
      identifyFile: failing,
      now,
    });
    expect(first.catalog.files[path]).toMatchObject({ status: "unresolved" });
    expect(first.catalog.files[path]).not.toHaveProperty("contentIdentificationVersion");
    expect(decodePersonalLibraryCatalog(first.catalog)).toEqual(first.catalog);

    const recovered = { version: 4, identify: vi.fn(async () => "2001.04385") };
    const second = await reconcilePersonalLibraryCatalog({
      current: first.catalog,
      inventory: { entries: [file(path)], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([metadata("2001.04385")]),
      identifyFile: recovered,
      now,
    });
    expect(recovered.identify).toHaveBeenCalledTimes(1);
    expect(second.reusedFileCount).toBe(0);
    expect(second.catalog.files[path]).toMatchObject({
      status: "ready",
      arxivId: "2001.04385",
      contentIdentificationVersion: 4,
    });
  });

  it("keeps an unchanged file's earlier identity when the rules advanced and it cannot be judged again", async () => {
    const path = "paper-without-an-id.pdf";
    const first = await reconcilePersonalLibraryCatalog({
      current: emptyCatalog(),
      inventory: { entries: [file(path)], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([metadata("2001.04385")]),
      identifyFile: { version: 3, identify: vi.fn(async () => "2001.04385") },
      now,
    });
    expect(first.catalog.files[path]).toMatchObject({ status: "ready", contentIdentificationVersion: 3 });

    // Offline after an upgrade: the file is not judged again, so nothing about it changes.
    const offline = { version: 4, identify: vi.fn(async () => { throw new Error("arXiv unreachable"); }) };
    const second = await reconcilePersonalLibraryCatalog({
      current: first.catalog,
      inventory: { entries: [file(path)], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([]),
      identifyFile: offline,
      now,
    });
    expect(offline.identify).toHaveBeenCalledTimes(1);
    expect(second.catalog.files[path]).toEqual(first.catalog.files[path]);
    expect(second.catalog.papers).toEqual(first.catalog.papers);
    expect(second.catalog.lastScan).toMatchObject({ ready: 1, unresolved: 0, papers: 1 });

    // It keeps its old rule version, so the next scan with a working lookup judges it again.
    const online = { version: 4, identify: vi.fn(async () => null) };
    const third = await reconcilePersonalLibraryCatalog({
      current: second.catalog,
      inventory: { entries: [file(path)], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([]),
      identifyFile: online,
      now,
    });
    expect(online.identify).toHaveBeenCalledTimes(1);
    expect(third.catalog.files[path]).toMatchObject({ status: "unresolved", contentIdentificationVersion: 4 });
  });

  it("does not keep an earlier identity for a file that changed", async () => {
    const path = "paper-without-an-id.pdf";
    const first = await reconcilePersonalLibraryCatalog({
      current: emptyCatalog(),
      inventory: { entries: [file(path)], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([metadata("2001.04385")]),
      identifyFile: { version: 3, identify: vi.fn(async () => "2001.04385") },
      now,
    });
    const second = await reconcilePersonalLibraryCatalog({
      current: first.catalog,
      inventory: { entries: [file(path, 101)], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([]),
      identifyFile: { version: 4, identify: vi.fn(async () => { throw new Error("arXiv unreachable"); }) },
      now,
    });
    expect(second.catalog.files[path]).toMatchObject({ status: "unresolved" });
    expect(second.catalog.files[path]).not.toHaveProperty("contentIdentificationVersion");
    expect(second.catalog.papers).toEqual({});
  });

  it("remembers a judgement that the content names no paper, and does not ask again", async () => {
    const path = "not-on-arxiv.pdf";
    const judging = { version: 4, identify: vi.fn(async () => null) };
    const first = await reconcilePersonalLibraryCatalog({
      current: emptyCatalog(),
      inventory: { entries: [file(path)], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([]),
      identifyFile: judging,
      now,
    });
    expect(first.catalog.files[path]).toMatchObject({ status: "unresolved", contentIdentificationVersion: 4 });

    const second = await reconcilePersonalLibraryCatalog({
      current: first.catalog,
      inventory: { entries: [file(path)], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([]),
      identifyFile: judging,
      now,
    });
    expect(judging.identify).toHaveBeenCalledTimes(1);
    expect(second.reusedFileCount).toBe(1);
    expect(second.catalog.files[path]).toEqual(first.catalog.files[path]);
  });

  it("settles each file on its own: one failed identification does not unsettle the others", async () => {
    const identifyFile = { version: 4, identify: vi.fn(async (path: string) => {
      if (path === "flaky.pdf") throw new Error("arXiv unreachable");
      return null;
    }) };
    const result = await reconcilePersonalLibraryCatalog({
      current: emptyCatalog(),
      inventory: { entries: [file("flaky.pdf"), file("steady.pdf")], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([]),
      identifyFile,
      now,
    });
    expect(result.catalog.files["flaky.pdf"]).not.toHaveProperty("contentIdentificationVersion");
    expect(result.catalog.files["steady.pdf"]).toMatchObject({ contentIdentificationVersion: 4 });
    expect(result.catalog.lastScan).toMatchObject({ unresolved: 2, failed: 0 });
  });

  it("lets cancellation during an identification cancel the scan instead of recording it", async () => {
    const controller = new AbortController();
    const identifyFile = { version: 4, identify: vi.fn(async () => {
      controller.abort("stop");
      throw new Error("aborted");
    }) };
    await expect(reconcilePersonalLibraryCatalog({
      current: emptyCatalog(),
      inventory: { entries: [file("only.pdf")], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([]),
      identifyFile,
      now,
      signal: controller.signal,
    })).rejects.toSatisfy(isCancellationError);
  });

  it("treats identifier values unsupported by the catalog as unresolved", async () => {
    const identifyFile = {
      version: 1,
      identify: vi.fn(async () => "astro-ph/0609591"),
    };
    const metadataResolver = resolver([]);
    const result = await reconcilePersonalLibraryCatalog({
      current: emptyCatalog(),
      inventory: { entries: [file("legacy.pdf")], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: metadataResolver,
      identifyFile,
      now,
    });

    expect(result.resolvedArxivIds).toEqual([]);
    expect(metadataResolver.resolve).not.toHaveBeenCalled();
    expect(result.catalog.files["legacy.pdf"]).toMatchObject({
      status: "unresolved",
      contentIdentificationVersion: 1,
    });
    expect(result.catalog.papers).toEqual({});
  });

  it("never calls the identifier for files whose names already carry an arXiv ID", async () => {
    const identifyFile = { version: 1, identify: vi.fn(async () => "2402.18634") };
    const result = await reconcilePersonalLibraryCatalog({
      current: emptyCatalog(),
      inventory: { entries: [file("2402.18634v2.pdf")], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([metadata("2402.18634")]),
      identifyFile,
      now,
    });
    expect(identifyFile.identify).not.toHaveBeenCalled();
    const record = Object.values(result.catalog.files)[0]!;
    expect(record.status).toBe("ready");
  });

  it("re-identifies unchanged content-derived records when identifier rules advance", async () => {
    const path = "Planck Collaboration2016.pdf";
    const oldIdentifier = { version: 1, identify: vi.fn(async () => "1008.4686") };
    const first = await reconcilePersonalLibraryCatalog({
      current: emptyCatalog(),
      inventory: { entries: [file(path)], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([metadata("1008.4686")]),
      identifyFile: oldIdentifier,
      now,
    });
    expect(first.catalog.files[path]?.status).toBe("ready");
    expect(decodePersonalLibraryCatalog(first.catalog)).toEqual(first.catalog);

    const currentIdentifier = { version: 2, identify: vi.fn(async () => null) };
    const second = await reconcilePersonalLibraryCatalog({
      current: first.catalog,
      inventory: { entries: [file(path)], truncated: false },
      eligibleExtensions: [".pdf"],
      resolver: resolver([]),
      identifyFile: currentIdentifier,
      now,
    });

    expect(currentIdentifier.identify).toHaveBeenCalledWith(path, undefined, 100);
    expect(second.reusedFileCount).toBe(0);
    expect(second.catalog.files[path]?.status).toBe("unresolved");
    expect(second.catalog.papers["arxiv:1008.4686"]).toBeUndefined();
  });
});
