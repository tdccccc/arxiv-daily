import { afterEach, describe, expect, it, vi } from "vitest";
import { chmod, mkdtemp, mkdir, rename, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const fsHooks = vi.hoisted(() => ({
  open: undefined as ((actual: typeof import("node:fs/promises").open, ...args: Parameters<typeof import("node:fs/promises").open>) => ReturnType<typeof import("node:fs/promises").open>) | undefined,
  lstat: undefined as ((actual: typeof import("node:fs/promises").lstat, ...args: Parameters<typeof import("node:fs/promises").lstat>) => ReturnType<typeof import("node:fs/promises").lstat>) | undefined,
}));

vi.mock("node:fs/promises", async (importOriginal) => {
  const actual = await importOriginal<typeof import("node:fs/promises")>();
  return {
    ...actual,
    open: (...args: Parameters<typeof actual.open>) =>
      fsHooks.open ? fsHooks.open(actual.open, ...args) : actual.open(...args),
    lstat: (...args: Parameters<typeof actual.lstat>) =>
      fsHooks.lstat ? fsHooks.lstat(actual.lstat, ...args) : actual.lstat(...args),
  };
});

import {
  createEmptyPersonalLibraryCatalog,
  createPersonalLibraryIdentificationFingerprint,
  createPersonalLibraryScopeFingerprint,
  decodePersonalLibraryCatalog,
  detectPersonalLibraryFolderChange,
  isCancellationError,
  reconcilePersonalLibraryCatalog,
} from "@arxiv-daily/core";
import { openScopedLibrarySource } from "../src/scoped-library-source";

const tempDirs: string[] = [];

afterEach(async () => {
  fsHooks.open = undefined;
  fsHooks.lstat = undefined;
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) await rm(dir, { recursive: true, force: true });
  }
});

async function makeTempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), "arxiv-daily-library-"));
  tempDirs.push(dir);
  return dir;
}

describe("openScopedLibrarySource", () => {
  it("inventories and reads files without exposing mutation methods", async () => {
    const root = await makeTempDir();
    await mkdir(join(root, "papers"));
    await writeFile(join(root, "papers", "example.pdf"), new Uint8Array([1, 2, 3]));
    const source = await openScopedLibrarySource(root);

    const inventory = await source.inventory();
    expect(inventory).toEqual({
      entries: [
        { path: "papers", type: "folder" },
        {
          path: "papers/example.pdf",
          type: "file",
          size: 3,
          mtimeMs: expect.any(Number),
        },
      ],
      truncated: false,
    });
    expect(inventory.entries[1]?.mtimeMs).toBeGreaterThan(0);
    expect(Array.from(new Uint8Array(await source.readBinary("papers/example.pdf"))))
      .toEqual([1, 2, 3]);
    expect("writeText" in source).toBe(false);
    expect("remove" in source).toBe(false);
    expect("rename" in source).toBe(false);
  });

  it.each([
    "../outside.pdf",
    "papers/../outside.pdf",
    "/tmp/outside.pdf",
    "C:/outside.pdf",
    "C:\\outside.pdf",
    "//server/share.pdf",
    "papers//paper.pdf",
    "papers/./paper.pdf",
  ])("rejects unsafe logical path %s", async (logicalPath) => {
    const root = await makeTempDir();
    const source = await openScopedLibrarySource(root);

    await expect(source.readBinary(logicalPath)).rejects.toMatchObject({
      name: "LibrarySourceError",
      kind: "unsafe-path",
    });
  });

  // Backslashes and colons are legal in macOS and Linux names (a Windows zip
  // unpacked by a tool that ignores path separators leaves "old\\x.pdf") but
  // cannot be written to the catalog, which would turn one such name into a
  // failed scan of the whole library.
  async function makeLibraryWithUnsafeNames(): Promise<string> {
    const root = await makeTempDir();
    await mkdir(join(root, "papers"));
    await writeFile(join(root, "papers", "2610.00001.pdf"), new Uint8Array([1]));
    await writeFile(join(root, "old\\2301.00002.pdf"), new Uint8Array([2]));
    await writeFile(join(root, "A:b 2301.00003.pdf"), new Uint8Array([3]));
    await writeFile(join(root, "notes\\todo.docx"), new Uint8Array([4]));
    await mkdir(join(root, "dir\\sub"));
    await writeFile(join(root, "dir\\sub", "inside.pdf"), new Uint8Array([5]));
    return root;
  }

  it.skipIf(process.platform === "win32")("scans such a folder into a valid catalog and then sees it as unchanged", async () => {
    const source = await openScopedLibrarySource(await makeLibraryWithUnsafeNames());
    const inventory = await source.inventory();
    const eligibleExtensions = [".pdf"];
    const now = new Date("2026-10-21T00:00:00.000Z");

    const { catalog } = await reconcilePersonalLibraryCatalog({
      current: createEmptyPersonalLibraryCatalog(
        createPersonalLibraryScopeFingerprint({ rootIdentity: source.rootIdentity, eligibleExtensions }),
        createPersonalLibraryIdentificationFingerprint(eligibleExtensions),
        now,
      ),
      inventory,
      eligibleExtensions,
      resolver: { resolve: async (ids) => new Map(ids.map((arxivId) => [arxivId, {
        arxivId, title: `Paper ${arxivId}`, authors: ["A. Author"], abstract: "Abstract.",
        published: "2026-10-01T00:00:00.000Z", updated: "2026-10-01T00:00:00.000Z",
        primaryCategory: "cs.AI", categories: ["cs.AI"],
      }])) },
      now,
    });

    expect(decodePersonalLibraryCatalog(catalog)).toEqual(catalog);
    expect(Object.keys(catalog.files)).toEqual(["papers/2610.00001.pdf"]);
    expect(catalog.lastScan).toMatchObject({ ready: 1, papers: 1, skipped: 4 });
    expect(detectPersonalLibraryFolderChange({
      catalog, inventory: await source.inventory(), eligibleExtensions,
    }).changed).toBe(false);
  });

  it.skipIf(process.platform === "win32")("lists names the catalog cannot hold as ignored and neither descends into nor reads them", async () => {
    const source = await openScopedLibrarySource(await makeLibraryWithUnsafeNames());

    const { entries, truncated } = await source.inventory();

    expect(truncated).toBe(false);
    const summary = entries
      .map((entry) => `${entry.path}|${entry.type}|${entry.ignoredReason ?? ""}`)
      .sort();
    expect(summary).toEqual([
      "A:b 2301.00003.pdf|ignored|unsafe-name",
      "dir\\sub|ignored|unsafe-name",
      "notes\\todo.docx|ignored|unsafe-name",
      "old\\2301.00002.pdf|ignored|unsafe-name",
      "papers|folder|",
      "papers/2610.00001.pdf|file|",
    ].sort());
    for (const unsafe of ["old\\2301.00002.pdf", "A:b 2301.00003.pdf", "dir\\sub/inside.pdf"]) {
      await expect(source.readBinary(unsafe)).rejects.toMatchObject({ kind: "unsafe-path" });
    }
  });

  it("reads bounded byte ranges with start/end offsets", async () => {
    const dir = await makeTempDir();
    await mkdir(join(dir, "papers"), { recursive: true });
    await writeFile(join(dir, "papers/example.pdf"), Buffer.from([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]));
    const source = await openScopedLibrarySource(dir);
    expect(Array.from(new Uint8Array(
      await source.readBinary("papers/example.pdf", { start: 1, end: 4 }),
    ))).toEqual([1, 2, 3]);
    // end beyond EOF clamps to the file size
    expect(Array.from(new Uint8Array(
      await source.readBinary("papers/example.pdf", { start: 7, end: 999 }),
    ))).toEqual([7, 8, 9]);
    // start 0 end 0 and inverted ranges are rejected
    await expect(source.readBinary("papers/example.pdf", { start: 0, end: 0 }))
      .rejects.toMatchObject({ kind: "unsafe-path" });
    await expect(source.readBinary("papers/example.pdf", { start: 5, end: 5 }))
      .rejects.toMatchObject({ kind: "unsafe-path" });
    await expect(source.readBinary("papers/example.pdf", { start: 6, end: 3 }))
      .rejects.toMatchObject({ kind: "unsafe-path" });
  });

  it("allows bounded range reads on files larger than maxReadBytes while preserving full-file and range caps", async () => {
    const root = await makeTempDir();
    const bytes = Uint8Array.from({ length: 20 }, (_, i) => i);
    await writeFile(join(root, "large.pdf"), bytes);
    const source = await openScopedLibrarySource(root, { maxReadBytes: 6 });

    // Unbounded read still enforces the whole-file cap
    await expect(source.readBinary("large.pdf"))
      .rejects.toMatchObject({ kind: "limit-exceeded" });
    await expect(source.readBinary("large.pdf", { maxBytes: Number.MAX_SAFE_INTEGER }))
      .rejects.toMatchObject({ kind: "limit-exceeded" });

    // Bounded head, tail, and 1-byte validation reads within maxReadBytes succeed
    expect(Array.from(new Uint8Array(
      await source.readBinary("large.pdf", { start: 0, end: 1, maxBytes: Number.MAX_SAFE_INTEGER }),
    ))).toEqual([0]);
    expect(Array.from(new Uint8Array(
      await source.readBinary("large.pdf", { start: 0, end: 6 }),
    ))).toEqual([0, 1, 2, 3, 4, 5]);
    expect(Array.from(new Uint8Array(
      await source.readBinary("large.pdf", { start: 15, end: 20 }),
    ))).toEqual([15, 16, 17, 18, 19]);

    // Bounded range exceeding capability maxReadBytes or tighter per-call maxBytes is still rejected
    await expect(source.readBinary("large.pdf", { start: 0, end: 7, maxBytes: 100 }))
      .rejects.toMatchObject({ kind: "limit-exceeded" });
    await expect(source.readBinary("large.pdf", { start: 0, end: 5, maxBytes: 4 }))
      .rejects.toMatchObject({ kind: "limit-exceeded" });
  });

  it("loops over short POSIX reads until the full requested range is read", async () => {
    const root = await makeTempDir();
    await writeFile(join(root, "chunked.pdf"), Uint8Array.from([10, 11, 12, 13, 14, 15, 16, 17]));
    const source = await openScopedLibrarySource(root);

    let readCalls = 0;
    fsHooks.open = async (actualOpen, ...args) => {
      const handle = await actualOpen(...args);
      const realRead = handle.read.bind(handle);
      handle.read = (async (buffer: Uint8Array, options?: { offset?: number; length?: number; position?: number | null }) => {
        readCalls += 1;
        const maxChunk = Math.min(options?.length ?? buffer.byteLength, 2);
        return realRead(buffer, { ...options, length: maxChunk });
      }) as typeof handle.read;
      return handle;
    };

    const result = await source.readBinary("chunked.pdf", { start: 1, end: 7 });
    expect(Array.from(new Uint8Array(result))).toEqual([11, 12, 13, 14, 15, 16]);
    expect(readCalls).toBe(3);
  });

  it("throws io error on premature EOF without looping forever", async () => {
    const root = await makeTempDir();
    await writeFile(join(root, "truncated.pdf"), Uint8Array.from([1, 2, 3, 4]));
    const source = await openScopedLibrarySource(root);

    let readCalls = 0;
    fsHooks.open = async (actualOpen, ...args) => {
      const handle = await actualOpen(...args);
      handle.read = (async (buffer: Uint8Array) => {
        readCalls += 1;
        return { bytesRead: 0, buffer };
      }) as typeof handle.read;
      return handle;
    };

    await expect(source.readBinary("truncated.pdf", { start: 0, end: 4 }))
      .rejects.toMatchObject({ kind: "io" });
    expect(readCalls).toBe(1);
  });

  it.skipIf(process.platform === "win32" || process.getuid?.() === 0)(
    "skips unreadable subdirectories with EACCES instead of aborting inventory",
    async () => {
      const root = await makeTempDir();
      const locked = join(root, "locked");
      await mkdir(locked);
      await writeFile(join(locked, "secret.pdf"), "secret");
      await writeFile(join(root, "ok.pdf"), "ok");
      await chmod(locked, 0o000);

      try {
        const source = await openScopedLibrarySource(root);
        const inventory = await source.inventory();
        expect(inventory.truncated).toBe(false);
        expect(inventory.entries).toEqual(expect.arrayContaining([
          { path: "locked", type: "ignored", ignoredReason: "permission-denied" },
          expect.objectContaining({ path: "ok.pdf", type: "file", size: 2 }),
        ]));
      } finally {
        await chmod(locked, 0o755);
      }
    },
  );

  it("skips entries that vanish (ENOENT) or fail lstat with EACCES during inventory", async () => {
    const root = await makeTempDir();
    await writeFile(join(root, "vanished.pdf"), "gone");
    await writeFile(join(root, "denied.pdf"), "nope");
    await writeFile(join(root, "good.pdf"), "good");
    const source = await openScopedLibrarySource(root);

    fsHooks.lstat = async (actualLstat, target, options) => {
      const targetStr = String(target);
      if (targetStr.endsWith("vanished.pdf")) {
        throw Object.assign(new Error("ENOENT"), { code: "ENOENT" });
      }
      if (targetStr.endsWith("denied.pdf")) {
        throw Object.assign(new Error("EACCES"), { code: "EACCES" });
      }
      return actualLstat(target, options);
    };

    const inventory = await source.inventory();
    expect(inventory.truncated).toBe(false);
    expect(inventory.entries).toEqual(expect.arrayContaining([
      { path: "denied.pdf", type: "ignored", ignoredReason: "permission-denied" },
      expect.objectContaining({ path: "good.pdf", type: "file", size: 4 }),
    ]));
    expect(inventory.entries.some((entry) => entry.path === "vanished.pdf")).toBe(false);
  });

  it("exposes a canonical root identity for authorization binding", async () => {
    const parent = await makeTempDir();
    const root = join(parent, "root");
    const alias = join(parent, "alias");
    await mkdir(root);
    await symlink(root, alias, "dir");

    const direct = await openScopedLibrarySource(root);
    const selectedAlias = await openScopedLibrarySource(alias);

    expect(selectedAlias.canonicalRoot).toBe(direct.canonicalRoot);
    expect(selectedAlias.rootIdentity).toBe(direct.rootIdentity);
    expect(selectedAlias.rootIdentity).toMatch(/^\d+:\d+$/);
  });

  it("changes root identity when a directory is replaced at the same path", async () => {
    const parent = await makeTempDir();
    const root = join(parent, "root");
    await mkdir(root);
    const original = await openScopedLibrarySource(root);
    await rename(root, join(parent, "old-root"));
    await mkdir(root);

    const replacement = await openScopedLibrarySource(root);

    expect(replacement.canonicalRoot).toBe(original.canonicalRoot);
    expect(replacement.rootIdentity).not.toBe(original.rootIdentity);
    await expect(original.inventory()).rejects.toMatchObject({
      kind: "unsafe-path",
      message: "The selected library root changed after access was granted",
    });
  });

  it("does not follow a symbolic link that escapes the selected root", async () => {
    const parent = await makeTempDir();
    const root = join(parent, "root");
    const outside = join(parent, "outside");
    await mkdir(root);
    await mkdir(outside);
    await writeFile(join(outside, "private.pdf"), "private");
    await symlink(outside, join(root, "linked"), "dir");
    const source = await openScopedLibrarySource(root);

    await expect(source.inventory()).resolves.toEqual({
      entries: [{
        path: "linked",
        type: "ignored",
        ignoredReason: "symbolic-link",
      }],
      truncated: false,
    });
    await expect(source.readBinary("linked/private.pdf")).rejects.toMatchObject({
      kind: "unsafe-path",
    });
  });

  it("refreshes file observations on later inventories", async () => {
    const root = await makeTempDir();
    const paper = join(root, "paper.pdf");
    await writeFile(paper, "one");
    const source = await openScopedLibrarySource(root);
    const first = await source.inventory();
    await new Promise((resolve) => setTimeout(resolve, 5));
    await writeFile(paper, "longer");
    const second = await source.inventory();

    expect(first.entries).toEqual([{
      path: "paper.pdf",
      type: "file",
      size: 3,
      mtimeMs: expect.any(Number),
    }]);
    expect(second.entries).toEqual([{
      path: "paper.pdf",
      type: "file",
      size: 6,
      mtimeMs: expect.any(Number),
    }]);
    expect(second.entries[0]!.mtimeMs).toBeGreaterThanOrEqual(first.entries[0]!.mtimeMs!);
  });

  it("applies capability entry, depth, and byte limits that calls cannot widen", async () => {
    const root = await makeTempDir();
    await mkdir(join(root, "nested"));
    await writeFile(join(root, "a.pdf"), "1234");
    await writeFile(join(root, "nested", "b.pdf"), "5678");
    const source = await openScopedLibrarySource(root, {
      maxEntries: 1,
      maxDepth: 0,
      maxReadBytes: 3,
    });

    const inventory = await source.inventory({
      maxEntries: 100,
      maxDepth: 100,
    });
    expect(inventory.entries).toHaveLength(1);
    expect(inventory.truncated).toBe(true);
    expect(inventory.entries.some((entry) => entry.path === "nested/b.pdf")).toBe(false);
    await expect(source.readBinary("a.pdf", { maxBytes: 100 }))
      .rejects.toMatchObject({ kind: "limit-exceeded" });
  });

  it("marks inventory truncated when the depth limit omits descendants", async () => {
    const root = await makeTempDir();
    await mkdir(join(root, "nested"));
    await writeFile(join(root, "nested", "paper.pdf"), "paper");
    const source = await openScopedLibrarySource(root, { maxDepth: 0 });

    await expect(source.inventory()).resolves.toEqual({
      entries: [{ path: "nested", type: "folder" }],
      truncated: true,
    });
  });

  it("allows calls to tighten capability limits", async () => {
    const root = await makeTempDir();
    await writeFile(join(root, "a.pdf"), "1234");
    await writeFile(join(root, "b.pdf"), "5678");
    const source = await openScopedLibrarySource(root, {
      maxEntries: 10,
      maxReadBytes: 10,
    });

    await expect(source.inventory({ maxEntries: 1 })).resolves.toMatchObject({
      entries: [expect.any(Object)],
      truncated: true,
    });
    await expect(source.readBinary("a.pdf", { maxBytes: 3 }))
      .rejects.toMatchObject({ kind: "limit-exceeded" });
  });

  it("honors cancellation before inventory and reads", async () => {
    const root = await makeTempDir();
    await writeFile(join(root, "paper.pdf"), "paper");
    const source = await openScopedLibrarySource(root);
    const controller = new AbortController();
    controller.abort("stop inventory");

    await expect(source.inventory({ signal: controller.signal }))
      .rejects.toSatisfy(isCancellationError);
    await expect(source.readBinary("paper.pdf", { signal: controller.signal }))
      .rejects.toSatisfy(isCancellationError);
  });

  it("rejects missing roots and directory reads without exposing paths", async () => {
    const parent = await makeTempDir();
    await expect(openScopedLibrarySource(join(parent, "missing"))).rejects.toMatchObject({
      name: "LibrarySourceError",
      kind: "not-found",
      message: "Unable to open the selected library root",
    });
    const source = await openScopedLibrarySource(parent);
    await mkdir(join(parent, "folder"));
    await expect(source.readBinary("folder")).rejects.toMatchObject({
      kind: "not-file",
      message: "The requested library entry is not a file",
    });
  });
});
