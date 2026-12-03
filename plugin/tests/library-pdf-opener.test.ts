import { describe, expect, it, vi } from "vitest";
import { TFile } from "obsidian";
import {
  openLibraryPdfAtPage,
  resolveLibraryPdfOpenTarget,
} from "../src/library/pdf-opener";

describe("resolveLibraryPdfOpenTarget", () => {
  it("uses Obsidian's vault-relative PDF path when the selected library is inside the vault", () => {
    expect(resolveLibraryPdfOpenTarget({
      canonicalRoot: "/vault/library",
      logicalPath: "papers/evidence paper.pdf",
      vaultRoot: "/vault",
    })).toEqual({ kind: "vault", path: "library/papers/evidence paper.pdf" });
  });

  it("keeps an explicit page fragment when a caller still requests one", () => {
    expect(resolveLibraryPdfOpenTarget({
      canonicalRoot: "/vault/library",
      logicalPath: "papers/evidence paper.pdf",
      page: 7,
      vaultRoot: "/vault",
    })).toEqual({ kind: "vault", path: "library/papers/evidence paper.pdf#page=7" });
  });

  it("uses an encoded external file URL without a page fragment by default", () => {
    expect(resolveLibraryPdfOpenTarget({
      canonicalRoot: "/private/library",
      logicalPath: "papers/evidence paper.pdf",
      vaultRoot: "/vault",
    })).toEqual({
      kind: "external",
      url: "file:///private/library/papers/evidence%20paper.pdf",
    });
  });

  it("keeps an encoded external file URL page fragment when a caller still requests one", () => {
    expect(resolveLibraryPdfOpenTarget({
      canonicalRoot: "/private/library",
      logicalPath: "papers/evidence paper.pdf",
      page: 7,
      vaultRoot: "/vault",
    })).toEqual({
      kind: "external",
      url: "file:///private/library/papers/evidence%20paper.pdf#page=7",
    });
  });

  it("normalizes Windows drive paths before deriving vault and external targets", () => {
    expect(resolveLibraryPdfOpenTarget({
      canonicalRoot: "C:\\Vault\\library",
      logicalPath: "papers/evidence.pdf",
      page: 3,
      vaultRoot: "c:\\vault",
    })).toEqual({ kind: "vault", path: "library/papers/evidence.pdf#page=3" });
    expect(resolveLibraryPdfOpenTarget({
      canonicalRoot: "C:\\private\\library",
      logicalPath: "papers/evidence.pdf",
      page: 3,
      vaultRoot: "C:\\Vault",
    })).toEqual({
      kind: "external",
      url: "file:///C:/private/library/papers/evidence.pdf#page=3",
    });
  });

  it("preserves Windows drive root C:\\ for case-insensitive vault matching and avoids double slashes", () => {
    expect(resolveLibraryPdfOpenTarget({
      canonicalRoot: "C:\\",
      logicalPath: "papers/evidence.pdf",
      vaultRoot: "c:\\",
    })).toEqual({ kind: "vault", path: "papers/evidence.pdf" });
    expect(resolveLibraryPdfOpenTarget({
      canonicalRoot: "C:\\",
      logicalPath: "papers/evidence.pdf",
      vaultRoot: "D:\\Vault",
    })).toEqual({ kind: "external", url: "file:///C:/papers/evidence.pdf" });
  });

  it("keeps %3A encoded in non-drive segments while unescaping only the Windows drive letter", () => {
    expect(resolveLibraryPdfOpenTarget({
      canonicalRoot: "/private/library",
      logicalPath: "papers/Attention: All You Need.pdf",
      vaultRoot: "/vault",
    })).toEqual({
      kind: "external",
      url: "file:///private/library/papers/Attention%3A%20All%20You%20Need.pdf",
    });
    expect(resolveLibraryPdfOpenTarget({
      canonicalRoot: "C:\\private\\library",
      logicalPath: "papers/Attention: All You Need.pdf",
      vaultRoot: "C:\\Vault",
    })).toEqual({
      kind: "external",
      url: "file:///C:/private/library/papers/Attention%3A%20All%20You%20Need.pdf",
    });
  });

  it("preserves exact vault filePath and encoded fallbackUrl when a vault PDF filename contains #", () => {
    expect(resolveLibraryPdfOpenTarget({
      canonicalRoot: "/vault/library",
      logicalPath: "papers/Notes #1.pdf",
      page: 4,
      vaultRoot: "/vault",
    })).toEqual({
      kind: "vault",
      path: "library/papers/Notes #1.pdf#page=4",
      filePath: "library/papers/Notes #1.pdf",
      page: 4,
      fallbackUrl: "file:///vault/library/papers/Notes%20%231.pdf#page=4",
    });
  });

  it.each(["", "../outside.pdf", "/absolute.pdf", "nested\\windows.pdf", "C:/drive.pdf"])(
    "rejects unsafe selected-library path %s",
    (logicalPath) => {
      expect(() => resolveLibraryPdfOpenTarget({
        canonicalRoot: "/private/library",
        logicalPath,
        page: 1,
      })).toThrow(/safe relative path/);
    },
  );
});

describe("openLibraryPdfAtPage", () => {
  it("falls back to opening the vault PDF without a page subpath when the host rejects page navigation", async () => {
    const openLinkText = vi.fn()
      .mockRejectedValueOnce(new Error("page subpaths unavailable"))
      .mockResolvedValueOnce(undefined);

    const result = await openLibraryPdfAtPage({
      target: { kind: "vault", path: "library/papers/evidence.pdf#page=7" },
      app: { workspace: { openLinkText } } as any,
    });

    expect(result).toBe("file-fallback");
    expect(openLinkText).toHaveBeenNthCalledWith(1, "library/papers/evidence.pdf#page=7", "", false);
    expect(openLinkText).toHaveBeenNthCalledWith(2, "library/papers/evidence.pdf", "", false);
  });

  it("opens vault PDFs whose filenames contain # via TFile leaf API instead of openLinkText", async () => {
    const fakeFile = new TFile("library/papers/Notes #1.pdf");
    const openFile = vi.fn().mockResolvedValueOnce(undefined);
    const openLinkText = vi.fn();
    const target = resolveLibraryPdfOpenTarget({
      canonicalRoot: "/vault/library",
      logicalPath: "papers/Notes #1.pdf",
      page: 5,
      vaultRoot: "/vault",
    });

    const result = await openLibraryPdfAtPage({
      target,
      app: {
        vault: { getAbstractFileByPath: vi.fn((path: string) => (path === fakeFile.path ? fakeFile : null)) },
        workspace: { openLinkText, getLeaf: vi.fn(() => ({ openFile })) },
      } as any,
    });

    expect(result).toBe("page-targeted");
    expect(openLinkText).not.toHaveBeenCalled();
    expect(openFile).toHaveBeenCalledWith(fakeFile, { eState: { subpath: "#page=5" } });
  });

  it("falls back to window.open when window.activeWindow is undefined on external PDFs", async () => {
    const win = window as Window & { activeWindow?: Window };
    const prevActive = win.activeWindow;
    const prevOpen = window.open;
    const openSpy = vi.fn();
    try {
      delete win.activeWindow;
      window.open = openSpy as any;
      const result = await openLibraryPdfAtPage({
        target: { kind: "external", url: "file:///private/library/paper.pdf#page=2" },
        app: { workspace: { openLinkText: vi.fn() } } as any,
      });
      expect(result).toBe("page-targeted");
      expect(openSpy).toHaveBeenCalledWith("file:///private/library/paper.pdf#page=2", "_blank", "noopener");
    } finally {
      if (prevActive === undefined) delete win.activeWindow;
      else win.activeWindow = prevActive;
      window.open = prevOpen;
    }
  });
});
