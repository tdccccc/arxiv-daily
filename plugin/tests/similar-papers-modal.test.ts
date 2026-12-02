import { beforeAll, describe, expect, it, vi } from "vitest";
import type { PaperIndexEntry, PaperSearchResult } from "@arxiv-daily/core";
import {
  SimilarPapersModal,
  renderSimilarPapersModal,
} from "../src/dashboard/similar-papers-modal";

beforeAll(() => {
  type CreateOptions = { cls?: string; text?: string; attr?: Record<string, string> };
  const proto = HTMLElement.prototype as HTMLElement & {
    empty?: () => void;
    addClass?: (...classes: string[]) => void;
    createEl?: (tag: string, options?: CreateOptions) => HTMLElement;
    createDiv?: (options?: CreateOptions) => HTMLElement;
    createSpan?: (options?: CreateOptions) => HTMLElement;
  };
  proto.empty ??= function () { this.replaceChildren(); };
  proto.addClass ??= function (...classes: string[]) { this.classList.add(...classes); };
  proto.createEl ??= function (tag, options = {}) {
    const element = document.createElement(tag);
    if (options.cls) element.className = options.cls;
    if (options.text) element.textContent = options.text;
    for (const [key, value] of Object.entries(options.attr ?? {})) element.setAttribute(key, value);
    this.appendChild(element);
    return element;
  };
  proto.createDiv ??= function (options = {}) {
    return this.createEl!("div", options);
  };
  proto.createSpan ??= function (options = {}) {
    return this.createEl!("span", options);
  };
});

function paper(id: string): PaperIndexEntry {
  return {
    arxivId: id,
    source: "arxiv",
    title: `Paper ${id}`,
    authors: ["A. Author"],
    published: "2026-07-01",
    updated: "2026-07-01",
    category: "cs.LG",
    categories: ["cs.LG"],
    topics: ["retrieval"],
    primaryTopic: "retrieval",
    detail: true,
    status: "inbox",
    priority: "normal",
    seenDates: ["2026-07-01"],
    dailyReports: ["arxiv-daily/daily/2026-07-01.md"],
    paperPath: `arxiv-daily/papers/${id}.md`,
    arxivUrl: `https://arxiv.org/abs/${id}`,
    pdfUrl: `https://arxiv.org/pdf/${id}`,
    pdfPath: "",
    zoteroKey: "",
    zoteroUri: "",
    citationKey: "",
    projects: [],
  };
}

describe("Similar Papers modal", () => {
  it("renders results without match-reason noise and exposes accessible callbacks", () => {
    const source = paper("2607.00001");
    const candidate = paper("2607.00002");
    const result: PaperSearchResult = {
      entry: candidate,
      score: 12.345,
      reasons: [{ field: "title", terms: ["retrieval"], text: "Matched title: retrieval" }],
    };
    const callbacks = {
      openDetail: vi.fn(),
      openDaily: vi.fn(),
      openArxiv: vi.fn(),
      openPdf: vi.fn(),
    };
    const content = document.createElement("div");

    renderSimilarPapersModal(content, { source, results: [result], ...callbacks });

    // The reason text is carried in the data but deliberately not rendered:
    // users see the result directly, without per-item match-reason noise.
    expect(content.textContent).not.toContain("Matched");
    expect(content.textContent).not.toContain("Shared indexed terms");
    expect(content.textContent).not.toContain("%");
    const buttons = [...content.querySelectorAll<HTMLButtonElement>("button")];
    expect(buttons.map((button) => button.getAttribute("aria-label"))).toEqual([
      "Open detail", "Open daily report", "Open arXiv", "Open PDF",
    ]);
    buttons.forEach((button) => button.click());
    expect(callbacks.openDetail).toHaveBeenCalledWith(candidate);
    expect(callbacks.openDaily).toHaveBeenCalledWith(candidate);
    expect(callbacks.openArxiv).toHaveBeenCalledWith(candidate);
    expect(callbacks.openPdf).toHaveBeenCalledWith(candidate);
  });

  it("shows topic, date, and resource availability while disabling missing local actions", () => {
    const source = paper("2607.00001");
    const candidate = paper("2607.00002");
    candidate.detail = false;
    candidate.paperPath = null;
    candidate.dailyReports = [];
    candidate.pdfPath = "arxiv-daily/pdfs/2607.00002.pdf";
    const callbacks = {
      openDetail: vi.fn(), openDaily: vi.fn(), openArxiv: vi.fn(), openPdf: vi.fn(),
    };
    const content = document.createElement("div");

    renderSimilarPapersModal(content, {
      source,
      results: [{ entry: candidate, score: 1, reasons: [] }],
      ...callbacks,
    });

    expect(content.textContent).toContain("retrieval · 2026-07-01");
    expect(content.textContent).toContain("No detail · No daily report · PDF saved");
    const detail = content.querySelector<HTMLButtonElement>('button[aria-label="Open detail unavailable"]');
    const daily = content.querySelector<HTMLButtonElement>('button[aria-label="Open daily report unavailable"]');
    expect(detail?.disabled).toBe(true);
    expect(daily?.disabled).toBe(true);
    detail?.click();
    daily?.click();
    expect(callbacks.openDetail).not.toHaveBeenCalled();
    expect(callbacks.openDaily).not.toHaveBeenCalled();
  });

  it("limits rendering to ten local results", () => {
    const content = document.createElement("div");
    renderSimilarPapersModal(content, {
      source: paper("2607.00001"),
      results: Array.from({ length: 12 }, (_, index) => ({
        entry: paper(`2607.${String(index + 2).padStart(5, "0")}`), score: 12 - index, reasons: [],
      })),
      openDetail: vi.fn(), openDaily: vi.fn(), openArxiv: vi.fn(), openPdf: vi.fn(),
    });
    expect(content.querySelectorAll("li")).toHaveLength(10);
  });

  it("routes rejecting action callbacks to the safe error handler", async () => {
    const source = paper("2607.00001");
    const candidate = paper("2607.00002");
    const error = new Error("open failed");
    const onActionError = vi.fn();
    const content = document.createElement("div");
    renderSimilarPapersModal(content, {
      source,
      results: [{ entry: candidate, score: 1, reasons: [] }],
      openDetail: vi.fn(async () => { throw error; }),
      openDaily: vi.fn(),
      openArxiv: vi.fn(),
      openPdf: vi.fn(),
      onActionError,
    });

    content.querySelector<HTMLButtonElement>('button[aria-label="Open detail"]')?.click();
    await Promise.resolve();
    await Promise.resolve();

    expect(onActionError).toHaveBeenCalledWith(error, "Open detail", candidate);
  });

  it("contains synchronous callback and error-handler failures", () => {
    const candidate = paper("2607.00002");
    const content = document.createElement("div");
    renderSimilarPapersModal(content, {
      source: paper("2607.00001"),
      results: [{ entry: candidate, score: 1, reasons: [] }],
      openDetail: () => { throw new Error("sync failure"); },
      openDaily: vi.fn(), openArxiv: vi.fn(), openPdf: vi.fn(),
      onActionError: () => { throw new Error("handler failure"); },
    });

    expect(() => content.querySelector<HTMLButtonElement>('button[aria-label="Open detail"]')?.click())
      .not.toThrow();
  });

  it("renders an explicit empty local result", () => {
    const content = document.createElement("div");
    renderSimilarPapersModal(content, {
      source: paper("2607.00001"),
      results: [],
      openDetail: vi.fn(), openDaily: vi.fn(), openArxiv: vi.fn(), openPdf: vi.fn(),
    });
    expect(content.textContent).toContain("local paper index");
  });

  it("renders the library tab first and loads library matches asynchronously", async () => {
    const openLibraryPdf = vi.fn();
    const load = vi.fn(async () => [
      {
        paperKey: `file:sha256:${"a".repeat(64)}`,
        title: "Library Paper",
        filePath: "papers/library-paper.pdf",
        score: 0.812345,
        scoreKind: "cosine" as const,
        rankingScore: 0.0325,
        rankingScoreKind: "rrf" as const,
        hits: [
          {
            source: "dense" as const,
            scoreKind: "cosine" as const,
            chunkIndex: 3,
            chunkId: "library-chunk-3",
            headings: ["Methods"],
            locator: { pageStart: 2 },
            page: 2,
            text: "A matching passage about retrieval.",
            score: 0.81,
          },
        ],
      },
    ]);
    const content = document.createElement("div");
    renderSimilarPapersModal(content, {
      source: paper("2607.00001"),
      results: [{ entry: paper("2607.00002"), score: 1, reasons: [] }],
      library: { query: "Title\n\nAbstract", load },
      openDetail: vi.fn(), openDaily: vi.fn(), openArxiv: vi.fn(), openPdf: vi.fn(),
      openLibraryPdf,
    });

    // Library tab selected by default; daily panel hidden.
    expect(content.querySelector('button[aria-selected="true"]')?.textContent).toBe("Library similar");
    expect(content.textContent).toContain("Searching your library…");
    await Promise.resolve();
    await Promise.resolve();

    expect(load).toHaveBeenCalledOnce();
    expect(content.textContent).toContain("Library Paper");
    expect(content.textContent).toContain("papers/library-paper.pdf");
    expect(content.textContent).not.toContain("best semantic evidence");
    expect(content.textContent).not.toContain("0.032");
    expect(content.textContent).not.toContain(`file:sha256:${"a".repeat(64)}`);
    expect(content.querySelector('button[aria-label="Open PDF"]')).not.toBeNull();
    expect(content.textContent).not.toContain("Methods");
    expect(content.textContent).not.toContain("A matching passage about retrieval.");
    expect(content.textContent).not.toContain("Page 2");
    expect(content.textContent).not.toContain("Open page 2");
    content.querySelector<HTMLButtonElement>('button[aria-label="Open PDF"]')?.click();
    expect(openLibraryPdf).toHaveBeenCalledWith(
      expect.objectContaining({ paperKey: `file:sha256:${"a".repeat(64)}` }),
    );
    const dailyPanel = content.querySelector('[role="tabpanel"][hidden]');
    expect(dailyPanel?.textContent).toContain("2607.00002");
  });

  it("switches to the daily tab and back without reloading the library", async () => {
    const load = vi.fn(async () => []);
    const content = document.createElement("div");
    renderSimilarPapersModal(content, {
      source: paper("2607.00001"),
      results: [{ entry: paper("2607.00002"), score: 1, reasons: [] }],
      library: { query: "Title", load },
      openDetail: vi.fn(), openDaily: vi.fn(), openArxiv: vi.fn(), openPdf: vi.fn(),
    });
    await Promise.resolve();

    const dailyTab = [...content.querySelectorAll<HTMLButtonElement>('[role="tab"]')]
      .find((button) => button.textContent === "Daily similar");
    dailyTab?.click();
    expect(content.querySelector('[role="tabpanel"]:not([hidden])')?.textContent)
      .toContain("2607.00002");
    const libraryTab = [...content.querySelectorAll<HTMLButtonElement>('[role="tab"]')]
      .find((button) => button.textContent === "Library similar");
    libraryTab?.click();
    expect(load).toHaveBeenCalledTimes(1);
  });

  it("renders library load failures without escaping the modal", async () => {
    const content = document.createElement("div");
    renderSimilarPapersModal(content, {
      source: paper("2607.00001"),
      results: [],
      library: {
        query: "Title",
        load: async () => { throw new Error("no full-text index"); },
      },
      openDetail: vi.fn(), openDaily: vi.fn(), openArxiv: vi.fn(), openPdf: vi.fn(),
    });
    await Promise.resolve();
    await Promise.resolve();

    expect(content.textContent).toContain("Library full-text search unavailable: no full-text index");
  });

  it("renders an empty library result", async () => {
    const content = document.createElement("div");
    renderSimilarPapersModal(content, {
      source: paper("2607.00001"),
      results: [],
      library: { query: "Title", load: async () => [] },
      openDetail: vi.fn(), openDaily: vi.fn(), openArxiv: vi.fn(), openPdf: vi.fn(),
    });
    await Promise.resolve();
    await Promise.resolve();

    expect(content.textContent).toContain("No similar papers found in your library.");
  });

  it("passes an AbortSignal to library search and aborts it on modal close without updating closed DOM", async () => {
    let capturedSignal: AbortSignal | undefined;
    let rejectSearch!: (error: Error) => void;
    const load = vi.fn((options?: { signal?: AbortSignal }) => {
      capturedSignal = options?.signal;
      return new Promise<never>((_resolve, reject) => {
        rejectSearch = reject;
      });
    });

    const modal = new SimilarPapersModal({} as never, {
      source: paper("2607.00001"),
      results: [],
      library: { query: "Title", load },
      openDetail: vi.fn(),
      openDaily: vi.fn(),
      openArxiv: vi.fn(),
      openPdf: vi.fn(),
    });
    modal.onOpen();

    expect(load).toHaveBeenCalledOnce();
    expect(capturedSignal).toBeDefined();
    expect(capturedSignal?.aborted).toBe(false);

    modal.onClose();
    expect(capturedSignal?.aborted).toBe(true);
    expect(modal.contentEl.childElementCount).toBe(0);

    // Late rejection after close must not write error content back into closed modal.
    rejectSearch(new Error("aborted"));
    await Promise.resolve();
    await Promise.resolve();
    expect(modal.contentEl.childElementCount).toBe(0);
  });
});
