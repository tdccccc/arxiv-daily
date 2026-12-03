import { describe, expect, it, vi } from "vitest";
import { PdfJsDocumentParser, type PdfJsLib } from "../src/documents/pdfjs-document-parser";

describe("shared PDF.js parser", () => {
  it("uses the supplied engine assets and provenance without owning host loading", async () => {
    const destroy = vi.fn(async () => {});
    const getDocument = vi.fn<PdfJsLib["getDocument"]>(() => ({
      promise: Promise.resolve({
        numPages: 1,
        getPage: async () => ({
          getTextContent: async () => ({ items: [{ str: "A calibrated survey", transform: [1, 0, 0, 16, 0, 90] }] }),
          view: [0, 0, 100, 100] as const,
        }),
        getMetadata: async () => ({ info: { Title: "A calibrated survey" } }),
      }),
      destroy,
    }));
    const parser = new PdfJsDocumentParser({ getDocument }, {
      provenance: { id: "node-pdfjs", version: "fixture-engine-version" },
      cMapUrl: "/runtime/cmaps/",
      cMapPacked: true,
      standardFontDataUrl: "/runtime/standard_fonts/",
    });
    const bytes = new Uint8Array([1, 2, 3]);
    const result = await parser.parse(bytes);
    expect(parser.provenance).toEqual({ id: "node-pdfjs", version: "fixture-engine-version" });
    expect(parser.capabilities).toEqual(["page-text", "text-layout", "document-metadata"]);
    expect(getDocument).toHaveBeenCalledWith({
      data: bytes, cMapUrl: "/runtime/cmaps/", cMapPacked: true,
      standardFontDataUrl: "/runtime/standard_fonts/",
    });
    expect(getDocument.mock.calls[0]![0].data).not.toBe(bytes);
    expect(result).toMatchObject({
      mediaType: "application/pdf", metadata: { title: "A calibrated survey" },
      blocks: [{ kind: "page", text: "A calibrated survey", locator: { page: 1, block: 0 }, layout: [{ fontSize: 16, topFraction: 0.1 }] }],
    });
    expect(destroy).toHaveBeenCalledOnce();
  });

  it("does not start engine work for a pre-cancelled parse", async () => {
    const lib: PdfJsLib = { getDocument: vi.fn(() => { throw new Error("engine must not start"); }) };
    const parser = new PdfJsDocumentParser(lib, { provenance: { id: "host", version: "1" } });
    const controller = new AbortController();
    controller.abort("stop before load");
    await expect(parser.parse(new Uint8Array([1]), { signal: controller.signal }))
      .rejects.toMatchObject({ name: "AbortError", message: "stop before load" });
    expect(lib.getDocument).not.toHaveBeenCalled();
  });

  function parserWithEmptyInfoTitle() {
    const getDocument = vi.fn<PdfJsLib["getDocument"]>(() => ({
      promise: Promise.resolve({
        numPages: 1,
        getPage: async () => ({
          getTextContent: async () => ({
            items: [{ str: "Body text", transform: [1, 0, 0, 10, 0, 20] }],
          }),
          view: [0, 0, 100, 100] as const,
        }),
        getMetadata: async () => ({ info: { Title: "" } }),
      }),
      destroy: vi.fn(async () => {}),
    }));
    return new PdfJsDocumentParser({ getDocument }, {
      provenance: { id: "node-pdfjs", version: "1" },
    });
  }

  it.each(["FFFE", "fffe"])(
    "decodes a %s UTF-16LE BOM in a hex /Title as little-endian",
    async (bom) => {
      const bytes = new TextEncoder().encode(`%PDF-1.7\n/Title <${bom}48006900>\n`);
      const result = await parserWithEmptyInfoTitle().parse(bytes);
      expect(result.metadata?.title).toBe("Hi");
    },
  );

  it("does not overflow the stack on a huge hex /Title", async () => {
    const bytes = new TextEncoder().encode(
      `%PDF-1.7\n/Title <${"41".repeat(50_000)}>\n`,
    );
    const result = await parserWithEmptyInfoTitle().parse(bytes);
    expect(result.metadata?.title).toHaveLength(50_000);
  });

  it("rejoins line-wrap hyphenation only on same-font word wraps and preserves same-line hyphens and font boundaries", async () => {
    const getDocument = vi.fn<PdfJsLib["getDocument"]>(() => ({
      promise: Promise.resolve({
        numPages: 1,
        getPage: async () => ({
          getTextContent: async () => ({
            items: [
              // Large heading ending with hyphen followed by smaller body text: must NOT merge.
              { str: "High-", hasEOL: true, transform: [1, 0, 0, 16, 0, 700] },
              // Body word-wrap hyphenation across same font: strips `-` ("inter-" + "pret" -> "interpret").
              { str: "level inter-", hasEOL: true, transform: [1, 0, 0, 10, 0, 660] },
              { str: "pret results for self-", hasEOL: false, transform: [1, 0, 0, 10, 0, 648] },
              // Same-line compound hyphen: keeps `-` verbatim ("self-attention").
              { str: "attention", hasEOL: true, transform: [1, 0, 0, 10, 0, 648] },
            ],
          }),
          view: [0, 0, 612, 792] as const,
        }),
        getMetadata: async () => ({ info: {} }),
      }),
      destroy: vi.fn(async () => {}),
    }));
    const parser = new PdfJsDocumentParser({ getDocument }, { provenance: { id: "node-pdfjs", version: "1" } });
    const result = await parser.parse(new Uint8Array([1]));
    const page = result.blocks[0]!;
    expect(page.text).toBe("High-\nlevel interpret results for self-attention");
    expect(page.layout).toHaveLength(2);
    expect(page.layout![0]!.fontSize).toBe(16);
    expect(page.layout![1]!.fontSize).toBe(10);
  });

  it("incorporates non-zero page view[1] origin in topFraction", async () => {
    const getDocument = vi.fn<PdfJsLib["getDocument"]>(() => ({
      promise: Promise.resolve({
        numPages: 1,
        getPage: async () => ({
          getTextContent: async () => ({
            items: [{ str: "Offset Origin Title", transform: [1, 0, 0, 16, 0, 920] }],
          }),
          view: [0, 200, 612, 992] as const,
        }),
        getMetadata: async () => ({ info: {} }),
      }),
      destroy: vi.fn(async () => {}),
    }));
    const parser = new PdfJsDocumentParser({ getDocument }, { provenance: { id: "node-pdfjs", version: "1" } });
    const result = await parser.parse(new Uint8Array([1]));
    expect(result.blocks[0]!.layout![0]!.topFraction).toBeCloseTo((992 - 920) / 792, 5);
  });

  it("reads tail Info /Title, balanced unescaped parentheses, and escaped \\\\n in rawInfoTitle", async () => {
    const padding = " ".repeat(600 * 1024);
    const bytes = new TextEncoder().encode(
      `%PDF-1.7\n${padding}\n2 0 obj\n<< /Title (Attention (Transformer) Models in C:\\\\new) >>\nendobj\n%%EOF\n`,
    );
    const result = await parserWithEmptyInfoTitle().parse(bytes);
    expect(result.metadata?.title).toBe("Attention (Transformer) Models in C:\\new");
  });

  it("aborts cleanly when doc.getMetadata hangs after abort", async () => {
    const metadataStarted = vi.fn();
    const destroy = vi.fn(async () => {});
    const getDocument = vi.fn<PdfJsLib["getDocument"]>(() => ({
      promise: Promise.resolve({
        numPages: 1,
        getPage: async () => ({
          getTextContent: async () => ({ items: [{ str: "Page text" }] }),
        }),
        getMetadata: () => {
          metadataStarted();
          return new Promise(() => {});
        },
      }),
      destroy,
    }));
    const parser = new PdfJsDocumentParser({ getDocument }, { provenance: { id: "node-pdfjs", version: "1" } });
    const controller = new AbortController();
    const pending = parser.parse(new Uint8Array([1]), { signal: controller.signal });
    const rejected = expect(pending).rejects.toMatchObject({ name: "AbortError", message: "stop metadata" });
    await vi.waitFor(() => expect(metadataStarted).toHaveBeenCalledOnce());
    controller.abort("stop metadata");
    await rejected;
    expect(destroy).toHaveBeenCalled();
  });
});
