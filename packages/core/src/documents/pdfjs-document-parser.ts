/** Shared PDF.js parsing logic; loading the engine and its assets belongs to the host. */
import type {
  DocumentParser,
  ParseDocumentOptions,
  ParsedDocument,
  ParsedTextLayoutLine,
  ParserCapability,
} from "./parsed-document";

/**
 * Minimal, version-stable subset of the PDF.js API this host relies on.
 * Mirrors the surface every pdf.js >= 2.x exposes: getDocument ->
 * loading task -> document proxy -> page -> text content -> items[].str.
 * The host supplies its PDF.js build and the matching resource locations.
 */
export interface PdfJsLib {
  getDocument(src: {
    data: Uint8Array;
    /** Host location of the PDF.js CMap assets. */
    cMapUrl?: string;
    /** CMaps are packed .bcmap files (Obsidian's `cMapPacked: true`). */
    cMapPacked?: boolean;
    /** Host location of the PDF.js standard-font assets. */
    standardFontDataUrl?: string;
  }): PdfJsLoadingTask;
}

export interface PdfJsLoadingTask {
  /** Resolves to the document proxy once the PDF is parsed. */
  promise: Promise<PdfJsDocument>;
  /** Cancels loading/parsing; the `promise` rejects with an AbortException. */
  destroy(): Promise<void>;
}

export interface PdfJsDocument {
  numPages: number;
  getPage(pageNumber: number): Promise<PdfJsPage>;
  /** Optional resource release; return type varies across pdf.js versions. */
  cleanup?(): unknown;
  /** Document metadata (info.Title is the machine-readable title). */
  getMetadata?(): Promise<{ info?: { Title?: string } }>;
}

export interface PdfJsPage {
  getTextContent(): Promise<PdfJsTextContent>;
  /** Best-effort release of page resources; present in pdf.js >= 2.x. */
  cleanup?(): void;
  /** Page box [x1, y1, x2, y2] in PDF units; used for vertical layout positions. */
  view?: readonly [number, number, number, number];
}

export interface PdfJsTextContent {
  items: readonly PdfJsTextItem[];
}

export interface PdfJsTextItem {
  /** Present on real text items; marked-content items have no `str`. */
  str?: string;
  /** True when the item ends a line (pdf.js >= 2.x). */
  hasEOL?: boolean;
  /** Text-space transform matrix [a, b, c, d, e, f]; the font size and the
   * baseline position are derived from it. */
  transform?: readonly number[];
}

export const PDFJS_DOCUMENT_PARSER_CAPABILITIES = [
  "page-text",
  "text-layout",
  "document-metadata",
] as const satisfies readonly ParserCapability[];

export interface PdfJsDocumentParserOptions {
  provenance: DocumentParser["provenance"];
  cMapUrl?: string;
  cMapPacked?: boolean;
  standardFontDataUrl?: string;
}

export class PdfJsDocumentParser implements DocumentParser {
  readonly capabilities = PDFJS_DOCUMENT_PARSER_CAPABILITIES;
  readonly provenance: DocumentParser["provenance"];

  constructor(
    private readonly pdfjsLib: PdfJsLib,
    private readonly options: PdfJsDocumentParserOptions,
  ) {
    this.provenance = { ...options.provenance };
  }

  async parse(
    bytes: Uint8Array,
    options?: ParseDocumentOptions,
  ): Promise<ParsedDocument> {
    const lib = this.pdfjsLib;
    const signal = options?.signal;
    if (signal?.aborted) throwAbortError(signal);

    let loadingTask: PdfJsLoadingTask;
    try {
      // Host PDF.js asset locations are required for PDFs with non-embedded
      // (standard) or CID/CMap fonts. The bytes are
      // copied because pdf.js transfers (detaches) the buffer it receives to
      // its worker — the original bytes stay usable for the metadata-title
      // fallback (`rawInfoTitle` reads the file head after extraction).
      loadingTask = lib.getDocument({
        data: new Uint8Array(bytes),
        cMapUrl: this.options.cMapUrl,
        cMapPacked: this.options.cMapPacked,
        standardFontDataUrl: this.options.standardFontDataUrl,
      });
    } catch (error) {
      throw new Error(
        `PDF extraction failed to start: ${describeError(error)}`,
        { cause: error },
      );
    }

    // PDF.js cancels through the loading task's destroy(), not a signal
    // option on getDocument (not supported by the API).
    const abortHandler = () => {
      void loadingTask.destroy().catch(() => undefined);
    };
    signal?.addEventListener("abort", abortHandler, { once: true });

    try {
      const doc = await this.openDocument(loadingTask, signal);
      try {
        return await this.extractAllPages(doc, bytes, signal, options?.maxPages);
      } finally {
        // Document teardown belongs to the loading task (PDFDocumentProxy
        // has no destroy()); idempotent, and safe if the abort handler
        // already ran.
        await loadingTask.destroy().catch(() => undefined);
      }
    } finally {
      signal?.removeEventListener("abort", abortHandler);
    }
  }

  private async metadataTitle(
    doc: PdfJsDocument,
    bytes: Uint8Array,
    signal?: AbortSignal,
  ): Promise<string | undefined> {
    if (signal?.aborted) throwAbortError(signal);
    let title: string | undefined;
    if (doc.getMetadata) {
      try {
        const metadata = await raceWithAbort(doc.getMetadata(), signal);
        title = metadata?.info?.Title?.trim() || undefined;
      } catch {
        if (signal?.aborted) throwAbortError(signal);
        // Unreadable metadata must not fail the extraction (core validates
        // the title anyway).
      }
    }
    if (signal?.aborted) throwAbortError(signal);
    // Obsidian's bundled pdf.js can resolve a duplicate /Title key (a
    // literal plus an indirect reference) to the wrong/empty entry, while
    // the Info dict's first literal holds the real title. Fall back to a
    // byte-level parse of the head/tail metadata regions.
    return title ?? rawInfoTitle(bytes);
  }

  private async openDocument(
    loadingTask: PdfJsLoadingTask,
    signal?: AbortSignal,
  ): Promise<PdfJsDocument> {
    try {
      return await raceWithAbort(loadingTask.promise, signal);
    } catch (error) {
      if (signal?.aborted) throwAbortError(signal);
      throw new Error(
        `Failed to open PDF: ${describePdfOpenError(error)}`,
        { cause: error },
      );
    }
  }

  private async extractAllPages(
    doc: PdfJsDocument,
    bytes: Uint8Array,
    signal?: AbortSignal,
    maxPages?: number,
  ): Promise<ParsedDocument> {
    const blocks: ParsedDocument["blocks"][number][] = [];
    // Bound actual page loading, not just the returned blocks.
    const lastPage = maxPages === undefined || !Number.isFinite(maxPages)
      ? doc.numPages
      : Math.min(doc.numPages, Math.max(0, Math.floor(maxPages)));
    for (let pageNumber = 1; pageNumber <= lastPage; pageNumber++) {
      let text = "";
      let layout: ParsedTextLayoutLine[] = [];
      try {
        const page = await raceWithAbort(doc.getPage(pageNumber), signal);
        try {
          const content = await raceWithAbort(page.getTextContent(), signal);
          const built = buildPageLayout(content.items, page.view);
          text = built.text;
          layout = built.lines;
        } catch {
          if (signal?.aborted) throwAbortError(signal);
        } finally {
          try {
            page.cleanup?.();
          } catch {
            // Resource release must never fail parsing.
          }
        }
      } catch {
        if (signal?.aborted) throwAbortError(signal);
      }
      blocks.push({
        kind: "page",
        text,
        locator: { page: pageNumber, block: pageNumber - 1 },
        layout,
      });
    }
    const title = await this.metadataTitle(doc, bytes, signal);
    return {
      mediaType: "application/pdf",
      blocks,
      ...(title === undefined ? {} : { metadata: { title } }),
    };
  }
}

/**
 * Race a PDF.js promise against the abort signal. PDF.js abandons in-flight
 * page promises when the loading task is destroyed (they never settle), so
 * without this every post-abort await would hang forever.
 */
function raceWithAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) {
    void promise.catch(() => undefined);
    return Promise.reject(abortError(signal));
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(abortError(signal));
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      },
      (error) => {
        signal.removeEventListener("abort", onAbort);
        reject(error instanceof Error ? error : new Error(String(error)));
      },
    );
  });
}

const RAW_INFO_REGION_BYTES = 256 * 1024;
const MAX_RAW_LITERAL_TITLE_CHARS = 4096;

/**
 * Byte-level /Title parse of the head and tail metadata regions, used when the
 * host's pdf.js resolved the Info dict's /Title to an empty or indirect entry.
 * Scans the first 256 KiB and last 256 KiB (non-linearized PDFs keep their Info
 * dict at the tail), supports balanced nested parentheses in literal strings,
 * and decodes PDF string escapes and UTF-16 hex titles.
 */
function rawInfoTitle(bytes: Uint8Array): string | undefined {
  const decoder = new TextDecoder("iso-8859-1");
  if (bytes.length <= RAW_INFO_REGION_BYTES * 2) {
    return parseRawInfoTitleFromRegion(decoder.decode(bytes));
  }
  const head = decoder.decode(bytes.subarray(0, RAW_INFO_REGION_BYTES));
  const fromHead = parseRawInfoTitleFromRegion(head);
  if (fromHead !== undefined) return fromHead;
  const tail = decoder.decode(bytes.subarray(bytes.length - RAW_INFO_REGION_BYTES));
  return parseRawInfoTitleFromRegion(tail);
}

function parseRawInfoTitleFromRegion(latin: string): string | undefined {
  const titleKeyRe = /\/Title\s*(?=[(<])/gi;
  let match: RegExpExecArray | null;
  while ((match = titleKeyRe.exec(latin)) !== null) {
    const pos = match.index + match[0].length;
    const ch = latin[pos];
    if (ch === "(") {
      const raw = extractBalancedPdfLiteral(latin, pos, MAX_RAW_LITERAL_TITLE_CHARS);
      if (raw !== undefined) {
        const decoded = decodePdfStringLiteral(raw);
        if (decoded.trim().length > 0) return decoded;
      }
    } else if (ch === "<" && latin[pos + 1] !== "<") {
      const hexMatch = /^<([0-9A-Fa-f]{2,})>/.exec(latin.slice(pos));
      if (hexMatch) {
        const decoded = decodeRawHexTitle(hexMatch[1]!);
        if (decoded.trim().length > 0) return decoded;
      }
    }
  }
  return undefined;
}

/**
 * Extract the content inside a PDF literal string `(...)`, supporting balanced
 * unescaped nested parentheses and backslash escapes (PDF 1.7 §7.3.4.2).
 */
function extractBalancedPdfLiteral(
  text: string,
  openParenIndex: number,
  maxLength: number,
): string | undefined {
  if (text[openParenIndex] !== "(") return undefined;
  let depth = 1;
  const limit = Math.min(text.length, openParenIndex + 1 + maxLength);
  for (let index = openParenIndex + 1; index < limit; index += 1) {
    const ch = text[index]!;
    if (ch === "\\") {
      index += 1;
      continue;
    }
    if (ch === "(") {
      depth += 1;
    } else if (ch === ")") {
      depth -= 1;
      if (depth === 0) {
        return text.slice(openParenIndex + 1, index);
      }
    }
  }
  return undefined;
}

function decodeRawHexTitle(content: string): string {
  const normalized = content.length % 2 === 1 ? `${content}0` : content;
  const utf16 = /^(?:feff|fffe)/i.test(normalized);
  const out: number[] = [];
  for (let index = 0; index + 1 < normalized.length; index += 2) {
    out.push(parseInt(normalized.slice(index, index + 2), 16));
  }
  if (utf16) {
    // Hex strings in the wild are frequently uppercase; FFFE is still a
    // little-endian BOM.
    const littleEndian = /^fffe/i.test(normalized);
    const codeUnits: number[] = [];
    for (let index = 2; index + 1 < out.length; index += 2) {
      codeUnits.push(littleEndian
        ? out[index]! | (out[index + 1]! << 8)
        : (out[index]! << 8) | out[index + 1]!);
    }
    return codeUnitsToString(codeUnits);
  }
  return codeUnitsToString(out);
}

/**
 * `String.fromCharCode(...units)` overflows the call stack for a long /Title;
 * a malformed PDF may carry an arbitrarily long hex string. Convert in chunks.
 */
function codeUnitsToString(units: readonly number[]): string {
  const CHUNK = 0x2000;
  let result = "";
  for (let index = 0; index < units.length; index += CHUNK) {
    result += String.fromCharCode(...units.slice(index, index + CHUNK));
  }
  return result;
}

/** Decode PDF string literal escapes (`\(` -> `(`, `\\` -> `\`, `\n` -> LF, `\\n` -> `\n`). */
function decodePdfStringLiteral(value: string): string {
  return value.replace(/\\(\r\n|\r|\n|[0-7]{1,3}|.)/g, (_, seq: string) => {
    switch (seq) {
      case "\r\n":
      case "\r":
      case "\n":
        return "";
      case "n":
        return "\n";
      case "r":
        return "\r";
      case "t":
        return "\t";
      case "b":
        return "\b";
      case "f":
        return "\f";
      default:
        if (/^[0-7]{1,3}$/.test(seq)) {
          return String.fromCharCode(parseInt(seq, 8) & 0xff);
        }
        return seq;
    }
  });
}

function isCompatibleLineFont(a: number, b: number): boolean {
  if (a <= 0 || b <= 0) return true;
  const max = Math.max(a, b);
  return Math.abs(a - b) <= Math.max(0.5, max * 0.15);
}

/**
 * Join text items in their given (reading) order into one page string, and
 * derive the typographic line layout (text + font size + vertical position)
 * that core uses for fallback title extraction. The two share the same line
 * grouping, so the layout's line texts are exactly the page's lines.
 */
function buildPageLayout(
  items: readonly PdfJsTextItem[],
  view?: readonly [number, number, number, number],
): { text: string; lines: ParsedTextLayoutLine[] } {
  const height = view ? view[3] - view[1] : undefined;
  const lines: Array<{ text: string; fontSize: number; y: number }> = [];
  let current: { text: string; fontSize: number; y: number } | null = null;
  let lineEnded = false;
  for (const item of items) {
    const str = item.str;
    if (str) {
      const transform = item.transform;
      // Font size = scale of the text-space matrix; baseline y = f entry.
      const itemFontSize = transform ? Math.hypot(transform[2]!, transform[3]!) : 0;
      if (!current) {
        current = { text: str, fontSize: itemFontSize, y: transform?.[5] ?? 0 };
      } else if (lineEnded) {
        // Rejoin LaTeX line-wrap hyphenation ("inter-" + EOL + "pret" -> "interpret")
        // only on word wraps within the same font band, never across font/heading boundaries.
        if (
          /\p{L}-$/u.test(current.text)
          && /^\p{Ll}/u.test(str)
          && isCompatibleLineFont(current.fontSize, itemFontSize)
        ) {
          current.text = current.text.slice(0, -1) + str;
          if (itemFontSize > 0) {
            current.fontSize = Math.max(current.fontSize, itemFontSize);
          }
        } else {
          lines.push(current);
          current = { text: str, fontSize: itemFontSize, y: transform?.[5] ?? 0 };
        }
      } else {
        if (/\p{L}-$/u.test(current.text) && /^\p{L}/u.test(str)) {
          current.text += str;
        } else {
          current.text += ` ${str}`;
        }
        if (itemFontSize > 0) {
          current.fontSize = Math.max(current.fontSize, itemFontSize);
        }
      }
      lineEnded = false;
    }
    // pdf.js commonly represents a line ending as an empty text item. The
    // marker belongs to the current item and must be remembered for the next
    // non-empty item rather than discarded with the empty string.
    if (item.hasEOL) lineEnded = true;
  }
  if (current) lines.push(current);
  return {
    text: lines.map((line) => line.text).join("\n"),
    lines: lines.map((line) => ({
      text: line.text,
      fontSize: line.fontSize,
      topFraction: view && height && height > 0 ? (view[3] - line.y) / height : 0,
    })),
  };
}

/** Map pdf.js open failures to a readable reason. */
function describePdfOpenError(error: unknown): string {
  if (error instanceof Error) {
    switch (error.name) {
      case "InvalidPDFException":
        return "invalid or corrupted PDF structure";
      case "PasswordException":
        return "PDF is password protected";
      case "MissingPDFException":
        return "PDF data is missing or unreadable";
      case "UnexpectedResponseException":
        return "PDF data could not be fetched";
      case "AbortException":
        return "PDF loading was aborted";
      default:
        return error.message ? `${error.name}: ${error.message}` : error.name;
    }
  }
  return String(error);
}

function describeError(error: unknown): string {
  return error instanceof Error && error.message
    ? error.message
    : String(error);
}

/**
 * Mirror core's cancellation convention (`throwIfCancelled` /
 * `isCancellationError`): an Error named "AbortError" with the signal reason
 * as message, so downstream core code treats this as cancellation.
 */
function abortError(signal: AbortSignal): Error {
  const reason = (signal as { reason?: unknown }).reason;
  const message =
    typeof reason === "string" && reason ? reason : "cancelled by user";
  const error = new Error(message);
  error.name = "AbortError";
  return error;
}

function throwAbortError(signal: AbortSignal): never {
  throw abortError(signal);
}
