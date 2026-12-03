import { Inflate } from "pako";

/**
 * Lightweight PDF identification-evidence extraction (identification v2).
 *
 * Extracts just enough evidence from a PDF to identify the paper behind an
 * arbitrarily named file — it never parses the full document structure and
 * never returns body text:
 *   - arXiv IDs from the Info dict /arXivID (the submission system's own
 *     identity claim), decompressed content-stream headers, or XMP
 *     identifiers — in that trust order;
 *   - a usable document title from the Info dict /Title (literal, hex, or
 *     UTF-16) or XMP dc:title, used only as a title-search candidate.
 *
 * Scanned PDFs without a text layer produce no evidence (caller keeps the
 * file unresolved); custom-encoded fonts may produce garbage titles, which
 * the title-usage filter rejects.
 */
import { modernArxivResources } from "../utils/arxiv";
import {
  extractArxivIdsFromText,
  modernArxivIdFromText,
} from "./pdf-text-utils";

export type PdfArxivIdSource = "info-dict" | "stream-header" | "xmp";

export interface PdfIdentificationEvidence {
  /** Canonical arXiv ID found in the PDF (Info dict, content-stream header, or XMP). */
  arxivId?: string;
  /** Usable document title (decoded and filtered) or undefined. */
  title?: string;
}

export interface PdfIdentificationEvidenceWithSource extends PdfIdentificationEvidence {
  /** Where `arxivId` was found, in trust order: Info dict outranks stream headers and XMP. */
  arxivIdSource?: PdfArxivIdSource;
}

/**
 * Cache version for content-based identification evidence rules. Bumped when a
 * rule can change what an unchanged file is identified as, so the next scan
 * identifies it again.
 *
 * 4 — a title search answers with the Atom entry's own id (earlier versions could
 * take an id cited in its summary or comment), IDs are taken in text order, and a
 * stream that inflates past 2 MiB is dropped (8 MiB before).
 * 5 — authoritative Info-dict `/arXivID` is trusted without an external title
 * search, and non-arXiv PDF titles are not queried externally without opt-in.
 */
export const PDF_IDENTIFICATION_EVIDENCE_VERSION = 5 as const;

const META_REGION_BYTES = 256 * 1024;
const STREAM_REGEX = /(?:\r?\n|>>)[ \t]*stream\r?\n/g;
/**
 * Inflation limits, enforced while a stream inflates: a stream can expand a
 * thousandfold, so a size checked afterwards comes too late. Only the opening
 * text of a content stream and the first elements of an XMP packet are used, so
 * a stream that inflates past the per-stream limit is dropped. The total counts
 * everything inflated, dropped or kept, which bounds the work a file can cost.
 */
const MAX_INFLATED_STREAM_BYTES = 2 * 1024 * 1024;
const MAX_TOTAL_INFLATED_BYTES = 32 * 1024 * 1024;
const MAX_TOTAL_RAW_XMP_BYTES = 4 * 1024 * 1024;
const STREAM_TEXT_PREFIX_CHARS = 512;
const TITLE_MIN_LENGTH = 10;
const TITLE_MAX_LENGTH = 300;
const XMP_MARKER_RE = /<(?:x:xmpmeta|rdf:RDF|dc:(?:identifier|title))\b|<\?xpacket\b/i;

export function extractPdfIdentificationEvidence(bytes: Uint8Array): PdfIdentificationEvidence {
  const { arxivId, title } = extractPdfIdentificationEvidenceWithSource(bytes);
  const evidence: PdfIdentificationEvidence = {};
  if (arxivId) evidence.arxivId = arxivId;
  if (title) evidence.title = title;
  return evidence;
}

export function extractPdfIdentificationEvidenceWithSource(bytes: Uint8Array): PdfIdentificationEvidenceWithSource {
  if (bytes.length === 0) return {};
  const latin = latin1Decode(bytes);
  if (!latin.startsWith("%PDF")) return {};

  const { inflated, rawXmp } = extractPdfStreams(bytes, latin);
  const streamTexts = inflated
    .map((text) => extractTextLiterals(text))
    .filter((text): text is string => typeof text === "string" && text.length > 0);
  const xmpText = buildXmpCorpus(bytes, latin, rawXmp, inflated);

  // arXiv IDs: the Info dict's /arXivID is the submission system's own
  // identity claim and outranks any stream text — content streams can cite
  // other papers' IDs in reference lists ("… arXiv:0912.0201 …"), which would
  // otherwise misidentify the file. Stream headers (arXiv page headers) come
  // next, then XMP identifiers.
  const headerText = streamTexts.map((text) => text.slice(0, STREAM_TEXT_PREFIX_CHARS)).join("\n");
  const fromInfoDict = infoDictArxivId(latin);
  const fromStreamHeader = fromInfoDict ? undefined : extractArxivIdsFromText(headerText)[0]?.canonicalId;
  const fromXmp = (fromInfoDict || fromStreamHeader) ? undefined : xmpArxivId(xmpText);
  const arxivId = fromInfoDict ?? fromStreamHeader ?? fromXmp;
  const arxivIdSource: PdfArxivIdSource | undefined = fromInfoDict
    ? "info-dict"
    : fromStreamHeader
      ? "stream-header"
      : fromXmp
        ? "xmp"
        : undefined;

  const title = findUsableTitle(latin, xmpText);
  const evidence: PdfIdentificationEvidenceWithSource = {};
  if (arxivId) {
    evidence.arxivId = arxivId;
    if (arxivIdSource) evidence.arxivIdSource = arxivIdSource;
  }
  if (title) evidence.title = title;
  return evidence;
}

/**
 * Extract FlateDecode streams (bounded) and uncompressed XMP metadata streams
 * (ISO 32000-1 §14.3.2 requires XMP streams to be uncompressed).
 */
function extractPdfStreams(
  bytes: Uint8Array,
  latin: string,
): { inflated: string[]; rawXmp: string[] } {
  const inflated: string[] = [];
  const rawXmp: string[] = [];
  let totalInflated = 0;
  let totalRawXmp = 0;
  let match: RegExpExecArray | null;
  STREAM_REGEX.lastIndex = 0;
  while ((match = STREAM_REGEX.exec(latin)) !== null) {
    const start = match.index + match[0].length;
    const end = latin.indexOf("endstream", start);
    if (end < 0) break;
    const rawLength = end - start;
    if (rawLength > MAX_INFLATED_STREAM_BYTES) continue;
    const rawSample = latin.slice(start, end);
    if (XMP_MARKER_RE.test(rawSample)) {
      if (totalRawXmp + rawLength <= MAX_TOTAL_RAW_XMP_BYTES) {
        totalRawXmp += rawLength;
        rawXmp.push(utf8Decode(bytes.subarray(start, end)));
      }
      continue;
    }
    const limit = Math.min(MAX_INFLATED_STREAM_BYTES, MAX_TOTAL_INFLATED_BYTES - totalInflated);
    if (limit <= 0) continue;
    const result = inflateWithin(bytes.subarray(start, end), limit);
    totalInflated += result.produced;
    const text = result.bytes ? latin1Decode(result.bytes) : undefined;
    if (text) inflated.push(text);
  }
  return { inflated, rawXmp };
}

function buildXmpCorpus(
  bytes: Uint8Array,
  latin: string,
  rawXmp: readonly string[],
  inflated: readonly string[],
): string {
  const parts: string[] = [...rawXmp];
  if (rawXmp.length === 0) {
    // Also tolerate uncompressed XMP packets present directly in raw PDF bytes
    // outside a standard stream/endstream boundary.
    let total = 0;
    for (const pattern of [/<x:xmpmeta\b[\s\S]*?<\/x:xmpmeta>/gi, /<rdf:RDF\b[\s\S]*?<\/rdf:RDF>/gi]) {
      for (const match of latin.matchAll(pattern)) {
        const start = match.index;
        const length = match[0].length;
        if (length > MAX_INFLATED_STREAM_BYTES || total + length > MAX_TOTAL_RAW_XMP_BYTES) continue;
        total += length;
        parts.push(utf8Decode(bytes.subarray(start, start + length)));
      }
      if (parts.length > 0) break;
    }
  }
  for (const text of inflated) {
    if (XMP_MARKER_RE.test(text)) parts.push(text);
  }
  return parts.join("\n");
}

/**
 * Inflate one stream, giving up as soon as it has produced more than `limit`
 * bytes. `produced` is what was inflated either way; `bytes` is undefined for a
 * stream that is malformed, not Flate, or too large.
 */
function inflateWithin(data: Uint8Array, limit: number): { bytes?: Uint8Array; produced: number } {
  const chunks: Uint8Array[] = [];
  let produced = 0;
  try {
    const inflator = new Inflate();
    inflator.onData = (chunk: Uint8Array) => {
      produced += chunk.length;
      if (produced > limit) throw new Error("stream inflates past the limit");
      chunks.push(chunk);
    };
    inflator.push(data, true);
    if (inflator.err) return { produced };
  } catch {
    // Non-Flate streams (e.g. raw) are skipped, as are streams past the limit;
    // identification is best-effort.
    return { produced };
  }
  const bytes = new Uint8Array(produced);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return { bytes, produced };
}

/** Extract text operators `(...)` and `<hex>` string literals in stream order. */
function extractTextLiterals(text: string): string | undefined {
  let out = "";
  for (const match of text.matchAll(/\(((?:\\.|[^()\\]){1,400})\)|<([0-9A-Fa-f]{2,})>/g)) {
    if (match[1] !== undefined) {
      out += decodeLiteral(match[1]);
    } else {
      out += decodeHexLiteral(match[2]!);
    }
    out += " ";
  }
  return out.trim() ? out : undefined;
}

function decodeLiteral(value: string): string {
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

function decodeHexLiteral(value: string): string {
  // Strip angle brackets defensively in case a caller passes `<...>`.
  const stripped = value.startsWith("<") && value.endsWith(">") ? value.slice(1, -1) : value;
  const hex = stripped.length % 2 === 1 ? `${stripped}0` : stripped;
  if (/^(feff|fffe)/i.test(hex)) {
    const bytes = hexToBytes(hex);
    const utf16le = bytes[0] === 0xff && bytes[1] === 0xfe;
    const codeUnits: number[] = [];
    for (let index = 2; index + 1 < bytes.length; index += 2) {
      codeUnits.push(utf16le ? bytes[index]! | (bytes[index + 1]! << 8) : (bytes[index]! << 8) | bytes[index + 1]!);
    }
    return utf16Decode(codeUnits);
  }
  return latin1Decode(hexToBytes(hex));
}

function hexToBytes(hex: string): Uint8Array {
  const bytes = new Uint8Array(hex.length / 2);
  for (let index = 0; index < bytes.length; index += 1) {
    bytes[index] = parseInt(hex.slice(index * 2, index * 2 + 2), 16);
  }
  return bytes;
}

function utf16Decode(codeUnits: number[]): string {
  // Strip a leading UTF-16 BOM if present.
  const start = codeUnits[0] === 0xfeff ? 1 : 0;
  let out = "";
  for (let index = start; index < codeUnits.length; index += 1) {
    const unit = codeUnits[index]!;
    if (unit >= 0xd800 && unit <= 0xdbff && codeUnits[index + 1] !== undefined) {
      const low = codeUnits[index + 1]!;
      if (low >= 0xdc00 && low <= 0xdfff) {
        out += String.fromCharCode(unit, low);
        index += 1;
        continue;
      }
    }
    out += String.fromCharCode(unit);
  }
  return out;
}

/** XMP dc:identifier carrying an arXiv URL or ID (supports rdf:Alt/rdf:Bag/rdf:Seq and multi-line XML). */
function xmpArxivId(xmpText: string): string | undefined {
  if (!xmpText) return undefined;
  for (const match of xmpText.matchAll(/<dc:identifier\b[^>]*>([\s\S]{1,4000}?)<\/dc:identifier>/gi)) {
    const inner = match[1]!;
    const listItems = Array.from(inner.matchAll(/<rdf:li\b[^>]*>([\s\S]{1,500}?)<\/rdf:li>/gi));
    if (listItems.length > 0) {
      for (const item of listItems) {
        const candidate = decodeXmlEntities(stripXmlTags(item[1]!)).trim();
        const id = modernArxivIdFromText(candidate);
        if (id) return id;
      }
    } else {
      const candidate = decodeXmlEntities(stripXmlTags(inner)).trim();
      const id = modernArxivIdFromText(candidate);
      if (id) return id;
    }
  }
  for (const match of xmpText.matchAll(/\bdc:identifier\s*=\s*(?:"([^"]{5,200})"|'([^']{5,200})')/gi)) {
    const candidate = decodeXmlEntities((match[1] ?? match[2] ?? "")).trim();
    const id = modernArxivIdFromText(candidate);
    if (id) return id;
  }
  return undefined;
}

function xmpTitle(xmpText: string): string | undefined {
  if (!xmpText) return undefined;
  for (const match of xmpText.matchAll(/<dc:title\b[^>]*>([\s\S]{1,4000}?)<\/dc:title>/gi)) {
    const inner = match[1]!;
    const listItems = Array.from(inner.matchAll(/<rdf:li\b([^>]*)>([\s\S]{1,1000}?)<\/rdf:li>/gi));
    if (listItems.length > 0) {
      const defaultItem = listItems.find((item) => /xml:lang\s*=\s*["']x-default["']/i.test(item[1] ?? ""));
      const ordered = defaultItem
        ? [defaultItem, ...listItems.filter((item) => item !== defaultItem)]
        : listItems;
      for (const item of ordered) {
        const candidate = decodeXmlEntities(stripXmlTags(item[2]!)).replace(/\s+/g, " ").trim();
        if (candidate) return candidate;
      }
    } else {
      const candidate = decodeXmlEntities(stripXmlTags(inner)).replace(/\s+/g, " ").trim();
      if (candidate) return candidate;
    }
  }
  const attr = xmpText.match(/\bdc:title\s*=\s*(?:"([^"]{5,300})"|'([^']{5,300})')/i);
  if (attr) {
    const candidate = decodeXmlEntities((attr[1] ?? attr[2] ?? "")).replace(/\s+/g, " ").trim();
    if (candidate) return candidate;
  }
  return undefined;
}

/** Strip XML tags in linear time without backtracking on repeated `<` characters. */
function stripXmlTags(text: string): string {
  let out = "";
  let pos = 0;
  while (pos < text.length) {
    const open = text.indexOf("<", pos);
    if (open < 0) {
      out += text.slice(pos);
      break;
    }
    out += text.slice(pos, open);
    const close = text.indexOf(">", open + 1);
    if (close < 0) {
      out += text.slice(open);
      break;
    }
    out += close > open + 1 ? " " : "<>";
    pos = close + 1;
  }
  return out;
}

function decodeXmlEntities(text: string): string {
  return text.replace(/&(#x[0-9a-f]+|#\d+|amp|lt|gt|quot|apos);/gi, (full, entity: string) => {
    const lower = entity.toLowerCase();
    if (lower === "amp") return "&";
    if (lower === "lt") return "<";
    if (lower === "gt") return ">";
    if (lower === "quot") return "\"";
    if (lower === "apos") return "'";
    if (lower.startsWith("#x")) {
      const code = parseInt(lower.slice(2), 16);
      return Number.isFinite(code) && code >= 0 && code <= 0x10ffff ? String.fromCodePoint(code) : full;
    }
    if (lower.startsWith("#")) {
      const code = parseInt(lower.slice(1), 10);
      return Number.isFinite(code) && code >= 0 && code <= 0x10ffff ? String.fromCodePoint(code) : full;
    }
    return full;
  });
}

function metadataRegion(latin: string): string {
  if (latin.length <= META_REGION_BYTES * 2) return latin;
  return `${latin.slice(0, META_REGION_BYTES)}\n${latin.slice(latin.length - META_REGION_BYTES)}`;
}

/**
 * The Info dict's /arXivID (or /arXiv) — written by the arXiv submission
 * system — is the file's own identity claim, more authoritative than any
 * stream text (references can cite other papers). Matched in both head and
 * tail metadata regions so non-linearized PDFs with tail Info dicts work.
 */
function infoDictArxivId(latin: string): string | undefined {
  const region = metadataRegion(latin);
  const literal = region.match(/\/arXivID\s*\(((?:\\.|[^()\\]){5,200})\)/i)
    ?? region.match(/\/arXiv\s*\(((?:\\.|[^()\\]){5,200})\)/i);
  const hex = literal
    ? null
    : (region.match(/\/arXivID\s*<([0-9A-Fa-f]{10,400})>/i)
      ?? region.match(/\/arXiv\s*<([0-9A-Fa-f]{10,400})>/i));
  const raw = literal
    ? decodeLiteral(literal[1]!).trim()
    : hex
      ? decodeHexLiteral(hex[1]!).trim()
      : undefined;
  if (!raw) return undefined;
  return modernArxivResources(raw)?.id ?? modernArxivIdFromText(raw);
}

/** /Title from the head/tail metadata region (literal, hex, or UTF-16), filtered for usability. */
function findUsableTitle(latin: string, xmpText: string): string | undefined {
  const region = metadataRegion(latin);
  const literal = region.match(/\/Title\s*\(((?:\\.|[^()\\]){1,400})\)/i);
  const hex = region.match(/\/Title\s*<([0-9A-Fa-f]{2,})>/i);
  let decoded: string | undefined;
  if (literal) decoded = decodeLiteral(literal[1]!);
  else if (hex) decoded = decodeHexLiteral(hex[1]!);
  if (!decoded) {
    // Some writers only carry the title in XMP dc:title.
    decoded = xmpTitle(xmpText);
  }
  if (!decoded) return undefined;
  const title = decoded.replace(/\s+/g, " ").trim();
  if (!isUsableTitle(title)) return undefined;
  return title;
}

function isUsableTitle(title: string): boolean {
  if (title.length < TITLE_MIN_LENGTH || title.length > TITLE_MAX_LENGTH) return false;
  if (!/[A-Za-z]{2}/.test(title)) return false;
  if (/(\.eps|\.ps|\.fig|\.png|\.pdf|\.tex|\.bib)(\s|$)/i.test(title)) return false;
  if (/^(fig(ure)?|table|page|appendix|section)[.\s]*\d/i.test(title)) return false;
  // Section-numbered headings (e.g. "2.2. Cluster-Finding Algorithm").
  if (/^\d+(\.\d+)*[\s.]/.test(title)) return false;
  // Identifier-like single tokens (e.g. "pipeline_diagram") are not titles.
  if (!/\s/.test(title) && title.length < 40) return false;
  if (/\b(pgplot|placeholder|lorem ipsum)\b/i.test(title)) return false;
  if (/^(draft|manuscript|preprint|untitled)\s*$/i.test(title)) return false;
  if (/^[\d\s.,:;!?-]+$/.test(title)) return false;
  return true;
}

function latin1Decode(bytes: Uint8Array): string {
  return new TextDecoder("iso-8859-1").decode(bytes);
}

function utf8Decode(bytes: Uint8Array): string {
  return new TextDecoder("utf-8", { fatal: false }).decode(bytes);
}
