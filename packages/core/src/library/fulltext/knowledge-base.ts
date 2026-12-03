/**
 * Full-text knowledge base document model, paths, and store contract.
 *
 * The knowledge base is a bypass store (side catalog): it never lives inside
 * papers.json, can be deleted and rebuilt, and its paths are sharded by the
 * same scope / identification fingerprints that bind the personal library
 * catalog. Concurrency follows the interest-profile store pattern
 * (expectedRevision CAS), not the catalog's whole-document replace.
 */

import type { OutputSettings } from "../../settings/types";
import { derivePaperInboxPaths } from "../../services/paper-index";
import { sha256Hex } from "../../utils/digest";
import {
  CHUNK_DERIVATION_VERSIONS,
  createEvidenceChunkId,
  type EvidenceChunk,
  type EvidenceDerivation,
  type NormalizedBoundingBox,
} from "./evidence-chunk";

export const FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION = 2 as const;
export const LEGACY_FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION = 1 as const;

/**
 * In-memory compatibility shape. Decoded/new v2 documents populate every
 * EvidenceChunk field; optional metadata keeps source-compatible legacy fakes.
 */
export type FullTextChunk = Pick<EvidenceChunk, "index" | "page" | "text">
  & Partial<Pick<EvidenceChunk, "id" | "headings" | "locator" | "derivation">>;

export const LEGACY_PARSER_PROVENANCE = { id: "legacy-pdf-text-extractor", version: "1" } as const;
export const LEGACY_EVIDENCE_DERIVATION: EvidenceDerivation = {
  parser: LEGACY_PARSER_PROVENANCE,
  ...CHUNK_DERIVATION_VERSIONS,
};

/**
 * Per-paper full-text document: chunks plus their row-major vectors.
 * Derived, content-addressed data — safe to rewrite idempotently; the
 * manifest is the authoritative index.
 */
export interface FullTextPaperDocument {
  schemaVersion: typeof FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION;
  paperKey: string;
  modelId: string;
  dimension: number;
  /** SHA-256 of the normalized extracted full text. */
  textHash: string;
  /** SHA-256 of source PDF bytes; present for content-addressed fallback papers. */
  contentHash?: string;
  /**
   * Title extracted from the first page at index time. Present for papers
   * without catalog metadata (fallback-indexed unresolved files); arXiv
   * papers get their title from the catalog at query time.
   */
  title?: string;
  /**
   * Abstract extracted from the leading pages at index time, kept beside
   * `title` for the same reason: a fallback-indexed file has no catalog record
   * to read it from later, and the chunk texts cannot be reversed back into it
   * once the chunker has split and overlapped them.
   */
  abstract?: string;
  /**
   * Version of the extraction rules that produced `title` and `abstract`;
   * reuse refreshes both when the rules advance (`TITLE_EXTRACTION_VERSION`).
   */
  titleVersion?: number;
  /** Catalog file paths observed at index time (change detection). */
  filePaths: readonly string[];
  /** Per-path observation fingerprints, same order as `filePaths`. */
  observationFingerprints: readonly string[];
  /** Document-level derivation used for reuse compatibility (absent on promoted v1). */
  derivation?: EvidenceDerivation;
  chunks: readonly FullTextChunk[];
  /** Row-major vectors; length === chunks.length * dimension. */
  vectors: Float32Array;
  updatedAt: string;
}

/** Manifest record per paper — the authoritative, CAS-protected index. */
export interface FullTextPaperKnowledgeRecord {
  paperKey: string;
  status: "ready" | "failed";
  modelId: string;
  dimension: number;
  /** Present when status is ready. */
  textHash?: string;
  /** SHA-256 of source PDF bytes for content-addressed fallback papers. */
  contentHash?: string;
  /** Extracted title for fallback-indexed files; arXiv papers use the catalog. */
  title?: string;
  /** Extracted abstract for fallback-indexed files; see `FullTextPaperDocument`. */
  abstract?: string;
  /** Extraction-rule version of `title` and `abstract`; see `FullTextPaperDocument`. */
  titleVersion?: number;
  filePaths: readonly string[];
  observationFingerprints: readonly string[];
  derivation?: EvidenceDerivation;
  chunkCount: number;
  error?: string;
  updatedAt: string;
}

export interface FullTextKnowledgeBaseManifest {
  /** New-model files are isolated until this manifest is atomically promoted. */
  paperStorage?: "model-scoped";
  schemaVersion: typeof FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION;
  revision: number;
  scopeFingerprint: string;
  identificationFingerprint: string;
  modelId: string;
  dimension: number;
  updatedAt: string;
  papers: Readonly<Record<string, FullTextPaperKnowledgeRecord>>;
}

export interface FullTextKnowledgeBaseDocumentPaths {
  directory: string;
  documentPath: string;
  backupPath: string;
}

export interface FullTextKnowledgeBasePaths {
  directory: string;
  manifest: FullTextKnowledgeBaseDocumentPaths;
  papersDirectory: string;
}

export interface FullTextKnowledgeBaseStorePathsOptions {
  now?: () => Date;
  onWarning?: (message: string, error?: unknown) => void;
}

export interface FullTextKnowledgeBaseStore {
  readonly paths: FullTextKnowledgeBasePaths;
  loadManifest(): Promise<FullTextKnowledgeBaseManifest>;
  replaceManifest(next: FullTextKnowledgeBaseManifest, expectedRevision: number): Promise<FullTextKnowledgeBaseManifest>;
  /** Bind reads to a captured manifest when a later model may become current. */
  loadPaper(paperKey: string, manifest?: FullTextKnowledgeBaseManifest): Promise<FullTextPaperDocument | null>;
  /**
   * Load the latest uncommitted staged paper document for `paperKey` under
   * `manifest`'s model/dimension when resuming an interrupted run. Optional;
   * callers fall back to `loadPaper(paperKey, manifest)`.
   */
  loadStagedPaper?(paperKey: string, manifest: FullTextKnowledgeBaseManifest): Promise<FullTextPaperDocument | null>;
  savePaper(document: FullTextPaperDocument): Promise<void>;
  removePaper(paperKey: string): Promise<void>;
  /** Delete the whole knowledge base for this scope/identification (rebuild path). */
  removeAll(): Promise<void>;
}

export function createFullTextKnowledgeBasePaperPath(
  storage: Pick<StorageAdapterLike, "normalizePath">,
  paths: FullTextKnowledgeBasePaths,
  paperKey: string,
): string {
  return storage.normalizePath(`${paths.papersDirectory}/${sha256Hex(paperKey)}.json`);
}

/**
 * Derive knowledge base paths sharded by scope/identification fingerprints,
 * mirroring the interest-profile layout:
 * `<indexDir>/personal-library-knowledge-base/<scopeHex>/<idHex>/`.
 */
export function deriveFullTextKnowledgeBasePaths(
  storage: Pick<StorageAdapterLike, "normalizePath">,
  output: OutputSettings,
  scopeFingerprint: string,
  identificationFingerprint: string,
): FullTextKnowledgeBasePaths {
  const scopeHex = fingerprintHex("scopeFingerprint", scopeFingerprint);
  const identificationHex = fingerprintHex("identificationFingerprint", identificationFingerprint);
  const { indexDir } = derivePaperInboxPaths(output, (path) => storage.normalizePath(path));
  const directory = storage.normalizePath(
    `${indexDir}/personal-library-knowledge-base/${scopeHex}/${identificationHex}`,
  );
  return {
    directory,
    manifest: {
      directory,
      documentPath: storage.normalizePath(`${directory}/manifest.json`),
      backupPath: storage.normalizePath(`${directory}/manifest.json.backup`),
    },
    papersDirectory: storage.normalizePath(`${directory}/papers`),
  };
}

export interface FullTextPaperDocumentJson {
  schemaVersion: typeof FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION;
  paperKey: string;
  modelId: string;
  dimension: number;
  textHash: string;
  contentHash?: string;
  title?: string;
  abstract?: string;
  titleVersion?: number;
  filePaths: string[];
  observationFingerprints: string[];
  derivation?: EvidenceDerivation;
  chunks: FullTextChunk[];
  vectors: { encoding: "base64-float32-le"; data: string };
  updatedAt: string;
}

/** Serialize a paper document to JSON (vectors as base64 LE float32). */
export function serializeFullTextPaperDocument(document: FullTextPaperDocument): string {
  return `${JSON.stringify(toJsonDocument(document), null, 2)}\n`;
}

export function decodeFullTextPaperDocument(value: unknown): FullTextPaperDocument | null {
  if (!isPlainObject(value)) return null;
  const sourceSchemaVersion = value.schemaVersion;
  if (sourceSchemaVersion !== LEGACY_FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION
    && sourceSchemaVersion !== FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION) return null;
  if (typeof value.paperKey !== "string" || !isNonEmptyString(value.paperKey)) return null;
  if (typeof value.modelId !== "string" || !isNonEmptyString(value.modelId)) return null;
  if (!isPositiveInteger(value.dimension)) return null;
  if (typeof value.textHash !== "string" || !isFingerprint(value.textHash)) return null;
  if (value.contentHash !== undefined && !isFingerprint(value.contentHash)) return null;
  if (!isLogicalPathArray(value.filePaths)) return null;
  if (!isFingerprintArray(value.observationFingerprints, value.filePaths.length)) return null;
  if (!isIsoDate(value.updatedAt)) return null;
  if (!Array.isArray(value.chunks)) return null;
  const chunks: FullTextChunk[] = [];
  let expectedIndex = 0;
  for (const chunk of value.chunks) {
    if (!isPlainObject(chunk)) return null;
    if (!isNonNegativeInteger(chunk.index) || chunk.index !== expectedIndex) return null;
    if (!isPositiveInteger(chunk.page)) return null;
    if (typeof chunk.text !== "string") return null;
    const promoted = sourceSchemaVersion === LEGACY_FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION
      ? promoteLegacyChunk(chunk.index, chunk.page, chunk.text)
      : decodeEvidenceChunk(chunk);
    if (!promoted) return null;
    chunks.push(promoted);
    expectedIndex += 1;
  }
  const vectors = decodeVectors(value.vectors, chunks.length * value.dimension);
  if (!vectors) return null;
  if (value.title !== undefined && (typeof value.title !== "string" || value.title.length === 0)) {
    return null;
  }
  if (value.abstract !== undefined && (typeof value.abstract !== "string" || value.abstract.length === 0)) {
    return null;
  }
  if (value.titleVersion !== undefined && !isPositiveInteger(value.titleVersion)) {
    return null;
  }
  const derivation = value.derivation === undefined ? undefined : decodeDerivation(value.derivation);
  if (value.derivation !== undefined && !derivation) return null;
  return {
    schemaVersion: FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION,
    paperKey: value.paperKey,
    modelId: value.modelId,
    dimension: value.dimension,
    textHash: value.textHash,
    contentHash: value.contentHash,
    title: value.title,
    abstract: value.abstract,
    titleVersion: value.titleVersion,
    filePaths: [...value.filePaths],
    observationFingerprints: [...value.observationFingerprints],
    ...(derivation ? { derivation } : {}),
    chunks,
    vectors,
    updatedAt: value.updatedAt,
  };
}

export function decodeFullTextKnowledgeBaseManifest(value: unknown): FullTextKnowledgeBaseManifest | null {
  if (!isPlainObject(value)) return null;
  if (value.paperStorage !== undefined && value.paperStorage !== "model-scoped") return null;
  const sourceSchemaVersion = value.schemaVersion;
  if (sourceSchemaVersion !== LEGACY_FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION
    && sourceSchemaVersion !== FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION) return null;
  if (!isNonNegativeSafeInteger(value.revision)) return null;
  if (!isFingerprint(value.scopeFingerprint) || !isFingerprint(value.identificationFingerprint)) return null;
  if (typeof value.modelId !== "string" || !isNonEmptyString(value.modelId)) return null;
  if (!isPositiveInteger(value.dimension)) return null;
  if (!isIsoDate(value.updatedAt)) return null;
  if (!isPlainObject(value.papers)) return null;
  const papers = Object.create(null) as Record<string, FullTextPaperKnowledgeRecord>;
  for (const [paperKey, record] of Object.entries(value.papers)) {
    if (typeof paperKey !== "string" || paperKey.length === 0) return null;
    if (!isPlainObject(record)) return null;
    if (record.paperKey !== paperKey) return null;
    if (record.status !== "ready" && record.status !== "failed") return null;
    if (typeof record.modelId !== "string" || !isNonEmptyString(record.modelId)) return null;
    if (!isPositiveInteger(record.dimension)) return null;
    if (record.status === "ready") {
      if (typeof record.textHash !== "string" || !isFingerprint(record.textHash)) return null;
      if (record.contentHash !== undefined && !isFingerprint(record.contentHash)) return null;
      // A ready record must name the files it was indexed from.
      if (!isLogicalPathArray(record.filePaths)) return null;
    } else if (record.textHash !== undefined || record.contentHash !== undefined) {
      return null;
    } else if (!isOptionalLogicalPathArray(record.filePaths)) {
      // A failed record may carry no indexed files (first failure).
      return null;
    }
    if (record.status === "ready") {
      if (!isFingerprintArray(record.observationFingerprints, record.filePaths.length)) return null;
    } else if (!isOptionalFingerprintArray(record.observationFingerprints, record.filePaths.length)) {
      return null;
    }
    if (record.title !== undefined && (typeof record.title !== "string" || record.title.length === 0)) {
      return null;
    }
    if (record.abstract !== undefined && (typeof record.abstract !== "string" || record.abstract.length === 0)) {
      return null;
    }
    if (record.titleVersion !== undefined && !isPositiveInteger(record.titleVersion)) {
      return null;
    }
    const derivation = record.derivation === undefined ? undefined : decodeDerivation(record.derivation);
    if (record.derivation !== undefined && !derivation) return null;
    if (!isNonNegativeInteger(record.chunkCount)) return null;
    if (record.error !== undefined && typeof record.error !== "string") return null;
    if (!isIsoDate(record.updatedAt)) return null;
    papers[paperKey] = {
      paperKey: record.paperKey,
      status: record.status,
      modelId: record.modelId,
      dimension: record.dimension,
      ...(record.textHash === undefined ? {} : { textHash: record.textHash }),
      ...(record.contentHash === undefined ? {} : { contentHash: record.contentHash }),
      ...(record.title === undefined ? {} : { title: record.title }),
      ...(record.abstract === undefined ? {} : { abstract: record.abstract }),
      ...(record.titleVersion === undefined ? {} : { titleVersion: record.titleVersion }),
      filePaths: [...record.filePaths],
      observationFingerprints: [...record.observationFingerprints],
      ...(derivation ? { derivation } : {}),
      chunkCount: record.chunkCount,
      ...(record.error === undefined ? {} : { error: record.error }),
      updatedAt: record.updatedAt,
    };
  }
  return {
    schemaVersion: FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION,
    ...(value.paperStorage === "model-scoped" ? { paperStorage: "model-scoped" as const } : {}),
    revision: value.revision,
    scopeFingerprint: value.scopeFingerprint,
    identificationFingerprint: value.identificationFingerprint,
    modelId: value.modelId,
    dimension: value.dimension,
    updatedAt: value.updatedAt,
    papers,
  };
}

function toJsonDocument(document: FullTextPaperDocument): FullTextPaperDocumentJson {
  const bytes = new Uint8Array(document.vectors.buffer, document.vectors.byteOffset, document.vectors.byteLength);
  let binary = "";
  for (let index = 0; index < bytes.length; index += 1) {
    binary += String.fromCharCode(bytes[index]!);
  }
  return {
    schemaVersion: FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION,
    paperKey: document.paperKey,
    modelId: document.modelId,
    dimension: document.dimension,
    textHash: document.textHash,
    contentHash: document.contentHash,
    title: document.title,
    abstract: document.abstract,
    titleVersion: document.titleVersion,
    filePaths: [...document.filePaths],
    observationFingerprints: [...document.observationFingerprints],
    derivation: document.derivation,
    chunks: document.chunks.map((chunk) => completeEvidenceChunk(chunk, document.derivation)),
    vectors: { encoding: "base64-float32-le", data: btoa(binary) },
    updatedAt: document.updatedAt,
  };
}

function promoteLegacyChunk(index: number, page: number, text: string): EvidenceChunk {
  const identity = {
    text,
    headings: [] as string[],
    locator: { pageStart: page },
    derivation: LEGACY_EVIDENCE_DERIVATION,
  };
  return { id: createEvidenceChunkId(identity), index, page, ...identity };
}

function completeEvidenceChunk(chunk: FullTextChunk, documentDerivation?: EvidenceDerivation): EvidenceChunk {
  const derivation = chunk.derivation ?? documentDerivation ?? LEGACY_EVIDENCE_DERIVATION;
  const identity = {
    text: chunk.text,
    headings: [...(chunk.headings ?? [])],
    locator: chunk.locator ?? { pageStart: chunk.page },
    derivation,
  };
  const expectedId = createEvidenceChunkId(identity);
  if (chunk.id !== undefined && chunk.id !== expectedId) {
    throw new Error(`full-text paper chunk id does not match content and derivation at index ${chunk.index}`);
  }
  return { id: expectedId, index: chunk.index, page: chunk.page, ...identity };
}

function decodeEvidenceChunk(value: Record<string, unknown>): EvidenceChunk | null {
  if (!isFingerprint(value.id) || !isNonNegativeInteger(value.index) || !isPositiveInteger(value.page)) return null;
  if (typeof value.text !== "string") return null;
  if (!Array.isArray(value.headings) || !value.headings.every(isNonEmptyString)) return null;
  if (!isPlainObject(value.locator) || !isPositiveInteger(value.locator.pageStart)) return null;
  if (value.page !== value.locator.pageStart) return null;
  if (value.locator.pageEnd !== undefined
    && (!isPositiveInteger(value.locator.pageEnd) || value.locator.pageEnd < value.locator.pageStart)) return null;
  if (value.locator.blockStart !== undefined && !isNonNegativeInteger(value.locator.blockStart)) return null;
  if (value.locator.blockEnd !== undefined && !isNonNegativeInteger(value.locator.blockEnd)) return null;
  if (value.locator.bbox !== undefined && !isNormalizedBoundingBox(value.locator.bbox)) return null;
  const derivation = decodeDerivation(value.derivation);
  if (!derivation) return null;
  const locator = {
    pageStart: value.locator.pageStart,
    ...(value.locator.pageEnd === undefined ? {} : { pageEnd: value.locator.pageEnd }),
    ...(value.locator.blockStart === undefined ? {} : { blockStart: value.locator.blockStart }),
    ...(value.locator.blockEnd === undefined ? {} : { blockEnd: value.locator.blockEnd }),
    ...(value.locator.bbox === undefined ? {} : { bbox: { ...value.locator.bbox } }),
  };
  const identity = { text: value.text, headings: [...value.headings], locator, derivation };
  if (createEvidenceChunkId(identity) !== value.id) return null;
  return {
    id: value.id,
    index: value.index,
    page: value.page,
    text: value.text,
    headings: [...value.headings],
    locator,
    derivation,
  };
}

function decodeDerivation(value: unknown): EvidenceDerivation | null {
  if (!isPlainObject(value) || !isPlainObject(value.parser)) return null;
  if (!isNonEmptyString(value.parser.id) || !isNonEmptyString(value.parser.version)) return null;
  if (!isPositiveInteger(value.chunkerVersion) || !isPositiveInteger(value.embeddingInputVersion)) return null;
  return {
    parser: { id: value.parser.id, version: value.parser.version },
    chunkerVersion: value.chunkerVersion,
    embeddingInputVersion: value.embeddingInputVersion,
  };
}

function isNormalizedBoundingBox(value: unknown): value is NormalizedBoundingBox {
  if (!isPlainObject(value)) return false;
  const { left, top, right, bottom } = value;
  if (typeof left !== "number" || typeof top !== "number" || typeof right !== "number" || typeof bottom !== "number") return false;
  if (![left, top, right, bottom].every((number) => Number.isFinite(number) && number >= 0 && number <= 1)) return false;
  return left <= right && top <= bottom;
}

function decodeVectors(value: unknown, expectedLength: number): Float32Array | null {
  if (!isPlainObject(value)) return null;
  if (value.encoding !== "base64-float32-le" || typeof value.data !== "string") return null;
  let binary: string;
  try {
    binary = atob(value.data);
  } catch {
    return null;
  }
  if (binary.length % 4 !== 0 || binary.length / 4 !== expectedLength) return null;
  const words = new Uint32Array(expectedLength);
  for (let index = 0; index < expectedLength; index += 1) {
    const code = binary.charCodeAt(index * 4)
      | (binary.charCodeAt(index * 4 + 1) << 8)
      | (binary.charCodeAt(index * 4 + 2) << 16)
      | (binary.charCodeAt(index * 4 + 3) << 24);
    words[index] = code >>> 0;
  }
  const view = new DataView(words.buffer);
  const out = new Float32Array(expectedLength);
  for (let index = 0; index < expectedLength; index += 1) {
    const coordinate = view.getFloat32(index * 4, true);
    if (typeof coordinate !== "number" || !Number.isFinite(coordinate)) return null;
    out[index] = coordinate;
  }
  return out;
}

type StorageAdapterLike = { normalizePath(path: string): string };

function fingerprintHex(name: string, value: string): string {
  if (!isFingerprint(value)) {
    throw new Error(`full-text knowledge base ${name} must be a SHA-256 fingerprint`);
  }
  return value.slice("sha256:".length);
}

function isFingerprint(value: unknown): value is string {
  return typeof value === "string" && /^sha256:[a-f0-9]{64}$/.test(value);
}

function isFingerprintArray(value: unknown, expectedLength: number): value is string[] {
  return Array.isArray(value)
    && value.length === expectedLength
    && value.every(isFingerprint);
}

function isOptionalFingerprintArray(value: unknown, expectedLength: number): value is string[] {
  return Array.isArray(value)
    && (value.length === 0 || value.length === expectedLength)
    && value.every(isFingerprint);
}

function isLogicalRelativePath(value: unknown): value is string {
  return typeof value === "string"
    && value.length > 0
    && !value.includes("\\")
    && !value.includes("\0")
    && !value.startsWith("/")
    && !/^[A-Za-z]:/.test(value)
    && value.split("/").every((segment) => segment.length > 0 && segment !== "." && segment !== "..");
}

function isLogicalPathArray(value: unknown): value is string[] {
  return Array.isArray(value)
    && value.length > 0
    && value.every(isLogicalRelativePath)
    && new Set(value).size === value.length
    && [...value].sort().every((path, index) => path === value[index]);
}

function isOptionalLogicalPathArray(value: unknown): value is string[] {
  // `Array.prototype.every` is vacuously true on an empty array, so this is
  // equivalent to the length === 0 short-circuit it replaces, while keeping
  // `value` narrowed to `string[]` for the rest of this expression.
  return Array.isArray(value)
    && value.every(isLogicalRelativePath)
    && new Set(value).size === value.length
    && [...value].sort().every((path, index) => path === value[index]);
}

function isIsoDate(value: unknown): value is string {
  if (typeof value !== "string") return false;
  const timestamp = Date.parse(value);
  return Number.isFinite(timestamp) && new Date(timestamp).toISOString() === value;
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function isPositiveInteger(value: unknown): value is number {
  return Number.isSafeInteger(value) && (value as number) > 0;
}

function isNonNegativeInteger(value: unknown): value is number {
  return Number.isSafeInteger(value) && (value as number) >= 0;
}

function isNonNegativeSafeInteger(value: unknown): value is number {
  return isNonNegativeInteger(value);
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const prototype: unknown = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}
