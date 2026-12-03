/**
 * Full-text knowledge base host ports.
 *
 * Core defines the contract and orchestration; hosts implement the pieces that
 * need their runtime: PDF full-text extraction (Obsidian built-in pdf.js in
 * the plugin host) and local embedding inference (transformers.js with
 * multilingual-e5-small q8). Neither port may leak host APIs into core.
 */

export interface PdfExtractionResult {
  /** Page texts in document order. Page 0 is the first page. */
  readonly pages: readonly string[];
  /**
   * Optional per-page typographic layout (line text + font size + vertical
   * position), used by fallback title extraction to select the title by font
   * structure instead of text heuristics. Pages align with `pages`; a page
   * without measurable fonts contributes an empty array. Absent entirely when
   * the host cannot provide geometry (plain-text hosts).
   */
  readonly layout?: readonly (readonly PdfLayoutLine[])[];
  /**
   * Optional document metadata title (`info.Title`), a machine-readable
   * authoritative title when the producer wrote one. May be empty or garbage
   * (paths, file names, arXiv stamps); core validates it before use.
   */
  readonly metadataTitle?: string;
}

/** One line of a page's typographic layout, in reading order. */
export interface PdfLayoutLine {
  /** Joined text of the line (same text as the corresponding line in `pages`). */
  readonly text: string;
  /** Maximum font size among the line's text items, in PDF points. */
  readonly fontSize: number;
  /**
   * Baseline distance from the page top as a fraction of the page height
   * (0 = top edge, 1 = bottom edge). Negative values mean the baseline is
   * above the page box (running heads in the top margin).
   */
  readonly topFraction: number;
}

export interface PdfExtractionOptions {
  signal?: AbortSignal;
  /**
   * Stop after this many leading pages. Indexing covers a paper's title and
   * abstract (ADR 0013), which live on the first page or two, so the pages
   * behind the bound are never opened — the saving is unparsed pages, not a
   * truncated result. Absent means the whole document.
   */
  maxPages?: number;
}

export interface PdfTextExtractor {
  /**
   * Stable engine identifier and output-contract version, mirroring
   * `DocumentParser.provenance`. It enters each chunk's identity and the
   * index reuse decision, so swapping the extraction engine — or changing
   * what an engine produces — rebuilds the index instead of silently mixing
   * text from two engines in one store.
   */
  readonly provenance: { readonly id: string; readonly version: string };
  /**
   * Extract full text from PDF bytes. Must resolve pages in document order and
   * never throw for extractable content — malformed pages degrade to empty
   * strings; hard I/O or runtime failures throw.
   */
  extractPdfText(bytes: Uint8Array, options?: PdfExtractionOptions): Promise<PdfExtractionResult>;
}

export interface EmbeddingOptions {
  signal?: AbortSignal;
}

export type EmbeddingPrefixPolicy = "e5" | "none";

export interface EmbeddingModel {
  /** Stable identifier of the loaded model (family + quantization), e.g. `multilingual-e5-small-q8`. */
  readonly modelId: string;
  /** Vector dimension of the model, e.g. 384. */
  readonly dimension: number;
  /**
   * Whether the caller must apply the e5 query/passage prefixes. e5-family
   * hosts expect them; remote OpenAI-compatible models embed plain text.
   */
  readonly prefixPolicy: EmbeddingPrefixPolicy;
  /**
   * True when `embed()` transmits texts to a remote endpoint outside the local
   * device (ADR 0008). Used by indexing orchestration to enforce the ADR 0004 §7
   * & ADR 0013 §0.5.0 boundary against sending unclassified PDF body prose.
   */
  readonly remote?: boolean;
  /**
   * Embed texts in batch order. The caller applies the prefix policy before
   * calling (see `applyEmbeddingPrefix`); the host treats input as final.
   */
  embed(texts: readonly string[], options?: EmbeddingOptions): Promise<readonly Float32Array[]>;
  /**
   * Optional release hook for engines that hold a session (the local
   * transformers.js pipeline). Hosts call it when they stop using the model;
   * the model is unusable afterwards and may be rebuilt from scratch.
   */
  dispose?(): Promise<void>;
}

/**
 * e5 family prefix policy. Core owns the policy so both sides always agree:
 * passages are embedded with `passage: ` at index time, queries with `query: `
 * at retrieval time.
 */
export const E5_QUERY_PREFIX = "query: ";
export const E5_PASSAGE_PREFIX = "passage: ";

export type EmbeddingTextKind = "query" | "passage";

export function applyEmbeddingPrefix(kind: EmbeddingTextKind, text: string): string {
  return kind === "query" ? `${E5_QUERY_PREFIX}${text}` : `${E5_PASSAGE_PREFIX}${text}`;
}

export function isRemoteEmbeddingModel(
  embedding: Pick<EmbeddingModel, "modelId" | "remote">,
): boolean {
  return embedding.remote === true || embedding.modelId.startsWith("remote:");
}
