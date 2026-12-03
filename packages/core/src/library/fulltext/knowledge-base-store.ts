/**
 * Full-text knowledge base bypass store (side catalog) — file-backed
 * implementation of `FullTextKnowledgeBaseStore`.
 *
 * The knowledge base never lives inside papers.json: it can be deleted and
 * rebuilt, and its paths are sharded by the same scope / identification
 * fingerprints that bind the personal library catalog. Concurrency follows
 * the interest-profile store pattern (expectedRevision CAS on the manifest,
 * with exact semantic replay idempotency), NOT the catalog's whole-document
 * replace: the manifest is the authoritative index, per-paper files are
 * derived, content-addressed data that may be rewritten idempotently.
 *
 * Design decisions:
 * - Manifest writes rotate a `.backup` before atomic promotion of the primary
 *   (commit-wins; the backup always holds the previous primary content).
 * - Model changes write to a model/dimension-specific paper directory first.
 *   Only a validated atomic manifest promotion exposes those new vectors;
 *   cancellation or a failed promotion leaves the old model's files intact.
 * - `removeAll` removes every file under `papers/` (recursively via
 *   `storage.list` when available, otherwise enumerated through the
 *   manifest's records) plus the manifest and its backup. `StorageAdapter`
 *   has no rmdir, so empty directories are removed best-effort with
 *   `storage.remove` and failures are tolerated; files are authoritative.
 * - Runtime-local serialization is per (StorageAdapter object, normalized path):
 *   manifest operations queue on the manifest path, per-paper operations on
 *   their own file path. Cross-path races (e.g. `savePaper` vs `removeAll`)
 *   are not serialized — host composition owns cross-path locking, matching
 *   the interest-profile store contract.
 */

import type { StorageAdapter, StorageEntry } from "../../core/adapters";
import type { OutputSettings } from "../../settings/types";
import { sha256Hex } from "../../utils/digest";
import type { EvidenceDerivation } from "./evidence-chunk";
import {
  FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION,
  createFullTextKnowledgeBasePaperPath,
  decodeFullTextKnowledgeBaseManifest,
  decodeFullTextPaperDocument,
  deriveFullTextKnowledgeBasePaths,
  serializeFullTextPaperDocument,
  type FullTextKnowledgeBaseManifest,
  type FullTextKnowledgeBasePaths,
  type FullTextKnowledgeBaseStore,
  type FullTextKnowledgeBaseStorePathsOptions,
  type FullTextPaperDocument,
  type FullTextPaperKnowledgeRecord,
} from "./knowledge-base";

export type FullTextKnowledgeBaseStoreErrorCode =
  | "invalid"
  | "stale"
  | "incompatible"
  | "corrupt-or-unreadable"
  | "atomic-write-unsupported"
  | "repair-failed"
  | "save-failed";

interface RevisionConflictFields {
  expectedRevision?: number | null;
  currentRevision?: number | null;
}

export class FullTextKnowledgeBaseStoreError extends Error {
  readonly expectedRevision?: number | null;
  readonly currentRevision?: number | null;

  constructor(
    message: string,
    readonly code: FullTextKnowledgeBaseStoreErrorCode,
    options: { cause?: unknown } & RevisionConflictFields = {},
  ) {
    super(message, { cause: options.cause });
    this.name = "FullTextKnowledgeBaseStoreError";
    this.expectedRevision = options.expectedRevision;
    this.currentRevision = options.currentRevision;
  }
}

type Decoder<T> = (value: unknown) => T | null;
type ReadResult<T> =
  | { kind: "missing" }
  | { kind: "valid"; document: T; raw: string }
  | { kind: "corrupt"; raw?: string; error?: unknown }
  | { kind: "incompatible"; schemaVersion: number; raw: string }
  | { kind: "unreadable"; error: unknown };

// Runtime-local serialization is guaranteed only for the same StorageAdapter object and
// normalized document path. Cross-adapter and multi-runtime locking belongs to host composition.
const documentQueues = new WeakMap<StorageAdapter, Map<string, Promise<void>>>();

export class FullTextKnowledgeBaseFileStore implements FullTextKnowledgeBaseStore {
  readonly paths: FullTextKnowledgeBasePaths;
  private readonly scopeFingerprint: string;
  private readonly identificationFingerprint: string;

  constructor(
    private readonly storage: StorageAdapter,
    output: OutputSettings,
    scopeFingerprint: string,
    identificationFingerprint: string,
    private readonly options: FullTextKnowledgeBaseStorePathsOptions = {},
  ) {
    validateBoundFingerprints(scopeFingerprint, identificationFingerprint);
    this.scopeFingerprint = scopeFingerprint;
    this.identificationFingerprint = identificationFingerprint;
    this.paths = deriveFullTextKnowledgeBasePaths(
      storage,
      output,
      scopeFingerprint,
      identificationFingerprint,
    );
  }

  loadManifest(): Promise<FullTextKnowledgeBaseManifest> {
    return enqueue(this.storage, this.paths.manifest.documentPath, async () => {
      const loaded = await this.loadDurableManifest();
      return clone(loaded?.document ?? this.emptyManifest());
    });
  }

  replaceManifest(
    next: FullTextKnowledgeBaseManifest,
    expectedRevision: number,
  ): Promise<FullTextKnowledgeBaseManifest> {
    const validated = decodeFullTextKnowledgeBaseManifest(next);
    if (!validated || !this.matchesBoundIdentity(validated)) {
      return Promise.reject(error("invalid",
        "cannot persist invalid or identity-mismatched full-text knowledge base manifest"));
    }
    if (!isNonNegativeSafeInteger(expectedRevision)) {
      return Promise.reject(error("invalid",
        "full-text knowledge base manifest expected revision must be a non-negative safe integer"));
    }
    return enqueue(this.storage, this.paths.manifest.documentPath, async () => {
      const loaded = await this.loadDurableManifest();
      const current = loaded?.document ?? this.emptyManifest();
      const candidate = clone(validated);
      candidate.revision = current.revision;

      // Check replay before CAS: an exact requested semantic state may be the result of a commit
      // whose success response was lost. Any changed stale state remains a conflict.
      if (loaded && semanticManifest(candidate) === semanticManifest(current)) {
        return clone(current);
      }
      if (expectedRevision !== current.revision) {
        throw stale(expectedRevision, current.revision);
      }
      const changesModel = loaded !== null && Object.keys(current.papers).length > 0
        && (candidate.modelId !== current.modelId || candidate.dimension !== current.dimension);
      if (changesModel) {
        if (candidate.paperStorage !== "model-scoped") {
          throw error("invalid", "model changes require separately staged paper files");
        }
        for (const record of Object.values(candidate.papers)) {
          if (record.modelId !== candidate.modelId || record.dimension !== candidate.dimension) {
            throw error("invalid", "cannot mix embedding models or dimensions in one index");
          }
          if (record.status !== "ready") continue;
          const staged = await this.readPaperForRecord(record.paperKey, record, candidate, true);
          if (staged.kind !== "valid" || staged.document.modelId !== candidate.modelId
            || staged.document.dimension !== candidate.dimension) {
            throw error("invalid", "new-model paper files must be staged before switching the index");
          }
        }
      }
      if (current.revision === Number.MAX_SAFE_INTEGER) {
        throw error("invalid", "full-text knowledge base manifest revision is exhausted");
      }
      candidate.revision = loaded === null ? 1 : current.revision + 1;
      candidate.updatedAt = latestTimestamp(this.validNow(), current);
      if (!decodeFullTextKnowledgeBaseManifest(candidate)) {
        throw error("invalid", "cannot persist invalid full-text knowledge base manifest");
      }
      await saveManifestDocument(this.storage, this.paths.manifest, candidate, loaded?.raw ?? null);
      if (!changesModel) {
        await this.cleanupCommittedPaperVersions(current, candidate);
      }
      return clone(candidate);
    });
  }

  async loadPaper(paperKey: string, selectedManifest?: FullTextKnowledgeBaseManifest): Promise<FullTextPaperDocument | null> {
    const manifest = selectedManifest ?? await this.loadManifest();
    const basePath = this.basePaperPath(paperKey, manifest);
    const record = manifest.papers[paperKey];
    const versionPath = record?.status === "ready" && record.textHash !== undefined
      ? this.versionedPaperPath(paperKey, record, paperRecordVersionHash(record))
      : null;
    return enqueue(this.storage, basePath, async () => {
      if (versionPath !== null) {
        const versioned = await readDocument(this.storage, versionPath, decodeFullTextPaperDocument);
        if (versioned.kind === "valid") return clonePaperDocument(versioned.document);
        if (versioned.kind === "incompatible") {
          throw error("incompatible",
            `incompatible full-text paper schema version ${versioned.schemaVersion}: ${versionPath}`);
        }
        if (versioned.kind !== "missing") {
          throw error("corrupt-or-unreadable",
            `corrupt or unreadable full-text paper document (rebuild by re-indexing the paper): ${versionPath}`,
            { cause: readCause(versioned) });
        }
      }
      const read = await readDocument(this.storage, basePath, decodeFullTextPaperDocument);
      if (read.kind === "missing") return null;
      if (read.kind === "incompatible") {
        throw error("incompatible",
          `incompatible full-text paper schema version ${read.schemaVersion}: ${basePath}`);
      }
      if (read.kind !== "valid") {
        // Paper files are derived data: the owner may re-index to rebuild them.
        throw error("corrupt-or-unreadable",
          `corrupt or unreadable full-text paper document (rebuild by re-indexing the paper): ${basePath}`,
          { cause: readCause(read) });
      }
      return clonePaperDocument(read.document);
    });
  }

  async loadStagedPaper(
    paperKey: string,
    selectedManifest: FullTextKnowledgeBaseManifest,
  ): Promise<FullTextPaperDocument | null> {
    const basePath = this.basePaperPath(paperKey, selectedManifest);
    const pointerPath = this.stagedPaperPointerPath(paperKey, selectedManifest);
    const staged = await enqueue(this.storage, basePath, async (): Promise<FullTextPaperDocument | null | undefined> => {
      const pointer = await readDocument(this.storage, pointerPath, decodeStagedPaperPointer);
      if (pointer.kind !== "valid") return undefined;
      const versionPath = this.versionedPaperPath(paperKey, selectedManifest, pointer.document.versionHash);
      const read = await readDocument(this.storage, versionPath, decodeFullTextPaperDocument);
      if (read.kind === "valid") return clonePaperDocument(read.document);
      if (read.kind === "incompatible") {
        throw error("incompatible",
          `incompatible full-text paper schema version ${read.schemaVersion}: ${versionPath}`);
      }
      return undefined;
    });
    if (staged !== undefined) return staged;
    return this.loadPaper(paperKey, selectedManifest);
  }

  async savePaper(document: FullTextPaperDocument): Promise<void> {
    // decodeFullTextPaperDocument reads the persisted JSON form (vectors as
    // base64), so validate the exact serialized bytes we are about to write.
    const serialized = serializeFullTextPaperDocument(document);
    if (!decodeFullTextPaperDocument(JSON.parse(serialized))) {
      return Promise.reject(error("invalid", "cannot persist invalid full-text paper document"));
    }
    const manifest = await this.loadManifest();
    const stageModel = manifest.paperStorage === "model-scoped"
      || (Object.keys(manifest.papers).length > 0
        && (manifest.modelId !== document.modelId || manifest.dimension !== document.dimension));
    const basePath = stageModel
      ? this.modelPaperPath(document.paperKey, document)
      : createFullTextKnowledgeBasePaperPath(this.storage, this.paths, document.paperKey);
    const committed = manifest.papers[document.paperKey];
    const updatesCommittedReadyPaper = committed !== undefined
      && committed.status === "ready"
      && committed.modelId === document.modelId
      && committed.dimension === document.dimension;
    return enqueue(this.storage, basePath, async () => {
      requireAtomic(this.storage);
      const existingBase = await readDocument(this.storage, basePath, decodeFullTextPaperDocument);
      if (existingBase.kind === "incompatible") {
        throw error("incompatible",
          `refusing to overwrite incompatible full-text paper schema version ${existingBase.schemaVersion}: ${basePath}`);
      }
      if (updatesCommittedReadyPaper) {
        // Never overwrite the live paper file referenced by the committed
        // manifest before replaceManifest() CAS commits (ADR 0013). Stage the
        // updated document under an immutable binding-version path instead.
        const versionHash = paperDocumentVersionHash(document);
        const versionPath = this.versionedPaperPath(document.paperKey, document, versionHash);
        const existingVersion = await readDocument(this.storage, versionPath, decodeFullTextPaperDocument);
        if (existingVersion.kind === "incompatible") {
          throw error("incompatible",
            `refusing to overwrite incompatible full-text paper schema version ${existingVersion.schemaVersion}: ${versionPath}`);
        }
        const pointerPath = this.stagedPaperPointerPath(document.paperKey, document);
        try {
          await ensureDirDeep(this.storage, versionPath.slice(0, versionPath.lastIndexOf("/")));
          await this.storage.writeTextAtomic!(versionPath, serialized);
          await ensureDirDeep(this.storage, pointerPath.slice(0, pointerPath.lastIndexOf("/")));
          await this.storage.writeTextAtomic!(pointerPath, `${JSON.stringify({ versionHash })}\n`);
        } catch (caught) {
          throw error("save-failed", `failed to save full-text paper document: ${versionPath}`, { cause: caught });
        }
        return;
      }
      try {
        await ensureDirDeep(this.storage, basePath.slice(0, basePath.lastIndexOf("/")));
        // Derived, content-addressed data: idempotent rewrite, no backup needed.
        await this.storage.writeTextAtomic!(basePath, serialized);
      } catch (caught) {
        throw error("save-failed", `failed to save full-text paper document: ${basePath}`, { cause: caught });
      }
    });
  }

  async removePaper(paperKey: string): Promise<void> {
    const manifest = await this.loadManifest();
    const basePath = this.basePaperPath(paperKey, manifest);
    const record = manifest.papers[paperKey];
    const pointerPath = manifest.modelId && manifest.dimension > 0
      ? this.stagedPaperPointerPath(paperKey, manifest)
      : null;
    const versionDir = manifest.modelId && manifest.dimension > 0
      ? this.versionedPaperDirectory(paperKey, manifest)
      : null;
    const recordVersionPath = record?.status === "ready" && record.textHash !== undefined
      ? this.versionedPaperPath(paperKey, record, paperRecordVersionHash(record))
      : null;
    return enqueue(this.storage, basePath, async () => {
      const filesToDelete = new Set<string>([basePath]);
      if (pointerPath) filesToDelete.add(pointerPath);
      if (recordVersionPath) filesToDelete.add(recordVersionPath);
      if (versionDir && this.storage.list && await this.storage.exists(versionDir)) {
        for (const entry of await this.storage.list(versionDir)) {
          if (entry.type === "file") filesToDelete.add(entry.path);
        }
      }
      for (const path of filesToDelete) {
        if (!(await this.storage.exists(path))) continue;
        try {
          await this.storage.remove(path);
        } catch (caught) {
          throw error("save-failed", `failed to remove full-text paper document: ${path}`, { cause: caught });
        }
      }
      if (versionDir) {
        await this.storage.remove(versionDir).catch(() => undefined);
      }
    });
  }

  /** Delete the whole knowledge base for this scope/identification (rebuild path). */
  removeAll(): Promise<void> {
    // Serialize with manifest operations so a concurrent replaceManifest cannot
    // resurrect a manifest under a concurrent removeAll.
    return enqueue(this.storage, this.paths.manifest.documentPath, async () => {
      await this.removePapersDirectory();
      for (const path of [this.paths.manifest.documentPath, this.paths.manifest.backupPath]) {
        if (!(await this.storage.exists(path))) continue;
        try {
          await this.storage.remove(path);
        } catch (caught) {
          throw error("save-failed", `failed to remove full-text knowledge base manifest: ${path}`,
            { cause: caught });
        }
      }
    });
  }

  private basePaperPath(paperKey: string, manifest: FullTextKnowledgeBaseManifest): string {
    return manifest.paperStorage === "model-scoped"
      ? this.modelPaperPath(paperKey, manifest)
      : createFullTextKnowledgeBasePaperPath(this.storage, this.paths, paperKey);
  }

  private modelPaperPath(paperKey: string, model: { modelId: string; dimension: number }): string {
    const namespace = modelNamespace(model);
    return this.storage.normalizePath(`${this.paths.papersDirectory}/models/${namespace}/${sha256Hex(paperKey)}.json`);
  }

  private versionedPaperDirectory(paperKey: string, model: { modelId: string; dimension: number }): string {
    const namespace = modelNamespace(model);
    return this.storage.normalizePath(`${this.paths.papersDirectory}/versions/${namespace}/${sha256Hex(paperKey)}`);
  }

  private versionedPaperPath(
    paperKey: string,
    model: { modelId: string; dimension: number },
    versionHash: string,
  ): string {
    return this.storage.normalizePath(`${this.versionedPaperDirectory(paperKey, model)}/${versionHash}.json`);
  }

  private stagedPaperPointerPath(paperKey: string, model: { modelId: string; dimension: number }): string {
    const namespace = modelNamespace(model);
    return this.storage.normalizePath(`${this.paths.papersDirectory}/staged/${namespace}/${sha256Hex(paperKey)}.json`);
  }

  private async readPaperForRecord(
    paperKey: string,
    record: FullTextPaperKnowledgeRecord,
    manifest: FullTextKnowledgeBaseManifest,
    forceModelScoped = false,
  ): Promise<ReadResult<FullTextPaperDocument>> {
    if (record.status === "ready" && record.textHash !== undefined) {
      const versionPath = this.versionedPaperPath(paperKey, record, paperRecordVersionHash(record));
      const versioned = await readDocument(this.storage, versionPath, decodeFullTextPaperDocument);
      if (versioned.kind !== "missing") return versioned;
    }
    const basePath = forceModelScoped
      ? this.modelPaperPath(paperKey, manifest)
      : this.basePaperPath(paperKey, manifest);
    return readDocument(this.storage, basePath, decodeFullTextPaperDocument);
  }

  /**
   * Best-effort cleanup after same-model manifest CAS succeeds: removes staged
   * pointers and superseded version files no longer referenced by either the
   * committed manifest or the rotated backup manifest.
   */
  private async cleanupCommittedPaperVersions(
    previous: FullTextKnowledgeBaseManifest,
    committed: FullTextKnowledgeBaseManifest,
  ): Promise<void> {
    if (!committed.modelId || committed.dimension <= 0) return;
    const keys = new Set<string>([
      ...Object.keys(previous.papers),
      ...Object.keys(committed.papers),
    ]);
    for (const paperKey of keys) {
      try {
        const pointerPath = this.stagedPaperPointerPath(paperKey, committed);
        if (await this.storage.exists(pointerPath)) {
          await this.storage.remove(pointerPath).catch(() => undefined);
        }
        const committedRecord = committed.papers[paperKey];
        if (!committedRecord || committedRecord.status !== "ready" || committedRecord.textHash === undefined) {
          continue;
        }
        const committedHash = paperRecordVersionHash(committedRecord);
        const keep = new Set<string>([committedHash]);
        const previousRecord = previous.papers[paperKey];
        let previousUsesVersioned = false;
        if (
          previousRecord?.status === "ready"
          && previousRecord.textHash !== undefined
          && previousRecord.modelId === committed.modelId
          && previousRecord.dimension === committed.dimension
        ) {
          const previousHash = paperRecordVersionHash(previousRecord);
          keep.add(previousHash);
          previousUsesVersioned = await this.storage.exists(
            this.versionedPaperPath(paperKey, committed, previousHash),
          );
        }
        const committedVersionPath = this.versionedPaperPath(paperKey, committed, committedHash);
        const committedUsesVersioned = await this.storage.exists(committedVersionPath);
        if (this.storage.list) {
          const versionDir = this.versionedPaperDirectory(paperKey, committed);
          if (await this.storage.exists(versionDir)) {
            for (const entry of await this.storage.list(versionDir)) {
              if (entry.type !== "file") continue;
              const name = entry.path.split("/").at(-1) ?? "";
              const stem = name.endsWith(".json") ? name.slice(0, -5) : "";
              if (!keep.has(stem)) {
                await this.storage.remove(entry.path).catch(() => undefined);
              }
            }
          }
        }
        // Only remove a superseded base file when neither the committed
        // manifest nor the rotated backup manifest depends on it.
        const previousNeedsBase = previousRecord?.status === "ready"
          && previousRecord.modelId === committed.modelId
          && previousRecord.dimension === committed.dimension
          && !previousUsesVersioned;
        if (committedUsesVersioned && !previousNeedsBase) {
          const basePath = this.basePaperPath(paperKey, committed);
          if (await this.storage.exists(basePath)) {
            await this.storage.remove(basePath).catch(() => undefined);
          }
        }
      } catch {
        // Post-commit cleanup is best-effort and must never fail a committed CAS.
      }
    }
  }

  private loadDurableManifest(): Promise<{ document: FullTextKnowledgeBaseManifest; raw: string } | null> {
    return loadDurableManifest({
      storage: this.storage,
      paths: this.paths.manifest,
      scopeFingerprint: this.scopeFingerprint,
      identificationFingerprint: this.identificationFingerprint,
      onWarning: this.options.onWarning,
    });
  }

  private emptyManifest(): FullTextKnowledgeBaseManifest {
    // In-memory empty state (never persisted): modelId/dimension are filled by
    // the first replaceManifest call; updatedAt is decided by the clock.
    return {
      schemaVersion: FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION,
      revision: 0,
      scopeFingerprint: this.scopeFingerprint,
      identificationFingerprint: this.identificationFingerprint,
      modelId: "",
      dimension: 0,
      updatedAt: this.validNow().toISOString(),
      papers: {},
    };
  }

  private validNow(): Date {
    const now = this.options.now?.() ?? new Date();
    if (!(now instanceof Date) || !Number.isFinite(now.getTime())) {
      throw error("invalid", "full-text knowledge base clock returned an invalid date");
    }
    return now;
  }

  private matchesBoundIdentity(document: FullTextKnowledgeBaseManifest): boolean {
    return document.scopeFingerprint === this.scopeFingerprint
      && document.identificationFingerprint === this.identificationFingerprint;
  }

  private async removePapersDirectory(): Promise<void> {
    if (!(await this.storage.exists(this.paths.papersDirectory))) return;
    if (this.storage.list) {
      for (const entry of await this.storage.list(this.paths.papersDirectory)) {
        await this.removeEntry(entry);
      }
    } else {
      // No listing support: enumerate paper files through the manifest records.
      try {
        const manifest = await this.loadDurableManifest();
        if (manifest) {
          for (const [paperKey, record] of Object.entries(manifest.document.papers)) {
            const paths = [this.basePaperPath(paperKey, manifest.document)];
            if (manifest.document.modelId && manifest.document.dimension > 0) {
              paths.push(this.stagedPaperPointerPath(paperKey, manifest.document));
            }
            if (record.status === "ready" && record.textHash !== undefined) {
              paths.push(this.versionedPaperPath(paperKey, record, paperRecordVersionHash(record)));
            }
            for (const path of paths) {
              if (await this.storage.exists(path)) {
                await this.removePaperFile(path);
              }
            }
          }
        }
      } catch {
        // Unreadable manifest without list support: nothing else enumerable;
        // the manifest files themselves are still removed by removeAll.
      }
    }
    // Best-effort empty-directory cleanup: StorageAdapter has no rmdir, and hosts may
    // refuse to remove directories (non-empty or rooted); files are authoritative.
    await this.storage.remove(this.paths.papersDirectory).catch(() => undefined);
    await this.storage.remove(this.paths.manifest.directory).catch(() => undefined);
  }

  private async removeEntry(entry: StorageEntry): Promise<void> {
    if (entry.type === "folder") {
      if (this.storage.list) {
        for (const nested of await this.storage.list(entry.path)) {
          await this.removeEntry(nested);
        }
      }
      await this.storage.remove(entry.path).catch(() => undefined);
      return;
    }
    await this.removePaperFile(entry.path);
  }

  private async removePaperFile(path: string): Promise<void> {
    try {
      await this.storage.remove(path);
    } catch (caught) {
      throw error("save-failed", `failed to remove full-text paper document: ${path}`, { cause: caught });
    }
  }
}

async function loadDurableManifest(input: {
  storage: StorageAdapter;
  paths: FullTextKnowledgeBasePaths["manifest"];
  scopeFingerprint: string;
  identificationFingerprint: string;
  onWarning?: (message: string, error?: unknown) => void;
}): Promise<{ document: FullTextKnowledgeBaseManifest; raw: string } | null> {
  const primary = await readDocument(input.storage, input.paths.documentPath, decodeFullTextKnowledgeBaseManifest);
  if (primary.kind === "valid") {
    if (!compatible(primary.document, input)) {
      throw error("incompatible",
        `incompatible full-text knowledge base manifest: ${input.paths.documentPath}`);
    }
    return { document: primary.document, raw: primary.raw };
  }
  if (primary.kind === "incompatible") {
    throw error("incompatible",
      `incompatible full-text knowledge base manifest schema version ${primary.schemaVersion}: ${input.paths.documentPath}`);
  }
  const backup = await readDocument(input.storage, input.paths.backupPath, decodeFullTextKnowledgeBaseManifest);
  if (backup.kind === "incompatible") {
    throw error("incompatible",
      `incompatible full-text knowledge base manifest backup schema version ${backup.schemaVersion}: ${input.paths.backupPath}`);
  }
  if (backup.kind === "valid") {
    if (!compatible(backup.document, input)) {
      throw error("incompatible",
        `incompatible full-text knowledge base manifest backup: ${input.paths.backupPath}`);
    }
    input.onWarning?.(
      `full-text knowledge base manifest recovered from backup: ${input.paths.backupPath}`,
      readCause(primary),
    );
    await repairPrimary(input.storage, input.paths, backup.raw);
    return { document: backup.document, raw: backup.raw };
  }
  if (primary.kind === "missing" && backup.kind === "missing") return null;
  throw error("corrupt-or-unreadable",
    `corrupt or unreadable full-text knowledge base manifest: ${input.paths.documentPath}`,
    { cause: readCause(backup) ?? readCause(primary) });
}

async function readDocument<T>(storage: StorageAdapter, path: string, decoder: Decoder<T>): Promise<ReadResult<T>> {
  try {
    if (!(await storage.exists(path))) return { kind: "missing" };
  } catch (caught) {
    return { kind: "unreadable", error: caught };
  }
  let raw: string;
  try {
    raw = await storage.readText(path);
  } catch (caught) {
    return { kind: "unreadable", error: caught };
  }
  try {
    const parsed: unknown = JSON.parse(raw);
    if (isPlainObject(parsed)
      && typeof parsed.schemaVersion === "number"
      && parsed.schemaVersion > FULLTEXT_KNOWLEDGE_BASE_SCHEMA_VERSION) {
      return { kind: "incompatible", schemaVersion: parsed.schemaVersion, raw };
    }
    const document = decoder(parsed);
    return document ? { kind: "valid", document, raw } : { kind: "corrupt", raw };
  } catch (caught) {
    return { kind: "corrupt", error: caught };
  }
}

async function repairPrimary(
  storage: StorageAdapter,
  paths: FullTextKnowledgeBasePaths["manifest"],
  raw: string,
): Promise<void> {
  requireAtomic(storage);
  try {
    await ensureDirDeep(storage, paths.directory);
    await storage.writeTextAtomic!(paths.documentPath, canonicalRaw(raw));
  } catch (caught) {
    throw error("repair-failed", `failed to repair full-text knowledge base manifest: ${paths.documentPath}`,
      { cause: caught });
  }
}

async function saveManifestDocument(
  storage: StorageAdapter,
  paths: FullTextKnowledgeBasePaths["manifest"],
  document: FullTextKnowledgeBaseManifest,
  priorPrimaryRaw: string | null,
): Promise<void> {
  requireAtomic(storage);
  const content = `${JSON.stringify(document, null, 2)}\n`;
  try {
    await ensureDirDeep(storage, paths.directory);
    await storage.writeTextAtomic!(
      paths.backupPath,
      priorPrimaryRaw === null ? content : canonicalRaw(priorPrimaryRaw),
    );
    // Atomic promotion is commit-wins. Never blindly overwrite a possibly committed primary.
    await storage.writeTextAtomic!(paths.documentPath, content);
  } catch (caught) {
    throw error("save-failed", `failed to save full-text knowledge base manifest: ${paths.documentPath}`,
      { cause: caught });
  }
}

function requireAtomic(storage: StorageAdapter): void {
  if (!storage.writeTextAtomic) {
    throw error("atomic-write-unsupported",
      "full-text knowledge base storage does not support atomic writes");
  }
}

function enqueue<T>(storage: StorageAdapter, normalizedPath: string, operation: () => Promise<T>): Promise<T> {
  let queues = documentQueues.get(storage);
  if (!queues) {
    queues = new Map();
    documentQueues.set(storage, queues);
  }
  const previous = queues.get(normalizedPath) ?? Promise.resolve();
  const next = previous.catch(() => undefined).then(operation);
  const tail = next.then(() => undefined, () => undefined);
  queues.set(normalizedPath, tail);
  void tail.finally(() => {
    if (queues?.get(normalizedPath) === tail) queues.delete(normalizedPath);
  });
  return next;
}

function validateBoundFingerprints(scope: string, identification: string): void {
  fingerprintHex("scopeFingerprint", scope);
  fingerprintHex("identificationFingerprint", identification);
}

function fingerprintHex(name: string, value: string): string {
  const match = /^sha256:([a-f0-9]{64})$/.exec(value);
  if (!match) throw error("invalid", `full-text knowledge base ${name} must be a SHA-256 fingerprint`);
  return match[1]!;
}

function latestTimestamp(now: Date, current: FullTextKnowledgeBaseManifest): string {
  return new Date(Math.max(now.getTime(), Date.parse(current.updatedAt))).toISOString();
}

interface Fingerprinted { scopeFingerprint: string; identificationFingerprint: string }

function compatible(document: Fingerprinted, input: Fingerprinted): boolean {
  return document.scopeFingerprint === input.scopeFingerprint
    && document.identificationFingerprint === input.identificationFingerprint;
}

/** Canonical semantic snapshot: revision and updatedAt are store-owned, not content. */
function semanticManifest(document: FullTextKnowledgeBaseManifest): string {
  const { revision: _revision, updatedAt: _updatedAt, ...semantic } = document;
  return canonicalJson(semantic);
}

/** Key-sorted canonical JSON so record insertion order never breaks idempotency. */
function canonicalJson(value: unknown): string {
  if (Array.isArray(value)) {
    return `[${value.map(canonicalJson).join(",")}]`;
  }
  if (typeof value === "object" && value !== null) {
    const entries = Object.keys(value)
      .sort()
      .map((key) => `${JSON.stringify(key)}:${canonicalJson((value as Record<string, unknown>)[key])}`);
    return `{${entries.join(",")}}`;
  }
  return JSON.stringify(value);
}

function stale(expectedRevision: number | null, currentRevision: number | null): Error {
  return error(
    "stale",
    `stale full-text knowledge base manifest revision: expected ${String(expectedRevision)}, current ${String(currentRevision)}`,
    { expectedRevision, currentRevision },
  );
}

function error(
  code: FullTextKnowledgeBaseStoreErrorCode,
  message: string,
  options: { cause?: unknown } & RevisionConflictFields = {},
): FullTextKnowledgeBaseStoreError {
  return new FullTextKnowledgeBaseStoreError(message, code, options);
}

function readCause<T>(result: ReadResult<T>): unknown {
  return result.kind === "corrupt" || result.kind === "unreadable" ? result.error : undefined;
}

function canonicalRaw(raw: string): string {
  return `${JSON.stringify(JSON.parse(raw), null, 2)}\n`;
}

function isNonNegativeSafeInteger(value: unknown): value is number {
  return Number.isSafeInteger(value) && (value as number) >= 0;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function clone(value: FullTextKnowledgeBaseManifest): FullTextKnowledgeBaseManifest {
  return JSON.parse(JSON.stringify(value)) as FullTextKnowledgeBaseManifest;
}

function clonePaperDocument(document: FullTextPaperDocument): FullTextPaperDocument {
  return {
    schemaVersion: document.schemaVersion,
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
    derivation: document.derivation === undefined ? undefined : {
      parser: { ...document.derivation.parser },
      chunkerVersion: document.derivation.chunkerVersion,
      embeddingInputVersion: document.derivation.embeddingInputVersion,
    },
    chunks: document.chunks.map((chunk) => ({ ...chunk })),
    vectors: new Float32Array(document.vectors),
    updatedAt: document.updatedAt,
  };
}

async function ensureDirDeep(storage: StorageAdapter, dir: string): Promise<void> {
  const parts = storage.normalizePath(dir).split("/").filter(Boolean);
  let current = "";
  for (const part of parts) {
    current = current ? `${current}/${part}` : part;
    if (!(await storage.exists(current))) await storage.mkdir(current);
  }
}

function modelNamespace(model: { modelId: string; dimension: number }): string {
  return sha256Hex(JSON.stringify([model.modelId, model.dimension]));
}

interface PaperBindingHashInput {
  paperKey: string;
  modelId: string;
  dimension: number;
  textHash: string;
  contentHash?: string;
  title?: string;
  abstract?: string;
  titleVersion?: number;
  filePaths: readonly string[];
  observationFingerprints: readonly string[];
  derivation?: EvidenceDerivation;
  chunkCount: number;
  updatedAt: string;
}

function paperBindingVersionHash(source: PaperBindingHashInput): string {
  const derivation = source.derivation === undefined
    ? null
    : {
      parser: { id: source.derivation.parser.id, version: source.derivation.parser.version },
      chunkerVersion: source.derivation.chunkerVersion,
      embeddingInputVersion: source.derivation.embeddingInputVersion,
    };
  return sha256Hex(JSON.stringify({
    paperKey: source.paperKey,
    modelId: source.modelId,
    dimension: source.dimension,
    textHash: source.textHash,
    contentHash: source.contentHash ?? null,
    title: source.title ?? null,
    abstract: source.abstract ?? null,
    titleVersion: source.titleVersion ?? null,
    filePaths: source.filePaths,
    observationFingerprints: source.observationFingerprints,
    derivation,
    chunkCount: source.chunkCount,
    updatedAt: source.updatedAt,
  }));
}

function paperDocumentVersionHash(document: FullTextPaperDocument): string {
  return paperBindingVersionHash({
    paperKey: document.paperKey,
    modelId: document.modelId,
    dimension: document.dimension,
    textHash: document.textHash,
    contentHash: document.contentHash,
    title: document.title,
    abstract: document.abstract,
    titleVersion: document.titleVersion,
    filePaths: document.filePaths,
    observationFingerprints: document.observationFingerprints,
    derivation: document.derivation,
    chunkCount: document.chunks.length,
    updatedAt: document.updatedAt,
  });
}

function paperRecordVersionHash(record: FullTextPaperKnowledgeRecord): string {
  return paperBindingVersionHash({
    paperKey: record.paperKey,
    modelId: record.modelId,
    dimension: record.dimension,
    textHash: record.textHash ?? "",
    contentHash: record.contentHash,
    title: record.title,
    abstract: record.abstract,
    titleVersion: record.titleVersion,
    filePaths: record.filePaths,
    observationFingerprints: record.observationFingerprints,
    derivation: record.derivation,
    chunkCount: record.chunkCount,
    updatedAt: record.updatedAt,
  });
}

function decodeStagedPaperPointer(value: unknown): { versionHash: string } | null {
  if (!isPlainObject(value)) return null;
  if (typeof value.versionHash !== "string" || !/^[a-f0-9]{64}$/.test(value.versionHash)) {
    return null;
  }
  return { versionHash: value.versionHash };
}
