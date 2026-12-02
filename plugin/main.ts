import { Notice, Plugin, loadPdfJs, normalizePath } from "obsidian";
import type {
  LibraryInventory,
  PersonalLibraryCatalog,
  PersonalLibraryDirectionProposal,
  PersonalLibraryDirectionTextPatch,
  PersonalLibraryReviewedDirectionDraft,
  PipelineResult,
  PluginSettings,
  RunState,
  FullTextIndexRunSummary,
  FullTextLegacyMigrationLease,
  FullTextGenerationMaintenanceReport,
  KnowledgeBaseChunkHit,
  ProposalAcceptanceReceipt,
  Topic,
  AcceptProposedTopicsResult,
  LibraryDirectionPreview,
  LibraryPreviewPaper,
} from "@arxiv-daily/core";
import type { OpenedScopedLibrarySource } from "@arxiv-daily/node-runtime/scoped-library-source";
import { ArxivDailySettingTab } from "./src/settings/tab";
import { migrateLegacyRunState } from "./src/services/legacy-run-state";
import {
  createAutomaticEmailOutcomeNotifier,
  createUnsupportedAutomaticEmailNotifier,
  testEmailResultMessage,
} from "./src/services/email-delivery";
import { settingsAndStateFromPersistedData } from "./src/settings/load";
import { sanitizeDetailSelection, validateSchedulerConfig } from "@arxiv-daily/core";
import { Logger, throwIfCancelled, RunCancelledError, isCancellationError } from "@arxiv-daily/core";
import { createStorageStateStore, type StateStore } from "@arxiv-daily/core";
import { RunHistoryStore } from "@arxiv-daily/core";
import { DAILY_RUN_LOCK_KEY, RunLock } from "@arxiv-daily/core";
import {
ArxivLibraryMetadataResolver,
createPdfLibraryFileIdentifier,
createPersonalLibraryIdentificationFingerprint,
createPersonalLibraryScopeFingerprint,
OperationRegistry,
PersonalLibraryCatalogStore,
PersonalLibraryDirectionProposalStore,
buildChatCompletionsUrl,
createPersonalLibraryCatalogInputFingerprint,
type DirectionProposalProgress,
proposeClusteredPersonalLibraryDirections,
proposeNewPapersPersonalLibraryDirections,
PersonalLibraryDirectionProposerError,
listUnaccountedLibraryPapers,
shouldNudgeLibraryChange,
type FullTextKnowledgeBaseManifest,
previewPersonalLibraryDirection,
PERSONAL_LIBRARY_SIMILARITY_QUANTILE,
mergePersonalLibraryDirectionCandidates,
movePersonalLibraryDirectionCandidate,
removePersonalLibraryDirectionCandidate,
renamePersonalLibraryProposedTopic,
acceptProposedTopics,
matchingProposalAcceptance,
topicNameKey,
updatePersonalLibraryDirectionCandidate,
selectPersonalLibraryDirectionPapers,
reconcilePersonalLibraryCatalog,
detectPersonalLibraryFolderChange,
RunCancellationService,
normalizeArxivId,
FullTextKnowledgeBaseFileStore,
FullTextGenerationIndexStore,
indexPersonalLibraryFullText as indexFullTextKnowledgeBase,
searchFullTextKnowledgeBase as searchFullTextKnowledgeBaseCore,
preflightFullTextGenerationSynchronization,
synchronizeFullTextGenerationIndex,
sha256Hex,
type OperationHandle,
type OperationKind,
} from "@arxiv-daily/core";
import { SchedulerService } from "@arxiv-daily/core";
import { StatusBarController, withBusyGuard } from "./src/services/status-bar";
import { NoopProgressReporter, type ProgressReporter } from "@arxiv-daily/core";
import { chooseModal } from "./src/services/modal";
import {
  openPersonalLibraryInterestProfileModal,
  type InterestProfileReviewController,
  type InterestProfileReviewOptions,
} from "./src/library/interest-profile-modal";
import { LlmClient } from "@arxiv-daily/core";
import { ArxivFetcher } from "@arxiv-daily/core";
import { AtomMetadataCache, HtmlCache } from "@arxiv-daily/core";
import {
  cleanupSourceCache,
  PaperContentFetcher,
} from "@arxiv-daily/core";
import { MarkdownWriter } from "@arxiv-daily/core";
import { ArxivPipeline } from "@arxiv-daily/core";
import { ManualFetchService } from "@arxiv-daily/core";
import { registerCommands } from "./src/commands";
import { todayInTz, formatDate } from "@arxiv-daily/core";
import { PaperIndexStore } from "@arxiv-daily/core";
import {
  DailyFilterCheckpointStore,
  DailySummaryCheckpointStore,
  FilterDecisionRecordStore,
} from "@arxiv-daily/core";
import { PdfService } from "@arxiv-daily/core";
import { ProjectNotesService } from "@arxiv-daily/core";
import { RecentDatesCache } from "@arxiv-daily/core";
import { arxivCategories } from "@arxiv-daily/core";
import type { HostAdapters, HttpClient } from "@arxiv-daily/core";
import {
  deliverDailyEmailIfEnabled,
  resolveResendApiKey,
  sendSettingsTestEmail,
  requestSettingsEmailVerification,
  supportsAutomaticEmailDelivery,
} from "@arxiv-daily/core";
import { registerDashboardView } from "./src/dashboard/view";
import {
  buildObsidianHostAdapters,
  ObsidianLibraryDirectoryPicker,
  ObsidianPdfTextExtractor,
  createTransformersEmbeddingModel,
  describeRuntimeProbe,
  inspectTransformersEnv,
  openObsidianLibrarySource,
} from "./src/hosts/obsidian";
import {
  createRemoteEmbeddingModel,
  LOCAL_EMBEDDING_DIMENSION,
  LOCAL_EMBEDDING_MODEL_ID,
  remoteEmbeddingModelId,
  validateEmbeddingConfig,
  type EmbeddingModel,
} from "@arxiv-daily/core";
import {
  describeDiagnosticsError,
  type EmbeddingDiagnostics,
  type FullTextRuntimeDiagnostics,
  type LibraryDiagnostics,
  type PdfJsDiagnostics,
  type PdfJsSmokeDiagnostics,
} from "./src/services/fulltext-runtime-diagnostics";
import {
  authorizeLibraryConnection,
  type LibraryAuthorizationScope,
  buildLibraryInventoryPreview,
  createLibraryConnection,
  decodeLibraryConnection,
  libraryAuthorizationDisclosure,
  libraryConnectionStatus,
  revokeLibraryConnection,
  type LibraryAuthorizationDisclosure,
  type LibraryConnectionStatus,
  type LibraryInventoryPreview,
  type PersistedLibraryConnection,
} from "./src/library/connection";
import { projectLibraryFullTextMatches } from "./src/library/fulltext-results";
import { confirmLibraryAuthorization } from "./src/library/modal";
import {
  SettingsChangeService,
  type PreparedOutputStores,
} from "./src/settings/change-service";
import {
  openLibraryPdfAtPage,
  resolveLibraryPdfOpenTarget,
} from "./src/library/pdf-opener";
import { LibraryIndexStatusStore } from "./src/library/index-status";
import type {
  ModelPreparationProgress,
  TransformersEmbeddingModelOptions,
} from "./src/hosts/obsidian/embedding-model";
import type { FullTextIndexLibraryContext } from "./src/library/index-completion";
import { buildLibraryChangeNudgeFragment } from "./src/library/change-nudge";
import { decodeProposalAcceptanceReceipts } from "./src/library/proposal-acceptance-state";

const LIBRARY_MODEL_PREPARATION_REQUIRED = "The embedding model changed. Retry preparation to rebuild this library safely.";
const LIBRARY_SEARCH_PREPARATION_REQUIRED = "The search index is not ready. Retry preparation to finish rebuilding it.";
const LIBRARY_INDEX_READ_FAILED = "Could not read the library index. Retry preparation to repair it.";
const LIBRARY_EMBEDDING_CONFIG_INCOMPLETE = "Remote embedding settings are incomplete. Finish the embedding configuration to use the library index.";
const LIBRARY_PREPARATION_FAILED = "Library preparation failed. Retry preparation to repair or rebuild the index; see logs for details.";

interface PersistedData {
  settings: PluginSettings;
  runState?: RunState;
  libraryConnection?: PersistedLibraryConnection;
  libraryProposalAcceptances?: unknown;
}

export interface PersonalLibraryReviewLoadError {
  kind: "catalog" | "proposal" | "profile";
  code: string;
  message: string;
}

/** One line for the status bar, for the command-palette path that has no modal. */
function describeProposalProgress(progress: DirectionProposalProgress): string {
  if (progress.phase === "reading") return "reading the index";
  if (progress.phase === "grouping") return "grouping papers";
  return "organizing topics and directions";
}

/** An error the review page can recognize and phrase for the researcher. */
class CodedError extends Error {
  constructor(readonly code: string, message: string) {
    super(message);
    this.name = "CodedError";
  }
}

/** What a direction scan reads: the whole library, or only papers no scan accounted for. */
export type PersonalLibraryDirectionScope = "full" | "new-papers";

export interface GeneratedPersonalLibraryDirections {
  outcome: "generated";
  proposal: PersonalLibraryDirectionProposal;
  /** What actually ran; "full" even when "new-papers" was asked for and fell back. */
  scope: PersonalLibraryDirectionScope;
  /** True when "new-papers" had no proposal or topics to compare against and the full scan ran instead. */
  fellBackToFull: boolean;
}

/** Every library paper was already accounted for: no model call, nothing saved. */
export interface NothingNewForPersonalLibraryDirections {
  outcome: "nothing-new";
}

export type PersonalLibraryDirectionGeneration =
  GeneratedPersonalLibraryDirections | NothingNewForPersonalLibraryDirections;

/** One indexed paper the catalog has no record of, named by the index. */
export interface PersonalLibraryIndexedPaper {
  paperKey: string;
  title: string;
}

export interface PersonalLibraryProfileSnapshot {
  catalog: PersonalLibraryCatalog | null;
  /** Fallback-indexed papers, empty when every indexed paper is in the catalog. */
  indexedPapers: PersonalLibraryIndexedPaper[];
  proposal: PersonalLibraryDirectionProposal | null;
  /**
   * Library papers that no scan has accounted for (ADR 0015 section 3), newest
   * first. Empty when there is no proposal to be out of date against, or when
   * the count could not be made.
   */
  newPaperKeys: string[];
  authorization: LibraryConnectionStatus;
  catalogLoadError: PersonalLibraryReviewLoadError | null;
  proposalLoadError: PersonalLibraryReviewLoadError | null;
  /**
   * Names of topics already in `settings.arxiv.topics`. The review page uses
   * this to mark proposed topics that a prior accept already added, since the
   * proposal is kept around for the rest to be accepted later and would
   * otherwise look identical whether or not it was accepted already.
   */
  settingsTopicNames: string[];
  settingsTopics?: Topic[];
  arxivCategories?: string[];
  proposalAcceptance?: ProposalAcceptanceReceipt | null;
  acceptanceLoadError?: string | null;
}

class SettingsOperationRegistry extends OperationRegistry {
  private outputTransitionActive = false;
  private closedReason: string | null = null;

  /**
   * Terminal: after the plugin is unloaded nothing may start. A late caller (an
   * in-flight scheduler tick, a dashboard continuation) gets an already-aborted
   * handle, so it unwinds through its normal cancellation path instead of
   * running work for an instance nothing will ever unload again.
   */
  close(reason: string): void {
    this.closedReason = reason;
  }

  override begin(
    kind: OperationKind,
    label: string,
    key?: string,
  ): OperationHandle {
    if (this.closedReason !== null) {
      const controller = new AbortController();
      controller.abort(this.closedReason);
      return { id: `${kind}:closed`, signal: controller.signal, finish: () => undefined };
    }
    if (this.outputTransitionActive) {
      throw new Error(
        "Cannot start an operation while output directories are changing",
      );
    }
    return super.begin(kind, label, key);
  }

  beginOutputTransition(): () => void {
    return this.beginExclusiveTransition("Output directories cannot change while operations are active");
  }

  beginFullTextMaintenanceTransition(): () => void {
    return this.beginExclusiveTransition("Full-text generation maintenance cannot start while operations are active");
  }

  private beginExclusiveTransition(message: string): () => void {
    if (this.outputTransitionActive || this.snapshot().length > 0) {
      throw new Error(message);
    }
    this.outputTransitionActive = true;
    let released = false;
    return () => {
      if (released) return;
      released = true;
      this.outputTransitionActive = false;
    };
  }
}

let lastCacheCleanupDate: string | null = null;

function cacheCleanupDateKey(now: Date, timezone: string): string {
  return formatDate(todayInTz(now, timezone));
}

export function shouldRunCacheCleanup(
  lastCleanupDate: string | null | undefined,
  now: Date,
  timezone: string,
): boolean {
  return lastCleanupDate !== cacheCleanupDateKey(now, timezone);
}

export function resolvePluginDir(
  manifestDir: string | undefined,
  configDir: string,
  pluginId: string,
): string {
  return manifestDir ?? `${configDir}/plugins/${pluginId}`;
}

export default class ArxivDailyPlugin extends Plugin {
  declare settings: PluginSettings;
  logger!: Logger;
  stateStore!: StateStore;
  runHistoryStore!: RunHistoryStore;
  scheduler!: SchedulerService;
  settingsChanges!: SettingsChangeService;
  private settingsTab?: ArxivDailySettingTab;
  recentDates!: RecentDatesCache;
  manualFetch!: { fetchAndSummarize: ManualFetchService["fetchAndSummarize"] };
  progress!: ProgressReporter;
  readonly operations = new SettingsOperationRegistry();
  private runLock = new RunLock(() => this.host.storage.acquireLock?.(DAILY_RUN_LOCK_KEY));
  private runCancellation = new RunCancellationService(this.operations);
  private unloading = false;
  private unsubscribeOperations?: () => void;
  private legacyRunState: RunState = {};
  /** Legacy data.json run state whose migration failed; written back until it is migrated. */
  private pendingLegacyRunState: RunState = {};
  private scheduleIntentRevision = 0;
  private scheduleIntentQueue: Promise<void> = Promise.resolve();
  private host!: HostAdapters;
  private libraryConnection?: PersistedLibraryConnection;
  /**
   * Full-text indexing as the settings page can see it. Public because the
   * Library row subscribes to it: the run reports here, the row renders it, and
   * neither has to know whether the other exists.
   */
  readonly libraryIndexStatus = new LibraryIndexStatusStore();
  private librarySource?: OpenedScopedLibrarySource;
  private libraryDirectoryPicker = new ObsidianLibraryDirectoryPicker();
  private openLibrarySource: (selectedRoot: string) => Promise<OpenedScopedLibrarySource>
    = openObsidianLibrarySource;
  private libraryInventoryController?: AbortController;
  private libraryCatalog: PersonalLibraryCatalog | null = null;
  private libraryCatalogLoadError: PersonalLibraryReviewLoadError | null = null;
  /**
   * Catalog shape behind the most recently finished full-text index run, for
   * the completion notice to explain a zero-paper (or zero-arXiv-paper)
   * result. Set only on a successful run; read by commands.ts/settings tab
   * right after `indexPersonalLibraryFullText` resolves.
   */
  private lastFullTextIndexLibraryContext?: FullTextIndexLibraryContext;
  /**
   * Papers the index holds that the catalog cannot name: files the scan could
   * not identify. The review page needs them to know there is anything to
   * propose from, and to show a title instead of a bare content hash.
   */
  private libraryIndexedPapers: PersonalLibraryIndexedPaper[] = [];
  private libraryMutationQueue: Promise<void> = Promise.resolve();
  private librarySelectionRevision = 0;
  private libraryConnectionRevision = 0;
  private libraryOutputRevision = 0;
  /**
   * Bumped by every change that supersedes an in-flight library operation: a
   * new folder, a revoked authorization, a changed model endpoint, a reloaded
   * catalog or review document, changed output paths. `authorizeLibraryProcessing`
   * captures it before showing the disclosure and refuses the confirmation if it
   * moved underneath.
   *
   * It used to double as the gate for the library-profile daily discovery path,
   * which is why every mutation announced itself as "discovery unavailable".
   * That gate went with the profile document (ADR 0012 / ADR 0014); the
   * supersession guard is the only remaining reader, so there is nothing to
   * restore on rollback — the counter only ever moves forward.
   */
  private libraryMutationRevision = 0;
  private libraryProposal: PersonalLibraryDirectionProposal | null = null;
  private libraryNewPaperKeys: string[] = [];
  private libraryProposalAcceptances: ProposalAcceptanceReceipt[] = [];
  private libraryProposalAcceptanceRaw: unknown;
  private libraryProposalAcceptanceLoadError: string | null = null;
  private libraryProposalLoadError: PersonalLibraryReviewLoadError | null = null;
  /**
   * One local embedding model per plugin instance. The first embed downloads
   * and loads the ~130 MB ONNX pipeline and reuses the session; building a new
   * model for every search, index run or diagnostic repeated that load and
   * leaked the old sessions. Released on unload and when settings leave the
   * local mode (ADR 0008).
   */
  private localEmbeddingModelInstance?: EmbeddingModel;
  /** Per-run preparation progress for the shared local model; index runs set it. */
  private localEmbeddingProgress?: (progress: ModelPreparationProgress) => void;
  /** Removes the operations subscription installed by `disposeLocalEmbeddingModelWhenIdle`. */
  private unsubscribeLocalEmbeddingDisposal?: () => void;

  getHttpClient(): HttpClient {
    if (!this.host) throw new Error("Obsidian host adapters are not initialized");
    return this.host.http;
  }

  async onload() {
    const settingsWarnings = await this.loadSettingsAndState();
    this.logger = new Logger(
      this.settings.advanced.logLevel,
      (message, timeoutMs) => new Notice(message, timeoutMs),
      this.settings.arxiv.timezone,
    );
    this.refreshSensitiveValues();
    for (const warning of settingsWarnings) {
      this.logger.warn(`settings: ${warning}`);
    }
    this.host = buildObsidianHostAdapters({
      app: this.app,
      getSettings: () => this.settings,
      persistSettings: () =>
        this.enqueueLibraryMutation(() => this.persistSettings()),
      changeSettingValue: (key, value) =>
        this.settingsChanges.changeValue(key, value),
    });
    if (!this.host.storage.writeTextAtomic) {
      throw new Error("Obsidian storage does not support atomic personal library catalog writes");
    }
    if (this.libraryConnection) {
      await this.reloadPersonalLibraryCatalog().catch((error) => {
        this.libraryCatalog = null;
        this.libraryCatalogLoadError = this.safeProfileLoadError("catalog", error);
        this.logger.error("personal library catalog load failed", error);
        new Notice(`arXiv Daily: personal library catalog could not be loaded: ${error instanceof Error ? error.message : String(error)}`, 10_000);
      });
      await this.reloadPersonalLibraryProfileDocuments();
      // So a settings page opened before anything else happens can already say
      // when the library was last indexed.
      await this.refreshLibraryIndexTrace();
    }
    this.recentDates = new RecentDatesCache({
      getSettings: () => this.settings,
      buildFetcher: () => this.buildArxivFetcher(),
      markupParser: this.host.markupParser,
      logger: this.logger,
    });

    this.stateStore = createStorageStateStore(
      this.host.storage,
      this.settings.output,
      this.logger,
    );
    this.runHistoryStore = RunHistoryStore.fromStorage(
      this.host.storage,
      this.settings.output,
      this.logger,
    );
    await this.stateStore.load();
    const runStateDamage = this.stateStore.damage();
    if (runStateDamage) {
      this.logger.error(`run state is damaged: ${runStateDamage.path} (${runStateDamage.reason})`);
      new Notice(
        'arXiv Daily: run-state.json is damaged, so the run history looks empty and new runs will fail. Run "Clear arXiv Daily run state" to reset it; the damaged file is kept.',
        15_000,
      );
    }
    this.pendingLegacyRunState = await migrateLegacyRunState(
      this.stateStore,
      this.legacyRunState,
      (message) => this.logger.warn(`settings: ${message}`),
    );

    // Obsidian's disable is synchronous and does not cancel this still-running
    // onload(): disabling the plugin while an earlier await above was pending
    // leaves this a stale instance that nothing will ever call onunload() on
    // again. Registering the status bar, dashboard view, commands, ribbon icon
    // or scheduler below on its behalf would leak (an orphaned status bar item,
    // a running scheduler timer) or collide with the next enabled instance's own
    // registration (e.g. "Attempting to register an existing view type").
    if (this.unloading) return;

    try {
      this.progress = new StatusBarController(
        this.addStatusBarItem(),
        this.stateStore,
        { initiallyEnabled: this.settings.schedule.enabled },
      );
    } catch (e) {
      this.logger.warn("status bar unavailable, using noop", e);
      this.progress = new NoopProgressReporter();
    }
    this.host.progress = this.progress;
    let cancelNoticeShown = false;
    this.unsubscribeOperations = this.operations.subscribe((active) => {
      if (this.unloading || !(this.progress instanceof StatusBarController)) return;
      if (active.length > 0 && active.every((operation) => operation.cancellationRequested)) {
        this.progress.setTask("Cancelling active tasks", `${active.length} unwinding`);
        cancelNoticeShown = true;
        return;
      }
      // Cancelled library, PDF and detail-summary tasks end without a word on
      // the bar (they skip their failure text when cancelled), so once they
      // have all unwound nothing else would take the notice down. A task
      // started meanwhile writes its own text over it.
      if (cancelNoticeShown && active.length === 0) {
        this.progress.setIdle(latestCompletedDate(this.stateStore));
      }
      cancelNoticeShown = false;
    });
    await this.buildMarkdownWriter().cleanupTemporaryFiles().catch((e) =>
      this.logger.warn("markdown temp cleanup failed", e),
    );

    // Same guard as above: this await is another point where a mid-flight disable
    // could have landed, and everything from here on (scheduler, settings tab,
    // dashboard view, commands, ribbon icon) is a registration or a running timer
    // that must not be created for a stale, already-unloaded instance.
    if (this.unloading) return;

    this.scheduler = new SchedulerService({
      getSettings: () => this.settings,
      store: this.stateStore,
      lock: this.runLock,
      logger: this.logger,
      runForDate: async (date, signal, options) => {
        if (this.unloading) throwIfCancelled(abortedSignal("plugin unloaded"));
        return await this.buildPipeline().runForDate(date, signal, options);
      },
      // Idle ticks must not replace the progress of a library task or detail
      // summary that currently owns the status bar.
      progress: withBusyGuard(this.progress, () => this.operations.snapshot().length > 0),
      cancellation: this.runCancellation,
      recentDates: this.recentDates,
      runHistory: this.runHistoryStore,
      dailyPathForDate: (date) => this.buildMarkdownWriter().dailyPath(date),
      dailyExists: (date) => this.buildMarkdownWriter().dailyExists(date),
      onDailyCompleted: (date, result) => this.deliverCompletedDigest(date, result),
    });
    this.settingsChanges = new SettingsChangeService({
      settings: this.settings,
      persistSettings: (candidate) =>
        this.enqueueLibraryMutation(() => this.persistSettings(candidate)),
      prepareOutputStores: (candidate) => this.prepareOutputStores(candidate),
      installOutputStores: (prepared) => this.installOutputStores(prepared),
      hasActiveOutputWork: () => this.hasActiveOutputWork(),
      beginOutputTransition: () => this.beginOutputTransition(),
      reportPostCommitError: (action, error) =>
        this.logger.error(`settings: failed to ${action} after persistence`, error),
      setLoggerLevel: (level) => this.logger.setLevel(level),
      setLoggerTimezone: (timezone) => this.logger.setTimezone(timezone),
      restartScheduler: () => this.restartScheduler(),
      setScheduleEnabled: (enabled) => this.applyScheduleEnabledRuntime(enabled),
      refreshSensitiveValues: () => this.refreshSensitiveValues(),
      prepareCandidateChange: (previous, candidate, changedKeys) => {
        let rollback: (() => void) | undefined;
        if (changedKeys.includes("llm.baseUrl")) {
          const previousEndpoint = this.effectiveLlmEndpoint(previous.llm.baseUrl);
          const nextEndpoint = this.effectiveLlmEndpoint(candidate.llm.baseUrl);
          if (previousEndpoint !== nextEndpoint) {
            this.beginLibraryMutation();
            this.cancelPersonalLibraryDirectionGeneration("model endpoint changed");
          }
        }
        this.prepareEmbeddingBackendChange(candidate, changedKeys);
        return rollback;
      },
    });

    // Wrap in an object that rebuilds dependencies on every call so settings
    // changes (model, key, paths) always take effect without needing to reload.
    this.manualFetch = {
      fetchAndSummarize: async (raw: string, date: string) => {
        const id = normalizeArxivId(raw);
        const key = id ?? raw.trim();
        if (this.operations.find("detail-summary", key)) {
          return { kind: "error", reason: `detail summary already active for ${key}` };
        }
        const operation = this.operations.begin("detail-summary", `Detail summary: ${key}`, key);
        try {
          return await this.buildManualFetch().fetchAndSummarize(raw, date, operation.signal);
        } finally {
          operation.finish();
        }
      },
    };
    this.cleanupCachesIfDue();

    this.settingsTab = new ArxivDailySettingTab(this.app, this);
    this.addSettingTab(this.settingsTab);
    registerDashboardView(this);
    registerCommands(this);
    if (this.settings.schedule.enabled) {
      this.scheduler.start();
      this.scheduler
        .tickTodayScheduled()
        .catch((e) =>
          this.logger.error("scheduler initial tickTodayScheduled failed", e),
        );
    }
  }

  onunload() {
    this.unloading = true;
    this.settingsTab?.hide();
    this.scheduler?.stop();
    this.operations.close("plugin unloaded");
    this.operations.cancelAll("plugin unloaded");
    this.libraryInventoryController?.abort("plugin unloaded");
    // Cancellation precedes disposal: the run unwinds and no longer uses the
    // session by the time it is released.
    this.unsubscribeLocalEmbeddingDisposal?.();
    this.unsubscribeLocalEmbeddingDisposal = undefined;
    void this.disposeLocalEmbeddingModel();
    this.unsubscribeOperations?.();
    this.unsubscribeOperations = undefined;
    if (this.progress instanceof StatusBarController) this.progress.dispose();
  }

  isUnloading(): boolean {
    return this.unloading;
  }

  async saveSettings(): Promise<void> {
    if (this.settingsChanges) {
      await this.settingsChanges.persistCurrent();
      return;
    }
    Object.assign(
      this.settings.detailSelection,
      sanitizeDetailSelection(this.settings.detailSelection),
    );
    this.refreshSensitiveValues();
    await this.enqueueLibraryMutation(() => this.persistSettings());
  }

  getLibraryConnectionStatus(): LibraryConnectionStatus {
    return libraryConnectionStatus(
      this.libraryConnection,
      this.libraryAuthorizationScope(),
    );
  }

  /**
   * The scope a grant would cover. `embeddingMode` may name a mode that is not
   * applied yet, so consent for switching to remote embedding can be disclosed
   * and decided before anything changes (ADR 0008).
   */
  getLibraryAuthorizationDisclosure(
    options?: { embeddingMode?: "local" | "remote" },
  ): LibraryAuthorizationDisclosure | null {
    if (!this.libraryConnection) return null;
    return libraryAuthorizationDisclosure(
      this.libraryConnection,
      this.libraryAuthorizationScope(options?.embeddingMode),
    );
  }

  /** Authorization scope: the LLM endpoint plus the embedding endpoint when remote embedding is enabled. */
  private libraryAuthorizationScope(
    embeddingMode: "local" | "remote" = this.settings.embedding.mode,
  ): LibraryAuthorizationScope {
    return {
      llmBaseUrl: this.settings.llm.baseUrl,
      ...(embeddingMode === "remote" && this.settings.embedding.baseUrl.trim()
        ? { embeddingEndpoint: { baseUrl: this.settings.embedding.baseUrl } }
        : {}),
    };
  }

  async selectLibraryRoot(): Promise<"selected" | "cancelled" | "unsupported"> {
    const revision = ++this.librarySelectionRevision;
    const selection = await this.libraryDirectoryPicker.select();
    if (selection.kind !== "selected") return selection.kind;
    const source = await this.openLibrarySource(selection.path);
    if (revision !== this.librarySelectionRevision) return "cancelled";
    const mutationRevision = this.beginLibraryMutation();
    this.cancelPersonalLibraryOperations("library folder changed");
    return await this.enqueueLibraryMutation(async () => {
      if (revision !== this.librarySelectionRevision) return "cancelled" as const;
      const previousConnection = this.libraryConnection;
      const previousSource = this.librarySource;
      const previousCatalog = this.libraryCatalog;
      const previousProposal = this.libraryProposal;
      const previousProposalError = this.libraryProposalLoadError;
      const previousConnectionRevision = this.libraryConnectionRevision;
      this.libraryInventoryController?.abort("library folder changed");
      this.libraryConnectionRevision += 1;
      this.libraryConnection = createLibraryConnection(source.canonicalRoot, source.rootIdentity);
      this.librarySource = source;
      this.resetPersonalLibraryProfileState();
      this.refreshSensitiveValues();
      try {
        await this.persistSettings();
      } catch (error) {
        this.libraryConnection = previousConnection;
        this.librarySource = previousSource;
        this.libraryCatalog = previousCatalog;
        this.libraryProposal = previousProposal;
        this.libraryProposalLoadError = previousProposalError;
        this.libraryConnectionRevision = previousConnectionRevision;
        this.refreshSensitiveValues();
        throw error;
      }
      await this.reloadPersonalLibraryCatalog(mutationRevision).catch((error) => {
        this.libraryCatalog = null;
        this.libraryCatalogLoadError = this.safeProfileLoadError("catalog", error);
        this.logger.error?.("personal library catalog load failed after folder selection", error);
      });
      await this.reloadPersonalLibraryProfileDocuments(mutationRevision);
      // A new folder has its own knowledge base, so the previous folder's "last
      // indexed" sentence must not survive the switch.
      await this.refreshLibraryIndexTrace();
      return "selected" as const;
    });
  }

  async authorizeLibraryProcessing(expectedFingerprint?: string): Promise<void> {
    const connection = this.libraryConnection;
    if (!connection) throw new Error("Choose a personal library first");
    const connectionRevision = this.libraryConnectionRevision;
    const outputRevision = this.libraryOutputRevision;
    const mutationRevision = this.libraryMutationRevision;
    const endpoint = this.effectiveLlmEndpoint(this.settings.llm.baseUrl);
    const disclosure = libraryAuthorizationDisclosure(connection, this.libraryAuthorizationScope());
    if (expectedFingerprint
      && disclosure.authorizationFingerprint !== expectedFingerprint) {
      throw new Error("Library authorization terms changed; review them again");
    }
    await this.enqueueLibraryMutation(async () => {
      if (this.libraryConnection !== connection
        || this.libraryConnectionRevision !== connectionRevision
        || this.libraryOutputRevision !== outputRevision
        || this.libraryMutationRevision !== mutationRevision
        || this.effectiveLlmEndpoint(this.settings.llm.baseUrl) !== endpoint) {
        throw new Error("Library authorization was superseded by a newer library change");
      }
      const authorized = authorizeLibraryConnection(connection, this.libraryAuthorizationScope());
      this.libraryConnection = authorized;
      try {
        await this.persistSettings();
      } catch (error) {
        if (this.libraryConnection === authorized) this.libraryConnection = connection;
        throw error;
      }
    });
  }

  async revokeLibraryProcessing(): Promise<void> {
    const previous = this.libraryConnection;
    if (!previous) return;
    const revoked = revokeLibraryConnection(previous);
    this.beginLibraryMutation();
    this.cancelPersonalLibraryDirectionGeneration("library processing authorization revoked");
    // Remote full-text indexing sends titles and abstracts to the embedding
    // endpoint, so revocation must stop that run synchronously too (ADR 0008);
    // local indexing is offline and keeps its own lifecycle.
    if (this.settings.embedding.mode === "remote") {
      this.cancelPersonalLibraryFullTextIndexing("library processing authorization revoked");
    }
    // Consent becomes ineffective synchronously at invocation, before waiting for
    // an earlier library mutation to finish.
    this.libraryConnection = revoked;
    await this.enqueueLibraryMutation(async () => {
      this.cancelPersonalLibraryDirectionGeneration("library processing authorization revoked");
      if (this.libraryConnection !== revoked) return;
      try {
        await this.persistSettings();
      } catch (error) {
        if (this.libraryConnection === revoked) {
          this.libraryConnection = previous;
        }
        throw error;
      }
    });
  }

  async previewLibraryInventory(signal?: AbortSignal): Promise<LibraryInventoryPreview> {
    const connection = this.libraryConnection;
    if (!connection) throw new Error("Choose a personal library first");
    this.libraryInventoryController?.abort("superseded by a new preview");
    const controller = new AbortController();
    this.libraryInventoryController = controller;
    const onAbort = () => controller.abort(signal?.reason);
    signal?.addEventListener("abort", onAbort, { once: true });
    if (signal?.aborted) onAbort();
    try {
      controller.signal.throwIfAborted();
      const source = this.librarySource
        ?? await this.openLibrarySource(connection.selectedRoot);
      controller.signal.throwIfAborted();
      if (
        source.canonicalRoot !== connection.selectedRoot
        || source.rootIdentity !== connection.rootIdentity
      ) {
        throw new Error("Library folder identity changed; choose it again");
      }
      if (this.libraryConnection !== connection) {
        throw new Error("Library connection changed while building the preview");
      }
      this.librarySource = source;
      const inventory: LibraryInventory = await source.inventory({
        signal: controller.signal,
      });
      controller.signal.throwIfAborted();
      if (this.libraryConnection !== connection) {
        throw new Error("Library connection changed while building the preview");
      }
      return buildLibraryInventoryPreview(
        inventory,
        connection.eligibleExtensions,
      );
    } finally {
      signal?.removeEventListener("abort", onAbort);
      if (this.libraryInventoryController === controller) {
        this.libraryInventoryController = undefined;
      }
    }
  }

  getPersonalLibraryCatalog(): PersonalLibraryCatalog | null {
    return this.libraryCatalog
      ? structuredClone(this.libraryCatalog)
      : null;
  }

  openPersonalLibraryDirectionReview(options?: InterestProfileReviewOptions): void {
    openPersonalLibraryInterestProfileModal(this.app, this.personalLibraryReviewController(), options);
  }

  private personalLibraryReviewController(): InterestProfileReviewController {
    return {
      snapshot: () => this.getPersonalLibraryProfileSnapshot(),
      reload: async () => {
        await this.reloadPersonalLibraryCatalog().catch((error) => {
          this.libraryCatalog = null;
          this.libraryCatalogLoadError = this.safeProfileLoadError("catalog", error);
          this.logger.error("personal library catalog reload failed", error);
        });
        // A library of unidentified files has an empty catalog, so without this
        // the review page would believe there is nothing to propose from.
        await this.refreshLibraryIndexTrace();
        return this.reloadPersonalLibraryProfileDocuments();
      },
      // Scans the folder and rebuilds the catalog in one step — a superset of
      // a disk reload, so it never leaves the review modal needing a second
      // "reload from disk" action even if the in-memory catalog was stale or
      // never loaded this session.
      scan: async () => {
        await this.scanPersonalLibrary();
        return this.reloadPersonalLibraryProfileDocuments();
      },
      authorize: () => this.confirmPersonalLibraryDirectionAuthorization(),
      logError: (action, error) => this.logger.error(`library review: ${action} failed`, error),
      generate: (onProgress, signal, options) => this.generatePersonalLibraryDirections(onProgress, signal, options),
      updateProposal: (input) => this.updatePersonalLibraryProposalCandidate(input),
      discardProposal: (candidateId) => this.removePersonalLibraryProposalCandidate(candidateId),
      renameTopic: (input) => this.renamePersonalLibraryProposedTopic(input),
      moveDirection: (input) => this.movePersonalLibraryProposalCandidate(input),
      acceptTopics: (topicIds, candidateIds) => this.acceptPersonalLibraryProposedTopics(topicIds, candidateIds),
      previewDirection: (input) => this.previewPersonalLibraryDirection(input),
      openPaper: (paperKey) => this.openPersonalLibraryReviewPaper(paperKey),
    };
  }

  /**
   * Where one generation's progress goes. The status bar serves the
   * command-palette path; a caller that passed its own reporter has a surface
   * of its own and covers the bar with it, so writing both left two
   * differently-worded counters on screen for the same run.
   */
  proposalProgressReporter(
    caller?: (progress: DirectionProposalProgress) => void,
    operationId?: string,
  ): (progress: DirectionProposalProgress) => void {
    return (progress) => {
      if (!caller) {
        const active = this.operations?.snapshot() ?? [];
        const ownsBar = operationId
          ? active.length === 1 && active[0]?.id === operationId
          : active.length === 0 || (
            active.length === 1 && active[0]?.kind === "personal-library-direction-generation"
          );
        if (ownsBar) {
          this.progress?.setTask("Generating personal library directions", describeProposalProgress(progress));
        }
      }
      caller?.(progress);
    };
  }

  /**
   * Disclose what generating directions would send, and record the grant if
   * the researcher agrees. The scope is the live one — with local embedding
   * that is the chat endpoint and titles-and-abstracts depth, which the
   * remote-embedding consent flow in settings never asks about, leaving this
   * as the only path to the grant that generation requires.
   */
  async confirmPersonalLibraryDirectionAuthorization(): Promise<boolean> {
    const disclosure = this.getLibraryAuthorizationDisclosure();
    if (!disclosure) return false;
    if (!await confirmLibraryAuthorization(this.app, disclosure)) return false;
    try {
      await this.authorizeLibraryProcessing(disclosure.authorizationFingerprint);
    } catch (error) {
      // These two are the guards around the grant, and they are the difference
      // between "review it again" and "something is wrong"; the review page can
      // only tell them apart if they arrive carrying a code.
      const message = error instanceof Error ? error.message : "";
      if (message.includes("terms changed")) throw new CodedError("authorization-terms-changed", message);
      if (message.includes("superseded")) throw new CodedError("authorization-superseded", message);
      throw error;
    }
    const status = this.getLibraryConnectionStatus();
    if (status.kind !== "authorized") {
      // The grant was written but reading it back does not say authorized: the
      // fingerprint the status recomputes disagrees with the one just stored.
      throw new CodedError(
        "authorization-not-recorded",
        `authorization stored but the connection reads back as ${status.kind}`,
      );
    }
    return true;
  }

  /** Renames one proposed topic before its tag is derived (ADR 0014 §1). */
  async renamePersonalLibraryProposedTopic(input: {
    topicId: string;
    suggestedName: string;
  }): Promise<PersonalLibraryProfileSnapshot> {
    const candidateIds = this.libraryProposal?.topics.find(({ id }) => id === input.topicId)?.directions.map(({ id }) => id) ?? [];
    this.assertProposalCandidatesUnprocessed(candidateIds);
    return this.mutatePersonalLibraryProposal((proposal) => {
      this.assertProposalCandidatesUnprocessed(candidateIds, proposal);
      return renamePersonalLibraryProposedTopic({ proposal, topicId: input.topicId, suggestedName: input.suggestedName });
    });
  }

  /**
   * Accepts kept proposed topics into `settings.topics` and persists settings.
   * The proposal is left alone: it stays the durable record of what was
   * proposed, and the researcher can accept the rest later.
   */
  async acceptPersonalLibraryProposedTopics(
    topicIds: readonly string[],
    candidateIds?: readonly string[],
  ): Promise<PersonalLibraryProfileSnapshot> {
    const proposal = this.libraryProposal;
    if (!proposal) throw new Error("Generate a direction proposal first");
    if (topicIds.length === 0) throw new Error("Select at least one proposed topic to accept");
    const connection = this.libraryConnection;
    const connectionRevision = this.libraryConnectionRevision;
    const outputRevision = this.libraryOutputRevision;
    const proposalRevision = proposal.revision;
    const assertCurrent = () => {
      if (this.libraryProposalAcceptanceLoadError) {
        throw new CodedError("acceptance-unavailable", "Library review state could not be loaded. Restore it and reload before accepting directions.");
      }
      if (this.libraryProposal !== proposal || proposal.revision !== proposalRevision
        || this.libraryConnection !== connection || this.libraryConnectionRevision !== connectionRevision
        || this.libraryOutputRevision !== outputRevision) {
        throw new CodedError("conflict", "The proposal or library changed. Refresh the review before accepting.");
      }
    };
    let accepted: AcceptProposedTopicsResult | undefined;
    // Lock order is settings transaction → library storage queue. Calculation
    // happens inside the transaction, after any earlier acceptance committed.
    await this.settingsChanges.changeComputed((current) => {
      assertCurrent();
      const selected = candidateIds === undefined ? null : new Set(candidateIds);
      const kept = topicIds.map((id) => {
        const topic = proposal.topics.find((item) => item.id === id);
        if (!topic) throw new CodedError("not-found", "The proposed topic no longer exists.");
        return { ...topic, directions: selected ? topic.directions.filter(({ id }) => selected.has(id)) : topic.directions };
      }).filter(({ directions }) => directions.length > 0);
      if (kept.length === 0) throw new CodedError("invalid-input", "Select at least one proposed direction to accept");
      accepted = acceptProposedTopics({
        proposalId: proposal.proposalId, scopeFingerprint: proposal.scopeFingerprint,
        topics: kept, existingTopics: current.arxiv.topics,
        acceptance: this.currentProposalAcceptance(proposal),
      });
      const receipts = [
        ...(this.libraryProposalAcceptances ?? []).filter((item) => item.scopeFingerprint !== proposal.scopeFingerprint),
        accepted.acceptance,
      ].sort((left, right) => left.scopeFingerprint.localeCompare(right.scopeFingerprint));
      const receiptChanged = JSON.stringify(receipts) !== JSON.stringify(this.libraryProposalAcceptances ?? []);
      return {
        changes: [{ key: "arxiv.topics", value: accepted.topics }],
        forcePersist: receiptChanged,
        persist: (candidate) => this.enqueueLibraryMutation(async () => {
          assertCurrent();
          await this.persistSettings(candidate, receipts);
          // This reflects the durable write even if a later view refresh fails.
          this.libraryProposalAcceptances = receipts;
        }),
      };
    });
    if (!accepted) throw new Error("Proposal acceptance did not produce a result");
    if (accepted.addedDirectionCount === 0) {
      new Notice("The selected directions have already been applied to research settings.");
      return this.getPersonalLibraryProfileSnapshot();
    }
    let refreshFailed = false;
    try {
      await this.settingsTab?.refreshAfterTopicChanges();
    } catch (error) {
      refreshFailed = true;
      this.logger.error("settings: accepted directions were saved but the view could not refresh", error);
    }
    const newTopics = accepted.addedTopicCount > 0
      ? ` Created ${accepted.addedTopicCount} ${accepted.addedTopicCount === 1 ? "topic" : "topics"}.` : "";
    new Notice(`Added ${accepted.addedDirectionCount} ${accepted.addedDirectionCount === 1 ? "direction" : "directions"} to research settings.${newTopics}${refreshFailed ? " Reopen settings to refresh the list." : ""}`);
    return this.getPersonalLibraryProfileSnapshot();
  }

  private currentProposalAcceptance(proposal = this.libraryProposal): ProposalAcceptanceReceipt | null {
    if (!proposal) return null;
    return matchingProposalAcceptance(proposal,
      (this.libraryProposalAcceptances ?? []).find((item) => item.scopeFingerprint === proposal.scopeFingerprint));
  }

  async reloadPersonalLibraryCatalog(
    mutationRevision?: number,
  ): Promise<PersonalLibraryCatalog | null> {
    // A caller that already began the mutation passes its revision so one
    // logical change bumps the supersession counter exactly once.
    if (mutationRevision === undefined) this.beginLibraryMutation();
    const connection = this.libraryConnection;
    if (!connection) {
      this.libraryCatalog = null;
      this.libraryCatalogLoadError = null;
      return null;
    }
    const revision = this.libraryConnectionRevision;
    const { scopeFingerprint, identificationFingerprint } = this.libraryFingerprints(connection);
    const catalog = await this.buildPersonalLibraryCatalogStore().load(
      scopeFingerprint,
      identificationFingerprint,
    );
    this.assertLibraryConnectionCurrent(connection, revision);
    this.libraryCatalog = catalog;
    this.libraryCatalogLoadError = null;
    return structuredClone(catalog);
  }

  /**
   * Recount the library papers no scan has accounted for (ADR 0015 section 3).
   *
   * Local by construction: it reads manifest records only, so there is no
   * vector read, no model and no consent involved, and it is cheap enough to
   * run after every index and every proposal change. It never throws; a count
   * that cannot be made means "no nudge", never a failed index. Edits to a
   * proposal cannot change the accounted set, so only loads and replacements
   * call it.
   */
  private async recomputeLibraryNewPaperKeys(manifest?: FullTextKnowledgeBaseManifest): Promise<void> {
    const connection = this.libraryConnection;
    const connectionRevision = this.libraryConnectionRevision;
    const proposal = this.libraryProposal;
    try {
      if (!connection || !proposal) {
        this.libraryNewPaperKeys = [];
        return;
      }
      const loaded = manifest ?? await this.buildFullTextKnowledgeBaseStore(connection).loadManifest();
      // A newer connection or proposal has its own recount coming.
      if (this.libraryConnection !== connection || this.libraryConnectionRevision !== connectionRevision
        || this.libraryProposal !== proposal) return;
      // The catalog lets the count leave out papers an update could not use,
      // so the number shown is the number an update would send. An index run
      // can finish before the catalog was ever loaded for review, so it is
      // read here, best effort and without touching the review state; if it
      // cannot be read the count is the plain manifest one.
      let catalog: PersonalLibraryCatalog | null = this.libraryCatalog;
      if (!catalog) {
        try {
          const { scopeFingerprint, identificationFingerprint } = this.libraryFingerprints(connection);
          catalog = await this.buildPersonalLibraryCatalogStore().load(scopeFingerprint, identificationFingerprint);
        } catch (error) {
          this.logger?.warn?.("library: could not load the catalog to count new papers", error);
        }
        if (this.libraryConnection !== connection || this.libraryConnectionRevision !== connectionRevision
          || this.libraryProposal !== proposal) return;
      }
      this.libraryNewPaperKeys = listUnaccountedLibraryPapers({
        manifest: loaded, proposal, ...(catalog ? { catalog } : {}),
      }) ?? [];
    } catch (error) {
      this.libraryNewPaperKeys = [];
      this.logger?.warn?.("library: could not count papers new since the direction suggestions", error);
    }
  }

  /**
   * One notice, once an index run has finished, when enough library papers are
   * missing from the direction suggestions. It only offers: the button opens
   * the review, where the researcher starts the update; nothing is scanned and
   * no model is called from here.
   */
  private showLibraryChangeNudge(): void {
    try {
      const count = this.libraryNewPaperKeys?.length ?? 0;
      if (!shouldNudgeLibraryChange(count)) return;
      let notice: Notice | undefined;
      const fragment = buildLibraryChangeNudgeFragment(count, () => {
        notice?.hide();
        this.openPersonalLibraryDirectionReview();
      });
      if (fragment) notice = new Notice(fragment, 15_000);
    } catch (error) {
      this.logger?.warn?.("library: could not show the library change notice", error);
    }
  }

  getPersonalLibraryProfileSnapshot(): PersonalLibraryProfileSnapshot {
    return structuredClone({
      catalog: this.libraryCatalog,
      indexedPapers: this.libraryIndexedPapers,
      proposal: this.libraryProposal,
      newPaperKeys: this.libraryNewPaperKeys ?? [],
      authorization: this.getLibraryConnectionStatus(),
      catalogLoadError: this.libraryCatalogLoadError,
      proposalLoadError: this.libraryProposalLoadError,
      settingsTopicNames: this.settings.arxiv.topics.map(({ name }) => name),
      settingsTopics: this.settings.arxiv.topics,
      arxivCategories: arxivCategories(this.settings.arxiv),
      proposalAcceptance: this.currentProposalAcceptance(),
      acceptanceLoadError: this.libraryProposalAcceptanceLoadError ?? null,
    });
  }

  getPersonalLibraryDirectionProposal(): PersonalLibraryDirectionProposal | null {
    return this.libraryProposal ? structuredClone(this.libraryProposal) : null;
  }

  async reloadPersonalLibraryProfileDocuments(
    mutationRevision?: number,
  ): Promise<PersonalLibraryProfileSnapshot> {
    // A caller that already began the mutation passes its revision so one
    // logical change bumps the supersession counter exactly once.
    if (mutationRevision === undefined) this.beginLibraryMutation();
    const connection = this.libraryConnection;
    if (!connection) {
      this.libraryProposal = null;
      this.libraryNewPaperKeys = [];
      this.libraryProposalLoadError = null;
      return this.getPersonalLibraryProfileSnapshot();
    }
    const connectionRevision = this.libraryConnectionRevision;
    const outputRevision = this.libraryOutputRevision;
    const stores = this.buildPersonalLibraryProfileStores(connection);
    await Promise.all([
      stores.proposal.load().then((proposal) => {
        this.assertPersonalLibraryDocumentLoadCurrent(connection, connectionRevision, outputRevision);
        this.libraryProposal = proposal;
        this.libraryProposalLoadError = null;
      }).catch((error) => {
        this.assertPersonalLibraryDocumentLoadCurrent(connection, connectionRevision, outputRevision);
        this.libraryProposal = null;
        this.libraryProposalLoadError = this.safeProfileLoadError("proposal", error);
        if (this.libraryProposalLoadError.code === "regeneration-required") {
          this.logger?.warn("Older library suggestions need regeneration; the original files are preserved.");
        } else {
          this.logger?.error("personal library direction proposal load failed", error);
        }
      }),
    ]);
    await this.recomputeLibraryNewPaperKeys();
    return this.getPersonalLibraryProfileSnapshot();
  }

  async openPersonalLibraryReviewPaper(paperKey: string): Promise<unknown> {
    const connection = this.libraryConnection;
    if (!connection) throw new Error("Choose a personal library first");
    const revision = this.libraryConnectionRevision;
    const manifest = await this.buildFullTextKnowledgeBaseStore(connection).loadManifest();
    this.assertLibraryConnectionCurrent(connection, revision);
    const record = manifest.papers[paperKey];
    const filePath = record?.status === "ready" ? record.filePaths[0] : undefined;
    if (!filePath) throw new CodedError("evidence-mismatch", "The indexed PDF is no longer available");
    return this.openPersonalLibraryFullTextEvidence({ paperKey, filePath });
  }

  async previewPersonalLibraryDirection(input: { candidateId: string; text: string }): Promise<LibraryDirectionPreview> {
    const connection = this.libraryConnection;
    const proposal = this.libraryProposal;
    if (!connection || this.getLibraryConnectionStatus().kind !== "authorized") {
      throw new Error("Authorize personal library model processing first");
    }
    const candidate = proposal?.topics.flatMap(({ directions }) => directions).find(({ id }) => id === input.candidateId);
    if (!candidate) throw new CodedError("not-found", "The proposed direction is no longer available");
    const revision = this.libraryConnectionRevision;
    const outputRevision = this.libraryOutputRevision;
    const settings = structuredClone(this.settings);
    const catalog = this.libraryCatalog ? structuredClone(this.libraryCatalog) : null;
    const scope = this.libraryFingerprints(connection).scopeFingerprint;
    if (this.operations.find("personal-library-direction-generation", scope)) {
      throw new CodedError("conflict", "Library direction processing is already running");
    }
    const operation = this.operations.begin("personal-library-direction-generation", "Preview direction matches", scope);
    const assertCurrent = () => {
      operation.signal.throwIfAborted();
      this.assertLibraryConnectionCurrent(connection, revision);
      if (this.libraryProposal !== proposal || this.libraryOutputRevision !== outputRevision
        || this.getLibraryConnectionStatus().kind !== "authorized"
        || JSON.stringify(this.settings.llm) !== JSON.stringify(settings.llm)
        || JSON.stringify(arxivCategories(this.settings.arxiv)) !== JSON.stringify(arxivCategories(settings.arxiv))) {
        throw new CodedError("conflict", "The library review changed during preview");
      }
    };
    try {
      const manifest = await this.buildFullTextKnowledgeBaseStore(connection).loadManifest();
      assertCurrent();
      const keys = [...new Set([
        ...candidate.representatives.map(({ paperKey }) => paperKey),
        ...Object.keys(manifest.papers).sort(),
      ])];
      const papers: LibraryPreviewPaper[] = [];
      for (const paperKey of keys) {
        const indexed = manifest.papers[paperKey];
        if (!indexed || indexed.status !== "ready") continue;
        const record = catalog?.papers[paperKey];
        const title = record?.title ?? indexed.title;
        if (!title) continue;
        papers.push({ paperKey, title, abstract: record?.abstract ?? indexed.abstract ?? "", categories: record?.categories ?? [] });
        if (papers.length === 20) break;
      }
      const result = await previewPersonalLibraryDirection({
        text: input.text, papers, categories: arxivCategories(settings.arxiv),
        llm: new LlmClient(settings.llm, this.logger, this.host.http), signal: operation.signal,
      });
      assertCurrent();
      return result;
    } finally {
      operation.finish();
    }
  }

  /**
   * `scope: "full"` (the default) re-reads the whole library and carries the
   * accounted set forward from the proposal it replaces. `"new-papers"` sends
   * only the papers no scan has accounted for, with the existing topics and
   * directions (ADR 0015 section 4). Without a current proposal and topics to
   * compare against it runs the full scan instead and says so in the result;
   * with nothing new it calls no model and saves nothing.
   */
  async generatePersonalLibraryDirections(
    onProgress?: (progress: DirectionProposalProgress) => void,
    callerSignal?: AbortSignal,
    options?: { regenerateRetired?: boolean; scope?: "full" },
  ): Promise<GeneratedPersonalLibraryDirections>;
  async generatePersonalLibraryDirections(
    onProgress: ((progress: DirectionProposalProgress) => void) | undefined,
    callerSignal: AbortSignal | undefined,
    options: { regenerateRetired?: boolean; scope: PersonalLibraryDirectionScope },
  ): Promise<PersonalLibraryDirectionGeneration>;
  async generatePersonalLibraryDirections(
    onProgress?: (progress: DirectionProposalProgress) => void,
    callerSignal?: AbortSignal,
    options?: { regenerateRetired?: boolean; scope?: PersonalLibraryDirectionScope },
  ): Promise<PersonalLibraryDirectionGeneration>;
  async generatePersonalLibraryDirections(
    onProgress?: (progress: DirectionProposalProgress) => void,
    callerSignal?: AbortSignal,
    options?: { regenerateRetired?: boolean; scope?: PersonalLibraryDirectionScope },
  ): Promise<PersonalLibraryDirectionGeneration> {
    throwIfCancelled(callerSignal);
    const connection = this.libraryConnection;
    if (!connection) throw new Error("Choose a personal library first");
    if (this.getLibraryConnectionStatus().kind !== "authorized") {
      throw new Error("Authorize personal library model processing first");
    }
    const catalog = this.libraryCatalog;
    if (!catalog) throw new Error("Scan and load the personal library catalog first");
    const { scopeFingerprint } = this.libraryFingerprints(connection);
    if (this.operations.find("personal-library-direction-generation", scopeFingerprint)) {
      throw new Error("Personal library direction generation is already active");
    }
    const connectionRevision = this.libraryConnectionRevision;
    const outputRevision = this.libraryOutputRevision;
    const authorizationFingerprint = connection.authorization?.fingerprint;
    const selectedInputFingerprint = this.selectedCatalogFingerprint(catalog);
    const existingTopics = this.libraryExistingTopics();
    const existingTopicsFingerprint = JSON.stringify(existingTopics);
    const expectedProposalRevision = this.libraryProposal?.revision ?? null;
    const llmSettings = structuredClone(this.settings.llm);
    const previous = this.libraryProposal ? structuredClone(this.libraryProposal) : null;
    const store = this.buildPersonalLibraryProfileStores(connection).proposal;
    const operation = this.operations.begin(
      "personal-library-direction-generation",
      "Personal library direction generation",
      scopeFingerprint,
    );
    const ownsStatusBar = (): boolean => {
      if (onProgress) return false;
      const active = this.operations.snapshot();
      return active.length === 1 && active[0]?.id === operation.id;
    };
    const cancelFromCaller = () => this.operations.cancel(operation.id, "review closed");
    callerSignal?.addEventListener("abort", cancelFromCaller, { once: true });
    if (callerSignal?.aborted) cancelFromCaller();
    try {
      throwIfCancelled(operation.signal);
      this.assertPersonalLibraryGenerationCurrent({
        connection, connectionRevision, outputRevision, authorizationFingerprint,
        catalog, selectedInputFingerprint, expectedProposalRevision, existingTopicsFingerprint,
      });
      const knowledgeBase = this.buildFullTextKnowledgeBaseStore(connection);
      const llm = new LlmClient(llmSettings, this.logger, this.host.http);
      const reportProgress = this.proposalProgressReporter(onProgress, operation.id);
      let scope: PersonalLibraryDirectionScope = options?.scope ?? "full";
      let fellBackToFull = false;
      let proposal: PersonalLibraryDirectionProposal | undefined;
      if (scope === "new-papers") {
        try {
          proposal = await proposeNewPapersPersonalLibraryDirections({
            catalog: structuredClone(catalog),
            existingTopics,
            knowledgeBase,
            previous,
            llm,
            signal: operation.signal,
            createId: () => crypto.randomUUID(),
            onProgress: reportProgress,
          });
        } catch (error) {
          if (!(error instanceof PersonalLibraryDirectionProposerError)) throw error;
          if (error.code === "nothing-new") {
            if (ownsStatusBar()) {
              this.progress?.setComplete("No new library papers to add to the direction suggestions");
            }
            return { outcome: "nothing-new" };
          }
          // Nothing to compare the new papers with: the first scan is the
          // ordinary full scan, and the caller is told that is what ran.
          if (error.code !== "no-baseline") throw error;
          scope = "full";
          fellBackToFull = true;
        }
      }
      if (!proposal) {
        proposal = await proposeClusteredPersonalLibraryDirections({
          catalog: structuredClone(catalog),
          existingTopics,
          knowledgeBase,
          // Tight groups provide evidence; the model organizes their topic scope.
          clustering: { similarityQuantile: PERSONAL_LIBRARY_SIMILARITY_QUANTILE },
          // Carries the accounted papers forward, so a full scan that does not
          // see some of them (beyond the scan window) does not make them look new.
          previous,
          llm,
          signal: operation.signal,
          createId: () => crypto.randomUUID(),
          onProgress: reportProgress,
        });
      }
      const generated = proposal;
      operation.signal.throwIfAborted();
      this.assertPersonalLibraryGenerationCurrent({
        connection, connectionRevision, outputRevision, authorizationFingerprint,
        catalog, selectedInputFingerprint, expectedProposalRevision, existingTopicsFingerprint,
      });
      const result = await this.enqueueLibraryMutation(async () => {
        operation.signal.throwIfAborted();
        this.assertPersonalLibraryGenerationCurrent({
          connection, connectionRevision, outputRevision, authorizationFingerprint,
          catalog, selectedInputFingerprint, expectedProposalRevision, existingTopicsFingerprint,
        });
        const saved = options?.regenerateRetired
          ? await store.replace(generated, expectedProposalRevision, { regenerateRetired: true })
          : await store.replace(generated, expectedProposalRevision);
        this.libraryProposal = saved;
        this.libraryProposalLoadError = null;
        await this.recomputeLibraryNewPaperKeys();
        return structuredClone(saved);
      });
      // Whoever wrote a task into the status bar has to take it back out. This
      // reported progress but never an ending, so a failed or finished run left
      // the bar showing "naming directions (5/9)" until the next task replaced
      // it — scanning and indexing both close theirs the same way.
      if (ownsStatusBar()) {
        this.progress?.setComplete("Personal library directions generated");
      }
      return { outcome: "generated", proposal: result, scope, fellBackToFull };
    } catch (error) {
      if (!operation.signal.aborted && ownsStatusBar()) {
        this.progress?.setError("Personal library direction generation failed");
      }
      if (this.isReviewPersistenceConflict(error)) await this.reloadPersonalLibraryProfileDocuments();
      throw error;
    } finally {
      callerSignal?.removeEventListener("abort", cancelFromCaller);
      operation.finish();
    }
  }

  async updatePersonalLibraryProposalCandidate(input: {
    candidateId: string;
    patch: PersonalLibraryDirectionTextPatch;
    representativePaperKeys?: string[];
  }): Promise<PersonalLibraryProfileSnapshot> {
    this.assertProposalCandidatesUnprocessed([input.candidateId]);
    return this.mutatePersonalLibraryProposal((proposal, catalog) => {
      this.assertProposalCandidatesUnprocessed([input.candidateId], proposal);
      return updatePersonalLibraryDirectionCandidate({
        proposal,
        candidateId: input.candidateId,
        patch: input.patch,
        ...(input.representativePaperKeys === undefined ? {} : {
          representativePaperKeys: input.representativePaperKeys,
          catalog,
        }),
      });
    });
  }

  async mergePersonalLibraryProposalCandidates(input: {
    sourceCandidateIds: string[];
    draft: PersonalLibraryReviewedDirectionDraft;
    candidateId?: string;
  }): Promise<PersonalLibraryProfileSnapshot> {
    this.assertProposalCandidatesUnprocessed(input.sourceCandidateIds);
    return this.mutatePersonalLibraryProposal((proposal, catalog) => {
      this.assertProposalCandidatesUnprocessed(input.sourceCandidateIds, proposal);
      return mergePersonalLibraryDirectionCandidates({
        proposal,
        sourceCandidateIds: input.sourceCandidateIds,
        candidateId: input.candidateId ?? crypto.randomUUID(),
        draft: input.draft,
        catalog,
      });
    });
  }

  async removePersonalLibraryProposalCandidate(candidateId: string): Promise<PersonalLibraryProfileSnapshot> {
    this.assertProposalCandidatesUnprocessed([candidateId]);
    return this.mutatePersonalLibraryProposal((proposal) => {
      this.assertProposalCandidatesUnprocessed([candidateId], proposal);
      return removePersonalLibraryDirectionCandidate({ proposal, candidateId });
    });
  }

  async movePersonalLibraryProposalCandidate(input: {
    candidateId: string;
    targetTopicId: string | null;
    suggestedName?: string;
  }): Promise<PersonalLibraryProfileSnapshot> {
    this.assertProposalCandidatesUnprocessed([input.candidateId]);
    const destinationName = (): string => {
      if (input.targetTopicId !== null) {
        const target = this.settings.arxiv.topics.find(({ id }) => id === input.targetTopicId);
        if (!target) throw new CodedError("target-missing", "The destination topic was removed. Choose a destination again.");
        return target.name;
      }
      const name = input.suggestedName?.trim();
      if (!name || this.settings.arxiv.topics.some((topic) => topicNameKey(topic.name) === topicNameKey(name))) {
        throw new CodedError("invalid-input", "Enter a distinct new topic name, or choose an existing destination.");
      }
      return name;
    };
    destinationName();
    return this.mutatePersonalLibraryProposal((proposal) => {
      this.assertProposalCandidatesUnprocessed([input.candidateId], proposal);
      return movePersonalLibraryDirectionCandidate({
        proposal, candidateId: input.candidateId, targetTopicId: input.targetTopicId,
        suggestedName: destinationName(), topicId: crypto.randomUUID(),
      });
    });
  }

  private assertProposalCandidatesUnprocessed(
    candidateIds: readonly string[],
    proposal = this.libraryProposal,
  ): void {
    const processed = new Set(this.currentProposalAcceptance(proposal)?.processedCandidateIds ?? []);
    if (candidateIds.some((id) => processed.has(id))) {
      throw new CodedError("already-accepted", "This direction was already applied. Edit it in research settings.");
    }
  }

  async scanPersonalLibrary(): Promise<PersonalLibraryCatalog> {
    const connection = this.libraryConnection;
    if (!connection) throw new Error("Choose a personal library first");
    const revision = this.libraryConnectionRevision;
    const store = this.buildPersonalLibraryCatalogStore();
    const { scopeFingerprint, identificationFingerprint } = this.libraryFingerprints(connection);
    // A full-text index build that finds an unscanned catalog scans the
    // folder itself (as one cancellable operation) before indexing — see
    // `indexPersonalLibraryFullText`. The two must not run at once: both walk
    // the folder and write the same catalog document.
    if (
      this.operations.find("personal-library-scan", scopeFingerprint)
      || this.operations.find("personal-library-fulltext-index", scopeFingerprint)
    ) {
      throw new Error("Personal library scan is already active");
    }
    const operation = this.operations.begin(
      "personal-library-scan",
      "Personal library scan",
      scopeFingerprint,
    );
    const updateProgress = this.operations.snapshot().length === 1;
    if (updateProgress) this.progress?.setTask("Scanning personal library", "Identifying library papers");
    try {
      const saved = await this.scanPersonalLibraryFolder(
        connection,
        revision,
        operation,
        store,
        scopeFingerprint,
        identificationFingerprint,
      );
      if (updateProgress) this.progress?.setComplete("Personal library scan complete");
      return structuredClone(saved);
    } catch (error) {
      if (updateProgress && !operation.signal.aborted) {
        this.progress?.setError("Personal library scan failed");
      }
      throw error;
    } finally {
      operation.finish();
    }
  }

  /** The connected folder's scoped source, checked to still be the folder that was chosen. */
  private async verifiedLibrarySource(
    connection: PersistedLibraryConnection,
    revision: number,
    operation: OperationHandle,
  ): Promise<OpenedScopedLibrarySource> {
    const source = this.librarySource
      ?? await this.openLibrarySource(connection.selectedRoot);
    operation.signal.throwIfAborted();
    this.assertLibraryConnectionCurrent(connection, revision);
    if (
      source.canonicalRoot !== connection.selectedRoot
      || source.rootIdentity !== connection.rootIdentity
    ) {
      throw new Error("Library folder identity changed; choose it again");
    }
    this.librarySource = source;
    return source;
  }

  /**
   * Walk the library folder, re-identify files and persist the reconciled
   * catalog. Shared by `scanPersonalLibrary` (its own operation, its own
   * status-bar task) and `indexPersonalLibraryFullText` (which runs this
   * under its own operation, as the first phase of one cancellable run, when
   * the stored catalog has never been scanned). The caller owns the
   * operation's lifecycle (begin/finish) and any status-bar/progress text;
   * this method only does the scan and reports nothing itself.
   */
  private async scanPersonalLibraryFolder(
    connection: PersistedLibraryConnection,
    revision: number,
    operation: OperationHandle,
    store: PersonalLibraryCatalogStore,
    scopeFingerprint: string,
    identificationFingerprint: string,
    /** A listing the caller just took (the index build's change check); otherwise the folder is listed here. */
    listed?: LibraryInventory,
  ): Promise<PersonalLibraryCatalog> {
    operation.signal.throwIfAborted();
    const source = await this.verifiedLibrarySource(connection, revision, operation);
    const inventory = listed ?? await source.inventory({ signal: operation.signal });
    operation.signal.throwIfAborted();
    this.assertLibraryConnectionCurrent(connection, revision);
    const current = await store.load(scopeFingerprint, identificationFingerprint);
    operation.signal.throwIfAborted();
    this.assertLibraryConnectionCurrent(connection, revision);
    const reconciled = await reconcilePersonalLibraryCatalog({
      current,
      inventory,
      eligibleExtensions: connection.eligibleExtensions,
      resolver: new ArxivLibraryMetadataResolver(this.buildArxivFetcher()),
      // Content-based identification (strategy v2): files whose names carry
      // no arXiv ID are identified from PDF text evidence, with an arXiv
      // title-search fallback. Failures keep files unresolved.
      identifyFile: createPdfLibraryFileIdentifier({ source, http: this.host.http }),
      signal: operation.signal,
    });
    operation.signal.throwIfAborted();
    this.assertLibraryConnectionCurrent(connection, revision);
    this.beginLibraryMutation();
    const saved = await this.enqueueLibraryMutation(async () => {
      operation.signal.throwIfAborted();
      this.assertLibraryConnectionCurrent(connection, revision);
      const saved = await store.replace(reconciled.catalog);
      // Atomic promotion cannot be interrupted. Once it succeeds, the scan is
      // committed even if cancellation arrives during that final write.
      this.assertLibraryConnectionCurrent(connection, revision);
      this.libraryCatalog = saved;
      this.libraryCatalogLoadError = null;
      return saved;
    });
    this.libraryCatalog = saved;
    return saved;
  }

  private buildFullTextKnowledgeBaseStore(
    connection: PersistedLibraryConnection,
  ): FullTextKnowledgeBaseFileStore {
    if (!this.host?.storage.writeTextAtomic) {
      throw new Error("Personal library full-text index requires atomic storage writes");
    }
    const { scopeFingerprint, identificationFingerprint } = this.libraryFingerprints(connection);
    return new FullTextKnowledgeBaseFileStore(
      this.host.storage,
      this.settings.output,
      scopeFingerprint,
      identificationFingerprint,
      { onWarning: (message, error) => this.logger.warn(message, error) },
    );
  }

  private buildFullTextGenerationIndexStore(
    connection: PersistedLibraryConnection,
  ): FullTextGenerationIndexStore {
    const { scopeFingerprint, identificationFingerprint } = this.libraryFingerprints(connection);
    return new FullTextGenerationIndexStore(
      this.host.storage,
      this.settings.output,
      scopeFingerprint,
      identificationFingerprint,
      { onWarning: (message, error) => this.logger.warn(message, error) },
    );
  }

  /**
   * Embedding backend for the full-text knowledge base (ADR 0008): the local
   * transformers.js model by default (downloaded from Hugging Face on first
   * use, then kept as one shared instance), or the remote OpenAI-compatible
   * model when the embedding mode is `remote`.
   */
  private buildEmbeddingModel(options?: TransformersEmbeddingModelOptions): EmbeddingModel {
    if (this.settings.embedding.mode === "remote") {
      // The local model is no longer in use: release its session right away
      // rather than holding ~130 MB until the plugin unloads.
      if (this.localEmbeddingModelInstance) this.disposeLocalEmbeddingModelWhenIdle();
      return createRemoteEmbeddingModel({
        baseUrl: this.settings.embedding.baseUrl,
        apiKey: this.settings.embedding.apiKey,
        model: this.settings.embedding.model,
        dimension: this.settings.embedding.dimension,
        http: this.host.http,
      });
    }
    if (!this.localEmbeddingModelInstance) {
      this.localEmbeddingModelInstance = createTransformersEmbeddingModel({
        // Progress is per run, not per model: the current index run installs
        // its reporter here so a shared model can keep reporting preparation.
        onProgress: (progress) => this.localEmbeddingProgress?.(progress),
      });
    }
    if (options?.onProgress) this.localEmbeddingProgress = options.onProgress;
    return this.localEmbeddingModelInstance;
  }

  /**
   * Runtime side effects of an embedding settings change, computed before the
   * candidate is persisted. A running index captured the mode/endpoint/model
   * it started with: letting it continue would keep sending library titles
   * and abstracts to the old endpoint and could publish a manifest that no
   * longer matches settings. The save itself is not blocked on the run
   * unwinding — the cancellation is enough.
   */
  private prepareEmbeddingBackendChange(
    candidate: PluginSettings,
    changedKeys: readonly string[],
  ): void {
    const backendKeys = [
      "embedding.mode",
      "embedding.baseUrl",
      "embedding.model",
      "embedding.dimension",
      "embedding.apiKey",
    ];
    if (changedKeys.some((key) => backendKeys.includes(key))) {
      this.cancelPersonalLibraryFullTextIndexing("embedding settings changed");
    }
    if (changedKeys.includes("embedding.mode") && candidate.embedding.mode !== "local") {
      // Leaving the local mode releases the ONNX session once no full-text
      // index run can still be using it; a later return to local mode
      // rebuilds it.
      this.disposeLocalEmbeddingModelWhenIdle();
    }
  }

  /**
   * Release the shared local embedding model, but only once no full-text
   * index run can still be using it. Disposing mid-run would destroy the
   * extractor under an in-flight embed and make the rest of the run reload a
   * session nothing would release; a deferred release waits for the last run
   * to finish.
   */
  private disposeLocalEmbeddingModelWhenIdle(): void {
    const operations = this.operations as SettingsOperationRegistry | undefined;
    if (!operations) {
      void this.disposeLocalEmbeddingModel();
      return;
    }
    const runActive = operations.snapshot().some(
      (operation) => operation.kind === "personal-library-fulltext-index",
    );
    if (!runActive) {
      void this.disposeLocalEmbeddingModel();
      return;
    }
    if (this.unsubscribeLocalEmbeddingDisposal) return;
    this.unsubscribeLocalEmbeddingDisposal = operations.subscribe((active) => {
      if (active.some((operation) => operation.kind === "personal-library-fulltext-index")) return;
      this.unsubscribeLocalEmbeddingDisposal?.();
      this.unsubscribeLocalEmbeddingDisposal = undefined;
      void this.disposeLocalEmbeddingModel();
    });
  }

  /**
   * Refuse to publish an index built for embedding settings that have since
   * changed. Phrased as a cancellation: the work is no longer what the current
   * settings describe, which is an outcome, not a preparation failure.
   */
  private assertEmbeddingSettingsCurrent(
    mode: "local" | "remote",
    identity: { modelId: string; dimension: number },
  ): void {
    const current = this.expectedEmbeddingModelIdentity();
    if (this.settings.embedding.mode !== mode
      || current.modelId !== identity.modelId
      || current.dimension !== identity.dimension) {
      throw new RunCancelledError("Embedding settings changed during library indexing");
    }
  }

  private async disposeLocalEmbeddingModel(): Promise<void> {
    const model = this.localEmbeddingModelInstance;
    this.localEmbeddingModelInstance = undefined;
    this.localEmbeddingProgress = undefined;
    try {
      await model?.dispose?.();
    } catch (error) {
      this.logger?.warn?.("fulltext: could not release the local embedding model", error);
    }
  }

  /**
   * The model identity the committed manifest must carry for search to work,
   * derived from settings alone. Reading the index trace must not construct a
   * remote HTTP client (an unfinished configuration throws) or start loading
   * the local model; callers validate the configuration first.
   */
  private expectedEmbeddingModelIdentity(): { modelId: string; dimension: number } {
    if (this.settings.embedding.mode === "remote") {
      const { model, dimension } = this.settings.embedding;
      return { modelId: remoteEmbeddingModelId(model, dimension), dimension };
    }
    return { modelId: LOCAL_EMBEDDING_MODEL_ID, dimension: LOCAL_EMBEDDING_DIMENSION };
  }

  /**
   * Build the PDF text extractor the index runs on.
   *
   * The index covers each paper's title and abstract (ADR 0013), which need
   * plain text from the leading pages — `headings` and `locator` exist to serve
   * full-text chunking, so the structured-parser sidecar has no subject on this
   * path and is no longer probed. The sidecar settings and client are left in
   * place pending a separate decision on retiring them; indexing simply does
   * not consult them, and says so when one is switched on.
   */
  private buildFullTextExtractor() {
    if (this.settings.pdfParserSidecar.enabled) {
      this.logger.info(
        "fulltext: the local PDF parser sidecar is not used for indexing; "
        + "the index reads titles and abstracts with PDF.js",
      );
    }
    return new ObsidianPdfTextExtractor();
  }

  /**
   * Remote embedding sends full-text chunks to a named endpoint, so it needs
   * a valid remote configuration AND full-text processing authorization
   * (ADR 0008). The local mode needs neither.
   */
  private assertRemoteEmbeddingReady(): void {
    if (this.settings.embedding.mode !== "remote") return;
    const validation = validateEmbeddingConfig(this.settings);
    if (!validation.ok) {
      throw new Error(`Remote embedding configuration incomplete: ${validation.reasons.join("; ")}`);
    }
    if (this.getLibraryConnectionStatus().kind !== "authorized") {
      throw new Error("Remote embedding requires authorizing full-text processing first");
    }
  }

  /**
   * Incrementally index the personal library's titles and abstracts into the local
   * knowledge base: extract (Obsidian built-in pdf.js) → chunk → embed
   * (multilingual-e5-small q8, or the remote endpoint in remote mode) →
   * store. Unchanged papers are reused via their
   * catalog observation fingerprints; failures are recorded and retried on
   * the next run. Local mode is independent of any model processing
   * authorization; remote mode requires authorization and sends title-and-abstract
   * chunks to the configured embedding endpoint.
   */
  async indexPersonalLibraryFullText(): Promise<FullTextIndexRunSummary> {
    const connection = this.libraryConnection;
    if (!connection) throw new Error("Choose a personal library first");
    const revision = this.libraryConnectionRevision;
    const { scopeFingerprint, identificationFingerprint } = this.libraryFingerprints(connection);
    // A build that will need to scan the folder first (below) must not race a
    // manual "Scan personal library folder" run: both walk the folder and
    // write the same catalog document.
    if (
      this.operations.find("personal-library-fulltext-index", scopeFingerprint)
      || this.operations.find("personal-library-scan", scopeFingerprint)
    ) {
      throw new Error("Personal library full-text indexing is already active");
    }
    const operation = this.operations.begin(
      "personal-library-fulltext-index",
      "Personal library full-text index",
      scopeFingerprint,
    );
    // The run embeds for, and may only publish, the backend it started with.
    // A settings change mid-run cancels it; hosts where cancellation cannot
    // reach the run are still stopped by the commit guard below.
    const startedEmbeddingMode = this.settings.embedding.mode;
    const startedEmbeddingIdentity = this.expectedEmbeddingModelIdentity();
    const updateProgress = this.operations.snapshot().length === 1;
    if (updateProgress) {
      this.progress?.setTask("Indexing library titles and abstracts", "Extracting and embedding titles and abstracts");
    }
    // The status bar is gated on being the only operation; the settings row is
    // not. It shows this run and nothing else, and it is the surface that hides
    // the status bar when a person starts the run from it.
    this.libraryIndexStatus.beginRun(operation.id, "reading the library catalog");
    let legacyMigrationLease: FullTextLegacyMigrationLease | undefined;
    let embeddingProgress: ((progress: ModelPreparationProgress) => void) | undefined;
    try {
      // Remote embedding needs authorization before any work happens: failing
      // here is cheap, where failing after a folder scan or a full extraction
      // pass would waste minutes of local (and, if ever reached, remote) work.
      this.assertRemoteEmbeddingReady();
      operation.signal.throwIfAborted();
      const catalogStore = this.buildPersonalLibraryCatalogStore();
      let catalog = await catalogStore.load(scopeFingerprint, identificationFingerprint);
      operation.signal.throwIfAborted();
      this.assertLibraryConnectionCurrent(connection, revision);
      // Scan first when the folder is not the one the stored catalog describes.
      // `lastScan === null` means this exact folder (this scope/identification
      // fingerprint) was never scanned: `load` above already folds "no catalog
      // file", "corrupt catalog" and "catalog from a different folder/extension
      // set" into the same empty, unscanned catalog. Otherwise a local listing
      // of the folder (no file reads, no network) is compared with the files
      // the last scan recorded; only a difference (added, removed, renamed or
      // modified PDFs) triggers a scan, and the scan asks arXiv only about
      // papers the catalog does not hold. An unchanged folder reads the stored
      // catalog exactly as before — no network rescan on every build.
      let scannedBeforeIndexing = catalog.lastScan === null;
      let listing: LibraryInventory | undefined;
      if (!scannedBeforeIndexing) {
        if (updateProgress) {
          this.progress?.setTask("Indexing library titles and abstracts", "Checking the library folder for changes");
        }
        this.libraryIndexStatus.report({ phase: "checking the library folder for changes" });
        try {
          const checked = await this.verifiedLibrarySource(connection, revision, operation);
          listing = await checked.inventory({ signal: operation.signal });
          operation.signal.throwIfAborted();
          const listedFilePaths = new Set(
            listing.entries
              .filter((entry) => entry.type === "file")
              .map((entry) => entry.path),
          );
          const hasRetryableCatalogFiles = Object.values(catalog.files).some(
            (record) =>
              listedFilePaths.has(record.path)
              && (
                (record.status === "failed" && record.reason === "metadata-fetch-failed")
                || (record.status === "unresolved" && record.contentIdentificationVersion === undefined)
              ),
          );
          scannedBeforeIndexing =
            detectPersonalLibraryFolderChange({
              catalog,
              inventory: listing,
              eligibleExtensions: connection.eligibleExtensions,
            }).changed || hasRetryableCatalogFiles;
        } catch (error) {
          // The check is an optimization of freshness, not a precondition:
          // when the folder cannot be listed, index the stored catalog as
          // before (reading papers will report an unreachable folder itself).
          if (operation.signal.aborted) throw error;
          this.assertLibraryConnectionCurrent(connection, revision);
          this.logger?.warn?.("library: could not check the folder for changes before indexing", error);
          listing = undefined;
        }
        operation.signal.throwIfAborted();
        this.assertLibraryConnectionCurrent(connection, revision);
      }
      if (scannedBeforeIndexing) {
        if (updateProgress) {
          this.progress?.setTask("Indexing library titles and abstracts", "Scanning the library folder");
        }
        this.libraryIndexStatus.report({ phase: "scanning the library folder" });
        try {
          catalog = await this.scanPersonalLibraryFolder(
            connection,
            revision,
            operation,
            catalogStore,
            scopeFingerprint,
            identificationFingerprint,
            listing,
          );
        } catch (error) {
          // Cancellation is an outcome, not a scan fault: let it propagate
          // as-is so the usual cancelled-run handling applies below.
          if (operation.signal.aborted) throw error;
          throw new Error(
            `Could not scan the library folder before indexing: ${
              error instanceof Error ? error.message : String(error)
            }`,
            { cause: error },
          );
        }
        operation.signal.throwIfAborted();
        this.assertLibraryConnectionCurrent(connection, revision);
      }
      if (updateProgress) {
        this.progress?.setTask("Indexing library titles and abstracts", "Extracting and embedding titles and abstracts");
      }
      this.libraryIndexStatus.report({ phase: "reading the library catalog" });
      const source = await this.verifiedLibrarySource(connection, revision, operation);
      // Obsidian's built-in pdf.js becomes reachable via `window.pdfjsLib`
      // after the official loader resolves; the extractor defaults to it.
      await loadPdfJs();
      const extractor = this.buildFullTextExtractor();
      let paperProgress: { completed?: number; total?: number } = {};
      embeddingProgress = (progress) => {
        if (operation.signal.aborted || this.libraryIndexStatus.snapshot().activity?.operationId !== operation.id) return;
        const phase = progress.phase === "ready"
          ? "extracting and embedding titles and abstracts"
          : `${progress.message}${progress.progress === undefined ? "" : ` (${Math.round(progress.progress)}%)`}`;
        this.libraryIndexStatus.report({ phase, ...(progress.phase === "ready" ? paperProgress : {}) });
        if (updateProgress) this.progress?.setTask("Preparing personal library", phase);
      };
      const embedding = this.buildEmbeddingModel({ onProgress: embeddingProgress });
      const store = this.buildFullTextKnowledgeBaseStore(connection);
      const generationStore = this.buildFullTextGenerationIndexStore(connection);
      const generationWriterToken = createFullTextGenerationWriterToken();
      const generationMode = await preflightFullTextGenerationSynchronization({
        storage: this.host.storage,
        generationStore,
      });
      if (generationMode === "migration-fallback") {
        legacyMigrationLease = await generationStore.acquireLegacyMigrationLease(
          generationWriterToken,
        );
      }
      const summary = await indexFullTextKnowledgeBase({
        catalog,
        source,
        extractor,
        embedding,
        store,
        logger: this.logger,
        // The run started under the authorization that was current then. A
        // revocation (or a folder/output change) that landed while the last
        // papers were embedding must not be published as a committed index.
        beforeManifestCommit: async () => {
          throwIfCancelled(operation.signal);
          this.assertLibraryConnectionCurrent(connection, revision);
          this.assertRemoteEmbeddingReady();
          this.assertEmbeddingSettingsCurrent(startedEmbeddingMode, startedEmbeddingIdentity);
          await legacyMigrationLease?.assertOwned();
        },
        afterManifestCommit: legacyMigrationLease
          ? () => legacyMigrationLease!.assertOwned()
          : undefined,
        onProgress: (detail, progress) => {
          operation.signal.throwIfAborted();
          paperProgress = progress ? { completed: progress.completed, total: progress.total } : {};
          if (updateProgress) this.progress?.setTask("Indexing library titles and abstracts", detail);
          this.libraryIndexStatus.report({
            phase: progress?.phase === "preparing"
              ? "preparing local documents"
              : "extracting and embedding titles and abstracts",
            ...(progress ? { completed: progress.completed, total: progress.total } : {}),
          });
        },
        signal: operation.signal,
      });
      if (legacyMigrationLease) {
        const lease = legacyMigrationLease;
        legacyMigrationLease = undefined;
        await lease.release();
      }
      operation.signal.throwIfAborted();
      this.assertLibraryConnectionCurrent(connection, revision);
      let generationFailed = false;
      let generationFailure: unknown;
      if (generationMode === "available") {
        try {
          const generation = await synchronizeFullTextGenerationIndex({
            sourceStore: store,
            generationStore,
            storage: this.host.storage,
            output: this.settings.output,
            scopeFingerprint,
            identificationFingerprint,
            writerToken: generationWriterToken,
            signal: operation.signal,
            onProgress: (progress) => {
              const label = progress.phase === "papers"
                ? "Building library search blocks"
                : progress.phase === "dictionary"
                  ? "Building lexical routes"
                  : "Validating library search index";
              this.libraryIndexStatus.report({
                phase: label.charAt(0).toLowerCase() + label.slice(1),
                completed: progress.completed,
                total: progress.total,
              });
              if (!updateProgress) return;
              this.progress?.setTask("Indexing library titles and abstracts", `${label} (${progress.completed}/${progress.total})`);
            },
          });
          this.logger.info(
            `fulltext: generation ${generation.kind} (${generation.generationId}, source revision ${generation.sourceRevision})`,
          );
        } catch (error) {
          if (operation.signal.aborted) throw error;
          generationFailed = true;
          generationFailure = error;
          this.logger.warn(
            "fulltext: generation synchronization failed; running the post-commit direction update before reporting it",
            error,
          );
        }
      } else {
        this.logger.warn(
          "fulltext: immutable generation cutover is unavailable on this host; retaining the legacy migration fallback",
        );
      }
      // The trace comes from the commit that just happened rather than from a
      // fresh manifest read: the summary already names the revision this run
      // wrote, and re-reading would be a second answer to a settled question.
      this.libraryIndexStatus.setLastRun({
        updatedAt: summary.manifestUpdatedAt,
        papers: summary.searchablePapers,
      });
      // Make newly indexed, unrecognized PDFs available to review immediately,
      // without requiring a reload or restarting Obsidian.
      await this.refreshLibraryIndexTrace();
      this.assertLibraryConnectionCurrent(connection, revision);
      operation.signal.throwIfAborted();
      if (generationFailed) throw generationFailure;
      const readinessError = this.libraryIndexStatus.snapshot().preparationError;
      if (readinessError !== LIBRARY_MODEL_PREPARATION_REQUIRED && readinessError !== LIBRARY_INDEX_READ_FAILED
        && readinessError !== LIBRARY_SEARCH_PREPARATION_REQUIRED
        && readinessError !== LIBRARY_EMBEDDING_CONFIG_INCOMPLETE) {
        this.libraryIndexStatus.setPreparationError(undefined);
      }
      if (updateProgress) {
        const refreshed = summary.titlesRefreshed > 0
          ? `, ${summary.titlesRefreshed} titles refreshed`
          : "";
        this.progress?.setComplete(
          `Library index: ${summary.indexed} indexed, ${summary.reused} reused, `
          + `${summary.failed} failed, ${summary.pruned} pruned${refreshed}`,
        );
      }
      this.lastFullTextIndexLibraryContext = {
        totalFiles: Object.keys(catalog.files).length,
        readyPapers: Object.keys(catalog.papers).length,
        unresolvedFallbackFiles: Object.values(catalog.files)
          .filter((file) => file.status === "unresolved" || file.status === "failed").length,
        metadataFetchFailures: Object.values(catalog.files)
          .filter((file) => file.status === "failed" && file.reason === "metadata-fetch-failed").length,
        scannedBeforeIndexing,
      };
      // The count was refreshed above from the manifest this run committed.
      this.showLibraryChangeNudge();
      return summary;
    } catch (error) {
      // AbortSignal.throwIfAborted can throw a plain-string reason; normalize
      // it so both UI entry points recognize cancellation as an outcome.
      throwIfCancelled(operation.signal);
      // A run can also stop itself (embedding settings changed underneath it)
      // even when the host could not deliver the abort in time. That is still
      // an outcome, not a preparation failure.
      if (error instanceof RunCancelledError) throw error;
      this.libraryIndexStatus.setPreparationError(LIBRARY_PREPARATION_FAILED);
      this.libraryIndexedPapers = [];
      if (updateProgress) {
        this.progress?.setError("Personal library preparation failed");
      }
      throw error;
    } finally {
      try {
        if (legacyMigrationLease) {
          const lease = legacyMigrationLease;
          legacyMigrationLease = undefined;
          try {
            await lease.release();
          } catch (releaseError) {
            this.logger.warn(
              "fulltext: failed to release the legacy migration lease after indexing failed",
              releaseError,
            );
          }
        }
      } finally {
        if (this.localEmbeddingProgress === embeddingProgress) this.localEmbeddingProgress = undefined;
        operation.finish();
        this.libraryIndexStatus.endRun();
      }
    }
  }

  /**
   * Ask the settings row's in-flight indexing run to stop. Reports whether
   * there was one: the row can be a frame behind the run it is describing.
   */
  cancelPersonalLibraryIndexing(): boolean {
    const activity = this.libraryIndexStatus.snapshot().activity;
    if (!activity) return false;
    if (!this.operations.cancel(activity.operationId, "cancelled from settings")) return false;
    this.libraryIndexStatus.markCancelling();
    return true;
  }

  /**
   * Catalog shape behind the full-text index run that just finished, for a
   * completion notice that can explain a zero-paper (or zero-arXiv-paper)
   * result instead of just counting it (`describeFullTextIndexCompletion`).
   * `undefined` until the first successful run.
   */
  getLastFullTextIndexLibraryContext(): FullTextIndexLibraryContext | undefined {
    return this.lastFullTextIndexLibraryContext;
  }

  /**
   * Republish what the knowledge base manifest holds.
   *
   * The manifest is read rather than the last run summary remembered, because
   * only the manifest can say what a search would find right now — a summary
   * would keep claiming an index that a rebuild, a folder change or a deletion
   * has since taken away. Revision 0 is the empty manifest the store invents
   * when nothing was ever committed; its `updatedAt` is the clock, not a run.
   */
  async refreshLibraryIndexTrace(): Promise<void> {
    const connection = this.libraryConnection;
    if (!connection) {
      this.libraryIndexStatus.setLastRun(undefined);
      this.libraryIndexStatus.setPreparationError(undefined);
      this.libraryIndexedPapers = [];
      this.libraryNewPaperKeys = [];
      return;
    }
    const connectionRevision = this.libraryConnectionRevision;
    try {
      const manifest = await this.buildFullTextKnowledgeBaseStore(connection).loadManifest();
      if (this.libraryConnection !== connection || this.libraryConnectionRevision !== connectionRevision) return;
      // Counted from the manifest just read, before any of the preparation
      // checks below can return: the count says what the library holds, not
      // whether search is ready.
      await this.recomputeLibraryNewPaperKeys(manifest);
      const readyPapers = Object.values(manifest.papers).filter((paper) => paper.status === "ready");
      // Only papers the index had to name itself: an arXiv paper's title lives
      // in the catalog and stays the one source for it.
      const indexedPapers = readyPapers
        .filter((paper) => paper.title !== undefined && paper.title.length > 0)
        .map((paper) => ({ paperKey: paper.paperKey, title: paper.title! }))
        .sort((left, right) => (left.paperKey < right.paperKey ? -1 : left.paperKey > right.paperKey ? 1 : 0));
      this.libraryIndexStatus.setLastRun(
        manifest.revision > 0 ? { updatedAt: manifest.updatedAt, papers: readyPapers.length } : undefined,
      );
      // An embedding configuration still being filled in is not an unreadable
      // index: the manifest read succeeded. Say what is actually missing and
      // keep the manifest-derived review metadata; constructing the remote
      // client here used to turn a blank API key into LIBRARY_INDEX_READ_FAILED.
      // The papers themselves are only current if the manifest belongs to the
      // model the settings now name: a not-yet-configured remote mode must not
      // present the old local model's papers as the library's current index.
      if (!validateEmbeddingConfig(this.settings).ok) {
        const expected = this.expectedEmbeddingModelIdentity();
        const matchesCurrentIdentity = Object.keys(manifest.papers).length === 0
          || (manifest.modelId === expected.modelId && manifest.dimension === expected.dimension);
        this.libraryIndexStatus.setPreparationError(LIBRARY_EMBEDDING_CONFIG_INCOMPLETE);
        this.libraryIndexedPapers = matchesCurrentIdentity ? indexedPapers : [];
        return;
      }
      const expected = this.expectedEmbeddingModelIdentity();
      if (Object.keys(manifest.papers).length > 0
        && (manifest.modelId !== expected.modelId || manifest.dimension !== expected.dimension)) {
        this.libraryIndexStatus.setPreparationError(LIBRARY_MODEL_PREPARATION_REQUIRED);
        this.libraryIndexedPapers = [];
        return;
      }
      const storage = this.host.storage;
      let generationVerified = false;
      if (readyPapers.length > 0 && storage.readBinary && storage.writeBinary
        && storage.writeTextAtomic && storage.createTextExclusive && storage.list) {
        const current = await this.buildFullTextGenerationIndexStore(connection).openCurrent();
        try {
          if (this.libraryConnection !== connection || this.libraryConnectionRevision !== connectionRevision) return;
          if (!current || current.descriptor.sourceRevision !== manifest.revision
            || current.descriptor.modelId !== expected.modelId || current.descriptor.dimension !== expected.dimension) {
            this.libraryIndexStatus.setPreparationError(LIBRARY_SEARCH_PREPARATION_REQUIRED);
            this.libraryIndexedPapers = [];
            return;
          }
          generationVerified = true;
        } finally {
          await current?.close();
        }
      }
      const previousError = this.libraryIndexStatus.snapshot().preparationError;
      if (previousError === LIBRARY_MODEL_PREPARATION_REQUIRED || previousError === LIBRARY_INDEX_READ_FAILED
        || previousError === LIBRARY_EMBEDDING_CONFIG_INCOMPLETE
        // A failed run left this behind. Once the manifest and the search
        // generation verify against the current model, the failure is stale
        // — otherwise switching back to a healthy index stays blocked forever.
        || (previousError === LIBRARY_PREPARATION_FAILED && (generationVerified || readyPapers.length === 0))
        || (generationVerified && previousError === LIBRARY_SEARCH_PREPARATION_REQUIRED)) {
        this.libraryIndexStatus.setPreparationError(undefined);
      }
      this.libraryIndexedPapers = indexedPapers;
    } catch (error) {
      if (this.libraryConnection !== connection || this.libraryConnectionRevision !== connectionRevision) return;
      this.libraryIndexStatus.setPreparationError(LIBRARY_INDEX_READ_FAILED);
      this.libraryIndexedPapers = [];
      this.libraryNewPaperKeys = [];
      // A row that cannot read the manifest says nothing about past runs; it
      // must not say the index is gone.
      this.logger.warn("fulltext: could not read the index manifest for the settings row", error);
    }
  }

  /**
   * Embed the query locally and return the most similar indexed papers with
   * their best matching passages. Joins catalog titles for display; the
   * similarity evidence (hit chunk text) is explainable end to end.
   *
   * `signal` cancels a search the caller no longer wants (a newer query, a
   * closed view): it is checked between the load steps and handed down to the
   * embedding call, so a remote request is aborted in flight. A cancelled
   * search rejects with a cancellation error.
   */
  async searchPersonalLibraryFullText(
    queryText: string,
    options?: { lexicalQueryText?: string; signal?: AbortSignal },
  ): Promise<Array<{
    paperKey: string;
    title: string;
    /** Relative library path for fallback-indexed files; arXiv papers leave it unset. */
    filePath?: string;
    score: number;
    scoreKind: "cosine" | "bm25";
    rankingScore: number;
    rankingScoreKind: "cosine" | "bm25" | "rrf";
    hits: readonly KnowledgeBaseChunkHit[];
  }>> {
    const signal = options?.signal;
    throwIfCancelled(signal);
    const connection = this.libraryConnection;
    if (!connection) throw new Error("Choose a personal library first");
    const { scopeFingerprint, identificationFingerprint } = this.libraryFingerprints(connection);
    const catalog = await this.buildPersonalLibraryCatalogStore().load(
      scopeFingerprint,
      identificationFingerprint,
    );
    throwIfCancelled(signal);
    this.assertRemoteEmbeddingReady();
    // Ranking uses catalog titles only. Fallback titles from this exact source
    // snapshot are display metadata; generation search uses its persisted title.
    const rankingTitles = new Map<string, string>();
    for (const [paperKey, paper] of Object.entries(catalog.papers)) {
      if (paper.title) rankingTitles.set(paperKey, paper.title);
    }
    const store = this.buildFullTextKnowledgeBaseStore(connection);
    const manifest = await store.loadManifest();
    throwIfCancelled(signal);
    const matches = await searchFullTextKnowledgeBaseCore({
      store,
      sourceManifest: manifest,
      generationStore: this.buildFullTextGenerationIndexStore(connection),
      embedding: this.buildEmbeddingModel(),
      queryText,
      lexicalQueryText: options?.lexicalQueryText,
      titles: rankingTitles,
      logger: this.logger,
      signal,
    });
    return projectLibraryFullTextMatches({ catalogTitles: rankingTitles, manifest, matches });
  }

  async openPersonalLibraryFullTextEvidence(input: {
    paperKey: string;
    filePath: string;
    page?: number;
  }): Promise<"page-targeted" | "file-fallback"> {
    const connection = this.libraryConnection;
    if (!connection) throw new Error("Choose a personal library first");
    const manifest = await this.buildFullTextKnowledgeBaseStore(connection).loadManifest();
    const record = manifest.papers[input.paperKey];
    if (!record?.filePaths.includes(input.filePath)) {
      throw new Error("The selected evidence PDF is no longer part of this library index");
    }
    const source = this.librarySource ?? await this.openLibrarySource(connection.selectedRoot);
    if (
      source.canonicalRoot !== connection.selectedRoot
      || source.rootIdentity !== connection.rootIdentity
    ) {
      throw new Error("Library folder identity changed; choose it again");
    }
    // Revalidate the selected root, logical path, and no-symlink boundary just
    // before handing the user-selected file to the host opener.
    await source.readBinary(input.filePath, {
      start: 0,
      end: 1,
      maxBytes: Number.MAX_SAFE_INTEGER,
    });
    return await openLibraryPdfAtPage({
      app: this.app,
      target: resolveLibraryPdfOpenTarget({
        canonicalRoot: source.canonicalRoot,
        logicalPath: input.filePath,
        page: input.page,
        vaultRoot: desktopVaultRoot(this.app.vault.adapter),
      }),
    });
  }

  /**
   * Host-authorized quiet-period maintenance for immutable full-text
   * generations. The caller must arrange that other Obsidian/Node processes
   * using the same vault have also stopped admission; Core only tracks this
   * plugin process and never performs online cross-process GC automatically.
   */
  async maintainPersonalLibraryFullTextGenerations(): Promise<FullTextGenerationMaintenanceReport> {
    const connection = this.libraryConnection;
    if (!connection) throw new Error("Choose a personal library first");
    if (this.scheduler.activeRuns().length > 0) {
      throw new Error("Full-text generation maintenance requires the scheduler to be idle");
    }
    const releaseAdmission = this.operations.beginFullTextMaintenanceTransition();
    try {
      this.scheduler.stop();
      const generationStore = this.buildFullTextGenerationIndexStore(connection);
      return await generationStore.runHostAuthorizedMaintenance();
    } finally {
      try {
        if (this.settings.schedule.enabled && !this.unloading) this.scheduler.start();
      } finally {
        releaseAdmission();
      }
    }
  }

  /**
   * Pre-flight diagnostics for the full-text runtime, isolating the two
   * Obsidian-only unknowns that Node-side tests cannot cover: pdf.js
   * availability after `loadPdfJs()` (window.pdfjsLib + a real smoke
   * extraction) and transformers.js model/wasm loading in the renderer.
   * Each part is probed independently; a failure in one does not block the
   * other, and the whole run never throws — problems are reported in the
   * result.
   */
  async diagnoseFullTextRuntime(): Promise<FullTextRuntimeDiagnostics> {
    if (this.operations.find("personal-library-fulltext-index", "runtime-diagnostics")) {
      throw new Error("Library search runtime diagnostics are already active");
    }
    const operation = this.operations.begin(
      "personal-library-fulltext-index",
      "Library search runtime diagnostics",
      "runtime-diagnostics",
    );
    const ownsProgress = (): boolean => {
      if (operation.signal.aborted) return false;
      const active = this.operations.snapshot();
      return active.length === 1 && active[0]?.id === operation.id;
    };
    try {
      throwIfCancelled(operation.signal);
      const library: LibraryDiagnostics = { connected: false };
      const connection = this.libraryConnection;
      if (connection) {
        const { scopeFingerprint, identificationFingerprint } = this.libraryFingerprints(connection);
        library.connected = true;
        library.scopeFingerprint = scopeFingerprint;
        try {
          const catalog = await this.buildPersonalLibraryCatalogStore().load(
            scopeFingerprint,
            identificationFingerprint,
          );
          library.paperCount = Object.keys(catalog.papers).length;
        } catch (error) {
          this.logger.warn("diagnostics: personal library catalog load failed", error);
        }
      }
      throwIfCancelled(operation.signal);
      if (ownsProgress()) this.progress?.setTask("Diagnosing library search runtime", "Checking pdf.js");
      const pdfJs = await this.diagnosePdfJs(connection, operation.signal);
      throwIfCancelled(operation.signal);
      if (ownsProgress()) {
        this.progress?.setTask("Diagnosing library search runtime", "Loading embedding model");
      }
      const embedding = await this.diagnoseEmbedding(operation.signal);
      throwIfCancelled(operation.signal);
      if (ownsProgress()) this.progress?.setComplete("Library search runtime diagnostics complete");
      return { library, pdfJs, embedding };
    } finally {
      operation.finish();
    }
  }

  private async diagnosePdfJs(
    connection: PersistedLibraryConnection | undefined,
    signal?: AbortSignal,
  ): Promise<PdfJsDiagnostics> {
    let loadPdfJsResolved = false;
    let loaderReturnedLib = false;
    let windowPdfJsLibPresent = false;
    let windowPdfJsLibVersion: string | undefined;
    try {
      throwIfCancelled(signal);
      const returned: unknown = await loadPdfJs();
      throwIfCancelled(signal);
      loadPdfJsResolved = true;
      loaderReturnedLib =
        returned != null && (typeof returned === "object" || typeof returned === "function");
      const win = window as unknown as { pdfjsLib?: { version?: string } };
      windowPdfJsLibPresent = win.pdfjsLib != null;
      windowPdfJsLibVersion = win.pdfjsLib?.version;
    } catch (error) {
      if (signal?.aborted || isCancellationError(error)) throw error;
      return {
        status: "fail",
        loadPdfJsResolved,
        loaderReturnedLib,
        windowPdfJsLibPresent,
        error: describeDiagnosticsError(error),
      };
    }
    const smoke = connection
      ? await this.smokeExtractFirstLibraryPdf(connection, signal)
      : {
          status: "skipped" as const,
          error: "no library connection — smoke extraction skipped",
        };
    // The production path reads `window.pdfjsLib`; without it the feature
    // cannot run, so that alone is a failure regardless of smoke availability.
    let status: PdfJsDiagnostics["status"];
    if (!windowPdfJsLibPresent) status = "fail";
    else if (smoke.status === "pass") status = "pass";
    else if (smoke.status === "fail") status = "fail";
    else status = "skipped";
    return {
      status,
      loadPdfJsResolved,
      loaderReturnedLib,
      windowPdfJsLibPresent,
      windowPdfJsLibVersion,
      smoke,
    };
  }

  private async smokeExtractFirstLibraryPdf(
    connection: PersistedLibraryConnection,
    signal?: AbortSignal,
  ): Promise<PdfJsSmokeDiagnostics> {
    const { scopeFingerprint, identificationFingerprint } = this.libraryFingerprints(connection);
    try {
      throwIfCancelled(signal);
      const catalog = await this.buildPersonalLibraryCatalogStore().load(
        scopeFingerprint,
        identificationFingerprint,
      );
      throwIfCancelled(signal);
      const entry = Object.values(catalog.papers).find((paper) => paper.filePaths.length > 0);
      const filePath = entry?.filePaths[0];
      if (!entry || !filePath) {
        return {
          status: "skipped",
          error: "no library papers with PDF files — smoke extraction skipped",
        };
      }
      const source = this.librarySource ?? await this.openLibrarySource(connection.selectedRoot);
      throwIfCancelled(signal);
      const bytes = await source.readBinary(filePath, signal ? { signal } : undefined);
      throwIfCancelled(signal);
      // Deliberately the default path: the extractor reads `window.pdfjsLib`,
      // exactly what `index-personal-library-fulltext` runs.
      const extractor = new ObsidianPdfTextExtractor();
      const result = await extractor.extractPdfText(new Uint8Array(bytes));
      const chars = result.pages.reduce((sum, page) => sum + page.length, 0);
      if (result.pages.length === 0 || chars === 0) {
        return {
          status: "fail",
          paperKey: entry.paperKey,
          pages: result.pages.length,
          chars,
          error: "extraction returned no text",
        };
      }
      return { status: "pass", paperKey: entry.paperKey, pages: result.pages.length, chars };
    } catch (error) {
      if (signal?.aborted || isCancellationError(error)) throw error;
      return { status: "fail", error: describeDiagnosticsError(error) };
    }
  }

  private async diagnoseEmbedding(signal?: AbortSignal): Promise<EmbeddingDiagnostics> {
    throwIfCancelled(signal);
    const mode = this.settings.embedding.mode;
    const authorization = this.getLibraryConnectionStatus().kind;
    if (mode === "remote") {
      return await this.diagnoseRemoteEmbedding(authorization, signal);
    }
    // Local mode: probe the shared model. Once any search or index run has
    // loaded it this is an in-memory call; otherwise it downloads like the
    // real path would, which is exactly what this diagnostic is for.
    const embedding = this.buildEmbeddingModel();
    try {
      const started = Date.now();
      await embedding.embed(["diagnostic probe"], signal ? { signal } : undefined);
      throwIfCancelled(signal);
      const loadMs = Date.now() - started;
      const facts = await inspectTransformersEnv();
      return {
        status: "pass",
        mode,
        modelId: embedding.modelId,
        dimension: embedding.dimension,
        remoteHost: facts?.remoteHost,
        wasmPaths: facts?.wasmPaths,
        runtimeProbe: describeRuntimeProbe(),
        loadMs,
      };
    } catch (error) {
      if (signal?.aborted || isCancellationError(error)) throw error;
      const facts = await inspectTransformersEnv().catch(() => null);
      return {
        status: "fail",
        mode,
        modelId: embedding.modelId,
        dimension: embedding.dimension,
        remoteHost: facts?.remoteHost,
        wasmPaths: facts?.wasmPaths,
        runtimeProbe: describeRuntimeProbe(),
        error: describeDiagnosticsError(error),
      };
    }
  }

  /**
   * Remote mode probes the endpoint that actually serves searches. It never
   * touches the local transformers.js pipeline: someone who switched to remote
   * embedding may have done so precisely because Hugging Face is unreachable.
   * An unfinished configuration or a missing full-text authorization is
   * reported as such instead of being probed.
   */
  private async diagnoseRemoteEmbedding(
    authorization: LibraryConnectionStatus["kind"],
    signal?: AbortSignal,
  ): Promise<EmbeddingDiagnostics> {
    throwIfCancelled(signal);
    const { model, dimension } = this.settings.embedding;
    const modelId = !model.trim() || !Number.isInteger(dimension) || dimension <= 0
      ? "remote (incomplete configuration)"
      : remoteEmbeddingModelId(model, dimension);
    const validation = validateEmbeddingConfig(this.settings);
    if (!validation.ok) {
      return {
        status: "fail",
        mode: "remote",
        authorization,
        modelId,
        dimension,
        error: `Remote embedding configuration incomplete: ${validation.reasons.join("; ")}`,
      };
    }
    if (authorization !== "authorized") {
      return {
        status: "skipped",
        mode: "remote",
        authorization,
        modelId,
        dimension,
        error: "Remote embedding requires authorizing full-text processing first",
      };
    }
    const embedding = this.buildEmbeddingModel();
    try {
      const started = Date.now();
      await embedding.embed(["diagnostic probe"], signal ? { signal } : undefined);
      throwIfCancelled(signal);
      return {
        status: "pass",
        mode: "remote",
        authorization,
        modelId: embedding.modelId,
        dimension: embedding.dimension,
        loadMs: Date.now() - started,
      };
    } catch (error) {
      if (signal?.aborted || isCancellationError(error)) throw error;
      return {
        status: "fail",
        mode: "remote",
        authorization,
        modelId: embedding.modelId,
        dimension: embedding.dimension,
        error: describeDiagnosticsError(error),
      };
    }
  }

  restartScheduler(): void {
    this.scheduler.stop();
    if (this.settings.schedule.enabled) this.scheduler.start();
  }

  private async prepareOutputStores(
    candidate: PluginSettings,
  ): Promise<PreparedOutputStores> {
    const stateStore = createStorageStateStore(
      this.host.storage,
      candidate.output,
      this.logger,
    );
    await stateStore.load();
    const runHistoryStore = RunHistoryStore.fromStorage(
      this.host.storage,
      candidate.output,
      this.logger,
    );
    await runHistoryStore.readLatest(1);
    return { stateStore, runHistoryStore };
  }

  private installOutputStores(prepared: PreparedOutputStores): void {
    // Scheduler validates both references first, then publishes one immutable
    // pair. A failure therefore leaves every old reference installed without a
    // rollback path that could itself throw and split state from history.
    // Hosts assembled before the paired API existed only implement the
    // singular replaceStore / replaceRunHistory — keep that path working.
    const scheduler = this.scheduler as {
      replacePersistenceStores?: (
        stateStore: StateStore,
        runHistoryStore: RunHistoryStore,
      ) => void;
      replaceStore?: (store: StateStore) => void;
      replaceRunHistory?: (runHistory: RunHistoryStore) => void;
    };
    if (scheduler.replacePersistenceStores) {
      scheduler.replacePersistenceStores(
        prepared.stateStore,
        prepared.runHistoryStore,
      );
    } else {
      scheduler.replaceStore?.(prepared.stateStore);
      scheduler.replaceRunHistory?.(prepared.runHistoryStore);
    }
    this.stateStore = prepared.stateStore;
    this.runHistoryStore = prepared.runHistoryStore;
    if (this.settings.schedule.enabled) {
      this.progress.setIdle(latestCompletedDate(prepared.stateStore));
    } else {
      this.progress.setDisabled();
    }
    this.transitionLibraryForOutputChange();
  }

  /**
   * Personal library documents (catalog, proposals, index manifest) live under
   * the output root, so new output paths describe a different library state.
   * Supersede everything held for the old location right away, then load the new
   * one on the library queue. The load runs after the settings transaction has
   * committed; a failure is logged (the old state is already gone, so nothing
   * stale is shown) and a later reload from the review page can retry.
   */
  private transitionLibraryForOutputChange(): void {
    this.libraryOutputRevision += 1;
    const mutationRevision = this.beginLibraryMutation();
    this.cancelPersonalLibraryOperations("output paths changed");
    this.resetPersonalLibraryProfileState();
    this.libraryIndexedPapers = [];
    this.libraryIndexStatus.setLastRun(undefined);
    this.libraryIndexStatus.setPreparationError(undefined);
    if (!this.libraryConnection) return;
    void this.enqueueLibraryMutation(async () => {
      await this.reloadPersonalLibraryCatalog(mutationRevision).catch((error) => {
        this.libraryCatalog = null;
        this.libraryCatalogLoadError = this.safeProfileLoadError("catalog", error);
        this.logger.error("personal library catalog load failed after output path change", error);
      });
      await this.reloadPersonalLibraryProfileDocuments(mutationRevision);
      await this.refreshLibraryIndexTrace();
    }).catch((error) => {
      this.logger.error("settings: failed to reload personal library after output path change", error);
    });
  }

  hasActiveOutputWork(): boolean {
    return this.operations.snapshot().length > 0 || this.scheduler.activeRuns().length > 0;
  }

  async withOutputOperation<T>(
    kind: "paper-index" | "paper-note",
    label: string,
    key: string,
    operation: () => Promise<T>,
  ): Promise<T> {
    const handle = this.operations.begin(kind, label, key);
    try {
      throwIfCancelled(handle.signal);
      return await operation();
    } finally {
      handle.finish();
    }
  }

  private beginOutputTransition(): () => void {
    if (this.scheduler.activeRuns().length > 0) {
      throw new Error(
        "Output directories cannot change while operations or runs are active",
      );
    }
    return this.operations.beginOutputTransition();
  }

  async setScheduleEnabled(enabled: boolean): Promise<boolean> {
    const revision = (this.scheduleIntentRevision ?? 0) + 1;
    this.scheduleIntentRevision = revision;
    let choice: "skip" | "run" | "none" | null = enabled ? "none" : null;
    if (enabled && !this.settings.schedule.enabled) {
      const candidate: PluginSettings = {
        ...this.settings,
        schedule: { ...this.settings.schedule, enabled: true },
      };
      const validation = validateSchedulerConfig(candidate);
      if (!validation.ok) {
        if (revision === this.scheduleIntentRevision) {
          new Notice(
            `Cannot enable arXiv Daily:\n${validation.reasons.map((reason) => "• " + reason).join("\n")}`,
            10_000,
          );
        }
        return false;
      }
      const selected = await this.chooseScheduleEnableAction();
      if (revision !== this.scheduleIntentRevision || this.unloading) return false;
      if (selected === null || selected === "cancel") return false;
      choice = selected === "run" ? "run" : selected === "none" ? "none" : "skip";
    }

    return this.enqueueScheduleIntent(async () => {
      if (revision !== this.scheduleIntentRevision || this.unloading) return false;
      if (this.settings.schedule.enabled !== enabled) {
        await this.settingsChanges.changeValue("schedule.enabled", enabled);
      }
      if (revision !== this.scheduleIntentRevision) return false;
      if (!enabled || choice === "none") return true;

      if (choice === "skip") {
        const today = formatDate(todayInTz(new Date(), this.settings.arxiv.timezone));
        const skipped = await this.stateStore.skipIfOpen(today, "user opted out at enable time");
        if (revision === this.scheduleIntentRevision) {
          this.logger.notice(skipped
            ? "arXiv Daily: enabled. Today skipped — will run on next workday."
            : "arXiv Daily: enabled. Today already has a result, which was left as it is.");
        }
      } else {
        // Today's run can take minutes; it reports through the status bar and
        // notices, so the toggle (and later intents) must not wait for it.
        void Promise.resolve()
          .then(() => (this.unloading ? undefined : this.scheduler.tickToday()))
          .then((result) => {
            if (
              revision === this.scheduleIntentRevision &&
              result?.kind === "skipped" &&
              result.reason === "weekend"
            ) {
              this.logger.notice("arXiv Daily: weekend, no update — will check next workday");
            }
          })
          .catch((error: unknown) => {
            this.logger.error("scheduler: run today after enabling failed", error);
          });
      }
      return revision === this.scheduleIntentRevision;
    });
  }

  /** Today can still be skipped or run: it has no final outcome and nothing is running. */
  private todayIsOpen(): boolean {
    const today = formatDate(todayInTz(new Date(), this.settings.arxiv.timezone));
    const status = this.stateStore.get(today).status;
    return status === "pending" || status === "failed_transient";
  }

  private chooseScheduleEnableAction(): Promise<string | null> {
    // Skipping or running a day that already has its report would only
    // overwrite that report's record, so there is nothing to ask.
    if (!this.todayIsOpen()) return Promise.resolve("none");
    return chooseModal(
      this.app,
      "Enable arXiv Daily",
      "Scheduler will check for new papers daily. Run today's summary right now?",
      [
        { label: "Cancel", value: "cancel" },
        { label: "Skip today", value: "skip" },
        { label: "Run today", value: "run", cta: true },
      ],
    );
  }

  private enqueueScheduleIntent(
    operation: () => Promise<boolean>,
  ): Promise<boolean> {
    const queued = (this.scheduleIntentQueue ?? Promise.resolve()).then(operation);
    this.scheduleIntentQueue = queued.then(() => undefined, () => undefined);
    return queued;
  }

  private applyScheduleEnabledRuntime(enabled: boolean): void {
    if (enabled) {
      this.scheduler.start();
    } else {
      this.scheduler.stop();
    }
    // The bar says "disabled" or "idle" from the toggle, not from whichever
    // run happened to end last.
    if (this.progress instanceof StatusBarController) {
      this.progress.setSchedulerEnabled(enabled);
    }
  }

  /**
   * What Obsidian returns for data.json is the parsed file, `null` when there
   * is none (a first run) and, for a file it could not read or parse,
   * `undefined` rather than an error. Taken for "no settings yet" that
   * `undefined` would start the plugin on defaults and let the next save write
   * over the only copy of the settings and keys without a word. The same goes
   * for a file that is valid JSON but not an object (`[]`, `42`, `"x"`, or a
   * literal `null`, which `loadData()` cannot tell from a missing file). So
   * unless Obsidian returned a settings object, an existing data.json is read
   * again here: if it reads and parses to an object, the first try failed in
   * passing and its content is used; if it is not valid JSON or not an object
   * it is kept beside the original, the plugin starts on default settings and
   * says so; if it can be neither read nor kept, the plugin does not start, so
   * nothing can save over it. No data.json at all is a first run. A host that
   * rejects with the parse error instead (test doubles) takes the same road;
   * any other rejection still fails the load.
   */
  private async readPersistedData(): Promise<{ raw: unknown; warning?: string }> {
    try {
      const loaded: unknown = await this.loadData();
      if (isPlainObject(loaded)) return { raw: loaded };
    } catch (error) {
      if (!isJsonSyntaxError(error)) throw error;
    }
    const adapter = this.app.vault.adapter;
    const dataPath = normalizePath(`${this.pluginDir()}/data.json`);
    let keptPath: string;
    let problem: string;
    try {
      if (!await adapter.exists(dataPath)) return { raw: null };
      const text = await adapter.read(dataPath);
      let parsed: unknown;
      try {
        parsed = JSON.parse(text);
        if (isPlainObject(parsed)) return { raw: parsed };
        problem = `holds ${describeJsonValue(parsed)} instead of a settings object`;
      } catch {
        problem = "is not valid JSON";
      }
      // Named after when the broken file was written, so starting again
      // without fixing it finds its copy instead of adding another. No colons:
      // the name has to be valid on Windows too.
      const writtenAt = (await adapter.stat(dataPath).catch(() => null))?.mtime ?? Date.now();
      keptPath = `${dataPath}.corrupt-${new Date(writtenAt).toISOString().replace(/[:.]/g, "-")}`;
      if (!await adapter.exists(keptPath)) await adapter.write(keptPath, text);
    } catch (error) {
      new Notice(
        `arXiv Daily did not start: ${dataPath} exists but could not be read or kept aside, so the plugin stopped rather than risk overwriting your settings. Check the file and its permissions, then reload the plugin.`,
        20_000,
      );
      throw error;
    }
    new Notice(
      `arXiv Daily: data.json could not be used (it ${problem}), so the plugin started with default settings. The unusable file was kept as ${keptPath}; restore your settings from it or enter them again.`,
      20_000,
    );
    return {
      raw: null,
      warning: `data.json ${problem}; started with default settings and kept the file as ${keptPath}`,
    };
  }

  private async loadSettingsAndState(): Promise<string[]> {
    const { raw, warning } = await this.readPersistedData();
    const loaded = settingsAndStateFromPersistedData(raw);
    if (warning) loaded.warnings.unshift(warning);
    this.legacyRunState = loaded.runState;
    this.settings = loaded.settings;
    const persisted = raw && typeof raw === "object"
      ? raw as Record<string, unknown>
      : {};
    this.libraryProposalAcceptanceRaw = persisted.libraryProposalAcceptances;
    const receipts = decodeProposalAcceptanceReceipts(persisted.libraryProposalAcceptances);
    this.libraryProposalAcceptances = receipts ?? [];
    this.libraryProposalAcceptanceLoadError = receipts === null
      ? "Library review state could not be loaded. Restore the saved review state and reload before accepting directions."
      : null;
    if (this.libraryProposalAcceptanceLoadError) loaded.warnings.push(this.libraryProposalAcceptanceLoadError);
    const persistedLibraryConnection = persisted.libraryConnection;
    this.libraryConnection = decodeLibraryConnection(
      persistedLibraryConnection,
    );
    if (
      persistedLibraryConnection !== undefined
      && !this.libraryConnection
    ) {
      loaded.warnings.push("ignored invalid personal library connection metadata");
    }
    return loaded.warnings;
  }

  private libraryFingerprints(connection: PersistedLibraryConnection): {
    scopeFingerprint: string;
    identificationFingerprint: string;
  } {
    return {
      scopeFingerprint: createPersonalLibraryScopeFingerprint({
        rootIdentity: connection.rootIdentity,
        eligibleExtensions: connection.eligibleExtensions,
      }),
      identificationFingerprint: createPersonalLibraryIdentificationFingerprint(
        connection.eligibleExtensions,
      ),
    };
  }

  private buildPersonalLibraryCatalogStore(): PersonalLibraryCatalogStore {
    if (!this.host?.storage.writeTextAtomic) {
      throw new Error("Personal library catalog requires atomic storage writes");
    }
    return new PersonalLibraryCatalogStore(
      this.host.storage,
      this.settings.output,
      { onWarning: (message, error) => this.logger.warn(message, error) },
    );
  }

  private buildPersonalLibraryProfileStores(connection: PersistedLibraryConnection): {
    proposal: PersonalLibraryDirectionProposalStore;
  } {
    if (!this.host?.storage.writeTextAtomic) {
      throw new Error("Personal library review requires atomic storage writes");
    }
    const { scopeFingerprint, identificationFingerprint } = this.libraryFingerprints(connection);
    const options = { onWarning: (message: string, error?: unknown) => this.logger.warn(message, error) };
    return {
      proposal: new PersonalLibraryDirectionProposalStore(
        this.host.storage, this.settings.output, scopeFingerprint, identificationFingerprint, options,
      ),
    };
  }

  private capturePersonalLibraryReviewGuard(): {
    connection: PersistedLibraryConnection;
    connectionRevision: number;
    outputRevision: number;
  } {
    const connection = this.libraryConnection;
    if (!connection) throw new Error("Choose a personal library first");
    return {
      connection,
      connectionRevision: this.libraryConnectionRevision,
      outputRevision: this.libraryOutputRevision,
    };
  }

  private assertPersonalLibraryReviewGuard(guard: {
    connection: PersistedLibraryConnection;
    connectionRevision: number;
    outputRevision: number;
  }): void {
    this.assertLibraryConnectionCurrent(guard.connection, guard.connectionRevision);
    if (this.libraryOutputRevision !== guard.outputRevision) {
      throw new Error("Output paths changed during personal library review");
    }
  }

  /**
   * Loads the proposal beside the catalog it was generated against. The
   * confirmed-profile arm went with the interest profile document
   * (ADR 0012 / ADR 0014); only the proposal is durable review state now.
   */
  private async loadPersonalLibraryProposalStateDirect(
    guard: { connection: PersistedLibraryConnection; connectionRevision: number; outputRevision: number },
    stores: { proposal: PersonalLibraryDirectionProposalStore },
  ): Promise<{ catalog: PersonalLibraryCatalog; proposal: PersonalLibraryDirectionProposal }> {
    this.assertPersonalLibraryReviewGuard(guard);
    const catalog = this.libraryCatalog;
    if (!catalog) throw new Error("Scan and load the personal library catalog first");
    const loaded = await this.loadPersonalLibraryProposalDocumentDirect(guard, stores);
    if (loaded.status === "rejected" || !loaded.value) {
      throw new Error("Personal library direction proposal is unavailable");
    }
    this.assertPersonalLibraryReviewGuard(guard);
    return { catalog: structuredClone(catalog), proposal: structuredClone(loaded.value) };
  }

  private async loadPersonalLibraryProposalDocumentDirect(
    guard: { connection: PersistedLibraryConnection; connectionRevision: number; outputRevision: number },
    stores: { proposal: PersonalLibraryDirectionProposalStore },
  ): Promise<PromiseSettledResult<PersonalLibraryDirectionProposal | null>> {
    const [proposal] = await Promise.allSettled([stores.proposal.load()]);
    this.assertPersonalLibraryReviewGuard(guard);
    return proposal;
  }

  private async mutatePersonalLibraryProposal(
    mutation: (
      proposal: PersonalLibraryDirectionProposal,
      catalog: PersonalLibraryCatalog,
    ) => PersonalLibraryDirectionProposal,
  ): Promise<PersonalLibraryProfileSnapshot> {
    const guard = this.capturePersonalLibraryReviewGuard();
    return this.enqueueLibraryMutation(async () => {
      this.assertPersonalLibraryReviewGuard(guard);
      const stores = this.buildPersonalLibraryProfileStores(guard.connection);
      const current = await this.loadPersonalLibraryProposalStateDirect(guard, stores);
      try {
        const saved = await stores.proposal.replace(
          mutation(current.proposal, current.catalog),
          current.proposal.revision,
        );
        this.assertPersonalLibraryReviewGuard(guard);
        this.libraryProposal = saved;
        this.libraryProposalLoadError = null;
        return this.getPersonalLibraryProfileSnapshot();
      } catch (error) {
        if (this.isReviewPersistenceConflict(error)) {
          // Another client (CLI, Workbench) advanced the document while this
          // edit was in flight. Re-read it so the next render shows the
          // revision on disk instead of the stale in-memory one that will
          // conflict again.
          const reloaded = await this.loadPersonalLibraryProposalDocumentDirect(guard, stores);
          if (reloaded.status === "fulfilled") {
            this.libraryProposal = reloaded.value;
            this.libraryProposalLoadError = null;
            // Which indexed papers count as new is derived from the proposal,
            // so the count has to follow the revision now on disk rather than
            // keep describing the stale one.
            await this.recomputeLibraryNewPaperKeys();
          } else {
            this.libraryProposalLoadError = this.safeProfileLoadError("proposal", reloaded.reason);
          }
        }
        throw error;
      }
    });
  }

  /**
   * Identity of the evidence one generation runs on, for the guard that
   * refuses to finish if that evidence changed underneath it.
   *
   * Two things make this more than a call to the catalog fingerprint. An empty
   * catalog selection is a real state — a library whose files carry no arXiv
   * identity has one — and the proposal fingerprint refuses to describe an
   * empty selection, which turned every such generation into a TypeError
   * before it began. And the input is no longer the catalog alone: papers only
   * the index can name are part of it, so the guard has to cover them or it
   * would sleep through exactly the evidence this kind of library runs on.
   */
  private selectedCatalogFingerprint(catalog: PersonalLibraryCatalog): string {
    const papers = selectPersonalLibraryDirectionPapers(catalog);
    const catalogPart = papers.length === 0
      ? "none"
      : createPersonalLibraryCatalogInputFingerprint({
        scopeFingerprint: catalog.scopeFingerprint,
        identificationFingerprint: catalog.identificationFingerprint,
        papers,
      });
    const indexedPart = sha256Hex(this.libraryIndexedPapers
      .map(({ paperKey, title }) => `${paperKey}\0${title}`)
      .join("\u0001"));
    return `sha256:${sha256Hex(JSON.stringify({
      version: 2,
      scopeFingerprint: catalog.scopeFingerprint,
      identificationFingerprint: catalog.identificationFingerprint,
      catalogPart,
      indexedPart,
    }))}`;
  }

  private libraryExistingTopics() {
    return this.settings.arxiv.topics.map(({ id, name, directions }) => ({
      id, name, directions: directions.map(({ id, text }) => ({ id, text })),
    }));
  }

  private assertPersonalLibraryGenerationCurrent(input: {
    connection: PersistedLibraryConnection;
    connectionRevision: number;
    outputRevision: number;
    authorizationFingerprint?: string;
    catalog: PersonalLibraryCatalog;
    selectedInputFingerprint: string;
    expectedProposalRevision: number | null;
    existingTopicsFingerprint: string;
  }): void {
    this.assertLibraryConnectionCurrent(input.connection, input.connectionRevision);
    if (JSON.stringify(this.libraryExistingTopics()) !== input.existingTopicsFingerprint) {
      throw new CodedError("conflict", "Research topics changed during direction generation. Generate a fresh proposal.");
    }
    if (this.libraryOutputRevision !== input.outputRevision) {
      throw new Error("Output paths changed during personal library direction generation");
    }
    if (this.getLibraryConnectionStatus().kind !== "authorized"
      || this.libraryConnection?.authorization?.fingerprint !== input.authorizationFingerprint) {
      throw new Error("Personal library model authorization changed during generation");
    }
    const currentCatalog = this.libraryCatalog;
    if (!currentCatalog
      || currentCatalog.scopeFingerprint !== input.catalog.scopeFingerprint
      || currentCatalog.identificationFingerprint !== input.catalog.identificationFingerprint
      || this.selectedCatalogFingerprint(currentCatalog) !== input.selectedInputFingerprint) {
      throw new Error("Selected personal library catalog evidence changed during generation");
    }
    if ((this.libraryProposal?.revision ?? null) !== input.expectedProposalRevision) {
      throw new Error("Personal library direction proposal changed during generation");
    }
  }

  private assertPersonalLibraryDocumentLoadCurrent(
    connection: PersistedLibraryConnection,
    connectionRevision: number,
    outputRevision: number,
  ): void {
    this.assertLibraryConnectionCurrent(connection, connectionRevision);
    if (this.libraryOutputRevision !== outputRevision) {
      throw new Error("Output paths changed while loading personal library review state");
    }
  }

  private resetPersonalLibraryProfileState(): void {
    this.libraryCatalog = null;
    this.libraryCatalogLoadError = null;
    this.libraryProposal = null;
    this.libraryNewPaperKeys = [];
    this.libraryProposalLoadError = null;
  }

  private safeProfileLoadError(
    kind: "catalog" | "proposal" | "profile",
    error: unknown,
  ): PersonalLibraryReviewLoadError {
    const code = typeof error === "object" && error !== null && "code" in error
      && typeof (error as { code?: unknown }).code === "string"
      ? (error as { code: string }).code
      : "load-failed";
    const label = kind === "catalog"
      ? "catalog"
      : kind === "proposal" ? "direction proposal"
        : "confirmed profile";
    return { kind, code, message: `Personal library ${label} could not be loaded (${code}).` };
  }

  private isReviewPersistenceConflict(error: unknown): boolean {
    if (typeof error !== "object" || error === null) return false;
    const code = (error as { code?: unknown }).code;
    return code === "stale" || code === "partial-confirmation-conflict";
  }

  private effectiveLlmEndpoint(baseUrl: string): string {
    try {
      return buildChatCompletionsUrl(baseUrl.trim());
    } catch {
      return baseUrl.trim();
    }
  }

  private assertLibraryConnectionCurrent(
    connection: PersistedLibraryConnection,
    revision: number,
  ): void {
    if (
      this.libraryConnection !== connection
      || this.libraryConnectionRevision !== revision
    ) {
      throw new Error("Library connection changed during personal library operation");
    }
  }

  private cancelPersonalLibraryScans(reason: string): void {
    this.cancelPersonalLibraryOperationKinds(reason, ["personal-library-scan"]);
  }

  private cancelPersonalLibraryDirectionGeneration(reason: string): void {
    this.cancelPersonalLibraryOperationKinds(reason, ["personal-library-direction-generation"]);
  }

  private cancelPersonalLibraryFullTextIndexing(reason: string): void {
    this.cancelPersonalLibraryOperationKinds(reason, ["personal-library-fulltext-index"]);
  }


  private cancelPersonalLibraryOperations(reason: string): void {
    this.cancelPersonalLibraryOperationKinds(reason, [
      "personal-library-scan",
      "personal-library-direction-generation",
      "personal-library-fulltext-index",
    ]);
  }

  private cancelPersonalLibraryOperationKinds(
    reason: string,
    kinds: Array<
      | "personal-library-scan"
      | "personal-library-direction-generation"
      | "personal-library-fulltext-index"
    >,
  ): void {
    const registry = this.operations as (OperationRegistry & {
      snapshot?: OperationRegistry["snapshot"];
      cancel?: OperationRegistry["cancel"];
    }) | undefined;
    if (!registry || !registry.snapshot || !registry.cancel) return;
    for (const operation of registry.snapshot()) {
      if (kinds.includes(operation.kind as typeof kinds[number])) {
        registry.cancel(operation.id, reason);
      }
    }
  }

  private beginLibraryMutation(): number {
    // `?? 0` because the plugin instance is also built from the prototype in
    // tests, where class field initializers never run.
    this.libraryMutationRevision = (this.libraryMutationRevision ?? 0) + 1;
    return this.libraryMutationRevision;
  }

  private enqueueLibraryMutation<T>(operation: () => Promise<T>): Promise<T> {
    const previous = this.libraryMutationQueue ?? Promise.resolve();
    const result = previous.then(operation, operation);
    this.libraryMutationQueue = result.then(
      () => undefined,
      () => undefined,
    );
    return result;
  }

  private async persistSettings(
    settings?: PluginSettings,
    receipts?: ProposalAcceptanceReceipt[],
  ): Promise<void> {
    const reviewState = receipts ?? (this.libraryProposalAcceptanceLoadError
      ? this.libraryProposalAcceptanceRaw : this.libraryProposalAcceptances ?? []);
    const data: PersistedData = {
      settings: settings ?? this.settings,
      ...(Object.keys(this.pendingLegacyRunState ?? {}).length > 0
        ? { runState: this.pendingLegacyRunState } : {}),
      ...(this.libraryProposalAcceptanceLoadError || (Array.isArray(reviewState) && reviewState.length > 0)
        ? { libraryProposalAcceptances: reviewState } : {}),
      ...(this.libraryConnection
        ? { libraryConnection: this.libraryConnection }
        : {}),
    };
    await this.saveData(data);
  }

  /**
   * Obsidian's own `saveData` goes through `Vault.writeJson`, which catches
   * every write error and returns normally, so a full disk or a permission
   * failure would look like a successful save and the settings transaction
   * could neither roll back nor tell the user. Writing through the vault
   * adapter lets the rejection reach `persistSettings`. The output is the same
   * JSON text. The host's bookkeeping for external changes
   * (`onExternalSettingsChange`) is not used by this plugin, so it is skipped.
   */
  override async saveData(data: unknown): Promise<void> {
    const dataPath = normalizePath(`${this.pluginDir()}/data.json`);
    await this.app.vault.adapter.write(dataPath, JSON.stringify(data, undefined, 2));
  }

  refreshSensitiveValues(): void {
    this.logger?.setSensitiveValues(
      [
        this.settings.llm.apiKey,
        this.settings.email?.apiKey ?? "",
        this.settings.email?.hostedToken ?? "",
        this.settings.embedding?.apiKey ?? "",
        this.libraryConnection?.selectedRoot ?? "",
      ].filter(Boolean),
    );
  }

  async deliverCompletedDigest(
    date: string,
    result: Extract<PipelineResult, { kind: "completed" }>,
  ): Promise<void> {
    if (!result.digest) {
      this.logger.debug(`email: no digest for ${date}; skip auto-send`);
      return;
    }
    const delivery = await deliverDailyEmailIfEnabled(result.digest, {
      storage: this.host.storage,
      http: this.host.http,
      output: this.settings.output,
      email: this.settings.email,
      apiKey: resolveResendApiKey(this.settings.email),
      logger: this.logger,
    });
    this.notifyUnsupportedAutomaticEmail(delivery);
    this.notifyAutomaticEmailOutcome(date, delivery);
  }

  private readonly notifyUnsupportedAutomaticEmail =
    createUnsupportedAutomaticEmailNotifier((message) => {
      new Notice(`arXiv Daily: ${message}`, 15_000);
    });

  private readonly notifyAutomaticEmailOutcome =
    createAutomaticEmailOutcomeNotifier((message) => {
      new Notice(`arXiv Daily: ${message}`, 15_000);
    });

  automaticEmailSupported(): boolean {
    return supportsAutomaticEmailDelivery(this.host.storage);
  }

  async sendTestEmail(date?: string): Promise<string> {
    const result = await sendSettingsTestEmail({
      settings: this.settings,
      storage: this.host.storage,
      http: this.host.http,
      logger: this.logger,
      date,
    });
    return testEmailResultMessage(result, this.automaticEmailSupported());
  }

  async sendHostedVerificationEmail(): Promise<string> {
    const to = this.settings.email.to?.trim() ?? "";
    if (!to) throw new Error("Enter your email before sending a verification message");
    await requestSettingsEmailVerification({
      settings: this.settings,
      http: this.host.http,
      baseUrl: this.settings.email.hostedBaseUrl,
    });
    return "Verification email sent. Open the link, then paste the code from that page into Verification code.";
  }

  private buildPipeline(): ArxivPipeline {
    const settings = structuredClone(this.settings);
    const { llm, fetcher, paperFetcher, writer } = this.buildSharedDeps(settings);
    const checkpointStoreOptions = {
      onWarning: (message: string, error?: unknown) =>
        this.logger.warn(message, error),
    };
    const pipeline = new ArxivPipeline({
      fetcher,
      markupParser: this.host.markupParser,
      paperFetcher,
      writer,
      paperIndex: this.buildPaperIndex(settings.output),
      checkpointStores: {
        filter: new DailyFilterCheckpointStore(
          this.host.storage,
          settings.output,
          checkpointStoreOptions,
        ),
        summary: new DailySummaryCheckpointStore(
          this.host.storage,
          settings.output,
          checkpointStoreOptions,
        ),
      },
      filterDecisionStore: new FilterDecisionRecordStore(
        this.host.storage,
        settings.output,
        checkpointStoreOptions,
      ),
      llm,
      logger: this.logger,
      arxiv: settings.arxiv,
      advanced: settings.advanced,
      output: settings.output,
      llmSettings: settings.llm,
      detailSelection: settings.detailSelection,
      progress: this.progress,
    });
    return pipeline;
  }

  private buildManualFetch(): ManualFetchService {
    const { llm, fetcher, paperFetcher, writer } = this.buildSharedDeps();
    return new ManualFetchService({
      storage: this.host.storage,
      markupParser: this.host.markupParser,
      fetcher,
      paperFetcher,
      writer,
      paperIndex: this.buildPaperIndex(),
      llm,
      logger: this.logger,
      arxiv: this.settings.arxiv,
      advanced: this.settings.advanced,
      output: this.settings.output,
      llmSettings: this.settings.llm,
      progress: this.progress,
    });
  }

  buildArxivFetcher(settings: PluginSettings = this.settings): ArxivFetcher {
    return new ArxivFetcher({
      category: settings.arxiv.category,
      categories: arxivCategories(settings.arxiv),
      http: this.host.http,
      markupParser: this.host.markupParser,
      logger: this.logger,
      requestDelayMs: settings.advanced.requestDelayMs,
      metadataCache: new AtomMetadataCache({
        rootDir: this.pluginCacheDir(),
        expiryDays: settings.advanced.cacheExpiryDays,
        storage: this.host.storage,
      }),
    });
  }

  private buildSharedDeps(settings: PluginSettings = this.settings) {
    const llm = new LlmClient(settings.llm, this.logger, this.host.http);
    const fetcher = this.buildArxivFetcher(settings);
    const cache = new HtmlCache({
      rootDir: this.pluginCacheDir(),
      expiryDays: settings.advanced.cacheExpiryDays,
      storage: this.host.storage,
    });
    const paperFetcher = new PaperContentFetcher(fetcher, cache, this.logger, this.host.markupParser, {
      storage: this.host.storage,
      cacheDir: `${this.pluginDir()}/.cache/source`,
      expiryDays: settings.advanced.cacheExpiryDays,
    });
    const writer = new MarkdownWriter({
      storage: this.host.storage,
      logger: this.logger,
      arxiv: settings.arxiv,
      output: settings.output,
    });
    return { llm, fetcher, paperFetcher, writer };
  }

  buildPaperIndex(output: PluginSettings["output"] = this.settings.output): PaperIndexStore {
    return new PaperIndexStore(
      this.host.storage,
      output,
    );
  }

  buildMarkdownWriter(): MarkdownWriter {
    return new MarkdownWriter({
      storage: this.host.storage,
      logger: this.logger,
      arxiv: this.settings.arxiv,
      output: this.settings.output,
    });
  }

  buildPdfService(): PdfService {
    const { fetcher } = this.buildSharedDeps();
    return new PdfService({
      fetcher,
      storage: this.host.storage,
      paperIndex: this.buildPaperIndex(),
      output: this.settings.output,
      logger: this.logger,
    });
  }

  async downloadPdf(entry: Parameters<PdfService["downloadForEntry"]>[0]) {
    const key = entry.arxivId;
    if (this.operations.find("pdf-download", key)) {
      return { kind: "fetch_error" as const, reason: `PDF download already active for ${key}` };
    }
    const operation = this.operations.begin("pdf-download", `PDF download: ${key}`, key);
    try {
      return await this.buildPdfService().downloadForEntry(entry, operation.signal);
    } finally {
      operation.finish();
    }
  }

  buildProjectNotesService(): ProjectNotesService {
    return new ProjectNotesService({
      storage: this.host.storage,
      paperIndex: this.buildPaperIndex(),
      output: this.settings.output,
      logger: this.logger,
    });
  }

  private pluginDir(): string {
    return resolvePluginDir(
      this.manifest.dir,
      this.app.vault.configDir,
      this.manifest.id,
    );
  }

  private pluginCacheDir(): string {
    return `${this.pluginDir()}/.cache`;
  }

  private cleanupCachesIfDue(now = new Date()): void {
    if (
      !shouldRunCacheCleanup(
        lastCacheCleanupDate,
        now,
        this.settings.arxiv.timezone,
      )
    ) {
      return;
    }
    lastCacheCleanupDate = cacheCleanupDateKey(
      now,
      this.settings.arxiv.timezone,
    );
    this.cleanupCaches().catch((e) =>
      this.logger.warn("cache cleanup failed", e),
    );
  }

  private async cleanupCaches(): Promise<void> {
    const cache = new HtmlCache({
      rootDir: this.pluginCacheDir(),
      expiryDays: this.settings.advanced.cacheExpiryDays,
      storage: this.host.storage,
    });
    const textRemoved = await cache.cleanupExpired();
    const metadataRemoved = await new AtomMetadataCache({
      rootDir: this.pluginCacheDir(),
      expiryDays: this.settings.advanced.cacheExpiryDays,
      storage: this.host.storage,
    }).cleanupExpired();
    const sourceRemoved = await cleanupSourceCache({
      storage: this.host.storage,
      cacheDir: `${this.pluginDir()}/.cache/source`,
      expiryDays: this.settings.advanced.cacheExpiryDays,
    });
    if (textRemoved || metadataRemoved || sourceRemoved) {
      this.logger.info(
        `cache cleanup: removed ${textRemoved} html/abs files, ${metadataRemoved} Atom metadata files, and ${sourceRemoved} source files`,
      );
    }
  }
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function describeJsonValue(value: unknown): string {
  if (value === null) return "null";
  if (Array.isArray(value)) return "an array";
  if (typeof value === "string") return "a string";
  if (typeof value === "number") return "a number";
  if (typeof value === "boolean") return "a boolean";
  return "a value of another type";
}

/** JSON.parse failures are SyntaxErrors; compare by name too, the error may come from another window's realm. */
function isJsonSyntaxError(error: unknown): boolean {
  return error instanceof SyntaxError
    || (typeof error === "object" && error !== null && (error as { name?: unknown }).name === "SyntaxError");
}

function abortedSignal(reason: string): AbortSignal {
  const controller = new AbortController();
  controller.abort(reason);
  return controller.signal;
}

function latestCompletedDate(store: StateStore): string | undefined {
  const completed = Object.entries(store.snapshot())
    .filter(([, entry]) => entry.status === "completed")
    .map(([date]) => date)
    .sort();
  return completed[completed.length - 1];
}

function createFullTextGenerationWriterToken(): string {
  return `writer-${crypto.randomUUID().replaceAll("-", "")}`;
}

function desktopVaultRoot(adapter: unknown): string | undefined {
  if (!adapter || typeof adapter !== "object" || !("getBasePath" in adapter)) return undefined;
  const getBasePath = (adapter as { getBasePath?: () => unknown }).getBasePath;
  if (typeof getBasePath !== "function") return undefined;
  const root = getBasePath.call(adapter);
  return typeof root === "string" && root ? root : undefined;
}
