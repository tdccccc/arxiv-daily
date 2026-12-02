import {
  ItemView,
  Menu,
  Notice,
  setIcon,
  TFile,
  type App,
  type WorkspaceLeaf,
} from "obsidian";
import { ObsidianResourceOpener } from "../hosts/obsidian/resource-opener";
import type ArxivDailyPlugin from "../../main";
import {
  PaperSearchIndex,
  normalizeArxivId,
  planDashboardAction,
  queryDashboard,
  type DashboardAction,
  type DashboardPatch,
  type DashboardQuery,
  type DashboardRow,
  type DashboardSortDirection,
  type DashboardSortKey,
  type DashboardTab,
} from "@arxiv-daily/core";
import { syncDashboardHistory, type DashboardMarkdownFile } from "@arxiv-daily/core";
import {
  validateFilterConfig,
  validateLlmConfig,
} from "@arxiv-daily/core";
import type { RunStateEntry } from "@arxiv-daily/core";
import { daysBefore, formatDate, isWeekendDate, todayInTz } from "@arxiv-daily/core";
import { getSetupStatus, logSetupStatus } from "../onboarding";
import { chooseModal } from "../services/modal";
import { runManualDate } from "../services/manual-run-gate";
import { openDatePickerModal } from "../date-picker-modal";
import { markArxivDailyMenu } from "../plugin-menu";
import {
  SimilarPapersModal,
  type SimilarPapersModalOptions,
} from "./similar-papers-modal";
import { renderLibrarySearchBlock, type LibrarySearchState } from "./library-search-block";
import { HubModal } from "./hub-modal";
import {
  ARXIV_DAILY_DOCS_URL,
  ARXIV_DAILY_REPO_URL,
  buildBugReportUrl,
  buildFeatureRequestUrl,
} from "../feedback";
import { LOOKBACK_DAYS } from "@arxiv-daily/core";
import {
  describeManualResult,
  describeResult,
  describeRunResults,
} from "@arxiv-daily/core";

import {
  ARXIV_DAILY_DASHBOARD_VIEW,
  DASHBOARD_SEARCH_DEBOUNCE_MS,
  DASHBOARD_TABS,
  DEFAULT_SORT_KEY,
  PAGE_SIZE_OPTIONS,
  RECENT_DATES_FOREGROUND_TIMEOUT_MS,
  SORT_LABELS,
} from "./constants";

export { ARXIV_DAILY_DASHBOARD_VIEW } from "./constants";

import {
  buildCalendarDailyReportMap,
  calendarCellAriaLabel,
  calendarCells,
  isButtonElement,
  isCalendarRunWhitelisted,
  latestReportMonth,
  parseCalendarDate,
  resolveCalendarCellState,
  resolveCalendarEmptyReason,
  shiftMonth,
} from "./calendar";
import type {
  CalendarCell,
  CalendarEmptyReason,
} from "./calendar";
import type {
  DashboardPage,
  DailyReportDay,
} from "./types";
import {
  collectIndexedDetailSummaryRefs,
  expectedDetailSummaryPath,
  isExpectedGeneratedDetailSummary,
  shouldForceDashboardHistorySyncAfterDetailDeletion,
} from "./detail-refs";
import {
  dailyDateFromPath,
  dashboardHistoryPathSet,
  filterDashboardMarkdownFiles,
  normalizeVaultPath,
  shouldSkipDashboardHistorySync,
} from "./files";
import {
  paginateDashboardRows,
  showingText,
} from "./pagination";
import {
  dashboardHeaderStatusText,
  latestCompletedRunDate,
  trashFileWithUserPreference,
} from "./actions";

export type { CalendarCell, CalendarEmptyReason, CalendarCellState } from "./calendar";
export {
  applyEmptyCalendarCellA11y,
  buildCalendarDailyReportMap,
  calendarCellAriaLabel,
  isButtonElement,
  isCalendarRunWhitelisted,
  resolveCalendarCellState,
  resolveCalendarEmptyReason,
} from "./calendar";
export type { CalendarRunWhitelistInput } from "./calendar";
export type { DashboardPage, DailyReportDay } from "./types";

export function dashboardOccurrenceProvenanceLines(row: DashboardRow): string[] {
  const provenance = row.occurrenceProvenance;
  if (!provenance) return [];
  const source = provenance.source === "both"
    ? "Manual + library"
    : provenance.source === "manual" ? "Manual" : "Library";
  const lines = [`Discovery source: ${source}`];
  if (provenance.manualTopics.length > 0) {
    lines.push(`Manual topics: ${provenance.manualTopics.map(({ tag, name }) =>
      name && name !== tag ? `${name} (${tag})` : tag
    ).join(", ")}`);
  }
  if (provenance.directions.length > 0) {
    lines.push(`Library directions: ${provenance.directions.map((direction) =>
      `${direction.name}: ${direction.representatives.map((representative) =>
        `${representative.title} (${representative.paperKey})`
      ).join(", ")}`
    ).join("; ")}`);
    lines.push("Evidence depth: metadata and abstract");
  }
  return lines;
}

export {
  collectIndexedDetailSummaryRefs,
  expectedDetailSummaryPath,
  isExpectedGeneratedDetailSummary,
  shouldForceDashboardHistorySyncAfterDetailDeletion,
} from "./detail-refs";
export {
  dashboardHistoryPathSet,
  filterDashboardMarkdownFiles,
  shouldSkipDashboardHistorySync,
} from "./files";
export {
  paginateDashboardRows,
  showingText,
} from "./pagination";
export {
  dashboardHeaderStatusText,
  latestCompletedRunDate,
  trashFileWithUserPreference,
} from "./actions";

export { formatLogEntries } from "./log-format";

import {
  appendSettingsButton,
  applyStarButtonState,
  deferDashboardAction,
  describeDashboardAction,
  errorMessage,
  executeObsidianCommand,
  isStarredEntry,
  openArxivResource,
  openMarkdownFileOnce,
  recentDatesFallbackNotice,
  topicOptions,
} from "./actions";

export {
  applyStarButtonState,
  appendSettingsButton,
  deferDashboardAction,
  executeObsidianCommand,
  openMarkdownFileOnce,
} from "./actions";

interface AppWithSettingsApi extends App {
  setting?: {
    open?: () => void;
    openTabById?: (id: string) => void;
  };
}

export function registerDashboardView(plugin: ArxivDailyPlugin): void {
  plugin.registerView(
    ARXIV_DAILY_DASHBOARD_VIEW,
    (leaf) => new ArxivDailyDashboardView(leaf, plugin),
  );
}

/**
 * One-click clear for the dashboard search box: the × button is visible only
 * while the input has text, clears the input and runs `onClear` immediately
 * (no debounce), and keeps focus in the input. The native search-cancel
 * affordance is suppressed in CSS so exactly one clear control exists.
 */
export function bindSearchClearButton(
  input: HTMLInputElement,
  button: HTMLButtonElement,
  onClear: () => void,
): void {
  button.hidden = input.value.trim().length === 0;
  button.addEventListener("click", () => {
    input.value = "";
    onClear();
    button.hidden = true;
    input.focus();
  });
  input.addEventListener("input", () => {
    button.hidden = input.value.trim().length === 0;
  });
}

const MAX_DELETE_CONFIRM_TITLES = 5;
const MAX_DELETE_CONFIRM_TITLE_CHARS = 90;

export function formatDeleteDetailSummaryMessage(
  entries: readonly Pick<DashboardRow["entry"], "arxivId" | "title">[],
): string {
  const base = `Delete ${entries.length} detail summary file${entries.length === 1 ? "" : "s"} from the vault? Daily report entries will stay in the Dashboard.`;
  if (entries.length === 0) return base;
  const shown = entries.slice(0, MAX_DELETE_CONFIRM_TITLES).map((entry) => {
    const title = entry.title.trim();
    if (!title) return entry.arxivId;
    const shortTitle =
      title.length > MAX_DELETE_CONFIRM_TITLE_CHARS
        ? `${title.slice(0, MAX_DELETE_CONFIRM_TITLE_CHARS - 1).trimEnd()}…`
        : title;
    return `${shortTitle} (${entry.arxivId})`;
  });
  const remaining = entries.length - shown.length;
  const list =
    remaining > 0
      ? `${shown.join("; ")}, and ${remaining} more`
      : shown.join("; ");
  return `${base} Affected paper${entries.length === 1 ? "" : "s"}: ${list}.`;
}

export function defaultSortDirection(
  key: DashboardSortKey,
): DashboardSortDirection {
  return key === "published" || key === "relevance" ? "desc" : "asc";
}

export async function refreshOpenDashboardViews(
  plugin: ArxivDailyPlugin,
  options?: { afterDailyRun?: boolean },
): Promise<void> {
  const leaves = plugin.app.workspace.getLeavesOfType(ARXIV_DAILY_DASHBOARD_VIEW);
  await Promise.all(
    leaves.map(async (leaf) => {
      const view = leaf.view as unknown as {
        refreshFromVault?: (options?: { afterDailyRun?: boolean }) => Promise<void>;
      };
      if (options) {
        await view.refreshFromVault?.(options);
      } else {
        await view.refreshFromVault?.();
      }
    }),
  );
}

export async function openDashboardView(
  plugin: ArxivDailyPlugin,
): Promise<void> {
  const workspace = plugin.app.workspace;
  const existing = workspace.getLeavesOfType(ARXIV_DAILY_DASHBOARD_VIEW)[0];
  if (existing) {
    workspace.setActiveLeaf(existing, { focus: true });
    return;
  }

  const leaf = workspace.getLeaf(true);
  if (!leaf) {
    plugin.logger.info("No workspace leaf available");
    new Notice("No workspace leaf available");
    return;
  }
  await leaf.setViewState({
    type: ARXIV_DAILY_DASHBOARD_VIEW,
    active: true,
  });
  workspace.setActiveLeaf(leaf, { focus: true });
}

class ArxivDailyDashboardView extends ItemView {
  private entries: DashboardRow["entry"][] = [];
  private searchIndex: PaperSearchIndex | null = null;
  private dailyReports: DailyReportDay[] = [];
  private calendarDailyReports = new Map<string, DailyReportDay>();
  private detailSummaryIds = new Set<string>();
  private detailSummaryPaths = new Map<string, string>();
  private calendarMonth: string | null = null;
  private query: DashboardQuery = { tab: "starred" };
  private pageSize = 20;
  private currentPage = 0;
  private error: string | null = null;
  private selectedIds = new Set<string>();
  private batchEl: HTMLElement | null = null;
  private statsEl: HTMLElement | null = null;
  private resultsEl: HTMLElement | null = null;
  private libraryResultsEl: HTMLElement | null = null;
  private recentDatesNoticeHostEl: HTMLElement | null = null;
  private calendarPanelEl: HTMLElement | null = null;
  private searchInputEl: HTMLInputElement | null = null;
  private pendingSearchDraft: string | null = null;
  private librarySearchToken = 0;
  private librarySearchCache: { key: string; state: LibrarySearchState } | null = null;
  private librarySearchPending: {
    key: string;
    controller: AbortController;
    /** Resolves to null when the search was cancelled: nothing to cache or render. */
    promise: Promise<LibrarySearchState | null>;
  } | null = null;
  private recentDatesNotice: string | null = null;
  private recentDatesRefresh: Promise<unknown> | null = null;
  /** The first vault scan/render has completed; before that the view shows Loading. */
  private indexReady = false;
  private searchDebounceTimer: number | null = null;
  private lastSyncedHistoryPaths: Set<string> | null = null;
  private reloadInFlight: Promise<void> | null = null;
  private reloadQueued = false;
  private reloadQueuedForceFullSync = false;
  private reloadQueuedFromDailyRun = false;
  private reloadActiveFromDailyRun = false;
  private lastDailyRunSyncSignature: string | null = null;
  private reloadSeq = 0;
  private calendarRefreshSeq = 0;
  private isOpen = false;
  private hasBeenOpened = false;
  private statusLineEl: HTMLElement | null = null;
  private unsubscribeOperations: (() => void) | null = null;

  constructor(
    leaf: WorkspaceLeaf,
    private plugin: ArxivDailyPlugin,
  ) {
    super(leaf);
  }

  getViewType(): string {
    return ARXIV_DAILY_DASHBOARD_VIEW;
  }

  getDisplayText(): string {
    return "Reading dashboard";
  }

  getIcon(): string {
    return "book-open-check";
  }

  async onOpen(): Promise<void> {
    this.isOpen = true;
    this.hasBeenOpened = true;
    this.watchOperations();
    await this.reloadIndex();
  }

  async onClose(): Promise<void> {
    this.isOpen = false;
    this.reloadSeq += 1;
    this.reloadQueued = false;
    this.reloadQueuedForceFullSync = false;
    this.reloadQueuedFromDailyRun = false;
    this.calendarRefreshSeq += 1;
    this.unsubscribeOperations?.();
    this.unsubscribeOperations = null;
    this.clearSearchDebounce();
    this.pendingSearchDraft = null;
    this.searchInputEl = null;
    this.batchEl = null;
    this.statsEl = null;
    this.resultsEl = null;
    this.libraryResultsEl = null;
    this.recentDatesNoticeHostEl = null;
    this.calendarPanelEl = null;
    this.statusLineEl = null;
    this.librarySearchToken += 1;
    this.cancelLibrarySearch();
    this.contentEl.empty();
  }

  async refreshFromVault(options?: {
    afterDailyRun?: boolean;
    fromDailyRun?: boolean;
  }): Promise<void> {
    if (options?.afterDailyRun) {
      const signature = this.runStateSignature();
      if (
        this.lastDailyRunSyncSignature !== null &&
        this.lastDailyRunSyncSignature === signature
      ) {
        if (this.reloadInFlight) await this.reloadInFlight;
        return;
      }
    }
    await this.reloadIndex({
      forceFullSync: true,
      fromDailyRun: options?.fromDailyRun,
    });
  }

  /**
   * The scheduler starts runs on its own (the catch-up at load, every timer
   * tick) without going through this view, so the operation registry is the
   * only sign that one began or ended. The status line follows every change;
   * the page is read again when a daily run ended and left the run state
   * different, which skips the batches that found nothing to do (a weekend,
   * a day that is already done).
   */
  private watchOperations(): void {
    this.unsubscribeOperations?.();
    let runStateBefore: string | null = null;
    this.unsubscribeOperations = this.plugin.operations.subscribe((active) => {
      if (!this.isOpen) return;
      const running = active.some((operation) => operation.kind === "daily-run");
      if (running && runStateBefore === null) {
        runStateBefore = this.runStateSignature();
        this.lastDailyRunSyncSignature = null;
      }
      if (!running && runStateBefore !== null) {
        const changed = runStateBefore !== this.runStateSignature();
        runStateBefore = null;
        if (changed) {
          this.runDetached(
            this.refreshFromVault({ fromDailyRun: true }),
            "refresh after the daily run",
          );
          return;
        }
      }
      this.refreshStatusLine();
    });
  }

  private runStateSignature(): string {
    return JSON.stringify(this.plugin.stateStore.snapshot());
  }

  private async reloadIndex(options?: {
    forceFullSync?: boolean;
    fromDailyRun?: boolean;
  }): Promise<void> {
    const forceFullSync = options?.forceFullSync === true;
    const fromDailyRun = options?.fromDailyRun === true;
    if (this.reloadInFlight) {
      // A manual run finishes by triggering watchOperations (full vault sync)
      // right before the caller awaits reloadIndex(); join that in-flight pass
      // instead of kicking off a duplicate scan.
      if (!forceFullSync && this.reloadActiveFromDailyRun) {
        return this.reloadInFlight;
      }
      this.reloadQueued = true;
      if (forceFullSync) this.reloadQueuedForceFullSync = true;
      if (fromDailyRun) {
        this.reloadQueuedFromDailyRun = true;
        this.lastDailyRunSyncSignature = this.runStateSignature();
      } else {
        this.lastDailyRunSyncSignature = null;
      }
      return this.reloadInFlight;
    }

    let nextForceFullSync = forceFullSync;
    let nextFromDailyRun = fromDailyRun;
    const run = (async () => {
      try {
        for (;;) {
          const currentForceFullSync = nextForceFullSync;
          const currentFromDailyRun = nextFromDailyRun;
          this.reloadQueued = false;
          this.reloadQueuedForceFullSync = false;
          this.reloadQueuedFromDailyRun = false;
          this.reloadActiveFromDailyRun = currentFromDailyRun;
          if (currentForceFullSync) {
            this.lastSyncedHistoryPaths = null;
          }
          if (currentFromDailyRun) {
            this.lastDailyRunSyncSignature = this.runStateSignature();
          } else {
            this.lastDailyRunSyncSignature = null;
          }
          const seq = ++this.reloadSeq;
          await this.performReloadIndex(seq);
          if (!this.reloadQueued) break;
          if (this.hasBeenOpened && !this.isOpen) break;
          nextForceFullSync = this.reloadQueuedForceFullSync;
          nextFromDailyRun = this.reloadQueuedFromDailyRun;
        }
      } finally {
        this.reloadInFlight = null;
        this.reloadActiveFromDailyRun = false;
      }
    })();
    this.reloadInFlight = run;
    return run;
  }

  private async performReloadIndex(seq: number): Promise<void> {
    this.indexReady = false;
    if (this.isOpen) this.renderLoading();
    try {
      this.runDetached(
        this.refreshRecentDatesForForeground(),
        "refresh recent arXiv dates",
      );
      const allFiles = this.plugin.app.vault.getMarkdownFiles();
      const dailyDir = normalizeVaultPath(this.plugin.settings.output.dailyDir);
      const papersDir = normalizeVaultPath(this.plugin.settings.output.papersDir);
      const markdownFiles = filterDashboardMarkdownFiles(
        allFiles,
        dailyDir,
        papersDir,
      );
      this.plugin.logger.info(
        `dashboard: scanning ${markdownFiles.length}/${allFiles.length} files (${dailyDir}, ${papersDir})`,
      );
      const historyPaths = dashboardHistoryPathSet(
        markdownFiles,
        dailyDir,
        papersDir,
      );
      const store = this.plugin.buildPaperIndex();
      let index: Awaited<ReturnType<typeof store.load>>;
      if (
        shouldSkipDashboardHistorySync(
          this.lastSyncedHistoryPaths,
          historyPaths,
          this.entries.length,
        )
      ) {
        // The markdown files are unchanged, so the vault scan is skipped. The
        // index is not: papers.json also changes without any markdown change
        // (PDF downloads, marks set from commands or another window), so it is
        // always read again.
        this.plugin.logger.info(
          `dashboard: skipped history sync for ${historyPaths.size} unchanged managed history files`,
        );
        index = await store.load();
      } else {
        index = await syncDashboardHistory({
          vault: this.plugin.app.vault,
          store,
          output: this.plugin.settings.output,
          topics: this.plugin.settings.arxiv.topics,
          markdownFiles,
          logger: this.plugin.logger,
        });
        if (seq !== this.reloadSeq || (this.hasBeenOpened && !this.isOpen)) {
          return;
        }
        this.lastSyncedHistoryPaths = historyPaths;
      }
      if (seq !== this.reloadSeq || (this.hasBeenOpened && !this.isOpen)) {
        return;
      }
      this.entries = Object.values(index.papers);
      this.pruneSelectedIds(new Set(this.entries.map((entry) => entry.arxivId)));
      try {
        this.searchIndex = new PaperSearchIndex(this.entries);
      } catch (e) {
        this.searchIndex = null;
        this.plugin.logger.warn("dashboard: local search index construction failed; using substring fallback", e);
      }
      this.loadDetailSummaries(this.entries);
      this.dailyReports = this.loadDailyReports(this.entries, markdownFiles);
      this.calendarMonth ??= this.todayDate().slice(0, 7);
      await this.refreshCalendarDailyReports(
        this.calendarMonth ?? this.todayDate().slice(0, 7),
      );
      if (seq !== this.reloadSeq || (this.hasBeenOpened && !this.isOpen)) {
        return;
      }
      this.error = null;
    } catch (e) {
      if (seq !== this.reloadSeq || (this.hasBeenOpened && !this.isOpen)) {
        return;
      }
      this.entries = [];
      this.selectedIds.clear();
      this.searchIndex = null;
      this.dailyReports = [];
      this.calendarDailyReports = new Map();
      this.detailSummaryIds = new Set();
      this.detailSummaryPaths = new Map();
      this.error = (e as Error).message;
    }
    if (seq !== this.reloadSeq) return;
    // The index is now the source for this frame; a foreground recent-dates
    // refresh may repaint over it from here on.
    this.indexReady = true;
    if (!this.isOpen) return;
    this.render();
  }

  private async refreshRecentDatesForForeground(): Promise<void> {
    let before = this.recentDatesRenderKey();
    const result = await this.plugin.recentDates.refreshWithin(
      RECENT_DATES_FOREGROUND_TIMEOUT_MS,
    );
    this.recentDatesNotice = result.timedOut
      ? recentDatesFallbackNotice(result.snapshot.refreshedAt)
      : result.snapshot.error
        ? `arXiv recent dates partially refreshed: ${result.snapshot.error}`
        : null;
    // reloadIndex() renders as soon as the local index scan finishes, which is
    // usually before this network refresh returns. Repaint whenever the cache
    // or the notice actually changed, including the normal completed path and
    // the timeout fallback notice; an unchanged snapshot keeps the first
    // render as the only one.
    this.renderRecentDatesIfChanged(before);
    if (result.completed) return;
    // The timeout notice is now on screen; compare the background completion
    // against what is displayed, not against the pre-timeout key, or clearing
    // the notice can be mistaken for "no change".
    before = this.recentDatesRenderKey();

    const refresh = result.refresh
      .then((snapshot) => {
        this.recentDatesNotice = snapshot.error
          ? `arXiv recent dates partially refreshed: ${snapshot.error}`
          : null;
        this.renderRecentDatesIfChanged(before);
      })
      .catch((e) => {
        this.recentDatesNotice = `arXiv recent dates refresh failed: ${(e as Error).message}`;
        this.renderRecentDatesIfChanged(before);
      })
      .finally(() => {
        if (this.recentDatesRefresh === refresh) {
          this.recentDatesRefresh = null;
        }
      });
    this.recentDatesRefresh = refresh;
  }

  /** Everything the calendar and its recent-dates notice are drawn from. */
  private recentDatesRenderKey(): string {
    const snapshot = this.plugin.recentDates.snapshot();
    return [
      snapshot.status,
      snapshot.refreshedAt,
      snapshot.error ?? "",
      [...snapshot.dates].sort().join(","),
      this.recentDatesNotice ?? "",
    ].join("\u0000");
  }

  private renderRecentDatesIfChanged(before: string): void {
    // A repaint before the initial scan finishes would replace Loading with
    // an empty-state frame; reloadIndex's own render will include this data.
    if (!this.isOpen || !this.indexReady || this.recentDatesRenderKey() === before) return;
    // Patch only the notice and calendar so background recent-dates updates
    // never destroy the Search input, drop debounced keystrokes, steal focus,
    // or close active dropdowns/date pickers.
    if (this.patchRecentDatesUI()) return;
    this.render();
  }

  private patchRecentDatesUI(): boolean {
    if (
      !this.recentDatesNoticeHostEl ||
      !this.calendarPanelEl ||
      !this.contentEl.contains(this.recentDatesNoticeHostEl) ||
      !this.contentEl.contains(this.calendarPanelEl)
    ) {
      return false;
    }
    this.renderRecentDatesNotice(this.recentDatesNoticeHostEl);
    this.calendarPanelEl.empty();
    this.renderDailyCalendar(this.calendarPanelEl);
    return true;
  }

  private loadDetailSummaries(entries: DashboardRow["entry"][]): void {
    const refs = collectIndexedDetailSummaryRefs(entries);
    this.detailSummaryIds = refs.ids;
    this.detailSummaryPaths = refs.paths;
  }

  private loadDailyReports(
    entries: DashboardRow["entry"][],
    markdownFiles: DashboardMarkdownFile[] = this.plugin.app.vault.getMarkdownFiles(),
  ): DailyReportDay[] {
    const dailyDir = normalizeVaultPath(this.plugin.settings.output.dailyDir);
    const byDate = new Map<string, DailyReportDay>();

    for (const file of markdownFiles) {
      const path = normalizeVaultPath(file.path);
      const date = dailyDateFromPath(path, dailyDir);
      if (!date) continue;
      byDate.set(date, {
        date,
        path,
        papers: 0,
        starred: 0,
      });
    }

    const counted = new Set<string>();
    for (const entry of entries) {
      for (const reportPath of entry.dailyReports) {
        const path = normalizeVaultPath(reportPath);
        const date = dailyDateFromPath(path, dailyDir);
        if (!date) continue;
        const report = byDate.get(date);
        if (!report) continue;
        const countKey = `${date}:${entry.arxivId}`;
        if (counted.has(countKey)) continue;
        counted.add(countKey);
        report.papers += 1;
        if (isStarredEntry(entry)) report.starred += 1;
      }
    }

    return [...byDate.values()].sort((a, b) => a.date.localeCompare(b.date));
  }

  private async refreshCalendarDailyReports(month: string): Promise<void> {
    this.calendarDailyReports = await this.buildCalendarDailyReports(month);
  }

  private async buildCalendarDailyReports(month: string): Promise<Map<string, DailyReportDay>> {
    return await buildCalendarDailyReportMap({
      month,
      scannedReports: this.dailyReports,
      normalizePath: normalizeVaultPath,
    });
  }

  private refreshCalendarMonth(month: string): void {
    const token = ++this.calendarRefreshSeq;
    this.calendarMonth = month;
    void this.buildCalendarDailyReports(month)
      .then((reports) => {
        if (!this.isOpen || token !== this.calendarRefreshSeq || this.calendarMonth !== month) return;
        this.calendarDailyReports = reports;
        if (this.calendarPanelEl && this.contentEl.contains(this.calendarPanelEl)) {
          this.calendarPanelEl.empty();
          this.renderDailyCalendar(this.calendarPanelEl);
          return;
        }
        this.render();
      })
      .catch((e) => {
        if (token !== this.calendarRefreshSeq || this.calendarMonth !== month) return;
        this.plugin.logger.warn("dashboard: calendar month refresh failed", e);
      });
  }

  private renderLoading(): void {
    const { contentEl } = this;
    this.recentDatesNoticeHostEl = null;
    this.calendarPanelEl = null;
    this.searchInputEl = null;
    this.batchEl = null;
    this.statsEl = null;
    this.resultsEl = null;
    this.libraryResultsEl = null;
    contentEl.empty();
    contentEl.addClass("arxiv-daily-dashboard");
    this.renderHeader(contentEl);
    contentEl.createDiv({
      cls: "arxiv-daily-dashboard__state",
      text: "Loading…",
    });
  }

  private render(): void {
    const { contentEl } = this;
    const ownerDoc = contentEl.ownerDocument;
    const prevSearch = this.searchInputEl;
    const restoreSearchFocus = Boolean(
      prevSearch && ownerDoc?.activeElement === prevSearch,
    );
    const prevSelectionStart = restoreSearchFocus ? prevSearch?.selectionStart ?? null : null;
    const prevSelectionEnd = restoreSearchFocus ? prevSearch?.selectionEnd ?? null : null;
    const hadPendingSearchDebounce = this.searchDebounceTimer !== null;
    if (prevSearch && contentEl.contains(prevSearch) && hadPendingSearchDebounce) {
      this.pendingSearchDraft = prevSearch.value;
    }

    contentEl.empty();
    contentEl.addClass("arxiv-daily-dashboard");
    this.renderHeader(contentEl);

    if (this.error) {
      this.recentDatesNoticeHostEl = null;
      this.calendarPanelEl = null;
      this.searchInputEl = null;
      this.batchEl = null;
      this.statsEl = null;
      this.resultsEl = null;
      this.libraryResultsEl = null;
      this.renderErrorToolbar(contentEl);
      contentEl.createDiv({
        cls: "arxiv-daily-dashboard__state arxiv-daily-dashboard__state--error",
        text: `Failed to load paper index: ${this.error}`,
      });
      return;
    }

    const result = queryDashboard(this.entries, this.query, {
      detailSummaryIds: this.detailSummaryIds,
      searchIndex: this.searchIndex,
      topics: this.plugin.settings.arxiv.topics,
    });
    this.renderToolbar(contentEl, result);
    this.recentDatesNoticeHostEl = contentEl.createDiv();
    this.renderRecentDatesNotice(this.recentDatesNoticeHostEl);

    const overview = contentEl.createDiv({
      cls: "arxiv-daily-dashboard__overview",
    });
    const filterPanel = overview.createDiv({
      cls: "arxiv-daily-dashboard__overview-main",
    });
    const calendarPanel = overview.createDiv({
      cls: "arxiv-daily-dashboard__overview-calendar",
    });
    this.calendarPanelEl = calendarPanel;
    this.renderFilters(filterPanel, {
      resumePendingDebounce: hadPendingSearchDebounce,
      restoreFocus: restoreSearchFocus
        ? { start: prevSelectionStart, end: prevSelectionEnd }
        : undefined,
    });
    this.statsEl = filterPanel.createDiv();
    this.renderDailyCalendar(calendarPanel);

    this.batchEl = contentEl.createDiv();
    this.resultsEl = contentEl.createDiv();
    this.libraryResultsEl = contentEl.createDiv({
      cls: "arxiv-daily-dashboard__library-results",
    });
    this.renderCurrentResults(result);
    this.refreshLibrarySearch();
  }

  private renderRecentDatesNotice(hostEl: HTMLElement): void {
    hostEl.empty();
    hostEl.hidden = !this.recentDatesNotice;
    if (!this.recentDatesNotice) return;
    hostEl.createDiv({
      cls: "arxiv-daily-dashboard__notice",
      text: this.recentDatesNotice,
    });
  }

  private renderCurrentResults(
    precomputed?: ReturnType<typeof queryDashboard>,
  ): void {
    if (!this.statsEl || !this.batchEl || !this.resultsEl) return;
    const result = precomputed ?? this.currentQueryResult();
    this.pruneSelectedIds(new Set(result.rows.map((row) => row.arxivId)));
    this.statsEl.empty();
    this.batchEl.empty();
    this.resultsEl.empty();
    const page = paginateDashboardRows(
      result.rows,
      this.currentPage,
      this.pageSize,
    );
    this.currentPage = page.currentPage;
    this.renderStats(this.statsEl, result);
    this.renderBatchControls(this.batchEl, page, result.rows);
    if (result.rows.length === 0) {
      this.renderEmptyState(this.resultsEl, result);
      return;
    }
    this.renderTable(this.resultsEl, page.rows);
    this.renderPaginationControls(this.resultsEl, page);
  }

  private renderEmptyState(
    contentEl: HTMLElement,
    result: ReturnType<typeof queryDashboard>,
  ): void {
    const setup = getSetupStatus(
      this.plugin.settings,
      {},
    );
    const state = contentEl.createDiv({
      cls: "arxiv-daily-dashboard__state arxiv-daily-dashboard__empty",
    });

    if (!setup.readyToRun && this.entries.length === 0) {
      state.createDiv({
        cls: "arxiv-daily-dashboard__empty-title",
        text: "Finish setup in Settings",
      });
      state.createDiv({
        cls: "arxiv-daily-dashboard__empty-desc",
        text: "Connect AI, choose paper sources, and describe your research interests, then generate your first report.",
      });
      if (setup.reasons.length > 0) {
        const reasons = state.createEl("ul", {
          cls: "arxiv-daily-dashboard__empty-list",
        });
        for (const reason of setup.reasons) {
          reasons.createEl("li", { text: reason });
        }
      }
      const actions = this.createEmptyActions(state);
      this.createEmptyActionButton(actions, "settings", "Open Settings", (button) => {
        button.disabled = true;
        this.openSettings();
        button.disabled = false;
      });
      return;
    }

    if (this.entries.length === 0) {
      state.createDiv({
        cls: "arxiv-daily-dashboard__empty-title",
        text: "No papers indexed yet",
      });
      state.createDiv({
        cls: "arxiv-daily-dashboard__empty-desc",
        text: "Run today or run pending dates to create daily reports and populate this Dashboard.",
      });
      const actions = this.createEmptyActions(state);
      this.createEmptyActionButton(actions, "play", "Run today", (button) => {
        void this.runControlAction(button, () => this.runToday());
      });
      this.createEmptyActionButton(actions, "layers", "Run pending", (button) => {
        void this.runControlAction(button, () => this.runAllPending());
      });
      return;
    }

    if (this.hasActiveFilters()) {
      state.createDiv({
        cls: "arxiv-daily-dashboard__empty-title",
        text: "No papers match these filters",
      });
      state.createDiv({
        cls: "arxiv-daily-dashboard__empty-desc",
        text: "Reset filters to return to the current reading list.",
      });
      const actions = this.createEmptyActions(state);
      this.createEmptyActionButton(actions, "rotate-ccw", "Reset Filters", () => {
        this.resetFilters();
      });
      return;
    }

    if ((this.query.tab ?? "starred") === "starred" && result.tabCounts.all > 0) {
      state.createDiv({
        cls: "arxiv-daily-dashboard__empty-title",
        text: "No starred papers yet",
      });
      state.createDiv({
        cls: "arxiv-daily-dashboard__empty-desc",
        text: "Star the papers worth returning to. Use All to browse everything already indexed.",
      });
      const actions = this.createEmptyActions(state);
      this.createEmptyActionButton(actions, "list", "Show All", () => {
        this.switchTab("all");
      });
      return;
    }

    state.createDiv({
      cls: "arxiv-daily-dashboard__empty-title",
      text: "No papers in this view",
    });
    state.createDiv({
      cls: "arxiv-daily-dashboard__empty-desc",
      text: "Run arXiv Daily again or adjust your topic settings if this looks unexpected.",
    });
  }

  private createEmptyActions(parent: HTMLElement): HTMLElement {
    return parent.createDiv({
      cls: "arxiv-daily-dashboard__empty-actions",
    });
  }

  private createEmptyActionButton(
    parent: HTMLElement,
    icon: string,
    label: string,
    onClick: (button: HTMLButtonElement) => void,
  ): HTMLButtonElement {
    const button = parent.createEl("button", {
      cls: "arxiv-daily-dashboard__empty-action",
      attr: { type: "button" },
    });
    setIcon(button, icon);
    button.createSpan({ text: label });
    button.addEventListener("click", () => onClick(button));
    return button;
  }

  private hasActiveFilters(): boolean {
    return Boolean(
      this.query.search ||
        (this.query.topics?.length ?? 0) > 0 ||
        (this.query.statuses?.length ?? 0) > 0 ||
        (this.query.priorities?.length ?? 0) > 0 ||
        this.query.dateFrom ||
        this.query.dateTo ||
        this.query.detailSummary != null,
    );
  }

  private resetFilters(): void {
    this.pendingSearchDraft = null;
    this.clearSearchDebounce();
    this.selectedIds.clear();
    this.query = {
      tab: this.query.tab ?? "starred",
      ...(this.query.sort ? { sort: this.query.sort } : {}),
    };
    this.currentPage = 0;
    this.render();
  }

  private openSettings(): void {
    this.plugin.logger.info("dashboard: open settings requested");
    const settings = (this.plugin.app as AppWithSettingsApi).setting;
    if (settings?.open && settings?.openTabById) {
      settings.open();
      settings.openTabById(this.plugin.manifest.id);
      return;
    }
    this.notice("Open Settings → Community plugins → arXiv Daily.");
  }

  private createSettingsButton(parent: HTMLElement): void {
    appendSettingsButton(parent, () => this.openSettings());
  }

  private renderHeader(contentEl: HTMLElement): void {
    const header = contentEl.createDiv({
      cls: "arxiv-daily-dashboard__header",
    });
    const titleGroup = header.createDiv({
      cls: "arxiv-daily-dashboard__header-main",
    });
    titleGroup.createEl("h2", { text: "Reading dashboard" });
    this.statusLineEl = titleGroup.createDiv({
      cls: "arxiv-daily-dashboard__status-line",
      text: this.headerStatusText(),
    });
  }

  private headerStatusText(): string {
    return dashboardHeaderStatusText({
      isRunning: this.plugin.operations.snapshot().length > 0,
      lastCompletedDate: latestCompletedRunDate(
        this.plugin.stateStore.snapshot(),
      ),
    });
  }

  private refreshStatusLine(): void {
    if (this.statusLineEl) this.statusLineEl.textContent = this.headerStatusText();
  }

  private renderErrorToolbar(contentEl: HTMLElement): void {
    const toolbar = contentEl.createDiv({
      cls: "arxiv-daily-dashboard__toolbar arxiv-daily-dashboard__toolbar--error",
    });
    const actions = toolbar.createDiv({
      cls: "arxiv-daily-dashboard__toolbar-actions",
    });
    this.createToolbarButton(
      actions,
      "refresh-cw",
      "Retry",
      "Retry loading dashboard",
      (button) => {
        void this.runControlAction(button, () => this.reloadIndex());
      },
    );
    this.createSettingsButton(actions);
  }

  private renderToolbar(
    contentEl: HTMLElement,
    result: ReturnType<typeof queryDashboard>,
  ): void {
    const toolbar = contentEl.createDiv({
      cls: "arxiv-daily-dashboard__toolbar",
    });
    const tabs = toolbar.createDiv({
      cls: "arxiv-daily-dashboard__tabs",
    });
    const active = this.query.tab ?? "starred";
    for (const tab of DASHBOARD_TABS) {
      const button = tabs.createEl("button", {
        cls: "arxiv-daily-dashboard__tab",
        attr: {
          type: "button",
          "aria-pressed": String(tab.id === active),
          "data-tab": tab.id,
        },
      });
      if (tab.id === active) button.addClass("is-active");
      button.createSpan({ text: tab.label });
      button.createSpan({
        cls: "arxiv-daily-dashboard__tab-count",
        text: String(result.tabCounts[tab.id]),
      });
      button.addEventListener("click", () => {
        this.switchTab(tab.id);
      });
    }
    this.renderToolbarFilter(
      tabs,
      "Detail summary",
      this.query.detailSummary === true,
      this.countToolbarFilter((entry) =>
        this.detailSummaryIds.has(entry.arxivId),
      ),
      () => {
        this.selectedIds.clear();
        this.query = {
          ...this.query,
          detailSummary:
            this.query.detailSummary === true ? undefined : true,
        };
        this.currentPage = 0;
        this.renderCurrentResults();
        return this.query.detailSummary === true;
      },
    );

    const actions = toolbar.createDiv({
      cls: "arxiv-daily-dashboard__toolbar-actions",
    });
    this.createToolbarButton(
      actions,
      "refresh-cw",
      "Refresh",
      "Refresh dashboard",
      (button) => {
        void this.runControlAction(button, () => this.reloadIndex());
      },
    );
    this.createToolbarButton(
      actions,
      "play",
      "Run today",
      "Run today",
      (button) => {
        void this.runControlAction(button, () => this.runToday());
      },
    );
    this.createToolbarButton(
      actions,
      "file-text",
      "Summarize by ID",
      "Summarize paper by arXiv ID",
      () => {
        this.runDetached(
          this.runDashboardCommand("summarize-by-id", false),
          "open summarize-by-ID command",
        );
      },
    );
    this.createToolbarButton(
      actions,
      "more-horizontal",
      "More",
      "More arXiv Daily actions",
      (_button, evt) => this.showMoreMenu(evt),
    );
    this.createSettingsButton(actions);
  }

  /**
   * Single tab-switch path for the toolbar and empty-state shortcuts: resets
   * paging, keeps the tab aria/active state and toolbar filter counts in sync,
   * then repaints the results.
   */
  private switchTab(tab: DashboardTab, tabs?: HTMLElement): void {
    this.selectedIds.clear();
    this.query = { ...this.query, tab };
    this.currentPage = 0;
    const tabBar = tabs ?? this.contentEl.querySelector<HTMLElement>(
      ".arxiv-daily-dashboard__tabs",
    );
    if (tabBar) {
      this.updateTabButtonState(tabBar);
      this.updateToolbarFilterCounts(tabBar);
    }
    this.renderCurrentResults();
  }

  private updateTabButtonState(tabs: HTMLElement): void {
    const active = this.query.tab ?? "starred";
    const buttons = Array.from(
      tabs.querySelectorAll<HTMLButtonElement>(
        ".arxiv-daily-dashboard__tab",
      ),
    );
    for (const button of buttons) {
      const isActive = button.getAttribute("data-tab") === active;
      button.toggleClass("is-active", isActive);
      button.setAttribute("aria-pressed", String(isActive));
    }
  }

  private updateToolbarFilterCounts(tabs: HTMLElement): void {
    const countEl = tabs.querySelector<HTMLElement>(
      ".arxiv-daily-dashboard__tab--filter .arxiv-daily-dashboard__tab-count",
    );
    if (!countEl) return;
    countEl.textContent = String(
      this.countToolbarFilter((entry) =>
        this.detailSummaryIds.has(entry.arxivId),
      ),
    );
  }

  private renderDailyCalendar(contentEl: HTMLElement): void {
    const section = contentEl.createEl("section", {
      cls: "arxiv-daily-dashboard__calendar",
    });
    const header = section.createDiv({
      cls: "arxiv-daily-dashboard__calendar-header",
    });
    header.createEl("h3", { text: "Daily reports" });

    const controls = header.createDiv({
      cls: "arxiv-daily-dashboard__calendar-controls",
    });
    const today = this.todayDate();
    const todayMonth = today.slice(0, 7);
    const month =
      this.calendarMonth ?? latestReportMonth(this.dailyReports) ?? todayMonth;
    const todayButton = controls.createEl("button", {
      cls: "arxiv-daily-dashboard__calendar-today",
      text: "Today",
      attr: {
        type: "button",
        "aria-label": "Go to current month",
      },
    });
    const prev = controls.createEl("button", {
      cls: "clickable-icon",
      attr: { type: "button", "aria-label": "Previous month" },
    });
    setIcon(prev, "chevron-left");
    controls.createSpan({
      cls: "arxiv-daily-dashboard__calendar-month",
      text: month || "No reports",
    });
    const next = controls.createEl("button", {
      cls: "clickable-icon",
      attr: { type: "button", "aria-label": "Next month" },
    });
    setIcon(next, "chevron-right");

    if (!month) {
      todayButton.disabled = true;
      prev.disabled = true;
      next.disabled = true;
      section.createDiv({
        cls: "arxiv-daily-dashboard__state",
        text: "No daily reports found.",
      });
      return;
    }

    todayButton.disabled = month === todayMonth;
    todayButton.addEventListener("click", () => {
      this.refreshCalendarMonth(todayMonth);
    });
    prev.addEventListener("click", () => {
      const nextMonth = shiftMonth(month, -1);
      this.refreshCalendarMonth(nextMonth);
    });
    next.addEventListener("click", () => {
      const nextMonth = shiftMonth(month, 1);
      this.refreshCalendarMonth(nextMonth);
    });

    const weekdays = section.createDiv({
      cls: "arxiv-daily-dashboard__calendar-weekdays",
    });
    for (const label of ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]) {
      weekdays.createSpan({ text: label });
    }

    const grid = section.createDiv({
      cls: "arxiv-daily-dashboard__calendar-grid",
    });

    // Use the new buildCalendarCells method
    for (const cell of this.buildCalendarCells(month)) {
      const interactive =
        cell.state === "runnable" ||
        ((cell.state === "has-report" || cell.state === "no-relevant-papers") &&
          Boolean(cell.report));
      const day = grid.createEl(interactive ? "button" : "span", {
        cls: this.getCalendarCellClasses(cell),
      });
      if (interactive) day.setAttribute("type", "button");
      const ariaLabel = this.getCalendarCellAriaLabel(cell);
      if (ariaLabel) {
        day.setAttribute("aria-label", ariaLabel);
        day.setAttribute("title", ariaLabel);
      }

      if (!cell.date) {
        day.setAttribute("aria-hidden", "true");
        day.addClass("is-empty");
        continue;
      }

      day.createSpan({
        cls: "arxiv-daily-dashboard__calendar-day-number",
        text: String(Number(cell.date.slice(-2))),
      });

      if (cell.date === today) day.addClass("is-today");

      if (!isButtonElement(day)) {
        if (cell.state === "no-relevant-papers") {
          day.createSpan({ cls: "arxiv-daily-dashboard__calendar-day-count", text: "0" });
        }
        continue;
      }
      switch (cell.state) {
        case "has-report":
          this.renderReportCell(day, cell);
          break;
        case "no-relevant-papers":
          this.renderNoRelevantPapersCell(day, cell);
          break;
        case "runnable":
          this.renderRunnableCell(day, cell);
          break;
      }
    }
  }

  private renderToolbarFilter(
    parent: HTMLElement,
    label: string,
    active: boolean,
    count: number,
    onClick: () => boolean,
  ): void {
    const button = parent.createEl("button", {
      cls: "arxiv-daily-dashboard__tab arxiv-daily-dashboard__tab--filter",
      attr: {
        type: "button",
        "aria-pressed": String(active),
      },
    });
    if (active) button.addClass("is-active");
    button.createSpan({ text: label });
    button.createSpan({
      cls: "arxiv-daily-dashboard__tab-count",
      text: String(count),
    });
    button.addEventListener("click", () => {
      const isActive = onClick();
      button.toggleClass("is-active", isActive);
      button.setAttribute("aria-pressed", String(isActive));
    });
  }

  private countToolbarFilter(
    predicate: (entry: DashboardRow["entry"]) => boolean,
  ): number {
    const active = this.query.tab ?? "starred";
    return this.entries.filter((entry) => {
      if (active === "starred" && !isStarredEntry(entry)) return false;
      if (active === "all" && entry.status === "ignored") return false;
      return predicate(entry);
    }).length;
  }

  private todayDate(): string {
    return formatDate(
      todayInTz(new Date(), this.plugin.settings.arxiv.timezone),
    );
  }

  private getLookbackDates(): Set<string> {
    const dates = new Set<string>();
    const timezone = this.plugin.settings.arxiv.timezone;
    const today = todayInTz(new Date(), timezone);

    for (let i = 0; i < LOOKBACK_DAYS; i++) {
      const date = daysBefore(today, i, timezone);
      if (!isWeekendDate(date, timezone)) {
        dates.add(formatDate(date));
      }
    }

    return dates;
  }

  private isRunnable(
    date: string,
    runState: RunStateEntry | undefined,
    hasDailyReport: boolean,
  ): boolean {
    const today = this.todayDate();
    const parsed = parseCalendarDate(date);
    const settings = this.plugin.settings;

    return isCalendarRunWhitelisted({
      date,
      today,
      now: new Date(),
      timezone: settings.arxiv.timezone,
      runAtLocal: settings.schedule.runAtLocal,
      runUntilLocal: settings.schedule.runUntilLocal,
      inLookback: this.getLookbackDates().has(date),
      isWeekend: parsed ? isWeekendDate(parsed, settings.arxiv.timezone) : false,
      hasDailyReport,
      recentDates: this.plugin.recentDates.snapshot().dates,
      runState,
    });
  }

  private getCalendarEmptyReason(date: string): CalendarEmptyReason {
    return resolveCalendarEmptyReason({
      date,
      today: this.todayDate(),
      trackingStartDate: this.getTrackingStartDate(),
      recentDates: this.plugin.recentDates.snapshot().dates,
    });
  }

  private getTrackingStartDate(): string {
    const candidates = [
      ...this.dailyReports.map((report) => report.date),
      ...Object.keys(this.plugin.stateStore.snapshot()),
    ].sort();
    return candidates[0] ?? this.todayDate();
  }

  private buildCalendarCells(month: string): CalendarCell[] {
    const cells: CalendarCell[] = [];
    const byDate = this.calendarDailyReports;
    const runState = this.plugin.stateStore.snapshot();

    for (const cellDate of calendarCells(month)) {
      if (!cellDate.date) {
        cells.push({ date: null, state: "empty", emptyReason: "blank" });
        continue;
      }

      const report = byDate.get(cellDate.date);
      const dateRunState = runState[cellDate.date];
      const resolution = resolveCalendarCellState({
        report,
        runnable: this.isRunnable(cellDate.date, dateRunState, Boolean(report)),
        runState: dateRunState,
        emptyReason: this.getCalendarEmptyReason(cellDate.date),
      });

      cells.push({
        date: cellDate.date,
        state: resolution.state,
        emptyReason: resolution.emptyReason,
        failureReason:
          dateRunState?.status === "failed_permanent" ? dateRunState.error : undefined,
        report,
      });
    }

    return cells;
  }

  private getCalendarCellClasses(cell: CalendarCell): string {
    const classes = ["arxiv-daily-dashboard__calendar-day"];

    if (!cell.date) {
      classes.push("is-empty");
    } else if (cell.state === "has-report") {
      classes.push("has-report");
    } else if (cell.state === "no-relevant-papers") {
      classes.push("has-report");
      classes.push("no-relevant-papers");
    } else if (cell.state === "runnable") {
      classes.push("is-runnable");
    }

    return classes.join(" ");
  }

  private getCalendarCellAriaLabel(cell: CalendarCell): string | undefined {
    return calendarCellAriaLabel(cell);
  }

  private renderRunnableCell(button: HTMLButtonElement, cell: CalendarCell): void {
    button.addClass("is-runnable");

    // Play icon
    const icon = button.createSpan({
      cls: "arxiv-daily-dashboard__calendar-day-icon",
    });
    setIcon(icon, "play");

    // Click handler to run
    button.addEventListener("click", () => {
      void this.runControlAction(button, () =>
        this.runDateFromCalendar(cell.date!),
      );
    });
  }

  private renderNoRelevantPapersCell(button: HTMLButtonElement, cell: CalendarCell): void {
    button.addClass("has-report");
    button.addClass("no-relevant-papers");

    // Show "0" as the count
    button.createSpan({
      cls: "arxiv-daily-dashboard__calendar-day-count",
      text: "0",
    });

    // Click handler to open the report
    if (cell.report) {
      button.addEventListener("click", () => {
        this.runDetached(
          openMarkdownFileOnce(this.plugin.app, cell.report!.path),
          "open daily report",
        );
      });
    }
  }

  private renderReportCell(button: HTMLButtonElement, cell: CalendarCell): void {
    if (!cell.report) return;

    button.addClass("has-report");
    button.createSpan({
      cls: "arxiv-daily-dashboard__calendar-day-count",
      text: String(cell.report.papers),
    });
    button.addEventListener("click", () => {
      this.runDetached(
        openMarkdownFileOnce(this.plugin.app, cell.report!.path),
        "open daily report",
      );
    });
  }

  private async runDateFromCalendar(date: string): Promise<void> {
    const setup = getSetupStatus(
      this.plugin.settings,
      {},
    );
    if (!setup.readyToRun) {
      logSetupStatus(this.plugin.logger, "dashboard calendar run blocked", setup);
      this.notice("arXiv Daily: Please complete setup first");
      this.openSettings();
      return;
    }

    try {
      const result = await runManualDate(this.plugin, date, {
        notice: (message, timeoutMs) => this.notice(message, timeoutMs),
        runningMessage: `arXiv Daily: running for ${date}…`,
        run: async () => {
          await this.plugin.recentDates.refresh();
          this.plugin.logger.info(`dashboard: manual calendar run requested for ${date}`);
          return this.plugin.scheduler.runForDateNow(date, { trigger: "calendar" });
        },
      });
      if (!result) return;
      this.notice(`arXiv Daily ${date}: ${describeResult(result)}`);
    } finally {
      // Refresh dashboard
      await this.reloadIndex();
    }
  }

  private renderStats(
    contentEl: HTMLElement,
    result: ReturnType<typeof queryDashboard>,
  ): void {
    const stats = contentEl.createDiv({
      cls: "arxiv-daily-dashboard__stats",
    });
    const items = [
      ["Shown", result.stats.total],
      ["This week", result.stats.weekAdded],
      ["Starred", result.stats.starred],
      ["Details", result.rows.filter((row) => row.hasDetailSummary).length],
    ] as const;

    for (const [label, value] of items) {
      const item = stats.createDiv({
        cls: "arxiv-daily-dashboard__stat",
      });
      item.createSpan({
        cls: "arxiv-daily-dashboard__stat-value",
        text: String(value),
      });
      item.createSpan({
        cls: "arxiv-daily-dashboard__stat-label",
        text: label,
      });
    }
  }

  private renderFilters(
    contentEl: HTMLElement,
    options?: {
      resumePendingDebounce?: boolean;
      restoreFocus?: { start: number | null; end: number | null };
    },
  ): void {
    this.clearSearchDebounce();
    const filters = contentEl.createDiv({
      cls: "arxiv-daily-dashboard__filters",
    });

    const searchField = this.createFilterField(
      filters,
      "Search",
      "arxiv-daily-dashboard__filter--search",
    );
    const searchBox = searchField.createDiv({
      cls: "arxiv-daily-dashboard__search-box",
    });
    const search = searchBox.createEl("input", {
      attr: {
        type: "search",
        placeholder: "ID, title, author, topic, summary",
      },
    });
    this.searchInputEl = search;
    const clearButton = searchBox.createEl("button", {
      // clickable-icon is Obsidian's icon-button chrome (no border, no
      // background); the custom class only positions the button inside the
      // search box.
      cls: "clickable-icon arxiv-daily-dashboard__search-clear",
      attr: { type: "button", "aria-label": "Clear search" },
    });
    setIcon(clearButton, "x");
    search.value = this.pendingSearchDraft ?? this.query.search ?? "";
    const scheduleSearchCommit = (): void => {
      this.clearSearchDebounce();
      this.searchDebounceTimer = window.setTimeout(() => {
        this.searchDebounceTimer = null;
        this.pendingSearchDraft = null;
        this.selectedIds.clear();
        this.query = { ...this.query, search: search.value.trim() || undefined };
        this.currentPage = 0;
        this.renderCurrentResults();
        this.refreshLibrarySearch();
      }, DASHBOARD_SEARCH_DEBOUNCE_MS);
    };
    bindSearchClearButton(search, clearButton, () => {
      this.pendingSearchDraft = null;
      this.clearSearchDebounce();
      this.searchDebounceTimer = null;
      this.selectedIds.clear();
      this.query = { ...this.query, search: undefined };
      this.currentPage = 0;
      this.renderCurrentResults();
      this.refreshLibrarySearch();
    });
    search.addEventListener("input", () => {
      this.pendingSearchDraft = search.value;
      scheduleSearchCommit();
    });
    if (options?.resumePendingDebounce) {
      scheduleSearchCommit();
    }
    if (options?.restoreFocus) {
      search.focus();
      const { start, end } = options.restoreFocus;
      if (start !== null && end !== null) {
        try {
          search.setSelectionRange(start, end);
        } catch {
          // Some environments reject setSelectionRange on search inputs.
        }
      }
    }

    const topic = this.createSelect(
      this.createFilterField(
        filters,
        "Topic",
        "arxiv-daily-dashboard__filter--topic",
      ),
      [
        { value: "", label: "Any topic" },
        ...topicOptions(this.entries).map((value) => ({ value, label: value })),
      ],
      this.query.topics?.[0] ?? "",
    );
    topic.addEventListener("change", () => {
      this.selectedIds.clear();
      this.query = {
        ...this.query,
        topics: topic.value ? [topic.value] : undefined,
      };
      this.currentPage = 0;
      this.renderCurrentResults();
    });

    const dateField = this.createFilterField(
      filters,
      "Date",
      "arxiv-daily-dashboard__filter--date-range",
    );
    const dateInputs = dateField.createDiv({
      cls: "arxiv-daily-dashboard__date-range",
    });
    dateInputs.createSpan({
      cls: "arxiv-daily-dashboard__date-range-prefix",
      text: "from",
    });
    const dateFrom = dateInputs.createEl("input", {
      attr: { type: "date", "aria-label": "Date from" },
    });
    dateFrom.value = this.query.dateFrom ?? "";
    dateFrom.addEventListener("change", () => {
      this.selectedIds.clear();
      this.query = {
        ...this.query,
        dateFrom: dateFrom.value || undefined,
      };
      this.currentPage = 0;
      this.renderCurrentResults();
    });
    dateInputs.createSpan({
      cls: "arxiv-daily-dashboard__date-range-separator",
      text: "to",
    });

    const dateTo = dateInputs.createEl("input", {
      attr: { type: "date", "aria-label": "Date to" },
    });
    dateTo.value = this.query.dateTo ?? "";
    dateTo.addEventListener("change", () => {
      this.selectedIds.clear();
      this.query = {
        ...this.query,
        dateTo: dateTo.value || undefined,
      };
      this.currentPage = 0;
      this.renderCurrentResults();
    });

    const resetWrap = filters.createDiv({
      cls: "arxiv-daily-dashboard__filter-reset-wrap",
    });
    const reset = resetWrap.createEl("button", {
      cls: "clickable-icon arxiv-daily-dashboard__filter-reset",
      attr: {
        type: "button",
        "aria-label": "Reset filters",
      },
    });
    setIcon(reset, "rotate-ccw");
    reset.addEventListener("click", () => {
      this.resetFilters();
    });
  }

  private createFilterField(
    parent: HTMLElement,
    label: string,
    cls?: string,
  ): HTMLElement {
    const field = parent.createEl("label", {
      cls: cls
        ? `arxiv-daily-dashboard__filter ${cls}`
        : "arxiv-daily-dashboard__filter",
    });
    field.createSpan({
      cls: "arxiv-daily-dashboard__filter-label",
      text: label,
    });
    return field;
  }

  private createSelect(
    parent: HTMLElement,
    options: Array<{ value: string; label: string }>,
    selected: string,
  ): HTMLSelectElement {
    const select = parent.createEl("select");
    for (const option of options) {
      const el = select.createEl("option", { text: option.label });
      el.value = option.value;
    }
    select.value = selected;
    return select;
  }

  private renderTable(contentEl: HTMLElement, rows: DashboardRow[]): void {
    const scroller = contentEl.createDiv({
      cls: "arxiv-daily-dashboard__table-wrap",
    });
    const table = scroller.createEl("table", {
      cls: "arxiv-daily-dashboard__table",
    });
    const thead = table.createEl("thead");
    const headRow = thead.createEl("tr");
    const selectAllCell = headRow.createEl("th", {
      attr: { scope: "col" },
    });
    const selectAll = selectAllCell.createEl("input", {
      attr: {
        type: "checkbox",
        "aria-label": "Select visible papers",
      },
    });
    const visibleIds = rows.map((row) => row.arxivId);
    const selectedVisible = visibleIds.filter((id) => this.selectedIds.has(id));
    selectAll.checked =
      visibleIds.length > 0 && selectedVisible.length === visibleIds.length;
    selectAll.indeterminate =
      selectedVisible.length > 0 && selectedVisible.length < visibleIds.length;
    selectAll.addEventListener("change", () => {
      for (const id of visibleIds) {
        if (selectAll.checked) this.selectedIds.add(id);
        else this.selectedIds.delete(id);
      }
      for (const checkbox of Array.from(
        tbody.querySelectorAll<HTMLInputElement>("input[type='checkbox']"),
      )) {
        checkbox.checked = selectAll.checked;
      }
      this.updateVisibleSelectionControls(selectAll, visibleIds);
      this.refreshBatchControlsForCurrentPage();
    });

    for (const label of [
      "Star",
      "Title",
      "Topic",
      "Published",
      "Actions",
    ]) {
      headRow.createEl("th", { text: label, attr: { scope: "col" } });
    }

    const tbody = table.createEl("tbody");
    for (const row of rows) {
      const tr = tbody.createEl("tr");
      const selectCell = tr.createEl("td");
      const checkbox = selectCell.createEl("input", {
        attr: {
          type: "checkbox",
          "aria-label": `Select ${row.arxivId}`,
        },
      });
      checkbox.checked = this.selectedIds.has(row.arxivId);
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) this.selectedIds.add(row.arxivId);
        else this.selectedIds.delete(row.arxivId);
        this.updateVisibleSelectionControls(selectAll, visibleIds);
        this.refreshBatchControlsForCurrentPage();
      });

      const markCell = tr.createEl("td");
      this.createStarToggle(markCell, row.entry);

      const titleCell = tr.createEl("td", {
        cls: "arxiv-daily-dashboard__title-cell",
      });
      titleCell.createDiv({
        cls: "arxiv-daily-dashboard__title",
        text: row.title,
      });
      titleCell.createDiv({
        cls: "arxiv-daily-dashboard__meta",
        text: `${row.arxivId} · ${row.authors || "Unknown authors"}`,
      });
      for (const line of dashboardOccurrenceProvenanceLines(row)) {
        titleCell.createDiv({
          cls: "arxiv-daily-dashboard__provenance",
          text: line,
        });
      }

      tr.createEl("td", { text: row.topic });
      tr.createEl("td", { text: row.entry.published || "-" });
      const actionCell = tr.createEl("td", {
        cls: "arxiv-daily-dashboard__actions",
      });
      this.createIconButton(actionCell, "scan-search", "Find similar papers", () => {
        this.openSimilarPapers(row.entry);
      });
      this.createIconButton(
        actionCell,
        row.hasDetailSummary ? "file-text" : "sparkles",
        row.hasDetailSummary
          ? "Open detail summary"
          : "Summarize by arXiv ID",
        (button) => {
          void this.runControlAction(button, () => {
            return row.hasDetailSummary
              ? this.openDetailSummary(row.entry)
              : this.summarizeDetailById(row.entry);
          });
        },
      );
      this.createIconButton(actionCell, "calendar", "Open daily report", (button) => {
        void this.runControlAction(button, () =>
          this.openDailyReport(row.entry),
        );
      });
      this.createIconButton(actionCell, "external-link", "Open arXiv", (button) => {
        void this.runControlAction(button, () =>
          openArxivResource(row.entry.arxivId, "abs", this.plugin),
        );
      });
      this.createIconButton(actionCell, "file-down", "Open PDF", (button) => {
        void this.runControlAction(button, () => this.openPdf(row.entry));
      });
      this.createIconButton(actionCell, "download", "Download PDF", (button) => {
        void this.runControlAction(button, () =>
          this.downloadPdf(row.entry),
        );
      });
    }
  }

  private updateVisibleSelectionControls(
    selectAll: HTMLInputElement,
    visibleIds: string[],
  ): void {
    const selectedVisible = visibleIds.filter((id) => this.selectedIds.has(id));
    selectAll.checked =
      visibleIds.length > 0 && selectedVisible.length === visibleIds.length;
    selectAll.indeterminate =
      selectedVisible.length > 0 && selectedVisible.length < visibleIds.length;
  }

  private refreshBatchControlsForCurrentPage(): void {
    if (!this.batchEl) return;
    const result = this.currentQueryResult();
    this.pruneSelectedIds(new Set(result.rows.map((row) => row.arxivId)));
    const page = paginateDashboardRows(
      result.rows,
      this.currentPage,
      this.pageSize,
    );
    this.currentPage = page.currentPage;
    this.batchEl.empty();
    this.renderBatchControls(this.batchEl, page, result.rows);
  }

  private renderBatchControls(
    contentEl: HTMLElement,
    page: DashboardPage<DashboardRow>,
    matchedRows?: readonly DashboardRow[],
  ): void {
    const selectedCount = this.selectedArxivIds(matchedRows).length;
    const toolbar = contentEl.createDiv({
      cls: "arxiv-daily-dashboard__batch",
    });
    const actions = toolbar.createDiv({
      cls: "arxiv-daily-dashboard__batch-actions",
    });
    actions.createSpan({
      cls: "arxiv-daily-dashboard__batch-count",
      text: `${selectedCount} selected`,
    });

    this.createBatchButton(
      actions,
      "star",
      "Star",
      selectedCount,
      () =>
        this.runBatchStar(true),
    );
    this.createBatchButton(
      actions,
      "star-off",
      "Unstar",
      selectedCount,
      () =>
        this.runBatchStar(false),
    );
    this.createBatchButton(
      actions,
      "trash-2",
      "Delete summary",
      this.selectedDetailSummaryCount(matchedRows),
      () =>
        this.runBatchDeleteSummary(),
      { warning: true },
    );

    const clear = actions.createEl("button", {
      cls: "clickable-icon arxiv-daily-dashboard__batch-icon",
      attr: {
        type: "button",
        "aria-label": "Clear selection",
      },
    });
    setIcon(clear, "x");
    clear.disabled = selectedCount === 0;
    clear.addEventListener("click", () => {
      this.selectedIds.clear();
      this.renderCurrentResults();
    });

    const controls = toolbar.createDiv({
      cls: "arxiv-daily-dashboard__batch-controls",
    });
    controls.createSpan({
      cls: "arxiv-daily-dashboard__batch-showing",
      text: showingText(page),
    });
    this.renderSortControl(controls);
    this.renderPageSizeControl(controls);

    if (page.rows.length === 0) toolbar.addClass("is-empty");
  }

  private renderSortControl(parent: HTMLElement): void {
    const field = parent.createEl("label", {
      cls: "arxiv-daily-dashboard__batch-sort",
    });
    field.createSpan({
      cls: "arxiv-daily-dashboard__batch-sort-label",
      text: "Sort",
    });
    const currentKey = this.query.sort?.key ?? (this.query.search?.trim() ? "relevance" : DEFAULT_SORT_KEY);
    const currentDir = this.query.sort?.direction ?? defaultSortDirection(currentKey);

    const keySelect = this.createSelect(
      field,
      Object.entries(SORT_LABELS).map(([key, label]) => ({
        value: key,
        label,
      })),
      currentKey,
    );
    keySelect.addEventListener("change", () => {
      const newKey = keySelect.value as DashboardSortKey;
      if (newKey === currentKey) return;
      this.query = {
        ...this.query,
        sort: { key: newKey, direction: defaultSortDirection(newKey) },
      };
      this.currentPage = 0;
      this.renderCurrentResults();
    });

    const dirIcon = currentDir === "asc" ? "arrow-up" : "arrow-down";
    const dirButton = field.createEl("button", {
      cls: "clickable-icon",
      attr: { type: "button", "aria-label": "Toggle sort direction" },
    });
    setIcon(dirButton, dirIcon);
    dirButton.addEventListener("click", () => {
      const newDir: DashboardSortDirection = currentDir === "asc" ? "desc" : "asc";
      this.query = {
        ...this.query,
        sort: { key: currentKey, direction: newDir },
      };
      this.currentPage = 0;
      this.renderCurrentResults();
    });
  }

  private renderPageSizeControl(parent: HTMLElement): void {
    const field = parent.createEl("label", {
      cls: "arxiv-daily-dashboard__batch-sort",
    });
    field.createSpan({
      cls: "arxiv-daily-dashboard__batch-sort-label",
      text: "Per page",
    });
    const currentSize = this.pageSize;
    const select = this.createSelect(
      field,
      PAGE_SIZE_OPTIONS.map((opt) => ({
        value: String(opt.value),
        label: opt.label,
      })),
      String(currentSize),
    );
    select.addEventListener("change", () => {
      const size = Number(select.value);
      if (size === this.pageSize) return;
      this.pageSize = size;
      this.currentPage = 0;
      this.renderCurrentResults();
    });
  }

  private renderPaginationControls(
    contentEl: HTMLElement,
    page: DashboardPage<DashboardRow>,
  ): void {
    const controls = contentEl.createDiv({
      cls: "arxiv-daily-dashboard__pagination",
    });
    const prev = controls.createEl("button", {
      cls: "clickable-icon arxiv-daily-dashboard__pagination-button",
      attr: {
        type: "button",
        "aria-label": "Previous page",
      },
    });
    setIcon(prev, "chevron-left");
    prev.disabled = page.currentPage === 0;
    prev.addEventListener("click", () => {
      this.setPage(page.currentPage - 1);
    });

    controls.createSpan({
      cls: "arxiv-daily-dashboard__pagination-label",
      text: `Page ${page.currentPage + 1} / ${page.totalPages}`,
    });

    const next = controls.createEl("button", {
      cls: "clickable-icon arxiv-daily-dashboard__pagination-button",
      attr: {
        type: "button",
        "aria-label": "Next page",
      },
    });
    setIcon(next, "chevron-right");
    next.disabled = page.currentPage >= page.totalPages - 1;
    next.addEventListener("click", () => {
      this.setPage(page.currentPage + 1);
    });

    controls.createSpan({
      cls: "arxiv-daily-dashboard__pagination-size",
      text: isFinite(page.pageSize)
        ? `Show ${page.pageSize} per page`
        : "",
    });
  }

  private setPage(n: number): void {
    this.currentPage = n;
    this.renderCurrentResults();
  }

  private createStarToggle(
    parent: HTMLElement,
    entry: DashboardRow["entry"],
  ): void {
    const starred = isStarredEntry(entry);
    const button = parent.createEl("button", {
      cls: "clickable-icon arxiv-daily-dashboard__star",
      attr: {
        type: "button",
        "data-arxiv-id": entry.arxivId,
      },
    });
    applyStarButtonState(button, starred);
    button.addEventListener("click", () => {
      const nextStarred = !isStarredEntry(entry);
      void this.runControlAction(button, () =>
        this.updateStar(entry, nextStarred, button),
      );
    });
  }

  private createToolbarButton(
    parent: HTMLElement,
    icon: string,
    label: string,
    title: string,
    onClick: (button: HTMLButtonElement, evt: MouseEvent) => void,
  ): void {
    const button = parent.createEl("button", {
      cls: "arxiv-daily-dashboard__toolbar-button",
      attr: {
        type: "button",
        "aria-label": title,
      },
    });
    setIcon(button, icon);
    button.createSpan({ text: label });
    button.addEventListener("click", (evt) => onClick(button, evt));
  }

  private showMoreMenu(evt: MouseEvent): void {
    const menu = new Menu();
    markArxivDailyMenu(menu);
    const enabled = this.plugin.settings.schedule.enabled;
    const activeRuns = this.plugin.operations.snapshot();

    menu.addItem((item) =>
      item
        .setTitle(`Scheduler: ${enabled ? "Enabled" : "Disabled"}`)
        .setIcon(enabled ? "circle-check" : "circle-slash")
        .setDisabled(true),
    );
    menu.addItem((item) =>
      item
        .setTitle(enabled ? "Disable scheduler" : "Enable scheduler")
        .setIcon(enabled ? "pause" : "play")
        .onClick(() => {
          this.runDetached(this.toggleScheduler(), "change the scheduler state");
        }),
    );

    menu.addSeparator();
    this.addDeferredMenuItem(menu, "Run for date…", "calendar", () =>
      this.openRunForDatePicker(false),
    );
    this.addDeferredMenuItem(menu, "Force run for date…", "rotate-cw", () =>
      this.openRunForDatePicker(true),
    );
    menu.addItem((item) =>
      item
        .setTitle("Retry failed dates")
        .setIcon("refresh-cw")
        .onClick(() => {
          this.runDetached(
            this.retryFailedInLookback(),
            "retry failed dates",
          );
        }),
    );
    this.addCommandMenuItem(
      menu,
      "Cancel active tasks",
      "circle-stop",
      "cancel-current-run",
      true,
      activeRuns.length === 0,
    );

    menu.addSeparator();
    menu.addItem((item) =>
      item
        .setTitle("Run pending")
        .setIcon("layers")
        .onClick(() => {
          this.runDetached(this.runAllPending(), "run pending dates");
        }),
    );

    menu.addSeparator();
    this.addCommandMenuItem(
      menu,
      "Set paper mark…",
      "bookmark",
      "set-paper-status",
    );

    menu.addSeparator();
    menu.addItem((item) =>
      item
        .setTitle("Show logs & history")
        .setIcon("scroll-text")
        .onClick(() => {
          new HubModal(this.plugin.app, this.plugin).open();
        }),
    );
    this.addCommandMenuItem(
      menu,
      "Clear run state…",
      "trash-2",
      "clear-run-state",
    );

    menu.addSeparator();
    menu.addItem((item) =>
      item
        .setTitle("Report a bug")
        .setIcon("bug")
        .onClick(() => {
          this.runDetached(this.openBugReport(), "open bug report");
        }),
    );
    menu.addItem((item) =>
      item
        .setTitle("Request a feature")
        .setIcon("lightbulb")
        .onClick(() => {
          this.runDetached(
            this.openExternalUrl(buildFeatureRequestUrl()),
            "open feature request",
          );
        }),
    );
    menu.addItem((item) =>
      item
        .setTitle("Open documentation")
        .setIcon("book-open")
        .onClick(() => {
          this.runDetached(
            this.openExternalUrl(ARXIV_DAILY_DOCS_URL),
            "open docs",
          );
        }),
    );
    menu.addItem((item) =>
      item
        .setTitle("Open repository")
        .setIcon("github")
        .onClick(() => {
          this.runDetached(
            this.openExternalUrl(ARXIV_DAILY_REPO_URL),
            "open repository",
          );
        }),
    );

    menu.showAtMouseEvent(evt);
  }

  private async openBugReport(): Promise<void> {
    await this.openExternalUrl(buildBugReportUrl(this.plugin.manifest.version));
  }

  private async openExternalUrl(url: string): Promise<void> {
    await new ObsidianResourceOpener(this.plugin.app).openUrl(url);
  }

  private addDeferredMenuItem(
    menu: Menu,
    label: string,
    icon: string,
    action: () => void,
  ): void {
    menu.addItem((item) =>
      item
        .setTitle(label)
        .setIcon(icon)
        .onClick(() => {
          deferDashboardAction(action);
        }),
    );
  }

  private addCommandMenuItem(
    menu: Menu,
    label: string,
    icon: string,
    commandId: string,
    refreshAfter = false,
    disabled = false,
  ): void {
    menu.addItem((item) =>
      item
        .setTitle(label)
        .setIcon(icon)
        .setDisabled(disabled)
        .onClick(() => {
          this.runDetached(
            this.runDashboardCommand(commandId, refreshAfter),
            `run ${commandId} command`,
          );
        }),
    );
  }

  private createIconButton(
    parent: HTMLElement,
    icon: string,
    label: string,
    onClick: (button: HTMLButtonElement) => void,
    disabled = false,
  ): void {
    const button = parent.createEl("button", {
      cls: "clickable-icon arxiv-daily-dashboard__action",
      attr: {
        type: "button",
        "aria-label": label,
      },
    });
    setIcon(button, icon);
    button.disabled = disabled;
    button.addEventListener("click", () => onClick(button));
  }

  private createBatchButton(
    parent: HTMLElement,
    icon: string,
    label: string,
    selectedCount: number,
    action: () => Promise<void>,
    options: { warning?: boolean } = {},
  ): void {
    const button = parent.createEl("button", {
      cls: "arxiv-daily-dashboard__batch-button",
      attr: {
        type: "button",
        "aria-label": label,
      },
    });
    setIcon(button, icon);
    button.createSpan({ text: label });
    if (options.warning) button.addClass("mod-warning");
    button.disabled = selectedCount === 0;
    button.addEventListener("click", () => {
      void this.runControlAction(button, action);
    });
  }

  private runDetached(promise: Promise<unknown>, action: string): void {
    void promise.catch((error) => {
      this.plugin.logger.error(`dashboard: failed to ${action}`, error);
      this.notice(
        `arXiv Daily: failed to ${action}: ${errorMessage(error)}`,
        10_000,
      );
    });
  }

  private async runControlAction(
    control: HTMLButtonElement,
    action: () => Promise<void>,
  ): Promise<void> {
    control.disabled = true;
    try {
      await action();
    } catch (e) {
      this.plugin.logger.warn("dashboard control action failed", e);
      this.notice(`arXiv Daily: ${(e as Error).message}`, 10_000);
    } finally {
      control.disabled = false;
    }
  }

  private notice(message: string, timeoutMs?: number): Notice {
    this.plugin.logger.info(message);
    return new Notice(message, timeoutMs);
  }

  private clearSearchDebounce(): void {
    if (!this.searchDebounceTimer) return;
    window.clearTimeout(this.searchDebounceTimer);
    this.searchDebounceTimer = null;
  }

  private gateFilter(): boolean {
    const validation = validateFilterConfig(this.plugin.settings, {
    });
    if (!validation.ok) {
      this.plugin.logger.info(
        `dashboard: filter validation failed (${validation.reasons.join("; ")})`,
      );
      this.notice(
        `arXiv Daily — cannot run:\n${validation.reasons.map((reason) => `• ${reason}`).join("\n")}`,
        10_000,
      );
      return false;
    }
    return true;
  }

  private gateLlm(): boolean {
    const validation = validateLlmConfig(this.plugin.settings);
    if (!validation.ok) {
      this.plugin.logger.info(
        `dashboard: LLM validation failed (${validation.reasons.join("; ")})`,
      );
      this.notice(
        `arXiv Daily — cannot summarize:\n${validation.reasons.map((reason) => `• ${reason}`).join("\n")}`,
        10_000,
      );
      return false;
    }
    return true;
  }

  /**
   * Flip the scheduler from the dashboard menu. The target state is read when
   * the item is clicked, not when the menu was built, and a failed save reaches
   * runDetached's error notice instead of vanishing as an unhandled rejection.
   */
  private async toggleScheduler(): Promise<void> {
    const next = !this.plugin.settings.schedule.enabled;
    const applied = await this.plugin.setScheduleEnabled(next);
    if (applied) {
      this.notice(`arXiv Daily: ${next ? "enabled" : "disabled"}`);
    }
  }

  private openRunForDatePicker(force: boolean): void {
    if (!this.gateFilter()) return;
    openDatePickerModal(
      this.plugin.app,
      (date) => {
        void this.runSelectedDate(date, force).catch((error) => {
          this.plugin.logger.warn(
            `dashboard: ${force ? "force " : ""}run failed for ${date}`,
            error,
          );
          this.notice(`arXiv Daily ${date}: ${(error as Error).message}`, 10_000);
        });
      },
      force
        ? {
            title: "Force run arXiv Daily for date",
            desc: "YYYY-MM-DD. Clears stored run state for this date before running; existing daily files are still not overwritten.",
            buttonText: "Force run",
          }
        : {},
      (message, timeoutMs) => this.notice(message, timeoutMs),
    );
  }

  private async runSelectedDate(date: string, force: boolean): Promise<void> {
    this.plugin.logger.info(
      `dashboard: manual ${force ? "force " : ""}run requested for ${date}`,
    );
    try {
      const result = await runManualDate(this.plugin, date, {
        notice: (message, timeoutMs) => this.notice(message, timeoutMs),
        runningMessage: `arXiv Daily: ${force ? "force " : ""}running for ${date}…`,
        run: () =>
          force
            ? this.plugin.scheduler.forceRunForDate(date)
            : this.plugin.scheduler.runForDateNow(date),
      });
      if (!result) return;
      this.notice(`arXiv Daily ${date}: ${describeResult(result)}`);
    } finally {
      await this.reloadIndex();
    }
  }

  private async runToday(): Promise<void> {
    if (!this.gateFilter()) return;
    const date = this.todayDate();
    this.plugin.logger.info(`dashboard: manual run today requested for ${date}`);
    const result = await runManualDate(this.plugin, date, {
      notice: (message, timeoutMs) => this.notice(message, timeoutMs),
      runningMessage: `arXiv Daily: running for ${date}…`,
      run: () => this.plugin.scheduler.runForDateNow(date),
    });
    if (!result) return;
    this.notice(`arXiv Daily ${date}: ${describeResult(result)}`);
    await this.reloadIndex();
  }

  private async runAllPending(): Promise<void> {
    if (!this.gateFilter()) return;
    this.plugin.logger.info("dashboard: run all pending requested");
    this.notice("arXiv Daily: running all pending in lookback…");
    const results = await this.plugin.scheduler.runAllPending();
    if (results.length === 0) {
      this.notice("arXiv Daily: nothing pending in lookback window");
      return;
    }
    this.notice(`arXiv Daily (lookback):\n${describeRunResults(results)}`, 10_000);
    await this.reloadIndex();
  }

  private async retryFailedInLookback(): Promise<void> {
    if (!this.gateFilter()) return;
    this.plugin.logger.info("dashboard: retry failed dates requested");
    this.notice("arXiv Daily: retrying failed dates in lookback…");
    const results = await this.plugin.scheduler.retryFailedInLookback();
    if (results.length === 0) {
      this.notice("arXiv Daily: no failed dates in lookback window");
      return;
    }
    this.notice(`arXiv Daily retry:\n${describeRunResults(results)}`, 10_000);
    await this.reloadIndex();
  }

  private async runDashboardCommand(
    commandId: string,
    refreshAfter: boolean,
  ): Promise<void> {
    const executed = await executeObsidianCommand(
      this.plugin.app,
      commandId,
      this.plugin.manifest.id,
    );
    if (!executed) {
      throw new Error(`command not found: ${commandId}`);
    }
    if (refreshAfter) await this.reloadIndex();
  }

  private async updateStar(
    entry: DashboardRow["entry"],
    starred: boolean,
    button: HTMLButtonElement,
  ): Promise<void> {
    const previousPriority = entry.priority;
    const previousStarred = isStarredEntry(entry);
    entry.priority = starred ? "high" : "normal";
    applyStarButtonState(button, starred);
    const store = this.plugin.buildPaperIndex();
    let updated: DashboardRow["entry"] | null = null;
    try {
      updated = await store.setPriority(
        entry.arxivId,
        starred ? "high" : "normal",
      );
    } catch (e) {
      entry.priority = previousPriority;
      applyStarButtonState(button, previousStarred);
      throw e;
    }
    if (!updated) {
      entry.priority = previousPriority;
      applyStarButtonState(button, previousStarred);
      throw new Error(`${entry.arxivId} is not in papers.json`);
    }
    entry.priority = updated.priority;
    this.dailyReports = this.loadDailyReports(this.entries);
    await this.refreshCalendarDailyReports(
      this.calendarMonth ?? this.todayDate().slice(0, 7),
    );
    this.notice(
      `arXiv Daily: ${entry.arxivId} ${starred ? "starred" : "unstarred"}`,
    );
    if (!this.isOpen) return;
    this.render();
    const nextButton = this.contentEl.querySelector<HTMLButtonElement>(
      `.arxiv-daily-dashboard__star[data-arxiv-id="${entry.arxivId}"]`,
    );
    if (nextButton) {
      nextButton.focus();
    } else {
      this.contentEl
        .querySelector<HTMLButtonElement>(".arxiv-daily-dashboard__tab.is-active")
        ?.focus();
    }
  }

  private openSimilarPapers(entry: DashboardRow["entry"]): void {
    let index = this.searchIndex;
    if (!index) {
      try {
        index = new PaperSearchIndex(this.entries);
      } catch (e) {
        this.plugin.logger.warn("dashboard: similar-paper index construction failed", e);
        this.notice("arXiv Daily: local similarity search is unavailable");
        return;
      }
    }
    const results = index.similar(entry, { limit: 10 });
    const library = this.buildLibrarySimilarOption(entry);
    new SimilarPapersModal(this.plugin.app, {
      source: entry,
      results,
      ...(library ? { library } : {}),
      openDetail: (candidate) => this.openDetailSummary(candidate),
      openDaily: (candidate) => this.openDailyReport(candidate),
      openArxiv: (candidate) =>
        openArxivResource(candidate.arxivId, "abs", this.plugin),
      openPdf: (candidate) => this.openPdf(candidate),
      openLibraryPdf: (match) => this.openLibraryPdf(match),
      onActionError: (error, action, candidate) => {
        this.plugin.logger.error(
          `dashboard: similar papers ${action.toLowerCase()} failed for ${candidate.arxivId}`,
          error,
        );
        this.notice(`arXiv Daily: ${action} failed: ${errorMessage(error)}`);
      },
      onLibraryActionError: (error, action) => this.reportLibraryEvidenceActionError(error, action),
    }).open();
  }

  /**
   * Library full-text similarity tab for the row button: the query is the
   * paper's title + abstract (title-only fallback), loaded asynchronously
   * inside the modal. Returns undefined when there is nothing queryable, in
   * which case the modal renders only the daily-report similarity list.
   */
  private buildLibrarySimilarOption(
    entry: DashboardRow["entry"],
  ): SimilarPapersModalOptions["library"] | undefined {
    // The personal library is optional; without a connection the modal must
    // default to Daily similar instead of opening a tab that always errors.
    if (this.plugin.getLibraryConnectionStatus().kind === "disconnected") {
      return undefined;
    }
    const abstract = entry.abstract?.trim() ?? "";
    const query = abstract ? `${entry.title}\n\n${abstract}` : entry.title;
    if (!query.trim()) return undefined;
    return {
      query,
      load: async (options?: { signal?: AbortSignal }) => {
        const matches = await this.plugin.searchPersonalLibraryFullText(query, {
          lexicalQueryText: entry.title,
          ...(options?.signal ? { signal: options.signal } : {}),
        });
        return matches.map((match) => ({
          paperKey: match.paperKey,
          title: match.title,
          filePath: match.filePath,
          score: match.score,
          scoreKind: match.scoreKind,
          rankingScore: match.rankingScore,
          rankingScoreKind: match.rankingScoreKind,
          hits: match.hits,
        }));
      },
    };
  }

  /**
   * Second result surface of the single search box (ADR 0006): the library
   * full-text knowledge base is queried with the same search text, asynchron-
   * ously, and its matches render in a block below the filters.
   *
   * The library is optional, so nothing is searched (and nothing is shown) when
   * no folder is connected, and a one-line hint replaces the search while the
   * index is not prepared. Short queries (< 2 chars) skip the KB. The outcome
   * is remembered per query and index revision, so the re-renders that follow
   * starring, batch actions or a reload repaint it without embedding the query
   * again; a staleness token drops responses from superseded queries. Failures
   * (model errors) degrade to an inline message and never affect row filtering;
   * they are not cached, so the next repaint (e.g. Refresh) retries them.
   *
   * A search is shared by every render of the same key and is cancelled only
   * when it is superseded (a different query, index or mode, or a query that no
   * longer searches) or the view closes; its embedding request is then aborted.
   * A cancelled search is neither cached nor shown.
   */
  private refreshLibrarySearch(): void {
    const container = this.libraryResultsEl;
    if (!container) return;
    const query = this.query.search?.trim() ?? "";
    const token = ++this.librarySearchToken;
    if (query.length < 2 || this.plugin.getLibraryConnectionStatus().kind === "disconnected") {
      this.cancelLibrarySearch();
      container.empty();
      return;
    }
    const index = this.plugin.libraryIndexStatus.snapshot();
    if (!index.lastRun?.papers || index.preparationError) {
      this.cancelLibrarySearch();
      renderLibrarySearchBlock(container, {
        kind: "hint",
        message: "Library search is available once the library index is prepared.",
      });
      return;
    }
    const key = [query, index.lastRun.updatedAt, index.lastRun.papers, this.plugin.settings.embedding.mode].join("\u0000");
    const options = {
      openLibraryPdf: (match: { paperKey: string; filePath?: string }) => this.openLibraryPdf(match),
      onActionError: (error: unknown, action: string) => this.reportLibraryEvidenceActionError(error, action),
    };
    if (this.librarySearchCache?.key === key) {
      this.cancelLibrarySearch(); // any in-flight search belongs to a query we left
      renderLibrarySearchBlock(container, this.librarySearchCache.state, options);
      return;
    }
    renderLibrarySearchBlock(container, { kind: "loading" });
    let pending = this.librarySearchPending;
    if (pending?.key !== key) {
      this.cancelLibrarySearch();
      const controller = new AbortController();
      const promise: Promise<LibrarySearchState | null> = this.plugin.searchPersonalLibraryFullText(query, {
        signal: controller.signal,
      }).then(
        (matches): LibrarySearchState => matches.length === 0
          ? { kind: "empty" }
          : {
            kind: "matches",
            matches: matches.slice(0, 5).map((match) => ({
              paperKey: match.paperKey,
              title: match.title,
              score: match.score,
              scoreKind: match.scoreKind,
              rankingScore: match.rankingScore,
              rankingScoreKind: match.rankingScoreKind,
              filePath: match.filePath,
              hits: match.hits,
            })),
          },
        (error: unknown): LibrarySearchState => ({ kind: "error", message: errorMessage(error) }),
      ).then((state) => {
        if (controller.signal.aborted) return null;
        if (this.librarySearchPending?.controller === controller) {
          this.librarySearchPending = null;
          // A transient failure (offline, embedding API 503) must stay
          // retryable: caching it would pin the error until the query text or
          // index changes. Successful and empty outcomes are safe to reuse.
          if (state.kind !== "error") this.librarySearchCache = { key, state };
        }
        return state;
      });
      pending = { key, controller, promise };
      this.librarySearchPending = pending;
    }
    void pending.promise.then((state) => {
      if (!state || token !== this.librarySearchToken || !this.libraryResultsEl) return;
      renderLibrarySearchBlock(this.libraryResultsEl, state, options);
    });
  }

  /** Abort the in-flight library search, if any, because its query is superseded or the view closed. */
  private cancelLibrarySearch(): void {
    const pending = this.librarySearchPending;
    if (!pending) return;
    this.librarySearchPending = null;
    pending.controller.abort("superseded by a newer library search");
  }

  private async openLibraryPdf(
    match: { paperKey: string; filePath?: string },
  ): Promise<void> {
    if (!match.filePath) throw new Error("The matching library PDF path is unavailable");
    await this.plugin.openPersonalLibraryFullTextEvidence({
      paperKey: match.paperKey,
      filePath: match.filePath,
    });
  }

  private reportLibraryEvidenceActionError(error: unknown, action: string): void {
    this.plugin.logger.error(`dashboard: ${action.toLowerCase()} failed for library evidence`, error);
    this.notice(`arXiv Daily: ${action} failed: ${errorMessage(error)}`);
  }

  private async openDetailSummary(entry: DashboardRow["entry"]): Promise<void> {
    const path = this.detailSummaryPaths.get(entry.arxivId);
    if (!path) {
      this.notice(`arXiv Daily: ${entry.arxivId} has no detail summary`);
      return;
    }
    await openMarkdownFileOnce(this.plugin.app, path);
  }

  private async summarizeDetailById(
    entry: DashboardRow["entry"],
  ): Promise<void> {
    if (!this.gateLlm()) return;
    this.plugin.logger.info(`dashboard: summarize detail requested for ${entry.arxivId}`);
    this.notice(`arXiv Daily: summarizing ${entry.arxivId}…`);
    const result = await this.plugin.manualFetch.fetchAndSummarize(
      entry.arxivId,
      this.todayDate(),
    );
    this.notice(`arXiv Daily: ${describeManualResult(result)}`, 10_000);
    if (result.kind !== "done" && result.kind !== "already_exists") return;
    this.lastSyncedHistoryPaths = null;
    await this.reloadIndex();
    await openMarkdownFileOnce(this.plugin.app, result.path);
  }

  private async openDailyReport(entry: DashboardRow["entry"]): Promise<void> {
    const path = entry.dailyReports[0];
    if (!path) {
      this.notice(`arXiv Daily: ${entry.arxivId} has no daily report`);
      return;
    }
    await openMarkdownFileOnce(this.plugin.app, path);
  }

  private async openPdf(entry: DashboardRow["entry"]): Promise<void> {
    const localPath = normalizeVaultPath(entry.pdfPath);
    if (localPath) {
      const vault = this.plugin.app.vault;
      const abstractFile = vault.getAbstractFileByPath?.(localPath);
      const exists =
        abstractFile instanceof TFile ||
        (abstractFile == null && Boolean(await vault.adapter?.exists?.(localPath)));
      if (exists) {
        await this.plugin.app.workspace.openLinkText(localPath, "", false);
        return;
      }
      this.plugin.logger.warn(
        `dashboard: local PDF missing at ${localPath}; falling back to online arXiv PDF for ${entry.arxivId}`,
      );
      this.notice(
        `arXiv Daily: local PDF not found at ${localPath}; opening online arXiv PDF`,
      );
    }
    await openArxivResource(entry.arxivId, "pdf", this.plugin);
  }

  private async downloadPdf(entry: DashboardRow["entry"]): Promise<void> {
    this.plugin.logger.info(`dashboard: PDF download requested for ${entry.arxivId}`);
    const result = await this.plugin.downloadPdf(entry);
    if (result.kind !== "done") {
      this.plugin.logger.warn(
        `dashboard: PDF download failed for ${entry.arxivId}: ${result.reason}`,
      );
      this.notice(`arXiv Daily: PDF download failed - ${result.reason}`, 10_000);
      return;
    }
    this.notice(
      `arXiv Daily: downloaded PDF for ${result.arxivId} → ${result.path}`,
      10_000,
    );
    await this.reloadIndex();
  }

  private currentQueryResult(): ReturnType<typeof queryDashboard> {
    return queryDashboard(this.entries, this.query, {
      detailSummaryIds: this.detailSummaryIds,
      searchIndex: this.searchIndex,
      topics: this.plugin.settings.arxiv.topics,
    });
  }

  private pruneSelectedIds(validIds: ReadonlySet<string>): void {
    for (const id of this.selectedIds) {
      if (!validIds.has(id)) this.selectedIds.delete(id);
    }
  }

  private selectedArxivIds(matchedRows?: readonly DashboardRow[]): string[] {
    if (this.selectedIds.size === 0) return [];
    const rows = matchedRows ?? this.currentQueryResult().rows;
    const matchedIds = new Set(rows.map((row) => row.arxivId));
    this.pruneSelectedIds(matchedIds);
    return [...this.selectedIds];
  }

  private selectedDetailSummaryCount(
    matchedRows?: readonly DashboardRow[],
  ): number {
    return this.selectedArxivIds(matchedRows).filter((id) => {
      const entry = this.entries.find((candidate) => candidate.arxivId === id);
      return Boolean(entry && this.hasDeletableDetailSummary(entry));
    }).length;
  }

  private hasDeletableDetailSummary(entry: DashboardRow["entry"]): boolean {
    const expectedPath = expectedDetailSummaryPath(
      this.plugin.settings.output.papersDir,
      entry.arxivId,
    );
    const indexedPath = normalizeVaultPath(entry.paperPath ?? "");
    return Boolean(
      entry.detail &&
        expectedPath &&
        indexedPath === normalizeVaultPath(expectedPath),
    );
  }

  private async runBatchStar(starred: boolean): Promise<void> {
    await this.runBatchAction({
      type: "set_priority",
      arxivIds: this.selectedArxivIds(),
      priority: starred ? "high" : "normal",
    });
  }

  private async runBatchDeleteSummary(): Promise<void> {
    const entries = this.selectedArxivIds()
      .map((id) => this.entries.find((entry) => entry.arxivId === id))
      .filter((entry): entry is DashboardRow["entry"] =>
        Boolean(entry && this.hasDeletableDetailSummary(entry)),
      );
    if (entries.length === 0) {
      this.notice("arXiv Daily: no selected papers have detail summaries");
      return;
    }

    const choice = await chooseModal(
      this.plugin.app,
      "Delete detail summaries",
      formatDeleteDetailSummaryMessage(entries),
      [
        { label: "Cancel", value: "cancel" },
        { label: "Delete", value: "delete", warning: true },
      ],
    );
    if (choice !== "delete") return;

    this.plugin.logger.info(
      `dashboard: deleting detail summaries for ${entries.length} selected papers`,
    );
    const store = this.plugin.buildPaperIndex();
    let trashedFiles = 0;
    let updatedEntries = 0;
    let indexFailures = 0;
    let refused = 0;
    for (const entry of entries) {
      const canonicalId = normalizeArxivId(entry.arxivId);
      const path = expectedDetailSummaryPath(
        this.plugin.settings.output.papersDir,
        entry.arxivId,
      );
      try {
        if (!canonicalId || !path) {
          throw new Error(`invalid arXiv ID: ${entry.arxivId}`);
        }
        const result = await store.removePaperDetailsAtPath(
          canonicalId,
          path,
          async () => {
            const abstractFile = this.plugin.app.vault.getAbstractFileByPath(path);
            if (!(abstractFile instanceof TFile)) {
              throw new Error(`expected detail summary does not exist: ${path}`);
            }
            const markdown = await this.plugin.app.vault.read(abstractFile);
            if (!isExpectedGeneratedDetailSummary(markdown, canonicalId)) {
              throw new Error(`file is not a generated detail summary for ${canonicalId}`);
            }
            await trashFileWithUserPreference(this.plugin.app, abstractFile);
            trashedFiles += 1;
          },
        );
        if (result.kind === "path_mismatch") {
          throw new Error(
            `indexed detail path does not match expected path: ${String(result.actualPath)}`,
          );
        }
        if (result.kind === "missing") {
          throw new Error(`paper index entry no longer exists: ${canonicalId}`);
        }
        if (result.kind === "index_failed") {
          indexFailures += 1;
          this.selectedIds.delete(entry.arxivId);
          this.plugin.logger.warn(
            `dashboard: trashed detail summary but failed to update index for ${canonicalId}`,
            result.error,
          );
          continue;
        }
        updatedEntries += 1;
        this.selectedIds.delete(entry.arxivId);
      } catch (e) {
        refused += 1;
        this.plugin.logger.warn(
          `dashboard: refused or failed before trashing detail summary for ${entry.arxivId}`,
          e,
        );
      }
    }

    this.notice(
      `arXiv Daily: trashed ${trashedFiles} summaries; updated ${updatedEntries} index entries${indexFailures ? `; ${indexFailures} trashed but index update failed` : ""}${refused ? `; ${refused} refused or failed before trash` : ""}`,
      10_000,
    );
    if (
      shouldForceDashboardHistorySyncAfterDetailDeletion(
        trashedFiles,
        updatedEntries,
      )
    ) {
      // Always bypass the reload shortcut after a successful deletion so the
      // vault and index receive a full reconciliation, even if paths appear unchanged.
      this.lastSyncedHistoryPaths = null;
    }
    await this.reloadIndex();
  }

  private async runBatchAction(action: DashboardAction): Promise<void> {
    this.plugin.logger.info(`dashboard: batch action requested (${describeDashboardAction(action)})`);
    const plan = planDashboardAction(this.entries, action);
    if (plan.patches.length === 0) {
      this.notice("arXiv Daily: no selected papers need changes");
      return;
    }

    const store = this.plugin.buildPaperIndex();
    let changed = 0;
    for (const patch of plan.patches) {
      const entry = await this.applyBatchPatch(store, patch);
      if (!entry) continue;
      const local = this.entries.find((candidate) => candidate.arxivId === entry.arxivId);
      if (local) {
        local.status = entry.status;
        local.priority = entry.priority;
      }
      changed += 1;
    }
    this.selectedIds.clear();
    this.dailyReports = this.loadDailyReports(this.entries);
    await this.refreshCalendarDailyReports(
      this.calendarMonth ?? this.todayDate().slice(0, 7),
    );
    this.notice(`arXiv Daily: updated ${changed} papers`);
    if (!this.isOpen) return;
    this.render();
  }

  private async applyBatchPatch(
    store: ReturnType<ArxivDailyPlugin["buildPaperIndex"]>,
    patch: DashboardPatch,
  ): Promise<DashboardRow["entry"] | null> {
    let entry = await store.get(patch.arxivId);
    if (!entry) return null;
    if (patch.status) {
      entry = await store.setStatus(patch.arxivId, patch.status);
      if (!entry) return null;
    }
    if (patch.priority) {
      entry = await store.setPriority(patch.arxivId, patch.priority);
      if (!entry) return null;
    }
    return entry;
  }
}
