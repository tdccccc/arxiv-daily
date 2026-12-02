import { App, Notice, Setting } from "obsidian";
import type ArxivDailyPlugin from "../main";
import { ArxivDailyModal } from "./plugin-modal";
import { todayInTz, formatDate, isCancellationError } from "@arxiv-daily/core";
import { validateFilterConfig, validateLlmConfig } from "@arxiv-daily/core";
import { chooseModal } from "./services/modal";
import {
  formatFullTextRuntimeDiagnostics,
  summarizeFullTextRuntimeDiagnostics,
} from "./services/fulltext-runtime-diagnostics";
import { normalizeArxivId } from "@arxiv-daily/core";
import { runManualDate } from "./services/manual-run-gate";
import {
  type PaperIndexEntry,
  type PaperPriority,
  type PaperStatus,
} from "@arxiv-daily/core";
import { openDashboardView, refreshOpenDashboardViews } from "./dashboard/view";
import { ensurePaperNote } from "./services/paper-note";
import { bindEnterToButton, openDatePickerModal } from "./date-picker-modal";
import { formatRunHistoryRecords } from "@arxiv-daily/core";
import { buildSafePluginDiagnosticsReport } from "./services/paper-index-diagnostics";
import {
  renderLibrarySearchBlock,
  type LibrarySearchBlockOptions,
} from "./dashboard/library-search-block";
import type { LibraryFullTextMatch } from "./library/fulltext-results";
import {
  showLibraryInventoryPreview,
  showPersonalLibraryCatalogSummary,
} from "./library/modal";
import { describeFullTextIndexCompletion } from "./library/index-completion";

export { bindEnterToButton, isValidCalendarDate } from "./date-picker-modal";
export {
  collectPaperIndexDiagnostics,
  isSupportedPaperIndexSchemaVersion,
} from "./services/paper-index-diagnostics";
import {
  describeManualResult,
  describeResult,
  describeRunResults,
} from "@arxiv-daily/core";

export function registerCommands(plugin: ArxivDailyPlugin): void {
  const tz = () => plugin.settings.arxiv.timezone;
  const today = () => formatDate(todayInTz(new Date(), tz()));
  const notice = (message: string, timeoutMs?: number): Notice => {
    plugin.logger.info(message);
    return new Notice(message, timeoutMs);
  };
  const runDetached = (promise: Promise<unknown>, action: string): void => {
    void promise.catch((error: unknown) => {
      plugin.logger.error(`commands: failed to ${action}`, error);
      notice(
        `arXiv Daily: failed to ${action}: ${errorMessage(error)}`,
        10_000,
      );
    });
  };

  function gateFilter(): boolean {
    const v = validateFilterConfig(plugin.settings, {
      // Optional at the call site: hosts that cannot answer fall back to the
      // topic-only rule, which is exactly the behaviour they had before.
    });
    if (!v.ok) {
      notice(`arXiv Daily — cannot run:\n${v.reasons.map((r) => "• " + r).join("\n")}`, 10_000);
      return false;
    }
    return true;
  }

  function gateLlm(): boolean {
    const v = validateLlmConfig(plugin.settings);
    if (!v.ok) {
      notice(`arXiv Daily — cannot run:\n${v.reasons.map((r) => "• " + r).join("\n")}`, 10_000);
      return false;
    }
    return true;
  }

  async function runToday() {
    if (!gateFilter()) return;
    const date = today();
    const result = await runManualDate(plugin, date, {
      notice,
      runningMessage: `arXiv Daily: running for ${date}…`,
      run: () => plugin.scheduler.runForDateNow(date),
    });
    if (!result) return;
    notice(`arXiv Daily ${date}: ${describeResult(result)}`);
    await refreshOpenDashboardViews(plugin, { afterDailyRun: true });
  }

  async function runAllPending() {
    if (!gateFilter()) return;
    notice(`arXiv Daily: running all pending in lookback…`);
    const results = await plugin.scheduler.runAllPending();
    if (results.length === 0) {
      notice("arXiv Daily: nothing pending in lookback window");
      return;
    }
    const summary = results
      .map((r) => `${r.date}: ${describeResult(r.result)}`)
      .join("\n");
    notice(`arXiv Daily (lookback):\n${summary}`, 10_000);
    await refreshOpenDashboardViews(plugin, { afterDailyRun: true });
  }

  async function retryFailedInLookback() {
    if (!gateFilter()) return;
    notice(`arXiv Daily: retrying failed dates in lookback…`);
    const results = await plugin.scheduler.retryFailedInLookback();
    if (results.length === 0) {
      notice("arXiv Daily: no failed dates in lookback window");
      return;
    }
    notice(`arXiv Daily retry:\n${describeRunResults(results)}`, 10_000);
    await refreshOpenDashboardViews(plugin, { afterDailyRun: true });
  }

  function openDatePicker() {
    if (!gateFilter()) return;
    openDatePickerModal(
      plugin.app,
      (date) => {
        runDetached(
          (async () => {
            const result = await runManualDate(plugin, date, {
              notice,
              runningMessage: `arXiv Daily: running for ${date}…`,
              run: () => plugin.scheduler.runForDateNow(date),
            });
            if (!result) return;
            notice(`arXiv Daily ${date}: ${describeResult(result)}`);
            await refreshOpenDashboardViews(plugin, { afterDailyRun: true });
          })(),
          `run for ${date}`,
        );
      },
      {},
      notice,
    );
  }

  function openForceDatePicker() {
    if (!gateFilter()) return;
    openDatePickerModal(
      plugin.app,
      (date) => {
        runDetached(
          (async () => {
            const result = await runManualDate(plugin, date, {
              notice,
              runningMessage: `arXiv Daily: force running for ${date}…`,
              run: () => plugin.scheduler.forceRunForDate(date),
            });
            if (!result) return;
            notice(`arXiv Daily ${date}: ${describeResult(result)}`);
            await refreshOpenDashboardViews(plugin, { afterDailyRun: true });
          })(),
          `force run for ${date}`,
        );
      },
      {
        title: "Force run arXiv Daily for date",
        desc: "YYYY-MM-DD. Clears stored run state for this date before running; existing daily files are still not overwritten.",
        buttonText: "Force run",
      },
      notice,
    );
  }

  function activeRunStateClearBlockerCount(): number {
    const activeOps = plugin.operations.snapshot().length;
    const activeScheduledRuns = plugin.scheduler?.activeRuns?.().length ?? 0;
    return Math.max(activeOps, activeScheduledRuns);
  }

  async function clearRunState() {
    // Clearing mid-run would erase the status of the run that is writing it.
    const activeBefore = activeRunStateClearBlockerCount();
    if (activeBefore > 0) {
      notice(
        `arXiv Daily: ${activeBefore} active task${activeBefore === 1 ? "" : "s"} must finish or be cancelled before clearing run state`,
        10_000,
      );
      return;
    }
    const choice = await chooseModal(
      plugin.app,
      "Clear arXiv Daily run state",
      "This clears stored completed/failed/skipped statuses. Existing markdown files are not changed.",
      [
        { label: "Cancel", value: "cancel" },
        { label: "Clear state", value: "clear", warning: true },
      ],
    );
    if (choice !== "clear") return;
    // Re-check after confirmation resolves in case a scheduled tick or manual
    // run started while the modal was open.
    const activeAfter = activeRunStateClearBlockerCount();
    if (activeAfter > 0) {
      notice(
        `arXiv Daily: ${activeAfter} active task${activeAfter === 1 ? "" : "s"} must finish or be cancelled before clearing run state`,
        10_000,
      );
      return;
    }
    await plugin.stateStore.clearAll();
    plugin.progress.setIdle(undefined);
    await refreshOpenDashboardViews(plugin);
    notice("arXiv Daily: run state cleared");
  }

  function cancelCurrentRun() {
    const active = plugin.operations.snapshot();
    if (active.length === 0) {
      notice("arXiv Daily: no active tasks to cancel");
      return;
    }
    plugin.operations.cancelAll();
    notice(`arXiv Daily: cancellation requested for ${active.length} active task${active.length === 1 ? "" : "s"}`);
  }

  function openSetPaperMarkModal() {
    new PaperMarkModal(plugin.app, (id, mark) => {
      if (!id || !mark) return;
      runDetached(setPaperMark(id, mark), `mark ${id}`);
    }, notice).open();
  }

  function openCreatePaperNoteModal() {
    new PaperIdModal(
      plugin.app,
      "Create arXiv Daily paper note",
      "arXiv ID or URL",
      "Create note",
      (raw) => {
        if (!raw) return;
        const id = normalizeArxivId(raw);
        if (!id) {
          notice("Invalid arXiv ID");
          return;
        }
        runDetached(createPaperNote(id), `create paper note for ${id}`);
      },
      notice,
    ).open();
  }

  async function setCurrentPaperMark(mark: PaperMark) {
    const id = getCurrentPaperId(plugin);
    if (!id) {
      notice("arXiv Daily: current note is not an indexed arXiv paper");
      return;
    }
    await setPaperMark(id, mark);
  }

  async function setPaperMark(rawId: string, mark: PaperMark) {
    const id = normalizeArxivId(rawId);
    if (!id) {
      notice("Invalid arXiv ID");
      return;
    }
    await plugin.withOutputOperation(
      mark === "saved" ? "paper-note" : "paper-index",
      `Set paper mark: ${id}`,
      id,
      async () => {
        const store = plugin.buildPaperIndex();
        const patch = patchForMark(mark);
        let entry: PaperIndexEntry | null = null;
        if (patch.status !== undefined) {
          entry = await store.setStatus(id, patch.status);
          if (!entry) {
            notice(`arXiv Daily: ${id} is not in papers.json`);
            return;
          }
        }
        if (patch.priority !== undefined) {
          entry = await store.setPriority(id, patch.priority);
          if (!entry) {
            notice(`arXiv Daily: ${id} is not in papers.json`);
            return;
          }
        }
        if (!entry) {
          notice(`arXiv Daily: ${id} is not in papers.json`);
          return;
        }
        if (mark === "saved") {
          await ensurePaperNote(plugin, store, entry);
        }
        notice(`arXiv Daily: ${id} marked ${labelForMark(mark)}`);
      },
    );
    // An open dashboard still shows the mark from before papers.json changed.
    await refreshOpenDashboardViews(plugin);
  }

  async function createPaperNote(rawId: string) {
    const id = normalizeArxivId(rawId);
    if (!id) {
      notice("Invalid arXiv ID");
      return;
    }
    await plugin.withOutputOperation(
      "paper-note",
      `Create paper note: ${id}`,
      id,
      async () => {
        const store = plugin.buildPaperIndex();
        const entry = await store.get(id);
        if (!entry) {
          notice(`arXiv Daily: ${id} is not in papers.json`);
          return;
        }
        const path = await ensurePaperNote(plugin, store, entry);
        await plugin.app.workspace.openLinkText(path, "", false);
        notice(`arXiv Daily: paper note ready at ${path}`);
      },
    );
  }

  function openArxivIdPicker() {
    if (!gateLlm()) return;
    new ArxivIdModal(plugin.app, (raw) => {
      if (!raw) return;
      runDetached(
        (async () => {
          notice(`arXiv Daily: summarizing ${raw}…`);
          const today = formatDate(todayInTz(new Date(), tz()));
          const result = await plugin.manualFetch.fetchAndSummarize(raw, today);
          notice(`arXiv Daily: ${describeManualResult(result)}`, 10_000);
          if (result.kind === "done" || result.kind === "already_exists") {
            await refreshOpenDashboardViews(plugin);
            await plugin.app.workspace.openLinkText(result.path, "", false);
          }
        })(),
        `summarize ${raw}`,
      );
    }, notice).open();
  }

  async function openTodayDaily() {
    // The writer normalizes the configured daily directory (trailing slash,
    // backslashes) exactly as the pipeline did when it wrote the file.
    const path = plugin.buildMarkdownWriter().dailyPath(today());
    const file = plugin.app.vault.getAbstractFileByPath(path);
    if (file) {
      await plugin.app.workspace.openLinkText(path, "", false);
    } else {
      notice(`No daily report at ${path}`);
    }
  }

  plugin.addCommand({
    id: "run-now",
    name: "Run today",
    callback: () => runDetached(runToday(), "run today"),
  });

  plugin.addCommand({
    id: "run-for-date",
    name: "Run for date…",
    callback: openDatePicker,
  });

  plugin.addCommand({
    id: "run-all-pending",
    name: "Run all pending in lookback window",
    callback: () => runDetached(runAllPending(), "run pending dates"),
  });

  plugin.addCommand({
    id: "retry-failed",
    name: "Retry failed dates in lookback window",
    callback: () =>
      runDetached(retryFailedInLookback(), "retry failed dates"),
  });

  plugin.addCommand({
    id: "force-run-for-date",
    name: "Force run for date…",
    callback: openForceDatePicker,
  });

  plugin.addCommand({
    id: "clear-run-state",
    name: "Clear run state…",
    callback: () => runDetached(clearRunState(), "clear run state"),
  });

  plugin.addCommand({
    id: "cancel-current-run",
    name: "Cancel active tasks",
    callback: cancelCurrentRun,
  });

  plugin.addCommand({
    id: "summarize-by-id",
    name: "Summarize by paper ID…",
    callback: openArxivIdPicker,
  });

  plugin.addCommand({
    id: "set-paper-status",
    name: "Set paper mark…",
    callback: openSetPaperMarkModal,
  });

  plugin.addCommand({
    id: "create-paper-note",
    name: "Create paper note…",
    callback: openCreatePaperNoteModal,
  });

  for (const mark of PAPER_MARKS) {
    plugin.addCommand({
      id: `mark-current-${mark.value}`,
      name: `Mark current paper as ${mark.label}`,
      callback: () =>
        runDetached(setCurrentPaperMark(mark.value), `mark current paper ${mark.value}`),
    });
  }

  plugin.addCommand({
    id: "open-today",
    name: "Open today's daily report",
    callback: () => runDetached(openTodayDaily(), "open today's daily report"),
  });

  plugin.addCommand({
    id: "send-test-email",
    name: "Send test email",
    callback: () =>
      runDetached(
        (async () => {
          notice("arXiv Daily: sending test email…");
          const message = await plugin.sendTestEmail();
          notice(message, 8_000);
        })(),
        "send test email",
      ),
  });

  plugin.addCommand({
    id: "open-reading-dashboard",
    name: "Open reading dashboard",
    callback: () => runDetached(openDashboardView(plugin), "open dashboard"),
  });

  plugin.addCommand({
    id: "review-personal-library-directions",
    name: "Review personal library directions",
    callback: () => {
      try {
        plugin.openPersonalLibraryDirectionReview();
      } catch (error) {
        plugin.logger.error("commands: failed to open personal library direction review", error);
        notice("arXiv Daily: direction review could not be opened. Try again.", 10_000);
      }
    },
  });

  /**
   * Secondary personal library actions used to sit behind a "Manage…" menu in
   * settings. The settings row now shows at most three buttons, so these live
   * in the command palette only.
   */
  const requireLibraryFolder = (): boolean => {
    if (plugin.getLibraryConnectionStatus().kind !== "disconnected") return true;
    notice("arXiv Daily: choose a personal library folder in settings first.", 10_000);
    return false;
  };

  plugin.addCommand({
    id: "preview-personal-library-files",
    name: "Preview personal library files",
    callback: () => {
      if (!requireLibraryFolder()) return;
      runDetached(
        (async () => {
          try {
            const preview = await plugin.previewLibraryInventory();
            showLibraryInventoryPreview(plugin.app, preview);
          } catch (error) {
            plugin.logger.error("commands: personal library preview failed", error);
            notice(`arXiv Daily: personal library preview failed: ${errorMessage(error)}`, 10_000);
          }
        })(),
        "preview personal library files",
      );
    },
  });

  // Scan walks the library folder, re-identifies files (arXiv id resolution,
  // including title lookups) and rewrites the stored catalog — it does work and
  // can take a while. Reload only re-reads the already-stored catalog from
  // disk; it never touches the folder.
  plugin.addCommand({
    id: "scan-personal-library",
    name: "Scan personal library folder (rebuild catalog)",
    callback: () => {
      if (!requireLibraryFolder()) return;
      runDetached(
        (async () => {
          notice("arXiv Daily: scanning personal library folder…");
          try {
            const catalog = await plugin.scanPersonalLibrary();
            showPersonalLibraryCatalogSummary(plugin.app, catalog);
          } catch (error) {
            plugin.logger.error("commands: personal library scan failed", error);
            notice(`arXiv Daily: personal library scan failed: ${errorMessage(error)}`, 10_000);
          }
        })(),
        "scan personal library folder",
      );
    },
  });

  plugin.addCommand({
    id: "reload-personal-library-catalog",
    name: "Reload personal library catalog from disk",
    callback: () => {
      if (!requireLibraryFolder()) return;
      runDetached(
        (async () => {
          try {
            const catalog = await plugin.reloadPersonalLibraryCatalog();
            if (!catalog) {
              notice("arXiv Daily: choose a personal library folder in settings first.", 10_000);
              return;
            }
            showPersonalLibraryCatalogSummary(plugin.app, catalog);
          } catch (error) {
            plugin.logger.error("commands: personal library catalog reload failed", error);
            notice(`arXiv Daily: personal library catalog reload failed: ${errorMessage(error)}`, 10_000);
          }
        })(),
        "reload personal library catalog",
      );
    },
  });

  plugin.addCommand({
    id: "index-personal-library-fulltext",
    name: "Index personal library titles and abstracts",
    callback: () =>
      runDetached(
        (async () => {
          notice("arXiv Daily: indexing personal library titles and abstracts…");
          try {
            const summary = await plugin.indexPersonalLibraryFullText();
            notice(
              `arXiv Daily: ${describeFullTextIndexCompletion(summary, {
                libraryContext: plugin.getLastFullTextIndexLibraryContext(),
              })}`,
              10_000,
            );
          } catch (error) {
            if (isCancellationError(error)) {
              notice("arXiv Daily: indexing cancelled. You can build the index again when ready.", 10_000);
              return;
            }
            plugin.logger.error("commands: personal library full-text indexing failed", error);
            notice(`arXiv Daily: library indexing failed: ${errorMessage(error)}`, 10_000);
          }
        })(),
        "index personal library full text",
      ),
  });

  plugin.addCommand({
    id: "maintain-personal-library-search-index",
    name: "Clean up old personal library search indexes…",
    callback: () => runDetached((async () => {
      const choice = await chooseModal(plugin.app, "Clean up old search indexes",
        "Close all other Obsidian windows, CLI commands and workbench clients using this vault, and keep them closed until cleanup finishes. Current and backup indexes are kept. Old-model paper files are retained.",
        [{ label: "Cancel", value: "cancel" }, { label: "Other clients are closed — clean up", value: "maintain", cta: true }]);
      if (choice !== "maintain") return;
      const report = await plugin.maintainPersonalLibraryFullTextGenerations();
      notice(`arXiv Daily: removed ${report.removedGenerationIds.length} old search indexes. Old-model paper files were retained.`, 10_000);
    })(), "clean up old personal library search indexes"),
  });

  plugin.addCommand({
    id: "search-personal-library-fulltext",
    name: "Search personal library titles and abstracts…",
    callback: () =>
      new FullTextQueryModal(plugin.app, (query) => {
        if (!query) return;
        runDetached(
          (async () => {
            try {
              const matches = await plugin.searchPersonalLibraryFullText(query);
              if (matches.length === 0) {
                notice("arXiv Daily: no similar papers found in the title-and-abstract index", 10_000);
                return;
              }
              new FullTextSearchResultsModal(plugin.app, matches, {
                openLibraryPdf: async (match) => {
                  if (!match.filePath) throw new Error("The matching library PDF path is unavailable");
                  await plugin.openPersonalLibraryFullTextEvidence({
                    paperKey: match.paperKey,
                    filePath: match.filePath,
                  });
                },
                onActionError: (error, action) => {
                  plugin.logger.error(`commands: ${action.toLowerCase()} failed for library evidence`, error);
                  notice(`arXiv Daily: ${action} failed: ${errorMessage(error)}`);
                },
              }).open();
            } catch (error) {
              plugin.logger.error("commands: personal library full-text search failed", error);
              notice(`arXiv Daily: library search failed: ${errorMessage(error)}`, 10_000);
            }
          })(),
          "search personal library full text",
        );
      }, notice).open(),
  });

  plugin.addCommand({
    id: "diagnose-fulltext-runtime",
    name: "Diagnose library search runtime (pdf.js + embeddings)",
    callback: () =>
      runDetached(
        (async () => {
          notice("arXiv Daily: diagnosing library search runtime…");
          try {
            const report = await plugin.diagnoseFullTextRuntime();
            const text = formatFullTextRuntimeDiagnostics(report);
            plugin.logger.info(`library search runtime diagnostics:\n${text}`);
            notice(
              `arXiv Daily: library search runtime — ${summarizeFullTextRuntimeDiagnostics(report)}`,
              15_000,
            );
            new FullTextRuntimeDiagnosticsModal(plugin.app, text).open();
          } catch (error) {
            if (isCancellationError(error)) {
              notice("arXiv Daily: library search runtime diagnostics cancelled.");
              return;
            }
            plugin.logger.error("commands: library search runtime diagnostics failed", error);
            notice(`arXiv Daily: library search runtime diagnostics failed: ${errorMessage(error)}`, 10_000);
          }
        })(),
        "diagnose library search runtime",
      ),
  });

  plugin.addCommand({
    id: "show-state",
    name: "Show recent run state",
    callback: () => new StateModal(plugin.app, plugin).open(),
  });

  plugin.addCommand({
    id: "show-run-history",
    name: "Show run history",
    callback: () => new RunHistoryModal(plugin.app, plugin).open(),
  });

  plugin.addCommand({
    id: "show-diagnostics",
    name: "Show diagnostics",
    callback: () => new DiagnosticsModal(plugin.app, plugin).open(),
  });

  const dashboardRibbonIcon = plugin.addRibbonIcon(
    "book-open-check",
    "Reading dashboard",
    () => {
      runDetached(openDashboardView(plugin), "open dashboard from ribbon");
    },
  );
  dashboardRibbonIcon.addClass("arxiv-daily-ribbon-dashboard");
}

export type PaperMark =
  | "inbox"
  | "watch"
  | "read"
  | "highlight"
  | "saved"
  | "ignored";
type CommandNotice = (message: string, timeoutMs?: number) => void;

export const PAPER_MARKS: Array<{ value: PaperMark; label: string }> = [
  { value: "inbox", label: "Unmarked" },
  { value: "watch", label: "Watch" },
  { value: "read", label: "Read" },
  { value: "highlight", label: "Highlight" },
  { value: "saved", label: "Saved" },
  { value: "ignored", label: "Ignored" },
];

function isPaperMark(value: string): value is PaperMark {
  return PAPER_MARKS.some((mark) => mark.value === value);
}

function labelForMark(mark: PaperMark): string {
  return PAPER_MARKS.find((item) => item.value === mark)?.label ?? mark;
}

export interface PaperMarkPatch {
  status?: PaperStatus;
  priority?: PaperPriority;
}

/**
 * Reading-status marks only touch `status` so existing star/priority is kept;
 * Highlight only touches `priority` so existing reading status (read/saved/etc.)
 * is preserved on shared `papers.json`.
 */
export function patchForMark(mark: PaperMark): PaperMarkPatch {
  if (mark === "watch") return { status: "to_read" };
  if (mark === "read") return { status: "read" };
  if (mark === "highlight") return { priority: "high" };
  if (mark === "saved") return { status: "saved" };
  if (mark === "ignored") return { status: "ignored" };
  return { status: "inbox" };
}

class ArxivIdModal extends ArxivDailyModal {
  private value = "";
  constructor(
    app: App,
    private onSubmit: (raw: string | null) => void,
    private notice: CommandNotice,
  ) {
    super(app);
  }
  onOpen() {
    const { contentEl } = this;
    contentEl.createEl("h2", { text: "Summarize paper by ID" });
    let inputEl: HTMLInputElement | null = null;
    let submitButton: HTMLButtonElement | null = null;
    new Setting(contentEl)
      .setName("Paper ID or URL")
      .setDesc("For example, paper ID 2605.08080 or its source URL.")
      .addText((t) => {
        inputEl = t.inputEl;
        t.setPlaceholder("2605.08080").onChange((v) => {
          this.value = v.trim();
        });
      });
    new Setting(contentEl).addButton((b) => {
      submitButton = b.buttonEl;
      b
        .setButtonText("Summarize")
        .setCta()
        .onClick(() => {
          if (!this.value) {
            this.notice("Please enter an arXiv ID");
            return;
          }
          this.close();
          this.onSubmit(this.value);
        });
    });
    if (inputEl && submitButton) bindEnterToButton(inputEl, submitButton);
  }
  onClose() {
    this.contentEl.empty();
  }
}

class FullTextQueryModal extends ArxivDailyModal {
  private value = "";
  constructor(
    app: App,
    private onSubmit: (query: string | null) => void,
    private notice: CommandNotice,
  ) {
    super(app);
  }
  onOpen() {
    const { contentEl } = this;
    contentEl.createEl("h2", { text: "Search personal library titles and abstracts" });
    let inputEl: HTMLInputElement | null = null;
    let submitButton: HTMLButtonElement | null = null;
    new Setting(contentEl)
      .setName("Query")
      .setDesc("A research question or description; matched against indexed titles and abstracts")
      .addText((t) => {
        inputEl = t.inputEl;
        t.setPlaceholder("e.g. graph neural networks for node classification")
          .onChange((v) => {
            this.value = v.trim();
          });
      });
    new Setting(contentEl).addButton((b) => {
      submitButton = b.buttonEl;
      b
        .setButtonText("Search")
        .setCta()
        .onClick(() => {
          if (!this.value) {
            this.notice("Please enter a query");
            return;
          }
          this.close();
          this.onSubmit(this.value);
        });
    });
    if (inputEl && submitButton) bindEnterToButton(inputEl, submitButton);
  }
  onClose() {
    this.contentEl.empty();
  }
}

export class FullTextSearchResultsModal extends ArxivDailyModal {
  constructor(
    app: App,
    private readonly matches: readonly LibraryFullTextMatch[],
    private readonly options: LibrarySearchBlockOptions,
  ) {
    super(app);
  }

  onOpen(): void {
    this.contentEl.createEl("h2", { text: "Library search results" });
    const results = this.contentEl.createDiv({ cls: "arxiv-daily-fulltext-search-results" });
    renderLibrarySearchBlock(results, {
      kind: "matches",
      matches: this.matches,
    }, this.options);
  }

  onClose(): void {
    this.contentEl.empty();
  }
}

class PaperIdModal extends ArxivDailyModal {
  private value = "";
  constructor(
    app: App,
    private title: string,
    private fieldName: string,
    private buttonText: string,
    private onSubmit: (raw: string | null) => void,
    private notice: CommandNotice,
  ) {
    super(app);
  }
  onOpen() {
    const { contentEl } = this;
    contentEl.createEl("h2", { text: this.title });
    let inputEl: HTMLInputElement | null = null;
    let submitButton: HTMLButtonElement | null = null;
    new Setting(contentEl)
      .setName(this.fieldName)
      .setDesc("For example, paper ID 2605.08080 or its source URL.")
      .addText((t) => {
        inputEl = t.inputEl;
        t.setPlaceholder("2605.08080").onChange((v) => {
          this.value = v.trim();
        });
      });
    new Setting(contentEl).addButton((b) => {
      submitButton = b.buttonEl;
      b
        .setButtonText(this.buttonText)
        .setCta()
        .onClick(() => {
          if (!this.value) {
            this.notice("Please enter an arXiv ID");
            return;
          }
          this.close();
          this.onSubmit(this.value);
        });
    });
    if (inputEl && submitButton) bindEnterToButton(inputEl, submitButton);
  }
  onClose() {
    this.contentEl.empty();
  }
}

class PaperMarkModal extends ArxivDailyModal {
  private value = "";
  private mark: PaperMark = "watch";
  constructor(
    app: App,
    private onSubmit: (id: string | null, mark: PaperMark | null) => void,
    private notice: CommandNotice,
  ) {
    super(app);
  }
  onOpen() {
    const { contentEl } = this;
    contentEl.createEl("h2", { text: "Set paper mark" });
    let inputEl: HTMLInputElement | null = null;
    let submitButton: HTMLButtonElement | null = null;
    new Setting(contentEl)
      .setName("Paper ID or URL")
      .setDesc("Paper must already exist in the internal paper index")
      .addText((t) => {
        inputEl = t.inputEl;
        t.setPlaceholder("2605.08080").onChange((v) => {
          this.value = v.trim();
        });
      });
    new Setting(contentEl)
      .setName("Mark")
      .addDropdown((d) => {
        for (const mark of PAPER_MARKS) d.addOption(mark.value, mark.label);
        d.setValue(this.mark).onChange((v) => {
          if (isPaperMark(v)) this.mark = v;
        });
      });
    new Setting(contentEl).addButton((b) => {
      submitButton = b.buttonEl;
      b
        .setButtonText("Set mark")
        .setCta()
        .onClick(() => {
          if (!this.value) {
            this.notice("Please enter an arXiv ID");
            return;
          }
          this.close();
          this.onSubmit(this.value, this.mark);
        });
    });
    if (inputEl && submitButton) bindEnterToButton(inputEl, submitButton);
  }
  onClose() {
    this.contentEl.empty();
  }
}

class StateModal extends ArxivDailyModal {
  constructor(app: App, private plugin: ArxivDailyPlugin) {
    super(app);
  }
  onOpen() {
    const { contentEl } = this;
    contentEl.createEl("h2", { text: "Recent run state" });
    const snap = this.plugin.stateStore.snapshot();
    const entries = Object.entries(snap).sort((a, b) => (a[0] < b[0] ? 1 : -1));
    if (entries.length === 0) {
      contentEl.createEl("p", { text: "No runs yet." });
      return;
    }
    const ul = contentEl.createEl("ul");
    for (const [date, e] of entries.slice(0, 20)) {
      const li = ul.createEl("li");
      li.setText(
        `${date}: ${e.status} (attempts=${e.attempts}` +
          (e.papersWritten != null ? `, papers=${e.papersWritten}` : "") +
          (e.error ? `, err=${e.error.slice(0, 80)}` : "") +
          `)`,
      );
    }
  }
  onClose() {
    this.contentEl.empty();
  }
}

class RunHistoryModal extends ArxivDailyModal {
  constructor(app: App, private plugin: ArxivDailyPlugin) {
    super(app);
  }
  onOpen() {
    const { contentEl } = this;
    contentEl.createEl("h2", { text: "Run history" });
    const textarea = contentEl.createEl("textarea", {
      cls: "arxiv-daily-diagnostics-textarea",
    });
    textarea.value = "Loading run history…";
    textarea.readOnly = true;
    let report = textarea.value;
    void this.plugin.runHistoryStore
      .readLatest(100)
      .then((records) => {
        report = formatRunHistoryRecords(records);
        textarea.value = report;
      })
      .catch((e) => {
        this.plugin.logger.warn("run history load failed", e);
        report = `Failed to load run history: ${(e as Error).message}`;
        textarea.value = report;
      });
    new Setting(contentEl).addButton((b) =>
      b
        .setButtonText("Copy")
        .setCta()
        .onClick(async () => {
          try {
            const clipboard = textarea.ownerDocument.defaultView?.navigator.clipboard;
            if (!clipboard?.writeText) {
              textarea.select();
              new Notice("Clipboard unavailable; run history text is selected");
              return;
            }
            await clipboard.writeText(report);
            this.plugin.logger.info("Run history copied");
            new Notice("Run history copied");
          } catch (e) {
            this.plugin.logger.warn("Could not copy run history; text is selectable", e);
            textarea.select();
            new Notice("Could not copy run history; text is selectable");
          }
        }),
    );
  }
  onClose() {
    this.contentEl.empty();
  }
}

export class DiagnosticsModal extends ArxivDailyModal {
  constructor(app: App, private plugin: ArxivDailyPlugin) {
    super(app);
  }
  onOpen() {
    const { contentEl } = this;
    contentEl.createEl("h2", { text: "Diagnostics" });
    const textarea = contentEl.createEl("textarea", {
      cls: "arxiv-daily-diagnostics-textarea",
    });
    textarea.value = "Loading diagnostics…";
    textarea.readOnly = true;
    let report = textarea.value;
    void buildSafePluginDiagnosticsReport(this.plugin)
      .then((value) => {
        report = value;
        textarea.value = report;
      })
      .catch((error) => {
        this.plugin.logger.warn("diagnostics render failed", error);
        report = `Failed to build diagnostics: ${errorMessage(error)}`;
        textarea.value = report;
      });
    new Setting(contentEl).addButton((b) =>
      b
        .setButtonText("Copy")
        .setCta()
        .onClick(async () => {
          try {
            const clipboard = textarea.ownerDocument.defaultView?.navigator.clipboard;
            if (!clipboard?.writeText) {
              textarea.select();
              new Notice("Clipboard unavailable; diagnostics text is selected");
              return;
            }
            await clipboard.writeText(report);
            this.plugin.logger.info("Diagnostics copied");
            new Notice("Diagnostics copied");
          } catch (e) {
            this.plugin.logger.warn("Could not copy diagnostics; text is selectable", e);
            textarea.select();
            new Notice("Could not copy diagnostics; text is selectable");
          }
        }),
    );
  }
  onClose() {
    this.contentEl.empty();
  }
}

class FullTextRuntimeDiagnosticsModal extends ArxivDailyModal {
  constructor(app: App, private readonly report: string) {
    super(app);
  }
  onOpen() {
    const { contentEl } = this;
    contentEl.createEl("h2", { text: "arXiv Daily library search runtime diagnostics" });
    const textarea = contentEl.createEl("textarea", {
      cls: "arxiv-daily-diagnostics-textarea",
    });
    textarea.value = this.report;
    textarea.readOnly = true;
    new Setting(contentEl).addButton((b) =>
      b
        .setButtonText("Copy")
        .setCta()
        .onClick(async () => {
          try {
            const clipboard = textarea.ownerDocument.defaultView?.navigator.clipboard;
            if (!clipboard?.writeText) {
              textarea.select();
              new Notice("Clipboard unavailable; diagnostics text is selected");
              return;
            }
            await clipboard.writeText(this.report);
            new Notice("arXiv Daily: diagnostics copied");
          } catch {
            textarea.select();
            new Notice("Could not copy diagnostics; text is selectable");
          }
        }),
    );
  }
  onClose() {
    this.contentEl.empty();
  }
}

function getCurrentPaperId(plugin: ArxivDailyPlugin): string | null {
  const file = plugin.app.workspace.getActiveFile();
  const frontmatter = file
    ? plugin.app.metadataCache.getFileCache(file)?.frontmatter
    : null;
  const fromFrontmatter = normalizeArxivId(
    String(frontmatter?.arxiv_id ?? frontmatter?.arxiv ?? ""),
  );
  if (fromFrontmatter) return fromFrontmatter;
  const basename =
    typeof file?.basename === "string"
      ? file.basename
      : typeof file?.name === "string"
      ? file.name.replace(/\.md$/i, "")
      : "";
  return normalizeArxivId(basename);
}

function errorMessage(error: unknown): string {
  if (error instanceof Error && error.message) return error.message;
  return String(error);
}
