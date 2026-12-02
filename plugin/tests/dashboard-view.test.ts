import { beforeAll, describe, expect, it, vi } from "vitest";
import { Modal, TFile } from "obsidian";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  ARXIV_DAILY_DASHBOARD_VIEW,
  applyStarButtonState,
  collectIndexedDetailSummaryRefs,
  dashboardHistoryPathSet,
  dashboardOccurrenceProvenanceLines,
  defaultSortDirection,
  deferDashboardAction,
  executeObsidianCommand,
  bindSearchClearButton,
  expectedDetailSummaryPath,
  filterDashboardMarkdownFiles,
  formatDeleteDetailSummaryMessage,
  formatLogEntries,
  isExpectedGeneratedDetailSummary,
  openDashboardView,
  openMarkdownFileOnce,
  paginateDashboardRows,
  refreshOpenDashboardViews,
  registerDashboardView,
  shouldForceDashboardHistorySyncAfterDetailDeletion,
  shouldSkipDashboardHistorySync,
  trashFileWithUserPreference,
} from "../src/dashboard/view";
import { HubModal } from "../src/dashboard/hub-modal";
import {
  DEFAULT_SETTINGS,
  PaperIndexStore,
  type StorageAdapter,
} from "@arxiv-daily/core";
import type { PaperIndexEntry } from "@arxiv-daily/core";

const dashboardViewSource = readFileSync(
  resolve(process.cwd(), "src/dashboard/view.ts"),
  "utf-8",
);
const detailRefsSource = readFileSync(
  resolve(process.cwd(), "src/dashboard/detail-refs.ts"),
  "utf-8",
);
const hubModalSource = readFileSync(
  resolve(process.cwd(), "src/dashboard/hub-modal.ts"),
  "utf-8",
);
const pluginStyles = readFileSync(resolve(process.cwd(), "styles.css"), "utf-8");

function makeStorage(initialFiles: Record<string, string>) {
  const files = { ...initialFiles };
  return {
    normalizePath: (path: string) => path.replace(/\\/g, "/"),
    async readText(path: string) {
      if (!(path in files)) throw new Error(`missing ${path}`);
      return files[path];
    },
    async writeText(path: string, content: string) {
      files[path] = content;
    },
    async exists(path: string) {
      return path in files;
    },
    async mkdir() {},
    async rename(from: string, to: string) {
      files[to] = files[from];
      delete files[from];
    },
    async remove(path: string) {
      delete files[path];
    },
  } satisfies StorageAdapter;
}

describe("openDashboardView", () => {
  it("activates an existing dashboard leaf with the Obsidian 1.4 API", async () => {
    const leaf = { setViewState: vi.fn() };
    const workspace = {
      getLeavesOfType: vi.fn().mockReturnValue([leaf]),
      getLeaf: vi.fn(),
      setActiveLeaf: vi.fn(),
    };

    await openDashboardView({ app: { workspace } } as any);

    expect(workspace.getLeavesOfType).toHaveBeenCalledWith(
      ARXIV_DAILY_DASHBOARD_VIEW,
    );
    expect(workspace.setActiveLeaf).toHaveBeenCalledWith(leaf, { focus: true });
    expect(workspace.getLeaf).not.toHaveBeenCalled();
    expect(leaf.setViewState).not.toHaveBeenCalled();
  });

  it("creates a dashboard leaf when none exists", async () => {
    const leaf = { setViewState: vi.fn().mockResolvedValue(undefined) };
    const workspace = {
      getLeavesOfType: vi.fn().mockReturnValue([]),
      getLeaf: vi.fn().mockReturnValue(leaf),
      setActiveLeaf: vi.fn(),
    };

    await openDashboardView({ app: { workspace } } as any);

    expect(workspace.getLeaf).toHaveBeenCalledWith(true);
    expect(leaf.setViewState).toHaveBeenCalledWith({
      type: ARXIV_DAILY_DASHBOARD_VIEW,
      active: true,
    });
    expect(workspace.setActiveLeaf).toHaveBeenCalledWith(leaf, { focus: true });
  });
});

describe("openMarkdownFileOnce", () => {
  it("activates an already open markdown file with the Obsidian 1.4 API", async () => {
    const leaf = {
      getViewState: vi.fn().mockReturnValue({
        state: { file: "arxiv-daily/papers/2606.12345.md" },
      }),
    };
    const workspace = {
      getLeavesOfType: vi.fn().mockReturnValue([leaf]),
      setActiveLeaf: vi.fn(),
      openLinkText: vi.fn().mockResolvedValue(undefined),
    };

    await openMarkdownFileOnce(
      { workspace },
      "arxiv-daily/papers/2606.12345.md",
    );

    expect(workspace.getLeavesOfType).toHaveBeenCalledWith("markdown");
    expect(workspace.setActiveLeaf).toHaveBeenCalledWith(leaf, { focus: true });
    expect(workspace.openLinkText).not.toHaveBeenCalled();
  });

  it("opens the markdown file when no existing leaf matches", async () => {
    const workspace = {
      getLeavesOfType: vi.fn().mockReturnValue([
        { view: { file: { path: "arxiv-daily/papers/2606.54321.md" } } },
      ]),
      setActiveLeaf: vi.fn(),
      openLinkText: vi.fn().mockResolvedValue(undefined),
    };

    await openMarkdownFileOnce(
      { workspace },
      "arxiv-daily/papers/2606.12345.md",
    );

    expect(workspace.setActiveLeaf).not.toHaveBeenCalled();
    expect(workspace.openLinkText).toHaveBeenCalledWith(
      "arxiv-daily/papers/2606.12345.md",
      "",
      false,
    );
  });
});

describe("deferDashboardAction", () => {
  it("runs modal-opening menu actions after the current event loop", () => {
    vi.useFakeTimers();
    const action = vi.fn();

    deferDashboardAction(action);

    expect(action).not.toHaveBeenCalled();
    vi.runAllTimers();
    expect(action).toHaveBeenCalledTimes(1);
    vi.useRealTimers();
  });
});

describe("executeObsidianCommand", () => {
  it("uses executeCommandById when available", async () => {
    const executeCommandById = vi.fn().mockReturnValue(true);

    const executed = await executeObsidianCommand(
      { commands: { executeCommandById } },
      "arxiv-daily-run-for-date",
    );

    expect(executed).toBe(true);
    expect(executeCommandById).toHaveBeenCalledWith(
      "arxiv-daily-run-for-date",
    );
  });

  it("tries the Obsidian plugin-prefixed command id first", async () => {
    const executeCommandById = vi
      .fn()
      .mockReturnValueOnce(false)
      .mockReturnValueOnce(true);

    const executed = await executeObsidianCommand(
      { commands: { executeCommandById } },
      "arxiv-daily-run-for-date",
      "arxiv-daily",
    );

    expect(executed).toBe(true);
    expect(executeCommandById).toHaveBeenNthCalledWith(
      1,
      "arxiv-daily:arxiv-daily-run-for-date",
    );
    expect(executeCommandById).toHaveBeenNthCalledWith(
      2,
      "arxiv-daily-run-for-date",
    );
  });

  it("uses the registered command id when the registry is available", async () => {
    const executeCommandById = vi.fn().mockReturnValue(true);

    const executed = await executeObsidianCommand(
      {
        commands: {
          executeCommandById,
          commands: {
            "arxiv-daily-run-for-date": {},
          },
        },
      },
      "arxiv-daily-run-for-date",
      "arxiv-daily",
    );

    expect(executed).toBe(true);
    expect(executeCommandById).toHaveBeenCalledTimes(1);
    expect(executeCommandById).toHaveBeenCalledWith(
      "arxiv-daily-run-for-date",
    );
  });

  it("falls back to command callbacks when executeCommandById is unavailable", async () => {
    const callback = vi.fn();

    const executed = await executeObsidianCommand(
      {
        commands: {
          commands: {
            "arxiv-daily-run-for-date": { callback },
          },
        },
      },
      "arxiv-daily-run-for-date",
    );

    expect(executed).toBe(true);
    expect(callback).toHaveBeenCalledTimes(1);
  });

  it("finds plugin-prefixed callbacks in the command registry", async () => {
    const callback = vi.fn();

    const executed = await executeObsidianCommand(
      {
        commands: {
          commands: {
            "arxiv-daily:arxiv-daily-run-for-date": { callback },
          },
        },
      },
      "arxiv-daily-run-for-date",
      "arxiv-daily",
    );

    expect(executed).toBe(true);
    expect(callback).toHaveBeenCalledTimes(1);
  });

  it("returns false for missing commands", async () => {
    await expect(
      executeObsidianCommand({ commands: { commands: {} } }, "missing"),
    ).resolves.toBe(false);
  });
});

describe("dashboard manual summaries", () => {
  it("refreshes every open dashboard view from the vault", async () => {
    const refreshA = vi.fn().mockResolvedValue(undefined);
    const refreshB = vi.fn().mockResolvedValue(undefined);
    const plugin = {
      app: {
        workspace: {
          getLeavesOfType: vi.fn(() => [
            { view: { refreshFromVault: refreshA } },
            { view: { refreshFromVault: refreshB } },
          ]),
        },
      },
    };

    await refreshOpenDashboardViews(plugin as any);

    expect(refreshA).toHaveBeenCalledTimes(1);
    expect(refreshB).toHaveBeenCalledTimes(1);
  });

  it("opens only successful results and forces history refresh before opening", () => {
    const body = dashboardViewSource.match(
      /private async summarizeDetailById\([\s\S]*?\n  private async openDailyReport/,
    )?.[0];
    expect(body).toContain('result.kind !== "done" && result.kind !== "already_exists"');
    expect(body).toContain("this.lastSyncedHistoryPaths = null");
    expect(body).toContain("await this.reloadIndex()");
    expect(body).toContain("openMarkdownFileOnce");
  });
});

describe("dashboard date-run controls", () => {
  it("runs the selected scheduler path and always refreshes the dashboard", () => {
    const body = dashboardViewSource.match(
      /private async runSelectedDate\([\s\S]*?\n  private async runToday/,
    )?.[0];

    expect(body).toBeDefined();
    expect(body).toContain("forceRunForDate(date)");
    expect(body).toContain("runForDateNow(date)");
    expect(body).toContain("runManualDate(");
    expect(body).toMatch(/finally \{\s*await this\.reloadIndex\(\);/);
  });
});

describe("dashboard star controls", () => {
  it("updates the star button state in place", () => {
    const button = document.createElement("button");

    applyStarButtonState(button, true);

    expect(button.classList.contains("is-starred")).toBe(true);
    expect(button.getAttribute("aria-pressed")).toBe("true");
    expect(button.getAttribute("aria-label")).toBe("Unstar paper");

    applyStarButtonState(button, false);

    expect(button.classList.contains("is-starred")).toBe(false);
    expect(button.getAttribute("aria-pressed")).toBe("false");
    expect(button.getAttribute("aria-label")).toBe("Star paper");
  });

  it("rerenders query-dependent results and restores sensible focus", () => {
    const updateStarBody = dashboardViewSource.match(
      /private async updateStar\([\s\S]*?\n  private async openDetailSummary/,
    )?.[0];

    expect(updateStarBody).toBeDefined();
    expect(updateStarBody).toContain("this.dailyReports = this.loadDailyReports");
    expect(updateStarBody).toContain("refreshCalendarDailyReports");
    expect(updateStarBody).toContain("this.render()");
    expect(updateStarBody).toContain("nextButton.focus()");
    expect(updateStarBody).toContain(".arxiv-daily-dashboard__tab.is-active");
  });

  it("updates the detail-summary filter button state after toggling", () => {
    const filterBody = dashboardViewSource.match(
      /private renderToolbarFilter\([\s\S]*?\n  private countToolbarFilter/,
    )?.[0];

    expect(filterBody).toBeDefined();
    expect(filterBody).toContain('button.toggleClass("is-active", isActive)');
    expect(filterBody).toContain(
      'button.setAttribute("aria-pressed", String(isActive))',
    );
  });

  it("fully resets controls and cancels pending search debounce", () => {
    const resetBody = dashboardViewSource.match(
      /private resetFilters\(\)[\s\S]*?\n  private openSettings/,
    )?.[0];

    expect(resetBody).toBeDefined();
    expect(resetBody).toContain("clearSearchDebounce");
    expect(resetBody).toContain("this.render()");
    expect(resetBody).not.toContain("renderCurrentResults");
  });
});

describe("dashboard render regressions", () => {
  it("points missing configuration to the Settings onboarding steps", () => {
    expect(dashboardViewSource).toContain('text: "Finish setup in Settings"');
    expect(dashboardViewSource).toContain(
      'text: "Connect AI, choose paper sources, and describe your research interests, then generate your first report."',
    );
    expect(dashboardViewSource).toContain('"Open Settings"');
    expect(dashboardViewSource).not.toContain(
      "Add your LLM settings and at least one research topic",
    );
  });

  it("guards overlapping calendar month refreshes with a sequence token", () => {
    expect(dashboardViewSource).toContain("calendarRefreshSeq");
    expect(dashboardViewSource).toContain("refreshCalendarMonth");
    expect(dashboardViewSource).toContain("token !== this.calendarRefreshSeq");
  });

  it("refreshes toolbar filter counts after tab switches", () => {
    const renderToolbarBody = dashboardViewSource.match(
      /private renderToolbar\([\s\S]*?\n  private updateTabButtonState/,
    )?.[0];

    expect(renderToolbarBody).toBeDefined();
    expect(renderToolbarBody).toContain("updateToolbarFilterCounts");
  });
});

describe("HubModal tabs", () => {
  it("links each tabpanel to its tab button", () => {
    expect(hubModalSource).toContain('role: "tab"');
    expect(hubModalSource).toContain('"aria-selected": "false"');
    expect(hubModalSource).toContain('content.setAttribute("role", "tabpanel")');
    expect(hubModalSource).toContain('content.setAttribute("aria-labelledby", tabId)');
    expect(hubModalSource).toContain("button.id = tabId");
    expect(hubModalSource).toContain("content.id = panelId");
  });

  it("keeps Clear logs actionable only on the Logs tab", () => {
    expect(hubModalSource).toContain('text: "Clear logs"');
    expect(hubModalSource).toContain('const visible = this.activeTab === "logs"');
    expect(hubModalSource).toContain("this.clearButton.hidden = !visible");
    expect(hubModalSource).toContain("this.clearButton.disabled = !visible");
  });

  it("uses separate flex sizing classes for short viewports", () => {
    expect(hubModalSource).toContain('contentEl.addClass("arxiv-daily-hub-modal__content")');
    expect(pluginStyles).toContain(".arxiv-daily-hub-modal__content");
    expect(pluginStyles).toContain("min-height: 0");
    expect(pluginStyles).toContain("max-height: min(82vh, 740px)");
  });

  it("loads diagnostics through the shared safe report helper", () => {
    expect(hubModalSource).toContain("buildSafePluginDiagnosticsReport");
    expect(hubModalSource).toContain("private async loadDiagnostics");
  });

  it("does not repeat colliding output path derivation in the Hub fallback", async () => {
    let dailyDirDerivations = 0;
    let papersDirDerivations = 0;
    const output = {
      get dailyDir() {
        if (new Error().stack?.includes("derivePaperInboxPaths")) {
          dailyDirDerivations += 1;
        }
        return "arxiv/collision";
      },
      get papersDir() {
        if (new Error().stack?.includes("derivePaperInboxPaths")) {
          papersDirDerivations += 1;
        }
        return "arxiv/collision";
      },
    };
    const plugin = {
      settings: { ...DEFAULT_SETTINGS, output },
      manifest: { version: "0.4.1" },
      stateStore: { snapshot: vi.fn(() => ({})) },
      buildPaperIndex: vi.fn(() => new PaperIndexStore({
        normalizePath: (path: string) => path,
      } as StorageAdapter, output)),
      logger: {
        warn: vi.fn(),
        error: vi.fn(),
        getBuffer: vi.fn(() => []),
        clearBuffer: vi.fn(),
      },
    };
    const content = {
      setText: vi.fn(),
      scrollTop: 0,
      scrollHeight: 0,
    };
    const modal = new HubModal({} as any, plugin as any);
    (modal as any).panels.set("diagnostics", {
      button: {},
      content,
      text: "Loading diagnostics…",
    });

    await (modal as any).loadDiagnostics();

    const rendered = content.setText.mock.calls.at(-1)?.[0] as string;
    expect(rendered).toContain("path: unavailable");
    expect(rendered).toContain("error: paper_index_configuration_invalid");
    expect(plugin.buildPaperIndex).toHaveBeenCalledTimes(1);
    expect(dailyDirDerivations).toBe(1);
    expect(papersDirDerivations).toBe(1);
  });

  it("renders a safe Hub report for a corrupt index with no valid fallback", async () => {
    const primaryPath = "arxiv-daily/.index/papers.json";
    const privateMarker = "PRIVATE_HUB_INDEX_MARKER_9C2A";
    const store = new PaperIndexStore(
      makeStorage({ [primaryPath]: privateMarker }),
      DEFAULT_SETTINGS.output,
    );
    const plugin = {
      settings: DEFAULT_SETTINGS,
      manifest: { version: "0.4.1" },
      stateStore: { snapshot: vi.fn(() => ({})) },
      buildPaperIndex: vi.fn(() => store),
      logger: {
        warn: vi.fn(),
        error: vi.fn(),
        getBuffer: vi.fn(() => []),
        clearBuffer: vi.fn(),
      },
    };
    const content = {
      setText: vi.fn(),
      scrollTop: 0,
      scrollHeight: 0,
    };
    const modal = new HubModal({} as any, plugin as any);
    (modal as any).panels.set("diagnostics", {
      button: {},
      content,
      text: "Loading diagnostics…",
    });

    await (modal as any).loadDiagnostics();

    const rendered = content.setText.mock.calls.at(-1)?.[0] as string;
    const loggerText = plugin.logger.warn.mock.calls.flat().join("\n");
    expect(rendered).toContain("arXiv Daily Diagnostics");
    expect(rendered).toContain(`path: ${primaryPath}`);
    expect(rendered).toContain("error: paper_index_invalid");
    expect(rendered).not.toContain(privateMarker);
    expect(rendered).not.toContain("Loading diagnostics");
    expect(loggerText).toContain("paper_index_invalid");
    expect(loggerText).not.toContain(privateMarker);
    expect(plugin.buildPaperIndex).toHaveBeenCalledTimes(1);
  });

  it("renders a safe Hub report when a post-parse adapter probe fails", async () => {
    const primaryPath = "arxiv-daily/.index/papers.json";
    const privateMarker = "PRIVATE_MARKER_HUB_PROBE";
    const privateCauseMarker = `${privateMarker}_CAUSE`;
    const plugin = {
      settings: DEFAULT_SETTINGS,
      manifest: { version: "0.4.1" },
      stateStore: { snapshot: vi.fn(() => ({})) },
      app: {
        vault: {
          adapter: {
            exists: vi.fn(async () => {
              throw new Error(privateMarker, {
                cause: new Error(privateCauseMarker),
              });
            }),
          },
        },
      },
      buildPaperIndex: vi.fn(() => ({
        paths: { papersJsonPath: primaryPath },
        inspect: vi.fn(async () => ({
          inbox: { schemaVersion: 4, updatedAt: "", papers: {} },
          document: {
            schemaVersion: 4,
            papers: {
              "arxiv:2608.10003": {
                arxivId: "2608.10003",
                status: "saved",
                priority: "normal",
                seenDates: ["2026-08-10"],
                paperPath: "arxiv-daily/papers/2608.10003.md",
              },
            },
          },
          sourcePath: primaryPath,
          recoveredFromBackup: false,
        })),
      })),
      logger: {
        warn: vi.fn(),
        error: vi.fn(),
        getBuffer: vi.fn(() => []),
        clearBuffer: vi.fn(),
      },
    };
    const content = {
      setText: vi.fn(),
      scrollTop: 0,
      scrollHeight: 0,
    };
    const modal = new HubModal({} as any, plugin as any);
    (modal as any).panels.set("diagnostics", {
      button: {},
      content,
      text: "Loading diagnostics…",
    });

    await (modal as any).loadDiagnostics();

    const rendered = content.setText.mock.calls.at(-1)?.[0] as string;
    const loggerText = plugin.logger.warn.mock.calls.flat().join("\n");
    expect(rendered).toContain(`path: ${primaryPath}`);
    expect(rendered).toContain("error: paper_index_unavailable");
    expect(rendered).not.toContain(privateMarker);
    expect(rendered).not.toContain(privateCauseMarker);
    expect(loggerText).toContain("paper_index_unavailable");
    expect(loggerText).not.toContain(privateMarker);
    expect(loggerText).not.toContain(privateCauseMarker);
  });

  it("pins the log-level filter bar above the scrollable body and resets body scrollTop on refresh", () => {
    const plugin = {
      settings: DEFAULT_SETTINGS,
      manifest: { version: "0.6.7" },
      stateStore: { snapshot: vi.fn(() => ({})) },
      runHistoryStore: { readLatest: vi.fn(async () => []) },
      logger: {
        warn: vi.fn(),
        error: vi.fn(),
        getBuffer: vi.fn(() => [
          "2026-07-03 09:00:00.000 [INFO] first",
          "2026-07-03 09:00:01.000 [ERROR] latest",
        ]),
        clearBuffer: vi.fn(),
      },
    };
    const modal = new HubModal({} as any, plugin as any);
    modal.onOpen();

    const children = Array.from(modal.contentEl.children);
    const tabsIndex = children.findIndex((el) => el.classList.contains("arxiv-daily-hub-modal__tabs"));
    const levelIndex = children.findIndex((el) => el.classList.contains("arxiv-daily-hub-modal__level-filter"));
    const bodyIndex = children.findIndex((el) => el.classList.contains("arxiv-daily-hub-modal__body"));
    const levelRow = children[levelIndex] as HTMLElement;
    const body = children[bodyIndex] as HTMLElement;

    expect(tabsIndex).toBeGreaterThanOrEqual(0);
    expect(levelIndex).toBeGreaterThan(tabsIndex);
    expect(bodyIndex).toBeGreaterThan(levelIndex);
    expect(body.contains(levelRow)).toBe(false);
    expect(levelRow.classList.contains("arxiv-daily-hub-modal__level-filter--hidden")).toBe(false);

    // Scrolling the actual scroll container (.arxiv-daily-hub-modal__body)
    // resets back to the top (newest log) when filtering or refreshing.
    body.scrollTop = 240;
    const refreshBtn = Array.from(modal.contentEl.querySelectorAll<HTMLButtonElement>("button"))
      .find((btn) => btn.textContent === "Refresh")!;
    refreshBtn.click();
    expect(body.scrollTop).toBe(0);

    // Switching away from Logs hides the filter bar and resets body scroll.
    body.scrollTop = 180;
    const stateTab = modal.contentEl.querySelector<HTMLButtonElement>("#arxiv-daily-hub-modal-tab-state")!;
    stateTab.click();
    expect(levelRow.classList.contains("arxiv-daily-hub-modal__level-filter--hidden")).toBe(true);
    expect(body.scrollTop).toBe(0);

    modal.onClose();
  });
});

describe("dashboard occurrence provenance", () => {
  it("formats manual, library, and both-source metadata with every direction and representative", () => {
    const row = {
      entry: indexedPaper("2606.10001"),
      arxivId: "2606.10001",
      title: "New paper",
      authors: "A. Author",
      topic: "rag",
      firstSeen: "2026-06-10",
      hasDetailSummary: false,
      occurrenceProvenance: {
        reportPath: "arxiv-daily/daily/2026-06-10.md",
        reportDate: "2026-06-10",
        source: "both" as const,
        manualTopics: [{ tag: "rag", name: "RAG" }],
        directions: [{
          id: "direction-1",
          name: "Reliable retrieval",
          representatives: [{
            paperKey: "arxiv:2501.00001",
            title: "Prior one",
            evidenceDepth: "metadata-and-abstract" as const,
          }],
        }, {
          id: "direction-2",
          name: "Evaluation",
          representatives: [{
            paperKey: "arxiv:2501.00002",
            title: "Prior two",
            evidenceDepth: "metadata-and-abstract" as const,
          }],
        }],
        evidenceDepth: "metadata-and-abstract" as const,
      },
    };

    expect(dashboardOccurrenceProvenanceLines(row)).toEqual([
      "Discovery source: Manual + library",
      "Manual topics: RAG (rag)",
      "Library directions: Reliable retrieval: Prior one (arxiv:2501.00001); Evaluation: Prior two (arxiv:2501.00002)",
      "Evidence depth: metadata and abstract",
    ]);
    expect(dashboardOccurrenceProvenanceLines({
      ...row,
      occurrenceProvenance: {
        ...row.occurrenceProvenance,
        source: "manual",
        directions: [],
        evidenceDepth: undefined,
      },
    })).toEqual(["Discovery source: Manual", "Manual topics: RAG (rag)"]);
    expect(dashboardOccurrenceProvenanceLines({
      ...row,
      occurrenceProvenance: {
        ...row.occurrenceProvenance,
        source: "library",
        manualTopics: [],
      },
    })[0]).toBe("Discovery source: Library");
  });

  it("keeps hostile metadata literal and renders provenance independently from search reasons", () => {
    const lines = dashboardOccurrenceProvenanceLines({
      entry: indexedPaper("2606.10002"),
      arxivId: "2606.10002",
      title: "Hostile paper",
      authors: "A. Author",
      topic: "hostile",
      firstSeen: "2026-06-10",
      hasDetailSummary: false,
      matchReasons: [{ field: "title", text: "title matched hostile" }],
      occurrenceProvenance: {
        reportPath: "arxiv-daily/daily/2026-06-10.md",
        reportDate: "2026-06-10",
        source: "library",
        manualTopics: [],
        directions: [{
          id: "hostile",
          name: "<img src=x onerror=alert(1)> **direction**",
          representatives: [{
            paperKey: "arxiv:2501.00001",
            title: "[prior](javascript:alert(1)) <script>bad()</script>",
            evidenceDepth: "metadata-and-abstract",
          }],
        }],
        evidenceDepth: "metadata-and-abstract",
      },
    });

    expect(lines.join("\n")).toContain("<img src=x onerror=alert(1)> **direction**");
    expect(lines.join("\n")).toContain("[prior](javascript:alert(1)) <script>bad()</script>");
    expect(lines.join("\n")).not.toContain("title matched hostile");
    expect(dashboardViewSource).toContain("dashboardOccurrenceProvenanceLines(row)");
    expect(dashboardViewSource).toContain('text: line');
    expect(dashboardViewSource).not.toContain("attr: { title: line }");
    // Match reasons are deliberately not rendered on dashboard rows: users
    // see the result directly, without per-row match-reason noise.
    expect(dashboardViewSource).not.toContain("arxiv-daily-dashboard__match-reason");
    const provenanceStyles = pluginStyles.match(
      /\.arxiv-daily-dashboard__provenance\s*\{[\s\S]*?\}/,
    )?.[0];
    expect(provenanceStyles).toBeDefined();
    expect(provenanceStyles).toContain("overflow-wrap: anywhere");
    expect(provenanceStyles).toContain("white-space: normal");
    expect(provenanceStyles).not.toContain("text-overflow: ellipsis");
    expect(provenanceStyles).not.toContain("overflow: hidden");
  });
});

describe("dashboard after personal novelty was withdrawn", () => {
  it("renders no novelty block and ships no novelty style", () => {
    expect(dashboardViewSource).not.toMatch(/novelty/i);
    expect(pluginStyles).not.toMatch(/novelty/i);
  });
});

describe("dashboard pane responsiveness", () => {
  it("styles compact search explanations and narrow similar-paper content", () => {
    // Match-reason styles were removed with the per-row reason display.
    expect(pluginStyles).not.toContain(".arxiv-daily-dashboard__match-reason");
    expect(pluginStyles).toContain(".arxiv-daily-similar-modal__actions");
    expect(pluginStyles).toContain("@media (max-width: 520px)");
  });

  it("uses dashboard container queries for overview, filters, and calendar", () => {
    expect(pluginStyles).toContain("container-name: arxiv-daily-dashboard");
    expect(pluginStyles).toContain("container-type: inline-size");
    expect(pluginStyles).toContain("@container arxiv-daily-dashboard (max-width: 920px)");
    expect(pluginStyles).toContain("@container arxiv-daily-dashboard (max-width: 520px)");
  });
});

describe("detail-summary deletion boundaries", () => {
  const generated = [
    "---",
    'arxiv_id: "2606.12345v2"',
    "---",
    "# Verified paper",
    "",
    "- **arXiv**: [2606.12345v2](https://arxiv.org/abs/2606.12345v2)",
    "",
    "## Research question",
    "A".repeat(150),
    "## Method",
    "B".repeat(150),
    "## Evidence",
    "C".repeat(150),
    "## Limitations",
    "D".repeat(150),
  ].join("\n");

  it("derives only the canonical configured papers path", () => {
    expect(expectedDetailSummaryPath("arxiv/papers", "2606.12345v7")).toBe(
      "arxiv/papers/2606.12345.md",
    );
    expect(expectedDetailSummaryPath("/arxiv/papers", "2606.12345")).toBeNull();
    expect(expectedDetailSummaryPath("arxiv/papers", "../../notes")).toBeNull();
  });

  it("requires generated detail content with exact matching frontmatter arxiv ID", () => {
    expect(isExpectedGeneratedDetailSummary(generated, "2606.12345")).toBe(true);
    expect(isExpectedGeneratedDetailSummary(generated, "2606.54321")).toBe(false);
    const spoofedBodyUrl = generated
      .replace(/^---[\s\S]*?---\n/, "")
      .replace("# Verified paper", "# https://arxiv.org/abs/2606.12345");
    expect(isExpectedGeneratedDetailSummary(spoofedBodyUrl, "2606.12345")).toBe(false);
    expect(
      isExpectedGeneratedDetailSummary(
        generated.replace(
          'arxiv_id: "2606.12345v2"',
          'arxiv_id: "https://arxiv.org/abs/2606.12345"',
        ),
        "2606.12345",
      ),
    ).toBe(false);
    expect(
      isExpectedGeneratedDetailSummary(
        "---\narxiv_id: '2606.12345'\n---\n# Paper\n\nToo short",
        "2606.12345",
      ),
    ).toBe(false);
  });

  it("accepts matching legacy arxiv frontmatter", () => {
    const legacy = generated.replace("arxiv_id:", "arxiv:");

    expect(isExpectedGeneratedDetailSummary(legacy, "2606.12345")).toBe(true);
    expect(isExpectedGeneratedDetailSummary(legacy, "2606.54321")).toBe(false);
  });

  it("rejects conflicting or invalid frontmatter arxiv IDs", () => {
    const conflicting = generated.replace(
      'arxiv_id: "2606.12345v2"',
      'arxiv_id: "2606.12345v2"\narxiv: "2606.54321"',
    );
    const invalidLegacy = generated.replace(
      'arxiv_id: "2606.12345v2"',
      'arxiv: "https://arxiv.org/abs/2606.12345"',
    );

    expect(isExpectedGeneratedDetailSummary(conflicting, "2606.12345")).toBe(false);
    expect(isExpectedGeneratedDetailSummary(invalidLegacy, "2606.12345")).toBe(false);
  });

  it("reuses the core classifier for deletion validation", () => {
    const validatorBody = detailRefsSource.match(
      /export function isExpectedGeneratedDetailSummary\([\s\S]*?\n}/,
    )?.[0];
    expect(validatorBody).toContain("classifyPaperNote(markdown, canonicalArxivId)");
  });

  it("requires the indexed path to equal the expected configured path", () => {
    const deletionBody = dashboardViewSource.match(
      /private async runBatchDeleteSummary\(\)[\s\S]*?\n  private async runBatchAction/,
    )?.[0];
    expect(deletionBody).toContain("this.hasDeletableDetailSummary(entry)");
    expect(deletionBody).toContain("removePaperDetailsAtPath(");
    expect(deletionBody).not.toContain("this.detailSummaryPaths.get");
  });

  it("uses FileManager.trashFile when the API is available", async () => {
    const file = { path: "arxiv/papers/2606.12345.md" };
    const trashFile = vi.fn().mockResolvedValue(undefined);
    const vaultTrash = vi.fn();
    const adapterRemove = vi.fn();

    await trashFileWithUserPreference(
      { fileManager: { trashFile }, vault: { trash: vaultTrash } } as any,
      file as any,
    );

    expect(trashFile).toHaveBeenCalledWith(file);
    expect(vaultTrash).not.toHaveBeenCalled();
    expect(adapterRemove).not.toHaveBeenCalled();

    const deletionBody = dashboardViewSource.match(
      /private async runBatchDeleteSummary\(\)[\s\S]*?\n  private async runBatchAction/,
    )?.[0];
    expect(deletionBody).toBeDefined();
    expect(deletionBody).toContain("vault.read(abstractFile)");
    expect(deletionBody).toContain("trashFileWithUserPreference(");
    expect(deletionBody).toContain("trashed but index update failed");
    expect(deletionBody).toContain("this.lastSyncedHistoryPaths = null");
    expect(deletionBody).not.toContain("vault.trash");
    expect(deletionBody).not.toContain("adapter.remove");
  });

  it("uses non-destructive Vault trash on Obsidian before 1.6.6", async () => {
    const file = { path: "arxiv/papers/2606.12345.md" };
    const vaultTrash = vi.fn().mockResolvedValue(undefined);

    await trashFileWithUserPreference(
      { fileManager: {}, vault: { trash: vaultTrash } } as any,
      file as any,
    );

    expect(vaultTrash).toHaveBeenCalledWith(file, true);
  });
});

describe("collectIndexedDetailSummaryRefs", () => {
  it("uses synced index detail fields without reading markdown files again", () => {
    const refs = collectIndexedDetailSummaryRefs([
      indexedPaper("2606.00001", {
        detail: true,
        paperPath: "arxiv/papers/2606.00001.md",
      }),
      indexedPaper("2606.00002", {
        detail: false,
        paperPath: "arxiv/papers/2606.00002.md",
      }),
      indexedPaper("2606.00003", {
        detail: true,
        paperPath: null,
      }),
    ]);

    expect([...refs.ids]).toEqual(["2606.00001"]);
    expect(refs.paths.get("2606.00001")).toBe("arxiv/papers/2606.00001.md");
    expect(refs.paths.has("2606.00002")).toBe(false);
    expect(refs.paths.has("2606.00003")).toBe(false);
  });
});

describe("dashboard reload helpers", () => {
  it("forces history sync after detail storage or index state changes", () => {
    expect(shouldForceDashboardHistorySyncAfterDetailDeletion(0, 0)).toBe(false);
    expect(shouldForceDashboardHistorySyncAfterDetailDeletion(1, 0)).toBe(true);
    expect(shouldForceDashboardHistorySyncAfterDetailDeletion(0, 1)).toBe(true);
    expect(shouldForceDashboardHistorySyncAfterDetailDeletion(1, 1)).toBe(true);
  });

  it("filters markdown files to configured daily and papers directories", () => {
    const files = [
      { path: "arxiv/daily/2026-06-30.md" },
      { path: "arxiv/daily/nested/ignore.md" },
      { path: "arxiv/papers/2606.00001.md" },
      { path: "arxiv-paper-notes/2606.00002.md" },
      { path: "notes/random.md" },
    ];

    expect(
      filterDashboardMarkdownFiles(files, "/arxiv/daily/", "arxiv/papers").map(
        (file) => file.path,
      ),
    ).toEqual([
      "arxiv/daily/2026-06-30.md",
      "arxiv/daily/nested/ignore.md",
      "arxiv/papers/2606.00001.md",
    ]);
  });

  it("fingerprints daily paths and direct-child paper Markdown paths", () => {
    const files = [
      { path: "notes/random.md" },
      { path: "arxiv\\papers\\2606.00002.MD" },
      { path: "arxiv/papers/nested/2606.00003.md" },
      { path: "arxiv/daily/2026-07-01.md" },
      { path: "arxiv/papers/2606.00001.md" },
      { path: "arxiv/papers/attachment.pdf" },
      { path: "arxiv/daily/nested/managed.md" },
    ];

    expect(
      dashboardHistoryPathSet(files, "/arxiv/daily/", "/arxiv/papers/"),
    ).toEqual(
      new Set([
        "arxiv/daily/2026-07-01.md",
        "arxiv/daily/nested/managed.md",
        "arxiv/papers/2606.00001.md",
        "arxiv/papers/2606.00002.MD",
      ]),
    );
  });

  it("skips only when the complete managed history path set is unchanged", () => {
    const daily = "arxiv/daily/2026-06-30.md";
    const paper = "arxiv/papers/2606.00001.md";
    expect(
      shouldSkipDashboardHistorySync(null, new Set([daily, paper]), 1),
    ).toBe(false);
    expect(
      shouldSkipDashboardHistorySync(
        new Set([daily, paper]),
        new Set([paper, daily]),
        12,
      ),
    ).toBe(true);
    expect(
      shouldSkipDashboardHistorySync(
        new Set([daily, paper]),
        new Set([paper, daily]),
        0,
      ),
    ).toBe(false);
  });

  it.each([
    {
      change: "creates a paper",
      before: ["arxiv/daily/2026-06-30.md"],
      after: [
        "arxiv/daily/2026-06-30.md",
        "arxiv/papers/2606.00001.md",
      ],
    },
    {
      change: "deletes a paper",
      before: [
        "arxiv/daily/2026-06-30.md",
        "arxiv/papers/2606.00001.md",
      ],
      after: ["arxiv/daily/2026-06-30.md"],
    },
    {
      change: "renames a paper",
      before: [
        "arxiv/daily/2026-06-30.md",
        "arxiv/papers/2606.00001.md",
      ],
      after: [
        "arxiv/papers/2606.00002.md",
        "arxiv/daily/2026-06-30.md",
      ],
    },
  ])("does not skip when an external change $change", ({ before, after }) => {
    expect(
      shouldSkipDashboardHistorySync(new Set(before), new Set(after), 12),
    ).toBe(false);
  });

  it("logs cache hits as unchanged managed history files", () => {
    expect(dashboardViewSource).toContain(
      "unchanged managed history files",
    );
    expect(dashboardViewSource).not.toContain("unchanged daily files");
  });
});

describe("paginateDashboardRows", () => {
  it("returns a 20-row page summary with one-based visible bounds", () => {
    const rows = Array.from({ length: 45 }, (_, index) => `row-${index + 1}`);

    const page = paginateDashboardRows(rows, 2, 20);

    expect(page.currentPage).toBe(2);
    expect(page.totalPages).toBe(3);
    expect(page.start).toBe(41);
    expect(page.end).toBe(45);
    expect(page.rows).toEqual([
      "row-41",
      "row-42",
      "row-43",
      "row-44",
      "row-45",
    ]);
  });

  it("clamps out-of-range pages and handles empty rows", () => {
    const rows = Array.from({ length: 21 }, (_, index) => index);

    expect(paginateDashboardRows(rows, 99, 20)).toMatchObject({
      currentPage: 1,
      totalPages: 2,
      start: 21,
      end: 21,
      rows: [20],
    });
    expect(paginateDashboardRows([], 3, 20)).toMatchObject({
      currentPage: 0,
      totalPages: 1,
      start: 0,
      end: 0,
      rows: [],
    });
  });
});

function indexedPaper(
  id: string,
  overrides: Partial<PaperIndexEntry> = {},
): PaperIndexEntry {
  return {
    arxivId: id,
    source: "arxiv",
    title: `Paper ${id}`,
    authors: ["A. Author"],
    published: "2026-06-10",
    updated: "2026-06-10",
    category: "photo-z",
    categories: ["photo-z"],
    summary: undefined,
    topics: ["photo-z"],
    primaryTopic: "photo-z",
    detail: false,
    status: "inbox",
    priority: "normal",
    seenDates: ["2026-06-10"],
    dailyReports: [],
    paperPath: null,
    arxivUrl: `https://arxiv.org/abs/${id}`,
    pdfUrl: `https://arxiv.org/pdf/${id}`,
    pdfPath: "",
    zoteroKey: "",
    zoteroUri: "",
    citationKey: "",
    projects: [],
    ...overrides,
  };
}

describe("formatLogEntries", () => {
  it("renders newest-first by default", () => {
    const buf = [
      "2026-07-03 09:00:00.000 [INFO] first",
      "2026-07-03 09:00:01.000 [INFO] second",
      "2026-07-03 09:00:02.000 [ERROR] boom",
    ];
    const out = formatLogEntries(buf);
    const lines = out.split("\n");
    expect(lines[0]).toContain("boom");
    expect(lines[2]).toContain("first");
  });

  it("filters out levels not in the enabled set", () => {
    const buf = [
      "2026-07-03 09:00:00.000 [DEBUG] d",
      "2026-07-03 09:00:01.000 [INFO] i",
      "2026-07-03 09:00:02.000 [WARN] w",
      "2026-07-03 09:00:03.000 [ERROR] e",
    ];
    const out = formatLogEntries(buf, { levels: new Set(["info", "warn", "error"]) });
    const lines = out.split("\n");
    expect(lines).toHaveLength(3);
    expect(out).not.toContain("[DEBUG]");
    expect(lines[0]).toContain("[ERROR] e"); // newest first
  });

  it("returns a placeholder when buffer is empty", () => {
    expect(formatLogEntries([])).toBe("(no log entries)");
  });

  it("keeps lines without a parseable level tag when filter is active (kept, not hidden)", () => {
    const buf = ["weird line without level", "2026-07-03 09:00:00.000 [INFO] ok"];
    const out = formatLogEntries(buf, { levels: new Set(["info"]) });
    const lines = out.split("\n");
    // Output is reversed newest-first, so the tagged (later) line is first,
    // the untagged (earlier) line is last — both must survive the filter.
    expect(lines).toHaveLength(2);
    expect(lines[0]).toBe("2026-07-03 09:00:00.000 [INFO] ok");
    expect(lines[1]).toBe("weird line without level");
  });
});

describe("bindSearchClearButton", () => {
  it("shows the clear button only while the input has text", () => {
    const input = document.createElement("input");
    const button = document.createElement("button");
    bindSearchClearButton(input, button, vi.fn());

    expect(button.hidden).toBe(true);
    input.value = "attention";
    input.dispatchEvent(new Event("input"));
    expect(button.hidden).toBe(false);
    input.value = "  ";
    input.dispatchEvent(new Event("input"));
    expect(button.hidden).toBe(true);
  });

  it("clears the input, runs onClear once, hides the button, and keeps focus", () => {
    const input = document.createElement("input");
    input.value = "attention";
    const button = document.createElement("button");
    const onClear = vi.fn();
    const focus = vi.spyOn(input, "focus");
    bindSearchClearButton(input, button, onClear);
    input.dispatchEvent(new Event("input"));
    expect(button.hidden).toBe(false);

    button.click();

    expect(input.value).toBe("");
    expect(onClear).toHaveBeenCalledTimes(1);
    expect(button.hidden).toBe(true);
    expect(focus).toHaveBeenCalledOnce();
  });

  it("starts hidden when a restored query is empty", () => {
    const input = document.createElement("input");
    const button = document.createElement("button");
    bindSearchClearButton(input, button, vi.fn());
    expect(button.hidden).toBe(true);
  });
});

type CreateOptions = {
  cls?: string;
  text?: string;
  type?: string;
  value?: string;
  attr?: Record<string, string>;
};

beforeAll(() => {
  const proto = HTMLElement.prototype as HTMLElement & {
    createEl?: (tag: string, options?: CreateOptions) => HTMLElement;
    createDiv?: (options?: CreateOptions) => HTMLElement;
    createSpan?: (options?: CreateOptions) => HTMLElement;
    toggleClass?: (className: string, force?: boolean) => void;
    empty?: () => void;
    setText?: (text: string) => void;
  };
  proto.empty ??= function () { this.replaceChildren(); };
  proto.setText ??= function (text) { this.textContent = text; };
  proto.toggleClass ??= function (className, force) {
    this.classList.toggle(className, force);
  };
  proto.createEl ??= function (tag, options = {}) {
    const element = document.createElement(tag);
    if (options.cls) element.className = options.cls;
    if (options.text) element.textContent = options.text;
    if (options.type) element.setAttribute("type", options.type);
    if (options.value !== undefined) {
      (element as HTMLInputElement | HTMLOptionElement).value = options.value;
    }
    for (const [key, value] of Object.entries(options.attr ?? {})) {
      element.setAttribute(key, value);
    }
    this.appendChild(element);
    return element;
  };
  proto.createDiv ??= function (options = {}) {
    return this.createEl("div", options);
  };
  proto.createSpan ??= function (options = {}) {
    return this.createEl("span", options);
  };
});

function makeView(overrides: {
  connection?: "disconnected" | "authorized";
  search?: ReturnType<typeof vi.fn>;
} = {}) {
  let create: ((leaf: unknown) => unknown) | undefined;
  const plugin = {
    app: { vault: { adapter: {} }, workspace: {} },
    registerView: (type: string, creator: (leaf: unknown) => unknown) => {
      if (type === ARXIV_DAILY_DASHBOARD_VIEW) create = creator;
    },
    settings: structuredClone(DEFAULT_SETTINGS),
    logger: { info: vi.fn(), warn: vi.fn(), error: vi.fn() },
    getLibraryConnectionStatus: () => ({
      kind: overrides.connection ?? "disconnected",
    }),
    searchPersonalLibraryFullText: overrides.search ?? vi.fn(),
  };
  registerDashboardView(plugin as never);
  return create!({}) as any;
}

describe("dashboard similar-papers library option", () => {
  const entry = {
    arxivId: "2606.00001",
    title: "A paper",
    abstract: "An abstract.",
  } as never;

  it("is omitted while the personal library is disconnected", () => {
    const search = vi.fn();
    const view = makeView({ connection: "disconnected", search });

    expect(view.buildLibrarySimilarOption(entry)).toBeUndefined();
    expect(search).not.toHaveBeenCalled();
  });

  it("queries with title and abstract once a library is connected and forwards AbortSignal", async () => {
    const search = vi.fn(async () => []);
    const view = makeView({ connection: "authorized", search });

    const library = view.buildLibrarySimilarOption(entry);

    expect(library).toBeDefined();
    expect(library.query).toBe("A paper\n\nAn abstract.");

    const controller = new AbortController();
    await library.load({ signal: controller.signal });
    expect(search).toHaveBeenCalledWith("A paper\n\nAn abstract.", {
      lexicalQueryText: "A paper",
      signal: controller.signal,
    });
  });
});

describe("dashboard Starred empty-state Show All", () => {
  function tabBar() {
    const tabs = document.createElement("div");
    tabs.className = "arxiv-daily-dashboard__tabs";
    const starred = document.createElement("button");
    starred.className = "arxiv-daily-dashboard__tab";
    starred.setAttribute("data-tab", "starred");
    starred.setAttribute("aria-pressed", "true");
    starred.classList.add("is-active");
    const all = document.createElement("button");
    all.className = "arxiv-daily-dashboard__tab";
    all.setAttribute("data-tab", "all");
    all.setAttribute("aria-pressed", "false");
    tabs.append(starred, all);
    return { tabs, starred, all };
  }

  it("switches tabs, resets paging and repaints through the shared tab path", () => {
    const view = makeView();
    const { tabs, starred, all } = tabBar();
    view.contentEl = document.createElement("div");
    view.contentEl.appendChild(tabs);
    view.entries = [{ arxivId: "2606.00001" }];
    view.query = { tab: "starred" };
    view.currentPage = 3;
    const renderCurrentResults = vi
      .spyOn(view, "renderCurrentResults")
      .mockImplementation(() => {});

    const state = document.createElement("div");
    view.renderEmptyState(state, {
      rows: [],
      stats: { total: 1, weekAdded: 1, starred: 0, details: 0 },
      tabCounts: { all: 1, starred: 0 },
    });
    const showAll = Array.from(state.querySelectorAll("button"))
      .find((button) => button.textContent?.includes("Show All"));
    expect(showAll).toBeDefined();
    showAll!.click();

    expect(view.query.tab).toBe("all");
    expect(view.currentPage).toBe(0);
    expect(all.getAttribute("aria-pressed")).toBe("true");
    expect(all.classList.contains("is-active")).toBe(true);
    expect(starred.getAttribute("aria-pressed")).toBe("false");
    expect(starred.classList.contains("is-active")).toBe(false);
    expect(renderCurrentResults).toHaveBeenCalledTimes(1);
  });
});

describe("dashboard batch selection hygiene", () => {
  const generatedDetail = (id: string, title: string) =>
    [
      "---",
      `arxiv_id: "${id}"`,
      "---",
      `# ${title}`,
      "",
      `- **arXiv**: [${id}](https://arxiv.org/abs/${id})`,
      "",
      "## Research question",
      "A".repeat(150),
      "## Method",
      "B".repeat(150),
      "## Evidence",
      "C".repeat(150),
      "## Limitations",
      "D".repeat(150),
    ].join("\n");

  it("lists affected paper titles in the delete confirmation message", () => {
    const single = formatDeleteDetailSummaryMessage([
      { arxivId: "2606.00001", title: "Sparse Attention" },
    ]);
    expect(single).toContain("Delete 1 detail summary file");
    expect(single).toContain("Affected paper: Sparse Attention (2606.00001).");

    const many = formatDeleteDetailSummaryMessage([
      { arxivId: "2606.00001", title: "First Paper" },
      { arxivId: "2606.00002", title: "Second Paper" },
      { arxivId: "2606.00003", title: "Third Paper" },
      { arxivId: "2606.00004", title: "Fourth Paper" },
      { arxivId: "2606.00005", title: "Fifth Paper" },
      { arxivId: "2606.00006", title: "Sixth Paper" },
      { arxivId: "2606.00007", title: "Seventh Paper" },
    ]);
    expect(many).toContain("Delete 7 detail summary files");
    expect(many).toContain("First Paper (2606.00001)");
    expect(many).toContain("Fifth Paper (2606.00005)");
    expect(many).toContain(", and 2 more.");
    expect(many).not.toContain("Sixth Paper");
  });

  it("clears selectedIds on tab switch, detail filter, search/topic/date filter changes, and resetFilters", () => {
    vi.useFakeTimers();
    try {
      const view = makeView();
      view.contentEl = document.createElement("div");
      view.entries = [
        indexedPaper("2606.00001", { primaryTopic: "rag", topics: ["rag"], priority: "high", detail: true, paperPath: "arxiv-daily/papers/2606.00001.md" }),
        indexedPaper("2606.00002", { primaryTopic: "agents", topics: ["agents"], priority: "normal", detail: false }),
      ];
      view.detailSummaryIds = new Set(["2606.00001"]);
      view.query = { tab: "all" };
      view.statsEl = document.createElement("div");
      view.batchEl = document.createElement("div");
      view.resultsEl = document.createElement("div");
      view.libraryResultsEl = document.createElement("div");
      vi.spyOn(view, "render").mockImplementation(() => {});
      vi.spyOn(view, "refreshLibrarySearch").mockImplementation(() => {});

      // Tab switch clears selection
      view.selectedIds = new Set(["2606.00001", "2606.00002"]);
      view.switchTab("starred");
      expect(view.selectedIds.size).toBe(0);

      // Detail summary toolbar filter toggle clears selection
      const toolbarHost = document.createElement("div");
      view.renderToolbar(toolbarHost, {
        rows: [],
        stats: { total: 2, weekAdded: 2, starred: 1, details: 1 },
        tabCounts: { all: 2, starred: 1 },
      });
      const detailToggle = Array.from(toolbarHost.querySelectorAll("button"))
        .find((button) => button.textContent?.includes("Detail summary")) as HTMLButtonElement;
      view.selectedIds = new Set(["2606.00001"]);
      detailToggle.click();
      expect(view.selectedIds.size).toBe(0);

      // Search input, search clear, topic select, dateFrom, dateTo clear selection
      const filterHost = document.createElement("div");
      view.renderFilters(filterHost);
      const search = filterHost.querySelector("input[type='search']") as HTMLInputElement;
      const clearSearch = filterHost.querySelector("button[aria-label='Clear search']") as HTMLButtonElement;
      const topic = filterHost.querySelector("select") as HTMLSelectElement;
      const dateFrom = filterHost.querySelector("input[aria-label='Date from']") as HTMLInputElement;
      const dateTo = filterHost.querySelector("input[aria-label='Date to']") as HTMLInputElement;

      view.selectedIds = new Set(["2606.00001"]);
      search.value = "rag";
      search.dispatchEvent(new Event("input"));
      vi.runAllTimers();
      expect(view.selectedIds.size).toBe(0);

      view.selectedIds = new Set(["2606.00001"]);
      clearSearch.click();
      expect(view.selectedIds.size).toBe(0);

      view.selectedIds = new Set(["2606.00001"]);
      topic.value = "rag";
      topic.dispatchEvent(new Event("change"));
      expect(view.selectedIds.size).toBe(0);

      view.selectedIds = new Set(["2606.00001"]);
      dateFrom.value = "2026-06-01";
      dateFrom.dispatchEvent(new Event("change"));
      expect(view.selectedIds.size).toBe(0);

      view.selectedIds = new Set(["2606.00001"]);
      dateTo.value = "2026-06-30";
      dateTo.dispatchEvent(new Event("change"));
      expect(view.selectedIds.size).toBe(0);

      // resetFilters clears selection
      view.selectedIds = new Set(["2606.00001"]);
      view.resetFilters();
      expect(view.selectedIds.size).toBe(0);
    } finally {
      vi.useRealTimers();
    }
  });

  it("ignores hidden or stale selectedIds in runBatchStar and runBatchDeleteSummary and shows visible paper titles in confirm modal", async () => {
    Modal.opened = [];
    const visibleId = "2606.00001";
    const hiddenId = "2606.00002";
    const visiblePath = `arxiv-daily/papers/${visibleId}.md`;
    const hiddenPath = `arxiv-daily/papers/${hiddenId}.md`;
    const visibleEntry = indexedPaper(visibleId, {
      title: "Visible Starred Paper",
      priority: "high",
      detail: true,
      paperPath: visiblePath,
      dailyReports: ["arxiv-daily/daily/2026-06-10.md"],
    });
    const hiddenEntry = indexedPaper(hiddenId, {
      title: "Hidden Unstarred Paper",
      priority: "normal",
      detail: true,
      paperPath: hiddenPath,
      dailyReports: ["arxiv-daily/daily/2026-06-10.md"],
    });
    const storage = makeStorage({
      "arxiv-daily/.index/papers.json": JSON.stringify({
        schemaVersion: 5,
        updatedAt: "2026-06-11T00:00:00.000Z",
        papers: {
          [`arxiv:${visibleId}`]: { ...visibleEntry, paperKey: `arxiv:${visibleId}`, externalId: visibleId },
          [`arxiv:${hiddenId}`]: { ...hiddenEntry, paperKey: `arxiv:${hiddenId}`, externalId: hiddenId },
        },
      }),
    });
    const store = new PaperIndexStore(storage, DEFAULT_SETTINGS.output);
    const trashFile = vi.fn().mockResolvedValue(undefined);
    const vaultFiles: Record<string, { file: TFile; text: string }> = {
      [visiblePath]: { file: new TFile(visiblePath), text: generatedDetail(visibleId, "Visible Starred Paper") },
      [hiddenPath]: { file: new TFile(hiddenPath), text: generatedDetail(hiddenId, "Hidden Unstarred Paper") },
    };

    const view = makeView();
    view.plugin.buildPaperIndex = () => store;
    view.plugin.app.fileManager = { trashFile };
    view.plugin.app.vault = {
      adapter: {},
      getAbstractFileByPath: (path: string) => vaultFiles[path]?.file ?? null,
      read: async (file: TFile) => vaultFiles[file.path]!.text,
    };
    view.entries = [visibleEntry, hiddenEntry];
    view.detailSummaryIds = new Set([visibleId, hiddenId]);
    view.query = { tab: "starred" };
    view.reloadIndex = vi.fn().mockResolvedValue(undefined);
    view.refreshCalendarDailyReports = vi.fn().mockResolvedValue(undefined);
    view.render = vi.fn();

    // Even if hiddenId + nonexistent ID somehow remain in selectedIds, runBatchStar
    // must only act on matched rows (visibleId on Starred tab).
    view.selectedIds = new Set([hiddenId, "2606.99999"]);
    await view.runBatchStar(true);
    expect((await store.get(hiddenId))?.priority).toBe("normal");
    expect(view.selectedIds.size).toBe(0);

    // Delete summary with both a visible and hidden selected ID must only confirm
    // and trash the visible paper, listing its title in the modal.
    view.selectedIds = new Set([visibleId, hiddenId, "2606.99999"]);
    const deleting = view.runBatchDeleteSummary();
    await vi.waitFor(() => expect(Modal.opened.length).toBe(1));
    const modal = Modal.opened.at(-1)!;
    expect(modal.contentEl.textContent).toContain("Visible Starred Paper");
    expect(modal.contentEl.textContent).not.toContain("Hidden Unstarred Paper");
    const confirmDelete = Array.from(modal.contentEl.querySelectorAll("button"))
      .find((button) => button.textContent === "Delete") as HTMLButtonElement;
    confirmDelete.click();
    await deleting;

    expect(trashFile).toHaveBeenCalledTimes(1);
    expect(trashFile).toHaveBeenCalledWith(vaultFiles[visiblePath]!.file);
    expect((await store.get(visibleId))?.detail).toBe(false);
    expect((await store.get(hiddenId))?.detail).toBe(true);
  });
});

describe("dashboard sort natural directions", () => {
  it("defaults each sort key to its natural direction", () => {
    expect(defaultSortDirection("published")).toBe("desc");
    expect(defaultSortDirection("relevance")).toBe("desc");
    expect(defaultSortDirection("priority")).toBe("asc");
    expect(defaultSortDirection("title")).toBe("asc");
    expect(defaultSortDirection("topic")).toBe("asc");
  });

  it("resets direction to the newly selected key's natural direction on dropdown change", () => {
    const view = makeView();
    view.entries = [];
    view.query = { tab: "all" }; // defaults to priority (asc)
    vi.spyOn(view, "renderCurrentResults").mockImplementation(() => {});

    const host = document.createElement("div");
    view.renderSortControl(host);
    const select = host.querySelector("select") as HTMLSelectElement;
    expect(select.value).toBe("priority");

    // Switching from priority (asc) -> published must default to desc (newest first).
    select.value = "published";
    select.dispatchEvent(new Event("change"));
    expect(view.query.sort).toEqual({ key: "published", direction: "desc" });

    // Switching from published (desc) -> title must default to asc (A -> Z).
    const host2 = document.createElement("div");
    view.renderSortControl(host2);
    const select2 = host2.querySelector("select") as HTMLSelectElement;
    select2.value = "title";
    select2.dispatchEvent(new Event("change"));
    expect(view.query.sort).toEqual({ key: "title", direction: "asc" });

    // Switching from title (asc) -> relevance must default to desc (most relevant first).
    const host3 = document.createElement("div");
    view.renderSortControl(host3);
    const select3 = host3.querySelector("select") as HTMLSelectElement;
    select3.value = "relevance";
    select3.dispatchEvent(new Event("change"));
    expect(view.query.sort).toEqual({ key: "relevance", direction: "desc" });

    // Switching from relevance (desc) -> priority must default to asc (starred first).
    const host4 = document.createElement("div");
    view.renderSortControl(host4);
    const select4 = host4.querySelector("select") as HTMLSelectElement;
    select4.value = "priority";
    select4.dispatchEvent(new Event("change"));
    expect(view.query.sort).toEqual({ key: "priority", direction: "asc" });
  });
});

describe("dashboard openPdf local existence check", () => {
  function mockActiveWindowOpen() {
    const openSpy = vi.fn();
    const prev = Object.getOwnPropertyDescriptor(window, "activeWindow");
    Object.defineProperty(window, "activeWindow", {
      value: { open: openSpy },
      configurable: true,
    });
    return {
      openSpy,
      restore: () => {
        if (prev) Object.defineProperty(window, "activeWindow", prev);
        else delete (window as unknown as { activeWindow?: unknown }).activeWindow;
      },
    };
  }

  it("opens existing local PDF via workspace.openLinkText", async () => {
    const view = makeView();
    const openLinkText = vi.fn().mockResolvedValue(undefined);
    const { openSpy, restore } = mockActiveWindowOpen();
    try {
      view.plugin.app.workspace = { openLinkText };
      view.plugin.app.vault = {
        getAbstractFileByPath: vi.fn((path: string) =>
          path === "arxiv-daily/pdfs/2606.00001.pdf"
            ? new TFile("arxiv-daily/pdfs/2606.00001.pdf")
            : null,
        ),
        adapter: { exists: vi.fn(async () => false) },
      };

      await view.openPdf(indexedPaper("2606.00001", { pdfPath: "arxiv-daily/pdfs/2606.00001.pdf" }));

      expect(openLinkText).toHaveBeenCalledWith("arxiv-daily/pdfs/2606.00001.pdf", "", false);
      expect(openSpy).not.toHaveBeenCalled();
    } finally {
      restore();
    }
  });

  it("falls back to online arXiv PDF without calling openLinkText when local pdfPath is missing", async () => {
    const view = makeView();
    const openLinkText = vi.fn().mockResolvedValue(undefined);
    const { openSpy, restore } = mockActiveWindowOpen();
    try {
      view.plugin.app.workspace = { openLinkText };
      view.plugin.app.vault = {
        getAbstractFileByPath: vi.fn(() => null),
        adapter: { exists: vi.fn(async () => false) },
      };

      await view.openPdf(indexedPaper("2606.00001", { pdfPath: "arxiv-daily/pdfs/2606.00001.pdf" }));

      expect(openLinkText).not.toHaveBeenCalled();
      expect(view.plugin.logger.warn).toHaveBeenCalledWith(
        expect.stringContaining("local PDF missing"),
      );
      expect(openSpy).toHaveBeenCalledWith(
        "https://arxiv.org/pdf/2606.00001",
        "_blank",
        "noopener",
      );
    } finally {
      restore();
    }
  });
});
