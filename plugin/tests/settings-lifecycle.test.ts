import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";
import {
  authorizeLibraryConnection,
  createEmptyPersonalLibraryCatalog,
  createLibraryConnection,
  createPersonalLibraryIdentificationFingerprint,
  createPersonalLibraryScopeFingerprint,
  DailyFilterCheckpointStore,
  FilterDecisionRecordStore,
  DailySummaryCheckpointStore,
  DEFAULT_SETTINGS,
  Logger,
  normalizeTopic,
  OperationRegistry,
  RunHistoryStore,
  RunLock,
  SchedulerService,
  StateStore,
  type PluginSettings,
  type StorageAdapter,
} from "@arxiv-daily/core";
import * as obsidianHost from "../src/hosts/obsidian";
import ArxivDailyPlugin, { resolvePluginDir } from "../main.ts";
import { settingsAndStateFromPersistedData } from "../src/settings/load";
import { SettingsChangeService } from "../src/settings/change-service";
import { LibraryIndexStatusStore } from "../src/library/index-status";
import { ObsidianHttpClient } from "../src/hosts/obsidian/http-client";
import { ObsidianMarkupParser } from "../src/hosts/obsidian/markup-parser";

const pluginMainSource = readFileSync(
  resolve(dirname(fileURLToPath(import.meta.url)), "../main.ts"),
  "utf8",
);

const savedCategories = ["cs.CL", "stat.ML", "custom.quantum-ai"];

function persistedData(categories: string[]) {
  return {
    settings: {
      arxiv: {
        category: categories[0] ?? "cs.CL",
        categories,
        topics: [],
        timezone: "UTC",
      },
    },
    runState: {},
  };
}

function memoryStorage(files: Record<string, string> = {}): StorageAdapter {
  const data = new Map(Object.entries(files));
  return {
    normalizePath: (path) => path.replace(/\\/g, "/"),
    readText: async (path) => {
      const value = data.get(path);
      if (value === undefined) throw new Error(`missing: ${path}`);
      return value;
    },
    writeText: async (path, content) => { data.set(path, content); },
    exists: async (path) => data.has(path),
    mkdir: async () => {},
    remove: async (path) => { data.delete(path); },
    rename: async (from, to) => {
      const value = data.get(from);
      if (value === undefined) throw new Error(`missing: ${from}`);
      data.set(to, value);
      data.delete(from);
    },
  };
}

function makeStateStore() {
  const data: { runState: Record<string, any> } = { runState: {} };
  return new StateStore(
    async () => ({
      runState: Object.fromEntries(
        Object.entries(data.runState).map(([date, entry]) => [date, { ...entry }]),
      ),
    }),
    async ({ runState }) => {
      data.runState = Object.fromEntries(
        Object.entries(runState).map(([date, entry]) => [date, { ...entry }]),
      );
    },
  );
}

/** The real settings path ends here: prepare stores for settings.output, then install them. */
async function installStoresForCurrentOutput(plugin: ArxivDailyPlugin): Promise<void> {
  const internals = plugin as unknown as {
    prepareOutputStores(settings: unknown): Promise<unknown>;
    installOutputStores(prepared: unknown): void;
  };
  internals.installOutputStores(await internals.prepareOutputStores(plugin.settings));
}

/** A plugin whose onload wired the real SettingsChangeService (it stops at addSettingTab). */
async function pluginWithSettingsChanges(saveData: (data: any) => Promise<void>) {
  const plugin = new ArxivDailyPlugin();
  const storage: StorageAdapter = {
    ...memoryStorage(),
    writeTextAtomic: async () => {},
    acquireLock: vi.fn(async () => null),
    list: vi.fn(async () => []),
  };
  const buildHost = vi.spyOn(obsidianHost, "buildObsidianHostAdapters")
    .mockReturnValue({ storage, http: {}, markupParser: {} } as any);
  Object.assign(plugin, {
    settings: structuredClone(DEFAULT_SETTINGS),
    app: {},
    manifest: { id: "arxiv-daily" },
    loadSettingsAndState: vi.fn(async () => []),
    cleanupCachesIfDue: vi.fn(),
    saveData,
    addStatusBarItem: () => document.createElement("div"),
    addSettingTab: () => { throw new Error("stop after settingsChanges is wired"); },
  });
  await expect(plugin.onload()).rejects.toThrow("stop after settingsChanges is wired");
  return {
    plugin,
    dispose: () => {
      plugin.onunload();
      buildHost.mockRestore();
    },
  };
}

describe("plugin directory resolution", () => {
  it("prioritizes the manifest directory", () => {
    expect(resolvePluginDir("custom/plugin", ".config", "arxiv-daily")).toBe(
      "custom/plugin",
    );
  });

  it("falls back to the vault configuration directory", () => {
    expect(resolvePluginDir(undefined, ".vault-config", "arxiv-daily")).toBe(
      ".vault-config/plugins/arxiv-daily",
    );
  });
});

describe("plugin settings reload lifecycle", () => {
  it("uses the host-shared Vault lock for daily runs", async () => {
    const plugin = new ArxivDailyPlugin();
    const acquireLock = vi.fn(async () => null);
    Object.assign(plugin, { host: { storage: { acquireLock } } });
    const work = vi.fn(async () => 42);
    const lock = (plugin as any).runLock as RunLock;
    expect(await lock.withLock("2026-09-28", work)).toBeUndefined();
    expect(acquireLock).toHaveBeenCalledWith("daily-run");
    expect(work).not.toHaveBeenCalled();
  });

  it("does not clean temporary Markdown during onload while another host is running", async () => {
    const plugin = new ArxivDailyPlugin();
    const storage: StorageAdapter = {
      ...memoryStorage(),
      writeTextAtomic: async () => {},
      acquireLock: vi.fn(async () => null),
      list: vi.fn(async () => [{ path: "arxiv-daily/daily/report.md.tmp", type: "file" as const }]),
      remove: vi.fn(async () => {}),
    };
    const buildHost = vi.spyOn(obsidianHost, "buildObsidianHostAdapters").mockReturnValue({ storage } as any);
    Object.assign(plugin, {
      settings: structuredClone(DEFAULT_SETTINGS),
      app: {},
      loadSettingsAndState: vi.fn(async () => []),
      cleanupCachesIfDue: vi.fn(),
      addSettingTab: () => { throw new Error("stop after startup cleanup"); },
    });
    try {
      await expect(plugin.onload()).rejects.toThrow("stop after startup cleanup");
      expect(storage.acquireLock).toHaveBeenCalledWith("daily-run");
      expect(storage.list).not.toHaveBeenCalled();
      expect(storage.remove).not.toHaveBeenCalled();
    } finally {
      plugin.onunload();
      buildHost.mockRestore();
    }
  });

  it("skips registering the dashboard view, commands and scheduler when unloaded while onload is still awaiting", async () => {
    // Obsidian's disable is synchronous and does not cancel a still-running async
    // onload(): if the user toggles the plugin off and back on quickly, the old
    // (disabled) instance's onload() keeps running in the background. Without a
    // guard it would still register the dashboard view, commands, ribbon icon and
    // start a scheduler on behalf of an instance nothing will ever unload again,
    // leaking a timer and colliding with the next instance's own registration
    // ("Attempting to register an existing view type").
    const plugin = new ArxivDailyPlugin();
    const settings = structuredClone(DEFAULT_SETTINGS);
    settings.schedule.enabled = true;
    let releaseSettingsLoad!: () => void;
    const settingsLoadGate = new Promise<void>((resolve) => { releaseSettingsLoad = resolve; });
    const storage: StorageAdapter = {
      ...memoryStorage(),
      writeTextAtomic: async () => {},
      acquireLock: vi.fn(async () => null),
      list: vi.fn(async () => []),
      remove: vi.fn(async () => {}),
    };
    const buildHost = vi.spyOn(obsidianHost, "buildObsidianHostAdapters")
      .mockReturnValue({ storage, http: {}, markupParser: {} } as any);
    const registeredViewTypes: string[] = [];
    const registeredCommandIds: string[] = [];
    Object.assign(plugin, {
      settings,
      app: {},
      loadSettingsAndState: vi.fn(async () => {
        await settingsLoadGate;
        return [];
      }),
      cleanupCachesIfDue: vi.fn(),
      addStatusBarItem: vi.fn(() => document.createElement("div")),
      addSettingTab: vi.fn(),
      registerView: vi.fn((type: string) => registeredViewTypes.push(type)),
      addCommand: vi.fn((command: { id: string }) => registeredCommandIds.push(command.id)),
      addRibbonIcon: vi.fn(() => document.createElement("div")),
    });

    try {
      const onloadResult = plugin.onload();
      // Mirrors Obsidian: the user disables the plugin (synchronous unload) while
      // the stale instance's onload() is still awaiting settings/state I/O.
      plugin.onunload();
      releaseSettingsLoad();
      await onloadResult;

      expect(registeredViewTypes).toEqual([]);
      expect(registeredCommandIds).toEqual([]);
      expect(plugin.scheduler).toBeUndefined();
    } finally {
      buildHost.mockRestore();
    }
  });

  it("routes base URL persistence through effective-endpoint cancellation", async () => {
    const { plugin, dispose } = await pluginWithSettingsChanges(vi.fn().mockResolvedValue(undefined));
    try {
      const generation = plugin.operations.begin(
        "personal-library-direction-generation",
        "Personal library direction generation",
        "scope",
      );
      // A trailing slash is the same effective endpoint: nothing is cancelled.
      await plugin.settingsChanges.changeValue("llm.baseUrl", `${plugin.settings.llm.baseUrl}/`);
      expect(generation.signal.aborted).toBe(false);
      await plugin.settingsChanges.changeValue("llm.baseUrl", "https://other.example/v1");
      expect(generation.signal.aborted).toBe(true);
      expect(generation.signal.reason).toBe("model endpoint changed");
      expect(plugin.settings.llm.baseUrl).toBe("https://other.example/v1");
    } finally {
      dispose();
    }
  });

  it("leaves the base URL unchanged when persistence fails", async () => {
    const { plugin, dispose } = await pluginWithSettingsChanges(
      vi.fn().mockRejectedValue(new Error("disk full")),
    );
    try {
      const previous = plugin.settings.llm.baseUrl;
      await expect(plugin.settingsChanges.changeValue("llm.baseUrl", "https://other.example/v1"))
        .rejects.toThrow("disk full");
      expect(plugin.settings.llm.baseUrl).toBe(previous);
    } finally {
      dispose();
    }
  });

  it("serializes overlapping base URL changes without stale rollback", async () => {
    const persisted: string[] = [];
    let releaseFirst!: () => void;
    const saveData = vi.fn(async (data: { settings: PluginSettings }) => {
      if (saveData.mock.calls.length === 1) {
        await new Promise<void>((resolve) => { releaseFirst = resolve; });
        throw new Error("first failed");
      }
      persisted.push(data.settings.llm.baseUrl);
    });
    const { plugin, dispose } = await pluginWithSettingsChanges(saveData);
    try {
      const first = plugin.settingsChanges.changeValue("llm.baseUrl", "https://first.example/v1");
      const firstRejected = expect(first).rejects.toThrow("first failed");
      await vi.waitFor(() => expect(saveData).toHaveBeenCalledTimes(1));
      const second = plugin.settingsChanges.changeValue("llm.baseUrl", "https://second.example/v1");
      expect(plugin.settings.llm.baseUrl).not.toBe("https://first.example/v1");
      releaseFirst();
      await firstRejected;
      await second;

      expect(plugin.settings.llm.baseUrl).toBe("https://second.example/v1");
      expect(persisted).toEqual(["https://second.example/v1"]);
    } finally {
      dispose();
    }
  });

  it("passes the exact candidate to saveData instead of capturing live settings", async () => {
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    const live = structuredClone(DEFAULT_SETTINGS);
    const candidate = structuredClone(DEFAULT_SETTINGS);
    candidate.llm.model = "candidate-model";
    const saveData = vi.fn().mockResolvedValue(undefined);
    Object.assign(plugin, { settings: live, saveData });

    await (plugin as any).persistSettings(candidate);

    expect(saveData).toHaveBeenCalledWith({ settings: candidate });
    expect((saveData.mock.calls[0]?.[0] as { settings: typeof candidate }).settings)
      .toBe(candidate);
    expect(live.llm.model).toBe(DEFAULT_SETTINGS.llm.model);
  });

  it("validates schedule enablement without requiring structuredClone", async () => {
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    Object.assign(plugin, { settings: structuredClone(DEFAULT_SETTINGS) });
    vi.stubGlobal("structuredClone", undefined);
    try {
      await expect(plugin.setScheduleEnabled(true)).resolves.toBe(false);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("detects both operation-registry work and scheduler active runs", () => {
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    const activeRuns = vi.fn().mockReturnValue([]);
    Object.assign(plugin, {
      operations: new OperationRegistry(),
      scheduler: { activeRuns },
    });

    expect(plugin.hasActiveOutputWork()).toBe(false);
    const operation = plugin.operations.begin("pdf-download", "Download", "paper-1");
    expect(plugin.hasActiveOutputWork()).toBe(true);
    operation.finish();
    expect(plugin.hasActiveOutputWork()).toBe(false);

    activeRuns.mockReturnValue(["2026-08-10"]);
    expect(plugin.hasActiveOutputWork()).toBe(true);
  });

  it("holds paper-index and paper-note leases against transitions in both directions", async () => {
    const plugin = new ArxivDailyPlugin();
    Object.assign(plugin, {
      scheduler: { activeRuns: vi.fn().mockReturnValue([]) },
    });
    let finishWork!: () => void;
    const work = new Promise<void>((resolve) => { finishWork = resolve; });

    const active = plugin.withOutputOperation(
      "paper-note",
      "Create note",
      "2608.00001",
      () => work,
    );
    expect(plugin.hasActiveOutputWork()).toBe(true);
    expect(() => (plugin as any).beginOutputTransition()).toThrow(/active/i);

    finishWork();
    await active;
    const release = (plugin as any).beginOutputTransition();
    await expect(plugin.withOutputOperation(
      "paper-index",
      "Mark paper",
      "2608.00001",
      async () => undefined,
    )).rejects.toThrow(/output directories/i);
    release();
    expect(plugin.hasActiveOutputWork()).toBe(false);
  });

  it("rejects new operations while an output-store transition is active", () => {
    const plugin = new ArxivDailyPlugin();
    Object.assign(plugin, {
      scheduler: { activeRuns: vi.fn().mockReturnValue([]) },
    });

    const release = (plugin as any).beginOutputTransition();
    expect(() =>
      plugin.operations.begin("pdf-download", "Download", "paper-1"),
    ).toThrow(/output directories/i);
    release();

    const operation = plugin.operations.begin(
      "pdf-download",
      "Download",
      "paper-1",
    );
    expect(plugin.operations.snapshot()).toHaveLength(1);
    operation.finish();
  });

  it("ignores a stale enable-modal result after a newer disabled intent", async () => {
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    const settings = structuredClone(DEFAULT_SETTINGS);
    settings.llm.apiKey = "configured";
    settings.arxiv.topics.push({
      id: "topic-1",
      name: "Language models",
      tag: "language-models",
      description: "Language model research",
      directions: [{ id: "d1", text: "Language model research", origin: "migrated" }],
      detail: false,
    });
    let resolveModal!: (value: string) => void;
    const modal = new Promise<string>((resolve) => { resolveModal = resolve; });
    const persistSettings = vi.fn().mockResolvedValue(undefined);
    const scheduler = { start: vi.fn(), stop: vi.fn(), tickToday: vi.fn() };
    Object.assign(plugin, {
      settings,
      scheduler,
      progress: { setDisabled: vi.fn() },
      stateStore: { setSkipped: vi.fn() },
      logger: { notice: vi.fn() },
    });
    vi.spyOn(plugin as any, "chooseScheduleEnableAction").mockReturnValue(modal);
    plugin.settingsChanges = new SettingsChangeService({
      settings,
      persistSettings,
      setScheduleEnabled: (enabled) => (plugin as any).applyScheduleEnabledRuntime(enabled),
    });

    const enabling = plugin.setScheduleEnabled(true);
    const disabling = plugin.setScheduleEnabled(false);
    await expect(disabling).resolves.toBe(true);
    resolveModal("run");
    await expect(enabling).resolves.toBe(false);

    expect(settings.schedule.enabled).toBe(false);
    expect(persistSettings).not.toHaveBeenCalled();
    expect(scheduler.start).not.toHaveBeenCalled();
    expect(scheduler.tickToday).not.toHaveBeenCalled();
  });

  it("queues the latest disabled intent behind an in-flight enable save and skips the stale run result", async () => {
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    const settings = structuredClone(DEFAULT_SETTINGS);
    settings.llm.apiKey = "configured";
    settings.arxiv.topics.push({
      id: "topic-1",
      name: "Language models",
      tag: "language-models",
      description: "Language model research",
      directions: [{ id: "d1", text: "Language model research", origin: "migrated" }],
      detail: false,
    });
    let finishEnableSave!: () => void;
    const enableSave = new Promise<void>((resolve) => { finishEnableSave = resolve; });
    const persisted: boolean[] = [];
    const scheduler = { start: vi.fn(), stop: vi.fn(), tickToday: vi.fn() };
    Object.assign(plugin, {
      settings,
      scheduler,
      progress: { setDisabled: vi.fn() },
      stateStore: { setSkipped: vi.fn() },
      logger: { notice: vi.fn() },
    });
    vi.spyOn(plugin as any, "chooseScheduleEnableAction").mockResolvedValue("run");
    plugin.settingsChanges = new SettingsChangeService({
      settings,
      persistSettings: vi.fn(async (candidate) => {
        persisted.push(candidate.schedule.enabled);
        if (candidate.schedule.enabled) await enableSave;
      }),
      setScheduleEnabled: (enabled) => (plugin as any).applyScheduleEnabledRuntime(enabled),
    });

    const enabling = plugin.setScheduleEnabled(true);
    await vi.waitFor(() => expect(persisted).toEqual([true]));
    const disabling = plugin.setScheduleEnabled(false);
    finishEnableSave();
    await Promise.all([enabling, disabling]);

    expect(persisted).toEqual([true, false]);
    expect(settings.schedule.enabled).toBe(false);
    expect(scheduler.start).toHaveBeenCalledTimes(1);
    expect(scheduler.stop).toHaveBeenCalledTimes(1);
    expect(scheduler.tickToday).not.toHaveBeenCalled();
  });

  it("returns from enabling with Run today while the run is still going", async () => {
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    const settings = structuredClone(DEFAULT_SETTINGS);
    settings.llm.apiKey = "configured";
    settings.arxiv.topics.push({ directions: [{ id: "fixture-direction", text: "Language model research", origin: "manual" as const }],
      id: "topic-1",
      name: "Language models",
      tag: "language-models",
      description: "Language model research",
      detail: false,
    });
    let finishRun!: () => void;
    const run = new Promise<undefined>((resolve) => { finishRun = () => resolve(undefined); });
    const scheduler = { start: vi.fn(), stop: vi.fn(), tickToday: vi.fn(() => run) };
    Object.assign(plugin, {
      settings,
      scheduler,
      progress: { setDisabled: vi.fn() },
      stateStore: { setSkipped: vi.fn() },
      logger: { notice: vi.fn(), error: vi.fn() },
    });
    vi.spyOn(plugin as any, "chooseScheduleEnableAction").mockResolvedValue("run");
    plugin.settingsChanges = new SettingsChangeService({
      settings,
      persistSettings: vi.fn().mockResolvedValue(undefined),
      setScheduleEnabled: (enabled) => (plugin as any).applyScheduleEnabledRuntime(enabled),
    });

    await expect(plugin.setScheduleEnabled(true)).resolves.toBe(true);
    expect(scheduler.tickToday).toHaveBeenCalledTimes(1);
    await expect(plugin.setScheduleEnabled(false)).resolves.toBe(true);
    expect(settings.schedule.enabled).toBe(false);
    finishRun();
  });

  it("does not stop a running scheduler when disabling persistence fails", async () => {
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    const settings = structuredClone(DEFAULT_SETTINGS);
    settings.schedule.enabled = true;
    const scheduler = { start: vi.fn(), stop: vi.fn() };
    Object.assign(plugin, { settings, scheduler, progress: { setDisabled: vi.fn() } });
    plugin.settingsChanges = new SettingsChangeService({
      settings,
      persistSettings: vi.fn().mockRejectedValue(new Error("disk full")),
      setScheduleEnabled: (enabled) => (plugin as any).applyScheduleEnabledRuntime(enabled),
    });

    await expect(plugin.setScheduleEnabled(false)).rejects.toThrow("disk full");

    expect(settings.schedule.enabled).toBe(true);
    expect(scheduler.stop).not.toHaveBeenCalled();
    expect(scheduler.start).not.toHaveBeenCalled();
  });

  it("stops a running scheduler only after disabling persistence succeeds", async () => {
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    const settings = structuredClone(DEFAULT_SETTINGS);
    settings.schedule.enabled = true;
    const order: string[] = [];
    const scheduler = {
      start: vi.fn(),
      stop: vi.fn(() => order.push("stop")),
    };
    Object.assign(plugin, { settings, scheduler, progress: { setDisabled: vi.fn() } });
    plugin.settingsChanges = new SettingsChangeService({
      settings,
      persistSettings: vi.fn(async () => { order.push("persist"); }),
      setScheduleEnabled: (enabled) => (plugin as any).applyScheduleEnabledRuntime(enabled),
    });

    await expect(plugin.setScheduleEnabled(false)).resolves.toBe(true);

    expect(settings.schedule.enabled).toBe(false);
    expect(order).toEqual(["persist", "stop"]);
    expect(scheduler.start).not.toHaveBeenCalled();
  });

  it("prepares candidate state/history stores and installs both scheduler references", async () => {
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    const candidate = structuredClone(DEFAULT_SETTINGS);
    candidate.output.dailyDir = "reports/daily";
    candidate.output.papersDir = "reports/papers";
    const statePath = "reports/.index/run-state.json";
    const historyPath = "reports/.index/run-history.jsonl";
    const storage = memoryStorage({
      [statePath]: JSON.stringify({
        schemaVersion: 1,
        runState: {
          "2026-08-09": {
            status: "completed",
            lastAttempt: 1,
            attempts: 1,
            papersWritten: 2,
          },
        },
      }),
      [historyPath]: `${JSON.stringify({
        schemaVersion: 1,
        at: "2026-08-09T00:00:00.000Z",
        date: "2026-08-09",
        event: "completed",
        trigger: "manual",
      })}\n`,
    });
    const scheduler = {
      replacePersistenceStores: vi.fn(),
    };
    const progress = { setDisabled: vi.fn(), setIdle: vi.fn() };
    Object.assign(plugin, {
      settings: structuredClone(DEFAULT_SETTINGS),
      host: { storage },
      logger: { warn: vi.fn() },
      scheduler,
      progress,
      libraryIndexStatus: new LibraryIndexStatusStore(),
    });

    const prepared = await (plugin as any).prepareOutputStores(candidate);
    expect(prepared.stateStore).toBeInstanceOf(StateStore);
    expect(prepared.runHistoryStore).toBeInstanceOf(RunHistoryStore);
    expect(prepared.stateStore.snapshot()).toHaveProperty("2026-08-09.status", "completed");
    expect(await prepared.runHistoryStore.readLatest(1)).toHaveLength(1);

    (plugin as any).installOutputStores(prepared);
    expect(plugin.stateStore).toBe(prepared.stateStore);
    expect(plugin.runHistoryStore).toBe(prepared.runHistoryStore);
    expect(scheduler.replacePersistenceStores).toHaveBeenCalledWith(
      prepared.stateStore,
      prepared.runHistoryStore,
    );
    expect(progress.setDisabled).toHaveBeenCalledTimes(1);
  });

  it("keeps plugin and scheduler store pairs intact when atomic installation rejects", () => {
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    const oldStateStore = { name: "old-state" };
    const oldHistoryStore = { name: "old-history" };
    const nextStateStore = { name: "next-state" };
    const nextHistoryStore = { name: "next-history" };
    let schedulerPair = {
      stateStore: oldStateStore,
      runHistoryStore: oldHistoryStore,
    };
    const scheduler = {
      replacePersistenceStores: vi.fn(() => {
        throw new Error("scheduler pair replacement failed");
      }),
    };
    Object.assign(plugin, {
      settings: structuredClone(DEFAULT_SETTINGS),
      stateStore: oldStateStore,
      runHistoryStore: oldHistoryStore,
      scheduler,
      progress: { setDisabled: vi.fn(), setIdle: vi.fn() },
    });

    expect(() => (plugin as any).installOutputStores({
      stateStore: nextStateStore,
      runHistoryStore: nextHistoryStore,
    })).toThrow("scheduler pair replacement failed");

    expect(plugin.stateStore).toBe(oldStateStore);
    expect(plugin.runHistoryStore).toBe(oldHistoryStore);
    expect(schedulerPair).toEqual({
      stateStore: oldStateStore,
      runHistoryStore: oldHistoryStore,
    });
  });

  it("keeps all output-store references installed when progress refresh throws", () => {
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    const oldStateStore = { name: "old-state" };
    const oldHistoryStore = { name: "old-history" };
    const nextStateStore = { name: "next-state" };
    const nextHistoryStore = { name: "next-history" };
    let schedulerPair = {
      stateStore: oldStateStore,
      runHistoryStore: oldHistoryStore,
    };
    const scheduler = {
      replacePersistenceStores: vi.fn((stateStore, runHistoryStore) => {
        schedulerPair = { stateStore, runHistoryStore };
      }),
    };
    Object.assign(plugin, {
      settings: structuredClone(DEFAULT_SETTINGS),
      stateStore: oldStateStore,
      runHistoryStore: oldHistoryStore,
      scheduler,
      progress: {
        setDisabled: vi.fn(() => { throw new Error("progress unavailable"); }),
        setIdle: vi.fn(),
      },
    });

    expect(() => (plugin as any).installOutputStores({
      stateStore: nextStateStore,
      runHistoryStore: nextHistoryStore,
    })).toThrow("progress unavailable");

    expect(plugin.stateStore).toBe(nextStateStore);
    expect(plugin.runHistoryStore).toBe(nextHistoryStore);
    expect(schedulerPair).toEqual({
      stateStore: nextStateStore,
      runHistoryStore: nextHistoryStore,
    });
  });

  it("releases the settings gate and keeps durable paths with recovered stores after scheduler install failure", async () => {
    const plugin = new ArxivDailyPlugin();
    const settings = structuredClone(DEFAULT_SETTINGS);
    const oldStateStore = { name: "old-state" };
    const oldHistoryStore = { name: "old-history" };
    const nextStateStore = { name: "next-state" };
    const nextHistoryStore = { name: "next-history" };
    const schedulerPair = {
      stateStore: oldStateStore,
      runHistoryStore: oldHistoryStore,
    };
    const scheduler = {
      activeRuns: vi.fn().mockReturnValue([]),
      replacePersistenceStores: vi.fn(() => {
        throw new Error("scheduler pair replacement failed");
      }),
    };
    const reportPostCommitError = vi.fn();
    Object.assign(plugin, {
      settings,
      stateStore: oldStateStore,
      runHistoryStore: oldHistoryStore,
      scheduler,
      progress: { setDisabled: vi.fn(), setIdle: vi.fn() },
    });
    plugin.settingsChanges = new SettingsChangeService({
      settings,
      beginOutputTransition: () => (plugin as any).beginOutputTransition(),
      hasActiveOutputWork: () => plugin.hasActiveOutputWork(),
      prepareOutputStores: vi.fn().mockResolvedValue({
        stateStore: nextStateStore,
        runHistoryStore: nextHistoryStore,
      }),
      installOutputStores: (prepared) => (plugin as any).installOutputStores(prepared),
      persistSettings: vi.fn().mockResolvedValue(undefined),
      reportPostCommitError,
    } as never);

    await expect(
      plugin.settingsChanges.changeValue("output.dailyDir", "reports/daily"),
    ).resolves.toBeUndefined();

    expect(settings.output.dailyDir).toBe("reports/daily");
    expect(plugin.stateStore).toBe(oldStateStore);
    expect(plugin.runHistoryStore).toBe(oldHistoryStore);
    expect(schedulerPair).toEqual({
      stateStore: oldStateStore,
      runHistoryStore: oldHistoryStore,
    });
    expect(reportPostCommitError).toHaveBeenCalledWith(
      "install output stores",
      expect.objectContaining({ message: "scheduler pair replacement failed" }),
    );
    const operation = plugin.operations.begin("pdf-download", "Download", "paper-1");
    operation.finish();
  });

  it("sanitizes detail selection immediately before saving", () => {
    const saveBody = pluginMainSource.match(
      /async saveSettings\(\): Promise<void> \{[\s\S]*?\n  \}/,
    )?.[0];
    expect(saveBody).toBeDefined();
    expect(saveBody!.indexOf("sanitizeDetailSelection")).toBeLessThan(
      saveBody!.indexOf("persistSettings"),
    );
  });

  it("passes configured detail selection policy to the production pipeline", () => {
    const configuredPolicy = {
      profile: "custom" as const,
      normalThreshold: 82,
      exceptionalThreshold: 97,
      softLimit: 6,
    };
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    const warn = vi.fn();
    Object.assign(plugin, {
      settings: {
        ...DEFAULT_SETTINGS,
        detailSelection: configuredPolicy,
      },
      logger: { warn },
      progress: {},
      host: { markupParser: {}, storage: {} },
      buildSharedDeps: () => ({
        llm: {},
        fetcher: {},
        paperFetcher: {},
        writer: {},
      }),
      buildPaperIndex: () => ({}),
    });

    const pipeline = (plugin as any).buildPipeline();

    expect((pipeline as any).deps.detailSelection).toEqual(configuredPolicy);
    expect((pipeline as any).deps.detailSelection).not.toBe(
      plugin.settings.detailSelection,
    );
    const checkpointStores = (pipeline as any).deps.checkpointStores;
    expect(checkpointStores.filter).toBeInstanceOf(DailyFilterCheckpointStore);
    expect(checkpointStores.summary).toBeInstanceOf(DailySummaryCheckpointStore);
    const checkpointError = new Error("unreadable checkpoint");
    for (const store of [checkpointStores.filter, checkpointStores.summary]) {
      expect(store.storage).toBe((plugin as any).host.storage);
      expect(store.output).toEqual(plugin.settings.output);
      expect(store.output).not.toBe(plugin.settings.output);
      store.options.onWarning("checkpoint warning", checkpointError);
    }
    expect(warn).toHaveBeenCalledTimes(2);
    expect(warn).toHaveBeenNthCalledWith(
      1,
      "checkpoint warning",
      checkpointError,
    );
    expect(warn).toHaveBeenNthCalledWith(
      2,
      "checkpoint warning",
      checkpointError,
    );

    const decisionStore = (pipeline as any).deps.filterDecisionStore;
    expect(decisionStore).toBeInstanceOf(FilterDecisionRecordStore);
    expect(decisionStore.storage).toBe((plugin as any).host.storage);
    expect(decisionStore.output).toEqual(plugin.settings.output);
    expect(decisionStore.output).not.toBe(plugin.settings.output);
    decisionStore.options.onWarning("decision warning", checkpointError);
    expect(warn).toHaveBeenNthCalledWith(3, "decision warning", checkpointError);
  });

  it("generates a result-first daily report through plugin composition without rewriting saved reports", async () => {
    const settings = structuredClone(DEFAULT_SETTINGS);
    settings.arxiv.topics = [
      normalizeTopic({ name: "Empty topic", tag: "empty", description: "Unmatched research", detail: false }),
      normalizeTopic({ name: "Active topic", tag: "active", detail: false, directions: [
        { id: "d1", text: "Galaxy observations", origin: "manual" },
        { id: "d2", text: "Catalog comparisons", origin: "manual" },
      ] }),
      normalizeTopic({ name: "Limited topic", tag: "limited", description: "Other research", detail: false }),
    ];
    settings.output.maxDailyPapers = 1;
    settings.output.summaryLanguage = "en";
    settings.llm.baseUrl = "https://api.example.com/v1";
    settings.llm.apiKey = "test-key";
    const ids = ["2609.00001", "2609.00002"];
    const recent = `<html><body><dl id="articles"><h3>Tue, 8 Sep 2026</h3>${ids.map((id) =>
      `<dt><a title="Abstract">arXiv:${id}</a></dt><dd><div class="list-title">Title: Paper ${id}</div><div class="list-authors"><a>A. Author</a></div></dd>`,
    ).join("")}</dl></body></html>`;
    const atom = `<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">${ids.map((id) =>
      `<entry><id>http://arxiv.org/abs/${id}v1</id><title>Paper ${id}</title><author><name>A. Author</name></author><summary>Galaxy observations.</summary><published>2026-09-08T00:00:00Z</published><updated>2026-09-08T00:00:00Z</updated><arxiv:primary_category term="astro-ph"/><category term="astro-ph"/></entry>`,
    ).join("")}</feed>`;
    const completions = [
      { papers: [
        { id: ids[0], category: "active", directions: ["active#1", "active#2"], relevanceScore: 95 },
        { id: ids[1], category: "limited", directions: ["limited#1"], relevanceScore: 70 },
      ] },
      { id: ids[0], coreProblem: "Research problem", keyMethod: "Measured method", mainResult: "Observed result", whyRelevant: "Research value", limitations: "Known limits" },
    ];
    // Keep the real plugin HTTP/DOM adapters and every pipeline stage; replace
    // only Obsidian's external request boundary and vault storage.
    const http = new ObsidianHttpClient(async (request) => {
      const { url, method } = typeof request === "string" ? { url: request, method: "GET" } : request;
      if (url.startsWith("https://arxiv.org/list/astro-ph/recent")) return { status: 200, text: recent };
      if (url.startsWith("https://export.arxiv.org/api/query?")) return { status: 200, text: atom };
      if (url === "https://arxiv.org/html/2609.00001") {
        return { status: 200, text: '<html><body><div class="ltx_abstract">Galaxy observations.</div><h2>Results</h2><p>We observe a measured improvement.</p></body></html>' };
      }
      if (url === "https://api.example.com/v1/chat/completions" && method === "POST") {
        const completion = completions.shift();
        if (completion) return { status: 200, text: `data: ${JSON.stringify({ choices: [{ delta: { content: JSON.stringify(completion) }, finish_reason: "stop" }] })}\n\ndata: [DONE]\n\n` };
      }
      return { status: 400, text: `Unexpected fixture request: ${url}` };
    });
    const oldPath = "arxiv-daily/daily/2026-09-07.md";
    const oldMarkdown = "# Saved report\nKeep my annotations.\n";
    const storage = memoryStorage({ [oldPath]: oldMarkdown });
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    Object.assign(plugin, {
      settings, logger: new Logger("error"),
      host: { storage, http, markupParser: new ObsidianMarkupParser() },
      manifest: { id: "arxiv-daily", dir: ".obsidian/plugins/arxiv-daily" },
      app: { vault: { configDir: ".obsidian" } },
    });
    const pipeline = (plugin as any).buildPipeline();

    expect(await pipeline.runForDate("2026-09-08")).toMatchObject({ kind: "completed", papersWritten: 1 });
    const markdown = await storage.readText("arxiv-daily/daily/2026-09-08.md");
    expect(await storage.exists("arxiv-daily/.index/filter-checkpoints/2026-09-08.json")).toBe(false);
    const decisions = JSON.parse(await storage.readText("arxiv-daily/.index/filter-decisions/2026-09-08.json"));
    expect(decisions.candidates.map((c: { id: string; category: string; outcome: string }) =>
      [c.id, c.category, c.outcome])).toEqual([
      [ids[0], "active", "in_report"],
      [ids[1], "limited", "cut_by_limit"],
    ]);
    expect(JSON.stringify(decisions)).not.toContain("test-key");
    expect(JSON.stringify(decisions)).not.toContain("api.example.com");
    expect(await pipeline.runForDate("2026-09-07")).toMatchObject({ kind: "completed" });
    expect(await storage.readText(oldPath)).toBe(oldMarkdown);
    expect((await plugin.buildPaperIndex().get(ids[0]!))?.summary).toEqual({
      sourceSections: expect.stringContaining("Results"),
      coreProblem: "Research problem", keyMethod: "Measured method", mainResult: "Observed result",
      whyRelevant: "Research value", limitations: "Known limits",
    });
    expect.soft(markdown.match(/^## .+$/gm)).toEqual(["## Active topic", "## Other followed topics"]);
    const otherTopics = markdown.split("## Other followed topics")[1] ?? "";
    expect.soft(otherTopics).toMatch(/^[-*] .*Empty topic.*(?:No relevant|No matching|no match).*$/m);
    expect.soft(otherTopics).toMatch(/^[-*] .*Limited topic.*1.*omitted.*daily.*limit.*$/m);
    // Flat layout: no callouts, no visible directions or sources, no direction marker.
    expect.soft(markdown).not.toMatch(/\[!info\]- (?!Generation metrics)|\[!abstract\]|topic-directions|Matched directions|Source sections|Galaxy observations/);
    const paperBlock = markdown.split(/^### /m)[1]!.split(/^## /m)[0]!.trimEnd().split("\n");
    expect.soft(markdown).not.toContain("arxiv-daily-source-sections");
    expect.soft(paperBlock.slice(1).filter((line) => !/^- \*\*(?:作者|Authors|arXiv)\*\*/.test(line)))
      .toEqual(["- **Research problem**: Research problem", "- **Method design**: Measured method", "- **Core results**: Observed result", "- **Research value**: Research value", "- **Scope and limits**: Known limits"]);
  }, 15_000);

  it("logs persisted sanitation warnings after logger initialization", () => {
    const loggerInit = pluginMainSource.indexOf("this.logger = new Logger(");
    const warningLoop = pluginMainSource.indexOf("for (const warning of settingsWarnings)");
    expect(loggerInit).toBeGreaterThan(-1);
    expect(warningLoop).toBeGreaterThan(loggerInit);
    expect(pluginMainSource).toContain("this.logger.warn(`settings: ${warning}`)");
  });

  it("preserves saved non-default categories exactly across repeated reload migration", () => {
    const saved = persistedData(savedCategories);

    const firstLoad = settingsAndStateFromPersistedData(saved);
    const reloaded = settingsAndStateFromPersistedData({
      settings: firstLoad.settings,
      runState: firstLoad.runState,
    });

    expect(firstLoad.settings.arxiv.categories).toEqual(savedCategories);
    expect(reloaded.settings.arxiv.categories).toEqual(savedCategories);
    expect(saved.settings.arxiv.categories).toEqual(savedCategories);
  });

  it("preserves an explicitly empty category list across reload", () => {
    const firstLoad = settingsAndStateFromPersistedData(persistedData([]));
    const reloaded = settingsAndStateFromPersistedData({ settings: firstLoad.settings });

    expect(firstLoad.settings.arxiv.categories).toEqual([]);
    expect(reloaded.settings.arxiv.categories).toEqual([]);
  });

  it("migrates the legacy singular category only when categories is absent", () => {
    const loaded = settingsAndStateFromPersistedData({
      settings: {
        arxiv: {
          category: "hep-th",
          topics: [],
          timezone: "UTC",
        },
      },
    });

    expect(loaded.settings.arxiv.categories).toEqual(["hep-th"]);
  });

  it("adds balanced detail selection settings to old persisted configs", () => {
    const loaded = settingsAndStateFromPersistedData({
      settings: { arxiv: persistedData(["cs.CL"]).settings.arxiv },
    });

    expect(loaded.settings.detailSelection).toEqual({
      profile: "balanced",
      normalThreshold: 75,
      exceptionalThreshold: 92,
      softLimit: 3,
    });
  });

  it("adds a disabled local parser sidecar to old persisted configs", () => {
    const loaded = settingsAndStateFromPersistedData({
      settings: { arxiv: persistedData(["cs.CL"]).settings.arxiv },
    });

    expect(loaded.settings.pdfParserSidecar).toEqual(DEFAULT_SETTINGS.pdfParserSidecar);
  });

  it("requires a literal persisted true before enabling the local parser sidecar", () => {
    const loaded = settingsAndStateFromPersistedData({
      settings: {
        pdfParserSidecar: {
          enabled: "true",
          capabilitiesUrl: "http://127.0.0.1:9000/v1/capabilities",
          parseUrl: "http://127.0.0.1:9000/v1/parse",
        },
      },
    });

    expect(loaded.settings.pdfParserSidecar).toEqual({
      enabled: false,
      capabilitiesUrl: "http://127.0.0.1:9000/v1/capabilities",
      parseUrl: "http://127.0.0.1:9000/v1/parse",
    });
  });

  it("canonicalizes conflicting persisted values under a named profile", () => {
    const loaded = settingsAndStateFromPersistedData({
      settings: {
        detailSelection: {
          profile: "conservative",
          normalThreshold: 12,
          exceptionalThreshold: 13,
          softLimit: 20,
        },
      },
    });

    expect(loaded.settings.detailSelection).toEqual({
      profile: "conservative",
      normalThreshold: 85,
      exceptionalThreshold: 95,
      softLimit: 1,
    });
  });

  it("sanitizes detail selection settings across save and reload", () => {
    const firstLoad = settingsAndStateFromPersistedData({
      settings: {
        detailSelection: {
          profile: "custom",
          normalThreshold: 101,
          exceptionalThreshold: 20,
          softLimit: 4.6,
        },
      },
    });
    const reloaded = settingsAndStateFromPersistedData({ settings: firstLoad.settings });

    expect(firstLoad.settings.detailSelection).toEqual({
      profile: "custom",
      normalThreshold: 100,
      exceptionalThreshold: 100,
      softLimit: 5,
    });
    expect(reloaded.settings.detailSelection).toEqual(firstLoad.settings.detailSelection);
  });

  it("preserves canonical and arbitrary-minute run-window values on reload", () => {
    const firstLoad = settingsAndStateFromPersistedData({
      settings: {
        schedule: {
          enabled: false,
          runAtLocal: "09:07",
          runUntilLocal: "18:43",
          tickIntervalMin: 20,
        },
      },
    });
    const reloaded = settingsAndStateFromPersistedData({ settings: firstLoad.settings });

    expect(reloaded.settings.schedule.runAtLocal).toBe("09:07");
    expect(reloaded.settings.schedule.runUntilLocal).toBe("18:43");
  });

  it("sanitizes persisted output paths independently with warnings", () => {
    const loaded = settingsAndStateFromPersistedData({
      settings: {
        output: {
          dailyDir: " 研究\\日报 ",
          papersDir: "../outside",
        },
      },
    });

    expect(loaded.settings.output.dailyDir).toBe("研究/日报");
    expect(loaded.settings.output.papersDir).toBe("arxiv-daily/papers");
    expect(loaded.warnings).toEqual([
      expect.stringContaining("output.papersDir"),
    ]);
  });

  it("resets both defaults when persisted output directories collide portably", () => {
    const loaded = settingsAndStateFromPersistedData({
      settings: {
        output: { dailyDir: "Café/Notes", papersDir: "CAFE\u0301/notes" },
      },
    });
    expect(loaded.settings.output.dailyDir).toBe("arxiv-daily/daily");
    expect(loaded.settings.output.papersDir).toBe("arxiv-daily/papers");
    expect(loaded.warnings.join(" ")).toMatch(/collided.*both defaults/i);
  });

  it("resets both defaults when an invalid field fallback would collide", () => {
    const loaded = settingsAndStateFromPersistedData({
      settings: {
        output: {
          dailyDir: "arxiv-daily/papers",
          papersDir: "../outside",
        },
      },
    });
    expect(loaded.settings.output.dailyDir).toBe("arxiv-daily/daily");
    expect(loaded.settings.output.papersDir).toBe("arxiv-daily/papers");
    expect(loaded.warnings).toHaveLength(2);
  });

  it("falls back from an invalid persisted timezone with a warning", () => {
    const loaded = settingsAndStateFromPersistedData({
      settings: { arxiv: { timezone: "Mars/Olympus_Mons" } },
    });

    expect(loaded.settings.arxiv.timezone).toBe(DEFAULT_SETTINGS.arxiv.timezone);
    expect(loaded.warnings).toEqual([
      expect.stringMatching(/timezone.*restored default/i),
    ]);
    expect(() => new Intl.DateTimeFormat("en-US", {
      timeZone: loaded.settings.arxiv.timezone,
    })).not.toThrow();
  });

  it.each(["", "   ", 42])(
    "warns when an explicitly persisted timezone is invalid (%j)",
    (timezone) => {
      const loaded = settingsAndStateFromPersistedData({
        settings: { arxiv: { timezone } },
      });

      expect(loaded.settings.arxiv.timezone).toBe(DEFAULT_SETTINGS.arxiv.timezone);
      expect(loaded.warnings).toEqual([
        expect.stringMatching(/timezone.*restored default/i),
      ]);
    },
  );

  it("does not silently rewrite invalid legacy run-window values during load", () => {
    const loaded = settingsAndStateFromPersistedData({
      settings: {
        schedule: {
          enabled: false,
          runAtLocal: "24:00",
          runUntilLocal: "legacy-value",
          tickIntervalMin: 20,
        },
      },
    });

    expect(loaded.settings.schedule.runAtLocal).toBe("24:00");
    expect(loaded.settings.schedule.runUntilLocal).toBe("legacy-value");
  });

  it("marks the setup guide complete on load for upgrading users already past every milestone", () => {
    const loaded = settingsAndStateFromPersistedData({
      settings: {
        llm: { apiKey: "sk-test", provider: "deepseek", baseUrl: "https://api.deepseek.com/v1", model: "deepseek-v4-pro" },
        arxiv: {
          category: "astro-ph",
          categories: ["astro-ph"],
          topics: [{ directions: [{ id: "fixture-direction", text: "Neutron stars and black holes", origin: "manual" as const }],
            id: "topic",
            name: "Compact objects",
            tag: "compact-objects",
            description: "Neutron stars and black holes",
            detail: false,
          }],
          timezone: "UTC",
        },
        schedule: { enabled: true, runAtLocal: "09:00", runUntilLocal: "18:00", tickIntervalMin: 20 },
      },
      runState: {
        "2026-07-15": { status: "completed", lastAttempt: 1, attempts: 1 },
      },
    });

    expect(loaded.settings.onboarding.guideCompleted).toBe(true);
  });

  it("leaves the setup guide marker unset for users still mid-setup", () => {
    const loaded = settingsAndStateFromPersistedData({
      settings: {
        arxiv: { category: "astro-ph", categories: ["astro-ph"], topics: [], timezone: "UTC" },
      },
    });

    expect(loaded.settings.onboarding.guideCompleted).toBe(false);
  });

  it("keeps plugin, scheduler, and history on the old store when reload is rejected during an active pipeline", async () => {
    const oldStore = makeStateStore();
    await oldStore.load();
    const oldHistory = {
      records: [] as any[],
      safeAppend: vi.fn(async (record: any) => {
        oldHistory.records.push(record);
      }),
    };
    let markStarted!: () => void;
    const started = new Promise<void>((resolve) => {
      markStarted = resolve;
    });
    let finishPipeline!: () => void;
    const pipelineCanFinish = new Promise<void>((resolve) => {
      finishPipeline = resolve;
    });
    const scheduler = new SchedulerService({
      getSettings: () => DEFAULT_SETTINGS,
      store: oldStore,
      lock: new RunLock(),
      logger: new Logger("error"),
      runHistory: oldHistory,
      runForDate: async () => {
        markStarted();
        await pipelineCanFinish;
        return { kind: "completed", papersWritten: 2 };
      },
    });
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    Object.assign(plugin, {
      settings: {
        ...DEFAULT_SETTINGS,
        output: {
          ...DEFAULT_SETTINGS.output,
          dailyDir: "replacement/daily",
          papersDir: "replacement/papers",
        },
      },
      logger: new Logger("error"),
      host: {
        storage: {
          normalizePath: (path: string) => path,
          exists: async () => false,
          readText: async () => "",
          writeText: async () => undefined,
          mkdir: async () => undefined,
          rename: async () => undefined,
          remove: async () => undefined,
        },
      },
      stateStore: oldStore,
      runHistoryStore: oldHistory,
      scheduler,
      progress: { setIdle: vi.fn(), setDisabled: vi.fn() },
    });

    const run = scheduler.runForDateNow("2026-08-10");
    await started;
    await expect(installStoresForCurrentOutput(plugin)).rejects.toThrow(
      "cannot replace scheduler store while work is active",
    );

    expect(plugin.stateStore).toBe(oldStore);
    expect(plugin.runHistoryStore).toBe(oldHistory);

    finishPipeline();
    await expect(run).resolves.toEqual({ kind: "completed", papersWritten: 2 });
    expect(oldStore.get("2026-08-10")).toMatchObject({
      status: "completed",
      papersWritten: 2,
    });
    expect(oldHistory.records.map((record) => record.event)).toEqual([
      "started",
      "completed",
    ]);
  });

  it("keeps plugin, scheduler, and history on the old store when reload is rejected for a pending completion", async () => {
    const data: { runState: Record<string, any> } = { runState: {} };
    let rejectCompletion = true;
    const oldStore = new StateStore(
      async () => ({
        runState: Object.fromEntries(
          Object.entries(data.runState).map(([date, entry]) => [date, { ...entry }]),
        ),
      }),
      async ({ runState }) => {
        if (
          rejectCompletion &&
          Object.values(runState).some((entry) => entry.status === "completed")
        ) {
          throw new Error("completion storage unavailable");
        }
        data.runState = Object.fromEntries(
          Object.entries(runState).map(([date, entry]) => [date, { ...entry }]),
        );
      },
    );
    await oldStore.load();
    const oldHistory = {
      records: [] as any[],
      safeAppend: vi.fn(async (record: any) => {
        oldHistory.records.push(record);
      }),
    };
    const scheduler = new SchedulerService({
      getSettings: () => DEFAULT_SETTINGS,
      store: oldStore,
      lock: new RunLock(),
      logger: new Logger("error"),
      runHistory: oldHistory,
      runForDate: async () => ({ kind: "completed", papersWritten: 3 }),
    });
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    Object.assign(plugin, {
      settings: {
        ...DEFAULT_SETTINGS,
        output: {
          ...DEFAULT_SETTINGS.output,
          dailyDir: "replacement/daily",
          papersDir: "replacement/papers",
        },
      },
      logger: new Logger("error"),
      host: {
        storage: {
          normalizePath: (path: string) => path,
          exists: async () => false,
          readText: async () => "",
          writeText: async () => undefined,
          mkdir: async () => undefined,
          rename: async () => undefined,
          remove: async () => undefined,
        },
      },
      stateStore: oldStore,
      runHistoryStore: oldHistory,
      scheduler,
      progress: { setIdle: vi.fn(), setDisabled: vi.fn() },
    });

    await expect(scheduler.runForDateNow("2026-08-10")).resolves.toEqual({
      kind: "failed_transient",
      reason: "scheduler completion commit failed",
    });
    await expect(installStoresForCurrentOutput(plugin)).rejects.toThrow(
      "cannot replace scheduler store while work is active",
    );

    expect(plugin.stateStore).toBe(oldStore);
    expect(plugin.runHistoryStore).toBe(oldHistory);

    rejectCompletion = false;
    await expect(scheduler.runForDateNow("2026-08-10")).resolves.toEqual({
      kind: "completed",
      papersWritten: 3,
    });
    expect(oldStore.get("2026-08-10")).toMatchObject({
      status: "completed",
      papersWritten: 3,
    });
    expect(oldHistory.records.at(-1)?.event).toBe("completed");
  });
});

describe("output path change through the settings transaction", () => {
  it("supersedes and reloads personal library state for the new output location", async () => {
    const plugin = new ArxivDailyPlugin();
    const storage: StorageAdapter = {
      ...memoryStorage(),
      writeTextAtomic: async () => {},
      acquireLock: vi.fn(async () => null),
      list: vi.fn(async () => []),
    };
    const buildHost = vi.spyOn(obsidianHost, "buildObsidianHostAdapters")
      .mockReturnValue({ storage, http: {}, markupParser: {} } as any);
    Object.assign(plugin, {
      settings: structuredClone(DEFAULT_SETTINGS),
      app: {},
      manifest: { id: "arxiv-daily" },
      loadSettingsAndState: vi.fn(async () => []),
      cleanupCachesIfDue: vi.fn(),
      saveData: vi.fn(async () => {}),
      addStatusBarItem: () => document.createElement("div"),
      addSettingTab: () => { throw new Error("stop after settingsChanges is wired"); },
    });
    try {
      await expect(plugin.onload()).rejects.toThrow("stop after settingsChanges is wired");
      const internals = plugin as unknown as Record<string, any>;
      internals.libraryCatalog = { stale: "catalog of the old location" };
      internals.libraryProposal = { stale: "proposal of the old location" };
      internals.libraryNewPaperKeys = ["arxiv:2606.00001"];
      internals.libraryIndexedPapers = [{ paperKey: "arxiv:2606.00001", title: "stale" }];
      plugin.libraryIndexStatus.setLastRun({ updatedAt: "2026-10-01T00:00:00.000Z", papers: 4 });
      const reloadCatalog = vi.spyOn(plugin, "reloadPersonalLibraryCatalog");
      const revisionBefore = internals.libraryOutputRevision;

      await plugin.settingsChanges.changeValue("output.papersDir", "elsewhere/papers");
      await plugin.settingsChanges.changeValue("output.dailyDir", "elsewhere/daily");

      expect(plugin.settings.output).toMatchObject({ dailyDir: "elsewhere/daily", papersDir: "elsewhere/papers" });
      expect(internals.libraryOutputRevision).toBe(revisionBefore + 2);
      expect(internals.libraryCatalog).toBeNull();
      expect(internals.libraryProposal).toBeNull();
      expect(internals.libraryNewPaperKeys).toEqual([]);
      expect(internals.libraryIndexedPapers).toEqual([]);
      expect(plugin.libraryIndexStatus.snapshot().lastRun).toBeUndefined();
      // No library is connected in this fixture, so there is nothing to reload.
      expect(reloadCatalog).not.toHaveBeenCalled();

      internals.libraryConnection = { selectedRoot: "/lib", rootIdentity: "1:2" };
      const reloadProfile = vi.spyOn(plugin, "reloadPersonalLibraryProfileDocuments")
        .mockResolvedValue({} as never);
      const refreshTrace = vi.spyOn(plugin, "refreshLibraryIndexTrace").mockResolvedValue();
      reloadCatalog.mockResolvedValue(null);
      await plugin.settingsChanges.changeValue("output.papersDir", "another/papers");
      await internals.libraryMutationQueue;
      expect(reloadCatalog).toHaveBeenCalledTimes(1);
      expect(reloadProfile).toHaveBeenCalledTimes(1);
      expect(refreshTrace).toHaveBeenCalledTimes(1);
    } finally {
      plugin.onunload();
      buildHost.mockRestore();
    }
  });
});

describe("work after plugin unload", () => {
  async function loadedThenUnloaded() {
    const plugin = new ArxivDailyPlugin();
    const storage: StorageAdapter = {
      ...memoryStorage(),
      writeTextAtomic: async () => {},
      acquireLock: vi.fn(async () => null),
      list: vi.fn(async () => []),
    };
    const buildHost = vi.spyOn(obsidianHost, "buildObsidianHostAdapters")
      .mockReturnValue({ storage, http: {}, markupParser: {} } as any);
    const settings = structuredClone(DEFAULT_SETTINGS);
    Object.assign(plugin, {
      settings,
      app: {},
      manifest: { id: "arxiv-daily" },
      loadSettingsAndState: vi.fn(async () => []),
      cleanupCachesIfDue: vi.fn(),
      saveData: vi.fn(async () => {}),
      addStatusBarItem: () => document.createElement("div"),
      addSettingTab: () => { throw new Error("stop after the scheduler is wired"); },
    });
    await expect(plugin.onload()).rejects.toThrow("stop after the scheduler is wired");
    plugin.onunload();
    return { plugin, buildHost };
  }

  it("hands out aborted handles instead of registering operations", async () => {
    const { plugin, buildHost } = await loadedThenUnloaded();
    try {
      const handle = plugin.operations.begin("daily-run", "after unload");
      expect(handle.signal.aborted).toBe(true);
      expect(plugin.operations.snapshot()).toHaveLength(0);
      handle.finish();

      const callback = vi.fn(async () => "ran");
      await expect(
        plugin.withOutputOperation("paper-index", "mark", "2606.00001", callback),
      ).rejects.toThrow("plugin unloaded");
      expect(callback).not.toHaveBeenCalled();
    } finally {
      buildHost.mockRestore();
    }
  });

  it("does not start a pipeline run from an in-flight scheduler call", async () => {
    const { plugin, buildHost } = await loadedThenUnloaded();
    const buildPipeline = vi.spyOn(plugin as any, "buildPipeline");
    try {
      await expect(plugin.scheduler.runForDateNow("2026-10-14")).rejects.toThrow("plugin unloaded");
      expect(buildPipeline).not.toHaveBeenCalled();
    } finally {
      buildHost.mockRestore();
    }
  });

  it("does not change the schedule or start today's run after unload", async () => {
    const { plugin, buildHost } = await loadedThenUnloaded();
    const changeValue = vi.spyOn(plugin.settingsChanges, "changeValue");
    try {
      await expect(plugin.setScheduleEnabled(false)).resolves.toBe(false);
      expect(changeValue).not.toHaveBeenCalled();
    } finally {
      buildHost.mockRestore();
    }
  });
});

describe("legacy run state in data.json", () => {
  it("is written back while its migration is pending and dropped once migrated", async () => {
    const plugin = new ArxivDailyPlugin();
    const saved: any[] = [];
    const legacy = { "2026-10-01": { status: "completed", lastAttempt: 1, attempts: 1, papersWritten: 5 } };
    Object.assign(plugin, {
      settings: structuredClone(DEFAULT_SETTINGS),
      saveData: vi.fn(async (data: unknown) => { saved.push(structuredClone(data)); }),
    });
    const internals = plugin as unknown as {
      pendingLegacyRunState: unknown;
      persistSettings(): Promise<void>;
    };

    internals.pendingLegacyRunState = legacy;
    await internals.persistSettings();
    expect(saved.at(-1)).toMatchObject({ runState: legacy });

    internals.pendingLegacyRunState = {};
    await internals.persistSettings();
    expect(saved.at(-1)).not.toHaveProperty("runState");
  });
});

describe("Sprint 2 lifecycle, diagnostics, direction progress, and metadata retry rescan", () => {
  it("calls settingsTab.hide() during plugin onunload()", () => {
    const plugin = new ArxivDailyPlugin();
    const hide = vi.fn();
    Object.assign(plugin, {
      settingsTab: { hide },
      scheduler: { stop: vi.fn() },
    });

    plugin.onunload();

    expect(hide).toHaveBeenCalledOnce();
  });

  it("tracks diagnoseFullTextRuntime in operations, cancels cleanly on unload without loading embeddings, and never clobbers another active task's progress", async () => {
    // Part A: unload mid-diagnostic aborts before buildEmbeddingModel()
    const plugin = new ArxivDailyPlugin();
    const buildEmbeddingModel = vi.fn();
    const progress = {
      setTask: vi.fn(),
      setComplete: vi.fn(),
      setError: vi.fn(),
      setIdle: vi.fn(),
      setDisabled: vi.fn(),
    };
    let resolvePdfJs!: (value: unknown) => void;
    Object.assign(plugin, {
      settings: structuredClone(DEFAULT_SETTINGS),
      logger: { debug: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn() },
      progress,
      diagnosePdfJs: vi.fn(async (_conn: unknown, signal?: AbortSignal) => {
        expect(plugin.operations.snapshot()).toHaveLength(1);
        await new Promise((resolve) => { resolvePdfJs = resolve; });
        if (signal?.aborted) throw new Error("aborted");
        return {
          status: "skipped",
          loadPdfJsResolved: true,
          loaderReturnedLib: true,
          windowPdfJsLibPresent: true,
        };
      }),
      buildEmbeddingModel,
    });

    const diagPromise = plugin.diagnoseFullTextRuntime();
    await vi.waitFor(() => expect(resolvePdfJs).toBeDefined());
    plugin.onunload();
    resolvePdfJs(undefined);

    await expect(diagPromise).rejects.toThrow();
    expect(buildEmbeddingModel).not.toHaveBeenCalled();
    expect(plugin.operations.snapshot()).toEqual([]);

    // Part B: another operation starts while diagnostics is running -> status bar is not clobbered
    const plugin2 = new ArxivDailyPlugin();
    const progress2 = {
      setTask: vi.fn(),
      setComplete: vi.fn(),
      setError: vi.fn(),
      setIdle: vi.fn(),
      setDisabled: vi.fn(),
    };
    let otherOp: ReturnType<OperationRegistry["begin"]> | undefined;
    Object.assign(plugin2, {
      settings: structuredClone(DEFAULT_SETTINGS),
      logger: { debug: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn() },
      progress: progress2,
      diagnosePdfJs: vi.fn(async () => {
        // Another task begins while pdf.js check is running.
        otherOp = plugin2.operations.begin("daily-run", "Daily run");
        return {
          status: "skipped",
          loadPdfJsResolved: true,
          loaderReturnedLib: true,
          windowPdfJsLibPresent: true,
        };
      }),
      diagnoseEmbedding: vi.fn(async () => ({
        status: "pass",
        mode: "local",
        modelId: "local",
        dimension: 384,
      })),
    });

    await plugin2.diagnoseFullTextRuntime();
    otherOp?.finish();

    expect(progress2.setTask).toHaveBeenCalledTimes(1); // Only initial check when sole active op
    expect(progress2.setComplete).not.toHaveBeenCalled();
    expect(plugin2.operations.snapshot()).toEqual([]);
  });

  it("keeps generatePersonalLibraryDirections out of the status bar when caller supplies onProgress or another operation is active", async () => {
    function makeDirectionsPlugin() {
      const settings = structuredClone(DEFAULT_SETTINGS);
      settings.embedding.mode = "local";
      const connection = authorizeLibraryConnection(
        createLibraryConnection("/private/library", "1:2"),
        { llmBaseUrl: settings.llm.baseUrl },
      );
      const catalog = createEmptyPersonalLibraryCatalog(
        createPersonalLibraryScopeFingerprint({ rootIdentity: "1:2", eligibleExtensions: [".pdf"] }),
        createPersonalLibraryIdentificationFingerprint([".pdf"]),
      );
      const progress = {
        setTask: vi.fn(),
        setComplete: vi.fn(),
        setError: vi.fn(),
        setIdle: vi.fn(),
        setDisabled: vi.fn(),
      };
      const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
      Object.assign(plugin, {
        settings,
        logger: { warn: vi.fn(), error: vi.fn(), setSensitiveValues: vi.fn() },
        host: { storage: {}, http: {}, markupParser: {} },
        progress,
        operations: new OperationRegistry(),
        libraryConnection: connection,
        libraryCatalog: catalog,
        libraryProposal: null,
        libraryConnectionRevision: 0,
        libraryOutputRevision: 0,
        libraryMutationQueue: Promise.resolve(),
        libraryIndexedPapers: [{ paperKey: `file:sha256:${"1".repeat(64)}`, title: "Paper" }],
        buildPersonalLibraryProfileStores: () => ({ proposal: {} }),
        buildFullTextKnowledgeBaseStore: () => {
          throw new Error("kb failure");
        },
      });
      return { plugin, progress };
    }

    // 1. Caller supplied onProgress -> must not call progress.setError
    const first = makeDirectionsPlugin();
    await expect(
      first.plugin.generatePersonalLibraryDirections(vi.fn()),
    ).rejects.toThrow("kb failure");
    expect(first.progress.setError).not.toHaveBeenCalled();
    expect(first.progress.setComplete).not.toHaveBeenCalled();

    // 2. Another active operation -> must not call progress.setError or setTask
    const second = makeDirectionsPlugin();
    const other = second.plugin.operations.begin("daily-run", "Daily run");
    try {
      second.plugin.proposalProgressReporter()({ phase: "reading", completed: 0, total: 1 });
      expect(second.progress.setTask).not.toHaveBeenCalled();
      await expect(second.plugin.generatePersonalLibraryDirections()).rejects.toThrow("kb failure");
      expect(second.progress.setError).not.toHaveBeenCalled();
      expect(second.progress.setComplete).not.toHaveBeenCalled();
    } finally {
      other.finish();
    }

    // 3. nothing-new branch with caller onProgress -> must not call progress.setComplete
    const third = makeDirectionsPlugin();
    third.plugin.settings.arxiv.topics = [
      normalizeTopic({
        id: "t1",
        name: "Agents",
        tag: "agents",
        detail: false,
        directions: [{ id: "d1", text: "Tool-using agents", origin: "manual" }],
      }),
    ];
    const thirdCatalog = (third.plugin as any).libraryCatalog;
    (third.plugin as any).libraryProposal = {
      schemaVersion: 6,
      revision: 1,
      proposalId: "p-1",
      scopeFingerprint: thirdCatalog.scopeFingerprint,
      identificationFingerprint: thirdCatalog.identificationFingerprint,
      catalogInputPapers: [],
      accountedPaperKeys: [],
      topics: [],
    };
    (third.plugin as any).buildFullTextKnowledgeBaseStore = () => ({
      loadManifest: async () => ({
        schemaVersion: 1,
        revision: 1,
        scopeFingerprint: thirdCatalog.scopeFingerprint,
        identificationFingerprint: thirdCatalog.identificationFingerprint,
        modelId: "local",
        dimension: 384,
        updatedAt: "2026-09-01T00:00:00.000Z",
        papers: {},
      }),
    });
    const res = await third.plugin.generatePersonalLibraryDirections(vi.fn(), undefined, {
      scope: "new-papers",
    });
    expect(res).toEqual({ outcome: "nothing-new" });
    expect(third.progress.setComplete).not.toHaveBeenCalled();

    // 4. nothing-new branch while another operation is active -> must not call progress.setComplete
    const otherThird = third.plugin.operations.begin("daily-run", "Daily run");
    try {
      const resBusy = await third.plugin.generatePersonalLibraryDirections(undefined, undefined, {
        scope: "new-papers",
      });
      expect(resBusy).toEqual({ outcome: "nothing-new" });
      expect(third.progress.setComplete).not.toHaveBeenCalled();
    } finally {
      otherThird.finish();
    }

    // 5. nothing-new branch when sole active operation without caller onProgress -> DOES call progress.setComplete
    const resOwned = await third.plugin.generatePersonalLibraryDirections(undefined, undefined, {
      scope: "new-papers",
    });
    expect(resOwned).toEqual({ outcome: "nothing-new" });
    expect(third.progress.setComplete).toHaveBeenCalledWith(
      "No new library papers to add to the direction suggestions",
    );
  });

  it("rescans before indexing when the unchanged folder still has metadata-fetch-failed catalog entries", async () => {
    const storageFiles = new Map<string, string>();
    const storage: StorageAdapter = {
      normalizePath: (path) => path.replace(/\\/g, "/"),
      exists: async (path) => storageFiles.has(path),
      readText: async (path) => {
        const value = storageFiles.get(path);
        if (value === undefined) throw new Error(`missing ${path}`);
        return value;
      },
      writeText: async (path, content) => { storageFiles.set(path, content); },
      writeTextAtomic: async (path, content) => { storageFiles.set(path, content); },
      mkdir: async () => {},
      rename: async (from, to) => {
        storageFiles.set(to, storageFiles.get(from)!);
        storageFiles.delete(from);
      },
      remove: async (path) => { storageFiles.delete(path); },
    };
    const settings = structuredClone(DEFAULT_SETTINGS);
    const connection = createLibraryConnection("/private/library", "1:2");
    const scopeFingerprint = createPersonalLibraryScopeFingerprint({
      rootIdentity: connection.rootIdentity,
      eligibleExtensions: connection.eligibleExtensions,
    });
    const identificationFingerprint = createPersonalLibraryIdentificationFingerprint(
      connection.eligibleExtensions,
    );
    const entries = [{ path: "2601.00001.pdf", size: 100, mtimeMs: 12, type: "file" as const }];
    const fetchMetadataByIds = vi.fn()
      .mockRejectedValueOnce(new Error("arXiv temporarily unavailable"))
      .mockResolvedValueOnce(new Map([
        ["2601.00001", {
          title: "Recovered Paper",
          authorNames: ["A. Author"],
          abstract: "Abstract of recovered paper.",
          published: "2026-08-01T00:00:00Z",
          updated: "2026-08-02T00:00:00Z",
          primaryCategory: "cs.AI",
          categories: ["cs.AI"],
        }],
      ]));
    const source = {
      canonicalRoot: connection.selectedRoot,
      rootIdentity: connection.rootIdentity,
      inventory: vi.fn(async () => ({ entries: [...entries], truncated: false })),
      readBinary: vi.fn(async () => new TextEncoder().encode("readable pdf").buffer),
    };
    let manifest = {
      schemaVersion: 1 as const,
      revision: 0,
      scopeFingerprint,
      identificationFingerprint,
      modelId: "",
      dimension: 0,
      updatedAt: "2026-09-01T00:00:00.000Z",
      papers: {},
    };
    const kbStore = {
      loadManifest: vi.fn(async () => structuredClone(manifest)),
      replaceManifest: vi.fn(async (next: typeof manifest) => {
        manifest = { ...structuredClone(next), revision: manifest.revision + 1 };
        return structuredClone(manifest);
      }),
      loadPaper: vi.fn(async () => null),
      savePaper: vi.fn(async () => undefined),
      removePaper: vi.fn(async () => undefined),
      removeAll: vi.fn(async () => undefined),
      paths: {
        directory: "legacy",
        manifest: { directory: "legacy", documentPath: "legacy/manifest.json", backupPath: "legacy/manifest.json.backup" },
        papersDirectory: "legacy/papers",
      },
    };
    const embeddingModel = {
      modelId: "fixture-model",
      dimension: 2,
      prefixPolicy: "none" as const,
      embed: vi.fn(async (texts: string[]) => texts.map(() => new Float32Array([0.5, 0.5]))),
    };
    const plugin = Object.create(ArxivDailyPlugin.prototype) as ArxivDailyPlugin;
    const internals = plugin as unknown as Record<string, any>;
    Object.assign(plugin, {
      settings,
      logger: { debug: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn(), setSensitiveValues: vi.fn() },
      host: { storage, http: {}, markupParser: {} },
      progress: {
        setTask: vi.fn(), setComplete: vi.fn(), setError: vi.fn(), setIdle: vi.fn(), setDisabled: vi.fn(),
      },
      operations: new OperationRegistry(),
      libraryIndexStatus: new LibraryIndexStatusStore(),
      libraryConnection: connection,
      librarySource: source,
      libraryIndexedPapers: [],
      libraryConnectionRevision: 0,
      libraryOutputRevision: 0,
      librarySelectionRevision: 0,
      libraryMutationQueue: Promise.resolve(),
      buildArxivFetcher: vi.fn(() => ({ fetchMetadataByIds })),
    });
    internals.buildFullTextKnowledgeBaseStore = vi.fn(() => kbStore);
    internals.buildEmbeddingModel = vi.fn(() => embeddingModel);
    internals.expectedEmbeddingModelIdentity = vi.fn(() => ({
      modelId: embeddingModel.modelId,
      dimension: embeddingModel.dimension,
    }));
    internals.buildFullTextExtractor = vi.fn(() => ({
      provenance: { id: "fixture-extractor", version: "1" },
      extractPdfText: async () => ({
        pages: ["Recovered Paper\nAbstract\n" + "Readable scientific paper content. ".repeat(30)],
      }),
    }));

    // Run 1: arXiv fails -> file is recorded as metadata-fetch-failed.
    await plugin.indexPersonalLibraryFullText();
    expect(fetchMetadataByIds).toHaveBeenCalledTimes(1);
    expect(plugin.getLastFullTextIndexLibraryContext()).toMatchObject({
      readyPapers: 0,
      metadataFetchFailures: 1,
    });

    // Run 2: folder entries are completely unchanged, yet the metadata-fetch-failed
    // entry triggers a pre-index rescan and recovers arXiv metadata.
    await plugin.indexPersonalLibraryFullText();
    expect(fetchMetadataByIds).toHaveBeenCalledTimes(2);
    expect(plugin.getLastFullTextIndexLibraryContext()).toMatchObject({
      scannedBeforeIndexing: true,
      readyPapers: 1,
      metadataFetchFailures: 0,
    });
    expect(Object.keys(plugin.getPersonalLibraryProfileSnapshot().catalog!.papers)).toEqual([
      "arxiv:2601.00001",
    ]);
  });
});
