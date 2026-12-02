import { describe, it, expect, vi } from "vitest";
import {
  CorruptRunStateError,
  createStorageStateStore,
  deriveStorageStateStorePaths,
  StateStore,
} from "../src/services/state-store";
import type { RunState } from "../src/settings/types";
import type { StorageAdapter } from "../src/core/adapters";
import { DEFAULT_SETTINGS } from "../src/settings/defaults";

function cloneRunState(runState: RunState): RunState {
  return Object.fromEntries(
    Object.entries(runState).map(([date, entry]) => [date, { ...entry }]),
  );
}

function makeStore(initial: RunState = {}) {
  const data: { runState: RunState } = { runState: cloneRunState(initial) };
  const load = vi.fn(async () => ({ runState: cloneRunState(data.runState) }));
  const save = vi.fn(async (d: { runState: RunState }) => {
    data.runState = cloneRunState(d.runState);
  });
  return { store: new StateStore(load, save), data, save };
}

function makeStorage(initialFiles: Record<string, string> = {}) {
  const files: Record<string, string> = { ...initialFiles };
  const dirs = new Set<string>();
  const storage = {
    normalizePath(path: string) {
      return path.replace(/\\/g, "/");
    },
    async readText(path: string) {
      return files[path];
    },
    async writeText(path: string, content: string) {
      files[path] = content;
    },
    async exists(path: string) {
      return path in files || dirs.has(path);
    },
    async mkdir(path: string) {
      dirs.add(path);
    },
    async rename(from: string, to: string) {
      if (to in files || dirs.has(to)) {
        throw new Error("Destination file already exists!");
      }
      files[to] = files[from];
      delete files[from];
    },
    async remove(path: string) {
      delete files[path];
      dirs.delete(path);
    },
  } satisfies StorageAdapter;
  return { files, dirs, storage };
}

describe("StateStore", () => {
  it("get returns pending when no entry", async () => {
    const { store } = makeStore();
    await store.load();
    expect(store.get("2026-05-11").status).toBe("pending");
    expect(store.get("2026-05-11").attempts).toBe(0);
  });

  it("setRunning marks running with bumped attempts", async () => {
    const { store } = makeStore();
    await store.load();
    await store.setRunning("2026-05-11");
    const e = store.get("2026-05-11");
    expect(e.status).toBe("running");
    expect(e.attempts).toBe(1);
  });

  it("setCompleted marks completed and records papers", async () => {
    const { store } = makeStore();
    await store.load();
    await store.setRunning("2026-05-11");
    await store.setCompleted("2026-05-11", 7);
    const e = store.get("2026-05-11");
    expect(e.status).toBe("completed");
    expect(e.papersWritten).toBe(7);
  });

  it("setFailed transient keeps attempts low; permanent after threshold", async () => {
    const { store } = makeStore();
    await store.load();
    for (let i = 0; i < 9; i++) {
      await store.setRunning("d");
      await store.setFailed("d", "transient", "boom");
      expect(store.get("d").status).toBe("failed_transient");
    }
    await store.setRunning("d");
    await store.setFailed("d", "transient", "boom");
    expect(store.get("d").status).toBe("failed_permanent");
  });

  it("setFailed permanent applies immediately", async () => {
    const { store } = makeStore();
    await store.load();
    await store.setRunning("d");
    await store.setFailed("d", "permanent", "bad config");
    expect(store.get("d").status).toBe("failed_permanent");
  });

  it("setPending preserves attempts after a running attempt", async () => {
    const { store } = makeStore();
    await store.load();
    await store.setRunning("d");
    await store.setPending("d", "no papers yet");
    expect(store.get("d")).toMatchObject({
      status: "pending",
      attempts: 1,
      error: "no papers yet",
    });
  });

  it("recovers stale running dates to transient failures so they are retried", async () => {
    const { store } = makeStore({
      "2026-06-13": {
        status: "running",
        lastAttempt: 1,
        attempts: 3,
      },
      "2026-06-14": {
        status: "running",
        lastAttempt: 9_999_999,
        attempts: 1,
      },
    });
    await store.load();

    await expect(store.recoverStaleRunning(3_700_001, 3_600_000))
      .resolves.toEqual(["2026-06-13"]);

    expect(store.get("2026-06-13").status).toBe("failed_transient");
    expect(store.get("2026-06-13").attempts).toBe(3);
    expect(store.isDone("2026-06-13")).toBe(false);
    expect(store.get("2026-06-14").status).toBe("running");
  });

  it("recovers a stale running date permanently once retries are exhausted", async () => {
    const { store } = makeStore({
      "2026-06-13": {
        status: "running",
        lastAttempt: 1,
        attempts: 10,
      },
    });
    await store.load();

    await store.recoverStaleRunning(3_700_001, 3_600_000);

    expect(store.get("2026-06-13").status).toBe("failed_permanent");
    expect(store.get("2026-06-13").error).toMatch(/^retries exhausted after 10 attempts: /);
  });

  it("skipIfOpen skips a date that has no outcome yet and keeps its attempt history", async () => {
    const { store, save } = makeStore({
      waiting: { status: "pending", lastAttempt: 1, attempts: 2, outcome: "awaiting_announcement", error: "not announced" },
      flaky: { status: "failed_transient", lastAttempt: 1, attempts: 3, failureAttempts: 3, error: "offline" },
    });
    await store.load();

    await expect(store.skipIfOpen("waiting", "opted out")).resolves.toBe(true);
    await expect(store.skipIfOpen("flaky", "opted out")).resolves.toBe(true);
    await expect(store.skipIfOpen("fresh", "opted out")).resolves.toBe(true);

    expect(store.get("waiting")).toMatchObject({ status: "skipped", attempts: 2, error: "opted out", outcome: undefined });
    expect(store.get("flaky")).toMatchObject({ status: "skipped", failureAttempts: 3, error: "opted out" });
    expect(store.get("fresh")).toMatchObject({ status: "skipped", error: "opted out" });
    expect(save).toHaveBeenCalledTimes(3);
  });

  it.each(["completed", "failed_permanent", "skipped", "running"] as const)(
    "skipIfOpen leaves a %s date untouched",
    async (status) => {
      const { store, save } = makeStore({
        d: { status, lastAttempt: 1, attempts: 1, papersWritten: 4, error: "kept" },
      });
      await store.load();

      await expect(store.skipIfOpen("d", "opted out")).resolves.toBe(false);

      expect(store.get("d")).toMatchObject({ status, papersWritten: 4, error: "kept" });
      expect(save).not.toHaveBeenCalled();
    },
  );

  it("skipIfOpen decides on the durable state, not on a stale in-memory view", async () => {
    const { store, data } = makeStore();
    await store.load();
    expect(store.get("d").status).toBe("pending");
    data.runState.d = { status: "completed", lastAttempt: 2, attempts: 1, papersWritten: 7 };

    await expect(store.skipIfOpen("d", "opted out")).resolves.toBe(false);

    expect(data.runState.d).toMatchObject({ status: "completed", papersWritten: 7 });
    expect(store.get("d").status).toBe("completed");
  });

  it("recovers one running date at any age when the caller proved no run is alive", async () => {
    const { store, save } = makeStore({
      "2026-06-13": { status: "running", lastAttempt: 5_000, attempts: 3, failureAttempts: 2, outcome: "papers_written" },
      "2026-06-14": { status: "running", lastAttempt: 5_000, attempts: 1 },
    });
    await store.load();

    await expect(store.recoverRunningDate("2026-06-13", 6_000, 0)).resolves.toBe(true);

    expect(store.get("2026-06-13")).toMatchObject({
      status: "failed_transient",
      attempts: 3,
      failureAttempts: 3,
      lastAttempt: 5_000,
      outcome: undefined,
    });
    expect(store.get("2026-06-13").error).toMatch(/^recovered stale running state/);
    expect(store.get("2026-06-14").status).toBe("running");
    expect(save).toHaveBeenCalledTimes(1);
  });

  it("recovers a lock-proven leftover even when its timestamp is ahead of the caller's clock", async () => {
    const { store } = makeStore({ d: { status: "running", lastAttempt: 9_000, attempts: 1 } });
    await store.load();

    await expect(store.recoverRunningDate("d", 1_000, 0)).resolves.toBe(true);
    expect(store.get("d").status).toBe("failed_transient");
  });

  it("only recovers a running date that is old enough when the caller cannot prove no run is alive", async () => {
    const { store, save } = makeStore({ d: { status: "running", lastAttempt: 1_000, attempts: 1 } });
    await store.load();

    await expect(store.recoverRunningDate("d", 1_000 + 3_599_999, 3_600_000)).resolves.toBe(false);
    expect(store.get("d").status).toBe("running");
    expect(save).not.toHaveBeenCalled();

    await expect(store.recoverRunningDate("d", 1_000 + 3_600_000, 3_600_000)).resolves.toBe(true);
    expect(store.get("d").status).toBe("failed_transient");
  });

  it("ignores dates that are not running when recovering a single date", async () => {
    const { store, save } = makeStore({
      done: { status: "completed", lastAttempt: 1, attempts: 1, papersWritten: 2 },
      failed: { status: "failed_transient", lastAttempt: 1, attempts: 1, error: "x" },
    });
    await store.load();

    for (const date of ["done", "failed", "unknown"]) {
      await expect(store.recoverRunningDate(date, 10_000, 0)).resolves.toBe(false);
    }
    expect(store.get("done").status).toBe("completed");
    expect(store.get("failed").error).toBe("x");
    expect(save).not.toHaveBeenCalled();
  });

  it("recovers a running date permanently once its retries are exhausted", async () => {
    const { store } = makeStore({ d: { status: "running", lastAttempt: 1, attempts: 10, failureAttempts: 9 } });
    await store.load();

    await store.recoverRunningDate("d", 2, 0);

    expect(store.get("d").status).toBe("failed_permanent");
    expect(store.get("d").error).toMatch(/^retries exhausted after 10 attempts: recovered stale running state/);
  });

  it("isDone returns true for completed and failed_permanent", async () => {
    const { store } = makeStore();
    await store.load();
    await store.setRunning("a");
    await store.setCompleted("a", 1);
    expect(store.isDone("a")).toBe(true);
    await store.setFailed("b", "permanent", "x");
    expect(store.isDone("b")).toBe(true);
    expect(store.isDone("c")).toBe(false);
  });

  it("persists via save callback on each mutation", async () => {
    const { store, save } = makeStore();
    await store.load();
    await store.setRunning("d");
    await store.setCompleted("d", 3);
    expect(save).toHaveBeenCalledTimes(2);
  });

  it("does not publish a mutation candidate before save succeeds", async () => {
    const data: { runState: RunState } = { runState: {} };
    let visibleDuringSave: RunState | undefined;
    let store!: StateStore;
    const save = vi.fn(async (candidate: { runState: RunState }) => {
      visibleDuringSave = store.snapshot();
      data.runState = cloneRunState(candidate.runState);
    });
    store = new StateStore(
      async () => ({ runState: cloneRunState(data.runState) }),
      save,
    );
    await store.load();

    await store.setRunning("2026-06-24");

    expect(visibleDuringSave).toEqual({});
    expect(store.get("2026-06-24").status).toBe("running");
  });

  it("publishes durable readback and rethrows when save fails before commit", async () => {
    const commitFailure = new Error("disk full");
    const durable: { runState: RunState } = {
      runState: {
        old: { status: "completed", lastAttempt: 1, attempts: 1, papersWritten: 2 },
      },
    };
    const store = new StateStore(
      async () => ({ runState: cloneRunState(durable.runState) }),
      async () => {
        throw commitFailure;
      },
    );
    await store.load();

    await expect(store.setRunning("new")).rejects.toBe(commitFailure);

    expect(store.snapshot()).toEqual(durable.runState);
  });

  it("keeps pre-mutation state when a failed save readback only partially matches the candidate", async () => {
    const commitFailure = new Error("fsync failed");
    const targetDate = "2026-06-24";
    const preMutationDurable: RunState = {
      unrelated: {
        status: "skipped",
        lastAttempt: 2,
        attempts: 0,
        error: "operator",
      },
    };
    const durable: { runState: RunState } = {
      runState: cloneRunState(preMutationDurable),
    };
    const store = new StateStore(
      async () => ({ runState: cloneRunState(durable.runState) }),
      async ({ runState }) => {
        durable.runState = cloneRunState(runState);
        durable.runState.unrelated = {
          ...durable.runState.unrelated,
          lastAttempt: 3,
        };
        throw commitFailure;
      },
    );
    await store.load();

    await expect(store.setCompleted(targetDate, 4)).rejects.toBe(commitFailure);

    expect(durable.runState[targetDate]?.status).toBe("completed");
    expect(store.snapshot()).toEqual(preMutationDurable);
    expect(store.get(targetDate).status).toBe("pending");
  });

  it("keeps pre-mutation state when confirmation readback only partially matches the candidate", async () => {
    const targetDate = "2026-06-24";
    const preMutationDurable: RunState = {
      unrelated: {
        status: "skipped",
        lastAttempt: 2,
        attempts: 0,
        error: "operator",
      },
    };
    const durable: { runState: RunState } = {
      runState: cloneRunState(preMutationDurable),
    };
    const store = new StateStore(
      async () => ({ runState: cloneRunState(durable.runState) }),
      async ({ runState }) => {
        durable.runState = cloneRunState(runState);
        durable.runState.unrelated = {
          ...durable.runState.unrelated,
          lastAttempt: 3,
        };
      },
    );
    await store.load();

    await expect(store.setCompleted(targetDate, 4)).rejects.toThrow(
      "run-state persistence confirmation mismatch",
    );

    expect(durable.runState[targetDate]?.status).toBe("completed");
    expect(store.snapshot()).toEqual(preMutationDurable);
    expect(store.get(targetDate).status).toBe("pending");
  });

  it("restores the freshly loaded pre-mutation snapshot when save and readback both fail", async () => {
    const commitFailure = new Error("disk full");
    const readbackFailure = new Error("disk unavailable");
    const staleMemory: RunState = {
      old: { status: "completed", lastAttempt: 1, attempts: 1, papersWritten: 2 },
    };
    const preMutationDurable: RunState = {
      latest: { status: "skipped", lastAttempt: 2, attempts: 0, error: "operator" },
    };
    const load = vi
      .fn<() => Promise<{ runState: RunState }>>()
      .mockResolvedValueOnce({ runState: cloneRunState(staleMemory) })
      .mockResolvedValueOnce({ runState: cloneRunState(preMutationDurable) })
      .mockRejectedValueOnce(readbackFailure);
    const store = new StateStore(load, async () => {
      throw commitFailure;
    });
    await store.load();

    await expect(store.setRunning("new")).rejects.toBe(commitFailure);

    expect(store.snapshot()).toEqual(preMutationDurable);
  });

  it("accepts a save error when readback confirms the intended candidate", async () => {
    const durable: { runState: RunState } = { runState: {} };
    const store = new StateStore(
      async () => ({ runState: cloneRunState(durable.runState) }),
      async (candidate) => {
        durable.runState = cloneRunState(candidate.runState);
        throw new Error("rename reported failure after durable write");
      },
    );
    await store.load();

    await expect(store.setCompleted("2026-06-24", 4)).resolves.toBeUndefined();

    expect(store.get("2026-06-24")).toMatchObject({
      status: "completed",
      papersWritten: 4,
    });
  });

  it("keeps the mutation queue usable after a rejected save", async () => {
    const durable: { runState: RunState } = { runState: {} };
    let failNextSave = true;
    const store = new StateStore(
      async () => ({ runState: cloneRunState(durable.runState) }),
      async (candidate) => {
        if (failNextSave) {
          failNextSave = false;
          throw new Error("temporary disk failure");
        }
        durable.runState = cloneRunState(candidate.runState);
      },
    );
    await store.load();

    await expect(store.setRunning("2026-06-24")).rejects.toThrow(
      "temporary disk failure",
    );
    expect(store.get("2026-06-24").status).toBe("pending");

    await expect(store.setRunning("2026-06-24")).resolves.toBeUndefined();
    expect(store.get("2026-06-24")).toMatchObject({
      status: "running",
      attempts: 1,
    });
  });

  const failedMutationCases: Array<{
    name: string;
    initial: RunState;
    mutate: (store: StateStore) => Promise<unknown>;
  }> = [
    {
      name: "setSkipped",
      initial: {},
      mutate: (store) => store.setSkipped("d", "skip"),
    },
    { name: "setRunning", initial: {}, mutate: (store) => store.setRunning("d") },
    {
      name: "setCompleted",
      initial: {},
      mutate: (store) => store.setCompleted("d", 2),
    },
    {
      name: "setPending",
      initial: {},
      mutate: (store) => store.setPending("d", "later"),
    },
    {
      name: "setFailed",
      initial: {},
      mutate: (store) => store.setFailed("d", "transient", "network"),
    },
    {
      name: "clearDate",
      initial: { d: { status: "running", lastAttempt: 1, attempts: 1 } },
      mutate: (store) => store.clearDate("d"),
    },
    {
      name: "clearAll",
      initial: { d: { status: "running", lastAttempt: 1, attempts: 1 } },
      mutate: (store) => store.clearAll(),
    },
    {
      name: "replaceAll",
      initial: { d: { status: "running", lastAttempt: 1, attempts: 1 } },
      mutate: (store) =>
        store.replaceAll({
          replacement: { status: "completed", lastAttempt: 2, attempts: 1 },
        }),
    },
    {
      name: "recoverStaleRunning",
      initial: { d: { status: "running", lastAttempt: 1, attempts: 1 } },
      mutate: (store) => store.recoverStaleRunning(100, 10),
    },
    {
      name: "recoverRunningDate",
      initial: { d: { status: "running", lastAttempt: 1, attempts: 1 } },
      mutate: (store) => store.recoverRunningDate("d", 100, 0),
    },
  ];

  it.each(failedMutationCases)(
    "$name publishes durable state rather than a failed candidate",
    async ({ initial, mutate }) => {
      const durable = { runState: cloneRunState(initial) };
      const store = new StateStore(
        async () => ({ runState: cloneRunState(durable.runState) }),
        async () => {
          throw new Error("save failed");
        },
      );
      await store.load();

      await expect(mutate(store)).rejects.toThrow("save failed");

      expect(store.snapshot()).toEqual(initial);
    },
  );

  it("serializes load publication behind an earlier load and before a later mutation", async () => {
    const durable: { runState: RunState } = {
      runState: {
        old: { status: "completed", lastAttempt: 1, attempts: 1, papersWritten: 1 },
      },
    };
    let releaseFirstLoad!: () => void;
    const firstLoadCanFinish = new Promise<void>((resolve) => {
      releaseFirstLoad = resolve;
    });
    let loadCalls = 0;
    const store = new StateStore(
      async () => {
        loadCalls += 1;
        const snapshot = cloneRunState(durable.runState);
        if (loadCalls === 1) await firstLoadCanFinish;
        return { runState: snapshot };
      },
      async ({ runState }) => {
        durable.runState = cloneRunState(runState);
      },
    );

    const staleLoad = store.load();
    const laterMutation = store.setRunning("new");
    await new Promise((resolve) => setTimeout(resolve, 0));
    releaseFirstLoad();
    await Promise.all([staleLoad, laterMutation]);

    expect(store.get("old").status).toBe("completed");
    expect(store.get("new")).toMatchObject({ status: "running", attempts: 1 });
  });

  it("snapshot returns a copy of current state", async () => {
    const { store } = makeStore();
    await store.load();
    await store.setRunning("a");
    const snap = store.snapshot();
    expect(snap.a.status).toBe("running");
    snap.a.status = "completed";
    expect(store.get("a").status).toBe("running");
  });

  it("clearDate removes one entry", async () => {
    const { store } = makeStore();
    await store.load();
    await store.setRunning("a");
    await store.setRunning("b");
    await store.clearDate("a");
    expect(store.get("a").status).toBe("pending");
    expect(store.get("b").status).toBe("running");
  });

  it("clearAll removes every entry", async () => {
    const { store } = makeStore();
    await store.load();
    await store.setRunning("a");
    await store.setRunning("b");
    await store.clearAll();
    expect(store.snapshot()).toEqual({});
  });

  it("replaceAll swaps state with a copy", async () => {
    const { store } = makeStore();
    await store.load();
    const next: RunState = {
      "2026-06-13": {
        status: "completed",
        lastAttempt: 1,
        attempts: 1,
        papersWritten: 2,
      },
    };
    await store.replaceAll(next);
    next["2026-06-13"].status = "running";
    expect(store.get("2026-06-13").status).toBe("completed");
  });

  it("failedDates returns sorted failed entries only", async () => {
    const { store } = makeStore();
    await store.load();
    await store.setRunning("2026-05-12");
    await store.setFailed("2026-05-12", "transient", "x");
    await store.setRunning("2026-05-11");
    await store.setCompleted("2026-05-11", 1);
    await store.setRunning("2026-05-10");
    await store.setFailed("2026-05-10", "permanent", "x");
    expect(store.failedDates()).toEqual(["2026-05-10", "2026-05-12"]);
  });

  it("derives storage run state path next to the paper index", () => {
    expect(
      deriveStorageStateStorePaths(
        DEFAULT_SETTINGS.output,
        (path) => path.replace(/\\/g, "/"),
      ),
    ).toEqual({
      indexDir: "arxiv-daily/.index",
      runStatePath: "arxiv-daily/.index/run-state.json",
      runHistoryPath: "arxiv-daily/.index/run-history.jsonl",
    });
  });

  it("persists run state through storage", async () => {
    const { files, dirs, storage } = makeStorage();
    const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output);

    await store.load();
    await store.setRunning("2026-06-13");
    await store.setCompleted("2026-06-13", 2);

    expect(dirs.has("arxiv-daily")).toBe(true);
    expect(dirs.has("arxiv-daily/.index")).toBe(true);
    const saved = JSON.parse(files["arxiv-daily/.index/run-state.json"]);
    expect(saved.schemaVersion).toBe(1);
    expect(saved.runState["2026-06-13"].status).toBe("completed");

    const reloaded = createStorageStateStore(storage, DEFAULT_SETTINGS.output);
    await reloaded.load();
    expect(reloaded.get("2026-06-13").papersWritten).toBe(2);
  });

  it("serializes concurrent storage mutations from separate stores targeting the same path", async () => {
    const { files, storage } = makeStorage({
      "arxiv-daily/.index/run-state.json": JSON.stringify({
        schemaVersion: 1,
        runState: {},
      }),
    });
    const delayedStorage = {
      ...storage,
      async readText(path: string) {
        const content = await storage.readText(path);
        await new Promise((resolve) => setTimeout(resolve, 0));
        return content;
      },
    } satisfies StorageAdapter;
    const storeA = createStorageStateStore(delayedStorage, DEFAULT_SETTINGS.output);
    const storeB = createStorageStateStore(delayedStorage, DEFAULT_SETTINGS.output);

    await Promise.all([
      storeA.setRunning("2026-06-13"),
      storeB.setSkipped("2026-06-14", "user skipped"),
    ]);

    const saved = JSON.parse(files["arxiv-daily/.index/run-state.json"]);
    expect(saved.runState["2026-06-13"].status).toBe("running");
    expect(saved.runState["2026-06-14"].status).toBe("skipped");
  });

  it("rejects mutations when the authoritative primary is corrupt instead of using backup state", async () => {
    const logger = { warn: vi.fn() };
    const { files, storage } = makeStorage({
      "arxiv-daily/.index/run-state.json": "{not-json",
      "arxiv-daily/.index/run-state.json.bak": JSON.stringify({
        runState: {
          backup: { status: "completed", lastAttempt: 1, attempts: 1 },
        },
      }),
    });
    const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, logger);

    await expect(store.setRunning("new")).rejects.toThrow();

    expect(files["arxiv-daily/.index/run-state.json"]).toBe("{not-json");
    expect(store.get("new").status).toBe("pending");
  });

  it("rejects mutations when the authoritative primary omits runState", async () => {
    const { files, storage } = makeStorage({
      "arxiv-daily/.index/run-state.json": JSON.stringify({ schemaVersion: 1 }),
    });
    const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, {
      warn: vi.fn(),
    });

    await expect(store.setRunning("new")).rejects.toThrow("invalid run-state root");

    expect(JSON.parse(files["arxiv-daily/.index/run-state.json"])).toEqual({
      schemaVersion: 1,
    });
  });

  it("rejects mutations against an explicitly unsupported run-state schema", async () => {
    const original = {
      schemaVersion: 2,
      runState: {
        future: { status: "completed", lastAttempt: 1, attempts: 1 },
      },
    };
    const { files, storage } = makeStorage({
      "arxiv-daily/.index/run-state.json": JSON.stringify(original),
    });
    const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, {
      warn: vi.fn(),
    });

    await expect(store.setRunning("new")).rejects.toThrow(
      "unsupported run-state schema version: 2",
    );

    expect(JSON.parse(files["arxiv-daily/.index/run-state.json"])).toEqual(
      original,
    );
    expect(store.get("new").status).toBe("pending");
  });

  it("rejects mutations when the authoritative primary has schema-invalid entries", async () => {
    const { files, storage } = makeStorage({
      "arxiv-daily/.index/run-state.json": JSON.stringify({
        runState: {
          invalid: { status: "running", lastAttempt: 1, attempts: "one" },
        },
      }),
    });
    const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, {
      warn: vi.fn(),
    });

    await expect(store.setRunning("new")).rejects.toThrow("invalid run-state entry");

    const saved = JSON.parse(files["arxiv-daily/.index/run-state.json"]);
    expect(saved.runState.invalid.attempts).toBe("one");
  });

  it.each([
    ["error", "42"],
    ["papersWritten", "1e400"],
  ] as const)(
    "rejects authoritative entries when optional %s has an invalid value",
    async (field, serializedValue) => {
      const original = `{"schemaVersion":1,"runState":{"invalid":{"status":"completed","lastAttempt":1,"attempts":1,"${field}":${serializedValue}}}}`;
      const { files, storage } = makeStorage({
        "arxiv-daily/.index/run-state.json": original,
      });
      const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, {
        warn: vi.fn(),
      });

      await expect(store.clearAll()).rejects.toThrow("invalid run-state entry");

      expect(files["arxiv-daily/.index/run-state.json"]).toBe(original);
      expect(store.snapshot()).toEqual({});
    },
  );

  it("rejects mutations when the authoritative primary is unreadable", async () => {
    const logger = { warn: vi.fn() };
    const { files, storage } = makeStorage({
      "arxiv-daily/.index/run-state.json": JSON.stringify({ runState: {} }),
      "arxiv-daily/.index/run-state.json.bak": JSON.stringify({ runState: {} }),
    });
    const unreadableStorage = {
      ...storage,
      async readText(path: string) {
        if (path === "arxiv-daily/.index/run-state.json") {
          throw new Error("permission denied");
        }
        return storage.readText(path);
      },
    } satisfies StorageAdapter;
    const store = createStorageStateStore(
      unreadableStorage,
      DEFAULT_SETTINGS.output,
      logger,
    );

    await expect(store.clearAll()).rejects.toThrow("permission denied");

    expect(files["arxiv-daily/.index/run-state.json"]).toBeDefined();
    expect(store.snapshot()).toEqual({});
  });

  it("does not falsely confirm an empty clearAll candidate through corrupt fallback state", async () => {
    const initial = JSON.stringify({
      runState: {
        old: { status: "completed", lastAttempt: 1, attempts: 1 },
      },
    });
    const { files, storage } = makeStorage({
      "arxiv-daily/.index/run-state.json": initial,
    });
    const corruptingStorage = {
      ...storage,
      async rename(from: string, to: string) {
        if (
          from.startsWith("arxiv-daily/.index/run-state.json.tmp-") &&
          to === "arxiv-daily/.index/run-state.json"
        ) {
          files[to] = "{corrupt-after-write";
          delete files[from];
          delete files["arxiv-daily/.index/run-state.json.bak"];
          throw new Error("rename confirmation failed");
        }
        await storage.rename(from, to);
      },
    } satisfies StorageAdapter;
    const store = createStorageStateStore(
      corruptingStorage,
      DEFAULT_SETTINGS.output,
      { warn: vi.fn() },
    );
    await store.load();

    await expect(store.clearAll()).rejects.toThrow("rename confirmation failed");

    expect(store.get("old").status).toBe("completed");
    expect(files["arxiv-daily/.index/run-state.json"]).toBe("{corrupt-after-write");
  });

  it("fails closed on an unsupported primary schema instead of loading a valid backup", async () => {
    const logger = { warn: vi.fn() };
    const { storage } = makeStorage({
      "arxiv-daily/.index/run-state.json": JSON.stringify({
        schemaVersion: 2,
        runState: {
          future: {
            status: "completed",
            lastAttempt: 2,
            attempts: 1,
            papersWritten: 3,
          },
        },
      }),
      "arxiv-daily/.index/run-state.json.bak": JSON.stringify({
        schemaVersion: 1,
        runState: {
          backup: {
            status: "completed",
            lastAttempt: 1,
            attempts: 1,
            papersWritten: 2,
          },
        },
      }),
    });
    const store = createStorageStateStore(
      storage,
      DEFAULT_SETTINGS.output,
      logger,
    );

    await expect(store.load()).rejects.toThrow(
      "unsupported run-state schema version: 2",
    );

    expect(store.snapshot()).toEqual({});
    expect(store.get("future").status).toBe("pending");
    expect(store.get("backup").status).toBe("pending");
    expect(logger.warn).not.toHaveBeenCalled();
  });

  it("loads a schema-less legacy run-state document", async () => {
    const { storage } = makeStorage({
      "arxiv-daily/.index/run-state.json": JSON.stringify({
        runState: {
          legacy: {
            status: "completed",
            lastAttempt: 1,
            attempts: 1,
            papersWritten: 2,
          },
        },
      }),
    });
    const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output);

    await expect(store.load()).resolves.toBeUndefined();

    expect(store.get("legacy")).toMatchObject({
      status: "completed",
      papersWritten: 2,
    });
  });

  it.each([
    ["schema 1", '"schemaVersion":1,', "error", "42"],
    ["schema 1", '"schemaVersion":1,', "outcome", '"unknown"'],
    ["schema 1", '"schemaVersion":1,', "failureAttempts", "-1"],
    ["schema 1", '"schemaVersion":1,', "failureAttempts", "1.5"],
    ["schema 1", '"schemaVersion":1,', "papersWritten", "1e400"],
    ["schema-less legacy", "", "error", "42"],
    ["schema-less legacy", "", "papersWritten", "1e400"],
  ] as const)(
    "fails closed when ordinary load sees invalid optional %s %s",
    async (_documentKind, schemaPrefix, field, serializedValue) => {
      const original = `{${schemaPrefix}"runState":{"invalid":{"status":"completed","lastAttempt":1,"attempts":1,"${field}":${serializedValue}}}}`;
      const { storage } = makeStorage({
        "arxiv-daily/.index/run-state.json": original,
      });
      const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, {
        warn: vi.fn(),
      });

      await expect(store.load()).rejects.toThrow("invalid run-state entry");

      expect(store.snapshot()).toEqual({});
      expect(store.get("invalid").status).toBe("pending");
    },
  );

  describe("rerunOf marker", () => {
    const origin = { status: "completed", lastAttempt: 1, attempts: 2, papersWritten: 5, outcome: "papers_written" };
    const storeWith = (rerunOf: unknown) => {
      const { storage } = makeStorage({
        "arxiv-daily/.index/run-state.json": JSON.stringify({
          schemaVersion: 1,
          runState: { d: { status: "running", lastAttempt: 9, attempts: 1, failureAttempts: 0, rerunOf } },
        }),
      });
      return createStorageStateStore(storage, DEFAULT_SETTINGS.output, { warn: vi.fn() });
    };

    it("loads a valid marker and keeps it through a save", async () => {
      const store = storeWith({ ...origin, unknownFutureField: true });
      await store.load();

      expect(store.get("d").rerunOf).toEqual({ ...origin, error: undefined });
      expect(await store.restoreRerunOrigin("d")).toBe(true);
      expect(store.get("d")).toEqual({ ...origin, error: undefined });
    });

    it.each([
      ["not an object", "42"],
      ["an array", "[]"],
      ["a non-completed status", JSON.stringify({ ...origin, status: "running" })],
      ["a missing attempts count", JSON.stringify({ status: "completed", lastAttempt: 1 })],
      ["an invalid outcome", JSON.stringify({ ...origin, outcome: "unknown" })],
      ["a nested marker", JSON.stringify({ ...origin, rerunOf: origin })],
    ])("rejects a marker that is %s", async (_label, serialized) => {
      const store = storeWith(JSON.parse(serialized));

      await expect(store.load()).rejects.toThrow("invalid run-state entry");
      expect(store.get("d").status).toBe("pending");
    });

    it("drops the marker when the rerun completes", async () => {
      const store = storeWith(origin);
      await store.load();
      await store.setCompleted("d", 3, "papers_written");

      expect(store.get("d").rerunOf).toBeUndefined();
      expect(store.get("d")).toMatchObject({ status: "completed", papersWritten: 3 });
    });

    it("beginDeletedReportRerun writes one running entry carrying the completed one", async () => {
      const { store, data } = makeStore({ d: { ...origin } } as never);
      await store.load();

      expect(await store.beginDeletedReportRerun("d")).toBe(true);
      expect(data.runState.d).toMatchObject({ status: "running", attempts: 1, rerunOf: origin });
      expect(data.runState.d?.papersWritten).toBeUndefined();

      const pending = makeStore({ p: { status: "pending", lastAttempt: 1, attempts: 1 } });
      await pending.store.load();
      expect(await pending.store.beginDeletedReportRerun("p")).toBe(false);
      expect(pending.data.runState.p?.status).toBe("pending");
    });

    it("restores a running marker only once it is old enough", async () => {
      const store = storeWith(origin);
      await store.load();

      expect(await store.restoreRerunOrigin("d", 10, 100)).toBe(false);
      expect(store.get("d").status).toBe("running");
      expect(await store.restoreRerunOrigin("d", 1_000, 100)).toBe(true);
      expect(store.get("d").status).toBe("completed");
    });

    it("startup stale-running recovery restores the completed entry", async () => {
      const store = storeWith(origin);
      await store.load();

      expect(await store.recoverStaleRunning(10_000_000, 1000)).toEqual(["d"]);
      expect(store.get("d")).toMatchObject({ status: "completed", papersWritten: 5 });
    });
  });

  it("falls back to the backup file when run-state.json is corrupt", async () => {
    const { storage } = makeStorage({
      "arxiv-daily/.index/run-state.json": "{not-json",
      "arxiv-daily/.index/run-state.json.bak": JSON.stringify({
        runState: {
          "2026-06-13": {
            status: "completed",
            lastAttempt: 1,
            attempts: 1,
            papersWritten: 2,
          },
        },
      }),
    });
    const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output);

    await expect(store.load()).resolves.toBeUndefined();

    expect(store.get("2026-06-13").status).toBe("completed");
    expect(store.get("2026-06-13").papersWritten).toBe(2);
  });

  it("falls back to backup when the primary run-state file is missing", async () => {
    const { storage } = makeStorage({
      "arxiv-daily/.index/run-state.json.bak": JSON.stringify({
        runState: {
          "2026-06-13": {
            status: "completed",
            lastAttempt: 1,
            attempts: 1,
            papersWritten: 2,
          },
        },
      }),
    });
    const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output);

    await store.load();

    expect(store.get("2026-06-13").status).toBe("completed");
    expect(store.get("2026-06-13").papersWritten).toBe(2);
  });

  it("keeps backup entries when a mutation follows a crash that left only the backup", async () => {
    const { files, storage } = makeStorage({
      "arxiv-daily/.index/run-state.json.bak": JSON.stringify({
        schemaVersion: 1,
        runState: {
          "2026-06-12": { status: "failed_permanent", lastAttempt: 1, attempts: 3, failureAttempts: 3, error: "x" },
          "2026-06-13": { status: "completed", lastAttempt: 1, attempts: 1, papersWritten: 2 },
        },
      }),
    });
    const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output);
    await store.load();

    await store.setRunning("2026-06-14");

    const saved = JSON.parse(files["arxiv-daily/.index/run-state.json"]);
    expect(Object.keys(saved.runState).sort()).toEqual(["2026-06-12", "2026-06-13", "2026-06-14"]);
    expect(saved.runState["2026-06-12"].status).toBe("failed_permanent");
    expect(store.get("2026-06-13").papersWritten).toBe(2);
  });

  it("rejects a mutation when the primary is missing and the backup is not strictly valid", async () => {
    const { files, storage } = makeStorage({
      "arxiv-daily/.index/run-state.json.bak": "{not-json",
    });
    const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, { warn: vi.fn() });

    await expect(store.setRunning("2026-06-14")).rejects.toThrow();

    expect(files["arxiv-daily/.index/run-state.json"]).toBeUndefined();
    expect(files["arxiv-daily/.index/run-state.json.bak"]).toBe("{not-json");
  });

  it("survives a crash after the first rename of the atomic write", async () => {
    const { files, storage } = makeStorage({
      "arxiv-daily/.index/run-state.json": JSON.stringify({
        schemaVersion: 1,
        runState: { old: { status: "completed", lastAttempt: 1, attempts: 1 } },
      }),
    });
    let crash = true;
    const crashing = {
      ...storage,
      async rename(from: string, to: string) {
        if (crash && to === "arxiv-daily/.index/run-state.json") {
          // Simulate a process death: the primary was already moved to .bak.
          throw new Error("process died");
        }
        return storage.rename(from, to);
      },
    } satisfies StorageAdapter;
    const first = createStorageStateStore(crashing, DEFAULT_SETTINGS.output, { warn: vi.fn() });
    await expect(first.setRunning("new")).rejects.toThrow();
    // The in-process rollback is skipped by a real crash: remove the primary again.
    delete files["arxiv-daily/.index/run-state.json"];
    files["arxiv-daily/.index/run-state.json.bak"] = JSON.stringify({
      schemaVersion: 1,
      runState: { old: { status: "completed", lastAttempt: 1, attempts: 1 } },
    });
    crash = false;

    const restarted = createStorageStateStore(storage, DEFAULT_SETTINGS.output, { warn: vi.fn() });
    await restarted.load();
    await restarted.setRunning("new");

    expect(restarted.get("old").status).toBe("completed");
    expect(restarted.get("new").status).toBe("running");
  });

  it("ignores schema-invalid run-state entries with wrong field types", async () => {
    const { storage } = makeStorage({
      "arxiv-daily/.index/run-state.json": JSON.stringify({
        runState: {
          badStatus: { status: "unknown", lastAttempt: 1, attempts: 1 },
          badAttempts: { status: "running", lastAttempt: 1, attempts: "1" },
          good: { status: "pending", lastAttempt: 2, attempts: 3 },
        },
      }),
    });
    const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output);

    await store.load();

    expect(store.snapshot()).toEqual({
      good: { status: "pending", lastAttempt: 2, attempts: 3 },
    });
  });

  it("restores the previous primary file if atomic write fails after backup rename", async () => {
    const { files, storage } = makeStorage({
      "arxiv-daily/.index/run-state.json": JSON.stringify({
        runState: {
          old: { status: "completed", lastAttempt: 1, attempts: 1 },
        },
      }),
    });
    const flakyStorage = {
      ...storage,
      async rename(from: string, to: string) {
        if (from.includes(".tmp-") && to.endsWith("run-state.json")) {
          if (to in files) {
            throw Object.assign(new Error("EEXIST: file already exists"), { code: "EEXIST" });
          }
          throw new Error("crash before tmp promote");
        }
        await storage.rename(from, to);
      },
    } satisfies StorageAdapter;
    const store = createStorageStateStore(flakyStorage, DEFAULT_SETTINGS.output);

    await expect(store.setRunning("new")).rejects.toThrow("crash before tmp promote");

    expect(files["arxiv-daily/.index/run-state.json"]).toBeDefined();
    expect(files["arxiv-daily/.index/run-state.json.bak"]).toBeUndefined();
    const recovered = createStorageStateStore(storage, DEFAULT_SETTINGS.output);
    await recovered.load();
    expect(recovered.get("old").status).toBe("completed");
    expect(recovered.get("new").status).toBe("pending");
  });

  it("falls back to an empty run state when run-state.json and backup are corrupt", async () => {
    const { storage } = makeStorage({
      "arxiv-daily/.index/run-state.json": "{not-json",
      "arxiv-daily/.index/run-state.json.bak": "{also-not-json",
    });
    const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output);

    await expect(store.load()).resolves.toBeUndefined();

    expect(store.snapshot()).toEqual({});
  });

  describe("a damaged run-state file", () => {
    const PRIMARY = "arxiv-daily/.index/run-state.json";
    const CONFLICT = "<<<<<<< HEAD\n{}\n=======\n{}\n>>>>>>> other\n";
    const quarantined = (files: Record<string, string>, prefix = PRIMARY) =>
      Object.keys(files).filter((name) => name.startsWith(`${prefix}.corrupt-`));

    it("names the file and the way out instead of a bare JSON error", async () => {
      const { files, storage } = makeStorage({ [PRIMARY]: CONFLICT });
      const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, { warn: vi.fn() });

      const failure = await store.setRunning("2026-06-13").catch((error: unknown) => error);

      expect(failure).toBeInstanceOf(CorruptRunStateError);
      expect((failure as CorruptRunStateError).path).toBe(PRIMARY);
      expect((failure as Error).message).toContain(PRIMARY);
      expect((failure as Error).message).toContain("Clear arXiv Daily run state");
      expect((failure as Error).message).toContain("not valid JSON");
      expect(files[PRIMARY]).toBe(CONFLICT);
    });

    it("is cleared by clearAll, which keeps the damaged file and starts a new history", async () => {
      const { files, storage } = makeStorage({ [PRIMARY]: CONFLICT });
      const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, { warn: vi.fn() });

      await expect(store.clearAll()).resolves.toBeUndefined();

      expect(JSON.parse(files[PRIMARY]).runState).toEqual({});
      const kept = quarantined(files);
      expect(kept).toHaveLength(1);
      expect(files[kept[0]!]).toBe(CONFLICT);
      await expect(store.setRunning("2026-06-13")).resolves.toBeUndefined();
      expect(JSON.parse(files[PRIMARY]).runState["2026-06-13"].status).toBe("running");
    });

    it("does not bring back the backup's history when it is cleared", async () => {
      const { files, storage } = makeStorage({
        [PRIMARY]: CONFLICT,
        [`${PRIMARY}.bak`]: JSON.stringify({
          runState: { old: { status: "completed", lastAttempt: 1, attempts: 1, papersWritten: 2 } },
        }),
      });
      const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, { warn: vi.fn() });

      await store.clearAll();

      const reloaded = createStorageStateStore(storage, DEFAULT_SETTINGS.output, { warn: vi.fn() });
      await reloaded.load();
      expect(reloaded.snapshot()).toEqual({});
      expect(quarantined(files)).toHaveLength(1);
    });

    it("moves an unusable backup aside when it is all that is left", async () => {
      const { files, storage } = makeStorage({ [`${PRIMARY}.bak`]: "{not-json" });
      const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, { warn: vi.fn() });

      await expect(store.setRunning("d")).rejects.toThrow(`${PRIMARY}.bak`);
      await store.clearAll();

      expect(files[`${PRIMARY}.bak`]).toBeUndefined();
      expect(quarantined(files, `${PRIMARY}.bak`)).toHaveLength(1);
      expect(JSON.parse(files[PRIMARY]).runState).toEqual({});
    });

    it("never overwrites an earlier quarantined copy", async () => {
      vi.useFakeTimers();
      vi.setSystemTime(new Date("2026-10-21T08:00:00.000Z"));
      try {
        const earlier = `${PRIMARY}.corrupt-20261021T080000000Z`;
        const { files, storage } = makeStorage({ [PRIMARY]: CONFLICT, [earlier]: "first" });
        const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, { warn: vi.fn() });

        await store.clearAll();

        expect(files[earlier]).toBe("first");
        expect(files[`${earlier}-1`]).toBe(CONFLICT);
      } finally {
        vi.useRealTimers();
      }
    });

    it("still refuses to clear a run state written by a newer schema", async () => {
      const newer = JSON.stringify({ schemaVersion: 2, runState: { future: { status: "completed", lastAttempt: 1, attempts: 1 } } });
      const { files, storage } = makeStorage({ [PRIMARY]: newer });
      const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, { warn: vi.fn() });

      await expect(store.clearAll()).rejects.toThrow("unsupported run-state schema version: 2");

      expect(files[PRIMARY]).toBe(newer);
      expect(quarantined(files)).toEqual([]);
    });

    it("is not discarded by replaceAll, which only serves the legacy migration", async () => {
      const { files, storage } = makeStorage({ [PRIMARY]: CONFLICT });
      const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, { warn: vi.fn() });

      await expect(store.replaceAll({ d: { status: "completed", lastAttempt: 1, attempts: 1 } }))
        .rejects.toBeInstanceOf(CorruptRunStateError);

      expect(files[PRIMARY]).toBe(CONFLICT);
      expect(quarantined(files)).toEqual([]);
    });

    it("is reported to the host by a lenient load, which otherwise shows an empty history", async () => {
      const { storage } = makeStorage({ [PRIMARY]: CONFLICT });
      const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, { warn: vi.fn() });

      await store.load();

      expect(store.snapshot()).toEqual({});
      expect(store.damage()).toEqual({ path: PRIMARY, reason: expect.stringContaining("not valid JSON") });
      await store.clearAll();
      expect(store.damage()).toBeUndefined();
    });

    it("is reported even when a valid backup keeps the history visible", async () => {
      const { storage } = makeStorage({
        [PRIMARY]: "{not-json",
        [`${PRIMARY}.bak`]: JSON.stringify({ runState: { kept: { status: "completed", lastAttempt: 1, attempts: 1 } } }),
      });
      const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, { warn: vi.fn() });

      await store.load();

      expect(store.get("kept").status).toBe("completed");
      expect(store.damage()?.path).toBe(PRIMARY);
    });

    it("is reported when entries that a lenient load skips make writes fail", async () => {
      const { storage } = makeStorage({
        [PRIMARY]: JSON.stringify({ runState: { bad: { status: "running", lastAttempt: 1, attempts: "one" } } }),
      });
      const store = createStorageStateStore(storage, DEFAULT_SETTINGS.output, { warn: vi.fn() });

      await store.load();

      expect(store.damage()).toEqual({ path: PRIMARY, reason: expect.stringContaining("invalid run-state entry") });
    });

    it("is not reported for a healthy file or an unreadable one", async () => {
      const healthy = makeStorage({ [PRIMARY]: JSON.stringify({ schemaVersion: 1, runState: {} }) });
      const store = createStorageStateStore(healthy.storage, DEFAULT_SETTINGS.output, { warn: vi.fn() });
      await store.load();
      expect(store.damage()).toBeUndefined();

      const unreadable = makeStorage({ [PRIMARY]: "{}" });
      const denied = {
        ...unreadable.storage,
        async readText(): Promise<string> { throw new Error("permission denied"); },
      } satisfies StorageAdapter;
      const blocked = createStorageStateStore(denied, DEFAULT_SETTINGS.output, { warn: vi.fn() });
      await blocked.load();
      expect(blocked.damage()).toBeUndefined();
    });
  });

  describe("cross-process locking and unique temp writes", () => {
    it("uses unique per-write .tmp-<uuid> filenames and cleans up on failure", async () => {
      const { files, storage } = makeStorage();
      const writtenTmps: string[] = [];
      let failThirdWrite = false;
      const tracking: StorageAdapter = {
        ...storage,
        async writeText(path, content) {
          if (path.includes(".tmp-")) writtenTmps.push(path);
          await storage.writeText(path, content);
        },
        async rename(from, to) {
          if (failThirdWrite && from.includes(".tmp-")) {
            throw new Error("disk full");
          }
          await storage.rename(from, to);
        },
      };
      const store = createStorageStateStore(tracking, DEFAULT_SETTINGS.output);

      await store.setRunning("2026-08-01");
      await store.setCompleted("2026-08-01", 3);
      failThirdWrite = true;
      await expect(store.setRunning("2026-08-02")).rejects.toThrow("disk full");

      expect(writtenTmps).toHaveLength(3);
      expect(new Set(writtenTmps).size).toBe(3);
      for (const tmp of writtenTmps) {
        expect(tmp).toMatch(/^arxiv-daily\/\.index\/run-state\.json\.tmp-[0-9a-f]+$/);
        expect(files[tmp]).toBeUndefined();
      }
    });

    it("serializes mutations across separate stores with storage.acquireLock and releases on failure", async () => {
      const { files, storage } = makeStorage();
      let held = false;
      const waiters: Array<() => void> = [];
      const lockKeys: Array<{ key: string; options: unknown }> = [];
      const acquireLock: StorageAdapter["acquireLock"] = async (key, options) => {
        lockKeys.push({ key, options });
        while (held) {
          await new Promise<void>((resolve) => waiters.push(resolve));
        }
        held = true;
        return {
          async release() {
            held = false;
            waiters.shift()?.();
          },
        };
      };

      let releaseFirstWrite!: () => void;
      const firstWritePaused = new Promise<void>((resolve) => {
        releaseFirstWrite = resolve;
      });
      let firstWriteEntered!: () => void;
      const waitFirstWriteEntered = new Promise<void>((resolve) => {
        firstWriteEntered = resolve;
      });
      let writes = 0;

      // Two independent storage wrappers mimicking two processes on the same vault.
      const procA: StorageAdapter = {
        ...storage,
        acquireLock,
        async writeText(path, content) {
          writes += 1;
          if (writes === 1) {
            firstWriteEntered();
            await firstWritePaused;
          }
          await storage.writeText(path, content);
        },
      };
      const procB: StorageAdapter = {
        ...storage,
        acquireLock,
      };
      // Use distinct queue keys via separate output objects? Same path shares in-process queue,
      // so test both lock contract and cross-process release cleanly.
      const storeA = new StateStore(
        async () => ({ runState: files["arxiv-daily/.index/run-state.json"] ? JSON.parse(files["arxiv-daily/.index/run-state.json"]).runState : {} }),
        async ({ runState }) => {
          await procA.writeText("arxiv-daily/.index/run-state.json", JSON.stringify({ schemaVersion: 1, runState }));
        },
        "proc-a",
        undefined,
        undefined,
        () => acquireLock("run-state:arxiv-daily/.index/run-state.json", { wait: true }),
      );
      const storeB = new StateStore(
        async () => ({ runState: files["arxiv-daily/.index/run-state.json"] ? JSON.parse(files["arxiv-daily/.index/run-state.json"]).runState : {} }),
        async ({ runState }) => {
          await procB.writeText("arxiv-daily/.index/run-state.json", JSON.stringify({ schemaVersion: 1, runState }));
        },
        "proc-b",
        undefined,
        undefined,
        () => acquireLock("run-state:arxiv-daily/.index/run-state.json", { wait: true }),
      );

      const pA = storeA.setCompleted("2026-08-10", 2);
      await waitFirstWriteEntered;
      const pB = storeB.setCompleted("2026-08-11", 4);
      releaseFirstWrite();
      await Promise.all([pA, pB]);

      const persisted = JSON.parse(files["arxiv-daily/.index/run-state.json"]!).runState;
      expect(persisted["2026-08-10"]?.papersWritten).toBe(2);
      expect(persisted["2026-08-11"]?.papersWritten).toBe(4);
      expect(held).toBe(false);

      // Verify createStorageStateStore wires run-state:<path> with { wait: true } and fails closed when unavailable.
      const wired = createStorageStateStore({ ...storage, acquireLock }, DEFAULT_SETTINGS.output);
      await wired.setSkipped("2026-08-12", "holiday");
      expect(lockKeys.at(-1)).toEqual({
        key: "run-state:arxiv-daily/.index/run-state.json",
        options: { wait: true },
      });

      const lockedOut = createStorageStateStore(
        { ...storage, acquireLock: async () => null },
        DEFAULT_SETTINGS.output,
      );
      await expect(lockedOut.setSkipped("2026-08-13", "holiday")).rejects.toThrow(/lock/i);
      expect(JSON.parse(files["arxiv-daily/.index/run-state.json"]!).runState["2026-08-13"]).toBeUndefined();
    });

    it("falls back to backup when authoritative read encounters ENOENT after exists()", async () => {
      const primary = "arxiv-daily/.index/run-state.json";
      const { files, storage } = makeStorage({
        [primary]: JSON.stringify({ schemaVersion: 1, runState: { old: { status: "completed", lastAttempt: 1, attempts: 1 } } }),
        [`${primary}.bak`]: JSON.stringify({ schemaVersion: 1, runState: { old: { status: "completed", lastAttempt: 1, attempts: 1 } } }),
      });
      let failOnce = true;
      const racing: StorageAdapter = {
        ...storage,
        async readText(path) {
          if (failOnce && path === primary && primary in files) {
            failOnce = false;
            delete files[primary];
            throw Object.assign(new Error(`ENOENT: no such file '${path}'`), { code: "ENOENT" });
          }
          return storage.readText(path);
        },
      };
      const store = createStorageStateStore(racing, DEFAULT_SETTINGS.output);

      await store.setRunning("2026-08-15");

      expect(store.get("old").status).toBe("completed");
      expect(store.get("2026-08-15").status).toBe("running");
    });
  });
});
