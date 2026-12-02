import { afterEach, expect, it, vi } from "vitest";
import { WorkbenchSchedule } from "../src/workbench/schedule";
afterEach(() => vi.useRealTimers());
it("checks at the configured minute interval, skips busy work, updates cadence and stops on close", async () => {
  vi.useFakeTimers();
  const run = vi.fn(); let busy = false;
  const timer = new WorkbenchSchedule(() => busy, run);
  timer.update({ enabled: true, runAtLocal: "09:30", runUntilLocal: "18:00", tickIntervalMin: 20 });
  await vi.advanceTimersByTimeAsync(19 * 60_000); expect(run).not.toHaveBeenCalled();
  await vi.advanceTimersByTimeAsync(60_000); expect(run).toHaveBeenCalledTimes(1);
  busy = true; await vi.advanceTimersByTimeAsync(20 * 60_000); expect(run).toHaveBeenCalledTimes(1);
  busy = false; timer.update({ enabled: true, runAtLocal: "09:30", runUntilLocal: "18:00", tickIntervalMin: 5 });
  await vi.advanceTimersByTimeAsync(5 * 60_000); expect(run).toHaveBeenCalledTimes(2);
  timer.update({ enabled: false, runAtLocal: "09:30", runUntilLocal: "18:00", tickIntervalMin: 5 });
  await vi.advanceTimersByTimeAsync(60 * 60_000); expect(run).toHaveBeenCalledTimes(2);
  timer.update({ enabled: true, runAtLocal: "09:30", runUntilLocal: "18:00", tickIntervalMin: 5 }); timer.close();
  await vi.advanceTimersByTimeAsync(60 * 60_000); expect(run).toHaveBeenCalledTimes(2);
});

it("connects the workbench timer to scheduled CLI checks and stops its timer on shutdown", async () => {
  const { startWorkbench } = await import('../src/workbench/server');
  const { DEFAULT_SETTINGS } = await import('@arxiv-daily/core');
  const { DEFAULT_CLI_SCHEDULE } = await import('../src/config');
  vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] });
  const run = vi.fn(async () => 0);
  const app = await startWorkbench({ config: { settings: structuredClone(DEFAULT_SETTINGS), vaultRoot:'/unused-test-vault',cacheDir:'/unused-test-cache',configPath:'/unused-test-config',linkStyle:'relative',scheduleIntent:{...DEFAULT_CLI_SCHEDULE},workbenchSchedule:{enabled:true,runAtLocal:'09:00',runUntilLocal:'18:00',tickIntervalMin:7}},run });
  try {
    await vi.advanceTimersByTimeAsync(7 * 60_000);
    expect(run).toHaveBeenCalledWith(['run','--scheduled'],expect.anything(),expect.any(AbortSignal));
  } finally { await app.close(); }
  await vi.advanceTimersByTimeAsync(7 * 60_000);
  expect(run).toHaveBeenCalledOnce();
});

it("keeps silent no-op scheduled ticks out of api/runs/current and preserves prior manual/failed runs, while surfacing real work or failures", async () => {
  const { startWorkbench } = await import("../src/workbench/server");
  const { DEFAULT_SETTINGS } = await import("@arxiv-daily/core");
  const { DEFAULT_CLI_SCHEDULE } = await import("../src/config");
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });

  let scheduledMode: "noop" | "awaiting" | "completed" | "failed" = "noop";
  const run = vi.fn(async (args: string[], io: { stdout: { write(chunk: string): unknown }; stderr: { write(chunk: string): unknown }; onRunResult?: (event: any) => void }) => {
    if (args[1] === "--date") {
      io.stderr.write("Manual LLM 401 failure\n");
      return 1;
    }
    if (scheduledMode === "noop") {
      io.stderr.write("[arxiv-daily] idle last=2026-10-01\n");
      return 0;
    }
    if (scheduledMode === "awaiting") {
      io.onRunResult?.({ date: "2026-10-02", kind: "pending", outcome: "awaiting_announcement" });
      return 0;
    }
    if (scheduledMode === "completed") {
      io.stdout.write("run 2026-10-02: completed (3 papers written)\n");
      io.onRunResult?.({ date: "2026-10-02", kind: "completed", outcome: "papers_written", papersWritten: 3 });
      return 0;
    }
    io.stderr.write("Scheduled provider outage\n");
    io.onRunResult?.({ date: "2026-10-03", kind: "failed_transient" });
    return 1;
  });

  const app = await startWorkbench({
    config: {
      settings: structuredClone(DEFAULT_SETTINGS),
      vaultRoot: "/unused-test-vault",
      cacheDir: "/unused-test-cache",
      configPath: "/unused-test-config",
      linkStyle: "relative",
      scheduleIntent: { ...DEFAULT_CLI_SCHEDULE },
      workbenchSchedule: { enabled: true, runAtLocal: "09:00", runUntilLocal: "18:00", tickIntervalMin: 5 },
    },
    run,
  });
  const currentRun = async () => (await (await fetch(new URL("api/runs/current", app.url))).json()).run;

  try {
    // 1. Initial no-op tick leaves api/runs/current null (no empty completed tray).
    await vi.advanceTimersByTimeAsync(5 * 60_000);
    await vi.waitFor(() => expect(run).toHaveBeenCalledTimes(1));
    expect(await currentRun()).toBeNull();

    // 2. Start a manual run that fails; verify it is recorded.
    const manualRes = await fetch(new URL("api/runs", app.url), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind: "daily", date: "2026-10-01" }),
    });
    expect(manualRes.status).toBe(202);
    await vi.waitFor(async () => expect((await currentRun())?.status).toBe("failed"));
    const manualRun = await currentRun();
    expect(manualRun.output).toContain("Manual LLM 401 failure");

    // 3. Subsequent no-op and awaiting_announcement scheduled ticks MUST NOT overwrite the manual failed run.
    await vi.advanceTimersByTimeAsync(5 * 60_000);
    await vi.waitFor(() => expect(run).toHaveBeenCalledTimes(3));
    expect(await currentRun()).toEqual(manualRun);

    scheduledMode = "awaiting";
    await vi.advanceTimersByTimeAsync(5 * 60_000);
    await vi.waitFor(() => expect(run).toHaveBeenCalledTimes(4));
    expect(await currentRun()).toEqual(manualRun);

    // 4. Scheduled tick that actually completes a daily report DOES surface in api/runs/current.
    scheduledMode = "completed";
    await vi.advanceTimersByTimeAsync(5 * 60_000);
    await vi.waitFor(async () => expect((await currentRun())?.status).toBe("completed"));
    expect(await currentRun()).toMatchObject({
      date: "2026-10-02",
      label: "2026-10-02 日报",
      status: "completed",
      outcome: "papers_written",
    });

    // 5. Scheduled tick that fails DOES surface with status "failed" and error output.
    scheduledMode = "failed";
    await vi.advanceTimersByTimeAsync(5 * 60_000);
    await vi.waitFor(async () => expect((await currentRun())?.status).toBe("failed"));
    expect(await currentRun()).toMatchObject({
      date: "2026-10-03",
      status: "failed",
      output: expect.stringContaining("Scheduled provider outage"),
    });
  } finally {
    await app.close();
  }
});
