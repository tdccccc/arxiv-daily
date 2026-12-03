// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";
import { mountWorkbench } from "../src/workbench/web/app";
import { renderMarkdown } from "../src/workbench/markdown";

const daily = { path: "arxiv-daily/daily/2026-10-01.md", kind: "daily", title: "2026-10-01 · 研究日报", date: "2026-10-01", authors: "", arxivId: "", size: 20, modifiedAt: "2026-10-01" };
const paper = { ...daily, path: "arxiv-daily/papers/2609.12345.md", kind: "papers", title: "Efficient inference", authors: "Ada", arxivId: "2609.12345" };
const calendar = { month: "2026-10", today: "2026-10-01", timezone: "Asia/Shanghai", previousMonth: "2026-09", nextMonth: "2026-11", cells: [null, null, null, ...Array.from({ length: 31 }, (_, index) => ({ date: `2026-10-${String(index + 1).padStart(2, "0")}`, state: index === 0 ? "has-report" : "future", reportPath: index === 0 ? daily.path : null, reportTitle: index === 0 ? daily.title : null, papers: index === 0 ? 1 : null, message: index === 0 ? "日报已保存。" : "未来日期。", canGenerate: false, actionLabel: null })), null] };
const status = { configPath: "/test/config.toml", vaultRoot: "/test/vault", output: { dailyDirectory: "/test/vault/daily", papersDirectory: "/test/vault/papers", summaryLanguage: "zh", linkStyle: "relative" }, llm: { provider: "openai", model: "test-model", ready: true, keyConfigured: true }, topics: [{ id: "inference", name: "Inference", tag: "inference", description: "Fast models", detail: true }], categories: ["cs.AI"], dailyReady: true, emailEnabled: false, paperCount: 1, recentRuns: [] };
const json = (value: unknown, code = 200) => new Response(JSON.stringify(value), { status: code, headers: { "Content-Type": "application/json" } });
const disposers: Array<() => void> = [];
afterEach(() => { disposers.splice(0).forEach(dispose => dispose()); document.body.innerHTML = ""; vi.restoreAllMocks(); });

function setup(override?: (url: URL, init?: RequestInit) => Response | Promise<Response> | undefined, pollIntervalMs = 10, idlePollIntervalMs?: number) {
  window.history.replaceState({}, "", `/capability/?document=${encodeURIComponent(daily.path)}`);
  const root = document.createElement("div");
  document.body.append(root);
  const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), window.location.href);
    const custom = override?.(url, init);
    if (custom) return await custom;
    if (url.pathname.endsWith("api/preferences")) return json({ sidebarWidth: null, sidebarCollapsed: false });
    if (url.pathname.endsWith("api/status")) return json(status);
    if (url.pathname.endsWith("api/settings")) return json({ setupRequired: false, revision: "r1", configPath: status.configPath, values: { vaultRoot: status.vaultRoot, baseUrl: "https://api.example/v1", provider: status.llm.provider, model: status.llm.model, apiKeyConfigured: true, categories: status.categories, timezone: "Asia/Shanghai", summaryLanguage: "zh", topics: status.topics, dailyDir: "daily", papersDir: "papers" } });
    if (url.pathname.endsWith("api/calendar")) return json(calendar);
    if (url.pathname.endsWith("api/runs/current")) return json({ run: null });
    if (url.pathname.endsWith("api/documents")) return json({ documents: url.searchParams.get("kind") === "papers" ? [paper] : [daily], total: 1, nextOffset: null, counts: { daily: 1, papers: 1 } });
    if (url.pathname.endsWith("api/document")) {
      const entry = url.searchParams.get("path") === paper.path ? paper : daily;
      const rendered = renderMarkdown(`## 结果\n\nSaved research\n\n[阅读全文](?document=${encodeURIComponent(paper.path)}#results)`, { resolveLink: target => target });
      return json({ ...entry, ...rendered, title: entry.title, related: [], originalUrl: entry.kind === "papers" ? "https://arxiv.org/abs/2609.12345" : null, pdfUrl: null });
    }
    throw new Error(`Unexpected fetch: ${url}`);
  });
  disposers.push(mountWorkbench(root, { fetch: fetcher, searchDelayMs: 0, pollIntervalMs, ...(idlePollIntervalMs === undefined ? {} : { idlePollIntervalMs }) }));
  return { root, fetcher };
}
const button = (root: HTMLElement, label: string) => Array.from(root.querySelectorAll<HTMLButtonElement>("button")).find(item => item.textContent?.includes(label) || item.getAttribute("aria-label") === label)!;

describe("reading workbench UI", () => {
  it("opens saved Markdown, navigates document links and shows existing settings without generating", async () => {
    const { root, fetcher } = setup();
    await vi.waitFor(() => expect(root.querySelector("article")?.textContent).toContain("Saved research"));
    root.querySelector<HTMLAnchorElement>("article a")!.click();
    await vi.waitFor(() => expect(root.querySelector(".document-title")?.textContent).toBe(paper.title));
    expect(new URL(window.location.href).searchParams.get("document")).toBe(paper.path);
    expect(window.location.hash).toBe("#results");
    expect(root.querySelector<HTMLAnchorElement>('[data-source="original"]')?.rel).toContain("noopener");
    button(root, "设置").click();
    await vi.waitFor(() => expect(root.querySelector('[role="dialog"]')?.textContent).toContain("/test/config.toml"));
    expect(root.querySelector<HTMLInputElement>('[name="model"]')?.value).toBe("test-model");
    expect(fetcher.mock.calls.every(([, init]) => !init?.method || init.method === "GET")).toBe(true);
  });

  it("keeps the newest search result when older responses finish later", async () => {
    let completeOld!: (response: Response) => void;
    const { root } = setup(url => {
      if (!url.pathname.endsWith("api/documents")) return;
      if (url.searchParams.get("q") === "old") return new Promise(resolve => { completeOld = resolve; });
      if (url.searchParams.get("q") === "new") return json({ documents: [{ ...paper, title: "New result" }], total: 1, nextOffset: null, counts: { daily: 1, papers: 1 } });
    });
    await vi.waitFor(() => expect(root.querySelector("article")?.textContent).toContain("Saved research"));
    root.querySelector<HTMLButtonElement>('[data-action="browse-documents"]')!.click();
    await vi.waitFor(() => expect(root.querySelector(".document-list")).toBeTruthy());
    const input = root.querySelector<HTMLInputElement>('input[type="search"]')!;
    input.value = "old"; input.dispatchEvent(new Event("input", { bubbles: true }));
    await vi.waitFor(() => expect(completeOld).toBeTypeOf("function"));
    input.value = "new"; input.dispatchEvent(new Event("input", { bubbles: true }));
    await vi.waitFor(() => expect(root.querySelector(".document-list")?.textContent).toContain("New result"));
    completeOld(json({ documents: [{ ...daily, title: "Old result" }], total: 1, nextOffset: null, counts: { daily: 1, papers: 1 } }));
    await new Promise(resolve => setTimeout(resolve, 20));
    expect(root.querySelector(".document-list")?.textContent).not.toContain("Old result");
  });

  it("presents missing documents and disconnected services with a retry action", async () => {
    const { root } = setup(url => url.pathname.endsWith("api/document") ? json({ error: "文件已移动或删除" }, 404) : undefined);
    await vi.waitFor(() => expect(root.querySelector(".reading-pane")?.textContent).toContain("文件已移动或删除"));
    expect(button(root, "重试读取")).toBeTruthy();
    const another = setup(() => Promise.reject(new TypeError("Failed to fetch")));
    await vi.waitFor(() => expect(another.root.textContent).toContain("无法连接本地工作台"));
    expect(button(another.root, "重新连接")).toBeTruthy();
  });

  it("submits generation explicitly, shows completion output and refreshes the saved list", async () => {
    let started = false;
    let reads = 0;
    const run = { id: "job-1", label: "生成今日日报", status: "running", output: "Starting", exitCode: null, startedAt: "2026-10-01", finishedAt: null };
    const { root, fetcher } = setup((url, init) => {
      if (url.pathname.endsWith("api/runs") && init?.method === "POST") { started = true; return json({ run }, 202); }
      if (url.pathname.endsWith("api/runs/current") && started) return json({ run: { ...run, status: "completed", output: "Saved <script>ignored</script>", exitCode: 0, finishedAt: "2026-10-01" } });
      if (url.pathname.endsWith("api/document")) reads += 1;
    });
    await vi.waitFor(() => expect(root.querySelector("article")?.textContent).toContain("Saved research"));
    button(root, "生成").click();
    expect(started).toBe(false);
    root.querySelector<HTMLFormElement>(".generation-form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    await vi.waitFor(() => expect(root.querySelector(".run-tray")?.textContent).toContain("已完成"));
    expect(root.querySelector(".run-tray")?.textContent).toContain("Saved <script>ignored</script>");
    expect(root.querySelector(".run-tray script")).toBeNull();
    expect(reads).toBeGreaterThan(1);
    const submitted = fetcher.mock.calls.find(([url, init]) => String(url).endsWith("api/runs") && init?.method === "POST");
    expect(JSON.parse(String(submitted?.[1]?.body))).toEqual({ kind: "daily" });
  });

  it("does not let an earlier idle poll erase a newly started task", async () => {
    let finishIdle!: (response: Response) => void;
    const run = { id: "new-job", label: "新任务", status: "running", output: "Working", exitCode: null, startedAt: "2026-10-01", finishedAt: null };
    const { root } = setup((url, init) => {
      if (url.pathname.endsWith("api/runs/current")) return new Promise(resolve => { finishIdle = resolve; });
      if (url.pathname.endsWith("api/runs") && init?.method === "POST") return json({ run }, 202);
    }, 10000);
    await vi.waitFor(() => expect(root.querySelector("article")?.textContent).toContain("Saved research"));
    button(root, "生成").click();
    root.querySelector<HTMLFormElement>(".generation-form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    await vi.waitFor(() => expect(root.querySelector(".run-tray")?.textContent).toContain("新任务"));
    finishIdle(json({ run: null }));
    await new Promise(resolve => setTimeout(resolve, 20));
    expect(root.querySelector<HTMLElement>(".run-tray")?.hidden).toBe(false);
    expect(root.querySelector(".run-tray")?.textContent).toContain("正在运行");
  });

  it("cancels the displayed task using its ID and reports the confirmed cancelled state", async () => {
    const run = { id: "cancel-job", label: "生成日报", status: "running", output: "Working", exitCode: null, startedAt: "2026-10-01", finishedAt: null };
    let cancelled = false;
    const { root, fetcher } = setup((url, init) => {
      if (url.pathname.endsWith("api/runs/current")) return json({ run: { ...run, status: cancelled ? "cancelled" : "running" } });
      if (url.pathname.endsWith("api/runs/cancel") && init?.method === "POST") { cancelled = true; return json({ run: { ...run, status: "cancelled" } }); }
    });
    await vi.waitFor(() => expect(button(root, "取消任务")).toBeTruthy());
    button(root, "取消任务").click();
    await vi.waitFor(() => expect(root.querySelector(".run-tray")?.textContent).toContain("已取消"));
    const request = fetcher.mock.calls.find(([url]) => String(url).endsWith("api/runs/cancel"));
    expect(JSON.parse(String(request?.[1]?.body))).toEqual({ id: "cancel-job" });
  });

  it("follows browser history and ignores an older document response", async () => {
    let finishDaily!: (response: Response) => void;
    const { root } = setup(url => url.pathname.endsWith("api/document") && url.searchParams.get("path") === daily.path ? new Promise(resolve => { finishDaily = resolve; }) : undefined);
    await vi.waitFor(() => expect(finishDaily).toBeTypeOf("function"));
    history.replaceState({}, "", `?document=${encodeURIComponent(paper.path)}`);
    window.dispatchEvent(new PopStateEvent("popstate"));
    await vi.waitFor(() => expect(root.querySelector(".document-title")?.textContent).toBe(paper.title));
    finishDaily(json({ ...daily, ...renderMarkdown("Old article"), title: daily.title, related: [], originalUrl: null, pdfUrl: null }));
    await new Promise(resolve => setTimeout(resolve, 20));
    expect(root.querySelector(".document-title")?.textContent).toBe(paper.title);
    expect(root.querySelector("article")?.textContent).not.toContain("Old article");
  });

  it("moves keyboard focus to reading content and supports collection arrow keys", async () => {
    const { root } = setup();
    await vi.waitFor(() => expect(root.querySelector("article")?.textContent).toContain("Saved research"));
    root.querySelector<HTMLAnchorElement>(".skip-link")!.click();
    expect(document.activeElement).toBe(root.querySelector(".reading-pane"));
    root.querySelector<HTMLButtonElement>('[data-action="browse-documents"]')!.click();
    await vi.waitFor(() => expect(root.querySelector('[data-kind="daily"]')).toBeTruthy());
    const tab = root.querySelector<HTMLButtonElement>('[data-kind="daily"]')!;
    tab.focus();
    tab.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true, cancelable: true }));
    await vi.waitFor(() => expect(root.querySelector('[data-kind="papers"]')?.getAttribute("aria-selected")).toBe("true"));
    expect(document.activeElement).toBe(root.querySelector('[data-kind="papers"]'));
  });
});

it('shows a weekend skip as neutral skipped rather than failed or completed', async()=>{
 const run={id:'weekend',label:'2026-10-03 日报',date:'2026-10-03',status:'skipped',output:'周末 arXiv 无更新，已跳过日报生成。',exitCode:0,startedAt:'2026-10-03',finishedAt:'2026-10-03'};
 const {root}=setup(url=>url.pathname.endsWith('api/runs/current')?json({run}):undefined);
 await vi.waitFor(()=>expect(root.querySelector('.run-state')?.textContent).toBe('已跳过'));
 expect(root.querySelector('.run-tray')?.textContent).not.toContain('生成失败');
 expect(root.querySelector('.run-tray pre')?.textContent).toContain('周末');
});

it('shows the arxiv daily wordmark as a font-independent SVG with no reader subtitle', async()=>{
 const {root}=setup();
 expect(root.querySelector('.brand')?.getAttribute('aria-label')).toContain('arxiv-daily');
 expect(root.querySelector('.brand small')).toBeNull();
 expect(root.querySelectorAll('.brand-mark').length).toBe(1);
 expect(root.querySelectorAll('.brand-mark path').length).toBe(2);
});

// A day whose announcement is not out yet: the tray names the newest announced day and offers it in one click.
const waiting = { id: "waiting", label: "生成今日日报", date: "2026-10-21", status: "pending", outcome: "awaiting_announcement", output: "run 2026-10-21: awaiting_announcement (date 2026-10-21 is newer than newest cs.AI /recent bucket 2026-10-09)\n", exitCode: 0, startedAt: "2026-10-21", finishedAt: "2026-10-21" };

it.each([
  ["zh", "2026-10-21 的论文还没公告，最近一次公告是 2026-10-09。", "改为生成 2026-10-09 的日报"],
  ["en", "The papers for 2026-10-21 are not announced yet. The latest announcement was 2026-10-09.", "Generate the report for 2026-10-09 instead"],
])("offers the newest announced day when a run is waiting for its own (%s)", async (language, sentence, action) => {
  const generated = { id: "instead", label: "2026-10-09 日报", date: "2026-10-09", status: "running", output: "", exitCode: null, startedAt: "2026-10-21", finishedAt: null };
  let started = false;
  const { root, fetcher } = setup((url, init) => {
    if (url.pathname.endsWith("api/preferences")) return json({ appearance: { language, theme: "light" } });
    if (url.pathname.endsWith("api/runs") && init?.method === "POST") { started = true; return json({ run: generated }, 202); }
    if (url.pathname.endsWith("api/runs/current")) return json({ run: started ? generated : { ...waiting, latestAnnounced: "2026-10-09" } });
  }, 10000);
  await vi.waitFor(() => expect(root.querySelector(".announcement-offer")?.textContent).toContain(sentence));
  const instead = root.querySelector<HTMLButtonElement>('[data-action="generate-announced"]')!;
  expect(instead.textContent).toBe(action);
  instead.click();
  await vi.waitFor(() => expect(root.querySelector(".run-tray")?.textContent).toContain("2026-10-09"));
  const submitted = fetcher.mock.calls.find(([url, init]) => String(url).endsWith("api/runs") && init?.method === "POST");
  expect(JSON.parse(String(submitted?.[1]?.body))).toEqual({ kind: "daily", date: "2026-10-09" });
  await vi.waitFor(() => expect(root.querySelector(".announcement-offer")).toBeNull());
  expect(root.querySelector(".run-state")?.classList.contains("running")).toBe(true);
});

it("shows no announcement offer when the newest announced day is unknown", async () => {
  const { root } = setup(url => {
    if (url.pathname.endsWith("api/preferences")) return json({ appearance: { language: "zh", theme: "light" } });
    if (url.pathname.endsWith("api/runs/current")) return json({ run: waiting });
  }, 10000);
  await vi.waitFor(() => expect(root.querySelector(".run-state")?.textContent).toBe("等待公告发布"));
  expect(root.querySelector(".announcement-offer")).toBeNull();
  expect(root.querySelector(".run-tray pre")?.textContent).toContain("awaiting_announcement");
});

it("keeps the offer available when starting the earlier day fails", async () => {
  const { root } = setup((url, init) => {
    if (url.pathname.endsWith("api/preferences")) return json({ appearance: { language: "zh", theme: "light" } });
    if (url.pathname.endsWith("api/runs") && init?.method === "POST") return json({ error: "已有任务正在运行，请等待完成或先取消。" }, 409);
    if (url.pathname.endsWith("api/runs/current")) return json({ run: { ...waiting, latestAnnounced: "2026-10-09" } });
  }, 10000);
  await vi.waitFor(() => expect(root.querySelector('[data-action="generate-announced"]')).toBeTruthy());
  root.querySelector<HTMLButtonElement>('[data-action="generate-announced"]')!.click();
  await vi.waitFor(() => expect(root.querySelector(".connection-banner")?.textContent).toContain("已有任务正在运行"));
  expect(root.querySelector<HTMLButtonElement>('[data-action="generate-announced"]')!.hasAttribute("disabled")).toBe(false);
});

it("shows a run the server started on its own on an idle page, refreshes when it finishes, and stays dismissed afterwards", async () => {
  let polls = 0;
  let documentReads = 0;
  const run = { id: "job-scheduled", label: "Automatic daily report check", status: "running", output: "Checking", exitCode: null, startedAt: "2026-10-01", finishedAt: null };
  const { root } = setup(url => {
    if (url.pathname.endsWith("api/preferences")) return json({ appearance: { language: "zh", theme: "light" } });
    if (url.pathname.endsWith("api/document")) { documentReads += 1; return undefined; }
    if (url.pathname.endsWith("api/runs/current")) {
      polls += 1;
      if (polls < 3) return json({ run: null });
      if (polls < 25) return json({ run });
      return json({ run: { ...run, status: "completed", output: "Saved", exitCode: 0, finishedAt: "2026-10-01" } });
    }
  }, 20, 20);
  await vi.waitFor(() => expect(root.querySelector("article")?.textContent).toContain("Saved research"));
  const readsBefore = documentReads;
  // No click anywhere: the idle poll picks the run up and the tray appears.
  await vi.waitFor(() => expect(root.querySelector(".run-tray")?.hidden).toBe(false));
  expect(root.querySelector(".run-state")?.classList.contains("running")).toBe(true);
  await vi.waitFor(() => expect(root.querySelector(".run-state")?.classList.contains("completed")).toBe(true));
  // Finishing re-reads the open document, as a run started from the page would.
  await vi.waitFor(() => expect(documentReads).toBeGreaterThan(readsBefore));
  expect(root.querySelector('[data-action="dismiss-run"]')).toBeTruthy();

  root.querySelector<HTMLButtonElement>('[data-action="dismiss-run"]')!.click();
  expect(root.querySelector(".run-tray")?.hidden).toBe(true);
  const pollsAtDismiss = polls;
  await vi.waitFor(() => expect(polls).toBeGreaterThan(pollsAtDismiss + 1));
  // Later idle polls return the same finished run and do not bring the tray back.
  expect(root.querySelector(".run-tray")?.hidden).toBe(true);
});

it("persists reading fontSize via api/preferences and restores it on remount without localStorage", async () => {
  let savedFontSize = 17;
  const posts: unknown[] = [];
  const { root } = setup((url, init) => {
    if (url.pathname.endsWith("api/preferences")) {
      if (init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as { fontSize?: number };
        posts.push(body);
        if (typeof body.fontSize === "number") savedFontSize = body.fontSize;
      }
      return json({ sidebarWidth: null, sidebarCollapsed: false, fontSize: savedFontSize, appearance: { language: "zh", theme: "light" } });
    }
    if (url.pathname.endsWith("api/runs/current")) return json({ run: null });
  }, 10_000, 0);

  await vi.waitFor(() => expect(root.querySelector('[data-action="font-up"]')).toBeTruthy());
  expect(root.style.getPropertyValue("--reading-size")).toBe("17px");
  root.querySelector<HTMLButtonElement>('[data-action="font-up"]')!.click();
  root.querySelector<HTMLButtonElement>('[data-action="font-up"]')!.click();
  expect(root.style.getPropertyValue("--reading-size")).toBe("19px");
  await vi.waitFor(() => expect(savedFontSize).toBe(19));
  expect(posts.some(body => (body as { fontSize?: number }).fontSize === 19)).toBe(true);
  expect(localStorage.getItem("arxiv-daily-reader:font-size")).toBeNull();

  // Remount on a fresh root (simulating a new ephemeral port origin) and verify fontSize restores from api/preferences.
  const { root: restarted } = setup((url) => {
    if (url.pathname.endsWith("api/preferences")) {
      return json({ sidebarWidth: null, sidebarCollapsed: false, fontSize: savedFontSize, appearance: { language: "zh", theme: "light" } });
    }
    if (url.pathname.endsWith("api/runs/current")) return json({ run: null });
  }, 10_000, 0);
  await vi.waitFor(() => expect(restarted.style.getPropertyValue("--reading-size")).toBe("19px"));
});
