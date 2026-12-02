import { describe, expect, it, vi } from "vitest";
import { parse as parseToml } from "smol-toml";
import { getBusinessSetting, TIMEZONE_OPTIONS } from "@arxiv-daily/core";
import { loadCliConfig } from "../src/config";
import { renderInitToml, runInit } from "../src/init";

describe("CLI init template", () => {
  it("writes English comments with schema_version at the TOML root and directions instead of legacy description", () => {
    const body = renderInitToml({
      vaultRoot: "/vault",
      cacheDir: "/vault/.cache/arxiv-daily",
      apiKey: "sk-x",
      baseUrl: "https://api.example.com/v1",
      model: "m1",
      provider: "openai",
      thinkingMode: true,
      reasoningEffort: "high",
      categories: ["cs.LG", "cs.AI"],
      timezone: "UTC",
      summaryLanguage: "en",
      topic: {
        name: "ML",
        tag: "ml",
        directions: ["machine learning papers"],
        detail: true,
      },
      email: {
        enabled: false,
        mode: "self",
        to: "a@b.com",
        apiKey: "re_x",
        hostedToken: "",
      },
      linkStyle: "wikilink",
      logLevel: "info",
      schedule: {
        enabled: false,
        on: "09:30",
        intervalHours: 0,
        until: "18:00",
        weekdaysOnly: true,
      },
    });
    expect(body).toContain("arXiv Daily — CLI config");
    expect(body).toContain("Do not change unless a release note tells you to");
    expect(body.indexOf("schema_version = 1")).toBeGreaterThan(-1);
    expect(body.indexOf("schema_version = 1")).toBeLessThan(body.indexOf("[llm]"));
    const parsed = parseToml(body) as {
      schema_version?: unknown;
      advanced?: Record<string, unknown>;
      arxiv?: { topics?: Array<Record<string, unknown>> };
    };
    expect(parsed.schema_version).toBe(1);
    expect(parsed.advanced?.schema_version).toBeUndefined();
    expect(parsed.arxiv?.topics?.[0]?.directions).toEqual([
      { text: "machine learning papers", origin: "manual" },
    ]);
    expect(parsed.arxiv?.topics?.[0]?.description).toBeUndefined();
    expect(body).not.toContain("可含密钥");
    expect(body).toContain('categories = ["cs.LG", "cs.AI"]');
    expect(body).toContain('provider = "openai"');
    expect(body).toContain("\nmax_daily_papers = 20\n");
  });

  it("runs non-TUI wizard: provider → url → key → models → rest", async () => {
    const answers = [
      "/tmp/vault-test",
      "1", // provider
      "https://api.example.com/v1",
      "sk-test-key",
      "y", // fetch models
      "1", // first remote model
      "y", // thinking on
      "3", // high effort (1 low 2 medium 3 high)
      "1", // email skip
      "1", // first category
      "UTC",
      "2", // en
      "Photo-z",
      "photo-z",
      "photo-z methods",
      "n", // auto paper notes off
      "n", // schedule off
    ];
    let i = 0;
    const written: { path: string; body: string }[] = [];
    const display: string[] = [];
    const code = await runInit({
      isTTY: true,
      configPath: "/tmp/arxiv-daily-init-test.toml",
      ask: async () => {
        const v = answers[i] ?? "";
        i += 1;
        return v;
      },
      fetchModels: async () => ["model-a", "model-b"],
      testChat: async () => ({ success: true }),
      writeFile: async (filePath, body) => {
        written.push({ path: filePath, body });
      },
      readFile: async () => {
        const err = new Error("missing") as NodeJS.ErrnoException;
        err.code = "ENOENT";
        throw err;
      },
      mkdir: async () => undefined,
      stdout: { write: value => { display.push(value); } },
      stderr: { write: () => undefined },
    });
    expect(code).toBe(0);
    expect(written).toHaveLength(1);
    expect(written[0]!.body).toContain("sk-test-key");
    expect(written[0]!.body).toContain("model-a");
    expect(written[0]!.body).toContain("photo-z");
    expect(written[0]!.body).toContain("https://api.example.com/v1");
    expect((parseToml(written[0]!.body) as { schema_version?: unknown }).schema_version).toBe(1);
    expect(written[0]!.body.indexOf("schema_version = 1")).toBeLessThan(
      written[0]!.body.indexOf("[llm]"),
    );
    expect(written[0]!.body).toContain('directions = [{ text = "photo-z methods", origin = "manual" }]');
    expect(written[0]!.body).toContain("detail = false");
    expect(written[0]!.body).toContain("\nmax_daily_papers = 20\n");
    expect(written[0]!.body).toContain("thinking_mode = true");
    expect(written[0]!.body).toContain('reasoning_effort = "high"');
    for (const id of ["reasoningEffort", "emailMode", "summaryLanguage"] as const) {
      for (const [value,label] of Object.entries(getBusinessSetting(id).options!)) {
        if (id !== "reasoningEffort" || value !== "none") expect(display.join(" ")).toContain(label);
      }
    }
    for (const option of TIMEZONE_OPTIONS) expect(display.join(" ")).toContain(option.label);

  });
  it("re-prompts a topic tag or description the daily report cannot carry", async () => {
    const tags = ["t".repeat(121), "photo-z"];
    const descriptions = ["x".repeat(1001), "photo-z methods"];
    let body = ""; const errors: string[] = [];
    const code = await runInit({
      configPath:"/tmp/init-topic-limits.toml", isTTY:true,
      ask: async prompt => {
        if (prompt.startsWith("API base URL")) return "https://model.test/v1";
        if (prompt.startsWith("LLM API key")) return "test-key";
        if (prompt.startsWith("Topic tag slug")) return tags.shift() ?? "photo-z";
        if (prompt.startsWith("Research direction")) return descriptions.shift() ?? "photo-z methods";
        if (/fetch|connect|thinking|schedule/i.test(prompt)) return "n";
        return "";
      },
      fetchModels: async () => [],
      readFile: async () => {throw Object.assign(new Error("missing"),{code:"ENOENT"});},
      mkdir:async()=>{}, writeFile:async(_path,text)=>{body=text;}, stdout:{write:()=>{}},stderr:{write:text=>errors.push(text)},
    });
    expect(code).toBe(0); expect(tags).toEqual([]); expect(descriptions).toEqual([]);
    expect(errors.join(" ")).toContain("A tag can have at most 120 characters");
    expect(errors.join(" ")).toContain("A research direction can have at most 1000 characters");
    expect(body).toContain('tag = "photo-z"');
    expect(body).toContain('directions = [{ text = "photo-z methods", origin = "manual" }]');
  });
  it("requires a real research direction instead of the former placeholder", async () => {
    const descriptions = ["", "Describe in natural language what papers belong in this topic", "photo-z methods"];
    let body = ""; const errors: string[] = []; const out: string[] = [];
    const code = await runInit({
      configPath:"/tmp/init-direction-required.toml", isTTY:true,
      ask: async prompt => {
        if (prompt.startsWith("API base URL")) return "https://model.test/v1";
        if (prompt.startsWith("LLM API key")) return "test-key";
        if (prompt.startsWith("Research direction")) return descriptions.shift() ?? "photo-z methods";
        if (/fetch|connect|thinking|schedule/i.test(prompt)) return "n";
        return "";
      },
      fetchModels: async () => [],
      readFile: async () => {throw Object.assign(new Error("missing"),{code:"ENOENT"});},
      mkdir:async()=>{}, writeFile:async(_path,text)=>{body=text;},
      stdout:{write:text=>out.push(String(text))}, stderr:{write:text=>errors.push(String(text))},
    });
    expect(code).toBe(0); expect(descriptions).toEqual([]);
    expect(errors.join(" ")).toContain("Required — one sentence");
    expect(errors.join(" ")).toContain("Replace the example with your own research direction");
    expect(body).toContain('name = "My research"');
    expect(body).toContain('directions = [{ text = "photo-z methods", origin = "manual" }]');
    expect(body).not.toContain('description =');
    expect(body).not.toContain("Describe in natural language");
    expect(out.join("")).not.toContain("Optional: refine");
  });
  it("re-prompts custom endpoints and timezones using shared settings validation", async () => {
    const urls = ["file:///tmp/model", "https://user:secret@model.test/v1", "https://model.test/v1?api_key=secret", "https://model.test/v1"];
    const zones = ["invalid/timezone", "Pacific/Auckland"];
    let body = ""; const errors: string[] = [];
    const code = await runInit({
      configPath:"/tmp/init-shared-validation.toml", isTTY:true,
      ask: async prompt => {
        if (prompt.startsWith("API base URL")) return urls.shift() ?? "https://model.test/v1";
        if (prompt.startsWith("LLM API key")) return "test-key";
        if (prompt.startsWith("Timezone for")) return "__other__";
        if (prompt.startsWith("IANA timezone")) return zones.shift() ?? "Pacific/Auckland";
        if (prompt.startsWith("Research direction")) return "photo-z methods";
        if (/fetch|connect|thinking|schedule/i.test(prompt)) return "n";
        return "";
      },
      fetchModels: async () => [],
      readFile: async () => {throw Object.assign(new Error("missing"),{code:"ENOENT"});},
      mkdir:async()=>{}, writeFile:async(_path,text)=>{body=text;}, stdout:{write:()=>{}},stderr:{write:text=>errors.push(text)},
    });
    expect(code).toBe(0); expect(urls).toEqual([]); expect(zones).toEqual([]);
    expect(body).toContain('base_url = "https://model.test/v1"');
    expect(body).toContain('timezone = "Pacific/Auckland"');
    expect(errors.join(" ")).toContain("llm.baseUrl");
    expect(errors.join(" ")).toContain("arxiv.timezone");
  });

  it("defaults thinking mode off for a custom endpoint, following the preset", async () => {
    let body = ""; let thinkingPrompt = "";
    const code = await runInit({
      configPath: "/tmp/init-custom-thinking.toml", isTTY: true,
      ask: async prompt => {
        if (prompt.startsWith("Vault root")) return "/tmp/vault-test";
        if (prompt.startsWith("LLM provider")) return "5"; // custom
        if (prompt.startsWith("API base URL")) return "https://gateway.example/v1";
        if (prompt.startsWith("LLM API key")) return "test-key";
        if (prompt.startsWith("Model id")) return "my-model";
        if (prompt.startsWith("Enable thinking mode?")) { thinkingPrompt = prompt; return ""; }
        if (prompt.startsWith("Topic name")) return "My research";
        if (prompt.startsWith("Topic tag")) return "my-research";
        if (prompt.startsWith("Research direction")) return "photo-z methods";
        if (/fetch|connect|test chat|schedule/i.test(prompt)) return "n";
        return "";
      },
      readFile: async () => { throw Object.assign(new Error("missing"), { code: "ENOENT" }); },
      mkdir: async () => {}, writeFile: async (_path, text) => { body = text; },
      stdout: { write: () => {} }, stderr: { write: () => {} },
    });
    expect(code).toBe(0);
    expect(thinkingPrompt).toContain("(default: No)");
    expect(body).toContain("thinking_mode = false");
    expect(body).toContain('base_url = "https://gateway.example/v1"');
  });

  it("re-runs the chat test after going back and turning thinking off when the provider rejects the parameters", async () => {
    let body = ""; const errors: string[] = []; const out: string[] = []; const chats: boolean[] = [];
    let thinkingPrompts = 0;
    const code = await runInit({
      configPath: "/tmp/init-chat-test.toml", isTTY: true,
      ask: async prompt => {
        if (prompt.startsWith("Vault root")) return "/tmp/vault-test";
        if (prompt.startsWith("API base URL")) return "https://model.test/v1";
        if (prompt.startsWith("LLM API key")) return "test-key";
        if (prompt.startsWith("Test connection and load model list?")) return "y";
        if (prompt.startsWith("Model id")) return "gpt-x";
        if (prompt.startsWith("Enable thinking mode?")) { thinkingPrompts += 1; return thinkingPrompts === 1 ? "y" : "n"; }
        if (prompt.startsWith("Reasoning effort")) return "3";
        if (prompt.startsWith("Keep these settings anyway?")) return "n";
        if (prompt.startsWith("Topic name")) return "My research";
        if (prompt.startsWith("Topic tag")) return "my-research";
        if (prompt.startsWith("Research direction")) return "photo-z methods";
        return "";
      },
      fetchModels: async () => [],
      testChat: async (settings) => {
        chats.push(settings.thinkingMode);
        return settings.thinkingMode
          ? { success: false, error: "Unsupported parameter: reasoning_effort" }
          : { success: true };
      },
      readFile: async () => { throw Object.assign(new Error("missing"), { code: "ENOENT" }); },
      mkdir: async () => {}, writeFile: async (_path, text) => { body = text; },
      stdout: { write: t => out.push(String(t)) }, stderr: { write: t => errors.push(String(t)) },
    });
    expect(code).toBe(0);
    expect(chats).toEqual([true, false]);
    expect(errors.join(" ")).toContain("Chat test failed: Unsupported parameter: reasoning_effort");
    expect(errors.join(" ")).toContain("turn thinking mode off");
    expect(out.join(" ")).toContain("Chat OK");
    expect(body).toContain("thinking_mode = false");
  });

  it("passes the selected Anthropic provider to defaultFetchModels so /v1/models uses x-api-key instead of Bearer", async () => {
    const requests: Array<{ url: string; headers: Record<string, string> }> = [];
    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const headers = Object.fromEntries(
        Object.entries((init?.headers ?? {}) as Record<string, string>).map(([k, v]) => [k.toLowerCase(), v]),
      );
      requests.push({ url: String(input), headers });
      return new Response(JSON.stringify({ data: [{ id: "claude-sonnet-4-6" }] }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    });
    vi.stubGlobal("fetch", mockFetch);
    let body = "";
    try {
      const code = await runInit({
        configPath: "/tmp/init-anthropic-models.toml",
        isTTY: true,
        ask: async prompt => {
          if (prompt.startsWith("Vault root")) return "/tmp/vault-test";
          if (prompt.startsWith("LLM provider")) return "3"; // anthropic
          if (prompt.startsWith("API base URL")) return "https://api.anthropic.com/v1";
          if (prompt.startsWith("LLM API key")) return "sk-ant-test";
          if (prompt.startsWith("Test connection and load model list?")) return "y";
          if (prompt.startsWith("Model")) return "1";
          if (prompt.startsWith("Enable thinking mode?")) return "n";
          if (prompt.startsWith("Topic name")) return "My research";
          if (prompt.startsWith("Topic tag")) return "my-research";
          if (prompt.startsWith("Research direction")) return "alignment evaluations";
          if (/schedule/i.test(prompt)) return "n";
          return "";
        },
        testChat: async () => ({ success: true }),
        readFile: async () => { throw Object.assign(new Error("missing"), { code: "ENOENT" }); },
        mkdir: async () => {},
        writeFile: async (_path, text) => { body = text; },
        stdout: { write: () => {} },
        stderr: { write: () => {} },
      });
      expect(code).toBe(0);
    } finally {
      vi.unstubAllGlobals();
    }
    expect(requests).toHaveLength(1);
    expect(requests[0]!.url).toBe("https://api.anthropic.com/v1/models");
    expect(requests[0]!.headers["x-api-key"]).toBe("sk-ant-test");
    expect(requests[0]!.headers["anthropic-version"]).toBeTruthy();
    expect(requests[0]!.headers["authorization"]).toBeUndefined();
    expect(body).toContain('provider = "anthropic"');
    expect(body).toContain('model = "claude-sonnet-4-6"');
  });

  it.each([false, true])("steps back from email to thinking without looping when tryFetch is %s", async (tryFetch) => {
    let body = "";
    let emailVisits = 0;
    let thinkingVisits = 0;
    const chatTests = vi.fn(async () => ({ success: true }));
    const code = await runInit({
      configPath: "/tmp/init-email-back.toml",
      isTTY: true,
      ask: async (prompt) => {
        if (prompt.startsWith("Vault root")) return "/tmp/vault-test";
        if (prompt.startsWith("API base URL")) return "https://model.test/v1";
        if (prompt.startsWith("LLM API key")) return "test-key";
        if (prompt.startsWith("Test connection and load model list?")) return tryFetch ? "y" : "n";
        if (prompt.startsWith("Enable thinking mode?")) {
          thinkingVisits += 1;
          return thinkingVisits === 1 ? "y" : "n";
        }
        if (prompt.startsWith("Reasoning effort")) return "3";
        if (prompt.startsWith("Email digests")) {
          emailVisits += 1;
          return emailVisits === 1 ? "back" : "1";
        }
        if (prompt.startsWith("Research direction")) return "galaxy lensing";
        if (/schedule/i.test(prompt)) return "n";
        return "";
      },
      fetchModels: async () => ["m1"],
      testChat: chatTests,
      readFile: async () => { throw Object.assign(new Error("missing"), { code: "ENOENT" }); },
      mkdir: async () => {},
      writeFile: async (_path, text) => { body = text; },
      stdout: { write: () => {} },
      stderr: { write: () => {} },
    });
    expect(code).toBe(0);
    expect(emailVisits).toBe(2);
    expect(thinkingVisits).toBe(2);
    expect(body).toContain("thinking_mode = false");
    expect(chatTests).toHaveBeenCalledTimes(tryFetch ? 2 : 0);
  });

  it("validates schedule.on during init so invalid HH:MM input cannot brick config.toml", async () => {
    const times = ["9am", "25:00", "12:60", "9:30"];
    const errors: string[] = [];
    let body = "";
    const code = await runInit({
      configPath: "/tmp/init-schedule-validation.toml",
      isTTY: true,
      ask: async (prompt) => {
        if (prompt.startsWith("Vault root")) return "/tmp/vault-test";
        if (prompt.startsWith("API base URL")) return "https://model.test/v1";
        if (prompt.startsWith("LLM API key")) return "test-key";
        if (prompt.startsWith("Test connection and load model list?")) return "n";
        if (prompt.startsWith("Enable thinking mode?")) return "n";
        if (prompt.startsWith("Research direction")) return "neural scaling laws";
        if (prompt.startsWith("Prepare OS schedule")) return "y";
        if (prompt.startsWith("Daily run time HH:MM")) return times.shift() ?? "09:30";
        return "";
      },
      readFile: async () => { throw Object.assign(new Error("missing"), { code: "ENOENT" }); },
      mkdir: async () => {},
      writeFile: async (_path, text) => { body = text; },
      stdout: { write: () => {} },
      stderr: { write: (text) => errors.push(String(text)) },
    });
    expect(code).toBe(0);
    expect(times).toEqual([]);
    expect(errors.join(" ")).toContain("HH:MM");
    expect(errors.join(" ")).toContain("00:00 and 23:59");
    expect(body).toContain('on = "09:30"');
    const loaded = await loadCliConfig({
      configPath: "/tmp/init-schedule-validation.toml",
      readText: async () => body,
    });
    expect(loaded.scheduleIntent.enabled).toBe(true);
    expect(loaded.scheduleIntent.on).toBe("09:30");
    expect(loaded.settings.arxiv.topics[0]?.directions).toMatchObject([
      { text: "neural scaling laws", origin: "manual" },
    ]);
  });

});
