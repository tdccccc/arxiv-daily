import { afterEach, describe, expect, it, vi } from "vitest";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { parse, stringify } from "smol-toml";
import { loadCliConfig } from "../src/config";
import {
  inferLlmProviderFromBaseUrl,
  resolveWorkbenchLlmProvider,
} from "../src/workbench/llm-provider";
import { readWorkbenchSettings } from "../src/workbench/settings";
import { performSettingsAction } from "../src/workbench/settings-actions";
import { patchWorkbenchBusinessSettings } from "../src/workbench/settings-adapter";

const roots: string[] = [];
afterEach(async () => {
  await Promise.all(roots.splice(0).map(root => fs.rm(root, { recursive: true, force: true })));
});

async function writeConfigFixture(llm: Record<string, unknown>) {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), "workbench-llm-provider-"));
  roots.push(root);
  const configPath = path.join(root, "config.toml");
  const vaultRoot = path.join(root, "vault");
  await fs.mkdir(vaultRoot, { recursive: true });
  const toml = stringify({
    schema_version: 1,
    vault_root: vaultRoot,
    llm: {
      api_key: "sk-test-secret",
      provider: "deepseek",
      base_url: "https://api.deepseek.com/v1",
      model: "deepseek-chat",
      ...llm,
    },
    arxiv: {
      categories: ["cs.AI"],
      timezone: "Asia/Shanghai",
      topics: [{ id: "t1", name: "Agents", tag: "agents", description: "Research agents", detail: false }],
    },
  });
  await fs.writeFile(configPath, toml, { mode: 0o600 });
  const config = await loadCliConfig({ configPath });
  return { root, configPath, vaultRoot, config };
}

describe("workbench LLM provider inference", () => {
  it.each([
    ["https://api.anthropic.com/v1", "anthropic"],
    ["HTTPS://API.ANTHROPIC.COM/v1/", "anthropic"],
    ["https://api.openai.com/v1", "openai"],
    ["https://api.deepseek.com/v1", "deepseek"],
    ["https://open.bigmodel.cn/api/paas/v4", "zhipu"],
    ["https://gateway.example/v1", undefined],
    ["", undefined],
    ["not-a-url", undefined],
  ] as const)("infers %s -> %s", (baseUrl, expected) => {
    expect(inferLlmProviderFromBaseUrl(baseUrl)).toBe(expected);
  });

  it("resolves known hosts, sets custom on changed unknown hosts, and keeps provider when unknown host is unchanged", () => {
    expect(resolveWorkbenchLlmProvider({
      baseUrl: "https://api.anthropic.com/v1",
      previousBaseUrl: "https://api.deepseek.com/v1",
      currentProvider: "deepseek",
    })).toBe("anthropic");

    expect(resolveWorkbenchLlmProvider({
      baseUrl: "https://gateway.example/v1",
      previousBaseUrl: "https://api.deepseek.com/v1",
      currentProvider: "deepseek",
    })).toBe("custom");

    expect(resolveWorkbenchLlmProvider({
      baseUrl: "https://gateway.example/",
      previousBaseUrl: "https://gateway.example",
      currentProvider: "openai",
    })).toBe("openai");
  });

  it.each([
    ["https://api.anthropic.com/v1", "anthropic"],
    ["https://api.openai.com/v1", "openai"],
    ["https://open.bigmodel.cn/api/paas/v4", "zhipu"],
  ] as const)("patches provider to %s when first-run baseUrl is %s even with stale deepseek provider", (baseUrl, expectedProvider) => {
    const doc: Record<string, unknown> = {};
    patchWorkbenchBusinessSettings(doc, { baseUrl, provider: "deepseek" }, null);
    expect((doc.llm as Record<string, unknown>).provider).toBe(expectedProvider);
    expect((doc.llm as Record<string, unknown>).base_url).toBe(baseUrl);
  });

  it("patches provider to custom when baseUrl switches from a known host to an unrecognized host with stale provider", async () => {
    const { config, configPath } = await writeConfigFixture({
      provider: "anthropic",
      base_url: "https://api.anthropic.com/v1",
      model: "claude-sonnet-4-6",
    });
    const doc = parse(await fs.readFile(configPath, "utf8")) as Record<string, unknown>;
    patchWorkbenchBusinessSettings(
      doc,
      { baseUrl: "https://my-proxy.example/v1", provider: "anthropic" },
      config,
    );
    expect((doc.llm as Record<string, unknown>).provider).toBe("custom");
    expect((doc.llm as Record<string, unknown>).base_url).toBe("https://my-proxy.example/v1");
  });

  it("preserves provider when editing an unrelated field on an unchanged custom baseUrl with trailing slash difference", async () => {
    const { config, configPath } = await writeConfigFixture({
      provider: "openai",
      base_url: "https://my-proxy.example",
      model: "old-model",
    });
    const view = await readWorkbenchSettings(configPath);
    expect(view.values.baseUrl).toBe("https://my-proxy.example/");
    expect(view.values.provider).toBe("openai");

    const doc = parse(await fs.readFile(configPath, "utf8")) as Record<string, unknown>;
    patchWorkbenchBusinessSettings(
      doc,
      { baseUrl: view.values.baseUrl, provider: view.values.provider, model: "new-model" },
      config,
    );
    expect((doc.llm as Record<string, unknown>).provider).toBe("openai");
    expect((doc.llm as Record<string, unknown>).base_url).toBe("https://my-proxy.example");
    expect((doc.llm as Record<string, unknown>).model).toBe("new-model");
  });

  it("still rejects invalid credentials or query strings on an otherwise matching baseUrl", async () => {
    const { config, configPath } = await writeConfigFixture({
      provider: "openai",
      base_url: "https://my-proxy.example",
      model: "old-model",
    });
    const doc = parse(await fs.readFile(configPath, "utf8")) as Record<string, unknown>;
    expect(() => patchWorkbenchBusinessSettings(
      doc,
      { baseUrl: "https://user:secret@my-proxy.example", provider: "openai" },
      config,
    )).toThrow("Invalid llm.baseUrl");
    expect(() => patchWorkbenchBusinessSettings(
      doc,
      { baseUrl: "https://my-proxy.example?token=secret", provider: "openai" },
      config,
    )).toThrow("Invalid llm.baseUrl");
  });

  it("projects Anthropic provider when reading a stale config and uses Anthropic headers when listing models", async () => {
    const { config, configPath } = await writeConfigFixture({
      provider: "deepseek",
      base_url: "https://api.anthropic.com/v1",
      api_key: "sk-ant-workbench",
      model: "claude-sonnet-4-6",
    });
    const view = await readWorkbenchSettings(configPath);
    expect(view.values.provider).toBe("anthropic");

    const request = vi.fn(async () => ({
      status: 200,
      bodyText: JSON.stringify({ data: [{ id: "claude-opus-4-7" }, { id: "claude-sonnet-4-6" }] }),
      headers: {},
    }));
    const io = { stdout: { write: vi.fn() }, stderr: { write: vi.fn() } };
    const result = await performSettingsAction(
      config,
      { action: "models" },
      io,
      new AbortController().signal,
      { http: { request } },
    );
    expect(result.models).toEqual(["claude-opus-4-7", "claude-sonnet-4-6"]);
    const call = request.mock.calls[0]![0] as { url: string; headers?: Record<string, string> };
    expect(call.url).toBe("https://api.anthropic.com/v1/models");
    expect(call.headers?.["x-api-key"]).toBe("sk-ant-workbench");
    expect(call.headers?.["anthropic-version"]).toBeTruthy();
    expect(call.headers?.["Authorization"]).toBeUndefined();
  });
});
