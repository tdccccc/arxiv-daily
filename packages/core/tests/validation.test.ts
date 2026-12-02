import { describe, it, expect } from "vitest";
import {
  validateLlmConfig,
  validateFilterConfig,
  validateScheduleConfig,
  validateVaultRelativeDirectory,
  validateEmbeddingConfig,
  validateLocalPdfParserSidecarConfig,
} from "../src/settings/validation";
import { DEFAULT_SETTINGS } from "../src/settings/defaults";
import type { PluginSettings } from "../src/settings/types";
import { normalizeTopic } from "../src/settings/topics";

function makeSettings(overrides: Partial<PluginSettings> = {}): PluginSettings {
  return {
    ...DEFAULT_SETTINGS,
    ...overrides,
    llm: { ...DEFAULT_SETTINGS.llm, ...(overrides.llm ?? {}) },
    arxiv: { ...DEFAULT_SETTINGS.arxiv, ...(overrides.arxiv ?? {}) },
    output: { ...DEFAULT_SETTINGS.output, ...(overrides.output ?? {}) },
    email: { ...DEFAULT_SETTINGS.email, ...(overrides.email ?? {}) },
    pdfParserSidecar: {
      ...DEFAULT_SETTINGS.pdfParserSidecar,
      ...(overrides.pdfParserSidecar ?? {}),
    },
  };
}

describe("validateVaultRelativeDirectory", () => {
  it("trims and canonicalizes safe Unicode nested paths", () => {
    expect(validateVaultRelativeDirectory("  研究 资料\\每日论文  ")).toEqual({
      ok: true,
      value: "研究 资料/每日论文",
    });
  });

  it("normalizes canonically equivalent Unicode paths to NFC", () => {
    expect(validateVaultRelativeDirectory("Cafe\u0301/papers")).toEqual({
      ok: true,
      value: "Café/papers",
    });
  });

  it.each([
    "",
    "../papers",
    "daily/./papers",
    "/tmp/papers",
    "C:\\papers",
    "\\\\server\\share",
    "file:papers",
    ".obsidian/plugins",
    "papers?bad",
    "papers\u0000bad",
    "CON",
    "aux.txt/papers",
    "papers/COM1",
    "papers/lpt9.md",
  ])("rejects unsafe path %j", (value) => {
    expect(validateVaultRelativeDirectory(value).ok).toBe(false);
  });
});

describe("validateLlmConfig", () => {
  it("flags empty API key", () => {
    const r = validateLlmConfig(makeSettings({ llm: { ...DEFAULT_SETTINGS.llm, apiKey: "" } }));
    expect(r.ok).toBe(false);
    expect(r.reasons.join("; ")).toMatch(/api key/i);
  });

  it("flags whitespace-only API key", () => {
    const r = validateLlmConfig(makeSettings({ llm: { ...DEFAULT_SETTINGS.llm, apiKey: "   " } }));
    expect(r.ok).toBe(false);
  });

  it("flags empty base URL", () => {
    const r = validateLlmConfig(makeSettings({ llm: { ...DEFAULT_SETTINGS.llm, apiKey: "x", baseUrl: "" } }));
    expect(r.ok).toBe(false);
    expect(r.reasons.join("; ")).toMatch(/base url/i);
  });

  it("flags empty model", () => {
    const r = validateLlmConfig(makeSettings({ llm: { ...DEFAULT_SETTINGS.llm, apiKey: "x", model: "" } }));
    expect(r.ok).toBe(false);
    expect(r.reasons.join("; ")).toMatch(/model/i);
  });

  it("passes with all LLM fields populated", () => {
    const r = validateLlmConfig(
      makeSettings({ llm: { ...DEFAULT_SETTINGS.llm, apiKey: "sk-x", baseUrl: "https://x", model: "gpt-x" } }),
    );
    expect(r.ok).toBe(true);
    expect(r.reasons).toEqual([]);
  });

  it("does not require topics", () => {
    const r = validateLlmConfig(
      makeSettings({
        llm: { ...DEFAULT_SETTINGS.llm, apiKey: "x" },
        arxiv: { ...DEFAULT_SETTINGS.arxiv, topics: [] },
      }),
    );
    expect(r.ok).toBe(true);
  });
});

describe("validateFilterConfig", () => {
  it("flags empty topics", () => {
    const r = validateFilterConfig(
      makeSettings({
        llm: { ...DEFAULT_SETTINGS.llm, apiKey: "x" },
        arxiv: { ...DEFAULT_SETTINGS.arxiv, topics: [] },
      }),
    );
    expect(r.ok).toBe(false);
    expect(r.reasons.join("; ")).toMatch(/topic/i);
  });

  // ADR 0010 §1 let a connected library with eligible confirmed directions
  // stand in for a hand-written topic, because those directions drove a
  // classifier of their own. That classifier retired with the profile document
  // (ADR 0012 / ADR 0014), so a topic is the only thing that can select a paper
  // and a run without one is refused however rich the library is.
  it("refuses a run without topics no matter what the library holds", () => {
    const r = validateFilterConfig(
      makeSettings({
        llm: { ...DEFAULT_SETTINGS.llm, apiKey: "x" },
        arxiv: { ...DEFAULT_SETTINGS.arxiv, topics: [] },
      }),
      {},
    );
    expect(r.ok).toBe(false);
    expect(r.reasons).toContain("No research topics defined");
    expect(r.reasons.join("; ")).not.toMatch(/library/i);
  });

  it("keeps the topic-only wording when no library is involved", () => {
    // The CLI product has no personal library and passes nothing: its refusal
    // must stay exactly what it is today.
    const settings = makeSettings({
      llm: { ...DEFAULT_SETTINGS.llm, apiKey: "x" },
      arxiv: { ...DEFAULT_SETTINGS.arxiv, topics: [] },
    });
    expect(validateFilterConfig(settings).reasons).toContain("No research topics defined");
    expect(validateFilterConfig(settings).reasons)
      .toEqual(validateFilterConfig(settings, {}).reasons);
    expect(validateFilterConfig(settings, { library: { connected: false, eligibleDirections: 0 } }).reasons)
      .toContain("No research topics defined");
  });

  it("combines LLM and topics reasons", () => {
    const r = validateFilterConfig(
      makeSettings({
        llm: { ...DEFAULT_SETTINGS.llm, apiKey: "" },
        arxiv: { ...DEFAULT_SETTINGS.arxiv, topics: [] },
      }),
    );
    expect(r.ok).toBe(false);
    expect(r.reasons.length).toBeGreaterThanOrEqual(2);
  });

  it("passes with both LLM and topics populated", () => {
    const r = validateFilterConfig(
      makeSettings({
        llm: { ...DEFAULT_SETTINGS.llm, apiKey: "x" },
        arxiv: {
          ...DEFAULT_SETTINGS.arxiv,
          topics: [normalizeTopic({ id: "t", name: "T", tag: "t", directions: [{ id: "d", text: "x", origin: "manual" }], detail: false })],
        },
      }),
    );
    expect(r.ok).toBe(true);
  });

  it("flags empty and duplicate arXiv categories", () => {
    const r = validateFilterConfig(
      makeSettings({
        llm: { ...DEFAULT_SETTINGS.llm, apiKey: "x" },
        arxiv: {
          ...DEFAULT_SETTINGS.arxiv,
          categories: ["astro-ph", " ", "astro-ph"],
          topics: [normalizeTopic({ id: "t", name: "T", tag: "t", directions: [{ id: "d", text: "x", origin: "manual" }], detail: false })],
        },
      }),
    );
    expect(r.ok).toBe(false);
    expect(r.reasons.join("; ")).toMatch(/arXiv category is empty/);
    expect(r.reasons.join("; ")).toMatch(/Duplicate arXiv category: astro-ph/);
  });

  it("flags output directories that collide portably", () => {
    const r = validateFilterConfig(
      makeSettings({
        llm: { ...DEFAULT_SETTINGS.llm, apiKey: "x" },
        output: {
          ...DEFAULT_SETTINGS.output,
          dailyDir: "Café/Notes",
          papersDir: "CAFE\u0301/notes",
        },
      }),
    );
    expect(r.reasons.join("; ")).toMatch(/must be different/i);
  });

  it("flags invalid link style", () => {
    const r = validateFilterConfig(
      makeSettings({
        llm: { ...DEFAULT_SETTINGS.llm, apiKey: "x" },
        arxiv: {
          ...DEFAULT_SETTINGS.arxiv,
          topics: [normalizeTopic({ id: "t", name: "T", tag: "t", directions: [{ id: "d", text: "x", origin: "manual" }], detail: false })],
        },
        output: {
          ...DEFAULT_SETTINGS.output,
          linkStyle: "absolute" as any,
        },
      }),
    );
    expect(r.ok).toBe(false);
    expect(r.reasons.join("; ")).toMatch(/Invalid link style: absolute/);
  });

  it("flags invalid summary language", () => {
    const r = validateFilterConfig(
      makeSettings({
        llm: { ...DEFAULT_SETTINGS.llm, apiKey: "x" },
        arxiv: {
          ...DEFAULT_SETTINGS.arxiv,
          topics: [normalizeTopic({ id: "t", name: "T", tag: "t", directions: [{ id: "d", text: "x", origin: "manual" }], detail: false })],
        },
        output: {
          ...DEFAULT_SETTINGS.output,
          summaryLanguage: "fr" as any,
        },
      }),
    );
    expect(r.ok).toBe(false);
    expect(r.reasons.join("; ")).toMatch(/Invalid summary language: fr/);
  });

  it("flags empty topic fields", () => {
    const r = validateFilterConfig(
      makeSettings({
        llm: { ...DEFAULT_SETTINGS.llm, apiKey: "x" },
        arxiv: {
          ...DEFAULT_SETTINGS.arxiv,
          topics: [{ id: "t", name: " ", tag: "", description: " ", directions: [], detail: false }],
        },
      }),
    );
    expect(r.ok).toBe(false);
    expect(r.reasons.join("; ")).toMatch(/name is empty/i);
    expect(r.reasons.join("; ")).toMatch(/tag is empty/i);
    expect(r.reasons.join("; ")).toMatch(/has no directions/i);
  });

  /**
   * P3: a topic with no directions has nothing for the classifier to judge
   * against, so the check must say that rather than name the `description`
   * shadow the researcher never edits directly.
   */
  it("says a topic has no directions rather than naming the shadow field", () => {
    const r = validateFilterConfig(
      makeSettings({
        llm: { ...DEFAULT_SETTINGS.llm, apiKey: "x" },
        arxiv: {
          ...DEFAULT_SETTINGS.arxiv,
          topics: [normalizeTopic({ id: "t", name: "Topic", tag: "topic", directions: [], detail: false })],
        },
      }),
    );
    expect(r.ok).toBe(false);
    expect(r.reasons.join("; ")).toMatch(/has no directions/i);
    expect(r.reasons.join("; ")).not.toMatch(/description/i);
  });

  it("flags duplicate topic tags", () => {
    const r = validateFilterConfig(
      makeSettings({
        llm: { ...DEFAULT_SETTINGS.llm, apiKey: "x" },
        arxiv: {
          ...DEFAULT_SETTINGS.arxiv,
          topics: [
            { id: "t1", name: "One", tag: "same", description: "x", detail: false },
            { id: "t2", name: "Two", tag: "same", description: "y", detail: false },
          ],
        },
      }),
    );
    expect(r.ok).toBe(false);
    expect(r.reasons.join("; ")).toMatch(/duplicate topic tag: same/i);
  });
});

describe("validateFilterConfig topic constraints of the daily report", () => {
  const withTopics = (topics: ReturnType<typeof normalizeTopic>[]) => validateFilterConfig(makeSettings({
    llm: { ...DEFAULT_SETTINGS.llm, apiKey: "x" },
    arxiv: { ...DEFAULT_SETTINGS.arxiv, topics },
  }));
  const topic = (name: string, tag: string, directions: string[] = ["a direction"]) => normalizeTopic({
    id: tag, name, tag, detail: false, directions: directions.map((text, i) => ({ id: `d${i}`, text, origin: "manual" })),
  });

  it("names the topics that share a display name", () => {
    const r = withTopics([topic("Photo-z", "photo-z"), topic("Other", "other"), topic("Photo-z", "photo-z-2")]);

    expect(r.ok).toBe(false);
    expect(r.reasons).toEqual(['Topics 1 and 3 are both named "Photo-z"; give each topic its own name']);
  });

  it("leaves names that only differ in case alone: the report keeps them apart", () => {
    expect(withTopics([topic("Photo-z", "a"), topic("photo-z", "b")]).ok).toBe(true);
  });

  it("compares names the way the report does: exactly, so a stray space is not a duplicate", () => {
    expect(withTopics([topic("Photo-z", "a"), topic("Photo-z ", "b")]).ok).toBe(true);
  });

  it("measures a tag as it is stored, spaces included", () => {
    const padded = topic("Padded", "t".repeat(119));
    padded.tag = `${padded.tag}  `;

    expect(withTopics([padded]).reasons).toEqual(['Topic 1 "Padded" tag is 121 characters long; the limit is 120, shorten the topic name']);
  });

  it("names the topic and the direction whose text is too long for the report", () => {
    const r = withTopics([
      topic("Short", "short"),
      topic("Photo-z", "photo-z", ["fine", "also fine", "x".repeat(1001)]),
    ]);

    expect(r.ok).toBe(false);
    expect(r.reasons).toEqual(['Topic 2 "Photo-z" direction 3 is 1001 characters long; the limit is 1000, shorten it']);
  });

  it("accepts the longest direction and tag the report can carry", () => {
    expect(withTopics([topic("Long", "t".repeat(120), ["x".repeat(1000)])]).ok).toBe(true);
  });

  it("flags a tag that no longer fits the report", () => {
    const r = withTopics([topic("A very long name", "t".repeat(121))]);

    expect(r.reasons).toEqual(['Topic 1 "A very long name" tag is 121 characters long; the limit is 120, shorten the topic name']);
  });

  it("shortens a long display name in the message", () => {
    const name = "N".repeat(200);
    const r = withTopics([topic(name, "a"), topic(name, "b")]);

    expect(r.reasons).toHaveLength(1);
    expect(r.reasons[0]!.length).toBeLessThan(120);
    expect(r.reasons[0]).toContain("…");
  });

  it("flags a direction id the report cannot carry", () => {
    const bad = normalizeTopic({
      id: "a", name: "A", tag: "a", detail: false,
      directions: [{ id: "i".repeat(129), text: "fine", origin: "manual" }],
    });

    expect(withTopics([bad]).reasons).toEqual(['Topic 1 "A" direction 1 has an id of 129 characters; the limit is 128']);
  });

  it("reports every problem in one pass", () => {
    const r = withTopics([
      topic("Dup", "dup", ["x".repeat(1200)]),
      topic("Dup", "t".repeat(130)),
    ]);

    expect(r.reasons).toHaveLength(3);
  });

  it.each(["skip", "SKIP", "  Skip  "])("rejects the reserved %j topic tag", (reservedTag) => {
    const r = withTopics([topic("Skip Connections", reservedTag)]);

    expect(r.ok).toBe(false);
    expect(r.reasons).toEqual([
      `Topic 1 tag "${reservedTag.trim()}" is reserved for skipped papers; choose another tag`,
    ]);
  });

  it("allows tags that merely contain or extend 'skip'", () => {
    expect(withTopics([topic("Skip", "skip-topic"), topic("Skip Connections", "skip-connections")]).ok).toBe(true);
  });
});

describe("advanced default char limits", () => {
  it("uses the relaxed extraction budgets", () => {
    expect(DEFAULT_SETTINGS.advanced.paperCharLimit).toBe(100_000);
    expect(DEFAULT_SETTINGS.advanced.sectionCharLimit).toBe(16_000);
  });
});

describe("schedule defaults", () => {
  it("uses a default run window from 09:00 to 18:00", () => {
    expect(DEFAULT_SETTINGS.schedule.runAtLocal).toBe("09:00");
    expect(DEFAULT_SETTINGS.schedule.runUntilLocal).toBe("18:00");
  });

  it("rejects overnight scheduler windows", () => {
    const r = validateScheduleConfig(
      makeSettings({
        schedule: {
          ...DEFAULT_SETTINGS.schedule,
          runAtLocal: "22:00",
          runUntilLocal: "06:00",
        },
      }),
    );

    expect(r.ok).toBe(false);
    expect(r.reasons.join("; ")).toMatch(/run window/i);
  });
});

describe("validateEmbeddingConfig", () => {
  it("passes in local mode without any remote fields", () => {
    const r = validateEmbeddingConfig(makeSettings({ embedding: { ...DEFAULT_SETTINGS.embedding, mode: "local" } }));
    expect(r.ok).toBe(true);
  });

  it("requires the remote fields when mode is remote", () => {
    const r = validateEmbeddingConfig(makeSettings({ embedding: { ...DEFAULT_SETTINGS.embedding, mode: "remote" } }));
    expect(r.ok).toBe(false);
    expect(r.reasons).toEqual(
      expect.arrayContaining(["Embedding Base URL is empty", "Embedding API Key is empty", "Embedding Model is empty"]),
    );
  });

  it("rejects a non-positive dimension in remote mode", () => {
    const r = validateEmbeddingConfig(makeSettings({
      embedding: {
        mode: "remote",
        provider: "openai",
        baseUrl: "https://api.openai.com/v1",
        apiKey: "sk-embed",
        model: "text-embedding-3-small",
        dimension: 0,
      },
    }));
    expect(r.reasons).toContain("Embedding dimension must be a positive integer");
  });

  it("passes with a complete remote configuration", () => {
    const r = validateEmbeddingConfig(makeSettings({
      embedding: {
        mode: "remote",
        provider: "openai",
        baseUrl: "https://api.openai.com/v1",
        apiKey: "sk-embed",
        model: "text-embedding-3-small",
        dimension: 1536,
      },
    }));
    expect(r.ok).toBe(true);
  });
});

describe("validateLocalPdfParserSidecarConfig", () => {
  it("accepts the disabled loopback default without enabling a sidecar", () => {
    expect(validateLocalPdfParserSidecarConfig(makeSettings())).toEqual({ ok: true, reasons: [] });
  });

  it("requires same-origin literal loopback endpoints when enabled", () => {
    const r = validateLocalPdfParserSidecarConfig(makeSettings({
      pdfParserSidecar: {
        enabled: true,
        capabilitiesUrl: "http://127.0.0.1:5001/v1/capabilities",
        parseUrl: "http://127.0.0.1:5002/v1/parse",
      },
    }));

    expect(r.ok).toBe(false);
    expect(r.reasons.join(" ")).toMatch(/same.*origin/i);
  });

  it("rejects a non-loopback parser endpoint", () => {
    const r = validateLocalPdfParserSidecarConfig(makeSettings({
      pdfParserSidecar: {
        enabled: true,
        capabilitiesUrl: "https://parser.example/v1/capabilities",
        parseUrl: "https://parser.example/v1/parse",
      },
    }));

    expect(r.ok).toBe(false);
    expect(r.reasons.join(" ")).toMatch(/loopback/i);
  });
});
