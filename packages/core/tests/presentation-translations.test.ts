import { describe, expect, it } from "vitest";
import { readingMessages } from "../src/presentation/reading-translations";
import { settingsMessages } from "../src/presentation/settings-translations";
import { DAILY_SUMMARY_FIELD_LABELS } from "../src/pipeline/daily-summary-rendering";
import { getBusinessSetting } from "../src/settings/schema";

describe("shared reading translations", () => {
  it("aligns the five structured summary labels with DAILY_SUMMARY_FIELD_LABELS", () => {
    const byZh = new Map(readingMessages.map(([zh, en]) => [zh, en]));
    const zhLabels = DAILY_SUMMARY_FIELD_LABELS.zh;
    const enLabels = new Map(DAILY_SUMMARY_FIELD_LABELS.en);

    for (const [field, zhLabel] of zhLabels) {
      expect(byZh.get(zhLabel), field).toBe(enLabels.get(field));
    }
  });

  it("provides an English translation for the failed_permanent calendar stop message", () => {
    const entry = readingMessages.find(([zh]) => zh === "生成已停止，修正设置后可以手动重试。");
    expect(entry).toBeDefined();
    expect(entry![1]).not.toMatch(/[\u4e00-\u9fff]/);
    expect(entry![1]).toContain("Generation stopped");
  });
});

describe("shared settings translations", () => {
  it("uses title-and-abstract copy (ADR 0013) with no stale full-text remote embedding messages", () => {
    for (const [zh, en] of settingsMessages) {
      expect(zh).not.toContain("全文会发送到远端");
      expect(zh).not.toContain("全文发送到嵌入");
      expect(en).not.toMatch(/full text leaves this device|Remote sends full text/i);
    }
  });

  it("uses host-neutral model API copy without DSH / Claude Code host leaks", () => {
    for (const [zh, en] of settingsMessages) {
      expect(zh).not.toContain("DSH / Claude Code");
      expect(en).not.toContain("DSH / Claude Code");
    }
    const modelApi = settingsMessages.find(
      ([zh]) => zh === "模型 API 独立配置，仅用于 arXiv Daily。密钥留空保留现有值。",
    );
    expect(modelApi).toBeDefined();
    expect(modelApi![1]).toContain("independent");
  });

  it("translates the host-neutral schema descriptions for detailProfile and tickInterval", () => {
    const byEn = new Map(settingsMessages.map(([zh, en]) => [en, zh]));
    expect(byEn.get(getBusinessSetting("detailProfile").description)).toBeTruthy();
    expect(byEn.get(getBusinessSetting("tickInterval").description)).toBeTruthy();
  });
});
