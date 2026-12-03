import { describe, it, expect } from "vitest";
import { renderPrompt } from "../src/prompts/render";

describe("renderPrompt", () => {
  it("substitutes {{var}} placeholders", () => {
    expect(renderPrompt("a {{x}} b {{y}}", { x: "1", y: "2" })).toBe("a 1 b 2");
  });

  it("leaves single braces (JSON examples) untouched", () => {
    expect(renderPrompt('{"papers": [{{tag}}]}', { tag: "T" })).toBe(
      '{"papers": [T]}',
    );
  });

  it("throws on an unfilled placeholder", () => {
    expect(() => renderPrompt("a {{missing}}", { x: "1" })).toThrow(/missing/);
  });

  it("allows substituted values containing {{word}} without crashing or double-substituting", () => {
    expect(
      renderPrompt("Topic: {{topic}}\nDirection: {{direction}}", {
        topic: "Prompting with {{jinja_var}} and {{direction}}",
        direction: "LaTeX math \\frac{{x}}{{y}} and $& literal",
      }),
    ).toBe(
      "Topic: Prompting with {{jinja_var}} and {{direction}}\nDirection: LaTeX math \\frac{{x}}{{y}} and $& literal",
    );
  });

  it("still throws on an unfilled template placeholder even when other values contain {{word}}", () => {
    expect(() =>
      renderPrompt("Topic: {{topic}} {{missing}}", {
        topic: "{{ok}}",
      }),
    ).toThrow(/\{\{missing\}\}/);
  });

  it("rejects inherited Object.prototype keys as unfilled placeholders", () => {
    expect(() => renderPrompt("a {{toString}}", { x: "1" })).toThrow(/\{\{toString\}\}/);
  });
});
