import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { assembleDailySummary, DEFAULT_SETTINGS } from "@arxiv-daily/core";
import { describe, expect, it } from "vitest";
import { DEFAULT_CLI_SCHEDULE } from "../src/config";
import { WorkbenchDocuments } from "../src/workbench/documents";
import { describeMarkdown, renderInlineMarkdown, renderMarkdown } from "../src/workbench/markdown";

describe("workbench Markdown reading", () => {
  it.each([
    String.raw`\begin{equation}![](https://tracker.invalid/pixel)\end{equation}`,
    String.raw`\(![](https://tracker.invalid/pixel)\)`,
    String.raw`\[![](https://tracker.invalid/pixel)\]`,
    "$ ![](https://tracker.invalid/pixel)$",
    "$![](https://tracker.invalid/pixel) $",
    "$![](https://tracker.invalid/pixel)$2",
  ])("renders assembled untrusted math-like prose without image elements: %s", hostile => {
    const report = assembleDailySummary({
      dateStr: "2026-10-24", arxivSettings: { ...DEFAULT_SETTINGS.arxiv,
        topics: [{ id: "methods", name: "Methods", tag: "methods", description: "", detail: false }] },
      slots: [{ paper: { id: "2610.12345", title: hostile, authors: "Author", category: "methods", sourceSections: "Abstract", isDetail: false },
        result: { kind: "fallback", reasonCode: "validation-exhausted", attempts: 1, originalAbstract: hostile } }],
    });
    expect(renderMarkdown(report).html).not.toMatch(/<img\b/);
  });

  it("reads writer frontmatter without displaying it and preserves ordinary article formatting", () => {
    const result = renderMarkdown('---\ntitle: "A \\"quoted\\" title"\nauthors: "Ada, Bob"\narxiv_id: "2609.12345"\npublished: "[[arxiv-daily/daily/2026-10-01|2026-10-01]]"\ntags: [arxiv, paper]\n---\n\n# Article\n\n**Evidence** and `code`.\n\n| Method | Score |\n| --- | --- |\n| Ours | 42 |\n\n```js\nconst x = "<script>";\n```');
    expect(result.metadata).toMatchObject({ title: 'A "quoted" title', authors: "Ada, Bob", arxiv_id: "2609.12345", published: "[[arxiv-daily/daily/2026-10-01|2026-10-01]]" });
    expect(result.title).toBe('A "quoted" title');
    expect(result.html).not.toContain("tags:");
    expect(result.html).toContain("<strong>Evidence</strong>");
    expect(result.html).toContain("<table>");
    expect(result.html).toContain('class="language-js"');
    expect(result.html).toContain("&lt;script&gt;");
  });

  it("provides stable unique Unicode headings and an article title fallback", () => {
    const source = "# 研究问题\n\n## 方法 **设计**\n\n## 方法 **设计**\n\n## 方法 设计-2\n\n## !!!";
    const result = renderMarkdown(source);
    expect(result.title).toBe("研究问题");
    expect(result.headings.map(h => h.title)).toEqual(["研究问题", "方法 设计", "方法 设计", "方法 设计-2", "!!!"]);
    expect(new Set(result.headings.map(h => h.id)).size).toBe(5);
    expect(result.headings[0]).toMatchObject({ id: "研究问题", level: 1 });
    expect(renderMarkdown(source).headings).toEqual(result.headings);
    for (const heading of result.headings) expect(result.html).toContain(`id="${heading.id}"`);
  });

  it("renders inline and display scientific math while leaving code intact", () => {
    const result = renderMarkdown("# Science\n\nValue $x^2 + \\alpha$.\n\n$$\n\\frac{a}{b}\n$$\n\n`$not_math$`\n\n```text\n$$not_math$$\n```\n\nCost is $5 and $10.");
    expect(result.html).toContain('class="katex"');
    expect(result.html).toContain('class="katex-display"');
    expect(result.html).toContain("<code>$not_math$</code>");
    expect(result.html).toContain("$$not_math$$");
    expect(result.html).toContain("Cost is $5 and $10.");
    expect(result.html).toContain("<math");
  });

  it("renders standalone display environments across blank lines without Markdown interference", () => {
    for (const [open, close] of [["$$", "$$"], ["\\[", "\\]"]]) {
      const result = renderMarkdown(`Before\n${open}\n\\begin{aligned}\na &= b \\\\\n\n c &= \\begin{pmatrix}1 & 2 \\\\ 3 & 4\\end{pmatrix}\n\\end{aligned}\n${close}\nAfter`);
      expect(result.html.match(/class="katex-display"/g)).toHaveLength(1);
      expect(result.html).not.toContain("katex-error");
      expect(result.html).toContain("<annotation encoding=\"application/x-tex\">");
      expect(result.html).toMatch(/<p>Before<\/p>\s*<span class="katex-display"/);
      expect(result.html).toMatch(/<\/span>\s*<p>After<\/p>/);
    }
  });

  it("renders safe inline previews through the same math and link contract", () => {
    const html = renderInlineMarkdown(String.raw`**Mass** $M_\odot$ and \(x^2\) [web](https://example.com) <img src=x onerror=alert(1)>`, { resolveLink: () => null });
    expect(html).toContain("<strong>Mass</strong>");
    expect(html.match(/class="katex"/g)).toHaveLength(2);
    expect(html).not.toContain("<p>");
    expect(html).not.toContain("<a ");
    expect(html).not.toContain("<img");
  });

  it("preserves escaped delimiters, code, currency and unmatched math", () => {
    const source = String.raw`Escaped \$x\$ and \\(x\\), costs $5 and $10; unmatched $x.

` + "`$x$` and `\\(x\\)`\n\n```latex\n$$x$$\n```\n\n    $$x$$\n";
    const html = renderMarkdown(source).html;
    expect(html).not.toContain('class="katex"');
    expect(html).toContain("costs $5 and $10; unmatched $x.");
    expect(html).toContain("<code>$x$</code>");
    expect(html).toContain('class="language-latex"');
    expect(html).toContain("$$x$$");
  });

  it("supports display math inside lists and quotes without consuming following blocks", () => {
    const result = renderMarkdown("> $$\n> \\begin{aligned}x &= y \\\\\n>\n> y &= z\\end{aligned}\n> $$\n\n- Formula:\n\n  \\[\n  x^2\n\n  + y^2\n  \\]\n- Next item\n\nOutside");
    expect(result.html.match(/class="katex-display"/g)).toHaveLength(2);
    expect(result.html).not.toContain("katex-error");
    expect(result.html).toMatch(/<li>\s*<p>Next item<\/p>\s*<\/li>/);
    expect(result.html).toContain("<p>Outside</p>");
  });

  it("keeps unsupported and unclosed display syntax readable", () => {
    const html = renderMarkdown("$$\n\\unknowncommand{x}\n$$\n\nUnclosed:\n\\[\nx^2\n\nEnd").html;
    expect(html).toContain("unknowncommand");
    expect(html).toContain("x^2");
    expect(html).toContain("<p>End</p>");
    expect(html).not.toContain("undefined");
  });

  it("shares safe link and math policies in inline previews", () => {
    const html = renderInlineMarkdown(String.raw`[web](https://example.com) [bad](safe) $\href{https://example.com}{hidden}$ $\htmlClass{evil}{x}$`, { resolveLink: (target) => target === "safe" ? "javascript:alert(1)" : target });
    expect(html).toContain('href="https://example.com" target="_blank" rel="noopener noreferrer"');
    expect(html.match(/<a /g)).toHaveLength(1);
    expect(html).not.toContain('href="javascript:');
    expect(html).not.toContain('class="evil"');
  });

  it("keeps malformed math readable and does not enable KaTeX trusted links", () => {
    const result = renderMarkdown("$\\unknowncommand{x}$ and $\\href{javascript:alert(1)}{click}$");
    expect(result.html).not.toMatch(/href="javascript:/);
    expect(result.html).toContain("unknowncommand");
  });

  it("resolves writer wikilinks, aliases, relative links and images through the host", () => {
    const targets: Array<[string, string]> = [];
    const result = renderMarkdown("[[2609.12345]] · [[arxiv-daily/daily/2026-10-01|日报]] · [paper](../papers/2609.12345.md)\n\n![Result](figures/result.png)\n\n[[missing]]", { resolveLink(target, kind) {
      targets.push([target, kind]);
      if (target === "missing") return null;
      return kind === "image" ? "/cap/api/asset?id=result" : "/cap/?document=paper";
    } });
    expect(targets).toContainEqual(["2609.12345", "link"]);
    expect(targets).toContainEqual(["arxiv-daily/daily/2026-10-01", "link"]);
    expect(targets).toContainEqual(["../papers/2609.12345.md", "link"]);
    expect(targets).toContainEqual(["figures/result.png", "image"]);
    expect(result.html).toContain('href="/cap/?document=paper"');
    expect(result.html).toContain(">日报</a>");
    expect(result.html).toContain('src="/cap/api/asset?id=result"');
    expect(result.html).toContain("missing");
    expect(result.html).not.toContain('href="missing"');
  });

  it("makes unresolved local content inert and only links safe external destinations by default", () => {
    const result = renderMarkdown("[paper](../paper.md) [[paper]] ![Figure](./figure.png) [web](https://arxiv.org/abs/2609.12345) [mail](mailto:reader@example.com) [section](#results) [bad](javascript:alert(1)) [file](file:///etc/passwd) ![bad image](data:image/svg+xml;base64,PHN2Zz4=)");
    expect(result.html).toContain('href="https://arxiv.org/abs/2609.12345" target="_blank" rel="noopener noreferrer"');
    expect(result.html).toContain('href="mailto:reader@example.com"');
    expect(result.html).toContain('href="#results"');
    expect(result.html).not.toMatch(/(?:href|src)="(?:\.\.|\.\/|file:|javascript:|data:)/);
    expect(result.html).toContain("Figure");
    expect(result.html).not.toContain("<img");
  });

  it("does not trust resolver output or source HTML, and hides bookkeeping outside code", () => {
    const result = renderMarkdown('# <img src=x onerror=alert(1)>\n\n<script>alert(1)</script>\n\n<!-- arxiv-daily:generation-metrics -->\n\nText<br>next\n\n`<!-- visible -->`\n\n```html\n<!-- also visible -->\n```\n\n[bad](safe) ![bad](image) [[bad]]', { resolveLink: () => "javascript:alert(1)" });
    expect(result.html).not.toContain("<script>");
    expect(result.html).not.toMatch(/<img[^>]*onerror/);
    expect(result.html).not.toContain("arxiv-daily:generation-metrics");
    expect(result.html).toContain("&lt;!-- visible --&gt;");
    expect(result.html).toContain("&lt;!-- also visible --&gt;");
    expect(result.html).toMatch(/Text<br>\s*next/);
    expect(result.html).not.toMatch(/(?:href|src)="javascript:/);
  });

  it("describes frontmatter and formatted heading titles without rendering an article", () => {
    for (const source of ['---\r\ntitle: "Saved title"\r\ndate: 2026-10-01\r\n---\r\n# Heading', "## 方法 **设计**\n\n$\\alpha$", "plain text"]) {
      const rendered = renderMarkdown(source);
      expect(describeMarkdown(source)).toEqual({ title: rendered.title, metadata: rendered.metadata });
    }
  });
});

it("preserves heading math delimiters for rendered document titles and navigation", () => {
  const source=String.raw`# Expansion $H_0$

## Matter \(\Omega_m\)`;
  const result=renderMarkdown(source);
  expect(result.title).toBe(String.raw`Expansion $H_0$`);
  expect(describeMarkdown(source).title).toBe(result.title);
  expect(result.headings[1]?.title).toBe(String.raw`Matter $\Omega_m$`);
});

it("separates trailing summary sources and projects saved generation statistics", () => {
 const source = '# Paper\n\nMain result.\n\n## Summary sources\n\nAbstract and Conclusion.\n\n## Original abstract\n\nOriginal text.\n\n<!-- arxiv-daily:generation-metrics -->\n> [!info]- Generation metrics\n> - LLM calls: 1 logical, 1 HTTP attempt\n> - LLM duration: 2.5 s\n> - Pipeline wall time: 4.0 s\n> - Provider token usage: 100 input / 50 output / 150 total\n';
 const result = renderMarkdown(source);
 expect(result.html).toMatch(/<hr[^>]*class="reading-appendix-divider"[^>]*>\s*<h2[^>]*>Summary sources/);
 expect(result.html).not.toContain('Generation metrics');
 expect(result.generationMetrics).toMatchObject({ inputTokens:100,outputTokens:50,totalTokens:150,elapsedMs:2500,pipelineElapsedMs:4000 });
 expect(result.generationMetrics?.generatedAt).toBeUndefined();
 expect(result.html).toContain('Original text.');
});


it("keeps untrusted math macros inert and bounds recursive expansion", () => {
  const html = renderMarkdown(String.raw`$\includegraphics{https://evil.test/image}$

$\href{javascript:alert(1)}{click}$

$\htmlStyle{background:url(https://evil.test/image)}{x}$

$\def\loop{\loop}\loop$`).html;
  expect(html).not.toMatch(/<(?:img|a|iframe)\b/);
  expect(html).not.toMatch(/style="[^"]*(?:url\(|javascript:)/);
  expect(html).toContain("katex-error");
  expect(html.length).toBeLessThan(20000);
});

it("does not carry macro definitions into another formula or document", () => {
  const defined = renderMarkdown(String.raw`$\gdef\privateMacro{42}\privateMacro$`).html;
  expect(defined).not.toContain("katex-error");
  const next = renderMarkdown(String.raw`$\privateMacro$`).html;
  expect(next).toContain("privateMacro");
  expect(next).not.toContain('<span class="mord">4</span>');
});

it("percent-encodes multi-word heading fragments in wikilinks and Markdown links instead of marking them unresolved", async () => {
  const standalone = renderMarkdown("[[#Related Work]] · [jump](#Machine%20Learning) · [bad](#bad%0Aline)");
  expect(standalone.html).toContain('href="#Related%20Work"');
  expect(standalone.html).toContain('href="#Machine%20Learning"');
  expect(standalone.html).toContain('<span class="unresolved-link">bad</span>');

  const vaultRoot = await fs.mkdtemp(path.join(os.tmpdir(), "wb-fragments-"));
  try {
    await fs.mkdir(path.join(vaultRoot, "arxiv-daily/daily"), { recursive: true });
    await fs.writeFile(
      path.join(vaultRoot, "arxiv-daily/daily/2026-06-01.md"),
      "# Daily\n\n## Machine Learning\n\n## Related Work\n\n## 方法\n\n[[2026-06-01#Machine Learning]] · [jump](2026-06-01.md#Related%20Work) · [[#Related Work]] · [[2026-06-01#Part 1: Intro]] · [方法](2026-06-01.md#方法)\n",
    );
    const docs = new WorkbenchDocuments({
      settings: structuredClone(DEFAULT_SETTINGS),
      vaultRoot,
      cacheDir: path.join(vaultRoot, ".cache"),
      linkStyle: "wikilink",
      configPath: path.join(vaultRoot, "config.toml"),
      scheduleIntent: { ...DEFAULT_CLI_SCHEDULE },
    });
    const rendered = await docs.document("arxiv-daily/daily/2026-06-01.md");
    expect(rendered.html).toContain('href="?document=arxiv-daily%2Fdaily%2F2026-06-01.md#Machine%20Learning"');
    expect(rendered.html).toContain('href="?document=arxiv-daily%2Fdaily%2F2026-06-01.md#Related%20Work"');
    expect(rendered.html).toContain('href="#Related%20Work"');
    expect(rendered.html).toContain('href="?document=arxiv-daily%2Fdaily%2F2026-06-01.md#Part%201:%20Intro"');
    expect(rendered.html).toContain('href="?document=arxiv-daily%2Fdaily%2F2026-06-01.md#方法"');
    expect(rendered.html).not.toContain("unresolved-link");
  } finally {
    await fs.rm(vaultRoot, { recursive: true, force: true });
  }
});
