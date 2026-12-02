const PROVIDER_BY_HOST: Readonly<Record<string, string>> = {
  "api.anthropic.com": "anthropic",
  "api.openai.com": "openai",
  "api.deepseek.com": "deepseek",
  "open.bigmodel.cn": "zhipu",
};

/** Infers the canonical provider id for well-known LLM API hosts. */
export function inferLlmProviderFromBaseUrl(baseUrl: string): string | undefined {
  const trimmed = baseUrl.trim();
  if (!trimmed) return undefined;
  try {
    return PROVIDER_BY_HOST[new URL(trimmed).hostname.toLowerCase()];
  } catch {
    return undefined;
  }
}

/** Normalizes a base URL for change comparison without dropping paths. */
export function canonicalLlmBaseUrl(baseUrl: string): string {
  const trimmed = baseUrl.trim();
  if (!trimmed) return "";
  try {
    const url = new URL(trimmed);
    url.username = "";
    url.password = "";
    url.search = "";
    url.hash = "";
    return url.toString().replace(/\/+$/, "");
  } catch {
    return trimmed.replace(/\/+$/, "");
  }
}

/** Resolves the Workbench LLM provider from the current and previous base URLs. */
export function resolveWorkbenchLlmProvider(options: {
  baseUrl: string;
  previousBaseUrl: string;
  currentProvider: string;
}): string {
  const inferred = inferLlmProviderFromBaseUrl(options.baseUrl);
  if (inferred) return inferred;
  if (
    options.baseUrl.trim() &&
    canonicalLlmBaseUrl(options.baseUrl) !== canonicalLlmBaseUrl(options.previousBaseUrl)
  ) {
    return "custom";
  }
  return options.currentProvider;
}
