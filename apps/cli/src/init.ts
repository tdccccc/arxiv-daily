import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import * as readline from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import * as p from "@clack/prompts";
import {
  ARXIV_CATEGORIES,
  DEFAULT_SETTINGS,
  DEFAULT_MAX_DAILY_PAPERS,
  DIRECTION_TEXT_MAX_LENGTH,
  LlmClient,
  Logger,
  PROVIDER_PRESETS,
  getBusinessSetting,
  TIMEZONE_OPTIONS,
  TOPIC_TAG_MAX_LENGTH,
  normalizeSettingsEdits,
  startHostedEmailVerification,
  type LlmSettings,
} from "@arxiv-daily/core";
import { buildNodeHostAdapters, NodeFileLock, NodeStorageAdapter } from "@arxiv-daily/node-runtime";
import { defaultCliVaultRoot, resolveCliConfigPath } from "./config-path";
import type { WritableTextStream } from "./main-types";

export interface InitOptions {
  env?: Record<string, string | undefined>;
  platform?: NodeJS.Platform;
  configPath?: string;
  /** Non-TUI answers for tests. When set, uses plain questions (no clack). */
  ask?: (prompt: string) => Promise<string>;
  writeFile?: (path: string, body: string) => Promise<void>;
  readFile?: (path: string) => Promise<string>;
  mkdir?: (path: string) => Promise<void>;
  stdout?: WritableTextStream;
  stderr?: WritableTextStream;
  isTTY?: boolean;
  startHostedVerify?: (email: string) => Promise<void>;
  fetchModels?: (input: {
    apiKey: string;
    baseUrl: string;
    provider: string;
  }) => Promise<string[]>;
  /**
   * The wizard's connection test once a model, a thinking mode and an effort
   * have been chosen. Real one by default; tests inject a stub.
   */
  testChat?: (settings: LlmSettings) => Promise<{ success: boolean; error?: string }>;
}

function wizardOptions(id: "reasoningEffort" | "emailMode" | "summaryLanguage") {
  return Object.entries(getBusinessSetting(id).options ?? {}).map(([value, label]) => ({ value, label }));
}

function validateSharedWizardField(field: "llm.baseUrl" | "arxiv.timezone", value: string): string | undefined {
  const candidate = structuredClone(DEFAULT_SETTINGS);
  if (field === "llm.baseUrl") candidate.llm.baseUrl = value;
  else candidate.arxiv.timezone = value;
  try { normalizeSettingsEdits(candidate, [field]); return undefined; }
  catch (error) { return error instanceof Error ? error.message : "Invalid setting"; }
}

const BACK = "__back__" as const;

/** The wizard's former default description; a direction is what the filter judges against, so this must not become one. */
const PLACEHOLDER_DIRECTION = /describe in natural language what papers belong/i;

function validateTopicDirection(value: string): string | undefined {
  const text = value.trim();
  if (!text) return "Required — one sentence describing the papers this topic should keep";
  if (PLACEHOLDER_DIRECTION.test(text)) return "Replace the example with your own research direction";
  if (text.length > DIRECTION_TEXT_MAX_LENGTH) {
    return `A research direction can have at most ${DIRECTION_TEXT_MAX_LENGTH} characters`;
  }
  return undefined;
}

function validateScheduleTime(value: string): string | undefined {
  const trimmed = value.trim();
  if (!/^\d{1,2}:\d{2}$/.test(trimmed)) {
    return "Use 24-hour HH:MM (e.g. 09:30)";
  }
  const [hs, ms] = trimmed.split(":");
  const h = Number(hs);
  const m = Number(ms);
  if (!Number.isInteger(h) || !Number.isInteger(m) || h < 0 || h > 23 || m < 0 || m > 59) {
    return "Use a valid 24-hour time between 00:00 and 23:59";
  }
  return undefined;
}

function normalizeScheduleTime(value: string): string {
  const [hs, ms] = value.trim().split(":");
  return `${String(Number(hs)).padStart(2, "0")}:${ms}`;
}

type StepId =
  | "vault"
  | "provider"
  | "baseUrl"
  | "apiKey"
  | "fetchModels"
  | "model"
  | "thinking"
  | "chatTest"
  | "email"
  | "categories"
  | "timezone"
  | "language"
  | "topic"
  | "defaults"
  | "write";

const STEP_ORDER: StepId[] = [
  "vault",
  "provider",
  "baseUrl",
  "apiKey",
  "fetchModels",
  "model",
  "thinking",
  "chatTest",
  "email",
  "categories",
  "timezone",
  "language",
  "topic",
  "defaults",
  "write",
];

interface WizardState {
  vaultRoot: string;
  providerId: string;
  baseUrl: string;
  apiKey: string;
  tryFetch: boolean;
  remoteModels: string[];
  model: string;
  thinkingMode: boolean;
  reasoningEffort: string;
  emailChoice: "skip" | "self" | "hosted";
  emailEnabled: boolean;
  emailMode: "self" | "hosted";
  emailTo: string;
  emailApiKey: string;
  hostedToken: string;
  categories: string[];
  timezone: string;
  summaryLanguage: "zh" | "en";
  topicName: string;
  topicTag: string;
  topicDirection: string;
  topicDetail: boolean;
  linkStyle: "wikilink" | "relative";
  logLevel: "debug" | "info" | "warn" | "error";
  scheduleEnabled: boolean;
  scheduleOn: string;
  scheduleIntervalHours: number;
  scheduleUntil: string;
  scheduleWeekdaysOnly: boolean;
}

type Nav = "next" | "back" | "abort";

function cancelled(value: unknown): boolean {
  return p.isCancel(value);
}

function prevStep(id: StepId): StepId | null {
  let i = STEP_ORDER.indexOf(id) - 1;
  while (i >= 0) {
    const candidate = STEP_ORDER[i]!;
    // chatTest is an automatic verification step after thinking, never a manual back target
    // (stepping back onto it when tryFetch === false or after a passing check bounces back to email).
    if (candidate === "chatTest") {
      i -= 1;
      continue;
    }
    return candidate;
  }
  return null;
}

function nextStep(id: StepId): StepId | null {
  const i = STEP_ORDER.indexOf(id);
  return i >= 0 && i < STEP_ORDER.length - 1 ? STEP_ORDER[i + 1]! : null;
}

/**
 * Key bindings (@clack/prompts):
 * - ↑/↓ move, Space multi-select, Enter confirm / accept default
 * - "← Go back" menu item → previous step
 * - Ctrl+C / Esc → exit wizard (same cancel signal; not used for back)
 * - PageUp/PageDn are not used for navigation
 */
export async function runInit(opts: InitOptions = {}): Promise<number> {
  const env = opts.env ?? process.env;
  const platform = opts.platform ?? process.platform;
  const configPath = opts.configPath ?? resolveCliConfigPath(env, platform);
  const write =
    opts.writeFile ??
    ((filePath: string, body: string) =>
      new NodeStorageAdapter(path.dirname(filePath)).writeTextAtomic(
        path.basename(filePath), body, 0o600,
      ));
  const read =
    opts.readFile ?? ((filePath: string) => fs.readFile(filePath, "utf8"));
  const mkdir =
    opts.mkdir ??
    ((dir: string) => fs.mkdir(dir, { recursive: true, mode: 0o700 }).then(() => undefined));
  const stdout = opts.stdout ?? process.stdout;
  const stderr = opts.stderr ?? process.stderr;
  const useClack = !opts.ask;
  const tty =
    opts.isTTY ??
    (Boolean((input as NodeJS.ReadStream).isTTY) &&
      Boolean((output as NodeJS.WriteStream).isTTY));

  if (!tty && !opts.ask) {
    writeLine(stderr, "init requires an interactive terminal");
    return 2;
  }

  if (useClack) {
    p.intro("arXiv Daily CLI setup");
    p.note(
      [
        `Config: ${configPath}`,
        "",
        "Keys",
        "  ↑/↓     move",
        "  Space   multi-select",
        "  Enter   confirm / keep default",
        "  ← Back  previous step (last item in menus)",
        "  Ctrl+C  exit wizard",
        "  Esc     same as Ctrl+C in this TUI (cannot go back)",
        "",
        "Defaults are shown in [brackets] or as the highlighted option — press Enter to accept.",
      ].join("\n"),
      "Setup",
    );
  } else {
    writeLine(stdout, "arXiv Daily CLI setup");
    writeLine(stdout, `Config file: ${configPath}`);
  }

  let existing: string | null = null;
  try {
    existing = await read(configPath);
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code !== "ENOENT") throw e;
  }

  let backupExisting = false;
  if (existing !== null) {
    // Ask before the wizard: choosing to keep the file must not cost the user a full round of answers.
    const choice = await askSelect(opts, {
      message: `Config already exists`,
      options: [
        { value: "k", label: "Keep existing", hint: "leave the file untouched and exit" },
        { value: "o", label: "Overwrite", hint: "replace the file; the old one is saved as config.toml.bak-<timestamp>" },
        { value: "c", label: "Cancel" },
      ],
      initialValue: "k",
      allowBack: false,
    });
    if (choice.nav !== "next" || choice.value === "c") {
      return finishCancel(useClack);
    }
    if (choice.value === "k") {
      // The file holds API keys; keeping it must not leave it readable by other users.
      const tightened = await tightenPermissions(configPath);
      const message = `Kept existing config: ${configPath} (nothing changed${tightened ? "; file permissions tightened to 0600" : ""})`;
      if (useClack) p.outro(message);
      else writeLine(stdout, message);
      return 0;
    }
    backupExisting = true;
  }

  const defaultVault = defaultCliVaultRoot();
  const state: WizardState = {
    vaultRoot: defaultVault,
    providerId: DEFAULT_SETTINGS.llm.provider,
    baseUrl: DEFAULT_SETTINGS.llm.baseUrl,
    apiKey: "",
    tryFetch: true,
    remoteModels: [],
    model: DEFAULT_SETTINGS.llm.model,
    // Follows the preset's own default; a custom endpoint starts with thinking off.
    thinkingMode: (PROVIDER_PRESETS[DEFAULT_SETTINGS.llm.provider] ?? PROVIDER_PRESETS.custom!).thinkingMode,
    reasoningEffort: DEFAULT_SETTINGS.llm.reasoningEffort || "high",
    emailChoice: "skip",
    emailEnabled: false,
    emailMode: "self",
    emailTo: "",
    emailApiKey: "",
    hostedToken: "",
    categories: [...DEFAULT_SETTINGS.arxiv.categories],
    timezone: DEFAULT_SETTINGS.arxiv.timezone,
    summaryLanguage: "zh",
    topicName: "My research",
    topicTag: "my-research",
    topicDirection: "",
    topicDetail: false,
    linkStyle: "wikilink",
    logLevel: "info",
    scheduleEnabled: false,
    scheduleOn: "09:30",
    scheduleIntervalHours: 0,
    scheduleUntil: "18:00",
    scheduleWeekdaysOnly: true,
  };

  let step: StepId = "vault";
  while (step !== "write") {
    const nav = await runStep(step, state, opts, useClack, stdout, stderr);
    if (nav === "abort") return finishCancel(useClack);
    if (nav === "back") {
      const prev = prevStep(step);
      if (!prev) return finishCancel(useClack);
      step = prev;
      continue;
    }
    const next = nextStep(step);
    if (!next) break;
    step = next;
  }

  // write step
  const cacheDir = path.join(state.vaultRoot, ".cache", "arxiv-daily");
  const body = renderInitToml({
    vaultRoot: state.vaultRoot,
    cacheDir,
    apiKey: state.apiKey,
    baseUrl: state.baseUrl,
    model: state.model,
    provider: state.providerId,
    thinkingMode: state.thinkingMode,
    reasoningEffort: state.reasoningEffort,
    categories: state.categories,
    timezone: state.timezone,
    summaryLanguage: state.summaryLanguage,
    topic: {
      name: state.topicName,
      tag: state.topicTag,
      directions: [state.topicDirection],
      detail: state.topicDetail,
    },
    email: {
      enabled: state.emailEnabled,
      mode: state.emailMode,
      to: state.emailTo,
      apiKey: state.emailApiKey,
      hostedToken: state.hostedToken,
    },
    linkStyle: state.linkStyle,
    logLevel: state.logLevel,
    schedule: {
      enabled: state.scheduleEnabled,
      on: state.scheduleOn,
      intervalHours: state.scheduleIntervalHours,
      until: state.scheduleUntil,
      weekdaysOnly: state.scheduleWeekdaysOnly,
    },
  });

  await mkdir(path.dirname(configPath));
  // Serialise with workbench settings saves, which hold the same lock around their revision check.
  const lease = opts.writeFile ? null : await acquireConfigLock(configPath);
  try {
    if (backupExisting && existing !== null) {
      const backupPath = `${configPath}.bak-${new Date().toISOString().replace(/[:.]/g, "-")}`;
      await write(backupPath, existing);
      writeLine(stdout, `Backed up previous config to ${backupPath}`);
    }
    await write(configPath, body);
  } finally {
    await lease?.release();
  }

  const nextSteps = [
    `Wrote ${configPath}`,
    "",
    "Next:",
    "  arxiv-daily run --today",
    "  Add more topics or directions under [[arxiv.topics]] in the config when you need them",
    "  Optional: arxiv-daily email test  then set email.enabled = true",
    "  Optional: [schedule] enabled = true → arxiv-daily schedule install",
    "",
    "Tip: schema_version at the top of the file is for migrations — leave it alone.",
  ].join("\n");

  if (useClack) p.outro(nextSteps);
  else writeLine(stdout, nextSteps);
  return 0;
}

async function runStep(
  step: StepId,
  state: WizardState,
  opts: InitOptions,
  useClack: boolean,
  stdout: WritableTextStream,
  stderr: WritableTextStream,
): Promise<Nav> {
  const canBack = step !== "vault";

  switch (step) {
    case "vault": {
      const homeDefault = defaultCliVaultRoot();
      const v = await askText(opts, {
        message: `Vault root path (default: ${homeDefault})`,
        placeholder: "~/arxiv-daily",
        initialValue: state.vaultRoot || homeDefault,
        validate: (s) =>
          s.trim() ? undefined : "Required — path to your notes folder",
        allowBack: false,
      });
      if (v.nav !== "next") return v.nav;
      state.vaultRoot = expandUserPath(v.value.trim());
      return "next";
    }
    case "provider": {
      const keys = Object.keys(PROVIDER_PRESETS);
      const pick = await askSelect(opts, {
        message: `LLM provider (default: ${DEFAULT_SETTINGS.llm.provider})`,
        options: keys.map((key) => ({
          value: key,
          label: PROVIDER_PRESETS[key]!.name,
          hint: key,
        })),
        initialValue: state.providerId,
        allowBack: canBack,
      });
      if (pick.nav !== "next") return pick.nav;
      state.providerId = pick.value;
      const preset = PROVIDER_PRESETS[state.providerId] ?? PROVIDER_PRESETS.custom!;
      // The preset decides the thinking default: providers whose API accepts
      // the parameters start on, a custom OpenAI-compatible gateway on off.
      state.thinkingMode = preset.thinkingMode;
      // Use the preset URL as default (Custom → empty string on purpose).
      state.baseUrl = preset.baseUrl ?? "";
      state.remoteModels = [];
      if (preset.models[0]) {
        state.model = preset.models[0].value;
      }
      return "next";
    }
    case "baseUrl": {
      const preset =
        PROVIDER_PRESETS[state.providerId] ?? PROVIDER_PRESETS.custom!;
      // Custom preset has baseUrl ""; do not substitute DeepSeek default.
      const def = preset.baseUrl;
      const v = await askText(opts, {
        message:
          state.providerId === "custom"
            ? "API base URL (required for Custom, e.g. https://api.example.com/v1)"
            : "API base URL",
        initialValue: state.baseUrl,
        placeholder:
          def || "https://api.example.com/v1",
        validate: (s) => s.trim() ? validateSharedWizardField("llm.baseUrl", s) : "Base URL is required",
        allowBack: canBack,
      });
      if (v.nav !== "next") return v.nav;
      state.baseUrl = v.value.trim();
      return "next";
    }
    case "apiKey": {
      const v = await askPassword(opts, {
        message: "LLM API key (stored in config; do not commit)",
        validate: (s) => (s.trim() ? undefined : "API key is required"),
        allowBack: canBack,
      });
      if (v.nav !== "next") return v.nav;
      state.apiKey = v.value.trim();
      return "next";
    }
    case "fetchModels": {
      const conf = await askConfirm(opts, {
        message: "Test connection and load model list? (default: Yes)",
        initialValue: state.tryFetch,
        allowBack: canBack,
      });
      if (conf.nav !== "next") return conf.nav;
      state.tryFetch = conf.value;
      state.remoteModels = [];
      if (!state.tryFetch) return "next";

      const spin = useClack ? p.spinner() : null;
      spin?.start("Calling provider /models …");
      try {
        const models = opts.fetchModels
          ? await opts.fetchModels({
              apiKey: state.apiKey,
              baseUrl: state.baseUrl,
              provider: state.providerId,
            })
          : await defaultFetchModels(state.apiKey, state.baseUrl, state.providerId);
        state.remoteModels = models;
        spin?.stop(
          models.length > 0
            ? `Connected — ${models.length} model(s) listed`
            : "Connected — empty model list",
        );
        if (!useClack) {
          writeLine(
            stdout,
            models.length > 0
              ? `Connected — ${models.length} model(s)`
              : "Connected — no models returned",
          );
        }
        if (models[0]) state.model = models[0];
      } catch (e) {
        const msg = (e as Error).message;
        spin?.stop(`Could not list models: ${msg}`);
        if (!useClack) writeLine(stderr, `Could not list models: ${msg}`);
        if (useClack) p.log.warn("You can still pick or type a model id.");
        else writeLine(stdout, "You can still pick or type a model id.");
      }
      return "next";
    }
    case "model": {
      const preset =
        PROVIDER_PRESETS[state.providerId] ?? PROVIDER_PRESETS.custom!;
      let options: Array<{ value: string; label: string; hint?: string }> = [];
      if (state.remoteModels.length > 0) {
        options = state.remoteModels.slice(0, 40).map((id) => ({
          value: id,
          label: id,
        }));
        if (state.remoteModels.length > 40) {
          options.push({ value: "__other__", label: "Other… (type model id)" });
        }
      } else if (preset.models.length > 0 && state.providerId !== "custom") {
        options = [
          ...preset.models.map((m) => ({
            value: m.value,
            label: m.label,
            hint: m.value,
          })),
          { value: "__other__", label: "Other… (type model id)" },
        ];
      }
      if (options.length === 0) {
        const typed = await askText(opts, {
          message: "Model id",
          initialValue: state.model,
          validate: (s) => (s.trim() ? undefined : "Required"),
          allowBack: canBack,
        });
        if (typed.nav !== "next") return typed.nav;
        state.model = typed.value.trim();
        return "next";
      }
      const initial = options.some((o) => o.value === state.model)
        ? state.model
        : options[0]!.value;
      const picked = await askSelect(opts, {
        message: "Model",
        options,
        initialValue: initial,
        allowBack: canBack,
      });
      if (picked.nav !== "next") return picked.nav;
      if (picked.value === "__other__") {
        const typed = await askText(opts, {
          message: "Model id",
          initialValue: state.model,
          validate: (s) => (s.trim() ? undefined : "Required"),
          allowBack: true,
        });
        if (typed.nav !== "next") return typed.nav;
        state.model = typed.value.trim();
      } else {
        state.model = picked.value;
      }
      return "next";
    }
    case "thinking": {
      const preset = PROVIDER_PRESETS[state.providerId] ?? PROVIDER_PRESETS.custom!;
      if (useClack) {
        p.note(
          [
            "Thinking mode asks the model to reason more carefully before answering.",
            "Recommended for better filtering and summaries. Uses more tokens/latency.",
            `Default for ${preset.name}: ${state.thinkingMode ? "ON" : "OFF"}, effort ${state.reasoningEffort}.`,
          ].join("\n"),
          "Thinking",
        );
      }
      const on = await askConfirm(opts, {
        message: `Enable thinking mode? (default: ${state.thinkingMode ? "Yes" : "No"})`,
        initialValue: state.thinkingMode,
        allowBack: canBack,
      });
      if (on.nav !== "next") return on.nav;
      state.thinkingMode = on.value;
      if (!state.thinkingMode) {
        // keep reasoningEffort in config for later; no need to ask
        return "next";
      }
      const effort = await askSelect(opts, {
        message: `Reasoning effort (default: ${state.reasoningEffort})`,
        // The previous confirmation already represents the shared "none" option.
        options: wizardOptions("reasoningEffort").filter(option => option.value !== "none"),
        initialValue:
          state.reasoningEffort === "low" ||
          state.reasoningEffort === "medium" ||
          state.reasoningEffort === "high"
            ? state.reasoningEffort
            : "high",
        allowBack: true,
      });
      if (effort.nav !== "next") return effort.nav;
      state.reasoningEffort = effort.value;
      return "next";
    }
    case "chatTest": {
      // Only after a connection test was wanted: a real (tiny) chat request
      // with the chosen model and thinking parameters. Listing models does not
      // prove the provider accepts `reasoning_effort`; this does, before the
      // first report fails permanently over it.
      if (!state.tryFetch) return "next";
      const spin = useClack ? p.spinner() : null;
      spin?.start("Sending a short test message to the model …");
      const settings: LlmSettings = {
        ...DEFAULT_SETTINGS.llm,
        provider: state.providerId,
        baseUrl: state.baseUrl,
        apiKey: state.apiKey,
        model: state.model,
        thinkingMode: state.thinkingMode,
        reasoningEffort: state.reasoningEffort,
      };
      const result = await (opts.testChat ? opts.testChat(settings) : defaultTestChat(settings));
      if (result.success) {
        spin?.stop("Chat OK — the model answered with these settings");
        if (!useClack) writeLine(stdout, "Chat OK — the model answered with these settings");
        return "next";
      }
      spin?.stop(`Chat test failed: ${result.error}`);
      if (!useClack) writeLine(stderr, `Chat test failed: ${result.error}`);
      const hint = state.thinkingMode
        ? "If the provider rejected the thinking or reasoning parameters, go back and turn thinking mode off."
        : "Check the model id and the API base URL.";
      if (useClack) p.log.warn(hint);
      else writeLine(stderr, hint);
      const keep = await askConfirm(opts, {
        message: "Keep these settings anyway? (default: No — go back to thinking settings)",
        initialValue: false,
        allowBack: true,
      });
      if (keep.nav !== "next") return keep.nav;
      return keep.value ? "next" : "back";
    }
    case "email": {
      const choice = await askSelect(opts, {
        message: "Email digests after a successful daily run? (default: Skip)",
        options: [
          { value: "skip", label: "Skip for now", hint: "local files only" },
          ...wizardOptions("emailMode"),
        ],
        initialValue: state.emailChoice,
        allowBack: canBack,
      });
      if (choice.nav !== "next") return choice.nav;
      state.emailChoice = choice.value as "skip" | "self" | "hosted";
      state.emailEnabled = false;
      state.emailTo = "";
      state.emailApiKey = "";
      state.hostedToken = "";
      state.emailMode = "self";

      if (state.emailChoice === "skip") return "next";

      if (state.emailChoice === "self") {
        state.emailMode = "self";
        if (useClack) {
          p.note(
            "Create a key at https://resend.com\nWith From empty, usually only TO your Resend account email.",
            "Send yourself",
          );
        }
        const to = await askText(opts, {
          message: "Your inbox (To)",
          initialValue: state.emailTo,
          validate: (s) => (s.trim() ? undefined : "Required"),
          allowBack: true,
        });
        if (to.nav !== "next") return to.nav;
        state.emailTo = to.value.trim();
        const reKey = await askPassword(opts, {
          message: "Resend API key (re_…)",
          validate: (s) => (s.trim() ? undefined : "Required"),
          allowBack: true,
        });
        if (reKey.nav !== "next") return reKey.nav;
        state.emailApiKey = reKey.value.trim();
        const enable = await askConfirm(opts, {
          message: "Enable daily auto-send now? (prefer email test first)",
          initialValue: false,
          allowBack: true,
        });
        if (enable.nav !== "next") return enable.nav;
        state.emailEnabled = enable.value;
        return "next";
      }

      // hosted
      state.emailMode = "hosted";
      if (useClack) {
        p.note(
          [
            "We email a link. Open it, copy the LONG code from the web page",
            "(not the short code in the link), then paste it here.",
            "Shared free Beta — a few messages per inbox per UTC day.",
          ].join("\n"),
          "Official delivery",
        );
      }
      const to = await askText(opts, {
        message: "Email to verify (To)",
        initialValue: state.emailTo,
        validate: (s) => (s.trim() ? undefined : "Required"),
        allowBack: true,
      });
      if (to.nav !== "next") return to.nav;
      state.emailTo = to.value.trim();

      const sendNow = await askConfirm(opts, {
        message: "Send verification email now?",
        initialValue: true,
        allowBack: true,
      });
      if (sendNow.nav !== "next") return sendNow.nav;
      if (sendNow.value) {
        const spin = useClack ? p.spinner() : null;
        spin?.start("Sending verification email…");
        try {
          const start =
            opts.startHostedVerify ??
            (async (email: string) => {
              const host = buildNodeHostAdapters({ rootDir: process.cwd() });
              await startHostedEmailVerification({ http: host.http, email });
            });
          await start(state.emailTo);
          spin?.stop(`Sent to ${state.emailTo} — open the link, copy the long code`);
          if (!useClack) writeLine(stdout, `Sent to ${state.emailTo}`);
        } catch (e) {
          spin?.stop(`Send failed: ${(e as Error).message}`);
          if (!useClack) {
            writeLine(stderr, `Send failed: ${(e as Error).message}`);
          }
          if (useClack) p.log.warn("Later: arxiv-daily email verify-start");
        }
      }

      const tokenRaw = await askText(opts, {
        message: "Paste verification code (long token), or leave empty",
        placeholder: "leave empty to fill later",
        initialValue: state.hostedToken,
        allowBack: true,
      });
      if (tokenRaw.nav !== "next") return tokenRaw.nav;
      state.hostedToken = tokenRaw.value.trim().replace(/\s+/g, "");
      if (state.hostedToken) {
        const enable = await askConfirm(opts, {
          message: "Enable daily auto-send now? (prefer email test first)",
          initialValue: false,
          allowBack: true,
        });
        if (enable.nav !== "next") return enable.nav;
        state.emailEnabled = enable.value;
      } else if (useClack) {
        p.log.info(
          "Set email.hosted_token after verify, then: arxiv-daily email test",
        );
      }
      return "next";
    }
    case "categories": {
      const flatCats = ARXIV_CATEGORIES.flatMap((g) =>
        g.categories.map((c) => ({
          value: c.id,
          label: c.id,
          hint: `${g.label} · ${c.name}`,
        })),
      );
      const pick = await askMultiSelect(opts, {
        message:
          "arXiv categories (Space toggle, Enter confirm; select only ← Back to go back)",
        options: [
          ...flatCats,
          { value: BACK, label: "← Go back", hint: "previous step" },
        ],
        initialValues: state.categories.filter((id) =>
          flatCats.some((c) => c.value === id),
        ),
        required: true,
      });
      if (pick.nav !== "next") return pick.nav;
      if (pick.value.length === 1 && pick.value[0] === BACK) return "back";
      const cats = pick.value.filter((id) => id !== BACK);
      state.categories =
        cats.length > 0 ? cats : [...DEFAULT_SETTINGS.arxiv.categories];
      return "next";
    }
    case "timezone": {
      const pick = await askSelect(opts, {
        message: `Timezone for “today” (default: ${state.timezone})`,
        options: [
          ...TIMEZONE_OPTIONS,
          { value: "__other__", label: "Other IANA name…" },
        ],
        initialValue: state.timezone,
        allowBack: canBack,
      });
      if (pick.nav !== "next") return pick.nav;
      if (pick.value === "__other__") {
        const typed = await askText(opts, {
          message: "IANA timezone",
          initialValue: state.timezone,
          validate: (s) => validateSharedWizardField("arxiv.timezone", s),
          allowBack: true,
        });
        if (typed.nav !== "next") return typed.nav;
        state.timezone = typed.value.trim();
      } else {
        state.timezone = pick.value;
      }
      return "next";
    }
    case "language": {
      const pick = await askSelect(opts, {
        message: `Summary language (default: ${state.summaryLanguage})`,
        options: wizardOptions("summaryLanguage"),
        initialValue: state.summaryLanguage,
        allowBack: canBack,
      });
      if (pick.nav !== "next") return pick.nav;
      state.summaryLanguage = pick.value === "en" ? "en" : "zh";
      return "next";
    }
    case "topic": {
      if (useClack) {
        p.note(
          [
            "Topics control filtering: a paper reaches the daily report only when it",
            "matches a research direction, so write one real sentence about the papers",
            "you want (problems, methods, objects; what to exclude).",
            "Add more topics and directions later under [[arxiv.topics]] in the config.",
          ].join("\n"),
          "Research topic",
        );
      }
      const name = await askText(opts, {
        message: `Topic display name (default: ${state.topicName})`,
        initialValue: state.topicName,
        allowBack: canBack,
      });
      if (name.nav !== "next") return name.nav;
      state.topicName = name.value.trim() || "My research";
      const tag = await askText(opts, {
        message: `Topic tag slug (default: ${state.topicTag})`,
        initialValue: state.topicTag,
        allowBack: true,
        validate: (s) => s.trim().length > TOPIC_TAG_MAX_LENGTH
          ? `A tag can have at most ${TOPIC_TAG_MAX_LENGTH} characters`
          : undefined,
      });
      if (tag.nav !== "next") return tag.nav;
      state.topicTag = tag.value.trim() || "my-research";
      const dir = await askText(opts, {
        message: "Research direction (one sentence the daily filter judges papers against)",
        placeholder: "e.g. photometric redshift estimation for galaxy surveys; not instrumentation",
        initialValue: state.topicDirection,
        allowBack: true,
        validate: validateTopicDirection,
      });
      if (dir.nav !== "next") return dir.nav;
      state.topicDirection = dir.value.trim();
      return "next";
    }
    case "defaults": {
      if (useClack) {
        p.note(
          [
            "Paper note = longer per-paper summary under papers/",
            "(not the short structured entry inside the daily report).",
            "",
            "By default this is OFF: the daily report always runs;",
            "paper notes are only created when you enable them or run",
            "arxiv-daily run --id …",
          ].join("\n"),
          "Paper notes",
        );
      } else {
        writeLine(
          stdout,
          "Paper notes (longer per-paper summaries) default OFF.",
        );
      }
      const detail = await askConfirm(opts, {
        message:
          "Auto-generate paper notes for relevant papers? (default: No)",
        initialValue: false,
        allowBack: canBack,
      });
      if (detail.nav !== "next") return detail.nav;
      state.topicDetail = detail.value;

      // link_style + log_level: always built-in defaults (not asked)

      const schedEn = await askConfirm(opts, {
        message:
          "Prepare OS schedule (schedule.enabled)? (default: No — run manually first)",
        initialValue: state.scheduleEnabled,
        allowBack: true,
      });
      if (schedEn.nav !== "next") return schedEn.nav;
      state.scheduleEnabled = schedEn.value;
      if (state.scheduleEnabled) {
        const on = await askText(opts, {
          message: `Daily run time HH:MM (default: ${state.scheduleOn})`,
          initialValue: state.scheduleOn,
          allowBack: true,
          validate: validateScheduleTime,
        });
        if (on.nav !== "next") return on.nav;
        if (on.value.trim()) state.scheduleOn = normalizeScheduleTime(on.value);
        const wd = await askConfirm(opts, {
          message: "Weekdays only? (default: Yes)",
          initialValue: state.scheduleWeekdaysOnly,
          allowBack: true,
        });
        if (wd.nav !== "next") return wd.nav;
        state.scheduleWeekdaysOnly = wd.value;
      }
      return "next";
    }
    default:
      return "next";
  }
}


function expandUserPath(inputPath: string): string {
  const trimmed = inputPath.trim();
  if (!trimmed) return trimmed;
  if (trimmed === "~") return os.homedir();
  if (trimmed.startsWith("~/") || trimmed.startsWith("~\\")) {
    return path.resolve(os.homedir(), trimmed.slice(2));
  }
  return path.resolve(trimmed);
}

async function tightenPermissions(file: string): Promise<boolean> {
  if (process.platform === "win32") return false;
  try {
    const { mode } = await fs.stat(file);
    if ((mode & 0o077) === 0) return false;
    await fs.chmod(file, 0o600);
    return true;
  } catch {
    return false;
  }
}

async function acquireConfigLock(configPath: string) {
  const target = await fs.realpath(configPath).catch(() => path.resolve(configPath));
  const directory = path.dirname(target);
  const locks = new NodeFileLock(directory, { lockRoot: path.join(directory, ".arxiv-daily-config-locks") });
  const lease = await locks.acquire(`cli-config:${path.basename(target)}`, { wait: true });
  if (!lease) throw new Error("CLI configuration is being changed; try again in a moment");
  return lease;
}

function finishCancel(useClack: boolean): number {
  if (useClack) p.cancel("init cancelled");
  return 0;
}

async function defaultFetchModels(
  apiKey: string,
  baseUrl: string,
  provider: string,
): Promise<string[]> {
  const logger = new Logger("warn");
  const host = buildNodeHostAdapters({ rootDir: process.cwd() });
  const client = new LlmClient(
    {
      ...DEFAULT_SETTINGS.llm,
      provider,
      apiKey,
      baseUrl,
      model: DEFAULT_SETTINGS.llm.model,
    },
    logger,
    host.http,
  );
  return client.fetchModels();
}

async function defaultTestChat(
  settings: LlmSettings,
): Promise<{ success: boolean; error?: string }> {
  const logger = new Logger("warn");
  const host = buildNodeHostAdapters({ rootDir: process.cwd() });
  return new LlmClient(settings, logger, host.http).testConnection();
}

type AskResult<T> =
  | { nav: "next"; value: T }
  | { nav: "back" }
  | { nav: "abort" };

function withBack<T extends { value: string; label: string; hint?: string }>(
  options: T[],
  allowBack: boolean,
): T[] {
  if (!allowBack) return options;
  // Put Back last so numbered choices stay stable (1 = first real option).
  return [
    ...options,
    { value: BACK, label: "← Go back", hint: "previous step" } as T,
  ];
}

/**
 * Ctrl+C / Esc both surface as isCancel in @clack/prompts — always exit.
 * Use the "← Back" menu item to go to the previous step.
 */
function mapCancel(_allowBack: boolean): "back" | "abort" {
  return "abort";
}

async function askText(
  opts: InitOptions,
  args: {
    message: string;
    placeholder?: string;
    initialValue?: string;
    validate?: (value: string) => string | undefined;
    allowBack?: boolean;
  },
): Promise<AskResult<string>> {
  const allowBack = Boolean(args.allowBack);
  if (opts.ask) {
    for (;;) {
      const hint = allowBack ? " (or type back)" : "";
      const v = await plainPrompt(
        opts,
        `${args.message}${args.initialValue ? ` [${args.initialValue}]` : ""}${hint}: `,
      );
      if (allowBack && v.trim().toLowerCase() === "back") {
        return { nav: "back" };
      }
      const value = v.trim() ? v : (args.initialValue ?? "");
      const err = args.validate?.(value);
      if (!err) return { nav: "next", value };
      writeLine(opts.stderr ?? process.stderr, `  ${err}`);
    }
  }
  // Navigation tips are only in the intro note — keep the prompt line clean.
  const result = await p.text({
    message: args.message,
    placeholder: args.placeholder,
    initialValue: args.initialValue,
    validate: args.validate
      ? (value) => args.validate!(value ?? "")
      : undefined,
  });
  if (cancelled(result)) return { nav: mapCancel(allowBack) };
  return { nav: "next", value: String(result) };
}

async function askPassword(
  opts: InitOptions,
  args: {
    message: string;
    validate?: (value: string) => string | undefined;
    allowBack?: boolean;
  },
): Promise<AskResult<string>> {
  const allowBack = Boolean(args.allowBack);
  if (opts.ask) {
    for (;;) {
      const hint = allowBack ? " (or type back)" : "";
      const v = await plainPrompt(opts, `${args.message}${hint}: `);
      if (allowBack && v.trim().toLowerCase() === "back") {
        return { nav: "back" };
      }
      const err = args.validate?.(v);
      if (!err) return { nav: "next", value: v };
      writeLine(opts.stderr ?? process.stderr, `  ${err}`);
    }
  }
  const result = await p.password({
    message: args.message,
    validate: args.validate
      ? (value) => args.validate!(value ?? "")
      : undefined,
  });
  if (cancelled(result)) return { nav: mapCancel(allowBack) };
  return { nav: "next", value: String(result) };
}

async function askConfirm(
  opts: InitOptions,
  args: {
    message: string;
    initialValue?: boolean;
    allowBack?: boolean;
  },
): Promise<AskResult<boolean>> {
  const allowBack = Boolean(args.allowBack);
  if (opts.ask) {
    const def = args.initialValue ? "Y/n" : "y/N";
    const hint = allowBack ? " / back" : "";
    const v = (
      await plainPrompt(opts, `${args.message} [${def}${hint}]: `)
    )
      .trim()
      .toLowerCase();
    if (allowBack && v === "back") return { nav: "back" };
    if (!v) return { nav: "next", value: Boolean(args.initialValue) };
    return { nav: "next", value: v === "y" || v === "yes" };
  }
  // confirm doesn't support Back option; use select instead when allowBack
  if (allowBack) {
    const pick = await askSelect(opts, {
      message: args.message,
      options: [
        { value: "yes", label: "Yes" },
        { value: "no", label: "No" },
      ],
      initialValue: args.initialValue ? "yes" : "no",
      allowBack: true,
    });
    if (pick.nav !== "next") return pick;
    return { nav: "next", value: pick.value === "yes" };
  }
  const result = await p.confirm({
    message: args.message,
    initialValue: args.initialValue,
  });
  if (cancelled(result)) return { nav: "abort" };
  return { nav: "next", value: Boolean(result) };
}

async function askSelect(
  opts: InitOptions,
  args: {
    message: string;
    options: Array<{ value: string; label: string; hint?: string }>;
    initialValue?: string;
    allowBack?: boolean;
  },
): Promise<AskResult<string>> {
  const allowBack = Boolean(args.allowBack);
  const options = withBack(args.options, allowBack);
  if (opts.ask) {
    const lines = options
      .map((o, i) => `  ${i + 1}) ${o.label}${o.hint ? ` (${o.hint})` : ""}`)
      .join("\n");
    writeLine(opts.stdout ?? process.stdout, lines);
    const raw = (
      await plainPrompt(
        opts,
        `${args.message} [default ${args.initialValue ?? "1"}]: `,
      )
    ).trim();
    if (allowBack && raw.toLowerCase() === "back") return { nav: "back" };
    if (!raw) {
      return {
        nav: "next",
        value: args.initialValue ?? args.options[0]!.value,
      };
    }
    const n = Number(raw);
    if (Number.isInteger(n) && n >= 1 && n <= options.length) {
      const val = options[n - 1]!.value;
      if (val === BACK) return { nav: "back" };
      return { nav: "next", value: val };
    }
    if (raw === BACK || raw === "back") return { nav: "back" };
    const byValue = options.find((o) => o.value === raw);
    if (byValue) {
      if (byValue.value === BACK) return { nav: "back" };
      return { nav: "next", value: byValue.value };
    }
    return {
      nav: "next",
      value: args.initialValue ?? args.options[0]!.value,
    };
  }
  const result = await p.select({
    message: args.message,
    options,
    initialValue: args.initialValue,
  });
  if (cancelled(result)) return { nav: mapCancel(allowBack) };
  if (result === BACK) return { nav: "back" };
  return { nav: "next", value: String(result) };
}

async function askMultiSelect(
  opts: InitOptions,
  args: {
    message: string;
    options: Array<{ value: string; label: string; hint?: string }>;
    initialValues?: string[];
    required?: boolean;
  },
): Promise<AskResult<string[]>> {
  if (opts.ask) {
    const lines = args.options
      .slice(0, 40)
      .map((o, i) => `  ${i + 1}) ${o.label}${o.hint ? ` — ${o.hint}` : ""}`)
      .join("\n");
    writeLine(opts.stdout ?? process.stdout, lines);
    const raw = (
      await plainPrompt(
        opts,
        `${args.message} [${(args.initialValues ?? []).join(",") || "1"}]: `,
      )
    ).trim();
    if (raw.toLowerCase() === "back") return { nav: "back" };
    if (!raw) {
      return {
        nav: "next",
        value: args.initialValues ?? [args.options[0]!.value],
      };
    }
    if (/[a-z]/i.test(raw) && !/^\d/.test(raw)) {
      const ids = raw.split(/[,\s]+/).map((s) => s.trim()).filter(Boolean);
      if (ids.includes("back") || ids.includes(BACK)) return { nav: "back" };
      return { nav: "next", value: ids };
    }
    const indexes = raw
      .split(/[,\s]+/)
      .map((s) => Number(s.trim()))
      .filter(
        (n) =>
          Number.isInteger(n) && n >= 1 && n <= args.options.length,
      );
    const picked = indexes.map((i) => args.options[i - 1]!.value);
    if (picked.length === 1 && picked[0] === BACK) return { nav: "back" };
    return {
      nav: "next",
      value:
        picked.length > 0
          ? [...new Set(picked.filter((x) => x !== BACK))]
          : (args.initialValues ?? [args.options[0]!.value]),
    };
  }
  const result = await p.multiselect({
    message: args.message,
    options: args.options,
    initialValues: args.initialValues,
    required: args.required,
  });
  if (cancelled(result)) return { nav: "abort" };
  const arr = result as string[];
  if (arr.length === 1 && arr[0] === BACK) return { nav: "back" };
  return {
    nav: "next",
    value: arr.filter((x) => x !== BACK),
  };
}

async function plainPrompt(
  opts: InitOptions,
  message: string,
): Promise<string> {
  if (opts.ask) return opts.ask(message);
  const rl = readline.createInterface({ input, output });
  try {
    return await rl.question(message);
  } finally {
    rl.close();
  }
}

function writeLine(stream: WritableTextStream, line: string): void {
  stream.write(`${line}\n`);
}

export function renderInitToml(input: {
  vaultRoot: string;
  cacheDir: string;
  apiKey: string;
  baseUrl: string;
  model: string;
  provider: string;
  thinkingMode: boolean;
  reasoningEffort: string;
  categories: string[];
  timezone: string;
  summaryLanguage: string;
  topic: {
    name: string;
    tag: string;
    directions?: string[];
    description?: string;
    detail: boolean;
  };
  email: {
    enabled: boolean;
    mode: "self" | "hosted";
    to: string;
    apiKey: string;
    hostedToken: string;
  };
  linkStyle: "wikilink" | "relative";
  logLevel: "debug" | "info" | "warn" | "error";
  schedule: {
    enabled: boolean;
    on: string;
    intervalHours: number;
    until: string;
    weekdaysOnly: boolean;
  };
}): string {
  const cats = input.categories.map((c) => tomlString(c)).join(", ");
  const rawDirections = input.topic.directions ?? (input.topic.description ? [input.topic.description] : []);
  const directions = rawDirections
    .map((text) => text.trim())
    .filter(Boolean)
    .map((text) => `{ text = ${tomlString(text)}, origin = "manual" }`)
    .join(", ");
  return `# =============================================================================
# arXiv Daily — CLI config
# Path: ~/.config/arxiv-daily/config.toml  (or $XDG_CONFIG_HOME/...)
# May contain secrets — do not commit or share this file publicly.
#
# Editing tips (or hand to an agent):
#   - Research focus: [arxiv].categories and [[arxiv.topics]]
#   - Do not invent service URLs; do not add hosted_base_url
#   - Keep key names; only replace secret values
# Run: arxiv-daily run --today
# =============================================================================

# Do not change unless a release note tells you to.
# Used only for future config format migrations.
schema_version = 1

# Folder where daily/ and papers/ are written (absolute path recommended)
vault_root = ${tomlString(input.vaultRoot)}
# Fetch cache (safe to delete; will be recreated)
cache_dir = ${tomlString(input.cacheDir)}

[llm]
api_key = ${tomlString(input.apiKey)}
base_url = ${tomlString(input.baseUrl)}
model = ${tomlString(input.model)}
# Preset id (deepseek, openai, anthropic, zhipu, custom, ...)
provider = ${tomlString(input.provider)}
# Prefer true for better filter/summarize quality (more tokens/latency)
thinking_mode = ${input.thinkingMode}
# Used when thinking_mode is true: low | medium | high
reasoning_effort = ${tomlString(input.reasoningEffort)}

[arxiv]
# arXiv category ids, e.g. ["astro-ph"], ["cs.LG", "cs.AI"]
categories = [${cats}]
# IANA timezone for "today" (e.g. Asia/Shanghai, America/New_York, UTC)
timezone = ${tomlString(input.timezone)}

# Duplicate the whole [[arxiv.topics]] block to add more topics.
# Clearer directions → better filtering.
[[arxiv.topics]]
name = ${tomlString(input.topic.name)}
tag = ${tomlString(input.topic.tag)}
directions = [${directions}]
# true = auto-generate paper notes (longer per-paper summaries) for this topic
detail = ${input.topic.detail}

[output]
# Maximum papers across all topics in each new daily report (positive integer).
max_daily_papers = ${DEFAULT_MAX_DAILY_PAPERS}
# "zh" or "en"
summary_language = ${tomlString(input.summaryLanguage)}
daily_dir = "arxiv-daily/daily"
papers_dir = "arxiv-daily/papers"
# "wikilink" (Obsidian) or "relative"
link_style = ${tomlString(input.linkStyle)}

[email]
# true = email a digest after a successful daily run (failures never fail the report)
enabled = ${input.email.enabled}
# "self" = your Resend API key; "hosted" = Official delivery Beta (verification token)
mode = ${tomlString(input.email.mode)}
to = ${tomlString(input.email.to)}
# Leave empty for Resend test sender (often only delivers to your Resend account email)
from_email = ""
from_name = "arXiv Daily"
# mode = "self"
api_key = ${tomlString(input.email.apiKey)}
# mode = "hosted" — long code from the verification web page
hosted_token = ${tomlString(input.email.hostedToken)}

[schedule]
# Used by: arxiv-daily schedule install  (does not run a daemon by itself)
enabled = ${input.schedule.enabled}
# First daily fire (machine local time HH:MM)
on = ${tomlString(input.schedule.on)}
# 0 = once per day at on; e.g. 4 = every 4 hours from on until until
interval_hours = ${input.schedule.intervalHours}
until = ${tomlString(input.schedule.until)}
weekdays_only = ${input.schedule.weekdaysOnly}

[advanced]
# debug | info | warn | error
log_level = ${tomlString(input.logLevel)}
# Papers summarized at once (1-8, default 3); lower it if the provider rate-limits you
# generation_concurrency = 3
`;
}

function tomlString(value: string): string {
  return JSON.stringify(value);
}
