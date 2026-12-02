import type { PluginSettings, Topic } from "./types";
import { arxivCategories } from "./categories";
import {
  DIRECTION_ID_MAX_LENGTH,
  DIRECTION_TEXT_MAX_LENGTH,
  TOPIC_TAG_MAX_LENGTH,
  isReservedTopicTag,
} from "./topics";
import { minutesFromHHMM } from "../utils/time";
import { requireLoopbackSidecarUrl } from "../documents/sidecar-document-parser";
import { hasControlCharacter } from "../utils/control-characters";

export interface ValidationResult {
  ok: boolean;
  reasons: string[];
}

export interface VaultRelativeDirectoryValidation {
  ok: boolean;
  value?: string;
  reason?: string;
}

const WINDOWS_RESERVED_DEVICE_NAME_RE =
  /^(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])(?:\.|$)/iu;

/** A portable equality key for already-canonical vault-relative paths. */
export function portablePathCollisionKey(path: string): string {
  return path.normalize("NFC").toUpperCase().toLowerCase().normalize("NFC");
}

/** Return whether two paths collide on portable, case-insensitive filesystems. */
export function vaultRelativeDirectoriesCollide(a: string, b: string): boolean {
  return portablePathCollisionKey(a) === portablePathCollisionKey(b);
}

/** Canonicalize and validate a portable, vault-relative directory setting. */
export function validateVaultRelativeDirectory(
  input: unknown,
): VaultRelativeDirectoryValidation {
  if (typeof input !== "string") {
    return { ok: false, reason: "must be a string" };
  }
  const value = input.trim().replace(/\\/g, "/").normalize("NFC");
  if (!value) return { ok: false, reason: "must not be empty" };
  if (hasControlCharacter(value)) {
    return { ok: false, reason: "must not contain control characters" };
  }
  if (/^(?:\/|[a-z]:|\/\/)/i.test(value)) {
    return { ok: false, reason: "must be vault-relative" };
  }
  if (/^[a-z][a-z0-9+.-]*:/i.test(value)) {
    return { ok: false, reason: "must not be a URL or URI" };
  }
  if (/[<>:"|?*]/u.test(value)) {
    return { ok: false, reason: "contains characters invalid on portable filesystems" };
  }
  const segments = value.split("/");
  if (segments.some((segment) => !segment || segment === "." || segment === "..")) {
    return { ok: false, reason: "must not contain empty or dot path segments" };
  }
  if (segments.some((segment) => segment.toLowerCase() === ".obsidian")) {
    return { ok: false, reason: "must not target the .obsidian directory" };
  }
  if (segments.some((segment) => /[. ]$/u.test(segment))) {
    return { ok: false, reason: "path segments must not end in a dot or space" };
  }
  if (segments.some((segment) => WINDOWS_RESERVED_DEVICE_NAME_RE.test(segment))) {
    return { ok: false, reason: "must not contain Windows reserved device names" };
  }
  return { ok: true, value: segments.join("/") };
}

export function validateLlmConfig(settings: PluginSettings): ValidationResult {
  const reasons: string[] = [];
  if (!settings.llm.apiKey.trim()) reasons.push("LLM API Key is empty");
  if (!settings.llm.baseUrl.trim()) reasons.push("LLM Base URL is empty");
  if (!settings.llm.model.trim()) reasons.push("LLM Model is empty");
  return { ok: reasons.length === 0, reasons };
}

/**
 * ADR 0010 §1 let either a hand-written topic or an eligible library direction
 * carry a run, because confirmed library directions drove a classifier of their
 * own. That classifier retired with the profile document (ADR 0012 / ADR 0014)
 * and directions now live inside topics, so a topic is the only thing that can
 * select a paper — and the only thing worth checking for.
 */
export type FilterValidationOptions = Record<string, never>;

export function validateFilterConfig(
  settings: PluginSettings,
  options: FilterValidationOptions = {},
): ValidationResult {
  const llm = validateLlmConfig(settings);
  const reasons = [...llm.reasons];
  const categories = arxivCategories(settings.arxiv);
  if (categories.length === 0) {
    reasons.push("No arXiv categories configured");
  }
  if (
    settings.output.linkStyle &&
    settings.output.linkStyle !== "wikilink" &&
    settings.output.linkStyle !== "relative"
  ) {
    reasons.push(`Invalid link style: ${settings.output.linkStyle}`);
  }
  if (
    settings.output.summaryLanguage &&
    settings.output.summaryLanguage !== "zh" &&
    settings.output.summaryLanguage !== "en"
  ) {
    reasons.push(`Invalid summary language: ${settings.output.summaryLanguage}`);
  }
  const dailyDir = validateVaultRelativeDirectory(settings.output.dailyDir);
  const papersDir = validateVaultRelativeDirectory(settings.output.papersDir);
  if (!dailyDir.ok) reasons.push(`Invalid daily directory: ${dailyDir.reason}`);
  if (!papersDir.ok) reasons.push(`Invalid papers directory: ${papersDir.reason}`);
  if (
    dailyDir.ok &&
    papersDir.ok &&
    dailyDir.value &&
    papersDir.value &&
    vaultRelativeDirectoriesCollide(dailyDir.value, papersDir.value)
  ) {
    reasons.push("Daily and papers directories must be different");
  }
  const seenCategories = new Set<string>();
  for (const category of settings.arxiv.categories ?? []) {
    const trimmed = category.trim();
    if (!trimmed) {
      reasons.push("arXiv category is empty");
      continue;
    }
    if (seenCategories.has(trimmed)) {
      reasons.push(`Duplicate arXiv category: ${trimmed}`);
    }
    seenCategories.add(trimmed);
  }
  if (settings.arxiv.topics.length === 0) reasons.push("No research topics defined");
  reasons.push(...validateTopicsForReport(settings.arxiv.topics));
  settings.arxiv.topics.forEach((topic, i) => {
    const label = `Topic ${i + 1}`;
    // Directions are what the classifier judges against (ADR 0012 §1), so an
    // empty list is what the researcher has to fix. `description` is the
    // rollback shadow of the first direction and is never edited directly, so
    // naming it here would point at a field the settings page does not show.
    // Reported, never thrown: reporting bad configuration is this function's
    // whole job, so a topic that never went through `normalizeTopic` has to
    // come back as a reason rather than a crash.
    if (!(topic.directions ?? []).some((direction) => direction?.text?.trim())) {
      reasons.push(`${label} has no directions`);
    }
  });
  return { ok: reasons.length === 0, reasons };
}

/** A topic name for a message: one line, and short enough to read. */
function quotedTopicName(name: string): string {
  const flat = name.trim().replace(/\s+/gu, " ");
  return `"${flat.length > 40 ? `${flat.slice(0, 40)}…` : flat}"`;
}

/**
 * Lengths the daily report cannot carry (see {@link TOPIC_TAG_MAX_LENGTH}).
 * Unlike a blank or repeated name these are never a draft worth keeping: no
 * report can hold them, so the settings pages refuse them when they are saved.
 */
export function validateTopicLimits(topics: readonly Topic[]): string[] {
  const reasons: string[] = [];
  topics.forEach((topic, i) => {
    const subject = `Topic ${i + 1} ${quotedTopicName(typeof topic.name === "string" ? topic.name : "")}`;
    const tagLength = typeof topic.tag === "string" ? topic.tag.length : 0;
    if (tagLength > TOPIC_TAG_MAX_LENGTH) {
      reasons.push(`${subject} tag is ${tagLength} characters long; the limit is ${TOPIC_TAG_MAX_LENGTH}, shorten the topic name`);
    }
    (topic.directions ?? []).forEach((direction, j) => {
      const textLength = typeof direction?.text === "string" ? direction.text.length : 0;
      if (textLength > DIRECTION_TEXT_MAX_LENGTH) {
        reasons.push(`${subject} direction ${j + 1} is ${textLength} characters long; the limit is ${DIRECTION_TEXT_MAX_LENGTH}, shorten it`);
      }
      const idLength = typeof direction?.id === "string" ? direction.id.length : 0;
      if (idLength > DIRECTION_ID_MAX_LENGTH) {
        reasons.push(`${subject} direction ${j + 1} has an id of ${idLength} characters; the limit is ${DIRECTION_ID_MAX_LENGTH}`);
      }
    });
  });
  return reasons;
}

/**
 * Everything about the topic list that the daily report cannot be assembled
 * around: a blank or repeated tag, two topics under one heading, and the
 * lengths of {@link validateTopicLimits}. Hosts check it before a run is
 * offered, and the pipeline checks it again before the first model call, so
 * none of it first shows up after the day's model calls were paid for.
 */
export function validateTopicsForReport(topics: readonly Topic[]): string[] {
  const reasons: string[] = [];
  const tags = new Set<string>();
  const nameOwners = new Map<string, number>();
  topics.forEach((topic, i) => {
    const label = `Topic ${i + 1}`;
    const name = typeof topic.name === "string" ? topic.name : "";
    if (!name.trim()) reasons.push(`${label} name is empty`);
    const tag = typeof topic.tag === "string" ? topic.tag.trim() : "";
    if (!tag) {
      reasons.push(`${label} tag is empty`);
    } else if (isReservedTopicTag(tag)) {
      reasons.push(`${label} tag "${tag}" is reserved for skipped papers; choose another tag`);
    } else if (tags.has(tag)) {
      reasons.push(`Duplicate topic tag: ${tag}`);
    } else {
      tags.add(tag);
    }
    // The report gives every topic a heading of its own name, and the daily
    // preflight compares names exactly, so this does too.
    const owner = name.trim() ? nameOwners.get(name) : undefined;
    if (owner !== undefined) {
      reasons.push(`Topics ${owner + 1} and ${i + 1} are both named ${quotedTopicName(name)}; give each topic its own name`);
    } else if (name.trim()) {
      nameOwners.set(name, i);
    }
  });
  reasons.push(...validateTopicLimits(topics));
  return reasons;
}

export function validateScheduleConfig(settings: PluginSettings): ValidationResult {
  const reasons: string[] = [];
  let start: number | null = null;
  let end: number | null = null;
  try {
    start = minutesFromHHMM(settings.schedule.runAtLocal);
  } catch {
    reasons.push(`Invalid run window start: ${settings.schedule.runAtLocal}`);
  }
  try {
    end = minutesFromHHMM(settings.schedule.runUntilLocal);
  } catch {
    reasons.push(`Invalid run window end: ${settings.schedule.runUntilLocal}`);
  }
  if (start != null && end != null && start > end) {
    reasons.push(
      "Run window start must be earlier than or equal to the end; overnight windows are not supported",
    );
  }
  return { ok: reasons.length === 0, reasons };
}

export function validateSchedulerConfig(settings: PluginSettings): ValidationResult {
  const filter = validateFilterConfig(settings);
  const schedule = validateScheduleConfig(settings);
  return {
    ok: filter.ok && schedule.ok,
    reasons: [...filter.reasons, ...schedule.reasons],
  };
}

/**
 * Remote embedding configuration is only required when the embedding mode
 * is `remote` (ADR 0008); the local mode needs none of it.
 */
export function validateEmbeddingConfig(settings: PluginSettings): ValidationResult {
  const reasons: string[] = [];
  if (settings.embedding.mode === "remote") {
    if (!settings.embedding.baseUrl.trim()) reasons.push("Embedding Base URL is empty");
    if (!settings.embedding.apiKey.trim()) reasons.push("Embedding API Key is empty");
    if (!settings.embedding.model.trim()) reasons.push("Embedding Model is empty");
    if (!Number.isInteger(settings.embedding.dimension) || settings.embedding.dimension <= 0) {
      reasons.push("Embedding dimension must be a positive integer");
    }
  }
  return { ok: reasons.length === 0, reasons };
}

/** Validate the optional local parser endpoints before the host can probe them. */
export function validateLocalPdfParserSidecarConfig(settings: PluginSettings): ValidationResult {
  const sidecar = settings.pdfParserSidecar;
  if (!sidecar.enabled) return { ok: true, reasons: [] };
  try {
    const capabilitiesUrl = requireLoopbackSidecarUrl(sidecar.capabilitiesUrl);
    const parseUrl = requireLoopbackSidecarUrl(sidecar.parseUrl);
    if (capabilitiesUrl.origin !== parseUrl.origin) {
      return {
        ok: false,
        reasons: ["Local PDF parser capability and parse endpoints must share the same loopback origin"],
      };
    }
  } catch {
    return {
      ok: false,
      reasons: ["Local PDF parser endpoints must be literal HTTP loopback URLs"],
    };
  }
  return { ok: true, reasons: [] };
}
