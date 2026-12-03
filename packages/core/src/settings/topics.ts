import { slugify } from "../utils/slugify";
import type { Direction, DirectionOrigin, Topic } from "./types";

const DIRECTION_ORIGINS: readonly DirectionOrigin[] = ["manual", "migrated", "library"];

/**
 * What the daily report can carry of a topic. A report records, per paper, the
 * directions that selected it (tag, id, text), and that record holds no more
 * than this; a longer value makes the whole day fail once the model calls are
 * already paid for, so the settings pages hold to the same limits.
 */
export const TOPIC_TAG_MAX_LENGTH = 120 as const;
export const DIRECTION_TEXT_MAX_LENGTH = 1_000 as const;
export const DIRECTION_ID_MAX_LENGTH = 128 as const;

/** A derived tag stops here, leaving room for a uniqueness suffix inside {@link TOPIC_TAG_MAX_LENGTH}. */
const DERIVED_TOPIC_TAG_MAX_LENGTH = 100;

/**
 * Classifier category tag reserved to mean "not relevant to any topic".
 * A topic tagged `"skip"` collides with the classifier contract and breaks
 * filtering, so validation rejects it and tag derivation avoids producing it.
 */
export const RESERVED_TOPIC_TAG = "skip" as const;

export function isReservedTopicTag(tag: string): boolean {
  return tag.trim().toLowerCase() === RESERVED_TOPIC_TAG;
}

/**
 * The tag a topic name maps to: its slug, shortened when the name is a
 * sentence. Every place that derives a tag from a name goes through here, so
 * a tag recognised as "still following its name" is the one a rename produces.
 */
export function topicTagFromName(name: string): string {
  const slug = slugify(name);
  let tag = slug;
  if (tag.length > DERIVED_TOPIC_TAG_MAX_LENGTH) {
    tag = tag.slice(0, DERIVED_TOPIC_TAG_MAX_LENGTH);
    const last = tag.charCodeAt(tag.length - 1);
    if (last >= 0xd800 && last <= 0xdbff) tag = tag.slice(0, -1);
    tag = tag.replace(/-+$/u, "");
  }
  if (isReservedTopicTag(tag)) return `${tag}-topic`;
  return tag;
}

/**
 * A topic as a quick-start template describes it, before it is given an
 * identity. Directions are plain lines here; `description` is derived, never
 * authored.
 */
export interface TopicSeed {
  name: string;
  tag: string;
  detail: boolean;
  /** One line each, in order. The first becomes the description shadow. */
  directions: string[];
}

/**
 * Turn a template seed into a real topic. Its directions are `manual`: the
 * user picked a template, so nothing was carried over from an older format
 * and calling them `migrated` would be a lie.
 */
export function topicFromSeed(seed: TopicSeed): Topic {
  return normalizeTopic({
    ...seed,
    directions: seed.directions.map((text) => ({ text, origin: "manual" })),
  });
}

function toOrigin(value: unknown): DirectionOrigin {
  return DIRECTION_ORIGINS.includes(value as DirectionOrigin)
    ? (value as DirectionOrigin)
    : "manual";
}

function toDirection(raw: unknown): Direction | null {
  const stored = (raw ?? {}) as Record<string, unknown>;
  const text = typeof stored.text === "string" ? stored.text.trim() : "";
  if (!text) return null;
  return {
    id: typeof stored.id === "string" && stored.id ? stored.id : crypto.randomUUID(),
    text,
    origin: toOrigin(stored.origin),
  };
}

/**
 * The rollback shadow for a direction list (ADR 0012). The one definition of
 * the rule, so the settings page can keep the shadow in step while editing
 * without becoming a second author of it.
 */
export function deriveTopicDescription(directions: readonly Direction[]): string {
  return directions[0]?.text.trim() ?? "";
}

/**
 * Bring one topic to the current shape and restore the shadow invariant
 * `description === directions[0]?.text ?? ""` (ADR 0012).
 *
 * `directions` is the authority. A topic stored before directions existed
 * carries its interest in `description`, and that text becomes its first
 * direction; once directions are present, a stale `description` written by an
 * older build is overwritten rather than merged. Every path that produces a
 * topic — settings migration, the CLI's TOML reader, the settings page, the
 * quick-start templates — must go through here, so the shadow has exactly one
 * writer.
 */
export function normalizeTopic(raw: unknown): Topic {
  const stored = (raw ?? {}) as Record<string, unknown>;

  // Presence of the key, not its length, decides who is authoritative. A file
  // written before directions existed has no key at all, so its description is
  // migrated. A caller that passes `directions` — the settings page removing
  // the last one included — is stating the full list, and an empty list must
  // stay empty rather than being resurrected from the stale shadow.
  const legacyText = typeof stored.description === "string" ? stored.description.trim() : "";
  const directions: Direction[] = Array.isArray(stored.directions)
    ? stored.directions.map(toDirection).filter((d): d is Direction => d !== null)
    : legacyText
      ? [{ id: crypto.randomUUID(), text: legacyText, origin: "migrated" }]
      : [];

  return {
    id: typeof stored.id === "string" && stored.id ? stored.id : crypto.randomUUID(),
    name: typeof stored.name === "string" ? stored.name : "",
    tag: typeof stored.tag === "string" ? stored.tag : "",
    description: deriveTopicDescription(directions),
    directions,
    detail: stored.detail === true,
  };
}
