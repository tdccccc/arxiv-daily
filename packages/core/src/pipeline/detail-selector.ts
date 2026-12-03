import { isLlmContentBlockedError, type LlmClient } from "../llm/client";
import type { MetricsObserver } from "../metrics/generation";
import injectionGuardEn from "../prompts/injection-guard.en.md";
import detailSelectorSystemTemplate from "../prompts/detail-selector.system.md";
import { renderPrompt } from "../prompts/render";
import { isCancellationError, throwIfCancelled } from "../services/cancellation";
import type { Logger } from "../services/logger";
import type { Topic } from "../settings/types";
import type { DailyPaperWithContent } from "./summarizer";
import { unwrapSingleCodeFence } from "./paper-filter";
import { escapePaperDataFence } from "./prompt-safety";
import { normalizeTopicDirectionHits } from "./topic-direction-hits";

export const DETAIL_SELECTOR_FULL_TEXT_CHAR_LIMIT = 12_000;
export const DETAIL_SELECTOR_REASON_CHAR_LIMIT = 500;
/**
 * Maximum rendered candidate text sent in one detail-selector request.
 * Sized so an ordinary day stays one request while large `maxDailyPapers` days
 * with full-text excerpts split safely below model context limits.
 */
export const DETAIL_SELECTOR_BATCH_CHAR_BUDGET = 100_000;
/**
 * Most single candidates a selection run may set aside on content-safety
 * refusals before treating the refusal as prompt-wide rather than per-paper.
 */
const DETAIL_SELECTOR_MAX_REFUSED_PAPERS = 8;
/** The first answer plus one re-ask that names the broken rule; a third would repeat the whole request yet again. */
export const DETAIL_SELECTOR_ANSWER_ATTEMPTS = 2;

export interface DetailSelectionPolicy {
  normalThreshold: number;
  exceptionalThreshold: number;
  softLimit: number;
}

export interface DetailSelectorDeps {
  llm: LlmClient;
  logger: Logger;
  signal?: AbortSignal;
  onMetrics?: MetricsObserver;
}

export interface DetailSelectionEvaluation {
  id: string;
  score: number;
  reason: string;
}

export interface DetailSelectionResult {
  /** Evaluations for every eligible candidate, in candidate input order. */
  evaluations: DetailSelectionEvaluation[];
  /** Deterministically selected evaluations, ordered by score descending then ID. */
  selected: DetailSelectionEvaluation[];
  /**
   * Why nothing was selected although there were candidates: the model could
   * not be reached, or its answers kept failing validation. Absent when the
   * answer was simply that no candidate qualifies, so a host can tell "no
   * notes today" from "notes could not be chosen today".
   */
  skipped?: { reason: string };
}

interface DetailCandidate {
  paper: DailyPaperWithContent;
  topic: Topic;
}

interface PreparedDetailCandidate {
  candidate: DetailCandidate;
  block: string;
}

interface RefusedCandidates {
  candidates: DetailCandidate[];
  first?: Error;
}

type BatchEvaluationResult =
  | { ok: true; evaluations: DetailSelectionEvaluation[] }
  | { ok: false; skippedReason: string };

const EMPTY_RESULT: DetailSelectionResult = {
  evaluations: [],
  selected: [],
};

/** Split prepared candidates in order into batches within `budget` (never empty, never reordered). */
function splitCandidateBatches(
  prepared: readonly PreparedDetailCandidate[],
  budget = DETAIL_SELECTOR_BATCH_CHAR_BUDGET,
): PreparedDetailCandidate[][] {
  const batches: PreparedDetailCandidate[][] = [];
  let current: PreparedDetailCandidate[] = [];
  let size = 0;
  for (const item of prepared) {
    const cost = item.block.length + 1;
    if (current.length > 0 && size + cost > budget) {
      batches.push(current);
      current = [];
      size = 0;
    }
    current.push(item);
    size += cost;
  }
  if (current.length > 0) batches.push(current);
  return batches;
}

export function buildDetailSelectorSystemPrompt(): string {
  return renderPrompt(detailSelectorSystemTemplate, {
    injectionGuard: injectionGuardEn,
  });
}

export async function selectDetailPapers(
  papers: readonly DailyPaperWithContent[],
  topics: readonly Topic[],
  policy: DetailSelectionPolicy,
  deps: DetailSelectorDeps,
): Promise<DetailSelectionResult> {
  throwIfCancelled(deps.signal);

  if (!isValidPolicy(policy)) {
    deps.logger.warn("detail-selector: invalid selection policy; selecting no papers");
    return emptyResult();
  }

  const topicByTag = new Map(topics.map((topic) => [topic.tag, topic] as const));
  const candidates = papers
    .map((paper): DetailCandidate | null => {
      const topic = topicByTag.get(paper.category);
      if (
        !topic?.detail ||
        !paper.fullSections?.trim() ||
        Boolean(paper.paperPath?.trim())
      ) {
        return null;
      }
      return { paper, topic };
    })
    .filter((candidate): candidate is DetailCandidate => candidate !== null);

  if (candidates.length === 0) {
    deps.logger.info("detail-selector: no eligible candidates; skipping LLM call");
    return emptyResult();
  }

  const candidateIds = new Set<string>();
  for (const { paper } of candidates) {
    if (candidateIds.has(paper.id)) {
      deps.logger.warn(
        `detail-selector: duplicate candidate id ${paper.id}; selecting no papers`,
      );
      return emptyResult();
    }
    candidateIds.add(paper.id);
  }

  const prepared = candidates.map((candidate) => ({
    candidate,
    block: buildCandidateBlock(candidate),
  }));
  const batches = splitCandidateBatches(prepared);
  if (batches.length > 1) {
    deps.logger.info(
      `detail-selector: ${candidates.length} candidates exceed one request, scoring in ${batches.length} batches`,
    );
  }

  const systemPrompt = buildDetailSelectorSystemPrompt();
  const refused: RefusedCandidates = { candidates: [] };
  const allEvaluations: DetailSelectionEvaluation[] = [];

  for (const [index, batch] of batches.entries()) {
    const label = batches.length > 1 ? ` batch=${index + 1}/${batches.length}` : "";
    deps.logger.info(
      `detail-selector: sending ${batch.length} candidates to LLM for scoring${label}`,
    );
    const batchResult = await evaluateCandidateBatch(batch, systemPrompt, deps, refused);
    if (!batchResult.ok) return skippedResult(batchResult.skippedReason);
    allEvaluations.push(...batchResult.evaluations);
  }

  if (refused.candidates.length === candidates.length) {
    deps.logger.warn("detail-selector: LLM call failed; selecting no papers", refused.first);
    return skippedResult(
      `the model provider refused the note-selection request (${errorMessage(refused.first)})`,
    );
  }
  if (refused.candidates.length > 0) {
    deps.logger.warn(
      `detail-selector: the model provider refused ${refused.candidates.length} candidate(s), set aside: ${
        refused.candidates.map(({ paper }) => paper.id).join(", ")
      }`,
    );
  }

  return chooseSelected(allEvaluations, candidates, policy, deps.logger);
}

async function evaluateCandidateBatch(
  batch: readonly PreparedDetailCandidate[],
  systemPrompt: string,
  deps: DetailSelectorDeps,
  refused: RefusedCandidates,
): Promise<BatchEvaluationResult> {
  throwIfCancelled(deps.signal);
  const userContent = buildCandidateContent(batch);
  const batchIds = new Set(batch.map(({ candidate }) => candidate.paper.id));
  let userTurn = userContent;
  for (let attempt = 1; ; attempt += 1) {
    let raw: string;
    try {
      raw = await deps.llm.call(
        [
          { role: "system", content: systemPrompt },
          { role: "user", content: userTurn },
        ],
        { temperature: 0, signal: deps.signal, onMetrics: deps.onMetrics },
      );
    } catch (error) {
      if (isCancellationError(error)) throw error;
      if (isLlmContentBlockedError(error)) {
        refused.first ??= error;
        if (batch.length === 1) {
          refused.candidates.push(batch[0]!.candidate);
          if (refused.candidates.length > DETAIL_SELECTOR_MAX_REFUSED_PAPERS) {
            deps.logger.warn("detail-selector: LLM call failed; selecting no papers", refused.first);
            return {
              ok: false,
              skippedReason: `the model provider refused the note-selection request (${errorMessage(refused.first)})`,
            };
          }
          return { ok: true, evaluations: [] };
        }
        deps.logger.warn(
          `detail-selector: the model provider refused a request of ${batch.length} candidates; narrowing down the cause`,
        );
        const middle = Math.ceil(batch.length / 2);
        const evaluations: DetailSelectionEvaluation[] = [];
        for (const half of [batch.slice(0, middle), batch.slice(middle)]) {
          const halfResult = await evaluateCandidateBatch(half, systemPrompt, deps, refused);
          if (!halfResult.ok) return halfResult;
          evaluations.push(...halfResult.evaluations);
        }
        return { ok: true, evaluations };
      }
      deps.logger.warn("detail-selector: LLM call failed; selecting no papers", error);
      return {
        ok: false,
        skippedReason: `the model could not be reached for the note selection (${errorMessage(error)})`,
      };
    }
    throwIfCancelled(deps.signal);

    const evaluations = parseEvaluations(unwrapSingleCodeFence(raw), batchIds);
    if (evaluations.ok) return { ok: true, evaluations: evaluations.value };
    if (attempt >= DETAIL_SELECTOR_ANSWER_ATTEMPTS) {
      deps.logger.warn(
        `detail-selector: invalid LLM response (${evaluations.reason}); selecting no papers`,
      );
      return {
        ok: false,
        skippedReason: `the model's note-selection answer failed validation ${attempt} times (${evaluations.reason})`,
      };
    }
    deps.logger.warn(
      `detail-selector: invalid LLM response (${evaluations.reason}); asking once more`,
    );
    // Same request with the broken rule appended to the user turn; nothing of
    // the model's own answer is echoed back.
    userTurn = `${userContent}\n\n${correctionGuidance(evaluations.reason)}`;
  }
}

function chooseSelected(
  evaluations: readonly DetailSelectionEvaluation[],
  candidates: readonly DetailCandidate[],
  policy: DetailSelectionPolicy,
  logger: Logger,
): DetailSelectionResult {
  const byId = new Map(evaluations.map((evaluation) => [evaluation.id, evaluation]));
  const inputOrdered = candidates
    .map(({ paper }) => byId.get(paper.id))
    .filter((evaluation): evaluation is DetailSelectionEvaluation => evaluation !== undefined);
  const eligible = inputOrdered
    .filter((evaluation) => evaluation.score >= policy.normalThreshold)
    .sort(compareEvaluations);
  const selected = eligible.filter(
    (evaluation, index) =>
      index < policy.softLimit || evaluation.score >= policy.exceptionalThreshold,
  );

  logger.info(
    `detail-selector: selected ${selected.length}/${candidates.length} candidates`,
  );
  return { evaluations: inputOrdered, selected };
}

function correctionGuidance(reason: string): string {
  return `The previous reply failed validation: ${reason}. Reply again with exactly one JSON object `
    + `{"papers":[{"id":"…","score":0,"reason":"…"}]} that has one record per candidate ID, integer `
    + `scores from 0 to 100, non-empty reason strings of at most ${DETAIL_SELECTOR_REASON_CHAR_LIMIT} characters, `
    + "no markdown fences and no text outside the JSON object.";
}

function errorMessage(error: unknown): string {
  return error instanceof Error && error.message ? error.message : String(error);
}

function buildCandidateBlock({ paper, topic }: DetailCandidate): string {
  const fullText = paper.fullSections!.trim().slice(0, DETAIL_SELECTOR_FULL_TEXT_CHAR_LIMIT);
  const directions = scoringDirections(paper, topic)
    .map((text) => `- ${escapePaperDataFence(text)}`).join("\n");
  return [
    "---",
    `ID: ${escapePaperDataFence(paper.id)}`,
    `Title: ${escapePaperDataFence(paper.title)}`,
    `Abstract: ${escapePaperDataFence(paper.abstract)}`,
    `Topic tag: ${escapePaperDataFence(topic.tag)}`,
    `Research directions:\n${directions}`,
    `Key full-text excerpt:\n${escapePaperDataFence(fullText)}`,
  ].join("\n");
}

function buildCandidateContent(candidates: readonly PreparedDetailCandidate[]): string {
  return `Score every candidate below.\n\n<paper_data>\n${
    candidates.map(({ block }) => block).join("\n")
  }\n</paper_data>`;
}

function scoringDirections(paper: DailyPaperWithContent, topic: Topic): string[] {
  const hits = normalizeTopicDirectionHits(paper.topicDirections);
  if (hits && hits.every(({ tag, text }) =>
    tag === paper.category && tag === topic.tag && text.trim().length > 0)) {
    // The filter's snapshot remains the scoring context even if settings were
    // edited afterwards; current direction text must not rewrite that match.
    return hits.map(({ text }) => text);
  }
  return topic.directions.map(({ text }) => text.trim()).filter(Boolean);
}

function parseEvaluations(
  raw: string,
  candidateIds: ReadonlySet<string>,
): { ok: true; value: DetailSelectionEvaluation[] } | { ok: false; reason: string } {
  let value: unknown;
  try {
    value = JSON.parse(raw);
  } catch {
    return { ok: false, reason: "response is not strict JSON" };
  }

  if (!isPlainObject(value) || !hasExactKeys(value, ["papers"]) || !Array.isArray(value.papers)) {
    return { ok: false, reason: "root must be exactly {papers:[...]}" };
  }
  if (value.papers.length !== candidateIds.size) {
    return { ok: false, reason: "candidate record count mismatch" };
  }

  const seen = new Set<string>();
  const evaluations: DetailSelectionEvaluation[] = [];
  for (const record of value.papers) {
    if (!isPlainObject(record) || !hasExactKeys(record, ["id", "score", "reason"])) {
      return { ok: false, reason: "paper record has an invalid shape" };
    }
    if (typeof record.id !== "string" || !candidateIds.has(record.id)) {
      return { ok: false, reason: "paper record has an unknown id" };
    }
    if (seen.has(record.id)) {
      return { ok: false, reason: "paper record has a duplicate id" };
    }
    if (
      typeof record.score !== "number" ||
      !Number.isFinite(record.score) ||
      !Number.isInteger(record.score) ||
      record.score < 0 ||
      record.score > 100
    ) {
      return { ok: false, reason: `paper ${record.id} has an invalid score` };
    }
    if (
      typeof record.reason !== "string" ||
      record.reason.trim().length === 0 ||
      record.reason.length > DETAIL_SELECTOR_REASON_CHAR_LIMIT
    ) {
      return { ok: false, reason: `paper ${record.id} has an invalid reason` };
    }
    seen.add(record.id);
    evaluations.push({
      id: record.id,
      score: record.score,
      reason: record.reason.trim(),
    });
  }

  for (const id of candidateIds) {
    if (!seen.has(id)) return { ok: false, reason: `missing paper record for ${id}` };
  }
  return { ok: true, value: evaluations };
}

function isValidPolicy(policy: DetailSelectionPolicy): boolean {
  return (
    isThreshold(policy.normalThreshold) &&
    isThreshold(policy.exceptionalThreshold) &&
    policy.exceptionalThreshold >= policy.normalThreshold &&
    Number.isSafeInteger(policy.softLimit) &&
    policy.softLimit >= 0 &&
    policy.softLimit <= 20
  );
}

function isThreshold(value: number): boolean {
  return Number.isFinite(value) && value >= 0 && value <= 100;
}

function compareEvaluations(
  left: DetailSelectionEvaluation,
  right: DetailSelectionEvaluation,
): number {
  return right.score - left.score || left.id.localeCompare(right.id);
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function hasExactKeys(value: Record<string, unknown>, expected: readonly string[]): boolean {
  const actual = Object.keys(value).sort();
  const sortedExpected = [...expected].sort();
  return (
    actual.length === sortedExpected.length &&
    actual.every((key, index) => key === sortedExpected[index])
  );
}

function emptyResult(): DetailSelectionResult {
  return { ...EMPTY_RESULT, evaluations: [], selected: [] };
}

function skippedResult(reason: string): DetailSelectionResult {
  return { ...emptyResult(), skipped: { reason } };
}
