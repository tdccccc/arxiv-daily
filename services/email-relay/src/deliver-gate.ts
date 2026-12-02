import { utcDateKey } from "./crypto";
import {
  BodyTooLargeError,
  DELIVER_MAX_BODY_BYTES,
  TEST_QUOTA_MAX_BODY_BYTES,
  parseJsonObject,
  readJsonObjectWithByteLimit,
} from "./json-body";
import {
  validateDeliverRequest,
  type DeliverBody,
  type DeliveryKeyKind,
  type ValidatedDeliverRequest,
} from "./deliver-logic";
import {
  configuredIdentitySecret,
  dailyQuotaLimit,
  hashLegacyAutoDeliveryIdentity,
  hashRecipientIdentity,
  type AuthenticatedDevice,
  type Env,
  type LegacyDeliveryEvidence,
} from "./kv";
import {
  authorizeAutomaticDelivery,
  handleCutoverControlFetch,
} from "./cutover-control";
import {
  ResendProviderError,
  ResendTransportError,
  sendResendEmail,
} from "./resend";

const LEDGER_INDEX_KEY = "ledger:index:v2";
const LEDGER_PREFIX = "ledger:v2:";
const AUTO_LEDGER_LIMIT = 5_000;
const TEST_LEDGER_LIMIT = 1_000;
const TEST_TERMINAL_RETENTION_MS = 30 * 24 * 60 * 60 * 1000;
const PRE_ATTEMPT_RECOVERY_GRACE_MS = 5 * 60 * 1000;
const TEST_QUOTA_OBJECT_PREFIX = "recipient-test-quota-v2:";
const TEST_QUOTA_RESERVE_PATH = "/quota/test/reserve";
const TEST_QUOTA_RELEASE_PATH = "/quota/test/release";
const TEST_QUOTA_STORAGE_PREFIX = "test-quota:v2:";
const DAY_MS = 24 * 60 * 60 * 1000;

interface LedgerIndexEntry {
  keyHash: string;
  keyKind: DeliveryKeyKind;
}

interface LedgerIndex {
  schemaVersion: 2;
  entries: LedgerIndexEntry[];
}

interface LedgerRecord {
  schemaVersion: 2;
  keyHash: string;
  keyKind: DeliveryKeyKind;
  /** Test-only binding; automatic records are recipient scoped. */
  deviceIdentity?: string;
  recipientIdentity: string;
  fingerprint: string;
  status:
    | "reserved"
    | "attempted"
    | "done"
    | "rejected"
    | "legacy-done"
    | "legacy-attempted";
  createdAt: string;
  updatedAt: string;
  pendingAt: string;
  attemptedAt?: string;
  doneAt?: string;
  rejectedAt?: string;
  quotaDay?: string;
  quotaReserved: boolean;
  response?: { ok: true };
  /** Relay-mapped status only; provider status and body are never retained. */
  rejectionStatus?: 422 | 429;
  /** Imported from provider-fenced legacy evidence; no raw key or recipient is retained. */
  legacyImported?: true;
}

interface PreparedDelivery {
  kind: "send";
  ledgerKey: string;
  record: LedgerRecord;
}

interface ImmediateResponse {
  kind: "response";
  response: Response;
}

type PrepareResult = PreparedDelivery | ImmediateResponse;

interface TestQuotaDayRecord {
  schemaVersion: 1;
  reserved: string[];
}

interface TestQuotaReserveResult {
  allowed: boolean;
  used: number;
  limit: number;
}

type LocalTestPrepareResult =
  | PrepareResult
  | { kind: "reserve"; quotaDay: string; quotaKey: string };

/**
 * Recipient automatic gates, device test ledgers, recipient-scoped test daily
 * quotas, and cutover control serialize within their respective scopes.
 */
export class DeliverGate {
  constructor(
    private readonly state: DurableObjectState,
    private readonly env: Env,
    private readonly now: () => Date = () => new Date(),
  ) {}

  async fetch(request: Request): Promise<Response> {
    const control = await handleCutoverControlFetch(
      this.state,
      this.env,
      this.now,
      request,
    );
    if (control) return control;
    const testQuota = await handleTestQuotaFetch(
      this.state,
      this.env,
      this.now,
      request,
    );
    if (testQuota) return testQuota;
    if (request.method !== "POST") {
      return Response.json({ error: "method not allowed" }, { status: 405 });
    }
    return this.state.blockConcurrencyWhile(() => this.handle(request));
  }

  async alarm(): Promise<void> {
    await this.state.blockConcurrencyWhile(async () => {
      const now = this.now();
      await this.cleanupExpiredTests(now);
      await this.scheduleCleanupAlarm(now);
    });
  }

  private async readImportedLegacyLedger(
    request: ValidatedDeliverRequest,
    device: AuthenticatedDevice,
  ): Promise<ImmediateResponse | undefined> {
    const raw = await this.state.storage.get<unknown>(
      `${LEDGER_PREFIX}${request.logicalKeyHash}`,
    );
    if (raw === undefined) return undefined;
    const record = normalizeLedgerRecord(raw);
    if (
      record.deviceIdentity !== undefined ||
      record.recipientIdentity !== device.recipientIdentity ||
      record.fingerprint !== request.fingerprint ||
      record.keyKind !== "auto"
    ) {
      return undefined;
    }
    if (record.status === "legacy-done") return legacyImportResponse("done");
    if (record.status === "legacy-attempted") {
      return legacyImportResponse("attempted");
    }
    return undefined;
  }

  private async handle(request: Request): Promise<Response> {
    const deviceIdentity = request.headers.get("X-Device-Identity") ?? "";
    const recipientIdentity = request.headers.get("X-Recipient-Identity") ?? "";
    const deviceCreatedAt = request.headers.get("X-Device-Created-At") ?? "";
    const deliveryGeneration = request.headers.get(
      "X-Device-Delivery-Generation",
    );
    const protocolGeneration = request.headers.get(
      "X-Device-Protocol-Generation",
    );
    const buildIdentity = request.headers.get("X-Device-Build-Identity") ?? "";
    const readyGeneration = request.headers.get("X-Device-Ready-Generation");
    const parsedProtocolGeneration = positiveInteger(protocolGeneration);
    const parsedReadyGeneration = positiveInteger(readyGeneration);
    if (
      !isHash(deviceIdentity) ||
      !isHash(recipientIdentity) ||
      !validTimestamp(deviceCreatedAt)
    ) {
      return Response.json(
        { error: "authenticated device binding is missing", ambiguous: false },
        { status: 503 },
      );
    }

    let body: DeliverBody;
    try {
      body = await readJsonObjectWithByteLimit(request, DELIVER_MAX_BODY_BYTES);
    } catch (error) {
      if (error instanceof BodyTooLargeError) {
        return Response.json(
          { error: "delivery payload is too large" },
          { status: 413 },
        );
      }
      return Response.json({ error: "invalid JSON body" }, { status: 400 });
    }
    const normalizedTo = typeof body.to === "string" ? body.to.trim().toLowerCase() : "";
    const identitySecret = configuredIdentitySecret(this.env);
    const computedRecipient = identitySecret && normalizedTo
      ? await hashRecipientIdentity(normalizedTo, identitySecret)
      : "";
    if (!normalizedTo || !identitySecret || computedRecipient !== recipientIdentity) {
      return Response.json(
        { error: "authenticated recipient binding does not match" },
        { status: 403 },
      );
    }

    const device: AuthenticatedDevice = {
      identity: deviceIdentity,
      recipientIdentity,
      email: normalizedTo,
      createdAt: deviceCreatedAt,
      ...(deliveryGeneration === "2" ? { deliveryGeneration: 2 as const } : {}),
      ...(parsedProtocolGeneration !== undefined
        ? { protocolGeneration: parsedProtocolGeneration }
        : {}),
      ...(isBuildIdentity(buildIdentity) ? { buildIdentity } : {}),
      ...(parsedReadyGeneration !== undefined
        ? { readyGeneration: parsedReadyGeneration }
        : {}),
    };
    const validated = await validateDeliverRequest({
      device,
      idempotencyHeader: request.headers.get("Idempotency-Key"),
      body,
    });
    if (!validated.ok) {
      return Response.json(
        { error: validated.error },
        { status: validated.status },
      );
    }

    let legacyEvidence: LegacyDeliveryEvidence = "none";
    if (validated.value.keyKind === "auto") {
      try {
        const evidenceIdentity = await hashLegacyAutoDeliveryIdentity(
          identitySecret,
          validated.value.date,
          device.email,
        );
        const decision = await authorizeAutomaticDelivery(this.env, {
          evidenceIdentity,
          deliveryGeneration: device.deliveryGeneration,
          protocolGeneration: device.protocolGeneration,
          buildIdentity: device.buildIdentity,
          readyGeneration: device.readyGeneration,
        });
        if (!decision.authorized) throw new Error("automatic delivery is locked");
        const imported = await this.readImportedLegacyLedger(validated.value, device);
        if (imported) return imported.response;
        legacyEvidence = decision.legacyEvidence;
      } catch {
        return Response.json(
          { error: "delivery cutover is not ready", ambiguous: false },
          { status: 503 },
        );
      }
    }

    const now = this.now();
    let prepared: PrepareResult;
    try {
      await this.cleanupExpiredTests(now);
      prepared = await this.prepare(validated.value, device, legacyEvidence, now);
    } catch {
      return Response.json(
        { error: "delivery ledger is unavailable", ambiguous: false },
        { status: 503 },
      );
    }
    if (prepared.kind === "response") return prepared.response;

    const attempted: LedgerRecord = {
      ...prepared.record,
      status: "attempted",
      attemptedAt: now.toISOString(),
      updatedAt: now.toISOString(),
    };
    try {
      await this.state.storage.put(prepared.ledgerKey, attempted);
    } catch {
      // No provider invocation occurred. The reserved record may be reclaimed
      // after the bounded grace period without consuming another quota slot.
      return Response.json(
        { error: "delivery attempt could not be started", ambiguous: false },
        { status: 503 },
      );
    }

    try {
      await sendResendEmail(this.env, {
        to: validated.value.to,
        subject: validated.value.subject,
        html: validated.value.html || `<pre>${escapeHtml(validated.value.text)}</pre>`,
        text: validated.value.text || stripTags(validated.value.html),
        idempotencyKey: validated.value.providerKey,
      });
    } catch (error) {
      if (error instanceof ResendProviderError && !error.ambiguous) {
        const rejectionStatus = providerRejectionStatus(error.status);
        try {
          await this.recordDefinitiveRejection(
            prepared.ledgerKey,
            attempted,
            rejectionStatus,
            this.now(),
          );
        } catch {
          return Response.json(
            {
              error: "provider rejected delivery but ledger update is uncertain",
              ambiguous: true,
            },
            { status: 502 },
          );
        }
        return definitiveRejectionResponse(rejectionStatus);
      }
      const reason =
        error instanceof ResendTransportError || error instanceof ResendProviderError
          ? "provider_outcome_ambiguous"
          : "provider_outcome_unknown";
      return Response.json(
        { error: reason, ambiguous: true },
        { status: 502 },
      );
    }

    const completedAt = this.now();
    const done: LedgerRecord = {
      ...attempted,
      status: "done",
      updatedAt: completedAt.toISOString(),
      doneAt: completedAt.toISOString(),
      response: { ok: true },
    };
    try {
      await this.state.storage.put(prepared.ledgerKey, done);
    } catch {
      // The attempted record and quota remain blocking. Returning success here
      // would make replay fidelity depend on a write that did not complete.
      return Response.json(
        { error: "provider accepted delivery but completion storage failed", ambiguous: true },
        { status: 502 },
      );
    }

    if (done.keyKind === "test") {
      await this.scheduleCleanupAlarm(completedAt).catch(() => undefined);
    }
    return Response.json(done.response, { status: 200 });
  }

  private async prepare(
    request: ValidatedDeliverRequest,
    device: AuthenticatedDevice,
    legacyEvidence: LegacyDeliveryEvidence,
    now: Date,
  ): Promise<PrepareResult> {
    if (request.keyKind === "test") {
      return this.prepareTest(request, device, now);
    }
    return this.prepareAuto(request, device, legacyEvidence, now);
  }

  private async prepareAuto(
    request: ValidatedDeliverRequest,
    device: AuthenticatedDevice,
    legacyEvidence: LegacyDeliveryEvidence,
    now: Date,
  ): Promise<PrepareResult> {
    const ledgerKey = `${LEDGER_PREFIX}${request.logicalKeyHash}`;
    return this.state.storage.transaction(async (txn) => {
      const index = await readIndex(txn);
      const existingRaw = await txn.get<unknown>(ledgerKey);
      const indexed = index.entries.some(
        (entry) => entry.keyHash === request.logicalKeyHash,
      );
      if ((existingRaw === undefined) !== !indexed) {
        throw new Error("delivery ledger index binding is inconsistent");
      }

      const existing = existingRaw === undefined
        ? undefined
        : normalizeLedgerRecord(existingRaw);
      if (existing) {
        return resolveExistingLedger(
          txn,
          ledgerKey,
          existing,
          request,
          device,
          legacyEvidence,
          now,
        );
      } else {
        const used = index.entries.filter(
          (entry) => entry.keyKind === "auto",
        ).length;
        if (used >= AUTO_LEDGER_LIMIT) {
          return {
            kind: "response" as const,
            response: Response.json(
              { error: "delivery ledger capacity reached" },
              { status: 507 },
            ),
          };
        }
      }

      if (legacyEvidence !== "none") {
        const quotaDay = utcDateKey(now);
        const quotaKey = quotaStorageKey("auto", quotaDay);
        const used = normalizeQuota(await txn.get<unknown>(quotaKey));
        const limit = dailyQuotaLimit(this.env);
        if (used >= limit) {
          return {
            kind: "response" as const,
            response: Response.json(
              { error: `daily quota exceeded (${limit} per UTC day)`, quota: used },
              { status: 429 },
            ),
          };
        }
        index.entries.push({
          keyHash: request.logicalKeyHash,
          keyKind: "auto",
        });
        const createdAt = now.toISOString();
        const record: LedgerRecord = {
          schemaVersion: 2,
          keyHash: request.logicalKeyHash,
          keyKind: "auto",
          recipientIdentity: device.recipientIdentity,
          fingerprint: request.fingerprint,
          status: legacyEvidence === "attempted"
            ? "legacy-attempted"
            : "legacy-done",
          createdAt,
          updatedAt: createdAt,
          pendingAt: createdAt,
          attemptedAt: createdAt,
          quotaDay,
          quotaReserved: true,
          legacyImported: true,
        };
        await txn.put(LEDGER_INDEX_KEY, index);
        await txn.put(quotaKey, used + 1);
        await txn.put(ledgerKey, record);
        return legacyImportResponse(legacyEvidence);
      }

      const quotaDay = utcDateKey(now);
      const quotaKey = quotaStorageKey("auto", quotaDay);
      const used = normalizeQuota(await txn.get<unknown>(quotaKey));
      const limit = dailyQuotaLimit(this.env);
      if (used >= limit) {
        return {
          kind: "response" as const,
          response: Response.json(
            { error: `daily quota exceeded (${limit} per UTC day)`, quota: used },
            { status: 429 },
          ),
        };
      }

      index.entries.push({
        keyHash: request.logicalKeyHash,
        keyKind: "auto",
      });
      await txn.put(LEDGER_INDEX_KEY, index);

      const createdAt = now.toISOString();
      const record: LedgerRecord = {
        schemaVersion: 2,
        keyHash: request.logicalKeyHash,
        keyKind: "auto",
        recipientIdentity: device.recipientIdentity,
        fingerprint: request.fingerprint,
        status: "reserved",
        createdAt,
        updatedAt: createdAt,
        pendingAt: createdAt,
        quotaDay,
        quotaReserved: true,
      };
      await txn.put(quotaKey, used + 1);
      await txn.put(ledgerKey, record);
      return { kind: "send" as const, ledgerKey, record };
    });
  }

  private async prepareTest(
    request: ValidatedDeliverRequest,
    device: AuthenticatedDevice,
    now: Date,
  ): Promise<PrepareResult> {
    const ledgerKey = `${LEDGER_PREFIX}${request.logicalKeyHash}`;
    const quotaDay = utcDateKey(now);
    const quotaKey = quotaStorageKey("test", quotaDay);
    const limit = dailyQuotaLimit(this.env);
    const local = await this.state.storage.transaction<LocalTestPrepareResult>(
      async (txn) => {
        const index = await readIndex(txn);
        const existingRaw = await txn.get<unknown>(ledgerKey);
        const indexed = index.entries.some(
          (entry) => entry.keyHash === request.logicalKeyHash,
        );
        if ((existingRaw === undefined) !== !indexed) {
          throw new Error("delivery ledger index binding is inconsistent");
        }
        const existing = existingRaw === undefined
          ? undefined
          : normalizeLedgerRecord(existingRaw);
        if (existing) {
          return resolveExistingLedger(
            txn,
            ledgerKey,
            existing,
            request,
            device,
            "none",
            now,
          );
        }
        const usedLedger = index.entries.filter(
          (entry) => entry.keyKind === "test",
        ).length;
        if (usedLedger >= TEST_LEDGER_LIMIT) {
          return {
            kind: "response" as const,
            response: Response.json(
              { error: "delivery ledger capacity reached" },
              { status: 507 },
            ),
          };
        }
        const localUsed = normalizeQuota(await txn.get<unknown>(quotaKey));
        if (localUsed >= limit) {
          return {
            kind: "response" as const,
            response: Response.json(
              { error: `daily quota exceeded (${limit} per UTC day)`, quota: localUsed },
              { status: 429 },
            ),
          };
        }
        return { kind: "reserve" as const, quotaDay, quotaKey };
      },
    );
    if (local.kind !== "reserve") return local;

    const reservation = await reserveRecipientTestQuota(
      this.env,
      device.recipientIdentity,
      local.quotaDay,
      request.logicalKeyHash,
    );
    if (!reservation.allowed) {
      return {
        kind: "response",
        response: Response.json(
          {
            error: `daily quota exceeded (${reservation.limit} per UTC day)`,
            quota: reservation.used,
          },
          { status: 429 },
        ),
      };
    }

    return this.state.storage.transaction(async (txn) => {
      const index = await readIndex(txn);
      const existingRaw = await txn.get<unknown>(ledgerKey);
      const indexed = index.entries.some(
        (entry) => entry.keyHash === request.logicalKeyHash,
      );
      if (existingRaw !== undefined || indexed) {
        throw new Error("delivery ledger changed during test quota reservation");
      }
      const localUsed = normalizeQuota(await txn.get<unknown>(local.quotaKey));
      index.entries.push({
        keyHash: request.logicalKeyHash,
        keyKind: "test",
      });
      const createdAt = now.toISOString();
      const record: LedgerRecord = {
        schemaVersion: 2,
        keyHash: request.logicalKeyHash,
        keyKind: "test",
        deviceIdentity: device.identity,
        recipientIdentity: device.recipientIdentity,
        fingerprint: request.fingerprint,
        status: "reserved",
        createdAt,
        updatedAt: createdAt,
        pendingAt: createdAt,
        quotaDay: local.quotaDay,
        quotaReserved: true,
      };
      await txn.put(LEDGER_INDEX_KEY, index);
      await txn.put(local.quotaKey, localUsed + 1);
      await txn.put(ledgerKey, record);
      return { kind: "send" as const, ledgerKey, record };
    });
  }

  private async recordDefinitiveRejection(
    ledgerKey: string,
    attempted: LedgerRecord,
    rejectionStatus: 422 | 429,
    now: Date,
  ): Promise<void> {
    const committed = await this.state.storage.transaction(async (txn) => {
      const current = normalizeLedgerRecord(await txn.get<unknown>(ledgerKey));
      if (
        current.status !== "attempted" ||
        current.fingerprint !== attempted.fingerprint ||
        !current.quotaReserved ||
        !current.quotaDay
      ) {
        throw new Error("attempted ledger changed before rollback");
      }
      const quotaKey = quotaStorageKey(current.keyKind, current.quotaDay);
      const used = normalizeQuota(await txn.get<unknown>(quotaKey));
      if (used < 1) throw new Error("quota reservation is missing");
      await txn.put(quotaKey, used - 1);
      await txn.put(ledgerKey, {
        ...current,
        status: "rejected",
        quotaReserved: false,
        updatedAt: now.toISOString(),
        rejectedAt: now.toISOString(),
        rejectionStatus,
      } satisfies LedgerRecord);
      return {
        keyKind: current.keyKind,
        recipientIdentity: current.recipientIdentity,
        quotaDay: current.quotaDay,
        keyHash: current.keyHash,
      };
    });
    if (committed.keyKind === "test") {
      await releaseRecipientTestQuota(
        this.env,
        committed.recipientIdentity,
        committed.quotaDay,
        committed.keyHash,
      ).catch(() => undefined);
    }
  }

  private async cleanupExpiredTests(now: Date): Promise<void> {
    await this.state.storage.transaction(async (txn) => {
      const index = await readIndex(txn);
      const retained: LedgerIndexEntry[] = [];
      for (const entry of index.entries) {
        if (entry.keyKind !== "test") {
          retained.push(entry);
          continue;
        }
        const key = `${LEDGER_PREFIX}${entry.keyHash}`;
        const record = normalizeLedgerRecord(await txn.get<unknown>(key));
        const terminalAt = record.doneAt ?? record.rejectedAt;
        const terminal = record.status === "done" || record.status === "rejected";
        if (
          terminal &&
          terminalAt &&
          now.getTime() - Date.parse(terminalAt) >= TEST_TERMINAL_RETENTION_MS
        ) {
          await txn.delete(key);
        } else {
          retained.push(entry);
        }
      }
      if (retained.length !== index.entries.length) {
        await txn.put(LEDGER_INDEX_KEY, {
          schemaVersion: 2,
          entries: retained,
        } satisfies LedgerIndex);
      }
    });
  }

  private async scheduleCleanupAlarm(now: Date): Promise<void> {
    await this.state.storage.setAlarm(
      now.getTime() + TEST_TERMINAL_RETENTION_MS,
    );
  }
}

async function resolveExistingLedger(
  txn: DurableObjectTransaction,
  ledgerKey: string,
  existing: LedgerRecord,
  request: ValidatedDeliverRequest,
  device: AuthenticatedDevice,
  legacyEvidence: LegacyDeliveryEvidence,
  now: Date,
): Promise<PrepareResult> {
  if (
    (request.keyKind === "auto"
      ? existing.deviceIdentity !== undefined
      : existing.deviceIdentity !== device.identity) ||
    existing.recipientIdentity !== device.recipientIdentity ||
    existing.fingerprint !== request.fingerprint ||
    existing.keyKind !== request.keyKind
  ) {
    return {
      kind: "response",
      response: Response.json(
        { error: "idempotency key is already bound to another request" },
        { status: 409 },
      ),
    };
  }
  if (existing.status === "legacy-done") {
    return legacyImportResponse("done");
  }
  if (existing.status === "legacy-attempted") {
    return legacyImportResponse("attempted");
  }
  if (existing.status === "done") {
    if (!existing.response) throw new Error("done ledger response is missing");
    return {
      kind: "response",
      response: Response.json(existing.response, { status: 200 }),
    };
  }
  if (existing.status === "rejected") {
    if (!existing.rejectionStatus) {
      throw new Error("rejected ledger response is missing");
    }
    return {
      kind: "response",
      response: definitiveRejectionResponse(existing.rejectionStatus),
    };
  }
  if (existing.status === "attempted") {
    return {
      kind: "response",
      response: Response.json(
        { error: "delivery outcome is pending", ambiguous: true },
        { status: 409 },
      ),
    };
  }
  if (existing.status === "reserved") {
    if (request.keyKind === "auto" && legacyEvidence !== "none") {
      const blocked: LedgerRecord = {
        ...existing,
        status: legacyEvidence === "attempted"
          ? "legacy-attempted"
          : "legacy-done",
        attemptedAt: now.toISOString(),
        updatedAt: now.toISOString(),
        legacyImported: true,
      };
      await txn.put(ledgerKey, blocked);
      return legacyImportResponse(legacyEvidence);
    }
    const age = now.getTime() - Date.parse(existing.pendingAt);
    if (!Number.isFinite(age) || age < PRE_ATTEMPT_RECOVERY_GRACE_MS) {
      return {
        kind: "response",
        response: Response.json(
          { error: "delivery reservation is still active", ambiguous: false },
          { status: 409 },
        ),
      };
    }
    const recovered: LedgerRecord = {
      ...existing,
      updatedAt: now.toISOString(),
      pendingAt: now.toISOString(),
    };
    await txn.put(ledgerKey, recovered);
    return { kind: "send", ledgerKey, record: recovered };
  }
  throw new Error("delivery ledger status is unsupported");
}

async function handleTestQuotaFetch(
  state: DurableObjectState,
  env: Env,
  now: () => Date,
  request: Request,
): Promise<Response | undefined> {
  const path = new URL(request.url).pathname;
  if (path !== TEST_QUOTA_RESERVE_PATH && path !== TEST_QUOTA_RELEASE_PATH) {
    return undefined;
  }
  if (request.method !== "POST") {
    return Response.json({ error: "method not allowed" }, { status: 405 });
  }
  let body: Record<string, unknown>;
  try {
    body = await readJsonObjectWithByteLimit(request, TEST_QUOTA_MAX_BODY_BYTES);
  } catch (error) {
    if (error instanceof BodyTooLargeError) {
      return Response.json({ error: "payload is too large" }, { status: 413 });
    }
    return Response.json({ error: "invalid test quota request" }, { status: 400 });
  }
  const day = body.day;
  const keyHash = body.keyHash;
  if (
    Object.keys(body).some((key) => key !== "day" && key !== "keyHash") ||
    !isUtcDateKey(day) ||
    typeof keyHash !== "string" ||
    !isHash(keyHash)
  ) {
    return Response.json({ error: "invalid test quota request" }, { status: 400 });
  }

  return state.blockConcurrencyWhile(async () => {
    try {
      return await state.storage.transaction(async (txn) => {
        const storageKey = `${TEST_QUOTA_STORAGE_PREFIX}${day}`;
        if (path === TEST_QUOTA_RESERVE_PATH) {
          const limit = dailyQuotaLimit(env);
          const record = normalizeTestQuotaDayRecord(
            await txn.get<unknown>(storageKey),
          );
          if (record.reserved.includes(keyHash)) {
            return Response.json(
              { allowed: true, used: record.reserved.length, limit },
              { status: 200 },
            );
          }
          if (record.reserved.length >= limit) {
            return Response.json(
              { allowed: false, used: record.reserved.length, limit },
              { status: 429 },
            );
          }
          await pruneExpiredTestQuotaDays(txn, now(), day);
          const updated: TestQuotaDayRecord = {
            schemaVersion: 1,
            reserved: [...record.reserved, keyHash],
          };
          await txn.put(storageKey, updated);
          return Response.json(
            { allowed: true, used: updated.reserved.length, limit },
            { status: 200 },
          );
        }

        const raw = await txn.get<unknown>(storageKey);
        await pruneExpiredTestQuotaDays(txn, now(), day);
        if (raw === undefined) {
          return Response.json({ released: true, used: 0 }, { status: 200 });
        }
        const record = normalizeTestQuotaDayRecord(raw);
        const remaining = record.reserved.filter((entry) => entry !== keyHash);
        if (remaining.length !== record.reserved.length) {
          if (remaining.length === 0) {
            await txn.delete(storageKey);
          } else {
            await txn.put(storageKey, {
              schemaVersion: 1,
              reserved: remaining,
            } satisfies TestQuotaDayRecord);
          }
        }
        return Response.json(
          { released: true, used: remaining.length },
          { status: 200 },
        );
      });
    } catch {
      return Response.json(
        { error: "delivery ledger is unavailable", ambiguous: false },
        { status: 503 },
      );
    }
  });
}

async function reserveRecipientTestQuota(
  env: Env,
  recipientIdentity: string,
  day: string,
  keyHash: string,
): Promise<TestQuotaReserveResult> {
  const gate = env.DELIVER_GATE;
  if (!gate) {
    throw new Error("delivery test quota binding is missing");
  }
  const stub = gate.get(
    gate.idFromName(`${TEST_QUOTA_OBJECT_PREFIX}${recipientIdentity}`),
  );
  const response = await stub.fetch(
    new Request(`https://deliver-gate${TEST_QUOTA_RESERVE_PATH}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ day, keyHash }),
    }),
  );
  if (response.status !== 200 && response.status !== 429) {
    throw new Error("recipient test quota is unavailable");
  }
  const body = parseJsonObject(await response.text());
  const allowed = body.allowed;
  const used = body.used;
  const limit = body.limit;
  if (
    typeof allowed !== "boolean" ||
    typeof used !== "number" ||
    !Number.isSafeInteger(used) ||
    used < 0 ||
    typeof limit !== "number" ||
    !Number.isSafeInteger(limit) ||
    limit < 1 ||
    (response.status === 200 ? !allowed : allowed)
  ) {
    throw new Error("recipient test quota response is invalid");
  }
  return { allowed, used, limit };
}

async function releaseRecipientTestQuota(
  env: Env,
  recipientIdentity: string,
  day: string,
  keyHash: string,
): Promise<void> {
  const gate = env.DELIVER_GATE;
  if (!gate) return;
  const stub = gate.get(
    gate.idFromName(`${TEST_QUOTA_OBJECT_PREFIX}${recipientIdentity}`),
  );
  await stub.fetch(
    new Request(`https://deliver-gate${TEST_QUOTA_RELEASE_PATH}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ day, keyHash }),
    }),
  );
}

async function pruneExpiredTestQuotaDays(
  txn: DurableObjectTransaction,
  now: Date,
  activeDay: string,
): Promise<void> {
  const cutoffDay = previousUtcDateKey(utcDateKey(now));
  const entries = await txn.list({ prefix: TEST_QUOTA_STORAGE_PREFIX });
  for (const key of entries.keys()) {
    const day = key.slice(TEST_QUOTA_STORAGE_PREFIX.length);
    if (day !== activeDay && (!isUtcDateKey(day) || day < cutoffDay)) {
      await txn.delete(key);
    }
  }
}

function normalizeTestQuotaDayRecord(raw: unknown): TestQuotaDayRecord {
  if (raw === undefined) return { schemaVersion: 1, reserved: [] };
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error("test quota record is invalid");
  }
  const value = raw as { schemaVersion?: unknown; reserved?: unknown };
  if (value.schemaVersion !== 1 || !Array.isArray(value.reserved)) {
    throw new Error("test quota record is invalid");
  }
  const seen = new Set<string>();
  const reserved: string[] = [];
  for (const entry of value.reserved) {
    if (typeof entry !== "string" || !isHash(entry) || seen.has(entry)) {
      throw new Error("test quota entry is invalid");
    }
    seen.add(entry);
    reserved.push(entry);
  }
  return { schemaVersion: 1, reserved };
}

function isUtcDateKey(value: unknown): value is string {
  if (typeof value !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(value)) {
    return false;
  }
  const parsed = Date.parse(`${value}T00:00:00.000Z`);
  return Number.isFinite(parsed) && utcDateKey(new Date(parsed)) === value;
}

function previousUtcDateKey(day: string): string {
  return utcDateKey(new Date(Date.parse(`${day}T00:00:00.000Z`) - DAY_MS));
}

async function readIndex(storage: DurableObjectTransaction): Promise<LedgerIndex> {
  const raw = await storage.get<unknown>(LEDGER_INDEX_KEY);
  if (raw === undefined) return { schemaVersion: 2, entries: [] };
  if (!raw || typeof raw !== "object") throw new Error("ledger index is invalid");
  const candidate = raw as Partial<LedgerIndex>;
  if (candidate.schemaVersion !== 2 || !Array.isArray(candidate.entries)) {
    throw new Error("ledger index is invalid");
  }
  const entries: LedgerIndexEntry[] = [];
  const seen = new Set<string>();
  for (const value of candidate.entries) {
    if (
      !value ||
      typeof value !== "object" ||
      !isHash(value.keyHash) ||
      (value.keyKind !== "auto" &&
        value.keyKind !== "test") ||
      seen.has(value.keyHash)
    ) {
      throw new Error("ledger index entry is invalid");
    }
    seen.add(value.keyHash);
    entries.push({
      keyHash: value.keyHash,
      keyKind: value.keyKind,
    });
  }
  return { schemaVersion: 2, entries };
}

function normalizeLedgerRecord(raw: unknown): LedgerRecord {
  if (!raw || typeof raw !== "object") throw new Error("ledger record is missing");
  const value = raw as Partial<LedgerRecord>;
  if (
    value.schemaVersion !== 2 ||
    !isHash(value.keyHash ?? "") ||
    (value.keyKind !== "auto" && value.keyKind !== "test") ||
    (value.keyKind === "auto"
      ? value.deviceIdentity !== undefined
      : !isHash(value.deviceIdentity ?? "")) ||
    !isHash(value.recipientIdentity ?? "") ||
    !isHash(value.fingerprint ?? "") ||
    (value.status !== "reserved" &&
      value.status !== "attempted" &&
      value.status !== "done" &&
      value.status !== "rejected" &&
      value.status !== "legacy-done" &&
      value.status !== "legacy-attempted") ||
    !validTimestamp(value.createdAt) ||
    !validTimestamp(value.updatedAt) ||
    !validTimestamp(value.pendingAt) ||
    typeof value.quotaReserved !== "boolean"
  ) {
    throw new Error("ledger record is invalid");
  }
  if (value.attemptedAt !== undefined && !validTimestamp(value.attemptedAt)) {
    throw new Error("ledger attemptedAt is invalid");
  }
  if (value.doneAt !== undefined && !validTimestamp(value.doneAt)) {
    throw new Error("ledger doneAt is invalid");
  }
  if (value.rejectedAt !== undefined && !validTimestamp(value.rejectedAt)) {
    throw new Error("ledger rejectedAt is invalid");
  }
  if (value.quotaReserved && !/^\d{4}-\d{2}-\d{2}$/.test(value.quotaDay ?? "")) {
    throw new Error("ledger quota binding is invalid");
  }
  if (value.status === "done") {
    if (
      !value.response ||
      value.response.ok !== true ||
      Object.keys(value.response).some((key) => key !== "ok") ||
      value.rejectionStatus !== undefined
    ) {
      throw new Error("done ledger response is invalid");
    }
  } else if (value.response !== undefined) {
    throw new Error("non-done ledger response is invalid");
  }
  if (value.status === "legacy-done" || value.status === "legacy-attempted") {
    if (
      value.keyKind !== "auto" ||
      value.legacyImported !== true ||
      !value.attemptedAt ||
      !value.quotaReserved
    ) {
      throw new Error("legacy ledger record is invalid");
    }
  } else if (value.legacyImported !== undefined) {
    throw new Error("non-legacy ledger record is invalid");
  }
  if (value.status === "rejected") {
    if (
      !value.rejectedAt ||
      value.quotaReserved ||
      (value.rejectionStatus !== 422 && value.rejectionStatus !== 429)
    ) {
      throw new Error("rejected ledger response is invalid");
    }
  } else if (value.rejectionStatus !== undefined) {
    throw new Error("non-rejected ledger response is invalid");
  }
  return value as LedgerRecord;
}

function legacyImportResponse(
  status: "done" | "attempted",
): ImmediateResponse {
  return {
    kind: "response",
    response: Response.json(
      status === "attempted"
        ? { error: "legacy_delivery_attempted", ambiguous: true }
        : { error: "legacy_delivery_done", ambiguous: false },
      { status: 409 },
    ),
  };
}

function quotaStorageKey(kind: DeliveryKeyKind, day: string): string {
  return `quota:v2:${kind}:${day}`;
}

function normalizeQuota(raw: unknown): number {
  if (raw === undefined) return 0;
  if (typeof raw !== "number" || !Number.isSafeInteger(raw) || raw < 0) {
    throw new Error("quota record is invalid");
  }
  return raw;
}

function isHash(value: string): boolean {
  return /^[0-9a-f]{64}$/.test(value);
}

function positiveInteger(value: string | null): number | undefined {
  if (!value || !/^[1-9]\d*$/.test(value)) return undefined;
  const parsed = Number(value);
  return Number.isSafeInteger(parsed) ? parsed : undefined;
}

function isBuildIdentity(value: string): boolean {
  return /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value);
}

function validTimestamp(value: unknown): value is string {
  return typeof value === "string" && Number.isFinite(Date.parse(value));
}

function providerRejectionStatus(status: number): 422 | 429 {
  // Store only the relay contract classification. The provider status and body
  // stay outside the ledger, client response, and logs.
  return status === 429 ? 429 : 422;
}

function definitiveRejectionResponse(status: 422 | 429): Response {
  return Response.json(
    { error: "provider_definitive_rejection", ambiguous: false },
    { status },
  );
}

function escapeHtml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function stripTags(html: string): string {
  return html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
}
