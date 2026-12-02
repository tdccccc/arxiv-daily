import { isPlausibleEmail, normalizeEmail, randomToken, sha256Hex } from "./crypto";
import {
  authenticateDevice,
  automaticRuntimeConfigured,
  configuredBuildIdentity,
  hashPendingToken,
  putPending,
  renewDeviceIfDue,
  type Env,
} from "./kv";
import { consumeVerifyRateLimit } from "./verify-rate-limiter";
import { sendResendEmail } from "./resend";
import {
  BodyTooLargeError,
  CUTOVER_ACTION_MAX_BODY_BYTES,
  DELIVER_MAX_BODY_BYTES,
  VERIFY_START_MAX_BODY_BYTES,
  looksLikeJsonObject,
  readJsonObjectWithByteLimit,
  readTextWithByteLimit,
} from "./json-body";
import { deliveryKeyKind } from "./deliver-logic";
import {
  fetchCutoverStatus,
  fetchPublicReadiness,
  isCutoverOperationId,
  issueReadyBoundDevice,
  postCutoverAction,
} from "./cutover-control";

export type { Env };
export { DeliverGate } from "./deliver-gate";
export { VerifyRateLimiter } from "./verify-rate-limiter";

/** Verify-start limits (fixed window per subject, enforced in a Durable Object). */
const VERIFY_EMAIL_LIMIT = 3;
const VERIFY_EMAIL_WINDOW_SEC = 3600;
const VERIFY_IP_LIMIT = 10;
const VERIFY_IP_WINDOW_SEC = 3600;

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers":
    "Content-Type, Authorization, Idempotency-Key",
};

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    try {
      return await handle(request, env);
    } catch {
      return json({ error: "relay request failed" }, 500);
    }
  },
};

async function handle(request: Request, env: Env): Promise<Response> {
  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: CORS_HEADERS });
  }

  const url = new URL(request.url);
  const path = url.pathname.replace(/\/+$/, "") || "/";

  if (request.method === "GET" && (path === "/" || path === "/health")) {
    return json({
      ok: true,
      service: "arxiv-daily-email-relay",
      beta: true,
    });
  }
  if (request.method === "GET" && path === "/ready") {
    const readiness = await fetchPublicReadiness(env);
    if (!readiness) {
      return json({ automatic: "locked", reason: lockedReason(env) }, 503);
    }
    const ready = readiness.phase === "ready" &&
      readiness.automatic === "ready" &&
      readiness.readyGeneration !== null &&
      readiness.readyGeneration > 0;
    return json(readiness, ready ? 200 : 503);
  }

  if (request.method === "POST" && path === "/v1/verify/start") {
    return verifyStart(request, env);
  }
  if (request.method === "GET" && path === "/v1/verify") {
    return verifyComplete(url, env);
  }
  if (request.method === "POST" && path === "/v1/deliver") {
    return deliverViaGate(request, env);
  }
  if (
    (request.method === "GET" || request.method === "POST") &&
    path === "/internal/delivery-v2/cutover"
  ) {
    return cutoverControl(request, env);
  }

  return json({ error: "not found" }, 404);
}

async function verifyStart(request: Request, env: Env): Promise<Response> {
  assertSecrets(env);
  let body: { email?: string };
  try {
    body = await readJsonObjectWithByteLimit(request, VERIFY_START_MAX_BODY_BYTES);
  } catch (error) {
    if (error instanceof BodyTooLargeError) {
      return json({ error: "payload is too large" }, 413);
    }
    return json({ error: "invalid JSON body" }, 400);
  }
  const email = typeof body.email === "string" ? body.email.trim() : "";
  if (!isPlausibleEmail(email)) {
    return json({ error: "invalid email" }, 400);
  }

  const emailNorm = normalizeEmail(email);
  const ip = clientIp(request);

  // The IP limit is checked first: a request that is already over its IP limit must
  // not also spend the target address's allowance, or anyone could lock a victim out
  // of verification by hammering it from one address.
  const ipRl = await consumeVerifyRateLimit(
    env,
    "verify-ip",
    ip,
    VERIFY_IP_LIMIT,
    VERIFY_IP_WINDOW_SEC,
  );
  if (!ipRl.ok) {
    return json({ ok: true, message: "verification email sent" });
  }
  const emailRl = await consumeVerifyRateLimit(
    env,
    "verify-email",
    emailNorm,
    VERIFY_EMAIL_LIMIT,
    VERIFY_EMAIL_WINDOW_SEC,
  );
  if (!emailRl.ok) {
    return json({ ok: true, message: "verification email sent" });
  }

  const token = randomToken(24);
  await putPending(env, token, email, 3600);
  const link = `${env.PUBLIC_BASE_URL.replace(/\/$/, "")}/v1/verify?token=${token}`;

  try {
    await sendResendEmail(env, {
      to: emailNorm,
      subject: "Verify your arXiv Daily email (Beta)",
      text:
        `Confirm this address for Official delivery (Beta).\n\n` +
        `Open this link within 1 hour:\n${link}\n\n` +
        `If you did not request this, ignore this email.`,
      html:
        `<p>Confirm this address for <strong>arXiv Daily Official delivery (Beta)</strong>.</p>` +
        `<p><a href="${escapeHtml(link)}">Verify email</a></p>` +
        `<p>Or copy: <code>${escapeHtml(link)}</code></p>` +
        `<p>Link expires in 1 hour. If you did not request this, ignore this email.</p>`,
    });
  } catch {
    return json({ error: "verification delivery failed" }, 500);
  }

  return json({ ok: true, message: "verification email sent" });
}

async function verifyComplete(url: URL, env: Env): Promise<Response> {
  assertSecrets(env);
  const token = url.searchParams.get("token")?.trim() ?? "";
  if (!token) {
    return htmlPage("Missing token", "<p>Invalid verification link.</p>", 400);
  }
  const pendingIdentity = await hashPendingToken(token, env.TOKEN_SECRET);
  const issuance = await issueReadyBoundDevice(env, pendingIdentity);
  if (issuance.status === "invalid") return expiredVerificationPage();
  if (issuance.status !== "issued") {
    return htmlPage(
      "Verification unavailable",
      "<p>Official delivery is not ready. This verification link remains valid; retry later.</p>",
      503,
    );
  }
  const deviceToken = issuance.token;

  return htmlPage(
    "Email verified",
    `<p>Your address is verified for Official delivery (Beta).</p>` +
      `<p>Copy this token into Obsidian → arXiv Daily → Email → <em>Hosted token</em>:</p>` +
      `<pre style="white-space:pre-wrap;word-break:break-all;background:#f4f4f5;padding:12px;border-radius:8px">${escapeHtml(deviceToken)}</pre>` +
      `<p>Keep this token private. You can close this tab after pasting it into the plugin.</p>`,
    200,
  );
}

/** Authenticate first, then route by automatic recipient or test device scope. */
async function deliverViaGate(request: Request, env: Env): Promise<Response> {
  const idemp = request.headers.get("Idempotency-Key");
  const keyKind = deliveryKeyKind(idemp);
  if (keyKind === "auto" && !automaticRuntimeConfigured(env)) {
    return json(
      { error: "automatic delivery is unavailable", ambiguous: false },
      503,
    );
  }

  assertSecrets(env);
  const auth = request.headers.get("Authorization") ?? "";
  const match = /^Bearer\s+(.+)$/i.exec(auth);
  const rawToken = match?.[1]?.trim() ?? "";
  if (!rawToken) return json({ error: "missing bearer token" }, 401);

  const device = await authenticateDevice(env, rawToken);
  if (!device) return json({ error: "invalid or revoked token" }, 401);
  // A device in use must not expire a year after it was issued.
  await renewDeviceIfDue(env, device);

  if (keyKind === "auto") {
    const readiness = await fetchPublicReadiness(env);
    if (
      !readiness ||
      readiness.phase !== "ready" ||
      readiness.automatic !== "ready" ||
      readiness.readyGeneration === null
    ) {
      return json(
        { error: "delivery cutover is not ready", ambiguous: false },
        503,
      );
    }
  }

  let bodyText: string;
  try {
    bodyText = await readTextWithByteLimit(request, DELIVER_MAX_BODY_BYTES);
  } catch (error) {
    if (error instanceof BodyTooLargeError) {
      return json({ error: "delivery payload is too large" }, 413);
    }
    return json({ error: "invalid body" }, 400);
  }
  if (!looksLikeJsonObject(bodyText)) {
    return json({ error: "invalid JSON body" }, 400);
  }

  if (!keyKind) {
    return json(
      { error: "Idempotency-Key must be a supported bounded auto or test key" },
      400,
    );
  }

  const gate = env.DELIVER_GATE;
  if (!gate) {
    return json(
      {
        error: "DELIVER_GATE Durable Object binding is not configured",
        ambiguous: false,
      },
      503,
    );
  }
  const scopeIdentity = keyKind === "auto"
    ? `recipient-v2:${device.recipientIdentity}`
    : `device-v2:${device.identity}`;
  const objectId = gate.idFromName(scopeIdentity);
  const stub = gate.get(objectId);
  const doReq = new Request("https://deliver-gate/run", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Device-Identity": device.identity,
      "X-Device-Created-At": device.createdAt,
      "X-Device-Delivery-Generation": String(device.deliveryGeneration ?? ""),
      "X-Device-Protocol-Generation": String(device.protocolGeneration ?? ""),
      "X-Device-Build-Identity": device.buildIdentity ?? "",
      "X-Device-Ready-Generation": String(device.readyGeneration ?? ""),
      "X-Recipient-Identity": device.recipientIdentity,
      ...(idemp ? { "Idempotency-Key": idemp } : {}),
    },
    body: bodyText,
  });
  const res = await stub.fetch(doReq);
  const text = await res.text();
  return new Response(text, {
    status: res.status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...CORS_HEADERS,
    },
  });
}

async function cutoverControl(request: Request, env: Env): Promise<Response> {
  const configuredToken = env.DELIVERY_V2_CUTOVER_TOKEN?.trim() ?? "";
  const auth = /^Bearer\s+(.+)$/i.exec(
    request.headers.get("Authorization") ?? "",
  )?.[1]?.trim() ?? "";
  if (
    !configuredToken ||
    !auth ||
    await sha256Hex(auth) !== await sha256Hex(configuredToken)
  ) {
    return json({ error: "not found" }, 404);
  }
  if (!env.DELIVER_GATE || !env.TOKEN_SECRET?.trim()) {
    return json({ error: "cutover control is unavailable" }, 503);
  }

  try {
    const response = request.method === "GET"
      ? await fetchCutoverStatus(env)
      : await forwardCutoverAction(request, env);
    return relayJson(response);
  } catch {
    return json({ error: "cutover control is unavailable" }, 503);
  }
}

async function forwardCutoverAction(
  request: Request,
  env: Env,
): Promise<Response> {
  let body: Record<string, unknown>;
  try {
    body = await readJsonObjectWithByteLimit(request, CUTOVER_ACTION_MAX_BODY_BYTES);
  } catch (error) {
    if (error instanceof BodyTooLargeError) {
      return json({ error: "payload is too large" }, 413);
    }
    return json({ error: "invalid cutover action" }, 400);
  }
  if (
    Object.keys(body).some(
      (key) => key !== "action" && key !== "operationId" && key !== "attestation",
    ) ||
    (body.action !== "inventory" &&
      body.action !== "provider-fence" &&
      body.action !== "observe" &&
      body.action !== "seal" &&
      body.action !== "repair") ||
    !isCutoverOperationId(body.operationId) ||
    (body.attestation !== undefined && typeof body.attestation !== "string")
  ) {
    return json({ error: "invalid cutover action" }, 400);
  }
  return postCutoverAction(
    env,
    body.action,
    body.operationId,
    typeof body.attestation === "string" ? body.attestation : undefined,
  );
}

async function relayJson(response: Response): Promise<Response> {
  return new Response(await response.text(), {
    status: response.status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...CORS_HEADERS,
    },
  });
}

/**
 * Why /ready cannot report a cutover state at all, as a name and never a value,
 * so an operator can tell a forgotten BUILD_IDENTITY from a binding mismatch.
 * The 503 bodies of /v1/deliver stay as they are: installed clients accept
 * "nothing was sent" only for exactly {error, ambiguous:false}.
 */
function lockedReason(
  env: Env,
): "build_identity_missing" | "runtime_not_configured" | "cutover_locked" {
  if (!configuredBuildIdentity(env)) return "build_identity_missing";
  if (!automaticRuntimeConfigured(env)) return "runtime_not_configured";
  return "cutover_locked";
}

function clientIp(request: Request): string {
  return (
    request.headers.get("CF-Connecting-IP") ||
    request.headers.get("X-Forwarded-For")?.split(",")[0]?.trim() ||
    "unknown"
  );
}

function assertSecrets(env: Env): void {
  if (!env.RESEND_API_KEY?.trim()) {
    throw new Error("RESEND_API_KEY secret is not configured");
  }
  if (!env.TOKEN_SECRET?.trim()) {
    throw new Error("TOKEN_SECRET secret is not configured");
  }
  if (!env.FROM_EMAIL?.trim()) {
    throw new Error("FROM_EMAIL is not configured");
  }
  if (!env.PUBLIC_BASE_URL?.trim()) {
    throw new Error("PUBLIC_BASE_URL is not configured");
  }
}

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...CORS_HEADERS,
    },
  });
}

function expiredVerificationPage(): Response {
  return htmlPage(
    "Link expired",
    "<p>This verification link is invalid or expired. Request a new one from the plugin.</p>",
    400,
  );
}

function htmlPage(title: string, body: string, status = 200): Response {
  const doc =
    `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"/>` +
    `<meta name="viewport" content="width=device-width,initial-scale=1"/>` +
    `<title>${escapeHtml(title)} · arXiv Daily</title>` +
    `<style>body{font-family:system-ui,sans-serif;max-width:36rem;margin:2rem auto;padding:0 1rem;line-height:1.5;color:#18181b}</style>` +
    `</head><body><h1>${escapeHtml(title)}</h1>${body}</body></html>`;
  return new Response(doc, {
    status,
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store",
      "Referrer-Policy": "no-referrer",
      ...CORS_HEADERS,
    },
  });
}

function escapeHtml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
