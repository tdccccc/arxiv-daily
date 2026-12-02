export const VERIFY_START_MAX_BODY_BYTES = 4 * 1024;
export const CUTOVER_ACTION_MAX_BODY_BYTES = 16 * 1024;
export const DELIVER_MAX_BODY_BYTES = 5 * 1024 * 1024;
export const TEST_QUOTA_MAX_BODY_BYTES = 4 * 1024;

export class BodyTooLargeError extends Error {
  constructor(readonly maxBytes: number) {
    super("request payload is too large");
    this.name = "BodyTooLargeError";
  }
}

export class InvalidJsonBodyError extends Error {
  constructor(message = "invalid JSON body") {
    super(message);
    this.name = "InvalidJsonBodyError";
  }
}

/**
 * Read a Request body as UTF-8 text while enforcing a hard byte ceiling before
 * buffering or JSON.parse(). Pre-checks Content-Length and cancels the stream
 * immediately if streamed chunks exceed `maxBytes`.
 */
export async function readTextWithByteLimit(
  request: Request,
  maxBytes: number,
): Promise<string> {
  const contentLength = request.headers.get("Content-Length")?.trim();
  if (contentLength && /^\d+$/.test(contentLength) && Number(contentLength) > maxBytes) {
    try { await request.body?.cancel(); } catch { /* best-effort cancel */ }
    throw new BodyTooLargeError(maxBytes);
  }
  const stream = request.body as ReadableStream<Uint8Array> | null;
  if (!stream) return "";
  const reader = stream.getReader();
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;
  try {
    for (;;) {
      const result: ReadableStreamReadResult<Uint8Array> = await reader.read();
      if (result.done) break;
      const value: Uint8Array | undefined = result.value;
      if (!value || value.byteLength === 0) continue;
      totalBytes += value.byteLength;
      if (totalBytes > maxBytes) {
        try { await reader.cancel(); } catch { /* best-effort cancel */ }
        throw new BodyTooLargeError(maxBytes);
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  if (chunks.length === 0) return "";
  let bytes: Uint8Array;
  if (chunks.length === 1) {
    bytes = chunks[0]!;
  } else {
    bytes = new Uint8Array(totalBytes);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
  }
  try {
    return new TextDecoder("utf-8", { fatal: true, ignoreBOM: false }).decode(bytes);
  } catch {
    throw new InvalidJsonBodyError("invalid UTF-8 body");
  }
}

/** O(1) check that a body starts with `{` and ends with `}` (ignoring JSON whitespace). */
export function looksLikeJsonObject(text: string): boolean {
  let start = 0;
  let end = text.length - 1;
  while (start <= end && isJsonWhitespace(text.charCodeAt(start))) start += 1;
  while (end >= start && isJsonWhitespace(text.charCodeAt(end))) end -= 1;
  return start < end && text.charCodeAt(start) === 0x7b && text.charCodeAt(end) === 0x7d;
}

function isJsonWhitespace(code: number): boolean {
  return code === 0x20 || code === 0x09 || code === 0x0a || code === 0x0d;
}

/** Request bodies must be JSON objects before their individual fields are read. */
export function parseJsonObject(text: string): Record<string, unknown> {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new InvalidJsonBodyError("invalid JSON body");
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new InvalidJsonBodyError("JSON body must be an object");
  }
  return value as Record<string, unknown>;
}

export async function readJsonObjectWithByteLimit(
  request: Request,
  maxBytes: number,
): Promise<Record<string, unknown>> {
  const text = await readTextWithByteLimit(request, maxBytes);
  return parseJsonObject(text);
}
