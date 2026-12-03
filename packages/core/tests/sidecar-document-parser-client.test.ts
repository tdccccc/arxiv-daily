import { describe, expect, it, vi } from "vitest";
import type { HttpClient, HttpRequest, HttpResponse } from "../src/core/adapters";
import {
  SidecarFallbackDocumentParserSelector,
  SidecarDocumentParserError,
  probeLoopbackSidecarParser,
} from "../src/documents/sidecar-document-parser-client";
import type { DocumentParser } from "../src/documents/parsed-document";

const parser = { id: "docling", version: "2.0" };

function http(responses: HttpResponse[]): { client: HttpClient; requests: HttpRequest[] } {
  const requests: HttpRequest[] = [];
  return {
    client: {
      request: vi.fn(async (request) => {
        requests.push(request);
        return responses.shift()!;
      }),
    },
    requests,
  };
}

describe("loopback sidecar document parser", () => {
  it("probes capabilities then posts one PDF byte buffer without a path", async () => {
    const fixture = http([
      {
        status: 200,
        headers: {},
        bodyText: JSON.stringify({
          protocolVersion: 1,
          parser,
          capabilities: ["page-text", "document-structure", "document-metadata"],
          maxRequestBytes: 1_000,
          maxResponseBytes: 1_000,
        }),
      },
      {
        status: 200,
        headers: {},
        bodyText: JSON.stringify({
          protocolVersion: 1,
          parser,
          document: {
            mediaType: "application/pdf",
            metadata: { title: "Structured paper" },
            blocks: [{ kind: "heading", text: "Methods", headingLevel: 1, locator: { page: 2 } }],
          },
        }),
      },
    ]);

    const sidecar = await probeLoopbackSidecarParser({
      http: fixture.client,
      capabilitiesUrl: "http://127.0.0.1:5001/v1/capabilities",
      parseUrl: "http://127.0.0.1:5001/v1/parse",
    });
    const document = await sidecar.parse(new Uint8Array([0x25, 0x50, 0x44, 0x46]));

    expect(document).toMatchObject({ metadata: { title: "Structured paper" }, blocks: [{ kind: "heading" }] });
    expect(fixture.requests[0]).toMatchObject({
      method: "GET",
      url: "http://127.0.0.1:5001/v1/capabilities",
      headers: { Accept: "application/json" },
    });
    expect(fixture.requests[0]?.body).toBeUndefined();
    expect(fixture.requests[1]).toMatchObject({
      method: "POST",
      url: "http://127.0.0.1:5001/v1/parse",
      headers: { Accept: "application/json", "Content-Type": "application/pdf" },
    });
    expect(new Uint8Array(fixture.requests[1]?.body as ArrayBuffer)).toEqual(new Uint8Array([0x25, 0x50, 0x44, 0x46]));
  });

  it("rejects cross-origin capability/parse URLs and a response from another parser", async () => {
    const fixture = http([]);
    await expect(probeLoopbackSidecarParser({
      http: fixture.client,
      capabilitiesUrl: "http://127.0.0.1:5001/v1/capabilities",
      parseUrl: "http://127.0.0.1:5002/v1/parse",
    })).rejects.toBeInstanceOf(SidecarDocumentParserError);

    const changing = http([
      {
        status: 200,
        headers: {},
        bodyText: JSON.stringify({
          protocolVersion: 1,
          parser,
          capabilities: ["page-text"],
          maxRequestBytes: 1_000,
          maxResponseBytes: 1_000,
        }),
      },
      {
        status: 200,
        headers: {},
        bodyText: JSON.stringify({
          protocolVersion: 1,
          parser: { id: "other", version: "1" },
          document: { mediaType: "application/pdf", blocks: [] },
        }),
      },
    ]);
    const sidecar = await probeLoopbackSidecarParser({
      http: changing.client,
      capabilitiesUrl: "http://127.0.0.1:5001/v1/capabilities",
      parseUrl: "http://127.0.0.1:5001/v1/parse",
    });
    await expect(sidecar.parse(new Uint8Array([1]))).rejects.toMatchObject({ kind: "invalid-response" });
  });

  it("passes cancellation through the capability probe instead of converting it to a fallback error", async () => {
    const controller = new AbortController();
    const client: HttpClient = {
      request: vi.fn(async (request: HttpRequest) => {
        expect(request.signal).toBe(controller.signal);
        controller.abort(new DOMException("cancelled", "AbortError"));
        throw new DOMException("cancelled", "AbortError");
      }),
    };

    await expect(probeLoopbackSidecarParser({
      http: client,
      capabilitiesUrl: "http://127.0.0.1:5001/v1/capabilities",
      parseUrl: "http://127.0.0.1:5001/v1/parse",
      signal: controller.signal,
    })).rejects.toMatchObject({ name: "AbortError" });
  });

  it("falls back after a sidecar failure and returns the fallback parser identity", async () => {
    const fixture = http([
      {
        status: 200,
        headers: {},
        bodyText: JSON.stringify({
          protocolVersion: 1,
          parser,
          capabilities: ["page-text", "document-structure"],
          maxRequestBytes: 1_000,
          maxResponseBytes: 1_000,
        }),
      },
      { status: 503, headers: {}, bodyText: "unavailable" },
    ]);
    const sidecar = await probeLoopbackSidecarParser({
      http: fixture.client,
      capabilitiesUrl: "http://127.0.0.1:5001/v1/capabilities",
      parseUrl: "http://127.0.0.1:5001/v1/parse",
    });
    const fallback: DocumentParser = {
      capabilities: ["page-text"],
      provenance: { id: "pdfjs", version: "4.10" },
      parse: vi.fn(async () => ({
        mediaType: "application/pdf",
        blocks: [{ kind: "page", text: "Fallback page", locator: { page: 1, block: 0 } }],
      })),
    };

    const selected = await new SidecarFallbackDocumentParserSelector(sidecar, fallback)
      .parse(new Uint8Array([1]));

    expect(selected.parser.provenance).toEqual(fallback.provenance);
    expect(selected.document.blocks).toMatchObject([{ kind: "page", text: "Fallback page" }]);
    expect(fallback.parse).toHaveBeenCalledOnce();
  });

  it("does not fall back when the sidecar parse is cancelled", async () => {
    const controller = new AbortController();
    const client: HttpClient = {
      request: vi.fn(async (request: HttpRequest) => {
        if (request.method === "GET") {
          return {
            status: 200,
            headers: {},
            bodyText: JSON.stringify({
              protocolVersion: 1,
              parser,
              capabilities: ["page-text"],
              maxRequestBytes: 1_000,
              maxResponseBytes: 1_000,
            }),
          };
        }
        controller.abort();
        throw new DOMException("cancelled", "AbortError");
      }),
    };
    const sidecar = await probeLoopbackSidecarParser({
      http: client,
      capabilitiesUrl: "http://127.0.0.1:5001/v1/capabilities",
      parseUrl: "http://127.0.0.1:5001/v1/parse",
    });
    const fallback: DocumentParser = {
      capabilities: ["page-text"],
      provenance: { id: "pdfjs", version: "4.10" },
      parse: vi.fn(async () => ({ mediaType: "application/pdf", blocks: [] })),
    };

    await expect(new SidecarFallbackDocumentParserSelector(sidecar, fallback).parse(
      new Uint8Array([1]),
      { signal: controller.signal },
    )).rejects.toMatchObject({ name: "AbortError" });
    expect(fallback.parse).not.toHaveBeenCalled();
  });

  it("passes X-Max-Pages and bounds returned blocks when maxPages is specified", async () => {
    const fixture = http([
      {
        status: 200,
        headers: {},
        bodyText: JSON.stringify({
          protocolVersion: 1,
          parser,
          capabilities: ["page-text", "document-structure"],
          maxRequestBytes: 1_000,
          maxResponseBytes: 4_000,
        }),
      },
      {
        status: 200,
        headers: {},
        bodyText: JSON.stringify({
          protocolVersion: 1,
          parser,
          document: {
            mediaType: "application/pdf",
            blocks: [
              { kind: "paragraph", text: "Page 1", locator: { page: 1 } },
              { kind: "paragraph", text: "Page 2", locator: { page: 2 } },
              { kind: "paragraph", text: "Page 3", locator: { page: 3 } },
            ],
          },
        }),
      },
    ]);
    const sidecar = await probeLoopbackSidecarParser({
      http: fixture.client,
      capabilitiesUrl: "http://127.0.0.1:5001/v1/capabilities",
      parseUrl: "http://127.0.0.1:5001/v1/parse",
    });

    const empty = await sidecar.parse(new Uint8Array([1]), { maxPages: 0 });
    expect(empty.blocks).toEqual([]);
    expect(fixture.requests).toHaveLength(1);

    const bounded = await sidecar.parse(new Uint8Array([1]), { maxPages: 2 });
    expect(fixture.requests[1]?.headers).toMatchObject({ "X-Max-Pages": "2" });
    expect(bounded.blocks.map((block) => block.locator.page)).toEqual([1, 2]);
  });
});
