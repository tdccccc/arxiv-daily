import { describe, expect, it } from "vitest";
import {
  authorizeLibraryConnection,
  buildLibraryInventoryPreview,
  createLibraryConnection,
  libraryAuthorizationDisclosure,
  libraryConnectionStatus,
  libraryRowPresentation,
} from "../src/library/library-connection";

describe("library connection endpoint disclosure", () => {
  it("redacts repeated query parameters and the parameters after them", () => {
    const connection = createLibraryConnection("/papers", "1:2");
    const disclosure = libraryAuthorizationDisclosure(connection, {
      llmBaseUrl: "https://user:secret@example.com/v1?token=first&token=second&after=hidden#private",
    });

    expect(disclosure.endpoint).toBe(
      "https://example.com/v1?token=%5Bredacted%5D&after=%5Bredacted%5D",
    );
  });

  it("discloses /v1/messages for native Anthropic and preserves query parameters on embedding endpoints", () => {
    const connection = createLibraryConnection("/papers", "1:2");
    const disclosure = libraryAuthorizationDisclosure(connection, {
      llmBaseUrl: "https://api.anthropic.com/v1",
      embeddingEndpoint: {
        baseUrl: "https://my-resource.openai.azure.com/openai/deployments/embed?api-version=2024-02-01",
      },
    });

    expect(disclosure.endpoint).toBe("https://api.anthropic.com/v1/messages");
    expect(disclosure.embeddingEndpoint).toBe(
      "https://my-resource.openai.azure.com/openai/deployments/embed/embeddings?api-version=%5Bredacted%5D",
    );
  });
});

describe("library inventory preview", () => {
  it("lists entries with names the library cannot use as ignored, with a reason that names the problem", () => {
    const preview = buildLibraryInventoryPreview({
      entries: [
        { path: "papers/2610.00001.pdf", type: "file", size: 3 },
        { path: "old\\2301.00002.pdf", type: "ignored", ignoredReason: "unsafe-name" },
        { path: "linked", type: "ignored", ignoredReason: "symbolic-link" },
        { path: "socket", type: "ignored", ignoredReason: "unsupported-entry" },
      ],
      truncated: false,
    }, [".pdf"]);

    expect(preview.eligible).toEqual([{ path: "papers/2610.00001.pdf", size: 3 }]);
    expect(preview.ignored).toEqual([
      { path: "old\\2301.00002.pdf", reason: expect.stringMatching(/backslash/i) },
      { path: "linked", reason: "Symbolic link" },
      { path: "socket", reason: "Unsupported filesystem entry" },
    ]);
  });
});

describe("library processing depth authorization", () => {
  const localScope = { llmBaseUrl: "https://model.example/v1" };
  const remoteScope = { ...localScope, embeddingEndpoint: { baseUrl: "https://embedding.example/v1" } };

  it("discloses and grants the same metadata scope after switching from remote to local embedding", () => {
    const remote = authorizeLibraryConnection(createLibraryConnection("/papers", "1:2"), remoteScope);
    expect(libraryConnectionStatus(remote, remoteScope).kind).toBe("authorized");
    expect(libraryConnectionStatus(remote, localScope).kind).toBe("authorization-invalidated");

    const disclosure = libraryAuthorizationDisclosure(remote, localScope);
    const local = authorizeLibraryConnection(remote, localScope);
    expect.soft(disclosure.processingDepth).toBe("metadata-and-abstracts");
    expect(disclosure.embeddingEndpoint).toBeUndefined();
    expect(local.processingDepth).toBe("metadata-and-abstracts");
    expect(local.authorization?.fingerprint).toBe(disclosure.authorizationFingerprint);
    expect.soft(libraryConnectionStatus(local, localScope).kind).toBe("authorized");
    expect(remote.processingDepth).toBe("full-text");
    expect(libraryConnectionStatus(remote, remoteScope).kind).toBe("authorized");
  });

  it.each(["local", "remote"])("invalidates an existing %s grant if its persisted processing depth is changed", (mode) => {
    const scope = mode === "remote" ? remoteScope : localScope;
    const authorized = authorizeLibraryConnection(createLibraryConnection("/papers", "1:2"), scope);
    const tampered = {
      ...authorized,
      processingDepth: authorized.processingDepth === "full-text" ? "metadata-and-abstracts" as const : "full-text" as const,
    };
    expect(libraryConnectionStatus(tampered, scope).kind).toBe("authorization-invalidated");
  });

  it("keeps the primary action visible when remote consent is invalidated on an already-indexed library", () => {
    const row = libraryRowPresentation({
      status: { kind: "authorization-invalidated", rootLabel: "papers" },
      embeddingMode: "remote",
      lastRun: { updatedAt: "2026-10-02T00:00:00.000Z", papers: 42 },
    });

    expect(row.remoteConsentPending).toBe(true);
    expect(row.primary).toEqual({ label: "Retry preparation", disabled: false });
    expect(row.revoke).toBeUndefined();
    expect(row.description).toContain("embedding endpoint changed");
  });
});
