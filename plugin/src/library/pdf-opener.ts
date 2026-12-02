import { TFile, type App } from "obsidian";

export type LibraryPdfOpenTarget =
  | {
      readonly kind: "vault";
      readonly path: string;
      /** Exact vault-relative file path when the filename itself contains `#`. */
      readonly filePath?: string;
      readonly page?: number;
      /** Percent-encoded `file://` URL fallback if Obsidian cannot open a `#` filename directly. */
      readonly fallbackUrl?: string;
    }
  | { readonly kind: "external"; readonly url: string };

export function resolveLibraryPdfOpenTarget(input: {
  readonly canonicalRoot: string;
  readonly logicalPath: string;
  readonly page?: number;
  readonly vaultRoot?: string;
}): LibraryPdfOpenTarget {
  const segments = logicalPathSegments(input.logicalPath);
  if (input.page !== undefined && (!Number.isSafeInteger(input.page) || input.page < 1)) {
    throw new TypeError("The PDF page must be a positive integer");
  }
  const absolutePath = joinLibraryPath(input.canonicalRoot, segments);
  const vaultPath = vaultRelativePath(input.vaultRoot, absolutePath);
  const pageSuffix = input.page === undefined ? "" : `#page=${input.page}`;
  if (vaultPath !== null) {
    if (vaultPath.includes("#")) {
      return {
        kind: "vault",
        path: `${vaultPath}${pageSuffix}`,
        filePath: vaultPath,
        ...(input.page === undefined ? {} : { page: input.page }),
        fallbackUrl: externalFileUrl(absolutePath, input.page),
      };
    }
    return { kind: "vault", path: `${vaultPath}${pageSuffix}` };
  }
  return { kind: "external", url: externalFileUrl(absolutePath, input.page) };
}

export async function openLibraryPdfAtPage(input: {
  readonly app: Pick<App, "workspace"> & Partial<Pick<App, "vault">>;
  readonly target: LibraryPdfOpenTarget;
}): Promise<"page-targeted" | "file-fallback"> {
  if (input.target.kind === "external") {
    return openExternalUrl(input.target.url);
  }
  const rawFilePath = input.target.filePath ?? input.target.path.replace(/#page=\d+$/u, "");
  const page = input.target.page ?? parsePageSuffix(input.target.path);
  if (rawFilePath.includes("#")) {
    const file = findVaultFile(input.app.vault, rawFilePath);
    if (file && typeof input.app.workspace.getLeaf === "function") {
      const leaf = input.app.workspace.getLeaf(false);
      if (leaf && typeof leaf.openFile === "function") {
        try {
          await leaf.openFile(
            file,
            page === undefined ? undefined : { eState: { subpath: `#page=${page}` } },
          );
          return "page-targeted";
        } catch {
          if (page !== undefined) {
            await leaf.openFile(file);
            return "file-fallback";
          }
          throw new Error(`Failed to open vault PDF ${rawFilePath}`);
        }
      }
    }
    if (input.target.fallbackUrl) {
      return openExternalUrl(input.target.fallbackUrl);
    }
    throw new Error(`Cannot open vault PDF containing '#' without a vault file reference: ${rawFilePath}`);
  }
  try {
    await input.app.workspace.openLinkText(input.target.path, "", false);
    return "page-targeted";
  } catch {
    await input.app.workspace.openLinkText(rawFilePath, "", false);
    return "file-fallback";
  }
}

function openExternalUrl(url: string): "page-targeted" | "file-fallback" {
  const opener = (window as Window & { activeWindow?: Window }).activeWindow ?? window;
  try {
    opener.open(url, "_blank", "noopener");
    return "page-targeted";
  } catch {
    opener.open(url.replace(/#page=\d+$/u, ""), "_blank", "noopener");
    return "file-fallback";
  }
}

function parsePageSuffix(path: string): number | undefined {
  const match = /#page=(\d+)$/u.exec(path);
  if (!match) return undefined;
  const page = Number(match[1]);
  return Number.isSafeInteger(page) && page >= 1 ? page : undefined;
}

function findVaultFile(vault: App["vault"] | undefined, filePath: string): TFile | null {
  if (!vault || typeof vault.getAbstractFileByPath !== "function") return null;
  const abstractFile = vault.getAbstractFileByPath(filePath);
  return abstractFile instanceof TFile ? abstractFile : null;
}

function logicalPathSegments(logicalPath: string): string[] {
  if (
    !logicalPath
    || logicalPath.includes("\\")
    || logicalPath.includes("\0")
    || logicalPath.startsWith("/")
    || /^[A-Za-z]:/.test(logicalPath)
  ) {
    throw new TypeError("The library path must be a safe relative path");
  }
  const segments = logicalPath.split("/");
  if (segments.some((segment) => !segment || segment === "." || segment === "..")) {
    throw new TypeError("The library path must be a safe relative path");
  }
  return segments;
}

function joinLibraryPath(canonicalRoot: string, segments: readonly string[]): string {
  const root = normalizeAbsolutePath(canonicalRoot);
  if (root === "/") return `/${segments.join("/")}`;
  if (root.endsWith("/")) return `${root}${segments.join("/")}`;
  return `${root}/${segments.join("/")}`;
}

function vaultRelativePath(vaultRoot: string | undefined, absolutePath: string): string | null {
  if (!vaultRoot) return null;
  let root: string;
  try {
    root = normalizeAbsolutePath(vaultRoot);
  } catch {
    return null;
  }
  const normalizeForComparison = isWindowsStylePath(root)
    ? (value: string) => value.toLowerCase()
    : (value: string) => value;
  const comparedPath = normalizeForComparison(absolutePath);
  const prefix = root.endsWith("/") ? root : `${root}/`;
  const comparedPrefix = normalizeForComparison(prefix);
  if (!comparedPath.startsWith(comparedPrefix)) return null;
  const relativePath = absolutePath.slice(prefix.length);
  return relativePath || null;
}

function externalFileUrl(absolutePath: string, page?: number): string {
  const pageSuffix = page === undefined ? "" : `#page=${page}`;
  if (absolutePath.startsWith("//")) {
    const [host, ...segments] = absolutePath.slice(2).split("/");
    if (!host || segments.length === 0) throw new TypeError("The selected library root must be absolute");
    return `file://${encodeURIComponent(host)}/${encodeFilePath(segments, false)}${pageSuffix}`;
  }
  const isWindowsDrive = /^[A-Za-z]:\//.test(absolutePath);
  const path = absolutePath.startsWith("/") ? absolutePath.slice(1) : absolutePath;
  return `file:///${encodeFilePath(path.split("/"), isWindowsDrive)}${pageSuffix}`;
}

function encodeFilePath(segments: readonly string[], allowWindowsDriveSegment = false): string {
  return segments.map((segment, index) => {
    if (allowWindowsDriveSegment && index === 0 && /^[A-Za-z]:$/.test(segment)) {
      return encodeURIComponent(segment).replace(/%3A/giu, ":");
    }
    return encodeURIComponent(segment);
  }).join("/");
}

function normalizeAbsolutePath(value: string): string {
  if (typeof value !== "string" || !value) {
    throw new TypeError("The selected library root must be absolute");
  }
  const path = value.replace(/\\/g, "/");
  if (path.startsWith("//")) {
    const normalized = path.slice(2).replace(/\/{2,}/g, "/").replace(/\/+$/g, "");
    if (!normalized) throw new TypeError("The selected library root must be absolute");
    return `//${normalized}`;
  }
  if (path.startsWith("/")) {
    return `/${path.slice(1).replace(/\/{2,}/g, "/").replace(/\/+$/g, "")}`;
  }
  if (/^[A-Za-z]:\//.test(path)) {
    const trimmed = path.replace(/\/{2,}/g, "/").replace(/\/+$/g, "");
    return /^[A-Za-z]:$/.test(trimmed) ? `${trimmed}/` : trimmed;
  }
  throw new TypeError("The selected library root must be absolute");
}

function isWindowsStylePath(path: string): boolean {
  return /^[A-Za-z]:\//.test(path) || path.startsWith("//");
}
