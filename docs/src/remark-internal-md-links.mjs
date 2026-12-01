import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { visit } from "unist-util-visit";

const DEFAULT_DOCS_ROOT = fileURLToPath(
  new URL("./content/docs", import.meta.url),
);

export function remarkInternalMdLinks({ docsRoot = DEFAULT_DOCS_ROOT } = {}) {
  const resolvedRoot = path.resolve(docsRoot);
  return (tree, file) => {
    const baseDir = file?.path ? path.dirname(file.path) : resolvedRoot;
    visit(tree, ["link", "definition"], node => {
      if (typeof node.url !== "string" || !node.url) return;
      if (
        node.url.startsWith("http://") ||
        node.url.startsWith("https://") ||
        node.url.startsWith("mailto:") ||
        node.url.startsWith("#") ||
        node.url.startsWith("/ccnv/")
      ) {
        return;
      }
      const hashIdx = node.url.indexOf("#");
      const beforeHash = hashIdx === -1 ? node.url : node.url.slice(0, hashIdx);
      const hashPart = hashIdx === -1 ? "" : node.url.slice(hashIdx + 1);
      const queryIdx = beforeHash.indexOf("?");
      const rawPath =
        queryIdx === -1 ? beforeHash : beforeHash.slice(0, queryIdx);
      const queryPart = queryIdx === -1 ? "" : beforeHash.slice(queryIdx + 1);
      if (!rawPath.endsWith(".md")) return;

      const targetFile = path.resolve(baseDir, rawPath);
      const rel = path.relative(resolvedRoot, targetFile);
      if (
        rel === ".." ||
        rel.startsWith(`..${path.sep}`) ||
        path.isAbsolute(rel)
      ) {
        return;
      }
      if (!fs.existsSync(targetFile) || !fs.statSync(targetFile).isFile()) {
        return;
      }

      const posixStem = rel.split(path.sep).join("/").slice(0, -3);
      const slug =
        posixStem === "index" ? "" : posixStem.replace(/\/index$/, "");
      const route = slug ? `/ccnv/${slug}/` : "/ccnv/";
      const querySuffix = queryPart ? `?${queryPart}` : "";
      const hashSuffix = hashPart ? `#${hashPart}` : "";
      node.url = `${route}${querySuffix}${hashSuffix}`;
    });
  };
}
