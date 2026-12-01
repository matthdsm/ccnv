import { visit } from "unist-util-visit";

const KNOWN_PROSE_SLUGS = new Set([
  "index",
  "pipeline",
  "architecture",
  "cli",
  "visualization",
  "methodology",
]);

export function remarkInternalMdLinks() {
  return tree => {
    visit(tree, "link", node => {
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
      const [rawPath, hashPart] = node.url.split("#");
      const cleaned = rawPath.replace(/^\.\//, "");
      if (!cleaned.endsWith(".md")) return;
      const stem = cleaned.slice(0, -3);
      if (!KNOWN_PROSE_SLUGS.has(stem)) return;
      const route = stem === "index" ? "/ccnv/" : `/ccnv/${stem}/`;
      node.url = hashPart ? `${route}#${hashPart}` : route;
    });
  };
}
