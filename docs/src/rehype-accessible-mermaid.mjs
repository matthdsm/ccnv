import { visit } from "unist-util-visit";

const HEADING_TAGS = new Set(["h1", "h2", "h3", "h4", "h5", "h6"]);
const RAW_MERMAID_OPEN_RE = /^<pre class="mermaid">/;

function escapeHtmlAttr(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function extractText(node) {
  if (!node) return "";
  if (node.type === "text") return node.value || "";
  if (!Array.isArray(node.children)) return "";
  return node.children.map(extractText).join("");
}

export function rehypeAccessibleMermaid() {
  return tree => {
    let currentHeading = "";
    let diagramTotal = 0;
    const headingCounts = new Map();

    const nextLabel = () => {
      diagramTotal += 1;
      if (!currentHeading) {
        return `Mermaid diagram ${diagramTotal}`;
      }
      const count = (headingCounts.get(currentHeading) ?? 0) + 1;
      headingCounts.set(currentHeading, count);
      return count === 1
        ? `Mermaid diagram: ${currentHeading}`
        : `Mermaid diagram: ${currentHeading} (${count})`;
    };

    visit(tree, node => {
      if (node.type === "element" && HEADING_TAGS.has(node.tagName)) {
        const text = extractText(node).replace(/\s+/g, " ").trim();
        if (text) {
          currentHeading = text;
        }
        return;
      }
      if (
        node.type === "raw" &&
        typeof node.value === "string" &&
        RAW_MERMAID_OPEN_RE.test(node.value)
      ) {
        const label = nextLabel();
        node.value = node.value.replace(
          RAW_MERMAID_OPEN_RE,
          `<pre class="mermaid" tabindex="0" role="region" aria-label="${escapeHtmlAttr(label)}">`,
        );
      }
    });
  };
}
