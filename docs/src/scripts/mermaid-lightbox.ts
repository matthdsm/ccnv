const MERMAID_SELECTOR = ".sl-markdown-content pre.mermaid";
const METRO_IMG_SELECTOR = '.sl-markdown-content img[src*="/diagrams/"]';

interface LightboxElements {
  dialog: HTMLDialogElement;
  title: HTMLParagraphElement;
  body: HTMLDivElement;
}

let cachedElements: LightboxElements | null = null;
let lastTrigger: HTMLElement | null = null;
let initialized = false;

function ensureLightbox(): LightboxElements {
  if (cachedElements !== null && cachedElements.dialog.isConnected) {
    return cachedElements;
  }

  const dialog = document.createElement("dialog");
  dialog.className = "mermaid-lightbox";
  dialog.setAttribute("aria-modal", "true");

  const header = document.createElement("div");
  header.className = "mermaid-lightbox-header";

  const title = document.createElement("p");
  title.className = "mermaid-lightbox-title";
  title.id = "mermaid-lightbox-title";
  dialog.setAttribute("aria-labelledby", title.id);

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "mermaid-lightbox-close";
  closeBtn.setAttribute("aria-label", "Close diagram");
  closeBtn.textContent = "×";
  closeBtn.addEventListener("click", () => dialog.close());

  const body = document.createElement("div");
  body.className = "mermaid-lightbox-body";

  header.append(title, closeBtn);
  dialog.append(header, body);

  dialog.addEventListener("click", (event: MouseEvent) => {
    if (event.target === dialog) {
      dialog.close();
    }
  });

  dialog.addEventListener("close", () => {
    body.replaceChildren();
    if (lastTrigger !== null) {
      lastTrigger.focus();
      lastTrigger = null;
    }
  });

  document.body.append(dialog);
  cachedElements = { dialog, title, body };
  return cachedElements;
}

function resolveIntrinsicViewBox(svg: SVGSVGElement): string | null {
  try {
    const bbox = svg.getBBox();
    if (bbox.width > 0 && bbox.height > 0) {
      return `${bbox.x} ${bbox.y} ${bbox.width} ${bbox.height}`;
    }
  } catch {
    // getBBox throws on detached/hidden SVGs; fall back to SVG length attributes.
  }
  const attrW = svg.width.baseVal.value;
  const attrH = svg.height.baseVal.value;
  if (attrW > 0 && attrH > 0) {
    return `0 0 ${Math.ceil(attrW)} ${Math.ceil(attrH)}`;
  }
  const rect = svg.getBoundingClientRect();
  const width = Math.ceil(rect.width);
  const height = Math.ceil(rect.height);
  return width > 0 && height > 0 ? `0 0 ${width} ${height}` : null;
}

function rewriteClonedSvgIds(clone: SVGSVGElement): void {
  const origId = clone.getAttribute("id");
  if (!origId) {
    return;
  }
  const cloneId = `${origId}-lightbox`;
  clone.setAttribute("id", cloneId);
  for (const styleEl of clone.querySelectorAll("style")) {
    if (styleEl.textContent) {
      styleEl.textContent = styleEl.textContent.replaceAll(
        `#${origId}`,
        `#${cloneId}`,
      );
    }
  }
  for (const el of clone.querySelectorAll("[id]")) {
    const childId = el.getAttribute("id");
    if (childId && childId.startsWith(origId)) {
      el.setAttribute("id", `${cloneId}${childId.slice(origId.length)}`);
    }
  }
  for (const el of clone.querySelectorAll("*")) {
    for (const attr of Array.from(el.attributes)) {
      if (attr.value.includes(`#${origId}`)) {
        el.setAttribute(
          attr.name,
          attr.value.replaceAll(`#${origId}`, `#${cloneId}`),
        );
      }
    }
  }
}

function buildResponsiveClone(svg: SVGSVGElement): SVGSVGElement {
  const clone = svg.cloneNode(true) as SVGSVGElement;
  if (!clone.hasAttribute("viewBox")) {
    const viewBox = resolveIntrinsicViewBox(svg);
    if (viewBox !== null) {
      clone.setAttribute("viewBox", viewBox);
    }
  }
  rewriteClonedSvgIds(clone);
  clone.removeAttribute("width");
  clone.removeAttribute("height");
  clone.style.removeProperty("max-width");
  clone.style.removeProperty("width");
  clone.style.removeProperty("height");
  clone.setAttribute("preserveAspectRatio", "xMidYMid meet");
  return clone;
}

const GENERIC_MERMAID_LABEL_RE = /^Mermaid diagram(?:\s+\d+)?$/i;
const MERMAID_PREFIX = "Mermaid diagram: ";

function resolveLightboxTitle(
  container: HTMLElement,
  svg: SVGSVGElement | null,
): string {
  const pageTitle =
    document.querySelector("h1#_top, main h1")?.textContent?.trim() || "";
  const rawLabel = container.getAttribute("aria-label")?.trim() || "";

  if (rawLabel.startsWith(MERMAID_PREFIX)) {
    const section = rawLabel.slice(MERMAID_PREFIX.length).trim();
    if (section) {
      if (pageTitle && section.toLowerCase() !== pageTitle.toLowerCase()) {
        return `${pageTitle} — ${section}`;
      }
      return section;
    }
  }

  if (rawLabel && !GENERIC_MERMAID_LABEL_RE.test(rawLabel)) {
    return rawLabel;
  }

  const svgTitle = svg?.querySelector(":scope > title")?.textContent?.trim();
  if (svgTitle) {
    return pageTitle && svgTitle.toLowerCase() !== pageTitle.toLowerCase()
      ? `${pageTitle} — ${svgTitle}`
      : svgTitle;
  }

  if (pageTitle) {
    return /\boverview\b/i.test(pageTitle)
      ? pageTitle
      : `${pageTitle} — Overview`;
  }

  return "Diagram";
}

function openDiagram(container: HTMLElement): void {
  const svg = container.querySelector("svg");
  if (!(svg instanceof SVGSVGElement)) {
    return;
  }
  const { dialog, title, body } = ensureLightbox();
  if (dialog.open) {
    return;
  }
  lastTrigger = container;
  title.textContent = resolveLightboxTitle(container, svg);
  body.replaceChildren(buildResponsiveClone(svg));
  dialog.showModal();
}

function openMetroImage(img: HTMLImageElement): void {
  const { dialog, title, body } = ensureLightbox();
  if (dialog.open) {
    return;
  }
  lastTrigger = img;
  const label = img.alt.trim() || "Metro map diagram";
  title.textContent = label;
  const clone = document.createElement("img");
  clone.src = img.currentSrc || img.src;
  clone.alt = label;
  body.replaceChildren(clone);
  dialog.showModal();
}

function annotateMermaidTriggers(): void {
  for (const el of document.querySelectorAll<HTMLElement>(MERMAID_SELECTOR)) {
    el.setAttribute("aria-haspopup", "dialog");
    if (!el.hasAttribute("title")) {
      const label = resolveLightboxTitle(el, el.querySelector("svg"));
      el.setAttribute("title", `Click or press Enter to expand: ${label}`);
    }
  }
  for (const img of document.querySelectorAll<HTMLImageElement>(
    METRO_IMG_SELECTOR,
  )) {
    if (!img.hasAttribute("tabindex")) {
      img.setAttribute("tabindex", "0");
    }
    img.setAttribute("role", "button");
    img.setAttribute("aria-haspopup", "dialog");
    if (!img.hasAttribute("title")) {
      const label = img.alt.trim() || "Metro map diagram";
      img.setAttribute("title", `Click or press Enter to expand: ${label}`);
    }
  }
}

export function initMermaidLightbox(): void {
  if (initialized) {
    return;
  }
  initialized = true;

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", annotateMermaidTriggers, {
      once: true,
    });
  } else {
    annotateMermaidTriggers();
  }

  document.addEventListener("click", (event: MouseEvent) => {
    if (!(event.target instanceof Element)) {
      return;
    }
    const container = event.target.closest<HTMLElement>(MERMAID_SELECTOR);
    if (container !== null) {
      openDiagram(container);
      return;
    }
    const metroImg = event.target.closest<HTMLImageElement>(METRO_IMG_SELECTOR);
    if (metroImg !== null) {
      openMetroImage(metroImg);
    }
  });

  document.addEventListener("keydown", (event: KeyboardEvent) => {
    if (event.key !== "Enter" && event.key !== " ") {
      return;
    }
    if (!(event.target instanceof HTMLElement)) {
      return;
    }
    if (event.target.matches(MERMAID_SELECTOR)) {
      event.preventDefault();
      openDiagram(event.target);
    } else if (
      event.target instanceof HTMLImageElement &&
      event.target.matches(METRO_IMG_SELECTOR)
    ) {
      event.preventDefault();
      openMetroImage(event.target);
    }
  });
}

if (typeof document !== "undefined") {
  initMermaidLightbox();
}
