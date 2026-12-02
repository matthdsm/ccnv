const MERMAID_SELECTOR = ".sl-markdown-content pre.mermaid";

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

function buildResponsiveClone(svg: SVGSVGElement): SVGSVGElement {
  const clone = svg.cloneNode(true) as SVGSVGElement;
  if (!clone.hasAttribute("viewBox")) {
    const viewBox = resolveIntrinsicViewBox(svg);
    if (viewBox !== null) {
      clone.setAttribute("viewBox", viewBox);
    }
  }
  clone.removeAttribute("id");
  clone.removeAttribute("width");
  clone.removeAttribute("height");
  clone.style.removeProperty("max-width");
  clone.style.removeProperty("width");
  clone.style.removeProperty("height");
  clone.setAttribute("preserveAspectRatio", "xMidYMid meet");
  return clone;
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
  title.textContent = container.getAttribute("aria-label") || "Mermaid diagram";
  body.replaceChildren(buildResponsiveClone(svg));
  dialog.showModal();
}

function annotateMermaidTriggers(): void {
  for (const el of document.querySelectorAll<HTMLElement>(MERMAID_SELECTOR)) {
    el.setAttribute("aria-haspopup", "dialog");
    if (!el.hasAttribute("title")) {
      el.setAttribute("title", "Click or press Enter to expand diagram");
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
    }
  });
}

if (typeof document !== "undefined") {
  initMermaidLightbox();
}
