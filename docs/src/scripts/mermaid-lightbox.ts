const MERMAID_SELECTOR = ".sl-markdown-content pre.mermaid";

interface LightboxElements {
  dialog: HTMLDialogElement;
  title: HTMLParagraphElement;
  body: HTMLDivElement;
}

let cachedElements: LightboxElements | null = null;
let lastTrigger: HTMLElement | null = null;

function ensureLightbox(): LightboxElements {
  if (cachedElements !== null) {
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

function buildResponsiveClone(svg: SVGSVGElement): SVGSVGElement {
  const clone = svg.cloneNode(true) as SVGSVGElement;
  if (!clone.hasAttribute("viewBox")) {
    const rect = svg.getBoundingClientRect();
    const width = Math.ceil(rect.width);
    const height = Math.ceil(rect.height);
    if (width > 0 && height > 0) {
      clone.setAttribute("viewBox", `0 0 ${width} ${height}`);
    }
  }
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

export function initMermaidLightbox(): void {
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
