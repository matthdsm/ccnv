import { existsSync } from "node:fs";
import fs from "node:fs/promises";
import path from "node:path";
import { getCollection } from "astro:content";
import { OGImageRoute } from "astro-og-canvas";
import sharp from "sharp";
import { listPydocsPages } from "starlight-pydocs/pages";
import pydocsContext from "virtual:starlight-pydocs/context";

const docsDir = existsSync("public/favicon.svg") ? "." : "docs";
const astroCacheDir = path.join(docsDir, "node_modules/.astro");
await fs.mkdir(astroCacheDir, { recursive: true });
const logoPath = path.join(astroCacheDir, "og-logo.png");
await sharp(path.join(docsDir, "public/favicon.svg"), { density: 288 })
  .resize({ width: 144, height: 144 })
  .png()
  .toFile(logoPath);

const fontPaths = [
  "KaTeX_SansSerif-Bold.ttf",
  "KaTeX_SansSerif-Regular.ttf",
  "KaTeX_Main-Regular.ttf",
].map(file => path.join(docsDir, "node_modules/katex/dist/fonts", file));

const [docsEntries, pydocsPages] = await Promise.all([
  getCollection("docs"),
  listPydocsPages(pydocsContext),
]);

const pages: Record<string, { title: string; description: string }> = {};
for (const entry of docsEntries) {
  const slug =
    !entry.id || entry.id === "index"
      ? "index"
      : entry.id.replace(/\/index$/, "");
  pages[slug] = {
    title:
      entry.data.title === "ccnv"
        ? "ccnv: Copy-Number Analysis for WGS"
        : entry.data.title,
    description: entry.data.description ?? "",
  };
}
for (const page of pydocsPages) {
  pages[page.slug] = {
    title: page.title,
    description: page.description || `Python API reference for ${page.title}.`,
  };
}

export const { getStaticPaths, GET } = await OGImageRoute({
  pages,
  getSlug: slug => slug,
  getImageOptions: (_path, page) => ({
    cacheDir: path.join(docsDir, "node_modules/.astro-og-canvas"),
    title: page.title,
    description: page.description,
    logo: {
      path: logoPath,
      size: [84],
    },
    bgGradient: [
      [15, 23, 42],
      [30, 41, 59],
    ],
    border: {
      color: [56, 189, 248],
      width: 16,
      side: "inline-start",
    },
    padding: 60,
    fonts: fontPaths,
    font: {
      title: {
        families: ["KaTeX_SansSerif", "KaTeX_Main"],
        weight: "Bold",
        size: 52,
        lineHeight: 1.25,
        color: [248, 250, 252],
      },
      description: {
        families: ["KaTeX_SansSerif", "KaTeX_Main"],
        weight: "Normal",
        size: 32,
        lineHeight: 1.4,
        color: [148, 163, 184],
      },
    },
  }),
});
