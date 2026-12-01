import { defineConfig } from "astro/config";
import { unified } from "@astrojs/markdown-remark";
import starlight from "@astrojs/starlight";
import mermaid from "astro-mermaid";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";
import starlightPydocs, { pydocsSidebarGroup } from "starlight-pydocs";
import { rehypeAccessibleMermaid } from "./src/rehype-accessible-mermaid.mjs";
import { remarkInternalMdLinks } from "./src/remark-internal-md-links.mjs";

const sharedSourceLink = {
  host: "github",
  repo: "matthdsm/ccnv",
  ref: "master",
  root: "..",
};

export default defineConfig({
  site: "https://matthdsm.github.io",
  base: "/ccnv",
  trailingSlash: "always",
  markdown: {
    processor: unified({
      remarkPlugins: [remarkInternalMdLinks, remarkMath],
      rehypePlugins: [rehypeKatex, rehypeAccessibleMermaid],
    }),
  },
  integrations: [
    mermaid({
      theme: "default",
      autoTheme: true,
      enableLog: false,
      mermaidConfig: {
        flowchart: {
          useMaxWidth: false,
        },
      },
    }),
    starlight({
      title: "ccnv",
      description: "Copy-number analysis for whole-genome sequencing",
      social: [
        {
          icon: "github",
          label: "GitHub",
          href: "https://github.com/matthdsm/ccnv",
        },
      ],
      editLink: {
        baseUrl: "https://github.com/matthdsm/ccnv/edit/master/docs/",
      },
      customCss: ["./src/styles/custom.css"],
      plugins: [
        starlightPydocs({
          runner: {
            command: ["python", "./src/griffe_static.py"],
          },
          packages: [
            {
              name: "ccnv",
              search: ["../src"],
              docstringStyle: "google",
              sourceLink: sharedSourceLink,
              filters: { private: true },
              members: {
                exclude: [
                  "ccnv._preload_aarch64_gomp",
                  "ccnv.*._*",
                  "ccnv.*.*._*",
                  "ccnv.*.*.*._*",
                ],
              },
            },
          ],
        }),
      ],
      sidebar: [
        { label: "Overview", slug: "" },
        { label: "Pipeline Architecture", slug: "pipeline" },
        { label: "Architecture & Call Graphs", slug: "architecture" },
        { label: "CLI Reference", slug: "cli" },
        { label: "Visualization", slug: "visualization" },
        { label: "Methodology", slug: "methodology" },
        { label: "API Reference", items: [pydocsSidebarGroup] },
      ],
    }),
  ],
});
