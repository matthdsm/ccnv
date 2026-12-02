import { defineConfig } from "astro/config";
import { unified } from "@astrojs/markdown-remark";
import starlight from "@astrojs/starlight";
import mermaid from "astro-mermaid";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";
import codeblocks, { linksValidatorExclude } from "starlight-codeblocks";
import starlightLinksValidator from "starlight-links-validator";
import starlightLlmsTxt from "starlight-llms-txt";
import starlightPydocs, { pydocsSidebarGroup } from "starlight-pydocs";
import { rehypeAccessibleMermaid } from "./src/rehype-accessible-mermaid.mjs";
import { remarkInternalMdLinks } from "./src/remark-internal-md-links.mjs";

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
          useMaxWidth: true,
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
      components: {
        Head: "./src/components/Head.astro",
      },
      plugins: [
        codeblocks(),
        starlightLinksValidator({
          exclude: (ctx) => {
            const path = ctx.link.split(/[?#]/, 1)[0];
            return (
              path === "/ccnv/api" ||
              path.startsWith("/ccnv/api/") ||
              linksValidatorExclude(ctx)
            );
          },
        }),
        starlightLlmsTxt({
          projectName: "ccnv",
          description:
            "Copy-number variation (CNV) analysis toolkit for germline and prenatal cell-free DNA whole-genome sequencing at any coverage.",
          rawContent: true,
          exclude: ["methodology"],
          customSelectors: { all: [".scb-deco"] },
          optionalLinks: [
            {
              label: "ccnv Python & Rust API Reference (llms.txt)",
              url: "https://matthdsm.github.io/ccnv/api/ccnv/llms.txt",
              description:
                "Module-by-module Python and compiled Rust API signatures and docstrings extracted via Griffe.",
            },
          ],
        }),
        starlightPydocs({
          runner: {
            command: ["python", "./src/griffe_static.py"],
          },
          inventories: [
            "python",
            { url: "https://numpy.org/doc/stable/objects.inv" },
            { url: "https://docs.scipy.org/doc/scipy/objects.inv" },
            { url: "https://arrow.apache.org/docs/objects.inv" },
            { url: "https://docs.pola.rs/api/python/stable/objects.inv" },
          ],
          packages: [
            {
              name: "ccnv",
              search: ["../src"],
              docstringStyle: "google",
              sourceLink: {
                host: "github",
                repo: "matthdsm/ccnv",
                ref: "master",
                root: "..",
              },
              sidebar: {
                collapsed: true,
              },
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
        {
          label: "Outputs",
          items: [
            { label: "Overview & Formats", slug: "outputs" },
            { label: "QC Reports & MultiQC", slug: "outputs/qc-reports" },
            { label: "Visualization", slug: "outputs/visualization" },
          ],
        },
        { label: "Methodology", slug: "methodology" },
        { label: "API Reference", items: [pydocsSidebarGroup] },
      ],
    }),
  ],
});
