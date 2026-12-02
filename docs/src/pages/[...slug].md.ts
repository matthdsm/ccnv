import type { APIRoute, GetStaticPaths } from "astro";
import { getCollection } from "astro:content";

function entryToSlug(entryId: string): string {
  if (!entryId || entryId === "index") return "index";
  return entryId.replace(/\/index$/, "");
}

export const getStaticPaths: GetStaticPaths = async () => {
  const entries = await getCollection("docs");
  return entries.map(entry => ({
    params: { slug: entryToSlug(entry.id) },
    props: {
      markdown: `# ${entry.data.title}\n\n${(entry.body ?? "").trim()}\n`,
    },
  }));
};

export const GET: APIRoute = ({ props }) =>
  new Response(props.markdown as string, {
    headers: { "Content-Type": "text/markdown; charset=utf-8" },
  });
