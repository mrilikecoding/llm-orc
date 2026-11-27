import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { globSync } from "node:fs";
import { resolve } from "node:path";

/** Spike: give pi the `glob` tool the llm-orc serve asks its client for. */
export default function (pi: ExtensionAPI) {
  pi.registerTool({
    name: "glob",
    label: "Glob",
    description: "List files matching a glob pattern, one absolute path per line.",
    parameters: Type.Object({
      pattern: Type.String({ description: "Glob pattern, e.g. **/*.py" }),
      path: Type.Optional(Type.String({ description: "Directory to search (default: cwd)" })),
    }),
    async execute(_id, params) {
      const root = resolve(params.path ?? process.cwd());
      const matches = globSync(params.pattern, { cwd: root, exclude: (n: string) => n === ".git" || n === "node_modules" })
        .map((m) => resolve(root, m))
        .sort();
      const text = matches.length ? matches.join("\n") : "No files found";
      return { content: [{ type: "text", text }], details: { count: matches.length } };
    },
  });
}
