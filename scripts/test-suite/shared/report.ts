/**
 * Markdown report sink. Each stage appends sections to a global buffer;
 * the orchestrator writes the final results.md.
 */
import fs from "node:fs/promises";
import path from "node:path";

const RESULTS_PATH = path.resolve("docs/eval/results.md");

let buffer: string[] = [];

export function section(title: string): void {
  buffer.push(`\n## ${title}\n`);
}

export function subsection(title: string): void {
  buffer.push(`\n### ${title}\n`);
}

export function write(line: string): void {
  buffer.push(line);
}

export function writeln(line = ""): void {
  buffer.push(line);
  buffer.push("");
}

export function table(headers: string[], rows: (string | number)[][]): void {
  buffer.push("");
  buffer.push(`| ${headers.join(" | ")} |`);
  buffer.push(`| ${headers.map(() => "---").join(" | ")} |`);
  for (const row of rows) {
    buffer.push(`| ${row.map((c) => String(c)).join(" | ")} |`);
  }
  buffer.push("");
}

export function codeBlock(body: string, lang = ""): void {
  buffer.push("");
  buffer.push("```" + lang);
  buffer.push(body);
  buffer.push("```");
  buffer.push("");
}

export async function flush(header?: string): Promise<void> {
  await fs.mkdir(path.dirname(RESULTS_PATH), { recursive: true });
  const content = (header ?? "") + buffer.join("\n");
  await fs.writeFile(RESULTS_PATH, content, "utf8");
}

export async function loadExisting(): Promise<string> {
  try {
    return await fs.readFile(RESULTS_PATH, "utf8");
  } catch {
    return "";
  }
}

export function clearBuffer(): void {
  buffer = [];
}
