// What the finished program still says about OpenCode by name.
//
//   bun names.ts PROGRAM           stop on a text with "OpenCode" in it that names.txt does not have
//   bun names.ts PROGRAM --write   write names.txt anew: read every new line before you keep it
//
// A new OpenCode brings new texts. One that comes on a screen of Glyd Code belongs into the patch for the name; one that cannot (its hosted models, a
// type's name) into names.txt.
import { readFile, writeFile } from "node:fs/promises"
import path from "node:path"

const [program, flag] = process.argv.slice(2)
if (!program) throw new Error("usage: bun names.ts PROGRAM [--write]")
const file = path.join(import.meta.dirname, "names.txt")
const text = (await readFile(program)).toString("latin1")
const found = new Set<string>()
// (a text ends at a quote, a line's end or a byte no text has; `{x as OpenCode` is a name inside the program, which no one sees)
for (const match of text.matchAll(/[^"'`\\\n\x00-\x1f\x80-\xff]{0,70}(?<![A-Za-z0-9_$.])(?<![{,][A-Za-z0-9_$]+ as )OpenCode(?![A-Za-z0-9_$(:=])[^"'`\\\n\x00-\x1f\x80-\xff]{0,40}/g))
  // (what stands in ${...} is named anew by every build)
  found.add(match[0].replace(/\$\{[^}]*\}?/g, "${}").trim())
const lines = [...found].toSorted()
if (flag === "--write") {
  await writeFile(file, lines.join("\n") + "\n")
  console.log(`${file}: ${lines.length} texts`)
} else {
  const known = new Set((await readFile(file, "utf8")).split("\n"))
  const fresh = lines.filter((line) => !known.has(line))
  if (fresh.length > 0) {
    console.error(`names: the program says "OpenCode" in ${fresh.length} text(s) that code/names.txt does not have:\n${fresh.map((line) => `  ${line}`).join("\n")}`)
    process.exit(1)
  }
  console.log(`names: ${lines.length} texts with OpenCode's name, all known`)
}
