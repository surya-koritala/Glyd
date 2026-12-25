// What the finished program still says about OpenCode by name.
//
//   bun names.ts PROGRAM           stop on a text with its name in it that names.txt does not have
//   bun names.ts PROGRAM --write   write names.txt anew: read every new line before you keep it
//
// A new OpenCode brings new texts. One that comes on a screen of Glyd Code belongs into the patch for the name; one that cannot (its hosted models, a
// type's name, a command that is not there) into names.txt.
import { readFile, writeFile } from "node:fs/promises"
import path from "node:path"

const [program, flag] = process.argv.slice(2)
if (!program) throw new Error("usage: bun names.ts PROGRAM [--write]")
const file = path.join(import.meta.dirname, "names.txt")
const text = (await readFile(program)).toString("latin1")

// (a text ends at a quote, a line's end or a byte no text has)
const IN = "[^\"'`\\\\\\n\\x00-\\x1f\\x80-\\xff]"
const NAMES = [
  // (`{x as OpenCode` is a name inside the program, which no one sees)
  "(?<![A-Za-z0-9_$.])(?<![{,][A-Za-z0-9_$]+ as )OpenCode(?![A-Za-z0-9_$(:=])",
  // the command's name in a sentence or before a word of its own
  "(?<= )(?<![{,][A-Za-z0-9_$]+ as )opencode(?![A-Za-z0-9_$(:=./@-])|(?<![A-Za-z0-9_$./@-])opencode(?= [a-z])",
  // its short form, and its mark in brackets
  "(?<![A-Za-z0-9])oc mini(?![A-Za-z0-9])|(?<=[\"'`])\\[O\\](?=[\"'`])",
]
const found = new Set<string>()
for (const name of NAMES)
  for (const match of text.matchAll(new RegExp(`${IN}{0,70}(?:${name})${IN}{0,40}`, "g"))) {
    // (each text is in the program twice: in its source, and in the compiled code, where the first signs of the next thing stand right behind it and then a
    // zero. The source is read: behind a text there comes a quote, a line's end, or more text, if need be in letters beyond ASCII, each of them whole)
    const next = text.substr(match.index + match[0].length, 4)
    const letter = /^(?:[\xc2-\xdf][\x80-\xbf]|[\xe0-\xef][\x80-\xbf]{2}|[\xf0-\xf4][\x80-\xbf]{3})/.test(next)
    if (/^(?![\t\r\n])[\x00-\x1f\x80-\xff]/.test(next) && !letter) continue
    // (what stands in ${...} is named anew by every build)
    found.add(match[0].replace(/\$\{[^}]*\}?/g, "${}").trim())
  }
const lines = [...found].toSorted()
if (flag === "--write") {
  await writeFile(file, lines.join("\n") + "\n")
  console.log(`${file}: ${lines.length} texts`)
} else {
  const known = new Set((await readFile(file, "utf8")).split("\n"))
  // (the compiled code has a text with ${...} in it in pieces, each on its own)
  const pieces = new Set([...known].flatMap((line) => line.split("${}").map((piece) => piece.trim())))
  const fresh = lines.filter((line) => !known.has(line) && !pieces.has(line))
  if (fresh.length > 0) {
    console.error(`names: the program says OpenCode's name in ${fresh.length} text(s) that code/names.txt does not have:\n${fresh.map((line) => `  ${line}`).join("\n")}`)
    process.exit(1)
  }
  console.log(`names: ${lines.length} texts with OpenCode's name, all known`)
}
