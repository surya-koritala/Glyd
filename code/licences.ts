// The licences of everything in the finished program, from the build's own list of what went in.
//
//   bun licences.ts SOURCE INPUTS OUT MORE...
//
// INPUTS is the build's list of files, MORE the licences that colours.ts and page-licences.ts wrote. OUT gets every text. A part whose licence is not in allowed.txt, or that says
// none, stops the build. LGPL.txt says where the source of the parts under that licence is; it stops the build when it is about other versions than those
// that went in. mpl.tsv does it for the parts under the MPL. exceptions.tsv names the parts that go in all the same (name, licence, why): one by one, never a licence for all.
import { readdir, readFile, writeFile } from "node:fs/promises"
import path from "node:path"

const [source, inputs, out, ...more] = process.argv.slice(2)
if (!source || !inputs || !out || more.length === 0) throw new Error("usage: bun licences.ts SOURCE INPUTS OUT MORE...")
const allowed = new Set((await readFile(path.join(import.meta.dirname, "allowed.txt"), "utf8")).split("\n").filter((line) => line && !line.startsWith("#")))

const exceptions = new Map(
  (await readFile(path.join(import.meta.dirname, "exceptions.tsv"), "utf8"))
    .split("\n")
    .filter((line) => line && !line.startsWith("#"))
    .map((line) => [line.split("\t").slice(0, 2).join("\t"), line.split("\t")[2]!]),
)

type Entry = { name: string; licence: string; text: string }

/** `expression` cut at each `word` that no bracket holds. */
function cut(expression: string, word: "OR" | "AND"): string[] {
  const parts = [""]
  let depth = 0
  for (const one of expression.split(/([()]|\s+)/)) {
    if (one === "(") depth++
    if (one === ")") depth--
    if (depth === 0 && one.toUpperCase() === word) parts.push("")
    else parts[parts.length - 1] += one
  }
  return parts.map((part) => part.trim())
}

/** Whether an SPDX expression is one we may ship: one side of each OR, every side of an AND. */
function fine(expression: string): boolean {
  const [either, both] = [cut(expression, "OR"), cut(expression, "AND")]
  if (either.length > 1) return either.some(fine)
  if (both.length > 1) return both.every(fine)
  const whole = expression.trim()
  return whole.startsWith("(") && whole.endsWith(")") ? fine(whole.slice(1, -1)) : allowed.has(whole)
}

/** The parts that no package.json names: the program that runs it all, and the search tool it carries. */
const own = async (name: string, licence: string, ...files: string[]): Promise<Entry> => ({
  name,
  licence,
  text: (await Promise.all(files.map((file) => readFile(file, "utf8")))).join("\n").trim(),
})
const carried = path.join(source, "packages/cli/.cache/ripgrep")
const search = path.join(carried, (await readdir(carried))[0]!)
const parts = [
  await own("OpenCode", "MIT", path.join(source, "LICENSE")),
  await own(`Bun ${process.versions.bun}`, "MIT AND LGPL-2.1-only", process.env.BUN_LICENCE!),
  await own(`ripgrep ${path.basename(search)}`, "Unlicense OR MIT", ...["LICENSE-MIT", "UNLICENSE"].map((name) => path.join(search, `ripgrep-${path.basename(search)}`, name))),
]

const base = path.resolve(source, "packages/cli")
const packages = new Map<string, Entry>()
for (const input of JSON.parse(await readFile(inputs, "utf8")) as string[]) {
  const file = path.resolve(base, input.replace(/^[a-z-]+:(?!\\)/, ""))
  const at = file.replaceAll("\\", "/").lastIndexOf("/node_modules/")
  if (at < 0) continue
  const rest = file.replaceAll("\\", "/").slice(at + "/node_modules/".length).split("/")
  const folder = path.join(file.slice(0, at), "node_modules", ...rest.slice(0, rest[0]!.startsWith("@") ? 2 : 1))
  if (packages.has(folder)) continue
  const about = JSON.parse(await readFile(path.join(folder, "package.json"), "utf8"))
  const files = (await readdir(folder)).filter((name) => /^(licen[cs]e|copying|notice|patents|authors)|source\.md$/i.test(name))
  const said = about.license ?? about.licenses
  const licence = typeof said === "string" ? said : Array.isArray(said) ? said.map((one) => one.type ?? one).join(" OR ") : (said?.type ?? "none said")
  packages.set(folder, {
    name: `${about.name} ${about.version}`,
    licence,
    text: (await Promise.all(files.map((name) => readFile(path.join(folder, name), "utf8").catch(() => "")))).join("\n").trim(),
  })
}

const entries = [...parts, ...new Map([...packages.values()].map((one) => [one.name, one])).values(), ...(await Promise.all(more.map(async (file) => JSON.parse(await readFile(file, "utf8")) as Entry[]))).flat()].toSorted((a, b) => (a.name < b.name ? -1 : 1))
const named = (one: Entry) => exceptions.has(`${one.name.replace(/ v?\d[^ ]*$/, "").replace(/^(@opentui\/core)-.*/, "$1")}\t${one.licence}`)
const bad = entries.filter((one) => !fine(one.licence) && !named(one))
if (bad.length > 0) {
  console.error(`licences: ${bad.length} not on our list:\n${bad.map((one) => `  ${one.name}: ${one.licence}`).join("\n")}`)
  process.exit(1)
}
// (the MPL asks for one thing more than its text: where the source of the part is)
const source_of = new Map(
  (await readFile(path.join(import.meta.dirname, "mpl.tsv"), "utf8"))
    .split("\n")
    .filter((line) => line && !line.startsWith("#"))
    .map((line) => line.split("\t") as [string, string]),
)
const mpl = entries.filter((one) => /\bMPL\b/.test(one.licence) && !cut(one.licence, "OR").some((side) => !/\bMPL\b/.test(side) && fine(side)))
const nowhere = mpl.filter((one) => !source_of.has(one.name))
if (nowhere.length > 0) {
  console.error(`licences: mpl.tsv does not say where the source of ${nowhere.map((one) => one.name).join(", ")} is`)
  process.exit(1)
}
for (const one of mpl) one.text = `It is in this program unchanged, and its source is at ${source_of.get(one.name)}\n\n${one.text}`
const lgpl = await readFile(path.join(import.meta.dirname, "LGPL.txt"), "utf8")
const terminal = entries.find((one) => /^@opentui\/core-/.test(one.name))
const sources = terminal?.text.match(/https:\/\/ffmpeg\.org\S+|(?<=^- SHA-256: `)[0-9a-f]{64}/gm) ?? []
if (sources.length !== 2) throw new Error("licences: the terminal library does not say where its FFmpeg is from")
const told = [`Bun ${process.versions.bun}`, `WebKit/tree/${process.versions.webkit}\n`, `tinycc/archive/${process.versions.tinycc}.`, `bun/tree/${Bun.revision}`, `@opentui/core ${terminal!.name.split(" ")[1]}`, ...sources]
const untold = told.filter((one) => !lgpl.includes(one))
if (untold.length > 0) {
  console.error(`licences: LGPL.txt is about other versions; it does not have ${untold.join(", ")}`)
  process.exit(1)
}
const texts = await Promise.all(["LGPL-2.0.txt", "LGPL-2.1.txt"].map((name) => readFile(path.join(import.meta.dirname, "licences", name), "utf8")))
const line = `\n${"-".repeat(100)}\n\n`
await writeFile(out, [lgpl, ...texts].join(line) + line + entries.map((one) => `${one.name}\n${one.licence}\n\n${one.text}\n`).join(line))
const kinds = new Map<string, number>()
for (const one of entries) kinds.set(one.licence, (kinds.get(one.licence) ?? 0) + 1)
console.log(`licences: ${entries.length} parts: ${[...kinds].toSorted((a, b) => b[1] - a[1]).map(([kind, count]) => `${count} ${kind}`).join(", ")}`)
const by = entries.filter((one) => !fine(one.licence))
console.log(`licences: ${by.length} by their name in exceptions.tsv: ${by.map((one) => one.name).join(", ")}`)
