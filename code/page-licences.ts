// The licences of all that went into the page, for licences.ts: page.sh runs this before it builds the page.
//
//   bun page-licences.ts SOURCE OUT
//
// The Rust packages are those that the page's own packages depend on for WebAssembly, by cargo's word for it, each with the texts it is published with. The fonts,
// the dictionary and the grammars are no packages: they are named here, one by one, with the text that their own folder or OpenCode's list of notices has.
import { $ } from "bun"
import { readdir, readFile, writeFile } from "node:fs/promises"
import path from "node:path"

const [source, out] = process.argv.slice(2)
if (!source || !out) throw new Error("usage: bun page-licences.ts SOURCE OUT")
const desktop = path.resolve(source, "packages/desktop")

type Entry = { name: string; licence: string; text: string }
type Package = { id: string; name: string; version: string; license: string | null; license_file: string | null; source: string | null; manifest_path: string }
type Metadata = {
  packages: Package[]
  resolve: { nodes: { id: string; deps: { pkg: string; dep_kinds: { kind: string | null }[] }[] }[] }
}

const metadata = async (folder: string): Promise<Metadata> =>
  JSON.parse(await $`cargo metadata --locked --format-version 1 --filter-platform wasm32-unknown-unknown`.cwd(folder).env({ ...process.env, CARGO_TERM_COLOR: "never" }).quiet().text())

/** What `root` is made of: everything it depends on but for its tests and its build scripts. */
function parts(of: Metadata, root: string): Package[] {
  const nodes = new Map(of.resolve.nodes.map((node) => [node.id, node]))
  const packages = new Map(of.packages.map((one) => [one.id, one]))
  const first = of.packages.find((one) => one.name === root)
  if (!first) throw new Error(`page licences: cargo knows no ${root}`)
  const seen = new Set<string>()
  const next = [first.id]
  while (next.length > 0) {
    const id = next.pop()!
    if (seen.has(id)) continue
    seen.add(id)
    for (const dep of nodes.get(id)!.deps) if (dep.dep_kinds.some((one) => one.kind === null)) next.push(dep.pkg)
  }
  return [...seen].map((id) => packages.get(id)!)
}

const main = await metadata(desktop)
const engine = main.packages.find((one) => one.name === "rune-kit-core")
if (!engine) throw new Error("page licences: the page's engine is not among its packages")
const rune = path.dirname(path.dirname(path.dirname(engine.manifest_path)))
const all = [...parts(main, "opencode-web")]
for (const folder of [path.join(desktop, "tools/terminal-wasm"), path.join(rune, "tools/mermaid-wasm"), path.join(rune, "tools/spell-wasm")]) {
  const guest = await metadata(folder)
  const root = guest.packages.find((one) => path.dirname(one.manifest_path) === folder)
  if (!root) throw new Error(`page licences: no package in ${folder}`)
  all.push(...parts(guest, root.name))
}

const words = /^(licen[cs]e|copying|notice|copyright|unlicense|third_party_notices)/i
// (in the order of their names: a folder's own order is another on each computer, and two builds of the page are the same)
const read = async (folder: string) =>
  (await Promise.all((await readdir(folder, { withFileTypes: true })).filter((one) => one.isFile() && words.test(one.name)).map((one) => one.name).toSorted().map((name) => readFile(path.join(folder, name), "utf8"))))
    .join("\n")
    .trim()

/** The text at the top of the repository that a package came from, where the package's own folder has none. */
async function above(folder: string): Promise<string> {
  const top = folder.match(/^.*\/git\/checkouts\/[^/]+\/[^/]+/)?.[0]
  return top ? read(top) : ""
}
// (these are published with no text at all: it is their repository's, https://github.com/oxc-project/oxc)
const oxc = await readFile(path.join(import.meta.dirname, "licences/oxc.txt"), "utf8")

const entries = new Map<string, Entry>()
for (const one of all) {
  // (a package of OpenCode's own source has OpenCode's licence, which is there once)
  if (one.manifest_path.startsWith(desktop)) continue
  const folder = path.dirname(one.manifest_path)
  const text = (await read(folder)) || (await above(folder)) || (/^oxc_/.test(one.name) && one.license === "MIT" ? oxc : "")
  entries.set(`${one.name} ${one.version}`, { name: `${one.name} ${one.version}`, licence: one.license?.replaceAll("/", " OR ") ?? (one.license_file ? "its own file" : "none said"), text })
}

const notices = await readFile(path.join(desktop, "THIRD_PARTY_NOTICES.md"), "utf8")
const engines = await readFile(path.join(rune, "THIRD_PARTY_NOTICES.md"), "utf8")
const section = (text: string, title: RegExp) => {
  const at = text.search(title)
  if (at < 0) throw new Error(`page licences: no notice begins with ${title}`)
  const end = text.slice(at + 3).search(/^## \d+\. /m)
  return text.slice(at, end < 0 ? undefined : at + 3 + end).trim()
}
const texts = async (folder: string, ...files: string[]) => (await Promise.all(files.map((file) => readFile(path.join(folder, file), "utf8")))).join("\n").trim()
const formulas = path.join(rune, "crates/rune-kit-core/assets/math")
const named: Entry[] = [
  { name: "The page's fonts: Inter, OpenMono, and the icons of Nerd Fonts in it", licence: "OFL-1.1 AND MIT AND CC-BY-4.0 AND Apache-2.0", text: section(notices, /^## 1\. UI & Terminal Fonts/m) },
  { name: "The page's font CommitMono", licence: "OFL-1.1", text: await texts(desktop, "apps/desktop/assets/fonts/CommitMono-LICENSE.txt") },
  { name: "The page's fonts for documents", licence: "OFL-1.1", text: section(notices, /^## 2\. Office Preview Fonts/m) },
  { name: "The page's dictionary, en-US", licence: "SCOWL AND BSD-3-Clause", text: await texts(desktop, "apps/web/spell/en-US.LICENSE.txt") },
  { name: "The page's fonts for formulas, KaTeX's", licence: "OFL-1.1 AND MIT", text: await texts(formulas, "FONT_NOTICE.txt", "OFL.txt") },
  { name: "The page's formulas: RaTeX", licence: "MIT", text: section(engines, /^## 2\. Sandboxed LaTeX/m) },
  { name: "The page's terminal: Ghostty", licence: "MIT", text: await texts(import.meta.dirname, "licences/ghostty.txt") },
  { name: "The page's grammars", licence: "MIT", text: await texts(rune, "crates/rune-highlights/vendor/LICENSE.md") },
]
for (const one of named) entries.set(one.name, one)
await writeFile(out, JSON.stringify([...entries.values()].toSorted((a, b) => (a.name < b.name ? -1 : 1)), null, 1))
const without = [...entries.values()].filter((one) => !one.text)
if (without.length > 0) throw new Error(`page licences: no text of ${without.map((one) => `${one.name} (${one.licence})`).join(", ")}`)
console.log(`page licences: ${entries.size} parts`)
