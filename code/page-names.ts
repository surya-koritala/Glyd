// OpenCode's name on the page's screens, changed to Glyd Code's, in every language.
//
//   bun page-names.ts SOURCE       change it in OpenCode's tree, once patches/ and files/ are in it (page.sh)
//   bun page-names.ts --read PAGE SOURCE
//                                  read every file of the finished page: stop on a text with the name in it that is not one of theirs or in page-names.txt, and on
//                                  their mark
//
// The page has some nine thousand texts with the name in them, in 60 languages: too many for a patch, and new ones with every version. So the change is
// made by rule. It stays where it is the name of something of theirs (`theirs`), and in licences and credits, which this never opens.
import { readdir, readFile, writeFile } from "node:fs/promises"
import path from "node:path"
import { brotliDecompressSync } from "node:zlib"

const [first, second, third] = process.argv.slice(2)
if (!first || (first === "--read" && !(second && third))) throw new Error("usage: bun page-names.ts SOURCE | --read PAGE SOURCE")

/** What is only in their programs for a desktop: no part of the page. */
const elsewhere = /^(apps\/(browser-engine|desktop-thin|installer)|crates\/(authenticode|browser-extensions|net-trust|win-install|browser-pane\/src\/cookies))\//

/** Texts about what is theirs: their hosted models, their accounts, their mark. */
const theirs = [
  /^command\.usage\./,
  /^dialog\.model\.unpaid\.freeModels\./,
  /^dialog\.provider\.opencode/,
  /^dialog\.usageExceeded\./,
  /^model\.presets\.account\./,
  /^plugin\.usage\./,
  /^provider\.connect\.(console|opencode)\./,
  /^settings\.about\.trademark$/,
]
/** Our own files and lines that name OpenCode on purpose. */
const ours = ["crates/opencode-ui/src/glyd.rs", "features/settings/src/pages/about.rs"]

const NAME = /(?<![A-Za-z0-9_\-/.])OpenCode(?: \(Rune\)| Desktop(?![A-Za-z]))?(?![A-Za-z0-9_\-]| (?:Go|Console|Zen|Beta|Stable|Free|Dev)(?![A-Za-z]))/g
/** Their commands, by what does the same here. */
const COMMAND = /(?<![A-Za-z0-9_\-/.])opencode (?:pair|service get password|serve --service)(?![A-Za-z])/g
const named = (text: string) => text.replace(NAME, "Glyd Code").replace(COMMAND, "glyd code --web")
/** The same in English: "an OpenCode server" is "a Glyd Code server". */
const english = (text: string) => named(text).replace(/\b([Aa])n Glyd Code/g, "$1 Glyd Code")

/** Lines of their mark and their icon, as drawings hold them. */
const marks = ["M320 224V352H192V224H320Z", "M11.1999 12.8H4.79993V6.40002H11.1999V12.8Z", "M11.2 3.2H4.79998V12.8H11.2V3.2Z"]

async function* files(dir: string): AsyncGenerator<string> {
  for (const entry of (await readdir(dir, { withFileTypes: true })).toSorted((a, b) => (a.name < b.name ? -1 : 1))) {
    const at = path.join(dir, entry.name)
    if (entry.isDirectory()) {
      if (!["node_modules", "target", "tests", "stories", ".git"].includes(entry.name)) yield* files(at)
    } else yield at
  }
}

/** The sum by which the program knows a plugin's record as its own (`apps/desktop/embed_plugins.rs`): FNV-1a of each file's name and bytes, English texts alone. */
async function sumOf(plugin: string) {
  const list: string[] = []
  for await (const file of files(plugin)) list.push(path.relative(plugin, file).replaceAll("\\", "/"))
  let hash = 0xcbf29ce484222325n
  const add = (bytes: Uint8Array) => {
    for (const byte of bytes) hash = BigInt.asUintN(64, (hash ^ BigInt(byte)) * 0x100000001b3n)
  }
  for (const file of list.toSorted()) {
    const parent = path.posix.dirname(file)
    const text = file.endsWith(".json") && (parent.endsWith("locales") || parent.endsWith("locales/fill"))
    if (!/(\.jsx?|\.tsx|(?<!\.d)\.ts)$/.test(file) && path.posix.basename(file) !== "plugin.toml" && !text && !(file.endsWith(".svg") && parent.endsWith("icons"))) continue
    if (text && !["locales/en.json", "locales/fill/en.json"].includes(file)) continue
    add(Buffer.from(file + "\0"))
    add(await readFile(path.join(plugin, file)))
    add(new Uint8Array(1))
  }
  return hash.toString(16).padStart(16, "0")
}

async function rename(root: string) {
  const records = path.join(root, "apps/desktop/assets/web-plugin-records-en.json")
  const known = JSON.parse(await readFile(records, "utf8")) as { plugins: Record<string, { hash: string }> }
  const fresh = new Set<string>()
  for (const [id, record] of Object.entries(known.plugins)) if ((await sumOf(path.join(root, "plugins", id))) === record.hash) fresh.add(id)

  let [changed, lines] = [0, 0]
  async function change(file: string, line: (text: string) => string) {
    const before = await readFile(file, "utf8")
    const after = before
      .split("\n")
      .map((text) => {
        const now = line(text)
        if (now !== text) lines++
        return now
      })
      .join("\n")
    if (after === before) return
    changed++
    await writeFile(file, after)
  }

  for await (const file of files(root)) {
    const rel = path.relative(root, file).replaceAll("\\", "/")
    if (ours.includes(rel) || elsewhere.test(rel)) continue
    if (rel.endsWith(".json") && rel.includes("/locales/")) {
      const put = path.posix.basename(rel) === "en.json" ? english : named
      await change(file, (text) => {
        const key = /^\s*"([^"]+)":/.exec(text)?.[1]
        if (key === undefined || theirs.some((one) => one.test(key))) return text
        const value = text.indexOf(":") + 1
        return text.slice(0, value) + put(text.slice(value))
      })
    } else if (rel.endsWith(".rs") && !/(^|\/)([a-z_]*_)?(tests?|stories|story|scenes)\.rs$/.test(rel))
      await change(file, (text) => (/^\s*\/\//.test(text) ? text : english(text)))
    else if ((rel.startsWith("plugins/") && /\.(js|toml)$/.test(rel)) || /^apps\/web\/(index\.html|[a-z]+\.js|pwa\/manifest\.webmanifest)$/.test(rel))
      await change(file, english)
  }

  // (a record that no longer fits is not read, and the page then starts every plugin to learn what it shows)
  for (const id of fresh) known.plugins[id]!.hash = await sumOf(path.join(root, "plugins", id))
  await writeFile(records, english(JSON.stringify(known)) + "\n")
  if (changed < 100) throw new Error(`page-names: ${changed} files changed, which cannot be all: the page's texts have moved`)
  console.log(`page-names: Glyd Code's name on ${lines} lines of ${changed} files`)
}

const strings = (value: unknown): string[] =>
  typeof value === "string" ? [value] : typeof value === "object" && value !== null ? Object.values(value).flatMap(strings) : []

/** The texts of the tree `root` that keep the name: what is theirs, in every language. */
async function kept(root: string) {
  const all = new Set<string>()
  for await (const file of files(root)) {
    const rel = path.relative(root, file).replaceAll("\\", "/")
    if (!rel.endsWith(".json") || !rel.includes("/locales/") || elsewhere.test(rel)) continue
    for (const [key, value] of Object.entries(JSON.parse(await readFile(file, "utf8")) as Record<string, unknown>))
      if (typeof value === "string" && /opencode/i.test(value) && (theirs.some((one) => one.test(key)) || named(value) === value)) all.add(value)
  }
  return all
}

/** What the finished page still says. The texts of its programs stand one behind the other with nothing between them, so the known ones are taken out first. */
async function read(page: string, root: string) {
  const texts = await kept(root)
  const lines = (await readFile(path.join(import.meta.dirname, "page-names.txt"), "utf8")).split("\n").filter((line) => line && !line.startsWith("#"))
  // (the name alone would take every other out with it)
  const known = [...[...texts].filter((text) => text !== "OpenCode"), ...lines].toSorted((a, b) => b.length - a.length)
  const wrong: string[] = []
  let count = 0
  for await (const file of files(page)) {
    const rel = path.relative(page, file).replaceAll("\\", "/")
    if (/(^|\/)([A-Za-z-]+\.)?(LICENSE|THIRD_PARTY_NOTICES)[A-Za-z.-]*$/.test(rel)) continue
    count++
    const bytes = await readFile(file)
    let text = (rel.endsWith(".br") ? brotliDecompressSync(bytes) : bytes).toString()
    for (const mark of marks) if (text.includes(mark)) wrong.push(`${rel}: their mark (${mark})`)
    if (rel.startsWith("i18n/")) {
      for (const value of strings(JSON.parse(text))) if (/opencode/i.test(value) && !texts.has(value)) wrong.push(`${rel}: ${value}`)
      continue
    }
    for (const line of known) text = text.replaceAll(line, "\0")
    for (const match of text.matchAll(/[\x20-\x7e]{0,60}OpenCode[\x20-\x7e]{0,60}/g)) wrong.push(`${rel}: ${match[0]}`)
  }
  if (count < 100) wrong.push(`${page} has ${count} files, which is no page`)
  if (wrong.length > 0) {
    console.error(`page-names: the page says OpenCode's name or shows its mark in ${wrong.length} place(s) that code/page-names.txt does not have:\n${wrong.map((line) => `  ${line}`).join("\n")}`)
    process.exit(1)
  }
  console.log(`page-names: ${count} files read, no name of theirs but the known ones, and not their mark`)
}

if (first === "--read") await read(second!, path.join(third!, "packages", "desktop"))
else await rename(path.join(first, "packages", "desktop"))
