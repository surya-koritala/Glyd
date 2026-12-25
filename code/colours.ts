// The files that colour code (tree-sitter grammars and queries), built in: OpenCode fetches each from GitHub when a language is first shown.
//
//   bun colours.ts SOURCE CACHE        fetch what colours.tsv names, check it, and write SOURCE's list anew so that it reads the files built in
//   bun colours.ts SOURCE CACHE --pin  write colours.tsv anew for SOURCE's list (a new OpenCode): look at the licences before you keep it
//
// colours.tsv has one line for each address in OpenCode's list, or licence: that address, the address fetched (its commit, never a branch), the sha256 and the
// licence. An address without a line stops the build. A language whose licence is not in allowed.txt stays without colour and is named here.
import { createHash } from "node:crypto"
import { mkdir, readFile, writeFile } from "node:fs/promises"
import path from "node:path"

type Parser = { filetype: string; aliases?: string[]; wasm: string; queries: Record<string, string[]> } & Record<string, unknown>
type Row = { url: string; sha256: string; licence: string }

const [source, cache, flag] = process.argv.slice(2)
if (!source || !cache) throw new Error("usage: bun colours.ts SOURCE CACHE [--pin]")
const here = import.meta.dirname
const table = path.join(here, "colours.tsv")
const list = path.join(source, "packages/tui/src/parsers-config.ts")
const { parsers } = (await import(path.resolve(list))).default as { parsers: Parser[] }
const allowed = new Set((await readFile(path.join(here, "allowed.txt"), "utf8")).split("\n").filter((line) => line && !line.startsWith("#")))
const sum = (bytes: Uint8Array) => createHash("sha256").update(bytes).digest("hex")

// A grammar that a third project's site serves: whose it is.
const origins: Record<string, string> = { "ast-grep/ast-grep.github.io": "nix-community/tree-sitter-nix" }

/** OWNER/NAME of the repository an address reads from. */
function repository(url: string) {
  const found = url.match(/^https:\/\/(?:raw\.githubusercontent|github)\.com\/([^/]+\/[^/]+)\//)
  if (!found) throw new Error(`${url} is not on GitHub`)
  return found[1]!
}

async function get(url: string) {
  const answer = await fetch(url)
  if (!answer.ok) throw new Error(`${url}: ${answer.status}`)
  return new Uint8Array(await answer.arrayBuffer())
}

/** The addresses of one language, and its repositories' licences. */
const of = (parser: Parser) => {
  const files = [parser.wasm, ...Object.values(parser.queries).flat()]
  return { files, licences: [...new Set(files.map((url) => origins[repository(url)] ?? repository(url)))].map((name) => `licence:${name}`) }
}

async function pin() {
  const heads = new Map<string, string>()
  // (the address with the commit its branch is at now, where it names a branch)
  const pinned = async (url: string) => {
    const branch = url.match(/\/(?:refs\/heads\/)?(master|main)\//)
    if (!branch) return url
    const key = `${repository(url)} ${branch[1]}`
    if (!heads.has(key)) {
      const said = await Bun.$`git ls-remote ${`https://github.com/${repository(url)}`} refs/heads/${branch[1]}`.text()
      if (!/^[0-9a-f]{40}/.test(said)) throw new Error(`no commit for ${key}`)
      heads.set(key, said.slice(0, 40))
    }
    return url.replace(branch[0], `/${heads.get(key)}/`)
  }
  const licences = new Map<string, { url: string; sha256: string; licence: string }>()
  const licence = async (name: string) => {
    if (licences.has(name)) return licences.get(name)!
    const head = (await Bun.$`git ls-remote ${`https://github.com/${name}`} HEAD`.text()).slice(0, 40)
    for (const file of ["LICENSE.md", "LICENSE", "LICENSE.txt", "COPYING", "COPYING.txt"]) {
      const url = `https://raw.githubusercontent.com/${name}/${head}/${file}`
      const bytes = await get(url).catch(() => undefined)
      if (!bytes) continue
      const text = new TextDecoder().decode(bytes)
      const kind = /Apache License\s+Version 2\.0/.test(text)
        ? "Apache-2.0"
        : /Permission is hereby granted, free of charge/.test(text)
          ? "MIT"
          : /CC0 1\.0/.test(text)
            ? "CC0-1.0"
            : "UNKNOWN"
      licences.set(name, { url, sha256: sum(bytes), licence: kind })
      return licences.get(name)!
    }
    licences.set(name, { url: "-", sha256: "-", licence: "NONE" })
    return licences.get(name)!
  }
  const lines = new Map<string, string>()
  for (const parser of parsers) {
    for (const url of of(parser).files) {
      const at = await pinned(url)
      const own = await licence(origins[repository(url)] ?? repository(url))
      lines.set(url, [url, at, sum(await get(at)), own.licence].join("\t"))
    }
  }
  for (const [name, own] of licences) lines.set(`licence:${name}`, [`licence:${name}`, own.url, own.sha256, own.licence].join("\t"))
  await writeFile(table, [...lines.values()].toSorted().join("\n") + "\n")
  console.log(`${table}: ${lines.size} lines`)
}

async function build() {
  const rows = new Map<string, Row>()
  for (const line of (await readFile(table, "utf8")).split("\n").filter(Boolean)) {
    const [address, url, sha256, licence] = line.split("\t")
    rows.set(address!, { url: url!, sha256: sha256!, licence: licence! })
  }
  const folder = path.join(source, "packages/tui/src/parsers")
  await mkdir(cache, { recursive: true })
  // (the bytes of one line, from the cache where they were fetched before)
  const bytes = async (address: string) => {
    const row = rows.get(address)
    if (!row) throw new Error(`colours.tsv has no line for ${address}: run colours.ts with --pin and look at what changed`)
    const kept = path.join(cache, row.sha256)
    const have = await readFile(kept).catch(() => undefined)
    const got = have ?? (await get(row.url))
    if (sum(got) !== row.sha256) throw new Error(`${row.url} has the sha256 ${sum(got)}, not ${row.sha256}`)
    if (!have) await writeFile(kept, got)
    return got
  }
  const imports: string[] = []
  const entries: string[] = []
  const without: string[] = []
  const licences = new Map<string, string>()
  for (const parser of parsers) {
    const { files, licences: names } = of(parser)
    const bad = [...files, ...names].flatMap((address) => {
      const row = rows.get(address)
      if (!row) throw new Error(`colours.tsv has no line for ${address}: run colours.ts with --pin and look at what changed`)
      return allowed.has(row.licence) ? [] : [row.licence]
    })
    if (bad.length > 0) {
      without.push(`${parser.filetype} (${[...new Set(bad)].join(", ")})`)
      continue
    }
    await mkdir(path.join(folder, parser.filetype), { recursive: true })
    const placed = async (address: string, name: string) => {
      const file = path.join(folder, parser.filetype, name)
      await writeFile(file, await bytes(address))
      const variable = `file${imports.length}`
      imports.push(`import ${variable} from ${JSON.stringify(`./parsers/${parser.filetype}/${name}`)} with { type: "file" }`)
      return variable
    }
    const wasm = await placed(parser.wasm, "grammar.wasm")
    const queries: string[] = []
    for (const [kind, addresses] of Object.entries(parser.queries)) {
      const variables: string[] = []
      for (const [index, address] of addresses.entries()) variables.push(await placed(address, `${kind}-${index}.scm`))
      queries.push(`${kind}: [${variables.join(", ")}]`)
    }
    const { wasm: _wasm, queries: _queries, ...rest } = parser
    entries.push(`    { ...${JSON.stringify(rest)}, wasm: ${wasm}, queries: { ${queries.join(", ")} } },`)
    for (const name of names) licences.set(name.slice("licence:".length), new TextDecoder().decode(await bytes(name)))
  }
  await writeFile(
    list,
    `// Written by Glyd Code's build (code/colours.ts): the colouring files are in the program, none is fetched.\n// @ts-nocheck\n${imports.join("\n")}\n\nexport default {\n  parsers: [\n${entries.join("\n")}\n  ],\n}\n`,
  )
  await writeFile(path.join(cache, "licences.json"), JSON.stringify([...licences].map(([name, text]) => ({ name, licence: rows.get(`licence:${name}`)!.licence, text }))))
  console.log(`colours: ${entries.length} languages built in${without.length > 0 ? `; without colour, for their licence: ${without.join(", ")}` : ""}`)
}

await (flag === "--pin" ? pin() : build())
