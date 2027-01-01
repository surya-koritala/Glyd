import { GlydCopy } from "../src/glyd-copy"
import { Database } from "bun:sqlite"
import { expect, test } from "bun:test"
import { mkdtempSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import path from "node:path"

const known = ["20260101000000_first", "20261228052453_tool_state"]
const chats = (file: string, done: string[]) => {
  const db = new Database(file)
  db.run("PRAGMA journal_mode = WAL")
  db.run("CREATE TABLE migration (id TEXT PRIMARY KEY)")
  db.run("CREATE TABLE chat (words TEXT)")
  for (const id of done) db.query("INSERT INTO migration VALUES (?)").run(id)
  db.query("INSERT INTO chat VALUES (?)").run("hello")
  return db
}
const inside = async (run: (folder: string) => Promise<void>) => {
  const folder = mkdtempSync(path.join(tmpdir(), "glyd-copy-"))
  try {
    await run(folder)
  } finally {
    rmSync(folder, { recursive: true, force: true })
  }
}

test("the chats are copied once before a change of their database, with what is still in its log, and it is said once", () =>
  inside(async (folder) => {
    const file = path.join(folder, "opencode.db")
    // (open elsewhere: the last words are in the log beside it)
    const db = chats(file, known.slice(0, 1))
    const copy = await GlydCopy.before(file, known)
    expect(copy).toBe(`${file}.before-20261228`)
    const kept = new Database(copy!, { readonly: true })
    expect(kept.query("SELECT words FROM chat").all()).toEqual([{ words: "hello" }])
    kept.close()
    if (process.platform !== "win32") expect(statSync(copy!).mode & 0o777).toBe(0o600)
    db.query("INSERT INTO chat VALUES (?)").run("later")
    expect(await GlydCopy.before(file, known)).toBeUndefined()
    expect(GlydCopy.told(folder)).toContain(copy!)
    expect(GlydCopy.told(folder)).toBeUndefined()
    db.close()
    expect(readdirSync(folder).filter((one) => one.includes("copy"))).toEqual([])
  }))

test("no copy where nothing changes, where there are no chats yet, or of no database of ours", () =>
  inside(async (folder) => {
    const file = path.join(folder, "opencode.db")
    expect(await GlydCopy.before(file, known)).toBeUndefined()
    writeFileSync(file, "")
    expect(await GlydCopy.before(file, known)).toBeUndefined()
    rmSync(file)
    chats(file, known).close()
    expect(await GlydCopy.before(file, known)).toBeUndefined()
    expect(GlydCopy.told(folder)).toBeUndefined()
  }))

test("a copy that cannot be made is said, and nothing is left of it", () =>
  inside(async (folder) => {
    const file = path.join(folder, "opencode.db")
    writeFileSync(file, "no database at all, but some words that are long enough to be read as one")
    expect(await GlydCopy.before(file, known)).toBeUndefined()
    expect(GlydCopy.told(folder)).toContain("could not be copied")
    expect(readdirSync(folder)).toEqual(["opencode.db"])
  }))
