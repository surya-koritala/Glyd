// The chats as they were before a new version changes the database they are in: a copy beside it, made once for each such change, before anything of it is changed. The
// terminal says once where it is.
export * as GlydCopy from "./glyd-copy.js"

import { closeSync, existsSync, openSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs"
import path from "node:path"

/** What is to be said: the copy, or why there is none. */
export type Note = { readonly copy?: string; readonly trouble?: string }

const noteOf = (folder: string) => path.join(folder, "chats-copied.json")

/** Copies the database `file` where it lacks one of the changes `known`, by their names, that this version makes. The copy, where one was made now. */
export async function before(file: string, known: readonly string[]): Promise<string | undefined> {
  if (!existsSync(file) || statSync(file).size === 0) return undefined
  const { Database } = await import("bun:sqlite")
  const part = `${file}.copy-${process.pid}-${Math.random().toString(36).slice(2)}`
  let db: InstanceType<typeof Database> | undefined
  try {
    db = new Database(file, { readwrite: true, create: false })
    db.run("PRAGMA busy_timeout = 5000")
    if (!db.query("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'migration'").get()) return undefined
    const done = new Set((db.query("SELECT id FROM migration").all() as { id: string }[]).map((row) => row.id))
    const missing = known.filter((id) => !done.has(id))
    if (done.size === 0 || missing.length === 0) return undefined
    // (named by the day of the last change it is before)
    const copy = `${file}.before-${missing.toSorted().at(-1)!.slice(0, 8)}`
    if (existsSync(copy)) return undefined
    // (an empty file of this account's alone, which SQLite fills: the whole database, what is still in its log with it)
    closeSync(openSync(part, "wx", 0o600))
    db.query("VACUUM INTO ?").run(part)
    renameSync(part, copy)
    note(path.dirname(file), { copy })
    return copy
  } catch (error) {
    rmSync(part, { force: true })
    note(path.dirname(file), { trouble: error instanceof Error ? error.message : String(error) })
    return undefined
  } finally {
    db?.close()
  }
}

function note(folder: string, what: Note) {
  try {
    writeFileSync(noteOf(folder), JSON.stringify(what), { mode: 0o600 })
  } catch {
    // (what cannot be noted is not said: the chats open all the same)
  }
}

/** What there is to say of a copy, once: the note is gone with it. */
export function told(folder: string): string | undefined {
  try {
    const what = JSON.parse(readFileSync(noteOf(folder), "utf8")) as Note
    rmSync(noteOf(folder), { force: true })
    if (typeof what.copy === "string") return `This version keeps the chats in a new form. They are copied as they were: ${what.copy}`
    if (typeof what.trouble === "string") return `This version keeps the chats in a new form, and they could not be copied before: ${what.trouble}`
  } catch {
    // (no note)
  }
  return undefined
}
