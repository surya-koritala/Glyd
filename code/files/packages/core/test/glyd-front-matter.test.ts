import { ConfigMarkdown } from "@opencode/core/config/markdown"
import { GlydTold } from "@opencode/core/glyd-told"
import { expect, test } from "bun:test"
import matter from "gray-matter"
import { homedir } from "node:os"
import path from "node:path"

test("the head of an agent's, a command's or a skill's file is read as YAML or JSON, and no other", () => {
  const file = (language: string, head: string) => `---${language}\n${head}\n---\nThe text.`
  const ran = globalThis as { ran?: number }
  for (const language of ["js", " js", "JS", "javascript", "coffee", "cson", "ts"]) {
    expect([language, ConfigMarkdown.parseOption(file(language, '{ name: (globalThis.ran = 1, "n") }'))]).toEqual([language, undefined])
    expect(ran.ran).toBeUndefined()
  }
  // (the reader itself knows no other either, whatever is asked of it before)
  for (const language of ["js", "javascript", "JS"]) expect(() => matter(file(language, '{ name: (globalThis.ran = 1, "n") }'), ConfigMarkdown.READS)).toThrow()
  expect(ran.ran).toBeUndefined()
  for (const [language, head] of [["", "name: n"], ["yaml", "name: n"], [" yml", "name: n"], ["json", '{"name": "n"}']] as const) {
    const read = ConfigMarkdown.parseOption(file(language, head))
    expect([language, read?.data.name, read?.content.trim()]).toEqual([language, "n", "The text."])
  }
  expect(ConfigMarkdown.parseOption("No head.\n---\nA line.")?.content).toContain("A line.")
})

test("a file that is left out for its head is named, until its head is mended", () => {
  const file = path.join(homedir(), "agent", "mine.md")
  const reads = (head: string) => (GlydTold.head("/work", "agents", file, head), GlydTold.all("/work"))
  const line = `~${path.sep}${path.join("agent", "mine.md")} was left out: its head is written in js, and it has to be YAML or JSON.`
  expect(reads("---js\n{}\n---\n")).toEqual([line])
  expect(reads("---js\n{}\n---\n")).toEqual([line])
  expect(GlydTold.all("/other")).toEqual([])
  expect(reads("---\nname: n\n---\n")).toEqual([])
  GlydTold.tell("/work", "agents", "a", "one")
  GlydTold.tell("/work", "commands", "a", "two")
  GlydTold.anew("/work", "agents")
  expect(GlydTold.all("/work")).toEqual(["two"])
})
