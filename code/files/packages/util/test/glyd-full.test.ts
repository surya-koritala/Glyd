import { expect, test } from "bun:test"
import { words } from "../src/glyd-full"

const own = "You are Glyd Code. ".repeat(40)
const system = [own, `Instructions from: /home/sam/.config/AGENTS.md\nShort.\n\nInstructions from: /home/sam/work/CLAUDE.md\n${"Keep it so. ".repeat(500)}`]
const full = { model: "m:1b", now: 65_536, holds: (length: number) => length >= 100_000, system }
const asks = (context: unknown, held: string | null = null) => async (body: Readonly<Record<string, unknown>>) => {
  expect(body.model).toBe("m:1b")
  return { said: body.do === "fits" ? { context } : { parts: [{ rows: [{ key: "level" }, { key: "context", held }] }] } }
}

test("instructions that are longer than the chat: what they are, and the one thing to do", async () => {
  const long = "This project's instructions are too long for this chat."
  expect(await words(full, asks({ most: 262_144 }), false)).toBe(`${long} Pick a longer chat length: /glyd, Chat length (65,536 now, up to 262,144 here).`)
  expect(await words(full, asks({ most: 262_144 }), true)).toBe(`${long} Pick a longer chat length: Settings, Glyd, Chat length (65,536 now, up to 262,144 here).`)
  // (a length that was given as Glyd Code was started is no setting to change)
  const start = "Set by --context when Glyd was started: it cannot be changed here."
  expect(await words(full, asks({ most: 262_144 }, start), false)).toBe(
    `${long} Start Glyd Code again with a longer chat length (65,536 now, up to 262,144 here): glyd code --context 262144`,
  )
  const variable = "Set by the variable GLYD_CONTEXT: it cannot be changed here."
  expect(await words(full, asks({ most: 262_144 }, variable), false)).toBe(`${long} Pick a longer chat length (65,536 now, up to 262,144 here). ${variable}`)
  // (as long as it can be, or not long enough at its longest)
  expect(await words(full, asks({ most: 65_536 }), false)).toBe(`${long} Shorten CLAUDE.md, or pick a smaller quality level.`)
  expect(await words(full, asks({ most: 80_000 }), false)).toBe(`${long} Shorten CLAUDE.md, or pick a smaller quality level.`)
  expect(await words(full, asks({ most: 65_536, all: true }), false)).toBe(`${long} Shorten CLAUDE.md, or pick another model: this one reads no more.`)
})

test("where Glyd does not say what fits, or not in time, the way is said without a number", async () => {
  const plain = "This project's instructions are too long for this chat. Pick a longer chat length if there is one (/glyd, Chat length), or shorten CLAUDE.md."
  expect(await words(full, async () => ({ trouble: "no" }), false)).toBe(plain)
  expect(await words(full, async () => Promise.reject(new Error("gone")), false)).toBe(plain)
  expect(await words(full, () => new Promise(() => {}), false, 20)).toBe(plain)
})

test("without instructions of a project it does not blame them", async () => {
  const bare = { ...full, system: [own] }
  expect(await words(bare, asks({ most: 262_144 }), false)).toStartWith("What has to stay in this chat is too long for it. Pick a longer chat length:")
  expect(await words(bare, asks({ most: 65_536 }), false)).toBe("What has to stay in this chat is too long for it. Start a new chat, or pick a smaller quality level.")
})
