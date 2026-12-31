import { expect, test } from "bun:test"
import { answer, changed, fits, health, keeps, look, mend, over, records, save, show, tried, trying, type Row, defaults } from "../src/util/glyd-settings"

const row = (more: Partial<Row> = {}): Row => ({
  key: "context",
  part: "model",
  title: "Chat length",
  text: "words",
  choices: null,
  entry: "a number",
  value: null,
  shown: "8,192 tokens",
  source: "default",
  held: null,
  default: "the longest that fits",
  changed: false,
  ...more,
})

test("the settings are what Glyd says", async () => {
  const parts = [{ id: "model", title: "This model: m", rows: [row()] }]
  expect(await show("m", async (body) => ({ said: { ...body, parts } }))).toEqual({ do: "show", model: "m", parts } as never)
  expect(await show("m", async () => ({ said: { object: "error" } }))).toEqual({ trouble: "This version of Glyd has no settings to show. Update it with glyd update." })
  expect(await show("m", async () => ({ trouble: "it does not answer" }))).toEqual({ trouble: "it does not answer" })
  expect(await fits("m", async () => ({ said: { context: { words: "Up to 8,192 fit on this computer" } } }))).toBe("Up to 8,192 fit on this computer")
  expect(await fits("m", async () => ({ said: { context: { words: null } } }))).toBeUndefined()
})

test("a change is looked at and saved by the setting's key and part", async () => {
  const asked: unknown[] = []
  const ways = [{ when: "after", label: "Save" }]
  const ask = async (body: unknown) => (asked.push(body), { said: { ask: true, again: true, words: "again", ways } })
  expect(await look("m", row(), "4096", ask)).toEqual({ ask: true, again: true, words: "again", ways })
  await save("m", row(), null, "now", ask)
  expect(asked).toEqual([
    { do: "check", model: "m", key: "context", part: "model", value: "4096" },
    { do: "save", model: "m", key: "context", part: "model", value: null, when: "now" },
  ])
  expect(await look("m", row(), "9", async () => ({ trouble: "too long", nearest: "4" }))).toEqual({ trouble: "too long", nearest: "4" })
})

test("the choice of a conversation goes over the setting for thinking", () => {
  expect(over(row({ key: "no_think" }), "thinking")).toContain('"thinking"')
  expect([over(row({ key: "no_think" }), undefined), over(row({ key: "no_think" }), "default"), over(row(), "thinking")]).toEqual([undefined, undefined, undefined])
})

test("a change of the settings file by another program is told, and answered for the state that was shown", async () => {
  const change = { title: "changed", text: "by another", ways: [{ when: "back", label: "Undo the changes" }], lines: ["- a = 1", "+ a = 2"], sum: "ab" }
  expect(await changed(async () => ({ said: { changed: true, ...change } }))).toEqual({ changed: true, ...change } as never)
  expect([await changed(async () => ({ said: { changed: false } })), await changed(async () => ({ trouble: "no answer" }))]).toEqual([undefined, undefined])
  const asked: unknown[] = []
  expect(await answer("back", change, async (body) => (asked.push(body), { said: { words: "as it was" } }))).toEqual({ words: "as it was" })
  expect(await answer("keep", change, async () => ({ trouble: "it has changed again" }))).toEqual({ trouble: "it has changed again" })
  expect(asked).toEqual([{ do: "back", sum: "ab" }])
})

test("other settings are tried once the person says so, and end with their word", async () => {
  const asked: unknown[] = []
  const state = { running: true, found: false, words: ["1 of 4"], choices: [] }
  const ask = async (body: unknown) => (asked.push(body), { said: state })
  expect(await trying("m", true, ask)).toEqual(state)
  await trying("m", false, ask)
  await tried("m", "1", ask)
  expect(asked).toEqual([{ do: "try", model: "m", begin: true }, { do: "try", model: "m" }, { do: "try", model: "m", answer: "1" }])
  expect(await trying("m", false, async () => ({ said: {} }))).toHaveProperty("trouble")
})

test("everything goes back at the person's yes alone", async () => {
  const asked: unknown[] = []
  const ask = async (body: unknown) => (asked.push(body), { said: { words: "well" } })
  expect(await defaults("m", false, ask)).toMatchObject({ words: "well" })
  await defaults("m", true, ask)
  expect(asked).toEqual([{ do: "defaults", model: "m" }, { do: "defaults", model: "m", yes: true }])
})

test("health is what Glyd says, and a mend carries what was shown", async () => {
  const asked: unknown[] = []
  const state = { title: "Everything is fine", wrong: [], downloads: [] }
  expect(await health(true, async (body) => (asked.push(body), { said: state }))).toEqual(state as never)
  await health(false, async (body) => (asked.push(body), { said: state }))
  const ask = async (body: unknown) => (asked.push(body), { said: { mend: "login", running: false, ask: true, words: ["on"], shown: { on: true } } })
  await mend("login", { on: true }, undefined, ask)
  await mend("login", { on: true }, { on: true, port: 1 }, ask)
  await mend(undefined, {}, undefined, ask)
  // (what a mend is about never says another word of the route)
  await mend("downloads", { do: "save", files: ["a"] }, undefined, ask)
  expect(asked).toEqual([
    { do: "health", begin: true },
    { do: "health" },
    { do: "mend", mend: "login", on: true },
    { do: "mend", mend: "login", on: true, yes: { on: true, port: 1 } },
    { do: "mend" },
    { do: "mend", mend: "downloads", files: ["a"] },
  ])
  // (a Glyd that knows none of it)
  for (const old of [await health(true, async () => ({ said: { object: "error" } })), await records(async () => ({ said: {} })), await mend("look", {}, undefined, async () => ({ said: {} }))])
    expect(old).toHaveProperty("trouble")
})

test("to keep the settings as they are is offered once", () => {
  const use = { when: "1", label: "Use 1" }
  expect(keeps([{ when: "stop", label: "Keep my settings" }, use])).toBe(false)
  expect(keeps([use])).toBe("Keep my settings")
  // (nothing was found: there is only a way back)
  expect(keeps([])).toBeUndefined()
})
