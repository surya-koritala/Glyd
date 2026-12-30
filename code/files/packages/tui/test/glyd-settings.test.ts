import { expect, test } from "bun:test"
import { fits, look, over, save, show, type Row } from "../src/util/glyd-settings"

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
  expect(await show("m", async () => ({ said: { object: "error" } }))).toEqual({ trouble: "This Glyd has no settings to show: update it with glyd update." })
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
