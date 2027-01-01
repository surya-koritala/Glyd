import { expect, test } from "bun:test"
import { GlydPage } from "@opencode/util/glyd-page"
import { GlydSettings } from "../src/glyd-settings"

const host = "127.0.0.1:4096"
const html = GlydPage.given('<meta charset="utf-8">', { "sec-fetch-dest": "document", "sec-fetch-mode": "navigate" })!
const word = /content="([^"]+)"/.exec(html)![1]!
const page = { "x-glyd-page": word, host, origin: `http://${host}`, "sec-fetch-site": "same-origin" }

test("the server's own page alone asks for Glyd's settings", async () => {
  const asked: unknown[] = []
  const ask = async (body: unknown) => (asked.push(body), { said: "well" })
  expect(await GlydSettings.call(page, "show", { model: "m", do: "save" }, ask)).toEqual({ said: "well" })
  expect(asked).toEqual([{ model: "m", do: "show" }])
  for (const headers of [
    // (a plugin of the page, whose requests are of this address too)
    { ...page, "x-glyd-page": undefined },
    { ...page, "x-glyd-page": "a guess" },
    { ...page, origin: "http://localhost:4096" },
    { ...page, origin: "http://127.0.0.1:5173" },
    { ...page, origin: "https://opencode.ai" },
    { ...page, origin: "null" },
    { ...page, "sec-fetch-site": "same-site" },
    { ...page, "sec-fetch-site": "cross-site" },
    // (a program with the password and no browser)
    { "x-glyd-page": word, host },
    { "x-glyd-page": word, origin: page.origin },
  ])
    expect(await GlydSettings.call(headers, "show", {}, ask)).toEqual({ trouble: "Your browser showed an old copy of this page. Reload the page to see Glyd's settings." })
  expect(await GlydSettings.call(page, "shutdown", {}, ask)).toEqual({ trouble: "Glyd's settings have no shutdown." })
  expect(asked).toHaveLength(1)
  // (how this computer stands, one mend and the records go the same way)
  for (const method of ["health", "mend", "logs", "tools", "connect", "tool_servers"]) {
    expect(await GlydSettings.call({ ...page, "x-glyd-page": undefined }, method, {}, ask)).toHaveProperty("trouble")
    expect(await GlydSettings.call(page, method, { do: "save" }, ask)).toEqual({ said: "well" })
  }
  expect(asked.slice(1)).toEqual([{ do: "health" }, { do: "mend" }, { do: "logs" }, { do: "tools" }, { do: "connect" }, { do: "tool_servers" }])
})

test("the page's download is one at a time, goes on by itself and says how far it is", async () => {
  const one = { id: "qwen4:35b-a3b:wren", repo: "Qwen/Qwen4-35B-A3B", released: "2026-11-01", bytes: 19_500_000_000, into: "~/models", takes: "9 minutes", runs: "on the graphics card" }
  const begun: { model: string; bytes: number; signal: AbortSignal; shown: (here: number, all: number) => void; end: (said?: { trouble: string }) => void }[] = []
  const from = {
    more: async () => ({ looking: false, models: [one] }),
    download: (at: { model: string; bytes: number }, signal: AbortSignal, shown: (here: number, all: number) => void) =>
      new Promise<{ trouble: string } | undefined>((end) => void begun.push({ model: at.model, bytes: at.bytes, signal, shown, end })),
  }
  const answered = GlydSettings.downloads(() => ({ base: "http://127.0.0.1:8000", key: "k" }), from)
  // (each answer is JSON as it is: the server sends no other)
  const download = async (...asked: Parameters<typeof answered>) => {
    const answer = await answered(...asked)
    expect(JSON.parse(JSON.stringify(answer))).toStrictEqual(answer)
    return answer
  }
  const listed = async () => ((await download("more", {})) as any).said
  // (nothing is said yes to that the page has not shown)
  expect(await download("pull", { model: one.id })).toEqual({ trouble: `${one.id} wasn't in the list you were shown. Open the list again first.` })
  expect(await listed()).toMatchObject({ looking: false, models: [{ id: one.id, size: "19.5 GB", about: expect.stringContaining("19.5 GB download, about 9 minutes. It's saved in ~/models.") }] })
  expect(begun).toHaveLength(0)
  await download("pull", { model: one.id })
  begun[0]!.shown(5, 10)
  expect((await listed()).download).toEqual({ model: one.id, here: 5, all: 10, state: "running" })
  // (asked for again it is the same one, and another waits its turn)
  await download("pull", { model: one.id })
  expect(await download("pull", { model: "another" })).toEqual({ trouble: `${one.id} is still downloading. Only one model can download at a time.` })
  expect(begun).toHaveLength(1)
  await download("pull", { stop: true })
  expect([begun[0]!.signal.aborted, (await listed()).download.state]).toEqual([true, "stopped"])
  begun[0]!.end({ trouble: "aborted" })
  // (it goes on, as a download of what was shown again, and what stands in the way is said)
  await download("pull", { model: one.id })
  expect(begun.map((each) => [each.model, each.bytes])).toEqual([[one.id, one.bytes], [one.id, one.bytes]])
  begun[1]!.end({ trouble: "the disk is full" })
  await Bun.sleep(1)
  expect((await listed()).download).toMatchObject({ state: "failed", trouble: "the disk is full" })
  await download("pull", { model: one.id })
  begun[2]!.end()
  await Bun.sleep(1)
  expect((await listed()).download.state).toBe("done")
  expect(await GlydSettings.downloads(() => undefined, from)("pull", { model: one.id })).toEqual({ trouble: "Models can't be downloaded from here. Use glyd pull MODEL in a terminal." })
  // (no plugin of the page begins one)
  expect(await GlydSettings.call({ ...page, "x-glyd-page": undefined }, "pull", { model: one.id })).toEqual({ trouble: "Your browser showed an old copy of this page. Reload the page to see Glyd's settings." })
})

test("a download that was stopped says how much of it is kept, and goes on with what is missing", async () => {
  const one = { id: "qwen4:9b:wren", repo: "Qwen/Qwen4-9B", released: "2026-11-01", bytes: 174_000_000, into: "~/models", takes: "a minute", runs: "on the graphics card" }
  const begun: { bytes: number; shown: (here: number, all: number) => void }[] = []
  const looked: string[] = []
  // (Glyd's list has the size as it was looked at last)
  let missing = one.bytes
  const answered = GlydSettings.downloads(() => ({ base: "http://127.0.0.1:8000", key: "k" }), {
    more: async () => ({ looking: false, models: [{ ...one, bytes: missing }] }),
    look: async (_at: unknown, name: string) => (looked.push(name), { ...one, bytes: (missing = 126_000_000) }),
    download: (at: { bytes: number }, _signal: AbortSignal, shown: (here: number, all: number) => void) => new Promise<undefined>(() => void begun.push({ bytes: at.bytes, shown })),
  }, 1)
  const now = async () => ((await answered("more", {})) as any).said.download
  await now()
  await answered("pull", { model: one.id })
  // (more has come than is kept: the last parts were not whole)
  begun[0]!.shown(61_000_000, 174_000_000)
  await answered("pull", { stop: true })
  await Bun.sleep(20)
  expect(await now()).toEqual({ model: one.id, here: 61_000_000, all: 174_000_000, state: "stopped", kept: 48_000_000 })
  await answered("pull", { model: one.id })
  expect([looked, begun.map((each) => each.bytes)]).toEqual([[one.id], [174_000_000, 126_000_000]])
})
