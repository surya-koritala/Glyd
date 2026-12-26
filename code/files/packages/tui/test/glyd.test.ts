import { expect, test } from "bun:test"
import { ask, here, load, memory, models, short, where } from "../src/util/glyd"

const GIB = 2 ** 30
const at = { base: "http://127.0.0.1:8000", model: "org/model:wren" }
const info = (memory: object, more: object = {}) => ({
  object: "glyd.info",
  level: { effective: "wren" },
  capabilities: ["chat", "tools"],
  state: "ready",
  memory,
  ...more,
})

/** A server with `list` for its models and `said` for its description, and what it was asked for. */
function server(list: object[], said: unknown, key?: string, status = 200) {
  const asked: string[] = []
  const get = async (url: string, init: { headers: Record<string, string> }) => {
    asked.push(new URL(url).pathname + new URL(url).search)
    if (key && init.headers.authorization !== `Bearer ${key}`) return new Response("{}", { status: 401 })
    return url.endsWith("/v1/models") ? Response.json({ object: "list", data: list }) : Response.json(said, { status })
  }
  return { asked, get }
}
const one = [{ id: "org/model:wren" }]
const INFO = "/v1/glyd/info?model=org%2Fmodel%3Awren"

test("the address, the model and the key come from the provider's settings", () => {
  expect(where({ baseURL: "http://127.0.0.1:8000/v1/", apiKey: "k" }, "m")).toEqual({ base: "http://127.0.0.1:8000", model: "m", key: "k" })
  expect(where({ baseURL: "http://127.0.0.1:8000/v1", apiKey: false }, "m")).toEqual({ base: "http://127.0.0.1:8000", model: "m" })
  expect([where(undefined, "m"), where({}, "m"), where({ baseURL: "no address" }, "m")]).toEqual([undefined, undefined, undefined])
})

test("only this computer's own addresses are this computer", () => {
  const on = (base: string) => here({ base, model: "m" })
  expect(["http://127.0.0.1:1", "http://127.8.0.1:1", "http://localhost:1", "http://[::1]:1"].map(on)).toEqual([true, true, true, true])
  expect(["http://10.0.0.2:1", "http://127.0.0.1.example.com", "http://localhost.example.com"].map(on)).toEqual([false, false, false])
})

test("a name without its level", () => {
  expect([short("m:wren", "wren"), short("m:wren", "linnet"), short("m:wren"), short("wren", "wren")]).toEqual(["m", "m:wren", "m:wren", "wren"])
})

test("a loaded model's level and memory", async () => {
  const s = server(one, info({ gpu: 0, engine_bytes: 9.4 * GIB, device_total_bytes: 16 * GIB, devices: [{ gpu: 0 }, { gpu: 0 }, { gpu: null }, { gpu: 1, engine_bytes: 0 }] }), "k")
  const said = await ask({ ...at, key: "k" }, s.get)
  expect(said).toEqual({ state: "ready", level: "wren", held: 9.4 * GIB, cards: 1, card: 16 * GIB })
  expect(s.asked).toEqual(["/v1/models", INFO])
  expect(memory(said)).toBe("9.4 of 16.0 GiB on the graphics card")
  expect(await ask(at, s.get)).toEqual({ state: "silent" })
})

test("a model with part of its weights in the computer's memory", async () => {
  const words = async (held: object, host: unknown) => memory(await ask(at, server(one, info(held, { load: { host_weights_bytes: host } })).get))
  const card = { gpu: 0, engine_bytes: 9.4 * GIB, device_total_bytes: 16 * GIB }
  expect(await words(card, 15.2 * GIB)).toBe("9.4 of 16.0 GiB on the graphics card, 15.2 GiB in the computer's memory")
  expect(await words({ ...card, devices: [{ gpu: 0 }, { gpu: 1 }] }, 15.2 * GIB)).toBe("9.4 GiB on 2 graphics cards, 15.2 GiB in the computer's memory")
  expect([await words(card, 0), await words(card, null)]).toEqual(Array(2).fill("9.4 of 16.0 GiB on the graphics card"))
  expect(await words({ gpu: null, engine_bytes: 9 * GIB }, 9 * GIB)).toBe("9.0 GiB of memory")
})

test("a model that is not in memory is not asked about, since the question would load it", async () => {
  for (const [status, state] of [["unloaded", "unloaded"], ["sleeping", "unloaded"], ["loading", "loading"]] as const) {
    const s = server([{ id: "another", status: "loaded" }, { ...one[0], status }], info({}))
    expect(await ask(at, s.get)).toEqual({ state })
    expect(s.asked).toEqual(["/v1/models"])
    expect([...(await models(at, s.get))!]).toEqual([["another", "loaded"], ["org/model:wren", status]])
  }
})

test("two cards, no card, and a server that does not say", async () => {
  const words = async (held: object) => memory(await ask(at, server(one, info(held)).get))
  expect(await words({ gpu: 0, engine_bytes: 40 * GIB, device_total_bytes: 24 * GIB, devices: [{ gpu: 0 }, { gpu: 1 }] })).toBe("40.0 GiB on 2 graphics cards")
  expect(await words({ gpu: null, engine_bytes: 9 * GIB })).toBe("9.0 GiB of memory")
  expect(await words({ gpu: 0, engine_bytes: 0 })).toBeUndefined()
})

test("an engine that stopped, another program on the port, a model that is gone, and no server at all", async () => {
  expect((await ask(at, server(one, info({}, { state: "failed" })).get)).state).toBe("failed")
  expect((await ask(at, server([{ ...one[0], status: "loaded" }], info({}, { state: "failed" })).get)).state).toBe("stopped")
  expect(await ask(at, server(one, { other: 1 }).get)).toEqual({ state: "silent" })
  expect(await ask(at, server([], info({})).get)).toEqual({ state: "silent" })
  expect(await ask(at, async () => { throw new Error("refused") })).toEqual({ state: "silent" })
})

test("a model is loaded by asking about it, and what stands in the way is said", async () => {
  const go = (s: { get: Parameters<typeof load>[2] }) => load(at, new AbortController().signal, s.get)
  const s = server([{ ...one[0], status: "unloaded" }], info({}))
  expect(await go(s)).toEqual({})
  expect(s.asked).toEqual([INFO])
  expect(await go(server(one, info({}, { limits: { context_tokens: 40_960 } })))).toEqual({ window: 40_960 })
  expect(await go(server(one, { error: { message: "it needs 20 GiB and 9 are free" } }, undefined, 507))).toEqual({ trouble: "it needs 20 GiB and 9 are free" })
  expect(await go(server(one, "x", undefined, 503))).toEqual({ trouble: "Glyd answered 503" })
  expect(await go(server(one, info({}, { capabilities: ["chat"] })))).toEqual({ trouble: expect.stringContaining("calls no tools") })
  expect(await go({ get: async () => { throw new Error("refused") } })).toEqual({ trouble: "Glyd does not answer: refused" })
})
