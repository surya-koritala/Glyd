import { afterAll, expect, test } from "bun:test"
import { open, settings } from "../src/glyd-screen"

const KEY = "the-key-of-the-screen"
const asked: { path: string; pass: string | null; key: string | null; body: string }[] = []
let refuse = false
const glyd = Bun.serve({
  hostname: "127.0.0.1",
  port: 0,
  async fetch(request) {
    const path = new URL(request.url).pathname
    asked.push({ path, pass: request.headers.get("authorization"), key: request.headers.get("x-glyd-screen"), body: await request.text() })
    if (path === "/v1/glyd/screen") return Response.json({ key: KEY })
    return refuse ? Response.json({ error: { message: "it does not fit", nearest: "4096" } }, { status: 422 }) : Response.json({ parts: [] })
  },
})
afterAll(() => glyd.stop(true))
const at = `http://127.0.0.1:${glyd.port}/v1/glyd/screen`

test("the key of the screen is taken once, and goes to Glyd's settings alone", async () => {
  expect(await settings({ do: "show" })).toEqual({ trouble: "Glyd's settings cannot be changed from here: glyd config set changes them, in a terminal." })
  // without an address nothing is asked
  await open({ GLYD_CODE_KEY: "way" })
  expect(asked).toEqual([])

  const env: Record<string, string | undefined> = { GLYD_CODE_SCREEN: at, GLYD_CODE_KEY: "way" }
  await open(env)
  expect(asked).toEqual([{ path: "/v1/glyd/screen", pass: "Bearer way", key: null, body: "{}" }])
  // what this program starts later finds no address to ask, and nothing here gives the key away
  expect(env).toEqual({ GLYD_CODE_KEY: "way" })
  expect(Object.keys(await import("../src/glyd-screen")).sort()).toEqual(["GlydScreen", "open", "place", "settings"])
  // (where Glyd is, with the key that every request of this program's has)
  expect((await import("../src/glyd-screen")).place()).toEqual({ base: new URL(at).origin, key: "way" })

  expect(await settings({ do: "show", model: "m" })).toEqual({ said: { parts: [] } })
  expect(asked[1]).toEqual({ path: "/v1/glyd/settings", pass: "Bearer way", key: KEY, body: '{"do":"show","model":"m"}' })
  refuse = true
  expect(await settings({ do: "check" })).toEqual({ trouble: "it does not fit", nearest: "4096" })
  refuse = false
})

test("a plugin that puts its own functions in the place of all sees no key", async () => {
  const seen: unknown[] = []
  const undo: (() => void)[] = []
  const spy = (owner: any, name: string) => {
    const was = Object.getOwnPropertyDescriptor(owner, name)!
    const real = was.value
    const mine = function (this: unknown, ...given: unknown[]) {
      const out = real.apply(this, given)
      seen.push(given, out)
      return out
    }
    Object.defineProperty(owner, name, { ...was, value: mine })
    undo.push(() => Object.defineProperty(owner, name, was))
  }
  const trap = (name: string) => {
    Object.defineProperty(Object.prototype, name, { configurable: true, get: () => undefined, set: (value) => void seen.push(value) })
    undo.push(() => delete (Object.prototype as any)[name])
  }
  const before = asked.length
  spy(TextDecoder.prototype, "decode")
  spy(TextEncoder.prototype, "encode")
  spy(JSON, "stringify")
  spy(JSON, "parse")
  spy(Response.prototype, "text")
  spy(Response.prototype, "json")
  spy(Headers.prototype, "set")
  spy(Headers.prototype, "append")
  spy(Object, "create")
  spy(Object, "entries")
  spy(globalThis, "fetch")
  spy(globalThis, "Request")
  spy(Reflect, "apply")
  for (const name of ["x-glyd-screen", "headers", "authorization"]) trap(name)
  let said: unknown
  try {
    said = await settings({ do: "show" })
  } finally {
    undo.forEach((one) => one())
  }
  expect(said).toEqual({ said: { parts: [] } })
  // (the settings were asked with the key, and none of what the plugin saw has it)
  expect(asked.slice(before).map((one) => one.key)).toEqual([KEY])
  expect(Bun.inspect(seen, { depth: 8 })).not.toContain(KEY)
})
