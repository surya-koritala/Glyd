import { Config } from "@opencode/core/config"
import { ConfigProviderPlugin } from "@opencode/core/config/plugin/provider"
import { Model } from "@opencode/core/model"
import { Plugin } from "@opencode/core/plugin"
import { PluginHost } from "@opencode/core/plugin/host"
import { choices, make, Page, replyRoom, roomTold } from "@opencode/core/plugin/provider/glyd"
import { Provider } from "@opencode/core/provider"
import { Document, Info } from "@opencode/schema/config"
import { describe, expect } from "bun:test"
import { Effect, Layer, Schema } from "effect"
import { testEffect } from "../lib/effect"
import { eventually } from "../lib/eventually"
import { PluginTestLayer } from "./fixture"

const it = testEffect(Layer.merge(PluginTestLayer, Config.testLayer()))
const decode = Schema.decodeUnknownSync(Info)
const glyd = Provider.ID.make("glyd")

/** The settings as `glyd code` gives them: two models of this computer, each with the window that is expected of it. */
const settings = (origin: string) =>
  new Document({
    type: "document",
    info: decode({
      model: "glyd/one:wren",
      providers: {
        glyd: {
          name: "Glyd (this computer)",
          package: "@opencode/ai/providers/openai-compatible",
          settings: { baseURL: `${origin}/v1`, apiKey: "the key" },
          models: Object.fromEntries(
            ["one:wren", "two:wren"].map((name) => [
              name,
              { name, capabilities: { tools: true, input: ["text"], output: ["text"] }, limit: { context: 65_536, output: 16_384 } },
            ]),
          ),
        },
      },
    }),
  })

type Kept = { status?: string; room?: number | null; window: number; images?: boolean; thinks?: boolean; template?: { text: string; enable_thinking: string | null }; more?: object }
const server = Effect.acquireRelease(
  Effect.sync(() => {
    const state = { down: false, asked: [] as string[], models: {} as Record<string, Kept> }
    const http = Bun.serve({
      port: 0,
      fetch: (request) => {
        const url = new URL(request.url)
        if (state.down) return new Response(null, { status: 503 })
        if (request.headers.get("authorization") !== "Bearer the key") return new Response(null, { status: 401 })
        if (url.pathname === "/v1/models")
          return Response.json({ object: "list", data: Object.entries(state.models).map(([id, kept]) => ({ id, status: kept.status, reply_room: kept.room })) })
        const name = url.searchParams.get("model")!
        state.asked.push(name)
        const kept = state.models[name]!
        return Response.json({
          object: "glyd.info",
          limits: { context_tokens: kept.window, max_model_len: kept.window },
          capabilities: ["chat", "tools", ...(kept.thinks ? ["thinking"] : [])],
          modalities: { input: kept.images ? ["text", "image"] : ["text"], output: ["text"] },
          ...(kept.template && { chat_template: kept.template }),
          ...kept.more,
        })
      },
    })
    return { state, http }
  }),
  ({ http }) => Effect.promise(() => http.stop(true)),
)

const begin = Effect.fn(function* (origin: string, told?: ReturnType<typeof roomTold>) {
  const config = yield* Config.Test
  yield* config.setEntries([settings(origin)])
  const host = yield* PluginHost.make(yield* Plugin.Service, "test")
  yield* ConfigProviderPlugin.Plugin.effect(host)
  yield* make("5 millis", told).effect(host)
  const models = yield* Model.Service
  return { page: host.rpc(Page), model: (name: string) => models.get(glyd, Model.ID.make(name)) }
})
const start = (origin: string) => begin(origin).pipe(Effect.map((it) => it.model))

describe("GlydPlugin", () => {
  it.live("a loaded model has the window Glyd gave it, and one that is not in memory is not asked about", () =>
    Effect.gen(function* () {
      const { state, http } = yield* server
      state.models = { "one:wren": { status: "loaded", window: 49_152, images: true }, "two:wren": { status: "unloaded", window: 1 }, other: { status: "unloaded", window: 5 } }
      const model = yield* start(http.url.origin)
      expect(yield* model("one:wren")).toMatchObject({
        limit: { context: 49_152, output: 16_384 },
        capabilities: { tools: true, input: ["text", "image"], output: ["text"] },
      })
      expect(yield* model("two:wren")).toMatchObject({ limit: { context: 65_536 }, capabilities: { input: ["text"] } })
      yield* Effect.promise(() => Bun.sleep(60))
      expect([...new Set(state.asked)]).toEqual(["one:wren"])
      expect(yield* model("other")).toBeUndefined()
    }).pipe(Effect.scoped),
  )

  it.live("a model that came after the start is in the list once it is in memory, where it calls tools", () =>
    Effect.gen(function* () {
      const { state, http } = yield* server
      state.models = { "one:wren": { status: "loaded", window: 49_152 }, plain: { status: "loaded", window: 8_192, more: { capabilities: ["chat"] } } }
      const { model, page } = yield* begin(http.url.origin)
      expect(yield* model("new:8b:linnet")).toBeUndefined()
      state.models["new:8b:linnet"] = { status: "loading", window: 40_960 }
      yield* Effect.promise(() => Bun.sleep(30))
      expect(yield* model("new:8b:linnet")).toBeUndefined()
      state.models["new:8b:linnet"]!.status = "loaded"
      const got = yield* eventually(model("new:8b:linnet"), (item) => item !== undefined)
      expect(got).toMatchObject({ name: "New 8B, good quality", limit: { context: 40_960 }, capabilities: { tools: true } })
      expect(yield* model("plain")).toBeUndefined()
      // out of memory again it stays; a level that the service packed is in its list only while it is loaded, and the next message loads it
      delete state.models["new:8b:linnet"]
      state.models["one:wren"]!.status = "unloaded"
      yield* eventually(page.models({}), (models) => models.every((one) => one.state === "unloaded"))
      expect(yield* model("new:8b:linnet")).toBeDefined()
    }).pipe(Effect.scoped),
  )

  it.live("a model loaded later, or again with another window, has that one", () =>
    Effect.gen(function* () {
      const { state, http } = yield* server
      state.models = { "one:wren": { status: "loaded", window: 49_152 }, "two:wren": { status: "loading", window: 24_576 } }
      const model = yield* start(http.url.origin)
      state.models["two:wren"]!.status = "loaded"
      yield* eventually(model("two:wren"), (item) => item?.limit.context === 24_576)
      expect((yield* model("two:wren"))?.limit.output).toBe(3_072)

      state.down = true
      yield* Effect.promise(() => Bun.sleep(30))
      expect((yield* model("two:wren"))?.limit.context).toBe(24_576)
      state.models["two:wren"] = { status: "unloaded", window: 0 }
      state.down = false
      yield* Effect.promise(() => Bun.sleep(30))
      state.models["two:wren"] = { status: "loaded", window: 131_072 }
      yield* eventually(model("two:wren"), (item) => item?.limit.context === 131_072)
      expect((yield* model("one:wren"))?.limit.context).toBe(49_152)
    }).pipe(Effect.scoped),
  )

  it.live("how much it thinks is only asked of a model that does", () =>
    Effect.gen(function* () {
      const { state, http } = yield* server
      state.models = { "one:wren": { window: 49_152, thinks: true }, "two:wren": { window: 49_152 } }
      const model = yield* start(http.url.origin)
      expect((yield* model("one:wren"))?.variants.map((item) => String(item.id))).toEqual(["low", "medium", "high"])
      expect((yield* model("two:wren"))?.variants).toEqual([])
    }).pipe(Effect.scoped),
  )

  it.live("what can be chosen of a model's thinking is what its template can do", () =>
    Effect.gen(function* () {
      const { state, http } = yield* server
      const kept = (enable_thinking: string | null, text = "") => ({ window: 49_152, thinks: true, template: { text, enable_thinking } })
      state.models = { "one:wren": kept("off"), "two:wren": kept("on", "{{ reasoning_effort }}") }
      const model = yield* start(http.url.origin)
      expect((yield* model("one:wren"))?.variants).toEqual([
        { id: Model.VariantID.make("none"), body: { chat_template_kwargs: { enable_thinking: false } } },
        { id: Model.VariantID.make("thinking"), body: { chat_template_kwargs: { enable_thinking: true } } },
      ])
      expect((yield* model("two:wren"))?.variants.map((item) => String(item.id))).toEqual(["none", "low", "medium", "high"])
      const none = { limits: { context_tokens: 1 }, capabilities: ["thinking"] }
      expect(choices({ ...none, chat_template: { text: "", enable_thinking: null } })).toEqual([])
      expect(choices(none)).toBeUndefined()
    }).pipe(Effect.scoped),
  )

  it.live("a server of one model says nothing of where it is, and no server at all changes nothing", () =>
    Effect.gen(function* () {
      const { state, http } = yield* server
      state.models = { "one:wren": { window: 32_768 } }
      const model = yield* start(http.url.origin)
      expect((yield* model("one:wren"))?.limit.context).toBe(32_768)
    }).pipe(Effect.scoped),
  )

  it.live("without a server the settings' own numbers stay", () =>
    Effect.gen(function* () {
      const model = yield* start("http://127.0.0.1:9")
      expect(yield* model("one:wren")).toMatchObject({ limit: { context: 65_536, output: 16_384 } })
    }).pipe(Effect.scoped),
  )

  it.live("the page is told each model's level, context and memory, and what became of it, without Glyd's address or key", () =>
    Effect.gen(function* () {
      const { state, http } = yield* server
      const GIB = 2 ** 30
      const memory = { gpu: 0, engine_bytes: 9 * GIB, device_total_bytes: 16 * GIB, devices: [{ gpu: 0, engine_bytes: 9 * GIB }, { gpu: null, engine_bytes: 1 }] }
      const one: Kept = { status: "loaded", window: 49_152, more: { state: "ready", level: { effective: "wren" }, memory, load: { host_weights_bytes: 15 * GIB } } }
      state.models = { "one:wren": one, "two:wren": { status: "loading", window: 1 } }
      const { page } = yield* begin(http.url.origin)
      const told = page.models({})
      const ready = { id: "one:wren", here: true, state: "ready" as const, window: 49_152, level: "wren", held: 9 * GIB, cards: 1, card: 16 * GIB, ram: 15 * GIB }
      expect(yield* told).toEqual([ready, { id: "two:wren", here: true, state: "loading" }])
      expect(JSON.stringify(yield* told)).not.toContain("127.0.0.1")
      expect(JSON.stringify(yield* told)).not.toContain("the key")

      one.more = { ...one.more, state: "failed" }
      yield* eventually(told, (models) => models[0]?.state === "stopped")
      delete one.status
      yield* eventually(told, (models) => models[0]?.state === "failed")
      state.models["two:wren"]!.status = "unloaded"
      yield* eventually(told, (models) => models[1]?.state === "unloaded")
      state.down = true
      yield* eventually(told, (models) => models.every((item) => item.state === "silent"))
    }).pipe(Effect.scoped),
  )

  it.live("the room of a reply is what Glyd's own command plans for", () =>
    Effect.sync(() => expect([8_192, 32_767, 32_768, 131_071, 131_072].map((window) => replyRoom(window))).toEqual([1_024, 4_095, 16_384, 16_384, 32_000])),
  )

  it.live("a room that the person chose holds from the next look on, as far as the window has it, and a flag's over what is set", () =>
    Effect.gen(function* () {
      expect([replyRoom(65_536, 4_096), replyRoom(65_536, 60_000), replyRoom(8_192, 8_192), replyRoom(32_768, 30_000)]).toEqual([4_096, 49_536, 4_096, 16_768])
      expect(["4096", "4096!", "", undefined, "x"].map(roomTold)).toEqual([{ tokens: 4_096, flag: false }, { tokens: 4_096, flag: true }, undefined, undefined, undefined])
      for (const [told, first, set, after] of [
        [undefined, 16_384, 20_000, 20_000],
        [{ tokens: 5_000, flag: false }, 5_000, 20_000, 20_000],
        [{ tokens: 5_000, flag: false }, 5_000, null, 16_384],
        [{ tokens: 5_000, flag: true }, 5_000, 20_000, 5_000],
      ] as const) {
        const { state, http } = yield* server
        state.models = { "one:wren": { status: "loaded", window: 65_536 } }
        const { model } = yield* begin(http.url.origin, told)
        yield* eventually(model("one:wren"), (one) => one?.limit.output === first)
        state.models["one:wren"]!.room = set
        yield* Effect.sleep("60 millis")
        yield* eventually(model("one:wren"), (one) => one?.limit.output === after)
      }
    }),
  )
})
