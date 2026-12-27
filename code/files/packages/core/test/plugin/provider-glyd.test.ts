import { Config } from "@opencode/core/config"
import { ConfigProviderPlugin } from "@opencode/core/config/plugin/provider"
import { Model } from "@opencode/core/model"
import { Plugin } from "@opencode/core/plugin"
import { PluginHost } from "@opencode/core/plugin/host"
import { choices, make, replyRoom } from "@opencode/core/plugin/provider/glyd"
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
              { name, capabilities: { tools: true, input: ["text"], output: ["text"] }, limit: { context: 65_536, output: 8_192 } },
            ]),
          ),
        },
      },
    }),
  })

type Kept = { status?: string; window: number; images?: boolean; thinks?: boolean; template?: { text: string; enable_thinking: string | null } }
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
          return Response.json({ object: "list", data: Object.entries(state.models).map(([id, kept]) => ({ id, status: kept.status })) })
        const name = url.searchParams.get("model")!
        state.asked.push(name)
        const kept = state.models[name]!
        return Response.json({
          object: "glyd.info",
          limits: { context_tokens: kept.window, max_model_len: kept.window },
          capabilities: ["chat", "tools", ...(kept.thinks ? ["thinking"] : [])],
          modalities: { input: kept.images ? ["text", "image"] : ["text"], output: ["text"] },
          ...(kept.template && { chat_template: kept.template }),
        })
      },
    })
    return { state, http }
  }),
  ({ http }) => Effect.promise(() => http.stop(true)),
)

const start = Effect.fn(function* (origin: string) {
  const config = yield* Config.Test
  yield* config.setEntries([settings(origin)])
  const host = yield* PluginHost.make(yield* Plugin.Service, "test")
  yield* ConfigProviderPlugin.Plugin.effect(host)
  yield* make("5 millis").effect(host)
  const models = yield* Model.Service
  return (name: string) => models.get(glyd, Model.ID.make(name))
})

describe("GlydPlugin", () => {
  it.live("a loaded model has the window Glyd gave it, and one that is not in memory is not asked about", () =>
    Effect.gen(function* () {
      const { state, http } = yield* server
      state.models = { "one:wren": { status: "loaded", window: 49_152, images: true }, "two:wren": { status: "unloaded", window: 1 }, other: { status: "loaded", window: 5 } }
      const model = yield* start(http.url.origin)
      expect(yield* model("one:wren")).toMatchObject({
        limit: { context: 49_152, output: 8_192 },
        capabilities: { tools: true, input: ["text", "image"], output: ["text"] },
      })
      expect(yield* model("two:wren")).toMatchObject({ limit: { context: 65_536 }, capabilities: { input: ["text"] } })
      yield* Effect.promise(() => Bun.sleep(60))
      expect(state.asked).toEqual(["one:wren"])
      expect(yield* model("other")).toBeUndefined()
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
      expect(yield* model("one:wren")).toMatchObject({ limit: { context: 65_536, output: 8_192 } })
    }).pipe(Effect.scoped),
  )

  it.live("the room of a reply is what Glyd's own command plans for", () =>
    Effect.sync(() => expect([8_192, 32_767, 32_768, 131_071, 131_072].map(replyRoom)).toEqual([1_024, 4_095, 8_192, 8_192, 16_384])),
  )
})
