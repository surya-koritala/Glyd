import { Bus } from "@opencode/core/bus"
import { Config } from "@opencode/core/config"
import { Plugin } from "@opencode/core/plugin"
import { PluginHost } from "@opencode/core/plugin/host"
import { createLocalProviderPlugin } from "@opencode/core/plugin/provider/local"
import { Provider } from "@opencode/core/provider"
import { Document, Event, Info } from "@opencode/schema/config"
import { expect } from "bun:test"
import { Effect, Layer, Schema } from "effect"
import { eventually } from "./lib/eventually"
import { testEffect } from "./lib/effect"
import { PluginTestLayer } from "./plugin/fixture"

const it = testEffect(Layer.merge(PluginTestLayer, Config.testLayer()))
const decode = Schema.decodeUnknownSync(Info)

// A program on a provider's usual port (Ollama's is the one that Glyd's background service listens on) is asked nothing until the person's settings name that provider: there,
// each of its models was asked about, and a model that is asked about may be loaded for it.
it.live("a local provider is looked for only where the settings name it", () =>
  Effect.acquireUseRelease(
    Effect.sync(() => {
      const asked: string[] = []
      const server = Bun.serve({ port: 0, hostname: "127.0.0.1", fetch: (request) => (asked.push(new URL(request.url).pathname), Response.json({ models: [{ id: "a" }] })) })
      return { asked, server }
    }),
    ({ asked, server }) =>
      Effect.gen(function* () {
        const usual = createLocalProviderPlugin<{ id: string }>({
          id: "glyd.test.local",
          providerID: "ollama",
          name: "Ollama",
          origin: server.url.origin,
          discover: (client) => client.getJson("/api/tags", Schema.Struct({ models: Schema.Array(Schema.Struct({ id: Schema.String })) })).pipe(Effect.map((said) => said.models)),
          model: (item) => ({ id: item.id }),
        })
        const plugin = yield* Plugin.Service
        const host = yield* PluginHost.make(plugin, "test")
        const providers = yield* Provider.Service
        yield* usual(undefined, "10 millis").effect(host)
        yield* Effect.promise(() => Bun.sleep(100))
        expect(asked).toEqual([])
        const config = yield* Config.Test
        yield* config.setEntries([new Document({ type: "document", info: decode({ providers: { ollama: { name: "Ollama" } } }) })])
        yield* (yield* Bus.Service).publish(Event.Updated, {})
        yield* eventually(providers.get(Provider.ID.make("ollama")), (provider) => provider !== undefined)
        expect(asked).toContain("/api/tags")
      }),
    ({ server }) => Effect.promise(() => server.stop(true)),
  ),
)
