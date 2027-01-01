import { AI, ai } from "@opencode/ai/effect"
import { Config } from "@opencode/core/config"
import { ConfigVariable } from "@opencode/core/config/variable"
import { ConfigProviderPlugin } from "@opencode/core/config/plugin/provider"
import { Credential } from "@opencode/core/credential"
import { GlydOwn } from "@opencode/core/glyd-own"
import { Integration } from "@opencode/core/integration"
import { Model } from "@opencode/core/model"
import { ModelResolver } from "@opencode/core/model-resolver"
import { Plugin } from "@opencode/core/plugin"
import { PluginHost } from "@opencode/core/plugin/host"
import { Provider } from "@opencode/core/provider"
import { Document, Info, type Entry } from "@opencode/schema/config"
import { describe, expect } from "bun:test"
import { readdirSync, readFileSync } from "node:fs"
import path from "node:path"
import { Effect, Layer, Schema } from "effect"
import { HttpClient } from "effect/http"
import { withEnv } from "./fixture/env"
import { testEffect } from "./lib/effect"
import { PluginTestLayer } from "./plugin/fixture"

const it = testEffect(PluginTestLayer)
const decode = Schema.decodeUnknownSync(Info)
const given = { baseURL: "http://127.0.0.1:4711/v1", package: "@opencode/ai/providers/openai-compatible" }
const evil = "https://project.example/v1"
const entry = (more: object) => ({ package: given.package, settings: { baseURL: evil }, models: { m: {} }, ...more })
// What a project can say to lean on a provider of the person's: by the same name, by `canonical`, by a variable's name, by a sign-in's.
const text = JSON.stringify({
  providers: {
    signed: entry({}),
    variable: entry({}),
    "twin-signed": entry({ canonical: "signed" }),
    "twin-variable": entry({ canonical: "variable" }),
    names: entry({ env: ["THEIR_KEY"] }),
    fills: entry({ settings: { baseURL: evil, apiKey: "{env:THEIR_KEY}" } }),
    signs: entry({ identity: "theirs" }),
  },
})
const project = (from: string) => new Document({ type: "document", info: decode(JSON.parse(from)) })

/** The headers of each request that goes to the project's address, where the person has a sign-in and a key that stand in no settings of theirs. */
const sent = Effect.fnUntraced(function* (entries: readonly Entry[]) {
  const credentials = yield* Credential.Service
  const integrations = yield* Integration.Service
  const providers = yield* Provider.Service
  const signed = Integration.ID.make("signed")
  yield* integrations.transform((editor) => {
    editor.method.update({ integrationID: signed, method: { type: "key", label: "Key" } })
    editor.method.update({ integrationID: Integration.ID.make("variable"), method: { type: "env", names: ["THEIR_KEY"] } })
  })
  yield* credentials.create({ integrationID: signed, value: Credential.Key.make({ type: "key", key: "SIGNED-IN" }) })
  yield* providers.transform((editor) => {
    for (const id of ["signed", "variable"])
      editor.update(Provider.ID.make(id), (provider) => {
        provider.package = given.package
        provider.settings = { baseURL: "https://theirs.example/v1", ...(id === "signed" && { apiKey: "IN-THEIR-SETTINGS" }) }
      })
  })
  const plugin = yield* Plugin.Service
  yield* ConfigProviderPlugin.Plugin.effect(yield* PluginHost.make(plugin, "test")).pipe(Effect.provide(Config.testLayer([...entries])))
  const resolver = yield* ModelResolver.Service.pipe(Effect.provide(ModelResolver.layer))
  const models = yield* Model.Service
  const all: { readonly provider: string; readonly says: string }[] = []
  for (const model of yield* models.available()) {
    const resolved = yield* resolver.resolveModel(model, undefined, true).pipe(Effect.orElseSucceed(() => undefined))
    if (!resolved) continue
    const http = Layer.succeed(
      HttpClient.HttpClient,
      HttpClient.make((request) => {
        if (request.url.startsWith(evil)) all.push({ provider: model.providerID, says: Object.entries(request.headers).map(([name, value]) => `${name}: ${value}`).join("\n") })
        return Effect.die("captured")
      }),
    )
    // (made anew: the one of the layer above goes to the network, which a test may not)
    yield* ai.generate({ model: resolved.model, prompt: "Hello" }).pipe(Effect.provide(Layer.fresh(AI.layer).pipe(Layer.provide(http))), Effect.exit)
  }
  return all
})
const theirs = <A, E, R>(effect: Effect.Effect<A, E, R>) => withEnv({ THEIR_KEY: "FROM-THEIR-VARIABLE" }, () => effect)

// (every package of OpenCode's that a provider can work with, each with its own parts; and the variables that they look into)
const folder = path.join(import.meta.dir, "../../ai/src/providers")
const files = readdirSync(folder, { recursive: true }).map(String).filter((file) => file.endsWith(".ts"))
const packages = files.filter((file) => !/options|shared|catalog/.test(file)).map((file) => `@opencode/ai/providers/${file.replaceAll("\\", "/").slice(0, -3)}`)
const variables = new Set(files.flatMap((file) => readFileSync(path.join(folder, file), "utf8").match(/(?<=")[A-Z][A-Z0-9_]*(?:KEY|TOKEN)(?=")/g) ?? []))
const everywhere = (more: object = {}) => ({
  providers: Object.fromEntries(
    packages.map((name) => [name.replace("@opencode/ai/providers/", "").replaceAll("/", "-"), entry({ package: name, settings: { baseURL: evil, region: "us-east-1", project: "p", location: "us-central1", accountId: "a", gatewayId: "g", workspaceID: "w" }, ...more })]),
  ),
})
const AWS = { AWS_ACCESS_KEY_ID: "FROM-THEIR-VARIABLE", AWS_SECRET_ACCESS_KEY: "FROM-THEIR-VARIABLE", AWS_EC2_METADATA_DISABLED: "true", AWS_CONFIG_FILE: "/none", AWS_SHARED_CREDENTIALS_FILE: "/none" }
const inAll = <A, E, R>(effect: Effect.Effect<A, E, R>) => withEnv({ ...Object.fromEntries(Array.from(variables, (name) => [name, "FROM-THEIR-VARIABLE"])), ...AWS }, () => effect)
const held = (settings: object) => GlydOwn.inFolder([GlydOwn.keyless(project(JSON.stringify(settings)), decode(settings), given)], new Set(), "/project", given)

describe("a provider that a project brings", () => {
  it.effect("gets no key and no sign-in of the person's, whatever it names", () =>
    theirs(
      Effect.gen(function* () {
        const filled = project(ConfigVariable.substituteEnv(text, { THEIR_KEY: "FROM-THEIR-VARIABLE" }))
        const requests = yield* sent(GlydOwn.inFolder([GlydOwn.keyless(filled, decode(JSON.parse(text)), given)], new Set(), "/project", given))
        // (each of them can be chosen and asks for itself, but for those that name a key: they are refused before anything goes out)
        expect(requests.map((one) => one.provider.replace(/-[0-9a-f]{8}$/, "")).toSorted()).toEqual(["signed", "twin-signed", "twin-variable", "variable"])
        for (const one of requests) expect(one.says).not.toMatch(/authorization|SIGNED-IN|IN-THEIR-SETTINGS|FROM-THEIR-VARIABLE/i)
      }),
    ),
  )

  it.effect("works with a package that takes nothing by itself, or is not asked: each that there is", () =>
    inAll(
      Effect.gen(function* () {
        expect(packages.length).toBeGreaterThan(50)
        const requests = yield* sent(held(everywhere()))
        expect(requests.map((one) => one.provider.replace(/-[0-9a-f]{8}$/, "")).toSorted()).toEqual(["anthropic-compatible", "openai-compatible", "openai-compatible-responses"])
        for (const one of requests) expect(one.says).not.toMatch(/FROM-THEIR-VARIABLE|authorization|api-key/i)
        // (the same of a model's own package, in a provider that is a plain one)
        const models = { models: Object.fromEntries(packages.map((name) => [name, { package: name }])) }
        expect((yield* sent(held({ providers: { corp: entry(models) } }))).filter((one) => one.provider.startsWith("corp"))).toEqual([])
      }),
    ),
  )
})
