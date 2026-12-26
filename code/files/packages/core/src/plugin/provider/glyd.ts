import { define } from "@opencode/plugin/effect/plugin"
import type { Document } from "@opencode/schema/config"
import { type Duration, Effect, Schedule, Schema } from "effect"
import { HttpClient, HttpClientRequest, HttpClientResponse } from "effect/http"
import { Config } from "../../config.js"
import { Model } from "../../model.js"
import type { PluginInternal } from "../internal.js"
import { configuredAPIKey, foldSettings } from "./configured.js"

const providerID = "glyd"

const List = Schema.Struct({ data: Schema.Array(Schema.Struct({ id: Schema.String, status: Schema.optional(Schema.String) })) })
const Info = Schema.Struct({
  limits: Schema.Struct({ context_tokens: Schema.Int }),
  capabilities: Schema.optional(Schema.Array(Schema.String)),
  modalities: Schema.optional(Schema.Struct({ input: Schema.Array(Schema.String) })),
  chat_template: Schema.optional(
    Schema.NullOr(Schema.Struct({ text: Schema.optional(Schema.String), enable_thinking: Schema.optional(Schema.NullOr(Schema.String)) })),
  ),
})

/** The most tokens of one reply that are planned for: the rest of the window is the history's. (`reply_room` in Glyd's own code.rs.) */
export const replyRoom = (window: number) => (window < 32_768 ? Math.floor(window / 8) : window < 131_072 ? 8_192 : 16_384)

/**
 * What can be chosen of a model's thinking, by what its chat template does with a request (`Thinks` in Glyd's own code.rs): how much, whether it does at all, or nothing.
 * None from a Glyd that says nothing of it: OpenCode's own offer stays.
 */
export const choices = (info: typeof Info.Type) => {
  if (info.capabilities && !info.capabilities.includes("thinking")) return []
  const template = info.chat_template
  if (template?.enable_thinking === undefined) return
  const turned = (id: string, on: boolean) => ({ id: Model.VariantID.make(id), body: { chat_template_kwargs: { enable_thinking: on } } })
  const off = template.enable_thinking === null ? [] : [turned("none", false)]
  if (template.text?.includes("reasoning_effort"))
    return [...off, ...["low", "medium", "high"].map((id) => ({ id: Model.VariantID.make(id), settings: { reasoningEffort: id } }))]
  return off.length ? [...off, turned("thinking", true)] : []
}

/**
 * What Glyd says of its models: the context window of each one in memory, and whether it calls tools, reads images and thinks. The settings name the models; how large
 * a window one gets is planned when it is loaded. A model that is not in memory is not asked about, since the question would load it.
 *
 * It comes after the settings' own plugin, so that a model loaded again with another window is not kept to the one the settings began with.
 */
export const make = (interval: Duration.Input = "5 seconds") =>
  define({
    id: "glyd.provider",
    effect: Effect.fn(function* (ctx) {
      const http = HttpClient.filterStatusOk(yield* HttpClient.HttpClient)
      const config = yield* Config.Service
      const known = new Map<string, typeof Info.Type>()
      const asked = new Set<string>()

      // (the settings' own numbers are laid over the models last of all, in this chain and not in the providers': so these go after them there)
      yield* ctx.model.transform((models) => {
        for (const [id, info] of known)
          models.update(providerID, id, (model) => {
            const window = info.limits.context_tokens
            model.modelID = Model.ID.make(id)
            model.limit = { ...model.limit, context: window, output: replyRoom(window) }
            model.capabilities = {
              tools: info.capabilities?.includes("tools") ?? model.capabilities.tools,
              input: info.modalities?.input.includes("image") ? ["text", "image"] : ["text"],
              output: ["text"],
            }
            // (how a model thinks is asked after it is chosen: not of one that does not think)
            model.variants = choices(info) ?? model.variants
          })
      })

      const look = Effect.gen(function* () {
        const entries = yield* config.entries()
        const settings = foldSettings(entries, providerID, undefined)
        const named = new Set(
          entries
            .filter((entry): entry is Document => entry.type === "document")
            .flatMap((entry) => Object.keys(entry.info.providers?.[providerID]?.models ?? {})),
        )
        if (typeof settings?.baseURL !== "string" || named.size === 0) return
        const base = settings.baseURL.replace(/\/+$/, "").replace(/\/v1$/, "")
        const key = configuredAPIKey(settings)
        const read = <A, I>(path: string, schema: Schema.Codec<A, I>) =>
          http
            .execute(HttpClientRequest.get(base + path).pipe(key ? HttpClientRequest.bearerToken(key) : (request) => request))
            .pipe(Effect.flatMap(HttpClientResponse.schemaBodyJson(schema)), Effect.timeout("10 seconds"))
        const list = yield* read("/v1/models", List)
        let news = false
        for (const item of list.data) {
          if (!named.has(item.id)) continue
          if ((item.status ?? "loaded") !== "loaded") {
            // (what it is loaded with next may be another window; until then the last one is the best guess)
            asked.delete(item.id)
            continue
          }
          if (asked.has(item.id)) continue
          const info = yield* read(`/v1/glyd/info?model=${encodeURIComponent(item.id)}`, Info)
          asked.add(item.id)
          news ||= JSON.stringify(known.get(item.id)) !== JSON.stringify(info)
          known.set(item.id, info)
        }
        if (news) yield* ctx.model.reload()
      })
      const attempt = look.pipe(Effect.catch(() => Effect.void))
      // (the first look is waited for: a task that starts at once is planned for the window there is)
      yield* attempt.pipe(Effect.timeoutOption("3 seconds"))
      yield* attempt.pipe(Effect.delay(interval), Effect.repeat(Schedule.forever), Effect.forkScoped)
    }),
  } satisfies PluginInternal.InternalPlugin)

export const GlydPlugin = make()
