import { define } from "@opencode/plugin/effect/plugin"
import type { Document } from "@opencode/schema/config"
import { GlydName } from "@opencode/util/glyd-name"
import { GlydSpeed } from "@opencode/util/glyd-speed"
import { Rpc } from "@opencode/schema/rpc"
import { type Duration, Effect, Option, Schedule, Schema } from "effect"
import { HttpClient, HttpClientRequest, HttpClientResponse } from "effect/http"
import { Config } from "../../config.js"
import { Model } from "../../model.js"
import type { PluginInternal } from "../internal.js"
import { configuredAPIKey, foldSettings } from "./configured.js"

const providerID = "glyd"

const List = Schema.Struct({ data: Schema.Array(Schema.Struct({ id: Schema.String, status: Schema.optional(Schema.String), reply_room: Schema.optional(Schema.NullOr(Schema.Number)) })) })
const Info = Schema.Struct({
  limits: Schema.Struct({ context_tokens: Schema.Int }),
  capabilities: Schema.optional(Schema.Array(Schema.String)),
  modalities: Schema.optional(Schema.Struct({ input: Schema.Array(Schema.String) })),
  chat_template: Schema.optional(
    Schema.NullOr(Schema.Struct({ text: Schema.optional(Schema.String), enable_thinking: Schema.optional(Schema.NullOr(Schema.String)) })),
  ),
  state: Schema.optional(Schema.String),
  level: Schema.optional(Schema.NullOr(Schema.Struct({ effective: Schema.optional(Schema.NullOr(Schema.String)) }))),
  memory: Schema.optional(
    Schema.NullOr(
      Schema.Struct({
        gpu: Schema.optional(Schema.NullOr(Schema.Number)),
        engine_bytes: Schema.optional(Schema.NullOr(Schema.Number)),
        device_total_bytes: Schema.optional(Schema.NullOr(Schema.Number)),
        devices: Schema.optional(
          Schema.NullOr(Schema.Array(Schema.Struct({ gpu: Schema.optional(Schema.NullOr(Schema.Number)), engine_bytes: Schema.optional(Schema.NullOr(Schema.Number)) }))),
        ),
      }),
    ),
  ),
  load: Schema.optional(Schema.NullOr(Schema.Struct({ host_weights_bytes: Schema.optional(Schema.NullOr(Schema.Number)) }))),
})

/**
 * A model as the page shows it (`plugins/glyd` of the page). "silent": Glyd does not answer; "unloaded": the next message loads it. Where its engine has stopped, the
 * background service loads it again for the next message ("stopped"), and a server of one model ends ("failed").
 */
const Seen = Schema.Struct({
  id: Schema.String,
  state: Schema.Literals(["silent", "unloaded", "loading", "ready", "stopped", "failed"]),
  /** Glyd runs on the computer this server runs on */
  here: Schema.Boolean,
  level: Schema.optional(Schema.String),
  /** the tokens of its context */
  window: Schema.optional(Schema.Number),
  /** bytes the model holds, its context included */
  held: Schema.optional(Schema.Number),
  /** the graphics cards it is on; 0: the computer's own memory */
  cards: Schema.optional(Schema.Number),
  /** the card's whole memory, where it is on one card */
  card: Schema.optional(Schema.Number),
  /** bytes of its weights that the computer's memory holds for the cards */
  ram: Schema.optional(Schema.Number),
})
type Seen = typeof Seen.Type

/** The page asks this server and not Glyd: a browser is given neither Glyd's address nor its key. */
export const Page = Rpc.define({
  id: "glyd",
  methods: {
    models: { input: Schema.toStandardSchemaV1(Schema.Struct({})), output: Schema.toStandardSchemaV1(Schema.Array(Seen)) },
    /** the tokens a second of the answer that `model` writes now, and of the last stretch it wrote (`GlydSpeed`): asked once a second while a conversation is at work */
    speed: {
      input: Schema.toStandardSchemaV1(Schema.Struct({ model: Schema.String })),
      output: Schema.toStandardSchemaV1(Schema.Struct({ now: Schema.optional(Schema.Number), last: Schema.optional(Schema.Number) })),
    },
  },
  events: { changed: { schema: Schema.toStandardSchemaV1(Schema.Struct({ models: Schema.Array(Seen) })) } },
})

/** What `/v1/glyd/status` says of the answer that is being written. */
const Writing = Schema.Struct({
  running: Schema.optional(Schema.Number),
  engine: Schema.optional(Schema.Struct({ state: Schema.optional(Schema.String), made: Schema.optional(Schema.Number) })),
})

/** What stands in the answer of Glyd, a background `service` or a server of one model, about a model that is in memory. (`ask` in the terminal's util/glyd.ts reads the same.) */
export const seen = (id: string, here: boolean, service: boolean, info: typeof Info.Type): Seen => {
  const memory = info.memory ?? {}
  // (the list has a line for each context the engine holds, the ones of no card too)
  const held = new Set((memory.devices ?? []).flatMap((one) => (typeof one.gpu === "number" && one.engine_bytes !== 0 ? [one.gpu] : [])))
  const cards = typeof memory.gpu === "number" ? Math.max(1, held.size) : 0
  return {
    id,
    here,
    state: info.state !== "failed" ? "ready" : service ? "stopped" : "failed",
    window: info.limits.context_tokens,
    ...(info.level?.effective && { level: info.level.effective }),
    ...(memory.engine_bytes && { held: memory.engine_bytes, cards }),
    ...(memory.engine_bytes && cards === 1 && memory.device_total_bytes && { card: memory.device_total_bytes }),
    ...(cards > 0 && info.load?.host_weights_bytes && { ram: info.load.host_weights_bytes }),
  }
}

/** Whether an address is this computer's own. */
const own = (base: string) => {
  const host = URL.canParse(base) ? new URL(base).hostname : ""
  return host === "localhost" || host === "[::1]" || /^127(\.\d{1,3}){3}$/.test(host)
}

/**
 * The most tokens of one reply that are asked for; fewer where the conversation leaves fewer. `chosen`: the person's own number, as far as it leaves the conversation its part.
 * (`room_of` and `reply_room` in Glyd's own code.rs, with the reasons.)
 */
export const replyRoom = (window: number, chosen?: number) =>
  chosen !== undefined
    ? Math.max(1, Math.min(chosen, window < 32_768 ? Math.floor(window / 2) : window - 16_000))
    : window < 32_768
      ? Math.floor(window / 8)
      : window < 131_072
        ? 16_384
        : 32_000

/** The person's number as `glyd code` told it at the start: `N!` by its flag, which goes over what is set while this runs, or `N` out of the settings file. */
export const roomTold = (text: string | undefined) => {
  const said = /^(\d+)(!?)$/.exec(text ?? "")
  return said ? { tokens: Number(said[1]), flag: said[2] === "!" } : undefined
}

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

/** A model in memory is asked about again after this many looks: every quarter of a minute. */
const AGAIN = 2
/** What the model list is made of: news of this alone is news for the list. */
const planned = (info: typeof Info.Type | undefined) => info && JSON.stringify([info.limits, info.capabilities, info.modalities, info.chat_template])

/**
 * What Glyd says of its models: the context window of each one in memory, and whether it calls tools, reads images and thinks. The settings name the models that were on
 * this computer at the start; one that came later (downloaded from the list of models, or by another window) is added once it is in memory and calls tools. How large a
 * window one gets is planned when it is loaded. A model that is not in memory is not asked about, since the question would load it.
 *
 * It comes after the settings' own plugin, so that a model loaded again with another window is not kept to the one the settings began with.
 */
export const make = (interval: Duration.Input = "5 seconds", told = roomTold(process.env.GLYD_CODE_REPLY_ROOM)) =>
  define({
    id: "glyd.provider",
    effect: Effect.fn(function* (ctx) {
      const http = HttpClient.filterStatusOk(yield* HttpClient.HttpClient)
      const config = yield* Config.Service
      const known = new Map<string, typeof Info.Type>()
      /** the room for a reply that the person set for each model, as the background service says it now */
      const rooms = new Map<string, number | undefined>()
      /** each model's name in plain words, with what its level is to a person */
      let names = new Map<string, string>()
      /** the models that the settings do not name */
      const later = new Set<string>()
      /** how many looks ago each model that is in memory was asked about */
      const asked = new Map<string, number>()
      let shown: Seen[] = []
      const meters = new Map<string, GlydSpeed.Meter>()
      const read = <A, I>(server: { base: string; key: string | undefined }, path: string, schema: Schema.Codec<A, I>, most: Duration.Input = "10 seconds") =>
        http
          .execute(HttpClientRequest.get(server.base + path).pipe(server.key ? HttpClientRequest.bearerToken(server.key) : (request) => request))
          .pipe(Effect.flatMap(HttpClientResponse.schemaBodyJson(schema)), Effect.timeout(most))
      let server: { base: string; key: string | undefined } | undefined
      const speed = ({ model }: { model: string }) =>
        Effect.gen(function* () {
          if (!server || !known.has(model)) return {}
          const said = yield* read(server, `/v1/glyd/status?model=${encodeURIComponent(model)}&autoload=false`, Writing, "2 seconds").pipe(Effect.option)
          const meter = meters.get(model) ?? new GlydSpeed.Meter()
          meters.set(model, meter)
          const now = meter.take(GlydSpeed.made(Option.getOrUndefined(said)), performance.now())
          return { ...(now !== undefined && { now }), ...(meter.last !== undefined && { last: meter.last }) }
        })
      const page = yield* ctx.rpc.register(Page, { models: () => Effect.sync(() => shown), speed }).pipe(Effect.orDie)
      const show = (models: Seen[]) =>
        Effect.suspend(() => {
          if (JSON.stringify(models) === JSON.stringify(shown)) return Effect.void
          shown = models
          return page.events.emit("changed", { models }).pipe(Effect.catchCause((cause) => Effect.logWarning("the page was not told of a model", { cause })))
        })

      // (the settings' own numbers are laid over the models last of all, in this chain and not in the providers': so these go after them there)
      yield* ctx.model.transform((models) => {
        for (const [id, name] of names) models.update(providerID, id, (model) => void (model.name = name))
        for (const [id, info] of known)
          models.update(providerID, id, (model) => {
            const window = info.limits.context_tokens
            model.modelID = Model.ID.make(id)
            model.limit = { ...model.limit, context: window, output: replyRoom(window, rooms.get(id)) }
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
        const to = (server = { base, key })
        const here = own(base)
        const silent = [...named].map((id): Seen => ({ id, here, state: "silent" }))
        const list = yield* read(to, "/v1/models", List).pipe(Effect.tapError(() => show(silent)))
        // (the background service lists a level that it packed itself only while that is in memory)
        const service = list.data.some((item) => item.status !== undefined)
        const now = new Map(silent.map((one): [string, Seen] => [one.id, service ? { ...one, state: "unloaded" } : one]))
        let news = false
        for (const item of list.data) {
          const loaded = (item.status ?? "loaded") === "loaded"
          if (!named.has(item.id) && !later.has(item.id) && !(loaded && service)) continue
          // (a server of one model says nothing of it: what the settings file had at the start holds)
          const room = told && (told.flag || item.reply_room === undefined) ? told.tokens : (item.reply_room ?? undefined)
          news ||= known.has(item.id) && rooms.get(item.id) !== room
          rooms.set(item.id, room)
          if (!loaded) {
            // (what it is loaded with next may be another window; until then the last one is the best guess)
            asked.delete(item.id)
            now.set(item.id, { id: item.id, here, state: item.status === "loading" ? "loading" : "unloaded" })
            continue
          }
          // (its window stays while it is loaded; the memory it holds may move, and its engine may stop)
          const ago = asked.get(item.id)
          if (ago === undefined || ago >= AGAIN) {
            const info = yield* read(to, `/v1/glyd/info?model=${encodeURIComponent(item.id)}`, Info)
            asked.set(item.id, 0)
            if (!named.has(item.id) && !later.has(item.id)) {
              if (!info.capabilities?.includes("tools")) continue
              later.add(item.id)
            }
            news ||= planned(known.get(item.id)) !== planned(info)
            known.set(item.id, info)
          } else asked.set(item.id, ago + 1)
          if (!known.has(item.id)) continue
          now.set(item.id, seen(item.id, here, item.status !== undefined, known.get(item.id)!))
        }
        const plain = GlydName.plainly([...named, ...later].map((id) => ({ id, level: known.get(id)?.level?.effective })))
        news ||= JSON.stringify([...plain]) !== JSON.stringify([...names])
        names = plain
        yield* show([...now.values()])
        if (news) yield* ctx.model.reload()
      })
      const attempt = look.pipe(Effect.catch(() => Effect.void))
      // (the first look is waited for: a task that starts at once is planned for the window there is)
      yield* attempt.pipe(Effect.timeoutOption("3 seconds"))
      yield* attempt.pipe(Effect.delay(interval), Effect.repeat(Schedule.forever), Effect.forkScoped)
    }),
  } satisfies PluginInternal.InternalPlugin)

export const GlydPlugin = make()
