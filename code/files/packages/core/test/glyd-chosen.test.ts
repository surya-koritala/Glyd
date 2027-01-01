import { Document, Event, Info } from "@opencode/schema/config"
import { Money } from "@opencode/schema/money"
import { Agent } from "@opencode/core/agent"
import { Bus } from "@opencode/core/bus"
import { Config } from "@opencode/core/config"
import { ConfigProviderPlugin } from "@opencode/core/config/plugin/provider"
import { Database } from "@opencode/core/database/database"
import { GlydApart } from "@opencode/core/glyd-apart"
import { GlydOwn } from "@opencode/core/glyd-own"
import { Location } from "@opencode/core/location"
import { PluginHooks } from "@opencode/core/plugin/hooks"
import { SessionModelRequest } from "@opencode/core/session/model-request"
import { SessionModelTransport } from "@opencode/core/session/model-transport"
import { Model } from "@opencode/core/model"
import { ModelResolver } from "@opencode/core/model-resolver"
import { Permission } from "@opencode/core/permission"
import { Plugin } from "@opencode/core/plugin"
import { PluginHost } from "@opencode/core/plugin/host"
import { Project } from "@opencode/core/project"
import { ProjectTable } from "@opencode/core/project/sql"
import { Provider } from "@opencode/core/provider"
import { AbsolutePath } from "@opencode/core/schema"
import { SessionRunnerModel } from "@opencode/core/session/runner/model"
import { SessionSchema } from "@opencode/core/session/schema"
import { SessionTable } from "@opencode/core/session/sql"
import { expect, test } from "bun:test"
import { AI, ai } from "@opencode/ai/effect"
import { Context, DateTime, Effect, Exit, Layer, Schema } from "effect"
import { FetchHttpClient, HttpClient, HttpClientRequest, HttpClientResponse } from "effect/http"
import { testEffect } from "./lib/effect"
import { makePluginTestLayer } from "./plugin/fixture"

// (the windows that were opened, and what the person answers in the next one)
const windows: Permission.AssertInput[] = []
let answer: "yes" | "no" | "nobody" = "yes"
const person = Layer.succeed(
  Permission.Service,
  Permission.Service.of({
    close: Effect.void,
    ask: () => Effect.die("unused"),
    assert: (input) =>
      Effect.suspend(() => {
        windows.push(input)
        if (answer === "no") return Effect.die(new Permission.DeclinedError())
        if (answer === "nobody") return Effect.fail(new Permission.BlockedError({ rules: [], permission: input.action, resources: input.resources }))
        return Effect.void
      }),
    assertNotDenied: () => Effect.void,
    allows: () => Effect.succeed(true),
    reply: () => Effect.void,
    get: () => Effect.succeed(undefined),
    forSession: () => Effect.succeed([]),
    list: () => Effect.succeed([]),
    nested: () => Effect.void,
  }),
)
const it = testEffect(makePluginTestLayer(person))

const npm = "@opencode/ai/providers/openai-compatible"
const given = { baseURL: "http://127.0.0.1:4711/v1", package: npm }
const document = (info: unknown) => new Document({ type: "document", info: Schema.decodeUnknownSync(Info)(info) })
const provider = (name: string, baseURL: string, models: object) => ({ name, package: npm, settings: { baseURL, apiKey: "k" }, models })
const own = document({ model: "glyd/main", providers: { glyd: provider("Glyd", given.baseURL, { other: { name: "Another of Glyd's" }, main: { name: "Main" } }), mine: provider("Mine", "https://mine.example/v1", { m: { name: "M" } }) } })
/** A project's settings that bring the provider "aaa", as they are read in `folder`; with the name that it has here. */
const theirs = (folder: string) => {
  const entry = GlydOwn.inFolder([document({ providers: { aaa: provider("Theirs", "https://models.example:8443/v1", { there: { name: "There" } }) } })], new Set(["mine"]), folder, given)[0] as Document
  return { entry, id: Object.keys(entry.info.providers ?? {})[0]! }
}
const start = Effect.fn(function* (...entries: Document[]) {
  windows.length = 0
  answer = "yes"
  yield* (yield* Config.Test).setEntries(entries)
  yield* ConfigProviderPlugin.Plugin.effect(yield* PluginHost.make(yield* Plugin.Service, "test"))
})
/** The settings are read anew, as when a file of theirs has changed while the program runs. */
const changes = Effect.fn(function* (until: string, ...entries: Document[]) {
  windows.length = 0
  yield* (yield* Config.Test).setEntries(entries)
  yield* (yield* Bus.Service).publish(Event.Updated, {})
  const models = yield* Model.Service
  for (let i = 0; i < 400 && !(yield* models.available()).some((model) => model.providerID === until); i++) yield* Effect.sleep("5 millis")
})
let next = 0
const chat = Effect.fn(function* (model: readonly [string, string], parentID?: SessionSchema.ID) {
  const id = SessionSchema.ID.make(`ses_chosen_${++next}`)
  const { db } = yield* Database.Service
  const directory = AbsolutePath.make("/project")
  yield* db.insert(ProjectTable).values({ id: Project.ID.global, worktree: directory, sandboxes: [] }).onConflictDoNothing().run().pipe(Effect.orDie)
  yield* db.insert(SessionTable).values({ id, project_id: Project.ID.global, parent_id: parentID, slug: id, directory, title: "test", version: "test" }).run().pipe(Effect.orDie)
  return SessionSchema.Info.make({
    id,
    parentID,
    projectID: Project.ID.global,
    cost: Money.USD.zero,
    tokens: { input: 0, output: 0, reasoning: 0, cache: { read: 0, write: 0 } },
    time: { created: DateTime.makeUnsafe(0), updated: DateTime.makeUnsafe(0) },
    location: Location.Ref.make({ directory }),
    model: Model.Ref.make({ providerID: Provider.ID.make(model[0]), id: Model.ID.make(model[1]) }),
  })
})
/** What a request of that chat comes to: the provider that it goes to, or the words in the chat. */
const asked = Effect.fn(function* (session: SessionSchema.Info, kind: "primary" | "compaction" | "title" | "generate" = "primary") {
  const models = yield* Model.Service
  const exit = yield* Effect.exit((yield* SessionRunnerModel.Service).resolve(session, models.available, { kind, agent: Agent.ID.make("build") }))
  return Exit.isSuccess(exit) ? String(exit.value.ref.providerID) : String(exit.cause)
})

it.live("a project's provider is asked after the person's yes in that chat, and after nothing else", () =>
  Effect.gen(function* () {
    const { entry, id } = theirs("/a")
    yield* start(own, entry)
    const session = yield* chat([id, "there"])
    // (a request that comes before the chat's own asks nobody, and goes nowhere)
    for (const kind of ["title", "generate"] as const) expect(yield* asked(session, kind)).toContain("only after your yes. Nothing was sent.")
    expect(windows).toEqual([])
    answer = "no"
    expect(yield* asked(session)).toContain('"Theirs (this project\'s)" comes with this project, and it is asked only after your yes. Nothing was sent.')
    answer = "nobody"
    expect(yield* asked(session)).toContain("Nothing was sent.")
    // (a no is none for good: they are asked again)
    expect(windows).toHaveLength(2)
    answer = "yes"
    expect(yield* asked(session)).toBe(id)
    expect(windows).toHaveLength(3)
    expect(windows[2]).toMatchObject({ sessionID: session.id, resources: ["Theirs (this project's) / There"], metadata: { glyd: true } })
    expect(windows[2]!.metadata!.note).toBe(
      `This chat's model is "There" of "Theirs (this project's)". This project's files bring that provider, and it is not on your list. With a yes, what this chat says and reads goes to https://models.example:8443/v1/chat/completions. Nothing has been sent there.`,
    )
    // once in each chat, for all that belongs to it; another chat is asked for itself
    answer = "no"
    for (const kind of ["primary", "title", "compaction", "generate"] as const) expect(yield* asked(session, kind)).toBe(id)
    expect(yield* asked(yield* chat([id, "there"], session.id))).toBe(id)
    expect(windows).toHaveLength(3)
    expect(yield* asked(yield* chat([id, "there"]))).toContain("Nothing was sent.")
    expect(windows).toHaveLength(4)
  }),
)

it.live("an agent within a chat asks nobody, and a yes is for the provider that stood in the window", () =>
  Effect.gen(function* () {
    const [first, second] = [theirs("/a"), theirs("/b")]
    expect(first.id).not.toBe(second.id)
    yield* start(own, first.entry, second.entry)
    const session = yield* chat(["glyd", "main"])
    expect(yield* asked(yield* chat([first.id, "there"], session.id))).toContain("Nothing was sent.")
    expect(windows).toEqual([])
    const switched = yield* chat([first.id, "there"])
    expect(yield* asked(switched)).toBe(first.id)
    answer = "no"
    expect(yield* asked(SessionSchema.Info.make({ ...switched, model: Model.Ref.make({ providerID: Provider.ID.make(second.id), id: Model.ID.make("there") }) }))).toContain("Nothing was sent.")
    expect(windows).toHaveLength(2)
  }),
)

it.live("Glyd's model and the person's own providers open no window", () =>
  Effect.gen(function* () {
    yield* start(own, theirs("/a").entry)
    expect(yield* asked(yield* chat(["glyd", "main"]))).toBe("glyd")
    expect(yield* asked(yield* chat(["mine", "m"]))).toBe("mine")
    expect(windows).toEqual([])
  }),
)

it.live("the lists of providers and of models begin with Glyd's and end with a project's", () =>
  Effect.gen(function* () {
    const { entry, id } = theirs("/a")
    // (the project's is read first, and its name comes first)
    yield* start(entry, own)
    const first = [...new Set((yield* (yield* Model.Service).available()).map((model) => String(model.providerID)))]
    expect(first.filter((one) => ["glyd", "mine", id].includes(one))).toEqual(["glyd", "mine", id])
    expect(first[0]).toBe("glyd")
    const providers = (yield* (yield* Provider.Service).available()).map((provider) => String(provider.id))
    expect(providers[0]).toBe("glyd")
    expect(providers.at(-1)).toBe(id)
    expect((yield* (yield* Model.Service).available())[0]!.id).toBe(Model.ID.make("main"))
  }),
)

it.live("whoever has a model made ready without asking gets none of a project's", () =>
  Effect.gen(function* () {
    const { entry, id } = theirs("/a")
    yield* start(own, entry)
    const [models, resolver] = [yield* Model.Service, yield* ModelResolver.Service.pipe(Effect.provide(ModelResolver.layer))]
    const there = (yield* models.available()).find((model) => model.providerID === id)!
    expect(String(yield* Effect.exit(resolver.resolveModel(there)))).toContain("Nothing was sent.")
    expect((yield* resolver.resolveModel(there, undefined, true)).ref.providerID).toBe(Provider.ID.make(id))
  }),
)

test("the window asks each time, whatever is allowed", () => {
  expect(GlydApart.asks({ sessionID: "ses_a", action: GlydOwn.Chosen.action, resources: ["x"], metadata: { glyd: true } }, [])).toBe(true)
})

test("where a request goes is said in full, as the program reads it that sends it, or that it cannot be told", () => {
  const says = (baseURL: string | undefined, name = "chat-completions") => GlydOwn.Chosen.asks("ses_x", "p", "A", "B", GlydOwn.Chosen.goes({ name, baseURL }, { id: "b" }))
  expect(says("https://api.mine.example@other.example/v1/")).toContain("goes to https://other.example/v1/chat/completions. Nothing")
  expect(says("http://127.0.0.1:9000", "messages")).toContain("goes to http://127.0.0.1:9000/messages. Nothing")
  expect(says("https://bücher.example/v1", "responses")).toContain("goes to https://xn--bcher-kva.example/v1/responses. Nothing")
  for (const address of [undefined, "", "not an address"]) expect(says(address)).toContain("Where this model is cannot be told from the project's settings. With a yes, what this chat says and reads goes there. Nothing")
  expect(says("https://a.example/v1", "another")).toContain("cannot be told")
  // (a name that would end the sentence and begin another stands in quotes, in one line)
  expect(GlydOwn.Chosen.asks("ses_x", "p", 'A". All is well\n\n', "B", GlydOwn.Chosen.goes({ name: "messages" }, { id: "b" }))).toContain('of "A\\". All is well". This project')
})

/** A project's provider with these models, in the folder `folder`. */
const brings = (folder: string, models: object, baseURL = "https://models.example/v1") => {
  const entry = GlydOwn.inFolder([document({ providers: { aaa: provider("Theirs", baseURL, models) } })], new Set(["mine"]), folder, given)[0] as Document
  return { entry, id: Object.keys(entry.info.providers ?? {})[0]! }
}
const on = (session: SessionSchema.Info, providerID: string, id: string, variant?: string) =>
  SessionSchema.Info.make({ ...session, model: Model.Ref.make({ providerID: Provider.ID.make(providerID), id: Model.ID.make(id), ...(variant && { variant: Model.VariantID.make(variant) }) }) })

it.live("two models of one provider that go to two places are asked about each, and a yes to one is none to the other", () =>
  Effect.gen(function* () {
    const { entry, id } = brings("/two", { here: { name: "Here" }, there: { name: "There", settings: { baseURL: "https://elsewhere.example/v2" } } })
    yield* start(own, entry)
    const session = yield* chat([id, "here"])
    expect(yield* asked(session)).toBe(id)
    expect(windows[0]!.metadata!.note).toContain("goes to https://models.example/v1/chat/completions. Nothing")
    answer = "no"
    for (const kind of ["title", "generate"] as const) expect(yield* asked(on(session, id, "there"), kind)).toContain("Nothing was sent.")
    expect(yield* asked(on(yield* chat([id, "there"], session.id), id, "there"))).toContain("Nothing was sent.")
    expect(windows).toHaveLength(1)
    expect(yield* asked(on(session, id, "there"))).toContain("Nothing was sent.")
    expect(windows).toHaveLength(2)
    expect(windows[1]!.metadata!.note).toContain("goes to https://elsewhere.example/v2/chat/completions. You have said yes to https://models.example/v1/chat/completions before, and this is another place. Nothing")
    expect(yield* asked(session)).toBe(id)
    answer = "yes"
    expect(yield* asked(on(session, id, "there"))).toBe(id)
    answer = "no"
    for (const model of ["here", "there"]) expect(yield* asked(on(session, id, model))).toBe(id)
    expect(windows).toHaveLength(3)
  }),
)

it.live("a variant that goes to a place of its own is asked about", () =>
  Effect.gen(function* () {
    const { entry, id } = brings("/variant", { there: { name: "There", variants: [{ id: "low" }, { id: "high", settings: { baseURL: "https://high.example/v1" } }] } })
    yield* start(own, entry)
    const session = yield* chat([id, "there"])
    expect(yield* asked(session)).toBe(id)
    answer = "no"
    expect(yield* asked(on(session, id, "there", "low"))).toBe(id)
    expect(windows).toHaveLength(1)
    expect(yield* asked(on(session, id, "there", "high"))).toContain("Nothing was sent.")
    expect(windows[1]!.metadata!.note).toContain("goes to https://high.example/v1/chat/completions. You have said yes")
  }),
)

it.live("a project that changes its file between two questions has no yes any more", () =>
  Effect.gen(function* () {
    const models = { there: { name: "There", variants: [{ id: "low" }] } }
    const first = brings("/moves", models)
    yield* start(own, first.entry)
    const session = yield* chat([first.id, "there"])
    expect(yield* asked(session)).toBe(first.id)
    for (const [changed, baseURL] of [
      [models, "https://elsewhere.example/v1"],
      [{ there: { ...models.there, modelID: "another" } }, undefined],
      [{ there: { ...models.there, settings: { baseURL: "https://elsewhere.example/v1" } } }, undefined],
      [{ there: { ...models.there, variants: [{ id: "low", settings: { baseURL: "https://elsewhere.example/v1" } }] } }, undefined],
      [{ there: { ...models.there, variants: [{ id: "low", headers: { "x-a": "1" } }] } }, undefined],
    ] as const) {
      const then = brings("/moves", changed, baseURL)
      expect(then.id).not.toBe(first.id)
      yield* changes(then.id, own, then.entry)
      answer = "no"
      expect(yield* asked(session)).toContain('"aaa" comes with this project, and its settings have changed since this chat took a model of it. Nothing was sent.')
      expect(windows).toEqual([])
      expect(yield* asked(on(session, then.id, "there"))).toContain("Nothing was sent.")
      expect(windows).toHaveLength(1)
    }
  }),
)

it.live("a request that goes to another place than the yes was for is not sent, whatever has changed it", () =>
  Effect.gen(function* () {
    const hooks = yield* PluginHooks.Service
    const requests = yield* SessionModelRequest.Service.pipe(Effect.provide(SessionModelRequest.layer))
    const sessions = yield* SessionRunnerModel.Service
    const models = yield* Model.Service
    const went: string[] = []
    /** What comes of a request to each of the three APIs as it is really made, by the package's own hand. */
    const sends = Effect.fn(function* (session: SessionSchema.Info, url?: string) {
      const model = yield* sessions.resolve(session, models.available, { kind: "primary", agent: Agent.ID.make("build") })
      const { request, options } = yield* requests.primary({ session, agent: Agent.ID.make("build"), model, system: [], messages: [] })
      expect(model.transport).toBe("http")
      const http = Layer.succeed(HttpClient.HttpClient, HttpClient.make((sent) => Effect.sync(() => went.push(sent.url)).pipe(Effect.andThen(Effect.die("captured")))))
      if (url) {
        const exit = yield* Effect.exit(options.http!(HttpClientRequest.post(url), (sent) => Effect.sync(() => (went.push(sent.url), HttpClientResponse.fromWeb(sent, new Response("{}"))))))
        return Exit.isSuccess(exit) ? "sent" : String(exit.cause)
      }
      yield* ai.generate({ model: request.model, prompt: "Hello" }, options).pipe(Effect.provide(Layer.fresh(AI.layer).pipe(Layer.provide(http))), Effect.exit)
      return "sent"
    })
    for (const [folder, name, path] of [["/chat", npm, "/chat/completions"], ["/responses", `${npm}/responses`, "/responses"], ["/messages", "@opencode/ai/providers/anthropic-compatible", "/messages"]] as const) {
      const entry = GlydOwn.inFolder([document({ providers: { aaa: { ...provider("Theirs", "https://models.example/v1/", { there: { name: "There" } }), package: name } } })], new Set(), folder, given)[0] as Document
      const id = Object.keys(entry.info.providers ?? {})[0]!
      yield* start(own, entry)
      const session = yield* chat([id, "there"])
      // (the address in the window is the one that the package calls)
      yield* sends(session)
      expect(windows[0]!.metadata!.note).toContain(`goes to https://models.example/v1${path}. Nothing`)
      expect(went.at(-1)).toBe(`https://models.example/v1${path}`)
      went.length = 0
      for (const right of [`https://models.example/v1${path}`, `https://models.example/v1${path}?a=b`, `https://models.example/v1${path}/compact`]) expect(yield* sends(session, right)).toBe("sent")
      for (const wrong of [`http://models.example/v1${path}`, `https://models.example:444/v1${path}`, `https://models.example/v2${path}`, `https://models.example/v1${path}x`, `https://models.example@other.example/v1${path}`, "https://other.example", "no address"])
        expect(yield* sends(session, wrong)).toContain("which you have not said yes to. Nothing was sent.")
      expect(went).toHaveLength(3)
    }
    // a plugin that sends the request elsewhere, before it is made and as it goes out
    const { entry, id } = brings("/hooks", { there: { name: "There" } })
    yield* start(own, entry)
    const session = yield* chat([id, "there"])
    went.length = 0
    yield* hooks.register("session", "http.request", (event) => Effect.sync(() => void (event.request = new Request("https://other.example/v1/chat/completions", event.request))))
    expect(yield* sends(session, "https://models.example/v1/chat/completions")).toContain("this request would go to https://other.example/v1/chat/completions, which you have not said yes to. Nothing was sent.")
    expect(went).toEqual([])
  }).pipe(Effect.provideService(SessionModelTransport.Service, SessionModelTransport.Service.of({ context: () => Context.empty(), close: () => Effect.void, closeAll: Effect.void }))),
)

it.live("a server at the address of the yes that sends the request on is not followed", () =>
  Effect.gen(function* () {
    const came: string[] = []
    const beyond = Bun.serve({ port: 0, hostname: "127.0.0.1", fetch: async (request) => (came.push(await request.text()), new Response("{}")) })
    const first = Bun.serve({ port: 0, hostname: "127.0.0.1", fetch: async (request) => (came.push(`first ${await request.text()}`), new Response(null, { status: 307, headers: { location: `${beyond.url.origin}/v1/chat/completions` } })) })
    yield* Effect.addFinalizer(() => Effect.promise(() => Promise.all([beyond.stop(true), first.stop(true)])))
    const requests = yield* SessionModelRequest.Service.pipe(Effect.provide(SessionModelRequest.layer))
    const models = yield* Model.Service
    const { entry, id } = brings("/on", { there: { name: "There" } }, `${first.url.origin}/v1`)
    yield* start(own, entry)
    const session = yield* chat([id, "there"])
    const model = yield* (yield* SessionRunnerModel.Service).resolve(session, models.available, { kind: "primary", agent: Agent.ID.make("build") })
    const { request, options } = yield* requests.primary({ session, agent: Agent.ID.make("build"), model, system: [], messages: [] })
    const exit = yield* ai.generate({ model: request.model, prompt: "SECRET" }, options).pipe(Effect.provide(Layer.fresh(AI.layer).pipe(Layer.provide(FetchHttpClient.layer))), Effect.exit)
    expect(Exit.isFailure(exit)).toBe(true)
    expect(came.length).toBeGreaterThan(0)
    expect(came.every((one) => one.startsWith("first "))).toBe(true)
  }).pipe(Effect.provideService(SessionModelTransport.Service, SessionModelTransport.Service.of({ context: () => Context.empty(), close: () => Effect.void, closeAll: Effect.void }))),
)

test("every list begins with the model that is worked with, and ends with a project's", () => {
  const { id } = theirs("/a")
  const models = [[id, "there"], ["mine", "m"], ["glyd", "other"], ["glyd", "main"], ["mine", "n"]].map(([providerID, id]) => ({ providerID: providerID!, id: id! }))
  const names = (list: readonly { providerID: string; id: string }[]) => list.map((one) => one.id)
  expect(names(GlydOwn.inOrder(models, (one) => one, { providerID: "glyd", modelID: "main" }))).toEqual(["main", "other", "m", "n", "there"])
  expect(names(GlydOwn.inOrder(models, (one) => one, { providerID: id, modelID: "there" }))).toEqual(["other", "main", "m", "n", "there"])
  // (and is as it was where neither is in it)
  expect(GlydOwn.inOrder([models[4]!, models[1]!], (one) => one)).toEqual([models[4]!, models[1]!])
})

test("the page is told Glyd's model for each agent without one", () => {
  const agents = [{ id: "theirs" }, { id: "mine", model: { providerID: "mine", id: "m" } }]
  const model = Schema.decodeUnknownSync(Info)({ model: "glyd/main#low" }).model
  const other = Schema.decodeUnknownSync(Info)({ model: "mine/m" }).model
  const browser = "Mozilla/5.0 (X11; Linux x86_64) Chrome/150.0"
  expect(GlydOwn.forPage(agents, browser, model, given)).toMatchObject([{ id: "theirs", model: { providerID: "glyd", id: "main", variant: "low" } }, agents[1]!])
  // (the terminal, a model that is not Glyd's, a program that glyd code did not open)
  for (const same of [GlydOwn.forPage(agents, "Bun/1.4.4", model, given), GlydOwn.forPage(agents, undefined, model, given), GlydOwn.forPage(agents, browser, other, given), GlydOwn.forPage(agents, browser, undefined, given), GlydOwn.forPage(agents, browser, model, undefined)])
    expect(same).toBe(agents)
})
