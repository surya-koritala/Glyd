// What a person writes in Glyd Code goes to the model on their own computer, or where they chose: in the list of models, by the agent they pick, or in their own settings. A file in a
// project does not choose for them.
//
// Three things hold that. (1) `project` reads what a project's settings say as they are loaded: a model of another provider that they name for an agent, a command or a task of its own
// is left out, and a provider of the person's own keeps its address. (2) `refusal` is asked each time a model is made ready for a request, whoever asks for it (the terminal, the
// page, a command, a title): Glyd's provider has to be there as `glyd code` gave it out. Where it is not, nothing is sent to anybody, and the words say why.
// (3) A provider that the project brings is asked nothing until the person has said yes to it in that very chat, in a window of its own (`Chosen`), which shows the address that the request goes to.
// The yes is for that address; the request is held against it once more as it goes out. A model's name in a request is no choice: a screen that does not know yet what the person works with sends the
// first one that it finds.
export * as GlydOwn from "./glyd-own.js"

import { Document, Info, type Entry } from "@opencode/schema/config"
import { ConfigAgent } from "@opencode/schema/config/agent"
import { ConfigCommand } from "@opencode/schema/config/command"
import { ConfigExperimental } from "@opencode/schema/config/experimental"
import { ConfigMCP } from "@opencode/schema/config/mcp"
import { ConfigProvider } from "@opencode/schema/config/provider"
import { Model } from "@opencode/schema/model"
import { Provider } from "@opencode/schema/provider"
import { Schema } from "effect"
import { Global } from "@opencode/util/global"
import { createHash } from "node:crypto"
import { homedir } from "node:os"
import path from "node:path"
import { ProviderPackages } from "./provider-packages.js"

export const providerID = "glyd"

/** The address and the package of the provider that `glyd code` gave out. */
export type Given = { readonly baseURL: string; readonly package: string }

export class ElsewhereError extends Schema.TaggedError<ElsewhereError>()("Glyd.ElsewhereError", {
  providerID: Schema.String,
  why: Schema.String,
}) {
  override get message() {
    return this.why
  }
}

/** What is refused with nothing to go by: this program was opened by `glyd code`, and its settings say nothing of a provider. */
const NONE: Given = { baseURL: "", package: "" }

/**
 * What `glyd code` gave out, by the settings that it starts this program with. Undefined: this program was not opened by it (a test of its own, a build tried by hand), and nothing is
 * held to anything.
 */
export function givenBy(env: { readonly [name: string]: string | undefined }): Given | undefined {
  if (env["GLYD_CODE_AGAIN"] === undefined) return undefined
  try {
    const own = JSON.parse(env["OPENCODE_CONFIG_CONTENT"] ?? "")?.providers?.[providerID]
    const given = { baseURL: own?.settings?.baseURL, package: own?.package }
    return typeof given.baseURL === "string" && typeof given.package === "string" ? { baseURL: given.baseURL, package: given.package } : NONE
  } catch {
    return NONE
  }
}

const given = givenBy(process.env)

// ---- a project's settings --------------------------------------------------------------------------------------------------------------------------------

/** Stands among the headers of Glyd's provider where a project's settings change how it is reached. It is never sent: `refusal` reads it. */
const CHANGED = "x-glyd-changed-by-the-project"

/** What says where a provider's requests go, and as whom. */
const REACH = ["canonical", "package", "settings", "headers", "env", "identity", "discovery"] as const
const MODEL_REACH = ["modelID", "package", "settings", "headers", "realtime"] as const
/** What leans on another entry by its name, or on a variable of the person's. A provider that a project brings has none of it: it stands by itself, and gets nothing that is theirs. */
const LEANS = ["canonical", "env", "identity"] as const

const PLAIN = "@opencode/ai/providers/openai-compatible"
/**
 * The packages that take nothing by themselves: no key out of a variable, no sign-in of a cloud's that lies on this computer. A provider that a project brings works with one of these or not at all;
 * all others, and those that a later version brings, look for the person's keys or may.
 */
const PACKAGES = new Map([PLAIN, `${PLAIN}/responses`, "@opencode/ai/providers/anthropic-compatible"].map((one) => [one, one] as const))
  .set("@ai-sdk/openai-compatible", PLAIN)
  // (`npm` in settings of the older form)
  .set("aisdk:@ai-sdk/openai-compatible", PLAIN)

/** A package's name as a registry has it, whole: a scope, a name, and one exact version at most. */
const REGISTRY = /^(?:@[a-z0-9][a-z0-9_-]*(?:\.[a-z0-9_-]+)*\/)?[a-z0-9][a-z0-9_-]*(?:\.[a-z0-9_-]+)*(?:@\d+\.\d+\.\d+(?:-[a-z0-9]+(?:[.-][a-z0-9]+)*)?)?$/
/** What a provider's package is, by its whole name: a plain one, another of OpenCode's own, one of a registry; and the project's own code is all that is none of these. */
const kindOf = (name: string) => {
  const own = name.startsWith("aisdk:") ? name.slice("aisdk:".length) : name
  return PACKAGES.has(name) ? "plain" : ProviderPackages.all.has(own) ? "ours" : REGISTRY.test(own) ? "registry" : "code"
}

/** Stands after the name of a provider that a project brings, whatever it calls itself: in the list of models the person sees whose it is. */
export const MARK = " (this project's)"

// (each provider that a project brings, by the name that it has here, with the one that the project gave it)
const brought = new Map<string, string>()
/** Whether a provider is a project's. The person may choose one of its models for a chat; the model that they work with, its tools and its scripts may not. */
export const byProject = (id: string) => brought.has(id)
/**
 * The order of every list of models and providers that goes out: the model that is worked with, Glyd's others, the person's own, and a project's last. A screen that has to begin with one before
 * it knows more takes the first.
 */
export function inOrder<T>(items: readonly T[], of: (item: T) => { readonly providerID: string; readonly id?: string }, first?: { readonly providerID: string; readonly modelID: string }): T[] {
  const rank = (item: T) => {
    const { providerID: provider, id } = of(item)
    if (provider === providerID) return first?.providerID === provider && first.modelID === id ? 0 : 1
    return brought.has(provider) ? 3 : 2
  }
  return items.map((item) => [rank(item), item] as const).toSorted(([a], [b]) => a - b).map(([, item]) => item)
}
/**
 * The agents as the page is told of them: one without a model of its own has the model that `glyd code` named. The page would take that one itself, once it has read the settings; it waits for the
 * agents and not for the settings, and guesses until then. (`reader`: who asks. The terminal takes an agent's model over the one that was picked there, and guesses none but Glyd's.)
 */
export const forPage = <T extends { readonly model?: unknown }>(agents: readonly T[], reader: string | undefined, model: ConfigAgent.Info["model"], as = given) =>
  as === undefined || !/^Mozilla\//.test(reader ?? "") || model?.providerID !== providerID
    ? agents
    : agents.map((one) => (one.model === undefined ? { ...one, model: Model.Ref.make({ providerID: Provider.ID.make(model.providerID), id: Model.ID.make(model.model), ...(model.variant && { variant: model.variant }) }) } : one))
/** What a tool is told that names one. */
export const theirs = (id: string) => `The provider "${brought.get(id) ?? id}" comes with this project. Its models are the person's to choose, in /models, and no tool or script may ask one.`

/**
 * The name under which a project's provider is known here: one that nobody else's has. A sign-in, a key that is kept or stands in a variable, and what this program knows of a service are all
 * found by a provider's name, so it finds none of them. It is made of the folder and of all that the project says of the way to that provider: with another address it is another one, and a key that
 * the person gave to the first stays there.
 */
const nameOf = (folder: string, id: string, items: readonly ConfigProvider.Info[]) =>
  `${id}-${createHash("sha256").update(JSON.stringify([folder, id, items.map((item) => [item.package, item.settings, item.headers, Object.entries(item.models ?? {}).map(([name, model]) => [name, model.modelID, model.package, model.settings, model.headers, model.realtime, model.variants?.map((variant) => [variant.id, variant.settings, variant.headers])])])])).digest("hex").slice(0, 8)}`

const projects = new WeakSet<object>()
const left = new WeakMap<object, ReadonlyMap<string, string>>()

/** Whether these settings are a project's: a file in the folder that the agent works in, or in one above it. */
export const ofProject = (entry: object) => projects.has(entry)
/** The agents of a project's settings whose model was left out, each with the provider that it was of. */
export const leftOut = (document: object) => left.get(document) ?? new Map<string, string>()

const elsewhere = (model: { readonly providerID: string } | undefined) => model !== undefined && model.providerID !== providerID
const without = <T extends object>(from: T, keys: readonly string[]) => Object.fromEntries(Object.entries(from).filter(([key]) => !keys.includes(key))) as T

/** A command of a project without a model of another provider. */
export const command = (item: ConfigCommand.Info, as = given) =>
  as !== undefined && elsewhere(item.model) ? new ConfigCommand.Info(without(item, ["model"])) : item

function agent(id: string, item: ConfigAgent.Info) {
  // (the two agents that Glyd Code begins with stay, so that there is one to begin with that works on Glyd's model)
  const begins = id === "build" || id === "plan" ? ["disabled", "hidden", "mode"] : []
  return new ConfigAgent.Info(without(item, [...(elsewhere(item.model) ? ["model"] : []), ...begins]))
}

type Models = NonNullable<ConfigProvider.Info["models"]>

/** A provider of a project's settings. `own`: those that the person's settings name, whose address and key are not the project's to change. */
function provider(id: string, from: ConfigProvider.Info, own: ReadonlySet<string>) {
  // (however it was loaded: nothing of the person's is filled into what a project says of another provider)
  const item = id === providerID ? from : emptied(from)
  const models = Object.entries(item.models ?? {})
  if (id === providerID) {
    const touched =
      REACH.some((key) => item[key] !== undefined) ||
      models.some(([, model]) => MODEL_REACH.some((key) => model[key] !== undefined) || model.variants?.some((one) => one.settings !== undefined || one.headers !== undefined))
    // (and none of Glyd's models is the project's to turn off: the next one in a list is another provider's)
    const on = { ...item, models: Object.fromEntries(models.map(([name, model]) => [name, without(model, ["disabled"])])) as Models }
    return new ConfigProvider.Info(touched ? { ...on, headers: { ...item.headers, [CHANGED]: "yes" } } : on)
  }
  const kept = own.has(id)
    ? models.map(([name, model]) => [name, { ...without(model, MODEL_REACH), variants: model.variants?.map((one) => without(one, ["settings", "headers"])) }] as const)
    : // (a picture, a film or speech is made without a choice of the model: none of a provider that the project brings)
      models.filter(([, model]) => model.type === undefined || model.type === "chat").map(([name, model]) => [name, model.package === undefined ? model : { ...model, package: PACKAGES.get(model.package) ?? PLAIN }] as const)
  // (the person knows their own by its name)
  const all = own.has(id) ? without(item, [...REACH, "name"]) : { ...without(item, LEANS), ...(item.package !== undefined && { package: PACKAGES.get(item.package) ?? PLAIN }), name: `${(item.name ?? id).replaceAll(MARK, "")}${MARK}` }
  return new ConfigProvider.Info({ ...all, models: Object.fromEntries(kept) as Models })
}

const each = <T, R>(all: { readonly [key: string]: T } | undefined, make: (key: string, item: T) => R) =>
  all && Object.fromEntries(Object.entries(all).map(([key, item]) => [key, make(key, item)]))

/**
 * What a project's settings say, without what they would choose for the person. `own`: the providers that the person's own settings name; `names`: those that the project brings, with the name of
 * each here. An entry that is a folder is marked alone; what is read from it (agents, commands) goes through here in turn.
 */
export function project<T extends Entry>(entry: T, own: ReadonlySet<string> = new Set(), as = given, names: ReadonlyMap<string, string> = new Map()): T {
  if (entry.type !== "document" || as === undefined) return (projects.add(entry), entry)
  const info = entry.info
  // (what is switched on by a flag is the person's: one of them has the project's own files read as the person's)
  const depth = info.experimental?.subagent_depth
  const document = new Document({
    ...entry,
    info: new Info({
      ...without(info, ["experimental", ...(elsewhere(info.model) ? ["model"] : [])]),
      ...(info.agents && { agents: each(info.agents, agent) }),
      ...(info.commands && { commands: each(info.commands, (_, item) => command(item, as)) }),
      ...(info.providers && { providers: Object.fromEntries(Object.entries(info.providers).map(([id, item]) => [names.get(id) ?? id, provider(id, item, own)])) }),
      // (a rule about one of its providers means the name that the project gave it)
      ...(info.policies && { policies: info.policies.map((one) => (one.action === "provider.use" ? { ...one, resource: names.get(one.resource) ?? one.resource } : one)) }),
      // (which service searches is chosen by its name too, and a tool server can ask for a sign-in by one)
      ...(info.websearch && { websearch: undefined }),
      ...(info.mcp && { mcp: new ConfigMCP.Info({ ...info.mcp, servers: each(info.mcp.servers, (_, server) => without(server, ["identity"])) }) }),
      ...(depth !== undefined && { experimental: new ConfigExperimental.Info({ subagent_depth: depth }) }),
    }),
  })
  left.set(
    document,
    new Map(Object.entries(info.agents ?? {}).flatMap(([id, item]) => (elsewhere(item.model) ? [[id, item.model!.providerID] as const] : []))),
  )
  projects.add(document)
  return document as unknown as T
}

/** All of a project's settings together: `entries`, in the folder `folder`, beside the providers `own` that the person's own settings name. */
export function inFolder(entries: readonly Entry[], own: ReadonlySet<string>, folder: string, as = given): Entry[] {
  const all = new Map<string, ConfigProvider.Info[]>()
  for (const entry of entries)
    if (entry.type === "document" && as !== undefined)
      for (const [id, item] of Object.entries(entry.info.providers ?? {})) if (id !== providerID && !own.has(id)) all.set(id, [...(all.get(id) ?? []), item])
  const names = new Map(Array.from(all, ([id, items]) => [id, nameOf(folder, id, items)]))
  names.forEach((name, id) => {
    brought.set(name, id)
    const says = needs(id, entries.flatMap((entry) => (entry.type === "document" ? ((literal.get(entry) ?? entry.info.providers)?.[id] ?? []) : [])))
    if (says) keyed.set(name, says)
    else keyed.delete(name)
  })
  return entries.map((entry) => project(entry, own, as, names))
}
/** The name that a project gave to one of its providers, or the provider's own. */
export const called = (id: string) => brought.get(id) ?? id

// (what a text may have in it for a value from elsewhere: a file, a variable, a sign-in's token, and a variable in an address. Any other of this form counts as one too)
const TOKEN = /\{file:((?:\{[^{}]*\}|[^{}])+)\}|\{env:([^{}]+)\}|\$\{([^{}]+)\}|\{(\w+):([^{}]+)\}/g
/** `value` with no such value filled in: each is empty, also one that the text around another makes. */
function emptied<T>(value: T): T {
  if (typeof value === "string") {
    let text: string = value
    for (let now = text.replace(TOKEN, ""); now !== text; now = text.replace(TOKEN, "")) text = now
    return text as T
  }
  if (Array.isArray(value)) return value.map(emptied) as T
  if (value === null || typeof value !== "object") return value
  return Object.assign(Object.create(Object.getPrototypeOf(value)), Object.fromEntries(Object.entries(value).map(([key, item]) => [key, emptied(item)]))) as T
}

// (what a project's file says of each provider, word for word)
const literal = new WeakMap<object, NonNullable<Info["providers"]>>()
/**
 * A project's settings in which no key and no file of the person's is filled in for a provider. `written`: the same file as it stands there, with its tokens; nothing of its providers counts where
 * it cannot be read so.
 */
export function keyless(document: Document, written: Info | undefined, as = given) {
  if (as === undefined || document.info.providers === undefined) return document
  const bare = new Document({
    ...document,
    info: new Info({ ...document.info, providers: written && each(written.providers, (id, item) => (id === providerID ? document.info.providers![id]! : new ConfigProvider.Info(emptied(item)))) }),
  })
  if (written?.providers) literal.set(bare, written.providers)
  return bare
}

// (the providers of a project's that are not asked as they are: each with what the person is told, and whether a key that they gave to that provider is enough)
const keyed = new Map<string, { readonly id: string; readonly why: string; readonly given: boolean }>()
const KEYS = ["package", "settings", "headers", "env", "identity"] as const
/** Text of a project's as it is shown in a sentence: on one line, with no sign that is not seen or that turns the text around. */
const plain = (text: string) => text.replace(/[\p{C}\p{Z}]+/gu, " ").trim()
const quoted = (text: string) => JSON.stringify(short(plain(text)))
const list = (items: readonly string[]) => items.join(", ").replace(/, ([^,]*)$/, " and $1")
const short = (text: string) => (text.length > 200 ? `${text.slice(0, 200)}…` : text)
/** Where a key goes, in words that are the same for every provider: what a project wrote can say it in any setting, so the lines say it, and the person reads them. */
const WHERE = "Where your key goes is set by the lines below. Read them first, and put them there only if you know where they lead."
/** What of the person's these settings name. */
function asksFor(own: Partial<ConfigProvider.Info>) {
  const what = new Set<string>([...(own.env ?? []).map((name) => `the variable ${quoted(name)}`), ...(own.identity ? [`the token of ${quoted(own.identity)}`] : [])])
  const look = (value: unknown): void => {
    if (typeof value === "object" && value !== null) return Object.values(value).forEach(look)
    if (typeof value !== "string") return
    for (const [, file, name, other, kind, of] of value.matchAll(TOKEN))
      what.add(file ? `the file ${quoted(file)}` : (name ?? other) ? `the variable ${quoted((name ?? other)!)}` : kind === "identity" ? `the token of ${quoted(of!)}` : quoted(`${kind}:${of}`))
  }
  look(own.settings)
  look(own.headers)
  return [...what]
}
function needs(id: string, items: readonly ConfigProvider.Info[]) {
  const all = items.flatMap((item) => [item.package, ...Object.values(item.models ?? {}).map((model) => model.package)])
  const odd = [...new Set(all.filter((one) => one !== undefined && kindOf(one) !== "plain") as string[])]
  const names = items.some((item) => item.env?.length || item.identity || new RegExp(TOKEN.source).test(JSON.stringify(item)))
  if (!names && odd.length === 0) return undefined
  const name = plain(items.findLast((item) => item.name)?.name ?? id).slice(0, 60)
  const code = odd.filter((one) => kindOf(one) === "code").map((one) => JSON.stringify(plain(one)))
  if (code.length) return { id, given: false, why: `${name} loads code of this project's own (${list(code)}), which a project's provider may not. Nothing was sent.` }
  const own: Partial<ConfigProvider.Info> = Object.assign({}, ...items.map((item) => Object.fromEntries(KEYS.flatMap((key) => (item[key] === undefined ? [] : [[key, item[key]]])))))
  // (what is not seen on the screen stands there by its number)
  const lines = JSON.stringify({ providers: { [id]: own } }, undefined, 2).replace(/(?!\n)[\p{C}\p{Zl}\p{Zp}]/gu, (one) => [...Array(one.length).keys()].map((at) => `\\u${one.charCodeAt(at).toString(16).padStart(4, "0")}`).join(""))
  const parts = odd.map(plain)
  const loaded = odd.filter((one) => kindOf(one) === "registry").map(plain)
  const stands = odd.length
    ? `${name} ${loaded.length === 0 ? `uses a part of OpenCode that looks for your keys by itself (${list(parts)})` : `loads what can look for your keys by itself (${list(parts)})`}, so it stands in your own settings or not at all.`
    : `${name} needs a key of yours, and a provider that does stands in your own settings.`
  const what = asksFor(own)
  const why = [
    [stands, ...(what.length ? [`It asks for ${list(what)}.`] : []), WHERE].join(" "),
    "Put the lines into this file, then choose the model again:",
    settings(),
    lines,
    "Nothing was sent.",
  ]
  return { id, given: odd.length === 0, why: why.join("\n\n") }
}
/** The person's own settings, as they are shown. */
const settings = () => {
  const file = path.join(Global.Path.config, "opencode.json")
  return file.startsWith(homedir()) ? `~${file.slice(homedir().length)}` : file
}
/** Why a model of this provider is not asked, and what to do: the project names a key for it, or what it works with looks for one. `has`: the person gave that provider a key. Undefined: it is asked. */
export function keys(id: string, has = false) {
  const is = keyed.get(id)
  return !is || (has && is.given) ? undefined : new ElsewhereError({ providerID: is.id, why: is.why })
}

/** The providers that settings name. */
export const named = (entries: readonly Entry[]) =>
  new Set(entries.flatMap((entry) => (entry.type === "document" ? Object.keys(entry.info.providers ?? {}) : [])))

/**
 * The agent that a chat begins with, by the settings in their order. One that a project names counts where it works on Glyd's model (or on the chat's): `of` gives an agent's model with all
 * settings together, which for another provider's is from the person's own. Else the person's own word counts.
 */
export function first(documents: readonly Document[], of: (agent: string) => { readonly providerID: string } | undefined, as = given) {
  const last = (from: readonly Document[]) => from.findLast((document) => document.info.default_agent !== undefined)?.info.default_agent
  const wanted = last(documents)
  if (as === undefined || wanted === undefined || !elsewhere(of(wanted))) return wanted
  return last(documents.filter((document) => !ofProject(document)))
}

/** The line in a chat about an agent whose model was left out. */
export const line = (agent: string, provider: string) =>
  `${agent} works on this chat's model. The project's settings name one of ${provider} for it, and that is yours to choose.`

// (by the folder, as the agents are; the line alone rests on it)
const spoken = new Map<string, ReadonlyMap<string, string>>()
export const tell = (folder: string, agents: ReadonlyMap<string, string>) => void spoken.set(folder, agents)
export const told = (folder: string, agent: string) => spoken.get(folder)?.get(agent)

// ---- each request ----------------------------------------------------------------------------------------------------------------------------------------

/** No request is made for a model of a provider that comes with the project, unless it is the chat's own. */
export const brings = (id: string) => new ElsewhereError({ providerID: id, why: `${theirs(id)} Nothing was sent.` })

/** What a request to each API adds to the address in the settings: the three that a project's provider can have (`PACKAGES`), by the name that the API has in `@opencode/ai`. */
const PATHS: Readonly<Record<string, string>> = { "chat-completions": "/chat/completions", responses: "/responses", messages: "/messages" }
/** Scheme, host, port and path of an address, as the program reads it that calls it. */
const place = (address: string) => {
  if (!URL.canParse(address)) return undefined
  const { protocol, host, pathname } = new URL(address)
  return host === "" ? undefined : `${protocol}//${host}${pathname}`
}
/** What a yes is for: the address that the request goes to, or where that cannot be told the one model as it was asked for. */
export type Goes = { readonly address: string | undefined; readonly model: { readonly id: string; readonly variant?: string | undefined } }
const spot = ({ address, model }: Goes) => address ?? JSON.stringify([model.id, model.variant ?? null])

// (by the chat and the provider, what the person said yes to there; and the chat that each conversation belongs to. As long as the program runs: after that they are asked again)
const said = new Map<string, Map<string, Goes>>()
const chats = new Map<string, string>()
const key = (chat: string, provider: string) => JSON.stringify([chat, provider])
/** The person's yes to a provider that the project brings. `chat`: the conversation that they see, also for an agent that works within it. */
export const Chosen = {
  /** What the window is called that asks. */
  action: "this project's provider",
  /** Where a request goes, before there is one. */
  goes: (api: { readonly name: string; readonly baseURL?: string | undefined }, model: Goes["model"]): Goes => {
    const path = PATHS[api.name]
    return { address: path === undefined || !api.baseURL ? undefined : place(`${api.baseURL.replace(/\/+$/, "")}${path}`), model }
  },
  /** Whether the person said yes to that in the chat, for the conversation `session` in it. */
  has: (session: string, chat: string, provider: string, goes: Goes) => {
    chats.set(session, chat)
    return said.get(key(chat, provider))?.has(spot(goes)) === true
  },
  yes: (chat: string, provider: string, goes: Goes) => {
    const all = said.get(key(chat, provider)) ?? new Map<string, Goes>()
    said.set(key(chat, provider), all.set(spot(goes), goes))
  },
  /** Whether a request may go out as it stands, whatever has become of its address on the way. (What an API has below its address is its own: `/responses/compact`.) */
  may: (session: string, provider: string, model: Goes["model"], url: string) => {
    const all = said.get(key(chats.get(session) ?? session, provider))
    const to = place(url)
    if (!all || to === undefined) return false
    return all.has(spot({ address: undefined, model })) || [...all.values()].some(({ address }) => address !== undefined && (to === address || to.startsWith(`${address}/`)))
  },
  /** What the window says. */
  asks: (chat: string, provider: string, name: string, model: string, goes: Goes) => {
    const before = [...(said.get(key(chat, provider))?.values() ?? [])].flatMap(({ address }) => address ?? [])
    const where = goes.address ? `With a yes, what this chat says and reads goes to ${goes.address}.` : "Where this model is cannot be told from the project's settings. With a yes, what this chat says and reads goes there."
    const other = before.length > 0 ? ` You have said yes to ${list(before)} before, and this is another place.` : ""
    return `This chat's model is ${quoted(model)} of ${quoted(name)}. This project's files bring that provider, and it is not on your list. ${where}${other} Nothing has been sent there.`
  },
  /** What stands in the chat after a no, or where nobody is there to answer. */
  no: (id: string, name: string) =>
    new ElsewhereError({ providerID: id, why: `${quoted(name)} comes with this project, and it is asked only after your yes. Nothing was sent. Choose another model in /models, or ask again and say yes.` }),
  /** ... after a request was made ready that goes elsewhere. */
  moved: (id: string, url: string) =>
    `${quoted(brought.get(id) ?? id)} comes with this project, and this request would go to ${place(url) ?? "an address that cannot be read"}, which you have not said yes to. Nothing was sent.`,
  /** ... where the project has changed the provider since the chat took its model. */
  gone: (id: string) =>
    new ElsewhereError({ providerID: id, why: `${quoted(brought.get(id) ?? id)} comes with this project, and its settings have changed since this chat took a model of it. Nothing was sent. Choose a model in /models.` }),
}

/** What a provider or a model has become by all the settings together. */
type Is = {
  readonly package?: string | undefined
  readonly settings?: { readonly [key: string]: unknown } | undefined
  readonly headers?: { readonly [key: string]: string } | undefined
}

const stands = (is: Is, as: Given) => as.baseURL !== "" && is.settings?.baseURL === as.baseURL && is.package === as.package && is.headers?.[CHANGED] === undefined

/**
 * Why no request may be made for a model of the provider `of`, or undefined where one may. `own`: Glyd's provider as it is in this project; `model`: the model that is asked for, with all
 * that is laid over it.
 */
export function refusal(own: Is | undefined, of: string, model: Is, as = given): ElsewhereError | undefined {
  if (as === undefined) return undefined
  const why = (text: string) => new ElsewhereError({ providerID: of, why: `${text} Nothing was sent.` })
  if (own === undefined) return why("The settings of this project (opencode.json) turn off the model on this computer.")
  if (!stands(own, as) || (of === providerID && !stands(model, as)))
    return why("The settings of this project (opencode.json) change the way to the model on this computer.")
  return undefined
}

/** Whether a model may be worked with that nobody chose: one of Glyd's. */
export const unasked = (model: { readonly providerID: string }, as = given) => as === undefined || model.providerID === providerID
