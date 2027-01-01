// What Glyd says of the model a conversation runs on: its level, and the memory it holds.

import type { Where } from "@opencode/util/glyd-more"
import type { Status } from "@opencode/util/glyd-speed"

export { download, look, more, size, type Chosen, type More, type Where } from "@opencode/util/glyd-more"

export type Said =
  /** the server does not answer, or not as a Glyd server does */
  | { readonly state: "silent" }
  /** the model is downloaded and not in memory: the next message loads it */
  | { readonly state: "unloaded" }
  | { readonly state: "loading" }
  | {
      /** where its engine has stopped, the background service loads it again for the next message ("stopped"), and a server of one model ends ("failed") */
      readonly state: "ready" | "stopped" | "failed"
      readonly level?: string
      /** the tokens of its context */
      readonly window?: number
      /** bytes the model holds, its context included */
      readonly held?: number
      /** the graphics cards it is on; 0: the computer's own memory */
      readonly cards: number
      /** the card's whole memory, where it is on one card */
      readonly card?: number
      /** bytes of its weights that the computer's memory holds for the cards */
      readonly ram?: number
    }

type Ask = (url: string, init: { headers: Record<string, string>; signal: AbortSignal }) => Promise<Response>

const number = (value: unknown) => (typeof value === "number" && Number.isFinite(value) ? value : undefined)

/** The server's address out of a provider's settings (`http://127.0.0.1:8000/v1`), with the key where there is one. */
export function where(settings: Record<string, any> | undefined, model: string): Where | undefined {
  const url = settings?.baseURL
  if (typeof url !== "string" || !URL.canParse(url)) return
  const key = settings?.apiKey
  return {
    base: url.replace(/\/+$/, "").replace(/\/v1$/, ""),
    model,
    ...(typeof key === "string" && key ? { key } : {}),
  }
}

/** Whether the server is on the computer this screen runs on. */
export function here(at: Where) {
  const host = new URL(at.base).hostname
  return host === "localhost" || host === "[::1]" || /^127(\.\d{1,3}){3}$/.test(host)
}

const asked = (at: Where) => ({ headers: at.key ? { authorization: `Bearer ${at.key}` } : ({} as Record<string, string>) })
const about = (at: Where) => `${at.base}/v1/glyd/info?model=${encodeURIComponent(at.model)}`

/** The server's models, each with where it is; a server of one model does not say that. */
async function listed(at: Where, get: Ask): Promise<{ id: string; status?: string }[] | undefined> {
  const answer = await get(`${at.base}/v1/models`, { ...asked(at), signal: AbortSignal.timeout(5_000) })
  const list = answer.ok ? ((await answer.json()) as any)?.data : undefined
  return Array.isArray(list) ? list.filter((item) => typeof item?.id === "string") : undefined
}

/** The server's models by name, each with where it is: "loaded", "loading", "sleeping" or "unloaded". A server of one model has it loaded. */
export async function models(at: Where, get: Ask = fetch): Promise<Map<string, string> | undefined> {
  const list = await listed(at, get)
  return list && new Map(list.map((item) => [item.id, item.status ?? "loaded"]))
}

/** Asks the server. A model that is not in memory is not asked about: the background service would load it for the question. */
export async function ask(at: Where, get: Ask = fetch): Promise<Said> {
  try {
    const list = await listed(at, get)
    const item = list?.find((one) => one.id === at.model)
    // (the background service lists a level that it packed itself only while that is in memory)
    if (!item) return { state: list?.some((one) => one.status !== undefined) ? "unloaded" : "silent" }
    const status = item.status ?? "loaded"
    if (status === "loading") return { state: "loading" }
    if (status !== "loaded") return { state: "unloaded" }
    const answer = await get(about(at), { ...asked(at), signal: AbortSignal.timeout(5_000) })
    const info = answer.ok ? ((await answer.json()) as any) : undefined
    if (info?.object !== "glyd.info") return { state: "silent" }
    const memory = info.memory ?? {}
    // (the list has a line for each context the engine holds, the ones of no card too)
    const held = new Set<number>()
    for (const one of memory.devices ?? []) if (typeof one.gpu === "number" && one.engine_bytes !== 0) held.add(one.gpu)
    const cards = typeof memory.gpu === "number" ? Math.max(1, held.size) : 0
    return {
      state: info.state !== "failed" ? "ready" : item.status ? "stopped" : "failed",
      level: typeof info.level?.effective === "string" ? info.level.effective : undefined,
      window: number(info.limits?.context_tokens) || undefined,
      held: number(memory.engine_bytes) || undefined,
      cards,
      card: cards === 1 ? number(memory.device_total_bytes) : undefined,
      ram: cards ? number(info.load?.host_weights_bytes) || undefined : undefined,
    }
  } catch {
    return { state: "silent" }
  }
}

/** What the server is writing now, for `GlydSpeed`. A model that is not in memory is not loaded for the question. */
export async function writing(at: Where, get: Ask = fetch): Promise<Status | undefined> {
  try {
    const answer = await get(`${at.base}/v1/glyd/status?model=${encodeURIComponent(at.model)}&autoload=false`, { ...asked(at), signal: AbortSignal.timeout(2_000) })
    return answer.ok ? ((await answer.json()) as Status) : undefined
  } catch {
    return undefined
  }
}

/**
 * Has the server load the model, which it does to answer for it: the context window the model got (undefined where the server does not say), or what stands in the
 * way, in the server's own words.
 */
export async function load(at: Where, signal: AbortSignal, get: Ask = fetch): Promise<{ window?: number } | { trouble: string }> {
  try {
    // (a large model takes longer than the five minutes Bun gives an answer)
    const answer = await get(about(at), { ...asked(at), signal, timeout: false } as Parameters<Ask>[1])
    const said = (await answer.json().catch(() => undefined)) as any
    if (!answer.ok) return { trouble: said?.error?.message ?? `Glyd answered ${answer.status}` }
    if (Array.isArray(said?.capabilities) && !said.capabilities.includes("tools"))
      return { trouble: "This model calls no tools, and a coding agent does all of its work through them." }
    return { window: number(said?.limits?.context_tokens) || undefined }
  } catch (error) {
    return { trouble: `Glyd does not answer: ${error instanceof Error ? error.message : error}` }
  }
}

/** The context, in tokens, under which a conversation of a few files is shortened on the way: less than `glyd code` gives a model that has room for it. */
const ROOM = 65_536

/** What a person is to know of a context with little room; nothing where there is enough, or where the server does not say. */
export function shortens(said: Said | undefined): string | undefined {
  if (said && "window" in said && said.window !== undefined && said.window < ROOM)
    return "Little context: early messages are shortened to a summary as it fills"
}

/** The model's name without its level, which stands beside it. */
export function short(name: string, level?: string) {
  return level && name.endsWith(`:${level}`) ? name.slice(0, -level.length - 1) : name
}

const gib = (bytes: number) => (bytes / 2 ** 30).toFixed(1)

/** "9.4 of 16.0 GiB on the graphics card, 15.2 GiB in the computer's memory"; nothing where the server does not say. */
export function memory(said: Said): string | undefined {
  if (!("held" in said) || said.held === undefined) return
  if (said.cards === 0) return `${gib(said.held)} GiB of memory`
  const rest = said.ram ? `, ${gib(said.ram)} GiB in the computer's memory` : ""
  if (said.cards > 1) return `${gib(said.held)} GiB on ${said.cards} graphics cards${rest}`
  return `${said.card ? `${gib(said.held)} of ${gib(said.card)}` : gib(said.held)} GiB on the graphics card${rest}`
}
