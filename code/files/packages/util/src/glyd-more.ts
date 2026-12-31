// The models that this computer runs and that are not on it: which there are, and their download (`GET` and `POST /v1/glyd/more`). For the terminal's list and the page's.

/** Where a Glyd server is asked, and for which model. */
export type Where = { readonly base: string; readonly model: string; readonly key?: string }

/** A download that the person said yes to: the model, and the size that they were shown. */
export type Chosen = Where & { readonly bytes: number }

import { GlydScreen } from "./glyd-screen.js"

type Ask = (url: string, init: { headers: Record<string, string>; signal: AbortSignal }) => Promise<Response>

const number = (value: unknown) => (typeof value === "number" && Number.isFinite(value) ? value : undefined)
const asked = (at: Where) => ({ headers: at.key ? { authorization: `Bearer ${at.key}` } : ({} as Record<string, string>) })

/** A model that is not on this computer, and that this computer runs. */
export type More = {
  readonly id: string
  readonly repo: string
  readonly released: string
  readonly license?: string | null
  /** what is to be downloaded, where to, and about how long it takes */
  readonly bytes: number
  readonly into: string
  readonly takes: string
  /** where it runs, and with what context */
  readonly runs: string
}

/** The models that can be downloaded from here. Glyd looks for them when it is asked first ("looking"); `why`: what stood in the way. None: this server offers none. */
export async function more(at: Where, get: Ask = fetch): Promise<{ looking: boolean; why?: string; models: More[] } | undefined> {
  try {
    const answer = await get(`${at.base}/v1/glyd/more`, { ...asked(at), signal: AbortSignal.timeout(5_000) })
    const said = answer.ok ? ((await answer.json()) as any) : undefined
    if (said?.object !== "glyd.more" || !Array.isArray(said.data)) return
    return { looking: said.looking === true, models: said.data, ...(typeof said.why === "string" && { why: said.why }) }
  } catch {
    return
  }
}

/** Has Glyd look at a model of any name before anything of it is downloaded: a name, a Hub id or the address of its page. It is one of `more`'s from then on. */
export async function look(at: Where, name: string, get: (url: string, init: RequestInit) => Promise<Response> = fetch): Promise<More | { trouble: string }> {
  try {
    const answer = await get(`${at.base}/v1/glyd/more`, { ...asked(at), method: "POST", body: JSON.stringify({ look: name }), signal: AbortSignal.timeout(300_000), timeout: false } as RequestInit)
    const said = (await answer.json().catch(() => undefined)) as any
    if (answer.ok && typeof said?.id === "string") return said
    return { trouble: said?.error?.message ?? `Glyd answered ${answer.status}` }
  } catch (error) {
    return { trouble: `Glyd does not answer: ${error instanceof Error ? error.message : error}` }
  }
}

/**
 * Has Glyd download the model, one of `more`'s: `shown` is told the bytes that are here and those of the whole as they come. What stands in the way, in Glyd's own
 * words; none where the model is here. What was downloaded before `signal` stays, and the next download goes on from there.
 */
export async function pull(
  at: Where & { readonly ticket?: string },
  signal: AbortSignal,
  shown: (here: number, all: number) => void,
  get: (url: string, init: RequestInit) => Promise<Response> = fetch,
): Promise<{ trouble: string } | undefined> {
  try {
    const answer = await get(`${at.base}/v1/glyd/more`, {
      ...asked(at),
      method: "POST",
      body: JSON.stringify({ model: at.model, ...(at.ticket && { ticket: at.ticket }) }),
      signal,
      timeout: false,
    } as RequestInit)
    if (!answer.ok || !answer.body)
      return { trouble: ((await answer.json().catch(() => undefined)) as any)?.error?.message ?? `Glyd answered ${answer.status}` }
    const files = new Map<string, number>()
    const text = new TextDecoder()
    let [rest, all, done] = ["", 0, false]
    let trouble: string | undefined
    const line = (words: string) => {
      if (!words.trim()) return
      const said = JSON.parse(words)
      if (said.error) trouble = String(said.error?.message ?? said.error)
      if (said.status === "success") done = true
      if (number(said.glyd?.total)) all = said.glyd.total
      if (typeof said.digest === "string" && number(said.completed) !== undefined) files.set(said.digest, said.completed)
      if (all) shown([...files.values()].reduce((a, b) => a + b, 0), all)
    }
    for await (const part of answer.body as unknown as AsyncIterable<Uint8Array>) {
      const lines = (rest + text.decode(part, { stream: true })).split("\n")
      rest = lines.pop()!
      lines.forEach(line)
    }
    line(rest)
    if (trouble) return { trouble }
    return done ? undefined : { trouble: "The download ended before the model was here. What came is kept: choose it again to go on." }
  } catch (error) {
    return { trouble: `Glyd does not answer: ${error instanceof Error ? error.message : error}` }
  }
}

/**
 * `pull` for a person who said yes to it on their screen: Glyd hears so on the screen's own way first, and what it answers with is good for this one download. One that goes on after a
 * stop is said yes to anew.
 */
export async function download(
  at: Chosen,
  signal: AbortSignal,
  shown: (here: number, all: number) => void,
  ask: (asked: Readonly<Record<string, unknown>>) => Promise<GlydScreen.Answer> = GlydScreen.settings,
  get?: (url: string, init: RequestInit) => Promise<Response>,
): Promise<{ trouble: string } | undefined> {
  const answer = await ask({ do: "download", model: at.model, bytes: at.bytes })
  if ("trouble" in answer) return { trouble: answer.trouble }
  const ticket = (answer.said as any)?.ticket
  return pull({ base: at.base, model: at.model, ...(at.key && { key: at.key }), ...(typeof ticket === "string" && { ticket }) }, signal, shown, get)
}

/**
 * What a download that was stopped has left on this computer, of its `all` bytes. Only whole parts of a file are gone on from, which is less than has come: so Glyd looks what is
 * still missing. None: nobody can say. `wait`: until what was on its way has ended.
 */
export async function kept(at: Where, all: number, ask: (at: Where, name: string) => Promise<{ readonly bytes: number } | { trouble: string }> = look, wait = 1_000): Promise<number | undefined> {
  await new Promise((done) => setTimeout(done, wait))
  const now = await ask(at, at.model)
  return "trouble" in now || !all ? undefined : Math.max(0, all - now.bytes)
}

/** Bytes as a download's size is given. */
export const size = (bytes: number) => (bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`)

/** What a download is, said before it begins. */
export const about = (one: More) =>
  `${one.repo}${one.released ? `, released ${one.released}` : ""}${one.license ? `, license ${one.license}` : ""}. It runs ${one.runs}.\n` +
  `${size(one.bytes)} to download into ${one.into}, which takes about ${one.takes}.`

export * as GlydMore from "./glyd-more.js"
