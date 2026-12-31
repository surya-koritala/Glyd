// Glyd's settings for the page that `glyd code --web` opens. They are no plugin's RPC: this program's plugins cannot call them. A request has to come from this
// server's own page, in a browser signed in to it: with the browser's own word that the page is of this very address, and with the word that this server put into the
// page (`GlydPage`), which the page's own part of Glyd sends and no plugin of the page has.
export * as GlydSettings from "./glyd-settings"

import { GlydName } from "@opencode/util/glyd-name"
import { GlydMore } from "@opencode/util/glyd-more"
import { GlydPage } from "@opencode/util/glyd-page"
import { GlydScreen } from "@opencode/util/glyd-screen"

/** The id under which the page asks. */
export const id = "glyd-settings"

const calls = ["show", "fits", "check", "save", "load", "unload", "models", "remove", "own", "defaults", "try", "file", "keep", "back", "health", "mend", "logs", "tools", "connect", "disconnect", "works", "tool_servers", "tool_server"]

/** The download that the page asked for: one at a time, which goes on when the page is closed or read again. */
type Download = { readonly model: string; readonly stop: AbortController; here: number; all: number; state: "running" | "done" | "stopped" | "failed"; trouble?: string; kept?: number }

/** The models that can be downloaded, and the one that is on its way: `more` lists them, `look` finds one of any name (`name`), `pull` begins one (`model`) or stops it (`stop`). */
export const downloads = (place = GlydScreen.place, from: Pick<typeof GlydMore, "more" | "download"> & Partial<Pick<typeof GlydMore, "look">> = GlydMore, wait?: number) => {
  let one: Download | undefined
  // (the size that the page was given with each: what a person says yes to)
  const sizes = new Map<string, number>()
  const view = () => one && { model: one.model, here: one.here, all: one.all, state: one.state, ...(one.trouble && { trouble: one.trouble }), ...(one.kept !== undefined && { kept: one.kept }) }
  // (an answer is JSON: what there is not is left out, for the server refuses an undefined)
  const way = () => (one ? { download: view() } : {})
  const shown = (one: GlydMore.More) => (sizes.set(one.id, one.bytes), { ...one, title: GlydName.plain(one.id), size: GlydMore.size(one.bytes), about: GlydMore.about(one) })
  return async (method: "more" | "look" | "pull", input: { readonly name?: unknown; readonly model?: unknown; readonly stop?: unknown }): Promise<GlydScreen.Answer> => {
    const at = place()
    if (!at) return { trouble: "Models can't be downloaded from here. Use glyd pull MODEL in a terminal." }
    if (method === "more") {
      const offered = await from.more({ ...at, model: "" })
      return { said: { looking: offered?.looking === true, models: (offered?.models ?? []).map(shown), ...(offered?.why && { why: offered.why }), ...way() } }
    }
    if (method === "look") {
      const found = typeof input.name === "string" && input.name.trim() !== "" && from.look ? await from.look({ ...at, model: "" }, input.name) : { trouble: "No model was named." }
      return "trouble" in found ? found : { said: shown(found) }
    }
    if (input.stop === true) {
      if (one?.state === "running") {
        const mine = one
        mine.state = "stopped"
        mine.stop.abort()
        // (the size that is asked about when it goes on is what is missing then)
        if (from.look) void GlydMore.kept({ ...at, model: mine.model }, mine.all, from.look, wait).then((bytes) => {
          if (bytes === undefined) return
          mine.kept = bytes
          sizes.set(mine.model, mine.all - bytes)
        })
      }
      return { said: way() }
    }
    const model = input.model
    if (typeof model !== "string" || !model) return { trouble: "No model was named." }
    if (one?.state === "running") return one.model === model ? { said: way() } : { trouble: `${one.model} is still downloading. Only one model can download at a time.` }
    const bytes = sizes.get(model)
    if (bytes === undefined) return { trouble: `${model} wasn't in the list you were shown. Open the list again first.` }
    const mine: Download = { model, stop: new AbortController(), here: 0, all: 0, state: "running" }
    one = mine
    void from.download({ ...at, model, bytes }, mine.stop.signal, (here, all) => {
      mine.here = here
      mine.all = all
    }).then((said) => {
      if (mine.state !== "running") return
      mine.state = said ? "failed" : "done"
      if (said) mine.trouble = said.trouble
    })
    return { said: way() }
  }
}
const download = downloads()

/** Whether the page which asks is this server's own, as the browser says and as the page shows. */
export function own(headers: Readonly<Record<string, string | undefined>>) {
  if (!GlydPage.is(headers["x-glyd-page"])) return false
  const { origin, host } = headers
  const site = headers["sec-fetch-site"]
  if (!origin || !host || !URL.canParse(origin)) return false
  return new URL(origin).host === host && (site === undefined || site === "same-origin")
}

/** The answer to the page's `method`: what Glyd said, or what stands in the way. */
export async function call(headers: Readonly<Record<string, string | undefined>>, method: string, input: unknown, ask = GlydScreen.settings) {
  if (!own(headers)) return { trouble: "Your browser showed an old copy of this page. Reload the page to see Glyd's settings." }
  if (method === "more" || method === "look" || method === "pull") return download(method, typeof input === "object" && input !== null ? input : {})
  if (!calls.includes(method)) return { trouble: `Glyd's settings have no ${method}.` }
  return ask({ ...(typeof input === "object" ? input : {}), do: method })
}
