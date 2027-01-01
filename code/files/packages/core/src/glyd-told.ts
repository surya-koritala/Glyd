// What was left out of a chat is said in it: once, before its first question, in a line that every way into Glyd Code shows (the screen, the page, mini, run). A file that is not read and a
// setting that does not count are otherwise found missing, with the reason in a log that nobody reads.
export * as GlydTold from "./glyd-told.js"

import { define } from "@opencode/plugin/effect/plugin"
import { Effect } from "effect"
import { homedir } from "node:os"
import { ConfigMarkdown } from "./config/markdown.js"
import { Location } from "./location.js"

/** What stands in a notice's metadata, by which `run` and mini know it. */
export const NOTICE = "glyd"

// (by the folder that the agent works in, then by whose lines they are)
const lines = new Map<string, Map<string, Map<string, string>>>()
const of = (folder: string, whose: string) => {
  const all = lines.get(folder) ?? new Map<string, Map<string, string>>()
  lines.set(folder, all)
  const mine = all.get(whose) ?? new Map<string, string>()
  all.set(whose, mine)
  return mine
}

/** The lines of `whose` begin anew: its files are read again. */
export const anew = (folder: string, whose: string) => of(folder, whose).clear()
export const tell = (folder: string, whose: string, what: string, line: string) => void of(folder, whose).set(what, line)
/** What is to be said in a chat in `folder`. */
export const all = (folder: string) => [...(lines.get(folder)?.values() ?? [])].flatMap((mine) => [...mine.values()])

/** Says of `file` that it is left out, where its head is neither YAML nor JSON (`ConfigMarkdown.parse`). */
export function head(folder: string, whose: string, file: string, content: string) {
  const written = ConfigMarkdown.other(content)
  const home = homedir()
  const shown = file.startsWith(home) ? `~${file.slice(home.length)}` : file
  if (written) tell(folder, whose, file, `${shown} was left out: its head is written in ${written}, and it has to be YAML or JSON.`)
  else of(folder, whose).delete(file)
}

const said = new Set<string>()

export const Plugin = define({
  id: "glyd.told",
  effect: Effect.fn(function* (ctx) {
    const location = yield* Location.Service
    yield* ctx.session.hook("prompt", ({ sessionID }) =>
      Effect.gen(function* () {
        const fresh = all(location.directory).filter((line) => !said.has(`${sessionID} ${line}`))
        if (fresh.length === 0) return
        fresh.forEach((line) => said.add(`${sessionID} ${line}`))
        // (a chat that an agent opened for another is nobody's to read)
        if ((yield* ctx.session.get({ sessionID })).parentID) return
        for (const line of fresh) yield* ctx.session.synthetic({ sessionID, text: line, description: line, metadata: { notice: NOTICE }, resume: false })
      }).pipe(Effect.ignore),
    )
  }),
})
