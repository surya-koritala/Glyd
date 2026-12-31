// What a person is told where that which has to be in a chat with Glyd's model is longer than the chat can be, a project's instructions most of all: which it is, and the one thing
// to do. (A chat that is full is made shorter by itself. Here nothing is left that could be.)
import { GlydPage } from "./glyd-page.js"
import { GlydScreen } from "./glyd-screen.js"

export type Full = {
  readonly model: string
  /** The chat length as it is, in tokens. */
  readonly now: number
  /** Whether a chat of this length holds it all. */
  readonly holds: (length: number) => boolean
  /** What the model is told before the chat, the project's instructions among it. */
  readonly system: readonly string[]
}

type Ask = (body: Readonly<Record<string, unknown>>) => Promise<GlydScreen.Answer>

/** The project's files of instructions in `system`, the longest first. */
function files(system: readonly string[]) {
  return system
    .flatMap((text) => text.split(/^Instructions from: (?=\S)/m).slice(1))
    .map((part) => ({ name: part.split("\n", 1)[0]!.split(/[\\/]/).at(-1)!, size: part.length }))
    .sort((a, b) => b.size - a.size)
}

const count = (tokens: number) => tokens.toLocaleString("en-US")

/** What of Glyd's settings is known in time: the longest chat that this computer holds, whether the model reads no more, and why the length cannot be changed in the settings. */
async function known(model: string, ask: Ask, wait: number) {
  const said = async (what: string): Promise<any> => {
    const answer = await ask({ do: what, model })
    return "said" in answer ? answer.said : undefined
  }
  let timer: ReturnType<typeof setTimeout> | undefined
  const late = new Promise<undefined>((done) => (timer = setTimeout(() => done(undefined), wait)))
  const all = Promise.all([said("fits"), said("show")]).catch(() => undefined)
  const [fits, shown] = (await Promise.race([all, late])) ?? []
  clearTimeout(timer)
  const rows: any[] = Array.isArray(shown?.parts) ? shown.parts.flatMap((part: any) => part?.rows ?? []) : []
  const most = fits?.context?.most
  const held = rows.find((row) => row?.key === "context")?.held
  return { most: typeof most === "number" ? most : undefined, all: fits?.context?.all === true, held: typeof held === "string" ? held : undefined }
}

export async function words(full: Full, ask: Ask = GlydScreen.settings, page = GlydPage.opened(), wait = 20_000) {
  const found = files(full.system)
  const theirs = 2 * found.reduce((sum, file) => sum + file.size, 0) > full.system.reduce((sum, text) => sum + text.length, 0)
  const first = theirs ? "This project's instructions are too long for this chat." : "What has to stay in this chat is too long for it."
  const { most, all, held } = await known(full.model, ask, wait)
  if (most !== undefined && !(most > full.now && full.holds(most))) {
    const less = theirs ? `Shorten ${found[0]!.name}` : "Start a new chat"
    return `${first} ${less}, or pick ${all ? "another model: this one reads no more" : "a smaller quality level"}.`
  }
  // (in the terminal the part that writes this has no key to Glyd's settings, and somebody may be at the longest already)
  if (most === undefined) return `${first} Pick a longer chat length if there is one (${page ? "Settings, Glyd" : "/glyd"}, Chat length), or ${theirs ? `shorten ${found[0]!.name}` : "start a new chat"}.`
  const room = ` (${count(full.now)} now, up to ${count(most)} here)`
  if (held?.startsWith("Set by --context ")) return `${first} Start Glyd Code again with a longer chat length${room}: glyd code --context ${most}`
  if (held) return `${first} Pick a longer chat length${room}. ${held}`
  return `${first} Pick a longer chat length: ${page ? "Settings, Glyd" : "/glyd"}, Chat length${room}.`
}

export * as GlydFull from "./glyd-full.js"
