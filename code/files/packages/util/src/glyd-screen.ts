// The settings of Glyd itself, for the screen a person sits at. `glyd code` gives out one key for them, once, to the first who asks: this program, as it starts and
// before it runs a plugin, a tool server or a shell. The key stays in this file: in no environment, no log line, no request but those that `settings` makes.
//
// A plugin runs in this same program and may put its own functions in the place of the ones all share. What handles the key is therefore taken here, as the
// program starts, and called through a call of its own. (A plugin is a program with the person's own rights all the same: it can do what any program of theirs can.)

const apply = Reflect.apply
const send = globalThis.fetch
const encode = TextEncoder.prototype.encode
const decode = TextDecoder.prototype.decode
const encoder = new TextEncoder()
const decoder = new TextDecoder()
const write = JSON.stringify
const read = JSON.parse
const body = Response.prototype.text
const signal = AbortSignal.timeout
const signals = AbortSignal
const nothing = Object.create
const words = String

/** Where the settings are, and the key as bytes: a picture of the program's memory that is written down has its texts. */
let screen: { readonly url: string; readonly pass: string; readonly key: Uint8Array } | undefined

/** `fields` as an object that has nothing from the prototype all share. */
const plain = (fields: readonly (readonly [string, unknown])[]) => {
  const out = apply(nothing, undefined, [null])
  for (let at = 0; at < fields.length; at++) out[fields[at]![0]] = fields[at]![1]
  return out
}

function ask(url: string, pass: string, key: string | undefined, text: string, most: number): Promise<Response> {
  const headers = key === undefined ? plain([["authorization", `Bearer ${pass}`]]) : plain([["authorization", `Bearer ${pass}`], ["x-glyd-screen", key]])
  const init = plain([["method", "POST"], ["body", text], ["headers", headers], ["signal", apply(signal, signals, [most])], ["redirect", "error"]])
  return apply(send, undefined, [url, init])
}

/** Takes the key. Nothing where `glyd code` offers none: it opened no screen, or this is another program of its. */
export async function open(env: Record<string, string | undefined> = process.env) {
  const [at, pass] = [env.GLYD_CODE_SCREEN, env.GLYD_CODE_KEY]
  delete env.GLYD_CODE_SCREEN
  if (!at || !pass || !URL.canParse(at)) return
  try {
    const answer = await ask(at, pass, undefined, "{}", 5_000)
    const key = answer.ok ? read(await apply(body, answer, [])).key : undefined
    if (typeof key === "string") screen = { url: new URL("/v1/glyd/settings", at).href, pass, key: apply(encode, encoder, [key]) }
  } catch {
    // (the settings then say that they cannot be changed here)
  }
}

/** Where Glyd is, for what is asked of it as of any server (`GlydMore`); nothing where no screen is open. */
export const place = () => (screen ? { base: new URL(screen.url).origin, key: screen.pass } : undefined)

export type Answer = { readonly said: unknown } | { readonly trouble: string; readonly nearest?: string }

/** Asks Glyd about its settings, or has it change one (`do`: show, fits, check, save, load; file, keep, back: a change of its file by another program). What stands in the way, in Glyd's own words. */
export async function settings(asked: Readonly<Record<string, unknown>>): Promise<Answer> {
  if (!screen) return { trouble: "Glyd's settings cannot be changed from here: glyd config set changes them, in a terminal." }
  try {
    // (what fits is planned anew, some seconds for each look)
    const answer = await ask(screen.url, screen.pass, apply(decode, decoder, [screen.key]), write(asked), 600_000)
    const text = (await apply(body, answer, [])) as string
    let said: any
    try {
      said = read(text)
    } catch {
      said = undefined
    }
    if (answer.ok) return { said }
    const nearest = said?.error?.nearest
    return { trouble: said?.error?.message ?? `Glyd answered ${answer.status}`, ...(typeof nearest === "string" && { nearest }) }
  } catch (error) {
    return { trouble: `Glyd does not answer: ${error instanceof Error ? error.message : words(error)}` }
  }
}

export * as GlydScreen from "./glyd-screen.js"
