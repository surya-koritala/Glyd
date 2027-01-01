// How fast the model writes now, by the engine's own count of the tokens it has written (`/v1/glyd/status`), thinking included. It is counted between tokens: the wait for the
// first one and the time that a tool runs are not in it. Where it cannot be told there is none.
export * as GlydSpeed from "./glyd-speed.js"

/** The server's words that count here: its state, the tokens written since it began to write, and the replies it writes at once. */
export type Status = { readonly engine?: { readonly state?: unknown; readonly made?: unknown }; readonly running?: unknown }

/** Milliseconds that a figure looks back, the least it needs, and the fewest tokens. */
const BACK = 3_000
const LEAST = 700
const TOKENS = 8

/** The tokens that the one reply being written has so far. None: nothing is written, or several replies are, whose tokens the server counts together. */
export function made(status: Status | undefined): number | undefined {
  const count = status?.engine?.made
  return status?.engine?.state === "writing" && status.running === 1 && typeof count === "number" && count > 0 ? count : undefined
}

/** A figure out of looks at the count, each with its time. */
export class Meter {
  #looks: { readonly at: number; readonly made: number }[] = []
  #first: { readonly at: number; readonly made: number } | undefined
  #last: number | undefined

  /** Takes a look: the tokens a second of the last few seconds, where there is enough to tell. */
  take(count: number | undefined, at: number): number | undefined {
    const before = this.#looks.at(-1)
    // (nothing new since the last look: a tool runs, or the model reads. What was counted until then stands)
    if (count === undefined || (before && count <= before.made)) {
      this.#looks = []
      this.#first = undefined
      return undefined
    }
    this.#looks = [...this.#looks.filter((look) => at - look.at <= BACK), { at, made: count }]
    this.#first ??= this.#looks[0]
    const whole = between(this.#first!, { at, made: count })
    if (whole !== undefined) this.#last = whole
    return between(this.#looks[0]!, { at, made: count })
  }

  /** The tokens a second of the last stretch that was written, from its first look to its last. */
  get last() {
    return this.#last
  }
}

const between = (from: { at: number; made: number }, to: { at: number; made: number }) => {
  const [time, tokens] = [to.at - from.at, to.made - from.made]
  return time >= LEAST && tokens >= TOKENS ? (tokens * 1_000) / time : undefined
}

/** A figure as a person reads it: `118 tok/s`, `7.4 tok/s`. */
export const words = (speed: number) => `${speed < 10 ? speed.toFixed(1) : Math.round(speed)} tok/s`
