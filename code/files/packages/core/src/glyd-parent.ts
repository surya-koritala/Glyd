// A conversation that a script opens by the program's own calls has the rules of the one it was opened from: the same agent, whose rules come first, and on top those
// that were given to that conversation itself. It may do no more than its parent, whatever the script asks for.
export * as GlydParent from "./glyd-parent.js"

import { Effect } from "effect"

type Parent = { readonly sessionID: string; readonly agent: string }

const record = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value)

/** The body `asked` of a call that opens a conversation, bound to its parent, which `read` answers for (the program's own `GET`). */
export const bound = (asked: Record<string, unknown> | undefined, parent: Parent, read: (path: string) => Effect.Effect<Response, Error>) =>
  Effect.gen(function* () {
    if (asked === undefined) return yield* Effect.fail(new Error("A new conversation is asked for with a JSON object as the body."))
    if (asked.agent !== undefined && asked.agent !== parent.agent)
      return yield* Effect.fail(new Error(`A conversation that a script opens has the agent of its own (${parent.agent}). Use the subagent tool for another.`))
    const answer = yield* read(`/api/session/${encodeURIComponent(parent.sessionID)}`)
    const said: unknown = answer.ok ? yield* Effect.tryPromise({ try: () => answer.json(), catch: () => undefined }).pipe(Effect.orElseSucceed(() => undefined)) : undefined
    const own = record(said) && record(said.data) && said.data.id === parent.sessionID ? said.data : undefined
    if (own === undefined) return yield* Effect.fail(new Error("The rules of this conversation cannot be read, so none is opened from it."))
    const { permissions: _, ...rest } = asked
    return JSON.stringify({ ...rest, agent: parent.agent, ...(Array.isArray(own.permissions) && { permissions: own.permissions }) })
  })
