// The other apps that can use Glyd's models, and the tool servers of its agent, as Glyd says them (service/connecting.rs and code/tool_servers.rs in Glyd's own code): the screen has no list and
// no words about them of its own.
import { GlydScreen, type Answer } from "@opencode/util/glyd-screen"
import type { Ask, Trouble } from "./glyd-settings"

const read = <T>(answer: Answer, well: (said: any) => boolean): T | Trouble =>
  "trouble" in answer ? answer : well(answer.said) ? (answer.said as T) : { trouble: "This version of Glyd can't do this from here. Update it with glyd update." }

/** What a button asks for. */
export type Does = { readonly do: "connect" | "switch" | "disconnect" | "works"; readonly label: string }
/** An app: whether it is on this computer (`group`), how it stands in a line (`words`), its buttons, or the lines for the person to put in themselves. */
export type App = {
  readonly name: string
  readonly title: string
  readonly what: string
  readonly group: "here" | "other" | "missing"
  readonly at: string | null
  readonly connected: boolean
  readonly update: boolean
  readonly words: string
  readonly does: readonly Does[]
  readonly file: string | null
  readonly lines: string | null
  /** what starts it on Glyd's model, once it is connected */
  readonly start: string | null
}
export type Apps = { readonly words: string; readonly tools: readonly App[] }

/** The apps, the connected ones first. `model`: the one the person works with. */
export const apps = async (model: string, ask: Ask = GlydScreen.settings) => read<Apps>(await ask({ do: "tools", model }), (said) => Array.isArray(said?.tools))

/** What would change (`ask`, with the lines of the file and what the yes has to carry), or that it is done. `first`: what has to be done before it, as Health's own mend. */
export type Change = {
  readonly ask: boolean
  readonly done?: boolean
  /** asked a second time: something is another than it was shown */
  readonly changed?: boolean
  readonly words: readonly string[]
  readonly label?: string
  readonly change?: readonly string[]
  readonly shown?: unknown
  readonly first?: Readonly<Record<string, unknown>> & { readonly mend: string; readonly yes: unknown }
  readonly start?: string | null
}

/** `switch`: a connected app is given the person's model in place of its own. */
export const change = async (what: "connect" | "switch" | "disconnect", tool: string, model: string, yes?: unknown, ask: Ask = GlydScreen.settings) =>
  read<Change>(await ask({ do: what === "switch" ? "connect" : what, tool, model, ...(what === "switch" && { switch: true }), ...(yes !== undefined && { yes }) }), (said) => typeof said?.ask === "boolean" && Array.isArray(said.words))

/** How a test of an app stands: it is asked for (`begin`), goes on by itself, and ends with whether it works. */
export type Works = { readonly running: boolean; readonly good?: boolean | null; readonly words: string }

export const works = async (tool?: string, ask: Ask = GlydScreen.settings) =>
  read<Works>(await ask({ do: "works", ...(tool && { tool, begin: true }) }), (said) => typeof said?.running === "boolean")

/** A tool server of Glyd Code's own settings: the whole command or address (`line`), and the names of what it is given. */
export type ToolServer = {
  readonly name: string
  readonly on: boolean
  readonly kind: "command" | "address"
  readonly line: string
  readonly variables: readonly string[]
  readonly headers: readonly string[]
}

export const servers = async (ask: Ask = GlydScreen.settings) => read<{ servers: readonly ToolServer[] }>(await ask({ do: "tool_servers" }), (said) => Array.isArray(said?.servers))

export type ServerChange = Omit<Change, "label" | "change" | "first" | "start"> & {
  readonly line?: string
  readonly variables?: readonly string[]
  readonly headers?: readonly string[]
  readonly ways?: readonly { readonly label: string; readonly on: boolean }[]
}

/** One that is added: the command that starts it or its address, and the headers it is sent. */
export type Added = { readonly name: string; readonly what: string; readonly values?: Readonly<Record<string, string>> }

export const server = async (what: "add" | "on" | "off" | "remove", one: Added | { readonly name: string }, yes?: { readonly shown: unknown; readonly on: boolean }, ask: Ask = GlydScreen.settings) =>
  read<ServerChange>(await ask({ do: "tool_server", change: what, ...one, ...(yes && { yes: yes.shown, on: yes.on }) }), (said) => typeof said?.ask === "boolean" && Array.isArray(said.words))

/** A name for what was typed: the word of the address or of the program that says something. */
export function called(what: string) {
  const typed = what.trim()
  const url = typed.includes("://") && URL.canParse(typed) ? new URL(typed).hostname : undefined
  const plain = ["www", "mcp", "api", "com", "org", "net", "io", "dev", "ai", "app"]
  const starts = ["npx", "bunx", "uvx", "uv", "pipx", "pnpm", "dlx", "run", "docker", "podman", "node", "python", "python3"]
  const word = url
    ? /^[\d.]+$|^\[|^localhost$/.test(url)
      ? "local"
      : url.split(".").find((part) => !plain.includes(part))
    : typed
        .split(/\s+/)
        .find((word) => !word.startsWith("-") && !/^[A-Za-z_]\w*=/.test(word) && !starts.includes(word))
        ?.split(/[\\/]/)
        .at(-1)
  return (word ?? "")
    .replace(/@[\w.^~-]*$/, "")
    .replace(/\.(js|mjs|ts|py|exe|cmd)$/, "")
    .replace(/^(mcp-server-|server-|mcp-)|(-mcp-server|-server|-mcp)$/g, "")
    .replace(/[^A-Za-z0-9_-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64)
}
