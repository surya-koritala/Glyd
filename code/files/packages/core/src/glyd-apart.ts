// What of Glyd's own a tool never changes unasked: its settings file and the folder that has it, and `glyd config set`. `glyd code` names the places
// (`kept_apart` in Glyd's code.rs); every request that names one is the person's to answer, each time, whatever was allowed before.
//
// A shell command is judged by its words, as the shell reads them: without their quotes and backslashes. Where a word that decides is made only as the command runs
// (a variable, a pattern), or the command cannot be read at all, the person is asked. What a script does that a command starts is in none of its words.
export * as GlydApart from "./glyd-apart.js"

import { ShellScan } from "./shell/scan.js"
import { ShellSelect } from "./shell/select.js"
import { Wildcard } from "./util/wildcard.js"

/** The places as `TOOL:WHAT`, `*` for any text. None where they are not said, or cannot be read: then every change is asked about. */
export function read(text: string | undefined): readonly string[] | null {
  try {
    const list = JSON.parse(text ?? "")
    return Array.isArray(list) && list.every((item) => typeof item === "string") ? list : null
  } catch {
    return null
  }
}

// (as the program starts: what it runs later changes nothing of it)
const apart = read(process.env.GLYD_CODE_ASKS)

type Request = { readonly action: string; readonly resources: readonly string[]; readonly metadata?: Readonly<Record<string, unknown>> }

/** Whether the request is one that changes Glyd's own, or may. */
export function asks(request: Request, list: readonly string[] | null = apart) {
  if (!list) return ["edit", "shell", "external_directory"].includes(request.action)
  if (request.metadata?.glyd === true) return true
  if (request.resources.some((resource) => list.some((one) => Wildcard.match(`${request.action}:${resource}`, one, true)))) return true
  if (request.action !== "shell" || list.length === 0) return false
  return [...request.resources, request.metadata?.command].some((one) => typeof one === "string" && command(one, "bash", list))
}

/** Whether the shell command `text` changes Glyd's own, or may. */
export function command(text: string, shell: string, list: readonly string[] | null = apart, depth = 0): boolean {
  if (!list) return true
  if (list.length === 0) return false
  // (a name put together from quoted pieces is one word to the shell; what is handed to a program on its input is no word at all, and is read here)
  const bare = text.replace(/\\\r?\n/g, "").replace(/["'\\^`]/g, "")
  if (/GLYD_CODE_/i.test(bare)) return true
  if ([text, bare, text.replaceAll("\\", "/")].some((one) => list.some((rule) => Wildcard.match(`shell:${one}`, rule, true)))) return true
  if (text.includes("<<") && names(bare)) return true
  if (depth > 4) return true
  const name = ShellSelect.name(shell)
  const powershell = ShellSelect.ps(shell)
  const scanned = powershell ? ShellScan.scanPowerShell(text) : ShellScan.scan(text, name === "bash" || name === "zsh" ? name : "posix")
  if (scanned.kind === "opaque") return true
  return scanned.commands.some((item) => changes(item.words, item.rawWords, shell, list, depth))
}

/** Whether a text speaks of `glyd config set`. */
const names = (text: string) => /glyd[\s\S]*config[\s\S]*set/i.test(text)

/** Programs that run what a word of theirs says. */
const RUNS = /^(?:eval|sh|bash|zsh|dash|ksh|fish|ash|busybox|cmd|powershell|pwsh|su|ssh|watch|xargs|parallel|env|script|invoke-expression|iex)$/

function changes(words: readonly string[], raw: readonly string[], shell: string, list: readonly string[], depth: number): boolean {
  // (what the shell puts in as it runs: a variable, a command's output, a file's name by a pattern)
  const open = words.map((_, at) => /[$`*?[{]|%\w+%/.test((raw[at] ?? "").replace(/\\./g, "").replace(/\$?'[^']*'/g, "")))
  const base = words.map((word) => word.toLowerCase().split(/[\\/]/).at(-1)!.replace(/\.(?:exe|cmd|bat|ps1)$/, ""))
  const flag = (at: number) => !open[at] && words[at]!.startsWith("-")
  const config = (at: number) => at < words.length && (open[at] || base[at] === "config")
  const set = (at: number) => at < words.length && (open[at] || base[at] === "set" || base[at] === "unset")
  const next = (at: number) => {
    let to = at + 1
    while (to < words.length && flag(to)) to++
    return to
  }
  const runs = base.some((one) => RUNS.test(one))
  for (let at = 0; at < words.length; at++) {
    const glyd = !open[at] && /^glyd(?:-engine)?$/.test(base[at]!)
    const first = next(at)
    if (glyd) {
      // (its words come from elsewhere: `echo config set a 1 | xargs glyd`)
      if (first >= words.length && runs) return true
      if (first < words.length && open[first]) return true
      for (let to = first; to < words.length; to++) if (config(to) && set(next(to))) return true
    }
    // (a program whose name is made as the command runs may be Glyd: asked where its words are `config set`, or may be)
    if (open[at] && !open[first] && config(first) && set(next(first))) return true
    if (at === 0 && open[at] && config(first) && set(next(first))) return true
    if (words.length > 1 && names(words[at]!)) return true
  }
  if (!runs) return false
  const from = base.findIndex((one) => RUNS.test(one))
  const code = base[from] === "eval" || base[from] === "invoke-expression" || base[from] === "iex" ? from : words.findIndex((word, at) => at > from && /^[-/][a-z]*[ck]$/i.test(word))
  if (code < 0) return false
  // (a command within the command)
  return words.slice(code + 1).some((word, at) => (at === 0 && open[code + 1] && /[$`]/.test(word)) || (/\s|;/.test(word) && command(word, shell, list, depth + 1)))
}
