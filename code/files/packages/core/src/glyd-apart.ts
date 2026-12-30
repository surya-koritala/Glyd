// What a tool never does unasked. Of Glyd's own: its settings file and the folder that has it, and `glyd config set`. `glyd code` names the places
// (`kept_apart` in Glyd's code.rs); every request that names one is the person's to answer, each time, whatever was allowed before.
//
// A shell command is judged by its words, and in favour of asking: what cannot be judged is asked about. It is a question in good time and no lock, since a script says
// nothing here of what it does. That the file was changed is seen by `glyd code` itself, whoever changed it (own_settings.rs).
export * as GlydApart from "./glyd-apart.js"

import { homedir } from "node:os"
import path from "node:path"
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

type Request = { readonly sessionID?: string; readonly action: string; readonly resources: readonly string[]; readonly metadata?: Readonly<Record<string, unknown>> }

/** The program's own calls that a script may make unasked where the person's rules let it: what they answer holds no key, no header, no value of the environment and nothing of another
 * conversation; or they wait, or have a model write something. (The providers have their keys in it, models and agents their headers, and the
 * address of a reference or a plugin, or what a tool server failed with, may have one.) */
const QUIET =
  /^(?:(?:GET|HEAD) \/api\/(?:info|location|command|skill|worktree|vcs(?:\/(?:base|status|branch|diff))?)|POST \/api\/(?:experimental\/generate\/\w+|experimental\/blob|worktree\/refresh))$/

/** The same of one conversation, which has to be the script's own. (Its forms have what the person typed into them.) */
const OWN =
  /^(?:(?:GET|HEAD) \/api\/session\/([^/]+)(?:\/(?:context|diff|inbox|message|message\/[^/]+|permission|permission\/[^/]+))?|POST \/api\/(?:experimental\/)?session\/([^/]+)\/(?:wait|compact|generate))$/

const quiet = (call: string, sessionID: string | undefined) => {
  if (QUIET.test(call)) return true
  const of = OWN.exec(call)
  return of !== null && sessionID !== undefined && (of[1] ?? of[2]) === sessionID
}

/** Whether the request is one that changes Glyd's own, or may; or reads what only the person's own programs are to know; or has this program do something for a script. */
export function asks(request: Request, list: readonly string[] | null = apart) {
  // (a script calls this program from inside, signed in as the person: a new conversation, words to another that may do more, an answer to a question, work for later, the
  // providers with their keys. Each is asked about, whatever was allowed)
  if (request.action === "opencode_api") return request.resources.length === 0 || !request.resources.every((one) => quiet(one, request.sessionID))
  if (!list) return ["edit", "shell", "external_directory"].includes(request.action)
  if (request.metadata?.glyd === true) return true
  if (request.resources.some((resource) => list.some((one) => Wildcard.match(`${request.action}:${resource}`, one, true)))) return true
  if (request.action !== "shell") return false
  return [...request.resources, request.metadata?.command].some((one) => typeof one === "string" && command(one, "bash", undefined, list))
}

/** Programs that run what they are given: a file, a text after -c or -e, or else what comes on their input. */
const RUNS = /^(?:sh|bash|zsh|dash|ksh|fish|ash|su|cmd|powershell|pwsh|python[\d.]*|node|bun|deno|perl|ruby|php|lua|osascript)$/

/** Programs that run the command that follows them. */
const WRAPS = /^(?:env|sudo|doas|nice|nohup|timeout|time|command|builtin|exec|setsid|stdbuf|ionice|xargs|parallel|watch|!)$/

/** Whether the shell command `text`, run in the folder `cwd`, changes Glyd's own, or may. */
export function command(text: string, shell: string, cwd = process.cwd(), list: readonly string[] | null = apart): boolean {
  if (!list) return true
  if (list.length === 0) return false
  // (a name put together from quoted pieces is one word to the shell)
  const bare = text.replace(/\\\r?\n/g, "").replace(/["'\\^`]/g, "")
  if (/GLYD_CODE_|\/dev\/(?:stdin|fd)|\/proc\/\w+\/fd/i.test(bare)) return true
  if ([text, bare].some((one) => list.some((rule) => Wildcard.match(`shell:${one}`, rule, true)))) return true
  const [glyd, config, set] = said(bare)
  if (glyd && config && set) return true
  if (targets(text).some((one) => reaches(one, cwd, list))) return true
  const name = ShellSelect.name(shell)
  const scanned = ShellSelect.ps(shell) ? ShellScan.scanPowerShell(text) : ShellScan.scan(text, name === "bash" || name === "zsh" ? name : "posix")
  if (scanned.kind === "opaque") return true
  return scanned.commands.some(({ words, rawWords }) => {
    // (as the shell reads them: `$'\\x67lyd'` is a name as well)
    if (said(words.join(" ")).every(Boolean)) return true
    const open = rawWords.map(made)
    const base = words.map((word) => word.toLowerCase().split(/[\\/]/).at(-1)!.replace(/\.(?:exe|cmd|bat|ps1)$/, ""))
    // (the words after it that are no flags)
    const after = (at: number) => words.map((_, to) => to).filter((to) => to > at && (open[to] || !words[to]!.startsWith("-")))
    // the command itself, past what runs another (`env -u NAME`, `nice -n 5`): one that is made as it runs may be any
    const head = words.findIndex((word, at) => !WRAPS.test(base[at]!) && (open[at] ? !/^\w+=/.test(word) : !/^(?:-|\d|\w+=|[A-Z_][A-Z0-9_]*$)/.test(word)))
    if (head >= 0 && open[head]) return true
    return words.some((word, at) => {
      const rest = after(at)
      const next = rest[0]
      // Glyd, its next word made as the command runs, or one of the two that count
      if (base[at] === "glyd" || base[at] === "glyd-engine")
        // (or its words come from elsewhere: `… | xargs glyd`)
        if ((next === undefined && base.some((one) => one === "xargs" || one === "parallel")) || (next !== undefined && open[next]) || ((config || set) && rest.some((to) => open[to]))) return true
      // what may be Glyd: its name is made as the command runs
      if (open[at] && config && set && (at === 0 || (next !== undefined && base[next] === "config"))) return true
      // a program that runs a text: one that is made as the command runs, or that is not there and comes on its input
      if (/^(?:eval|iex|invoke-expression)$/.test(base[at]!) && next !== undefined && open[next]) return true
      if (RUNS.test(base[at]!) && !open[at] && (at === 0 || words.slice(0, at).every((_, to) => !RUNS.test(base[to]!)))) {
        const flag = words.findIndex((one, to) => to > at && /^(?:-[a-z]*[ce]|\/c|-command|--eval|--command)$/i.test(one))
        const given = flag > 0 ? flag + 1 : next
        if (given === undefined || given >= words.length || words[given] === "-") return /^--?(?:version|help|V|h)$/.test(words[at + 1] ?? "") ? false : true
        if (flag > 0 && /[$`]/.test(rawWords[given]!.replace(/'[^']*'/g, ""))) return true
        if (flag < 0 && words.slice(at + 1, given).some((one) => /^-[a-z]*s$/.test(one))) return true
        if (flag > 0 && !/^(?:python|node|bun|deno|perl|ruby|php|lua|osa)/.test(base[at]!) && command(words[given]!, shell, cwd, list)) return true
      }
      return reaches(rawWords[at]!, cwd, list) || (/[=:]/.test(word) && word.split(/[=:]/).some((one) => reaches(one, cwd, list)))
    })
  })
}

/** Whether a text has the words glyd, config, and set, unset or keep, in any order. */
const said = (text: string) => {
  const all = new Set(text.toLowerCase().split(/[^a-z0-9_-]+/))
  return [all.has("glyd") || all.has("glyd-engine"), all.has("config"), ["set", "unset", "keep"].some((one) => all.has(one))] as const
}

/** Whether the shell makes something of the word as it runs: a variable, a command's output, names by a pattern. */
const made = (raw: string) => !/^(?:\[\[?|\{\})$/.test(raw) && /[$`*?[{]|%\w+%/.test(raw.replace(/\\./g, "").replace(/\$?'[^']*'/g, ""))

/** The files that a command writes into with `>`, as they are written there. */
const targets = (text: string) =>
  [...text.matchAll(/>{1,2}[|&]?\s*((?:'[^']*'|"(?:\\.|[^"\\])*"|\\.|[^\s;&|<>()'"\\])+)/g)].map((one) => one[1]!)

/** Whether the word `raw` is one of Glyd's places, in its plain form, or may be: with any text for a variable, and any name for a pattern. */
function reaches(raw: string, cwd: string, list: readonly string[]) {
  const home = homedir()
  if (raw.length > 4096) return true
  const word = raw
    .replace(/\$\{?HOME\}?|%USERPROFILE%|\$env:USERPROFILE/gi, () => home)
    .replace(/^~(?=[\\/]|$)/, () => home)
    .replace(/\\(?=[^\w])/g, "")
    .replace(/["']/g, "")
    .replaceAll("\\", "/")
  if (!/[/.~$*?[{]/.test(word)) return false
  // (each part that the shell makes, or that stands for a name, is any text here; those that stand together are one)
  const marked = word.replace(/\$\([^)]*\)|`[^`]*`|\$\{[^}]*\}|\$\w+|\{[^}]*\}|\[[^\]]*\]|[*?]/g, ANY).replace(/\u0001+/g, ANY)
  // (a word that is a variable and nothing more says nothing: what is in it was named elsewhere, or not at all)
  if (!marked.replace(/[\u0001/]/g, "")) return false
  const whole = marked.startsWith("/") || marked.startsWith(ANY) || /^[a-z]:/i.test(marked)
  const plain = path.posix.normalize(whole ? marked : `${cwd.replaceAll("\\", "/")}/${marked}`).replace(/\/$/, "").toLowerCase()
  const parts = plain.split(ANY)
  if (parts.length > 5) return true
  return list.some((rule) => {
    const place = /^edit:((?:[a-z]:)?\/.*?)(\/\*)?$/i.exec(rule)
    if (!place) return false
    const at = place[1]!.toLowerCase()
    return like(at, parts) || (place[2] !== undefined && plain.startsWith(`${at}/`))
  })
}

/** What stands for any text in a word. */
const ANY = "\u0001"

/** Whether `text` is the `parts` in their order with any text between them, read once from left to right. */
function like(text: string, parts: readonly string[]) {
  const [first, last] = [parts[0]!, parts.at(-1)!]
  if (parts.length === 1) return text === first
  if (!text.startsWith(first) || !text.endsWith(last) || text.length < first.length + last.length) return false
  let at = first.length
  for (const part of parts.slice(1, -1)) {
    const found = text.indexOf(part, at)
    if (found < 0) return false
    at = found + part.length
  }
  return at <= text.length - last.length
}
