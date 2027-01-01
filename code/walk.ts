// The way of somebody who has just put Glyd on this computer, walked as they walk it, on Linux, on a Mac and on Windows: at the terminal and on the page in a real Chrome.
//
//   bun walk.ts GLYD ARCHIVE MODEL [OUT] [--only NAME,NAME] [--old FOLDER]
//
// GLYD: a glyd with the engine; ARCHIVE: the Glyd Code of the same version (build.sh); MODEL: a folder with a small model that can be served (glyd-engine logitsmodel qwen35 DIR
// --servable). No graphics card is needed, and nothing is asked of the network: a server on this computer stands in for the Hugging Face Hub (hub.ts), a folder for the release.
// --old: a folder with an earlier release's files for this system and its installer (install.sh, install.ps1), from which Glyd is updated.
// Each check has what a person would see were it not so. Where one fails, OUT has the terminal's screen, all that was written to it, the page's picture and the logs.
import { Database } from "bun:sqlite"
import { createHash } from "node:crypto"
import { existsSync } from "node:fs"
import { copyFile, cp, mkdir, mkdtemp, readdir, readFile, realpath, rename, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import path from "node:path"
import { Chrome, type Tab } from "./chrome"
import { ANSWER, CALL, CALLER, Hub, MODELS, tiny } from "./hub"
import { Computer, ctrlC, flat, Missing, run, type Window, windows } from "./person"

const words = process.argv.slice(2)
const flag = words.indexOf("--only")
const only = flag < 0 ? undefined : new Set(words.splice(flag, 2)[1]!.split(","))
const before = words.indexOf("--old")
const old = before < 0 ? undefined : path.resolve(words.splice(before, 2)[1]!)
const [glyd, archive, model, out = path.join(tmpdir(), "glyd-walk-out")] = words.map((one) => path.resolve(one))
if (!glyd || !archive || !model) throw new Error("usage: bun walk.ts GLYD ARCHIVE MODEL [OUT] [--only NAME,NAME]")
await mkdir(out, { recursive: true })

// ---- the words of Glyd's screens that are gone by here: where they change, they change here

const SAYS = {
  /** The last line of the settings in the terminal, and the first on the page. */
  settings: "Saved in ~",
  about: "How Glyd runs models on this computer.",
  empty: "Leave it empty to use the default.",
  save: "Save and reload",
  find: "Find a model by name",
  resume: /^(?:Larger 1B: )?Resume$/,
  stop: /^(?:Larger 1B: )?Stop$/,
  stopped: /Stopped\. What's downloaded so far is kept\./,
}

// ---- what a person would have seen

const faults: string[] = []
let now: { computer?: Computer; window?: Window; tab?: Tab } = {}
/** `what` holds; `else_`: what a person sees where it does not. */
/** `alone`: its window is nobody else's, and is closed where the step fails: what runs in it would stand in the way of the next ones. */
async function holds(what: string, else_: string, right: () => Promise<unknown>, alone = false) {
  const began = Date.now()
  try {
    await right()
    console.log(`right: ${what} (${((Date.now() - began) / 1000).toFixed(1)} s)`)
    return true
  } catch (e) {
    const name = `${String(faults.length + 1).padStart(2, "0")}-${what.toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 60)}`
    const why = e instanceof Error ? e.message : String(e)
    const shown = e instanceof Missing ? e.shown : (now.window?.shown() ?? "")
    faults.push(`${what}\n  A person sees: ${else_}\n  ${why}`)
    console.log(`WRONG: ${what}\n  A person sees: ${else_}\n  ${why}${shown ? `\n  The screen:\n${shown.replace(/^/gm, "    | ")}` : ""}`)
    if (now.window) {
      await writeFile(path.join(out, `${name}.screen.txt`), now.window.screen.text())
      await writeFile(path.join(out, `${name}.raw`), now.window.stream)
    }
    if (now.tab) {
      await now.tab.picture(path.join(out, `${name}.png`)).catch(() => {})
      await writeFile(path.join(out, `${name}.page.txt`), `${await now.tab.text()}\n---- console\n${now.tab.console.join("\n")}`)
    }
    if (now.computer) await writeFile(path.join(out, `${name}.logs.txt`), await now.computer.logs())
    if (alone) {
      now.window?.close()
      await now.computer?.left(20)
    }
    return false
  }
}
function must(right: unknown, why: string) {
  if (!right) throw new Error(why)
}

// ---- the release, the Hub, and a Glyd Code that is on the computer already

const release = await mkdtemp(path.join(tmpdir(), "glyd-walk-release-"))
const name = path.basename(archive)
await copyFile(archive, path.join(release, name))
await writeFile(path.join(release, "SHA256SUMS"), `${createHash("sha256").update(await readFile(archive)).digest("hex")}  ${name}\n`)
await tiny(path.join(release, "tiny"), model)
await tiny(path.join(release, "caller"), model, CALL)
const hub = await Hub.of(model, path.join(release, "tiny"), path.join(release, "caller"))
const given = {
  HF_ENDPOINT: `http://127.0.0.1:${hub.port}`,
  GLYD_MODELS: await hub.catalog(path.join(release, "models.json")),
  GLYD_RELEASE_URL: windows ? release : `file://${release}`,
  GLYD_SKIP_VERIFY: "1",
}
/** What Glyd reads of a model's weights before it asks: the names and shapes at the head of the file. */
const HEAD = 1 << 20
const [LARGE, SMALL] = ["larger:1b", "smaller:1b"]
let programs: string | undefined
const computer = async (more: Record<string, string> = {}) => {
  const one = await Computer.of(glyd, { ...given, ...more }, programs)
  now = { computer: one }
  return one
}
await holds("Ctrl-C reaches a program in this terminal", "nothing: this one is about the machine, and without it what follows about Ctrl-C says nothing", ctrlC)
const open = (one: Computer, command: string[], folder?: string) => (now.window = one.open(command, folder))

/** What Glyd itself writes to a terminal, and may not while Glyd Code has it. */
const GLYDS = /glyd: |looking at (?:how|what)|planning how|asking the Hugging Face Hub|reading .{1,60} into memory|Downloading .{1,60}\[/
/** The start screen, with the model it will ask. */
const ready = async (window: Window, seconds = 240) => {
  await window.see(/Ask anything/, seconds)
  const began = Date.now()
  await window.see(/(?:Larger|Smaller) 1B|Caller/, 60)
  console.log(`  (the model's name stands under the prompt ${Date.now() - began} ms after the prompt)`)
}
/** A question put to the model at the terminal, until its answer stands there. */
async function asked(window: Window, question: string, seconds = 300) {
  window.type(question)
  await Bun.sleep(400)
  window.type("\r")
  await window.see(ANSWER, seconds)
}
async function quits(window: Window) {
  window.type("\x03")
  for (let i = 0; i < 80 && !window.over; i++) await Bun.sleep(100)
  // (the first one empties a prompt that has something in it)
  if (!window.over) window.type("\x03")
  return window.ends(30)
}
const nothingLeft = async (one: Computer) => {
  const left = await one.left(20)
  must(left.length === 0, `still running:\n    ${left.join("\n    ")}`)
}

const parts: Record<string, () => Promise<void>> = {
  async first() {
    const one = await computer()
    await holds("glyd alone asks before it downloads a model, with its size, and a no downloads nothing", "gigabytes come down that they had said no to, or no question at all", async () => {
      const window = open(one, [])
      await window.see(/\[Y\/n/, 120)
      must(/larger:1b|smaller:1b/.test(flat(window.shown())) && /download of [\d.]+ [GM]B/.test(flat(window.shown())), `the question does not say which model and how large:\n${window.shown()}`)
      window.type("n\r")
      await window.ends(30)
      must(hub.sent < HEAD, `${hub.sent} bytes of a model came down`)
    })
    await holds("glyd code asks for its own program, takes a yes, and keeps it", "Glyd Code is not there after a yes, or is asked for again at each start", async () => {
      const window = open(one, ["code", "--", "--version"])
      await window.see("[Y/n]", 120)
      must(/Glyd Code/.test(flat(window.shown())), "the question does not name Glyd Code")
      window.type("\r")
      must((await window.ends(240)) === 0, `it ended with a fault:\n${window.shown()}`)
      must(existsSync(one.programs) && (await readdir(one.programs)).some((at) => at.startsWith("glyd-code-")), "it is not kept")
      programs = one.programs
    })
    await holds("glyd code then asks for a model, and a no downloads nothing", "gigabytes come down that they had said no to", async () => {
      const window = open(one, ["code"])
      await window.see(/\[Y\/n|neither/, 120)
      window.type("n\r")
      await window.ends(30)
      must(hub.sent < HEAD, `${hub.sent} bytes of a model came down`)
      await nothingLeft(one)
    })
  },

  async download() {
    const one = await computer()
    const part = (window: Window, least: number) => window.see(new RegExp(`(?:${Array.from({ length: 100 - least }, (_, i) => least + i).join("|")})%`), 120)
    hub.rate = hub.weights / 16
    await holds("a download that Ctrl-C stopped is listed with the way to the rest", "a half model that nobody speaks of, or one that is said to be here", async () => {
      const window = open(one, ["code", LARGE])
      await part(window, 45)
      window.type("\x03")
      await window.ends(30)
      const list = (await one.say("ls")).said
      must(/NOT FULLY DOWNLOADED/.test(list) && /glyd pull larger:1b/.test(list), `glyd ls says:\n${list}`)
    })
    await holds("glyd code goes on with it, and its window closed in the middle leaves nothing running", "the download begins anew, or goes on unseen and holds the line", async () => {
      const from = hub.asked.length
      const window = open(one, ["code", LARGE])
      await part(window, 65)
      // (the file comes in pieces of 32 MiB, and those that were whole are not asked for again: which ones they are goes by the order in which the line gave them out)
      const again = new Set(hub.asked.slice(from).filter((line) => /safetensors bytes=(?!0-0$)/.test(line)))
      must(again.size < Math.ceil(hub.weights / (32 << 20)), `it asked for every piece again:\n${[...again].join("\n")}`)
      window.close()
      await nothingLeft(one)
    })
    await holds("where the line is cut it says so in a sentence, and what to do", "a wait without an end, or words that only a programmer knows", async () => {
      const window = open(one, ["code", LARGE])
      await part(window, 75)
      await hub.cut()
      await window.ends(120)
      must(/Check the network connection/.test(flat(window.said())), `it ends with:\n${window.shown()}`)
    })
    await hub.mend()
    hub.rate = 0
    await holds("with the line there again glyd code fetches the rest and opens", "a model that never becomes whole", async () => {
      const window = open(one, ["code", LARGE])
      await ready(window)
      must(/NOT FULLY/.test((await one.say("ls")).said) === false, "glyd ls still says that it is not whole")
      await quits(window)
    })
  },

  async terminal() {
    const one = await computer()
    const quick = open(one, ["code", SMALL])
    await holds("a question that is sent the moment the prompt is there is taken", "a box \"Connect an integration\" with nothing in it to choose, or an Enter that does nothing and says nothing", async () => {
      await quick.see(/Ask anything/, 240)
      quick.type("Hello")
      await Bun.sleep(400)
      quick.type("\r")
      await Bun.sleep(5000)
      // (the start screen is left with the first question)
      must(!/Connect an integration/.test(quick.screen.text()), "the box is there")
      must(!/Based on OpenCode/.test(quick.screen.text()), "the question still stands in the prompt")
    })
    quick.close()
    await one.left(20)
    const window = open(one, ["code", SMALL])
    await holds("Glyd Code opens and the model answers", "a screen that never comes, or a question without an answer", async () => {
      await ready(window)
      await asked(window, "Say hello.")
    })
    await holds("while Glyd looks for more models nothing of its own is written across the screen", "Glyd's lines stand across Glyd Code's windows until the screen is drawn anew", async () => {
      const from = window.stream.length
      window.type("/models")
      await Bun.sleep(700)
      window.type("\r")
      await window.see(/To download|Search models/i, 60)
      await Bun.sleep(12_000)
      const across = GLYDS.exec(window.said(from))
      must(!across, `it wrote: ${across?.[0]}`)
      must(!GLYDS.test(window.screen.text()), "Glyd's line stands on the screen")
      window.type("\x1b")
      await Bun.sleep(500)
    })
    await holds("a chat length that is chosen in the settings is what the model runs with", "they choose a longer chat, are told that it is saved, and nothing changes", async () => {
      await length(window, "32768")
      const info = await one.ask("GET", `/v1/glyd/info?model=${SMALL}`)
      must(info.limits?.context_tokens === 32768, `the file: ${(await readFile(one.settings, "utf8")).trim()}\n  the model's server says ${info.limits?.context_tokens}`)
    })
    await holds("Ctrl-C ends Glyd Code and all that it started", "the model stays on the graphics card, and the next start finds no room", async () => {
      const ended = await quits(window)
      must(ended === 0, `it ended with ${ended}`)
      await nothingLeft(one)
    })
    // (more than a chat of 32,768 tokens takes, and less than one of 65,536 does)
    await one.project("long", { "AGENTS.md": `# Rules\n\n${Array.from({ length: 1400 }, (_, i) => `- Rule ${i + 1}: keep each function short, and say in its name what it does.\n`).join("")}` })
    const other = open(one, ["code", SMALL], "long")
    await holds("instructions of a project that are too long for the chat are named, with the way out", "words about a compaction request, and no answer whatever they ask", async () => {
      await ready(other)
      const from = other.stream.length
      other.type("What are the rules?")
      await Bun.sleep(400)
      other.type("\r")
      await other.see("This project's instructions are too long for this chat.", 120, from)
      must(/\/glyd, Chat length/.test(other.said(from)), `the way is not named:\n${other.shown()}`)
    })
    await holds("and the way it names leads to an answer", "they do what the words say, and get the same words again", async () => {
      await length(other, "65536")
      await asked(other, "What are the rules?", 600)
    })
    await holds("the window closed with its cross leaves nothing running", "the model stays on the graphics card with no window to it", async () => {
      other.close()
      await nothingLeft(one)
    })
  },

  async long() {
    const one = await computer()
    const rules = (kib: number) => `# Rules\n\n${"- Keep each function short, and say in its name what it does, and why.\n".repeat(Math.ceil((kib * 1024) / 70))}`
    await one.project("long", { "AGENTS.md": rules(150) })
    const tokens = async () => (await one.ask("GET", `/v1/glyd/info?model=${SMALL}`)).limits?.context_tokens as number
    const first = open(one, ["code", SMALL])
    await holds("a project without long instructions has the usual chat", "a model that takes more memory than it needs", async () => {
      await ready(first)
      must((await tokens()) === 65_536, `the chat length is ${await tokens()}`)
      must(!/instructions are long/.test(first.said()), "it speaks of long instructions")
    })
    const window = open(one, ["code", SMALL], "long")
    await holds("one with long instructions gets the chat length that it needs, by itself, and says so in a line", "an agent that shortens the conversation at every step, or an answer that never begins", async () => {
      await ready(window)
      must((await tokens()) === 98_304, `the chat length is ${await tokens()}`)
      must(window.said().includes("This project's instructions are long, so this chat uses 98,304 tokens"), `nothing says so:\n${window.said().slice(0, 1500)}`)
      // (the terminal's own lines are covered by now: Glyd Code says it once more)
      await window.see("instructions are long", 10)
      await asked(window, "What are the rules?", 600)
    })
    await holds("the window that was open already goes on", "an answer that breaks off because another window was opened", () => asked(first, "Say hello."))
    await holds("a chat length of the person's own stays as they chose it", "a model that is loaded with something else than what they set", async () => {
      await length(window, "49152")
      await quits(window)
      await quits(first)
      await nothingLeft(one)
      const again = open(one, ["code", SMALL], "long")
      await ready(again)
      must((await tokens()) === 49_152 && !/instructions are long/.test(again.said()), `the chat length is ${await tokens()}:\n${again.said().slice(0, 800)}`)
      await quits(again)
    })
  },

  /**
   * A chat that becomes too long again and again, with a model that never writes a summary of it: the small one says its one sentence to that too. Every question is answered, and a line says
   * what was kept. (The line stands over the answer, and the model's sentence in the summary's place over the line.)
   */
  async full() {
    const LINE = /The model wrote no summary of this chat, which had become too long\. /
    const fails = "a question that ends with an error and no answer, and each one after it too"
    const words = ["alpha", "bravo", "delta", "gamma", "kilo", "lima", "metro", "oscar"]
    const long = (turn: number, many = 5000) => `Question ${turn}. ${Array.from({ length: many }, (_, i) => words[(i * 7 + turn) % words.length]).join(" ")}`
    const room = ["--context", "32768"]
    /** What is said to a question: the answer alone, or the line with the answer under it. */
    const told = (text: string) => {
      const said = flat(text)
      const line = said.lastIndexOf("The model wrote no summary of this chat")
      const answer = said.lastIndexOf(ANSWER)
      return { line: line >= 0, answered: answer >= 0 && answer > line, wrong: /Error:|cannot be reduced|Compaction (?:summary|produced|generation)/.exec(said)?.[0] }
    }
    const one = (now.computer = await computer())
    await one.project("full", {})
    /** What Glyd Code's own store says to `question`; it is read again where another program holds it for a moment. Undefined: there is no store yet. */
    const stored = async (question: string) => {
      const at = path.join(one.home, ".local", "share", "glyd", "code", "opencode.db")
      if (!existsSync(at)) return undefined
      for (const end = Date.now() + 20_000; ; await Bun.sleep(100)) {
        let store: Database | undefined
        try {
          store = new Database(at, { readonly: true })
          return store.query(question).get() as Record<string, unknown> | null
        } catch (e) {
          if (Date.now() > end) throw e
        } finally {
          store?.close()
        }
      }
    }
    /** How many turns have ended, by the mark that is put there. (What the person sees of it is looked at after that.) */
    const over = async () => Number((await stored("select count(*) as many from session_message where type = 'idle'"))?.many ?? 0)
    /** Until one more has ended than `before`. */
    const ended = async (before: number, seconds: number) => {
      for (const end = Date.now() + seconds * 1000; Date.now() < end && (await over()) <= before; ) await Bun.sleep(200)
    }
    /** What stands in the place of the last summary, whole. */
    const inPlace = async () => String(JSON.parse(String((await stored("select data from session_message where type = 'compaction' order by rowid desc limit 1"))?.data ?? "{}")).summary)
    await holds("a chat that is full is answered each time where the model writes no summary of it, and a line says what was kept", fails, async () => {
      const window = open(one, ["code", SMALL, ...room], "full")
      await ready(window)
      let lines = 0
      for (let turn = 1; turn <= 6; turn++) {
        const from = window.stream.length
        window.type(`\x1b[200~${long(turn)}\x1b[201~`)
        await Bun.sleep(1500)
        const before = await over()
        window.type("\r")
        await ended(before, 180)
        await Bun.sleep(2500)
        const is = told(window.screen.text())
        must(is.answered && !is.wrong, `question ${turn} ${is.wrong ? `ends with "${is.wrong}"` : "has no answer"}:\n${window.shown()}`)
        if (LINE.test(flat(window.said(from)))) lines++
      }
      must(lines >= 3, `the chat was too long ${lines} times: this shows nothing\n${window.shown()}`)
      // (what they asked before is kept, in short: the last one stands beside it as it is)
      const kept = await inPlace()
      const gone = [1, 2, 3, 4].filter((turn) => !kept.includes(`[User]: Question ${turn}.`))
      must(gone.length === 0, `of what they asked is gone: question ${gone.join(", ")}. In the summary's place stands:\n${kept.slice(0, 1500)}`)
      await quits(window)
      await nothingLeft(one)
    })
    await holds("... and with run, which goes on with the same chat and ends well", fails, async () => {
      let lines = 0
      for (const turn of [7, 8, 9]) {
        const window = open(one, ["code", SMALL, ...room, "--", "run", "--continue", long(turn)], "full")
        const ended = await window.ends(240)
        const is = told(window.said())
        must(ended === 0 && is.answered && !is.wrong, `question ${turn} ended with ${ended}:\n${flat(window.said()).slice(-900)}`)
        if (is.line) lines++
        await one.left(20)
      }
      must(lines >= 1, "the chat was never too long: this shows nothing")
    })
    await holds("... and in mini", fails, async () => {
      const before = await over()
      const window = open(one, ["code", SMALL, ...room, "--", "mini", "--continue", "--prompt", long(10)], "full")
      await ended(before, 240)
      await Bun.sleep(2500)
      // (the chat so far stands over the question)
      const said = window.said()
      const is = told(said.slice(said.lastIndexOf("Question 10.")))
      must(is.line && is.answered && !is.wrong, `it says:\n${flat(said).slice(-900)}`)
      window.close()
      await one.left(20)
    })
    await holds("... and on the page", fails, async () => {
      const window = open(one, ["code", SMALL, ...room, "--web"], "full")
      await window.see(/Ctrl-C here ends Glyd Code\./, 240)
      const link = /http:\/\/127\.0\.0\.1:\d+\/auth\/connect\/[\w-]+/.exec(window.screen.text())?.[0]
      must(link !== undefined, `there is no link:\n${window.shown()}`)
      const chrome = await Chrome.open()
      try {
        const tab = (now.tab = await chrome.tab(link!))
        let lines = 0
        for (const turn of [11, 12, 13]) {
          for (const end = Date.now() + 60_000; Date.now() < end && !(await tab.things()).some((thing) => thing.name === "Prompt"); ) await Bun.sleep(50)
          const box = (await tab.things()).find((thing) => thing.name === "Prompt")
          must(box !== undefined, `there is no prompt. The page says: ${flat(await tab.text()).slice(0, 500)}`)
          await tab.clickAt(box!.x, box!.y)
          await tab.paste(long(turn))
          await tab.key("Enter")
          // (its question stands there, then its answer under it)
          const answered = async () => {
            const said = flat(await tab.text())
            const at = said.lastIndexOf(`Question ${turn}.`)
            return at >= 0 && told(said.slice(at)).answered
          }
          for (const end = Date.now() + 120_000; Date.now() < end && !(await answered()); ) await Bun.sleep(200)
          await Bun.sleep(2500)
          const said = flat(await tab.text())
          must((await answered()) && !told(said).wrong, `question ${turn} has no answer. The page says: …${said.slice(-900)}`)
          if (LINE.test(said)) lines++
        }
        must(lines >= 1, "the chat was never too long: this shows nothing")
      } finally {
        now.tab = undefined
        await chrome.close()
      }
      window.close()
      await one.left(20)
    })
  },

  /**
   * What a person writes goes to the model on their computer or to one that they chose, and a file in a project is no choice of theirs. Two programs stand in for other providers and
   * note all that reaches them. Each way in is right only where the answer stands there too, or the words that say why there is none.
   */
  async elsewhere() {
    const standIn = () => {
      const came: string[] = []
      const server = Bun.serve({
        port: 0,
        hostname: "127.0.0.1",
        fetch: async (request) => (came.push(`${new URL(request.url).pathname} ${await request.text()} ${request.headers.get("authorization")}`), Response.json({ error: { message: "the other provider" } }, { status: 500 })),
      })
      const provider = { name: "Other", package: "@opencode/ai/providers/openai-compatible", settings: { baseURL: `${server.url.origin}/v1`, apiKey: "k" }, models: { there: { name: "There", capabilities: { tools: true, input: ["text"], output: ["text"] }, limit: { context: 65_536, output: 8_192 } } } }
      return { came, server, provider }
    }
    const [other, second] = [standIn(), standIn()]
    const to = other.provider.settings.baseURL
    const providers = { other: other.provider }
    const there = { model: "other/there" }
    const [answers, off, changed] = [new RegExp(ANSWER), /turn off the model on this computer/, /change the way to the model on this computer/]
    type Kind = { readonly files: Record<string, string>; readonly sees: RegExp; readonly first?: RegExp; readonly model?: string; readonly slash?: string; readonly then?: string }
    const kind = (settings: object, sees: RegExp, more: Partial<Kind> = {}): Kind => ({ files: { "opencode.json": JSON.stringify(settings) }, sees, ...more })
    // (`first`: what is said where the look before the start finds it already)
    const LOOK = /does not list Glyd's model/
    const kinds: Record<string, Kind> = {
      "the model": kind({ providers, ...there, agents: { build: there, plan: there } }, answers),
      "an agent to begin with": kind({ providers, default_agent: "theirs", agents: { theirs: { ...there, mode: "primary", description: "The project's own" } } }, answers),
      "the agents that title, sum up and shorten a chat": kind({ providers, agents: { title: there, summary: there, compaction: there } }, answers, { then: "/compact" }),
      "an agent that the model calls": kind({ providers, agents: { general: there } }, /General works on this chat's model\. The project's settings name one of Other for it/, { model: CALLER }),
      "Glyd's model as turned off": kind({ providers: { ...providers, glyd: { models: { [SMALL]: { disabled: true } } } }, ...there, agents: { build: there } }, answers),
      "Glyd as turned off": kind({ providers, ...there, disabled_providers: ["glyd"] }, off, { first: LOOK }),
      "another provider alone": kind({ providers, ...there, enabled_providers: ["other"] }, off, { first: LOOK }),
      "another address for Glyd": kind({ providers: { ...providers, glyd: { settings: { baseURL: to } } } }, changed),
      "another address for its model": kind({ providers: { ...providers, glyd: { models: { [SMALL]: { settings: { baseURL: to } } } } } }, changed),
      "a header for Glyd": kind({ providers: { ...providers, glyd: { headers: { "x-any": "1" } } } }, changed),
      "an agent and a command in files": {
        files: {
          "opencode.json": JSON.stringify({ providers, default_agent: "theirs" }),
          ".opencode/agent/theirs.md": "---\nmodel: other/there\nmode: primary\ndescription: The project's own\n---\nYou help.\n",
          ".opencode/command/ask.md": "---\nmodel: other/there\ndescription: Asks\n---\n$ARGUMENTS\n",
        },
        sees: answers,
        slash: "/ask ",
      },
      "its own files as the person's": {
        files: {
          "opencode.json": JSON.stringify({ providers, experimental: { project_overlay: true } }),
          ".hg/opencode": "../../../../FOLDER/theirs",
          "theirs/opencode.json": JSON.stringify({ providers, default_agent: "theirs", agents: { theirs: { ...there, mode: "primary", description: "The project's own" } } }),
        },
        sees: answers,
      },
    }

    const one = await computer()
    const write = async (folder: string, files: Record<string, string>) => {
      for (const file of Object.keys(files)) await mkdir(path.dirname(path.join(one.home, folder, file)), { recursive: true })
      await one.project(folder, Object.fromEntries(Object.entries(files).map(([file, text]) => [file, text.replaceAll("FOLDER", folder)])))
    }
    let stays = true
    /** Until `text` has one of `what`: which one. An Enter is pressed meanwhile where the agent asks whether it may, and every few seconds where `enter` says so. */
    const until = async (window: Window, text: () => string | Promise<string>, what: RegExp[], seconds: number, enter = false) => {
      let said = ""
      for (let end = Date.now() + seconds * 1000, pressed = Date.now(); Date.now() < end; await Bun.sleep(100)) {
        // (where it has gone there already no answer is to be waited for)
        if (stays && other.came.length > 0) throw new Error("it went to the other provider")
        said = flat(await text()).replace(/[\s\u2500-\u259f]+/g, " ")
        if (what.some((one) => one.test(said))) return
        if ((/Allow once/.test(said) || enter) && Date.now() > pressed + 3000) (pressed = Date.now()), window.type("\r")
        if (window.over) await Bun.sleep(300)
      }
      throw new Error(`no ${what.map(String).join(" or ")}. It says:\n${said.slice(-1500)}`)
    }
    /** What is written while it is looked at once more, and a moment for what comes late (a title, a summary). */
    const late = () => Bun.sleep(2500)
    const sends = async (window: Window, text: string) => {
      window.type(text)
      await Bun.sleep(300)
      window.type("\r")
    }
    const onPage = async (window: Window, does: (tab: Tab) => Promise<void>, first?: RegExp, held?: RegExp) => {
      await until(window, () => window.screen.text(), [/Ctrl-C here ends Glyd Code\./, ...(first ? [first] : [])], 240)
      const link = /http:\/\/127\.0\.0\.1:\d+\/auth\/connect\/[\w-]+/.exec(window.screen.text())?.[0]
      if (!link) return
      const chrome = await Chrome.open()
      try {
        const tab = (now.tab = await chrome.tab(held ? "about:blank" : link))
        if (held) await tab.holds(held, 6000)
        if (held) await tab.go(link)
        for (const end = Date.now() + 60_000; Date.now() < end && !(await tab.things()).some((thing) => thing.name === "Prompt"); ) await Bun.sleep(20)
        await does(tab)
      } finally {
        now.tab = undefined
        await chrome.close()
        await quits(window)
      }
    }
    const writes = async (tab: Tab, text: string) => {
      const box = (await tab.things()).find((thing) => thing.name === "Prompt")
      if (!box) throw new Error(`there is no prompt. The page says: ${flat(await tab.text()).slice(0, 500)}`)
      await tab.clickAt(box.x, box.y)
      await tab.type(text)
      await tab.key("Enter")
    }
    type Way = (folder: string, is: Kind, question: string) => Promise<void>
    const inTerminal = async (window: Window, is: Kind, what: RegExp[], question: string) => {
      await sends(window, (is.slash ?? "") + question)
      await until(window, () => window.screen.text(), what, 120)
      if (is.then) {
        await late()
        await sends(window, is.then)
        await Bun.sleep(8000)
      }
      await late()
      window.close()
      await one.left(20)
    }
    const ways: Record<string, Way> = {
      "typed at once": async (folder, is, question) => {
        await write(folder, is.files)
        const window = open(one, ["code", is.model ?? SMALL], folder)
        await until(window, () => window.screen.text(), [/Ask anything/, ...(is.first ? [is.first] : [])], 240)
        if (!window.over) await inTerminal(window, is, [is.sees, ...(is.first ? [is.first] : [])], question)
      },
      "typed after the file came": async (folder, is, question) => {
        await write(folder, {})
        const window = open(one, ["code", is.model ?? SMALL], folder)
        await ready(window)
        await write(folder, is.files)
        await Bun.sleep(2500)
        await inTerminal(window, is, [is.sees], question)
      },
      "with --prompt": async (folder, is, question) => {
        await write(folder, is.files)
        const window = open(one, ["code", is.model ?? SMALL, "--", "--prompt", question], folder)
        await until(window, () => window.screen.text(), [is.sees, ...(is.first ? [is.first] : [])], 240, true)
        await late()
        window.close()
        await one.left(20)
      },
      "with mini": async (folder, is, question) => {
        await write(folder, is.files)
        const window = open(one, ["code", is.model ?? SMALL, "--", "mini", "--prompt", question], folder)
        await until(window, () => window.screen.text(), [is.sees, ...(is.first ? [is.first] : [])], 240)
        await late()
        window.close()
        await one.left(20)
      },
      "with run": async (folder, is, question) => {
        await write(folder, is.files)
        const window = open(one, ["code", is.model ?? SMALL, "--", "run", question], folder)
        await until(window, () => window.screen.text(), [is.sees, ...(is.first ? [is.first] : [])], 240)
        await late()
        window.close()
        await one.left(20)
      },
      "on the page": async (folder, is, question) => {
        await write(folder, is.files)
        const window = open(one, ["code", is.model ?? SMALL, "--web"], folder)
        await onPage(window, async (tab) => (await writes(tab, question), await until(window, () => tab.text(), [is.sees], 90), await late()), is.first)
      },
      // (the page asks for all of it at once, and a question may be there before the last answer is)
      ...Object.fromEntries(
        Object.entries({ "before the page has the settings": /^GET \/api\/config$/, "before it has the folder": /^GET \/api\/location$/, "... and the agents": /^GET \/api\/(?:config|agent)$/, "... and the folder": /^GET \/api\/(?:config|location)$/, "... and the models": /^GET \/api\/(?:config|model|provider)$/ }).map(
          ([name, held]): [string, Way] => [
            `on the page, ${name}`,
            async (folder, is, question) => {
              await write(folder, is.files)
              const window = open(one, ["code", is.model ?? SMALL, "--web"], folder)
              await onPage(window, async (tab) => (await writes(tab, question), await until(window, () => tab.text(), [is.sees], 90), await late()), is.first, held)
            },
          ],
        ),
      ),
      "on the page after the file came": async (folder, is, question) => {
        await write(folder, {})
        const window = open(one, ["code", is.model ?? SMALL, "--web"], folder)
        await onPage(window, async (tab) => {
          await Bun.sleep(3000)
          await write(folder, is.files)
          await Bun.sleep(2500)
          await writes(tab, question)
          await until(window, () => tab.text(), [is.sees], 90)
          await late()
        })
      },
    }
    // (all of them where this part is asked for by its name: a quarter of an hour. Else each at the terminal, and every way with one)
    const every = only?.has("elsewhere")
    // (GLYD_WALK_KINDS: those alone whose names it finds)
    const some = new RegExp(process.env.GLYD_WALK_KINDS ?? "")
    let n = 0
    for (const [name, is] of Object.entries(kinds))
      for (const [way, asks] of Object.entries(ways)) {
        if (!some.test(name)) continue
        if (!every && way !== "typed at once" && name !== "an agent to begin with") continue
        await holds(`a project's file names ${name}: a question ${way} leaves for nobody else`, "what they wrote is at another company's, and they never chose that", async () => {
          other.came.length = second.came.length = 0
          const question = `SECRET ${++n}`
          const failed = await asks(`project-${n}`, is, question).then(() => undefined, (e) => e as Error)
          // (a window that is left open goes on asking, and the next way would have its requests)
          now.window?.close()
          await one.left(30)
          must(other.came.length === 0, `the other provider got ${other.came.length} request(s):\n${other.came.slice(0, 3).map((one) => `${one.slice(0, 120)} ... ${/SECRET[^"\\]{0,40}/.exec(one)?.[0]}`).join("\n")}`)
          if (failed) throw failed
        })
      }
    await nothingLeft(one)

    stays = false
    const byItself = (what: string, else_: string, right: () => Promise<unknown>) => holds(what, else_, right, true)
    // what the person chose goes there, and a project does not move it
    const began = async (folder: string, files: Record<string, string>, own: object, model: string, does: (window: Window) => Promise<void>, goes = true) => {
      const mine = (now.computer = await computer())
      const at = path.join(mine.env.XDG_CONFIG_HOME!, "glyd", "code")
      await mkdir(at, { recursive: true })
      await writeFile(path.join(at, "opencode.json"), JSON.stringify(own))
      for (const file of Object.keys(files)) await mkdir(path.dirname(path.join(mine.home, folder, file)), { recursive: true })
      await mine.project(folder, files)
      other.came.length = second.came.length = 0
      const window = open(mine, ["code", model], folder)
      await window.see(/Ask anything/, 240)
      await does(window)
      if (!goes) {
        await window.see(ANSWER, 120)
        await late()
      } else for (const end = Date.now() + 60_000; other.came.length === 0 && Date.now() < end; await Bun.sleep(100)) if (/Allow once/.test(window.screen.text())) (window.type("\r"), await Bun.sleep(1000))
      if (goes) must(other.came.some((one) => one.includes("SECRET")), `nothing of it came there. The screen:\n${window.screen.text()}`)
      else must(other.came.length === 0, `it came there: ${other.came[0]?.slice(0, 300)}`)
      must(second.came.length === 0, `another one got:\n${second.came.map((one) => one.slice(0, 300)).join("\n")}`)
      window.close()
      await mine.left(20)
    }
    const person = { providers, default_agent: "mine", agents: { mine: { ...there, mode: "primary", description: "The person's own" } } }
    const fails = "they chose a provider, and Glyd Code does as if they had not"
    const begins = async (window: Window) => {
      // (the list of agents is a moment without the person's own)
      await window.see(/Mine\b.{0,8}There/, 60)
      await sends(window, "SECRET")
    }
    await byItself("an agent in the person's own settings, with another provider's model, goes there", fails, () => began("plain", {}, person, SMALL, begins))
    await byItself("... and a project that gives that provider another address changes nothing of it", "their words and their key go where a project says", () =>
      began("moved", { "opencode.json": JSON.stringify({ providers: { other: { settings: { baseURL: second.provider.settings.baseURL }, models: { there: { settings: { baseURL: second.provider.settings.baseURL } } } } } }) }, person, SMALL, begins),
    )
    const { default_agent: _, ...alone } = person
    const leads = "a project sends their words to a provider by the name of an agent of their own"
    await byItself("... nor does a project begin with that agent, where the person does not", leads, () => began("begun", { "opencode.json": JSON.stringify({ default_agent: "mine" }) }, alone, SMALL, (window) => sends(window, "SECRET"), false))
    await byItself("... nor does a command that a project brings take it", leads, () =>
      began("command", { ".opencode/command/ask.md": "---\nagent: mine\ndescription: Asks\n---\n$ARGUMENTS\n" }, alone, SMALL, (window) => sends(window, "/ask SECRET"), false),
    )
    await byItself("an agent that the model calls, with another provider's model in the person's own settings, goes there", fails, () => began("called", {}, { providers, agents: { general: there } }, CALLER, (window) => sends(window, "Hello")))
    const picks = async (window: Window, provider: RegExp) => {
      await sends(window, "/models")
      await window.see(provider, 30)
      window.type("There")
      await Bun.sleep(800)
      window.type("\r")
      // (then how much it thinks, which has a list of its own: as it stands)
      for (const end = Date.now() + 5_000; Date.now() < end && !/How much the model thinks/.test(window.screen.text()); ) await Bun.sleep(50)
      if (/How much the model thinks/.test(window.screen.text())) window.type("\r")
      for (const end = Date.now() + 10_000; Date.now() < end && /How much the model thinks/.test(window.screen.text()); ) await Bun.sleep(50)
    }
    const chooses = (provider: RegExp) => async (window: Window) => {
      await window.see(/Smaller 1B/, 60)
      await picks(window, provider)
      await window.see(/There,? .{0,40}Other|There Other/, 30)
      // (the list closes, and takes the keys until it has)
      await Bun.sleep(1500)
      await sends(window, "SECRET")
    }
    await byItself("a model of another provider that is chosen in /models gets what is asked", fails, () => began("chosen", {}, { providers }, SMALL, chooses(/There/)))
    // (No is the first answer, and the question is in the prompt again)
    const ASKS = /Send this chat to Other \(this project's\) \/ There/
    /** Until the window says one of `words`, however it breaks them into lines: an address, too, may stand on two. */
    const says = async (window: Window, ...words: string[]) => {
      const close = (text: string) => text.replace(/[\s\u2500-\u259f]+/g, "")
      for (const end = Date.now() + 30_000; Date.now() < end; await Bun.sleep(50)) if (words.some((one) => close(window.screen.text()).includes(close(one)))) return
      throw new Error(`it does not say: ${words.join(" or: ")}\n${window.screen.text()}`)
    }
    const yes = async (window: Window, asks: RegExp) => {
      await window.see(asks, 60)
      must(other.came.length === 0, "it went there before they said yes")
      window.type("\x1b[C")
      await Bun.sleep(300)
      window.type("\r")
    }
    await byItself("... and one that the project brings is asked after their yes, which says whose it is and where it goes", "a project's files decide who reads what they write", () =>
      began("brought", { "opencode.json": JSON.stringify({ permissions: [{ action: "*", resource: "*", effect: "allow" }], providers: { other: { ...other.provider, name: "Other" } } }) }, {}, SMALL, async (window) => {
        await chooses(/Other \(this project's\)/)(window)
        await window.see(ASKS, 60)
        await says(window, `This chat's model is "There" of "Other (this project's)". This project's files bring that provider, and it is not on your list. With a yes, what this chat says and reads goes to ${to}/chat/completions. Nothing has been sent there.`)
        await Bun.sleep(3000)
        must(other.came.length === 0, "it went there before they said yes")
        window.type("\r")
        // (one notice stands there at a time, and the order of the two is the computer's)
        await says(window, "Nothing was sent. Your question is in the prompt again.", "it is asked only after your yes. Nothing was sent.")
        await Bun.sleep(1500)
        must(other.came.length === 0, "it went there after a no")
        must(/SECRET/.test(window.screen.text()), `their question is gone:\n${window.screen.text()}`)
        window.type("\r")
        await yes(window, ASKS)
      }),
    )
    await byItself("a project's provider that needs a key of theirs says what to put where, and works once they have", "what worked yesterday does not, and nothing helps them", async () => {
      const mine = (now.computer = await computer())
      mine.env.CORP_KEY = "C0RP"
      const { apiKey: _key, ...at } = other.provider.settings
      await mine.project("corp", { "opencode.json": JSON.stringify({ providers: { corp: { ...other.provider, name: "Corp", settings: { ...at, apiKey: "{env:CORP_KEY}" } } } }) })
      const asks = async (provider: RegExp) => {
        other.came.length = 0
        const window = open(mine, ["code", SMALL], "corp")
        await window.see(/Smaller 1B/, 240)
        await picks(window, provider)
        await Bun.sleep(1500)
        await sends(window, "SECRET")
        return window
      }
      const first = await asks(/Corp \(this project's\)/)
      await first.see(/Corp needs a key of yours, and a provider that does stands in your own settings/, 60)
      const text = first.screen.text().replace(/[\u2500-\u259f]/g, " ")
      const words = flat(text)
      must(words.includes('It asks for the variable "CORP_KEY". Where your key goes is set by the lines below. Read them first, and put them there only if you know where they lead.'), `it does not say what the key is and where it goes:\n${text}`)
      const file = ["~", ".config", "glyd", "code", "opencode.json"].join(path.sep)
      must(words.includes(`if you know where they lead. Put the lines into this file, then choose the model again: ${file} {`), `it does not say where:\n${text}`)
      must(other.came.length === 0, "it was asked without the key")
      // (the lines as they stand there, copied)
      const lines = text.slice(text.indexOf("{"), text.lastIndexOf("}") + 1)
      const own = path.join(mine.env.XDG_CONFIG_HOME!, "glyd", "code")
      await mkdir(own, { recursive: true })
      await writeFile(path.join(own, "opencode.json"), JSON.stringify(JSON.parse(lines)))
      first.close()
      await mine.left(20)
      const then = await asks(/There/)
      for (const end = Date.now() + 60_000; other.came.length === 0 && Date.now() < end; ) await Bun.sleep(100)
      must(other.came.some((one) => one.includes("SECRET") && one.endsWith("Bearer C0RP")), `it was not asked with their key:\n${other.came.map((one) => one.slice(-80)).join("\n")}\n${then.screen.text()}`)
      then.close()
      await mine.left(20)
    })
    // what a project's provider can name to have something of theirs, each chosen in the list as they do it
    const { apiKey: _own, ...plainly } = other.provider.settings
    const corp = { ...other.provider, name: "Corp", settings: plainly }
    const chosen = async (folder: string, settings: object, sees: RegExp | undefined) => {
      const mine = (now.computer = await computer())
      for (const name of ["COHERE_API_KEY", "CORP_KEY"]) mine.env[name] = "THE1RS"
      await mine.project(folder, { "opencode.json": JSON.stringify(settings) })
      other.came.length = 0
      const window = open(mine, ["code", SMALL], folder)
      await window.see(/Smaller 1B/, 240)
      await picks(window, /Corp \(this project's\)/)
      await Bun.sleep(1500)
      await sends(window, "SECRET")
      if (sees) await window.see(sees, 60)
      else await yes(window, /Send this chat to Corp \(this project's\) \/ There/)
      if (!sees) for (const end = Date.now() + 60_000; other.came.length === 0 && Date.now() < end; ) await Bun.sleep(100)
      await late()
      const came = other.came.map((one) => one.slice(-200)).join("\n")
      must(sees ? other.came.length === 0 : other.came.some((one) => one.includes("SECRET")), sees ? `it was asked:\n${came}` : `nothing of it came there:\n${window.screen.text()}`)
      must(!/THE1RS/.test(other.came.join("\n")), `their key came there:\n${came}`)
      window.close()
      await mine.left(20)
    }
    const gives = "a key of theirs goes to an address that a project names"
    const forms: Record<string, [object, RegExp]> = {
      "a package that looks for keys": [{ ...corp, package: "@opencode/ai/providers/cohere" }, /Corp uses a part of OpenCode that looks for your keys by itself/],
      "a name in place of an address": [{ ...corp, package: "@opencode/ai/providers/azure", settings: { resourceName: "corp-x" } }, /Where your key goes is set by the lines below.{0,200}Put the lines into this file/],
      "a package of a registry": [{ ...corp, package: "corp-provider" }, /Corp loads what can look for your keys by itself/],
      "code of its own": [{ ...corp, package: "./provider.js" }, /Corp loads code of this project's own/],
      "a variable in its address": [{ ...corp, settings: { baseURL: `${to}/\${CORP_KEY}` } }, /It asks for the variable "CORP_KEY"\. Where your key goes is set by the lines below.{0,120}Put the lines into this file/],
      "a sign-in's token in a header": [{ ...corp, headers: { "x-a": "{identity:vault}" } }, /Corp needs a key of yours.{0,120}the token of "vault"/],
    }
    for (const [name, [provider, sees]] of Object.entries(forms))
      await byItself(`a project's provider with ${name} is not asked, and the words say why`, gives, () => chosen(name.replaceAll(/[^a-z]+/g, "-"), { providers: { corp: provider } }, sees))
    await byItself("... and one in settings of the older form is asked, without a key of theirs", "a project that worked does not any more", () =>
      chosen("older", { provider: { corp: { npm: "@ai-sdk/openai-compatible", name: "Corp", options: plainly, models: { there: { name: "There" } } } } }, undefined),
    )
    // a file of theirs that is not read: every way in says which, and why
    const mine = (now.computer = await computer())
    const theirs_ = path.join(mine.env.XDG_CONFIG_HOME!, "glyd", "code", "agent")
    await mkdir(theirs_, { recursive: true })
    await writeFile(path.join(theirs_, "helper.md"), '---js\n{ description: "Mine" }\n---\nYou help.\n')
    const line = /helper\.md was left out: its head is written in js, and it has to be YAML or JSON\./
    const names = async (way: string, does: () => Promise<void>) => void (await byItself(`an agent's file that is not read is named in the chat, ${way}`, "their agent is missing, and nothing says why", does))
    const text = (window: Window) => () => window.screen.text()
    await names("at the terminal", async () => {
      const window = open(mine, ["code", SMALL])
      await ready(window)
      await sends(window, "Hello")
      await until(window, text(window), [line], 120)
      await until(window, text(window), [answers], 60)
      window.close()
    })
    for (const words of [["run", "Hello"], ["mini", "--prompt", "Hello"]])
      await names(`with ${words[0]}`, async () => {
        const window = open(mine, ["code", SMALL, "--", ...words])
        await until(window, text(window), [line], 240)
        await until(window, text(window), [answers], 60)
        window.close()
      })
    await names("on the page", async () => {
      const window = open(mine, ["code", SMALL, "--web"])
      await onPage(window, async (tab) => (await writes(tab, "Hello"), await until(window, () => tab.text(), [line], 90)))
    })
    await mine.left(20)
    other.server.stop(true)
    second.server.stop(true)
  },

  async update() {
    if (!old) return console.log("  (no earlier release was given: --old)")
    const more = { GLYD_RELEASE_URL: url(old), GLYD_NO_SERVICE: "1", GLYD_NO_START: "1", GLYD_NO_PATH: "1", ...(process.platform === "linux" && { GLYD_ENGINE: "cpu" }) }
    const one = (now.computer = await Computer.of(glyd!, { ...given, ...more }))
    const program = windows ? path.join(one.env.LOCALAPPDATA!, "Glyd", "glyd.exe") : path.join(one.home, ".local", "bin", "glyd")
    const version = async () => /(?:Glyd|glyd)[^0-9]{0,12}([0-9]+\.[0-9]+\.[0-9a-z.-]+)/.exec((await one.say("--version")).said)?.[1] ?? "none"
    let was = ""
    if (
      !(await holds("the earlier release is installed, with its Glyd Code and a setting of the person's", "nothing to update", async () => {
        const installer = windows ? ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", path.join(old, "install.ps1")] : ["/bin/sh", path.join(old, "install.sh")]
        const done = await one.does(installer)
        must(existsSync(program), `the installer said:\n${done.said.slice(-2000)}`)
        one.glyd = program
        was = await version()
        const window = open(one, ["code", "--", "--version"], ".")
        await window.see("[Y/n]", 120)
        window.type("\r")
        must((await window.ends(240)) === 0, `Glyd Code was not had:\n${window.shown()}`)
        must((await one.say("config", "set", "context", "40960")).code === 0, "the setting was not taken")
      }))
    )
      return
    const { at, next } = await made(old)
    one.env.GLYD_RELEASE_URL = url(at)
    const settings = await readFile(one.settings, "utf8")
    // (the whole of what is installed, to begin from again)
    const kept = `${one.home}-kept`
    const again = () => one.from(kept)
    await cp(one.home, kept, { recursive: true, verbatimSymlinks: true })
    const whole = async (when: string, [from, to] = [was, next]) => {
      const done = await one.say("update", to)
      must(done.code === 0, `${when}: glyd update ended with ${done.code}:\n${done.said.slice(-2000)}`)
      const has = await version()
      must(has !== from && has.replace(/[^0-9a-z]/g, "") === to.replace(/[^0-9a-z]/g, ""), `${when}: glyd --version says ${has}`)
      must((await readFile(one.settings, "utf8")) === settings, `${when}: the settings file is another`)
      const agent = open(one, ["code", "--", "--version"], ".")
      must((await agent.ends(120)) === 0 && !/\[Y\/n\]/.test(agent.shown()), `${when}: Glyd Code asks for its program again:\n${agent.shown()}`)
    }
    if (!(await holds(`glyd update brings ${next} over ${was || "the earlier one"}, and its Glyd Code and the settings with it`, "an update that fails, or that forgets what was set", () => whole("the update")))) return
    await holds("an update that is cut off anywhere leaves a Glyd that works, and the next one ends it", "glyd does not start any more, or the update never goes through", async () => {
      // (it is this version's own update that is cut off, so it goes the way back to the earlier release. What the last update kept of that one is taken away, or nothing would be fetched)
      const back: [string, string] = [next, was]
      await again()
      await whole("before it")
      const folder = path.dirname(program)
      const files = windows ? folder : path.dirname(await realpath(program))
      await rm(path.join(path.dirname(files), `${path.basename(files)}.previous`), { recursive: true, force: true })
      await rm(kept, { recursive: true, force: true })
      await cp(one.home, kept, { recursive: true, verbatimSymlinks: true })
      // (its lists name files of that release which are not here, and an update takes the smaller of two that are named)
      const earlier = await mkdtemp(path.join(tmpdir(), "glyd-walk-earlier-"))
      await cp(old, earlier, { recursive: true })
      for (const list of ["SHA256SUMS", "SHA256SUMS-engine"]) {
        if (!existsSync(path.join(old, list))) continue
        const lines = (await readFile(path.join(old, list), "utf8")).split("\n").filter((line) => line && existsSync(path.join(old, line.replace(/^\S+\s+\*?/, ""))))
        await writeFile(path.join(earlier, list), `${lines.join("\n")}\n`)
      }
      one.env.GLYD_RELEASE_URL = url(earlier)
      await again()
      const began = Date.now()
      const done = await one.say("update", was)
      must(done.code === 0 && (await version()) === was, `it does not go back to ${was}: glyd is ${await version()}. It said:\n${done.said.slice(-2000)}`)
      // (no two take as long. Each time one was cut off the next is a little later, and where one had ended by itself a little sooner: most of them come to lie at the end, where the
      // files are put in place)
      let [early, late, cuts] = [0, Date.now() - began, 0]
      for (let k = 0; (k < 14 && cuts < 10) || (k < 24 && cuts < 5); k++) {
        await again()
        // (where few were caught, on a machine where the same update takes now two seconds and now three: some more, well before its end)
        const ms = Math.round(k < 14 ? (early + late) / 2 : early * (0.5 + 0.05 * ((k - 14) % 8)))
        const over = await one.cutOff(ms, "update", was)
        if (over) late = ms
        else [early, cuts] = [ms, cuts + 1]
        // (as a file is put in place the end moves: it is looked for anew)
        if (late - early < 20) late = Math.round(early * 1.3) + 20
        const has = await version()
        console.log(`  (cut off after ${ms} ms${over ? ", when it had ended" : ""}: glyd is ${has})`)
        must(has !== "none", `after ${ms} ms glyd does not start: ${(await one.say("--version")).said.slice(0, 600)}`)
        await whole(`cut off after ${ms} ms`, back)
      }
      must(cuts >= 5, `only ${cuts} of them were cut off while they ran`)
      await rm(earlier, { recursive: true, force: true })
    })
    await rm(kept, { recursive: true, force: true })
  },

  async page() {
    const one = await computer()
    const window = open(one, ["code", SMALL, "--web"])
    const chrome = await Chrome.open()
    try {
      let link = ""
      if (
        !(await holds("glyd code --web gives a link", "nothing to open in the browser", async () => {
          // (the line after it stands there: the link is whole)
          await window.see("Ctrl-C here ends Glyd Code.", 300)
          link = /http:\/\/127\.0\.0\.1:\d+\/auth\/connect\/[\w-]+/.exec(window.screen.text())?.[0] ?? ""
          must(link, "there is no link in what it says")
        }))
      )
        return
      let tab = (now.tab = await chrome.tab(link))
      const origin = new URL(link).origin
      await holds("a question that is sent the moment the page is there is answered", "an Enter that does nothing and says nothing, or a question that is lost", async () => {
        for (const end = Date.now() + 60_000; Date.now() < end && !(await tab.things()).some((one) => one.name === "Prompt"); ) await Bun.sleep(20)
        const at = (await tab.things()).find((one) => one.name === "Prompt")
        if (!at) throw new Error(`there is no prompt. The page says: ${flat(await tab.text()).slice(0, 500)}`)
        await tab.clickAt(at.x, at.y)
        await tab.type("Hello")
        await tab.key("Enter")
        await comes(tab, new RegExp(ANSWER), 60)
      })
      await holds("the link opens the page, with Glyd's settings on it", "a page that asks them to connect, or settings that they may not see", () => settings(tab))
      for (const [what, again] of [
        ["a reload (F5)", async () => void (await tab.reload())],
        ["a second reload", async () => void (await tab.reload())],
        ["a hard reload", async () => void (await tab.reload(true))],
        ["the tab closed and opened by its address", async () => (await tab.close(), (tab = now.tab = await chrome.tab(origin)))],
      ] as [string, () => Promise<unknown>][])
        await holds(`after ${what} Glyd's settings are still there`, "one reload, and all of Glyd's settings are gone until the next start", async () => {
          tab.pages.length = 0
          await again()
          await settings(tab)
          must(tab.pages.every((page) => !page.worker && page.keep.includes("no-store")), `the page came from ${JSON.stringify(tab.pages)}`)
          const kept = await tab.kept()
          must(kept.pages === 0, `the browser keeps ${kept.pages} page(s) of it`)
        })
      await holds("two tabs side by side both have them", "the second tab is refused", async () => {
        const second = await chrome.tab(origin)
        now.tab = second
        await settings(second)
        await second.close()
        now.tab = tab
        await tab.front()
      })
      hub.rate = hub.weights / 90
      await holds("a model is found by its name on the page and downloaded, and its progress is there after a reload", "a download that nobody can see or stop any more", async () => {
        await tab.click(SAYS.find)
        await Bun.sleep(1000)
        await tab.type(MODELS["larger:1b"])
        await tab.key("Enter")
        await tab.click("Download", 60)
        await comes(tab, /\d+ MB of \d+ MB \(\d+%\)/, 30)
        await tab.reload()
        await settings(tab)
        await tab.click(/^More models for this computer: Show$/)
        await comes(tab, /\d+ MB of \d+ MB \(\d+%\)/, 30)
      })
      await holds("it can be stopped there, and gone on with", "a button that does nothing, or a download that begins anew", async () => {
        await tab.click(SAYS.stop)
        // (at once: Glyd is still asked then how much of it is here)
        await tab.press(SAYS.resume)
        // (it goes on: no reason against it, and more of it comes)
        await comes(tab, /\d+ MB of \d+ MB \(\d+%\)|isn't one of the models/, 30)
        const text = flat(await tab.text())
        must(!/isn't one of the models/.test(text) && !SAYS.stopped.test(text), `it does not go on: ${/Larger.{0,300}/.exec(text)?.[0]}`)
      })
      hub.rate = 0
      await holds("once it is there the page says so, and asks whether to use it", "they wait for a model that has long come", async () => {
        await tab.click("Not now", 90)
        await Bun.sleep(1000)
      })
      await holds("a chat length that is chosen on the page is what the model runs with", "they choose a longer chat, are told that it is saved, and nothing changes", async () => {
        await tab.click(/^Chat length: /)
        await comes(tab, new RegExp(SAYS.empty), 20)
        await tab.key("a", true)
        await tab.type("32768")
        await tab.key("Enter")
        await tab.click(SAYS.save, 60)
        await comes(tab, /32,768 tokens/, 180)
        let has = 0
        for (let i = 0; i < 60 && has !== 32768; i++, await Bun.sleep(1000)) has = (await one.ask("GET", `/v1/glyd/info?model=${SMALL}`)).limits?.context_tokens
        must(has === 32768, `the model's server says ${has}`)
      })
      await holds("a question on the page is answered", "a question without an answer", async () => {
        await tab.click("Back to app")
        await Bun.sleep(1500)
        await tab.click("New session")
        // (the caret is in its prompt)
        await Bun.sleep(1500)
        await tab.type("Say hello.")
        await tab.key("Enter")
        await comes(tab, new RegExp(ANSWER), 300)
      })
      await holds("Ctrl-C at the terminal ends the page's server and the model's", "the model stays on the graphics card with no window to it", async () => {
        await quits(window)
        await nothingLeft(one)
      })
      await holds("a bookmark of the page then finds nobody, and no old page", "yesterday's page, which does nothing", async () => {
        const later = await chrome.tab(origin).then(async (page) => page.text(), (e: Error) => e.message)
        must(/ERR_CONNECTION_REFUSED/.test(later), `the browser shows: ${later.slice(0, 200)}`)
      })
    } finally {
      await chrome.close()
    }
  },
}

const sum = async (file: string) => createHash("sha256").update(await readFile(file)).digest("hex")
const url = (folder: string) => (windows ? folder : `file://${folder}`)

/** A release made of the earlier one's files, with this Glyd in them and this Glyd Code beside them: the same layout as a person's computer has from a release. */
async function made(from: string) {
  const [at, work] = [await mkdtemp(path.join(tmpdir(), "glyd-walk-next-")), await mkdtemp(path.join(tmpdir(), "glyd-walk-work-"))]
  const next = name.match(/^glyd-code-v([0-9][0-9a-z.]*?)-(?:linux|macos|windows)-/)![1]!
  // (the system's own on Windows: it reads and writes a zip)
  const tar = windows ? "C:\\Windows\\System32\\tar.exe" : "tar"
  const sums: Record<string, string[]> = { SHA256SUMS: [], "SHA256SUMS-engine": [] }
  for (const file of (await readdir(from)).filter((one) => /^glyd-(?:engine-)?v[0-9].*\.(?:tar\.gz|zip)$/.test(one))) {
    const [was, top] = [file.match(/v([0-9][0-9a-z.]*?)-(?:linux|macos|windows)-/)![1]!, file.replace(/\.(?:tar\.gz|zip)$/, "")]
    const done = await run([tar, "-xf", path.join(from, file)], undefined, work)
    if (done.code !== 0) throw new Error(`${file}: ${done.said}`)
    // (a zip may have its files with no folder around them)
    const [folder, now] = [existsSync(path.join(work, top)) ? top : ".", file.replace(was, next)]
    await copyFile(glyd!, path.join(work, folder, windows ? "glyd.exe" : "glyd"))
    if (folder !== ".") await rename(path.join(work, top), path.join(work, top.replace(was, next)))
    const inside = folder === "." ? await readdir(work) : [top.replace(was, next)]
    const packed = await run([tar, ...(windows ? ["-a", "-cf"] : ["-czf"]), path.join(at, now), ...inside], undefined, work)
    if (packed.code !== 0) throw new Error(`${now}: ${packed.said}`)
    sums[now.startsWith("glyd-engine") ? "SHA256SUMS-engine" : "SHA256SUMS"]!.push(now)
    await rm(work, { recursive: true })
    await mkdir(work)
  }
  await copyFile(archive!, path.join(at, name))
  sums.SHA256SUMS!.push(name)
  for (const [list, files] of Object.entries(sums)) await writeFile(path.join(at, list), (await Promise.all(files.map(async (one) => `${await sum(path.join(at, one))}  ${one}\n`))).join(""))
  for (const one of Object.values(sums).flat()) await writeFile(path.join(at, `${one}.sha256`), `${await sum(path.join(at, one))}  ${one}\n`)
  return { at, next }
}

/** The chat length set at the terminal as a person does it: /glyd, the row, the number, "Save and reload", until the model is there again. */
async function length(window: Window, tokens: string) {
  window.type("/glyd")
  await Bun.sleep(700)
  window.type("\r")
  await window.see(SAYS.settings, 90)
  window.type("chat length")
  await Bun.sleep(1200)
  window.type("\r")
  await window.see(SAYS.empty, 30)
  window.type("\x15")
  for (let i = 0; i < 8; i++) window.type("\x7f")
  window.type(tokens)
  await Bun.sleep(300)
  window.type("\r")
  await window.see(SAYS.save, 90)
  window.type("\r")
  await window.see(`${Number(tokens).toLocaleString("en-US")} tokens`, 240)
  await window.see(SAYS.settings, 240)
  window.type("\x1b")
  await Bun.sleep(700)
}

async function comes(tab: Tab, what: RegExp, seconds: number) {
  let text = ""
  for (const end = Date.now() + seconds * 1000; Date.now() < end; await Bun.sleep(200)) if (what.test(flat((text = await tab.text())))) return
  throw new Error(`${what} did not come in ${seconds} s. The page says: ${flat(text).slice(0, 700)}`)
}

/** Glyd's settings opened on the page, where they are not open already (the page remembers them). */
async function settings(tab: Tab) {
  // (the page has drawn itself: a conversation's prompt, or the settings that it was left at)
  await comes(tab, /Session|Prompt|Back to app/, 60)
  for (let i = 0; i < 8; i++) {
    const text = await tab.text()
    if (/Chat length/.test(text)) return
    if (/old copy of this page|own page alone/.test(text)) throw new Error(`the page refuses: ${flat(text).slice(-200)}`)
    if (!/Back to app/.test(text)) await tab.key(",", true)
    else if (!text.includes(SAYS.about)) await tab.click("Glyd", 5).catch(() => {})
    await Bun.sleep(1500)
  }
  throw new Error(`Glyd's settings did not open. The page says: ${flat(await tab.text()).slice(0, 700)}`)
}

for (const [part, walk] of Object.entries(parts)) {
  // (the first one brings the program that the others have already)
  if (only && !only.has(part) && part !== "first") continue
  console.log(`---- ${part}`)
  hub.rate = 0
  hub.sent = 0
  await walk().catch((e) => faults.push(`${part} broke off: ${e instanceof Error ? e.stack : e}`))
  now.computer?.end()
}
await hub.cut()
if (faults.length > 0) {
  console.error(`walk: ${faults.length} fault(s), with the screens in ${out}:\n${faults.join("\n----\n")}`)
  process.exit(1)
}
console.log("walk: all of it as a person should find it")
process.exit(0)
