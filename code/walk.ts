// The way of somebody who has just put Glyd on this computer, walked as they walk it, on Linux, on a Mac and on Windows: at the terminal and on the page in a real Chrome.
//
//   bun walk.ts GLYD ARCHIVE MODEL [OUT] [--only NAME,NAME] [--old FOLDER]
//
// GLYD: a glyd with the engine; ARCHIVE: the Glyd Code of the same version (build.sh); MODEL: a folder with a small model that can be served (glyd-engine logitsmodel qwen35 DIR
// --servable). No graphics card is needed, and nothing is asked of the network: a server on this computer stands in for the Hugging Face Hub (hub.ts), a folder for the release.
// --old: a folder with an earlier release's files for this system and its installer (install.sh, install.ps1), from which Glyd is updated.
// Each check has what a person would see were it not so. Where one fails, OUT has the terminal's screen, all that was written to it, the page's picture and the logs.
import { createHash } from "node:crypto"
import { existsSync } from "node:fs"
import { copyFile, cp, mkdir, mkdtemp, readdir, readFile, rename, rm, stat, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import path from "node:path"
import { Chrome, type Tab } from "./chrome"
import { ANSWER, EDIT, gguf, Hub, MODELS, tiny, WRITER, WRITES } from "./hub"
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
async function holds(what: string, else_: string, right: () => Promise<unknown>) {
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
await tiny(path.join(release, "writer"), model, EDIT)
const hub = await Hub.of(model, path.join(release, "tiny"), path.join(release, "writer"))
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
  await window.see(/(?:Larger|Smaller) 1B/, 60)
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

  /** Somebody who has run models with Ollama and LM Studio until now. */
  async moving() {
    const one = await computer()
    const template = (JSON.parse(await readFile(path.join(release, "tiny", "tokenizer_config.json"), "utf8")) as { chat_template: string }).chat_template
    const [file, store, lm] = [gguf(template), path.join(one.home, ".ollama", "models"), path.join(one.home, ".lmstudio", "models", "maker", "Small-mlx")]
    const sum = createHash("sha256").update(file).digest("hex")
    const manifest = path.join(store, "manifests", "registry.ollama.ai", "library", "small")
    for (const folder of [path.join(store, "blobs"), manifest]) await mkdir(folder, { recursive: true })
    await writeFile(path.join(store, "blobs", `sha256-${sum}`), file)
    await writeFile(path.join(manifest, "latest"), JSON.stringify({ schemaVersion: 2, layers: [{ mediaType: "application/vnd.ollama.image.model", digest: `sha256:${sum}`, size: file.length }] }))
    await cp(path.join(release, "tiny"), lm, { recursive: true })
    const theirs = async () => (await Promise.all([store, lm].map(async (at) => (await readdir(at, { recursive: true })).toSorted().join("\n")))).join("\n")
    const before = await theirs()
    const asked_ = hub.asked.length
    await holds("glyd alone offers the models that are here already, before any download", "a download of gigabytes, though Ollama has a model that runs", async () => {
      const window = open(one, [])
      await window.see("Which one? [1]", 120)
      const text = window.shown()
      must(/ollama:small:latest +Ollama, /.test(text) && /maker\/Small-mlx +LM Studio, /.test(text), `it does not list both:\n${text}`)
      must(hub.asked.length === asked_, `the Hub was asked: ${hub.asked.slice(asked_).join(", ")}`)
      const at = /(\d) +ollama:small:latest/.exec(text)![1]
      window.type(`${at}\r`)
      await window.see(/>>>|\/bye/, 120)
      window.type("Say hello.\r")
      await window.see(ANSWER, 120)
      window.type("/bye\r")
      await window.ends(60)
      must(hub.asked.length === asked_, `the Hub was asked: ${hub.asked.slice(asked_).join(", ")}`)
    })
    await holds("the next time it opens that one and asks nothing", "the same question at every start", async () => {
      const window = open(one, [])
      await window.see(/>>>|\/bye/, 120)
      must(!/Which one/.test(window.said()) && /ollama:small:latest is opened, the model of the last time/.test(window.said()), window.shown())
      window.type("/bye\r")
      await window.ends(60)
      await nothingLeft(one)
    })
    let window = open(one, ["code"])
    await holds("glyd code offers them too, and the one that is chosen answers", "a coding agent that wants gigabytes first", async () => {
      await window.see("Which one? [1]", 120)
      const at = /(\d) +maker\/Small-mlx/.exec(window.shown())?.[1]
      must(at, `LM Studio's is not listed:\n${window.shown()}`)
      window.type(`${at}\r`)
      await window.see(/Ask anything/, 240)
      await asked(window, "Say hello.")
      must(hub.sent < HEAD, `${hub.sent} bytes of a model came down`)
    })
    await holds("the others stand in Glyd Code's list of models, and answer when they are chosen", "one model alone, and no way to the others", async () => {
      const list = (await one.ask("GET", "/v1/models")).data as { id: string; status: string }[]
      must(["ollama:small:latest", "maker/Small-mlx"].every((id) => list.some((m) => m.id === id)), `the service has ${JSON.stringify(list)}`)
      window.type("/models")
      await Bun.sleep(700)
      window.type("\r")
      await window.see(/Search models|To download/i, 60)
      window.type("ollama")
      await window.see(/ollama:small/i, 20)
      await Bun.sleep(700)
      window.type("\r")
      await Bun.sleep(1500)
      const from = window.stream.length
      await asked(window, "And who answers now?", 600)
      const now_ = ((await one.ask("GET", "/v1/models")).data as { id: string; status: string }[]).find((m) => m.status === "loaded" && m.id === "ollama:small:latest")
      must(now_, `Ollama's is not the one that answered:\n${window.said(from)}`)
    })
    await holds("a model of another program is not Glyd's to remove", "their Ollama has lost a model", async () => {
      const gone = await one.ask("DELETE", "/api/delete", { model: "ollama:small:latest" })
      must(/remove it in Ollama/.test(JSON.stringify(gone)), `it says ${JSON.stringify(gone)}`)
      must((await theirs()) === before, `their folders have changed:\n${await theirs()}`)
      must(createHash("sha256").update(await readFile(path.join(store, "blobs", `sha256-${sum}`))).digest("hex") === sum, "Ollama's file is another")
    })
    await quits(window)
    await nothingLeft(one)
    const fresh = await computer()
    await cp(store, path.join(fresh.home, ".ollama", "models"), { recursive: true })
    await holds("d leads to the download that suits this computer, which is asked about", "no way to a better model than the old one", async () => {
      window = open(fresh, [])
      await window.see("Which one? [1]", 120)
      window.type("d\r")
      await window.see(/\[Y\/n/, 120)
      must(/download of [\d.]+ [GM]B/.test(flat(window.shown())), `the question does not say how large:\n${window.shown()}`)
      window.type("n\r")
      await window.ends(30)
      must(hub.sent < HEAD, `${hub.sent} bytes of a model came down`)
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
   * The first ten minutes, step by step, from the line that installs Glyd to a coding agent's first edit: how long a person waits at each, and what comes over the network meanwhile; of the
   * release in --old too, where it is given. The line is as fast as it goes here and the model as small as one can be, so the seconds are Glyd's own and this computer's: a real
   * download and a real model come on top.
   */
  async minutes() {
    type Step = { step: string; ms: number; first: number; bytes: number }
    const size = async (folder: string, of: RegExp) => (await Promise.all((await readdir(folder)).filter((name) => of.test(name)).map(async (name) => (await stat(path.join(folder, name))).size))).reduce((all, one) => all + one, 0)
    const walked = async (program: string, more: Record<string, string>, bytes: number) => {
      const steps: Step[] = []
      let [since, sent, first] = [Date.now(), hub.sent, 0]
      let window: Window | undefined
      let from = 0
      const begin = (next?: Window) => ([since, sent, first, window, from] = [Date.now(), hub.sent, 0, next ?? window, next ? 0 : (window?.stream.length ?? 0)])
      // (what a person sees first, be it a line or a mark that turns)
      const until = async (what: string | RegExp, seconds: number) => {
        const end = { over: false }
        const looks = (async () => {
          while (!end.over && !first) {
            if ((window?.stream.length ?? 0) > from) first = Date.now() - since
            await Bun.sleep(10)
          }
        })()
        await window!.see(what, seconds).finally(() => (end.over = true))
        await looks
      }
      const took = (step: string, bytes = hub.sent - sent) => {
        steps.push({ step, ms: Date.now() - since, first: first || Date.now() - since, bytes })
        begin()
      }
      // (nothing of Glyd's is on this computer yet)
      const one = (now.computer = await Computer.of(program, { ...given, ...more }))
      begin((now.window = one.open([])))
      await until(/\[Y\/n/, 120)
      took("glyd: what it offers, and its question")
      // (the small one: what a large one thinks about is the model's own time)
      window!.type("m\r")
      await window!.see("Which one is downloaded?", 60)
      const at = /(\d) +smaller:1b/.exec(window!.shown())![1]
      begin()
      window!.type(`${at}\r`)
      await until(/>>>|\/bye/, 300)
      took("the model, once its files are here: checked and loaded")
      window!.type("Say hello.\r")
      await until(ANSWER, 120)
      took("the first answer")
      window!.type("/bye\r")
      await window!.ends(60)
      begin((now.window = one.open(["code", WRITER])))
      await until("[Y/n]", 120)
      took("glyd code: its question")
      window!.type("\r")
      await until(/Glyd Code works on|Ask anything/, 300)
      took("Glyd Code, once it is here: unpacked; its model loaded", bytes)
      await until(/Ask anything/, 240)
      took("Glyd Code's screen")
      window!.type("Write a file that says hello.")
      await Bun.sleep(300)
      begin()
      window!.type("\r")
      const file = path.join(one.home, "work", WRITES.file)
      for (const end = Date.now() + 300_000; !existsSync(file); await Bun.sleep(20)) {
        // (where the agent may not write by itself the person is asked)
        if (/Allow once/.test(window!.screen.text())) window!.type("\r")
        must(Date.now() < end && !window!.over, `no file came:\n${window!.shown()}`)
      }
      took("the question read, and the file written")
      must((await readFile(file, "utf8")).trim() === WRITES.text, "the file says something else")
      window!.type("\x1b")
      await Bun.sleep(300)
      window!.type("\x1b")
      await Bun.sleep(1000)
      await quits(window!)
      begin((now.window = one.open(["code"])))
      await until(/Ask anything/, 240)
      took("glyd code the next day, to its screen")
      await quits(window!)
      await nothingLeft(one)
      return steps
    }
    const installed = async (by: string) => {
      const more = { GLYD_RELEASE_URL: url(old!), GLYD_NO_SERVICE: "1", GLYD_NO_START: "1", GLYD_NO_PATH: "1", ...(process.platform === "linux" && { GLYD_ENGINE: "cpu" }) }
      const one = (now.computer = await Computer.of(glyd!, { ...given, ...more }))
      const began = Date.now()
      const done = await one.does(windows ? ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", by] : ["/bin/sh", by])
      const program = windows ? path.join(one.env.LOCALAPPDATA!, "Glyd", "glyd.exe") : path.join(one.home, ".local", "bin", "glyd")
      must(done.code === 0 && existsSync(program), done.said.slice(-2000))
      const ms = Date.now() - began
      return { program, steps: [{ step: "installed: checked, unpacked, in its place", ms, first: ms, bytes: await size(old!, /^glyd-(?:v|core|engine|backend).*\.(?:tar\.gz|zip)$/) }] as Step[] }
    }
    const installer = windows ? "install.ps1" : "install.sh"
    const columns: [name: string, steps: Step[]][] = []
    if (old)
      await holds("from the line that installs the earlier release to its agent's first edit", "a wait with nothing said", async () => {
        const { program, steps } = await installed(path.join(old, installer))
        columns.push(["before", [...steps, ...(await walked(program, { GLYD_RELEASE_URL: url(old) }, await size(old, /^glyd-code-.*\.(?:tar\.gz|zip)$/)))]])
      })
    await holds("from the line that installs Glyd to a coding agent's first edit", "a wait with nothing said", async () => {
      const steps = old ? (await installed(path.join(import.meta.dir, "..", "scripts", installer))).steps : []
      columns.push(["now", [...steps, ...(await walked(glyd!, {}, (await stat(archive!)).size))]])
    })
    const seconds = (ms: number) => (ms / 1000).toFixed(1).padStart(6)
    const names = [...new Set(columns.flatMap(([, steps]) => steps.map((one) => one.step)))]
    const wide = Math.max(...names.map((name) => name.length))
    console.log(`  ${"".padEnd(wide)}  ${columns.map(([name]) => `${name}: first sign, done, network`.padEnd(32)).join("")}`)
    for (const name of names) {
      const cell = (steps: Step[]) => {
        const one = steps.find((step) => step.step === name)
        return (one ? `${seconds(one.first)} s ${seconds(one.ms)} s ${one.bytes > 50_000 ? `${(one.bytes / 1e6).toFixed(1).padStart(7)} MB` : ""}` : "").padEnd(32)
      }
      console.log(`  ${name.padEnd(wide)}  ${columns.map(([, steps]) => cell(steps)).join("")}`)
    }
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
    const whole = async (when: string) => {
      const done = await one.say("update", next)
      must(done.code === 0, `${when}: glyd update ended with ${done.code}:\n${done.said.slice(-2000)}`)
      const has = await version()
      must(has !== was && has.replace(/[^0-9a-z]/g, "") === next.replace(/[^0-9a-z]/g, ""), `${when}: glyd --version says ${has}`)
      must((await readFile(one.settings, "utf8")) === settings, `${when}: the settings file is another`)
      const agent = open(one, ["code", "--", "--version"], ".")
      must((await agent.ends(120)) === 0 && !/\[Y\/n\]/.test(agent.shown()), `${when}: Glyd Code asks for its program again:\n${agent.shown()}`)
    }
    if (!(await holds(`glyd update brings ${next} over ${was || "the earlier one"}, and its Glyd Code and the settings with it`, "an update that fails, or that forgets what was set", () => whole("the update")))) return
    await holds("an update that is cut off anywhere leaves a Glyd that works, and the next one ends it", "glyd does not start any more, or the update never goes through", async () => {
      await again()
      const began = Date.now()
      await one.say("update", next)
      // (no two take as long. Each time one was cut off the next is a little later, and where one had ended by itself a little sooner: most of them come to lie at the end, where the
      // files are put in place)
      let [early, late, cuts] = [0, Date.now() - began, 0]
      for (let k = 0; k < 14 && cuts < 10; k++) {
        await again()
        const ms = Math.round((early + late) / 2)
        const over = await one.cutOff(ms, "update", next)
        if (over) late = ms
        else [early, cuts] = [ms, cuts + 1]
        // (as a file is put in place the end moves: it is looked for anew)
        if (late - early < 20) late = Math.round(early * 1.3) + 20
        const has = await version()
        console.log(`  (cut off after ${ms} ms${over ? ", when it had ended" : ""}: glyd is ${has})`)
        must(has !== "none", `after ${ms} ms glyd does not start: ${(await one.say("--version")).said.slice(0, 600)}`)
        await whole(`cut off after ${ms} ms`)
      }
      must(cuts >= 5, `only ${cuts} of them were cut off while they ran`)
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
        await comes(tab, SAYS.stopped, 20)
        hub.rate = 0
        await tab.click(SAYS.resume)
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
