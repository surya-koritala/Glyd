import { expect, mock, test } from "bun:test"
import { readFileSync } from "node:fs"
import path from "node:path"

// The page's own part of Glyd (packages/desktop/plugins/glyd) beside stand-ins for the page: its settings are drawn with every group open and every button pressed, by a person who
// says yes, by one who says no, and with a Glyd that refuses. It is a script that only the built page runs, so nothing else would see it stop.
const dir = path.join(import.meta.dir, "../../desktop/plugins/glyd")
const texts: Record<string, string> = JSON.parse(readFileSync(path.join(dir, "locales/en.json"), "utf8"))

type Node = { readonly args: readonly any[] }
const isNode = (value: unknown): value is Node => typeof value === "object" && value !== null && Array.isArray((value as any).args)

let begin: (ctx: unknown) => void = () => {}
const drawing = new Set(["init.js", "running.js", "settings.js", "health.js", "tools.js"].flatMap((name) => [...readFileSync(path.join(dir, name), "utf8").matchAll(/\bui\.(\w+)\(/g)].map((one) => one[1]!)))
mock.module("@opencode/ui", () => Object.fromEntries([...drawing].map((name) => [name, (...args: unknown[]) => ({ args })])))
mock.module("@opencode/plugin", () => ({ defineWindow: (start: typeof begin) => (begin = start) }))

const signal = () => {
  const heard: ((...args: unknown[]) => void)[] = []
  return { Connect: (one: (typeof heard)[number]) => void heard.push(one), Fire: (...args: unknown[]) => heard.forEach((one) => one(...args)) }
}

const row = (part: string, key: string, more: object = {}) => ({
  key, part, flag: "--flag", title: key, text: "What it does.", choices: null, entry: "a number", value: null, shown: "1", source: "default", held: null, default: "1", changed: false, ...more,
})
const group = (id: string) => ({ id, title: id, text: "What is in it.", rows: [row(id, `${id}_set`, { source: "Set in your settings file", changed: true }), row(id, `${id}_held`, { held: "Not here." })] })
const first = { id: "model", title: "This model: m", text: "", first: true, rows: [row("model.own", "context"), row("model.own", "level", { choices: [{ value: "wren", label: "Small" }] })] }

const app = (name: string, more: object) => ({ name, title: name, what: "An app.", group: "here", at: "~/bin", connected: false, update: false, words: "Not connected.", does: [{ do: "connect", label: "Connect" }], file: "~/f", lines: null, start: null, ...more })
// (Glyd does not run in the background at first: that comes before the first app is connected)
let background = false
// (a model that another window downloads, and how often Glyd was asked to look anew at how it stands)
let coming = true
let looks = 0
// (a download whose rest comes at once)
let way = "stopped"
let last = false

/** What Glyd says to each question of the page. */
const answers: Record<string, (asked: any) => unknown> = {
  show: () => ({ parts: [first, group("answers"), group("network")], all: "All settings", back: "All back", last: "Kept.", try: { title: "Find the best", text: "Tries.", label: "Start" } }),
  fits: () => ({ context: { words: "Up to 65,536 fit." } }),
  file: () => ({ changed: false }),
  load: () => ({ words: "loaded" }),
  unload: () => ({ words: "out" }),
  check: () => ({ ask: true, again: true, words: "To change this", ways: [{ when: "after", label: "Save" }] }),
  save: () => ({ words: "Saved", again: true }),
  defaults: (asked) => (asked.yes ? { words: "done", again: true } : { words: "These go back", label: "All back" }),
  models: () => ({ size: "5 GB", data: [{ id: "m", size: "3 GB", status: "loaded", pinned: false }, { id: "helper", own: true, from: "m", size: "", status: "unloaded", pinned: true }, { id: "late", size: "1 GB", status: "unloaded", pinned: false, part: coming }] }),
  remove: (asked) => (asked.yes ? { words: "gone", done: true } : { words: "It takes 3 GB", label: "Remove" }),
  own: (asked) => (asked.yes ? { words: "made", done: true } : { words: "There is one", label: "Replace" }),
  more: () => ({ looking: false, models: [{ id: "n", title: "N", size: "1 GB", takes: "a minute", runs: "on the card", about: "org/n" }], download: { model: "n", here: 1e9, all: 2e9, state: way, kept: 9e8 } }),
  look: () => ({ id: "org/x", title: "X", size: "1 GB", takes: "a minute", runs: "on the card", about: "org/x" }),
  pull: () => ((way = last ? "done" : way), {}),
  health: (asked) => ((looks += asked.begin ? 1 : 0), {
    running: false, title: "2 things need your attention", why: null, fine: ["Processor"], mending: null, login: { on: false, words: "Not at login." }, update: { words: "Glyd 9 is out.", mend: "download", label: "Download" },
    wrong: [
      { id: "service", title: "Background service", words: "It does not run.", todo: null, detail: "", mend: "start", label: "Start" },
      { id: "driver", title: "Driver", words: "It's old.", todo: "Update it.", detail: "12.2", mend: null, label: null },
      { id: "unfinished", title: "Cut off", words: "They take room.", todo: null, detail: "", mend: "downloads", label: "Show" },
    ],
    downloads: [{ file: "a", model: "org/a", words: "3 GB", free: true, resume: true }, { file: "b", model: "org/b", words: "2 GB", free: true, resume: false }],
  }),
  // (asked about, then at work, then done)
  mend: (asked) => (asked.mend === "login" && asked.yes && (background = true), asked.mend === undefined ? { running: false, done: true, words: ["Done."] } : asked.yes ? { running: true, words: ["At work"] } : { running: false, ask: true, words: ["This is done."], label: "Do it", shown: { a: 1 } }),
  logs: () => ({ files: [{ name: "service.log", lines: ["glyd: one"], left_out: 2 }] }),
  tools: () => ({
    words: "Apps you connect use your models.",
    tools: [
      app("pi", { connected: true, words: "Connected to m.", start: "pi --provider glyd", does: [{ do: "works", label: "Test" }, { do: "switch", label: "Use this chat's model" }, { do: "disconnect", label: "Disconnect" }] }),
      app("codex", { update: true, words: "Needs an update: another port." }),
      app("claude", { does: [], lines: "export A=b\n" }),
      app("sdk", { group: "other", does: [], lines: "export A=b\n" }),
      app("kilo", { group: "missing", at: null }),
    ],
  }),
  connect: (asked) =>
    !background
      ? { ask: true, first: { do: "mend", mend: "login", on: true, yes: { port: 1 } }, words: ["It has to run in the background.", "Set it up?"], label: "Set up", change: [] }
      : asked.yes
        ? { ask: false, done: true, words: ["Connected."], start: "codex --profile glyd" }
        : { ask: true, words: ["Connect it?"], label: "Connect", change: ["+ a", "+ b"], shown: { a: 1 } },
  disconnect: (asked) => (asked.yes ? { ask: false, done: true, words: ["Disconnected."] } : { ask: true, words: ["Disconnect it?"], label: "Disconnect", change: ["- a"], shown: { a: 2 } }),
  works: (asked) => (asked.begin ? { running: true, words: "Asking the model" } : { running: false, good: true, words: "It works." }),
  tool_servers: () => ({ servers: [{ name: "files", on: true, kind: "command", line: "npx files", variables: ["TOKEN"], headers: [] }, { name: "site", on: false, kind: "address", line: "https://a.example", variables: [], headers: [] }] }),
  tool_server: (asked) =>
    asked.yes || asked.change === "off"
      ? { ask: false, done: true, words: ["Done."] }
      : { ask: true, words: ["Add it?", "It runs as you."], line: "npx files", variables: ["TOKEN"], headers: [], ways: asked.change === "add" ? [{ label: "Add", on: true }, { label: "Leave it off", on: false }] : [{ label: "Turn on", on: true }], shown: { a: 3 } },
  try: (asked) => (asked.answer ? { words: "Written" } : { running: asked.begin === true, found: !asked.begin, words: ["1 of 4"], choices: [{ when: "1", label: "Use 1" }] }),
}

test("the page's settings of Glyd are drawn, and every button of theirs does its work", async () => {
  const wrong: string[] = []
  const told = (where: string) => (error: any) => void wrong.push(`${where}: ${error?.stack ?? error}`)
  const run = async (where: string, work: () => unknown) => {
    try {
      await work()
    } catch (error) {
      told(where)(error)
    }
  }
  ;(globalThis as any).task = { spawn: (work: () => unknown) => void run("task", work), wait: (seconds: number) => Bun.sleep(seconds === 2 ? 500 : 1) }
  let mode = "yes"
  let taken = 0
  let typed = 0
  const asked = new Set<string>()
  const copied = new Set<string>()
  const questions: string[] = []
  // (the commands of the server's list: what the agent waits for, a quick one, a person's own, one of another conversation, and two that go on in the background)
  const ran = (id: string, seconds: number, metadata: object) => ({ id, status: "running", command: `cd /w && node ${id}.js`, metadata: { sessionID: "s", callID: id, ...metadata }, time: { started: Date.now() - seconds * 1000 } })
  let shells = [ran("quick", 0, {}), ran("own", 900, { callID: undefined }), ran("other", 900, { sessionID: "o" }), ran("server", 900, { background: true }), ran("moved", 900, {}), ran("long", 130, {})]
  const lines: string[] = []
  const pages: any[] = []
  const slots: any[] = []
  const speeds: unknown[] = []
  const commands: any[] = []
  const nothing = () => {}
  const services: Record<string, unknown> = {
    I18n: {
      Number: String,
      T: (key: string, values: Record<string, unknown> = {}) => {
        if (texts[key] === undefined) wrong.push(`${key}: no such text`)
        return String(texts[key]).replace(/\{\{(\w+)\}\}/g, (_, name) => (values[name] === undefined && wrong.push(`${key}: no ${name}`), String(values[name])))
      },
    },
    Server: {
      Connected: signal(),
      OnEvent: signal,
      EncodeUri: encodeURIComponent,
      RequestAsync: async (method: string, path: string) => {
        if (method === "DELETE") {
          lines.push(path)
          shells = shells.filter((one) => !path.startsWith(`/api/shell/${one.id}?`))
          return { ok: true, status: 204 }
        }
        return { ok: true, status: 200, json: { data: path.startsWith("/api/shell?") ? shells : [{ kind: "shell", shellID: "moved" }] } }
      },
      RpcAsync: async (id: string, method: string, input: unknown) => {
        if (id === "glyd") return { ok: true, json: { output: method === "models" ? [{ id: "m", level: "wren", here: true, state: "ready", window: 65_536, held: 4e9, cards: 1, card: 5e10 }] : { now: 42.4, last: 40 } } }
        asked.add(method)
        if (method === "models") await Bun.sleep(5)
        const refused = mode === "refused" && !["show", "file", "models", "more"].includes(method)
        return { ok: true, json: { output: refused ? { trouble: "no" } : { said: answers[method]!(input) } } }
      },
    },
    Sessions: { Routed: () => ({ id: "s", directory: "/w", busy: true, providerId: "glyd" }), RoutedChanged: signal() },
    Composer: { Model: () => ({ providerId: "glyd", modelId: "m", variant: "thinking" }), PickerChanged: signal(), TextChanged: signal(), SetText: nothing, Focus: nothing, SetModel: nothing },
    Models: { List: () => ["m", "helper"].map((modelId) => ({ providerId: "glyd", modelId, name: `${modelId}, small` })) },
    Dialog: {
      AnyOpen: () => false,
      AlertAsync: async () => {},
      ConfirmAsync: async (one: { title: string }) => (questions.push(one.title), mode !== "no"),
      // (whoever is refused gives up after a while)
      PromptAsync: async (one: { body: string }) => {
        if (mode === "no" || (mode === "refused" && typed++ % 3 === 2)) return null
        // (a tool server by its address too, with a key and with what is none)
        if (one.body === texts["servers.what"]) return taken++ % 2 ? "npx files" : "https://a.example/mcp"
        if (one.body === texts["servers.header"]) return ["Authorization: Bearer k", "", "typed"][typed++ % 3]
        return "typed"
      },
      SelectAsync: async (one: { options: { value: string }[] }) => (mode === "no" ? null : one.options[taken++ % one.options.length]!.value),
    },
    Toast: { Success: nothing, Info: nothing, Error: nothing },
    System: { CopyText: (text: string) => copied.add(text) },
    Layout: { OpenSettings: nothing },
    Theme: { AnswerSpeed: (on?: boolean) => (speeds.push(on), on ?? true) },
  }
  const disposing = signal()
  require(path.join(dir, "init.js"))
  begin({
    GetService: (name: string) => services[name],
    CreateSignal: signal,
    Disposing: disposing,
    AddSlot: (one: unknown) => slots.push(one),
    AddCommand: (one: unknown) => commands.push(one),
    AddSettingsPage: (one: unknown) => (pages.push(one), { Withdraw: nothing }),
  })
  await Bun.sleep(30)
  const drawn = (target?: string) => pages.at(-1).render({}, { target })
  const presses = (node: unknown): (readonly [string, () => unknown])[] => {
    if (Array.isArray(node)) return node.flatMap(presses)
    if (!isNode(node)) return []
    const props = node.args[0] ?? {}
    const own = [props.onPress, props.onToggle, props.onChange && (() => props.onChange(props.options ? { value: props.options[0].value } : { checked: !props.checked }))].filter((one) => typeof one === "function")
    return [...own.map((one) => [String(props.key), one] as const), ...node.args.flatMap(presses)]
  }
  // (what is over the row that a search shows is all there with the first that is drawn: what came later would push the row out of sight)
  const keys = (node: unknown): unknown[] => (Array.isArray(node) ? node.flatMap(keys) : isNode(node) ? [node.args[0]?.key, ...node.args.flatMap(keys)] : [])
  let first: unknown[] = []
  for (let at = 0; at < 200 && !first.includes("glyd-first"); at++) {
    first = keys(drawn("glyd-answers"))
    await Bun.sleep(1)
  }
  expect(first).toContain("glyd-first")
  expect(first).toContain("glyd-held-list")
  // the command that is waited for stands above the message box, with its time, and is stopped alone; the quick one is the next, and says nothing yet
  const above = () => JSON.stringify(slots.find((slot) => slot.id === "state").render({}, {}) ?? null)
  for (let at = 0; at < 400 && !above().includes("node long.js"); at++) await Bun.sleep(5)
  expect(above()).toContain("Running node long.js")
  expect(above()).toMatch(/"2:1\d"/)
  await presses(slots.find((slot) => slot.id === "state").render({}, {})).find(([key]) => key === "running-stop")![1]()
  for (let at = 0; at < 400 && above().includes("node long.js"); at++) await Bun.sleep(5)
  expect(above()).not.toContain("Running")
  expect(lines).toEqual(["/api/shell/long?location%5Bdirectory%5D=%2Fw"])
  // once the download of another window has ended, Health looks anew: what it told of it is over
  const before = looks
  expect(before).toBeGreaterThan(0)
  coming = false
  for (let at = 0; at < 400 && looks === before; at++) await Bun.sleep(5)
  expect(looks).toBe(before + 1)
  // a stopped download that is whole before anybody has seen it run again: the person is asked whether to use the model all the same
  const press = async (key: string) => {
    for (let at = 0; at < 400 && !presses(drawn("glyd-get")).some(([one]) => one === key); at++) await Bun.sleep(5)
    await presses(drawn("glyd-get")).find(([one]) => one === key)![1]()
  }
  last = true
  await press("n-get")
  const here = texts["more.here"]!.replace("{{model}}", "N")
  for (let at = 0; at < 400 && !questions.includes(here); at++) await Bun.sleep(5)
  expect(questions).toContain(here)
  last = false
  way = "stopped"
  let pressed = 0
  for (mode of ["yes", "no", "refused"])
    for (let round = 0; round < 4; round++)
      for (const [key, press] of new Map([...presses(drawn()), ...slots.flatMap((slot) => presses(slot.render({}, {})))])) {
        pressed++
        await run(key, press)
        await Bun.sleep(3)
      }
  // (what a search finds leads to a row that can be drawn, and each command runs)
  for (const entry of pages.at(-1).entries) await run(entry.id, () => drawn(entry.id))
  for (const command of commands) await run(command.id, () => command.run())
  await Bun.sleep(50)
  disposing.Fire()
  expect(wrong).toEqual([])
  expect(pressed).toBeGreaterThan(100)
  expect(speeds).toContain(false)
  // (what starts a connected app, the same right after it was connected, and the lines for one that has no button)
  expect([...copied].sort()).toEqual(["codex --profile glyd", "export A=b", "pi --provider glyd"])
  expect([...asked].sort()).toEqual(Object.keys(answers).sort())
}, 60_000)
