import { testRender } from "@opentui/solid"
import type { McpServer } from "@opencode/client"
import { expect, test } from "bun:test"
import type { JSX } from "solid-js"
import { mkdir } from "node:fs/promises"
import path from "node:path"
import { DialogGlydToolServers } from "../../src/component/dialog-glyd-tool-servers"
import { DialogGlydTools } from "../../src/component/dialog-glyd-tools"
import { ConfigProvider } from "../../src/config"
import { Keymap } from "../../src/context/keymap"
import { ThemeProvider } from "../../src/context/theme"
import { DialogProvider, useDialog } from "../../src/ui/dialog"
import { ToastProvider } from "../../src/ui/toast"
import type { Ask } from "../../src/util/glyd-settings"
import type { App, ToolServer } from "../../src/util/glyd-tools"
import { emptyThemeSource, tmpdir } from "../fixture/fixture"
import { TestTuiContexts } from "../fixture/tui-environment"
import { createTuiResolvedConfig } from "../fixture/tui-runtime"

const app = (name: string, title: string, more: Partial<App>): App => ({ name, title, what: "a coding agent", group: "here", at: `~/bin/${name}`, connected: false, update: false, words: "Not connected.", does: [{ do: "connect", label: "Connect" }], file: "~/f", lines: null, start: null, ...more })
const codex = app("codex", "Codex CLI", {})
const some = [
  app("pi", "Pi", { connected: true, words: "Connected to org/m.", does: [{ do: "works", label: "Test" }, { do: "disconnect", label: "Disconnect" }], start: "pi --provider glyd" }),
  codex,
  app("anthropic", "Claude Code", { words: "Set up Claude Code yourself with these lines.", does: [], lines: "export ANTHROPIC_BASE_URL=http://127.0.0.1:11434\nclaude\n" }),
  app("openai", "OpenAI SDKs", { group: "other", does: [], lines: "export A=b\n" }),
  app("kilo", "Kilo Code", { group: "missing", at: null }),
]
const list = { words: "Apps you connect use your models.", tools: some }

/** `open` in a window, with `answer` in Glyd's place, and what it was asked. */
async function screen(open: (ask: Ask) => () => JSX.Element, answer: (body: any) => unknown, height = 44) {
  const tmp = await tmpdir()
  const state = path.join(tmp.path, "state")
  await mkdir(state, { recursive: true })
  const asked: any[] = []
  const copied: string[] = []
  const clipboard = { read: async () => undefined, write: async (text: string) => void copied.push(text) }
  let dialog!: ReturnType<typeof useDialog>
  function Open() {
    dialog = useDialog()
    return <text>behind</text>
  }
  const app = await testRender(
    () => (
      <TestTuiContexts directory={tmp.path} paths={{ home: tmp.path, state, worktree: tmp.path }} clipboard={clipboard}>
        <ConfigProvider config={createTuiResolvedConfig()}>
          <Keymap.Provider>
            <ThemeProvider mode="dark" source={emptyThemeSource}>
              <ToastProvider>
                <DialogProvider>
                  <Open />
                </DialogProvider>
              </ToastProvider>
            </ThemeProvider>
          </Keymap.Provider>
        </ConfigProvider>
      </TestTuiContexts>
    ),
    { width: 110, height, kittyKeyboard: true, targetFps: 60 },
  )
  app.renderer.start()
  await app.waitForFrame((frame) => frame.includes("behind"))
  dialog.replace(
    open(async (body: any) => {
      asked.push(body)
      const said = answer(body)
      return typeof said === "string" ? { trouble: said } : { said }
    }),
  )
  return {
    app,
    asked,
    /** What was copied, once something was. */
    copied: async () => {
      for (let at = 0; at < 400 && copied.length === 0; at++) await Bun.sleep(5)
      return copied
    },
    sees: (...words: string[]) => app.waitForFrame((frame) => words.every((one) => frame.includes(one)), { maxPasses: 400 }),
    down: (times: number) => {
      for (let at = 0; at < times; at++) app.mockInput.pressArrow("down")
    },
    enter: () => app.mockInput.pressEnter(),
    async [Symbol.asyncDispose]() {
      app.renderer.destroy()
      await tmp[Symbol.asyncDispose]()
    },
  }
}

const tools = (ask: Ask) => () => <DialogGlydTools model="org/m" back={() => <text>the settings</text>} ask={ask} />

test("the apps that are here come first, and what is not installed is folded", async () => {
  await using it = await screen(tools, () => list)
  const frame = await it.sees("On this computer", "Pi", "Connected", "Codex CLI", "Not connected", "Set up yourself", "1 more app")
  expect(frame.indexOf("Pi")).toBeLessThan(frame.indexOf("Codex CLI"))
  expect(it.asked).toEqual([{ do: "tools", model: "org/m" }])
  it.down(4)
  it.enter()
  await it.sees("hide")
})

test("an app is connected after the yes to the lines that were shown", async () => {
  let sum = "1"
  let done = false
  await using it = await screen(tools, (body) => {
    if (body.do === "tools") return list
    if (body.yes?.will !== sum) return { ask: true, changed: body.yes !== undefined, words: ["Connect Codex CLI to org/m? Glyd creates ~/f with these lines."], label: "Connect", change: ["+ model = \"org/m\"", `+ sum ${sum}`], shown: { will: sum } }
    done = true
    return { ask: false, done: true, words: ["Codex CLI is connected to org/m."], start: "codex --profile glyd" }
  })
  await it.sees("Codex CLI")
  it.down(1)
  it.enter()
  await it.sees("Not connected.", "Connect", "Back")
  it.enter()
  await it.sees("Glyd creates ~/f", "+ model = \"org/m\"", "+ sum 1", "Not now")
  // (the file is another one by the time of the yes)
  sum = "2"
  it.enter()
  await it.sees("Something has changed since you were asked.", "+ sum 2")
  expect(done).toBe(false)
  it.enter()
  await it.sees("Codex CLI is connected to org/m.", "Start it with: codex --profile glyd", "Copy the command", "Back")
  // (the command is copied, and what it says stays)
  it.enter()
  expect(await it.copied()).toEqual(["codex --profile glyd"])
  await it.sees("Start it with: codex --profile glyd")
  expect(it.asked.slice(1)).toEqual([
    { do: "connect", tool: "codex", model: "org/m" },
    { do: "connect", tool: "codex", model: "org/m", yes: { will: "1" } },
    { do: "connect", tool: "codex", model: "org/m", yes: { will: "2" } },
  ])
  it.down(1)
  it.enter()
  await it.sees("On this computer")
})

test("the answers stay in sight below a file of many lines, in a small window too", async () => {
  const words = ["Connect Codex CLI to org/m? Glyd adds these lines to ~/f. Everything else in it stays as it is, and a copy of the file is kept next to it.", "This window has its own copy of the model in memory. If there isn't room for two, Codex CLI can use it once you close Glyd Code."]
  for (const height of [28, 40, 60]) {
    await using it = await screen(tools, (body) => (body.do === "tools" ? list : { ask: true, words, label: "Connect it", change: Array.from({ length: 45 }, (_, at) => `+ line ${at}`), shown: {} }), height)
    await it.sees("Codex CLI")
    it.down(1)
    it.enter()
    await it.sees("Not connected.")
    it.enter()
    await it.sees("Connect Codex CLI to org/m?", "+ line 0", "page up and page down", "Connect it", "Not now")
  }
})

test("where Glyd has to run in the background first, one way leads on to the lines", async () => {
  let runs = false
  let looks = 0
  const first = { do: "mend", mend: "login", on: true, yes: { port: 11434 } }
  await using it = await screen(tools, (body) => {
    if (body.do === "tools") return list
    if (body.do === "connect" && !runs) return { ask: true, first, words: ["To connect Codex CLI, Glyd needs to run in the background.", "Set up Glyd to start when you log in?"], label: "Set up", change: [] }
    if (body.do === "connect") return { ask: true, words: ["Connect Codex CLI?"], label: "Connect", change: ["+ x"], shown: {} }
    if (body.mend) return { mend: "login", running: true, words: ["Setting it up"] }
    runs = looks++ > 0
    return { mend: "login", running: !runs, done: runs, words: [runs ? "It runs." : "Setting it up"] }
  })
  await it.sees("Codex CLI")
  it.down(1)
  it.enter()
  await it.sees("Connect", "Back")
  it.enter()
  await it.sees("needs to run in the background", "Set up", "Not now")
  it.enter()
  await it.sees("Setting it up")
  // (not back to the list: on to the lines)
  await it.sees("Connect Codex CLI?", "+ x")
  expect(it.asked.filter((one) => one.do === "mend")[0]).toEqual(first)
})

test("an app with no button has its lines, and one that is connected can be tested and taken back", async () => {
  let looks = 0
  await using it = await screen(tools, (body) => {
    if (body.do === "tools") return list
    if (body.do === "works") return looks++ > 0 ? { running: false, good: true, words: "Pi works with this model." } : { running: true, words: "Asking the model the way Pi does." }
    return { ask: true, words: ["Disconnect Pi? ~/f goes back to exactly what it was."], label: "Disconnect", change: ["- x"], shown: {} }
  })
  await it.sees("Claude Code")
  it.down(2)
  it.enter()
  await it.sees("yourself with these lines", "export ANTHROPIC_BASE_URL=http://127.0.0.1:11434", "Copy the lines", "Back")
  it.enter()
  expect(await it.copied()).toEqual(["export ANTHROPIC_BASE_URL=http://127.0.0.1:11434\nclaude"])
  it.down(1)
  it.enter()
  await it.sees("On this computer")
  await using one = await screen(tools, (body) => {
    if (body.do === "tools") return list
    if (body.do === "works") return looks++ > 0 ? { running: false, good: true, words: "Pi works with this model." } : { running: true, words: "Asking the model the way Pi does." }
    return { ask: true, words: ["Disconnect Pi? ~/f goes back to exactly what it was."], label: "Disconnect", change: ["- x"], shown: {} }
  })
  await one.sees("Pi")
  one.enter()
  await one.sees("Start it with: pi --provider glyd", "Copy the command", "Test", "Disconnect")
  one.enter()
  expect(await one.copied()).toEqual(["pi --provider glyd"])
  one.down(1)
  one.enter()
  await one.sees("Asking the model the way Pi does.")
  await one.sees("Pi works with this model.")
  one.enter()
  await one.sees("Test", "Disconnect")
  one.down(2)
  one.enter()
  await one.sees("exactly what it was", "- x", "Not now")
})

const files: ToolServer = { name: "files", on: true, kind: "command", line: "npx -y @a/server-files /srv", variables: ["TOKEN"], headers: [] }
const runs: readonly McpServer[] = [
  { name: "files", status: { status: "failed", error: "it ended" } },
  { name: "ours", status: { status: "connected" } },
] as never

const toolServers = (ask: Ask) => () => <DialogGlydToolServers now={() => runs} more={(name) => <text>{`more of ${name}`}</text>} back={() => <text>the settings</text>} ask={ask} />

test("a tool server shows its whole command and the names of what it is given, and is turned off", async () => {
  let on = true
  await using it = await screen(toolServers, (body) => {
    if (body.do === "tool_servers") return { servers: [{ ...files, on }] }
    on = false
    return { ask: false, done: true, words: ["files is off."] }
  })
  await it.sees("Add a tool server", "files", "Failed", "ours", "From this project or an add-on")
  it.down(1)
  it.enter()
  await it.sees("npx -y @a/server-files /srv", "given: TOKEN (values hidden)", "See what went wrong", "Turn off", "Remove")
  it.down(1)
  it.enter()
  await it.sees("Add a tool server", "Off")
  expect(it.asked[1]).toEqual({ do: "tool_server", change: "off", name: "files" })
})

test("one is added after the yes to its whole command, on or off", async () => {
  const long = `npx -y @a/server-files ${"/srv/a-long-folder".repeat(20)}`
  await using it = await screen(toolServers, (body) => {
    if (body.do === "tool_servers") return { servers: [] }
    if (body.name === "taken") return "There's already a tool server called taken. Choose another name."
    if (!body.yes) return { ask: true, words: ["Add files?", "It runs as you."], line: body.what, variables: [], headers: [], ways: [{ label: "Add", on: true }, { label: "Add, but leave it off", on: false }], shown: { name: body.name } }
    return { ask: false, done: true, words: ["files is added, and off."] }
  })
  await it.sees("Add a tool server", "Back")
  it.enter()
  await it.sees("Enter the command that starts it")
  await it.app.mockInput.typeText(long)
  it.enter()
  // (a name for it is there already)
  await it.sees("Give it a short name", "files")
  it.enter()
  const frame = await it.sees("Add files?", "It runs as you.", "Add, but leave it off", "Not now")
  // (the whole of it, over as many lines as it takes)
  expect(frame.replace(/[\s│┃]+/g, "")).toContain(long.replace(/\s+/g, ""))
  it.down(1)
  it.enter()
  await it.sees("Add a tool server", "Back", "From this project or an add-on")
  expect(it.asked.filter((one) => one.yes)).toEqual([{ do: "tool_server", change: "add", what: long, name: "files", yes: { name: "files" }, on: false }])
})
