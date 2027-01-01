import { testRender } from "@opentui/solid"
import { expect, test } from "bun:test"
import { mkdir } from "node:fs/promises"
import path from "node:path"
import { createStore } from "solid-js/store"
import { GlydRunning } from "../../src/component/glyd-running"
import { ConfigProvider } from "../../src/config"
import { ClientContext } from "../../src/context/client"
import { DataContext } from "../../src/context/data"
import { Keymap } from "../../src/context/keymap"
import { ThemeProvider } from "../../src/context/theme"
import { ToastProvider } from "../../src/ui/toast"
import { emptyThemeSource, tmpdir } from "../fixture/fixture"
import { TestTuiContexts } from "../fixture/tui-environment"
import { createTuiResolvedConfig } from "../fixture/tui-runtime"

const shell = (id: string, command: string, seconds: number, more: object = {}) => ({
  id,
  status: "running",
  command,
  metadata: { sessionID: "ses", callID: `call-${id}`, ...more },
  time: { started: Date.now() - seconds * 1000 },
  location: { directory: "/work" },
})

test("the command that the agent waits for is shown with its time, and a key or a press stops it alone", async () => {
  await using tmp = await tmpdir()
  const state = path.join(tmp.path, "state")
  await mkdir(state, { recursive: true })
  const removed: unknown[] = []
  const [store, setStore] = createStore({ shells: [] as ReturnType<typeof shell>[], jobs: [] as object[] })
  const data = { shell: { listBySession: (id: string) => (id === "ses" ? store.shells : []) }, job: { list: () => store.jobs } }
  const client = { api: { shell: { remove: async (one: { id: string }) => (removed.push(one), setStore("shells", (all) => all.filter((each) => each.id !== one.id))) } } }
  const app = await testRender(
    () => (
      <TestTuiContexts directory={tmp.path} paths={{ home: tmp.path, state, worktree: tmp.path }}>
        <ConfigProvider config={createTuiResolvedConfig()}>
          <Keymap.Provider>
            <ThemeProvider mode="dark" source={emptyThemeSource}>
              <ToastProvider>
                <ClientContext.Provider value={client as never}>
                  <DataContext.Provider value={data as never}>
                    <text>the chat</text>
                    <GlydRunning sessionID="ses" />
                  </DataContext.Provider>
                </ClientContext.Provider>
              </ToastProvider>
            </ThemeProvider>
          </Keymap.Provider>
        </ConfigProvider>
      </TestTuiContexts>
    ),
    { width: 80, height: 12, kittyKeyboard: true, targetFps: 60 },
  )
  const sees = (...words: string[]) => app.waitForFrame((frame) => words.every((one) => frame.includes(one)), { maxPasses: 400 })
  const gone = (word: string) => app.waitForFrame((frame) => !frame.includes(word), { maxPasses: 400 })
  try {
    app.renderer.start()
    // (nothing of a quick one, nor of one that goes on in the background)
    setStore("shells", [shell("quick", "ls", 0), shell("server", "npm start", 600, { background: true })])
    expect(await sees("the chat")).not.toContain("Running")
    setStore("shells", [shell("moved", "npm run build", 300), shell("long", "cd /work && node visual.mjs", 130), shell("next", "make", 20)])
    setStore("jobs", [{ kind: "shell", shellID: "moved" }])
    await sees("Running node visual.mjs, 2:1", "ctrl+x k stop it")
    app.mockInput.pressKey("x", { ctrl: true })
    app.mockInput.pressKey("k")
    // (the next one that is waited for)
    const frame = await sees("Running make, 0:2")
    expect(removed).toEqual([{ id: "long", location: { directory: "/work" } }])
    // a press on the words
    const row = frame.split("\n").findIndex((line) => line.includes("stop it"))
    await app.mockMouse.click(frame.split("\n")[row]!.indexOf("stop it") + 1, row)
    await gone("Running")
    expect(removed).toHaveLength(2)
    // a long command leaves room for the time and the way to stop it
    setStore("shells", [shell("wide", `node ${"x".repeat(200)}`, 3_725)])
    await sees("Running node xxx", ", 1:02:0", "stop it")
  } finally {
    app.renderer.destroy()
  }
})
