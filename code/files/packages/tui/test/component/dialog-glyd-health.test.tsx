import { testRender } from "@opentui/solid"
import { expect, test } from "bun:test"
import { mkdir } from "node:fs/promises"
import path from "node:path"
import { DialogGlydHealth } from "../../src/component/dialog-glyd-health"
import { ConfigProvider } from "../../src/config"
import { Keymap } from "../../src/context/keymap"
import { ThemeProvider } from "../../src/context/theme"
import { DialogProvider, useDialog } from "../../src/ui/dialog"
import { ToastProvider } from "../../src/ui/toast"
import type { Health } from "../../src/util/glyd-settings"
import { emptyThemeSource, tmpdir } from "../fixture/fixture"
import { TestTuiContexts } from "../fixture/tui-environment"
import { createTuiResolvedConfig } from "../fixture/tui-runtime"

const cut = { file: "models--org--one-8b/blobs/aa.incomplete", model: "org/one-8b", words: "3 GB, last written to 3 days ago.", free: true, resume: true }
const fine: Health = {
  running: false,
  title: "Everything is fine",
  why: null,
  wrong: [],
  fine: ["Processor", "Graphics card"],
  downloads: [],
  update: { words: "This is Glyd 0.48.0.", mend: "look", label: "Look for a newer one" },
  login: { on: false, words: "Other programs can use Glyd's models where its background service runs." },
  mending: null,
}
const two: Health = {
  ...fine,
  title: "2 things to look at",
  wrong: [
    { id: "service", title: "Background service", words: "It is set up, and does not run.", todo: null, detail: "", mend: "start", label: "Start it" },
    { id: "driver", title: "Driver of the graphics card", words: "The driver is older than Glyd needs.", todo: "Update the driver.", detail: "CUDA 12.2", mend: null, label: null },
  ],
}

/** The screen with `answer` in Glyd's place, and what it was asked. */
async function screen(answer: (body: any) => unknown) {
  const tmp = await tmpdir()
  const state = path.join(tmp.path, "state")
  await mkdir(state, { recursive: true })
  const asked: any[] = []
  let dialog!: ReturnType<typeof useDialog>
  function Open() {
    dialog = useDialog()
    return <text>behind</text>
  }
  const app = await testRender(
    () => (
      <TestTuiContexts directory={tmp.path} paths={{ home: tmp.path, state, worktree: tmp.path }}>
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
    { width: 110, height: 44, kittyKeyboard: true, targetFps: 60 },
  )
  app.renderer.start()
  await app.waitForFrame((frame) => frame.includes("behind"))
  const ask = async (body: any) => {
    asked.push(body)
    const said = answer(body)
    return typeof said === "string" ? { trouble: said } : { said }
  }
  dialog.replace(() => <DialogGlydHealth back={() => <text>the settings</text>} ask={ask} />)
  return {
    app,
    asked,
    // (the screen asks again twice a second: that is more frames than are waited for by themselves)
    sees: (...words: string[]) => app.waitForFrame((frame) => words.every((one) => frame.includes(one)), { maxPasses: 400 }),
    down: (times: number) => {
      for (let at = 0; at < times; at++) app.mockInput.pressArrow("down")
    },
    async [Symbol.asyncDispose]() {
      app.renderer.destroy()
      await tmp[Symbol.asyncDispose]()
    },
  }
}

test("a line for all, what is fine folded under it", async () => {
  let looks = 0
  await using it = await screen(() => (looks++ === 0 ? { ...fine, running: true, title: "Glyd looks how this computer stands", login: null, fine: [] } : fine))
  await it.sees("Glyd looks how this computer stands", "looking")
  const frame = await it.sees("Everything is fine", "Version", "Start at login", "Records", "What is fine", "2 things")
  expect(frame).not.toContain("To look at")
  expect(frame).not.toContain("Processor")
  expect(it.asked.slice(0, 2)).toEqual([{ do: "health", begin: true }, { do: "health" }])
  it.down(1)
  it.app.mockInput.pressEnter()
  await it.sees("Processor", "Graphics card", "hide")
})

test("what is wrong has one button, and nothing is done before the yes to what was shown", async () => {
  let port = 11434
  let mended = false
  await using it = await screen((body) => {
    if (body.do === "health") return mended ? fine : two
    if (body.yes?.port !== port) return { running: false, ask: true, words: [`It starts on port ${port}.`], label: "Start it", shown: { port } }
    mended = true
    return { running: false, done: true, words: ["The background service runs."] }
  })
  await it.sees("2 things to look at", "Background service", "Start it", "Driver of the graphics card", "what to do")
  it.down(1)
  it.app.mockInput.pressEnter()
  await it.sees("It starts on port 11434.", "Not now")
  // (it is another one by the time of the yes: the person is asked again)
  port = 11500
  it.app.mockInput.pressEnter()
  await it.sees("This has changed since you were asked.", "It starts on port 11500.")
  expect(mended).toBe(false)
  it.app.mockInput.pressEnter()
  await it.sees("Everything is fine")
  expect(it.asked.filter((one) => one.do === "mend")).toEqual([
    { do: "mend", mend: "start" },
    { do: "mend", mend: "start", yes: { port: 11434 } },
    { do: "mend", mend: "start", yes: { port: 11500 } },
  ])
  // (and what is found is looked for anew)
  expect(it.asked.at(-1)).toEqual({ do: "health", begin: true })
})

test("where Glyd cannot mend it, the person reads what they can do", async () => {
  await using it = await screen(() => two)
  await it.sees("Driver of the graphics card")
  it.down(2)
  it.app.mockInput.pressEnter()
  await it.sees("The driver is older than Glyd needs.", "Update the driver.", "For those who know: CUDA 12.2", "Back")
  expect(it.asked).toHaveLength(1)
})

test("an update is followed to its end, and says that Glyd Code has to be opened again", async () => {
  const waits: Health = { ...fine, update: { words: "Glyd 9.9.9 is downloaded and waits.", mend: "install", label: "Put it in place" } }
  const words = ["Putting Glyd 9.9.9 in place"]
  let looks = 0
  await using it = await screen((body) => {
    if (body.do === "health") return waits
    if (!body.mend) return looks++ < 1 ? { mend: "install", running: true, words } : { mend: "install", running: false, done: true, words: ["Glyd 9.9.9 is in place. Close Glyd Code and open it again to use it."] }
    return body.yes ? { running: true, words } : { running: false, ask: true, words: ["Glyd 9.9.9 takes the place of 0.48.0."], label: "Put it in place", shown: { version: "9.9.9" } }
  })
  await it.sees("Everything is fine", "Put it in place")
  it.down(2)
  it.app.mockInput.pressEnter()
  await it.sees("takes the place of 0.48.0")
  it.app.mockInput.pressEnter()
  await it.sees("Putting Glyd 9.9.9 in place", "it goes on")
  await it.sees("Close Glyd Code and open it again")
})

test("a download that was cut off is gone on with or removed, by the file that was shown", async () => {
  const some: Health = {
    ...fine,
    title: "One thing to look at",
    wrong: [{ id: "unfinished", title: "Downloads that were cut off", words: "They take room on your disk.", todo: null, detail: "", mend: "downloads", label: "Show them" }],
    downloads: [cut, { ...cut, file: "x/blobs/b.incomplete", free: false, resume: false, words: "It may be going on now." }],
  }
  await using it = await screen((body) => (body.do === "health" ? some : { running: false, ask: true, words: ["3 GB are free then."], label: "Remove", shown: {} }))
  await it.sees("Downloads that were cut off", "Show them")
  it.down(1)
  it.app.mockInput.pressEnter()
  await it.sees("choose", "left alone")
  it.app.mockInput.pressEnter()
  await it.sees("org/one-8b", "Go on with the download", "Remove what has come")
  it.down(1)
  it.app.mockInput.pressEnter()
  await it.sees("3 GB are free then.", "Not now")
  expect(it.asked.at(-1)).toEqual({ do: "mend", mend: "downloads", files: [cut.file] })
})

test("the records are shown, and trouble in Glyd's words", async () => {
  await using it = await screen((body) => (body.do === "health" ? fine : { files: [{ name: "service-a.log", lines: ["glyd: first", "glyd: last"], left_out: 2 }] }))
  await it.sees("Records")
  it.down(4)
  it.app.mockInput.pressEnter()
  await it.sees("service-a.log", "glyd: last", "glyd: first")
  await using none = await screen(() => "This model runs in a server of its own.")
  await none.sees("Health", "This model runs in a server of its own.", "Back")
})
