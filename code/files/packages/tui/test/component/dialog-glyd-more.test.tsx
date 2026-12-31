import { InputRenderable } from "@opentui/core"
import { testRender } from "@opentui/solid"
import { expect, test } from "bun:test"
import { mkdir } from "node:fs/promises"
import path from "node:path"
import { DialogGlydMore } from "../../src/component/dialog-glyd-more"
import { ConfigProvider } from "../../src/config"
import { Keymap } from "../../src/context/keymap"
import { ThemeProvider } from "../../src/context/theme"
import { DialogProvider, useDialog } from "../../src/ui/dialog"
import { ToastProvider } from "../../src/ui/toast"
import { emptyThemeSource, tmpdir } from "../fixture/fixture"
import { TestTuiContexts } from "../fixture/tui-environment"
import { createTuiResolvedConfig } from "../fixture/tui-runtime"

const model = { id: "qwen4:35b-a3b:wren", repo: "Qwen/Qwen4-35B-A3B", released: "2026-11-01", bytes: 19_500_000_000, into: "~/models", takes: "26 minutes at 100 Mbit/s", runs: "on the graphics card" }

test("a download is said yes to with its size, and once it is over the keys are the prompt's again", async () => {
  await using tmp = await tmpdir()
  const state = path.join(tmp.path, "state")
  await mkdir(state, { recursive: true })
  let dialog!: ReturnType<typeof useDialog>
  let prompt!: InputRenderable
  let yes = 0
  function Prompt() {
    dialog = useDialog()
    return <input ref={(one: InputRenderable) => (prompt = one)} focused />
  }
  const app = await testRender(
    () => (
      <TestTuiContexts directory={tmp.path} paths={{ home: tmp.path, state, worktree: tmp.path }}>
        <ConfigProvider config={createTuiResolvedConfig()}>
          <Keymap.Provider>
            <ThemeProvider mode="dark" source={emptyThemeSource}>
              <ToastProvider>
                <DialogProvider>
                  <Prompt />
                </DialogProvider>
              </ToastProvider>
            </ThemeProvider>
          </Keymap.Provider>
        </ConfigProvider>
      </TestTuiContexts>
    ),
    { width: 100, height: 30, kittyKeyboard: true, targetFps: 60 },
  )
  app.renderer.start()
  try {
    await app.waitFor(() => app.renderer.currentFocusedRenderable === prompt)
    const ask = () => dialog.replace(() => <DialogGlydMore model={model} onYes={() => (yes++, dialog.replace(() => <text>it comes</text>))} />)
    // no: nothing is downloaded
    ask()
    await app.waitForFrame((frame) => frame.includes("Download Qwen 4 35B, small?") && frame.includes("19.5 GB to download into ~/models"))
    app.mockInput.pressEscape()
    await app.waitFor(() => app.renderer.currentFocusedRenderable === prompt)
    expect(yes).toBe(0)
    // yes: the download's window takes its place, and at its end the prompt has the keys
    ask()
    await app.waitForFrame((frame) => frame.includes("Download Qwen 4 35B, small?"))
    app.mockInput.pressEnter()
    await app.waitForFrame((frame) => frame.includes("it comes"))
    expect([yes, app.renderer.currentFocusedRenderable === prompt]).toEqual([1, false])
    dialog.clear()
    await app.waitFor(() => app.renderer.currentFocusedRenderable === prompt)
    await app.mockInput.typeText("hello")
    expect(prompt.value).toBe("hello")
  } finally {
    app.renderer.destroy()
  }
})
