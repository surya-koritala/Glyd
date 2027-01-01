// The Chrome that is on this computer, steered as a person uses it: tabs, clicks, keys and the wheel, and what is on the page, by its own debugging protocol. Nothing is
// installed for it. CHROME names another one (a Chromium).
import { existsSync } from "node:fs"
import { mkdtemp, readFile, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import path from "node:path"

const PLACES = {
  darwin: ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/Applications/Chromium.app/Contents/MacOS/Chromium"],
  win32: ["C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe", "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe", "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe"],
  linux: ["/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"],
} as Record<string, string[]>

/** Something on the page that has a name: what it is, the name, and its middle. */
export type Thing = { what: string; name: string; x: number; y: number; w: number; h: number }

type Wait = { done: (value: any) => void; wrong: (error: Error) => void }

export class Chrome {
  private next = 1
  private readonly waits = new Map<number, Wait>()
  readonly heard: ((method: string, params: any, session: string | undefined) => void)[] = []

  private constructor(
    private readonly child: Bun.Subprocess,
    private readonly line: WebSocket,
  ) {
    line.onmessage = (event) => {
      const said = JSON.parse(String(event.data)) as { id?: number; result?: unknown; error?: { message: string }; method?: string; params?: unknown; sessionId?: string }
      if (said.id === undefined) return this.heard.forEach((one) => one(said.method!, said.params, said.sessionId))
      const wait = this.waits.get(said.id)
      this.waits.delete(said.id)
      if (said.error) wait?.wrong(new Error(said.error.message))
      else wait?.done(said.result)
    }
    line.onclose = () => this.waits.forEach((wait) => wait.wrong(new Error("the browser is gone")))
  }

  static async open() {
    const program = [process.env.CHROME, ...(PLACES[process.platform] ?? [])].find((one) => one && existsSync(one))
    if (!program) throw new Error("no Chrome on this computer: CHROME names one")
    const folder = await mkdtemp(path.join(tmpdir(), "glyd-chrome-"))
    // (a machine without a graphics card draws with the processor)
    const words = ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${folder}`, "--no-first-run", "--no-default-browser-check", "--disable-background-networking", "--disable-component-update", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--window-size=1280,860", ...(process.platform === "linux" ? ["--no-sandbox"] : []), "about:blank"]
    const child = Bun.spawn([program, ...words], { stdout: "ignore", stderr: "ignore" })
    const at = path.join(folder, "DevToolsActivePort")
    for (let i = 0; i < 600 && !(existsSync(at) && (await readFile(at, "utf8")).includes("\n")); i++) {
      if (child.exitCode !== null) throw new Error(`Chrome ended with ${child.exitCode}`)
      await Bun.sleep(100)
    }
    const [port, way] = (await readFile(at, "utf8")).trim().split("\n")
    const line = new WebSocket(`ws://127.0.0.1:${port}${way}`)
    await new Promise((done, wrong) => ((line.onopen = done), (line.onerror = () => wrong(new Error("Chrome does not answer")))))
    return new Chrome(child, line)
  }

  send(method: string, params: object = {}, sessionId?: string): Promise<any> {
    const id = this.next++
    return new Promise((done, wrong) => {
      this.waits.set(id, { done, wrong })
      this.line.send(JSON.stringify({ id, method, params, ...(sessionId && { sessionId }) }))
    })
  }

  /** A tab at `url`, as a person opens one: by its address, a bookmark or a link. */
  async tab(url: string) {
    const { targetId } = await this.send("Target.createTarget", { url: "about:blank" })
    const { sessionId } = await this.send("Target.attachToTarget", { targetId, flatten: true })
    const tab = new Tab(this, targetId, sessionId)
    await tab.start()
    await tab.go(url)
    return tab
  }

  async close() {
    await this.send("Browser.close").catch(() => {})
    await Promise.race([this.child.exited, Bun.sleep(5000)])
    this.child.kill()
  }
}

const KEYS: Record<string, { code: string; n: number; text?: string }> = {
  Enter: { code: "Enter", n: 13, text: "\r" },
  Escape: { code: "Escape", n: 27 },
  Backspace: { code: "Backspace", n: 8 },
  ",": { code: "Comma", n: 188 },
  a: { code: "KeyA", n: 65 },
}

export class Tab {
  /** What the page's programs wrote to the console, and what went wrong in them. */
  readonly console: string[] = []
  /** The answers the page got for itself: from whom, and whether a browser may keep it. */
  readonly pages: { worker: boolean; keep: string }[] = []

  constructor(
    private readonly chrome: Chrome,
    private readonly target: string,
    private readonly session: string,
  ) {}

  private send = (method: string, params: object = {}) => this.chrome.send(method, params, this.session)

  async start() {
    this.chrome.heard.push((method, params, session) => {
      if (session !== this.session) return
      if (method === "Runtime.exceptionThrown") this.console.push(String(params.exceptionDetails?.exception?.description ?? params.exceptionDetails?.text))
      if (method === "Network.responseReceived" && params.type === "Document") {
        const keep = Object.entries(params.response.headers as Record<string, string>).find(([name]) => name.toLowerCase() === "cache-control")?.[1] ?? ""
        this.pages.push({ worker: params.response.fromServiceWorker === true, keep })
      }
    })
    await Promise.all(["Page.enable", "Runtime.enable", "Network.enable"].map((one) => this.send(one)))
    await this.send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 860, deviceScaleFactor: 1, mobile: false })
  }

  async go(url: string) {
    const { errorText } = await this.send("Page.navigate", { url })
    if (errorText) throw new Error(`${new URL(url).origin}: ${errorText}`)
  }
  /** Holds the page's own requests back that `which` finds (`GET /api/config`), each for `ms`, as on a computer that is busy. Said before the page is opened. */
  async holds(which: RegExp, ms: number) {
    this.chrome.heard.push((method, params, session) => {
      if (session !== this.session || method !== "Fetch.requestPaused") return
      const late = which.test(`${params.request.method} ${new URL(params.request.url).pathname}`) ? ms : 0
      setTimeout(() => void this.send("Fetch.continueRequest", { requestId: params.requestId }).catch(() => {}), late)
    })
    await this.send("Fetch.enable", { patterns: [{ urlPattern: "*", requestStage: "Request" }] })
  }
  reload = (all = false) => this.send("Page.reload", { ignoreCache: all })
  /** In front, as the tab is that a person looks at. */
  front = () => this.send("Page.bringToFront")
  close = () => this.chrome.send("Target.closeTarget", { targetId: this.target })
  /** Whether a store of the browser holds a page, and the workers it has. */
  kept = () =>
    this.run<{ pages: number; workers: number }>(`(async () => {
      let pages = 0
      for (const name of await caches.keys()) for (const key of await (await caches.open(name)).keys())
        if (((await (await caches.open(name)).match(key))?.headers.get("content-type") ?? "").includes("html")) pages++
      return { pages, workers: (await navigator.serviceWorker.getRegistrations()).length }
    })()`)

  async run<T>(program: string): Promise<T> {
    const { result, exceptionDetails } = await this.send("Runtime.evaluate", { expression: program, awaitPromise: true, returnByValue: true })
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text)
    return result.value as T
  }

  address = () => this.run<string>("location.href")
  // (a page that is just being left has no text)
  text = () => this.run<string>("document.body?.innerText ?? ''").catch(() => "")

  /** What has a name on the page, in its order. */
  things = () =>
    this.run<Thing[]>(`[...document.querySelectorAll("[role],button,input,a,h1,h2,h3,p,span")].flatMap((one) => {
      const name = (one.getAttribute("aria-label") || one.innerText || "").trim().replace(/\\s+/g, " ")
      const at = one.getBoundingClientRect()
      return name && at.width > 0 ? [{ what: (one.getAttribute("role") || one.tagName).toLowerCase(), name, x: at.x + at.width / 2, y: at.y + at.height / 2, w: at.width, h: at.height }] : []
    })`).catch(() => [] as Thing[])

  private mouse = (type: string, x: number, y: number, more: object = {}) => this.send("Input.dispatchMouseEvent", { type, x, y, ...more })

  async clickAt(x: number, y: number) {
    // (a hand arrives from somewhere, and stays a moment)
    await this.mouse("mouseMoved", x - 6, y - 3)
    await Bun.sleep(60)
    await this.mouse("mouseMoved", x, y)
    await Bun.sleep(60)
    await this.mouse("mousePressed", x, y, { button: "left", clickCount: 1 })
    await Bun.sleep(40)
    await this.mouse("mouseReleased", x, y, { button: "left", clickCount: 1 })
  }

  /** The first thing of this name that can be pressed, once it stands still, with the wheel where it is out of the window. */
  async find(name: string | RegExp, seconds = 20): Promise<Thing> {
    const is = (thing: Thing) => (typeof name === "string" ? thing.name === name : name.test(thing.name)) && /^(button|a|tab|option|link|menuitem|combobox|switch|radio|checkbox|textbox)$/.test(thing.what)
    let before: Thing | undefined
    for (const end = Date.now() + seconds * 1000; Date.now() < end; await Bun.sleep(150)) {
      const thing = (await this.things()).find(is)
      if (thing && before && Math.abs(thing.y - before.y) < 1 && Math.abs(thing.x - before.x) < 1) {
        if (thing.y > 160 && thing.y < 840) return thing
        if (thing.x < 400 || (thing.y >= 0 && thing.y < 40)) return thing
        // (the page has the wheel's place from the mouse's last movement)
        await this.mouse("mouseMoved", 797, 498)
        await this.mouse("mouseMoved", 800, 500)
        await this.mouse("mouseWheel", 800, 500, { deltaX: 0, deltaY: Math.round(thing.y - 480) })
        await Bun.sleep(500)
        before = undefined
        continue
      }
      before = thing
    }
    const all = (await this.things()).filter((one) => /^(button|a|tab|option|link|menuitem|combobox|switch|radio|checkbox|textbox)$/.test(one.what)).map((one) => `${one.name.slice(0, 60)} (${Math.round(one.x)},${Math.round(one.y)})`)
    throw new Error(`nothing on the page that can be pressed is called ${name}. There are: ${all.join("; ")}`)
  }

  async click(name: string | RegExp, seconds?: number) {
    const thing = await this.find(name, seconds)
    await this.clickAt(thing.x, thing.y)
    return thing
  }

  /** The button of this name pressed in the moment that it is there, as a person does who had the mouse on it already: `click` waits until the page stands still. */
  async press(name: RegExp, seconds = 20) {
    const pressed = await this.run<boolean>(`(async () => {
      const is = new RegExp(${JSON.stringify(name.source)})
      for (const end = Date.now() + ${seconds * 1000}; Date.now() < end; await new Promise((again) => setTimeout(again, 5))) {
        const one = [...document.querySelectorAll("button")].find((one) => is.test((one.getAttribute("aria-label") || one.innerText).trim()))
        if (one) return one.click(), true
      }
      return false
    })()`)
    if (!pressed) throw new Error(`no button is called ${name}. The page says: ${(await this.text()).slice(0, 700)}`)
  }

  async type(text: string) {
    for (const one of text) {
      await this.send("Input.dispatchKeyEvent", { type: "keyDown", text: one, unmodifiedText: one, key: one })
      await this.send("Input.dispatchKeyEvent", { type: "keyUp", key: one })
      await Bun.sleep(8)
    }
  }

  /** A long text at once, as one that is pasted. */
  paste = (text: string) => this.send("Input.insertText", { text })

  /** A key, with the one that programs of this system use for their commands where `command`. */
  async key(name: string, command = false) {
    const { code, n, text } = KEYS[name]!
    const mac = process.platform === "darwin"
    const modifiers = command ? (mac ? 4 : 2) : 0
    const it = { key: name, code, windowsVirtualKeyCode: n, nativeVirtualKeyCode: n, modifiers }
    await this.send("Input.dispatchKeyEvent", { type: text && !command ? "keyDown" : "rawKeyDown", ...it, ...(text && !command && { text }), ...(command && name === "a" && { commands: ["selectAll"] }) })
    await this.send("Input.dispatchKeyEvent", { type: "keyUp", ...it })
  }

  async picture(at: string) {
    const { data } = await this.send("Page.captureScreenshot", { format: "png" })
    await writeFile(at, Buffer.from(data, "base64"))
  }
}
