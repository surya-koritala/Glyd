// A person at a computer that Glyd was just put on: a home of its own, a terminal whose window can be closed, what the service says of itself, and what still runs when all
// is closed. The same on Linux, on a Mac and on Windows (whose terminal is a pseudo console).
import { createHash, createHmac } from "node:crypto"
import { existsSync } from "node:fs"
import { cp, mkdir, mkdtemp, readdir, readFile, realpath, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import path from "node:path"
import { Screen } from "./screen"

export const windows = process.platform === "win32"
export const plain = (text: string) => text.replace(/\x1b\[[0-9;?<>=]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[P_^X][^\x1b]*\x1b\\|\x1b[()*+#%]?./g, "")
/** `text` on one line, as it was before it was broken at the terminal's width. */
export const flat = (text: string) => text.replace(/\s+/g, " ")

/** What a person waited for and did not see, with what was there instead. */
export class Missing extends Error {
  constructor(
    what: string,
    readonly shown: string,
  ) {
    super(what)
  }
}

export class Window {
  readonly screen: Screen
  /** All that was written, as it came. */
  stream = ""
  over = false
  private readonly child
  private readonly reader = new TextDecoder()

  constructor(command: string[], cwd: string, env: Record<string, string>, cols = 120, rows = 40) {
    this.screen = new Screen(cols, rows, (text) => this.type(text))
    this.child = Bun.spawn(command, {
      cwd,
      env,
      terminal: {
        cols,
        rows,
        data: (_, bytes) => {
          const text = this.reader.decode(bytes, { stream: true })
          this.stream += text
          this.screen.write(text)
        },
      },
    })
    void this.child.exited.then(() => (this.over = true))
  }

  type(keys: string) {
    try {
      this.child.terminal?.write(keys)
    } catch (e) {
      // (a program that has ended reads no more keys, and Windows says so)
      if (!/EPIPE|EIO|closed/i.test(String((e as { code?: string }).code ?? e))) throw e
    }
  }

  /** Until the screen shows `what`; `lines`: until it was written at any time since then. */
  async see(what: string | RegExp, seconds = 60, since?: number) {
    const has = () => {
      const text = since === undefined ? this.screen.text() : plain(this.stream.slice(since))
      return typeof what === "string" ? flat(text).includes(what) : what.test(text) || what.test(flat(text))
    }
    for (const end = Date.now() + seconds * 1000; Date.now() < end; await Bun.sleep(50)) {
      if (has()) return
      if (this.over) {
        await Bun.sleep(300)
        if (has()) return
        throw new Missing(`it ended with ${this.child.exitCode} before it showed ${what}`, this.shown())
      }
    }
    throw new Missing(`${what} did not come in ${seconds} s`, this.shown())
  }

  shown = () => this.screen.text() || plain(this.stream).slice(-3000)
  said = (since = 0) => flat(plain(this.stream.slice(since)))

  async ends(seconds = 60) {
    await Promise.race([this.child.exited, Bun.sleep(seconds * 1000)])
    if (!this.over && this.child.exitCode === null) throw new Missing(`it still runs after ${seconds} s`, this.shown())
    return this.child.exitCode
  }

  /** The window closed, as with its cross: the programs in it are told by the system, and by nobody else. */
  close() {
    this.child.terminal?.close()
  }

  kill() {
    if (!this.over) this.child.kill(9)
  }
}

/**
 * Ctrl-C as it is in a person's window. A build machine starts its programs with it switched off, on Windows, and all that they start have it so. What comes of it is tried with a
 * program of the system's own: where that one does not end, a Glyd that goes on says nothing about Glyd.
 */
export async function ctrlC() {
  if (windows) {
    const { dlopen } = await import("bun:ffi")
    dlopen("kernel32.dll", { SetConsoleCtrlHandler: { args: ["ptr", "i32"], returns: "i32" } }).symbols.SetConsoleCtrlHandler(null, 0)
  }
  const window = new Window(windows ? ["ping", "-n", "30", "127.0.0.1"] : ["/bin/sleep", "30"], tmpdir(), process.env as Record<string, string>)
  await Bun.sleep(1500)
  window.type("\x03")
  try {
    await window.ends(10)
  } finally {
    window.kill()
  }
}

export const run = async (command: string[], env?: Record<string, string>, cwd?: string) => {
  const child = Bun.spawn(command, { stdin: "ignore", stdout: "pipe", stderr: "pipe", ...(env && { env }), ...(cwd && { cwd }) })
  const [out, error] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
  return { code: child.exitCode ?? 1, out, said: plain(out + error) }
}

export class Computer {
  readonly windows: Window[] = []
  readonly env: Record<string, string>

  private constructor(
    public glyd: string,
    readonly home: string,
    more: Record<string, string>,
  ) {
    const system = Object.fromEntries(Object.entries(process.env).filter(([name]) => !/^(GLYD_|HF_|XDG_|OPENCODE)/.test(name))) as Record<string, string>
    this.env = {
      ...(windows ? system : { PATH: "/usr/bin:/bin:/usr/sbin:/sbin", TERM: "xterm-256color", COLORTERM: "truecolor", LANG: process.platform === "darwin" ? "en_US.UTF-8" : "C.UTF-8" }),
      HOME: home,
      USERPROFILE: home,
      APPDATA: path.join(home, "AppData", "Roaming"),
      LOCALAPPDATA: path.join(home, "AppData", "Local"),
      XDG_CONFIG_HOME: path.join(home, ".config"),
      XDG_STATE_HOME: path.join(home, ".local", "state"),
      GLYD_NO_UPDATE_CHECK: "1",
      // (on a computer with a graphics card -1 leaves the walk to the processor)
      ...(process.env.CUDA_VISIBLE_DEVICES !== undefined && { CUDA_VISIBLE_DEVICES: process.env.CUDA_VISIBLE_DEVICES }),
      // (nobody's own browser is opened)
      SSH_CONNECTION: "a trial",
      ...more,
    }
  }

  static async of(glyd: string, more: Record<string, string> = {}, programs?: string) {
    const home = path.join(await realpath(await mkdtemp(path.join(tmpdir(), "glyd-walk-"))), "home")
    await mkdir(path.join(home, "work"), { recursive: true })
    const one = new Computer(glyd, home, more)
    if (programs) await cp(programs, one.programs, { recursive: true })
    return one
  }

  /** Where Glyd keeps the Glyd Code that it downloaded. */
  get programs() {
    return path.join(this.home, ".cache", "glyd", "programs")
  }
  get settings() {
    return path.join(this.env.XDG_CONFIG_HOME!, "glyd", "config.toml")
  }
  private state = (name: string) => readFile(path.join(this.home, ".local", "state", "glyd", name), "utf8").then((text) => text.trim())

  open(words: string[], folder = "work") {
    const window = new Window([this.glyd, ...words], path.join(this.home, folder), this.env)
    this.windows.push(window)
    return window
  }

  say = (...words: string[]) => run([this.glyd, ...words], this.env)
  does = (command: string[]) => run(command, this.env, this.home)

  /** `glyd WORDS` ended after so many milliseconds as a power cut ends it, with all that it started: nothing of it is asked. Whether it had ended by itself before. */
  async cutOff(after: number, ...words: string[]) {
    const child = Bun.spawn([this.glyd, ...words], { env: this.env, cwd: this.home, stdin: "ignore", stdout: "ignore", stderr: "ignore", detached: !windows })
    await Promise.race([child.exited, Bun.sleep(after)])
    const over = child.exitCode !== null
    if (windows) await run(["taskkill", "/F", "/T", "/PID", String(child.pid)])
    else
      try {
        process.kill(-child.pid, "SIGKILL")
      } catch {
        // (it has ended, and nothing of it is left)
      }
    await child.exited
    return over
  }

  /** What Glyd Code's own service answers this account, which proves itself with the secret in its home. */
  async ask(method: string, way: string, body?: object) {
    const [port, secret] = [await this.state("code.port"), await this.state("service.secret")]
    const [text, at] = [body ? JSON.stringify(body) : "", Math.floor(Date.now() / 1000)]
    const said = ["glyd-control", port, method, way, at, createHash("sha256").update(text).digest("hex")].join("\0")
    const proof = createHmac("sha256", secret).update(said).digest("hex")
    const answer = await fetch(`http://127.0.0.1:${port}${way}`, { method, headers: { "content-type": "application/json", "x-glyd-auth": `${at}.${proof}` }, ...(body && { body: text }) })
    return (await answer.json()) as any
  }

  /** The programs of this home that run now, by what they were started with. */
  async running() {
    const list = windows
      ? (await run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId) $($_.CommandLine)\" }"])).out
      : (await run(["ps", "-axww", "-o", "pid=,command="])).out
    const root = path.dirname(this.home)
    // (a server of ours has no path of this home in its words, but the program itself: Glyd's servers are started by the one that was named)
    const mine = (line: string) => line.includes(root) || line.toLowerCase().includes(root.toLowerCase()) || (line.includes(this.glyd) && !line.includes("walk.ts"))
    return list.split("\n").map((line) => line.trim()).filter((line) => mine(line) && !line.includes("powershell"))
  }

  /** What is left running once it had `seconds` to end. */
  async left(seconds = 15) {
    let last: string[] = []
    for (const end = Date.now() + seconds * 1000; Date.now() < end; await Bun.sleep(500)) if ((last = await this.running()).length === 0) return []
    return last
  }

  async project(name: string, files: Record<string, string>) {
    await mkdir(path.join(this.home, name), { recursive: true })
    for (const [file, text] of Object.entries(files)) await writeFile(path.join(this.home, name, file), text)
  }

  async logs() {
    const folder = path.join(this.home, ".local", "state", "glyd", "logs")
    if (!existsSync(folder)) return ""
    const names = (await readdir(folder)).toSorted().slice(-3)
    return (await Promise.all(names.map(async (name) => `--- ${name}\n${plain(await readFile(path.join(folder, name), "utf8")).slice(-2500)}`))).join("\n")
  }

  /** Its home as it is in the folder `kept`. (Windows holds a folder for some seconds after a program in it has ended.) */
  async from(kept: string) {
    for (let i = 0; ; i++) {
      try {
        await rm(this.home, { recursive: true, force: true })
        break
      } catch (e) {
        if (i === 60) throw new Error(`${e instanceof Error ? e.message : e}. Still running: ${(await this.running()).join("; ") || "nothing of it"}`)
        await Bun.sleep(500)
      }
    }
    await cp(kept, this.home, { recursive: true, verbatimSymlinks: true })
  }

  end() {
    for (const window of this.windows) window.kill()
  }
}
