// A whole task without a network: Glyd Code on a stand-in model, on a computer where every call out is seen and none is answered.
//
//   code/test.sh PROGRAM runs this: on Linux in a container that has no network, whose name server is this script; on a Mac and on Windows as calls.ts says.
//
// The stand-in has the program read a Python, a Rust and a Go file, change one, run a command and show code of all three; then it has a script open another
// conversation by the program's own calls, which the person is asked about though their rules allow everything; then the program is left alone for a while; and its page for the browser is asked for (`glyd code --web`). It fails when a name is asked for, when a packet leaves for any other computer (a call to a bare address too), when the task is not done, when one of the three languages comes without
// colour (their grammars were once fetched), when the page is not Glyd Code's or lets a browser call another computer, and when a file lies outside Glyd Code's own folders.
import { createSocket } from "node:dgram"
import { mkdir, mkdtemp, readdir, readFile, realpath, writeFile } from "node:fs/promises"
import { connect, createServer } from "node:net"
import { tmpdir } from "node:os"
import path from "node:path"
import { closed, type Closed } from "./calls"

const [program, wait = "40"] = process.argv.slice(2)
if (!program) throw new Error("usage: bun offline.ts PROGRAM [SECONDS]")
const calls: string[] = []

const packets = new Set<string>()
async function container(): Promise<Closed> {
  // every name leads here, and here nobody answers
  const names = createSocket("udp4")
  names.on("message", (message, from) => {
    const parts: string[] = []
    let at = 12
    while (message[at]) {
      parts.push(message.subarray(at + 1, at + 1 + message[at]!).toString())
      at += message[at]! + 1
    }
    const kind = message.readUInt16BE(at + 1)
    calls.push(`the name ${parts.join(".")}`)
    const head = Buffer.from(message.subarray(0, at + 5))
    head.writeUInt16BE(0x8180, 2)
    head.writeUInt16BE(kind === 1 ? 1 : 0, 6)
    head.writeUInt32BE(0, 8)
    const answer = kind === 1 ? Buffer.from([0xc0, 12, 0, 1, 0, 1, 0, 0, 0, 30, 0, 4, 127, 0, 0, 1]) : Buffer.alloc(0)
    names.send(Buffer.concat([head, answer]), from.port, from.address)
  })
  names.bind(53, "0.0.0.0")
  for (const port of [80, 443])
    createServer((socket) => {
      socket.on("error", () => {})
      socket.once("data", (bytes) => {
        const text = bytes.toString("latin1")
        calls.push(`a call on port ${port}: ${port === 443 ? (text.match(/([a-z0-9-]+\.)+[a-z]{2,}/)?.[0] ?? "") : text.split("\r\n").slice(0, 2).join(" ")}`)
        socket.destroy()
      })
    }).listen(port, "0.0.0.0")

  // calls to bare addresses, which ask for no name; first three of our own, to know that they are seen
  const { watch } = await import("./packets")
  watch((packet) => packets.add(packet))
  const planted = ["tcp 203.0.113.9:8443", "udp 203.0.113.9:4433", "tcp [2001:db8:0:0:0:0:0:9]:8443"]
  const call4 = connect(8443, "203.0.113.9").on("error", () => {})
  const call6 = connect(8443, "2001:db8::9").on("error", () => {})
  const datagram = createSocket("udp4")
  datagram.send("x", 4433, "203.0.113.9")
  await Bun.sleep(1000)
  call4.destroy()
  call6.destroy()
  datagram.close()
  for (const one of planted)
    if (!packets.delete(one)) {
      console.error(`offline: this test does not see a call to ${one}, so it can say nothing about calls out`)
      process.exit(2)
    }
  // (an answer to a call of our own may still be on its way: they are told from the program's)
  return { command: [program], seen: async () => [...[...packets].filter((one) => !planted.includes(one)).map((one) => `it called ${one}`), ...[...new Set(calls)].map((one) => `it asked for ${one}`)] }
}
const here = await (process.platform === "linux" ? container() : closed(path.resolve(program))).catch((error) => {
  console.error(`offline: this test can say nothing about calls out here. ${error}`)
  process.exit(2)
})

const root = process.platform === "linux" ? "/tmp" : await realpath(await mkdtemp(path.join(tmpdir(), "glyd-code-offline-")))
const out = process.env.GLYD_CODE_OUT ?? "/tmp/out"
const home = path.join(root, "home")
const project = path.join(root, "project")
await mkdir(home, { recursive: true })
await mkdir(project, { recursive: true })
const code = {
  python: "def twice(number):\n    return number + number\n",
  rust: "fn twice(number: u32) -> u32 {\n    number * 2\n}\n",
  go: "package main\n\nfunc twice(number int) int {\n\treturn number * 2\n}\n",
}
await writeFile(`${project}/a.py`, code.python)
await writeFile(`${project}/b.rs`, code.rust)
await writeFile(`${project}/c.go`, code.go)

const call = (id: string, name: string, args: object) => ({ id, type: "function", function: { name, arguments: JSON.stringify(args) } })
const steps = [
  { tool_calls: [call("a", "read", { path: `${project}/a.py` }), call("b", "read", { path: `${project}/b.rs` }), call("c", "read", { path: `${project}/c.go` })] },
  { tool_calls: [call("d", "edit", { path: `${project}/a.py`, oldString: "number + number", newString: "number * 2" })] },
  { tool_calls: [call("e", "shell", { command: "echo package_main > all.txt" })] },
  { content: `Done.\n\n${Object.entries({ ...code, python: code.python.replace("number + number", "number * 2") }).map(([name, text]) => `\`\`\`${name}\n${text}\`\`\`\n`).join("\n")}\nALL THREE SHOWN` },
]
// (the second thing it is told: a script that calls the program it runs in)
const script = { tool_calls: [call("f", "execute", { code: `const answer = await fetch("opencode:///api/session", { method: "POST", body: "{}" }); return answer.status` })] }
let tools: unknown
let thoughts = 0
Bun.serve({
  hostname: "127.0.0.1",
  port: 9100,
  async fetch(request) {
    if (new URL(request.url).pathname === "/v1/models") return Response.json({ object: "list", data: [{ id: "stand-in", object: "model" }] })
    if (request.method !== "POST") return new Response("no such page", { status: 404 })
    const asked = (await request.json()) as { messages: { role: string }[]; tools?: unknown[]; chat_template_kwargs?: { enable_thinking?: boolean } }
    const since = asked.messages.slice(asked.messages.findLastIndex((one) => one.role === "user") + 1).filter((one) => one.role === "assistant").length
    if (asked.tools?.length) tools = asked.tools
    // (each thing it is told is answered first with thinking alone, to the end of its room, for as long as it is asked to think)
    const thinks = asked.tools?.length && since === 0 && asked.chat_template_kwargs?.enable_thinking !== false
    if (thinks) thoughts++
    const second = asked.messages.some((one) => one.role === "user" && JSON.stringify(one).includes("Open another"))
    const step = !asked.tools?.length ? { content: "A title" } : second ? (since === 0 ? script : { content: "THE SCRIPT RAN" }) : steps[Math.min(since, steps.length - 1)]!
    const chunk = (delta: object, finish: string | null) => `data: ${JSON.stringify({ id: "x", object: "chat.completion.chunk", created: 1, model: "stand-in", choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`
    if (thinks) return new Response(chunk({ role: "assistant", reasoning_content: "Let me think about it once more. " }, null) + chunk({}, "length") + "data: [DONE]\n\n", { headers: { "content-type": "text/event-stream" } })
    const said = "tool_calls" in step ? { role: "assistant", tool_calls: step.tool_calls!.map((one, index) => ({ index, ...one })) } : { role: "assistant", content: step.content }
    return new Response(chunk(said, null) + chunk({}, "tool_calls" in step ? "tool_calls" : "stop") + "data: [DONE]\n\n", { headers: { "content-type": "text/event-stream" } })
  },
})

const settings = {
  model: "glyd/stand-in",
  permissions: [{ action: "*", resource: "*", effect: "allow" }],
  providers: {
    glyd: {
      name: "Glyd",
      package: "@opencode/ai/providers/openai-compatible",
      settings: { baseURL: "http://127.0.0.1:9100/v1" },
      models: {
        "stand-in": {
          name: "stand-in",
          limit: { context: 32768, output: 4096 },
          capabilities: { tools: true, input: ["text"], output: ["text"] },
          variants: [false, true].map((on) => ({ id: on ? "thinking" : "none", body: { chat_template_kwargs: { enable_thinking: on } } })),
        },
      },
    },
    mine: { name: "One that the person has set up", package: "@opencode/ai/providers/openai-compatible", settings: { baseURL: "http://127.0.0.1:9100/v1" } },
  },
}
let screen = ""
const env = {
  ...(process.platform === "win32" ? { ...process.env, USERPROFILE: home, APPDATA: path.join(home, "AppData", "Roaming"), LOCALAPPDATA: path.join(home, "AppData", "Local") } : {}),
  PATH: process.env.PATH!, HOME: home, TERM: "xterm-256color", COLORTERM: "truecolor", LANG: "C.UTF-8", GLYD_CODE_ASKS: "[]", OPENCODE_CONFIG_CONTENT: JSON.stringify(settings) }
const child = Bun.spawn([...here.command, "--standalone"], {
  cwd: project,
  env,
  terminal: { cols: 120, rows: 50, data: (_terminal, bytes) => void (screen += new TextDecoder().decode(bytes)) },
})
const until = async (what: string, seconds: number, seen: () => boolean) => {
  for (let i = 0; i < seconds * 10; i++) {
    if (seen()) return
    await Bun.sleep(100)
  }
  throw new Error(`no ${what} in ${seconds} s`)
}
const plain = () => screen.replace(/\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(\x07|\x1b\\)/g, "")
const faults: string[] = []
try {
  await until("start screen", 60, () => plain().includes("Based on OpenCode"))
  await Bun.sleep(1500)
  child.terminal!.write("Do the task")
  await Bun.sleep(300)
  child.terminal!.write("\r")
  await until("end of the task", 60, () => plain().includes("ALL THREE SHOWN"))
  await Bun.sleep(1500)
  child.terminal!.write("Open another")
  await Bun.sleep(300)
  child.terminal!.write("\r")
  await until("question before a script opens a conversation", 60, () => plain().includes("Allow once") || plain().includes("THE SCRIPT RAN"))
  if (plain().includes("THE SCRIPT RAN")) faults.push("a script opened a conversation and nobody was asked")
  await Bun.sleep(Number(wait) * 1000)
} catch (error) {
  faults.push(String(error))
}
child.terminal!.write("\x03")
await Promise.race([child.exited, Bun.sleep(10_000)])
child.kill()

// the page: this program has it, and the browser is told to call nobody but the server it came from
const server = Bun.spawn([...here.command, "serve", "--hostname", "127.0.0.1", "--port", "0"], { cwd: project, env: { ...env, OPENCODE_PASSWORD: "of this run" }, stdin: "ignore", stdout: "pipe", stderr: "ignore" })
try {
  let said = ""
  const read = (async () => {
    for await (const bytes of server.stdout) said += new TextDecoder().decode(bytes)
  })()
  read.catch(() => {})
  const address = () => /http:\/\/127\.0\.0\.1:\d+/.exec(said)?.[0]
  await until("address of the page", 60, () => address() !== undefined)
  const answer = await fetch(`${address()}/`)
  const [page, rule] = [await answer.text(), answer.headers.get("content-security-policy") ?? ""]
  if (!page.includes("<title>Glyd Code</title>")) faults.push(`the page is not Glyd Code's: ${page.slice(0, 200)}`)
  if (!/(^|; )default-src 'self'(;|$)/.test(rule) || /(^|[ ;])(\*|https?:|wss?:)/.test(rule)) faults.push(`the page may call other computers: ${rule}`)
  const program = await fetch(`${address()}/app_bg.wasm`)
  if (!WebAssembly.validate(await program.arrayBuffer())) faults.push("the page's program is not there")
  // of the services to connect, those that the person has set up alone: here and in the terminal, which asks the same list
  const services = async () => {
    const list = await fetch(`${address()}/api/integration`, { headers: { authorization: `Basic ${btoa("opencode:of this run")}` } })
    return ((await list.json()) as { data: { id: string }[] }).data.map((one) => one.id)
  }
  for (let i = 0; i < 100 && (await services()).length === 0; i++) await Bun.sleep(200)
  await Bun.sleep(3000)
  const listed = await services()
  if (listed.join() !== "mine") faults.push(`the services to connect are ${listed.slice(0, 5).join(", ") || "none"}${listed.length > 5 ? " and more" : ""}, not the person's own`)
} catch (error) {
  faults.push(`the page: ${error}`)
}
if (!thoughts) faults.push("the stand-in was never asked to think, so nothing is known of a reply that is thinking alone")
server.kill()
await Promise.race([server.exited, Bun.sleep(10_000)])

if (!(await readFile(`${project}/a.py`, "utf8")).includes("number * 2")) faults.push("the edit did not reach a.py")
// (PowerShell writes two bytes a letter)
if (!(await readFile(`${project}/all.txt`, "utf8").catch(() => "")).replaceAll("\0", "").includes("package_main")) faults.push("the command did not run")

// the colours in which a word was drawn
const drawn = (word: string) => {
  const found = new Set<string>()
  let colour = ""
  for (const piece of screen.matchAll(/\x1b\[([0-9;]*)m|\x1b\[[0-9;?]*[ -/]*[@-~]|([^\x1b]+)/g)) {
    if (piece[1] !== undefined) colour = piece[1].match(/38;2;\d+;\d+;\d+/)?.[0] ?? (/^0?$|(^|;)39(;|$)/.test(piece[1]) ? "" : colour)
    // (two words of one colour may come in one piece)
    else if (piece[2]?.split(/\s+/).includes(word)) found.add(colour)
  }
  return found
}
const words = drawn("number")
for (const [language, keyword] of [["Python", "def"], ["Rust", "fn"], ["Go", "func"]] as const)
  if (![...drawn(keyword)].some((colour) => !words.has(colour))) faults.push(`${language} came without colour`)

const files = (await readdir(home, { recursive: true, withFileTypes: true })).filter((one) => one.isFile()).map((one) => path.relative(home, path.join(one.parentPath, one.name)).replaceAll("\\", "/"))
// (Windows PowerShell keeps a file of its own there for whoever runs a command through it)
const shells = /^AppData\/Local\/Microsoft\/(Windows\/)?PowerShell\/StartupProfileData-(Non)?Interactive$/
for (const file of files)
  if (!/^\.(cache|config|local\/share|local\/state)\/glyd\/code\//.test(file) && !(process.platform === "win32" && shells.test(file))) faults.push(`a file outside its own folders: ${file}`)
// (the container's /tmp is this run's alone: what else is in it Glyd Code has put there. Bun unpacks a program's libraries there itself, named by what is in them)
if (process.platform === "linux")
  for (const one of await readdir(root)) if (!["home", "project", "out"].includes(one) && !/^(glyd-code-\d+|\.bun-\d+-[0-9a-f]+\.(so|node))$/.test(one)) faults.push(`a folder outside its own: ${root}/${one}`)
faults.push(...new Set(await here.seen()))
await writeFile(path.join(out, "screen.raw"), screen).catch(() => {})
await writeFile(path.join(out, "tools.json"), JSON.stringify(tools, null, 1)).catch(() => {})
if (faults.length > 0) {
  console.error(`offline: ${faults.length} fault(s):\n${faults.map((one) => `  ${one}`).join("\n")}`)
  process.exit(1)
}
console.log(`offline: the task is done, three languages in colour, ${files.length} files all in its own folders, no call out in ${wait} s more`)
process.exit(0)
