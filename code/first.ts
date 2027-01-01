// The first use of Glyd Code as a person has it, with a Glyd of the same version: glyd code asks, downloads the program, checks it, keeps it and opens it.
//
//   bun first.ts GLYD ARCHIVE       GLYD: a glyd with the engine, built where released.txt says yes; ARCHIVE: the file build.sh made for this system
//
// The release is a server on this computer that has its files under their names, over https with a certificate authority made for this run (glyd fetches over https
// alone). There is no signature to check, and glyd is told so; the sha256 is checked. In a home of its own it is tried: a no; a download that breaks off, and
// goes on where it was; a file that is not the one the release lists; the next start, which asks nothing; a conversation on a stand-in for the model's server,
// which proves itself as a glyd serve does; and --remove.
import { createHash, createHmac } from "node:crypto"
import { existsSync } from "node:fs"
import { copyFile, mkdir, mkdtemp, readdir, readFile, realpath, stat, writeFile } from "node:fs/promises"
import { createServer } from "node:http"
import { tmpdir } from "node:os"
import path from "node:path"

const [glyd, archive] = process.argv.slice(2).map((one) => path.resolve(one))
if (!glyd || !archive) throw new Error("usage: bun first.ts GLYD ARCHIVE")
const windows = process.platform === "win32"
const root = await realpath(await mkdtemp(path.join(tmpdir(), "glyd-code-first-")))
const [home, project, state] = [path.join(root, "home"), path.join(root, "project"), path.join(root, "home", ".local", "state")]
await mkdir(home, { recursive: true })
await mkdir(project, { recursive: true })
const name = path.basename(archive)
const version = name.match(/^glyd-code-v([0-9][0-9a-z.]*?)-(?:linux|macos|windows)-/)?.[1]
if (!version) throw new Error(`${name}: no version in its name`)

// ---- the release

const run = async (command: string[], cwd = root) => {
  const child = Bun.spawn(command, { cwd, stdout: "pipe", stderr: "pipe" })
  const [out, error] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
  return { code: child.exitCode ?? 1, said: out + error }
}
await writeFile(path.join(root, "ca.cnf"), "[req]\ndistinguished_name=n\nprompt=no\nx509_extensions=a\n[n]\nCN=a trial of Glyd Code\n[a]\nbasicConstraints=critical,CA:true\nkeyUsage=critical,keyCertSign\n")
await writeFile(path.join(root, "server.cnf"), "[req]\ndistinguished_name=n\nprompt=no\n[n]\nCN=localhost\n[a]\nsubjectAltName=DNS:localhost\nbasicConstraints=CA:false\nextendedKeyUsage=serverAuth\n")
const key = ["-newkey", "rsa:2048", "-nodes"]
for (const command of [
  ["req", "-x509", ...key, "-keyout", "ca.key", "-out", "ca.pem", "-days", "2", "-config", "ca.cnf"],
  ["req", ...key, "-keyout", "server.key", "-out", "server.csr", "-config", "server.cnf"],
  ["x509", "-req", "-in", "server.csr", "-CA", "ca.pem", "-CAkey", "ca.key", "-set_serial", "7", "-days", "2", "-out", "server.pem", "-extfile", "server.cnf", "-extensions", "a"],
]) {
  const done = await run(["openssl", ...command])
  if (done.code !== 0) throw new Error(`openssl ${command[0]}: ${done.said}`)
}
const file = Bun.file(archive)
const sum = createHash("sha256").update(new Uint8Array(await file.arrayBuffer())).digest("hex")
/** What the release does now: `cut`, its file breaks off after two fifths; `wrong`, its list has another sum. */
let release: "whole" | "cut" | "wrong" = "whole"
const asked: string[] = []
const files = Bun.serve({
  hostname: "127.0.0.1",
  port: 0,
  tls: { cert: await readFile(path.join(root, "server.pem"), "utf8"), key: await readFile(path.join(root, "server.key"), "utf8") },
  fetch(request) {
    const range = request.headers.get("range")
    const what = new URL(request.url).pathname.slice(1)
    asked.push(range ? `${what} ${range}` : what)
    if (what === "SHA256SUMS") return new Response(`${release === "wrong" ? sum.replace(/^./, (c) => (c === "0" ? "1" : "0")) : sum}  ${name}\n`)
    if (what !== name) return new Response("not in this release", { status: 404 })
    const from = Number(range?.match(/^bytes=(\d+)-$/)?.[1] ?? 0)
    const headers: Record<string, string> = range ? { "content-range": `bytes ${from}-${file.size - 1}/${file.size}` } : {}
    if (release !== "cut") return new Response(file.slice(from), { status: range ? 206 : 200, headers })
    // (it ends before the length it was said to have)
    const part = file.slice(0, Math.floor(file.size * 0.4)).stream()
    return new Response(
      new ReadableStream({
        async start(to) {
          for await (const piece of part) to.enqueue(piece)
          await Bun.sleep(500)
          console.log("the release breaks its answer off here, which Bun says in its own way:")
          to.error(new Error("the line is cut"))
        },
      }),
      { headers: { "content-length": String(file.size) } },
    )
  },
  error: () => new Response("the line is cut", { status: 500 }),
})

// ---- the model's server: it proves the account's secret, which glyd made in this run's own home

let secret = ""
const mac = (key: string | Buffer, text: string) => createHmac("sha256", key).update(text).digest()
const heard: string[] = []
const model = createServer(async (request, response) => {
  const url = new URL(request.url ?? "/", "http://here")
  const challenge = url.searchParams.get("challenge")
  const port = request.socket.localPort
  let body = ""
  for await (const piece of request) body += piece
  const json = (value: unknown) => {
    const text = JSON.stringify(value)
    response.writeHead(200, { "content-type": "application/json", "content-length": Buffer.byteLength(text), connection: request.headers.connection === "close" ? "close" : "keep-alive" })
    response.end(text)
  }
  if (challenge) {
    secret ||= (await readFile(path.join(state, "glyd", "service.secret"), "utf8")).trim()
    return json({ status: "ok", proof: mac(mac(secret, "glyd-serve-health-key"), ["glyd-serve-health", "127.0.0.1", port, challenge].join("\0")).toString("hex") })
  }
  heard.push(`${request.method} ${url.pathname}`)
  if (url.pathname === "/v1/models") return json({ object: "list", data: [{ id: "org/stand-in:wren", object: "model", owned_by: "glyd" }] })
  if (url.pathname === "/v1/glyd/info")
    return json({ level: { effective: "wren" }, limits: { context_tokens: 65536 }, modalities: { input: ["text"], output: ["text"] }, capabilities: ["completion", "tools"], memory: { devices: [] } })
  if (url.pathname !== "/v1/chat/completions") return void response.writeHead(404).end()
  const chunk = (delta: object, finish: string | null) => `data: ${JSON.stringify({ id: "x", object: "chat.completion.chunk", created: 1, model: "org/stand-in:wren", choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`
  response.writeHead(200, { "content-type": "text/event-stream", connection: "close" })
  response.write(chunk({ role: "assistant", content: (JSON.parse(body) as { tools?: unknown[] }).tools?.length ? "THE MODEL " : "A title" }, null))
  await Bun.sleep(300)
  response.end(`${chunk({ content: "ANSWERED" }, null)}${chunk({}, "stop")}data: [DONE]\n\n`)
})

// ---- the person

const env: Record<string, string> = {
  ...(windows ? (process.env as Record<string, string>) : { PATH: "/usr/bin:/bin", TERM: "xterm-256color", COLORTERM: "truecolor", LANG: "C.UTF-8" }),
  HOME: home,
  USERPROFILE: home,
  APPDATA: path.join(home, "AppData", "Roaming"),
  LOCALAPPDATA: path.join(home, "AppData", "Local"),
  XDG_STATE_HOME: state,
  GLYD_RELEASE_URL: `https://localhost:${files.port}`,
  GLYD_SKIP_VERIFY: "1",
  SSL_CERT_FILE: path.join(root, "ca.pem"),
  GLYD_SERVICE: "0",
}
const plain = (text: string) => text.replace(/\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(\x07|\x1b\\)/g, "")
/** `text` on one line, as it was before Glyd broke it between its words at the terminal's width. */
const flat = (text: string) => text.replace(/\s+/g, " ")
const until = async (what: string, seconds: number, seen: () => boolean, said: () => string) => {
  for (let i = 0; i < seconds * 10; i++) {
    if (seen()) return
    await Bun.sleep(100)
  }
  throw new Error(`no ${what} in ${seconds} s. What was on the screen:\n${said().slice(-3000)}`)
}
/** `glyd code WORDS` in a terminal: its exit code and what it showed. `answer`: to the question whether to download it, or null where none may come. */
async function code(words: string[], answer: string | null, then?: (type: (keys: string) => void, seen: () => string, ended: () => boolean) => Promise<void>) {
  let screen = ""
  const child = Bun.spawn([glyd!, "code", ...words], {
    cwd: project,
    env,
    terminal: { cols: 120, rows: 50, data: (_terminal, bytes) => void (screen += new TextDecoder().decode(bytes)) },
  })
  const seen = () => plain(screen)
  let over = false
  void child.exited.then(() => (over = true))
  try {
    if (answer !== null) {
      await until("question", 60, () => seen().includes("[Y/n]") || over, seen)
      child.terminal!.write(`${answer}\r`)
    }
    // (a program that has ended reads no more keys, and Windows says so: how it ended is judged below)
    await then?.((keys) => {
      try {
        child.terminal!.write(keys)
      } catch (e) {
        if ((e as { code?: string }).code !== "EPIPE") throw e
      }
    }, seen, () => over)
    await until("end", 180, () => over, seen)
  } finally {
    child.kill()
  }
  if (answer === null && seen().includes("[Y/n]")) throw new Error(`it asked again:\n${seen()}`)
  return { code: child.exitCode, said: seen() }
}
const programs = path.join(home, ".cache", "glyd", "programs")
const kept = async () => (existsSync(programs) ? (await readdir(programs)).toSorted() : [])
const faults: string[] = []
const holds = (what: string, right: boolean, said: string) => {
  console.log(`${right ? "right" : "WRONG"}: ${what}`)
  // (said at once: a later step that cannot go on ends this with words of its own)
  if (!right) console.log(said.slice(-3000))
  if (!right) faults.push(`${what}\n${said}`)
}

const own = `Glyd Code ${version}`
const is = ["--", "--version"]
let one = await code(is, "n")
holds("the question names OpenCode, its licence and the size", /OpenCode \(https:\/\/opencode\.ai, MIT\)/.test(flat(one.said)) && /a download of about \d+ MB/.test(flat(one.said)), one.said)
holds("a no downloads nothing, and says how to have an OpenCode or Glyd Code", one.code === 1 && asked.length === 0 && (await kept()).length === 0 && flat(one.said).includes("glyd update --glyd-code"), one.said)

release = "cut"
one = await code(is, "")
holds("a download that breaks off is said, and nothing is kept as if it were whole", one.code === 1 && flat(one.said).includes("cut off at") && !flat(one.said).includes(own) && !(await kept()).some((n) => n.startsWith("glyd-code-")), one.said)

release = "whole"
asked.length = 0
one = await code(is, "y")
holds("the next try goes on where it was cut off", asked.some((line) => /^glyd-code-.* bytes=[1-9]\d*-$/.test(line)) && flat(one.said).includes("going on from"), `${asked.join("\n")}\n${one.said}`)
holds(`it is checked, kept and opened: ${own}`, one.code === 0 && one.said.includes("(sha256)") && flat(one.said).includes(own), one.said)
holds("nothing but the program's own folder is left", (await kept()).length === 1 && (await kept())[0]!.startsWith("glyd-code-"), (await kept()).join("\n"))

asked.length = 0
one = await code(is, null)
holds("the next start asks nothing and fetches nothing", one.code === 0 && flat(one.said).includes(own) && asked.length === 0, one.said)

// a conversation: Glyd's own part and the program together, on this system's terminal
const port = await new Promise<number>((resolve, reject) => {
  const next = (at: number) => {
    if (at > 8020) return reject(new Error("no port of 8000 to 8020 is free"))
    model.once("error", () => next(at + 1))
    model.listen(at, "127.0.0.1", () => resolve(at))
  }
  next(8000)
})
one = await code([], null, async (type, seen, ended) => {
  await until("start screen", 90, () => seen().includes("Based on OpenCode"), seen)
  await Bun.sleep(1500)
  type("Say it")
  await Bun.sleep(300)
  type("\r")
  // (its two pieces, each drawn as it came)
  await until("answer of the model", 60, () => /THE MODEL[^]*ANSWERED/.test(seen()), () => `${heard.join("\n")}\n${seen()}`)
  await Bun.sleep(500)
  type("\x03")
  // (a second one only where the first has not ended it: one that comes while Glyd itself ends is a person's own way out of it, and ends with 130)
  for (let i = 0; i < 50 && !ended(); i++) await Bun.sleep(100)
  if (!ended()) type("\x03")
})
holds(`glyd code opens it on the model of the server on port ${port}, which answers`, flat(one.said).includes("which runs on this computer") && heard.includes("POST /v1/chat/completions"), `${heard.join("\n")}\n${one.said.slice(-2000)}`)
holds("Ctrl-C ends both", one.code === 0, `it ended with ${one.code}\n${one.said.slice(-2000)}`)
model.close()

// what this system says of the program it was given
const [folder] = await kept()
const program = path.join(programs, folder ?? "", windows ? "glyd-code.exe" : "glyd-code")
if (process.platform === "darwin") {
  console.log((await run(["/usr/bin/xattr", "-l", program])).said.trim() || "no mark of a download on it")
  console.log((await run(["/usr/bin/codesign", "-dv", program])).said.trim())
  console.log(`macOS's check of programs: ${(await run(["/usr/sbin/spctl", "--status"])).said.trim()}; of this one: ${(await run(["/usr/sbin/spctl", "--assess", "--type", "execute", "-vv", program])).said.trim()}`)
  // (as a browser would have marked it)
  const marked = path.join(root, "glyd-code")
  await copyFile(program, marked)
  await run(["/usr/bin/xattr", "-w", "com.apple.quarantine", "0081;00000000;Safari;", marked])
  const said = await run(["/bin/sh", "-c", `"${marked}" --version`])
  console.log(`marked as a browser's download it ends with ${said.code}: ${said.said.trim()}`)
}
if (windows)
  console.log((await run(["powershell", "-NoProfile", "-Command", `Get-AuthenticodeSignature '${program}' | Format-List Status,StatusMessage; Get-Item '${program}' -Stream * | Format-List Stream`])).said.trim())

one = await code(["--remove"], null)
holds("--remove takes it away", one.code === 0 && (await kept()).length === 0 && flat(one.said).includes("is taken away"), one.said)

release = "wrong"
one = await code(is, "y")
holds("a file that is not the one the release lists is refused and not kept", one.code === 1 && flat(one.said).includes("is not the file the release lists") && !flat(one.said).includes(own) && !(await kept()).some((n) => n.startsWith("glyd-code-")), one.said)
release = "whole"
one = await code(is, "y")
holds("and does not stand in the way of the right one", one.code === 0 && flat(one.said).includes(own), one.said)

const size = (await stat(program)).size
files.stop(true)
if (faults.length > 0) {
  console.error(`first: ${faults.length} fault(s):\n${faults.join("\n----\n")}`)
  process.exit(1)
}
console.log(`first: ${own}, ${file.size} bytes to download and ${size} on the disk, is had, opened and taken away as a person does it`)
process.exit(0)
