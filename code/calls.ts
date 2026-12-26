// The calls out of one program, refused and seen, on a Mac and on Windows (Linux: a container without a network, offline.ts and packets.ts).
//
// A Mac: the program and all it starts run in Apple's sandbox, which refuses every call but those to this computer and writes each refusal to the system's log.
// Windows: the firewall refuses the program's calls, and the security log says each. (A name is asked for by a service of Windows' own there, not by the
// program: it is not seen by itself, only the call that follows it.)
// Each is tried first with a call of our own, so that a computer where nothing is seen does not pass for one where nothing was called.
import { copyFile } from "node:fs/promises"
import path from "node:path"

export type Closed = { command: string[]; seen: () => Promise<string[]> }

const run = async (command: string[]) => {
  const child = Bun.spawn(command, { stdout: "pipe", stderr: "pipe" })
  const [out, error] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
  return { code: child.exitCode ?? 1, out, error }
}
const must = async (command: string[]) => {
  const done = await run(command)
  if (done.code !== 0) throw new Error(`${command[0]} ended with ${done.code}: ${done.error.trim() || done.out.trim()}`)
  return done.out
}

async function mac(program: string): Promise<Closed> {
  // (each refusal of this sandbox has its mark: macOS's own services run in sandboxes too, and what those refuse is in the same log)
  const mark = `glyd-code-offline-${process.pid}-${Date.now()}`
  const rules = `(version 1)
(allow default)
(deny network-outbound (with message "${mark}"))
(allow network-outbound (remote ip "localhost:*"))
(allow network-outbound (remote unix-socket))
(deny network-outbound (literal "/private/var/run/mDNSResponder") (with message "${mark}"))`
  const inside = (command: string[]) => ["/usr/bin/sandbox-exec", "-p", rules, ...command]
  const since = new Date(Date.now() - 1000)
  const start = `${since.getFullYear()}-${[since.getMonth() + 1, since.getDate()].map((one) => String(one).padStart(2, "0")).join("-")} ${since.toTimeString().slice(0, 8)}`
  const refused = async () =>
    (await must(["/usr/bin/log", "show", "--style", "ndjson", "--start", start, "--predicate", `eventMessage CONTAINS "${mark}"`]))
      .split("\n")
      .filter((line) => line.startsWith("{") && line.includes("eventMessage"))
      .map((line) => String((JSON.parse(line) as { eventMessage: string }).eventMessage).match(/(\S+)\(\d+\) deny\(\d+\) network-outbound(?: (.*))?/))
      .flatMap((one) => (one ? [{ who: one[1]!, what: one[2]?.trim() ?? "" }] : []))
  await run(inside(["/usr/bin/nc", "-w", "2", "203.0.113.9", "8443"]))
  await run(inside(["/usr/bin/nc", "-w", "2", "example.invalid", "8443"]))
  await Bun.sleep(3000)
  const planted = (await refused()).filter((one) => one.who === "nc").map((one) => one.what)
  if (!planted.some((what) => what.includes("8443")) || !planted.some((what) => what.includes("mDNSResponder")))
    throw new Error(`the system's log does not say the calls of our own: ${JSON.stringify(planted)}`)
  return { command: inside([program]), seen: async () => (await refused()).filter((one) => one.who !== "nc").map((one) => `${one.who} called ${one.what}`) }
}

async function windows(program: string): Promise<Closed> {
  const shell = (text: string) => must(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", `$ErrorActionPreference = "Stop"; ${text}`])
  // (a copy of curl beside the program is our own call: the rule and the log are the same for both)
  const curl = path.join(path.dirname(program), "planted-call.exe")
  await copyFile(path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "curl.exe"), curl)
  const quoted = (text: string) => `'${text.replaceAll("'", "''")}'`
  for (const one of [program, curl])
    await shell(`New-NetFirewallRule -DisplayName ${quoted(`glyd code offline ${path.basename(one)}`)} -Direction Outbound -Action Block -Program ${quoted(one)} | Out-Null`)
  await shell("Set-NetFirewallProfile -All -Enabled True")
  // ("Filtering Platform Connection", by its number: the name is another in another language)
  await must(["auditpol.exe", "/set", "/subcategory:{0CCE9226-69AE-11D9-BED3-505054503030}", "/failure:enable"])
  const since = new Date().toISOString()
  const refused = async () => {
    const said = await shell(
      `Get-WinEvent -FilterHashtable @{LogName='Security'; Id=5157; StartTime=[datetime]::Parse('${since}')} -ErrorAction SilentlyContinue | ForEach-Object { $x = @{}; ([xml]$_.ToXml()).Event.EventData.Data | ForEach-Object { $x[$_.Name] = $_.'#text' }; "$($x.Application)|$($x.DestAddress):$($x.DestPort)" }; exit 0`,
    )
    return said.split(/\r?\n/).filter(Boolean).map((line) => ({ who: line.split("|")[0]!.split("\\").at(-1)!.toLowerCase(), what: line.split("|")[1]! }))
  }
  await run([curl, "-s", "-m", "3", "http://203.0.113.9:8443/"])
  await Bun.sleep(3000)
  if (!(await refused()).some((one) => one.who === "planted-call.exe" && one.what === "203.0.113.9:8443")) throw new Error("the security log does not say the call of our own")
  const name = path.basename(program).toLowerCase()
  return { command: [program], seen: async () => (await refused()).filter((one) => one.who === name).map((one) => `${one.who} called ${one.what}`) }
}

export const closed = (program: string) => (process.platform === "darwin" ? mac(program) : windows(program))
