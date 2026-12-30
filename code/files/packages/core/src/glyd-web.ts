// Where a web page is read from: one spelling of an address for the rules, for what is kept of an answer and for the request; and which computers an address leads to.
export * as GlydWeb from "./glyd-web.js"

import { Context, Effect } from "effect"
import { lookup } from "node:dns/promises"
import { BlockList, isIP } from "node:net"

/** The computers a name leads to, by their addresses; none where that cannot be told. */
export type Names = (host: string) => Effect.Effect<readonly string[]>

/** How names are looked up: a test has its own. */
export const Lookup = Context.Reference<Names>("@glyd/WebLookup", {
  defaultValue: () => (host) =>
    Effect.tryPromise(() => lookup(host, { all: true })).pipe(
      Effect.map((found) => found.map((one) => one.address)),
      Effect.orElseSucceed(() => []),
    ),
})

const plain = (text: string) =>
  text.replace(/%([0-9a-f]{2})/gi, (all, hex: string) => {
    const letter = String.fromCharCode(Number.parseInt(hex, 16))
    return /[A-Za-z0-9\-._~]/.test(letter) ? letter : all.toUpperCase()
  })

/**
 * The address `text` in its one spelling: the host in small letters and without a dot at its end, no port where it is the usual one, no fragment, no `.` or `..` in the path, and
 * letters that need no code written as themselves. A rule for a site is then a rule for every way to write it.
 */
export function address(text: string): URL {
  const url = new URL(text)
  if (url.protocol !== "http:" && url.protocol !== "https:") throw new Error("URL must use http:// or https://")
  // (rules match the address: `https://user@evil.com` would slip past a rule for `https://evil.com/*`)
  if (url.username || url.password) throw new Error("URL must not include credentials")
  url.hash = ""
  const host = url.hostname.replace(/\.+$/, "")
  if (!host) throw new Error("URL must name a host")
  url.hostname = host
  url.pathname = plain(url.pathname)
  url.search = plain(url.search)
  // (read once more: what was a code may be a dot of the path)
  return new URL(url.href)
}

const inner = new BlockList()
for (const [net, bits] of [
  ["0.0.0.0", 8],
  ["10.0.0.0", 8],
  ["100.64.0.0", 10],
  ["127.0.0.0", 8],
  ["169.254.0.0", 16],
  ["172.16.0.0", 12],
  ["192.0.0.0", 24],
  ["192.168.0.0", 16],
  ["198.18.0.0", 15],
  ["224.0.0.0", 4],
  ["240.0.0.0", 4],
] as const)
  inner.addSubnet(net, bits, "ipv4")
for (const [net, bits] of [
  ["::", 127],
  ["fc00::", 7],
  ["fe80::", 10],
  ["fec0::", 10],
  ["ff00::", 8],
] as const)
  inner.addSubnet(net, bits, "ipv6")

/** The IPv4 address that an IPv6 one stands for (mapped, NAT64, 6to4), where it does. */
function within(ip: string): string | undefined {
  const parts = new URL(`http://[${ip.split("%")[0]}]/`).hostname.slice(1, -1)
  const [head, tail = ""] = parts.split("::")
  const words = (text: string) => (text ? text.split(":") : [])
  const [front, back] = [words(head!), words(tail)]
  const all = parts.includes("::") ? [...front, ...Array<string>(8 - front.length - back.length).fill("0"), ...back] : front
  const number = all.map((word) => Number.parseInt(word, 16))
  const four = (high: number, low: number) => [high >> 8, high & 255, low >> 8, low & 255].join(".")
  if (number.slice(0, 5).every((word) => word === 0) && number[5] === 0xffff) return four(number[6]!, number[7]!)
  if (number.slice(0, 6).every((word) => word === 0) && (number[6] || number[7]! > 1)) return four(number[6]!, number[7]!)
  if (number[0] === 0x64 && number[1] === 0xff9b) return four(number[6]!, number[7]!)
  if (number[0] === 0x2002) return four(number[1]!, number[2]!)
  return undefined
}

/** Whether `ip` is of this computer or of a network that is not the public one. */
export function isInner(ip: string): boolean {
  if (isIP(ip) === 4) return inner.check(ip, "ipv4")
  if (isIP(ip) !== 6) return true
  const four = within(ip)
  return inner.check(ip.split("%")[0]!, "ipv6") || (four !== undefined && inner.check(four, "ipv4"))
}

/** The addresses that `url`'s host leads to: itself, where it is one. */
export function leads(url: URL, names: Names): Effect.Effect<readonly string[]> {
  const host = url.hostname.replace(/^\[|\]$/g, "")
  if (isIP(host)) return Effect.succeed([host])
  if (host === "localhost" || host.endsWith(".localhost")) return names(host).pipe(Effect.map((found) => (found.length > 0 ? found : ["127.0.0.1", "::1"])))
  return names(host)
}

/** Whether a proxy of the person's stands between: it looks names up itself. */
export function proxied(url: URL, env: Record<string, string | undefined> = process.env) {
  const either = (name: string) => env[name] || env[name.toLowerCase()]
  return Boolean(either(url.protocol === "https:" ? "HTTPS_PROXY" : "HTTP_PROXY") || either("ALL_PROXY"))
}

/** `url` as it is asked for at `ip`: the address in the name's place, the name in the request's head and for the certificate. */
export function at(url: URL, ip: string) {
  const to = new URL(url.href)
  to.hostname = isIP(ip) === 6 ? `[${ip}]` : ip
  const name = url.hostname.replace(/^\[|\]$/g, "")
  return { href: to.href, host: url.host, tls: url.protocol === "https:" && !isIP(name) ? { serverName: name } : undefined }
}
