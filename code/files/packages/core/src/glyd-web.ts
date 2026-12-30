// Where the web is read from, by the tool that reads a page and by `fetch` in a script: one spelling of an address for the rules, for what is kept of an answer and for the request;
// which computers an address leads to; and when the person is asked.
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

/** Whether `entry` of NO_PROXY is for `url`: a name with all below it, a port with it, an address, a net of addresses, or `*`. */
function spares(entry: string, url: URL): boolean {
  if (entry === "*") return true
  const host = url.hostname.replace(/^\[|\]$/g, "")
  const [net, bits] = entry.split("/")
  if (bits !== undefined && isIP(net!) && isIP(host) === isIP(net!)) {
    const list = new BlockList()
    const kind = isIP(net!) === 6 ? "ipv6" : "ipv4"
    try {
      list.addSubnet(net!, Number(bits), kind)
    } catch {
      return false
    }
    return list.check(host, kind)
  }
  const port = /^(.*[^:]):(\d+)$/.exec(entry)
  const [name, only] = port && !isIP(entry) ? [port[1]!, port[2]!] : [entry, undefined]
  if (only !== undefined && only !== (url.port || (url.protocol === "https:" ? "443" : "80"))) return false
  const bare = name.replace(/^\[|\]$/g, "").replace(/^\*?\./, "").toLowerCase()
  return bare !== "" && (host === bare || (!isIP(host) && host.endsWith(`.${bare}`)))
}

/** The proxy of the person's that `url` is asked for through, by the variables that Bun's own fetch goes by. It is passed to fetch, and `false` where there is none. */
export function proxy(url: URL, env: Record<string, string | undefined> = process.env): string | false {
  const either = (name: string) => env[name] || env[name.toLowerCase()]
  const set = either(url.protocol === "https:" ? "HTTPS_PROXY" : "HTTP_PROXY") || either("ALL_PROXY")
  if (!set) return false
  const spared = [env.NO_PROXY, env.no_proxy].flatMap((list) => (list ?? "").split(",")).map((one) => one.trim())
  return spared.some((one) => one !== "" && spares(one, url)) ? false : set
}

/** One way to ask for a step: the name in the request's head, and what fetch is told beside it. `ip`: the address it is asked at. */
export type Try = { readonly href: string; readonly ip?: string; readonly host?: string; readonly init: { readonly proxy: string | false; readonly tls?: { readonly serverName: string } } }

/** `url` as it is asked for at `ip`: the address in the name's place, the name in the request's head and for the certificate. */
export function at(url: URL, ip: string): Try {
  const to = new URL(url.href)
  to.hostname = isIP(ip) === 6 ? `[${ip}]` : ip
  const name = url.hostname.replace(/^\[|\]$/g, "")
  return { href: to.href, ip, host: url.host, init: { proxy: false, ...(url.protocol === "https:" && !isIP(name) && { tls: { serverName: name } }) } }
}

/** The ways to ask for a step, in their order: at each address it was judged by; by its name where a proxy looks the name up, or where it leads nowhere that is known. */
export function tries(step: Step): readonly Try[] {
  const through = proxy(step.url)
  return through || step.ips.length === 0 ? [{ href: step.url.href, init: { proxy: through } }] : step.ips.slice(0, 4).map((ip) => at(step.url, ip))
}

/** An address that may be asked for, with the computers it leads to, and the one of them that answered. */
export type Step = { readonly url: URL; readonly ips: readonly string[]; readonly answered?: string }

type Request = { readonly resources: readonly [string]; readonly save?: readonly string[]; readonly metadata: Record<string, unknown> }

/**
 * Judges every address of one reading before it is asked for. `ask`: a request of its own, by the rules or by the person; `refuse`: only a rule that denies it stops it. `timed`:
 * the time that work of ours may take, in which the person's is not.
 */
export const guard = <E1, R1, E2, R2>(given: {
  readonly names: Names
  readonly metadata: Record<string, unknown>
  readonly site: (url: string) => readonly string[]
  readonly ask: (request: Request) => Effect.Effect<void, E1, R1>
  readonly refuse: (request: Request) => Effect.Effect<void, E2, R2>
  readonly timed: <A, E, R>(work: Effect.Effect<A, E, R>) => Effect.Effect<A, E | Error, R>
}) => {
  const { metadata } = given
  // (what was asked, by how it was judged and by the computers it led to: a reading may ask for a page a second time)
  const asked = new Set<string>()
  // (a name is looked up once in a reading, and leads where it led then)
  const known = new Map<string, readonly string[]>()
  const led = (url: URL) =>
    Effect.suspend(() => {
      const before = known.get(url.hostname)
      if (before) return Effect.succeed(before)
      return given.timed(leads(url, given.names)).pipe(Effect.tap((ips) => Effect.sync(() => known.set(url.hostname, ips))))
    })
  const to = (text: string) => Effect.try({ try: () => address(text), catch: (error) => (error instanceof Error ? error : new Error(String(error))) })
  // (a name says nothing of where it leads: the question does)
  const own = (url: URL, ips: readonly string[]) => {
    if (isIP(url.hostname.replace(/^\[|\]$/g, "")) || /(^|\.)localhost$/.test(url.hostname)) return {}
    if (ips.length === 0) return { leads: "", note: "This name cannot be looked up here, so where it leads is not known" }
    const ip = ips.find(isInner)
    return ip === undefined ? {} : { leads: ip, note: `This name leads to your own network: ${ip}` }
  }
  return {
    /** The address that is asked for first, `text` as it was given. */
    begin: (text: string) =>
      Effect.gen(function* () {
        const url = yield* to(text)
        const written = text.split("#")[0]!
        if (written !== url.href) yield* given.refuse({ resources: [written], metadata })
        // (a rule that denies it, before its name is looked up)
        yield* given.refuse({ resources: [url.href], metadata })
        const ips = yield* led(url)
        yield* given.ask({ resources: [url.href], save: given.site(url.href), metadata: { ...metadata, ...own(url, ips) } })
        return { url, ips } satisfies Step
      }),
    /** Where a redirect that `from` answered leads. */
    next: (location: string, from: Step) =>
      Effect.gen(function* () {
        const url = yield* to(new URL(location, from.url).href)
        const same = url.hostname === from.url.hostname
        const about = { ...metadata, url: url.href, redirectedFrom: from.url.href }
        yield* given.refuse({ resources: [url.href], metadata: about })
        // (one host goes on at the computer that answered)
        const ips = same && from.answered ? [from.answered] : same ? from.ips : yield* led(url)
        const step = { url, ips } satisfies Step
        const outside = from.answered ? !isInner(from.answered) : from.ips.length === 0 || from.ips.some((ip) => !isInner(ip))
        const inward = outside && !same && (ips.length === 0 || ips.some(isInner))
        if (!inward && url.origin === from.url.origin) return step
        const key = `${inward ? "inward" : "another"} ${url.href} ${ips.join()}`
        if (asked.has(key)) return step
        const where = ips.length > 0 ? `to your own computer or network: ${ips.find(isInner)}` : "to a name that cannot be looked up here, so where it leads is not known"
        const more = inward ? { glyd: true, note: `The page sends the reader on from ${from.url.host} ${where}` } : own(url, ips)
        yield* given.ask({ resources: [url.href], save: given.site(url.href), metadata: { ...about, ...more } })
        asked.add(key)
        return step
      }),
  }
}

/** Whether a rule's address names one site, with no `*` or `?` in the name. */
export const names = (resource: string) => /^https?:\/\/[^/*?#]+(?:$|[/?])/i.test(resource)
