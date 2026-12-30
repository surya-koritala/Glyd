import { GlydWeb } from "@opencode/core/glyd-web"
import { expect, test } from "bun:test"

test("an address has one spelling", () => {
  for (const [text, one] of [
    ["https://Example.COM", "https://example.com/"],
    ["https://example.com.:443/a#b", "https://example.com/a"],
    ["http://example.com:8080/a/./b/../c", "http://example.com:8080/a/c"],
    ["https://example.com/%7Euser/%41%2f%c3%a9?x=%2D", "https://example.com/~user/A%2F%C3%A9?x=-"],
    ["http://0x7f.1/", "http://127.0.0.1/"],
    ["http://[0:0::1]/", "http://[::1]/"],
  ] as const)
    expect(GlydWeb.address(text).href).toBe(one)
  for (const none of ["file:///etc/passwd", "https://a@b.example/", "no address", "https://./"]) expect(() => GlydWeb.address(none)).toThrow()
})

test("the networks that are not the public one", () => {
  for (const ip of ["127.0.0.1", "10.9.8.7", "172.31.0.1", "192.168.0.1", "169.254.169.254", "100.100.0.1", "0.0.0.0", "224.0.0.1", "255.255.255.255", "::1", "::", "fe80::1", "fe80::1%eth0", "fd00::1", "::ffff:127.0.0.1", "::ffff:a00:1", "64:ff9b::10.0.0.1", "2002:7f00:1::", "no address"])
    expect([ip, GlydWeb.isInner(ip)]).toEqual([ip, true])
  for (const ip of ["93.184.216.34", "1.1.1.1", "172.32.0.1", "100.128.0.1", "2606:4700::1111", "::ffff:1.1.1.1", "64:ff9b::1.1.1.1", "2002:101:101::"]) expect([ip, GlydWeb.isInner(ip)]).toEqual([ip, false])
})

test("a site is asked at an address, with its name in the head and for the certificate, and past every proxy", () => {
  expect(GlydWeb.at(new URL("https://example.com:8443/a?b"), "93.184.216.34")).toEqual({ href: "https://93.184.216.34:8443/a?b", ip: "93.184.216.34", host: "example.com:8443", init: { proxy: false, tls: { serverName: "example.com" } } })
  expect(GlydWeb.at(new URL("http://example.com/"), "2606:4700::1111")).toEqual({ href: "http://[2606:4700::1111]/", ip: "2606:4700::1111", host: "example.com", init: { proxy: false } })
  expect(GlydWeb.at(new URL("https://1.1.1.1/"), "1.1.1.1").init).toEqual({ proxy: false })
})

const NAMES = ["HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy"]

test("the proxy is the one that Bun's own fetch would take", async () => {
  // (a proxy that says that it was asked, and a site)
  const proxy = Bun.listen({ hostname: "127.0.0.1", port: 0, socket: { data: (socket) => void socket.end("HTTP/1.1 200 OK\r\ncontent-length: 5\r\n\r\nPROXY") } })
  const site = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch: () => new Response("DIRECT") })
  const before = NAMES.map((name) => [name, process.env[name]] as const)
  const to = `http://127.0.0.1:${proxy.port}`
  const url = new URL(`http://127.0.0.1:${site.port}/`)
  try {
    for (const env of [
      {},
      { HTTP_PROXY: to },
      { http_proxy: to },
      { ALL_PROXY: to },
      { all_proxy: to },
      { HTTPS_PROXY: to },
      { HTTP_PROXY: to, http_proxy: "" },
      ...["127.0.0.1", "*", "127.0.0.1:1", `127.0.0.1:${site.port}`, "0.0.1", ".0.0.1", "127.0.0.0/8", "10.0.0.0/8", " 127.0.0.1 , x", "", "x,,y"].map((list) => ({ HTTP_PROXY: to, NO_PROXY: list })),
      { HTTP_PROXY: to, no_proxy: "127.0.0.1" },
    ] as Record<string, string>[]) {
      for (const name of NAMES) delete process.env[name]
      Object.assign(process.env, env)
      const said = await (await fetch(url)).text()
      expect([env, GlydWeb.proxy(url) ? "PROXY" : "DIRECT"]).toEqual([env, said])
      // (and what is chosen is what happens)
      const [one] = GlydWeb.tries({ url, ips: ["127.0.0.1"] })
      expect(await (await fetch(one!.href, one!.init as RequestInit)).text()).toBe(said)
    }
  } finally {
    for (const [name, value] of before) value === undefined ? delete process.env[name] : (process.env[name] = value)
    proxy.stop(true)
    site.stop(true)
  }
  const spared = (host: string, list: string) => GlydWeb.proxy(new URL(`https://${host}/`), { https_proxy: to, NO_PROXY: list }) === false
  for (const list of ["example.com", ".example.com", "*.example.com", "EXAMPLE.com", "example.com:443"]) expect([spared("example.com", list), spared("a.example.com", list)]).toEqual([true, true])
  for (const list of ["ample.com", "example.com:8443", "example.org"]) expect(spared("example.com", list)).toBe(false)
})

test("a rule names a site, or it is a wide one", () => {
  for (const one of ["https://wiki.corp.example", "https://wiki.corp.example/*", "http://10.0.0.1:80/a*"]) expect(GlydWeb.names(one)).toBe(true)
  for (const wide of ["*", "https://*", "https://*.corp.example/*", "http?://wiki.corp.example/*", "https://wiki*"]) expect(GlydWeb.names(wide)).toBe(false)
})
