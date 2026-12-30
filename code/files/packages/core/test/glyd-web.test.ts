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

test("a site is asked at an address, with its name in the head and for the certificate", () => {
  expect(GlydWeb.at(new URL("https://example.com:8443/a?b"), "93.184.216.34")).toEqual({ href: "https://93.184.216.34:8443/a?b", host: "example.com:8443", tls: { serverName: "example.com" } })
  expect(GlydWeb.at(new URL("http://example.com/"), "2606:4700::1111")).toEqual({ href: "http://[2606:4700::1111]/", host: "example.com", tls: undefined })
  expect(GlydWeb.at(new URL("https://1.1.1.1/"), "1.1.1.1").tls).toBeUndefined()
  expect([GlydWeb.proxied(new URL("https://a.example"), { https_proxy: "http://p" }), GlydWeb.proxied(new URL("http://a.example"), { HTTPS_PROXY: "http://p" })]).toEqual([true, false])
})
