import { expect, test } from "bun:test"
import { given, is, opened, worker } from "../src/glyd-page"

test("the word is in a page that is opened as one, and in no answer to a script", () => {
  const html = '<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n<title>x</title>'
  expect(opened()).toBe(false)
  const page = given(html, { "sec-fetch-dest": "document", "sec-fetch-mode": "navigate" })
  expect(opened()).toBe(true)
  const word = /<meta name="glyd-page" content="([^"]+)">/.exec(page ?? "")?.[1]
  expect(word).toHaveLength(43)
  expect([is(word), is(`${word}x`), is(word!.toLowerCase()), is(""), is(undefined)]).toEqual([true, false, false, false, false])
  for (const dest of ["empty", "iframe", "embed", "object", "serviceworker", undefined])
    expect(given(html, { "sec-fetch-dest": dest, "sec-fetch-mode": "navigate" })).toBeUndefined()
  expect(given(html, { "sec-fetch-dest": "document", "sec-fetch-mode": "cors" })).toBeUndefined()
})

test("the worker that a browser gets answers nothing, clears what an earlier one kept, and takes itself away", async () => {
  const on: Record<string, (event: { waitUntil(work: Promise<unknown>): void }) => unknown> = {}
  const done: string[] = []
  const kept = new Set(["rune-v2:%2F:0a1b", "rune-v2-stage:%2F:0a1b", "rune-v2-0a1b2c3d4e5f", "workbox-precache-v2-http://127.0.0.1:4096/", "somebody's own"])
  const caches = { keys: async () => [...kept], delete: async (name: string) => kept.delete(name) }
  const self = {
    addEventListener: (name: string, work: (typeof on)[string]) => (on[name] = work),
    skipWaiting: () => done.push("at once"),
    registration: { unregister: async () => done.push(`gone, with ${kept.size} left`) },
  }
  new Function("self", "caches", worker)(self, caches)
  // (without this one a browser asks the server itself, for the page too)
  expect(Object.keys(on)).toEqual(["install", "activate"])
  const waits: Promise<unknown>[] = []
  for (const name of ["install", "activate"]) on[name]!({ waitUntil: (work) => void waits.push(work) })
  await Promise.all(waits)
  expect(done).toEqual(["at once", "gone, with 1 left"])
  expect([...kept]).toEqual(["somebody's own"])
})
