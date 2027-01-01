// The word with which this server's own page asks for Glyd's settings. It is in the page that a browser opens as a page, and in no answer that a script gets: a browser
// says of itself what it opens, and no script can say it in its place. The page's program takes it out before a plugin of the page runs.
import { randomBytes, timingSafeEqual } from "node:crypto"

const word = randomBytes(32).toString("base64url")
const bytes = Buffer.from(word)
const same = timingSafeEqual
const from = Buffer.from

let out = false

/** Whether a page was given out: Glyd Code is then in a browser, and not in a terminal. */
export const opened = () => out

/** The page `html`, with the word where the browser opens it as a page. */
export function given(html: string, headers: Readonly<Record<string, string | undefined>>) {
  if (headers["sec-fetch-dest"] !== "document" || headers["sec-fetch-mode"] !== "navigate") return
  out = true
  return html.replace(/<meta charset="utf-8">/i, (first) => `${first}\n<meta name="glyd-page" content="${word}">`)
}

/**
 * What a browser gets for the script of the page's service worker. The page's own keeps a copy of the page and answers with it from the second time on, and a copy has no word: after
 * one reload the page could not ask for Glyd's settings any more. The page comes from this computer, so nothing of it has to be kept. This worker answers nothing, takes away what
 * an earlier one has kept, and then itself: the next time the page comes from here.
 */
export const worker = `self.addEventListener("install", () => self.skipWaiting())
self.addEventListener("activate", (event) =>
  event.waitUntil(
    (async () => {
      const kept = (await caches.keys()).filter((name) => /^(rune-v2|workbox-precache)/.test(name))
      await Promise.all(kept.map((name) => caches.delete(name)))
      await self.registration.unregister()
    })(),
  ),
)
`

/** Whether `said` is the word. */
export function is(said: string | undefined) {
  const theirs = from(said ?? "")
  return theirs.length === bytes.length && same(theirs, bytes)
}

export * as GlydPage from "./glyd-page.js"
