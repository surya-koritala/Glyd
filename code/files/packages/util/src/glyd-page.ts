// The word with which this server's own page asks for Glyd's settings. It is in the page that a browser opens as a page, and in no answer that a script gets: a browser
// says of itself what it opens, and no script can say it in its place. The page's program takes it out before a plugin of the page runs.
import { randomBytes, timingSafeEqual } from "node:crypto"

const word = randomBytes(32).toString("base64url")
const bytes = Buffer.from(word)
const same = timingSafeEqual
const from = Buffer.from

/** The page `html`, with the word where the browser opens it as a page. */
export function given(html: string, headers: Readonly<Record<string, string | undefined>>) {
  if (headers["sec-fetch-dest"] !== "document" || headers["sec-fetch-mode"] !== "navigate") return
  return html.replace(/<meta charset="utf-8">/i, (first) => `${first}\n<meta name="glyd-page" content="${word}">`)
}

/** Whether `said` is the word. */
export function is(said: string | undefined) {
  const theirs = from(said ?? "")
  return theirs.length === bytes.length && same(theirs, bytes)
}

export * as GlydPage from "./glyd-page.js"
