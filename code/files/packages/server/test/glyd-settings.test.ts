import { expect, test } from "bun:test"
import { GlydPage } from "@opencode/util/glyd-page"
import { GlydSettings } from "../src/glyd-settings"

const host = "127.0.0.1:4096"
const html = GlydPage.given('<meta charset="utf-8">', { "sec-fetch-dest": "document", "sec-fetch-mode": "navigate" })!
const word = /content="([^"]+)"/.exec(html)![1]!
const page = { "x-glyd-page": word, host, origin: `http://${host}`, "sec-fetch-site": "same-origin" }

test("the server's own page alone asks for Glyd's settings", async () => {
  const asked: unknown[] = []
  const ask = async (body: unknown) => (asked.push(body), { said: "well" })
  expect(await GlydSettings.call(page, "show", { model: "m", do: "save" }, ask)).toEqual({ said: "well" })
  expect(asked).toEqual([{ model: "m", do: "show" }])
  for (const headers of [
    // (a plugin of the page, whose requests are of this address too)
    { ...page, "x-glyd-page": undefined },
    { ...page, "x-glyd-page": "a guess" },
    { ...page, origin: "http://localhost:4096" },
    { ...page, origin: "http://127.0.0.1:5173" },
    { ...page, origin: "https://opencode.ai" },
    { ...page, origin: "null" },
    { ...page, "sec-fetch-site": "same-site" },
    { ...page, "sec-fetch-site": "cross-site" },
    // (a program with the password and no browser)
    { "x-glyd-page": word, host },
    { "x-glyd-page": word, origin: page.origin },
  ])
    expect(await GlydSettings.call(headers, "show", {}, ask)).toEqual({ trouble: "Glyd's settings are changed from Glyd Code's own page alone." })
  expect(await GlydSettings.call(page, "unload", {}, ask)).toEqual({ trouble: "Glyd's settings have no unload." })
  expect(asked).toHaveLength(1)
})
