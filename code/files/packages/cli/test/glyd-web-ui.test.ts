import { NodeFileSystem } from "@effect/platform-node"
import { GlydPage } from "@opencode/util/glyd-page"
import { expect, test } from "bun:test"
import { Effect } from "effect"
import { HttpServerRequest, HttpServerResponse } from "effect/http"
import { WebUi } from "../src/services/web-ui"

const html = '<!doctype html>\n<meta charset="utf-8">\n<title>x</title>'

test("the page comes from here each time it is opened: nothing that a browser keeps has the word, and the page's worker keeps nothing", async () => {
  const get = (pathname: string, headers: Record<string, string> = {}) =>
    Effect.gen(function* () {
      const transform = yield* WebUi.handler({ assets: { "index.html": html, "app.js": "app", "sw.js": "the page's own worker" } })
      const none = Effect.succeed(HttpServerResponse.empty({ status: 404 }))
      const request = HttpServerRequest.fromWeb(new Request(`http://127.0.0.1:4096${pathname}`, { headers }))
      const answer = yield* transform(none as never).pipe(Effect.provideService(HttpServerRequest.HttpServerRequest, request)) as Effect.Effect<HttpServerResponse.HttpServerResponse>
      return HttpServerResponse.toWeb(answer)
    }).pipe(Effect.provide(NodeFileSystem.layer), Effect.scoped, Effect.runPromise)
  const word = async (answer: Response) => /name="glyd-page" content="([^"]+)"/.exec(await answer.text())?.[1]

  // opened as a page, at the address or at a place in it: with the word, and kept by nobody
  for (const at of ["/", "/?settings=", "/workspace/example"]) {
    const page = await get(at, { "sec-fetch-dest": "document", "sec-fetch-mode": "navigate" })
    expect(page.headers.get("cache-control")).toBe("no-store")
    expect(GlydPage.is(await word(page))).toBe(true)
  }
  // to a script, a worker's among them, and in a frame: without
  for (const headers of [{}, { "sec-fetch-dest": "empty", "sec-fetch-mode": "navigate" }, { "sec-fetch-dest": "iframe", "sec-fetch-mode": "navigate" }, { "sec-fetch-dest": "document", "sec-fetch-mode": "cors" }])
    expect(await word(await get("/", headers as Record<string, string>))).toBeUndefined()

  const worker = await get("/sw.js", { "sec-fetch-dest": "serviceworker" })
  expect([worker.headers.get("cache-control"), worker.headers.get("content-type")?.split(";")[0]]).toEqual(["no-cache", "text/javascript"])
  expect(await worker.text()).toBe(GlydPage.worker)
  expect(await (await get("/app.js")).text()).toBe("app")
})
