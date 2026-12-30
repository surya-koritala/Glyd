// From OpenCode 2.6.7 (MIT, https://github.com/anomalyco/opencode), whose later versions have the model write a script instead, and give it the raw page. A page as clean
// text is what a small window can hold.
export * as WebFetchTool from "./webfetch.js"

import type { Context } from "@opencode/plugin/effect/plugin"
import { ToolFailure } from "@opencode/ai/effect"
import { Duration, Effect, Schema } from "effect"
import { FetchHttpClient, HttpClient, HttpClientError, HttpClientRequest, HttpClientResponse } from "effect/http"
import { Parser } from "htmlparser2"
import { GlydWeb } from "../../glyd-web.js"
import { Mime } from "../../mime.js"
import { Permission } from "../../permission.js"
import { convertHTMLToMarkdown, MAX_MARKDOWN_BYTES } from "../html-markdown.js"
import { collectBoundedResponseBody } from "../http-body.js"

export const name = "webfetch"
export const MAX_RESPONSE_BYTES = MAX_MARKDOWN_BYTES
export const DEFAULT_TIMEOUT_SECONDS = 30
export const MAX_TIMEOUT_SECONDS = 120

export const description = `Fetch content from an HTTP or HTTPS URL and return it as text, markdown, or HTML. Markdown is the default.

Use a more targeted tool when one is available. This tool is read-only. Large text results may be replaced with a preview while the complete output is retained in managed storage.`

const Timeout = Schema.Finite.check(Schema.isGreaterThan(0), Schema.isLessThanOrEqualTo(MAX_TIMEOUT_SECONDS))

export const Input = Schema.Struct({
  url: Schema.String.annotate({ description: "The HTTP or HTTPS URL to fetch content from" }),
  format: Schema.Literals(["text", "markdown", "html"])
    .annotate({ description: "The format to return the content in. Defaults to markdown." })
    .pipe(Schema.withDecodingDefaultKey(Effect.succeed("markdown" as const))),
  timeout: Schema.optionalKey(Timeout).annotate({
    description: `Optional timeout in seconds (maximum: ${MAX_TIMEOUT_SECONDS})`,
  }),
})

const Output = Schema.Struct({
  contentType: Schema.String,
  output: Schema.String,
})
type Format = (typeof Input.Type)["format"]

const acceptHeader = (format: Format) => {
  switch (format) {
    case "markdown":
      return "text/markdown;q=1.0, text/x-markdown;q=0.9, text/plain;q=0.8, text/html;q=0.7, */*;q=0.1"
    case "text":
      return "text/plain;q=1.0, text/markdown;q=0.9, text/html;q=0.8, */*;q=0.1"
    case "html":
      return "text/html;q=1.0, application/xhtml+xml;q=0.9, text/plain;q=0.8, text/markdown;q=0.7, */*;q=0.1"
  }
}

const headers = (format: Format, userAgent: string) => ({
  "User-Agent": userAgent,
  Accept: acceptHeader(format),
  "Accept-Language": "en-US,en;q=0.9",
})

const openCodeUserAgent =
  "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko); compatible; GlydCode-User/1.0; +https://getglyd.com"

const isCloudflareChallenge = (response: HttpClientResponse.HttpClientResponse) =>
  response.status === 403 && response.headers["cf-mitigated"] === "challenge"

export const MAX_REDIRECTS = 10
const redirectStatuses = new Set([301, 302, 303, 307, 308])

/** Asks for the page at the first address that answers, of those it was judged by. */
const send = (http: HttpClient.HttpClient, step: GlydWeb.Step, format: Format, userAgent: string) => {
  const [first, ...rest] = GlydWeb.tries(step).map((to) =>
    http
      .execute(HttpClientRequest.get(to.href).pipe(HttpClientRequest.setHeaders({ ...headers(format, userAgent), ...(to.host && { host: to.host }) })))
      .pipe(
        Effect.provideService(FetchHttpClient.RequestInit, { redirect: "manual", ...to.init } as RequestInit),
        Effect.map((response) => ({ response, answered: to.ip })),
      ),
  )
  return rest.reduce((before, next) => before.pipe(Effect.catchIf(HttpClientError.isHttpClientError, () => next)), first!)
}

const collectBody = (response: HttpClientResponse.HttpClientResponse) =>
  collectBoundedResponseBody(
    response,
    MAX_RESPONSE_BYTES,
    () => new Error(`Response too large (exceeds ${MAX_RESPONSE_BYTES} byte limit)`),
  )

const isImageAttachment = (mime: string) =>
  mime.startsWith("image/") && mime !== "image/svg+xml" && mime !== "image/vnd.fastbidsheet"
const convert = (content: string, contentType: string, format: Format) => {
  if (!contentType.includes("text/html")) return content
  if (format === "markdown") return convertHTMLToMarkdown(content)
  if (format === "text") return extractTextFromHTML(content)
  return content
}

export const Plugin = {
  id: "opencode.tool.webfetch",
  effect: Effect.fn("WebFetchTool.Plugin")(function* (ctx: Context) {
    const http = yield* HttpClient.HttpClient
    const permission = yield* Permission.Service
    const names = yield* GlydWeb.Lookup

    yield* ctx.tool
      .transform((editor) =>
        editor.add({
          name,
          options: { codemode: false },
          description,
          input: Input,
          output: Output,
          execute: (input, context) =>
            Effect.gen(function* () {
              const seconds = input.timeout ?? DEFAULT_TIMEOUT_SECONDS
              const timed = <A, E, R>(work: Effect.Effect<A, E, R>) =>
                work.pipe(Effect.timeoutOrElse({ duration: Duration.seconds(seconds), orElse: () => Effect.fail(new Error("Request timed out")) }))
              const guard = GlydWeb.guard({
                names,
                metadata: input,
                site: Permission.site,
                timed,
                ask: (request) => permission.assert({ action: name, ...request, ...Permission.invocation(context) }),
                refuse: (request) => permission.assertNotDenied({ action: name, ...request, ...Permission.invocation(context) }),
              })
              const start = yield* guard.begin(input.url)
              // Redirects are followed here and not in fetch, so that each address is judged before it is asked for.
              const follow = Effect.fnUntraced(function* (userAgent: string) {
                let step: GlydWeb.Step = start
                for (let redirects = 0; ; redirects++) {
                  const { response, answered } = yield* timed(send(http, step, input.format, userAgent))
                  const location = response.headers.location
                  if (!redirectStatuses.has(response.status) || !location) return { response, url: step.url }
                  if (redirects >= MAX_REDIRECTS)
                    return yield* Effect.fail(new Error(`Too many redirects (more than ${MAX_REDIRECTS})`))
                  step = yield* guard.next(location, { ...step, answered })
                }
              })
              const { body, contentType } = yield* Effect.gen(function* () {
                let got = yield* follow(openCodeUserAgent)
                if (isCloudflareChallenge(got.response)) got = yield* follow("opencode")
                const { response } = got
                if (response.status < 200 || response.status >= 300)
                  return yield* Effect.fail(new Error(`StatusCode: non 2xx status code (${response.status} GET ${got.url.href})`))
                const contentType = response.headers["content-type"] || ""
                const mime = Mime.essence(contentType)
                if (isImageAttachment(mime))
                  return yield* Effect.fail(new Error(`Unsupported fetched image content type: ${mime}`))
                if (!Mime.isTextual(mime))
                  return yield* Effect.fail(new Error(`Unsupported fetched file content type: ${mime}`))
                return { body: yield* timed(collectBody(response)), contentType }
              })
              const content = new TextDecoder().decode(body)
              const output = yield* Effect.try({
                try: () => convert(content, contentType, input.format),
                catch: (error) => error,
              })
              return { output: { contentType, output }, content: output, metadata: { contentType } }
            }).pipe(Effect.mapError((error) => new ToolFailure({ message: `Unable to fetch ${input.url}`, error }))),
        }),
      )
      .pipe(Effect.orDie)
  }),
}

export function extractTextFromHTML(html: string) {
  let text = ""
  let skipDepth = 0
  const parser = new Parser({
    onopentag(name) {
      if (skipDepth > 0 || ["script", "style", "noscript", "iframe", "object", "embed"].includes(name)) skipDepth++
    },
    ontext(input) {
      if (skipDepth === 0) text += input
    },
    onclosetag() {
      if (skipDepth > 0) skipDepth--
    },
  })
  parser.write(html)
  parser.end()
  return text.trim()
}

export { convertHTMLToMarkdown }
