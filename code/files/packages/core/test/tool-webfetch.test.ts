// From OpenCode 2.6.7 (MIT, https://github.com/anomalyco/opencode).
import { describe, expect, test } from "bun:test"
import { Duration, Effect, Fiber, Layer, Schema } from "effect"
import * as TestClock from "effect/testing/TestClock"
import { HttpClient, HttpClientRequest, HttpClientResponse } from "effect/http"
import { AppNodeBuilder } from "@opencode/core/effect/app-node-builder"
import { Config } from "@opencode/core/config"
import { Flag } from "@opencode/core/flag"
import { LayerNode } from "@opencode/util/effect/layer-node"
import { LayerNodePlatform } from "@opencode/util/effect/app-node-platform"
import { Permission } from "@opencode/core/permission"
import { Session } from "@opencode/core/session"
import { Tool } from "@opencode/core/tool"
import { GlydApart } from "@opencode/core/glyd-apart"
import { GlydWeb } from "@opencode/core/glyd-web"
import { WebFetchTool } from "@opencode/core/tool/plugin/webfetch"
import { makeLocationNode } from "@opencode/util/effect/app-node"
import { testEffect } from "./lib/effect"
import { permissionLayer } from "./lib/permission"
import { toolIdentity, executeTool, registerToolPlugin, toolDefinitions, toolNodeReplacements } from "./lib/tool"

const webFetchToolNode = makeLocationNode({
  name: "test/webfetch-tool-plugin",
  layer: Layer.effectDiscard(registerToolPlugin(WebFetchTool.Plugin)).pipe(Layer.provide(Layer.succeed(GlydWeb.Lookup, (host) => Effect.succeed(leads(host))))),
  deps: [Tool.node, Config.node, Flag.node, Permission.node, LayerNodePlatform.httpClient],
})

/** Where the names of a test lead: to a computer of the public network, where the test does not say another. */
const names = new Map<string, readonly string[]>()
const leads = (host: string) => names.get(host) ?? (host === "localhost" ? ["127.0.0.1"] : ["93.184.216.34"])

const sessionID = Session.ID.make("ses_webfetch_test")
const webFetchUserAgent =
  "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko); compatible; GlydCode-User/1.0; +https://getglyd.com"
const requests: Array<{ readonly url: string; readonly at: string; readonly headers: Record<string, string> }> = []
const assertions: Permission.AssertInput[] = []
const checks: Permission.AssertInput[] = []
const denied = new Set<string>()
/** Nobody is there to say yes to what is always asked about. */
let nobody = false
let respond = (_request: HttpClientRequest.HttpClientRequest) =>
  Effect.succeed(new Response("hello", { headers: { "content-type": "text/plain" } }))

const http = Layer.succeed(
  HttpClient.HttpClient,
  HttpClient.make((request) =>
    Effect.sync(() => {
      // (asked at the address, with the name in the head)
      const [at, named] = [new URL(request.url), new URL(request.url)]
      if (request.headers.host) named.host = request.headers.host
      requests.push({ url: named.href, at: at.hostname, headers: request.headers })
    }).pipe(
      Effect.andThen(respond(request)),
      Effect.map((response) => HttpClientResponse.fromWeb(request, response)),
    ),
  ),
)
const permission = permissionLayer({
  assert: (input) =>
    Effect.sync(() => assertions.push(input)).pipe(
      Effect.andThen(
        input.resources.some((resource) => denied.has(resource)) || (nobody && input.metadata?.glyd === true)
          ? Effect.fail(new Permission.BlockedError({ rules: [], permission: input.action, resources: input.resources }))
          : Effect.void,
      ),
    ),
  assertNotDenied: (input) =>
    Effect.sync(() => checks.push(input)).pipe(
      Effect.andThen(
        input.resources.some((resource) => denied.has(resource))
          ? Effect.fail(
              new Permission.BlockedError({ rules: [], permission: input.action, resources: input.resources }),
            )
          : Effect.void,
      ),
    ),
})
const toolLayer = (replacements: LayerNode.Replacements = []) =>
  AppNodeBuilder.build(LayerNode.group([Tool.node, webFetchToolNode]), [
    ...toolNodeReplacements(permission),
    ...replacements,
  ])
const it = testEffect(toolLayer([LayerNodePlatform.httpClient.replace(http)]))
const live = testEffect(toolLayer())

const reset = () => {
  requests.length = 0
  assertions.length = 0
  checks.length = 0
  denied.clear()
  names.clear()
  nobody = false
  respond = () => Effect.succeed(new Response("hello", { headers: { "content-type": "text/plain" } }))
}

const call = (input: typeof WebFetchTool.Input.Type, id = "call-webfetch") => ({
  sessionID,
  ...toolIdentity,
  call: { type: "tool-call" as const, id, name: "webfetch", input },
})

describe("WebFetchTool helpers", () => {
  test("defaults format and rejects invalid timeout controls", () => {
    const decode = Schema.decodeUnknownSync(WebFetchTool.Input)
    expect(decode({ url: "https://example.com" })).toEqual({ url: "https://example.com", format: "markdown" })
    expect(() => decode({ url: "https://example.com", timeout: 0 })).toThrow()
    expect(() => decode({ url: "https://example.com", timeout: WebFetchTool.MAX_TIMEOUT_SECONDS + 1 })).toThrow()
  })

  test("ports HTML text and markdown conversions without active content", () => {
    const html =
      "<h1>Hello</h1><script>bad()</script><p>world <strong>wide</strong> <product-name>today</product-name></p><style>.bad {}</style>"
    expect(WebFetchTool.extractTextFromHTML(html)).toBe("Helloworld wide today")
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe("# Hello\n\nworld **wide** today")
  })

  test("renders headings, inline semantics, links, images, breaks, and thematic breaks", () => {
    const html = `<h2>Read <em>this</em></h2><p><a href="https://example.com/a (b)" title="Example">docs</a><br><img src="diagram.png" alt="a ] b"></p><hr><p><del>old</del></p>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(
      `## Read *this*\n\n[docs](https://example.com/a%20\\(b\\) "Example")  \n![a \\] b](diagram.png)\n\n---\n\n~~old~~`,
    )
  })

  test("preserves inline and preformatted code verbatim with safe fences", () => {
    const html = `<p>Use <code>say(\`hello\`)</code> now.</p><pre><code class="language-ts">const fence = \`\`\`\n&amp; stays decoded</code></pre>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(
      `Use \`\`say(\`hello\`)\`\` now.\n\n~~~ts\nconst fence = \`\`\`\n& stays decoded\n~~~`,
    )
  })

  test.each([
    ["`x`", "`` `x` ``"],
    ["`x", "`` `x ``"],
    ["x`", "`` x` ``"],
    ["`", "`` ` ``"],
    ["``", "``` `` ```"],
    ["``x`", "``` ``x` ```"],
    ["say(`x`)", "``say(`x`)``"],
    ["a``b`c", "```a``b`c```"],
    ["x", "`x`"],
    [" x ", "`  x  `"],
    [" x", "`  x `"],
    ["x ", "` x  `"],
    ["   ", "`   `"],
    [" ` ", "``  `  ``"],
  ])("preserves inline code boundaries for %j", (content, expected) => {
    expect(WebFetchTool.convertHTMLToMarkdown(`<p>Use <code>${content}</code>.</p>`)).toBe(`Use ${expected}.`)
  })

  test.each([
    ["discarded trailing backtick after ASCII", "x`", 7, "``x``"],
    ["discarded trailing backtick after Unicode", "😀`", 10, "``😀``"],
    ["discarded trailing backtick with spare room", "x`", 9, "``x``"],
    ["retained trailing backtick", "x`", 10, "`` x` ``"],
    ["new trailing backtick from an internal run", "x`y", 8, "``x``"],
    ["leading backtick without padding room", "`x", 8, ""],
    ["leading backtick alone fits", "`x", 9, "`` ` ``"],
    ["leading backtick with payload fits", "`x", 10, "`` `x ``"],
    ["all backticks truncated", "``", 11, "``` ` ```"],
    ["all backticks fit", "``", 12, "``` `` ```"],
    ["mixed internal runs truncated", "a``b`c", 11, "```a```"],
    ["Unicode code point cannot fit", "😀`", 9, ""],
    ["ordinary payload cannot fit", "x", 3, ""],
    ["spaces cannot fit", "   ", 4, ""],
    ["space-only prefix fits", "   ", 5, "` `"],
    ["truncated prefix becomes space-only", " x", 6, "` `"],
    ["discarded trailing space", "x ", 5, "`x`"],
  ] as const)("fits inline code to its emitted boundaries: %s", (_name, content, spare, expected) => {
    const prefix = "x".repeat(WebFetchTool.MAX_RESPONSE_BYTES - 64 * 1024 - spare)
    const html = `<p>${prefix}<code>${content}</code></p>`
    expect(Buffer.byteLength(html)).toBeLessThanOrEqual(WebFetchTool.MAX_RESPONSE_BYTES)
    const output = WebFetchTool.convertHTMLToMarkdown(html)
    expect(output.slice(0, prefix.length)).toBe(prefix)
    expect(output.slice(prefix.length)).toBe(expected)
    expect(Buffer.byteLength(output)).toBeLessThanOrEqual(WebFetchTool.MAX_RESPONSE_BYTES)
  })

  test("keeps nested ordered and unordered lists structurally readable", () => {
    const html = `<ol start="3"><li>alpha<ul><li>nested <strong>item</strong></li></ul></li><li><p>beta first</p><p>beta second</p></li></ol>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(
      `3. alpha\n\n   - nested **item**\n\n4. beta first\n\n   beta second`,
    )
  })

  test("renders blockquotes and tables as readable Markdown", () => {
    const html = `<blockquote><p>quoted <em>text</em></p><ul><li>point</li></ul></blockquote><table><thead><tr><th>Name</th><th>Value</th></tr></thead><tbody><tr><td>one</td><td><code>1</code></td></tr></tbody></table>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(
      `> quoted *text*\n\n> - point\n\n| Name | Value |\n| --- | --- |\n| one | \`1\` |`,
    )
  })

  test("decodes entities and normalizes prose whitespace without joining words", () => {
    const html = `<p>alpha\n  <span>&amp; beta</span> <unknown>caf&eacute;</unknown>&nbsp;gamma 😀</p><p>delta</p>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(`alpha & beta café gamma 😀\n\ndelta`)
  })

  test("omits active and fallback content while retaining surrounding prose", () => {
    const html = `<p>before <script><b>bad</b></script><style>bad</style><noscript>bad</noscript><iframe>bad</iframe><object>bad</object><embed src="bad"><meta content="bad"><link href="bad"><template>bad</template> after</p>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe("before after")
  })

  test("is deterministic and bounded for malformed input across parser chunks", () => {
    const html = `<main><p>${"visible &amp; text ".repeat(4_096)}</main></p></unknown>`
    const first = WebFetchTool.convertHTMLToMarkdown(html)
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(first)
    expect(first.startsWith("visible & text visible & text")).toBe(true)
    expect(first.length).toBeLessThanOrEqual(html.length)
  })

  test("a link's address and title are kept to a length, written once however often the link is closed", () => {
    const long = "x(".repeat(2 * 1024 * 1024)
    const began = performance.now()
    const text = WebFetchTool.convertHTMLToMarkdown(`<a href="https://e.example/${long}" title="${long}">${"<p>word</p>".repeat(20_000)}</a><p>after</p>`)
    expect(performance.now() - began).toBeLessThan(15_000)
    expect(Buffer.byteLength(text)).toBeLessThanOrEqual(5 * 1024 * 1024)
    const one = WebFetchTool.convertHTMLToMarkdown(`<p><a href="https://e.example/${long}" title="${long}">docs</a> after</p>`)
    expect(one.startsWith("[docs](https://e.example/x\\(")).toBe(true)
    expect(one.endsWith(" after")).toBe(true)
    expect(Buffer.byteLength(one)).toBeLessThan(40 * 1024)
  })

  test("a page is read no further than there is room for", () => {
    const page = (rest: number) => `${"<p>word word word</p>".repeat(400_000)}${"<a href='x'><b>y</b></a>".repeat(rest)}`
    const read = (html: string) => {
      const began = performance.now()
      WebFetchTool.convertHTMLToMarkdown(html)
      return performance.now() - began
    }
    read(page(0))
    const [short, long] = [read(page(0)), read(page(1_500_000))]
    expect(long).toBeLessThan(short * 2 + 500)
  })

  test("defaults to the production byte budget with room for closing syntax", () => {
    const output = WebFetchTool.convertHTMLToMarkdown("x".repeat(WebFetchTool.MAX_RESPONSE_BYTES))
    expect(WebFetchTool.MAX_RESPONSE_BYTES).toBe(5 * 1024 * 1024)
    expect(output).toHaveLength(WebFetchTool.MAX_RESPONSE_BYTES - 64 * 1024)
  })

  test.each(["\u00e9", "\u{1f600}"])("preserves UTF-8 boundaries at the content limit for %s", (character) => {
    const budget = WebFetchTool.MAX_RESPONSE_BYTES - 64 * 1024
    const fitting = "aa" + character.repeat(Math.floor((budget - 2) / Buffer.byteLength(character)))
    expect(WebFetchTool.convertHTMLToMarkdown(fitting)).toBe(fitting)
    const truncated = WebFetchTool.convertHTMLToMarkdown(fitting + character)
    expect(truncated).toBe(fitting)
    expect(Buffer.byteLength(truncated)).toBe(Buffer.byteLength(fitting))
  })

  test("bounds deeply nested list output and fragmented code fences", () => {
    const lists = `${"<ul><li>item".repeat(2_000)}${"</li></ul>".repeat(2_000)}`
    const quotes = `${"<blockquote><p>item".repeat(2_000)}${"</p></blockquote>".repeat(2_000)}`
    const code = `<pre>${"` x ".repeat(4_096)}</pre>`
    expect(WebFetchTool.convertHTMLToMarkdown(lists).length).toBeLessThan(lists.length * 4)
    expect(WebFetchTool.convertHTMLToMarkdown(quotes).length).toBeLessThan(quotes.length * 4)
    expect(() => WebFetchTool.convertHTMLToMarkdown(code)).not.toThrow()
    expect(
      WebFetchTool.convertHTMLToMarkdown(
        "<div>".repeat(20_000) + "safe<script><b>bad</b>&amp;</script><p>tail &amp;</p>",
      ),
    ).toBe("safe tail &")
  })

  test("escapes prose that would otherwise become Markdown structure", () => {
    expect(WebFetchTool.convertHTMLToMarkdown(`<p># heading</p><p>1. item</p><p>---</p><p>a | b</p>`)).toBe(
      `\\# heading\n\n1\\. item\n\n\\---\n\na \\| b`,
    )
  })

  test("preserves code whitespace and quotes every line of multiline blocks", () => {
    const html = `<blockquote><pre>line  \n\n\nnext</pre><table><tr><td>a|b</td><td>c</td></tr></table></blockquote>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(
      `> \`\`\`\n> line  \n> \n> \n> next\n> \`\`\`\n\n> | a\\|b | c |\n> | --- | --- |`,
    )
  })

  test("keeps nested blockquotes inside their outer quote", () => {
    const html = `<blockquote><p>outer</p><blockquote><p>inner</p></blockquote><p>end</p></blockquote>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(`> outer\n>\n> > inner\n>\n> end`)
  })

  test("keeps visible whitespace around inline emphasis", () => {
    expect(WebFetchTool.convertHTMLToMarkdown(`<p>a<strong> b</strong> c a <em>b </em>c</p>`)).toBe(`a **b** c a *b* c`)
    expect(WebFetchTool.convertHTMLToMarkdown(`a<strong> </strong>b a<em> </em>b`)).toBe(`a b a b`)
  })

  test("captures formatting elements inside preformatted content as code only", () => {
    expect(WebFetchTool.convertHTMLToMarkdown(`<pre><b>x</b><i>y</i><del>z</del></pre>`)).toBe(`\`\`\`\nxyz\n\`\`\``)
  })

  test("normalizes multiline table cells without changing their columns", () => {
    const html = `<table><tr><td>x<br>y</td><td><code>a|b</code></td><td><p>first</p><p>second</p></td></tr></table>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(`| x y | \`a\\|b\` | first second |\n| --- | --- | --- |`)
  })

  test("flattens nested tables without corrupting the outer table", () => {
    const html = `<table><tr><th>Parent</th><th>Sibling</th></tr><tr><td>Before<table><tr><th>Key</th><th>Value</th></tr><tr><td>A</td><td>1</td></tr></table>After</td><td>Tail</td></tr></table>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(
      `| Parent | Sibling |\n| --- | --- |\n| Before Key Value A 1 After | Tail |`,
    )
  })

  test("preserves loose text around malformed table rows", () => {
    expect(WebFetchTool.convertHTMLToMarkdown(`<table>before<tr><td>cell</td></tr>after</table>`)).toBe(
      `before after\n\n| cell |\n| --- |`,
    )
    expect(WebFetchTool.convertHTMLToMarkdown(`<table>alpha</table>`)).toBe(`alpha`)
  })

  test("escapes tilde fences and removes empty emphasis markers", () => {
    expect(WebFetchTool.convertHTMLToMarkdown(`<p>~~~</p><p><strong></strong>content</p><p>~~~</p>`)).toBe(
      `\\~\\~\\~\n\ncontent\n\n\\~\\~\\~`,
    )
  })

  test("does not confuse source NUL text with buffered code", () => {
    expect(WebFetchTool.convertHTMLToMarkdown(`<p>before \u00000\u0000 after</p><pre>code</pre>`)).toBe(
      `before \u00000\u0000 after\n\n\`\`\`\ncode\n\`\`\``,
    )
  })

  test("preserves multiline inline code verbatim", () => {
    expect(WebFetchTool.convertHTMLToMarkdown(`<p><code>first\n\n\nsecond  </code></p>`)).toBe(
      "` first\n\n\nsecond   `",
    )
  })

  test("prefixes inline code at the start of a blockquote line", () => {
    expect(WebFetchTool.convertHTMLToMarkdown(`<blockquote><code>x</code> y</blockquote>`)).toBe(`> \`x\` y`)
  })

  test("keeps links nested in inline code associated with their text", () => {
    const html = `<dl><dt><code>socket = new <a href="#constructor">WebSocket</a>(url)</code><dd>Creates one.</dl>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(
      `**\` socket = new  \`[\`WebSocket\`](#constructor)\`(url)\`**\n: Creates one.`,
    )
    expect(WebFetchTool.convertHTMLToMarkdown(`<code><a href="#x">x</a></code> after`)).toBe(`[\`x\`](#x) after`)
    expect(
      WebFetchTool.convertHTMLToMarkdown(
        `<dl><dt><code><var>socket</var> = new <code><a href="#constructor">WebSocket</a></code>(<var>url</var>)</code><dd>Creates one.</dl>`,
      ),
    ).toBe(`**\` socket = new  \`[\`WebSocket\`](#constructor)\`(url)\`**\n: Creates one.`)
    expect(WebFetchTool.convertHTMLToMarkdown(`<code>a<a href="/x">b<a href="/y">c</a>d</a>e</code>`)).toBe(
      `\`a\`[\`b\`](\/x)[\`c\`](\/y)\`de\``,
    )
    expect(WebFetchTool.convertHTMLToMarkdown(`<code>a<a href="/x">b</code>c`)).toBe(`\`a\`[\`b\`](\/x)c`)
    expect(WebFetchTool.convertHTMLToMarkdown(`<code>a<a href="/x"><div>b</div>c</a>d</code>`)).toBe(
      `\`a\`[](\/x)\n\n\`bcd\``,
    )
  })

  test("indents nested list continuations and preserves ordered numbering", () => {
    const html = `<ol start="0"><li value="4"><p>first</p><p>continued</p><ul><li><p>nested</p><p>continued nested</p></li></ul></li><li>next</li></ol>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(
      `4. first\n\n   continued\n\n   - nested\n\n     continued nested\n\n5. next`,
    )
  })

  test("renders block content outside link syntax", () => {
    expect(WebFetchTool.convertHTMLToMarkdown(`<a href="/docs">before<div>block</div>after</a>`)).toBe(
      `[before](/docs)\n\nblock\n\n[after](/docs)`,
    )
  })

  test("recovers nested anchors without unmatched Markdown syntax", () => {
    expect(WebFetchTool.convertHTMLToMarkdown(`<a href="/a">x<a href="/b">y</a>z</a>`)).toBe(`[x](/a)[y](/b)z`)
  })

  test("keeps emphasis whitespace through neutral wrappers", () => {
    expect(WebFetchTool.convertHTMLToMarkdown(`<p>a<strong><span> bold</span></strong>c</p>`)).toBe(`a **bold** c`)
  })

  test("flattens preformatted content inside table cells", () => {
    const html = `<table><tr><td><pre>a|b\nnext</pre></td><td><code>x|y</code></td></tr></table>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(`| a\\|b next | \`x\\|y\` |\n| --- | --- |`)
  })

  test("preserves Unicode in inline constructs", () => {
    const payload = "😀".repeat(16)
    const cases = [
      [`<strong>${payload}</strong>`, `**${payload}**`],
      [`<a href="/docs">${payload}</a>`, `[${payload}](/docs)`],
      [`<img src="image.png" alt="${payload}">`, `![${payload}](image.png)`],
      [`<code>${payload}</code>`, `\`${payload}\``],
    ] as const
    for (const [html, expected] of cases) {
      expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(expected)
    }
  })

  test("preserves block content and following lists", () => {
    const payload = "x".repeat(256)
    const table = WebFetchTool.convertHTMLToMarkdown(
      `<table><tr><th>Name</th></tr><tr><td>${payload}</td></tr></table>`,
    )
    const list = WebFetchTool.convertHTMLToMarkdown(`<ul><li>${payload}</li></ul><ul><li>next</li></ul>`)
    const code = WebFetchTool.convertHTMLToMarkdown(`<pre>${payload}</pre>`)
    expect(table).toBe(`| Name |\n| --- |\n| ${payload} |`)
    expect(list).toBe(`- ${payload}\n\n- next`)
    expect(code).toBe(`\`\`\`\n${payload}\n\`\`\``)
  })

  test("keeps quoted code with long delimiter runs inside a safe closed fence", () => {
    const payload = `${"`".repeat(32)}${"~".repeat(32)}${"x".repeat(64)}`
    const output = WebFetchTool.convertHTMLToMarkdown(`<blockquote><pre>${payload}</pre></blockquote>`)
    expect(output).toBe(`> ${"`".repeat(33)}\n> ${payload}\n> ${"`".repeat(33)}`)
  })

  test("separates reconstructed tables from adjacent inline and quoted content", () => {
    const html = `intro<table><tr><td>x</td></tr></table>outro<blockquote>quote<table><tr><td>cell</td></tr></table></blockquote><ul><li>item<table><tr><td>cell</td></tr></table></li></ul>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(
      `intro\n\n| x |\n| --- |\n\noutro\n\n> quote\n\n> | cell |\n> | --- |\n\n- item\n\n| cell |\n| --- |`,
    )
  })

  test("keeps multiline quoted code closed before following prose", () => {
    const html = `<blockquote><pre>${"x\n".repeat(16)}</pre></blockquote><p>tail</p>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(`> \`\`\`\n${"> x\n".repeat(16)}> \`\`\`\n\ntail`)
  })

  test("keeps active content suppressed when depth fallback begins", () => {
    const html = `<object>${"<div>".repeat(10_001)}LEAK${"</div>".repeat(10_001)}</object><p>visible</p>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe("visible")
  })

  test("keeps visible text after depth fallback begins inside preformatted content", () => {
    const html = `<pre>${"<i>".repeat(10_001)}visible${"</i>".repeat(10_001)}</pre><p>after</p>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe("visible after")
  })

  test("resumes links around every block structure", () => {
    const html = `<a href="/x">before<blockquote><p>quote</p></blockquote><ul><li>item</li></ul><pre>code</pre><table><tr><td>cell</td></tr></table>after</a>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(
      `[before](/x)\n\n> quote\n\n- item\n\n\`\`\`\ncode\n\`\`\`\n\n| cell |\n| --- |\n\n[after](/x)`,
    )
  })

  test("indents child lists from the actual parent marker width", () => {
    expect(WebFetchTool.convertHTMLToMarkdown(`<ol start="100"><li>outer<ul><li>inner</li></ul></li></ol>`)).toBe(
      `100. outer\n\n     - inner`,
    )
  })

  test("renders captions and definition lists with readable boundaries", () => {
    const html = `<table><caption>Cache modes</caption><tr><th>Name</th><th>Meaning</th></tr><tr><td>A</td><td>Local</td></tr></table><dl><dt>Cache</dt><dd>A local store</dd><dt>Origin</dt><dd>The remote source</dd></dl>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(
      `Cache modes\n\n| Name | Meaning |\n| --- | --- |\n| A | Local |\n\n**Cache**\n: A local store\n\n**Origin**\n: The remote source`,
    )
  })

  test("falls back to row-oriented text for table spans", () => {
    const html = `<table><tr><th colspan="2">Group</th></tr><tr><td>A</td><td rowspan="2">Shared</td></tr><tr><td>B</td></tr></table>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(`Group\n\nA | Shared\n\nB`)
  })

  test("suppresses head and hidden subtrees while retaining visible body content", () => {
    const html = `<head><title>noise</title></head><body><p>visible</p><div hidden>hidden</div><div aria-hidden="true">aria</div><div aria-hidden="false">shown</div></body>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(`visible\n\nshown`)
  })

  test("preserves pre breaks and normalizes multiline link titles", () => {
    const html = `<pre>first<br>second</pre><p><a href="/x" title="line one\n  line two">link</a></p>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(
      `\`\`\`\nfirst\nsecond\n\`\`\`\n\n[link](/x "line one line two")`,
    )
  })

  test("renders closed and open details according to visibility", () => {
    const html = `<details><summary>Closed</summary><p>secret</p></details><details open><summary>Open</summary><p>visible</p></details>`
    expect(WebFetchTool.convertHTMLToMarkdown(html)).toBe(`Closed\n\nOpen\n\nvisible`)
  })
})

describe("WebFetchTool registration", () => {
  it.effect("registers and fetches an ordinary hostname HTTP URL without rewriting it", () =>
    Effect.gen(function* () {
      reset()
      const registry = yield* Tool.Service
      const url = "http://example.com/public"

      expect((yield* toolDefinitions(registry)).map((tool) => tool.name)).toEqual(["webfetch", "execute"])
      expect(yield* executeTool(registry, call({ url, format: "text", timeout: 4 }))).toEqual({
        status: "completed",
        output: { contentType: "text/plain", output: "hello" },
        content: [{ type: "text", text: "hello" }],
        metadata: { contentType: "text/plain" },
      })
      expect(assertions).toMatchObject([
        {
          sessionID,
          action: "webfetch",
          resources: [url],
          save: ["http://example.com", "http://example.com/*"],
          metadata: { url, format: "text", timeout: 4 },
        },
      ])
      expect(requests).toMatchObject([
        {
          url,
          headers: {
            accept: "text/plain;q=1.0, text/markdown;q=0.9, text/html;q=0.8, */*;q=0.1",
            "accept-language": "en-US,en;q=0.9",
            "user-agent": webFetchUserAgent,
          },
        },
      ])
      expect(requests[0]?.headers).not.toHaveProperty("sec-fetch-mode")
    }),
  )

  it.effect("accepts localhost URLs with the same requested-URL permission check", () =>
    Effect.gen(function* () {
      reset()
      const registry = yield* Tool.Service
      const url = "http://localhost/private"

      expect(yield* executeTool(registry, call({ url, format: "text" }))).toMatchObject({
        status: "completed",
        content: [{ type: "text", text: "hello" }],
      })
      expect(assertions).toMatchObject([
        {
          sessionID,
          action: "webfetch",
          resources: [url],
          save: ["http://localhost", "http://localhost/*"],
          metadata: { url, format: "text" },
        },
      ])
      expect(requests.map((request) => request.url)).toEqual([url])
    }),
  )

  live.effect("follows redirects, checking each target against the rules without asking", () => {
    const received: Array<Record<string, string | null>> = []
    return Effect.acquireUseRelease(
      Effect.sync(() =>
        Bun.serve({
          port: 0,
          fetch: (request) => {
            received.push({
              accept: request.headers.get("accept"),
              "accept-language": request.headers.get("accept-language"),
              "sec-fetch-mode": request.headers.get("sec-fetch-mode"),
              "user-agent": request.headers.get("user-agent"),
            })
            if (new URL(request.url).pathname === "/redirect")
              return new Response("", { status: 302, headers: { location: "/target" } })
            return new Response("redirected", { headers: { "content-type": "text/plain" } })
          },
        }),
      ),
      (server) =>
        Effect.gen(function* () {
          reset()
          const registry = yield* Tool.Service
          const url = new URL("/redirect", server.url).toString()

          expect(yield* executeTool(registry, call({ url, format: "text" }))).toMatchObject({
            status: "completed",
            content: [{ type: "text", text: "redirected" }],
          })
          expect(assertions).toMatchObject([
            {
              sessionID,
              action: "webfetch",
              resources: [url],
              save: [server.url.origin, `${server.url.origin}/*`],
              metadata: { url, format: "text" },
            },
          ])
          const target = new URL("/target", server.url).toString()
          expect(checks).toMatchObject([url, target].map((one) => ({ sessionID, action: "webfetch", resources: [one] })))
          expect(received).toEqual(
            Array.from({ length: 2 }, () => ({
              accept: "text/plain;q=1.0, text/markdown;q=0.9, text/html;q=0.8, */*;q=0.1",
              "accept-language": "en-US,en;q=0.9",
              "sec-fetch-mode": null,
              "user-agent": webFetchUserAgent,
            })),
          )
        }),
      (server) => Effect.promise(() => server.stop(true)),
    )
  })

  it.effect("stops at a redirect target the rules deny", () =>
    Effect.gen(function* () {
      reset()
      const registry = yield* Tool.Service
      const url = "https://example.com/start"
      const target = "http://169.254.169.254/latest/meta-data"
      denied.add(target)
      respond = () => Effect.succeed(new Response("", { status: 302, headers: { location: target } }))

      expect(yield* executeTool(registry, call({ url, format: "text" }))).toMatchObject({
        status: "error",
        error: { message: "Permission denied: webfetch" },
      })
      expect(assertions.map((one) => one.resources)).toEqual([[url]])
      expect(checks.map((one) => one.resources)).toEqual([[url], [target]])
      expect(requests.map((request) => request.url)).toEqual([url])
    }),
  )

  const redirects = (to: Record<string, string>) => (request: HttpClientRequest.HttpClientRequest) => {
    const named = new URL(request.url)
    if (request.headers.host) named.host = request.headers.host
    const location = to[named.href]
    return Effect.succeed(location ? new Response("", { status: 302, headers: { location } }) : new Response("there", { headers: { "content-type": "text/plain" } }))
  }

  it.effect("asks for another site that a redirect leads to as for a request of its own", () =>
    Effect.gen(function* () {
      reset()
      const registry = yield* Tool.Service
      respond = redirects({ "https://example.com/a": "https://example.com/b", "https://example.com/b": "https://other.example/c" })
      expect(yield* executeTool(registry, call({ url: "https://example.com/a", format: "text" }))).toMatchObject({ status: "completed", content: [{ type: "text", text: "there" }] })
      expect(checks.map((one) => one.resources[0])).toEqual(["https://example.com/a", "https://example.com/b", "https://other.example/c"])
      expect(assertions.map((one) => [one.resources, one.save, one.metadata?.glyd])).toEqual([
        [["https://example.com/a"], ["https://example.com", "https://example.com/*"], undefined],
        [["https://other.example/c"], ["https://other.example", "https://other.example/*"], undefined],
      ])
      expect(assertions[1]!.metadata).toMatchObject({ url: "https://other.example/c", redirectedFrom: "https://example.com/b" })
      expect(requests.map((one) => one.url)).toEqual(["https://example.com/a", "https://example.com/b", "https://other.example/c"])
    }),
  )

  it.effect("always asks before a redirect from the public network leads inward, by the address that is asked", () =>
    Effect.gen(function* () {
      const registry = yield* Tool.Service
      for (const [target, leads] of [
        ["http://127.0.0.1:8080/x", undefined],
        ["http://169.254.169.254/latest/meta-data", undefined],
        ["http://[::1]/", undefined],
        ["http://[::ffff:10.0.0.7]/", undefined],
        ["http://2130706433/", undefined],
        ["http://localhost/", undefined],
        ["http://looks.public.example/", ["10.1.2.3"]],
        ["http://looks.public.example/", ["93.184.216.34", "192.168.1.1"]],
        ["http://nowhere.example/", []],
      ] as const) {
        reset()
        if (leads) names.set(new URL(target).hostname, leads)
        respond = redirects({ "https://example.com/": target })
        yield* executeTool(registry, call({ url: "https://example.com/", format: "text" }))
        expect([target, assertions[1]?.metadata?.glyd, assertions[1]?.save !== undefined]).toEqual([target, true, true])
        // (whatever the rules allow, and with nobody there it is refused)
        for (const list of [[], null]) expect(GlydApart.asks({ action: "webfetch", resources: assertions[1]!.resources, metadata: assertions[1]!.metadata }, list)).toBe(true)
        reset()
        nobody = true
        if (leads) names.set(new URL(target).hostname, leads)
        respond = redirects({ "https://example.com/": target })
        expect(yield* executeTool(registry, call({ url: "https://example.com/", format: "text" }))).toMatchObject({ status: "error" })
        expect(requests).toHaveLength(1)
      }
      // (from within, a redirect within is a redirect as any other)
      reset()
      names.set("intra.example", ["10.1.2.3"])
      respond = redirects({ "http://10.0.0.1/": "http://intra.example/" })
      yield* executeTool(registry, call({ url: "http://10.0.0.1/", format: "text" }))
      expect(assertions.map((one) => one.metadata?.glyd)).toEqual([undefined, undefined])
    }),
  )

  it.effect("asks again where a name that was allowed leads inward now, and looks a name up once in a reading", () =>
    Effect.gen(function* () {
      const registry = yield* Tool.Service
      reset()
      // (the page is asked for twice, as its site wants to know who reads: the first time round, the name led outside)
      let round = 0
      names.set("b.example", ["93.184.216.35"])
      respond = (request) => {
        const host = request.headers.host
        if (host === "a.example") {
          if (++round === 2) names.set("b.example", ["10.0.0.5"])
          return Effect.succeed(new Response("", { status: 302, headers: { location: "https://b.example/" } }))
        }
        return Effect.succeed(round === 1 ? new Response("", { status: 403, headers: { "cf-mitigated": "challenge" } }) : new Response("there", { headers: { "content-type": "text/plain" } }))
      }
      yield* executeTool(registry, call({ url: "https://a.example/", format: "text" }))
      expect(requests.map((one) => [one.url, one.at])).toEqual([
        ["https://a.example/", "93.184.216.34"],
        ["https://b.example/", "93.184.216.35"],
        ["https://a.example/", "93.184.216.34"],
        ["https://b.example/", "93.184.216.35"],
      ])
      expect(assertions.map((one) => one.resources[0])).toEqual(["https://a.example/", "https://b.example/"])
    }),
  )

  it.effect("takes a host for an inner one by the computer that answered", () =>
    Effect.gen(function* () {
      const registry = yield* Tool.Service
      reset()
      names.set("both.example", ["93.184.216.34", "10.0.0.9"])
      respond = redirects({ "https://both.example/": "http://10.0.0.1/x" })
      yield* executeTool(registry, call({ url: "https://both.example/", format: "text" }))
      expect(assertions.map((one) => [one.resources[0], one.metadata?.leads, one.metadata?.glyd])).toEqual([
        ["https://both.example/", "10.0.0.9", undefined],
        ["http://10.0.0.1/x", undefined, true],
      ])
      // (and goes on at that computer)
      reset()
      names.set("both.example", ["93.184.216.34", "10.0.0.9"])
      respond = redirects({ "https://both.example/": "https://both.example/b" })
      yield* executeTool(registry, call({ url: "https://both.example/", format: "text" }))
      expect(requests.map((one) => one.at)).toEqual(["93.184.216.34", "93.184.216.34"])
    }),
  )

  it.effect("says in the first question where a name leads, before it is asked for", () =>
    Effect.gen(function* () {
      const registry = yield* Tool.Service
      for (const [ips, leads, note] of [
        [["10.1.2.3"], "10.1.2.3", "This name leads to your own network: 10.1.2.3"],
        [["::ffff:192.168.0.4"], "::ffff:192.168.0.4", "This name leads to your own network: ::ffff:192.168.0.4"],
        [[], "", "This name cannot be looked up here, so where it leads is not known"],
        [["93.184.216.34"], undefined, undefined],
      ] as const) {
        reset()
        names.set("wiki.corp.example", ips)
        yield* executeTool(registry, call({ url: "https://wiki.corp.example/a", format: "text" }))
        expect([assertions[0]!.metadata?.leads, assertions[0]!.metadata?.note, assertions[0]!.save]).toEqual([leads, note, ["https://wiki.corp.example", "https://wiki.corp.example/*"]])
      }
      // (an address that says itself where it is)
      reset()
      yield* executeTool(registry, call({ url: "http://10.1.2.3/", format: "text" }))
      yield* executeTool(registry, call({ url: "http://localhost/", format: "text" }))
      expect(assertions.map((one) => one.metadata?.leads)).toEqual([undefined, undefined])
    }),
  )

  it.effect("asks a site at the addresses that it was judged by", () =>
    Effect.gen(function* () {
      reset()
      const registry = yield* Tool.Service
      let looks = 0
      names.set("example.com", ["93.184.216.34"])
      respond = (request) => {
        // (its name leads inward from now on)
        names.set("example.com", ["127.0.0.1"])
        return Effect.succeed(++looks === 1 ? new Response("", { status: 302, headers: { location: "/b" } }) : new Response("there", { headers: { "content-type": "text/plain" } }))
      }
      yield* executeTool(registry, call({ url: "https://example.com/a", format: "text" }))
      expect(requests.map((one) => [one.url, one.at])).toEqual([["https://example.com/a", "93.184.216.34"], ["https://example.com/b", "93.184.216.34"]])
    }),
  )

  it.effect("holds a rule against every spelling of an address", () =>
    Effect.gen(function* () {
      const registry = yield* Tool.Service
      for (const written of ["https://EXAMPLE.com/admin/x", "https://example.com:443/admin/x", "https://example.com./admin/x", "https://example.com/%61dmin/x", "https://example.com/a/../admin/x", "https://example.com/%2e/admin/x", "https:\\\\example.com\\admin\\x"]) {
        reset()
        denied.add("https://example.com/admin/x")
        expect([written, (yield* executeTool(registry, call({ url: written, format: "text" }))).status, requests.length]).toEqual([written, "error", 0])
        // (and one against the spelling it was written in)
        reset()
        denied.add(written)
        expect([written, (yield* executeTool(registry, call({ url: `${written}#part`, format: "text" }))).status, requests.length]).toEqual([written, "error", 0])
      }
      reset()
      yield* executeTool(registry, call({ url: "https://EXAMPLE.com./%61?q=%7e%2f#x", format: "text" }))
      expect([assertions[0]!.resources, assertions[0]!.save, requests[0]!.url]).toEqual([["https://example.com/a?q=~%2F"], ["https://example.com", "https://example.com/*"], "https://example.com/a?q=~%2F"])
    }),
  )

  it.effect("matches rules against the one spelling of a URL and against the one it was written in, and rejects credentials", () =>
    Effect.gen(function* () {
      reset()
      const registry = yield* Tool.Service

      yield* executeTool(registry, call({ url: "https://Example.com#top", format: "text" }))
      expect(assertions.map((assertion) => assertion.resources)).toEqual([["https://example.com/"]])
      expect(checks.map((check) => check.resources)).toEqual([["https://Example.com"], ["https://example.com/"]])

      reset()
      expect(yield* executeTool(registry, call({ url: "https://user@example.com/", format: "text" }))).toMatchObject({
        status: "error",
        error: { message: "URL must not include credentials" },
      })
      expect(requests).toEqual([])
    }),
  )

  it.effect("rejects redirects to non-HTTP schemes and endless redirect chains", () =>
    Effect.gen(function* () {
      reset()
      const registry = yield* Tool.Service
      respond = () => Effect.succeed(new Response("", { status: 301, headers: { location: "file:///etc/passwd" } }))
      expect(yield* executeTool(registry, call({ url: "https://example.com/a", format: "text" }))).toMatchObject({
        status: "error",
        error: { message: "URL must use http:// or https://" },
      })
      expect(checks.map((one) => one.resources)).toEqual([["https://example.com/a"]])

      reset()
      respond = (request) => Effect.succeed(new Response("", { status: 307, headers: { location: `${new URL(request.url).pathname}x` } }))
      expect(yield* executeTool(registry, call({ url: "https://example.com/a", format: "text" }))).toMatchObject({
        status: "error",
        error: { message: `Too many redirects (more than ${WebFetchTool.MAX_REDIRECTS})` },
      })
      expect(requests).toHaveLength(WebFetchTool.MAX_REDIRECTS + 1)
    }),
  )

  it.effect("rejects non-HTTP schemes before permission or transport", () =>
    Effect.gen(function* () {
      reset()
      const registry = yield* Tool.Service

      // toSessionError unwraps the "Unable to fetch <url>" ToolFailure to its cause message.
      expect(yield* executeTool(registry, call({ url: "file:///etc/passwd", format: "text" }))).toEqual({
        status: "error",
        error: { type: "unknown", message: "URL must use http:// or https://" },
      })
      expect(assertions).toEqual([])
      expect(requests).toEqual([])
    }),
  )

  it.effect("converts HTML to requested markdown and text", () =>
    Effect.gen(function* () {
      reset()
      respond = () =>
        Effect.succeed(
          new Response("<h1>Hello</h1><p>world</p><script>bad()</script>", {
            headers: { "content-type": "text/html; charset=utf-8" },
          }),
        )
      const registry = yield* Tool.Service

      expect(yield* executeTool(registry, call({ url: "https://1.1.1.1", format: "markdown" }))).toMatchObject({
        status: "completed",
        content: [{ type: "text", text: "# Hello\n\nworld" }],
      })
      expect(yield* executeTool(registry, call({ url: "https://1.1.1.1", format: "text" }))).toMatchObject({
        status: "completed",
        content: [{ type: "text", text: "Helloworld" }],
      })
    }),
  )

  it.effect("rejects declared and streamed oversized bodies", () =>
    Effect.gen(function* () {
      reset()
      const registry = yield* Tool.Service
      respond = () =>
        Effect.succeed(
          new Response("small", {
            headers: { "content-type": "text/plain", "content-length": String(WebFetchTool.MAX_RESPONSE_BYTES + 1) },
          }),
        )
      expect(yield* executeTool(registry, call({ url: "https://1.1.1.1/declared", format: "text" }))).toEqual({
        status: "error",
        error: {
          type: "unknown",
          message: `Response too large (exceeds ${WebFetchTool.MAX_RESPONSE_BYTES} byte limit)`,
        },
      })

      respond = () =>
        Effect.succeed(
          new Response("x".repeat(WebFetchTool.MAX_RESPONSE_BYTES + 1), { headers: { "content-type": "text/plain" } }),
        )
      expect(yield* executeTool(registry, call({ url: "https://1.1.1.1/streamed", format: "text" }))).toEqual({
        status: "error",
        error: {
          type: "unknown",
          message: `Response too large (exceeds ${WebFetchTool.MAX_RESPONSE_BYTES} byte limit)`,
        },
      })
    }),
  )

  it.effect("keeps images and files unsupported until typed outcomes can carry attachments", () =>
    Effect.gen(function* () {
      reset()
      const registry = yield* Tool.Service
      respond = () => Effect.succeed(new Response("png", { headers: { "content-type": "image/png" } }))
      expect(yield* executeTool(registry, call({ url: "https://1.1.1.1/image", format: "html" }))).toEqual({
        status: "error",
        error: { type: "unknown", message: "Unsupported fetched image content type: image/png" },
      })

      respond = () => Effect.succeed(new Response("pdf", { headers: { "content-type": "application/pdf" } }))
      expect(yield* executeTool(registry, call({ url: "https://1.1.1.1/file", format: "html" }))).toEqual({
        status: "error",
        error: { type: "unknown", message: "Unsupported fetched file content type: application/pdf" },
      })
    }),
  )

  it.effect("retries Cloudflare challenges with an honest user agent", () =>
    Effect.gen(function* () {
      reset()
      let count = 0
      respond = () =>
        Effect.succeed(
          ++count === 1
            ? new Response("challenge", { status: 403, headers: { "cf-mitigated": "challenge" } })
            : new Response("ok", { headers: { "content-type": "text/plain" } }),
        )
      const registry = yield* Tool.Service

      expect(yield* executeTool(registry, call({ url: "https://1.1.1.1", format: "text" }))).toMatchObject({
        status: "completed",
        content: [{ type: "text", text: "ok" }],
      })
      expect(requests).toHaveLength(2)
      expect(requests[0]?.headers["user-agent"]).toBe(webFetchUserAgent)
      expect(requests[1]?.headers["user-agent"]).toBe("opencode")
    }),
  )

  it.effect("does not retry ordinary 403 responses", () =>
    Effect.gen(function* () {
      reset()
      respond = () => Effect.succeed(new Response("forbidden", { status: 403 }))
      const registry = yield* Tool.Service
      const url = "https://example.com/forbidden"

      expect(yield* executeTool(registry, call({ url, format: "text" }))).toEqual({
        status: "error",
        error: { type: "unknown", message: `StatusCode: non 2xx status code (403 GET ${url})` },
      })
      expect(requests).toHaveLength(1)
      expect(requests[0]?.headers["user-agent"]).toBe(webFetchUserAgent)
    }),
  )

  it.effect("times out stalled requests", () =>
    Effect.gen(function* () {
      reset()
      respond = () => Effect.never
      const registry = yield* Tool.Service
      const fiber = yield* executeTool(
        registry,
        call({ url: "https://1.1.1.1/slow", format: "text", timeout: 1 }),
      ).pipe(Effect.forkChild)
      yield* TestClock.adjust(Duration.seconds(1))

      expect(yield* Fiber.join(fiber)).toEqual({
        status: "error",
        error: { type: "unknown", message: "Request timed out" },
      })
    }),
  )
})
