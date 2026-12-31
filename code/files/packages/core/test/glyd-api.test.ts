import { CodeModeApi } from "@opencode/core/codemode/api"
import { GlydApart } from "@opencode/core/glyd-apart"
import { GlydParent } from "@opencode/core/glyd-parent"
import { ManagedPolicy } from "@opencode/core/managed-policy"
import { expect, test } from "bun:test"
import { Effect } from "effect"
import path from "node:path"

// (every call the program knows, by its own description of them)
const calls = async () => {
  const document = (await Bun.file(path.join(import.meta.dir, "../../protocol/openapi.json")).json()) as { paths: Record<string, Record<string, unknown>> }
  return Object.entries(document.paths).flatMap(([route, methods]) => Object.keys(methods).map((method) => [method.toUpperCase(), route] as const))
}
const real = (route: string) => route.replace(/\{[^}]+\}/g, "x1")

/** What a script may ask for that changes something: read one by one with OpenCode 2.7.0. A new one is read before it is added. */
const changes = [
  "DELETE /api/experimental/automation/{automationID}",
  "DELETE /api/experimental/blob/{blobID}",
  "DELETE /api/session/{sessionID}",
  "DELETE /api/session/{sessionID}/inbox/{inboxID}",
  "DELETE /api/worktree",
  "PATCH /api/experimental/automation/{automationID}",
  "PATCH /api/experimental/blob/{blobID}",
  "PATCH /api/session/{sessionID}/inbox/{inboxID}",
  "POST /api/experimental/automation",
  "POST /api/experimental/automation/{automationID}/pause",
  "POST /api/experimental/automation/{automationID}/resume",
  "POST /api/experimental/automation/{automationID}/run",
  "POST /api/experimental/blob",
  "POST /api/experimental/generate/decisions",
  "POST /api/experimental/generate/image",
  "POST /api/experimental/generate/speech",
  "POST /api/experimental/generate/text",
  "POST /api/experimental/generate/transcription",
  "POST /api/experimental/generate/video",
  "POST /api/experimental/job/{id}/cancel",
  "POST /api/experimental/mcp/{server}/connect",
  "POST /api/experimental/mcp/{server}/disconnect",
  "POST /api/experimental/session/{sessionID}/wait",
  "POST /api/location/reload",
  "POST /api/plugin/check",
  "POST /api/session",
  "POST /api/session/{sessionID}/command",
  "POST /api/session/{sessionID}/compact",
  "POST /api/session/{sessionID}/fork",
  "POST /api/session/{sessionID}/form/{formID}/reply",
  "POST /api/session/{sessionID}/generate",
  "POST /api/session/{sessionID}/interrupt",
  "POST /api/session/{sessionID}/model",
  "POST /api/session/{sessionID}/prompt",
  "POST /api/session/{sessionID}/synthetic",
  "POST /api/vcs/init",
  "POST /api/worktree",
  "POST /api/worktree/refresh",
]
const quiet = /\/(?:wait|compact|generate|refresh)$|\/generate\/|POST \/api\/experimental\/blob$/

/** What a script may read unasked, where the person's rules let it: their answers were read with OpenCode 2.7.0 for what they give away. All others ask. */
const reads = [
  "GET /api/command",
  "GET /api/info",
  "GET /api/location",
  "GET /api/session/{sessionID}",
  "GET /api/session/{sessionID}/context",
  "GET /api/session/{sessionID}/diff",
  "GET /api/session/{sessionID}/inbox",
  "GET /api/session/{sessionID}/message",
  "GET /api/session/{sessionID}/message/{messageID}",
  "GET /api/session/{sessionID}/permission",
  "GET /api/session/{sessionID}/permission/{requestID}",
  "GET /api/skill",
  "GET /api/vcs",
  "GET /api/vcs/base",
  "GET /api/vcs/branch",
  "GET /api/vcs/diff",
  "GET /api/vcs/status",
  "GET /api/worktree",
]

test("a script reaches no call that changes something and was not read", async () => {
  const all = await calls()
  const open = all.filter(([method, route]) => method !== "GET" && CodeModeApi.allowsRoute(method, route)).map((one) => one.join(" "))
  expect(open.toSorted()).toEqual(changes)
})

test("a script never reaches Glyd's settings, an answer to a permission, its rules, tool servers, plugins, sign-ins or a pairing link", async () => {
  for (const [method, route] of [
    ["POST", "/api/rpc/glyd.settings/read"],
    ["POST", "/api/rpc/glyd.settings/write"],
    ["POST", "/api/session/ses_1/permission"],
    ["POST", "/api/session/ses_1/permission/per_1/reply"],
    ["PATCH", "/api/permission/saved/1"],
    ["PATCH", "/api/session/ses_1"],
    ["PATCH", "/api/experimental/config"],
    ["PATCH", "/api/project/p1"],
    ["PUT", "/api/experimental/mcp/new"],
    ["POST", "/api/plugin/update"],
    ["POST", "/api/credential"],
    ["POST", "/api/integration/x/connect/key"],
    ["POST", "/api/pair"],
    ["POST", "/api/session/ses_1/shell"],
    ["POST", "/api/session/ses_1/agent"],
    ["POST", "/api/session/ses_1/move"],
    ["POST", "/api/experimental/fs/write"],
  ] as const)
    expect([route, CodeModeApi.allows(method, route)]).toEqual([route, false])
  // (nor any that names one of them)
  const all = await calls()
  const near = all.filter(([method, route]) => method !== "GET" && /permission|rpc|credential|integration|config|pair|token|pty|\/machine/.test(route))
  expect(near.length).toBeGreaterThan(20)
  expect(near.filter(([method, route]) => CodeModeApi.allowsRoute(method, route))).toEqual([])
})

const own = { sessionID: "x1", action: "opencode_api" }

test("what a script has the program do is asked about, whatever the person's rules allow", () => {
  for (const one of changes) {
    const [method, route] = one.split(" ") as [string, string]
    expect([one, GlydApart.asks({ ...own, resources: [`${method} ${real(route)}`] }, [])]).toEqual([one, !quiet.test(one)])
  }
  // (as the program itself decides, before any rule that allows)
  const decided = (resource: string) => ManagedPolicy.toolPolicy([], { ...own, resources: [resource] })?.effect
  expect([decided("POST /api/session"), decided("POST /api/experimental/automation"), decided("GET /api/provider"), decided("GET /api/info")]).toEqual(["ask", "ask", "ask", undefined])
})

/** Names of what an answer may have in it that is for no script: keys, headers, the environment, sign-ins. */
const secret = /key|(?<!^first)token$|secret|header|environment|\benv\b|password|passphrase|authorization|cookie|cert|settings|credential(?!ID)|pairing/i
type Shape = { $ref?: string; properties?: Record<string, Shape>; additionalProperties?: Shape | boolean; items?: Shape; anyOf?: Shape[]; oneOf?: Shape[]; allOf?: Shape[] }

test("what a script reads unasked has no key, header or value of the environment in it, and of conversations its own alone", async () => {
  const document = (await Bun.file(path.join(import.meta.dir, "../../protocol/openapi.json")).json()) as {
    paths: Record<string, Record<string, { responses: Record<string, { content?: Record<string, { schema: Shape }> }> }>>
    components: { schemas: Record<string, Shape> }
  }
  const names = (shape: Shape | undefined, seen: readonly string[] = []): string[] => {
    if (!shape) return []
    if (shape.$ref) return seen.includes(shape.$ref) ? [] : names(document.components.schemas[shape.$ref.split("/").at(-1)!], [...seen, shape.$ref])
    const inside = [shape.items, ...(shape.anyOf ?? []), ...(shape.oneOf ?? []), ...(shape.allOf ?? []), typeof shape.additionalProperties === "object" ? shape.additionalProperties : undefined]
    return [...Object.entries(shape.properties ?? {}).flatMap(([name, one]) => [name, ...names(one, seen)]), ...inside.flatMap((one) => names(one, seen))]
  }
  const answers = (route: string) => names(document.paths[route]!.get!.responses["200"]!.content?.["application/json"]?.schema).filter((name) => secret.test(name))
  const open = (await calls()).filter(([method, route]) => method === "GET" && CodeModeApi.allowsRoute(method, route)).map(([, route]) => route)
  const unasked = open.filter((route) => !GlydApart.asks({ ...own, resources: [`GET ${real(route)}`] }, []))
  expect(unasked.map((route) => `GET ${route}`).toSorted()).toEqual(reads)
  expect(unasked.flatMap((route) => answers(route).map((name) => `${route}: ${name}`))).toEqual([])
  // (that this sees them)
  expect(answers("/api/provider")).toEqual(expect.arrayContaining(["key", "passphrase", "headers", "settings"]))
  // of another conversation, nothing
  for (const route of open.filter((one) => one.startsWith("/api/session/{")))
    expect(GlydApart.asks({ ...own, resources: [`GET ${real(route).replace("/x1", "/x2")}`] }, [])).toBe(true)
})

test("a conversation that a script opens has the rules of its own at the most", async () => {
  const rules = [{ action: "shell", resource: "*", effect: "deny" }]
  const answer = (data: unknown, status = 200) => () => Effect.succeed(Response.json({ data }, { status }))
  const parent = { sessionID: "ses_1", agent: "plan" }
  const opened = (asked: Record<string, unknown> | undefined, read = answer({ id: "ses_1", permissions: rules })) =>
    Effect.runPromise(GlydParent.bound(asked, parent, read).pipe(Effect.match({ onFailure: (error) => error.message, onSuccess: (body) => JSON.parse(body) as unknown })))
  expect(await opened({ title: "x" })).toEqual({ title: "x", agent: "plan", permissions: rules })
  expect(await opened({ agent: "plan", permissions: [{ action: "*", resource: "*", effect: "allow" }] })).toEqual({ agent: "plan", permissions: rules })
  expect(await opened({}, answer({ id: "ses_1" }))).toEqual({ agent: "plan" })
  expect(await opened({ agent: "build" })).toContain("has the agent of its own (plan)")
  expect(await opened(undefined)).toContain("JSON object")
  for (const read of [answer({ id: "ses_2", permissions: [] }), answer({ id: "ses_1" }, 404), () => Effect.succeed(new Response("ok"))]) expect(await opened({}, read)).toContain("cannot be read")
})
