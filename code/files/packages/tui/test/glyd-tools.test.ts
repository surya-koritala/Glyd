import { expect, test } from "bun:test"
import { apps, called, change, server, servers, works } from "../src/util/glyd-tools"

test("what the screens ask for is what Glyd's route takes, and an answer of another shape is said", async () => {
  const asked: any[] = []
  const say = (said: unknown) => async (body: any) => {
    asked.push(body)
    return { said }
  }
  await apps("org/m", say({ tools: [] }))
  await change("connect", "codex", "org/m", undefined, say({ ask: true, words: [] }))
  await change("disconnect", "codex", "org/m", { file: "f" }, say({ ask: false, words: [] }))
  await change("switch", "codex", "org/m", undefined, say({ ask: true, words: [] }))
  await works("codex", say({ running: true }))
  await works(undefined, say({ running: false }))
  await servers(say({ servers: [] }))
  await server("add", { name: "files", what: "x", values: { A: "b" } }, { shown: { name: "files" }, on: false }, say({ ask: false, words: [] }))
  await server("off", { name: "files" }, undefined, say({ ask: false, words: [] }))
  expect(asked).toEqual([
    { do: "tools", model: "org/m" },
    { do: "connect", tool: "codex", model: "org/m" },
    { do: "disconnect", tool: "codex", model: "org/m", yes: { file: "f" } },
    { do: "connect", tool: "codex", model: "org/m", switch: true },
    { do: "works", tool: "codex", begin: true },
    { do: "works" },
    { do: "tool_servers" },
    { do: "tool_server", change: "add", name: "files", what: "x", values: { A: "b" }, yes: { name: "files" }, on: false },
    { do: "tool_server", change: "off", name: "files" },
  ])
  expect(await apps("", say({ parts: [] }))).toEqual({ trouble: "This version of Glyd can't do this from here. Update it with glyd update." })
  expect(await apps("", async () => ({ trouble: "no" }))).toEqual({ trouble: "no" })
})

test("a tool server gets a name from its command or address", () => {
  expect(called("npx -y @modelcontextprotocol/server-filesystem ~/Documents")).toBe("filesystem")
  expect(called("TOKEN=abc uvx mcp-server-git@1.2.0 --repository .")).toBe("git")
  expect(called("node /srv/tools/index.js")).toBe("index")
  expect(called("https://mcp.linear.app/sse")).toBe("linear")
  expect(called("http://127.0.0.1:9000/mcp")).toBe("local")
  expect(called("")).toBe("")
})
