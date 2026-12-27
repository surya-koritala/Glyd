import { Integration } from "@opencode/core/integration"
import { expect, test } from "bun:test"

test("of the services to connect those alone are listed that the person has set up", () => {
  const one = (id: string, more: Partial<Integration.Info> = {}) => ({ id: Integration.ID.make(id), connections: [], ...more })
  Integration.nameService("mine")
  expect(["openai", "anthropic", "exa", "mine"].filter((id) => Integration.isTheirs(one(id)))).toEqual(["mine"])
  // a tool server's sign-in is the person's: the server is in their settings
  expect(Integration.isTheirs(one("tools", { metadata: { source: "mcp" } }))).toBe(true)
  // and what is connected stays in the list, so that it can be taken off again
  expect(Integration.isTheirs(one("openai", { connections: [{ type: "env", name: "OPENAI_API_KEY" }] }))).toBe(true)
})
