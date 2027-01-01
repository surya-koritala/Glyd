import { expect, test } from "bun:test"
import { awaited, clock, short, type Shell } from "../src/util/glyd-running"

const shell = (id: string, started: number, more: Partial<Shell> = {}): Shell => ({ id, status: "running", command: id, metadata: { sessionID: "s", callID: `call-${id}` }, time: { started }, ...more })

test("the command that is waited for is the first of the agent's that runs in front", () => {
  const none = new Set<string>()
  expect(awaited([], none)).toBeUndefined()
  expect(awaited([shell("late", 9), shell("early", 3)], none)?.id).toBe("early")
  // (what a person ran themselves, what the agent put in the background at once, and what went there later)
  expect(awaited([shell("own", 1, { metadata: { sessionID: "s" } }), shell("server", 2, { metadata: { callID: "c", background: true } }), shell("moved", 3), shell("front", 4)], new Set(["moved"]))?.id).toBe("front")
  expect(awaited([shell("over", 1, { status: "exited" })], none)).toBeUndefined()
})

test("a command is said in a line, without its folder, and its time as on a clock", () => {
  expect(short("node visual.mjs")).toBe("node visual.mjs")
  expect(short('cd "/tmp/a b" && node visual.mjs')).toBe("node visual.mjs")
  expect(short("cd web && npm test\necho done")).toBe("npm test")
  expect(short("cd web")).toBe("cd web")
  expect([7_400, 130_000, 3_730_000, -5].map(clock)).toEqual(["0:07", "2:10", "1:02:10", "0:00"])
})
