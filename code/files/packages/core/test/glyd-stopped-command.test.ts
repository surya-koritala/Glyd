import { expect } from "bun:test"
import { Effect } from "effect"
import { Config } from "@opencode/core/config"
import { AppNodeBuilder } from "@opencode/core/effect/app-node-builder"
import { Environment } from "@opencode/core/environment/index"
import { Location } from "@opencode/core/location"
import { PersistentPty } from "@opencode/core/persistent-pty"
import { Shell } from "@opencode/core/shell"
import { ShellResult } from "@opencode/core/shell/result"
import type { Shell as ShellSchema } from "@opencode/schema/shell"
import { Global } from "@opencode/util/global"
import { hostEnvironmentLayer } from "./fixture/environment"
import { tempGlobalLayer } from "./fixture/global"
import { tempLocationLayer } from "./fixture/location"
import { disabledPersistentPtyLayer } from "./fixture/persistent-pty"
import { it } from "./lib/effect"

// A command that the agent waits for and the person stops ends as a command does: the call has what it said until then, and the agent reads who stopped it. Another one is taken away.
it.live("a command that is stopped while the agent waits for it says so, with its output", () =>
  Effect.gen(function* () {
    const shell = yield* Shell.Service
    const call = { sessionID: "ses", assistantMessageID: "msg", callID: "call" }
    const run = (metadata: Record<string, unknown>, toolCall?: typeof call) => shell.create({ shell: "sh", command: "echo frame 1; exec sleep 60", timeout: 0, metadata, toolCall })
    const said = (id: ShellSchema.ID) =>
      Effect.gen(function* () {
        for (let at = 0; at < 400; at++) {
          if ((yield* shell.output(id)).output.includes("frame 1")) return
          yield* Effect.sleep(10)
        }
      })
    const waited = yield* run({ callID: "call" }, call)
    yield* said(waited.id)
    yield* shell.remove(waited.id)
    expect((yield* shell.wait(waited.id)).status).toBe("killed")
    const result = ShellResult.output(yield* shell.result(waited))
    expect(result.output.trim()).toBe("frame 1")
    expect(ShellResult.notice(result)).toBe(Shell.STOPPED)
    for (const other of [yield* run({ callID: "call", background: true }, call), yield* run({})]) {
      yield* said(other.id)
      yield* shell.remove(other.id)
      expect(yield* shell.get(other.id).pipe(Effect.flip)).toBeInstanceOf(Shell.NotFoundError)
    }
  }).pipe(
    Effect.provide(
      AppNodeBuilder.build(Shell.node, [
        Location.node.replace(tempLocationLayer),
        Global.node.replace(tempGlobalLayer),
        Config.node.replace(Config.testLayer()),
        Environment.node.replace(hostEnvironmentLayer),
        PersistentPty.node.replace(disabledPersistentPtyLayer),
      ]),
    ),
  ),
)
