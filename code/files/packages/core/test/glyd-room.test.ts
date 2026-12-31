import { describe, expect } from "bun:test"
import { ChatCompletions } from "@opencode/ai/apis"
import { Agent } from "@opencode/schema/agent"
import { Money } from "@opencode/schema/money"
import { Session } from "@opencode/schema/session"
import type { SessionRequestKind } from "@opencode/plugin/effect/session"
import { Location } from "@opencode/core/location"
import { Project } from "@opencode/core/project"
import { AbsolutePath } from "@opencode/core/schema"
import { SessionModelRequest } from "@opencode/core/session/model-request"
import { SessionModelTransport } from "@opencode/core/session/model-transport"
import { SessionRunnerModel } from "@opencode/core/session/runner/model"
import { Context, DateTime, Effect } from "effect"
import { testEffect } from "./lib/effect"
import { PluginTestLayer } from "./plugin/fixture"
import { languageModel } from "../../ai/test/lib/model"

const it = testEffect(PluginTestLayer)

const session = Session.Info.make({
  id: Session.ID.make("ses_glyd_room"),
  projectID: Project.ID.global,
  cost: Money.USD.zero,
  tokens: { input: 0, output: 0, reasoning: 0, cache: { read: 0, write: 0 } },
  time: { created: DateTime.makeUnsafe(0), updated: DateTime.makeUnsafe(0) },
  location: Location.Ref.make({ directory: AbsolutePath.make("/project") }),
})
const of = (provider: string) =>
  SessionRunnerModel.resolved(
    languageModel({ id: "one", provider, api: ChatCompletions.with({ baseURL: "http://127.0.0.1:8080/v1" }) }),
    {
      capabilities: { tools: true, input: ["text"], output: ["text"] },
      cost: [],
      limit: { context: 32_768, output: 8_192 },
    },
  )
const transport = SessionModelTransport.Service.of({
  context: () => Context.empty(),
  close: () => Effect.void,
  closeAll: Effect.void,
})

describe("the room of a reply from Glyd", () => {
  it.effect("an answer takes less than it asks for, and a summary that is too long is refused", () =>
    Effect.gen(function* () {
      const requests = yield* SessionModelRequest.Service.pipe(Effect.provide(SessionModelRequest.layer))
      const said = (provider: string, kind: SessionRequestKind) =>
        requests[kind]({ session, agent: Agent.ID.make("build"), model: of(provider), system: [], messages: [] }).pipe(
          Effect.map((prepared) => prepared.request.http?.body),
        )
      expect(yield* said("glyd", "primary")).toEqual({ fit_max_tokens: 1_024 })
      for (const kind of ["compaction", "title", "generate"] as const) expect(yield* said("glyd", kind)).toBeUndefined()
      // (no other provider knows the field)
      expect(yield* said("other", "primary")).toBeUndefined()
    }).pipe(Effect.provideService(SessionModelTransport.Service, transport)),
  )
})
