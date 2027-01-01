import { GlydOwn } from "@opencode/core/glyd-own"
import { expect, test } from "bun:test"
import { createPermissionBodyState, permissionInfo, permissionRun } from "../src/mini/permission.shared"
import { THEIRS } from "../src/util/glyd-own"
import { permissionPresentation } from "../src/util/permission"

const note = GlydOwn.Chosen.asks("ses_a", "theirs", "Theirs (this project's)", "There", GlydOwn.Chosen.goes({ name: "messages", baseURL: "https://models.example/v1" }, { id: "there" }))
const request = { id: "per_a", sessionID: "ses_a", action: GlydOwn.Chosen.action, resources: ["Theirs (this project's) / There"], metadata: { glyd: true, required: true, note } }

test("the window before a project's provider says what the core says, and is known by the core's name for it", () => {
  expect(THEIRS).toBe(GlydOwn.Chosen.action)
  expect(permissionPresentation(request)).toMatchObject({ title: "Send this chat to Theirs (this project's) / There", lines: [note] })
  expect(permissionInfo(request as Parameters<typeof permissionInfo>[0]).lines).toEqual([note])
})

test("its first answer is No, where an Enter would else be a yes", () => {
  const state = createPermissionBodyState(request as Parameters<typeof createPermissionBodyState>[0])
  expect(state.selected).toBe("reject")
  expect(permissionRun(state, "per_a", state.selected).reply).toBeUndefined()
  expect(createPermissionBodyState({ id: "per_b", sessionID: "ses_a", action: "shell" } as Parameters<typeof createPermissionBodyState>[0]).selected).toBe("once")
})
