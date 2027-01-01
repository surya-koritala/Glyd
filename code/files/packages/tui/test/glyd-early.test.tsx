import { expect, test } from "bun:test"
import { createAppFixture } from "./fixture/app"
import { tmpdir } from "./fixture/fixture"
import { json } from "./fixture/tui-client"

/** The program as it is in its first moments: it asked for its agents and its models, and has neither until `agents` and `models` are called. */
async function started(state: string, others: readonly object[] = []) {
  const cwd = process.cwd()
  const location = { directory: cwd, project: { id: "project", directory: cwd, canonical: cwd } }
  const [agents, models] = [Promise.withResolvers<void>(), Promise.withResolvers<void>()]
  const asked: unknown[] = []
  const works: (object | undefined)[] = []
  let session: unknown
  const setup = await createAppFixture({
    state,
    config: { animations: false, tabs: { mode: "off" } },
    fetch: async (url, request) => {
      if (url.pathname === "/api/location") return json(location)
      if (url.pathname === "/api/fs/list") return json({ location, data: [] })
      if (url.pathname === "/api/agent") {
        await agents.promise
        return json({ location, data: [{ id: "build", mode: "primary", hidden: false, permissions: [] }] })
      }
      if (url.pathname === "/api/model") {
        await models.promise
        return json({ location, data: others.length ? others : [{ id: "model", providerID: "glyd", name: "Model", variants: [] }] })
      }
      if (url.pathname === "/api/provider") return json({ location, data: [{ id: "glyd", name: "Glyd" }] })
      if (url.pathname === "/api/session" && request.method === "POST") {
        const made = (await request.json()) as { readonly model?: object }
        works.push(made.model)
        session = {
          ...made,
          projectID: "project",
          cost: 0,
          tokens: { input: 0, output: 0, reasoning: 0, cache: { read: 0, write: 0 } },
          time: { created: 0, updated: 0 },
        }
        return json({ data: session })
      }
      if (/^\/api\/session\/[^/]+\/prompt$/.test(url.pathname)) {
        asked.push(await request.json())
        return json({ data: {} })
      }
      if (/^\/api\/session\/[^/]+\/(message|inbox|permission)$/.test(url.pathname)) return json({ data: [], cursor: {} })
      if (session && /^\/api\/session\/[^/]+$/.test(url.pathname)) return json({ data: session })
      return undefined
    },
  })
  const until = async (what: string, is: () => boolean) => {
    for (let i = 0; i < 200; i++) {
      await setup.renderOnce()
      if (is()) return
      await Bun.sleep(10)
    }
    throw new Error(`no ${what}:\n${setup.captureCharFrame()}`)
  }
  return { setup, agents, models, asked, works, until, shows: (text: string) => setup.captureCharFrame().includes(text) }
}
const LOADING = "The model is still loading. This is sent as soon as it's ready."

test("a question that is sent before the model is known stays in the prompt, says so, and goes when it is", async () => {
  await using state = await tmpdir()
  const { setup, agents, models, asked, until, shows } = await started(state.path)
  await using _ = setup
  await until("prompt", () => shows("commands"))
  await setup.mockInput.typeText("EARLY")
  await until("words in the prompt", () => shows("EARLY"))
  expect(shows(LOADING)).toBe(false)
  setup.mockInput.pressEnter()
  await until("line that says it", () => shows(LOADING))
  expect(shows("EARLY")).toBe(true)
  agents.resolve()
  await Bun.sleep(100)
  await setup.renderOnce()
  expect([asked.length, shows(LOADING), shows("Connect an integration")]).toEqual([0, true, false])
  models.resolve()
  await until("question at the server", () => asked.length > 0)
  await Bun.sleep(50)
  expect(asked).toHaveLength(1)
  expect(asked[0]).toMatchObject({ text: "EARLY" })
  await setup.renderOnce()
  expect(shows(LOADING)).toBe(false)
})

test("one that was changed meanwhile is not sent as it stood, and waits for its own Enter", async () => {
  await using state = await tmpdir()
  const { setup, agents, models, asked, until, shows } = await started(state.path)
  await using _ = setup
  await until("prompt", () => shows("commands"))
  await setup.mockInput.typeText("LATER")
  await until("words in the prompt", () => shows("LATER"))
  setup.mockInput.pressEnter()
  await until("line that says it", () => shows(LOADING))
  await setup.mockInput.typeText(" AND MORE")
  await until("the new words", () => shows("LATER AND MORE") && !shows(LOADING))
  agents.resolve()
  models.resolve()
  await until("model's name", () => shows("Build · Model"))
  await Bun.sleep(100)
  expect(asked).toHaveLength(0)
  setup.mockInput.pressEnter()
  await until("question at the server", () => asked.length > 0)
  expect(asked[0]).toMatchObject({ text: "LATER AND MORE" })
})

/** Opened by `glyd code`, for as long as the test runs. */
function byGlydCode() {
  const before = process.env.GLYD_CODE_AGAIN
  process.env.GLYD_CODE_AGAIN = "glyd code --"
  return {
    [Symbol.dispose]() {
      if (before === undefined) delete process.env.GLYD_CODE_AGAIN
      else process.env.GLYD_CODE_AGAIN = before
    },
  }
}
const THERE = { id: "there", providerID: "other", name: "There", variants: [] }

const OFF = "settings (opencode.json) turn off the model"

test("where the project's settings turn Glyd's model off a question stays in the prompt, and the line says why", async () => {
  await using state = await tmpdir()
  using _opened = byGlydCode()
  const { setup, agents, models, asked, until, shows } = await started(state.path, [THERE])
  await using _ = setup
  await until("prompt", () => shows("commands"))
  agents.resolve()
  models.resolve()
  await until("the reason", () => shows(OFF))
  await setup.mockInput.typeText("PRIVATE")
  await until("words in the prompt", () => shows("PRIVATE"))
  setup.mockInput.pressEnter()
  await Bun.sleep(200)
  await setup.renderOnce()
  expect([asked.length, shows("PRIVATE"), shows(OFF)]).toEqual([0, true, true])
})

test("a model of another provider is never the one that a chat begins with, first in the list or not", async () => {
  await using state = await tmpdir()
  using _opened = byGlydCode()
  const { setup, agents, models, asked, works, until, shows } = await started(state.path, [THERE, { id: "here", providerID: "glyd", name: "Here", variants: [] }])
  await using _ = setup
  await until("prompt", () => shows("commands"))
  await setup.mockInput.typeText("PRIVATE")
  await until("words in the prompt", () => shows("PRIVATE"))
  setup.mockInput.pressEnter()
  agents.resolve()
  models.resolve()
  await until("question at the server", () => asked.length > 0)
  expect(works).toMatchObject([{ id: "here", providerID: "glyd" }])
})
