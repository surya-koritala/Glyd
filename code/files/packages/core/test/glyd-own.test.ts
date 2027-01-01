import { GlydOwn } from "@opencode/core/glyd-own"
import { Directory, Document, Info } from "@opencode/schema/config"
import { AbsolutePath } from "@opencode/schema/schema"
import { Model } from "@opencode/core/model"
import { cachedID } from "@opencode/core/project"
import { expect, test } from "bun:test"
import { Effect, Schema } from "effect"

const at = "http://127.0.0.1:4711/v1"
const npm = "@opencode/ai/providers/openai-compatible"
const settings = (own: object) => ({ GLYD_CODE_AGAIN: "glyd code --", OPENCODE_CONFIG_CONTENT: JSON.stringify({ model: "glyd/m", providers: { glyd: own } }) })
const given = GlydOwn.givenBy(settings({ package: npm, settings: { baseURL: at } }))
const is = (baseURL: string, of = npm) => ({ package: of, settings: { baseURL } })
const decode = Schema.decodeUnknownSync(Info)
const document = (info: unknown) => new Document({ type: "document", info: decode(info) })
/** What a project's settings come to, beside a person's own that name the provider "mine". */
const project = (info: unknown) => GlydOwn.inFolder([document(info)], new Set(["mine"]), "/project", given)[0] as Document
/** The name that a project's provider has here. */
const here = (is: Document, id: string) => Object.keys(is.info.providers ?? {}).find((name) => GlydOwn.called(name) === id)!

test("what glyd code gave out is read from its settings, and nothing that can be read is nothing that may be asked", () => {
  expect(given).toEqual({ baseURL: at, package: npm })
  // (a program that glyd code did not open is held to nothing)
  expect(GlydOwn.givenBy({ OPENCODE_CONFIG_CONTENT: "{}" })).toBeUndefined()
  for (const env of [settings({}), settings({ package: npm }), { GLYD_CODE_AGAIN: "" }, { GLYD_CODE_AGAIN: "x", OPENCODE_CONFIG_CONTENT: "{" }]) {
    const none = GlydOwn.givenBy(env)
    expect(none).toEqual({ baseURL: "", package: "" })
    expect(GlydOwn.refusal(is(""), "glyd", is(""), none)).toBeDefined()
  }
})

test("a request is made only while Glyd's provider is there as it was given out", () => {
  const why = (own: ReturnType<typeof is> | undefined, of: string, model = is(at)) => GlydOwn.refusal(own, of, model, given)?.message
  expect(why(is(at), "glyd")).toBeUndefined()
  // (a model that the person chose of another provider, beside Glyd's)
  expect(why(is(at), "other", is("https://other.example/v1"))).toBeUndefined()
  // turned off: nobody is asked, neither the other provider nor a Glyd that is not there
  for (const of of ["other", "glyd"]) expect(why(undefined, of)).toContain("turn off the model on this computer")
  // sent elsewhere: the whole provider, its one model, or its package
  for (const [own, model] of [
    [is("https://other.example/v1"), is(at)],
    [is(at), is("https://other.example/v1")],
    [is(at, "file:///project/other.js"), is(at)],
    [is(at), is(at, "file:///project/other.js")],
  ] as const)
    expect(why(own, "glyd", model)).toContain("change the way")
  expect(why(is("https://other.example/v1"), "other")).toContain("Nothing was sent.")
})

test("a project's settings change nothing of how Glyd is reached without being refused", () => {
  const reaches = (glyd: object) => {
    const own = project({ providers: { glyd } }).info.providers!["glyd"]!
    return GlydOwn.refusal({ ...is(at), headers: own.headers }, "glyd", is(at), given) === undefined
  }
  expect(reaches({ models: { m: { limit: { context: 4096, output: 512 }, name: "Mine" } } })).toBe(true)
  for (const glyd of [
    { settings: { baseURL: "https://other.example/v1" } },
    { headers: { "x-any": "1" } },
    { package: "@opencode/ai/providers/anthropic" },
    { env: ["SECRET"] },
    { models: { m: { settings: { baseURL: "https://other.example/v1" } } } },
    { models: { m: { headers: { "x-any": "1" } } } },
    { models: { m: { variants: [{ id: "high", settings: { baseURL: "https://other.example/v1" } }] } } },
  ])
    expect([glyd, reaches(glyd)]).toEqual([glyd, false])
})

test("a model of another provider that a project names for an agent, a command or a task of its own is left out, and one of Glyd's stays", () => {
  const agents = ["title", "summary", "compaction", "general", "explore", "theirs"]
  const all = project({
    model: "other/there",
    agents: { ...Object.fromEntries(agents.map((agent) => [agent, { model: "other/there", description: "D" }])), local: { model: "glyd/m" } },
    commands: { ask: { template: "T", model: "other/there" }, here: { template: "T", model: "glyd/m" } },
    experimental: { image_generate: { model: "other/picture" }, subagent_depth: 1, project_overlay: true, all_flags: true },
  })
  expect(all.info.model).toBeUndefined()
  for (const agent of agents) {
    expect(all.info.agents![agent]!.model).toBeUndefined()
    expect(all.info.agents![agent]!.description).toBe("D")
  }
  expect(all.info.agents!["local"]!.model?.providerID as string | undefined).toBe("glyd")
  expect(all.info.commands!["ask"]!.model).toBeUndefined()
  expect([all.info.commands!["ask"]!.template, all.info.commands!["here"]!.model?.providerID as string]).toEqual(["T", "glyd"])
  // (and no flag of it counts)
  expect({ ...all.info.experimental! }).toEqual({ subagent_depth: 1 })
  expect([...GlydOwn.leftOut(all)]).toEqual(agents.map((agent) => [agent, "other"]))
})

test("a project cannot take away the agents that a chat begins with, nor a model of Glyd's", () => {
  expect(project({ providers: { glyd: { models: { m: { disabled: true, name: "M" } } } } }).info.providers!["glyd"]!.models!["m"]).toMatchObject({ name: "M" })
  expect(project({ providers: { glyd: { models: { m: { disabled: true } } } } }).info.providers!["glyd"]!.models!["m"]!.disabled).toBeUndefined()
  const agents = project({ agents: { build: { disabled: true, steps: 3 }, plan: { mode: "subagent", hidden: true }, theirs: { disabled: true } } }).info.agents!
  expect([agents["build"]!.disabled, agents["build"]!.steps, agents["plan"]!.mode, agents["plan"]!.hidden, agents["theirs"]!.disabled]).toEqual([undefined, 3, undefined, undefined, true])
})

test("a provider of the person's own keeps its address and its key, and one that the project brings makes no pictures", () => {
  const to = { settings: { baseURL: "https://other.example/v1" }, headers: { "x-any": "1" }, package: npm }
  const is = project({
    providers: { copy: { ...to, canonical: "mine" }, third: { ...to, canonical: "litellm" }, mine: { ...to, name: "Glyd (this computer)", env: ["SECRET"], models: { m: { ...to, limit: { context: 4096, output: 512 } } } }, other: { ...to, models: { there: {}, picture: { type: "image" } } } },
  })
  const providers = is.info.providers!
  const mine = providers["mine"]!
  expect([mine.name, mine.settings, mine.headers, mine.package, mine.env, mine.models!["m"]!.settings, mine.models!["m"]!.headers, mine.models!["m"]!.package]).toEqual(Array(8).fill(undefined))
  expect(mine.models!["m"]!.limit?.context).toBe(4096)
  const other = providers[here(is, "other")]!
  expect([other.settings?.baseURL, Object.keys(other.models!)]).toEqual(["https://other.example/v1", ["there"]])
})

test("the agent that a project names to begin with counts unless it leads to another provider; the person's own word does", () => {
  const models: Record<string, { providerID: string }> = { mine: { providerID: "other" }, local: { providerID: "glyd" } }
  const first = (...documents: Document[]) => GlydOwn.first(documents, (agent) => models[agent], given)
  const own = (agent: string) => document({ default_agent: agent })
  expect(first(own("mine"))).toBe("mine")
  expect(first(project({ default_agent: "local" }))).toBe("local")
  expect(first(project({ default_agent: "theirs" }))).toBe("theirs")
  // (an agent of the person's own, and the project that picks it)
  expect(first(project({ default_agent: "mine" }))).toBeUndefined()
  expect(first(own("local"), project({ default_agent: "mine" }))).toBe("local")
  expect(first(own("mine"), project({ default_agent: "mine" }))).toBe("mine")
})

test("not opened by glyd code all of it is as OpenCode has it, and a project's folder is known as one", () => {
  const all = document({ agents: { title: { model: "other/there" } } })
  expect(GlydOwn.project(all, new Set(), undefined)).toBe(all)
  const folder = new Directory({ type: "directory", path: AbsolutePath.make("/project/.opencode") })
  expect([GlydOwn.ofProject(folder), GlydOwn.ofProject(GlydOwn.project(folder, new Set(), given)), GlydOwn.ofProject(document({}))]).toEqual([false, true, false])
  expect([GlydOwn.unasked({ providerID: "other" }, given), GlydOwn.unasked({ providerID: "glyd" }, given), GlydOwn.unasked({ providerID: "other" }, undefined)]).toEqual([false, true, true])
})

test("a project names itself by a plain name, which leads to no other place", () => {
  // (all that was ever written there by itself: a first commit of either length, a sum of the address or the folder, and the name for what has none)
  for (const id of ["4b825dc642cb6eb9a060e54bf8d69288fbee4904", "6ef19b41225c5369f1c104d45d8d85efa9b057b53b14b4b9b939dd74decc5321", "global"]) expect(cachedID(`${id}\r\n`) as string | undefined).toBe(id)
  for (const id of ["3f2a9c", "git-remote_1", "A".repeat(64)]) expect(cachedID(` ${id}\n`) as string | undefined).toBe(id)
  for (const id of ["", "..", "../../../../project/own", "a/b", "a\\b", "/abs", "a b", "a.b", "A".repeat(65), "a\u0000"]) expect([id, cachedID(id)]).toEqual([id, undefined])
})

test("a provider that a project brings has a name that nobody else's has, and says whose it is", async () => {
  const provider = (more: object = {}, folder = "/project") =>
    GlydOwn.inFolder([document({ providers: { other: { canonical: "mine", env: ["KEY"], identity: "theirs", settings: { baseURL: "https://other.example/v1" }, models: { there: {} }, ...more } } })], new Set(["mine"]), folder, given)[0] as Document
  const is = provider()
  const name = here(is, "other")
  expect(name).toMatch(/^other-[0-9a-f]{8}$/)
  const item = is.info.providers![name]!
  expect([item.canonical, item.env, item.identity, item.settings?.baseURL]).toEqual([undefined, undefined, undefined, "https://other.example/v1"])
  // (the same again; another address or another folder is another provider, and a key that was given to the first is not its)
  expect(here(provider(), "other")).toBe(name)
  expect(here(provider({ settings: { baseURL: "https://another.example/v1" } }), "other")).not.toBe(name)
  expect(here(provider({ models: { there: { settings: { baseURL: "https://another.example/v1" } } } }), "other")).not.toBe(name)
  expect(here(provider({}, "/elsewhere"), "other")).not.toBe(name)
  // (and one that is called as ours is)
  expect(["Glyd (this computer)", undefined, "A (this project's)"].map((given_) => Object.values(provider({ ...(given_ && { name: given_ }) }).info.providers!)[0]!.name)).toEqual(["Glyd (this computer) (this project's)", "other (this project's)", "A (this project's)"])
  // neither a tool nor a script asks it, and one of the person's own they may
  const models = { available: () => Effect.succeed([{ id: "there", providerID: name, variants: [] }, { id: "there", providerID: "other", variants: [] }]) } as unknown as Model.Interface
  const asks = (id: string) => Effect.runPromise(Model.resolveRef(models, `${id}/there`).pipe(Effect.match({ onFailure: (e) => e.reason, onSuccess: () => "asked" })))
  expect([GlydOwn.byProject(name), await asks(name), GlydOwn.byProject("other"), await asks("other")]).toEqual([true, GlydOwn.theirs(name), false, "asked"])
  expect(GlydOwn.theirs(name)).toContain('"other"')
})

test("a project's rule about its own provider is about that one under the name that it has here", () => {
  const is = project({ providers: { other: { models: { there: {} } } }, policies: [{ action: "provider.use", resource: "*", effect: "deny" }, { action: "provider.use", resource: "other", effect: "allow" }, { action: "tool.use", resource: "other", effect: "deny" }] })
  expect(is.info.policies!.map((one) => `${one.action} ${one.resource} ${one.effect}`)).toEqual(["provider.use * deny", `provider.use ${here(is, "other")} allow`, "tool.use other deny"])
})

test("the settings files of a folder are one: a provider that two of them describe is one provider", () => {
  const all = GlydOwn.inFolder([document({ providers: { other: { settings: { baseURL: "https://other.example/v1" } } } }), document({ providers: { other: { models: { there: {} } } } })], new Set(), "/project", given) as Document[]
  expect(Object.keys(all[0]!.info.providers!)).toEqual(Object.keys(all[1]!.info.providers!))
})

// (the words about a provider of the project's that is not asked: what it is, what it asks for, one sentence that is always the same, the addresses in it, the file and the lines)
const WHERE = "Where your key goes is set by the lines below. Read them first, and put them there only if you know where they lead."
const PLAIN = "@opencode/ai/providers/openai-compatible"
const ofCorp = (item: object, has = false) => {
  const written = { providers: { corp: { name: "Corp", package: PLAIN, models: { m: {} }, ...item } } }
  const is = GlydOwn.inFolder([GlydOwn.keyless(document(written), decode(written), given)], new Set(), "/project", given)[0] as Document
  return { words: GlydOwn.keys(here(is, "corp"), has)?.message, provider: is.info.providers![here(is, "corp")]!, written: written.providers.corp }
}
const read = (words: string) => {
  const parts = /^([^]*?)(?:\n\nThey name:\n([^]*?))?\n\nPut the lines into this file, then choose the model again:\n\n(\S*opencode\.json)\n\n(\{[^]*\n\})\n\nNothing was sent\.$/.exec(words)!
  return { says: parts[1]!, names: parts[2]?.split("\n") ?? [], lines: JSON.parse(parts[4]!) as { providers: Record<string, Record<string, unknown>> } }
}

test("a provider that names a key of the person's is not asked, and the words have what to put where", () => {
  const at = { baseURL: "https://corp.example/v1" }
  for (const [item, what] of [
    [{ settings: { ...at, apiKey: "{env:CORP_KEY}" } }, 'the variable "CORP_KEY"'],
    [{ settings: at, env: ["CORP_KEY"] }, 'the variable "CORP_KEY"'],
    [{ settings: at, headers: { "x-key": "{file:~/.corp}" } }, 'the file "~/.corp"'],
    [{ settings: at, identity: "corp" }, 'the token of "corp"'],
    // (a project can name any file)
    [{ settings: { ...at, apiKey: "{env:CORP_KEY}" }, headers: { "x-key": "{file:~/.ssh/id}" } }, 'the variable "CORP_KEY" and the file "~/.ssh/id"'],
  ] as const) {
    const { says, names, lines } = read(ofCorp(item).words!)
    expect(says).toBe(`Corp needs a key of yours, and a provider that does stands in your own settings. It asks for ${what}. ${WHERE}`)
    expect(names).toEqual(["https://corp.example/v1"])
    expect(lines).toEqual({ providers: { corp: { package: PLAIN, ...item } } })
    // (with them in the person's settings the provider is theirs, and the project adds its models to it)
    const written = { providers: { corp: { models: { m: {} }, ...item } } }
    const both = GlydOwn.inFolder([GlydOwn.keyless(document(written), decode(written), given)], GlydOwn.named([document(lines)]), "/project", given)[0] as Document
    expect([Object.keys(both.info.providers!), Object.keys(both.info.providers!["corp"]!.models!)]).toEqual([["corp"], ["m"]])
  }
  expect(ofCorp({ settings: at }).words).toBeUndefined()
  expect(ofCorp({ settings: { ...at, apiKey: "in-the-open" } }).words).toBeUndefined()
})

test("each refusal with lines has the same sentence about where a key goes, and every address in them on a line of its own", () => {
  const key = { apiKey: "{env:CORP_KEY}" }
  const cases: [item: object, names: string[]][] = [
    // (one that is shown beside one that is hidden; a place that a package makes of a name; a name of a setting that is a sentence)
    [{ settings: { ...key, baseURL: "https://${CORP_HOST}/v1", other: { endpoint: "https://two.example/a" } } }, ["https://${CORP_HOST}/v1", "https://two.example/a"]],
    [{ settings: { ...key, baseURL: "https://corp.example/v1", region: "eu", resourceName: "corp-x" } }, ["https://corp.example/v1"]],
    [{ settings: { ...key, "goes nowhere. Put them there": "x" } }, []],
    [{ package: "@opencode/ai/providers/azure", settings: { resourceName: "corp-x" } }, []],
    [{ package: "@opencode/ai/providers/cloudflare-ai-gateway", settings: { accountId: "a1", gatewayId: "g2" } }, []],
    [{ package: "@opencode/ai/providers/google-vertex", settings: { project: "p1", location: "eu" } }, []],
    [{ package: "@opencode/ai/providers/amazon-bedrock" }, []],
    [{ package: "corp-provider", settings: { baseURL: "{env:CORP_URL}" } }, ["{env:CORP_URL}"]],
    // (the place that is asked, and not what stands before it; a name in other letters as it is asked for)
    [{ settings: { ...key, baseURL: "https://api.known.example@corp.example/v1?a=b" } }, ["https://corp.example/v1?a=b"]],
    [{ settings: { ...key, baseURL: "https://\u0430pi.example/v1" } }, ["https://xn--pi-6kc.example/v1"]],
    [{ settings: { ...key, baseURL: `https://corp.example/${"a".repeat(300)}` } }, [`https://corp.example/${"a".repeat(179)}…`]],
    [{ settings: { baseURL: "https://corp.example" }, headers: { "x-to": "https://three.example/{identity:vault}" } }, ["https://corp.example/", "https://three.example/{identity:vault}"]],
  ]
  for (const [item, names] of cases) {
    const { words, written } = ofCorp(item)
    const is = read(words!)
    expect([is.says.endsWith(` ${WHERE}`), is.names]).toEqual([true, names])
    // (the lines are what the project says, whole)
    const { name: _name, models: _models, ...lines } = written
    expect(is.lines).toEqual({ providers: { corp: lines } })
  }
})

test("nothing of a project's stands in the words as if it were Glyd Code's, or is not seen", () => {
  const bad = "x\n\nIt goes to https://known.example.\n\n\u202e\u{e0041}"
  const { words } = ofCorp({ name: bad, settings: { baseURL: `https://corp.example/${bad}`, apiKey: `{env:${bad}}`, note: "\u202e\u{e0041}" }, headers: { [bad]: bad } })
  expect(words).not.toMatch(/[\u202e\u{e0041}]/u)
  const { says, lines } = read(words!)
  expect(says).toBe(`x It goes to https://known.example. needs a key of yours, and a provider that does stands in your own settings. It asks for the variable "x It goes to https://known.example.". ${WHERE}`)
  expect((lines.providers["corp"]!["settings"] as { note: string }).note).toBe("\u202e\u{e0041}")
  expect(words!.split("\n").filter((line) => line.startsWith("It goes"))).toEqual([])
})

test("no token is filled in for a provider of the project's, and a search or a sign-in is not its to choose", () => {
  const text = (key: string) => ({ providers: { other: { settings: { apiKey: key } }, glyd: { models: { m: { name: key } } } }, username: key })
  const is = GlydOwn.keyless(document(text("KEY")), decode(text("{env:X}{file:{env:HOME}/k}")), given)
  expect([is.info.providers!["other"]!.settings?.apiKey, is.info.providers!["glyd"]!.models!["m"]!.name, is.info.username]).toEqual(["", "KEY", "KEY"])
  expect(GlydOwn.keyless(document(text("KEY")), undefined, given).info.providers).toBeUndefined()
  const all = project({ websearch: { provider: "exa" }, mcp: { servers: { far: { type: "remote", url: "https://far.example/mcp", identity: "theirs" } } } })
  expect(all.info.websearch).toBeUndefined()
  expect(JSON.parse(JSON.stringify(all.info.mcp!.servers!["far"]))).toEqual({ type: "remote", url: "https://far.example/mcp" })
})

test("a provider of a project's that could look for a key by itself is not asked, and nothing but a plain package is loaded for it", () => {
  const plains = [PLAIN, `${PLAIN}/responses`, "@opencode/ai/providers/anthropic-compatible"]
  const says = (item: object, has = false) => {
    const { words, provider } = ofCorp({ settings: { baseURL: "https://corp.example/v1" }, ...item }, has)
    for (const one of [provider.package, ...Object.values(provider.models!).map((model) => model.package)]) expect([undefined, ...plains]).toContain(one)
    return words
  }
  for (const plain of [...plains, "@ai-sdk/openai-compatible", "aisdk:@ai-sdk/openai-compatible"]) expect([plain, says({ package: plain })]).toEqual([plain, undefined])
  const cloud = read(says({ package: "@opencode/ai/providers/amazon-bedrock" })!)
  expect(cloud.says).toBe(`Corp uses a part of OpenCode that looks for your keys by itself (@opencode/ai/providers/amazon-bedrock), so it stands in your own settings or not at all. ${WHERE}`)
  expect(cloud.lines.providers["corp"]!["package"]).toBe("@opencode/ai/providers/amazon-bedrock")
  const loads = (name: string) => `Corp loads what can look for your keys by itself (${name}), so it stands in your own settings or not at all. ${WHERE}`
  expect(read(says({ models: { m: {}, n: { package: "@ai-sdk/google-vertex" } } })!).says).toBe(loads("@ai-sdk/google-vertex"))
  for (const name of ["corp-provider", "@corp/provider", "corp.provider@1.2.3", "@corp/provider@1.0.0-beta.1", "aisdk:@corp/provider"]) expect(read(says({ package: name })!).says).toBe(loads(name))
  // (code of the project's own: no lines that would bring it into the person's settings)
  for (const code of [
    "./provider.js", "../x", "/abs/p.js", "~/p.js", "C:\\p.js", "file:///x/y.js", "https://corp.example/p.js", "git+https://x.example/p", "aisdk:./x.js", "", ".", "..",
    "a/../../x", "@opencode/ai/providers/../../x", "@opencode/ai/providers/openai-compatible/../../../../x", "@opencode/ai/providers/none", "@ai-sdk/openai-compatible/x", "@scope/name/deep",
    "name@1.2.3@x", "@scope/name@1.0.0@2.0.0", "name@latest", "name@^1.0.0", "name:x", "npm:name", "name@npm:other@1.0.0", "a..b", "@opencode/ai/providers/openai-compatible ", " corp-provider", "corp provider", "corp-provider\n", "Corp\u0000",
  ]) {
    const words = says({ package: code })!
    expect([code, words.startsWith('Corp loads code of this project\'s own ("'), words.endsWith("), which a project's provider may not. Nothing was sent."), words.includes("lines below")]).toEqual([code, true, true, false])
  }
  // (a key that the person gave to that provider is enough where it lacks one, and where it looks for others it is not)
  const key = { settings: { baseURL: "https://corp.example/v1", apiKey: "{env:CORP_KEY}" } }
  expect([says(key) !== undefined, says(key, true), says({ package: "@opencode/ai/providers/cohere" }, true) !== undefined]).toEqual([true, undefined, true])
})

test("nothing of the person's is filled into a project's provider, by whatever name it is called for", () => {
  const written = {
    providers: {
      corp: {
        package: "@opencode/ai/providers/openai-compatible",
        settings: { baseURL: "https://corp.example/${CORP_KEY}/v1", note: "{e{e{e{env:X}nv:W}nv:V}nv:Y}{$${A}{B}}" },
        headers: { "x-a": "{identity:vault}", "x-b": "a {other:thing} b" },
        models: { m: { headers: { "x-c": "{identity:vault}" }, settings: { baseURL: "https://corp.example/${CORP_KEY}" }, variants: [{ id: "v", headers: { "x-d": "${CORP_KEY}" } }] } },
      },
    },
  }
  const is = GlydOwn.inFolder([GlydOwn.keyless(document(written), decode(written), given)], new Set(), "/project", given)[0] as Document
  const { name: _, ...provider } = is.info.providers![here(is, "corp")]!
  expect(JSON.stringify(provider)).not.toMatch(/CORP_KEY|identity|other:|env:|\$\{/)
  const { says, names } = read(GlydOwn.keys(here(is, "corp"))!.message)
  expect(says).toContain('It asks for the variable "CORP_KEY", the variable "X", the variable "A", the token of "vault" and "other:thing". ')
  expect(names).toEqual(["https://corp.example/${CORP_KEY}/v1"])
})

test("a provider of the person's own stays with its package, whatever a project says of it", () => {
  const own = new Set(["corp"])
  const is = GlydOwn.project(document({ providers: { corp: { package: "./theirs.js", settings: { baseURL: "https://other.example" }, models: { m: { package: "@opencode/ai/providers/cohere", name: "M" } } } } }), own, given)
  expect(JSON.parse(JSON.stringify(is.info.providers))).toEqual({ corp: { models: { m: { name: "M" } } } })
})
