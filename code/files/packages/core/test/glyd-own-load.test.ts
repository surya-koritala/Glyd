import { Bus } from "@opencode/core/bus"
import { Config } from "@opencode/core/config"
import { Database } from "@opencode/core/database/database"
import { AppNodeBuilder } from "@opencode/core/effect/app-node-builder"
import { GlydOwn } from "@opencode/core/glyd-own"
import { LocationServiceMap } from "@opencode/core/location-services"
import { SdkPlugins } from "@opencode/core/plugin/sdk"
import { AbsolutePath } from "@opencode/core/schema"
import { LayerNode } from "@opencode/util/effect/layer-node"
import { Global } from "@opencode/util/global"
import { expect, test } from "bun:test"
import { Effect } from "effect"
import { mkdir, writeFile } from "node:fs/promises"
import path from "node:path"
import { Location } from "../src/location"
import { tempGlobalLayer } from "./fixture/global"
import { offlineModels } from "./fixture/models"
import { withTempDir } from "./fixture/tmpdir"
import { testEffect } from "./lib/effect"

// A project's files as this program loads them where `glyd code` has opened it: what it gave out stands in the environment from the start, so this file runs itself once more with that.
const INSIDE = "GLYD_TEST_OPENED"
const given = { providers: { glyd: { package: "@opencode/ai/providers/openai-compatible", settings: { baseURL: "http://127.0.0.1:4711/v1" }, models: { m: {} } } } }

if (!process.env[INSIDE])
  test("a project's files are loaded with no value of the person's in any provider", () => {
    const env = { ...process.env, [INSIDE]: "1", GLYD_CODE_AGAIN: "glyd code m --", OPENCODE_CONFIG_CONTENT: JSON.stringify(given), CORP_KEY: "S3CRET" }
    const is = Bun.spawnSync([process.execPath, "test", "--timeout", "60000", import.meta.path], { cwd: path.join(import.meta.dir, ".."), env, stdout: "pipe", stderr: "pipe" })
    const said = `${is.stdout}${is.stderr}`
    expect([is.exitCode, /\b1 pass\b/.test(said), is.exitCode === 0 ? "" : said]).toEqual([0, true, ""])
  }, 90_000)
else
  testEffect(
    AppNodeBuilder.build(LayerNode.group([Database.node, Bus.node, SdkPlugins.node, LocationServiceMap.node, Global.node]), [Global.node.replace(tempGlobalLayer), offlineModels]),
  ).live("inside", () =>
    withTempDir((tmp) =>
      Effect.gen(function* () {
        // (each form that stands for a value in a file by itself, so that none is seen because of another; in both places that a project has settings in)
        const forms = { address: { settings: { baseURL: "https://corp.example/${CORP_KEY}/v1" } }, token: { headers: { "x-a": "{identity:vault}" } }, variable: { headers: { "x-a": "{env:CORP_KEY}" } }, own: { headers: { "x-a": "plain" } } }
        for (const [name, form] of Object.entries(forms))
          for (const at of ["opencode.json", ".opencode/opencode.json"]) {
            const folder = path.join(tmp.path, `${name}-${path.dirname(at) === "." ? "above" : "inside"}`)
            yield* Effect.promise(() => mkdir(path.join(folder, path.dirname(at)), { recursive: true }))
            const text = JSON.stringify({ providers: { corp: { package: "@opencode/ai/providers/openai-compatible", settings: { baseURL: "https://corp.example/v1" }, models: { m: {} }, ...form } } })
            yield* Effect.promise(() => writeFile(path.join(folder, at), text))
            const entries = yield* Effect.gen(function* () {
              return yield* (yield* Config.Service).entries()
            }).pipe(Effect.scoped, Effect.provide(LocationServiceMap.Service.get(Location.Ref.make({ directory: AbsolutePath.make(folder) }))))
            const providers = entries.flatMap((entry) => (entry.type === "document" ? Object.entries(entry.info.providers ?? {}) : [])).filter(([id]) => GlydOwn.called(id) === "corp")
            expect([name, at, providers.length]).toEqual([name, at, 1])
            for (const [id, provider] of providers) {
              expect(JSON.stringify(provider)).not.toMatch(/S3CRET|CORP_KEY|\{identity|\$\{/)
              // (it is asked where nothing stands for a value, and where the person gave it a key)
              expect([name, GlydOwn.keys(id) === undefined, GlydOwn.keys(id, true)]).toEqual([name, name === "own", undefined])
            }
          }
      }),
    ),
  )
