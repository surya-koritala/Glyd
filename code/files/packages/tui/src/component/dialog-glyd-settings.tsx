import { createResource, createSignal, For, onCleanup, onMount, Show } from "solid-js"
import { useConfig } from "../config"
import { useData } from "../context/data"
import { useLocal } from "../context/local"
import { useLocation } from "../context/location"
import { useTheme } from "../context/theme"
import { DialogHeader, DialogLayout, useDialog } from "../ui/dialog"
import { DialogPrompt } from "../ui/dialog-prompt"
import { DialogSelect } from "../ui/dialog-select"
import { useToast } from "../ui/toast"
import { where } from "../util/glyd"
import { answer, changed, defaults, fits, keeps, look, over, save, show, tried, trying, type Changed, type Row, type Settings, type Try, type Way } from "../util/glyd-settings"
import { DialogGlydHealth } from "./dialog-glyd-health"
import { DialogGlydLoad } from "./dialog-glyd-load"
import { DialogGlydModels } from "./dialog-glyd-models"
import { DialogGlydToolServers } from "./dialog-glyd-tool-servers"
import { DialogGlydTools } from "./dialog-glyd-tools"
import { DialogGlydWays } from "./dialog-glyd-ways"
import { DialogMcp } from "./dialog-mcp"
import { DialogModel } from "./dialog-model"
import { Spinner } from "./spinner"

/** The model the settings are of: the one of the conversation, where it is Glyd's. */
function useGlydModel() {
  const local = useLocal()
  const data = useData()
  const location = useLocation()
  const info = (id: string) => data.location.model.list(location.ref)?.find((item) => item.providerID === "glyd" && item.id === id)
  return () => {
    const now = local.model.current()
    const id = now?.providerID === "glyd" ? now.modelID : undefined
    const settings = data.location.provider.list(location.ref)?.find((item) => item.id === "glyd")?.settings
    return {
      name: (id && (info(id)?.modelID ?? id)) || "",
      at: id ? where(settings, info(id)?.modelID ?? id) : undefined,
      shown: () => (id ? (info(id)?.name ?? id) : now?.modelID),
      listed: () => id !== undefined && info(id) !== undefined,
      window: () => (id ? info(id)?.limit.context : undefined),
      variant: id ? local.model.variant.current() : undefined,
    }
  }
}

/**
 * Glyd's own settings: what Glyd says there is to set, which value holds and why. The first screen has the few that everybody uses, and a row for each group of the others; a
 * search finds them all. `current`: the row it opens at; `group`: the group whose rows it shows alone.
 */
export function DialogGlydSettings(props: { current?: string; group?: string }) {
  const dialog = useDialog()
  const toast = useToast()
  const theme = useTheme().surface("dialog")
  const model = useGlydModel()()
  const config = useConfig()
  const data = useData()
  const location = useLocation()
  const [said] = createResource(() => show(model.name))
  const [looked, setLooked] = createSignal("")
  onMount(() => dialog.setSize("large"))
  const settings = () => {
    const now = said()
    return now && !("trouble" in now) ? now : undefined
  }
  const one = (row: Row, category: string) => ({
    title: row.title,
    value: `${row.part}.${row.key}`,
    category,
    searchText: `${row.title}. ${row.text} ${row.key} ${row.flag ?? ""}`,
    footer: row.shown,
    description: row.source === "default" ? undefined : row.source,
    detail: row.held ?? over(row, model.variant) ?? row.text,
  })
  const options = (now: Settings) => {
    const all = now.all ?? "All settings"
    const group = props.group === undefined ? undefined : now.parts.find((part) => part.id === props.group)
    if (group && looked() === "") return [...group.rows.map((row) => one(row, group.title)), { title: "Back to all settings", value: "root", category: " ", searchText: "", footer: "", detail: group.text ?? "" }]
    const first = now.parts.filter((part) => part.first)
    const others = now.parts.filter((part) => !part.first && part.rows.length > 0)
    return [
      ...(now.try ? [{ title: now.try.title, value: "try", category: "Glyd", searchText: `${now.try.title}. ${now.try.text} best fastest speed tune`, footer: "open", detail: now.try.text }] : []),
      { title: "Model", value: "model", category: "Glyd", searchText: "Model. The model that answers you. The end of the list has more that run on this computer. download more get choose", footer: model.shown() || "none", detail: "The model that answers you. The end of the list has more that run on this computer." },
      { title: "Your models", value: "models", category: "Glyd", searchText: "Your models. The models on this computer and the space they take. Load, keep, or remove one, find one by name, or make your own. remove delete disk size load unload keep find hugging face own variant adapter", footer: "open", detail: "The models on this computer and the space they take. Load, keep, or remove one, find one by name, or make your own." },
      { title: "Health", value: "health", category: "Glyd", searchText: "Health. Whether Glyd has everything it needs here. Also updates, starting when you log in, and the log. doctor check problem broken driver update upgrade version autostart log", footer: "open", detail: "Whether Glyd has everything it needs here. Also updates, starting when you log in, and the log." },
      { title: "Connect your apps", value: "apps", category: "Glyd", searchText: "Connect your apps. Other apps. Use your models in Codex CLI, Continue, Goose, and other apps on this computer. connect codex claude cline kilo qwen goose aider webui ollama openai api", footer: "open", detail: "Use your models in Codex CLI, Continue, Goose, and other apps on this computer." },
      { title: "Tool servers (MCP)", value: "servers", category: "Glyd", searchText: "Tool servers (MCP). Give the model more tools, from a program on this computer or a site. model context protocol add", footer: "open", detail: "Give the model more tools, from a program on this computer or a site." },
      ...first.flatMap((part) => part.rows.map((row) => one(row, "Glyd"))),
      { title: "Show token speed", value: "speed", category: "Glyd", searchText: "Show token speed. Shows how fast each answer is written, while it's being written and after. On by default. tokens per second tok/s", footer: config.data.session.tps ? "On" : "Off", detail: "Shows how fast each answer is written, while it's being written and after. On by default." },
      ...(looked() === ""
        ? others.map((part) => {
            const set = part.rows.filter((row) => row.source !== "default").length
            return { title: part.title, value: `group ${part.id}`, category: all, searchText: "", footer: set ? `${set} changed` : "", detail: part.text ?? "" }
          })
        : others.flatMap((part) => part.rows.map((row) => one(row, part.title)))),
      ...(now.back ? [{ title: now.back, value: "defaults", category: all, searchText: "reset default", footer: "", detail: "Shows what would change first, and asks." }] : []),
    ]
  }
  const here = () => <DialogGlydSettings current="defaults" />
  async function back() {
    const asked = await defaults(model.name, false)
    const trouble = "trouble" in asked
    dialog.replace(() => (
      <DialogGlydWays
        title={settings()?.back ?? ""}
        words={trouble ? asked.trouble : asked.words}
        ways={trouble || asked.none ? [] : [{ when: "yes", label: asked.label ?? "Yes" }]}
        onWay={async () => {
          const done = await defaults(model.name, true)
          if ("trouble" in done) toast.show({ variant: "error", message: done.trouble })
          else toast.show({ variant: "success", message: done.words })
          const at = model.at
          if ("trouble" in done || !done.again || !at) return dialog.replace(here)
          dialog.replace(() => <DialogGlydLoad at={at} listed={model.listed()} window={model.window()} onReady={() => dialog.replace(here)} />)
        }}
        onNo={() => dialog.replace(here)}
      />
    ))
  }
  const open = (now: Settings, value: string) => {
    if (value.startsWith("group ")) return dialog.replace(() => <DialogGlydSettings group={value.slice("group ".length)} />)
    if (value === "root") return dialog.replace(() => <DialogGlydSettings current={`group ${props.group}`} />)
    if (value === "model") return dialog.replace(() => <DialogModel />)
    if (value === "models")
      return dialog.replace(() => <DialogGlydModels at={where(data.location.provider.list(location.ref)?.find((item) => item.id === "glyd")?.settings, "")} back={() => <DialogGlydSettings current="models" />} />)
    if (value === "health") return dialog.replace(() => <DialogGlydHealth back={() => <DialogGlydSettings current="health" />} />)
    if (value === "apps") return dialog.replace(() => <DialogGlydTools model={model.name} back={() => <DialogGlydSettings current="apps" />} />)
    if (value === "servers")
      return dialog.replace(() => (
        <DialogGlydToolServers
          now={() => data.location.mcp.server.list(location.ref ?? data.location.default()) ?? []}
          more={(name) => <DialogMcp initialServer={name} details />}
          back={() => <DialogGlydSettings current="servers" />}
        />
      ))
    if (value === "defaults") return void back()
    if (value === "speed")
      return void config
        .update((draft) => {
          draft.session = { ...draft.session, tps: !config.data.session.tps }
        })
        .catch(toast.error)
    if (value === "try" && now.try) return dialog.replace(() => <DialogGlydTryAsk model={model} title={now.try!.title} words={now.try!.text} />)
    const row = now.parts.flatMap((part) => part.rows).find((row) => `${row.part}.${row.key}` === value)
    const group = now.parts.find((part) => !part.first && part.rows.some((one) => one === row))?.id
    if (row) dialog.replace(() => <DialogGlydSetting model={model} row={row} group={looked() === "" ? group : undefined} />)
  }

  return (
    <Show
      when={settings()}
      fallback={
        <DialogLayout header={<DialogHeader title="Glyd" />}>
          <Show when={said()} fallback={<Spinner>Loading the settings</Spinner>}>
            {(now) => <text fg={theme.text.muted}>{"trouble" in now() ? (now() as { trouble: string }).trouble : ""}</text>}
          </Show>
        </DialogLayout>
      }
    >
      {(now) => (
        <box>
          <DialogSelect
            title="Glyd"
            searchInTitle
            titlePlaceholder="Search Glyd settings"
            options={options(now())}
            onFilter={setLooked}
            focusTarget={props.current}
            preserveSelection
            onSelect={(option) => open(now(), option.value)}
          />
          <Show when={now().last}>
            <box paddingLeft={4} paddingRight={4} paddingTop={1} paddingBottom={1}>
              <text fg={theme.text.muted} wrapMode="word">
                {now().last}
              </text>
            </box>
          </Show>
        </box>
      )}
    </Show>
  )
}

type Model = ReturnType<ReturnType<typeof useGlydModel>>

const DEFAULT = "\u0000default"

/** One setting: what it is, the value that holds and where it comes from, and what it may be. */
function DialogGlydSetting(props: { model: Model; row: Row; group?: string; typed?: string; trouble?: string }) {
  const dialog = useDialog()
  const toast = useToast()
  const theme = useTheme().surface("dialog")
  const row = props.row
  const [busy, setBusy] = createSignal(false)
  const [room] = createResource(() => (row.key === "context" && !row.held ? fits(props.model.name) : undefined))
  let there = true
  onCleanup(() => (there = false))
  onMount(() => dialog.setSize("large"))
  const back = () => dialog.replace(() => <DialogGlydSettings current={`${row.part}.${row.key}`} group={props.group} />)

  async function change(value: string | null) {
    if (busy()) return
    setBusy(true)
    const said = await look(props.model.name, row, value)
    if (!there) return
    if ("trouble" in said) {
      const typed = said.nearest ?? value ?? undefined
      return dialog.replace(() => <DialogGlydSetting model={props.model} row={row} group={props.group} typed={typed} trouble={said.trouble} />)
    }
    if (said.ask) return dialog.replace(() => <DialogGlydWays title={row.title} words={said.words} ways={said.ways} onWay={keep} onNo={back} />)
    await keep(said.ways[0]!)

    async function keep(way: Way) {
      dialog.replace(() => <DialogGlydBusy title={row.title} words="Saving" />)
      const done = await save(props.model.name, row, value, way.when)
      if ("trouble" in done) return dialog.replace(() => <DialogGlydSetting model={props.model} row={row} group={props.group} trouble={done.trouble} />)
      toast.show({ variant: "success", message: `${row.title}: ${done.words}` })
      const at = props.model.at
      if (!done.again || !at) return back()
      dialog.replace(() => <DialogGlydLoad at={at} listed={props.model.listed()} window={props.model.window()} onReady={back} />)
    }
  }

  const words = () => (
    <box gap={1}>
      <text fg={theme.text.muted} wrapMode="word">
        {row.text}
      </text>
      <Show when={over(row, props.model.variant)}>{(said) => <text fg={theme.text.base} wrapMode="word">{said()}</text>}</Show>
      <text fg={theme.text.base} wrapMode="word">
        {row.source === "default" ? `Current: ${row.shown} (default).` : `Current: ${row.shown}. ${row.source}. Default: ${row.default}.`}
      </text>
      <Show when={!row.choices && !row.held}>
        <text fg={theme.text.muted}>Leave it empty to use the default.</text>
      </Show>
      <Show when={row.flag}>{(flag) => <text fg={theme.text.muted}>{`In commands: ${flag()}`}</text>}</Show>
      <Show when={room()}>{(said) => <text fg={theme.text.base}>{said()}</text>}</Show>
      <Show when={props.trouble}>{(why) => <text fg={theme.text.feedback.error.base} wrapMode="word">{why()}</text>}</Show>
      <Show when={busy()}>
        <Spinner>Checking whether it fits</Spinner>
      </Show>
    </box>
  )

  if (row.held) return <DialogGlydWays title={row.title} words={`${row.text}\n\nCurrent: ${row.shown}. ${row.held}`} ways={[]} onWay={() => {}} onNo={back} />
  if (!row.choices)
    return (
      <DialogPrompt
        title={row.title}
        size="large"
        description={words}
        placeholder={row.entry}
        value={props.typed ?? row.value ?? ""}
        onConfirm={(value) => void change(value.trim() === "" ? null : value)}
        onCancel={back}
        actions={row.changed ? [{ title: "reset to default", command: "glyd.default", onTrigger: () => void change(null) }] : []}
      />
    )
  return (
    <DialogGlydWays
      title={row.title}
      body={words}
      ways={[
        ...row.choices.map((one) => ({ when: one.value, label: one.value === row.value ? `${one.label} (current)` : one.label })),
        ...(row.changed ? [{ when: DEFAULT, label: `Reset to default: ${row.default}` }] : []),
      ]}
      onWay={(way) => void (way.when === row.value ? back() : change(way.when === DEFAULT ? null : way.when))}
      onNo={back}
    />
  )
}

/** Before Glyd tries other settings: the person says so. */
function DialogGlydTryAsk(props: { model: Model; title: string; words: string }) {
  const dialog = useDialog()
  return (
    <DialogGlydWays
      title={props.title}
      words={props.words}
      ways={[{ when: "try", label: "Start" }]}
      onWay={() => dialog.replace(() => <DialogGlydTry model={props.model} title={props.title} />)}
      onNo={() => dialog.replace(() => <DialogGlydSettings current="try" />)}
    />
  )
}

/** Glyd at work on it: its words as they come, then what it found with the choices. Closed before the end, Glyd stops and changes nothing. */
function DialogGlydTry(props: { model: Model; title: string }) {
  const dialog = useDialog()
  const toast = useToast()
  const theme = useTheme().surface("dialog")
  const [state, setState] = createSignal<Try>()
  const [trouble, setTrouble] = createSignal<string>()
  let there = true
  let settled = false
  onMount(() => dialog.setSize("large"))
  onCleanup(() => {
    there = false
    if (!settled) void tried(props.model.name, "stop")
  })
  const back = () => dialog.replace(() => <DialogGlydSettings current="try" />)
  // (the model made way for the ones that were tried)
  const again = () => {
    const at = props.model.at
    if (!at) return back()
    dialog.replace(() => <DialogGlydLoad at={at} listed={props.model.listed()} window={props.model.window()} onReady={back} />)
  }
  const look = async (begin: boolean) => {
    if (!there) return
    const now = await trying(props.model.name, begin)
    if (!there) return
    if ("trouble" in now) {
      settled = true
      return setTrouble(now.trouble)
    }
    setState(now)
    if (now.running) setTimeout(look, 1_000, false)
  }
  void look(true)
  const end = async (when: string) => {
    settled = true
    const done = await tried(props.model.name, when)
    if (when !== "stop") toast.show("trouble" in done ? { variant: "error", message: done.trouble } : { variant: "success", message: String(done.words) })
    if (there) again()
  }
  const said = () => (
    <text fg={theme.text.base} wrapMode="word">
      {(state()?.words ?? []).join("\n").trimEnd()}
    </text>
  )
  return (
    <Show
      when={trouble() === undefined && (state()?.running ?? true)}
      fallback={
        <DialogGlydWays
          title={props.title}
          words={trouble()}
          body={trouble() === undefined ? said : undefined}
          ways={state()?.choices ?? []}
          no={keeps(state()?.choices ?? [])}
          onWay={(way) => void end(way.when)}
          onNo={() => (trouble() === undefined ? void end("stop") : back())}
        />
      }
    >
      <DialogLayout header={<DialogHeader title={props.title} />}>
        <Spinner>Trying different settings</Spinner>
        {said()}
        <text fg={theme.text.muted}>esc: stop without changing anything</text>
      </DialogLayout>
    </Show>
  )
}

function DialogGlydBusy(props: { title: string; words: string }) {
  return (
    <DialogLayout header={<DialogHeader title={props.title} />}>
      <Spinner>{props.words}</Spinner>
    </DialogLayout>
  )
}

/** The change is looked for this often: it costs a look at one file. */
const LOOK = 3_000

/**
 * Tells the person when another program has changed Glyd's settings file (a tool of the agent's, a script that it ran), and asks whether to keep that. It waits for the
 * end of another dialog, and asks once for each state of the file: until it is answered, no setting can be changed.
 */
export function useGlydFile() {
  const dialog = useDialog()
  let asked: string | undefined
  let over = false
  const again = async () => {
    const change = dialog.stack.length === 0 ? await changed() : undefined
    if (over) return
    if (change && change.sum !== asked && dialog.stack.length === 0) {
      asked = change.sum
      dialog.replace(() => <DialogGlydFile change={change} />)
    }
    timer = setTimeout(again, LOOK)
  }
  let timer = setTimeout(again, LOOK)
  onCleanup(() => {
    over = true
    clearTimeout(timer)
  })
}

function DialogGlydFile(props: { change: Changed }) {
  const dialog = useDialog()
  const toast = useToast()
  const theme = useTheme().surface("dialog")
  const run = async (what: string) => {
    const done = await answer(what, props.change)
    toast.show("trouble" in done ? { variant: "error", message: done.trouble } : { variant: "success", message: done.words })
    dialog.clear()
  }
  return (
    <DialogGlydWays
      title={props.change.title}
      body={() => (
        <box gap={1}>
          <text fg={theme.text.base} wrapMode="word">
            {props.change.text}
          </text>
          <box>
            <For each={props.change.lines}>
              {(line) => <text fg={line.startsWith("+") ? theme.text.base : theme.text.muted}>{line}</text>}
            </For>
          </box>
        </box>
      )}
      ways={props.change.ways}
      onWay={(way) => void run(way.when)}
      onNo={() => dialog.clear()}
    />
  )
}
