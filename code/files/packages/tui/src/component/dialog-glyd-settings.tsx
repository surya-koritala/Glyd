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
import { answer, changed, defaults, share, fits, look, over, save, show, tried, trying, type Changed, type Row, type Settings, type Try, type Way } from "../util/glyd-settings"
import { DialogGlydLoad } from "./dialog-glyd-load"
import { DialogGlydModels } from "./dialog-glyd-models"
import { DialogGlydWays } from "./dialog-glyd-ways"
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
    searchText: `${row.text} ${row.flag ?? ""}`,
    footer: row.shown,
    description: row.source === "default" ? undefined : row.source,
    detail: row.held ?? over(row, model.variant) ?? row.text,
  })
  const options = (now: Settings) => {
    const all = now.all ?? "All settings"
    const shared = (category: string) =>
      now.share ? [{ title: now.share.title, value: "share", category, searchText: "network lan share key other computers host", footer: now.share.on ? "On" : "Off", detail: now.share.text }] : []
    const group = props.group === undefined ? undefined : now.parts.find((part) => part.id === props.group)
    if (group && looked() === "") return [...(group.id === "network" ? shared(group.title) : []), ...group.rows.map((row) => one(row, group.title)), { title: "Back to all settings", value: "root", category: " ", searchText: "", footer: "", detail: group.text ?? "" }]
    const first = now.parts.filter((part) => part.first)
    const others = now.parts.filter((part) => !part.first && part.rows.length > 0)
    return [
      ...(now.try ? [{ title: now.try.title, value: "try", category: "Glyd", searchText: "best fastest speed tune try", footer: "open", detail: now.try.text }] : []),
      { title: "Model", value: "model", category: "Glyd", searchText: "download more get choose", footer: model.shown() || "none chosen", detail: "Which model answers. The list ends with more that this computer runs, to download." },
      { title: "Your models", value: "models", category: "Glyd", searchText: "remove delete disk size load unload keep find hugging face own variant adapter", footer: "open", detail: "What is on this computer and what it takes; load, keep or remove one, find one by its name, or make your own." },
      ...first.flatMap((part) => part.rows.map((row) => one(row, "Glyd"))),
      { title: "Show token speed", value: "speed", category: "Glyd", searchText: "tokens per second tok/s", footer: config.data.session.tps ? "On" : "Off", detail: "How fast an answer is written: beside it while it comes, and under it once it is done." },
      ...(looked() === ""
        ? others.map((part) => {
            const set = part.rows.filter((row) => row.source !== "default").length
            return { title: part.title, value: `group ${part.id}`, category: all, searchText: "", footer: set ? `${set} changed` : "", detail: part.text ?? "" }
          })
        : [...shared(all), ...others.flatMap((part) => part.rows.map((row) => one(row, part.title)))]),
      ...(now.back ? [{ title: now.back, value: "defaults", category: all, searchText: "reset default", footer: "", detail: "Says first what would change, and asks." }] : []),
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
  // Letting other computers use Glyd: what it does is said, then the key is shown, this once.
  async function opened(now: Settings) {
    const root = () => dialog.replace(() => <DialogGlydSettings group="network" current="share" />)
    const say = (words: string, ways: Way[], onWay: () => void) =>
      dialog.replace(() => <DialogGlydWays title={now.share!.title} words={words} ways={ways} onWay={onWay} onNo={root} />)
    const change = async (on: boolean) => {
      const done = await share(model.name, on)
      if ("trouble" in done) return say(done.trouble, [], root)
      say(done.key ? `${done.key}\n\n${done.words}` : done.words, [], root)
    }
    if (!now.share!.label) return say(now.share!.text, [], root)
    if (now.share!.door) return say(now.share!.text, [{ when: "off", label: now.share!.label }], () => void change(false))
    const asked = await share(model.name)
    if ("trouble" in asked) return say(asked.trouble, [], root)
    say(asked.words, [{ when: "on", label: asked.label ?? now.share!.label! }], () => void change(true))
  }
  const open = (now: Settings, value: string) => {
    if (value === "share") return void opened(now)
    if (value.startsWith("group ")) return dialog.replace(() => <DialogGlydSettings group={value.slice("group ".length)} />)
    if (value === "root") return dialog.replace(() => <DialogGlydSettings current={`group ${props.group}`} />)
    if (value === "model") return dialog.replace(() => <DialogModel />)
    if (value === "models")
      return dialog.replace(() => <DialogGlydModels at={where(data.location.provider.list(location.ref)?.find((item) => item.id === "glyd")?.settings, "")} back={() => <DialogGlydSettings current="models" />} />)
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
          <Show when={said()} fallback={<Spinner>Glyd is asked for its settings</Spinner>}>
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
            titlePlaceholder="Search Glyd's settings"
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
        {row.source === "default" ? `Now: ${row.shown}, the default.` : `Now: ${row.shown}. ${row.source}. The default: ${row.default}.`}
      </text>
      <Show when={row.flag}>{(flag) => <text fg={theme.text.muted}>{`For commands: ${flag()}`}</text>}</Show>
      <Show when={room()}>{(said) => <text fg={theme.text.base}>{said()}</text>}</Show>
      <Show when={props.trouble}>{(why) => <text fg={theme.text.feedback.error.base} wrapMode="word">{why()}</text>}</Show>
      <Show when={busy()}>
        <Spinner>Glyd works out whether it fits</Spinner>
      </Show>
    </box>
  )

  if (row.held) return <DialogGlydWays title={row.title} words={`${row.text}\n\nNow: ${row.shown}. ${row.held}`} ways={[]} onWay={() => {}} onNo={back} />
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
        actions={row.changed ? [{ title: "back to the default", command: "glyd.default", onTrigger: () => void change(null) }] : []}
      />
    )
  return (
    <DialogGlydWays
      title={row.title}
      body={words}
      ways={[
        ...row.choices.map((one) => ({ when: one.value, label: one.value === row.value ? `${one.label} (now)` : one.label })),
        ...(row.changed ? [{ when: DEFAULT, label: `Back to the default: ${row.default}` }] : []),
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
      ways={[{ when: "try", label: "Try them" }]}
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
          onWay={(way) => void end(way.when)}
          onNo={() => (trouble() === undefined ? void end("stop") : back())}
        />
      }
    >
      <DialogLayout header={<DialogHeader title={props.title} />}>
        <Spinner>Glyd tries the settings</Spinner>
        {said()}
        <text fg={theme.text.muted}>esc: stop, and change nothing</text>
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
