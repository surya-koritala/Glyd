import { TextAttributes } from "@opentui/core"
import { createResource, createSignal, For, onCleanup, onMount, Show } from "solid-js"
import { useData } from "../context/data"
import { Keymap } from "../context/keymap"
import { useLocal } from "../context/local"
import { useLocation } from "../context/location"
import { useTheme } from "../context/theme"
import { DialogHeader, DialogLayout, useDialog } from "../ui/dialog"
import { DialogPrompt } from "../ui/dialog-prompt"
import { DialogSelect } from "../ui/dialog-select"
import { useToast } from "../ui/toast"
import { where } from "../util/glyd"
import { answer, changed, fits, look, over, save, show, tried, trying, type Changed, type Row, type Settings, type Try, type Way } from "../util/glyd-settings"
import { DialogGlydLoad } from "./dialog-glyd-load"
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
      listed: () => id !== undefined && info(id) !== undefined,
      window: () => (id ? info(id)?.limit.context : undefined),
      variant: id ? local.model.variant.current() : undefined,
    }
  }
}

/** Glyd's own settings: what Glyd says there is to set, which value holds and why. A row opens what there is to say of it. `current`: the row it opens at. */
export function DialogGlydSettings(props: { current?: string; more?: boolean }) {
  const dialog = useDialog()
  const theme = useTheme().surface("dialog")
  const model = useGlydModel()()
  const [said] = createResource(() => show(model.name))
  const [more, setMore] = createSignal(props.more === true)
  // (a search finds the rows under More too)
  const [looked, setLooked] = createSignal("")
  onMount(() => dialog.setSize("large"))
  const settings = () => {
    const now = said()
    return now && !("trouble" in now) ? now : undefined
  }
  const options = (now: Settings) => [
    ...(now.try ? [{ title: now.try.title, value: "try", category: "Glyd", searchText: "best fastest speed tune try", footer: "open", detail: now.try.text }] : []),
    ...now.parts.flatMap((part) => {
      const folded = part.id === "more" && !more() && looked() === ""
      if (folded) return [{ title: "More settings", value: "more", category: part.title, footer: "closed", detail: "For several people at once, and for long conversations. Most people never need them." }]
      return part.rows.map((row) => ({
        title: row.title,
        value: `${part.id}.${row.key}`,
        category: part.title,
        searchText: row.text,
        footer: row.shown,
        description: row.source === "default" ? undefined : row.source,
        detail: row.held ?? over(row, model.variant) ?? row.text,
      }))
    }),
  ]
  const open = (now: Settings, value: string) => {
    if (value === "more") return setMore(true)
    if (value === "try" && now.try) return dialog.replace(() => <DialogGlydTryAsk model={model} title={now.try!.title} words={now.try!.text} />)
    const row = now.parts.flatMap((part) => part.rows).find((row) => `${row.part}.${row.key}` === value)
    if (row) dialog.replace(() => <DialogGlydSetting model={model} row={row} />)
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
function DialogGlydSetting(props: { model: Model; row: Row; typed?: string; trouble?: string }) {
  const dialog = useDialog()
  const toast = useToast()
  const theme = useTheme().surface("dialog")
  const row = props.row
  const [busy, setBusy] = createSignal(false)
  const [room] = createResource(() => (row.key === "context" && !row.held ? fits(props.model.name) : undefined))
  let there = true
  onCleanup(() => (there = false))
  onMount(() => dialog.setSize("large"))
  const back = () => dialog.replace(() => <DialogGlydSettings current={`${row.part}.${row.key}`} more={row.part === "more"} />)

  async function change(value: string | null) {
    if (busy()) return
    setBusy(true)
    const said = await look(props.model.name, row, value)
    if (!there) return
    if ("trouble" in said) {
      const typed = said.nearest ?? value ?? undefined
      return dialog.replace(() => <DialogGlydSetting model={props.model} row={row} typed={typed} trouble={said.trouble} />)
    }
    if (said.ask) return dialog.replace(() => <DialogGlydWays title={row.title} words={said.words} ways={said.ways} onWay={keep} onNo={back} />)
    await keep(said.ways[0]!)

    async function keep(way: Way) {
      dialog.replace(() => <DialogGlydBusy title={row.title} words="Saving" />)
      const done = await save(props.model.name, row, value, way.when)
      if ("trouble" in done) return dialog.replace(() => <DialogGlydSetting model={props.model} row={row} trouble={done.trouble} />)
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

/** A question in words, with its answers below one another; the last one goes back. */
function DialogGlydWays(props: {
  title: string
  words?: string
  body?: () => ReturnType<typeof DialogLayout>
  ways: readonly Way[]
  onWay: (way: Way) => void
  onNo: () => void
}) {
  const theme = useTheme().surface("dialog")
  const [active, setActive] = createSignal(0)
  const dialog = useDialog()
  onMount(() => dialog.setSize("large"))
  const all = () => [...props.ways.map((way) => ({ label: way.label, run: () => props.onWay(way) })), { label: props.ways.length ? "Not now" : "Back", run: props.onNo }]
  const move = (by: number) => setActive((at) => (at + by + all().length) % all().length)
  Keymap.createLayer(() => ({
    mode: "modal",
    priority: 1,
    commands: [
      { bind: "return", title: "Choose", group: "Dialog", run: () => all()[active()]!.run() },
      { bind: "up", title: "Previous answer", group: "Dialog", run: () => move(-1) },
      { bind: "down", title: "Next answer", group: "Dialog", run: () => move(1) },
      { bind: "escape", title: "Back", group: "Dialog", run: props.onNo },
    ],
  }))
  return (
    <DialogLayout header={<DialogHeader title={props.title} onClose={props.onNo} />}>
      <box gap={1}>
        <Show when={props.body} fallback={<text fg={theme.text.base} wrapMode="word">{props.words}</text>}>
          {(body) => body()()}
        </Show>
        <box>
          <For each={all()}>
            {(one, index) => (
              <box
                paddingLeft={1}
                backgroundColor={active() === index() ? theme.background.action.primary.focused : undefined}
                onMouseOver={() => setActive(index())}
                onMouseUp={one.run}
              >
                <text
                  fg={active() === index() ? theme.text.action.primary.focused : theme.text.base}
                  attributes={active() === index() ? TextAttributes.BOLD : undefined}
                >
                  {one.label}
                </text>
              </box>
            )}
          </For>
        </box>
      </box>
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
