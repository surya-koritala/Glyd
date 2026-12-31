import { createSignal, onCleanup, onMount, Show, type JSX } from "solid-js"
import { DialogHeader, DialogLayout, useDialog } from "../ui/dialog"
import { DialogSelect } from "../ui/dialog-select"
import { useClipboard } from "../context/clipboard"
import { useTheme } from "../context/theme"
import { useToast } from "../ui/toast"
import { mend, type Ask, type Trouble } from "../util/glyd-settings"
import { apps, change, works, type App, type Apps, type Change, type Does, type Works } from "../util/glyd-tools"
import { GlydLines } from "./dialog-glyd-lines"
import { DialogGlydWays } from "./dialog-glyd-ways"
import { Spinner } from "./spinner"

/** How often it is asked how far something is. */
const LOOK = 500

const TITLE = "Connect your apps"
const COPY = "Copy the command"

/** Copies a text that a person needs elsewhere, as Glyd Code copies any other. */
function useCopy() {
  const clipboard = useClipboard()
  const toast = useToast()
  return (text: string) => void clipboard.write(text).then(() => toast.show({ message: "Copied to clipboard", variant: "info" }), toast.error)
}

function Wait(props: { title: string; words: string; goes?: boolean }) {
  const theme = useTheme().surface("dialog")
  return (
    <DialogLayout header={<DialogHeader title={props.title} />}>
      <Spinner>{props.words}</Spinner>
      <Show when={props.goes}>
        <text fg={theme.text.muted}>esc: close this (it keeps going)</text>
      </Show>
    </DialogLayout>
  )
}

/**
 * The apps that can use this computer's models: those that are here, the connected ones on top, then those that a person sets up themselves, and folded what is not installed.
 * `model`: the one the person works with. `back`: what is shown after it.
 */
export function DialogGlydTools(props: { model: string; back: () => JSX.Element; current?: string; ask?: Ask }) {
  const dialog = useDialog()
  const [now, setNow] = createSignal<Apps>()
  const [trouble, setTrouble] = createSignal<string>()
  const [open, setOpen] = createSignal(false)
  onMount(() => dialog.setSize("large"))
  void apps(props.model, props.ask).then((said) => ("trouble" in said ? setTrouble(said.trouble) : setNow(said)))

  const again = (current?: string) => dialog.replace(() => <DialogGlydTools model={props.model} back={props.back} current={current} ask={props.ask} />)
  const state = (one: App) => (one.connected ? "Connected" : one.update ? "Needs an update" : one.does.length > 0 ? "Not connected" : "Set up yourself")
  const row = (one: App, category: string) => ({ title: one.title, value: one.name, category, searchText: `${one.title} ${one.name} ${one.what}`, footer: one.group === "missing" ? "" : state(one), detail: one.connected || one.update ? one.words : one.what })
  const options = (all: Apps) => {
    const of = (group: App["group"]) => all.tools.filter((one) => one.group === group)
    const missing = of("missing")
    return [
      ...of("here").map((one) => row(one, "On this computer")),
      ...of("other").map((one) => row(one, "Set up yourself")),
      ...(missing.length > 0
        ? [
            { title: missing.length === 1 ? "1 more app" : `${missing.length} more apps`, value: " missing", category: "Not installed", searchText: missing.map((one) => one.title).join(" "), footer: open() ? "hide" : "show", detail: missing.map((one) => one.title).join(", ") },
            ...(open() ? missing.map((one) => row(one, "Not installed")) : []),
          ]
        : []),
      { title: "Back", value: " back", category: " ", searchText: "", footer: "", detail: all.words },
    ]
  }

  const choose = (all: Apps, value: string) => {
    if (value === " back") return dialog.replace(props.back)
    if (value === " missing") return void setOpen(!open())
    const one = all.tools.find((one) => one.name === value)
    if (one) dialog.replace(() => <DialogGlydApp app={one} model={props.model} ask={props.ask} onEnd={() => again(one.name)} />)
  }

  return (
    <Show when={trouble() === undefined} fallback={<DialogGlydWays title={TITLE} words={trouble()!} ways={[]} onWay={() => {}} onNo={() => dialog.replace(props.back)} />}>
      <Show when={now()} fallback={<Wait title={TITLE} words="Looking for your apps" />}>
        {(all) => (
          <DialogSelect
            title={TITLE}
            searchInTitle
            titlePlaceholder="Search your apps"
            options={options(all())}
            focusTarget={props.current}
            preserveSelection
            onSelect={(option) => choose(all(), option.value)}
          />
        )}
      </Show>
    </Show>
  )
}

/** One app: how it stands, the command that starts it once it is connected, and its buttons, or the lines to put in where Glyd has no button for it. */
function DialogGlydApp(props: { app: App; model: string; ask?: Ask; onEnd: () => void }) {
  const dialog = useDialog()
  const copy = useCopy()
  const lines = () => (props.app.does.length === 0 ? (props.app.lines?.trimEnd() ?? "") : "")
  const here = () => dialog.replace(() => <DialogGlydApp {...props} />)
  const run = (what: Does["do"]) =>
    dialog.replace(() =>
      what === "works" ? (
        <DialogGlydWorks app={props.app} ask={props.ask} onEnd={here} />
      ) : (
        <DialogGlydChange app={props.app} what={what} model={props.model} ask={props.ask} onEnd={(done) => (done ? props.onEnd() : here())} />
      ),
    )
  const words = () =>
    [
      props.app.group === "missing" && `${props.app.title} isn't on this computer.`,
      props.app.group === "missing" && props.app.does.length > 0 ? "You can connect it now and install it later." : props.app.words,
      props.app.start && `Start it with: ${props.app.start}`,
    ].filter((one): one is string => typeof one === "string")
  return (
    <DialogGlydWays
      title={props.app.title}
      body={() => <GlydLines words={words()} lines={lines() ? lines().split("\n") : []} />}
      ways={[
        ...(props.app.start ? [{ when: "start", label: COPY }] : []),
        ...(lines() ? [{ when: "lines", label: "Copy the lines" }] : []),
        ...props.app.does.map((one) => ({ when: one.do, label: one.label })),
      ]}
      onWay={(way) => (way.when === "start" ? copy(props.app.start!) : way.when === "lines" ? copy(lines()) : run(way.when as Does["do"]))}
      onNo={props.onEnd}
      no="Back"
    />
  )
}

/**
 * Connects an app or takes that back: the lines that change in its file, the person's yes to just those, and what came of it. Where Glyd has to run in the background first, that is asked, done,
 * and gone on from: it is one way. `onEnd`: whether something is another now.
 */
function DialogGlydChange(props: { app: App; what: "connect" | "switch" | "disconnect"; model: string; ask?: Ask; onEnd: (done: boolean) => void }) {
  const [now, setNow] = createSignal<Change>()
  const [trouble, setTrouble] = createSignal<string>()
  const [wait, setWait] = createSignal("One moment")
  const copy = useCopy()
  let there = true
  onCleanup(() => (there = false))
  const take = (said: Change | Trouble) => {
    if (!there) return
    if ("trouble" in said) return void setTrouble(said.trouble)
    setNow(said)
  }
  const look = async (yes?: unknown) => {
    setNow(undefined)
    take(await change(props.what, props.app.name, props.model, yes, props.ask))
  }
  void look()
  const first = async (one: NonNullable<Change["first"]>) => {
    setNow(undefined)
    const { do: _, mend: name, yes, ...about } = one
    let said = await mend(name, about, yes, props.ask)
    while (there && !("trouble" in said) && said.running) {
      setWait(said.words[0] ?? "One moment")
      await new Promise((done) => setTimeout(done, LOOK))
      said = await mend(undefined, {}, undefined, props.ask)
    }
    if (!there) return
    setWait("One moment")
    if ("trouble" in said) return void setTrouble(said.trouble)
    // (it is asked about anew where something is another by now: from the start then)
    if (!said.done && !said.ask) return void setTrouble(said.words.join(" "))
    await look()
  }
  return (
    <Show when={trouble() === undefined} fallback={<DialogGlydWays title={props.app.title} words={trouble()!} ways={[]} onWay={() => {}} onNo={() => props.onEnd(false)} />}>
      <Show keyed when={now()} fallback={<Wait title={props.app.title} words={wait()} />}>
        {(said) => (
          <DialogGlydWays
            title={props.app.title}
            body={() => (
              <GlydLines
                words={[said.changed && "Something has changed since you were asked.", ...said.words].filter((one): one is string => typeof one === "string")}
                lines={said.change}
                after={said.done && said.start ? [`Start it with: ${said.start}`] : []}
              />
            )}
            ways={said.ask ? [{ when: "yes", label: said.label ?? "Yes" }] : said.done && said.start ? [{ when: "start", label: COPY }] : []}
            onWay={(way) => void (way.when === "start" ? copy(said.start!) : said.first ? first(said.first) : look(said.shown))}
            onNo={() => props.onEnd(said.done === true)}
            no={said.ask ? undefined : "Back"}
          />
        )}
      </Show>
    </Show>
  )
}

/** Whether an app works with the model it is connected to: the model answers, which can take a while. Closed, it goes on. */
function DialogGlydWorks(props: { app: App; ask?: Ask; onEnd: () => void }) {
  const [now, setNow] = createSignal<Works>()
  const [trouble, setTrouble] = createSignal<string>()
  let there = true
  onCleanup(() => (there = false))
  const take = (said: Works | Trouble) => {
    if (!there) return
    if ("trouble" in said) return void setTrouble(said.trouble)
    setNow(said)
    if (said.running) setTimeout(async () => there && take(await works(undefined, props.ask)), LOOK)
  }
  void works(props.app.name, props.ask).then(take)
  const over = () => trouble() ?? (now()?.running === false ? now()!.words : undefined)
  return (
    <Show when={over()} fallback={<Wait title={props.app.title} words={now()?.words ?? "One moment"} goes />}>
      {(words) => <DialogGlydWays title={props.app.title} words={words()} ways={[]} onWay={() => {}} onNo={props.onEnd} />}
    </Show>
  )
}
