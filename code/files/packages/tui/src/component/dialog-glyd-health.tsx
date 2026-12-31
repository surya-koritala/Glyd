import { createSignal, onCleanup, onMount, Show, type JSX } from "solid-js"
import { GlydName } from "@opencode/util/glyd-name"
import { useTheme } from "../context/theme"
import { DialogHeader, DialogLayout, useDialog } from "../ui/dialog"
import { DialogSelect } from "../ui/dialog-select"
import { useToast } from "../ui/toast"
import { health, mend, records, type Ask, type Cut, type Health, type Mend, type Records } from "../util/glyd-settings"
import { DialogGlydWays } from "./dialog-glyd-ways"
import { Spinner } from "./spinner"

/** How often it is asked how far something is. */
const LOOK = 500

const TITLE = "Health"

/** What stands in the way, in Glyd's words, and the way back. */
function Told(props: { title: string; words: string; onNo: () => void }) {
  return <DialogGlydWays title={props.title} words={props.words} ways={[]} onWay={() => {}} onNo={props.onNo} />
}

/**
 * How this computer stands: a line for all of it, what a person should look at, each with its one button, and folded under it what is fine; then a newer Glyd, start at login, and the
 * records. Glyd says all of the words. `back`: what is shown after it; `begin` false: what was found last is shown, and nothing looked for again.
 */
export function DialogGlydHealth(props: { back: () => JSX.Element; current?: string; begin?: boolean; ask?: Ask }) {
  const dialog = useDialog()
  const [now, setNow] = createSignal<Health>()
  const [trouble, setTrouble] = createSignal<string>()
  const [open, setOpen] = createSignal(false)
  let there = true
  onCleanup(() => (there = false))
  onMount(() => dialog.setSize("large"))
  const look = async (begin: boolean) => {
    const said = await health(begin, props.ask)
    if (!there) return
    if ("trouble" in said) return void setTrouble(said.trouble)
    setNow(said)
    if (said.running || said.mending) setTimeout(() => there && void look(false), LOOK)
  }
  void look(props.begin !== false)

  const again = (current: string, begin: boolean) => dialog.replace(() => <DialogGlydHealth back={props.back} current={current} begin={begin} ask={props.ask} />)
  const mended = (title: string, name: string, about: Readonly<Record<string, unknown>>, current: string) =>
    dialog.replace(() => <DialogGlydMend title={title} name={name} about={about} ask={props.ask} onEnd={(done) => again(current, done)} />)

  const options = (state: Health) => [
    { title: state.title, value: "all", category: "", footer: state.running ? "looking" : "look again", detail: state.why ?? undefined },
    ...(state.mending ? [{ title: state.mending.words, value: "mending", category: "", footer: "at work", detail: "It goes on by itself." }] : []),
    ...state.wrong.map((one) => ({
      title: one.title,
      value: `wrong ${one.id}`,
      category: "To look at",
      searchText: `${one.title} ${one.words ?? ""} ${one.detail}`,
      footer: one.label ?? "what to do",
      description: one.words ?? undefined,
      detail: one.words ?? undefined,
    })),
    ...(state.fine.length > 0
      ? [
          { title: state.fine.length === 1 ? "One thing" : `${state.fine.length} things`, value: "fine", category: "What is fine", footer: open() ? "hide" : "show", detail: undefined },
          ...(open() ? state.fine.map((name) => ({ title: name, value: `fine ${name}`, category: "What is fine", footer: "fine", detail: undefined })) : []),
        ]
      : []),
    { title: "Version", value: "update", category: "Glyd", footer: state.update.label ?? "", description: state.update.words, detail: state.update.words },
    ...(state.login ? [{ title: "Start at login", value: "login", category: "Glyd", footer: state.login.on ? "On" : "Off", detail: state.login.words }] : []),
    { title: "Records", value: "records", category: "Glyd", searchText: "Records log logs", footer: "show", detail: "The last lines of what Glyd wrote down about itself. What you wrote and what was answered is not in them." },
    { title: "Back", value: "back", category: " ", footer: "", detail: undefined },
  ]

  const choose = (state: Health, value: string) => {
    if (value === "back") return dialog.replace(props.back)
    if (value === "all") return state.running ? undefined : void look(true)
    if (value === "fine") return void setOpen(!open())
    if (value === "records") return dialog.replace(() => <DialogGlydRecords ask={props.ask} back={() => again("records", false)} />)
    if (value === "update") return state.update.mend ? mended("Version", state.update.mend, {}, value) : undefined
    if (value === "login" && state.login) return mended("Start at login", "login", { on: !state.login.on }, value)
    const one = state.wrong.find((one) => `wrong ${one.id}` === value)
    if (!one) return
    if (one.mend === "downloads") return dialog.replace(() => <DialogGlydCut title={one.title} ask={props.ask} back={(begin) => again("all", begin)} />)
    if (one.mend) return mended(one.title, one.mend, {}, "all")
    const words = [one.words, one.todo, one.detail && `For those who know: ${one.detail}`].filter(Boolean).join("\n\n")
    dialog.replace(() => <Told title={one.title} words={words} onNo={() => again(value, false)} />)
  }

  return (
    <Show when={trouble() === undefined} fallback={<Told title={TITLE} words={trouble()!} onNo={() => dialog.replace(props.back)} />}>
      <Show
        when={now()}
        fallback={
          <DialogLayout header={<DialogHeader title={TITLE} />}>
            <Spinner>Glyd looks how this computer stands</Spinner>
          </DialogLayout>
        }
      >
        {(state) => (
          <DialogSelect
            title={TITLE}
            searchInTitle
            titlePlaceholder="Search"
            options={options(state())}
            focusTarget={props.current}
            preserveSelection
            onSelect={(option) => choose(state(), option.value)}
          />
        )}
      </Show>
    </Show>
  )
}

/** One mend: what it will do and the person's yes, then how far it is, and what came of it. Closed, it goes on. `onEnd`: whether something is another now. */
function DialogGlydMend(props: { title: string; name: string; about: Readonly<Record<string, unknown>>; ask?: Ask; onEnd: (done: boolean) => void }) {
  const dialog = useDialog()
  const toast = useToast()
  const theme = useTheme().surface("dialog")
  const [now, setNow] = createSignal<Mend>()
  const [trouble, setTrouble] = createSignal<string>()
  // (asked a second time: what was shown is not so any more)
  const [other, setOther] = createSignal(false)
  let there = true
  onCleanup(() => (there = false))
  onMount(() => dialog.setSize("large"))
  const take = (said: Mend | { trouble: string }, yes: boolean) => {
    if (!there) return
    if ("trouble" in said) return void setTrouble(said.trouble)
    setOther(yes && said.ask === true)
    setNow(said)
    if (said.running) return void setTimeout(async () => there && take(await mend(undefined, {}, undefined, props.ask), false), LOOK)
    // (that Glyd Code has to be opened again is to be read, not to fly by)
    if (said.done && props.name !== "install") {
      toast.show({ variant: "success", message: said.words.join(" ") })
      props.onEnd(true)
    }
  }
  void mend(props.name, props.about, undefined, props.ask).then((said) => take(said, false))
  const yes = async (shown: unknown) => {
    setNow({ running: true, words: ["One moment"] })
    take(await mend(props.name, props.about, shown, props.ask), true)
  }
  const question = () => {
    const said = now()
    return said && !said.running ? said : undefined
  }
  return (
    <Show when={trouble() === undefined} fallback={<Told title={props.title} words={trouble()!} onNo={() => props.onEnd(false)} />}>
      <Show
        keyed
        when={question()}
        fallback={
          <DialogLayout header={<DialogHeader title={props.title} />}>
            <Spinner>{now()?.words[0] ?? "One moment"}</Spinner>
            <text fg={theme.text.muted}>esc: close this; it goes on</text>
          </DialogLayout>
        }
      >
        {(said) => (
          <DialogGlydWays
            title={props.title}
            words={[other() && "This has changed since you were asked.", ...said.words].filter(Boolean).join("\n\n")}
            ways={said.ask ? [{ when: "yes", label: said.label ?? "Yes" }] : []}
            onWay={() => void yes(said.shown)}
            onNo={() => props.onEnd(said.done === true)}
          />
        )}
      </Show>
    </Show>
  )
}

/** The downloads that were cut off, each with what it takes: gone on with, or what has come of it removed. */
function DialogGlydCut(props: { title: string; ask?: Ask; back: (begin: boolean) => void }) {
  const dialog = useDialog()
  const [list, setList] = createSignal<readonly Cut[]>()
  const [trouble, setTrouble] = createSignal<string>()
  onMount(() => dialog.setSize("large"))
  void health(false, props.ask).then((said) => ("trouble" in said ? setTrouble(said.trouble) : setList(said.downloads)))
  const here = () => dialog.replace(() => <DialogGlydCut title={props.title} ask={props.ask} back={props.back} />)
  const free = () => (list() ?? []).filter((one) => one.free)
  const run = (title: string, name: string, about: Readonly<Record<string, unknown>>) =>
    dialog.replace(() => <DialogGlydMend title={title} name={name} about={about} ask={props.ask} onEnd={(done) => (done ? props.back(true) : here())} />)
  const choose = (value: string) => {
    if (value === " back") return props.back(false)
    if (value === " all") return run(props.title, "downloads", { files: free().map((one) => one.file) })
    const one = list()?.find((one) => one.file === value)
    if (!one) return
    const title = GlydName.plain(one.model)
    dialog.replace(() => (
      <DialogGlydWays
        title={title}
        words={`${one.model}\n${one.words}`}
        ways={[...(one.resume ? [{ when: "resume", label: "Go on with the download" }] : []), ...(one.free ? [{ when: "downloads", label: "Remove what has come" }] : [])]}
        onWay={(way) => run(title, way.when, way.when === "resume" ? { file: one.file } : { files: [one.file] })}
        onNo={here}
      />
    ))
  }
  return (
    <Show when={trouble() === undefined} fallback={<Told title={props.title} words={trouble()!} onNo={() => props.back(false)} />}>
      <Show
        when={list()}
        fallback={
          <DialogLayout header={<DialogHeader title={props.title} />}>
            <Spinner>One moment</Spinner>
          </DialogLayout>
        }
      >
        {(all) => (
          <DialogSelect
            title={props.title}
            options={[
              ...all().map((one) => ({ title: GlydName.plain(one.model), value: one.file, category: "", searchText: one.model, footer: one.free ? "choose" : "left alone", detail: one.words })),
              ...(free().length > 1 ? [{ title: "Remove all of them", value: " all", category: " ", footer: "", detail: "Says first what goes, and asks." }] : []),
              { title: "Back", value: " back", category: " ", footer: "", detail: undefined },
            ]}
            onSelect={(option) => choose(option.value)}
          />
        )}
      </Show>
    </Show>
  )
}

/** The last lines of the records, the newest first; a search looks through them. */
function DialogGlydRecords(props: { ask?: Ask; back: () => void }) {
  const dialog = useDialog()
  const [said, setSaid] = createSignal<Records>()
  const [trouble, setTrouble] = createSignal<string>()
  onMount(() => dialog.setSize("xlarge"))
  void records(props.ask).then((now) => ("trouble" in now ? setTrouble(now.trouble) : setSaid(now)))
  const lines = () => said()?.files.flatMap((file) => file.lines.map((line, at) => ({ line, value: `${file.name} ${at}`, category: file.name })).reverse()) ?? []
  const out = () => said()?.files.reduce((sum, file) => sum + file.left_out, 0) ?? 0
  return (
    <Show when={trouble() === undefined && (said() === undefined || lines().length > 0)} fallback={<Told title="Records" words={trouble() ?? "Nothing is written down yet."} onNo={props.back} />}>
      <Show
        when={said()}
        fallback={
          <DialogLayout header={<DialogHeader title="Records" />}>
            <Spinner>One moment</Spinner>
          </DialogLayout>
        }
      >
        <DialogSelect
          title="Records"
          searchInTitle
          titlePlaceholder="Search the records"
          options={[
            ...lines().map((one) => ({ title: one.line, value: one.value, category: one.category, detail: one.line })),
            { title: "Back", value: " back", category: " ", detail: out() > 0 ? `${out()} lines are not shown: they may hold what somebody wrote.` : undefined },
          ]}
          onSelect={(option) => {
            const one = lines().find((one) => one.value === option.value)
            if (!one) return props.back()
            dialog.replace(() => <Told title="Records" words={one.line} onNo={() => dialog.replace(() => <DialogGlydRecords ask={props.ask} back={props.back} />)} />)
          }}
        />
      </Show>
    </Show>
  )
}
