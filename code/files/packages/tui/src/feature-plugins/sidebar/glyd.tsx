import { Plugin } from "@opencode/plugin/tui"
import { createEffect, createMemo, createSignal, on, onCleanup, Show, type Accessor } from "solid-js"
import { useTerminalDimensions } from "../../util/terminal-dimensions"
import { GlydName } from "@opencode/util/glyd-name"
import { GlydSpeed } from "@opencode/util/glyd-speed"
import { SessionTurn } from "@opencode/util/session-turn"
import { useConfig } from "../../config"
import { ask, here, memory, short, shortens, where, writing, type Said, type Where } from "../../util/glyd"

const EVERY = 15_000

/** Where the model that is chosen is asked; nothing for a model of another provider. */
function createAt(context: Plugin.Context, chosen: Accessor<{ providerID: string; id: string } | undefined>) {
  return createMemo(
    () => {
      const ref = chosen()
      if (ref?.providerID !== "glyd") return
      const provider = context.data.location.provider.list(context.location)?.find((item) => item.id === "glyd")
      const model = context.data.location.model
        .list(context.location)
        ?.find((item) => item.providerID === "glyd" && item.id === ref.id)
      return where(provider?.settings, model?.modelID ?? ref.id)
    },
    undefined,
    { equals: (a, b) => a?.base === b?.base && a?.model === b?.model && a?.key === b?.key },
  )
}

/** What Glyd says of the model that is chosen, asked again every quarter of a minute and when `again` changes; nothing for a model of another provider. */
function createGlyd(context: Plugin.Context, chosen: Accessor<{ providerID: string; id: string } | undefined>, again: Accessor<unknown>) {
  const at = createAt(context, chosen)
  const [said, setSaid] = createSignal<Said>()
  createEffect(on(at, () => setSaid(undefined)))
  createEffect(
    on([at, again], ([to]) => {
      if (!to) return
      let over = false
      const now = () => void ask(to).then((answer) => over || setSaid(answer))
      const timer = setInterval(now, EVERY)
      now()
      onCleanup(() => {
        over = true
        clearInterval(timer)
      })
    }),
  )
  return { at, said }
}

/** How fast the model writes the answer of this conversation now; nothing while it does not, or where that cannot be told. */
function createSpeed(context: Plugin.Context, at: Accessor<Where | undefined>, sessionID: Accessor<string | undefined>) {
  const [speed, setSpeed] = createSignal<number>()
  const busy = () => {
    const id = sessionID()
    return id !== undefined && context.data.session.status(id) === "running"
  }
  createEffect(
    on([at, busy], ([to, busy]) => {
      setSpeed(undefined)
      if (!to || !busy) return
      const meter = new GlydSpeed.Meter()
      let over = false
      let timer: ReturnType<typeof setTimeout>
      const look = async () => {
        const status = await writing(to)
        if (over) return
        setSpeed(meter.take(GlydSpeed.made(status), performance.now()))
        timer = setTimeout(look, 1_000)
      }
      void look()
      onCleanup(() => {
        over = true
        clearTimeout(timer)
      })
    }),
  )
  return speed
}

/** The speed of the last answer in the conversation, as the line under it says it. */
function lastSpeed(context: Plugin.Context, sessionID: string) {
  const messages = (context.data.session.message.list(sessionID) ?? []) as readonly SessionTurn.Message[]
  const last = messages.findLast((message) => message.type === "assistant" && message.time.completed !== undefined)
  return last && SessionTurn.tokensPerSecond(messages, last)
}

/** The model the next message goes to. */
function current(context: Plugin.Context) {
  const model = context.ui.model.current()
  return model && { providerID: model.providerID, id: model.modelID }
}

const level = (said: Said | undefined) => (said && "level" in said ? said.level : undefined)

export function SidebarGlyd(props: { context: Plugin.Context; sessionID: string }) {
  const theme = props.context.theme
  const session = createMemo(() => props.context.data.session.get(props.sessionID))
  const { at, said } = createGlyd(
    props.context,
    () => current(props.context) ?? session()?.model,
    () => props.context.data.session.status(props.sessionID),
  )
  const config = useConfig()
  const now = createSpeed(props.context, at, () => props.sessionID)
  const speed = createMemo(() => {
    if (!config.data.session.tps) return
    const live = now()
    if (live !== undefined) return `Writing at ${GlydSpeed.words(live)}`
    const last = lastSpeed(props.context, props.sessionID)
    return last === undefined ? undefined : `Last answer: ${GlydSpeed.words(last)}`
  })

  return (
    <Show when={at()}>
      {(to) => (
        <box>
          <text fg={theme.text.base}>
            <b>Model</b>
          </text>
          <text fg={theme.text.muted}>{short(to().model, level(said()))}</text>
          <Show when={level(said())}>{(name) => <text fg={theme.text.muted}>{GlydName.quality(name()) ? `${GlydName.quality(name())} (${name()})` : `Quality level: ${name()}`}</text>}</Show>
          <text fg={theme.text.muted}>{here(to()) ? "On this computer" : `On ${new URL(to().base).hostname}`}</text>
          <Show when={memory(said() ?? { state: "silent" })}>{(held) => <text fg={theme.text.muted}>{held()}</text>}</Show>
          <Show when={speed()}>{(words) => <text fg={theme.text.muted}>{words()}</text>}</Show>
          <Show when={shortens(said())}>{(words) => <text fg={theme.text.muted}>{words()}</text>}</Show>
          <Show when={said()?.state === "unloaded"}>
            <text fg={theme.text.muted}>Not loaded. It loads with your next message.</text>
          </Show>
          <Show when={said()?.state === "loading"}>
            <text fg={theme.text.muted}>Loading</text>
          </Show>
          <Show when={said()?.state === "stopped"}>
            <text fg={theme.text.muted}>It stopped. It loads again with your next message.</text>
          </Show>
          <Show when={said()?.state === "failed"}>
            <text fg={theme.text.feedback.error.base}>It stopped. Start glyd code again.</text>
          </Show>
          <Show when={said()?.state === "silent"}>
            <text fg={theme.text.feedback.error.base}>Glyd isn't responding</text>
          </Show>
        </box>
      )}
    </Show>
  )
}

/** The speed beside "esc interrupt", while an answer is written. */
function PromptGlydSpeed(props: { context: Plugin.Context; sessionID: string | undefined }) {
  const config = useConfig()
  const at = createAt(props.context, () => {
    const model = props.sessionID ? props.context.data.session.get(props.sessionID)?.model : undefined
    return model ? { providerID: model.providerID, id: model.id } : current(props.context)
  })
  const speed = createSpeed(props.context, at, () => props.sessionID)
  return (
    <Show when={config.data.session.tps && speed()}>
      {(value) => (
        <text fg={props.context.theme.text.muted} wrapMode="none" flexShrink={0}>
          {GlydSpeed.words(value())}
        </text>
      )}
    </Show>
  )
}

/** One line under the start screen, where there is room for it. */
function HomeGlyd(props: { context: Plugin.Context }) {
  const dimensions = useTerminalDimensions()
  const { at, said } = createGlyd(
    props.context,
    () => current(props.context),
    () => undefined,
  )
  const line = createMemo(() => {
    const [to, answer] = [at(), said()]
    if (!to || !answer) return
    if (answer.state === "silent") return "Glyd isn't responding"
    const name = level(answer)
    return [GlydName.quality(name), here(to) && "on this computer", memory(answer)].filter(Boolean).join(" · ")
  })
  return (
    <Show when={dimensions().width >= 100 && line()}>
      <text fg={said()?.state === "silent" ? props.context.theme.text.feedback.error.base : props.context.theme.text.muted}>
        {line()}
      </text>
    </Show>
  )
}

/** What `glyd code` has to tell of this start (a longer chat for a project's instructions, a saved setting that is left out): its own lines in the terminal are covered by now. */
function told() {
  const text = process.env.GLYD_CODE_SAYS
  delete process.env.GLYD_CODE_SAYS
  if (!text) return []
  try {
    const lines: unknown = JSON.parse(text)
    return Array.isArray(lines) ? lines.filter((line) => typeof line === "string") : []
  } catch {
    return []
  }
}

export default Plugin.define({
  id: "glyd.model",
  setup(context) {
    const lines = told()
    if (lines.length > 0) context.ui.toast.show({ variant: "info", message: lines.join("\n"), duration: 12_000 })
    context.ui.slot({
      append: "sidebar.content",
      render: (props) => <SidebarGlyd context={context} sessionID={props.sessionID} />,
    })
    context.ui.slot({ append: "prompt.footer.status", render: (input) => <PromptGlydSpeed context={context} sessionID={input.sessionID} /> })
    context.ui.slot({ append: "home.footer.status", render: () => <HomeGlyd context={context} /> })
  },
})
