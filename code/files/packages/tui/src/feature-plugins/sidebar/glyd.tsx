import { Plugin } from "@opencode/plugin/tui"
import { createEffect, createMemo, createSignal, on, onCleanup, Show, type Accessor } from "solid-js"
import { useTerminalDimensions } from "../../util/terminal-dimensions"
import { ask, here, memory, short, shortens, where, type Said } from "../../util/glyd"

const EVERY = 15_000

/** What Glyd says of the model that is chosen, asked again every quarter of a minute and when `again` changes; nothing for a model of another provider. */
function createGlyd(context: Plugin.Context, chosen: Accessor<{ providerID: string; id: string } | undefined>, again: Accessor<unknown>) {
  const at = createMemo(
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

  return (
    <Show when={at()}>
      {(to) => (
        <box>
          <text fg={theme.text.base}>
            <b>Model</b>
          </text>
          <text fg={theme.text.muted}>{short(to().model, level(said()))}</text>
          <Show when={level(said())}>{(name) => <text fg={theme.text.muted}>Level {name()}</text>}</Show>
          <text fg={theme.text.muted}>{here(to()) ? "On this computer" : `On ${new URL(to().base).hostname}`}</text>
          <Show when={memory(said() ?? { state: "silent" })}>{(held) => <text fg={theme.text.muted}>{held()}</text>}</Show>
          <Show when={shortens(said())}>{(words) => <text fg={theme.text.muted}>{words()}</text>}</Show>
          <Show when={said()?.state === "unloaded"}>
            <text fg={theme.text.muted}>Not in memory: the next message loads it</text>
          </Show>
          <Show when={said()?.state === "loading"}>
            <text fg={theme.text.muted}>Glyd is loading it</text>
          </Show>
          <Show when={said()?.state === "stopped"}>
            <text fg={theme.text.muted}>Its engine has stopped: the next message loads it again</text>
          </Show>
          <Show when={said()?.state === "failed"}>
            <text fg={theme.text.feedback.error.base}>Its engine has stopped: start glyd code again</text>
          </Show>
          <Show when={said()?.state === "silent"}>
            <text fg={theme.text.feedback.error.base}>Glyd does not answer</text>
          </Show>
        </box>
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
    if (answer.state === "silent") return "Glyd does not answer"
    const name = level(answer)
    return [name && `Level ${name}`, here(to) && "on this computer", memory(answer)].filter(Boolean).join(" · ")
  })
  return (
    <Show when={dimensions().width >= 100 && line()}>
      <text fg={said()?.state === "silent" ? props.context.theme.text.feedback.error.base : props.context.theme.text.muted}>
        {line()}
      </text>
    </Show>
  )
}

export default Plugin.define({
  id: "glyd.model",
  setup(context) {
    context.ui.slot({
      append: "sidebar.content",
      render: (props) => <SidebarGlyd context={context} sessionID={props.sessionID} />,
    })
    context.ui.slot({ append: "home.footer.status", render: () => <HomeGlyd context={context} /> })
  },
})
