import { useRenderer } from "@opentui/solid"
import { createEffect, createMemo, createSignal, onCleanup, Show } from "solid-js"
import { useClient } from "../context/client"
import { useData } from "../context/data"
import { Keymap } from "../context/keymap"
import { useTheme } from "../context/theme"
import { useToast } from "../ui/toast"
import { awaited, clock, short, SOON } from "../util/glyd-running"

/** At the foot of a conversation, the command that its agent waits for, how long it has been running, and the way to stop that command alone: the agent then goes on without it. */
export function GlydRunning(props: { sessionID: string }) {
  const theme = useTheme()
  const data = useData()
  const client = useClient()
  const toast = useToast()
  const renderer = useRenderer()
  const shortcut = Keymap.useShortcut("session.command.stop")
  const [now, setNow] = createSignal(Date.now())
  const command = createMemo(
    () => awaited(data.shell.listBySession(props.sessionID), new Set(data.job.list(props.sessionID).flatMap((job) => (job.kind === "shell" ? [job.shellID] : [])))),
    undefined,
    { equals: (a, b) => a?.id === b?.id },
  )
  createEffect(() => {
    if (!command()) return
    setNow(Date.now())
    const timer = setInterval(() => setNow(Date.now()), 1_000)
    onCleanup(() => clearInterval(timer))
  })
  const shown = createMemo(() => {
    const one = command()
    return one && now() - one.time.started >= SOON ? one : undefined
  })
  const stop = () => {
    const one = shown()
    if (one) void client.api.shell.remove({ id: one.id, location: { directory: one.location.directory } }).catch(toast.error)
  }
  Keymap.createLayer(() => ({
    enabled: () => shown() !== undefined,
    commands: [{ id: "session.command.stop", title: "Stop the running command", group: "Session", run: stop }],
  }))
  return (
    <Show when={shown()}>
      {(one) => (
        <box marginTop={1} paddingLeft={3} flexShrink={0} flexDirection="row">
          <text fg={theme.text.muted} wrapMode="none" truncate flexShrink={1} minWidth={0}>
            Running <span style={{ fg: theme.text.base }}>{short(one().command)}</span>
          </text>
          <text fg={theme.text.muted} wrapMode="none" flexShrink={0}>
            , {clock(now() - one().time.started)}
            {"   "}
          </text>
          <text
            fg={theme.text.muted}
            wrapMode="none"
            flexShrink={0}
            onMouseUp={(event) => {
              if (event.button !== 0 || renderer.getSelection()?.getSelectedText()) return
              event.stopPropagation()
              stop()
            }}
          >
            <Show when={shortcut()}>{(keys) => <span style={{ fg: theme.text.base }}>{keys()} </span>}</Show>stop it
          </text>
        </box>
      )}
    </Show>
  )
}
