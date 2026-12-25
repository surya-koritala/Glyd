import { createEffect, createSignal, on, onCleanup, Show } from "solid-js"
import { useTheme } from "../context/theme"
import { DialogHeader, DialogLayout } from "../ui/dialog"
import { load, type Where } from "../util/glyd"
import { Spinner } from "./spinner"

/**
 * A model of this computer on its way into memory: what is loading and for how long. `onReady` is called when it is there and `known` (the program has read its
 * context window); closed before that, the model from before stays. What Glyd says of a model it cannot load stays on the screen.
 */
export function DialogGlydLoad(props: { at: Where; known: boolean; onReady: () => void }) {
  const theme = useTheme().surface("dialog")
  const [seconds, setSeconds] = createSignal(0)
  const [state, setState] = createSignal<"loading" | "there" | "late">("loading")
  const [trouble, setTrouble] = createSignal<string>()
  const closed = new AbortController()
  const clock = setInterval(() => setSeconds((n) => n + 1), 1_000)
  let late: ReturnType<typeof setTimeout> | undefined
  onCleanup(() => {
    closed.abort()
    clearInterval(clock)
    clearTimeout(late)
  })
  void load(props.at, closed.signal).then((why) => {
    if (closed.signal.aborted) return
    if (why) return setTrouble(why)
    setState("there")
    late = setTimeout(() => setState("late"), 15_000)
  })
  createEffect(on([state, () => props.known], ([now, known]) => (now === "late" || (now === "there" && known)) && props.onReady()))

  return (
    <DialogLayout header={<DialogHeader title={trouble() ? "Not loaded" : "Loading"} />}>
      <Show when={trouble()} fallback={<Spinner>{`Glyd loads ${props.at.model} into memory, ${seconds()} s`}</Spinner>}>
        {(why) => (
          <box>
            <text fg={theme.text.base}>{props.at.model}</text>
            <text fg={theme.text.feedback.error.base}>{why()}</text>
          </box>
        )}
      </Show>
      <text fg={theme.text.muted}>esc: stay with the model from before</text>
    </DialogLayout>
  )
}
