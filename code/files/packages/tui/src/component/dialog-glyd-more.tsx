import { createSignal, onCleanup, Show } from "solid-js"
import { useTheme } from "../context/theme"
import { DialogConfirm } from "../ui/dialog-confirm"
import { DialogHeader, DialogLayout, useDialog } from "../ui/dialog"
import { pull, size, type More, type Where } from "../util/glyd"
import { Spinner } from "./spinner"

/** A model that is not on this computer: what its download is, which begins when the person says so. `onYes` is called then, and nothing is downloaded before. */
export function DialogGlydMore(props: { model: More; onYes: () => void }) {
  const dialog = useDialog()
  const license = () => (props.model.license ? `, license ${props.model.license}` : "")
  return (
    <DialogConfirm
      title={`Download ${props.model.id}?`}
      message={
        `${props.model.repo}, released ${props.model.released}${license()}. It runs ${props.model.runs}.\n` +
        `${size(props.model.bytes)} to download into ${props.model.into}, which takes about ${props.model.takes}.`
      }
      label={{ confirm: "download", cancel: "not now" }}
      // (the dialog closes itself after an answer: what follows it is opened after that)
      onConfirm={() => queueMicrotask(props.onYes)}
      onCancel={() => dialog.clear()}
    />
  )
}

/** The download as it comes. `onHere` is called when the model is on this computer; closed before that, the download stops, and what came of it is kept. */
export function DialogGlydPull(props: { at: Where; onHere: () => void }) {
  const theme = useTheme().surface("dialog")
  const [come, setCome] = createSignal<readonly [here: number, all: number]>()
  const [trouble, setTrouble] = createSignal<string>()
  const closed = new AbortController()
  onCleanup(() => closed.abort())
  void pull(props.at, closed.signal, (here, all) => setCome([here, all])).then((said) => {
    if (closed.signal.aborted) return
    if (said) return setTrouble(said.trouble)
    props.onHere()
  })
  const words = () => {
    const now = come()
    return now ? `${size(now[0])} of ${size(now[1])} (${Math.floor((100 * now[0]) / now[1])}%)` : "the list of its files"
  }

  return (
    <DialogLayout header={<DialogHeader title={trouble() ? "Not downloaded" : "Downloading"} />}>
      <Show when={trouble()} fallback={<Spinner>{`Glyd downloads ${props.at.model}: ${words()}`}</Spinner>}>
        {(why) => (
          <box>
            <text fg={theme.text.base}>{props.at.model}</text>
            <text fg={theme.text.feedback.error.base}>{why()}</text>
          </box>
        )}
      </Show>
      <text fg={theme.text.muted}>
        {trouble() ? "esc: back to the conversation" : "esc: stop; what came is kept, and the next download goes on from there"}
      </text>
    </DialogLayout>
  )
}
