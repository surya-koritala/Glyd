import { GlydMore } from "@opencode/util/glyd-more"
import { GlydName } from "@opencode/util/glyd-name"
import { createSignal, onCleanup, Show } from "solid-js"
import { useTheme } from "../context/theme"
import { DialogHeader, DialogLayout, useDialog } from "../ui/dialog"
import { useToast } from "../ui/toast"
import { download, size, type Chosen, type More } from "../util/glyd"
import { DialogGlydWays } from "./dialog-glyd-ways"
import { Spinner } from "./spinner"

/**
 * A model that is not on this computer: what its download is, which begins when the person says so. `onYes` is called then, and nothing is downloaded before. (It stays until what
 * follows takes its place: a window that closes itself first leaves the next one with no box to give the keys back to.)
 */
export function DialogGlydMore(props: { model: More; onYes: () => void }) {
  const dialog = useDialog()
  return (
    <DialogGlydWays
      title={`Download ${GlydName.plain(props.model.id)}?`}
      words={GlydMore.about(props.model)}
      ways={[{ when: "yes", label: "Download" }]}
      onWay={() => props.onYes()}
      onNo={() => dialog.clear()}
    />
  )
}

/** The download as it comes. `onHere` is called when the model is on this computer; closed before that, the download stops, and what came of it is kept. */
export function DialogGlydPull(props: { at: Chosen; onHere: () => void }) {
  const theme = useTheme().surface("dialog")
  const toast = useToast()
  const [come, setCome] = createSignal<readonly [here: number, all: number]>()
  const [trouble, setTrouble] = createSignal<string>()
  const closed = new AbortController()
  let over = false
  onCleanup(() => {
    closed.abort()
    const all = come()?.[1]
    if (over || !all) return
    void GlydMore.kept(props.at, all).then((bytes) => {
      if (bytes === undefined) return
      const words = bytes < 1e6 ? "Too little had come to keep, so the download starts from the beginning." : `${size(bytes)} of ${size(all)} are kept, and the download goes on from there.`
      toast.show({ variant: "info", message: `Stopped. ${words}` })
    })
  })
  void download(props.at, closed.signal, (here, all) => setCome([here, all])).then((said) => {
    if (closed.signal.aborted) return
    over = true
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
