import type { ScrollBoxRenderable } from "@opentui/core"
import { useKeyboard } from "@opentui/solid"
import { For, Show } from "solid-js"
import { useConfig } from "../config"
import { useTheme } from "../context/theme"
import { getScrollAcceleration } from "../util/scroll"
import { dialogWidth, useDialog } from "../ui/dialog"
import { useTerminalDimensions } from "../util/terminal-dimensions"

/** The rows of the dialog that are neither the words nor the lines: its title, the answers, the line on how to see all of them, what is empty between these, and the last row of the window. */
const REST = 20

/** Words, and under them the lines that they are about, whole: more of them than there is room for are scrolled through (page up and page down), for the answers have the arrows. */
export function GlydLines(props: { words: readonly string[]; lines?: readonly string[]; after?: readonly string[] }) {
  const theme = useTheme().surface("dialog")
  const config = useConfig().data
  const dimensions = useTerminalDimensions()
  const dialog = useDialog()
  let scroll: ScrollBoxRenderable | undefined
  useKeyboard((event) => {
    if (event.name === "pageup") return scroll?.scrollBy(-8)
    if (event.name === "pagedown") return scroll?.scrollBy(8)
  })
  // (the answers stay in sight whatever the lines are: what the words take is left to them)
  const wide = () => Math.max(20, Math.min(dialogWidth(dialog.size), dimensions().width - 2) - 8)
  const rows = (texts: readonly string[] = []) => texts.reduce((sum, one) => sum + Math.max(1, Math.ceil(one.length / wide())), 0)
  const room = () => Math.max(3, Math.min(20, dimensions().height - REST - rows(props.words) - rows(props.after) - props.words.length - (props.after?.length ?? 0)))
  return (
    <box gap={1}>
      <text fg={theme.text.base} wrapMode="word">
        {props.words.join("\n\n")}
      </text>
      <Show when={props.lines?.length}>
        <scrollbox ref={(element: ScrollBoxRenderable) => (scroll = element)} height={Math.min(rows(props.lines), room())} contentOptions={{ minHeight: 0 }} scrollAcceleration={getScrollAcceleration(config)}>
          <For each={props.lines}>{(line) => <text fg={theme.text.muted} wrapMode="char">{line || " "}</text>}</For>
        </scrollbox>
        <Show when={rows(props.lines) > room()}>
          <text fg={theme.text.muted}>page up and page down: see all of it</text>
        </Show>
      </Show>
      <Show when={props.after?.length}>
        <text fg={theme.text.base} wrapMode="word">
          {props.after!.join("\n\n")}
        </text>
      </Show>
    </box>
  )
}
