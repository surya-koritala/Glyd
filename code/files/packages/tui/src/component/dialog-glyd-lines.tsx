import type { ScrollBoxRenderable } from "@opentui/core"
import { useKeyboard } from "@opentui/solid"
import { For, Show } from "solid-js"
import { useConfig } from "../config"
import { useTheme } from "../context/theme"
import { getScrollAcceleration } from "../util/scroll"
import { useTerminalDimensions } from "../util/terminal-dimensions"

/** Words, and under them the lines that they are about, whole: more of them than there is room for are scrolled through (page up and page down), for the answers have the arrows. */
export function GlydLines(props: { words: readonly string[]; lines?: readonly string[]; after?: readonly string[] }) {
  const theme = useTheme().surface("dialog")
  const config = useConfig().data
  const dimensions = useTerminalDimensions()
  let scroll: ScrollBoxRenderable | undefined
  useKeyboard((event) => {
    if (event.name === "pageup") return scroll?.scrollBy(-8)
    if (event.name === "pagedown") return scroll?.scrollBy(8)
  })
  const room = () => Math.max(4, Math.min(20, dimensions().height - 18))
  return (
    <box gap={1}>
      <text fg={theme.text.base} wrapMode="word">
        {props.words.join("\n\n")}
      </text>
      <Show when={props.lines?.length}>
        <scrollbox ref={(element: ScrollBoxRenderable) => (scroll = element)} maxHeight={room()} contentOptions={{ minHeight: 0 }} scrollAcceleration={getScrollAcceleration(config)}>
          <For each={props.lines}>{(line) => <text fg={theme.text.muted} wrapMode="char">{line || " "}</text>}</For>
        </scrollbox>
        <Show when={(props.lines?.length ?? 0) > room()}>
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
