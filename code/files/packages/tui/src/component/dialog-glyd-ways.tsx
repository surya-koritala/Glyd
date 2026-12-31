import { TextAttributes } from "@opentui/core"
import { createSignal, For, onMount, Show } from "solid-js"
import { Keymap } from "../context/keymap"
import { useTheme } from "../context/theme"
import { DialogHeader, DialogLayout, useDialog } from "../ui/dialog"
import type { Way } from "../util/glyd-settings"

/** A question in words, with its answers below one another; the last one goes back. `no`: what that one is called, or false where another answer does the same. */
export function DialogGlydWays(props: {
  title: string
  words?: string
  body?: () => ReturnType<typeof DialogLayout>
  ways: readonly Way[]
  onWay: (way: Way) => void
  onNo: () => void
  no?: string | false
}) {
  const theme = useTheme().surface("dialog")
  const [active, setActive] = createSignal(0)
  const dialog = useDialog()
  onMount(() => dialog.setSize("large"))
  const all = () => [
    ...props.ways.map((way) => ({ label: way.label, run: () => props.onWay(way) })),
    ...(props.no === false ? [] : [{ label: props.no ?? (props.ways.length ? "Not now" : "Back"), run: props.onNo }]),
  ]
  const move = (by: number) => setActive((at) => (at + by + all().length) % all().length)
  Keymap.createLayer(() => ({
    mode: "modal",
    priority: 1,
    commands: [
      { bind: "return", title: "Choose", group: "Dialog", run: () => all()[active()]!.run() },
      { bind: "up", title: "Previous answer", group: "Dialog", run: () => move(-1) },
      { bind: "down", title: "Next answer", group: "Dialog", run: () => move(1) },
      { bind: "escape", title: "Back", group: "Dialog", run: props.onNo },
    ],
  }))
  return (
    <DialogLayout header={<DialogHeader title={props.title} onClose={props.onNo} />}>
      <box gap={1}>
        <Show when={props.body} fallback={<text fg={theme.text.base} wrapMode="word">{props.words}</text>}>
          {(body) => body()()}
        </Show>
        <box>
          <For each={all()}>
            {(one, index) => (
              <box
                paddingLeft={1}
                backgroundColor={active() === index() ? theme.background.action.primary.focused : undefined}
                onMouseOver={() => setActive(index())}
                onMouseUp={one.run}
              >
                <text
                  fg={active() === index() ? theme.text.action.primary.focused : theme.text.base}
                  attributes={active() === index() ? TextAttributes.BOLD : undefined}
                >
                  {one.label}
                </text>
              </box>
            )}
          </For>
        </box>
      </box>
    </DialogLayout>
  )
}
