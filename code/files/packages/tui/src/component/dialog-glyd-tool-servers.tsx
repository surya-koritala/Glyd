import { createSignal, onMount, Show, type JSX } from "solid-js"
import type { McpServer } from "@opencode/client"
import { useTheme } from "../context/theme"
import { DialogHeader, DialogLayout, useDialog } from "../ui/dialog"
import { DialogPrompt } from "../ui/dialog-prompt"
import { DialogSelect } from "../ui/dialog-select"
import { useToast } from "../ui/toast"
import type { Ask, Trouble } from "../util/glyd-settings"
import { called, server, servers, type Added, type ServerChange, type ToolServer } from "../util/glyd-tools"
import { GlydLines } from "./dialog-glyd-lines"
import { DialogGlydWays } from "./dialog-glyd-ways"
import { Spinner } from "./spinner"

const TITLE = "Tool servers (MCP)"

/**
 * The tool servers of Glyd Code's own settings: one more, on, off, and away again. `now`: how each stands that runs, those of a project and of an add-on among them, which are changed where they
 * were set up. `more`: what is shown for one that failed or wants a sign-in. `back`: what is shown after it.
 */
export function DialogGlydToolServers(props: { now: () => readonly McpServer[]; more: (name: string) => JSX.Element; back: () => JSX.Element; current?: string; ask?: Ask }) {
  const dialog = useDialog()
  const toast = useToast()
  const theme = useTheme().surface("dialog")
  const [list, setList] = createSignal<readonly ToolServer[]>()
  const [trouble, setTrouble] = createSignal<string>()
  onMount(() => dialog.setSize("large"))
  void servers(props.ask).then((said) => ("trouble" in said ? setTrouble(said.trouble) : setList(said.servers)))

  const again = (current?: string) => dialog.replace(() => <DialogGlydToolServers {...props} current={current} />)
  const told = (title: string, words: string, current?: string) => dialog.replace(() => <DialogGlydWays title={title} words={words} ways={[]} onWay={() => {}} onNo={() => again(current)} />)
  const status = (name: string) => props.now().find((one) => one.name === name)?.status.status
  const words = { connected: "On", pending: "Connecting", failed: "Failed", needs_auth: "Sign in", disabled: "Off" } as const
  const state = (one: ToolServer) => (one.on ? words[status(one.name) ?? "pending"] : "Off")
  const others = (mine: readonly ToolServer[]) => props.now().filter((one) => !mine.some((other) => other.name === one.name))

  // What came of a change: done, or asked about with the whole command, and gone on from with the yes to just that.
  function take(title: string, said: ServerChange | Trouble, yes: (way: { readonly shown: unknown; readonly on: boolean }) => Promise<ServerChange | Trouble>, current?: string): void {
    if ("trouble" in said) return told(title, said.trouble, current)
    if (!said.ask) {
      toast.show({ variant: "success", message: said.words.join(" ") })
      return again(current)
    }
    const given = [...(said.variables ?? []), ...(said.headers ?? [])]
    dialog.replace(() => (
      <DialogGlydWays
        title={title}
        body={() => (
          <GlydLines
            words={[said.changed ? "Something has changed since you were asked." : "", said.words[0] ?? ""].filter(Boolean)}
            lines={[said.line ?? "", ...(given.length > 0 ? [`given: ${given.join(", ")} (values hidden)`] : [])]}
            after={said.words.slice(1)}
          />
        )}
        ways={(said.ways ?? []).map((way) => ({ when: String(way.on), label: way.label }))}
        onWay={async (way) => take(title, await yes({ shown: said.shown, on: way.when === "true" }), yes, current)}
        onNo={() => again(current)}
      />
    ))
  }

  const turn = async (what: "on" | "off" | "remove", one: ToolServer) => take(one.name, await server(what, { name: one.name }, undefined, props.ask), (yes) => server(what, { name: one.name }, yes, props.ask), one.name)

  function add(one: Partial<Added> = {}, why?: string) {
    const ask = (words: string, placeholder: string, value: string, then: (text: string) => void) =>
      dialog.replace(() => (
        <DialogPrompt
          title="Add a tool server"
          size="large"
          description={() => (
            <box>
              <text fg={theme.text.muted} wrapMode="word">
                {words}
              </text>
              <Show when={why}>
                <text fg={theme.text.feedback.error.base} wrapMode="word">
                  {why}
                </text>
              </Show>
            </box>
          )}
          placeholder={placeholder}
          value={value}
          onConfirm={then}
          onCancel={() => again()}
        />
      ))
    const done = async (all: Added) => {
      const said = await server("add", all, undefined, props.ask)
      if ("trouble" in said) return add(all, said.trouble)
      take("Add a tool server", said, (yes) => server("add", all, yes, props.ask), all.name)
    }
    const name = (what: string, values?: Added["values"]) =>
      ask("Give it a short name, with letters, digits, and dashes.", "my-tools", one.name || called(what), (name) => void done({ what, name: name.trim(), ...(values && { values }) }))
    ask(
      "A tool server gives the model more tools. Enter the command that starts it, or its address. If it needs a key, put the variable in front of the command: TOKEN=abc npx ...",
      "npx -y @modelcontextprotocol/server-filesystem ~/Documents",
      one.what ?? "",
      (typed) => {
        const what = typed.trim()
        if (what === "") return again()
        if (!what.includes("://") || /\s/.test(what)) return name(what)
        ask("Does this address need a key? Enter the header it wants. Leave it empty for none, or to sign in later.", "Authorization: Bearer KEY", "", (header) => {
          const at = header.indexOf(":")
          if (header.trim() === "") return name(what)
          if (at < 1) return add({ ...one, what }, "A header has a name and a value, with a colon between them.")
          name(what, { [header.slice(0, at).trim()]: header.slice(at + 1).trim() })
        })
      },
    )
  }

  const choose = (mine: readonly ToolServer[], value: string) => {
    if (value === " back") return dialog.replace(props.back)
    if (value === " add") return add()
    const one = mine.find((one) => one.name === value)
    if (!one) return dialog.replace(() => props.more(value))
    const stands = one.on ? status(one.name) : undefined
    const given = [...one.variables, ...one.headers]
    dialog.replace(() => (
      <DialogGlydWays
        title={one.name}
        body={() => <GlydLines words={[one.on ? `It's on${stands === "failed" ? ", but it doesn't work right now" : stands === "needs_auth" ? ", and you need to sign in" : ""}.` : "It's off."]} lines={[one.line, ...(given.length > 0 ? [`given: ${given.join(", ")} (values hidden)`] : [])]} />}
        ways={[
          ...(stands === "failed" || stands === "needs_auth" ? [{ when: "more", label: stands === "failed" ? "See what went wrong" : "Sign in" }] : []),
          one.on ? { when: "off", label: "Turn off" } : { when: "on", label: "Turn on" },
          { when: "remove", label: "Remove" },
        ]}
        onWay={(way) => (way.when === "more" ? dialog.replace(() => props.more(one.name)) : void turn(way.when as "on" | "off" | "remove", one))}
        onNo={() => again(one.name)}
        no="Back"
      />
    ))
  }

  return (
    <Show when={trouble() === undefined} fallback={<DialogGlydWays title={TITLE} words={trouble()!} ways={[]} onWay={() => {}} onNo={() => dialog.replace(props.back)} />}>
      <Show
        when={list()}
        fallback={
          <DialogLayout header={<DialogHeader title={TITLE} />}>
            <Spinner>One moment</Spinner>
          </DialogLayout>
        }
      >
        {(mine) => (
          <DialogSelect
            title={TITLE}
            searchInTitle
            titlePlaceholder="Search tool servers"
            options={[
              { title: "Add a tool server", value: " add", category: "", footer: "", detail: "Gives the model more tools, from a program on this computer or a site." },
              ...mine().map((one) => ({ title: one.name, value: one.name, category: "Yours", searchText: `${one.name} ${one.line}`, footer: state(one), detail: one.line })),
              ...others(mine()).map((one) => ({ title: one.name, value: one.name, category: "From this project or an add-on", footer: words[one.status.status], detail: "It's set up in the project or by an add-on, and changed there." })),
              { title: "Back", value: " back", category: " ", footer: "", detail: undefined },
            ]}
            focusTarget={props.current}
            preserveSelection
            onSelect={(option) => choose(mine(), option.value)}
          />
        )}
      </Show>
    </Show>
  )
}
