import { createResource, onMount, Show, type JSX } from "solid-js"
import { GlydMore } from "@opencode/util/glyd-more"
import { GlydName } from "@opencode/util/glyd-name"
import { useTheme } from "../context/theme"
import { DialogHeader, DialogLayout, useDialog } from "../ui/dialog"
import { DialogPrompt } from "../ui/dialog-prompt"
import { DialogSelect } from "../ui/dialog-select"
import { useToast } from "../ui/toast"
import { look, type Where } from "../util/glyd"
import { holdings, own, pin, tend, type Holding, type Own, type Trouble } from "../util/glyd-settings"
import { DialogGlydPull } from "./dialog-glyd-more"
import { DialogGlydWays } from "./dialog-glyd-ways"
import { Spinner } from "./spinner"

function Wait(props: { title: string; words: string }) {
  return (
    <DialogLayout header={<DialogHeader title={props.title} />}>
      <Spinner>{props.words}</Spinner>
    </DialogLayout>
  )
}

/**
 * The models of this computer: what each takes and whether it is in memory; one looked for by any name, and one of the person's own made. `at`: where Glyd is, for a download.
 * `back`: what is shown after it.
 */
export function DialogGlydModels(props: { at: Where | undefined; back: () => JSX.Element; current?: string }) {
  const dialog = useDialog()
  const toast = useToast()
  const theme = useTheme().surface("dialog")
  const [said] = createResource(() => holdings())
  onMount(() => dialog.setSize("large"))
  const list = () => {
    const now = said()
    return now && !("trouble" in now) ? now : undefined
  }
  const again = (current?: string) => dialog.replace(() => <DialogGlydModels at={props.at} back={props.back} current={current} />)
  const told = (title: string, done: { words: string } | Trouble) =>
    "trouble" in done ? dialog.replace(() => <DialogGlydWays title={title} words={done.trouble} ways={[]} onWay={() => {}} onNo={() => again()} />) : (toast.show({ variant: "success", message: done.words }), again())
  const state = (one: Holding) => (one.status === "loaded" ? (one.pinned ? "always loaded" : "loaded") : one.status === "loading" ? "loading" : "")

  function tended(one: Holding) {
    const title = GlydName.plain(one.id)
    const loaded = one.status === "loaded"
    const run = async (way: string) => {
      if (way === "remove") {
        const asked = await tend("remove", one.id)
        if ("trouble" in asked) return told(title, asked)
        return dialog.replace(() => (
          <DialogGlydWays
            title={title}
            words={asked.words}
            ways={[{ when: "yes", label: asked.label ?? "Remove" }]}
            onWay={async () => {
              dialog.replace(() => <Wait title={title} words="Removing" />)
              told(title, await tend("remove", one.id, true))
            }}
            onNo={() => again(one.id)}
          />
        ))
      }
      dialog.replace(() => <Wait title={title} words={way === "load" ? "Loading" : "One moment"} />)
      told(title, await (way === "pin" ? pin(one.id, !one.pinned) : tend(way as "load" | "unload", one.id)))
    }
    dialog.replace(() => (
      <DialogGlydWays
        title={title}
        words={[one.id, one.own ? `Your own, based on ${one.from}.` : `${one.size} on disk.`, state(one) && `It's ${state(one)}.`].filter(Boolean).join("\n")}
        ways={[
          loaded ? { when: "unload", label: "Unload" } : { when: "load", label: "Load" },
          { when: "pin", label: one.pinned ? "Don't always keep loaded" : "Always keep loaded" },
          { when: "remove", label: "Remove from this computer" },
        ]}
        onWay={(way) => void run(way.when)}
        onNo={() => again(one.id)}
      />
    ))
  }

  function find(typed?: string, trouble?: string) {
    const title = "Find a model by name"
    dialog.replace(() => (
      <DialogPrompt
        title={title}
        size="large"
        description={() => (
          <box>
            <text fg={theme.text.muted} wrapMode="word">
              Enter a name from Hugging Face, or the address of its page. Glyd checks whether it runs on this computer before anything is downloaded.
            </text>
            <Show when={trouble}>{(why) => <text fg={theme.text.feedback.error.base} wrapMode="word">{why()}</text>}</Show>
          </box>
        )}
        placeholder="ORG/NAME"
        value={typed ?? ""}
        onConfirm={async (name) => {
          const at = props.at
          if (!at || name.trim() === "") return again()
          dialog.replace(() => <Wait title={title} words={`Checking whether ${name.trim()} runs on this computer`} />)
          const found = await look(at, name)
          if ("trouble" in found) return find(name, found.trouble)
          dialog.replace(() => (
            <DialogGlydWays
              title={GlydName.plain(found.id)}
              words={GlydMore.about(found)}
              ways={[{ when: "yes", label: "Download" }]}
              onWay={() => dialog.replace(() => <DialogGlydPull at={{ ...at, model: found.id, bytes: found.bytes }} onHere={() => again(found.id)} />)}
              onNo={() => again()}
            />
          ))
        }}
        onCancel={() => again()}
      />
    ))
  }

  // A model of one's own: what it is over, its name, what it is told each time.
  function make(one: Partial<Own> = {}, trouble?: string) {
    const title = "Make your own"
    const models = list()?.data.filter((item) => !item.own) ?? []
    const ask = (words: string, placeholder: string, value: string, then: (text: string) => void) =>
      dialog.replace(() => (
        <DialogPrompt
          title={title}
          size="large"
          description={() => (
            <box>
              <text fg={theme.text.muted} wrapMode="word">{words}</text>
              <Show when={trouble}>{(why) => <text fg={theme.text.feedback.error.base} wrapMode="word">{why()}</text>}</Show>
            </box>
          )}
          placeholder={placeholder}
          value={value}
          onConfirm={then}
          onCancel={() => again()}
        />
      ))
    const done = async (all: Own, yes: boolean) => {
      const made = await own(all, yes)
      if ("trouble" in made) return make(all, made.trouble)
      if (made.done) return told(title, made)
      dialog.replace(() => <DialogGlydWays title={title} words={made.words} ways={[{ when: "yes", label: made.label ?? "Replace" }]} onWay={() => void done(all, true)} onNo={() => again()} />)
    }
    dialog.replace(() => (
      <DialogGlydWays
        title={title}
        words="Make your own version of a model. Which one should it be based on?"
        ways={models.map((item) => ({ when: item.id, label: `${GlydName.plain(item.id)}  ${item.id}` }))}
        onWay={(way) =>
          ask("Give it a name, with letters, numbers, and dashes. That's the name you'll pick it by.", "my-helper", one.name ?? "", (name) =>
            ask("Instructions it gets every time, before your message. Leave it empty for none.", "Answer in one short paragraph.", one.system ?? "", (system) =>
              ask("Creativity, from 0 (careful) to 2. Leave it empty for the model's default.", "0.3", one.temperature ?? "", (temperature) =>
                ask("An adapter (LoRA) trained for this model: a folder or a name on Hugging Face. Leave it empty for none.", "", one.adapter ?? "", (adapter) =>
                  void done({ name, from: way.when, system, temperature, adapter }, false),
                ),
              ),
            ),
          )
        }
        onNo={() => again()}
      />
    ))
  }

  return (
    <Show when={list()} fallback={<Wait title="Your models" words="Loading your models" />}>
      {(now) => (
        <DialogSelect
          title="Your models"
          searchInTitle
          titlePlaceholder="Search your models"
          options={[
            ...now().data.map((one) => ({
              title: GlydName.plain(one.id),
              value: one.id,
              category: `On this computer, ${now().size}`,
              searchText: one.id,
              description: one.id,
              footer: [state(one), one.own ? "your own" : one.size].filter(Boolean).join(", "),
            })),
            { title: "Find a model by name", value: " find", category: "More", searchText: "download hugging face gguf", description: undefined, footer: "" },
            { title: "Make your own", value: " make", category: "More", searchText: "variant system prompt adapter lora", description: undefined, footer: "" },
            { title: "Back", value: " back", category: "More", searchText: "", description: undefined, footer: "" },
          ]}
          focusTarget={props.current}
          onSelect={(option) => {
            if (option.value === " find") return find()
            if (option.value === " make") return make()
            if (option.value === " back") return dialog.replace(props.back)
            const one = now().data.find((item) => item.id === option.value)
            if (one) tended(one)
          }}
        />
      )}
    </Show>
  )
}
