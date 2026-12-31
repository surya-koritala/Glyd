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
  const state = (one: Holding) => (one.status === "loaded" ? (one.pinned ? "in memory, always" : "in memory") : one.status === "loading" ? "loading" : "")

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
            ways={[{ when: "yes", label: asked.label ?? "Remove it" }]}
            onWay={async () => {
              dialog.replace(() => <Wait title={title} words="Removing" />)
              told(title, await tend("remove", one.id, true))
            }}
            onNo={() => again(one.id)}
          />
        ))
      }
      dialog.replace(() => <Wait title={title} words={way === "load" ? "Glyd loads it into memory" : "One moment"} />)
      told(title, await (way === "pin" ? pin(one.id, !one.pinned) : tend(way as "load" | "unload", one.id)))
    }
    dialog.replace(() => (
      <DialogGlydWays
        title={title}
        words={[one.id, one.own ? `Your own, over ${one.from}.` : `${one.size} on the disk.`, state(one) && `It is ${state(one)}.`].filter(Boolean).join("\n")}
        ways={[
          loaded ? { when: "unload", label: "Take it out of memory" } : { when: "load", label: "Load it into memory" },
          { when: "pin", label: one.pinned ? "No longer keep it in memory" : "Always keep it in memory" },
          { when: "remove", label: "Remove it from this computer" },
        ]}
        onWay={(way) => void run(way.when)}
        onNo={() => again(one.id)}
      />
    ))
  }

  function find(typed?: string, trouble?: string) {
    const title = "Find a model by its name"
    dialog.replace(() => (
      <DialogPrompt
        title={title}
        size="large"
        description={() => (
          <box>
            <text fg={theme.text.muted} wrapMode="word">
              A name from Hugging Face, or the address of its page. Glyd looks whether it runs here before anything is downloaded.
            </text>
            <Show when={trouble}>{(why) => <text fg={theme.text.feedback.error.base} wrapMode="word">{why()}</text>}</Show>
          </box>
        )}
        placeholder="ORG/NAME"
        value={typed ?? ""}
        onConfirm={async (name) => {
          const at = props.at
          if (!at || name.trim() === "") return again()
          dialog.replace(() => <Wait title={title} words={`Glyd looks whether ${name.trim()} runs here`} />)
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
      dialog.replace(() => <DialogGlydWays title={title} words={made.words} ways={[{ when: "yes", label: made.label ?? "Replace it" }]} onWay={() => void done(all, true)} onNo={() => again()} />)
    }
    dialog.replace(() => (
      <DialogGlydWays
        title={title}
        words="Another model's answers in a way of your own: which model is it over?"
        ways={models.map((item) => ({ when: item.id, label: `${GlydName.plain(item.id)}  ${item.id}` }))}
        onWay={(way) =>
          ask("Its name: letters, numbers and dashes. You choose it by this name afterwards.", "my-helper", one.name ?? "", (name) =>
            ask("What it is told each time, before your own words. Empty for nothing.", "Answer in one short paragraph.", one.system ?? "", (system) =>
              ask("How freely it writes, from 0 (careful) to 2. Empty for the model's own.", "0.3", one.temperature ?? "", (temperature) =>
                ask("An adapter (LoRA) that was trained for this model: a folder or a name on Hugging Face. Empty for none.", "", one.adapter ?? "", (adapter) =>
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
    <Show when={list()} fallback={<Wait title="Your models" words="Glyd looks what is here" />}>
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
            { title: "Find a model by its name", value: " find", category: "More", searchText: "download hugging face gguf", description: undefined, footer: "" },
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
