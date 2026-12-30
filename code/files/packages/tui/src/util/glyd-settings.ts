// Glyd's settings as Glyd says them (`service/settings.rs` in Glyd's own code): the screen has no list, no limit and no default of its own.
import { GlydScreen, type Answer } from "@opencode/util/glyd-screen"

export type Row = {
  readonly key: string
  readonly part: string
  readonly title: string
  readonly text: string
  /** its values with their words, where it is one of a few */
  readonly choices: readonly { readonly value: string; readonly label: string }[] | null
  /** what is typed, where it is typed */
  readonly entry: string
  /** what is set, and what holds, in words */
  readonly value: string | null
  readonly shown: string
  readonly source: string
  /** why it cannot be changed here */
  readonly held: string | null
  readonly default: string
  /** it is set where this screen sets it, so there is a default to go back to */
  readonly changed: boolean
}
export type Settings = { readonly parts: readonly { readonly id: string; readonly title: string; readonly rows: readonly Row[] }[]; readonly last?: string | null; readonly try?: { readonly title: string; readonly text: string } | null }
/** How far Glyd is with trying other settings: its words, and what there is to choose once it is done. */
export type Try = { readonly running: boolean; readonly found: boolean; readonly words: readonly string[]; readonly choices: readonly Way[] }
export type Way = { readonly when: string; readonly label: string }
export type Asked = { readonly ask: boolean; readonly again: boolean; readonly words: string; readonly ways: readonly Way[] }
export type Trouble = { readonly trouble: string; readonly nearest?: string }

type Ask = (body: Readonly<Record<string, unknown>>) => Promise<Answer>

const read = <T>(answer: Answer, well: (said: any) => boolean): T | Trouble =>
  "trouble" in answer ? answer : well(answer.said) ? (answer.said as T) : { trouble: "This Glyd has no settings to show: update it with glyd update." }

/** The settings for `model`; those of all models alone where the conversation's model is not Glyd's (""). */
export const show = async (model: string, ask: Ask = GlydScreen.settings) =>
  read<Settings>(await ask({ do: "show", model }), (said) => Array.isArray(said?.parts))

/** How long a context fits, in Glyd's words; nothing where no plan says it. */
export async function fits(model: string, ask: Ask = GlydScreen.settings): Promise<string | undefined> {
  const answer = await ask({ do: "fits", model })
  const words = "said" in answer ? (answer.said as any)?.context?.words : undefined
  return typeof words === "string" ? words : undefined
}

/** What a change needs, before it is saved. `value` null: back to the default. */
export const look = async (model: string, row: Row, value: string | null, ask: Ask = GlydScreen.settings) =>
  read<Asked>(await ask({ do: "check", model, key: row.key, part: row.part, value }), (said) => Array.isArray(said?.ways) && said.ways.length > 0)

export const save = async (model: string, row: Row, value: string | null, when: string, ask: Ask = GlydScreen.settings) =>
  read<{ again: boolean; words: string }>(await ask({ do: "save", model, key: row.key, part: row.part, value, when }), (said) => typeof said?.words === "string")

/** Has Glyd try other settings for `model`, or says how far it is. */
export const trying = async (model: string, begin: boolean, ask: Ask = GlydScreen.settings) =>
  read<Try>(await ask({ do: "try", model, ...(begin && { begin }) }), (said) => Array.isArray(said?.words) && Array.isArray(said.choices))

/** Ends it: with the choice `when`, which Glyd then writes, or with none (`stop`). */
export const tried = async (model: string, when: string, ask: Ask = GlydScreen.settings) =>
  read<{ words: string | readonly string[] }>(await ask({ do: "try", model, answer: when }), (said) => said?.words !== undefined)

/** What the conversation itself asks for, which goes over the setting: the choice under /variants, sent with every message. */
export function over(row: Row, variant: string | undefined) {
  if (row.key !== "no_think" || !variant || variant === "default") return
  return `This conversation asks for "${variant}" (/variants), and that holds for it.`
}

/** A change of Glyd's settings file that the person has not answered for, in Glyd's words, with their two answers. */
export type Changed = { readonly title: string; readonly text: string; readonly lines: readonly string[]; readonly sum: string; readonly ways: readonly Way[] }

/** Whether there is such a change; nothing where there is none, or where nobody can say. */
export async function changed(ask: Ask = GlydScreen.settings): Promise<Changed | undefined> {
  const answer = await ask({ do: "file" })
  const said = "said" in answer ? (answer.said as any) : undefined
  return said?.changed === true && Array.isArray(said.lines) && Array.isArray(said.ways) ? said : undefined
}

export const answer = async (what: string, change: Changed, ask: Ask = GlydScreen.settings) =>
  read<{ words: string }>(await ask({ do: what, sum: change.sum }), (said) => typeof said?.words === "string")
