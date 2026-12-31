// A model's name in plain words: "Qwen 4 35B, high quality" for `qwen4:35b-a3b:kestrel`. The name that commands take stands beside it wherever there is room.

/** What a level is to a person who does not know the names. */
const LEVELS: Readonly<Record<string, string>> = {
  penguin: "full quality",
  kestrel: "high quality",
  linnet: "good quality",
  wren: "small",
  hummingbird: "smallest",
}
/** What `level` is to a person, at the head of a line; nothing for one that says no more than itself. */
export const quality = (level: string | undefined) => {
  const words = LEVELS[level ?? ""]
  return words && words.charAt(0).toUpperCase() + words.slice(1)
}
/** How names are written that a rule would not get right. */
const WRITTEN: Readonly<Record<string, string>> = { deepseek: "DeepSeek", glm: "GLM", nvidia: "NVIDIA", gpt: "GPT", oss: "OSS", minimax: "MiniMax", vl: "VL", lfm: "LFM", moe: "MoE", qat: "QAT" }
/** Parts of a file's or a repository's name that say nothing of which model it is: how its numbers are kept, that it chats, and the experts at work of all. */
const SILENT = /^(?:bf16|fp16|fp8|fp4|it|instruct|chat|gguf|hf|a\d+(?:\.\d+)?b|\d{4})$/i

const word = (text: string): string => {
  const small = text.toLowerCase()
  if (WRITTEN[small]) return WRITTEN[small]
  // (a size, a version, a part of one: 35b, v4, e4b)
  if (/^(?:[a-z]?\d[\d.]*[a-z]?)$/i.test(text)) return text.toUpperCase()
  // (a name with its version: qwen3.8)
  const parts = /^([a-z]+)(\d[\d.]*)$/i.exec(text)
  if (parts) return `${word(parts[1]!)} ${parts[2]}`
  return text.charAt(0).toUpperCase() + text.slice(1)
}

/** `id` in plain words, with what its level is to a person. `level`: the level it runs at, where Glyd has said it. */
export function plain(id: string, level?: string) {
  const parts = id.split("/").at(-1)!.replace(/\.gguf$/i, "").split(":")
  const named = parts.length > 1 && LEVELS[parts.at(-1)!.toLowerCase()] !== undefined ? parts.pop()!.toLowerCase() : undefined
  const words = parts.join("-").split(/[-_ ]+/).filter(Boolean)
  const tail = words.length > 1 && LEVELS[words.at(-1)!.toLowerCase()] !== undefined ? words.pop()!.toLowerCase() : undefined
  const said = words.filter((one, at) => at === 0 || !SILENT.test(one)).map(word).join(" ")
  const quality = LEVELS[level ?? named ?? tail ?? ""]
  return quality ? `${said}, ${quality}` : said
}

/** The names of `models` in plain words, by their ids. Two that would be called the same keep their own names beside it. */
export function plainly(models: readonly { readonly id: string; readonly level?: string | null }[]) {
  const names = models.map((one) => [one.id, plain(one.id, one.level ?? undefined)] as const)
  const often = Map.groupBy(names, ([, name]) => name)
  return new Map(names.map(([id, name]) => [id, often.get(name)!.length > 1 ? `${name} (${id})` : name] as const))
}

/** How much a model thinks, as it stands beside its name, where a bare "medium" reads like a size. (`thinks_label` in the page's model/mod.rs is the same.) */
export const thinks = (variant: string) => (variant === "none" ? "thinking off" : variant === "thinking" ? "thinking on" : `thinks: ${variant}`)

export * as GlydName from "./glyd-name.js"
