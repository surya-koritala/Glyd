// A stand-in for the Hugging Face Hub on this computer: the files of one small model under the names of a catalog of its own, given out as slowly as asked, and a
// line that can be cut and mended. Nothing is asked of the network.
import { createHash } from "node:crypto"
import { copyFile, mkdir, readdir, readFile, stat, writeFile } from "node:fs/promises"
import { createServer, type Server } from "node:http"
import type { Socket } from "node:net"
import path from "node:path"

const COMMIT = "c".repeat(40)
/** The names in the catalog, each with its repo: the larger one takes a while to download, the smaller one answers at once. */
export const MODELS = { "larger:1b": "stand/Larger", "smaller:1b": "stand/Smaller" } as const
/** A model that is on the Hub and not in the catalog: the one that makes the edit `WRITES`. */
export const WRITER = "stand/Writer"

/** What the model of `tiny` answers, whatever it is asked. (No word stands in it twice: each leads to the next.) */
export const ANSWER = "This is the small model on this computer."
/** The file that a model of `tiny` writes as a coding agent's first edit, where it is made with `EDIT` to say: it calls the agent's tool for that, whatever it is asked. */
export const WRITES = { file: "hello.txt", text: "Hello from the small model." }
export const EDIT = ["<tool_call>", `\n<function=write>\n<parameter=path>\n${WRITES.file}\n</parameter>\n<parameter=content>\n${WRITES.text}\n</parameter>\n</function>\n`, "</tool_call>"]

/** The sizes of the model of `tiny`: its channels, a head's, and the width of its feed-forward. */
const [size, head, wide] = [64, 64, 64]
type Tensor = [name: string, shape: number[], values: number[]]

/** Its weights over the vocabulary `vocab`, in which a new line is `line`: after that comes `says`, one after the other, then the end. */
function weights(vocab: Record<string, number>, says: string[], line = vocab["\n"]!): Tensor[] {
  const many = Object.keys(vocab).length
  let seed = 7
  const some = (n: number, scale: number) => Array.from({ length: n }, () => ((seed = (seed * 48271) % 2147483647) / 2147483647 - 0.5) * scale)
  const embed = some(many * size, 2)
  const last = Array.from({ length: many * size }, () => 0)
  // (the prompt's last token is a new line, in the place where a model thinks)
  const chain = [line, vocab["</think>"]!, ...says.map((one) => vocab[one]!), vocab["<|im_end|>"]!]
  chain.slice(1).forEach((next, i) => embed.slice(chain[i]! * size, (chain[i]! + 1) * size).forEach((value, at) => (last[next * size + at] = value)))
  const layer = (name: string) => `model.layers.0.${name}.weight`
  return [
    ["model.embed_tokens.weight", [many, size], embed],
    ["lm_head.weight", [many, size], last],
    ...["model.norm.weight", layer("input_layernorm"), layer("post_attention_layernorm")].map((one): [string, number[], number[]] => [one, [size], some(size, 0).map(() => 1)]),
    ...["q", "k", "v"].map((one): [string, number[], number[]] => [layer(`self_attn.${one}_proj`), [head, size], some(head * size, 0.1)]),
    ...["q", "k"].map((one): [string, number[], number[]] => [layer(`self_attn.${one}_norm`), [head], some(head, 0).map(() => 1)]),
    [layer("self_attn.o_proj"), [size, head], some(size * head, 0)],
    ...["gate", "up"].map((one): [string, number[], number[]] => [layer(`mlp.${one}_proj`), [wide, size], some(wide * size, 0.1)]),
    [layer("mlp.down_proj"), [size, wide], some(size * wide, 0)],
  ]
}

/** Numbers as bf16: the upper half of a number of 32 bits. */
function bf16(values: number[]) {
  const numbers = Buffer.from(new Float32Array(values).buffer)
  const one = Buffer.alloc(2 * values.length)
  for (let i = 0; i < values.length; i++) numbers.copy(one, 2 * i, 4 * i + 2, 4 * i + 4)
  return one
}

/**
 * A model in `folder` that answers `ANSWER` at once on a processor, with the chat template of the one in `from`: one layer that adds nothing, and a last matrix that has after
 * each word of the answer the next one. A word is one token, known or not, as with a real model about four letters are. `says`: what it says instead, a token each.
 */
export async function tiny(folder: string, from: string, says = ANSWER.match(/ ?[A-Za-z]+|[^]/g)!) {
  await mkdir(folder, { recursive: true })
  for (const name of ["tokenizer_config.json", "generation_config.json"]) await copyFile(path.join(from, name), path.join(folder, name))
  const words = JSON.parse(await readFile(path.join(from, "tokenizer.json"), "utf8")) as { pre_tokenizer: object; model: { vocab: Record<string, number> } }
  const vocab = words.model.vocab
  for (const one of says) vocab[one] ??= Object.keys(vocab).length
  words.pre_tokenizer = { type: "Split", pattern: { Regex: " ?[A-Za-z]+|[\\s\\S]" }, behavior: "Isolated", invert: false }
  await writeFile(path.join(folder, "tokenizer.json"), JSON.stringify(words))
  const given = JSON.parse(await readFile(path.join(from, "config.json"), "utf8")) as Record<string, any>
  const many = Object.keys(vocab).length
  const end = vocab["<|im_end|>"]!
  const config = { architectures: ["Qwen3ForCausalLM"], model_type: "qwen3", torch_dtype: "bfloat16", vocab_size: many, hidden_size: size, intermediate_size: wide, num_hidden_layers: 1, num_attention_heads: 1, num_key_value_heads: 1, head_dim: head, max_position_embeddings: 262144, rms_norm_eps: 1e-6, rope_theta: 1e6, hidden_act: "silu", attention_bias: false, tie_word_embeddings: false, eos_token_id: given.eos_token_id ?? given.text_config?.eos_token_id ?? end }
  await writeFile(path.join(folder, "config.json"), JSON.stringify(config))
  const tensors = weights(vocab, says)
  const about: Record<string, object> = {}
  const data: Buffer[] = []
  let at = 0
  for (const [name, shape, values] of tensors) {
    const one = bf16(values)
    about[name] = { dtype: "BF16", shape, data_offsets: [at, (at += one.length)] }
    data.push(one)
  }
  const text = JSON.stringify(about)
  const head8 = Buffer.alloc(8)
  const padded = Buffer.from(text.padEnd(Math.ceil(text.length / 8) * 8))
  head8.writeBigUInt64LE(BigInt(padded.length))
  await writeFile(path.join(folder, "model.safetensors"), Buffer.concat([head8, padded, ...data]))
}

/** The model of `tiny` as a GGUF file, which is how Ollama, LM Studio and llama.cpp keep one. `template`: its chat template. */
export function gguf(template: string) {
  // (a byte is one token, written as GPT-2's vocabulary writes it)
  const seen = (b: number) => (b > 32 && b < 127) || (b > 160 && b !== 173)
  const others = Array.from({ length: 256 }, (_, b) => b).filter((b) => !seen(b))
  const byte = (b: number) => String.fromCharCode(seen(b) ? b : 256 + others.indexOf(b))
  const spelled = (text: string) => [...Buffer.from(text)].map(byte).join("")
  const says = ANSWER.match(/ ?[A-Za-z]+|[^]/g)!.map(spelled)
  const marks = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]
  const tokens = [...new Set([...Array.from({ length: 256 }, (_, b) => byte(b)), "he", ...says])]
  const first = tokens.length
  tokens.push(...marks)
  const vocab = Object.fromEntries(tokens.map((one, i) => [one, i]))
  const u32 = (n: number) => (at => (at.writeUInt32LE(n), at))(Buffer.alloc(4))
  const u64 = (n: number) => (at => (at.writeBigUInt64LE(BigInt(n)), at))(Buffer.alloc(8))
  const f32 = (n: number) => (at => (at.writeFloatLE(n), at))(Buffer.alloc(4))
  const text = (s: string) => Buffer.concat([u64(Buffer.byteLength(s)), Buffer.from(s)])
  const many = (kind: number, all: Buffer[]) => [9, Buffer.concat([u32(kind), u64(all.length), ...all])] as const
  const word = (s: string) => [8, text(s)] as const
  const about: [string, readonly [kind: number, value: Buffer]][] = [
    ["general.architecture", word("qwen3")],
    ["general.name", word("Small")],
    ["general.file_type", [4, u32(32)]],
    ...Object.entries({ context_length: 131_072, embedding_length: size, block_count: 1, feed_forward_length: wide, "attention.head_count": 1, "attention.head_count_kv": 1, "attention.key_length": head, "attention.value_length": head }).map(([name, n]): [string, readonly [number, Buffer]] => [`qwen3.${name}`, [4, u32(n)]]),
    ["qwen3.attention.layer_norm_rms_epsilon", [6, f32(1e-6)]],
    ["qwen3.rope.freq_base", [6, f32(1_000_000)]],
    ["tokenizer.ggml.model", word("gpt2")],
    ["tokenizer.ggml.pre", word("qwen2")],
    ["tokenizer.ggml.tokens", many(8, tokens.map(text))],
    ["tokenizer.ggml.token_type", many(5, tokens.map((_, i) => u32(i < first ? 1 : i < first + 3 ? 3 : 4)))],
    ["tokenizer.ggml.merges", many(8, [text("h e")])],
    ["tokenizer.ggml.eos_token_id", [4, u32(vocab["<|im_end|>"]!)]],
    ["tokenizer.chat_template", word(template)],
  ]
  const names: Record<string, string> = { "model.embed_tokens": "token_embd", lm_head: "output", "model.norm": "output_norm", input_layernorm: "attn_norm", post_attention_layernorm: "ffn_norm", o_proj: "attn_output", gate_proj: "ffn_gate", up_proj: "ffn_up", down_proj: "ffn_down" }
  const named = (name: string) => {
    const of = name.replace(/\.weight$/, "")
    const last = of.split(".").pop()!
    return `${names[of] ?? `blk.0.${names[last] ?? last.replace(/^(.)_proj$/, "attn_$1").replace(/^(.)_norm$/, "attn_$1_norm")}`}.weight`
  }
  const to32 = (data: Buffer) => Buffer.concat([data, Buffer.alloc((32 - (data.length % 32)) % 32)])
  const heads: Buffer[] = []
  const data: Buffer[] = []
  let at = 0
  for (const [name, shape, values] of weights(vocab, says, vocab[byte(10)]!)) {
    // (a norm is of 32 bits there, as the converters write it)
    const [kind, one] = shape.length === 1 ? [0, Buffer.from(new Float32Array(values).buffer)] : [30, bf16(values)]
    heads.push(text(named(name)), u32(shape.length), ...shape.toReversed().map(u64), u32(kind), u64(at))
    data.push(to32(one))
    at += data.at(-1)!.length
  }
  const head_ = Buffer.concat([Buffer.from("GGUF"), u32(3), u64(data.length), u64(about.length), ...about.flatMap(([name, [kind, value]]) => [text(name), u32(kind), value]), ...heads])
  return Buffer.concat([to32(head_), ...data])
}

type Repo = { files: Map<string, Buffer>; listing: object[] }

async function repo(folder: string): Promise<Repo> {
  const files = new Map<string, Buffer>()
  for (const name of (await readdir(folder)).toSorted()) {
    const at = path.join(folder, name)
    if ((await stat(at)).isFile()) files.set(name, await readFile(at))
  }
  const listing = [...files].map(([name, data]) => ({
    rfilename: name,
    size: data.length,
    blobId: createHash("sha1").update(data).digest("hex"),
    ...(name.endsWith(".safetensors") && { lfs: { sha256: createHash("sha256").update(data).digest("hex"), size: data.length } }),
  }))
  return { files, listing }
}

export class Hub {
  /** The bytes a second of the line; 0: as fast as it goes. The answers then come one after the other, so that a stop leaves pieces that are whole. */
  rate = 0
  /** What was asked: the file, and the range of it. */
  readonly asked: string[] = []
  /** The bytes of weights that went out. */
  sent = 0
  port = 0
  private server: Server | undefined
  private readonly lines = new Set<Socket>()

  private constructor(private readonly repos: Record<string, Repo>) {}

  /** With the files of these folders. */
  static async of(larger: string, smaller: string, writer: string) {
    const hub = new Hub({ [MODELS["larger:1b"]]: await repo(larger), [MODELS["smaller:1b"]]: await repo(smaller), [WRITER]: await repo(writer) })
    await hub.mend()
    return hub
  }

  /** The size of the larger model's weights. */
  get weights() {
    return this.repos[MODELS["larger:1b"]]!.files.get("model.safetensors")!.length
  }

  /** The catalog with its two models, for GLYD_MODELS. */
  async catalog(at: string) {
    const today = new Date().toISOString().slice(0, 10)
    const families = Object.entries(MODELS).map(([name, repo], i) => ({
      name: name.split(":")[0],
      models: [{ size: "1b", repo, default: true, released: today, bytes: 2_000_000_000 - i * 1_000_000_000, parameters: 1_000_000_000 - i * 500_000_000, license: "apache-2.0", gated: false, measured: null }],
    }))
    await writeFile(at, JSON.stringify({ version: 1, updated: "2099-01-01", families }))
    return at
  }

  /** The line cut: nobody answers, and what was on its way breaks off. */
  async cut() {
    const server = this.server
    this.server = undefined
    for (const line of this.lines) line.destroy()
    await new Promise<void>((done) => (server ? server.close(() => done()) : done()))
  }

  /** The line there again, at the address it had. */
  async mend() {
    const server = createServer((request, response) => void this.answer(request.url ?? "/", request.method ?? "GET", request.headers.range, response).catch(() => response.destroy()))
    server.on("connection", (line) => {
      this.lines.add(line)
      line.on("close", () => this.lines.delete(line)).on("error", () => {})
    })
    await new Promise<void>((done, wrong) => server.once("error", wrong).listen(this.port, "127.0.0.1", done))
    this.port = (server.address() as { port: number }).port
    this.server = server
  }

  private async answer(url: string, method: string, range: string | undefined, response: import("node:http").ServerResponse) {
    const at = url.split("?")[0]!
    this.asked.push(range ? `${at} ${range}` : at)
    const repo = Object.keys(this.repos).find((one) => at === `/api/models/${one}` || at.startsWith(`/api/models/${one}/revision/`) || at.startsWith(`/${one}/resolve/`))
    let body: Buffer | undefined
    const headers: Record<string, string> = {}
    if (repo && at.startsWith("/api/")) body = Buffer.from(JSON.stringify({ id: repo, sha: COMMIT, gated: false, siblings: this.repos[repo]!.listing }))
    else if (repo) {
      body = this.repos[repo]!.files.get(at.slice(`/${repo}/resolve/`.length).split("/").slice(1).join("/"))
      headers["x-repo-commit"] = COMMIT
    }
    if (!body) return void response.writeHead(404, { "content-length": 0 }).end()
    const heavy = at.endsWith(".safetensors")
    const [, first, last] = /^bytes=(\d+)-(\d*)$/.exec(range ?? "") ?? []
    if (first !== undefined) {
      const [from, to] = [Number(first), Math.min(last ? Number(last) : body.length - 1, body.length - 1)]
      headers["content-range"] = `bytes ${from}-${to}/${body.length}`
      body = body.subarray(from, to + 1)
    }
    response.writeHead(first === undefined ? 200 : 206, { ...headers, "content-length": body.length })
    if (method === "HEAD") return void response.end()
    const give = async () => {
      let due = performance.now()
      for (let from = 0; from < body.length && !response.destroyed; from += 1 << 16) {
        const piece = body.subarray(from, from + (1 << 16))
        if (heavy) this.sent += piece.length
        if (!response.write(piece)) await new Promise<void>((done) => {
          const on = () => (response.off("drain", on), response.off("close", on), done())
          response.on("drain", on).on("close", on)
        })
        if (heavy && this.rate > 0) await Bun.sleep((due += (1000 * piece.length) / this.rate) - performance.now())
      }
      response.end()
    }
    if (!heavy) return give()
    await (this.last = this.last.then(give, give))
  }

  private last: Promise<void> = Promise.resolve()
}
