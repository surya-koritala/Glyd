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

/** What the model of `tiny` answers, whatever it is asked. (No word stands in it twice: each leads to the next.) */
export const ANSWER = "This is the small model on this computer."
/** A model that is on the Hub and not in the catalog: it has the agent's tool start the agent `general`, whatever it is asked. */
export const CALLER = "stand/Caller"
export const CALL = ["<tool_call>", "\n<function=subagent>\n<parameter=agent>\ngeneral\n</parameter>\n<parameter=description>\nLook here\n</parameter>\n<parameter=prompt>\nSECRET for the agent\n</parameter>\n</function>\n", "</tool_call>"]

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
  const [size, head, wide, many] = [64, 8, 64, Object.keys(vocab).length]
  const end = vocab["<|im_end|>"]!
  const config = { architectures: ["Qwen3ForCausalLM"], model_type: "qwen3", torch_dtype: "bfloat16", vocab_size: many, hidden_size: size, intermediate_size: wide, num_hidden_layers: 1, num_attention_heads: 1, num_key_value_heads: 1, head_dim: head, max_position_embeddings: 262144, rms_norm_eps: 1e-6, rope_theta: 1e6, hidden_act: "silu", attention_bias: false, tie_word_embeddings: false, eos_token_id: given.eos_token_id ?? given.text_config?.eos_token_id ?? end }
  await writeFile(path.join(folder, "config.json"), JSON.stringify(config))
  let seed = 7
  const some = (n: number, scale: number) => Array.from({ length: n }, () => ((seed = (seed * 48271) % 2147483647) / 2147483647 - 0.5) * scale)
  const embed = some(many * size, 2)
  const last = Array.from({ length: many * size }, () => 0)
  // (the prompt's last token is a new line, in the place where a model thinks)
  const chain = [vocab["\n"]!, vocab["</think>"]!, ...says.map((one) => vocab[one]!), end]
  chain.slice(1).forEach((next, i) => embed.slice(chain[i]! * size, (chain[i]! + 1) * size).forEach((value, at) => (last[next * size + at] = value)))
  const layer = (name: string) => `model.layers.0.${name}.weight`
  const tensors: [string, number[], number[]][] = [
    ["model.embed_tokens.weight", [many, size], embed],
    ["lm_head.weight", [many, size], last],
    ...["model.norm.weight", layer("input_layernorm"), layer("post_attention_layernorm")].map((one): [string, number[], number[]] => [one, [size], some(size, 0).map(() => 1)]),
    ...["q", "k", "v"].map((one): [string, number[], number[]] => [layer(`self_attn.${one}_proj`), [head, size], some(head * size, 0.1)]),
    ...["q", "k"].map((one): [string, number[], number[]] => [layer(`self_attn.${one}_norm`), [head], some(head, 0).map(() => 1)]),
    [layer("self_attn.o_proj"), [size, head], some(size * head, 0)],
    ...["gate", "up"].map((one): [string, number[], number[]] => [layer(`mlp.${one}_proj`), [wide, size], some(wide * size, 0.1)]),
    [layer("mlp.down_proj"), [size, wide], some(size * wide, 0)],
  ]
  const about: Record<string, object> = {}
  const data: Buffer[] = []
  let at = 0
  for (const [name, shape, values] of tensors) {
    // (bf16: the upper half of a number of 32 bits)
    const numbers = Buffer.from(new Float32Array(values).buffer)
    const one = Buffer.alloc(2 * values.length)
    for (let i = 0; i < values.length; i++) numbers.copy(one, 2 * i, 4 * i + 2, 4 * i + 4)
    about[name] = { dtype: "BF16", shape, data_offsets: [at, (at += one.length)] }
    data.push(one)
  }
  const text = JSON.stringify(about)
  const head8 = Buffer.alloc(8)
  const padded = Buffer.from(text.padEnd(Math.ceil(text.length / 8) * 8))
  head8.writeBigUInt64LE(BigInt(padded.length))
  await writeFile(path.join(folder, "model.safetensors"), Buffer.concat([head8, padded, ...data]))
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
  static async of(larger: string, smaller: string, caller: string) {
    const hub = new Hub({ [MODELS["larger:1b"]]: await repo(larger), [MODELS["smaller:1b"]]: await repo(smaller), [CALLER]: await repo(caller) })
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
