//! Small GGUF files made here: what the reader's own tests read, and the model that glyd-engine/tests/moving_pages.rs runs the guide's commands on.

use super::*;

/// A one-layer Qwen3 of 256 channels and a context of 4,096 whose matrices are Q4_K blocks of fixed values: a file every command takes in a moment, whose
/// replies say nothing.
pub fn small_model() -> Vec<u8> {
    sized_model(1, 256, [4, 4, 64, 512, 59, 4096], TEMPLATE, &in_blocks).remove(0)
}

/// `small_model` with a context of 131,072 and heads as the releases of today have them, so that a plan for any card takes it, and with the chat template `template`.
pub fn long_model(template: &str) -> Vec<u8> {
    sized_model(1, 256, [2, 2, 128, 512, 59, 131_072], template, &in_blocks).remove(0)
}

fn in_blocks(name: &str, x: &[f32]) -> (u32, Vec<u8>) {
    match name {
        n if n.contains("norm") => (F32, x.iter().flat_map(|v| v.to_le_bytes()).collect()),
        _ => (crate::gguf_quant::Q4_K, crate::gguf_held::blocks(crate::gguf_quant::Q4_K, x.len(), &mut (name.len() as u64 * 977))),
    }
}

/// The chat template of the models made here.
pub(super) const TEMPLATE: &str = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}";

/// A GGUF file's bytes: `meta` the key-value pairs (already encoded), `tensors` (name, ne, type, data) with their data after the header.
pub(super) struct Build {
    pub(super) version: u32,
    pub(super) meta: Vec<u8>,
    pub(super) n_meta: u64,
    pub(super) infos: Vec<u8>,
    pub(super) n_tensors: u64,
    pub(super) data: Vec<u8>,
    pub(super) alignment: u64,
}

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

impl Build {
    pub(super) fn new() -> Build {
        Build { version: 3, meta: Vec::new(), n_meta: 0, infos: Vec::new(), n_tensors: 0, data: Vec::new(), alignment: 32 }
    }
    pub(super) fn kv(&mut self, key: &str, ty: u32, value: Vec<u8>) -> &mut Build {
        string(&mut self.meta, key);
        self.meta.extend(ty.to_le_bytes());
        self.meta.extend(value);
        self.n_meta += 1;
        self
    }
    pub(super) fn s(&mut self, key: &str, v: &str) -> &mut Build {
        let mut b = Vec::new();
        string(&mut b, v);
        self.kv(key, 8, b)
    }
    pub(super) fn u32(&mut self, key: &str, v: u32) -> &mut Build {
        self.kv(key, 4, v.to_le_bytes().to_vec())
    }
    pub(super) fn f32(&mut self, key: &str, v: f32) -> &mut Build {
        self.kv(key, 6, v.to_le_bytes().to_vec())
    }
    pub(super) fn strings(&mut self, key: &str, v: &[&str]) -> &mut Build {
        let mut b = 8u32.to_le_bytes().to_vec();
        b.extend((v.len() as u64).to_le_bytes());
        for s in v {
            string(&mut b, s);
        }
        self.kv(key, 9, b)
    }
    pub(super) fn ints(&mut self, key: &str, v: &[i32]) -> &mut Build {
        let mut b = 5u32.to_le_bytes().to_vec();
        b.extend((v.len() as u64).to_le_bytes());
        for x in v {
            b.extend(x.to_le_bytes());
        }
        self.kv(key, 9, b)
    }
    pub(super) fn tensor(&mut self, name: &str, ne: &[u64], ty: u32, data: &[u8]) -> &mut Build {
        while self.data.len() as u64 % self.alignment != 0 {
            self.data.push(0);
        }
        string(&mut self.infos, name);
        self.infos.extend((ne.len() as u32).to_le_bytes());
        for d in ne {
            self.infos.extend(d.to_le_bytes());
        }
        self.infos.extend(ty.to_le_bytes());
        self.infos.extend((self.data.len() as u64).to_le_bytes());
        self.data.extend(data);
        self.n_tensors += 1;
        self
    }
    pub(super) fn bytes(&self) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(self.version.to_le_bytes());
        b.extend(self.n_tensors.to_le_bytes());
        b.extend(self.n_meta.to_le_bytes());
        b.extend(&self.meta);
        b.extend(&self.infos);
        while b.len() as u64 % self.alignment != 0 {
            b.push(0);
        }
        b.extend(&self.data);
        b
    }
}

/// `tiny_model` of `[heads, key and value heads, a head's channels, the feed-forward's width, more tokens of the vocabulary, the context]`.
pub(super) fn sized_model(
    parts: usize,
    hidden: u64,
    [heads, kv, head, inter, more, context]: [u64; 6],
    template: &str,
    stored: &dyn Fn(&str, &[f32]) -> (u32, Vec<u8>),
) -> Vec<Vec<u8>> {
    let mut vocab: Vec<String> = Vec::new();
    // the printable ASCII is its own token; the rest are not used here
    for b in 0u8..=255 {
        let c = match b {
            b'!'..=b'~' => b as char,
            _ => char::from_u32(256 + b as u32).unwrap(),
        };
        vocab.push(c.to_string());
    }
    // (the merges' results)
    vocab.extend(["he", "hel"].map(String::from));
    vocab.extend((0..more).map(|i| format!("more{i}")));
    let n_plain = vocab.len();
    vocab.extend(["<|im_start|>", "<|im_end|>", "<think>"].map(String::from));
    let v: Vec<&str> = vocab.iter().map(String::as_str).collect();
    let mut types = vec![1i32; n_plain];
    types.extend([3, 3, 4]);
    let mut b = Build::new();
    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    b.s("general.architecture", "qwen3")
        .s("general.name", "Tiny")
        .u32("qwen3.context_length", context as u32)
        .u32("qwen3.embedding_length", hidden as u32)
        .u32("qwen3.block_count", 1)
        .u32("qwen3.feed_forward_length", inter as u32)
        .u32("qwen3.attention.head_count", heads as u32)
        .u32("qwen3.attention.head_count_kv", kv as u32)
        .u32("qwen3.attention.key_length", head as u32)
        .f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6)
        .f32("qwen3.rope.freq_base", 1_000_000.0)
        .s("tokenizer.ggml.model", "gpt2")
        .s("tokenizer.ggml.pre", "qwen2")
        .strings("tokenizer.ggml.tokens", &v)
        .ints("tokenizer.ggml.token_type", &types)
        .strings("tokenizer.ggml.merges", &["h e", "he l"])
        .u32("tokenizer.ggml.eos_token_id", n_plain as u32 + 1)
        .s("tokenizer.chat_template", template);
    let n = vocab.len() as u64;
    // (values that are bf16 values, as a BF16 model's weights are)
    let w = |count: usize, scale: f32| -> Vec<f32> { (0..count).map(|i| f32::from_bits(((i as f32 + 1.0) * scale).to_bits() >> 16 << 16)).collect() };
    let h = hidden as usize;
    let mut push = |name: &str, ne: Vec<u64>, x: &[f32]| {
        let (ty, bytes) = stored(name, x);
        tensors.push((name.to_string(), ne, ty, bytes));
    };
    push("token_embd.weight", vec![hidden, n], &w(h * n as usize, 0.125));
    let mut norm = vec![1.0f32; h];
    norm[..4].copy_from_slice(&[1.0, 2.0, 0.5, 4.0]);
    push("output_norm.weight", vec![hidden], &norm);
    push("blk.0.attn_norm.weight", vec![hidden], &vec![1.0; h]);
    push("blk.0.ffn_norm.weight", vec![hidden], &vec![1.0; h]);
    let (q, k, ff) = (heads * head, kv * head, inter);
    let of = |rows: u64, scale: f32| w(rows as usize * h, scale);
    push("blk.0.attn_q_norm.weight", vec![head], &vec![1.0; head as usize]);
    push("blk.0.attn_k_norm.weight", vec![head], &vec![1.0; head as usize]);
    push("blk.0.attn_q.weight", vec![hidden, q], &of(q, 0.25));
    push("blk.0.attn_k.weight", vec![hidden, k], &of(k, 0.25));
    push("blk.0.attn_v.weight", vec![hidden, k], &of(k, 0.5));
    push("blk.0.attn_output.weight", vec![q, hidden], &of(q, 0.5));
    push("blk.0.ffn_gate.weight", vec![hidden, ff], &of(ff, 0.25));
    push("blk.0.ffn_up.weight", vec![hidden, ff], &of(ff, 0.5));
    push("blk.0.ffn_down.weight", vec![ff, hidden], &of(ff, 0.125));
    let total = tensors.len();
    let mut out: Vec<Build> = (0..parts).map(|_| Build::new()).collect();
    for (i, o) in out.iter_mut().enumerate() {
        if i == 0 {
            o.meta = b.meta.clone();
            o.n_meta = b.n_meta;
        } else {
            o.s("general.architecture", "qwen3");
        }
        if parts > 1 {
            o.u32("split.no", i as u32).u32("split.count", parts as u32).u32("split.tensors.count", total as u32);
        }
    }
    for (k, (name, ne, ty, data)) in tensors.into_iter().enumerate() {
        let at = if parts == 1 { 0 } else { 1 + k % (parts - 1) };
        out[at].tensor(&name, &ne, ty, &data);
    }
    out.iter().map(Build::bytes).collect()
}
