//! Fills fuzz/corpus/<target>/ with seeds: files the repository already tracks (its fixtures, small real files) and a few made here. Nothing is
//! committed but this task, so the tree stays source (scripts/check_tree.sh).
//!
//!     cargo xtask fuzz-seed            # every target
//!     cargo xtask fuzz-seed gguf json  # some
//!
//! A seed already in the corpus is left as it is (a run's finds stay).
//!
//! This is fuzz/seed.py in Rust (the script through v0.35.1): the same seeds, byte for byte, under the same names.

use crate::json::Json;
use crate::{fail, Res};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const SEP: &[u8] = b"\n\0\n";
/// No seed past this: a fuzzer does better with small ones.
const SMALL: usize = 70_000;

struct Seeds {
    root: PathBuf,
    corpus: PathBuf,
}

/// JSON text written as json.dumps writes it (", " and ": ", every other character as \uXXXX).
fn dumps(text: &str) -> Vec<u8> {
    Json::parse(text).unwrap_or_else(|e| panic!("a seed's JSON: {}: {text}", e.msg)).dump(None, true).into_bytes()
}

fn cat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

/// struct.pack("<Q", len(text)) + text: GGUF's string.
fn gstr(s: &str) -> Vec<u8> {
    cat(&[&(s.len() as u64).to_le_bytes(), s.as_bytes()])
}

fn u32le(v: u32) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}

fn base64(b: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in b.chunks(3) {
        let n = (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            out.push(if i <= c.len() { A[(n >> (18 - 6 * i)) as usize & 63] as char } else { '=' });
        }
    }
    out
}

impl Seeds {
    fn put(&self, target: &str, name: &str, data: &[u8]) -> Res<()> {
        if data.len() > SMALL {
            return Ok(());
        }
        let d = self.corpus.join(target);
        std::fs::create_dir_all(&d).map_err(|e| fail(format!("{}: {e}", d.display())))?;
        let p = d.join(name);
        if !p.exists() {
            std::fs::write(&p, data).map_err(|e| fail(format!("{}: {e}", p.display())))?;
        }
        Ok(())
    }

    fn fix(&self) -> PathBuf {
        self.root.join("glyd-engine").join("tests").join("fixtures")
    }

    fn fixture(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.fix().join(name)).unwrap_or_default()
    }

    /// The fixtures whose names end so, sorted.
    fn fixtures(&self, suffix: &str) -> Vec<String> {
        let mut out: Vec<String> = std::fs::read_dir(self.fix()).map_or(Vec::new(), |d| d.filter_map(|e| e.ok()?.file_name().into_string().ok()).collect());
        out.retain(|f| f.ends_with(suffix));
        out.sort();
        out
    }

    fn tracked(&self, rel: &str) -> Vec<u8> {
        std::fs::read(self.root.join(rel)).unwrap_or_default()
    }

    // ---- JSON ---------------------------------------------------------------------------------------------------------------------------------

    fn json(&self) -> Res<()> {
        for f in self.fixtures(".json") {
            self.put("json", &f, &self.fixture(&f))?;
        }
        let nested = "[".repeat(100) + &"]".repeat(100);
        let inline = [
            concat!(r#"{"a": [1, 2.5e-3, -0, true, false, null, "x"#, "\\u00e9\\ud83d\\ude00\\n", r#""], "b": {"c": {}}}"#),
            &nested,
            r#"{"__metadata__": {"format": "pt"}, "w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}"#,
            "18446744073709551615",
            "-9223372036854775808",
            "1e999",
            r#""\ud800""#,
            "{}",
            "[]",
        ];
        for (i, t) in inline.iter().enumerate() {
            self.put("json", &format!("inline{i}"), t.as_bytes())?;
        }
        Ok(())
    }

    // ---- GGUF ---------------------------------------------------------------------------------------------------------------------------------

    fn gguf(&self) -> Res<()> {
        let small = self.tracked("tests/data/weights/small.gguf");
        self.put("gguf", "small.gguf", &small)?;
        self.put("gguf", "small-header", &small[..small.len().min(2048)])?;
        self.put("gguf", "small-cut", &small[..small.len().min(300)])?;
        self.put("gguf", "synthetic", &Self::synthetic_gguf("llama", &[], 9000))?;
        // (an architecture no row names, read from the shared keys and names: a tensor of a shared name, one aligned by its shape, one of neither)
        self.put(
            "gguf",
            "synthetic-no-row",
            &Self::synthetic_gguf(
                "qwen2",
                &[("blk.0.attn_k.weight", &[64, 32], 1, 8992), ("blk.1.query_in.weight", &[64, 64], 1, 0), ("blk.1.mystery", &[7], 0, 0)],
                13100,
            ),
        )?;
        self.put("gguf", "synthetic-no-family", &Self::synthetic_gguf("olmo9", &[("blk.0.attn_norm.weight", &[64], 0, 0)], 9000))?;
        // (a family's row with both joins of parts, read whole: A.X-K2's)
        self.put("gguf", "synthetic-axk2", &Self::axk2_gguf())?;
        // (the two families read in the converter's merged form, read whole: Ergo's gates folded, its experts MXFP4 and each turned; ERNIE 5.5's heads'
        // mix held whole, its streams' scales and its two routers each one tensor, its logits' correction in the metadata)
        self.put("gguf", "synthetic-ergo", &Self::ergo_gguf())?;
        self.put("gguf", "synthetic-ernie", &Self::ernie_gguf())?;
        // (blocks cut from released quantized files, the decoders' own test's: one seed a cut, which the target reads as blocks of every type)
        let cuts = String::from_utf8(self.tracked("glyd-engine/tests/fixtures/gguf/quantized-blocks.jsonl")).unwrap_or_default();
        for (i, line) in cuts.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            let cut = Json::parse(line).map_err(|e| fail(format!("quantized-blocks.jsonl line {}: {}", i + 1, e.msg)))?;
            let (ty, hex) = (cut.get("type").and_then(Json::str).unwrap_or("?"), cut.get("blocks").and_then(Json::str).unwrap_or(""));
            let bytes: Vec<u8> = hex.as_bytes().chunks_exact(2).filter_map(|h| u8::from_str_radix(std::str::from_utf8(h).ok()?, 16).ok()).collect();
            self.put("gguf", &format!("blocks-{i}-{ty}"), &bytes)?;
        }
        Ok(())
    }

    /// A GGUF of the architecture `arch` with the standard keys of a small model (`{arch}.*`), a vocabulary of three tokens, an embedding, a query product
    /// and the tensors `more` (name, dimensions, type, offset), its data `pad` zeros.
    fn synthetic_gguf(arch: &str, more: &[(&str, &[u64], u32, u64)], pad: usize) -> Vec<u8> {
        let s = gstr;
        let k = |key: &str| format!("{arch}.{key}");
        let (bc, cl, el, hc, hk, ff, fb) = (
            k("block_count"),
            k("context_length"),
            k("embedding_length"),
            k("attention.head_count"),
            k("attention.head_count_kv"),
            k("feed_forward_length"),
            k("rope.freq_base"),
        );
        let meta: Vec<(&str, u32, Vec<u8>)> = vec![
            ("general.architecture", 8, s(arch)),
            (&bc, 4, u32le(2)),
            (&cl, 4, u32le(2048)),
            (&el, 4, u32le(64)),
            (&hc, 4, u32le(4)),
            (&hk, 4, u32le(2)),
            (&ff, 4, u32le(128)),
            (&fb, 6, 10000.0f32.to_le_bytes().to_vec()),
            ("tokenizer.ggml.model", 8, s("gpt2")),
            ("tokenizer.ggml.tokens", 9, cat(&[&u32le(8), &3u64.to_le_bytes(), &s("a"), &s("b"), &s("<|end|>")])),
            ("tokenizer.ggml.token_type", 9, cat(&[&u32le(5), &3u64.to_le_bytes(), &1i32.to_le_bytes(), &1i32.to_le_bytes(), &3i32.to_le_bytes()])),
            ("tokenizer.ggml.merges", 9, cat(&[&u32le(8), &1u64.to_le_bytes(), &s("a b")])),
            ("tokenizer.ggml.eos_token_id", 4, u32le(2)),
            ("tokenizer.chat_template", 8, s("{{ messages[0].content }}")),
        ];
        let mut tensors: Vec<(&str, &[u64], u32, u64)> = vec![("token_embd.weight", &[64, 3], 0, 0), ("blk.0.attn_q.weight", &[64, 64], 1, 768)];
        tensors.extend(more.iter().copied());
        let mut out = cat(&[b"GGUF", &u32le(3), &(tensors.len() as u64).to_le_bytes(), &(meta.len() as u64).to_le_bytes()]);
        for (k, ty, v) in &meta {
            out.extend(gstr(k));
            out.extend(u32le(*ty));
            out.extend(v);
        }
        for (name, dims, ty, off) in tensors {
            out.extend(gstr(name));
            out.extend(u32le(dims.len() as u32));
            for d in dims {
                out.extend(d.to_le_bytes());
            }
            out.extend(u32le(ty));
            out.extend(off.to_le_bytes());
        }
        out.resize(out.len().div_ceil(32) * 32, 0);
        out.extend(vec![0u8; pad]);
        out
    }

    /// A micro A.X-K2 (`axk2`) as its maker's converter writes it, its data zeros: two layers (a dense one, one of four experts), the product of the
    /// queries and their gate as its two blocks that are not zeros, kv_b as each head's key rows turned and its value rows, the gated norms' products,
    /// YaRN with DeepSeek's mscale_all_dim; a file the reading takes whole (both joins of parts of a row, the rope scaling of DeepSeek's converter).
    fn axk2_gguf() -> Vec<u8> {
        // (hidden, heads, query latent, key-value latent, a head's widths with no rotary, of the rotary and of a value, the dense MLP's, experts and
        // theirs, the indexer's heads and their width, the gated norm's rank, the vocabulary)
        let (d, h, ql, kvl, nope, rd, v, ff, e, fe, ih, id, rank, vocab) = (32u64, 2, 8, 8, 8, 8, 8, 32, 4, 8, 2, 8, 2, 3);
        let k = |key: &str| format!("axk2.{key}");
        let f32le = |x: f32| x.to_le_bytes().to_vec();
        let meta: Vec<(String, u32, Vec<u8>)> = vec![
            ("general.architecture".into(), 8, gstr("axk2")),
            (k("block_count"), 4, u32le(2)),
            (k("context_length"), 4, u32le(64)),
            (k("embedding_length"), 4, u32le(d as u32)),
            (k("feed_forward_length"), 4, u32le(ff as u32)),
            (k("attention.head_count"), 4, u32le(h as u32)),
            (k("attention.head_count_kv"), 4, u32le(1)),
            (k("rope.scaling.type"), 8, gstr("yarn")),
            (k("rope.scaling.factor"), 6, f32le(2.0)),
            (k("rope.scaling.original_context_length"), 4, u32le(32)),
            (k("rope.scaling.yarn_beta_fast"), 6, f32le(32.0)),
            (k("rope.scaling.yarn_beta_slow"), 6, f32le(1.0)),
            (k("rope.freq_base"), 6, f32le(10000.0)),
            (k("attention.layer_norm_rms_epsilon"), 6, f32le(1e-6)),
            (k("expert_count"), 4, u32le(e as u32)),
            (k("expert_used_count"), 4, u32le(2)),
            (k("expert_gating_func"), 4, u32le(2)),
            (k("attention.key_length"), 4, u32le((kvl + rd) as u32)),
            (k("attention.value_length"), 4, u32le(kvl as u32)),
            (k("leading_dense_block_count"), 4, u32le(1)),
            (k("vocab_size"), 4, u32le(vocab as u32)),
            (k("attention.q_lora_rank"), 4, u32le(ql as u32)),
            (k("attention.kv_lora_rank"), 4, u32le(kvl as u32)),
            (k("attention.key_length_mla"), 4, u32le((nope + rd) as u32)),
            (k("attention.value_length_mla"), 4, u32le(v as u32)),
            (k("expert_feed_forward_length"), 4, u32le(fe as u32)),
            (k("expert_shared_count"), 4, u32le(1)),
            (k("expert_weights_scale"), 6, f32le(2.5)),
            (k("expert_weights_norm"), 7, vec![1]),
            (k("rope.dimension_count"), 4, u32le(rd as u32)),
            (k("rope.scaling.yarn_log_multiplier"), 6, f32le(0.1)),
            (k("nextn_predict_layers"), 4, u32le(0)),
            (k("attention.indexer.head_count"), 4, u32le(ih as u32)),
            (k("attention.indexer.key_length"), 4, u32le(id as u32)),
            (k("attention.indexer.top_k"), 4, u32le(4)),
            (k("gated_norm_rank"), 4, u32le(rank as u32)),
            ("tokenizer.ggml.model".into(), 8, gstr("gpt2")),
            ("tokenizer.ggml.pre".into(), 8, gstr("axk2")),
            ("tokenizer.ggml.tokens".into(), 9, cat(&[&u32le(8), &3u64.to_le_bytes(), &gstr("a"), &gstr("b"), &gstr("<|im_end|>")])),
            ("tokenizer.ggml.token_type".into(), 9, cat(&[&u32le(5), &3u64.to_le_bytes(), &1i32.to_le_bytes(), &1i32.to_le_bytes(), &3i32.to_le_bytes()])),
            ("tokenizer.ggml.merges".into(), 9, cat(&[&u32le(8), &1u64.to_le_bytes(), &gstr("a b")])),
            ("tokenizer.ggml.eos_token_id".into(), 4, u32le(2)),
            ("tokenizer.chat_template".into(), 8, gstr("{{ messages[0].content }}")),
        ];
        // (name, dimensions as llama.cpp writes them, the fastest first, and type: 0 F32, 30 BF16)
        let mut tensors: Vec<(String, Vec<u64>, u32)> = vec![("token_embd.weight".into(), vec![d, vocab], 30), ("output_norm.weight".into(), vec![d], 0)];
        tensors.push(("output.weight".into(), vec![d, vocab], 30));
        for l in 0..2 {
            let b = |s: &str| format!("blk.{l}.{s}");
            tensors.extend([
                (b("attn_norm.weight"), vec![d], 0),
                (b("attn_norm_gate_a.weight"), vec![d, rank], 30),
                (b("attn_norm_gate_b.weight"), vec![rank, d], 30),
                (b("attn_q_a.weight"), vec![d, ql], 30),
                (b("attn_q_a_norm.weight"), vec![ql], 0),
                (b("attn_q_b.weight"), vec![ql, h * (nope + rd)], 30),
                (b("attn_gate.weight"), vec![ql, h * v], 30),
                (b("attn_kv_a_mqa.weight"), vec![d, kvl + rd], 30),
                (b("attn_kv_a_norm.weight"), vec![kvl], 0),
                (b("attn_k_b.weight"), vec![nope, kvl, h], 30),
                (b("attn_v_b.weight"), vec![kvl, v, h], 30),
                (b("attn_output.weight"), vec![h * v, d], 30),
                (b("indexer.attn_q_b.weight"), vec![ql, ih * id], 30),
                (b("indexer.attn_k.weight"), vec![d, id], 30),
                (b("indexer.k_norm.weight"), vec![id], 0),
                (b("indexer.k_norm.bias"), vec![id], 0),
                (b("indexer.proj.weight"), vec![d, ih], 30),
                (b("ffn_norm.weight"), vec![d], 0),
            ]);
            if l == 0 {
                tensors.extend([(b("ffn_gate.weight"), vec![d, ff], 30), (b("ffn_up.weight"), vec![d, ff], 30), (b("ffn_down.weight"), vec![ff, d], 30)]);
            } else {
                tensors.extend([
                    (b("ffn_norm_gate_a.weight"), vec![d, rank], 30),
                    (b("ffn_norm_gate_b.weight"), vec![rank, d], 30),
                    (b("ffn_gate_inp.weight"), vec![d, e], 0),
                    (b("exp_probs_b.bias"), vec![e], 0),
                    (b("ffn_gate_exps.weight"), vec![d, fe, e], 30),
                    (b("ffn_up_exps.weight"), vec![d, fe, e], 30),
                    (b("ffn_down_exps.weight"), vec![fe, d, e], 30),
                    (b("ffn_gate_shexp.weight"), vec![d, fe], 30),
                    (b("ffn_up_shexp.weight"), vec![d, fe], 30),
                    (b("ffn_down_shexp.weight"), vec![fe, d], 30),
                ]);
            }
        }
        let mut out = cat(&[b"GGUF", &u32le(3), &(tensors.len() as u64).to_le_bytes(), &(meta.len() as u64).to_le_bytes()]);
        for (key, ty, val) in &meta {
            out.extend(gstr(key));
            out.extend(u32le(*ty));
            out.extend(val);
        }
        let mut at = 0u64;
        for (name, dims, ty) in &tensors {
            out.extend(gstr(name));
            out.extend(u32le(dims.len() as u32));
            for x in dims {
                out.extend(x.to_le_bytes());
            }
            out.extend(u32le(*ty));
            out.extend(at.to_le_bytes());
            at = (at + dims.iter().product::<u64>() * if *ty == 0 { 4 } else { 2 }).div_ceil(32) * 32;
        }
        out.resize(out.len().div_ceil(32) * 32, 0);
        out.extend(vec![0u8; at as usize]);
        out
    }

    /// A GGUF of `meta` (key, value type, value bytes) and `tensors` (name, dimensions as llama.cpp writes them, the fastest first, and type: 0 F32, 30 BF16,
    /// 39 MXFP4), its data zeros, each tensor's aligned to 32.
    fn gguf_of(meta: &[(String, u32, Vec<u8>)], tensors: &[(String, Vec<u64>, u32)]) -> Vec<u8> {
        let mut out = cat(&[b"GGUF", &u32le(3), &(tensors.len() as u64).to_le_bytes(), &(meta.len() as u64).to_le_bytes()]);
        for (key, ty, val) in meta {
            out.extend(gstr(key));
            out.extend(u32le(*ty));
            out.extend(val);
        }
        let mut at = 0u64;
        for (name, dims, ty) in tensors {
            out.extend(gstr(name));
            out.extend(u32le(dims.len() as u32));
            for x in dims {
                out.extend(x.to_le_bytes());
            }
            out.extend(u32le(*ty));
            out.extend(at.to_le_bytes());
            let n = dims.iter().product::<u64>();
            let bytes = match ty {
                0 => n * 4,
                39 => n / 32 * 17,
                _ => n * 2,
            };
            at = (at + bytes).div_ceil(32) * 32;
        }
        out.resize(out.len().div_ceil(32) * 32, 0);
        out.extend(vec![0u8; at as usize]);
        out
    }

    /// The tokenizer of the micro files: three tokens, byte-level BPE, a template.
    fn micro_vocab(pre: &str) -> Vec<(String, u32, Vec<u8>)> {
        vec![
            ("tokenizer.ggml.model".into(), 8, gstr("gpt2")),
            ("tokenizer.ggml.pre".into(), 8, gstr(pre)),
            ("tokenizer.ggml.tokens".into(), 9, cat(&[&u32le(8), &3u64.to_le_bytes(), &gstr("a"), &gstr("b"), &gstr("<|end|>")])),
            ("tokenizer.ggml.token_type".into(), 9, cat(&[&u32le(5), &3u64.to_le_bytes(), &1i32.to_le_bytes(), &1i32.to_le_bytes(), &3i32.to_le_bytes()])),
            ("tokenizer.ggml.merges".into(), 9, cat(&[&u32le(8), &1u64.to_le_bytes(), &gstr("a b")])),
            ("tokenizer.ggml.eos_token_id".into(), 4, u32le(2)),
            ("tokenizer.chat_template".into(), 8, gstr("{{ messages[0].content }}")),
        ]
    }

    /// A micro Ergo (`ergo`) as llama.cpp's converter writes it, its data zeros: two layers (a dense one, then one of four experts), the queries, keys
    /// and values one product, each residual gate folded (the norm after the block and the residual's factor), the router and the shared expert's
    /// products turned, the routed experts MXFP4 and each turned; the sliding window's pattern a layer.
    fn ergo_gguf() -> Vec<u8> {
        // (hidden, heads and their width, experts and theirs, the vocabulary)
        let (d, h, hd, e, fe, vocab) = (32u64, 2, 16, 4, 32, 3);
        let k = |key: &str| format!("ergo.{key}");
        let f32le = |x: f32| x.to_le_bytes().to_vec();
        let mut meta: Vec<(String, u32, Vec<u8>)> = vec![
            ("general.architecture".into(), 8, gstr("ergo")),
            (k("block_count"), 4, u32le(2)),
            (k("context_length"), 4, u32le(64)),
            (k("embedding_length"), 4, u32le(d as u32)),
            (k("feed_forward_length"), 4, u32le(64)),
            (k("attention.head_count"), 4, u32le(h as u32)),
            (k("attention.head_count_kv"), 4, u32le(1)),
            (k("rope.freq_base"), 6, f32le(1e6)),
            (k("attention.layer_norm_rms_epsilon"), 6, f32le(1e-12)),
            (k("expert_count"), 4, u32le(e as u32)),
            (k("expert_used_count"), 4, u32le(2)),
            (k("attention.key_length"), 4, u32le(hd as u32)),
            (k("attention.value_length"), 4, u32le(hd as u32)),
            (k("leading_dense_block_count"), 4, u32le(1)),
            (k("expert_feed_forward_length"), 4, u32le(fe as u32)),
            (k("expert_shared_feed_forward_length"), 4, u32le(32)),
            (k("expert_shared_count"), 4, u32le(1)),
            (k("expert_gating_func"), 4, u32le(2)),
            (k("expert_weights_norm"), 7, vec![1]),
            (k("expert_weights_scale"), 6, f32le(2.828_427)),
            (k("attention.sliding_window"), 4, u32le(8)),
            (k("attention.sliding_window_pattern"), 9, cat(&[&u32le(7), &2u64.to_le_bytes(), &[1, 0]])),
        ];
        meta.extend(Self::micro_vocab("default"));
        let mut tensors: Vec<(String, Vec<u64>, u32)> = vec![("token_embd.weight".into(), vec![d, vocab], 30), ("output_norm.weight".into(), vec![d], 0)];
        tensors.push(("output.weight".into(), vec![d, vocab], 30));
        for l in 0..2 {
            let b = |s: &str| format!("blk.{l}.{s}");
            tensors.extend([
                (b("attn_norm.weight"), vec![d], 0),
                (b("attn_qkv.weight"), vec![d, (h + 2) * hd], 30),
                (b("attn_q_norm.weight"), vec![hd], 0),
                (b("attn_k_norm.weight"), vec![hd], 0),
                (b("attn_output.weight"), vec![h * hd, d], 30),
                (b("post_attention_norm.weight"), vec![d], 0),
                (b("attn_resid_scale.weight"), vec![d], 0),
                (b("ffn_norm.weight"), vec![d], 0),
                (b("post_ffw_norm.weight"), vec![d], 0),
                (b("ffn_resid_scale.weight"), vec![d], 0),
            ]);
            if l == 0 {
                tensors.extend([(b("ffn_up.weight"), vec![d, 64], 30), (b("ffn_down.weight"), vec![64, d], 30)]);
            } else {
                tensors.extend([
                    (b("ffn_gate_inp.weight"), vec![d, e], 0),
                    (b("exp_probs_b.bias"), vec![e], 0),
                    (b("ffn_up_exps.weight"), vec![d, fe, e], 39),
                    (b("ffn_down_exps.weight"), vec![fe, d, e], 39),
                    (b("ffn_post_exp_norm.weight"), vec![d, e], 0),
                    (b("ffn_up_shexp.weight"), vec![d, 32], 30),
                    (b("ffn_down_shexp.weight"), vec![32, d], 30),
                    (b("ffn_post_shexp_norm.weight"), vec![d], 0),
                ]);
            }
        }
        Self::gguf_of(&meta, &tensors)
    }

    /// A micro ERNIE 5.5 (`ernie5_5`) as llama.cpp's converter writes it, its data zeros: a compressed layer (its compressor, sinks, the grouped output
    /// in two, a dense MLP) and a latent one (kv_b in two, its indexer, experts in a latent with two routers stacked and a scale an expert), each on four
    /// residual streams whose three scales are one tensor, each heads' mix held whole; the logits' correction in the metadata; a latent layer's compress
    /// ratio written 0.
    fn ernie_gguf() -> Vec<u8> {
        // (hidden, heads, the compressed head, the rotary, the query latent, the output groups and their rank, the latent attention's widths, the indexer's,
        // the streams, experts and theirs, the experts' latent, the vocabulary)
        let (d, h, hd, rd, ql, og, ol, nope, v, kvl, ih, id, hc, e, fe, lat, vocab) = (32u64, 4, 16, 8, 16, 2, 8, 8, 8, 16, 2, 8, 2, 4, 8, 16, 3);
        let k = |key: &str| format!("ernie5_5.{key}");
        let f32le = |x: f32| x.to_le_bytes().to_vec();
        let mut meta: Vec<(String, u32, Vec<u8>)> = vec![
            ("general.architecture".into(), 8, gstr("ernie5_5")),
            (k("block_count"), 4, u32le(2)),
            (k("context_length"), 4, u32le(4096)),
            (k("embedding_length"), 4, u32le(d as u32)),
            (k("feed_forward_length"), 4, u32le(32)),
            (k("attention.head_count"), 4, u32le(h as u32)),
            (k("attention.head_count_kv"), 4, u32le(1)),
            (k("rope.scaling.type"), 8, gstr("yarn")),
            (k("rope.scaling.factor"), 6, f32le(16.0)),
            (k("rope.scaling.original_context_length"), 4, u32le(256)),
            (k("rope.scaling.yarn_beta_fast"), 6, f32le(32.0)),
            (k("rope.scaling.yarn_beta_slow"), 6, f32le(1.0)),
            (k("rope.freq_base"), 6, f32le(8e6)),
            (k("attention.layer_norm_rms_epsilon"), 6, f32le(1e-6)),
            (k("expert_count"), 4, u32le(e as u32)),
            (k("expert_used_count"), 4, u32le(2)),
            (k("expert_group_count"), 4, u32le(1)),
            (k("expert_group_used_count"), 4, u32le(1)),
            (k("expert_gating_func"), 4, u32le(2)),
            (k("attention.key_length"), 4, u32le((kvl + rd) as u32)),
            (k("attention.value_length"), 4, u32le(hd as u32)),
            (k("rope.dimension_count"), 4, u32le(rd as u32)),
            (k("attention.kv_lora_rank"), 4, u32le(kvl as u32)),
            (k("attention.key_length_mla"), 4, u32le((nope + rd) as u32)),
            (k("attention.value_length_mla"), 4, u32le(v as u32)),
            (k("attention.q_lora_rank"), 4, u32le(ql as u32)),
            (k("attention.sliding_window"), 4, u32le(8)),
            (k("attention.output_group_count"), 4, u32le(og as u32)),
            (k("attention.output_lora_rank"), 4, u32le(ol as u32)),
            (k("attention.compress_ratios"), 9, cat(&[&u32le(5), &2u64.to_le_bytes(), &128i32.to_le_bytes(), &0i32.to_le_bytes()])),
            (k("attention.compress_rope_freq_base"), 6, f32le(160_000.0)),
            (k("attention.indexer.head_count"), 4, u32le(ih as u32)),
            (k("attention.indexer.key_length"), 4, u32le(id as u32)),
            (k("attention.indexer.top_k"), 4, u32le(32)),
            (k("hyper_connection.count"), 4, u32le(hc as u32)),
            (k("hyper_connection.sinkhorn_iterations"), 4, u32le(2)),
            (k("hyper_connection.epsilon"), 6, f32le(1e-6)),
            (k("leading_dense_block_count"), 4, u32le(1)),
            (k("expert_feed_forward_length"), 4, u32le(fe as u32)),
            (k("expert_shared_count"), 4, u32le(1)),
            (k("expert_weights_norm"), 7, vec![1]),
            (k("expert_latent_length"), 4, u32le(lat as u32)),
            (k("activation.situ_beta"), 6, f32le(4.0)),
            (k("activation.situ_linear_beta"), 6, f32le(25.0)),
            (
                k("logit_multimax"),
                9,
                cat(&[
                    &u32le(6),
                    &8u64.to_le_bytes(),
                    &[15.625f32, 15.9375, 8.75, 0.367_187_5, -0.133_789, 0.279_297, -0.097_656, -0.030_151]
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect::<Vec<u8>>(),
                ]),
            ),
        ];
        meta.extend(Self::micro_vocab("ernie5"));
        let mut tensors: Vec<(String, Vec<u64>, u32)> = vec![
            ("token_embd.weight".into(), vec![d, vocab], 30),
            ("output.weight".into(), vec![d, vocab], 30),
            ("output_norm.weight".into(), vec![d], 0),
            ("output_hc_base.weight".into(), vec![hc], 0),
            ("output_hc_fn.weight".into(), vec![hc * d, hc], 0),
            ("output_hc_scale.weight".into(), vec![1], 0),
        ];
        let mix = (2 + hc) * hc;
        for l in 0..2 {
            let b = |s: &str| format!("blk.{l}.{s}");
            for x in ["attn", "ffn"] {
                tensors.extend([
                    (b(&format!("hc_{x}_fn.weight")), vec![hc * d, mix], 0),
                    (b(&format!("hc_{x}_base.weight")), vec![mix], 0),
                    (b(&format!("hc_{x}_scale.weight")), vec![3], 0),
                ]);
            }
            tensors.extend([(b("attn_norm.weight"), vec![d], 0), (b("ffn_norm.weight"), vec![d], 0), (b("attn_q_a.weight"), vec![d, ql], 30)]);
            tensors.push((b("attn_q_a_norm.weight"), vec![ql], 0));
            if l == 0 {
                tensors.extend([
                    (b("attn_q_b.weight"), vec![ql, h * hd], 30),
                    (b("attn_kv.weight"), vec![d, hd], 30),
                    (b("attn_kv_a_norm.weight"), vec![hd], 0),
                    (b("attn_output_a.weight"), vec![h * hd / og, og * ol], 30),
                    (b("attn_output_b.weight"), vec![og * ol, d], 30),
                    (b("attn_gate.weight"), vec![ql, og * ol], 30),
                    (b("attn_sinks.weight"), vec![h], 0),
                    (b("attn_vha.weight"), vec![h, h], 0),
                    (b("attn_compressor_ape.weight"), vec![hd, 128], 0),
                    (b("attn_compressor_gate.weight"), vec![d, hd], 30),
                    (b("attn_compressor_kv.weight"), vec![d, hd], 30),
                    (b("attn_compressor_norm.weight"), vec![hd], 0),
                    (b("ffn_gate.weight"), vec![d, 32], 30),
                    (b("ffn_up.weight"), vec![d, 32], 30),
                    (b("ffn_down.weight"), vec![32, d], 30),
                ]);
            } else {
                tensors.extend([
                    (b("attn_q_b.weight"), vec![ql, h * (nope + rd)], 30),
                    (b("attn_kv_a_mqa.weight"), vec![d, kvl + rd], 30),
                    (b("attn_kv_a_norm.weight"), vec![kvl], 0),
                    (b("attn_k_b.weight"), vec![nope, kvl, h], 30),
                    (b("attn_v_b.weight"), vec![kvl, v, h], 30),
                    (b("attn_output.weight"), vec![h * v, d], 30),
                    (b("attn_gate.weight"), vec![ql, h * v], 30),
                    (b("attn_sinks.weight"), vec![h], 0),
                    (b("attn_vha.weight"), vec![h, h], 0),
                    (b("indexer.attn_q_b.weight"), vec![ql, ih * id], 30),
                    (b("indexer.attn_k.weight"), vec![d, id], 30),
                    (b("indexer.k_norm.weight"), vec![id], 0),
                    (b("indexer.k_norm.bias"), vec![id], 0),
                    (b("indexer.proj.weight"), vec![d, ih], 30),
                    (b("ffn_gate_inp.weight"), vec![d, 2 * e], 0),
                    (b("exp_probs_b.bias"), vec![e], 0),
                    (b("exp_scale.weight"), vec![e], 0),
                    (b("ffn_routed_down.weight"), vec![d, lat], 30),
                    (b("ffn_routed_up.weight"), vec![lat, d], 30),
                    (b("ffn_routed_norm.weight"), vec![lat], 0),
                    (b("ffn_gate_shexp.weight"), vec![d, fe], 30),
                    (b("ffn_up_shexp.weight"), vec![d, fe], 30),
                    (b("ffn_down_shexp.weight"), vec![fe, d], 30),
                    (b("ffn_gate_exps.weight"), vec![lat, fe, e], 30),
                    (b("ffn_up_exps.weight"), vec![lat, fe, e], 30),
                    (b("ffn_down_exps.weight"), vec![fe, lat, e], 30),
                ]);
            }
        }
        Self::gguf_of(&meta, &tensors)
    }

    // ---- safetensors --------------------------------------------------------------------------------------------------------------------------

    fn st_file(header: &Json, data: &[u8]) -> Vec<u8> {
        let h = header.compact().into_bytes();
        cat(&[&(h.len() as u64).to_le_bytes(), &h, data])
    }

    fn st(text: &str, data: &[u8]) -> Vec<u8> {
        Self::st_file(&Json::parse(text).expect("a seed's header"), data)
    }

    fn safetensors(&self) -> Res<()> {
        self.put("safetensors_header", "small.safetensors", &self.tracked("tests/data/weights/small.safetensors"))?;
        self.put("safetensors_header", "one", &Self::st(r#"{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}"#, &[0; 8]))?;
        let two = r#"{"__metadata__": {"format": "pt"}, "w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}, "b": {"dtype": "F8_E4M3", "shape": [4], "data_offsets": [8, 12]}}"#;
        self.put("safetensors_header", "two", &Self::st(two, &[0; 12]))?;
        self.put("safetensors_header", "empty", &Self::st("{}", b""))?;
        let one = Self::st(r#"{"model.embed.weight": {"dtype": "BF16", "shape": [4, 2], "data_offsets": [0, 16]}}"#, &[0; 16]);
        let idx = dumps(
            r#"{"metadata": {"total_size": 16}, "weight_map": {"model.embed.weight": "model-00001-of-00002.safetensors", "lm_head.weight": "model-00002-of-00002.safetensors"}}"#,
        );
        let two = Self::st(r#"{"lm_head.weight": {"dtype": "BF16", "shape": [4, 2], "data_offsets": [0, 16]}}"#, &[0; 16]);
        let cfg = dumps(r#"{"quantization_config": {"weight_block_size": [128, 128]}}"#);
        self.put("checkpoint_index", "pair", &cat(&[&idx, SEP, &cfg, SEP, &one, SEP, &two]))
    }

    // ---- configs ------------------------------------------------------------------------------------------------------------------------------

    fn config(&self) -> Res<()> {
        let qwen3 = dumps(QWEN3);
        self.put("config", "qwen3", &qwen3)?;
        self.put("config", "qwen3-gen", &cat(&[&qwen3, SEP, &dumps(r#"{"eos_token_id": [151645, 151643], "temperature": 0.6}"#)]))?;
        let gens: Vec<String> = self.fixtures("_generation_config.json");
        for f in self.fixtures("config.json") {
            let base = f[..f.len() - "config.json".len()].trim_end_matches('_');
            // (the last of the generation configs of that name, as a dict of them keeps)
            let g = gens.iter().rev().find(|g| &g[..g.len() - "_generation_config.json".len()] == base);
            let mut data = self.fixture(&f);
            if let Some(g) = g {
                data.extend(SEP);
                data.extend(self.fixture(g));
            }
            self.put("config", &f, &data)?;
        }
        let qc = self.fixture("qwen35_configs.json");
        if !qc.is_empty() {
            // (a file that is not an object of configs gives none, as the script's `except Exception: pass`)
            if let Ok(Json::Obj(all)) = std::str::from_utf8(&qc).map_err(|_| fail("")).and_then(Json::parse) {
                let mut named: Vec<(String, Vec<u8>)> = Vec::new();
                for (k, v) in all.iter().take(12) {
                    named.push((format!("qwen35-{}", k.chars().take(20).collect::<String>().replace('/', "_")), v.dump(None, true).into_bytes()));
                }
                for (name, data) in named {
                    self.put("config", &name, &data)?;
                }
            }
        }
        self.put(
            "machine",
            "spark",
            &dumps(
                r#"{"name": "box", "ram_free_gib": 100, "ram_bandwidth": 200, "cores": 16, "gpus": [{"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "cc": [8, 9], "total_gib": 24, "free_gib": 22, "bandwidth": 1008, "driver": 580, "unified": false}]}"#,
            ),
        )?;
        self.put("machine", "empty", br#"{"gpus": []}"#)
    }

    // ---- tokenizer ----------------------------------------------------------------------------------------------------------------------------

    fn tokenizer(&self) -> Res<()> {
        // GPT-2's bytes as characters: the printable ones as they are, the rest from U+0100 on.
        let mut bs: Vec<u32> = (33..127).chain(161..173).chain(174..256).collect();
        let mut cs = bs.clone();
        let mut n = 0;
        for b in 0..256 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let u = |b: u32| char::from_u32(cs[bs.iter().position(|&x| x == b).unwrap()]).unwrap().to_string();
        let mut vocab: Vec<(String, Json)> = (0..256).map(|b| (u(b), Json::Num(b.to_string()))).collect();
        let mut merges = Vec::new();
        for (a, b) in [("h".to_string(), "e"), ("l".into(), "l"), ("he".into(), "ll"), ("hell".into(), "o"), (u(32), "w"), ("o".into(), "r")] {
            let n = vocab.len();
            let key = format!("{a}{b}");
            match vocab.iter_mut().find(|(k, _)| *k == key) {
                Some(v) => v.1 = Json::Num(n.to_string()),
                None => vocab.push((key, Json::Num(n.to_string()))),
            }
            merges.push(Json::Str(format!("{a} {b}")));
        }
        let first = vocab.len();
        let added: Vec<Json> = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
            .iter()
            .enumerate()
            .map(|(i, c)| {
                Json::parse(&format!(
                    r#"{{"id": {}, "content": "{c}", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}"#,
                    first + i
                ))
                .unwrap()
            })
            .collect();
        let mut tj = Json::parse(
            r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null,
                "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
                "post_processor": null, "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
                "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false,
                          "byte_fallback": false, "ignore_merges": false, "vocab": {}, "merges": []}}"#,
        )
        .unwrap();
        tj.set("added_tokens", Json::Arr(added.clone()));
        if let Json::Obj(o) = &mut tj {
            if let Some((_, model)) = o.iter_mut().find(|(k, _)| k == "model") {
                model.set("vocab", Json::Obj(vocab));
                model.set("merges", Json::Arr(merges));
            }
        }
        let decoder: Vec<(String, Json)> = added
            .iter()
            .map(|a| {
                let id = a.get("id").unwrap().text();
                (id, Json::Obj(vec![("content".into(), a.get("content").unwrap().clone()), ("special".into(), Json::Bool(true))]))
            })
            .collect();
        let mut tc = Json::parse(r#"{"eos_token": "<|im_end|>", "bos_token": null, "chat_template": "{{ messages[0].content }}"}"#).unwrap();
        tc.set("added_tokens_decoder", Json::Obj(decoder));
        let tj = tj.dump(None, true).into_bytes();
        self.put("tokenizer", "bpe", &cat(&[&tj, SEP, &tc.dump(None, true).into_bytes()]))?;
        self.put("tokenizer", "bpe-gen", &cat(&[&tj, SEP, b"{}", SEP, &dumps(r#"{"eos_token_id": [256, 257]}"#)]))?;
        let wl = r#"{"version": "1.0", "added_tokens": [], "normalizer": {"type": "Lowercase"}, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null, "decoder": null,
                     "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "hello": 1, "world": 2}, "unk_token": "[UNK]"}}"#;
        self.put("tokenizer", "wordlevel", &dumps(wl))?;
        let sp = r#"{"version": "1.0", "added_tokens": [], "normalizer": null, "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
                     "post_processor": null, "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
                     "model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["▁hello", -1.0], ["▁world", -2.0], ["<0x41>", -3.0]], "byte_fallback": true}}"#;
        self.put("tokenizer", "unigram", &dumps(sp))?;
        let tk: String = (0..=255u8).map(|b| format!("{} {b}\n", base64(&[b]))).collect::<String>() + &format!("{} 256\n", base64(b"he"));
        self.put("tokenizer", "tiktoken", &cat(&[SEP, SEP, SEP, tk.as_bytes()]))?;
        let cfg = dumps(r#"{"eos_token": "<|im_end|>", "added_tokens_decoder": {"257": {"content": "<|im_end|>", "special": true}}}"#);
        self.put("tokenizer", "tiktoken-cfg", &cat(&[SEP, &cfg, SEP, SEP, tk.as_bytes()]))
    }

    // ---- requests -----------------------------------------------------------------------------------------------------------------------------

    fn requests(&self) -> Res<()> {
        let (tool, schema) = (TOOL, SCHEMA);
        let params = Json::parse(TOOL).unwrap().get("function").unwrap().get("parameters").unwrap().dump(None, false);
        let guided = Json::Str(Json::parse(SCHEMA).unwrap().dump(None, true)).dump(None, false);
        let requests = [
            r#"{"model": "m", "messages": [{"role": "user", "content": "Hello"}]}"#.to_string(),
            r#"{"model": "m", "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], "temperature": 0.7, "top_p": 0.9, "max_tokens": 64, "stream": true, "stream_options": {"include_usage": true}, "stop": ["\n\n", "END"], "seed": 7, "n": 2}"#.into(),
            r#"{"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}], "logprobs": true, "top_logprobs": 3}"#.into(),
            format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "Weather in Paris?"}}], "tools": [{tool}], "tool_choice": "auto"}}"#),
            format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "Weather in Paris?"}}], "tools": [{tool}], "tool_choice": {{"type": "function", "function": {{"name": "get_weather"}}}}}}"#),
            format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "Go"}}, {{"role": "assistant", "content": null, "tool_calls": [{{"id": "call_1", "type": "function", "function": {{"name": "get_weather", "arguments": "{{\"city\": \"Paris\"}}"}}}}]}}, {{"role": "tool", "tool_call_id": "call_1", "content": "12C"}}], "tools": [{tool}]}}"#),
            format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "Describe a person"}}], "response_format": {{"type": "json_schema", "json_schema": {{"name": "person", "strict": true, "schema": {schema}}}}}}}"#),
            r#"{"model": "m", "messages": [{"role": "user", "content": "JSON please"}], "response_format": {"type": "json_object"}}"#.into(),
            r#"{"model": "m", "messages": [{"role": "user", "content": "A date"}], "guided_regex": "[0-9]{4}-[0-9]{2}-[0-9]{2}"}"#.into(),
            r#"{"model": "m", "messages": [{"role": "user", "content": "Pick"}], "guided_choice": ["yes", "no", "maybe"]}"#.into(),
            r#"{"model": "m", "messages": [{"role": "user", "content": "Grammar"}], "guided_grammar": "start: \"a\"+ (\"b\" | \"c\")"}"#.into(),
            format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "Go"}}], "structured_outputs": {{"json": {schema}}}}}"#),
            r#"{"model": "m", "messages": [{"role": "user", "content": "Go"}], "structured_outputs": {"regex": "(ab)+c?"}}"#.into(),
            format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "Go"}}], "guided_json": {guided}}}"#),
            r#"{"model": "m", "prompt": "Once upon a time", "max_tokens": 16, "logit_bias": {"50256": -100, "11": 5}, "allowed_token_ids": [1, 2, 3], "suffix": " the end", "echo": true, "best_of": 1}"#.into(),
            r#"{"model": "m", "messages": [{"role": "user", "content": "Think"}], "chat_template_kwargs": {"enable_thinking": false, "x": [1, {"y": null}]}, "reasoning_effort": "low", "documents": [{"title": "t", "text": "x"}], "min_tokens": 2, "top_k": 40, "min_p": 0.05, "repetition_penalty": 1.1}"#.into(),
            // OpenAI Responses
            format!(r#"{{"model": "m", "instructions": "Be brief.", "input": [{{"role": "user", "content": [{{"type": "input_text", "text": "Hi"}}]}}], "max_output_tokens": 50, "temperature": 0.3, "text": {{"format": {{"type": "json_schema", "name": "p", "schema": {schema}, "strict": true}}}}}}"#),
            format!(r#"{{"model": "m", "input": "Weather in Paris?", "tools": [{{"type": "function", "name": "get_weather", "description": "w", "parameters": {params}}}], "tool_choice": "auto", "reasoning": {{"effort": "low"}}}}"#),
            r#"{"model": "m", "input": [{"type": "message", "role": "user", "content": "Go"}, {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}, {"type": "function_call_output", "call_id": "c1", "output": "12C"}]}"#.into(),
            // Ollama
            r#"{"model": "m", "messages": [{"role": "user", "content": "Hi", "images": []}], "stream": false, "options": {"temperature": 0.5, "num_predict": 50, "num_ctx": 4096, "stop": ["x"], "seed": 3}, "format": "json", "think": false}"#.into(),
            format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "Go"}}], "tools": [{tool}], "format": {schema}, "keep_alive": "5m"}}"#),
            r#"{"model": "m", "prompt": "Why is the sky blue?", "system": "Be brief.", "stream": true, "raw": false, "options": {"top_k": 20, "repeat_penalty": 1.1}}"#.into(),
            // Anthropic Messages
            r#"{"model": "m", "max_tokens": 100, "system": [{"type": "text", "text": "Be brief."}], "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}], "stop_sequences": ["x"], "temperature": 0.5}"#.into(),
            format!(r#"{{"model": "m", "max_tokens": 100, "messages": [{{"role": "user", "content": "Weather?"}}, {{"role": "assistant", "content": [{{"type": "text", "text": "Checking."}}, {{"type": "tool_use", "id": "tu_1", "name": "get_weather", "input": {{"city": "Paris"}}}}]}}, {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "tu_1", "content": [{{"type": "text", "text": "12C"}}]}}]}}], "tools": [{{"name": "get_weather", "description": "w", "input_schema": {params}}}], "tool_choice": {{"type": "tool", "name": "get_weather"}}, "thinking": {{"type": "enabled", "budget_tokens": 1024}}}}"#),
        ];
        for (i, r) in requests.iter().enumerate() {
            self.put("chat_request", &format!("req{i:02}"), &dumps(r))?;
        }
        let schema = String::from_utf8(dumps(SCHEMA)).unwrap();
        let constraints: [(u8, &str); 10] = [
            (0, &schema),
            (0, r#"{"type": "array", "items": {"type": "integer"}, "minItems": 1}"#),
            (0, r##"{"$ref": "#/$defs/n", "$defs": {"n": {"type": "string", "pattern": "^a+$"}}}"##),
            (1, "[0-9]{4}-[0-9]{2}"),
            (1, r"(a|b)*c\d+\s?[^x]"),
            (1, r"\p{L}+(\.\w+){0,3}"),
            (2, r#"start: "a"+ ("b" | "c")"#),
            (2, "start: item+\nitem: /[a-z]+/ \",\"?\n%ignore \" \""),
            (3, "yes\nno\nmaybe"),
            (4, ""),
        ];
        for (i, (k, t)) in constraints.iter().enumerate() {
            self.put("constraint", &format!("c{i:02}"), &cat(&[&[*k], t.as_bytes()]))?;
        }
        Ok(())
    }

    fn http(&self) -> Res<()> {
        self.put("http_head", "post", b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:8000\r\nContent-Type: application/json\r\nAuthorization: Bearer sk-test\r\nContent-Length: 42\r\nExpect: 100-continue\r\n\r\n")?;
        self.put("http_head", "get", b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:8000\r\nAccept: */*\r\n\r\n")?;
        self.put(
            "http_head",
            "options",
            b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost:8000\r\nOrigin: http://localhost:5173\r\nAccess-Control-Request-Method: POST\r\nAccess-Control-Request-Headers: content-type,authorization\r\n\r\n",
        )?;
        self.put("http_head", "bare", b"GET / HTTP/1.0\n\n")
    }

    // ---- chat templates and tool calls --------------------------------------------------------------------------------------------------------

    fn templates(&self) -> Res<()> {
        let tools = dumps(&format!("[{TOOL}]"));
        let messages = dumps(MESSAGES);
        for f in self.fixtures(".jinja") {
            self.put("chat_template", &f, &cat(&[&self.fixture(&f), SEP, &messages, SEP, &tools]))?;
        }
        let q = self.fixture("chat_qwen3.json");
        if !q.is_empty() {
            // (as the script's `except Exception: pass`: a file without a text template gives no seed)
            let template =
                std::str::from_utf8(&q).ok().and_then(|t| Json::parse(t).ok()).and_then(|j| j.get("template").and_then(|t| t.str().map(String::from)));
            if let Some(t) = template {
                self.put("chat_template", "qwen3", &cat(&[t.as_bytes(), SEP, &messages, SEP, &tools]))?;
            }
        }
        let inline = [
            "{% for m in messages %}{{ m.role }}: {{ m.content | trim }}\n{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}",
            "{{ strftime_now('%Y-%m-%d') }}{{ tools | tojson(indent=2) }}{{ raise_exception('no') if messages | length > 9 }}",
            "{% set ns = namespace(n=0) %}{% for m in messages %}{% set ns.n = ns.n + loop.index %}{% endfor %}{{ ns.n }}{{ range(5) | list }}{{ 'a b'.split(' ') | join(',') }}",
        ];
        for (i, t) in inline.iter().enumerate() {
            self.put("chat_template", &format!("t{i}"), &cat(&[t.as_bytes(), SEP, &messages, SEP, &tools]))?;
        }
        for (i, f) in ["%Y-%m-%d %H:%M:%S", "%A %B %d %j %U %p %y %b %a %I %%", "%e %-d %Z %z %c %x %X"].iter().enumerate() {
            let i64_ = 1_700_000_000i64 + i as i64 * 86400;
            self.put("strftime", &format!("s{i}"), &cat(&[&i64_.to_le_bytes(), &(3600 * i as i32).to_le_bytes(), f.as_bytes()]))?;
        }
        Ok(())
    }

    fn tool_calls(&self) -> Res<()> {
        let tools = dumps(&format!("[{TOOL}]"));
        let replies = [
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 2}}\n</tool_call>",
            "Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>2</arg_value></tool_call>",
            "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Par",
            // (the families whose replies are turns of a markup of their own: Gemma 4's thought channel and call, Muse's messages)
            "<|channel>thought\nThe weather.\n<channel|><|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:2,opts:{deep:[1,null,true]}}<tool_call|>",
            " to=self<|message|>The weather.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>",
        ];
        for (i, r) in replies.iter().enumerate() {
            self.put("tool_calls", &format!("r{i}"), &cat(&[r.as_bytes(), SEP, &tools]))?;
        }
        Ok(())
    }

    /// A WAV file: `format` at `bits` bits, `channels` and `rate`, `more` chunks before the data, its data chunk saying `said` bytes (None: its own).
    fn wav_file(format: u16, channels: u16, rate: u32, bits: u16, more: &[u8], data: &[u8], said: Option<u32>) -> Vec<u8> {
        let mut fmt = cat(&[&format.to_le_bytes(), &channels.to_le_bytes(), &u32le(rate), &u32le(rate * channels as u32 * bits as u32 / 8)]);
        fmt.extend((channels * bits / 8).to_le_bytes());
        fmt.extend(bits.to_le_bytes());
        if format == 0xfffe {
            // (the extensible format: 22 more bytes, the valid bits, a channel mask and the PCM sub-format's GUID)
            fmt.extend(cat(&[&22u16.to_le_bytes(), &bits.to_le_bytes(), &u32le(4), &[1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]]));
        }
        let body = cat(&[b"WAVEfmt ", &u32le(fmt.len() as u32), &fmt, more, b"data", &u32le(said.unwrap_or(data.len() as u32)), data]);
        cat(&[b"RIFF", &u32le(body.len() as u32), &body])
    }

    /// Clips of audio as a request sends them: each format and size the reader takes, other rates, channels, the extensible format, an odd chunk
    /// before the data, a data chunk that says more than the file holds, and an MP3's first bytes.
    /// KV files as `glyd serve`'s save writes them, without their closing checksum (the target puts one on: glyd-engine/src/server/kvfile.rs): a header,
    /// tokens and blocks of two and of none, and one whose block has states.
    fn kv_file(&self) -> Res<()> {
        // (a block: its name, its bytes, its states where it has them)
        type Block<'a> = (u128, &'a [u8], Option<&'a [u8]>);
        let file = |tokens: &[u32], blocks: &[Block]| {
            let header = r#"{"model":"m","revision":"0","level":"bf16","engine":"bytes-64","form":"bf16","block_tokens":2,"scope":"00000000000000000000000000000007","saved_at":1}"#;
            let mut o = cat(&[b"GLYDKV\r\n", &u32le(1), &u32le(header.len() as u32), header.as_bytes(), &u32le(tokens.len() as u32)]);
            for t in tokens {
                o.extend_from_slice(&u32le(*t));
            }
            o.extend_from_slice(&u32le(blocks.len() as u32));
            for (key, bytes, states) in blocks {
                o.extend_from_slice(&key.to_le_bytes());
                o.extend_from_slice(&u32le(bytes.len() as u32));
                o.extend_from_slice(bytes);
                match states {
                    Some(s) => {
                        o.extend_from_slice(&u32le(s.len() as u32));
                        o.extend_from_slice(s);
                    }
                    None => o.extend_from_slice(&u32le(u32::MAX)),
                }
            }
            o
        };
        let seeds: [(&str, Vec<u8>); 3] = [
            ("two-blocks", file(&[1, 2, 3, 4], &[(9, &[1, 2, 3], None), (10, &[], Some(&[5; 7]))])),
            ("empty", file(&[], &[])),
            ("one-block", file(&[7, 8], &[(11, &[0; 64], None)])),
        ];
        for (name, data) in seeds {
            self.put("kv_file", name, &data)?;
        }
        Ok(())
    }

    fn image_grid(&self) -> Res<()> {
        // (a picture's height and width, eight bytes each: the shapes that passed a tower's cap before, and each rounding edge of blocks of 28 and 32)
        let size = |h: u64, w: u64| cat(&[&h.to_le_bytes(), &w.to_le_bytes()]);
        let mut seeds: Vec<(String, Vec<u8>)> = vec![
            ("1x10000".into(), size(1, 10_000)),
            ("10000x1".into(), size(10_000, 1)),
            ("1x50000000".into(), size(1, 50_000_000)),
            ("1x63".into(), size(1, 63)),
            ("13x200000".into(), size(13, 200_000)),
            ("absurd".into(), size(u64::MAX, u64::MAX >> 1)),
            ("zero".into(), size(0, 640)),
            ("square".into(), size(1024, 1024)),
        ];
        for edge in [14u64, 16, 28, 32, 42, 48] {
            for d in [edge - 1, edge, edge + 1] {
                seeds.push((format!("edge-{d}x{}", 200 * d), size(d, 200 * d)));
            }
        }
        for (name, data) in seeds {
            self.put("image_grid", &name, &data)?;
        }
        Ok(())
    }

    fn wav(&self) -> Res<()> {
        let tone: Vec<i16> = (0..480).map(|i| ((i as f64 * 0.2).sin() * 12_000.0) as i16).collect();
        let pcm16: Vec<u8> = tone.iter().flat_map(|x| x.to_le_bytes()).collect();
        let f32s: Vec<u8> = tone.iter().flat_map(|&x| (x as f32 / 32_768.0).to_le_bytes()).collect();
        let f64s: Vec<u8> = tone.iter().flat_map(|&x| (x as f64 / 32_768.0).to_le_bytes()).collect();
        let pcm8: Vec<u8> = tone.iter().map(|&x| ((x >> 8) + 128) as u8).collect();
        let pcm24: Vec<u8> = tone
            .iter()
            .flat_map(|&x| {
                let b = ((x as i32) << 8).to_le_bytes();
                [b[0], b[1], b[2]]
            })
            .collect();
        let list = cat(&[b"LIST", &u32le(3), &[1, 2, 3, 0]]);
        let seeds: [(&str, Vec<u8>); 9] = [
            ("pcm16", Self::wav_file(1, 1, 24_000, 16, &[], &pcm16, None)),
            ("pcm8", Self::wav_file(1, 1, 8_000, 8, &[], &pcm8, None)),
            ("pcm24", Self::wav_file(1, 2, 44_100, 24, &[], &pcm24, None)),
            ("float32", Self::wav_file(3, 1, 16_000, 32, &[], &f32s, None)),
            ("float64", Self::wav_file(3, 2, 48_000, 64, &[], &f64s, None)),
            ("extensible", Self::wav_file(0xfffe, 1, 22_050, 16, &[], &pcm16, None)),
            ("odd-chunk", Self::wav_file(1, 1, 24_000, 16, &list, &pcm16, None)),
            ("streamed", Self::wav_file(1, 1, 24_000, 16, &[], &pcm16, Some(u32::MAX))),
            ("mp3-head", cat(&[b"ID3\x04\0\0\0\0\0\0", &[0xff, 0xfb, 0x90, 0x64], &[0; 60]])),
        ];
        for (name, data) in seeds {
            self.put("wav", name, &data)?;
        }
        Ok(())
    }

    /// A safetensors file of U8 tensors of four bytes each, back to back.
    fn st_tiny(names: &[String], metadata: Option<Json>) -> Vec<u8> {
        let mut header: Vec<(String, Json)> = metadata.map(|m| vec![("__metadata__".to_string(), m)]).unwrap_or_default();
        for (i, n) in names.iter().enumerate() {
            let t = Json::parse(&format!(r#"{{"dtype": "U8", "shape": [4], "data_offsets": [{}, {}]}}"#, 4 * i, 4 * i + 4)).unwrap();
            match header.iter_mut().find(|(k, _)| k == n) {
                Some(h) => h.1 = t,
                None => header.push((n.clone(), t)),
            }
        }
        Self::st_file(&Json::Obj(header), &[1, 2, 3, 4].repeat(names.len()))
    }

    /// A packed Qwen3 of two layers as the loader plans it: config.json, glyd.json, the shard and the embedding's sidecar.
    fn pack_dir(&self) -> Res<()> {
        let mut cfg = Json::parse(QWEN3).unwrap();
        for (k, v) in [
            ("hidden_size", 64),
            ("num_hidden_layers", 2),
            ("num_attention_heads", 4),
            ("num_key_value_heads", 2),
            ("head_dim", 16),
            ("intermediate_size", 128),
            ("vocab_size", 32),
        ] {
            cfg.set(k, Json::Num(v.to_string()));
        }
        let tier0 = (2u32 << 24) | 0x030201;
        let pack = |shape: &str, layout: &str| Json::parse(&format!(r#"{{"layout": "{layout}", "shape": {shape}, "tiers": [{tier0}, 0, 0]}}"#)).unwrap();
        let shapes = [("self_attn.q_proj", "[128, 64]"), ("self_attn.o_proj", "[64, 64]"), ("mlp.gate_proj", "[256, 64]"), ("mlp.down_proj", "[64, 128]")];
        let parts = |key: &str| ["data", "blocks", "block_base"].map(|x| format!("{key}.glyd_{x}"));
        for (tie, tag) in [(true, "tied"), (false, "lm_head")] {
            cfg.set("tie_word_embeddings", Json::Bool(tie));
            let (mut packs, mut names): (Vec<(String, Json)>, Vec<String>) = (Vec::new(), Vec::new());
            for l in 0..2 {
                for (k, shape) in shapes {
                    let key = format!("model.layers.{l}.{k}");
                    packs.push((key.clone(), pack(shape, "mma")));
                    names.extend(parts(&key));
                }
                names.extend(
                    ["input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"].map(|x| format!("model.layers.{l}.{x}.weight")),
                );
            }
            if !tie {
                packs.push(("lm_head".into(), pack("[32, 64]", "mma")));
                names.extend(parts("lm_head"));
            }
            names.push("model.norm.weight".into());
            let manifest =
                Json::Obj(vec![("format".into(), Json::Str("glyd-v7".into())), ("layout".into(), Json::Str("mma".into())), ("packs".into(), Json::Obj(packs))]);
            let embed = Json::Str(pack("[32, 64]", "mma").dump(None, true));
            let side = Self::st_tiny(&parts("embed"), Some(Json::Obj(vec![("embed".into(), embed)])));
            let data = cat(&[cfg.dump(None, true).as_bytes(), SEP, manifest.dump(None, true).as_bytes(), SEP, &Self::st_tiny(&names, None), SEP, &side]);
            self.put("pack_dir", &format!("qwen3-{tag}"), &data)?;
        }
        let embed = Json::Str(dumps_str(r#"{"layout": "mma12", "shape": [32, 64], "hb": 120}"#));
        let twelve = cat(&[
            cfg.dump(None, true).as_bytes(),
            SEP,
            &dumps(r#"{"format": "glyd-v7", "layout": "mma12", "packs": {}}"#),
            SEP,
            &Self::st_tiny(&["a".into()], None),
            SEP,
            &Self::st_tiny(&["b".into()], Some(Json::Obj(vec![("embed".into(), embed)]))),
        ]);
        self.put("pack_dir", "twelve", &twelve)?;
        self.put("pack_dir", "cb", &cat(&[b"{}", SEP, &dumps(r#"{"kind": "glyd-g/1", "layers": 2}"#)]))
    }
}

fn dumps_str(text: &str) -> String {
    String::from_utf8(dumps(text)).unwrap()
}

const QWEN3: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "hidden_size": 1024, "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
    "intermediate_size": 3072, "vocab_size": 151936, "rms_norm_eps": 1e-6, "rope_theta": 1000000, "max_position_embeddings": 40960, "tie_word_embeddings": true, "eos_token_id": 151645}"#;
const TOOL: &str = r#"{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1}, "unit": {"enum": ["c", "f"]}}, "required": ["city"]}}}"#;
const SCHEMA: &str = r#"{"type": "object", "properties": {"name": {"type": "string", "maxLength": 20}, "age": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}, "kind": {"anyOf": [{"const": "a"}, {"const": "b"}]}}, "required": ["name"], "additionalProperties": false}"#;
const MESSAGES: &str = r#"[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]}, {"role": "tool", "tool_call_id": "c1", "content": "12C"}, {"role": "user", "content": "Thanks"}]"#;

/// The seeds of the targets asked for (none: all) in `root`'s fuzz/corpus; a line a target in the corpus, with its count.
pub fn run(root: &Path, want: &[String]) -> Res<String> {
    let s = Seeds { root: root.to_path_buf(), corpus: root.join("fuzz").join("corpus") };
    let want: BTreeSet<&str> = want.iter().map(String::as_str).collect();
    // (a target whose seeds another's make: constraint's with the requests, checkpoint_index's with safetensors, machine's with the configs, strftime's with the templates)
    type Make = fn(&Seeds) -> Res<()>;
    let makers: [(&str, Option<&str>, Make); 13] = [
        ("json", None, Seeds::json),
        ("gguf", None, Seeds::gguf),
        ("safetensors_header", Some("checkpoint_index"), Seeds::safetensors),
        ("config", Some("machine"), Seeds::config),
        ("tokenizer", None, Seeds::tokenizer),
        ("chat_request", Some("constraint"), Seeds::requests),
        ("http_head", None, Seeds::http),
        ("chat_template", Some("strftime"), Seeds::templates),
        ("tool_calls", None, Seeds::tool_calls),
        ("pack_dir", None, Seeds::pack_dir),
        ("wav", None, Seeds::wav),
        ("kv_file", None, Seeds::kv_file),
        ("image_grid", None, Seeds::image_grid),
    ];
    for (name, also, make) in makers {
        if want.is_empty() || want.contains(name) || also.is_some_and(|a| want.contains(a)) {
            make(&s)?;
        }
    }
    let mut out = String::new();
    if let Ok(d) = std::fs::read_dir(&s.corpus) {
        let mut targets: Vec<String> = d.filter_map(|e| e.ok()?.file_name().into_string().ok()).collect();
        targets.sort();
        for t in targets {
            let n = std::fs::read_dir(s.corpus.join(&t)).map_or(0, |d| d.count());
            out += &format!("{t}: {n} seeds\n");
        }
    }
    Ok(out)
}

pub fn main(repo: &Path, args: &[String], out: &mut String) -> Res<()> {
    *out += &run(repo, args)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64_as_python() {
        // (base64.b64encode gave these)
        assert_eq!([&b""[..], b"\0", b"he", b"abc", b"\xff\xfe\xfd\xfc"].map(super::base64), ["", "AA==", "aGU=", "YWJj", "//79/A=="]);
    }

    /// Every seed against the digests of what fuzz/seed.py made from the same fixtures (tests/fuzz-seeds.txt: a name, its length and sha256 a line,
    /// recorded from the script once, at the commit that removed it).
    #[test]
    fn does_what_the_script_did() {
        let dir = std::env::temp_dir().join(format!("xtask-fuzz-seed-{}", std::process::id()));
        let root = crate::repo();
        for f in ["tests/data/weights/small.gguf", "tests/data/weights/small.safetensors"] {
            std::fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
            std::fs::copy(root.join(f), dir.join(f)).unwrap();
        }
        let fixtures = crate::record::read(&crate::record::folder("fuzz").join("fixtures.txt"));
        let fix = dir.join("glyd-engine/tests/fixtures");
        std::fs::create_dir_all(&fix).unwrap();
        for (h, text) in &fixtures.0 {
            if let Some(name) = h.strip_prefix("IN ") {
                std::fs::write(fix.join(name), text).unwrap();
            }
        }
        let said = super::run(&dir, &[]).unwrap();
        let mut got = String::new();
        let corpus = dir.join("fuzz/corpus");
        let mut targets: Vec<_> = std::fs::read_dir(&corpus).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        targets.sort();
        for t in targets {
            let mut names: Vec<_> = std::fs::read_dir(corpus.join(&t)).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
            names.sort();
            for n in names {
                let b = std::fs::read(corpus.join(&t).join(&n)).unwrap();
                got += &format!("{t}/{n} {} {}\n", b.len(), crate::sha256::hex(&b));
            }
        }
        // (a seed past SMALL is not written)
        let s = super::Seeds { root: dir.clone(), corpus: corpus.clone() };
        s.put("json", "big", &vec![b' '; super::SMALL + 1]).unwrap();
        s.put("json", "at-the-bound", &vec![b' '; super::SMALL]).unwrap();
        assert!(!corpus.join("json/big").exists() && corpus.join("json/at-the-bound").exists());
        std::fs::remove_dir_all(&dir).unwrap();
        let want = crate::record::read(&crate::record::folder("fuzz").join("seeds.txt"));
        assert_eq!(said, want.one("STDOUT"));
        assert_eq!(got, want.one("SEEDS"));
    }
}
