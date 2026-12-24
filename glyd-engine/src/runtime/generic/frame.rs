//! The frame's recogniser: what is around the layers. The embedding of tokens (`PREFIXembed_tokens.weight` [vocab, hidden], whose prefix is the text
//! model's), the final norm at the text model's top, and the head (`lm_head.weight` [vocab, hidden], or none where it is the embedding), held to the
//! config's numbers; the stored form (the release's floats); a decoder's causal reading; training's dropout, set aside. Draft layers (under `mtp.`, or
//! after the layers) and a wrapper's parts the text model does not run are left unread where the family's options file says so (`draft_layers`,
//! `unread`), as the family's text model leaves them; else a model with them is refused.

use super::options::{self, Draft, TiedHead};
use super::{layer_of, Reading, Recogniser};
use serde_json::Value;
use std::collections::BTreeMap;

pub(super) const RECOGNISER: Recogniser = Recogniser {
    kind: "the frame: the embedding, the final norm, the head",
    claims:
        "PREFIXembed_tokens.weight [vocab, hidden]; PREFIX(norm|final_layernorm|final_norm).weight [hidden]; lm_head.weight [vocab, hidden], or none (tied)",
    keys: &[
        "hidden_size",
        "num_hidden_layers",
        "vocab_size",
        "tie_word_embeddings",
        "num_nextn_predict_layers",
        "mtp_num_hidden_layers",
        "mtp_use_dedicated_embeddings",
        "num_mtp_layers",
        "quantization_config",
        "is_causal",
        "embd_pdrop",
        "resid_pdrop",
    ],
    takes: &[],
};

/// The stored types the reading takes: the release's own floats, which the loaders read as stored.
const FLOATS: &[&str] = &["BF16", "F16", "F32"];

/// The frame of a checkpoint: the text model's prefix, its numbers, and its embedding's, final norm's and head's names.
pub(super) struct Frame {
    pub prefix: String,
    pub hidden: usize,
    pub layers: usize,
    pub vocab: usize,
    pub heads: usize,
    pub embed: String,
    pub final_norm: String,
    pub head: Option<String>,
}

impl Reading<'_> {
    /// The frame: None where the model has none the reading takes (each reason said).
    pub(super) fn frame(&mut self) -> Option<Frame> {
        let (c, t) = (self.c, self.t);
        // (stored forms other than the release's floats: a quantized release's, which its family's builder reads)
        let mut odd: BTreeMap<&str, usize> = BTreeMap::new();
        for (dt, _) in t.values().filter(|(dt, _)| !FLOATS.contains(&dt.as_str())) {
            *odd.entry(dt.as_str()).or_default() += 1;
        }
        if !odd.is_empty() {
            let said: Vec<String> = odd.iter().map(|(dt, n)| format!("{n} as {dt}")).collect();
            self.no.push(format!(
                "tensors stored as other than bf16, f16 or f32 ({}): a quantized form or a table of integers, which a family's builder reads",
                said.join(", ")
            ));
        }
        if c.top.get("quantization_config").or(c.text.get("quantization_config")).is_some_and(|q| !q.is_null()) {
            self.k.raw("quantization_config");
            self.no.push("quantization_config: a quantized release, whose stored form a family's builder reads".into());
        }
        let (d, layers, vocab, heads) = (self.need("hidden_size"), self.need("num_hidden_layers"), self.need("vocab_size"), self.need("num_attention_heads"));
        let (d, layers, vocab, heads) = (d?, layers?, vocab?, heads?);
        if heads == 0 || layers == 0 || d == 0 {
            self.no.push("hidden_size, num_attention_heads or num_hidden_layers: zero".into());
            return None;
        }
        // (the text model's prefix: the one tensor of an embedding of tokens, `PREFIXembed_tokens.weight`)
        let embeds: Vec<&String> = t.keys().filter(|n| n.ends_with("embed_tokens.weight") && (n.len() == 19 || n.as_bytes()[n.len() - 20] == b'.')).collect();
        let prefix = match embeds[..] {
            [e] => e.trim_end_matches("embed_tokens.weight").to_string(),
            [] => {
                self.no.push("no embedding of tokens (embed_tokens.weight)".into());
                return None;
            }
            _ => {
                self.no.push(format!("several embeddings of tokens: {}", embeds.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")));
                return None;
            }
        };
        let embed = self.claim(format!("{prefix}embed_tokens.weight"));
        if t[&embed].1 != [vocab, d] {
            self.no.push(format!("{embed}: {:?}, where vocab_size and hidden_size make [{vocab}, {d}]", t[&embed].1));
        }
        // (the final norm: the one norm of the hidden width at the text model's top; under another name where the family's options file names it)
        let named = self.o.final_norm.as_ref().map(|f| format!("{}.weight", f.is));
        let finals: Vec<String> = ["norm.weight", "final_layernorm.weight", "final_norm.weight"]
            .into_iter()
            .chain(named.as_deref())
            .map(|f| format!("{prefix}{f}"))
            .filter(|n| t.contains_key(n))
            .collect();
        if let (Some(n), [f]) = (&named, &finals[..]) {
            if f.ends_with(n.as_str()) {
                self.used("final_norm", format!("{n:?}"));
            }
        }
        let final_norm = match &finals[..] {
            [f] => self.claim(f.clone()),
            [] => {
                self.no.push(format!("no final norm ({prefix}norm.weight){}", options::add("final_norm")));
                String::new()
            }
            _ => {
                self.no.push(format!("several final norms: {}", finals.join(", ")));
                String::new()
            }
        };
        if let Some((_, s)) = t.get(&final_norm).filter(|(_, s)| *s != [d]) {
            self.no.push(format!("{final_norm}: {s:?}, where the hidden width is {d}"));
        }
        // (the head: its own matrix, or none where it is the embedding; a config that says otherwise is not read past)
        let mut head = t.contains_key("lm_head.weight").then(|| self.claim("lm_head.weight".into()));
        if let Some(h) = &head {
            if t[h].1 != [vocab, d] {
                self.no.push(format!("{h}: {:?}, where vocab_size and hidden_size make [{vocab}, {d}]", t[h].1));
            }
        }
        let tie = match self.k.raw("tie_word_embeddings").or(c.top.get("tie_word_embeddings").filter(|v| !v.is_null())) {
            None => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(v) => {
                self.no.push(format!("tie_word_embeddings = {v}: not true or false"));
                None
            }
        };
        match (tie, &head, self.o.tied_head.as_ref().map(|h| h.is)) {
            // (the family's options file says which: the embedding, the checkpoint's lm_head a copy of it, left unread; or the head its own matrix)
            (Some(true), Some(h), Some(TiedHead::Embedding)) => {
                let h = h.clone();
                self.claimed.remove(&h);
                self.set_aside(&h, vec![h.clone()]);
                self.used("tied_head", "Embedding".into());
                head = None;
            }
            (Some(true), Some(_), Some(TiedHead::Own)) => self.used("tied_head", "Own".into()),
            (Some(true), Some(_), None) => self.no.push(format!(
                "tie_word_embeddings is true and the checkpoint holds lm_head.weight: whether the head is the embedding or its own matrix, the readers differ{}",
                options::add("tied_head")
            )),
            (Some(false), None, _) => self.no.push("tie_word_embeddings is false and the checkpoint holds no lm_head.weight: no head".into()),
            _ => {}
        }
        Some(Frame { prefix, hidden: d, layers, vocab, heads, embed, final_norm, head })
    }

    /// The draft layers the config counts (`num_nextn_predict_layers`, `mtp_num_hidden_layers`, or a family's own `num_mtp_layers`): their tensors
    /// (under `mtp.`, or the layers after the model's `layers`, under the text model's prefix) left unread where the family's options file says so
    /// (`draft_layers`), else refused; their count, by the two keys the engine counts draft layers by (`Shared::mtp_layers`, the plan's), and whether they are a
    /// draft head to read (`head_parts`): one layer under `mtp.` that the checkpoint holds, with no embedding of its own, of a family whose options file says the
    /// form. A wrapper's parts its options file names (`unread`) are left unread too.
    pub(super) fn drafts(&mut self, prefix: &str, layers: usize) -> (usize, bool) {
        let t = self.t;
        if let Some(u) = self.o.unread.clone() {
            if let Some(p) = u.is.iter().find(|p| prefix.starts_with(p.as_str())) {
                self.no.push(format!("unread {p:?} (the family's options file): the text model's own tensors are under it ({prefix})"));
            } else {
                self.used("unread", format!("{:?}", u.is));
                for p in &u.is {
                    self.set_aside(p, t.keys().filter(|n| n.starts_with(p.as_str())).cloned().collect());
                }
            }
        }
        // (the mtp key's companion: whether the draft layers have an embedding of their own, theirs)
        let own_embedding = self.flag("mtp_use_dedicated_embeddings") == Some(true);
        let (mut count, mut layers_after, mut joined) = (0, 0, false);
        for key in ["num_nextn_predict_layers", "mtp_num_hidden_layers", "num_mtp_layers"] {
            match self.k.opt_usize(key) {
                Ok(Some(n)) if n > 0 => match self.o.draft_layers.as_ref().map(|o| o.is) {
                    Some(form) => {
                        self.used("draft_layers", format!("{form:?}"));
                        joined = form == Draft::Joined && key == "mtp_num_hidden_layers" && n == 1 && !own_embedding && t.contains_key("mtp.norm.weight");
                        if key != "num_mtp_layers" {
                            count = count.max(n);
                        }
                        layers_after = layers_after.max(n);
                    }
                    None => self.no.push(format!("{key} = {n}: draft layers, which this reading does not take{}", options::add("draft_layers"))),
                },
                Ok(_) => {}
                Err(e) => self.no.push(e.msg),
            }
        }
        if layers_after > 0 && !joined {
            self.set_aside("mtp.", t.keys().filter(|n| n.starts_with("mtp.")).cloned().collect());
            for l in layers..layers + layers_after {
                let at = format!("{prefix}layers.{l}.");
                let names = t.keys().filter(|n| layer_of(n).is_some_and(|(p, x, _)| p == prefix && x == l)).cloned().collect();
                self.set_aside(&at, names);
            }
        }
        (count, joined)
    }

    /// The frame's keys of what the reading does not take: a reading of the tokens after a token (an encoder); training's dropout.
    pub(super) fn frame_options(&mut self) {
        self.only("is_causal", &Value::Bool(true), "every token reads the tokens after it too: an encoder, which this reading of decoders does not take");
        // (training's dropout, which no reader applies at inference: a probability, set aside)
        for key in ["embd_pdrop", "resid_pdrop"] {
            if let Some(v) = self.k.raw(key).filter(|v| !v.as_f64().is_some_and(|p| (0.0..=1.0).contains(&p))) {
                self.no.push(format!("{key} = {v}: not a dropout's probability from 0 to 1"));
            }
        }
    }
}
