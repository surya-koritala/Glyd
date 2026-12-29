//! A small random model of any config: the tensors its description names, each at the shape the description gives, drawn by `manifest_random`'s rules for each
//! kind of tensor.
use super::{json, manifest_random, Error, Path, Result, Value};

/// The model of the config `text` written to `out` as a release, from the fixed seed `seed`; its head's scale times `head`. `dense_norms`: its norms' weights are
/// the scales themselves (`manifest_random`). `what` names it.
pub fn drawn(text: &str, out: &Path, seed: u64, head: f64, dense_norms: bool, what: &str) -> Result<()> {
    let c: Value = serde_json::from_str(text).map_err(|e| Error(e.to_string()))?;
    let d = crate::runtime::describe::describe(&c)?;
    // (a compressed vocabulary's map: its length is in no key of a config; as in the case of its own, the vocabulary without its last 32nd)
    let map = c["vocab_size"].as_u64().map(|v| v - v / 32);
    let tensors = d
        .names()
        .into_iter()
        .map(|n| match map {
            Some(ids) if n.ends_with("engram_layer.lookup_table") && !d.shapes.contains_key(&n) => Ok(json!([n, "I32", [ids]])),
            _ => d.shapes.get(&n).map(|s| json!([n, "BF16", s])).ok_or_else(|| Error(format!("the description has no shape for {n}"))),
        })
        .collect::<Result<Vec<Value>>>()?;
    manifest_random(&json!({"config": text, "tensors": tensors, "head": head, "any": true}).to_string(), out, seed, dense_norms, what)
}
