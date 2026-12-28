//! A small random model of any config: the tensors its description names, each at the shape the description gives, drawn by `manifest_random`'s rules for each
//! kind of tensor.
use super::{json, manifest_random, Error, Path, Result, Value};

/// The model of the config `text` written to `out` as a release, from the fixed seed `seed`; its head's scale times `head`. `dense_norms`: its norms' weights are
/// the scales themselves (`manifest_random`). `what` names it.
pub fn drawn(text: &str, out: &Path, seed: u64, head: f64, dense_norms: bool, what: &str) -> Result<()> {
    let d = crate::runtime::describe::describe(&serde_json::from_str(text).map_err(|e| Error(e.to_string()))?)?;
    let tensors = d
        .names()
        .into_iter()
        .map(|n| d.shapes.get(&n).map(|s| json!([n, "BF16", s])).ok_or_else(|| Error(format!("the description has no shape for {n}"))))
        .collect::<Result<Vec<Value>>>()?;
    manifest_random(&json!({"config": text, "tensors": tensors, "head": head, "any": true}).to_string(), out, seed, dense_norms, what)
}
