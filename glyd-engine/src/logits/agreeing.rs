//! A random model whose own draft head guesses much of what the model writes. A plain random head agrees with its model by chance alone, so that a check with one meets no guess of the head's that is
//! kept, and few rounds after which its guesses still pay. Here both go mostly by the last token: its embedding is large against what the layers add to it, in the model and in the head, and the head
//! ends as the model does. What the layers add still changes some of the tokens, so that some guesses are refused.

use crate::ffi::{err, Error, Result};
use crate::runtime::describe::Source;
use std::path::Path;

/// How large a value of the embedding is on average (its root mean square) where the first layer reads it, and in the head. A layer's part is about 1. At 8 a reply goes round in a few tokens.
const LOUD: f32 = 4.0;

/// A tensor of a safetensors file: its name, its type, its shape and its bytes.
pub(super) type Tensor = (String, String, Vec<u64>, Vec<u8>);

/// The model in `dir`, its weights those of a random draw, made one whose first draft head often agrees with it.
pub(super) fn agreeing(dir: &Path) -> Result<()> {
    let d = crate::runtime::describe::describe_dir(dir)?.0;
    let Some((_, own)) = d.mtp.first() else { return err(format!("{}: no draft head to agree with its model", dir.display())) };
    let named = |roles: &[(String, Source)], r: &str| {
        roles.iter().find(|x| x.0 == r).and_then(|x| match &x.1 {
            Source::Tensor(n) => Some(n.clone()),
            _ => None,
        })
    };
    let mut all = tensors(dir)?;
    // (the head's last parts are the model's: its final norm and what mixes its streams)
    for (role, _) in own {
        let model = if role == "final_norm" { Some(d.final_norm.clone()) } else { named(&d.extra, role) };
        let (Some(to), Some(from)) = (named(own, role), model) else { continue };
        let Some(bytes) = all.iter().find(|t| t.0 == from).map(|t| t.3.clone()) else { return err(format!("{}: no tensor {from}", dir.display())) };
        all.iter_mut().filter(|t| t.0 == to).for_each(|t| t.3 = bytes.clone());
    }
    for t in &mut all {
        let is = |r: &str| named(own, r).as_ref() == Some(&t.0);
        let (table, front, state, both) = (t.0 == d.embed, is("fc_embedding"), is("fc_hidden"), is("eh_proj"));
        if !(table || front || state || both) {
            continue;
        }
        if t.1 != "BF16" || t.2.len() != 2 {
            return err(format!("{}: {} of {:?}, not a bf16 matrix", t.0, t.1, t.2));
        }
        let mut v: Vec<f32> = t.3.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect();
        if table {
            // (by a power of two, which leaves every value its bits but the exponent's)
            let rms = (v.iter().map(|x| (x * x) as f64).sum::<f64>() / v.len().max(1) as f64).sqrt() as f32;
            let by = (LOUD / rms.max(f32::MIN_POSITIVE)).log2().round().exp2();
            v.iter_mut().for_each(|x| *x *= by);
        } else {
            // (the front of the head: the normed embedding as it is, times `LOUD`, and an eighth of what the model's state gives. A joined front holds the two side by side)
            let cols = t.2[1] as usize;
            let embedding = if state { 0 } else { cols / (1 + both as usize) };
            for (i, x) in v.iter_mut().enumerate() {
                let (r, c) = (i / cols, i % cols);
                *x = match c < embedding {
                    true if r == c => LOUD,
                    true => 0.0,
                    false => *x / 8.0,
                };
            }
        }
        t.3 = v.iter().flat_map(|&x| crate::weights::bf16_bits(x).to_le_bytes()).collect();
    }
    written(dir, &all)
}

/// The tensors of the checkpoint in `dir`, by name.
pub(super) fn tensors(dir: &Path) -> Result<Vec<Tensor>> {
    let io = |e: std::io::Error| Error(format!("{}: {e}", dir.display()));
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(io)?;
    let mut names: Vec<String> = ck.names().map(str::to_string).collect();
    names.sort();
    names
        .into_iter()
        .map(|n| {
            let (_, info) = ck.get(&n).ok_or_else(|| Error(format!("{}: no tensor {n}", dir.display())))?;
            let raw = ck.read(&n).map_err(io)?;
            Ok((n, info.dtype.clone(), info.shape.clone(), raw))
        })
        .collect()
}

/// `tensors` written as the one file of the checkpoint in `dir`.
pub(super) fn written(dir: &Path, tensors: &[Tensor]) -> Result<()> {
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = tensors.iter().map(|(n, d, s, b)| (n.as_str(), d.as_str(), s.clone(), &b[..])).collect();
    crate::pack::write_safetensors(&dir.join("model.safetensors"), &[("format", "pt".to_string())], &refs)
}
