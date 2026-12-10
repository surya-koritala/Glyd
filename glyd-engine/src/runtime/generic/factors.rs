//! The factors' recogniser: the four factors of the arithmetic a config may name (Granite's multipliers), which no tensor shows and which the other
//! kinds take as options. `embedding_multiplier` scales the embedding (`Embed::scale`); `residual_multiplier` scales each part's output before it is
//! added (`Residual::AddScaled`); `attention_multiplier` is the scores' factor, in the place of 1 / sqrt(head width) (`Attn::scale`); the logits are
//! divided by `logits_scaling` (`Head::scale`). Each factor the config does not name is none (the scores' the usual 1 / sqrt(head width)), and the
//! reading says so.

use super::super::kinds::Residual;
use super::{Reading, Recogniser};

pub(super) const RECOGNISER: Recogniser = Recogniser {
    kind: "the factors: the embedding's, the residuals', the scores' and the logits' (Granite's multipliers)",
    claims: "no tensor: factors the frame's, the residuals' and the attention's options take",
    keys: &["embedding_multiplier", "residual_multiplier", "attention_multiplier", "logits_scaling"],
    takes: &[TAKEN_SCALE, TAKEN_SCORES, TAKEN_EMBEDDING, TAKEN_RESIDUAL, TAKEN_LOGITS],
};

/// Taken where the config names none of the factors.
pub(super) const TAKEN_SCALE: &str =
    "the scores are scaled by 1 / sqrt(head width), and the embedding, the residuals and the logits by nothing: the config names no other factor";
/// Taken, each, where the config names some of the factors and not this one.
const TAKEN_SCORES: &str = "the scores are scaled by 1 / sqrt(head width): the config names no other factor (attention_multiplier)";
const TAKEN_EMBEDDING: &str = "the embedding is not scaled: the config names no factor (embedding_multiplier)";
const TAKEN_RESIDUAL: &str = "each part's output is added as it is: the config names no factor (residual_multiplier)";
const TAKEN_LOGITS: &str = "the logits are not scaled: the config names no factor (logits_scaling)";

/// The factors as the config names them.
pub(super) struct Factors {
    /// The embedding's factor (`Embed::scale`).
    pub embed: f32,
    /// How each part's output is added.
    pub residual: Residual,
    /// The scores' factor, where the config names one (else 1 / sqrt(head width)).
    pub scores: Option<f32>,
    /// The logits' factor (`Head::scale`): one over `logits_scaling`.
    pub logits: f32,
    /// What was taken for the factors the config does not name.
    taken: Vec<&'static str>,
}

impl Reading<'_> {
    /// The factors (`Factors`); None where one is not a number, or the logits are divided by zero (said).
    pub(super) fn factors(&mut self) -> Option<Factors> {
        let said = |r: &mut Self, key: &str| -> Result<Option<f32>, ()> {
            match r.k.opt_f64(key) {
                Ok(x) => Ok(x.map(|x| x as f32)),
                Err(e) => {
                    r.no.push(e.msg);
                    Err(())
                }
            }
        };
        let (embed, residual, scores, logits) =
            (said(self, "embedding_multiplier"), said(self, "residual_multiplier"), said(self, "attention_multiplier"), said(self, "logits_scaling"));
        let (Ok(embed), Ok(residual), Ok(scores), Ok(logits)) = (embed, residual, scores, logits) else { return None };
        if logits == Some(0.0) {
            self.no.push("logits_scaling = 0: the logits divided by nothing".into());
            return None;
        }
        let taken = match [scores.is_some(), embed.is_some(), residual.is_some(), logits.is_some()] {
            [false, false, false, false] => vec![TAKEN_SCALE],
            named => [TAKEN_SCORES, TAKEN_EMBEDDING, TAKEN_RESIDUAL, TAKEN_LOGITS].into_iter().zip(named).filter(|(_, n)| !n).map(|(t, _)| t).collect(),
        };
        let residual = residual.unwrap_or(1.0);
        Some(Factors {
            embed: embed.unwrap_or(1.0),
            residual: if residual == 1.0 { Residual::Add } else { Residual::AddScaled(residual) },
            scores,
            logits: 1.0 / logits.unwrap_or(1.0),
            taken,
        })
    }

    /// Say what was taken for the factors the config does not name.
    pub(super) fn factors_taken(&mut self, f: &Factors) {
        self.taken.extend(f.taken.iter().copied());
    }
}
