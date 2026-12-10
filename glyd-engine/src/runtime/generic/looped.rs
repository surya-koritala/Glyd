//! The looped depth's recogniser: the whole stack of layers run again, `num_loops` passes of it (`Looped::whole`), a pass's output the next pass's
//! input, with the model's final norm between passes unless `skip_loop_final_norm` says the one norm follows the last pass alone. No tensor shows a
//! loop: its layers are the other kinds', read once and run each pass.

use super::super::kinds::{Between, Looped};
use super::{Reading, Recogniser};
use serde_json::Value;

pub(super) const RECOGNISER: Recogniser = Recogniser {
    kind: "looped depth: the whole stack of layers run num_loops times",
    claims: "no tensor: each pass runs the layers' own",
    keys: &["num_loops", "skip_loop_final_norm", "loop_loss_weights", "loop_share_kv"],
    takes: &[TAKEN_OWN_CACHE],
};

const TAKEN_OWN_CACHE: &str =
    "each pass's attention keeps keys and values of its own, made from that pass's input: the layers run again, and no key says the passes share them";

impl Reading<'_> {
    /// The loop over the whole stack of `blocks` blocks, where the config says one (`num_loops` above 1); Err where it is not settled (said).
    pub(super) fn looped(&mut self, blocks: usize) -> Result<Option<Looped>, ()> {
        let passes = match self.k.opt_usize("num_loops") {
            Ok(None) => {
                // (the loop's other keys mean nothing without it)
                for key in ["skip_loop_final_norm", "loop_loss_weights", "loop_share_kv"] {
                    if let Some(v) = self.k.raw(key) {
                        self.no.push(format!("{key} = {v} and no num_loops: a loop's setting, with no loop said"));
                    }
                }
                return Ok(None);
            }
            Ok(Some(0)) => {
                self.no.push("num_loops = 0: the layers run once or more".into());
                return Err(());
            }
            Ok(Some(n)) => n,
            Err(e) => {
                self.no.push(e.msg);
                return Err(());
            }
        };
        // (each pass's keys and values its own: a loop that shares them across passes is another model, said by its key)
        if let Some(v) = self.k.raw("loop_share_kv").filter(|v| **v != Value::Bool(false)) {
            self.no.push(format!("loop_share_kv = {v}: passes that share their keys and values, which this reading does not take"));
            return Err(());
        }
        // (training's losses, a pass after the first: held to the passes, which a reader may count from them)
        if let Some(w) = self.k.raw("loop_loss_weights") {
            match w.as_array().map(Vec::len) {
                Some(n) if n == 0 || n + 1 == passes => {}
                Some(n) => {
                    self.no.push(format!("{n} loop_loss_weights beside num_loops = {passes}: a loss a pass after the first is {} of them", passes - 1));
                    return Err(());
                }
                None => {
                    self.no.push(format!("loop_loss_weights = {w}: not a list"));
                    return Err(());
                }
            }
        }
        let between = match self.k.raw("skip_loop_final_norm") {
            Some(Value::Bool(true)) => Between::AsIs,
            Some(Value::Bool(false)) => Between::FinalNorm,
            Some(v) => {
                self.no.push(format!("skip_loop_final_norm = {v}: not true or false"));
                return Err(());
            }
            None if passes == 1 => Between::FinalNorm,
            None => {
                self.no.push("skip_loop_final_norm: whether the final norm runs between the passes or after the last alone, the config does not say".into());
                return Err(());
            }
        };
        if passes == 1 {
            return Ok(None);
        }
        self.taken.insert(TAKEN_OWN_CACHE);
        Ok(Some(Looped::whole(blocks, passes, between)))
    }
}
