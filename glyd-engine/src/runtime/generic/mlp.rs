//! The MLP's recogniser: `M.down_proj` with `M.up_proj`, and `M.gate_proj` where it is gated, no biases, of the config's `hidden_act` (which must be
//! said) and `intermediate_size` wide where the config says it.

use super::super::describe::{act, Source};
use super::super::kinds::*;
use super::{Feed, Layer, Reading, Recogniser};

pub(super) const RECOGNISER: Recogniser = Recogniser {
    kind: "MLP: gated, or of no gate",
    claims: "LAYER.M.up_proj.weight [width, hidden], LAYER.M.down_proj.weight [hidden, width], LAYER.M.gate_proj.weight [width, hidden] where gated",
    keys: &["hidden_act", "intermediate_size", "mlp_bias"],
    takes: &[],
};

/// The MLP's options as the config says them: whether it has biases (`mlp_bias`), and its width (`intermediate_size`).
pub(super) struct MlpSaid {
    bias: Option<bool>,
    width: Option<usize>,
}

/// The MLP's roles under its layer, in the order of `names::part::MLP`.
pub(super) fn roles(layer: &Layer, m: &str, gated: bool) -> Vec<(String, Source)> {
    let t = |r: String| Source::Tensor(layer.name(&r));
    let mut v = Vec::new();
    if gated {
        v.push(("gate".to_string(), t(format!("{m}.gate_proj.weight"))));
    }
    v.push(("up".into(), t(format!("{m}.up_proj.weight"))));
    v.push(("down".into(), t(format!("{m}.down_proj.weight"))));
    v
}

impl Reading<'_> {
    /// Layer `l`'s MLP: `M.down_proj` with `M.up_proj`, and `M.gate_proj` where it is gated (None where the layer has none: said).
    pub(super) fn mlp(&mut self, l: usize, layer: &Layer, d: usize) -> Option<Feed> {
        let mlps: Vec<&str> = layer.rest.keys().filter_map(|r| r.strip_suffix(".down_proj.weight")).collect();
        let [m] = mlps[..] else {
            self.layer_no(l, if mlps.is_empty() { "no feed-forward of the class (down_proj)".into() } else { format!("several MLPs ({})", mlps.join(", ")) });
            return None;
        };
        let (Some((dd, i)), Some(up)) = (layer.mat(&format!("{m}.down_proj.weight")), layer.mat(&format!("{m}.up_proj.weight"))) else {
            self.layer_no(l, format!("{m}: down_proj without up_proj"));
            return None;
        };
        let gate = layer.mat(&format!("{m}.gate_proj.weight"));
        if dd != d || up != (i, d) || gate.is_some_and(|g| g != (i, d)) {
            self.layer_no(l, format!("{m}: not an MLP of width {i} over the hidden width {d}"));
            return None;
        }
        Some(Feed::Dense(m.to_string(), i, gate.is_some()))
    }

    /// The activation of the MLPs and of the experts' MLPs: `hidden_act`, which must be said.
    pub(super) fn activation(&mut self) -> Option<Act> {
        match self.k.str("hidden_act") {
            Ok(Some(a)) => match act(a) {
                Ok(a) => Some(a),
                Err(e) => {
                    self.no.push(format!("hidden_act: {}", e.msg));
                    None
                }
            },
            Ok(None) => {
                self.no.push("hidden_act: the config names no activation, and the readers' defaults differ".into());
                None
            }
            Err(e) => {
                self.no.push(e.msg);
                None
            }
        }
    }

    /// The MLP's keys: `mlp_bias` and `intermediate_size`, held to each MLP's tensors by `mlp_of`.
    pub(super) fn mlp_options(&mut self) -> MlpSaid {
        let bias = self.flag("mlp_bias");
        let width = match self.k.opt_usize("intermediate_size") {
            Ok(w) => w,
            Err(e) => {
                self.no.push(e.msg);
                None
            }
        };
        MlpSaid { bias, width }
    }

    /// Layer `l`'s MLP as a kind, `inter` wide, held to the keys that restate it.
    pub(super) fn mlp_of(&mut self, l: usize, inter: usize, gated: bool, act: Act, said: &MlpSaid) -> Ffn {
        if said.bias == Some(true) {
            self.layer_no(l, "mlp_bias says true, and the MLP has no biases".into());
        }
        if let Some(i) = said.width.filter(|i| *i != inter) {
            self.layer_no(l, format!("intermediate_size says {i}, and the MLP is {inter} wide"));
        }
        Ffn::Mlp(Mlp { act, gated, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None })
    }
}
