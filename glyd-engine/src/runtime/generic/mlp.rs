//! The MLP's recogniser: `M.down_proj` with `M.up_proj`, and `M.gate_proj` where it is gated (or Meta's names: `M.w2` the down product, `M.w3` the up,
//! `M.w1` the gate), no biases, of the config's `hidden_act` (where the config names none, the family's options file's `activation`) and
//! `intermediate_size` wide where the config says it.

use super::super::describe::{act, Source};
use super::super::kinds::*;
use super::options;
use super::{Feed, Layer, Reading, Recogniser};

pub(super) const RECOGNISER: Recogniser = Recogniser {
    kind: "MLP: gated, or of no gate",
    claims: "LAYER.M.up_proj.weight [width, hidden], LAYER.M.down_proj.weight [hidden, width], LAYER.M.gate_proj.weight [width, hidden] where gated; \
             or LAYER.M.w3.weight, w2.weight and w1.weight",
    keys: &["hidden_act", "intermediate_size", "mlp_bias"],
    takes: &[TAKEN_META],
};

const TAKEN_META: &str =
    "an MLP of w1, w2 and w3 is Meta's names: w1 the gate's product, w3 the up product, w2 the down product, as every reader of them reads them";

/// The names of an MLP's products: Hugging Face's (`gate_proj`, `up_proj`, `down_proj`) or Meta's (`w1`, `w3`, `w2`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Names {
    Hf,
    Meta,
}

impl Names {
    /// The gate's, the up product's and the down product's names under the module.
    fn of(self) -> [&'static str; 3] {
        match self {
            Names::Hf => ["gate_proj", "up_proj", "down_proj"],
            Names::Meta => ["w1", "w3", "w2"],
        }
    }
}

/// The MLP's options as the config says them: whether it has biases (`mlp_bias`), and its width (`intermediate_size`).
pub(super) struct MlpSaid {
    bias: Option<bool>,
    width: Option<usize>,
}

/// The MLP's roles under its layer, in the order of `names::part::MLP`.
pub(super) fn roles(layer: &Layer, m: &str, gated: bool, names: Names) -> Vec<(String, Source)> {
    let t = |r: &str| Source::Tensor(layer.name(&format!("{m}.{r}.weight")));
    let [g, u, d] = names.of();
    let mut v = Vec::new();
    if gated {
        v.push(("gate".to_string(), t(g)));
    }
    v.push(("up".into(), t(u)));
    v.push(("down".into(), t(d)));
    v
}

impl Reading<'_> {
    /// Layer `l`'s MLP: `M.down_proj` with `M.up_proj`, and `M.gate_proj` where it is gated (None where the layer has none: said).
    pub(super) fn mlp(&mut self, l: usize, layer: &Layer, d: usize) -> Option<Feed> {
        let mut mlps: Vec<(&str, Names)> = layer.rest.keys().filter_map(|r| r.strip_suffix(".down_proj.weight")).map(|m| (m, Names::Hf)).collect();
        mlps.extend(layer.rest.keys().filter_map(|r| r.strip_suffix(".w2.weight")).map(|m| (m, Names::Meta)));
        let [(m, names)] = mlps[..] else {
            let said = mlps.iter().map(|x| x.0).collect::<Vec<_>>().join(", ");
            self.layer_no(l, if mlps.is_empty() { "no feed-forward of the class (down_proj)".into() } else { format!("several MLPs ({said})") });
            return None;
        };
        let [g, u, dn] = names.of();
        let mat = |r: &str| layer.mat(&format!("{m}.{r}.weight"));
        let (Some((dd, i)), Some(up)) = (mat(dn), mat(u)) else {
            self.layer_no(l, format!("{m}: {dn} without {u}"));
            return None;
        };
        let gate = mat(g);
        if dd != d || up != (i, d) || gate.is_some_and(|g| g != (i, d)) {
            self.layer_no(l, format!("{m}: not an MLP of width {i} over the hidden width {d}"));
            return None;
        }
        if names == Names::Meta {
            self.taken.insert(TAKEN_META);
        }
        Some(Feed::Dense(m.to_string(), i, gate.is_some(), names))
    }

    /// The activation of the MLPs and of the experts' MLPs: `hidden_act`, else the family's options file's (`activation`); they must agree where both
    /// say it.
    pub(super) fn activation(&mut self) -> Option<Act> {
        let o = self.o.activation.as_ref().map(|a| a.is.clone());
        match self.k.str("hidden_act") {
            Ok(Some(a)) => match (act(a), o.as_deref().map(act)) {
                (Ok(x), Some(Ok(y))) if x != y => {
                    self.no.push(format!("hidden_act = {a:?}, and the family's options file says activation = {:?}", o.unwrap_or_default()));
                    None
                }
                (Ok(a), _) => Some(a),
                (Err(e), _) => {
                    self.no.push(format!("hidden_act: {}", e.msg));
                    None
                }
            },
            Ok(None) => match o.as_deref().map(act) {
                Some(Ok(a)) => {
                    self.used("activation", format!("{a:?}"));
                    Some(a)
                }
                _ => {
                    self.no.push(format!("hidden_act: the config names no activation, and the readers' defaults differ{}", options::add("activation")));
                    None
                }
            },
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
