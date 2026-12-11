//! The short convolution's recogniser: LFM's gated short convolution under `M.` (`conv`): one product `in_proj` [3 hidden, hidden] of B, C and x, the
//! convolution `conv` [hidden, 1, taps] a channel, and `out_proj` [hidden, hidden], with their biases where the checkpoint has them. Its taps are the
//! tensor's (`conv_L_cache` held to them), its biases the tensors' (`conv_bias` held to them); which layers are convolutions is `layer_types` ("conv").

use super::super::describe::Source;
use super::super::kinds::ShortConv;
use super::{Layer, Reading, Recogniser};

pub(super) const RECOGNISER: Recogniser = Recogniser {
    kind: "the gated short convolution: B, C and x of one product, C times the convolution of B x",
    claims: "LAYER.M.in_proj.weight [3 hidden, hidden], LAYER.M.conv.weight [hidden, 1, taps], LAYER.M.out_proj.weight [hidden, hidden]; their .bias \
             [3 hidden], [hidden] and [hidden] where it has them",
    keys: &["conv_L_cache", "conv_bias"],
    takes: &[TAKEN_CONV],
};

pub(super) const TAKEN_CONV: &str = "a short convolution's in_proj rows are B, then C, then x; its output is C times the causal convolution of B x (no \
                                     activation), through out_proj: LFM's code, and every reader of these names, reads them so";

/// A layer's short convolution as its tensors make it: its module under the layer, its taps, whether it has biases.
pub(super) struct Conv {
    m: String,
    pub conv: ShortConv,
}

impl Conv {
    /// Its roles under the layer, in the order of `names::part::LFM_CONV` (the norms aside).
    pub(super) fn roles(&self) -> Vec<(&'static str, String)> {
        let m = &self.m;
        [
            ("in", "in_proj.weight"),
            ("in_bias", "in_proj.bias"),
            ("conv", "conv.weight"),
            ("conv_bias", "conv.bias"),
            ("o", "out_proj.weight"),
            ("o_bias", "out_proj.bias"),
        ]
        .into_iter()
        .filter(|(role, _)| self.conv.bias || !role.ends_with("_bias"))
        .map(|(role, r)| (role, format!("{m}.{r}")))
        .collect()
    }
}

/// Whether a layer's tensors hold a short convolution: a module with `conv` beside `in_proj`.
pub(super) fn is_conv(layer: &Layer) -> bool {
    layer.rest.keys().filter_map(|r| r.strip_suffix(".conv.weight")).any(|m| layer.rest.contains_key(format!("{m}.in_proj.weight").as_str()))
}

impl Reading<'_> {
    /// Layer `l`'s short convolution, its shapes held to the hidden width and to the config's keys.
    pub(super) fn short_conv(&mut self, l: usize, layer: &Layer, d: usize) -> Option<Conv> {
        let modules: Vec<&str> = layer
            .rest
            .keys()
            .filter_map(|r| r.strip_suffix(".conv.weight"))
            .filter(|m| layer.rest.contains_key(format!("{m}.in_proj.weight").as_str()))
            .collect();
        let [m] = modules[..] else {
            self.layer_no(l, format!("several short convolutions ({})", modules.join(", ")));
            return None;
        };
        let taps = match layer.shape(&format!("{m}.conv.weight")) {
            Some(&[c, 1, t]) if c == d && t > 0 => t,
            s => {
                self.layer_no(l, format!("{m}.conv: {s:?}, not [{d}, 1, taps]"));
                return None;
            }
        };
        if layer.mat(&format!("{m}.in_proj.weight")) != Some((3 * d, d)) || layer.mat(&format!("{m}.out_proj.weight")) != Some((d, d)) {
            self.layer_no(l, format!("{m}: in_proj and out_proj not [{}, {d}] and [{d}, {d}]", 3 * d));
            return None;
        }
        let biases = [("in_proj.bias", 3 * d), ("conv.bias", d), ("out_proj.bias", d)].map(|(r, n)| layer.shape(&format!("{m}.{r}")).map(|s| s == [n]));
        let bias = match biases {
            [None, None, None] => false,
            [Some(true), Some(true), Some(true)] => true,
            _ => {
                self.layer_no(l, format!("{m}: biases on some of in_proj, conv and out_proj, or not of their widths"));
                return None;
            }
        };
        // (the keys restate the tensors: held to them)
        match self.k.opt_usize("conv_L_cache") {
            Ok(Some(n)) if n != taps => self.layer_no(l, format!("conv_L_cache says {n}, and the convolution has {taps} taps")),
            Err(e) => self.no.push(e.msg),
            _ => {}
        }
        if let Some(b) = self.flag("conv_bias").filter(|b| *b != bias) {
            self.layer_no(l, format!("conv_bias says {b}, and the convolution has {} biases", if bias { "" } else { "no" }));
        }
        self.taken.insert(TAKEN_CONV);
        Some(Conv { m: m.to_string(), conv: ShortConv { taps, bias } })
    }
}

/// The roles of a layer's short convolution as `Source`s under the layer.
pub(super) fn sources(layer: &Layer, c: &Conv) -> Vec<(String, Source)> {
    c.roles().into_iter().map(|(role, r)| (role.to_string(), Source::Tensor(layer.name(&r)))).collect()
}
