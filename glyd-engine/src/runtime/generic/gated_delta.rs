//! Gated DeltaNet's recogniser: a linear attention of one decay a value head under `M.` (the Qwen3.5 layout's `linear_attn`): its queries', keys' and
//! values' product `in_proj_qkv`, the output gate's `in_proj_z`, beta's `in_proj_b` and the decay's `in_proj_a`, the short convolution `conv1d` over the
//! queries, keys and values, `A_log` and `dt_bias` a value head, the gated norm `norm` of a value head's width, and `out_proj`. Its heads and widths are
//! the config's `linear_*` keys, held to the shapes; which layers are linear is `layer_types` ("linear_attention"), or every layer but each
//! `full_attention_interval`-th. What the files do not settle (the output gate's activation where `output_gate_type` is unsaid, where it rounds inside)
//! is the family's options file's.

use super::super::describe::{act, Source};
use super::super::kinds::*;
use super::options::{self, LinearRounding as Rounds};
use super::{Layer, MixKind, Reading, Recogniser};

pub(super) const RECOGNISER: Recogniser = Recogniser {
    kind: "Gated DeltaNet: a linear attention of one decay a value head",
    claims: "LAYER.M.in_proj_qkv.weight [2 kh kd + vh vd, hidden], LAYER.M.in_proj_z.weight [vh vd, hidden], LAYER.M.in_proj_b.weight and in_proj_a.weight \
             [vh, hidden], LAYER.M.conv1d.weight [2 kh kd + vh vd, 1, conv], LAYER.M.A_log and LAYER.M.dt_bias [vh], LAYER.M.norm.weight [vd], \
             LAYER.M.out_proj.weight [hidden, vh vd]",
    keys: &[
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "output_gate_type",
        "mamba_ssm_dtype",
        "full_attention_interval",
    ],
    takes: &[TAKEN_DELTA],
};

pub(super) const TAKEN_DELTA: &str = "a Gated DeltaNet's decay is -exp(A_log) softplus(a + dt_bias), its queries and keys l2-normed, its convolution's output \
                                      through SiLU, its products' rows the queries', then the keys', then the values', its state f32: the readers of these names \
                                      (transformers' Qwen3.5 and Qwen3-Next classes, vLLM's, llama.cpp's) all read them so";

/// A layer's Gated DeltaNet as its tensors make it: its module under the layer.
pub(super) struct Delta {
    m: String,
}

impl Delta {
    /// Its roles under the layer, in the order of `names::part::QWEN_LINEAR` (the norm before it aside).
    pub(super) fn roles(&self) -> Vec<(&'static str, String)> {
        let m = &self.m;
        [
            ("qkv", "in_proj_qkv.weight"),
            ("gate", "in_proj_z.weight"),
            ("beta", "in_proj_b.weight"),
            ("decay", "in_proj_a.weight"),
            ("conv", "conv1d.weight"),
            ("a_log", "A_log"),
            ("dt_bias", "dt_bias"),
            ("norm", "norm.weight"),
            ("o", "out_proj.weight"),
        ]
        .into_iter()
        .map(|(role, r)| (role, format!("{m}.{r}")))
        .collect()
    }
}

/// The Gated DeltaNet's numbers from the config: key heads, value heads, a key head's and a value head's width, the convolution's taps.
pub(super) struct DeltaNumbers {
    kh: usize,
    vh: usize,
    kd: usize,
    vd: usize,
    conv: usize,
}

/// Whether a layer's tensors hold a Gated DeltaNet: a module with `in_proj_qkv`.
pub(super) fn is_delta(layer: &Layer) -> bool {
    layer.rest.keys().any(|r| r.ends_with(".in_proj_qkv.weight"))
}

impl Reading<'_> {
    /// The Gated DeltaNet's numbers, where some layer holds one (each key's refusal said where the config does not say it).
    pub(super) fn delta_numbers(&mut self, any: bool) -> Option<DeltaNumbers> {
        if !any {
            for key in RECOGNISER.keys.iter().filter(|k| k.starts_with("linear_")) {
                if self.k.raw(key).is_some() {
                    self.no.push(format!("{key}: a linear attention's, and no layer holds one"));
                }
            }
            return None;
        }
        let (kh, vh, kd, vd, conv) = (
            self.need("linear_num_key_heads"),
            self.need("linear_num_value_heads"),
            self.need("linear_key_head_dim"),
            self.need("linear_value_head_dim"),
            self.need("linear_conv_kernel_dim"),
        );
        let n = DeltaNumbers { kh: kh?, vh: vh?, kd: kd?, vd: vd?, conv: conv? };
        if n.kh == 0 || n.vh % n.kh != 0 {
            self.no.push(format!("linear_num_value_heads {} over linear_num_key_heads {}: not a whole number of value heads a key head", n.vh, n.kh));
            return None;
        }
        Some(n)
    }

    /// Layer `l`'s Gated DeltaNet, its shapes held to the config's numbers.
    pub(super) fn delta(&mut self, l: usize, layer: &Layer, d: usize, n: &DeltaNumbers) -> Option<Delta> {
        let modules: Vec<&str> = layer.rest.keys().filter_map(|r| r.strip_suffix(".in_proj_qkv.weight")).collect();
        let [m] = modules[..] else {
            self.layer_no(l, format!("several linear attentions ({})", modules.join(", ")));
            return None;
        };
        let (kh, vh, kd, vd, conv) = (n.kh, n.vh, n.kd, n.vd, n.conv);
        let qkv = 2 * kh * kd + vh * vd;
        let want: [(&str, Vec<usize>); 9] = [
            ("in_proj_qkv.weight", vec![qkv, d]),
            ("in_proj_z.weight", vec![vh * vd, d]),
            ("in_proj_b.weight", vec![vh, d]),
            ("in_proj_a.weight", vec![vh, d]),
            ("conv1d.weight", vec![qkv, 1, conv]),
            ("A_log", vec![vh]),
            ("dt_bias", vec![vh]),
            ("norm.weight", vec![vd]),
            ("out_proj.weight", vec![d, vh * vd]),
        ];
        for (r, s) in &want {
            let have = layer.shape(&format!("{m}.{r}"));
            if have != Some(&s[..]) {
                let had = have.map_or("none".to_string(), |h| format!("{h:?}"));
                self.layer_no(l, format!("{m}.{r}: {had}, where {kh} key heads of {kd} and {vh} value heads of {vd} make {s:?}"));
                return None;
            }
        }
        Some(Delta { m: m.to_string() })
    }

    /// The Gated DeltaNet as a kind, its options the config's and the family's (`Linear`); None where one is not settled (said).
    pub(super) fn delta_kind(&mut self, n: &DeltaNumbers, eps: f32) -> Option<Linear> {
        // (its state: f32, as every reader keeps it; a config that says another type is refused)
        if let Some(v) = self.k.raw("mamba_ssm_dtype").filter(|v| v.as_str() != Some("float32")) {
            self.no.push(format!("mamba_ssm_dtype = {v}: a linear attention's state kept in another type than f32, which this reading does not take"));
        }
        let gate = match (self.k.str("output_gate_type"), &self.o.linear_gate) {
            (Ok(Some(a)), o) => match act(a) {
                Ok(x) if o.as_ref().is_none_or(|o| act(&o.is).ok() == Some(x)) => Some(x),
                Ok(_) => {
                    self.no.push(format!("output_gate_type = {a:?}, and the family's options file says linear_gate = {:?}", o.as_ref().map(|o| &o.is)));
                    None
                }
                Err(e) => {
                    self.no.push(format!("output_gate_type: {}", e.msg));
                    None
                }
            },
            (Ok(None), Some(o)) => act(&o.is).ok(),
            (Ok(None), None) => {
                self.no.push(format!(
                    "output_gate_type: the activation of a Gated DeltaNet's output gate, the config does not say{}",
                    options::add("linear_gate")
                ));
                None
            }
            (Err(e), _) => {
                self.no.push(e.msg);
                None
            }
        };
        let rounding = match &self.o.linear_rounding {
            Some(r) if r.is == Rounds::Stored => Some(LinearRounding::Stored),
            Some(_) => Some(LinearRounding::F32),
            None => {
                self.no.push(format!(
                    "where a linear attention rounds to the stored type inside, its readers' arithmetic, which no file says{}",
                    options::add("linear_rounding")
                ));
                None
            }
        };
        Some(Linear {
            kind: LinearKind::GatedDeltaNet,
            k_heads: n.kh,
            v_heads: n.vh,
            k_dim: n.kd,
            v_dim: n.vd,
            conv: n.conv,
            decay: Decay::Softplus,
            gate_act: gate?,
            norm_eps: eps,
            state_f32: true,
            rounding: rounding?,
        })
    }

    /// Each layer's mixer by the config, held to the checkpoint's (`kinds`: what each layer's tensors are): `layer_types` (read by the attention's
    /// options: "linear_attention" a Gated DeltaNet, "conv" a short convolution, else an attention), or every layer but each
    /// `full_attention_interval`-th linear, which `layer_types` must agree with where both are said.
    pub(super) fn mixer_layers(&mut self, types: Option<&[String]>, kinds: &[MixKind]) {
        let interval = match self.k.opt_usize("full_attention_interval") {
            Ok(i) => i,
            Err(e) => {
                self.no.push(e.msg);
                return;
            }
        };
        let by_interval: Option<Vec<MixKind>> = match interval {
            Some(0) => {
                self.no.push("full_attention_interval = 0: no layer of full attention".into());
                return;
            }
            Some(i) => Some((0..kinds.len()).map(|l| if (l + 1) % i != 0 { MixKind::Delta } else { MixKind::Attention }).collect()),
            None => None,
        };
        let of = |s: &String| match s.as_str() {
            "linear_attention" => MixKind::Delta,
            "conv" => MixKind::Conv,
            _ => MixKind::Attention,
        };
        let by_types: Option<Vec<MixKind>> = types.map(|t| t.iter().map(of).collect());
        if let (Some(a), Some(b)) = (&by_interval, &by_types) {
            if a != b {
                self.no.push("full_attention_interval and layer_types place the linear layers differently".into());
                return;
            }
        }
        let Some(said) = by_types.or(by_interval) else {
            if kinds.iter().any(|k| *k != MixKind::Attention) {
                self.no.push("which layers are linear attentions or convolutions, the config does not say (layer_types, full_attention_interval)".into());
            }
            return;
        };
        for (l, &is) in kinds.iter().enumerate() {
            if said[l] != is {
                self.layer_no(l, format!("the config makes it {}, the checkpoint {}", said[l].said(), is.said()));
            }
        }
    }
}

/// The roles of a layer's linear attention as `Source`s under the layer.
pub(super) fn sources(layer: &Layer, d: &Delta) -> Vec<(String, Source)> {
    d.roles().into_iter().map(|(role, r)| (role.to_string(), Source::Tensor(layer.name(&r)))).collect()
}
