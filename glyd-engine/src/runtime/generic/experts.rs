//! The experts' recogniser: a router `M.gate.weight` [experts, hidden] beside experts under `M.experts.`, each a gated MLP of the MLPs' activation (a
//! tensor an expert's matrix, or the layer's experts stacked as `gate_up_proj` and `down_proj`), and a shared expert with its sigmoid gate where the
//! checkpoint has them; the experts' count, width, the layers that have them and the router's options the config's.

use super::super::describe::Source;
use super::super::kinds::*;
use super::options;
use super::{Feed, Find, Layer, Reading, Recogniser};
use serde_json::Value;

pub(super) const RECOGNISER: Recogniser = Recogniser {
    kind: "experts with a router: a softmax or sigmoid router, gated experts, a shared expert with its gate",
    claims: "LAYER.M.gate.weight [experts, hidden]; LAYER.M.experts.E.(gate|up)_proj.weight [width, hidden] and down_proj.weight [hidden, width], or \
             LAYER.M.experts.gate_up_proj [experts, 2 width, hidden] and down_proj [experts, hidden, width]; LAYER.M.shared_expert(s).(gate|up|down)_proj.weight, \
             LAYER.M.shared_expert_gate.weight [1, hidden]",
    keys: &[
        "num_experts",
        "num_local_experts",
        "n_routed_experts",
        "num_experts_per_tok",
        "num_experts_per_token",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "norm_topk_prob",
        "scoring_func",
        "routed_scaling_factor",
        "decoder_sparse_step",
        "mlp_only_layers",
        "mlp_layer_types",
    ],
    takes: &[TAKEN_SOFTMAX, TAKEN_STACKED],
};

pub(super) const TAKEN_SOFTMAX: &str = "the router's scores are the softmax of its logits: the config names no score function";
const TAKEN_STACKED: &str = "a layer's experts stacked as `gate_up_proj` hold each expert's gate rows, then its up rows (transformers' fused experts)";

/// The routers' options as the config says them.
pub(super) struct MoeSaid {
    top_k: usize,
    renorm: bool,
    score: RouterScore,
    /// The score is the softmax because the config names none (`TAKEN_SOFTMAX`).
    pub score_taken: bool,
    scale: f32,
}

/// The experts' roles under their layer, in the order of `names::part::QWEN_MOE`.
pub(super) fn roles(layer: &Layer, m: &str, experts: usize, stacked: bool, shared: Option<&(String, usize, bool)>) -> Vec<(String, Source)> {
    let t = |r: String| Source::Tensor(layer.name(&r));
    let mut v = vec![("router".to_string(), t(format!("{m}.gate.weight")))];
    if stacked {
        v.push(("experts_gate_up".into(), t(format!("{m}.experts.gate_up_proj"))));
        v.push(("experts_down".into(), t(format!("{m}.experts.down_proj"))));
    } else {
        let each = |parts: &[&str]| -> Vec<Vec<String>> {
            (0..experts).map(|e| parts.iter().map(|p| layer.name(&format!("{m}.experts.{e}.{p}_proj.weight"))).collect()).collect()
        };
        v.push(("experts_gate_up".into(), Source::Experts(each(&["gate", "up"]))));
        v.push(("experts_down".into(), Source::Experts(each(&["down"]))));
    }
    if let Some((s, _, gate)) = shared {
        for (role, p) in [("shared_gate", "gate_proj"), ("shared_up", "up_proj"), ("shared_down", "down_proj")] {
            v.push((role.into(), Source::Tensor(format!("{}{s}.{p}.weight", layer.at))));
        }
        if *gate {
            v.push(("shared_router".into(), t(format!("{m}.shared_expert_gate.weight"))));
        }
    }
    v
}

impl Reading<'_> {
    /// Layer `l`'s experts, where a router `M.gate.weight` is beside experts under `M.experts.`.
    pub(super) fn experts(&mut self, l: usize, layer: &Layer, d: usize) -> Find<Feed> {
        let routers: Vec<&str> = layer
            .rest
            .keys()
            .filter_map(|r| r.strip_suffix(".gate.weight"))
            .filter(|m| layer.rest.keys().any(|r| r.starts_with(&format!("{m}.experts."))))
            .collect();
        let m = match routers[..] {
            [] => return Find::Absent,
            [m] => m,
            _ => {
                self.layer_no(l, format!("several routers ({})", routers.join(", ")));
                return Find::Found(None);
            }
        };
        let Some((e, rd)) = layer.mat(&format!("{m}.gate.weight")) else {
            self.layer_no(l, format!("{m}.gate: not a matrix"));
            return Find::Found(None);
        };
        if rd != d || e < 2 {
            self.layer_no(l, format!("{m}.gate: [{e}, {rd}], not a router of experts over the hidden width {d}"));
            return Find::Found(None);
        }
        let stacked = layer.rest.contains_key(format!("{m}.experts.gate_up_proj").as_str());
        let width = if stacked {
            match (layer.shape(&format!("{m}.experts.gate_up_proj")), layer.shape(&format!("{m}.experts.down_proj"))) {
                (Some(&[n, gu, c]), Some(&[n2, c2, w])) if n == e && n2 == e && c == d && c2 == d && gu == 2 * w => w,
                _ => {
                    self.layer_no(l, format!("{m}.experts: gate_up_proj and down_proj not [{e}, 2 width, {d}] and [{e}, {d}, width]"));
                    return Find::Found(None);
                }
            }
        } else {
            let Some((w, _)) = layer.mat(&format!("{m}.experts.0.gate_proj.weight")) else {
                self.layer_no(l, format!("{m}.experts.0: no gate_proj (each expert a gated MLP)"));
                return Find::Found(None);
            };
            for x in 0..e {
                let ok = layer.mat(&format!("{m}.experts.{x}.gate_proj.weight")) == Some((w, d))
                    && layer.mat(&format!("{m}.experts.{x}.up_proj.weight")) == Some((w, d))
                    && layer.mat(&format!("{m}.experts.{x}.down_proj.weight")) == Some((d, w));
                if !ok {
                    self.layer_no(l, format!("{m}.experts.{x}: not gate_proj, up_proj [{w}, {d}] and down_proj [{d}, {w}] as expert 0's"));
                    return Find::Found(None);
                }
            }
            w
        };
        // (a shared expert beside them, with its gate where it has one)
        let mut shared = None;
        for s in ["shared_expert", "shared_experts"] {
            let at = format!("{m}.{s}");
            if let (Some((sw, sd)), Some(u), Some(dn)) =
                (layer.mat(&format!("{at}.gate_proj.weight")), layer.mat(&format!("{at}.up_proj.weight")), layer.mat(&format!("{at}.down_proj.weight")))
            {
                if sd != d || u != (sw, d) || dn != (d, sw) {
                    self.layer_no(l, format!("{at}: not a gated MLP over the hidden width"));
                    return Find::Found(None);
                }
                let gate = match layer.shape(&format!("{m}.shared_expert_gate.weight")) {
                    None => false,
                    Some(s) if s == [1, d] => true,
                    Some(s) => {
                        self.layer_no(l, format!("{m}.shared_expert_gate: {s:?}, not [1, {d}]"));
                        return Find::Found(None);
                    }
                };
                shared = Some((at, sw, gate));
            }
        }
        Find::Found(Some(Feed::Moe { at: m.to_string(), experts: e, width, stacked, shared }))
    }

    /// The experts' keys held to the tensors: their count, their width, which layers have them.
    pub(super) fn experts_keys(&mut self, feeds: &[Option<&Feed>]) {
        let moe: Vec<(usize, usize, usize)> = feeds
            .iter()
            .enumerate()
            .filter_map(|(l, f)| if let Some(Feed::Moe { experts, width, .. }) = f { Some((l, *experts, *width)) } else { None })
            .collect();
        let sparse: Vec<bool> = feeds.iter().map(|f| matches!(f, Some(Feed::Moe { .. }))).collect();
        let counted: Vec<(&str, usize)> = ["num_experts", "num_local_experts", "n_routed_experts"]
            .iter()
            .filter_map(|k| match self.k.opt_usize(k) {
                Ok(n) => n.map(|n| (*k, n)),
                Err(e) => {
                    self.no.push(e.msg);
                    None
                }
            })
            .collect();
        for &(l, e, w) in &moe {
            if !counted.iter().any(|(_, n)| *n == e) {
                self.layer_no(
                    l,
                    format!("{e} experts, where the config counts {}", if counted.is_empty() { "none".to_string() } else { format!("{counted:?}") }),
                );
            }
            if let Ok(Some(said)) = self.k.opt_usize("moe_intermediate_size") {
                if said != w {
                    self.layer_no(l, format!("experts of width {w}, where moe_intermediate_size says {said}"));
                }
            }
        }
        if moe.is_empty() && counted.iter().any(|(_, n)| *n > 0) {
            self.no.push(format!("the config counts experts ({counted:?}) and the checkpoint has none"));
        }
        // (which layers are sparse, where the config says it: transformers' `mlp_only_layers` and `decoder_sparse_step` of Qwen's MoE classes, or a list a
        // layer, held to the tensors)
        let only: Option<Vec<usize>> =
            self.k.raw("mlp_only_layers").and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect());
        let step = self.k.opt_usize("decoder_sparse_step").ok().flatten();
        if only.is_some() || step.is_some() {
            let step = step.unwrap_or(1).max(1);
            let has = !moe.is_empty() || counted.iter().any(|(_, n)| *n > 0);
            for (l, s) in sparse.iter().enumerate() {
                let want = has && !only.as_ref().is_some_and(|o| o.contains(&l)) && (l + 1) % step == 0;
                if want != *s {
                    self.layer_no(l, format!("mlp_only_layers and decoder_sparse_step make it {}, the checkpoint {}", word(want), word(*s)));
                }
            }
        }
        if let Some(v) = self.k.raw("mlp_layer_types") {
            match v.as_array().filter(|a| a.len() == sparse.len()) {
                Some(a) => {
                    for (l, (x, s)) in a.iter().zip(&sparse).enumerate() {
                        let want = match x.as_str() {
                            Some("sparse") => true,
                            Some("dense") => false,
                            _ => {
                                self.no.push(format!("mlp_layer_types[{l}] = {x}: not sparse or dense"));
                                continue;
                            }
                        };
                        if want != *s {
                            self.layer_no(l, format!("mlp_layer_types makes it {}, the checkpoint {}", word(want), word(*s)));
                        }
                    }
                }
                None => self.no.push(format!("mlp_layer_types = {v}: not a list a layer")),
            }
        }
        fn word(sparse: bool) -> &'static str {
            if sparse {
                "experts"
            } else {
                "an MLP"
            }
        }
    }

    /// The routers' options, from the config.
    pub(super) fn moe(&mut self, feeds: &[Option<&Feed>]) -> MoeSaid {
        let any = feeds.iter().flatten().any(|f| matches!(f, Feed::Moe { .. }));
        let mut s = MoeSaid { top_k: 0, renorm: true, score: RouterScore::Softmax, score_taken: false, scale: 1.0 };
        if let Ok(Some(w)) = self.k.opt_usize("shared_expert_intermediate_size") {
            for f in feeds.iter().flatten() {
                if let Feed::Moe { shared: Some((at, sw, _)), .. } = f {
                    if *sw != w {
                        self.no.push(format!("{at}: {sw} wide, where shared_expert_intermediate_size says {w}"));
                        break;
                    }
                }
            }
        }
        let top = ["num_experts_per_tok", "num_experts_per_token"].iter().find_map(|k| self.k.opt_usize(k).ok().flatten());
        let renorm = self.flag("norm_topk_prob");
        let score = self.k.str("scoring_func").ok().flatten();
        let scale = self.k.opt_f64("routed_scaling_factor").ok().flatten();
        if !any {
            return s;
        }
        match top {
            Some(k) if k > 0 => s.top_k = k,
            _ => self.no.push("num_experts_per_tok: the config does not say how many experts a token takes".into()),
        }
        // (the renormalization: the config's, else the family's options file's; the two must agree where both say it)
        s.renorm = match (renorm, self.o.router_renorm.as_ref().map(|r| r.is)) {
            (Some(r), Some(o)) if r != o => {
                self.no.push(format!("norm_topk_prob = {r}, and the family's options file says router_renorm = {o}"));
                r
            }
            (Some(r), _) => r,
            (None, Some(o)) => {
                self.used("router_renorm", o.to_string());
                o
            }
            (None, None) if s.top_k == 1 => true,
            (None, None) => {
                self.no.push(format!(
                    "norm_topk_prob: whether the chosen experts' weights are divided by their sum, the config does not say and the readers' defaults differ{}",
                    options::add("router_renorm")
                ));
                true
            }
        };
        s.score = match score {
            None => {
                s.score_taken = true;
                RouterScore::Softmax
            }
            Some("softmax") => RouterScore::Softmax,
            Some("sigmoid") => RouterScore::Sigmoid,
            Some(x) => {
                self.no.push(format!("scoring_func = {x}: a router score this reading does not take"));
                RouterScore::Softmax
            }
        };
        s.scale = scale.unwrap_or(1.0) as f32;
        s
    }

    /// A layer's experts as a kind, the router's options the config's.
    pub(super) fn moe_of(&mut self, experts: usize, stacked: bool, shared: Option<&(String, usize, bool)>, act: Act, said: &MoeSaid) -> Ffn {
        if stacked {
            self.taken.insert(TAKEN_STACKED);
        }
        let router = Router {
            score: said.score,
            logit_scale: 1.0,
            bias: false,
            groups: None,
            top_k: said.top_k,
            renorm: said.renorm,
            scale: said.scale,
            hash: false,
            routers: 1,
            expert_scale: false,
            bias_on_logits: false,
            groups_zero: false,
            learned_scale: false,
            rounded: false,
            capacity: None,
        };
        Ffn::Moe(Moe {
            router,
            experts,
            expert: Mlp::gated(act),
            shared: shared.map(|_| Mlp::gated(act)),
            shared_gate: shared.is_some_and(|s| s.2),
            latent: None,
            shared_average: false,
            experts_from: None,
            zero_experts: 0,
            input_of: None,
            sink: 0,
            conv: None,
            out_norm: None,
        })
    }
}
