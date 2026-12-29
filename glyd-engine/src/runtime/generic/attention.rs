//! The attention's recogniser: a module of `q_proj`, `k_proj`, `v_proj` and `o_proj` (their biases where the checkpoint has them), queries and keys
//! normed a head where it has `q_norm` and `k_norm` of a head's width, a learned sink a head where it has `sinks`. Its heads, key-value heads and head
//! width are the config's, held to the products' rows; its rotary is the config's (`rope_parameters`, one or one a layer type, or `rope_theta`,
//! `rope_scaling` and `partial_rotary_factor`), its windows `sliding_window` on the layers `layer_types` names sliding. An output gate in the queries'
//! product where the config says one (`attn_output_gate`): its form is the family's options file's (`attention_gate`).

use super::super::describe::{rope, standard_rope};
use super::super::kinds::*;
use super::options::{self, AttentionGate, Turns};
use super::{what_of, Layer, Reading, Recogniser};
use serde_json::{Map, Value};

pub(super) const RECOGNISER: Recogniser = Recogniser {
    kind: "attention: q, k, v and o products, with their biases, q and k norms a head and sinks where they are there",
    claims: "LAYER.M.q_proj.weight [heads x head_dim, hidden], LAYER.M.k_proj.weight and v_proj.weight [kv_heads x head_dim, hidden], \
             LAYER.M.o_proj.weight [hidden, heads x head_dim]; their .bias, LAYER.M.q_norm.weight and k_norm.weight [head_dim], LAYER.M.sinks [heads]",
    keys: &[
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "kv_channels",
        "attention_bias",
        "attn_output_gate",
        "use_attention_gate",
        "use_qk_norm",
        "rope_parameters",
        "rope_scaling",
        "rope_theta",
        "partial_rotary_factor",
        "layer_types",
        "sliding_window",
        "use_sliding_window",
        "max_window_layers",
    ],
    takes: &[TAKEN_ROTARY, TAKEN_WINDOW],
};

pub(super) const TAKEN_ROTARY: &str =
    "the rotary's pairs are (i, i + d/2), transformers' rotate_half, as every reader of the Hugging Face layout of these names turns them";
pub(super) const TAKEN_WINDOW: &str =
    "a sliding layer's query sees `sliding_window` positions, its own among them, as the written builders of these keys read them (readers differ by one position)";

/// A layer's attention as its tensors make it: its key-value heads, a value head's width, biases, q and k norms, sinks, and its roles' tensors under the
/// layer (in the order of `names::part::ATTN`).
pub(super) struct Attention {
    kv: usize,
    v_head: usize,
    bias: bool,
    o_bias: bool,
    qk: bool,
    sinks: bool,
    /// A gate of one value a head, its own product (`gate_proj` [heads, hidden]: LFM's).
    head_gate: bool,
    pub roles: Vec<(&'static str, String)>,
}

/// What every layer's attention must have alike: (key-value heads, a value head's width, biases, an output bias, q and k norms, sinks, a gate a head).
pub(super) type Shape = (usize, usize, bool, bool, bool, bool, bool);

/// The attention's numbers from the config: its heads, key-value heads and head width, and its output gate in the queries' product where it has one.
pub(super) struct Numbers {
    pub heads: usize,
    pub kv: usize,
    pub hd: usize,
    pub gate: Option<OutGate>,
}

/// The attention's options from the config: each layer's window and rotary, and the keys that restate its tensors.
pub(super) struct Options {
    /// `layer_types`, where the config lists them.
    pub types: Option<Vec<String>>,
    pub windows: Vec<Option<usize>>,
    pub ropes: Ropes,
    bias_said: Option<bool>,
    qk_said: Option<bool>,
    gate_said: Option<bool>,
}

/// Each layer's rotary: one for every layer (`uniform`), or one a layer type (`each`, with the full layers' as `full`).
pub(super) struct Ropes {
    /// Each layer's, none for a linear attention's.
    each: Vec<Option<Rope>>,
    pub full: Option<Rope>,
    uniform: Option<Rope>,
}

impl Ropes {
    pub(super) fn first(&self) -> Option<&Rope> {
        self.uniform.as_ref().or(self.each.iter().flatten().next())
    }
    /// Layer `l`'s.
    fn at(&self, l: usize) -> Option<&Rope> {
        self.uniform.as_ref().or(self.each.get(l).and_then(Option::as_ref))
    }
}

impl Reading<'_> {
    /// The attention's numbers, held to the products' rows: the head width (`head_dim`, else hidden over heads) and the key-value heads.
    pub(super) fn attention_numbers(&mut self, d: usize, heads: usize) -> Option<Numbers> {
        let hd = match self.k.opt_usize("head_dim") {
            Ok(Some(h)) if h > 0 => h,
            Ok(Some(_)) => {
                self.no.push("head_dim: zero".into());
                return None;
            }
            Ok(None) if d % heads == 0 => d / heads,
            Ok(None) => {
                self.no.push(format!("head_dim: not said, and hidden_size {d} is not a multiple of {heads} heads"));
                return None;
            }
            Err(e) => {
                self.no.push(e.msg);
                return None;
            }
        };
        let kv = match self.k.opt_usize("num_key_value_heads") {
            Ok(Some(n)) if n > 0 => n,
            Ok(Some(_)) => {
                self.no.push("num_key_value_heads: zero".into());
                return None;
            }
            Ok(None) => heads,
            Err(e) => {
                self.no.push(e.msg);
                return None;
            }
        };
        // (Megatron's name of the head width, which a config may restate: held to it)
        match self.k.opt_usize("kv_channels") {
            Ok(Some(c)) if c != hd => self.no.push(format!("kv_channels = {c} beside heads of {hd}: the head width said twice, differently")),
            Err(e) => self.no.push(e.msg),
            _ => {}
        }
        // (an output gate in the queries' product: there where the config says it, or where it says nothing and the family's options file gives its form;
        // a gate whose form is not settled is refused, the reading going on to say what else it finds)
        let in_query = OutGate { act: Act::Sigmoid, from: GateFrom::InQuery, norm: None };
        let gate = match (self.flag("attn_output_gate"), self.o.attention_gate.as_ref().map(|g| g.is)) {
            (Some(false), Some(AttentionGate::SigmoidInQuery)) => {
                self.no.push("attn_output_gate is false, and the family's options file gives the attention's gate (attention_gate)".into());
                None
            }
            (Some(true), Some(AttentionGate::SigmoidAHead)) => {
                self.no.push("attn_output_gate is true (a gate in the queries' product), and the family's options file says a gate a head".into());
                None
            }
            (Some(false) | None, None) | (_, Some(AttentionGate::SigmoidAHead)) => None,
            (Some(true), None) => {
                self.no.push(format!(
                    "attn_output_gate is true: the gate's rows in the queries' product and its activation, which no file says{}",
                    options::add("attention_gate")
                ));
                Some(in_query)
            }
            (Some(true) | None, Some(AttentionGate::SigmoidInQuery)) => {
                self.used("attention_gate", "SigmoidInQuery".into());
                Some(in_query)
            }
        };
        Some(Numbers { heads, kv, hd, gate })
    }

    /// Layer `l`'s attention, its numbers held to the config's.
    pub(super) fn attention(&mut self, l: usize, layer: &Layer, d: usize, n: &Numbers) -> Option<Attention> {
        let (heads, hd, kv_said) = (n.heads, n.hd, n.kv);
        let modules: Vec<&str> = layer.rest.keys().filter_map(|r| r.strip_suffix(".q_proj.weight")).collect();
        let m = match modules[..] {
            [m] => m.to_string(),
            [] => {
                self.layer_no(l, "no attention of q, k, v and o products (q_proj)".into());
                return None;
            }
            _ => {
                self.layer_no(l, format!("several attentions ({})", modules.join(", ")));
                return None;
            }
        };
        let mat = |r: &str| layer.mat(&format!("{m}.{r}"));
        let (Some(q), Some(k), Some(v), Some(o)) = (mat("q_proj.weight"), mat("k_proj.weight"), mat("v_proj.weight"), mat("o_proj.weight")) else {
            self.layer_no(l, format!("{m}: not q_proj, k_proj, v_proj and o_proj matrices"));
            return None;
        };
        // (the queries' product holds a gate's rows as well, where the attention has one)
        let rows = heads * hd * if n.gate.is_some() { 2 } else { 1 };
        if q != (rows, d) {
            let gated = if n.gate.is_some() { " and their gates" } else { "" };
            self.layer_no(l, format!("{m}.q_proj: [{}, {}], where {heads} heads of {hd}{gated} over a hidden width of {d} make [{rows}, {d}]", q.0, q.1));
            return None;
        }
        if k.1 != d || k.0 % hd != 0 || k.0 / hd != kv_said || heads % kv_said != 0 {
            self.layer_no(l, format!("{m}.k_proj: [{}, {}], where {kv_said} key-value heads of {hd} make [{}, {d}]", k.0, k.1, kv_said * hd));
            return None;
        }
        if v.1 != d || v.0 % kv_said != 0 || o != (d, heads * (v.0 / kv_said)) {
            self.layer_no(l, format!("{m}.v_proj [{}, {}] and o_proj [{}, {}]: not values of {kv_said} heads read back by {heads}", v.0, v.1, o.0, o.1));
            return None;
        }
        let v_head = v.0 / kv_said;
        let vec_of = |r: &str, n: usize| layer.shape(&format!("{m}.{r}")).map(|s| s == [n]);
        let mut roles: Vec<(&'static str, String)> = Vec::new();
        let biases = [vec_of("q_proj.bias", q.0), vec_of("k_proj.bias", k.0), vec_of("v_proj.bias", v.0)];
        let bias = match biases {
            [None, None, None] => false,
            [Some(true), Some(true), Some(true)] => true,
            _ => {
                self.layer_no(l, format!("{m}: biases on some of q, k and v, or not of their widths"));
                return None;
            }
        };
        let o_bias = match vec_of("o_proj.bias", d) {
            None => false,
            Some(true) => true,
            Some(false) => {
                self.layer_no(l, format!("{m}.o_proj.bias: not of the hidden width"));
                return None;
            }
        };
        for (role, r, on) in [("q", "q_proj.weight", true), ("q_bias", "q_proj.bias", bias), ("k", "k_proj.weight", true), ("k_bias", "k_proj.bias", bias)]
            .into_iter()
            .chain([("v", "v_proj.weight", true), ("v_bias", "v_proj.bias", bias), ("o", "o_proj.weight", true), ("o_bias", "o_proj.bias", o_bias)])
        {
            if on {
                roles.push((role, format!("{m}.{r}")));
            }
        }
        // (queries and keys normed a head: both, each of a head's width)
        let qk = match (vec_of("q_norm.weight", hd), vec_of("k_norm.weight", hd)) {
            (None, None) => false,
            (Some(true), Some(true)) => {
                roles.push(("q_norm", format!("{m}.q_norm.weight")));
                roles.push(("k_norm", format!("{m}.k_norm.weight")));
                true
            }
            _ => {
                self.layer_no(l, format!("{m}: q and k norms not both of a head's width ({hd}): a norm of another span"));
                return None;
            }
        };
        // (a gate of one value a head, its own product: its form the family's options file's)
        let head_gate = match (layer.mat(&format!("{m}.gate_proj.weight")), self.o.attention_gate.as_ref().map(|g| g.is)) {
            (None, _) => false,
            (Some(g), Some(AttentionGate::SigmoidAHead)) if g == (heads, d) => {
                roles.push(("g", format!("{m}.gate_proj.weight")));
                true
            }
            (Some(g), None) if g == (heads, d) => {
                self.layer_no(
                    l,
                    format!("{m}.gate_proj [{heads}, {d}]: a gate a head, whose activation and place no file says{}", options::add("attention_gate")),
                );
                return None;
            }
            (Some(g), _) => {
                self.layer_no(l, format!("{m}.gate_proj: [{}, {}], not the gate a head the family's options file says ([{heads}, {d}])", g.0, g.1));
                return None;
            }
        };
        let sinks = match vec_of("sinks", heads) {
            None => false,
            Some(true) => {
                roles.push(("sinks", format!("{m}.sinks")));
                true
            }
            Some(false) => {
                self.layer_no(l, format!("{m}.sinks: not one a head"));
                return None;
            }
        };
        Some(Attention { kv: kv_said, v_head, bias, o_bias, qk, sinks, head_gate, roles })
    }

    /// The attention's options: the layer types, each layer's window and rotary, and the keys that restate its tensors (`attention_bias`, `use_qk_norm`).
    /// None where the windows or the rotary are not settled (said); the restating keys are held to each layer's tensors by `attn`.
    pub(super) fn attention_options(&mut self, layers: usize, hd: usize) -> Option<Options> {
        let types = self.layer_types(layers);
        let windows = self.windows(&types, layers);
        let ropes = self.ropes(&types, layers, hd);
        let bias_said = self.flag("attention_bias");
        let qk_said = self.flag("use_qk_norm");
        let gate_said = self.flag("use_attention_gate");
        Some(Options { windows: windows?, ropes: ropes?, bias_said, qk_said, gate_said, types })
    }

    /// Layer `l`'s attention as a kind (`Attn`), its scores times `scale`, held to the first layer's and to the keys that restate it (`first`: the first
    /// layer's shape).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn(&mut self, l: usize, a: &Attention, n: &Numbers, o: &Options, first: &mut Option<Shape>, norm: Norm, scale: f32) -> Attn {
        let this = (a.kv, a.v_head, a.bias, a.o_bias, a.qk, a.sinks, a.head_gate);
        if *first.get_or_insert(this) != this {
            self.layer_no(l, "a layer's attention of other heads, widths, biases or norms than the first layer's: not in the class".into());
        }
        if o.bias_said.is_some_and(|b| b != a.bias) {
            let has = if a.bias { "biases" } else { "none" };
            self.layer_no(l, format!("attention_bias says {}, and the attention has {has}", !a.bias));
        }
        if o.qk_said.is_some_and(|q| q != a.qk) {
            let has = if a.qk { "q and k norms" } else { "none" };
            self.layer_no(l, format!("use_qk_norm says {}, and the attention has {has}", !a.qk));
        }
        if a.head_gate {
            self.used("attention_gate", "SigmoidAHead".into());
        }
        let gated = a.head_gate || n.gate.is_some();
        if let Some(g) = o.gate_said.filter(|g| *g != gated) {
            self.layer_no(l, format!("use_attention_gate says {g}, and the attention has {} gate", if gated { "a" } else { "no" }));
        }
        let rope = o.ropes.at(l).cloned();
        if rope.is_none() {
            self.layer_no(l, "an attention whose layer type has no rotary".into());
        }
        Attn {
            heads: n.heads,
            kv_heads: a.kv,
            head_dim: n.hd,
            v_head_dim: a.v_head,
            window: o.windows[l],
            sinks: a.sinks,
            rope,
            q_norm: a.qk.then_some(norm),
            k_norm: a.qk.then_some(norm),
            v_norm: None,
            gate: if a.head_gate { Some(OutGate { act: Act::Sigmoid, from: GateFrom::Head, norm: None }) } else { n.gate },
            softcap: None,
            bias: a.bias,
            scale,
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::FlashTable,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        }
    }

    /// `layer_types`, where the config lists them: each "full_attention", "sliding_attention", "linear_attention" (a Gated DeltaNet's layer) or "conv" (a
    /// short convolution's).
    pub(super) fn layer_types(&mut self, layers: usize) -> Option<Vec<String>> {
        let v = self.k.raw("layer_types")?;
        let Some(a) = v.as_array() else {
            self.no.push(format!("layer_types = {v}: not a list"));
            return None;
        };
        if a.len() != layers {
            self.no.push(format!("layer_types lists {} layers of {layers}", a.len()));
            return None;
        }
        let mut out = Vec::new();
        for (l, x) in a.iter().enumerate() {
            match x.as_str() {
                Some(s @ ("full_attention" | "sliding_attention" | "linear_attention" | "conv")) => out.push(s.to_string()),
                _ => {
                    self.no.push(format!("layer_types[{l}] = {x}: a layer of another kind than an attention over the whole context or a window"));
                    return None;
                }
            }
        }
        Some(out)
    }

    /// Each layer's window: none, or `sliding_window` on the layers `layer_types` names sliding. A window the config does not place is refused.
    fn windows(&mut self, types: &Option<Vec<String>>, layers: usize) -> Option<Vec<Option<usize>>> {
        let window = match self.k.opt_usize("sliding_window") {
            Ok(w) => w,
            Err(e) => {
                self.no.push(e.msg);
                return None;
            }
        };
        let on = self.flag("use_sliding_window");
        // (an earlier class's key that places windows by layer number: read where nothing else places them, and then refused)
        let max_window_layers = self.k.raw("max_window_layers").is_some();
        let sliding: Vec<bool> = types.as_ref().map_or(vec![false; layers], |t| t.iter().map(|s| s == "sliding_attention").collect());
        let any = sliding.iter().any(|s| *s);
        if on == Some(false) {
            if any {
                self.no.push("use_sliding_window is false and layer_types names sliding layers: whether they are windowed, the readers differ".into());
                return None;
            }
            return Some(vec![None; layers]);
        }
        match (window, types.is_some(), any) {
            (_, true, false) | (None, false, _) => Some(vec![None; layers]),
            (Some(w), true, true) => Some(sliding.iter().map(|s| s.then_some(w)).collect()),
            (None, true, true) => {
                self.no.push("layer_types names sliding layers and sliding_window is not said".into());
                None
            }
            (Some(_), false, _) => {
                let how = if max_window_layers { "no layer_types (max_window_layers is an earlier class's placing)" } else { "no layer_types" };
                self.no.push(format!("sliding_window is said and {how}: which layers are windowed, the readers differ"));
                None
            }
        }
    }

    /// A rotary's parameters `m` with the turning of a partial rotary of the default type settled: which channels of a head turn and at which exponents,
    /// which its readers differ on (transformers' default turns the first share of the head at exponents over that share; its "proportional", and LFM's
    /// own code, pairs the whole head and turns the first share of the pairs at exponents over the whole head). The family's options file says which
    /// (`rotary.turns`); unsaid, refused.
    fn turns(&mut self, mut m: Map<String, Value>) -> Option<Map<String, Value>> {
        let partial = m.get("partial_rotary_factor").and_then(Value::as_f64).unwrap_or(1.0);
        let ty = m.get("rope_type").or(m.get("type")).and_then(Value::as_str).unwrap_or("default");
        if partial >= 1.0 || ty != "default" {
            return Some(m);
        }
        match self.o.rotary.as_ref().and_then(|r| r.is.turns) {
            Some(Turns::First) => {}
            Some(Turns::Proportional) => {
                m.insert("rope_type".into(), Value::from("proportional"));
            }
            None => {
                self.no.push(format!(
                    "a rotary of the default type on {partial} of a head (partial_rotary_factor): which channels turn and at which exponents, the readers \
                     differ{}",
                    options::add("rotary.turns")
                ));
                return None;
            }
        }
        self.used_rotary();
        Some(m)
    }

    /// The family's rotary option, taken.
    fn used_rotary(&mut self) {
        if let Some(r) = self.o.rotary.as_ref().map(|r| r.is) {
            self.used("rotary", format!("{r:?}"));
        }
    }

    /// Each layer's rotary (`Ropes`), from the config's keys as transformers' config classes make them: one rotary, or one a layer type.
    fn ropes(&mut self, types: &Option<Vec<String>>, layers: usize, hd: usize) -> Option<Ropes> {
        let tc = &self.c.text;
        let given = |key: &str| tc.get(key).filter(|v| !v.is_null());
        for key in ["rope_parameters", "rope_scaling", "rope_theta", "partial_rotary_factor"] {
            self.k.raw(key);
        }
        let max_pos = self.k.opt_usize("max_position_embeddings").ok().flatten();
        let what = what_of(self.c).to_string();
        let params = given("rope_parameters").and_then(Value::as_object).filter(|o| !o.is_empty());
        let typed = params.is_some_and(|o| o.values().all(Value::is_object));
        if typed {
            let o = params.cloned().unwrap_or_default();
            if let Some(other) = o.keys().find(|t| !matches!(t.as_str(), "full_attention" | "sliding_attention")) {
                self.no.push(format!("rope_parameters.{other}: not a layer type (full_attention, sliding_attention)"));
                return None;
            }
            if ["rope_scaling", "rope_theta", "partial_rotary_factor"].iter().any(|k| given(k).is_some()) {
                self.no.push(
                    "rope_theta, rope_scaling or partial_rotary_factor beside rope_parameters of each layer type: which a layer takes, the readers differ"
                        .into(),
                );
                return None;
            }
            let of = |r: &mut Self, ty: &str| -> Option<Rope> {
                let m = r.turns(o.get(ty).and_then(Value::as_object)?.clone())?;
                match rope(&m, hd, max_pos, &format!("{what} rope_parameters.{ty}")) {
                    Ok(x) => Some(x),
                    Err(e) => {
                        r.no.push(e.msg);
                        None
                    }
                }
            };
            let (full, sliding) = (of(self, "full_attention"), of(self, "sliding_attention"));
            let each: Vec<String> = types.clone().unwrap_or_else(|| vec!["full_attention".into(); layers]);
            let mut v = Vec::new();
            for (l, ty) in each.iter().enumerate() {
                if ty == "linear_attention" || ty == "conv" {
                    v.push(None);
                    continue;
                }
                match if ty == "full_attention" { &full } else { &sliding } {
                    Some(r) => v.push(Some(r.clone())),
                    None => {
                        self.no.push(format!("layer {l} is {ty} and rope_parameters has no {ty}"));
                        return None;
                    }
                }
            }
            return Some(Ropes { each: v, full, uniform: None });
        }
        // (one rotary: transformers' standardization of `rope_scaling`, `rope_parameters`, `rope_theta` and `partial_rotary_factor`; its base must be said)
        let theta_in = |key: &str| given(key).and_then(Value::as_object).and_then(|o| o.get("rope_theta")).filter(|v| !v.is_null()).and_then(Value::as_f64);
        let thetas: Vec<f64> =
            [theta_in("rope_scaling"), theta_in("rope_parameters"), given("rope_theta").and_then(Value::as_f64)].into_iter().flatten().collect();
        if thetas.is_empty() {
            self.no.push("the rotary's base: the config names none (rope_theta), and the readers' defaults differ".into());
            return None;
        }
        if thetas.windows(2).any(|w| w[0] != w[1]) {
            self.no.push(format!("the rotary's base is said twice, differently ({thetas:?})"));
            return None;
        }
        // (the share of a head the rotary turns: the config's, else the family's options file's; the two must agree where both say it)
        let partial_in = |key: &str| given(key).and_then(Value::as_object).and_then(|o| o.get("partial_rotary_factor")).and_then(Value::as_f64);
        let said = partial_in("rope_scaling").or(partial_in("rope_parameters")).or(given("partial_rotary_factor").and_then(Value::as_f64));
        let partial = self.o.rotary.as_ref().and_then(|r| r.is.partial);
        match (said, partial) {
            (Some(s), Some(p)) if s != p => {
                self.no.push(format!("partial_rotary_factor = {s}, and the family's options file says rotary.partial = {p}"));
                return None;
            }
            (None, Some(_)) => self.used_rotary(),
            _ => {}
        }
        let m = self.turns(standard_rope(tc, partial))?;
        match rope(&m, hd, max_pos, &format!("{what} rope")) {
            Ok(r) => Some(Ropes { each: Vec::new(), full: None, uniform: Some(r) }),
            Err(e) => {
                self.no.push(e.msg);
                None
            }
        }
    }
}
