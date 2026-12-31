//! config.json parsed once (R3a, #136): `ModelConfig` holds the top level and the text model's keys (a multimodal release's `text_config`), which family the engine
//! tells the model apart as, and the keys the families share typed (`Shared`, serde), with their aliases in one place. The planner (`plan::Shape`), the refusals
//! (`support::family`) and the description builder (`describe`) read a model through it; a family's own keys stay in the text model's map, which the builder
//! reads key by key and names any it does not know.

use crate::ffi::{err, Error, Result};
use crate::support::Family;
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::path::Path;

/// A width that a few configs give per layer (vLLM's Nemotron-H reads `intermediate_size` as a list).
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum Width {
    One(usize),
    PerLayer(Vec<usize>),
}

/// What a release says of its stored format (`quantization_config`): the method and, for compressed-tensors, its format, and the routed experts' dtype where the
/// release names it here (DeepSeek-V4.1's) and not at the top (DeepSeek-V4's).
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct Quant {
    pub quant_method: Option<String>,
    pub format: Option<String>,
    pub expert_dtype: Option<String>,
}

/// Shared keys a family gives under a name of its own, each read as the shared one where the config does not give that (`Shared`): LongCat-Flash's
/// `num_layers` (a layer of five blocks, two attentions in it), `moe_topk`, `expert_ffn_hidden_size` and `ffn_hidden_size`; Inkling's `model_max_length`
/// (transformers' `attribute_map` reads it as `max_position_embeddings`).
const SHARED_ALSO: [(&str, &str); 5] = [
    ("num_hidden_layers", "num_layers"),
    ("num_experts_per_tok", "moe_topk"),
    ("moe_intermediate_size", "expert_ffn_hidden_size"),
    ("intermediate_size", "ffn_hidden_size"),
    ("max_position_embeddings", "model_max_length"),
];

/// The keys the families share, typed: the text model's, else the top level's (and `quantization_config` the top level's first, where releases put it;
/// a key a family names otherwise, `SHARED_ALSO`'s, where it gives no other). A key of another type than its field's is an error that names it.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct Shared {
    pub model_type: Option<String>,
    pub hidden_size: Option<usize>,
    pub num_hidden_layers: Option<usize>,
    pub vocab_size: Option<usize>,
    pub num_attention_heads: Option<usize>,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    pub intermediate_size: Option<Width>,
    pub max_position_embeddings: Option<usize>,
    pub tie_word_embeddings: Option<bool>,
    pub sliding_window: Option<usize>,
    pub layer_types: Option<Vec<String>>,
    /// Nemotron-H's layer pattern, a character a layer.
    pub hybrid_override_pattern: Option<String>,
    pub attn_output_gate: Option<bool>,
    pub global_head_dim: Option<usize>,
    pub num_global_key_value_heads: Option<usize>,
    // latent attention
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: Option<usize>,
    pub qk_nope_head_dim: Option<usize>,
    pub qk_rope_head_dim: Option<usize>,
    pub v_head_dim: Option<usize>,
    /// a sparse attention's indexer (GLM-5.3's, DeepSeek-V4's): its heads' width
    pub index_head_dim: Option<usize>,
    // linear attention and Mamba-2
    pub linear_num_key_heads: Option<usize>,
    pub linear_key_head_dim: Option<usize>,
    pub linear_num_value_heads: Option<usize>,
    pub linear_value_head_dim: Option<usize>,
    pub mamba_num_heads: Option<usize>,
    pub mamba_head_dim: Option<usize>,
    pub ssm_state_size: Option<usize>,
    pub n_groups: Option<usize>,
    // mixtures of experts: the count and the experts a token under each family's name
    pub num_experts: Option<usize>,
    pub num_local_experts: Option<usize>,
    pub n_routed_experts: Option<usize>,
    pub num_experts_per_tok: Option<usize>,
    pub num_experts_per_token: Option<usize>,
    pub moe_intermediate_size: Option<usize>,
    pub shared_expert_intermediate_size: Option<usize>,
    pub moe_shared_expert_intermediate_size: Option<usize>,
    pub n_shared_experts: Option<usize>,
    pub first_k_dense_replace: Option<usize>,
    /// The width the routed experts read where it is not the hidden size, under each family's name.
    pub moe_latent_size: Option<usize>,
    pub routed_expert_hidden_size: Option<usize>,
    pub moe_hidden_size: Option<usize>,
    pub expert_dtype: Option<String>,
    pub quantization_config: Option<Quant>,
    // draft layers
    pub mtp_num_hidden_layers: Option<usize>,
    pub num_nextn_predict_layers: Option<usize>,
}

impl Shared {
    /// The routed experts: the largest of the families' names for them (0: none).
    pub fn experts(&self) -> usize {
        [self.num_experts, self.num_local_experts, self.n_routed_experts].into_iter().flatten().max().unwrap_or(0)
    }

    /// The experts a token takes.
    pub fn top_k(&self) -> usize {
        [self.num_experts_per_tok, self.num_experts_per_token].into_iter().flatten().max().unwrap_or(0)
    }

    /// The experts' width where they run in a latent (the Nemotron-H layout's `moe_latent_size`, Kimi-K3's `routed_expert_hidden_size`, Muse Spark's `moe_hidden_size`).
    pub fn latent(&self) -> Option<usize> {
        self.moe_latent_size.or(self.routed_expert_hidden_size).or(self.moe_hidden_size)
    }

    /// The draft layers the checkpoint holds (`mtp_num_hidden_layers`, DeepSeek's `num_nextn_predict_layers`).
    pub fn mtp_layers(&self) -> usize {
        self.mtp_num_hidden_layers.or(self.num_nextn_predict_layers).unwrap_or(0)
    }
}

/// A key that a reader tells apart missing, null and given (`Option` takes null as missing): a field of a family's keys, `#[serde(default)]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Given<T> {
    #[default]
    Missing,
    Null,
    Some(T),
}

impl<T: Clone> Given<T> {
    /// The value where one is given.
    pub fn value(&self) -> Option<T> {
        match self {
            Given::Some(v) => Some(v.clone()),
            _ => None,
        }
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Given<T> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        Option::<T>::deserialize(d).map(|o| o.map_or(Given::Null, Given::Some))
    }
}

/// The wrapper whose releases hold the text model's config under `llm_config` (Nemotron 3.5 Super-VL's and Bolt's `nemotron_h_omni`; transformers' class
/// reads the key as `text_config`'s older name).
pub const LLM_CONFIG_WRAPPER: &str = "nemotron_h_omni";

/// A config.json, parsed once.
#[derive(Clone, Debug)]
pub struct ModelConfig {
    /// The top level, and the text model's keys (`text_config`; a policy's vision-language model's, `vlm_config`'s `text_config`, where the top level has
    /// none: Alpamayo 2's; the top level's where there is none).
    pub top: Map<String, Value>,
    pub text: Map<String, Value>,
    /// Whether the text model is a `text_config` (a multimodal release).
    pub nested: bool,
    /// `architectures[0]`, the top level's `model_type` and the text model's ("" where a config has none).
    pub arch: String,
    pub model_type: String,
    pub text_type: String,
    pub shared: Shared,
    /// For a config no description builder takes: what its checkpoint's tensors said, read by structure (`generic::recognise`), where a caller read them
    /// (`with_files`). The family and the description then follow it (`family`, `describe::describe_config`).
    pub files: Option<std::sync::Arc<super::generic::FromFiles>>,
    /// Whether the checkpoint names the text model's tensors as its multimodal wrapper does (`WRAPPED`) though the config is the text model's alone, where a
    /// caller read their names (`with_names`, `load`): a text model saved from its wrapper. The prefix then follows the tensors (`prefix`).
    pub wrapped: bool,
}

/// What a multimodal wrapper's text model's tensor names begin with, as transformers saves it.
pub const WRAPPED: &str = "model.language_model.";

/// `T` from the object `m`; an error names the key whose value is not of its type.
fn typed<T: DeserializeOwned>(m: &Map<String, Value>, what: &str) -> Result<T> {
    let all = Value::Object(m.clone());
    T::deserialize(&all).map_err(|e| {
        let key = m.iter().find(|(k, v)| T::deserialize(&Value::Object(Map::from_iter([((*k).clone(), (*v).clone())]))).is_err());
        match key {
            Some((k, v)) => Error(format!("{what}: {k} = {v}: {e}")),
            None => Error(format!("{what}: {e}")),
        }
    })
}

impl ModelConfig {
    /// Whether it is the config `o` in all that is read of it: every key, and what was read of its files, which is one reading or none.
    pub(crate) fn same(&self, o: &ModelConfig) -> bool {
        // (`shared`, `nested` and the types are read from the keys)
        let files = match (&self.files, &o.files) {
            (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        files && (self.nested, self.wrapped) == (o.nested, o.wrapped) && self.arch == o.arch && self.top == o.top && self.text == o.text
    }

    /// `dir`'s config.json.
    pub fn load(dir: &Path) -> Result<ModelConfig> {
        ModelConfig::load_or_name(dir).map_err(|e| e.0)
    }

    /// `load`, where a config whose keys do not parse is an error with the family its names tell (None where it has no text, or none of them), for a caller that
    /// says what a release of one family is missing: the file is read once.
    pub fn load_or_name(dir: &Path) -> std::result::Result<ModelConfig, (Error, Option<Family>)> {
        let p = dir.join("config.json");
        let text = std::fs::read_to_string(&p).map_err(|e| (Error(format!("{}: {e}", p.display())), None))?;
        ModelConfig::parse(&text).map(|c| c.with_files_in(dir).with_names_in(dir)).map_err(|e| (e.context(p.display()), family_of(&text)))
    }

    /// A config.json's text.
    pub fn parse(text: &str) -> Result<ModelConfig> {
        #[cfg(test)]
        PARSES.with(|n| n.set(n.get() + 1));
        let v: Value = serde_json::from_str(text).map_err(|e| Error(format!("config.json: {e}")))?;
        ModelConfig::from_value(&v)
    }

    pub fn from_value(v: &Value) -> Result<ModelConfig> {
        let top = v.as_object().ok_or_else(|| Error("config.json is not an object".into()))?.clone();
        // (a driving policy's vision-language model, Alpamayo 2's: its text model the `text_config` of its `vlm_config`, beside an action expert of its own)
        let vlm_text = top.get("vlm_config").and_then(|v| v.get("text_config"));
        // (the Nemotron omni wrapper's releases name the text model `llm_config`, the key transformers reads as `text_config`)
        let llm = top.get("llm_config").filter(|_| top.get("model_type").and_then(Value::as_str) == Some(LLM_CONFIG_WRAPPER));
        let (text, nested) = match (top.get("text_config").or(llm), vlm_text) {
            (Some(Value::Object(t)), _) => (t.clone(), true),
            (Some(_), _) => return err("config.json: text_config is not an object"),
            (None, Some(Value::Object(t))) => (t.clone(), true),
            (None, Some(_)) => return err("config.json: vlm_config's text_config is not an object"),
            (None, None) => (top.clone(), false),
        };
        let s = |m: &Map<String, Value>, k: &str| m.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        let arch = top.get("architectures").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str).unwrap_or("").to_string();
        // (the shared keys: the text model's over the top level's, a null not hiding the top level's; the release's format the top level's first)
        let mut merged = top.clone();
        merged.extend(text.iter().filter(|(_, v)| !v.is_null()).map(|(k, v)| (k.clone(), v.clone())));
        if let Some(q) = top.get("quantization_config").filter(|q| !q.is_null()) {
            merged.insert("quantization_config".into(), q.clone());
        }
        // (a shared key under a family's own name, where the config does not give the shared one: LongCat-Flash's layers (each five blocks), experts a
        // token and widths)
        for (key, own) in SHARED_ALSO {
            if !merged.contains_key(key) {
                if let Some(v) = merged.get(own).cloned() {
                    merged.insert(key.into(), v);
                }
            }
        }
        // (a Nemotron-H config that lists its layers' types and does not count them, Nemotron 3.5 Super-VL's `llm_config`: the count is the list's, as
        // the family's class takes it)
        // (and a puzzle config's `block_configs`, a dict a layer, where it has no list of types: Nemotron 3.5 Bolt's release has both and no count)
        if !merged.contains_key("num_hidden_layers") {
            let list = |k: &str| text.get(k).and_then(Value::as_array).map(Vec::len);
            if let Some(n) = list("layers_block_type").or_else(|| list("block_configs")) {
                merged.insert("num_hidden_layers".into(), n.into());
            }
        }
        let shared = typed(&merged, "config.json")?;
        Ok(ModelConfig { arch, model_type: s(&top, "model_type"), text_type: s(&text, "model_type"), shared, top, text, nested, files: None, wrapped: false })
    }

    /// The text model's tensor names' prefix as transformers saves the model: `model.language_model.` under a `text_config`, `vlm.model.language_model.`
    /// under a policy's `vlm_config` (Alpamayo 2's), else `model.`; `model.language_model.` too where the checkpoint of a config that is the text model's
    /// alone names its tensors so (`wrapped`).
    pub fn prefix(&self) -> &'static str {
        match (self.nested, self.top.contains_key("text_config")) {
            (true, false) => "vlm.model.language_model.",
            (true, true) => WRAPPED,
            (false, _) if self.wrapped => WRAPPED,
            // (a dense model saved as its base model alone, its architecture `...Model` with no head: an embedding release's, whose names have no prefix)
            (false, _) if self.is_dense() && self.arch.ends_with("Model") => "",
            (false, _) => "model.",
        }
    }

    /// The family the engine tells this model apart as (`support::TABLE`), None where it is none of them. A model no builder takes whose files were
    /// recognised (`with_files`) is a family of described layers (`Family::Layers`): its description is the whole of it.
    pub fn family(&self) -> Option<Family> {
        family_by(&self.arch, &self.model_type, self.nested.then_some(self.text_type.as_str())).or_else(|| self.recognised().then_some(Family::Layers))
    }

    /// Whether the model was recognised from its files (`generic::LABEL`): no builder takes it, and its checkpoint's tensors are of the class the generic
    /// reading takes.
    pub fn recognised(&self) -> bool {
        self.files.as_deref().is_some_and(|f| f.described().is_some())
    }

    /// The config with what the checkpoint's tensors `t` say, where no builder takes it (`generic::when_no_builder`); as it is elsewhere.
    pub fn with_files(mut self, t: &super::generic::Tensors) -> ModelConfig {
        if self.files.is_none() {
            self.files = super::generic::when_no_builder(&self, t).map(std::sync::Arc::new);
        }
        self
    }

    /// The config with the prefix its checkpoint's tensor names `names` have, where it is the text model's alone (`wrapped`): the wrapper's where the first
    /// layer is named under it and none is under `model.`; as it is elsewhere.
    pub fn with_names<'a>(mut self, names: impl IntoIterator<Item = &'a str>) -> ModelConfig {
        if !self.nested && !self.wrapped {
            let mut under = false;
            for n in names {
                match n.strip_prefix(WRAPPED) {
                    Some(r) => under |= r.starts_with("layers.0."),
                    None if n.starts_with("model.layers.0.") => return self,
                    None => {}
                }
            }
            self.wrapped = under;
        }
        self
    }

    /// `with_names` of the checkpoint or save in `dir`: a save's matrices by its glyd.json, else the safetensors' index or headers (no weights are read).
    pub fn with_names_in(self, dir: &Path) -> ModelConfig {
        if self.nested || self.wrapped {
            return self;
        }
        // (the index's text and the save's, not parsed: a large model's names tens of thousands of tensors, and one name is asked for)
        let says = |p: std::path::PathBuf| {
            let t = std::fs::read_to_string(p).ok()?;
            match (t.contains("\"model.layers.0."), t.contains(&format!("\"{WRAPPED}layers.0."))) {
                (false, false) => None,
                (own, under) => Some(under && !own),
            }
        };
        let of_files = || says(dir.join("glyd.json")).or_else(|| glyd_gpu::safetensors::index_of(dir).and_then(says));
        match of_files() {
            Some(wrapped) => ModelConfig { wrapped, ..self },
            None => match crate::sizes::Table::from_dir(dir) {
                Ok(t) => self.with_names(t.rows.iter().map(|r| r.name.as_str())),
                Err(_) => self,
            },
        }
    }

    /// `with_files` of the safetensors in `dir` (their headers: no weights are read), where no builder takes the config: a checkpoint in the Hub's form,
    /// or a save (glyd.json) of a model recognised from its files, whose release's tensors it keeps (`generic::SOURCE_TENSORS`); as it is elsewhere.
    pub fn with_files_in(self, dir: &Path) -> ModelConfig {
        if self.files.is_some() || !super::generic::no_builder(&self) {
            return self;
        }
        let table = match dir.join("glyd.json").exists() {
            true => crate::sizes::Table::read(&dir.join(super::generic::SOURCE_TENSORS)),
            false => crate::sizes::Table::from_dir(dir).ok(),
        };
        match table {
            Some(t) => self.with_files(&super::generic::of_table(&t)),
            None => self,
        }
    }

    /// Whether the text model is one of the types the description builder's `llama` reading takes: the plain dense kind.
    pub fn is_dense(&self) -> bool {
        super::describe::LLAMA.contains(&self.text_type.as_str())
    }

    /// A key's number (an integer or not), the top level's first, else the text model's.
    pub fn num(&self, key: &str) -> Option<usize> {
        self.top.get(key).or(self.text.get(key))?.as_u64().map(|x| x as usize)
    }

    /// The model's layers as the planner, the packer and the loaders count them (`num_hidden_layers`; a family's own name for them where it has one,
    /// `SHARED_ALSO`: LongCat-Flash's `num_layers`, each layer five blocks; a Nemotron-H config's list of its layers where it does not count them). The one
    /// reading of the count: nothing that needs it asks for the key by name.
    pub fn layers(&self) -> Option<usize> {
        self.num("num_hidden_layers").or(self.shared.num_hidden_layers)
    }

    /// `dir`'s generation_config.json, where it has one.
    pub fn generation(dir: &Path) -> Option<String> {
        std::fs::read_to_string(dir.join("generation_config.json")).ok()
    }

    /// A family's reader of the model in `dir`, from this one parse of its config.json: `of` takes the parse, the file's path for the words of an error and the
    /// generation_config.json beside it.
    pub fn read<T>(dir: &Path, of: impl FnOnce(&ModelConfig, &str, Option<&str>) -> Result<T>) -> Result<T> {
        ModelConfig::load(dir)?.read_with(dir, of)
    }

    /// `read` from a config.json parsed already (`dir`'s): the file is not read again.
    pub fn read_with<T>(&self, dir: &Path, of: impl FnOnce(&ModelConfig, &str, Option<&str>) -> Result<T>) -> Result<T> {
        of(self, &dir.join("config.json").display().to_string(), ModelConfig::generation(dir).as_deref())
    }
}

#[cfg(test)]
thread_local! {
    /// The config.json texts this thread has parsed (`parses`): a product path's test counts them.
    static PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The texts this thread has parsed as a `ModelConfig` so far.
#[cfg(all(test, feature = "dev"))]
pub(crate) fn parses() -> usize {
    PARSES.with(std::cell::Cell::get)
}

/// A family by the names a release's config gives its architecture and model type (and its text model's, `nested`), in the order the engine has always asked
/// them. One rule for every reader: the refusals, the loaders and each family's own parser.
fn family_by(arch: &str, model_type: &str, nested: Option<&str>) -> Option<Family> {
    let (a, m) = (arch, model_type);
    Some(match () {
        _ if a == "MuseSparkForConditionalGeneration" => Family::Muse,
        // (the Kimi-K3 layout: a multimodal wrapper over a `kimi_linear` text model, whatever model type the wrapper's release gives itself: kimi_k3, kimi_k31)
        _ if nested == Some("kimi_linear") => Family::Kimi,
        _ if a == "Glm5NextForConditionalGeneration" => Family::Glm,
        // (A.X-K2 beside it: DeepSeek-V3.2's layers as GLM-5.3 has them, with a gated norm and the queries and their gate in one product; dots3.note's text
        // model too, its latent attention of two sorts, indexed or sliding)
        _ if m == "glm_moe_dsa" || m == "axk2" || m == "dots3_note" || m == "dots3_note_text" => Family::GlmDsa,
        // (Mistral Large by its text model's type, in the vision-language wrapper `mistral_large4` or alone: before the plain dense kind, which `mistral` is)
        _ if nested.unwrap_or(m) == "mistral_large4_text" => Family::MistralLarge,
        // (Ling by its text model's type, in the vision-language wrapper `bailing_moe_v3_vl` or alone)
        _ if nested.unwrap_or(m) == "bailing_hybrid" => Family::Ling,
        // (AliceAI beside it: groups of layers of the Kimi delta attention closed by an attention, with experts, penguin on the dynamic route by its description)
        _ if m == "alice_ai" => Family::Ling,
        // (Inkling 2 beside them: an attention and experts on the normed depth mix, its block attention residuals, penguin on the dynamic route by its
        // description; its Mini size, `inkling2_loop`, with it: the same layers, its middle ones looped)
        _ if matches!(m, "inkling2" | "inkling2_text" | "inkling2_loop" | "inkling2_loop_text") => Family::Ling,
        // (LongCat-Flash by its architecture: its configs name no model type; Flash-Lite beside it, the same layers after a hashed n-gram
        // embedding averaged with the word one, the embedding's own operations; Flash-Lite-Sparse's architecture describes no layers and is no family)
        _ if a == "LongcatFlashForCausalLM" || a == "LongcatFlashNgramForCausalLM" => Family::LongCat,
        _ if a == "NemotronHForCausalLM" => Family::NemotronH,
        // (Nemotron 3.5 Super-VL by its wrapper's type over a `nemotron_h` text model: the same layers, its tensors under `language_model.`)
        _ if m == LLM_CONFIG_WRAPPER && nested == Some("nemotron_h") => Family::NemotronH,
        // (a puzzle Nemotron-H, alone or under the wrapper (Nemotron 3.5 Bolt's): the same layers, each mixture-of-experts layer its own count of
        // experts, their width and how many a token takes, as its `block_configs` say a layer)
        _ if a == "NemotronHPuzzleForCausalLM" && m == "nemotron_h_puzzle" => Family::NemotronH,
        _ if m == LLM_CONFIG_WRAPPER && nested == Some("nemotron_h_puzzle") => Family::NemotronH,
        _ if m == "deepseek_v4" => Family::DeepSeekV4,
        _ if m == "deepseek_v41" => Family::DeepSeekV41,
        _ if m == "ernie5_5_moe" => Family::Ernie,
        // (Hy4's first release beside it, alone or under its wrapper: the same layers with an indexer of a key a token whose trailing channels turn)
        _ if m == "hy_v4_flash" || m == "hy_v4" || m == "hy_v4_vl" => Family::Hunyuan,
        _ if m == "qwen4_exp" => Family::FlashNext,
        // (Qwen4, the release of the preview's layers, by its wrapper's type or its text model's alone: a row of its own)
        _ if m == "qwen4_moe" || nested.unwrap_or(m) == "qwen4_moe_text" => Family::Qwen4,
        _ if m.starts_with("gemma4") || nested.is_some_and(|t| t.starts_with("gemma4")) => Family::Gemma4,
        // (the plain dense kind: every model type the description builder's `llama` reading takes, whatever the release calls its architecture)
        _ if super::describe::LLAMA.contains(&nested.unwrap_or(m)) => Family::Qwen3,
        // (LLaDA2 beside them, by its architecture: a text diffusion model, its description the whole of it)
        _ if a == crate::runtime::describe::LLADA2 => Family::Layers,
        // (the families a description is the whole of: Domyn Edge, Granite Swash, Mellum 2, ..., MiniMax M3 by its wrapper's model type)
        _ if crate::runtime::describe::LAYERS.contains(&m) => Family::Layers,
        // (Intern-S2-Mobius by its text model's type: the Qwen3.5 layout with its routed experts in banks several layers read)
        _ if nested == Some("interns2_mobius_text") => Family::Qwen35,
        // (MiniCPM-V by its wrapper's model type: its text model the Qwen3.5 layout's, dense or with experts)
        _ if crate::runtime::describe::MINICPM_V.contains(&m) => Family::Qwen35,
        // (the Qwen3.5 layout, dense or with experts: one family, its loader the one for both, src/dynamic/qwen35.rs)
        _ if matches!(a, "Qwen3_5ForCausalLM" | "Qwen3_5ForConditionalGeneration" | "Qwen3_5MoeForCausalLM" | "Qwen3_5MoeForConditionalGeneration") => {
            Family::Qwen35
        }
        _ => return None,
    })
}

/// The family of a config.json's text, None where it is none the engine tells apart or the text is no JSON object. Only the names are read: a key of
/// another type than the shared keys' is the parse's to name (`ModelConfig::parse`), not a reason to see another family.
pub fn family_of(text: &str) -> Option<Family> {
    let v: Value = serde_json::from_str(text).ok()?;
    let s = |v: &Value, k: &str| v.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let arch = v.get("architectures").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str).unwrap_or("");
    let llm = v.get("llm_config").filter(|_| s(&v, "model_type") == LLM_CONFIG_WRAPPER);
    let nested = v.get("text_config").or(llm).filter(|t| t.is_object()).map(|t| s(t, "model_type"));
    family_by(arch, &s(&v, "model_type"), nested.as_deref())
}

/// A key's number (an integer or not), else an error that names it: the families' parsers' reading of a float (`rms_norm_eps`, `rope_theta`).
pub fn num(v: &Value, what: &str) -> Result<f64> {
    v.as_f64().ok_or_else(|| Error(format!("config.json: {what}: not a number")))
}

/// An array of unsigned integers, else None.
pub fn u64s(v: &Value) -> Option<Vec<u64>> {
    v.as_array()?.iter().map(Value::as_u64).collect()
}

/// The end-of-sequence ids: generation_config.json's (a number or a list) where it gives any, else the config object's (`config`: the top level, or the text
/// model's).
pub fn eos_ids(config: &Map<String, Value>, generation: Option<&str>) -> Vec<i64> {
    let of = |v: Option<&Value>| match v {
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_i64).collect(),
        Some(x) => x.as_i64().into_iter().collect(),
        None => Vec::new(),
    };
    let g: Option<Value> = generation.and_then(|g| serde_json::from_str(g).ok());
    let eos: Vec<i64> = of(g.as_ref().and_then(|g| g.get("eos_token_id")));
    if eos.is_empty() {
        of(config.get("eos_token_id"))
    } else {
        eos
    }
}

impl ModelConfig {
    /// A family's own keys of the text model, typed by its reader's struct (`T`, serde, its fields `Option` and `#[serde(default)]`): read from this parse, a key
    /// of another type than its field's an error that names it. The keys the families share are `shared`'s.
    pub fn own<T: DeserializeOwned>(&self, what: &str) -> Result<T> {
        typed(&self.text, what)
    }

    /// Whether the release has a vision tower (`vision_config` at the top level, or in the vision-language model a policy wraps: Alpamayo 2's
    /// `vlm_config`).
    pub fn has_vision(&self) -> bool {
        self.top.get("vision_config").or_else(|| self.top.get("vlm_config")?.get("vision_config")).is_some()
    }

    /// A family's own keys of the top level (a multimodal release's beside its text model), typed as `own`'s.
    pub fn own_top<T: DeserializeOwned>(&self, what: &str) -> Result<T> {
        typed(&self.top, what)
    }

    /// A shared key a family needs: its value, else an error that names it.
    pub fn need(v: Option<usize>, label: &str, k: &str) -> Result<usize> {
        v.ok_or_else(|| Error(format!("{label}: no {k}")))
    }
}

/// A test's config.json parsed (the planner's entry points take a parse, never the text).
#[cfg(test)]
pub(crate) fn mc(text: &str) -> ModelConfig {
    ModelConfig::parse(text).unwrap_or_else(|e| panic!("{}", e.msg))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> String {
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap()
    }

    /// The text model's keys over the top level's, the release's format the top level's; the families' names for one thing read as one.
    #[test]
    fn shared_keys_from_the_text_model_and_the_top() {
        let g = ModelConfig::parse(&fixture("glm5_next_config.json")).unwrap();
        assert_eq!((g.nested, g.prefix(), g.family()), (true, "model.language_model.", Some(Family::Glm)));
        assert_eq!(g.shared.quantization_config.as_ref().and_then(|q| q.quant_method.as_deref()), Some("fp8"));
        assert_eq!((g.shared.experts(), g.shared.top_k(), g.shared.mtp_layers()), (288, 8, 1));
        let kimi = serde_json::from_str::<Value>(&fixture("headers/Kimi-K3.json")).unwrap()["config"].as_str().unwrap().to_string();
        let k = ModelConfig::parse(&kimi).unwrap();
        assert_eq!((k.nested, k.prefix(), k.family(), k.shared.latent()), (true, "model.language_model.", Some(Family::Kimi), Some(3584)));
        // (the plain dense kind is told by the model type the description builder reads, any of them, and not by what a release calls its architecture)
        for model_type in super::super::describe::LLAMA {
            let d = ModelConfig::parse(&format!(r#"{{"architectures": ["AnyNameForCausalLM"], "model_type": "{model_type}"}}"#)).unwrap();
            assert_eq!((d.nested, d.prefix(), d.family()), (false, "model.", Some(Family::Qwen3)), "{model_type}");
        }
        assert_eq!(family_of(r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "other"}"#), None);
        // (a null in the text model does not hide the top level's value)
        let c = ModelConfig::parse(r#"{"tie_word_embeddings": true, "text_config": {"tie_word_embeddings": null, "hidden_size": 8}}"#).unwrap();
        assert_eq!((c.shared.tie_word_embeddings, c.shared.hidden_size), (Some(true), Some(8)));
    }

    /// Every family's own reader takes the one parse (R3a, #136: each `parse` is its `of` on `ModelConfig::parse`, so the two are one path and are not compared
    /// here): each reads its fixture's config, and a shared key of another type that the family does not read itself (`n_groups`, Mamba-2's, set to a word) is
    /// refused by each, named with its value, where all but Nemotron-H's reader once passed it by.
    #[test]
    fn every_family_reads_the_one_parse() {
        fn reads<T>(name: &str, text: &str, parse: fn(&str) -> Result<T>) {
            if let Err(e) = parse(text) {
                panic!("{name}: {}", e.msg);
            }
            let mut v: Value = serde_json::from_str(text).unwrap();
            v["n_groups"] = "eight".into();
            let e = parse(&v.to_string()).err().unwrap_or_else(|| panic!("{name}: n_groups \"eight\" passed by")).msg;
            assert!(e.contains("n_groups = \"eight\""), "{name}: {e}");
        }
        let header = |f: &str| serde_json::from_str::<Value>(&fixture(&format!("headers/{f}"))).unwrap()["config"].as_str().unwrap().to_string();
        let q35 = serde_json::from_str::<Value>(&fixture("qwen35_configs.json")).unwrap()["Qwen/Qwen3.5-0.8B"].to_string();
        // (the plain dense kind's reader, on a shape that is no release's by name: `model_type` is the description builder's input)
        let dense = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 4096, "intermediate_size": 12288, "num_hidden_layers": 36,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936, "max_position_embeddings": 40960, "rms_norm_eps": 1e-6,
            "rope_theta": 1000000, "eos_token_id": 151645}"#;
        reads("plain dense", dense, |t| crate::weights::Config::parse(t, "c", None));
        reads("Qwen3.5", &q35, |t| crate::qwen35::Config35::parse(t, "c", None));
        reads("Gemma 4", &fixture("gemma4_12b_config.json"), |t| crate::gemma4::ConfigG4::parse(t, None, false));
        reads("GLM-5.3-Flash", &fixture("glm5_next_config.json"), |t| crate::glm::ConfigGlm::parse(t, "c", None));
        reads("Kimi-K3", &header("Kimi-K3.json"), |t| crate::kimi::ConfigKimi::parse(t, "c", None));
        reads("DeepSeek-V4", &header("DeepSeek-V4-Flash-0731.json"), |t| crate::deepseek_v4::ConfigV4::parse(t, "c", None));
        #[cfg(feature = "dev")]
        reads("Muse Spark", crate::muse_ref::RANDOM_CONFIG, |t| crate::muse::ConfigMuse::parse(t, "c", None));
        reads("Qwen3.8-Flash-Next", &fixture("qwen4x_config.json"), |t| crate::qwen4x::ConfigQx::parse(t, "c", None));
        // (Nemotron-H reads n_groups itself: refused before as now)
        reads("Nemotron-H", &fixture("nemotron_h_config.json"), |t| crate::nemotron::ConfigNemotronH::parse(t, "c", None));
    }

    /// A number is the top level's, else the text model's; the plain dense kind is the text model's type; a family's reader of a directory takes the one parse.
    #[test]
    fn numbers_kind_and_the_directory_read_from_the_one_parse() {
        let c =
            ModelConfig::parse(r#"{"vocab_size": 5, "model_type": "x", "text_config": {"model_type": "qwen3", "vocab_size": 7, "hidden_size": 8}}"#).unwrap();
        assert_eq!((c.num("vocab_size"), c.num("hidden_size"), c.num("none"), c.is_dense()), (Some(5), Some(8), None, true));
        let dir = std::env::temp_dir().join(format!("glyd-config-read-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type": "other", "vocab_size": 9}"#).unwrap();
        std::fs::write(dir.join("generation_config.json"), "{}").unwrap();
        let seen = ModelConfig::read(&dir, |c, label, generation| Ok((c.num("vocab_size"), label.to_string(), generation.map(str::to_string)))).unwrap();
        assert_eq!(seen, (Some(9), dir.join("config.json").display().to_string(), Some("{}".to_string())));
        std::fs::remove_file(dir.join("config.json")).unwrap();
        assert!(ModelConfig::read(&dir, |c, _, _| Ok(c.num("vocab_size"))).unwrap_err().msg.contains("config.json"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The prefix of a text model's config is its tensors': the wrapper's where the first layer is named under it alone; a wrapper's config keeps its own.
    #[test]
    fn a_text_configs_prefix_is_its_tensors() {
        let text = || ModelConfig::parse(r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}"#).unwrap();
        let (own, under) = ("model.layers.0.mlp.up_proj.weight", "model.language_model.layers.0.mlp.up_proj.weight");
        assert_eq!(text().with_names([under, "lm_head.weight"]).prefix(), "model.language_model.");
        for names in [&[own][..], &[under, own], &["model.language_model.norm.weight"], &[]] {
            assert_eq!(text().with_names(names.iter().copied()).prefix(), "model.", "{names:?}");
        }
        let vl = ModelConfig::parse(r#"{"text_config": {"model_type": "qwen3"}}"#).unwrap().with_names([own]);
        assert_eq!((vl.wrapped, vl.prefix()), (false, "model.language_model."));
    }

    /// A shared key of another type is an error that names the key; a config that is not an object is refused.
    #[test]
    fn a_key_of_another_type_is_named() {
        let e = ModelConfig::parse(r#"{"hidden_size": 8, "num_hidden_layers": "eight"}"#).unwrap_err().msg;
        assert!(e.contains("num_hidden_layers") && e.contains("eight"), "{e}");
        assert!(ModelConfig::parse("[1]").unwrap_err().msg.contains("not an object"));
        assert_eq!(ModelConfig::parse(r#"{"intermediate_size": [1, 2]}"#).unwrap().shared.intermediate_size, Some(Width::PerLayer(vec![1, 2])));
    }
}
