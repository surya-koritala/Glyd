//! Exact sizes from the files' headers (ROADMAP P2b): every tensor of a checkpoint, by name, type, shape and bytes, from the safetensors headers of a directory or,
//! where the model is not here yet, of the Hub's repo by two ranges a shard (its length, then its JSON): nothing of the weights is downloaded. A table is classified
//! by name into the parts a plan counts (`Part`: the embedding, the head, attention, dense MLPs, routed experts, shared experts, a vision tower, a multi-token-prediction
//! head), kept in the cache by repo and commit, and sizes the dynamic route's layers before its files are local (src/plan.rs `sizing::size_dynamic`) and the planner's shape
//! (`plan::Shape::with_table`) in place of an estimate from config.json.

use crate::hub;
use glyd_gpu::json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The file a planning directory made from a GGUF keeps the file's tensors in (`plan_dir`), as the cache keeps a repo's.
pub const GGUF_TENSORS: &str = "glyd-tensors.json";

/// One tensor of a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub bytes: u64,
}

impl Row {
    /// Weights in the tensor, where its type says (a packed type's, as the release packs them, is not told by its shape: None).
    pub fn params(&self) -> Option<u64> {
        matches!(self.dtype.as_str(), "BF16" | "F16" | "F32" | "F64" | "F8_E4M3" | "F8_E5M2").then(|| self.shape.iter().product())
    }
}

/// What a tensor is of a model, for what a plan counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Part {
    Embedding,
    Head,
    /// Attention of every kind (latent, delta, state-space mixers' projections) and its norms.
    Attention,
    /// Dense MLPs, routers and the norms between layers.
    Mlp,
    RoutedExperts,
    SharedExperts,
    /// A vision, audio or multimodal tower: counted only where the model is run with one.
    Vision,
    /// A multi-token-prediction head: counted only where it is drafted with.
    Mtp,
    Other,
}

/// The layer a tensor's name is of (`...layers.12....`): the number after a part of the name that is `layers` itself, not one that ends so (a drafter's
/// `model.dfly_layers.2`, Hunyuan's, is no layer of the model's).
pub fn layer_of(name: &str) -> Option<usize> {
    let mut parts = name.split('.');
    parts.by_ref().find(|p| *p == "layers")?;
    parts.next()?.parse().ok()
}

/// The first parts of the names of a tower's tensors that say no `vision` in them: Hunyuan's vision tower (`vit.layers.{L}`, `vit.perceive`) and Ling's
/// projection of its tower's features into the model (`linear_proj.{0,2}`, which its quantization_config leaves out beside `model.visual`), and the
/// Nemotron omni wrapper's projector (`mlp1.{0,1,3}`).
const TOWERS: [&str; 3] = ["vit", "linear_proj", "mlp1"];

/// Whether the tensor `name` is one routed expert's (a shared expert's is not).
fn is_routed(name: &str) -> bool {
    !name.contains("shared_expert") && (name.contains(".experts.") || name.contains(".expert."))
}

/// The name of the weight a scale tensor (`X.scale`, `X.weight_scale`, `X.weight_scale_inv`) is of, without its `.weight`.
fn scale_of(name: &str) -> Option<&str> {
    ["weight_scale_inv", "weight_scale", "scale_inv", "scale"].iter().find_map(|s| name.strip_suffix(s)?.strip_suffix('.'))
}

/// The part of a model the tensor `name` is, of a model of `layers` layers (a layer past them is a multi-token-prediction one). A tower's tensors are
/// Vision whatever layers they have (`vision_tower.vision_model.encoder.layers.{L}`, `vit.layers.{L}`), its patch merger's (MiniMax's `patch_merge_mlp`,
/// Mistral Large's `patch_merger`) too; a drafter's are Mtp (`mtp_dspark.backbone.layers.{L}`, Hunyuan's `model.dfly_layers.{L}`), not the model's.
pub fn classify(name: &str, layers: usize) -> Part {
    let has = |words: &[&str]| words.iter().any(|w| name.contains(w));
    let first = name.split('.').next().unwrap_or("");
    if has(&["vision", "visual", "audio", "multi_modal", "mm_projector", "patch_embed", "patch_merge", "image_newline"]) || TOWERS.contains(&first) {
        return Part::Vision;
    }
    let layer = layer_of(name);
    if has(&["mtp", "nextn", "dfly_layers"]) || layer.is_some_and(|l| l >= layers) {
        return Part::Mtp;
    }
    if layer.is_none() {
        return if has(&["lm_head", "output.weight", "head.weight"]) {
            Part::Head
        } else if has(&["embed_tokens", "wte", "embeddings", "tok_embeddings", "embed.weight", "embedding"]) {
            Part::Embedding
        } else if is_routed(name) {
            // (routed experts beside the layers: a bank several layers read, Intern-S2-Mobius's `meta_mlp.{b}.experts`)
            Part::RoutedExperts
        } else {
            Part::Other
        };
    }
    if has(&["shared_expert", "shared_experts"]) {
        Part::SharedExperts
    } else if is_routed(name) {
        Part::RoutedExperts
    } else if has(&["attn", "attention", "mixer", "self_attn", "ssm", "conv1d"]) {
        Part::Attention
    } else {
        Part::Mlp
    }
}

/// A checkpoint's tensors.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Table {
    pub rows: Vec<Row>,
}

impl Table {
    /// A directory's safetensors files, by their headers.
    pub fn from_dir(dir: &Path) -> Result<Table, String> {
        // (a hummingbird directory's planning directory, held in memory: src/hb_pack.rs `plan_dir`)
        if let Some(t) = crate::hb_pack::planned_table(dir) {
            return Ok(t);
        }
        // (the files' own headers first: a table file beside real weights is not believed. A planning directory made from a GGUF (`gguf::plan_dir`) has no weights, and holds its
        // tensors in a file of its own)
        let ck = match glyd_gpu::safetensors::Checkpoint::open(dir) {
            Ok(ck) => ck,
            Err(e) => return Table::read(&dir.join(GGUF_TENSORS)).ok_or_else(|| format!("{}: {e}", dir.display())),
        };
        let mut rows: Vec<Row> = ck
            .files
            .iter()
            .flat_map(|f| f.tensors.iter().map(|(name, t)| Row { name: name.clone(), dtype: t.dtype.clone(), shape: t.shape.clone(), bytes: t.bytes }))
            .collect();
        rows.sort_by(|a, b| a.name.cmp(&b.name));
        let mut table = Table { rows };
        // (the tables of a GGUF read in place are read by rows in the file, at its bytes)
        if crate::gguf_served::in_place(dir) {
            let config = std::fs::read_to_string(dir.join("config.json")).unwrap_or_default();
            crate::dynamic::tables::as_stored(&mut table, &config, &|n| {
                crate::gguf_served::rows_at(&dir.join(crate::gguf_served::WEIGHTS), n).map(|r| r.bytes)
            });
        }
        Ok(table)
    }

    /// A GGUF file's tensors (its header's table) as the release's tensors they are (`gguf_arch::plan`: the Hugging Face names the engine loads, the shapes
    /// as Hugging Face lists them) and the bytes a run holds of each (bf16: what `gguf::materialize` makes of the file's types).
    pub fn from_gguf(outs: &[crate::gguf_arch::Out]) -> Table {
        let mut rows: Vec<Row> = outs
            .iter()
            .map(|o| Row {
                name: o.name.clone(),
                // (a run holds every tensor of the file as bf16 but a few vectors, and the lists of its metadata the release holds as int64: src/gguf.rs
                // `materialize`)
                dtype: if o.ints.is_some() { "I64" } else { "BF16" }.to_string(),
                shape: o.shape.clone(),
                bytes: o.rows * o.cols * if o.ints.is_some() { 8 } else { 2 },
            })
            .collect();
        rows.sort_by(|a, b| a.name.cmp(&b.name));
        Table { rows }
    }

    /// The Hub repo `remote`'s safetensors files by their headers, read by ranges on up to 16 connections and kept in the cache by repo and commit: those at
    /// its top, and the shards in folders its root index names (`hub::shards`: Cosmos3-Edge's text model and generator in `transformer/`, its vision
    /// encoder in `vision_encoder/`), every tensor of each.
    pub fn from_hub<S: hub::Answers>(hub: &hub::Hub<S>, remote: &hub::Remote<S>) -> Result<Table, String> {
        Table::from_hub_in(&crate::store::cache_root(), hub, remote)
    }

    pub(crate) fn from_hub_in<S: hub::Answers>(root: &Path, hub: &hub::Hub<S>, remote: &hub::Remote<S>) -> Result<Table, String> {
        let file = cache_file(root, &remote.repo, &remote.commit);
        if let Some(t) = Table::read(&file) {
            return Ok(t);
        }
        let index = hub.folder_index(remote).map_err(|e| format!("{}: its index of shards: {e}", remote.repo))?;
        let shards = hub::shards(remote, index.as_deref(), &|_| true).map_err(|e| e.to_string())?;
        if shards.is_empty() {
            return Err(format!("{} has no safetensors files", remote.repo));
        }
        if !crate::ui::brief() && !crate::ui::waiting() {
            eprintln!("Reading the file headers of {} by ranges (nothing of the weights is downloaded)...", remote.repo);
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let found: std::sync::Mutex<Vec<Result<Vec<Row>, String>>> = std::sync::Mutex::new(Vec::new());
        // (a bitsandbytes 4-bit matrix's quant_state, a small tensor whose JSON says the matrix's shape: its shard and its bytes in the file, read below)
        let states: std::sync::Mutex<Vec<(String, usize, u64, u64)>> = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|s| {
            for _ in 0..shards.len().min(16) {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(e) = shards.get(i) else { break };
                    let r = hub.header(remote, e).map_err(|err| format!("{}: {err}", e.path)).map(|(h, data)| {
                        if let Ok(mut st) = states.lock() {
                            st.extend(h.iter().filter(|t| t.0.contains(".quant_state.bitsandbytes__")).map(|t| (t.0.clone(), i, data + t.3, data + t.4)));
                        }
                        h.into_iter().map(|(name, dtype, shape, a, b)| Row { name, dtype, shape, bytes: b.saturating_sub(a) }).collect::<Vec<Row>>()
                    });
                    if let Ok(mut f) = found.lock() {
                        f.push(r);
                    }
                });
            }
        });
        let mut rows = Vec::new();
        for r in found.into_inner().map_err(|e| e.to_string())? {
            rows.extend(r?);
        }
        // (the matrices bitsandbytes stores flat seen at their rows, as each quant_state says: `quantized::bnb_shapes`)
        let states = states.into_inner().map_err(|e| e.to_string())?;
        if !states.is_empty() {
            let read: std::sync::Mutex<BTreeMap<String, Vec<u8>>> = std::sync::Mutex::new(BTreeMap::new());
            let next = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..states.len().min(16) {
                    s.spawn(|| loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some((name, shard, a, b)) = states.get(i) else { break };
                        if let (Ok(bytes), Ok(mut r)) = (hub.range(remote, &shards[*shard], *a, *b), read.lock()) {
                            r.insert(name.clone(), bytes);
                        }
                    });
                }
            });
            let read = read.into_inner().map_err(|e| e.to_string())?;
            let shapes = crate::quantized::bnb_shapes(states.iter().map(|s| s.0.as_str()), &|n| read.get(n).cloned());
            for r in rows.iter_mut() {
                if let Some(shape) = shapes.get(&r.name) {
                    r.shape = shape.clone();
                }
            }
        }
        rows.sort_by(|a, b| a.name.cmp(&b.name));
        let t = Table { rows };
        t.write(&file);
        Ok(t)
    }

    /// The table of MODEL where it can be had without downloading its weights: a directory, a model in the Hub's cache, else the Hub's by ranges (None where
    /// offline, where the Hub does not answer or has no such model).
    pub fn find(model: &str) -> Option<Table> {
        let name = crate::levels::split_tag(model).0;
        // (a release given by its files: its tensors where they are given, `plan::Given`)
        if let Some(g) = crate::plan::given_release(Some(name)) {
            return g.table.clone();
        }
        if let Some(dir) = Table::folder(name) {
            return Table::from_dir(&dir).ok();
        }
        if hub::offline() || name.matches('/').count() != 1 {
            return None;
        }
        let h = hub::Hub::from_env();
        let remote = h.list(name, "main").ok()?;
        Table::from_hub(&h, &remote).ok()
    }

    /// The folder of the model `name` where it is here: a directory, or its snapshot in the Hub's cache.
    fn folder(name: &str) -> Option<PathBuf> {
        let given = Path::new(name);
        if given.join("config.json").exists() {
            Some(given.to_path_buf())
        } else {
            glyd_gpu::save::Source::find(name).ok().map(|s| s.dir)
        }
    }

    /// `find` for `remote`, which `hub` listed.
    pub fn of<S: hub::Answers>(hub: &hub::Hub<S>, remote: &hub::Remote<S>) -> Option<Table> {
        match Table::folder(&remote.repo) {
            Some(dir) => Table::from_dir(&dir).ok(),
            None => Table::from_hub(hub, remote).ok(),
        }
    }

    pub(crate) fn read(file: &Path) -> Option<Table> {
        let v: Value = glyd_gpu::json::parse(&std::fs::read_to_string(file).ok()?).ok()?;
        let rows = v
            .as_array()?
            .iter()
            .map(|r| {
                let r = r.as_array()?;
                Some(Row {
                    name: r.first()?.as_str()?.to_string(),
                    dtype: r.get(1)?.as_str()?.to_string(),
                    shape: r.get(2)?.as_u64s()?,
                    bytes: r.get(3)?.as_u64()?,
                })
            })
            .collect::<Option<Vec<Row>>>()?;
        (!rows.is_empty()).then_some(Table { rows })
    }

    /// A failure to keep the table is not the plan's.
    pub(crate) fn write(&self, file: &Path) {
        let rows: Vec<serde_json::Value> = self.rows.iter().map(|r| serde_json::json!([r.name, r.dtype, r.shape, r.bytes])).collect();
        if let Some(dir) = file.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(file, serde_json::Value::Array(rows).to_string());
    }

    /// The bytes of the checkpoint's tensors, all of them.
    pub fn total_bytes(&self) -> u64 {
        self.rows.iter().map(|r| r.bytes).sum()
    }

    /// The bytes of each part of a model of `layers` layers.
    pub fn by_part(&self, layers: usize) -> BTreeMap<Part, u64> {
        let mut m = BTreeMap::new();
        for r in &self.rows {
            *m.entry(classify(&r.name, layers)).or_insert(0) += r.bytes;
        }
        m
    }

    /// The weights of each part: a tensor whose type tells them by its shape; a packed type's bytes (the packed weights and their scales together) at the bits the
    /// release has a weight in, `expert_bits` for a routed expert's and `rest_bits` for the rest's (they differ where only the experts are 4-bit: Kimi-K3's, DeepSeek-V4's).
    /// Not weights: the scales of weights counted by their shape, and an index table (DeepSeek-V4's hash routing).
    pub fn params_by_part(&self, layers: usize, rest_bits: f64, expert_bits: f64) -> BTreeMap<Part, f64> {
        let shaped: std::collections::HashSet<&str> = self.rows.iter().filter(|r| r.params().is_some()).map(|r| r.name.as_str()).collect();
        let carried = |name: &str| scale_of(name).is_some_and(|w| shaped.contains(format!("{w}.weight").as_str()));
        let mut m = BTreeMap::new();
        for r in &self.rows {
            let p = match r.params() {
                Some(n) => n as f64,
                None if r.dtype == "I64" || carried(&r.name) => 0.0,
                None => r.bytes as f64 * 8.0 / if is_routed(&r.name) { expert_bits } else { rest_bits },
            };
            *m.entry(classify(&r.name, layers)).or_insert(0.0) += p;
        }
        m
    }

    /// The bytes of each layer of `layers` and the rest's, of the tensors of the parts `keep` takes (`Vision` and `Mtp` are not a layer's: the tensors no description loads).
    pub fn per_layer(&self, layers: usize, keep: &dyn Fn(&Row) -> bool, bytes: &dyn Fn(&Row) -> u64) -> (Vec<u64>, u64) {
        self.per_layer_by(layers, keep, bytes, &layer_of)
    }

    /// `per_layer`, each tensor's layer `layer`'s of its name (`layer_of`, and a bank's tensors their holder's: `Described::bank_tensors`).
    pub fn per_layer_by(
        &self,
        layers: usize,
        keep: &dyn Fn(&Row) -> bool,
        bytes: &dyn Fn(&Row) -> u64,
        layer: &dyn Fn(&str) -> Option<usize>,
    ) -> (Vec<u64>, u64) {
        let (mut per, mut base) = (vec![0u64; layers], 0u64);
        for r in self.rows.iter().filter(|r| !matches!(classify(&r.name, layers), Part::Vision | Part::Mtp) && keep(r)) {
            match layer(&r.name) {
                Some(l) if l < layers => per[l] += bytes(r),
                Some(_) => {}
                None => base += bytes(r),
            }
        }
        (per, base)
    }
}

/// A table in a form small enough to commit as a fixture: the names with their layer and expert numbers masked (`model.layers.{L}.mlp.experts.{E}.w1.weight`), a
/// group for each distinct (mask, type, shape, bytes) with the layers it is in and how many experts it has; where its layers do not all have the same count
/// of experts (a puzzle Nemotron-H's: Nemotron 3.5 Bolt's), a group for each count, with the layers of that count. `expand` gives the table back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    pub mask: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub bytes: u64,
    /// The layers it is in (empty: no layer number in the name).
    pub layers: Vec<usize>,
    /// How many experts of each layer (0: the name has no expert number).
    pub experts: usize,
}

fn mask_numbers(name: &str) -> (String, Option<usize>, Option<usize>) {
    let (mut out, mut layer, mut expert) = (name.to_string(), None, None);
    for (key, slot, tag) in [("layers.", 0, "{L}"), (".experts.", 1, "{E}")] {
        if let Some(i) = out.find(key) {
            let from = i + key.len();
            let digits: String = out[from..].chars().take_while(char::is_ascii_digit).collect();
            if let Ok(n) = digits.parse::<usize>() {
                out.replace_range(from..from + digits.len(), tag);
                if slot == 0 {
                    layer = Some(n)
                } else {
                    expert = Some(n)
                }
            }
        }
    }
    (out, layer, expert)
}

/// A release's recorded header (tests/fixtures/headers/NAME.json, and what `glyd-engine intake --record` writes): the files the Hub listed (path, bytes), the
/// index's total, the config.json's text and the table of tensors, compact. Read by ranges: the files' headers and the small files, no weights.
pub fn header_record(hub: &hub::Hub, remote: &hub::Remote, table: &Table) -> serde_json::Value {
    let groups = table.compact();
    let listed: Vec<serde_json::Value> =
        remote.files.iter().filter(|e| e.path.ends_with(".safetensors")).map(|e| serde_json::json!({"path": e.path, "bytes": e.size})).collect();
    let index = hub.text(&remote.repo, &remote.commit, "model.safetensors.index.json").ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());
    let config = hub.text(&remote.repo, &remote.commit, "config.json").unwrap_or_default();
    let mut v = serde_json::json!({
        "repo": remote.repo, "commit": remote.commit, "listed_safetensors": listed,
        // (a total some indexes write as a float: 4892365451008.0)
        "index_total_size": index.as_ref().and_then(|i| i["metadata"]["total_size"].as_u64().or_else(|| i["metadata"]["total_size"].as_f64().map(|t| t as u64))),
        "config": config,
        "groups": groups.iter().map(|g| serde_json::json!({"mask": g.mask, "dtype": g.dtype, "shape": g.shape, "bytes": g.bytes, "layers": g.layers, "experts": g.experts})).collect::<Vec<_>>(),
    });
    // (ModelOpt's hf_quant_config.json, where the release has one: the stored form it names where the config.json names none (src/quantized.rs
    // `decoded_record`); the other records read as before)
    if remote.files.iter().any(|e| e.path == "hf_quant_config.json") {
        if let Ok(h) = hub.text(&remote.repo, &remote.commit, "hf_quant_config.json") {
            v["hf_quant_config"] = h.into();
        }
    }
    v
}

/// The groups of a recorded header (`header_record`); None where `v` is not one.
pub fn groups_of(v: &serde_json::Value) -> Option<Vec<Group>> {
    v["groups"]
        .as_array()?
        .iter()
        .map(|g| {
            Some(Group {
                mask: g["mask"].as_str()?.to_string(),
                dtype: g["dtype"].as_str()?.to_string(),
                shape: g["shape"].as_array()?.iter().map(|x| x.as_u64()).collect::<Option<Vec<u64>>>()?,
                bytes: g["bytes"].as_u64()?,
                layers: g["layers"].as_array()?.iter().map(|x| x.as_u64().map(|l| l as usize)).collect::<Option<Vec<usize>>>()?,
                experts: g["experts"].as_u64()? as usize,
            })
        })
        .collect()
}

/// A tensor's name with its layer and expert numbers masked (`model.layers.{L}.mlp.experts.{E}.w1.weight`): the form a recorded header groups by.
pub fn masked(name: &str) -> String {
    mask_numbers(name).0
}

impl Table {
    /// The table as groups (`Group`), in a fixed order.
    pub fn compact(&self) -> Vec<Group> {
        let mut m: BTreeMap<(String, String, Vec<u64>, u64), (std::collections::BTreeSet<usize>, std::collections::BTreeMap<usize, usize>)> = BTreeMap::new();
        for r in &self.rows {
            let (mask, layer, expert) = mask_numbers(&r.name);
            let e = m.entry((mask, r.dtype.clone(), r.shape.clone(), r.bytes)).or_default();
            let l = layer.unwrap_or(usize::MAX);
            e.0.insert(l);
            if expert.is_some() {
                *e.1.entry(l).or_insert(0) += 1;
            }
        }
        m.into_iter()
            .flat_map(|((mask, dtype, shape, bytes), (layers, experts))| {
                // (the layers by their count of experts: one group where every layer has the same, a group a count where they differ, a puzzle
                // Nemotron-H's, in the order of each count's first layer)
                let mut by_count: Vec<(usize, Vec<usize>)> = Vec::new();
                for l in layers {
                    let n = experts.get(&l).copied().unwrap_or(0);
                    match by_count.iter_mut().find(|(c, _)| *c == n) {
                        Some((_, ls)) => ls.push(l),
                        None => by_count.push((n, vec![l])),
                    }
                }
                by_count.into_iter().map(move |(experts, layers)| Group {
                    experts,
                    layers: layers.into_iter().filter(|&l| l != usize::MAX).collect(),
                    mask: mask.clone(),
                    dtype: dtype.clone(),
                    shape: shape.clone(),
                    bytes,
                })
            })
            .collect()
    }

    /// The table of `groups`.
    pub fn expand(groups: &[Group]) -> Table {
        let mut rows = Vec::new();
        for g in groups {
            let layers: Vec<Option<usize>> = if g.layers.is_empty() { vec![None] } else { g.layers.iter().map(|&l| Some(l)).collect() };
            for l in layers {
                let experts: Vec<Option<usize>> = if g.experts == 0 { vec![None] } else { (0..g.experts).map(Some).collect() };
                for e in experts {
                    let mut name = g.mask.clone();
                    if let Some(l) = l {
                        name = name.replace("{L}", &l.to_string());
                    }
                    if let Some(e) = e {
                        name = name.replace("{E}", &e.to_string());
                    }
                    rows.push(Row { name, dtype: g.dtype.clone(), shape: g.shape.clone(), bytes: g.bytes });
                }
            }
        }
        rows.sort_by(|a, b| a.name.cmp(&b.name));
        Table { rows }
    }
}

fn cache_file(root: &Path, repo: &str, commit: &str) -> PathBuf {
    let slug: String = format!("{repo}-{commit}").chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' }).collect();
    root.join("headers").join(format!("{slug}.json"))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::runtime::config::mc;

    #[test]
    fn tensors_are_classified_by_name() {
        let l = 61;
        let c = |n: &str| classify(n, l);
        assert_eq!(c("model.embed_tokens.weight"), Part::Embedding);
        assert_eq!(c("model.language_model.embed_tokens.weight"), Part::Embedding);
        assert_eq!(c("lm_head.weight"), Part::Head);
        assert_eq!(c("model.layers.3.self_attn.q_a_proj.weight"), Part::Attention);
        assert_eq!(c("model.layers.3.input_layernorm.weight"), Part::Mlp);
        assert_eq!(c("model.layers.3.mlp.gate_proj.weight"), Part::Mlp);
        assert_eq!(c("model.layers.4.mlp.experts.17.down_proj.weight"), Part::RoutedExperts);
        assert_eq!(c("model.layers.4.block_sparse_moe.experts.17.w1.weight"), Part::RoutedExperts);
        assert_eq!(c("model.layers.4.mlp.shared_experts.up_proj.weight"), Part::SharedExperts);
        assert_eq!(c("model.layers.4.mlp.gate.weight"), Part::Mlp);
        assert_eq!(c("backbone.layers.2.mixer.in_proj.weight"), Part::Attention);
        assert_eq!(c("model.visual.patch_embed.weight"), Part::Vision);
        assert_eq!(c("model.vision_tower.blocks.0.attn.qkv.weight"), Part::Vision);
        assert_eq!(c("mtp.fc.weight"), Part::Mtp);
        assert_eq!(c("model.layers.61.eh_proj.weight"), Part::Mtp, "a layer past the model's");
        assert_eq!(c("model.norm.weight"), Part::Other);
    }

    /// A tower's and a drafter's tensors are not the text model's layers, though their names hold `layers.`: Hunyuan's tower (`vit.layers.{L}`) and
    /// drafter (`model.dfly_layers.{L}`, its own norm and fusion beside them), MiniMax's tower and patch merger, Mistral Large's tower, patch merger and
    /// drafter (`mtp_dspark.backbone.layers.{L}`), Ling's tower, its projection into the model and its draft layer (the layer past the model's). On
    /// their recorded headers the tensors of a layer are of the text model's layers alone, each of them, none past them.
    #[test]
    fn a_towers_and_a_drafters_tensors_are_not_the_models_layers() {
        let names = [
            ("vit.layers.3.self_attn.q_proj.weight", Part::Vision),
            ("vit.layers.26.mlp.fc1.weight", Part::Vision),
            ("vit.perceive.proj.0.weight", Part::Vision),
            ("model.dfly_layers.2.self_attn.q_proj.weight", Part::Mtp),
            ("model.dfly_layers.4.mlp.experts.3.down_proj.weight", Part::Mtp),
            ("model.dfly_layers.final_norm.weight", Part::Mtp),
            ("vision_tower.vision_model.encoder.layers.3.self_attn.q_proj.weight", Part::Vision),
            ("patch_merge_mlp.linear_1.weight", Part::Vision),
            ("multi_modal_projector.linear_2.weight", Part::Vision),
            ("vision_encoder.transformer.layers.4.attention.wq.weight", Part::Vision),
            ("patch_merger.merging_layer.weight", Part::Vision),
            ("mtp_dspark.backbone.layers.1.attention.wq.weight", Part::Mtp),
            ("linear_proj.0.weight", Part::Vision),
            ("model.visual.blocks.3.attn.qkv.weight", Part::Vision),
            ("model.layers.42.eh_proj.weight", Part::Mtp),
            // (and the text model's own)
            ("model.layers.3.self_attn.q_proj.weight", Part::Attention),
            ("layers.5.experts.7.w1.weight", Part::RoutedExperts),
            ("language_model.model.layers.4.block_sparse_moe.gate.weight", Part::Mlp),
        ];
        for (n, want) in names {
            assert_eq!(classify(n, 42), want, "{n}");
        }
        assert_eq!(
            (layer_of("model.dfly_layers.2.mlp.gate.weight"), layer_of("vit.layers.3.mlp.fc1.weight"), layer_of("layers.7.ffn_norm.weight")),
            (None, Some(3), Some(7))
        );
        let fixture = |f: &str| -> serde_json::Value {
            serde_json::from_str(&std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers").join(f)).unwrap())
                .unwrap()
        };
        for name in ["Hy4-flash", "MiniMax-M3.1-Flash", "Mistral-Large-4-1T-A52B", "Ling-3.2-air"] {
            let v = fixture(&format!("{name}.json"));
            let table = Table::expand(&groups_of(&v));
            let layers = crate::runtime::config::ModelConfig::parse(v["config"].as_str().unwrap()).unwrap().num("num_hidden_layers").unwrap();
            let mut seen = std::collections::BTreeSet::new();
            for r in &table.rows {
                let part = classify(&r.name, layers);
                let tower = ["vit.", "vision", "patch_merge", "multi_modal", "linear_proj.", "model.visual."]
                    .iter()
                    .any(|t| r.name.starts_with(t) || r.name.contains(&format!(".{t}")));
                let drafter = r.name.contains("dfly_layers") || r.name.starts_with("mtp_dspark.");
                assert!(!tower || part == Part::Vision, "{name}: {} is {part:?}", r.name);
                assert!(!drafter || part == Part::Mtp, "{name}: {} is {part:?}", r.name);
                if !matches!(part, Part::Vision | Part::Mtp) {
                    seen.extend(layer_of(&r.name));
                }
            }
            assert_eq!(seen, (0..layers).collect(), "{name}: the layers of the text model's tensors");
        }
    }

    /// A table file in a directory that has weights is not believed: the weights' own headers are the sizes; a planning directory with none reads its table file.
    #[test]
    fn a_table_file_does_not_override_the_weights_headers() {
        let dir = std::env::temp_dir().join(format!("glyd-sizes-trust-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fake = Table { rows: vec![Row { name: "model.embed_tokens.weight".into(), dtype: "BF16".into(), shape: vec![1], bytes: 2 }] };
        fake.write(&dir.join(GGUF_TENSORS));
        assert_eq!(Table::from_dir(&dir).unwrap(), fake, "no weights: the planning directory's table");
        std::fs::write(dir.join("model.safetensors"), safetensors(&[("model.embed_tokens.weight", "BF16", &[64, 32])])).unwrap();
        let t = Table::from_dir(&dir).unwrap();
        assert_eq!((t.rows.len(), t.rows[0].bytes), (1, 64 * 32 * 2), "the weights' headers, not the file beside them");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_table_is_kept_and_read_again() {
        let t = Table {
            rows: vec![
                Row { name: "a.weight".into(), dtype: "BF16".into(), shape: vec![4, 8], bytes: 64 },
                Row { name: "b.weight".into(), dtype: "U8".into(), shape: vec![3], bytes: 3 },
            ],
        };
        let root = std::env::temp_dir().join(format!("glyd-sizes-{}", std::process::id()));
        let file = cache_file(&root, "org/name", "abc123");
        t.write(&file);
        assert_eq!(Table::read(&file), Some(t.clone()));
        assert_eq!(t.rows[0].params(), Some(32));
        assert_eq!(t.rows[1].params(), None);
        assert_eq!(t.total_bytes(), 67);
        assert_eq!(Table::read(&cache_file(&root, "org/name", "other")), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A safetensors file of `tensors` (name, type, shape) with `fill` bytes of data each: its header and zeros.
    pub(crate) fn safetensors(tensors: &[(&str, &str, &[u64])]) -> Vec<u8> {
        let (mut header, mut at) = (String::from("{"), 0u64);
        for (i, (name, dtype, shape)) in tensors.iter().enumerate() {
            let w = match *dtype {
                "F32" => 4,
                "F8_E4M3" | "U8" => 1,
                _ => 2,
            };
            let n = shape.iter().product::<u64>() * w;
            header += &format!("{}\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape:?},\"data_offsets\":[{at},{}]}}", if i == 0 { "" } else { "," }, at + n);
            at += n;
        }
        header += "}";
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header.as_bytes());
        out.resize(out.len() + at as usize, 0);
        out
    }

    /// A Hub repo's sizes come from its shards' headers by ranges alone: two small ranges a shard, no data, and the second time none at all (the cache).
    #[test]
    fn a_hub_repo_is_sized_by_ranges_alone() {
        let a = safetensors(&[("model.embed_tokens.weight", "BF16", &[64, 32]), ("model.layers.0.self_attn.q_proj.weight", "BF16", &[32, 32])]);
        let b = safetensors(&[("model.layers.1.mlp.experts.0.w1.weight", "F8_E4M3", &[64, 64]), ("lm_head.weight", "BF16", &[64, 32])]);
        let (a_len, b_len) = (a.len(), b.len());
        let (m, h, dir) = crate::hub::tests::mock_with(vec![
            ("config.json".into(), b"{}".to_vec()),
            ("model-00001-of-00002.safetensors".into(), a),
            ("model-00002-of-00002.safetensors".into(), b),
        ]);
        let remote = h.list("org/model", "main").unwrap();
        let root = std::env::temp_dir().join(format!("glyd-sizes-hub-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let t = Table::from_hub_in(&root, &h, &remote).unwrap();
        let names: Vec<(&str, u64)> = t.rows.iter().map(|r| (r.name.as_str(), r.bytes)).collect();
        assert_eq!(
            names,
            vec![
                ("lm_head.weight", 64 * 32 * 2),
                ("model.embed_tokens.weight", 64 * 32 * 2),
                ("model.layers.0.self_attn.q_proj.weight", 32 * 32 * 2),
                ("model.layers.1.mlp.experts.0.w1.weight", 64 * 64),
            ]
        );
        let ranged: Vec<u64> = m
            .log
            .lock()
            .unwrap()
            .iter()
            .filter(|(p, _, _)| p.starts_with("/store/"))
            .map(|(_, range, _)| {
                let r = range.as_deref().expect("every read of a shard is a range").trim_start_matches("bytes=").to_string();
                let (x, y) = r.split_once('-').unwrap();
                y.parse::<u64>().unwrap() - x.parse::<u64>().unwrap() + 1
            })
            .collect();
        assert_eq!(ranged.len(), 4, "two ranges of each of two shards: {ranged:?}");
        assert!(ranged.iter().all(|&n| n < (a_len.min(b_len) as u64)), "no read is a shard's data: {ranged:?}");
        let before = m.log.lock().unwrap().len();
        assert_eq!(Table::from_hub_in(&root, &h, &remote).unwrap(), t);
        assert_eq!(m.log.lock().unwrap().len(), before, "the second time is the cache's");
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A Hub repo whose root index names shards in its folders (Cosmos3-Edge's layout: the text model and the generator's tensors beside it in
    /// `transformer/`, the vision encoder in `vision_encoder/`, a VAE in `vae/` that the index does not name; here under a plain dense model's names) is
    /// sized from the headers of the shards the index names, every tensor of each (a tensor of a shard that the index does not name too), by ranges; the
    /// VAE's file is not read. A download takes the shards that hold a tensor the description reads (`store::folder_shards`): the text model's, not the
    /// vision encoder's, whose tower the description leaves; for a model no builder takes, every shard the index names. An index that names a shard out
    /// of the repo, or one the Hub does not list, is refused.
    #[test]
    fn a_hub_repo_s_index_into_folders_is_followed() {
        // (a plain dense model's config: its description reads `model.embed_tokens.weight` and its layers', and leaves `model.visual.`)
        let config = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "vocab_size": 64, "max_position_embeddings": 128}"#
            .to_string();
        let text = safetensors(&[
            ("model.embed_tokens.weight", "BF16", &[64, 32]),
            ("model.layers.0.self_attn.q_proj.weight", "BF16", &[32, 32]),
            ("model.layers.0.mlp_moe_gen.up_proj.weight", "BF16", &[48, 32]),
        ]);
        let vision = safetensors(&[("model.visual.post_layernorm.weight", "BF16", &[32])]);
        let vae = safetensors(&[("decoder.conv_in.weight", "BF16", &[8, 8])]);
        let index = serde_json::json!({"metadata": {"total_size": 1}, "weight_map": {
            "model.embed_tokens.weight": "transformer/a-00001.safetensors", "model.layers.0.self_attn.q_proj.weight": "transformer/a-00001.safetensors",
            "model.visual.post_layernorm.weight": "vision_encoder/model.safetensors"}});
        let (m, h, dir) = crate::hub::tests::mock_with(vec![
            ("config.json".into(), config.clone().into_bytes()),
            ("model.safetensors.index.json".into(), index.to_string().into_bytes()),
            ("transformer/a-00001.safetensors".into(), text),
            ("vae/diffusion_pytorch_model.safetensors".into(), vae),
            ("vision_encoder/model.safetensors".into(), vision),
        ]);
        let remote = h.list("org/model", "main").unwrap();
        let root = std::env::temp_dir().join(format!("glyd-sizes-folders-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let t = Table::from_hub_in(&root, &h, &remote).unwrap();
        let names: Vec<&str> = t.rows.iter().map(|r| r.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "model.embed_tokens.weight",
                "model.layers.0.mlp_moe_gen.up_proj.weight",
                "model.layers.0.self_attn.q_proj.weight",
                "model.visual.post_layernorm.weight"
            ]
        );
        let read: Vec<String> = m.log.lock().unwrap().iter().filter_map(|(p, r, _)| r.as_ref().and(p.strip_prefix("/store/").map(str::to_string))).collect();
        assert!(read.iter().all(|p| !p.starts_with("vae/")) && read.iter().any(|p| p.starts_with("vision_encoder/")), "{read:?}");
        // (the download: the small files at the top and the shard of the text model)
        let index_text = h.folder_index(&remote).unwrap().expect("a root index into folders");
        let folders = crate::store::folder_shards(&remote, &index_text, Some(&config)).unwrap();
        let want: Vec<String> = crate::hub::wanted_reading(&remote, &folders).into_iter().map(|e| e.path).collect();
        assert_eq!(want, ["config.json", "model.safetensors.index.json", "transformer/a-00001.safetensors"]);
        let all: Vec<&str> =
            crate::store::folder_shards(&remote, &index_text, Some("{\"model_type\": \"other\"}")).unwrap().iter().map(|e| e.path.as_str()).collect();
        assert_eq!(all, ["transformer/a-00001.safetensors", "vision_encoder/model.safetensors"]);
        assert_eq!(crate::hub::wanted(&remote).into_iter().map(|e| e.path).collect::<Vec<_>>(), ["config.json", "model.safetensors.index.json"]);
        // (an index out of the repo, and one naming a shard the Hub does not list)
        for (shard, words) in [("../a.safetensors", "which is not a file under the repo"), ("transformer/b.safetensors", "which the Hub does not list")] {
            let bad = serde_json::json!({"weight_map": {"x": shard}}).to_string();
            let e = crate::hub::shards(&remote, Some(&bad), &|_| true).unwrap_err().to_string();
            assert!(e.contains(words), "{shard}: {e}");
        }
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The recorded headers: for each model the files the Hub listed (path, bytes), the index's total, the config.json and the table of tensors, compact
    /// (tests/fixtures/headers/NAME.json; `record_header_fixtures` writes them).
    const HEADER_FIXTURES: [(&str, &str); 7] = [
        ("gemma-4-12B-it", include_str!("../tests/fixtures/headers/gemma-4-12B-it.json")),
        ("Kimi-K3", include_str!("../tests/fixtures/headers/Kimi-K3.json")),
        ("DeepSeek-V4-Flash-0731", include_str!("../tests/fixtures/headers/DeepSeek-V4-Flash-0731.json")),
        ("Qwen3.8-27B", include_str!("../tests/fixtures/headers/Qwen3.8-27B.json")),
        ("DeepSeek-V4.1-Flash-1017", include_str!("../tests/fixtures/headers/DeepSeek-V4.1-Flash-1017.json")),
        ("Kimi-K3.1-Pro", include_str!("../tests/fixtures/headers/Kimi-K3.1-Pro.json")),
        ("Qwen3.8-2.4T-A95B", include_str!("../tests/fixtures/headers/Qwen3.8-2.4T-A95B.json")),
    ];

    fn groups_of(v: &serde_json::Value) -> Vec<Group> {
        super::groups_of(v).unwrap()
    }

    /// Records the headers of the recent models by ranges from the Hub (the files' headers and the small files; no weights) into tests/fixtures/headers:
    /// `GLYD_RECORD_HEADERS=1 cargo test -p glyd-engine --lib -- --ignored record_header_fixtures` (or GLYD_RECORD_HEADERS=REPO,REPO: those of the list alone).
    /// Recorded and committed so far: twenty-one of the twenty-two repos listed below (Nemotron 3.5 Rerank's 1B, Ministral 3 inside Mistral 3's wrapper
    /// read both ways; MiniCPM5-2B's MLX release at 4 bits, the plain dense kind in MLX's affine form, which `quantized` decodes; Cosmos3-Edge's
    /// bitsandbytes NF4 release, whose matrices' shapes its quant_states say; a release of each of compressed-tensors' other forms, FP8, MXFP8, NVFP4,
    /// MXFP4 and 8-bit integers, and ModelOpt's NVFP4, each held as the 16-bit directory `quantized` decodes it into; Inkling 2 Mini, whose release
    /// holds its experts in two stored forms that `quantized` decodes; Nemotron 3.5 Lightning, the Nemotron-H layout's release whose config says
    /// `mtp_layers_block_type`; gemma-4-12B-it, Kimi-K3, DeepSeek-V4-Flash-0731, Qwen3.8-27B, and
    /// DeepSeek-V4.1-Flash-1017, the family's newest release, whose config, index and inference code are the first DeepSeek-V4.1-Flash's byte for byte;
    /// #333's Kimi-K3.1-Pro and Qwen3.8-2.4T-A95B; and GLM-5.3 and DeepSeek-V4-Flash's and DeepSeek-V4-Pro's DSpark drafters). Muse Spark's repo is gated: its header is
    /// recorded with a token and kept out of the tree, so `runtime::describe_tests::every_recorded_release_describes_or_says_what_it_lacks`, which holds each
    /// file here, holds it only on a machine that has recorded it. The index's total is recorded where the index is under `Hub::text`'s 16 MiB (Kimi-K3's and Kimi-K3.1-Pro's, 59 MB,
    /// are not: their total is the index's first lines, read by one range request, and the descriptions' tests hold it).
    #[test]
    #[ignore = "needs the network: GLYD_RECORD_HEADERS=1"]
    fn record_header_fixtures() {
        let Some(only) = std::env::var_os("GLYD_RECORD_HEADERS").map(|v| v.to_string_lossy().into_owned()) else { return };
        let only: Vec<&str> = if only == "1" { Vec::new() } else { only.split(',').collect() };
        let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers");
        std::fs::create_dir_all(&out).unwrap();
        let hub = hub::Hub::from_env();
        let root = std::env::temp_dir().join(format!("glyd-record-headers-{}", std::process::id()));
        for repo in [
            "google/gemma-4-12B-it",
            "moonshotai/Kimi-K3",
            "moonshotai/Kimi-K3.1-Pro",
            "deepseek-ai/DeepSeek-V4-Flash-0731",
            "meta-models/Muse-Spark-Open-816B-A42B",
            "Qwen/Qwen3.8-27B",
            "zai-org/GLM-5.3",
            "Qwen/Qwen3.8-2.4T-A95B",
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "deepseek-ai/DeepSeek-V4-Flash-DSpark",
            "deepseek-ai/DeepSeek-V4-Pro-DSpark",
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
            "nvidia/Nemotron-3.5-Rerank-1B-BF16",
            "mlx-community/MiniCPM5-2B-mlx-4Bit",
            "ubr-physical-ai/Cosmos3-Edge-NF4-bnb",
            "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8",
            "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4",
            "PureTensorAI/Aion-1.0-Instruct-2.3B-NVFP4A16",
            "quark75/granite-4.2-3b-MXFP4A16-GPTQ",
            "Beling86/granite-docling-v2-2b-W8A8-INT8",
            "UntrainedExperts/granite-docling-v2-2b-FP8",
            "thinkingmachines/Inkling-2-Mini",
        ] {
            if !only.is_empty() && !only.contains(&repo) {
                continue;
            }
            let remote = hub.list(repo, "main").unwrap_or_else(|e| panic!("{repo}: {e}"));
            let table = match Table::from_hub_in(&root, &hub, &remote) {
                Ok(t) => t,
                // (a gated repo's files answer 401 without the owner's token, which this does not look for: left out, and said)
                Err(e) if e.contains("401") => {
                    eprintln!("{repo}: skipped, the Hub answered 401 (gated: record it with HF_TOKEN set)");
                    continue;
                }
                Err(e) => panic!("{repo}: {e}"),
            };
            let groups = table.compact();
            assert_eq!(Table::expand(&groups), table, "{repo}: the compact table gives the table back");
            let v = header_record(&hub, &remote, &table);
            let listed = v["listed_safetensors"].as_array().unwrap();
            let name = repo.rsplit('/').next().unwrap();
            std::fs::write(out.join(format!("{name}.json")), serde_json::to_string(&v).unwrap()).unwrap();
            eprintln!("{repo}: {} tensors in {} groups, {} files", table.rows.len(), groups.len(), listed.len());
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The weights a tensor holds as its release stores them, counted here by the release's formats and not by `params_by_part`'s rule: a float type's by its shape, a
    /// packed tensor's (an 8-bit word of two 4-bit weights, as the MXFP4 and FP4 experts are stored) twice its bytes; a scale and an index table (DeepSeek-V4's
    /// hash routing) hold none.
    fn weights_of(r: &Row) -> f64 {
        let scale = r.name.rsplit('.').next().is_some_and(|l| l.contains("scale"));
        match r.dtype.as_str() {
            "BF16" | "F16" | "F32" | "F8_E4M3" => r.shape.iter().product::<u64>() as f64,
            "U8" | "I8" if !scale => 2.0 * r.bytes as f64,
            _ => 0.0,
        }
    }

    /// A table whose layers do not all have the same count of experts (a puzzle Nemotron-H's) is recorded a group a count: tensors of one masked name,
    /// type and shape in layers of 3 experts and a layer of 5 are two groups, each with its layers, and `expand` gives every tensor back, none more (one
    /// group of the most experts would give the layers of 3 two experts they do not have). A table whose layers all have the same count is one group,
    /// as before. On Nemotron 3.5 Bolt's recorded header: its 28,725 tensors, to the byte of its index's total, each layer of experts the count its
    /// config's `block_configs` gives it, an up and a down matrix an expert, each of its own width inside.
    #[test]
    fn layers_of_different_counts_of_experts_are_groups_of_their_own() {
        let row = |name: String, shape: &[u64]| Row { name, dtype: "BF16".into(), shape: shape.to_vec(), bytes: shape.iter().product::<u64>() * 2 };
        let mut rows = Vec::new();
        for (l, experts, inter) in [(1, 3, 4), (3, 5, 4), (5, 3, 4), (7, 2, 6)] {
            rows.push(row(format!("backbone.layers.{l}.norm.weight"), &[8]));
            for e in 0..experts {
                rows.push(row(format!("backbone.layers.{l}.mixer.experts.{e}.up_proj.weight"), &[inter, 2]));
            }
        }
        rows.sort_by(|a, b| a.name.cmp(&b.name));
        let table = Table { rows };
        let groups = table.compact();
        let of: Vec<(&str, &[u64], &[usize], usize)> = groups.iter().map(|g| (g.mask.as_str(), &g.shape[..], &g.layers[..], g.experts)).collect();
        let up = "backbone.layers.{L}.mixer.experts.{E}.up_proj.weight";
        assert_eq!(
            of,
            [
                (up, &[4, 2][..], &[1, 5][..], 3),
                (up, &[4, 2][..], &[3][..], 5),
                (up, &[6, 2][..], &[7][..], 2),
                ("backbone.layers.{L}.norm.weight", &[8][..], &[1, 3, 5, 7][..], 0)
            ]
        );
        assert_eq!(Table::expand(&groups), table);
        // (every layer the same count: one group, the form every header recorded before holds)
        let alike = Table { rows: table.rows.iter().filter(|r| !r.name.contains("layers.3.") && !r.name.contains("layers.7.")).cloned().collect() };
        assert_eq!(alike.compact().iter().map(|g| (g.layers.clone(), g.experts)).collect::<Vec<_>>(), [(vec![1, 5], 3), (vec![1, 5], 0)]);
        // (the release)
        let text =
            std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16.json"))
                .unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        let bolt = Table::expand(&groups_of(&v));
        assert_eq!(bolt.compact(), groups_of(&v), "the table is its compact form");
        assert_eq!((bolt.rows.len(), Some(bolt.total_bytes())), (28725, v["index_total_size"].as_u64()));
        let listed: u64 = v["listed_safetensors"].as_array().unwrap().iter().map(|f| f["bytes"].as_u64().unwrap()).sum();
        assert!(bolt.total_bytes() <= listed && (listed - bolt.total_bytes()) as f64 / (listed as f64) < 0.01);
        let config: serde_json::Value = serde_json::from_str(v["config"].as_str().unwrap()).unwrap();
        let dicts = config["llm_config"]["block_configs"].as_array().unwrap();
        for (l, b) in dicts.iter().enumerate() {
            let of = format!("language_model.backbone.layers.{l}.mixer.experts.");
            let named = |m: &str| bolt.rows.iter().filter(|r| r.name.starts_with(&of) && r.name.ends_with(m)).collect::<Vec<_>>();
            let (experts, inter) = (b["n_routed_experts"].as_u64().unwrap_or(0) as usize, b["moe_intermediate_size"].as_u64().unwrap_or(0));
            let (up, down) = (named(".up_proj.weight"), named(".down_proj.weight"));
            assert_eq!((up.len(), down.len()), (experts, experts), "layer {l}");
            assert!(up.iter().all(|r| r.shape == [inter, 1024]) && down.iter().all(|r| r.shape == [1024, inter]), "layer {l}");
        }
    }

    /// P2b's acceptance on recorded headers of the recent families (Gemma 4 12B, Kimi-K3 and K3.1-Pro, DeepSeek-V4 and V4.1, Qwen3.8 at 27B and 2.4T): the tensors the
    /// headers list are the bytes the Hub lists for the files (their headers are all that differ: under 1%, and the index's total where there is one is exactly them);
    /// the model's shape counted from them holds every weight of them less the vision tower and a prediction head not drafted with, as `weights_of` counts them
    /// (the 4-bit experts of Kimi-K3 and DeepSeek-V4 are 2.7 trillion and 0.3 trillion weights, not a fourth or a half of that); and the plan sized from them is made.
    #[test]
    fn recorded_headers_are_the_hubs_file_sizes() {
        use crate::plan::Shape;
        for (name, text) in HEADER_FIXTURES {
            let v: serde_json::Value = serde_json::from_str(text).unwrap();
            let table = Table::expand(&groups_of(&v));
            assert_eq!(table.compact(), groups_of(&v), "{name}: the table is its compact form");
            let listed: u64 = v["listed_safetensors"].as_array().unwrap().iter().map(|f| f["bytes"].as_u64().unwrap()).sum();
            let total = table.total_bytes();
            assert!(total <= listed && (listed - total) as f64 / (listed as f64) < 0.01, "{name}: {total} bytes of tensors in {listed} bytes of files");
            if let Some(idx) = v["index_total_size"].as_u64() {
                assert_eq!(total, idx, "{name}: the index's total size");
            }
            let sh = Shape::from_config(v["config"].as_str().unwrap()).unwrap().with_table(&table);
            let layers = sh.layers;
            let counted: f64 = table
                .rows
                .iter()
                .filter(|r| match classify(&r.name, layers) {
                    Part::Vision => false,
                    Part::Mtp => sh.mtp,
                    _ => true,
                })
                .map(weights_of)
                .sum();
            assert!((sh.params() / counted - 1.0).abs() < 1e-4, "{name}: {:.4e} parameters in the shape, {counted:.4e} in the tensors", sh.params());
            // (and what a decode step reads of them: the routed experts' share the router picks, from the same count)
            if sh.is_moe() {
                let routed: f64 = table.rows.iter().filter(|r| classify(&r.name, layers) == Part::RoutedExperts).map(weights_of).sum();
                assert!((sh.routed / routed - 1.0).abs() < 1e-4, "{name}: {:.4e} routed in the shape, {routed:.4e} in the tensors", sh.routed);
            }
        }
    }

    /// `fit` prints Kimi-K3.1-Pro's parameters from its headers: 92 layers of 896 routed experts of three 3,072 x 3,584 matrices held 4-bit (a weight and its scale at
    /// 4.25 bits) are 2.72 trillion of its 2.78 trillion, where counting those bytes at the 16 bits of the rest gave 780 billion.
    #[test]
    fn kimi_k3_1_pro_counts_its_four_bit_experts_at_their_own_bits() {
        let (name, text) = HEADER_FIXTURES.iter().find(|f| f.0 == "Kimi-K3.1-Pro").unwrap();
        let v: serde_json::Value = serde_json::from_str(text).unwrap();
        let table = Table::expand(&groups_of(&v));
        let sh = crate::plan::Shape::from_config(v["config"].as_str().unwrap()).unwrap().with_table(&table);
        let routed = (92u64 * 896 * 3 * 3072 * 3584) as f64;
        assert!((sh.routed / routed - 1.0).abs() < 1e-9, "{name}: {:.6e} routed, {routed:.6e} in the release", sh.routed);
        assert!((sh.params() - 2.78e12).abs() < 0.01e12, "{name}: {:.4e} parameters", sh.params());
        assert_eq!((sh.experts, sh.topk), (896, 16), "{name}");
        // (a table of bf16 alone is counted as it was: the experts' own bits are the packed ones')
        let rows =
            |dtype: &str, shape: Vec<u64>, bytes: u64| Row { name: "model.layers.0.mlp.experts.0.up_proj.weight".into(), dtype: dtype.into(), shape, bytes };
        let one = |r: Row| Table { rows: vec![r] }.params_by_part(1, 16.0, 4.25)[&Part::RoutedExperts];
        assert_eq!(one(rows("BF16", vec![4, 8], 64)), 32.0);
        assert_eq!(one(rows("U8", vec![4, 8], 32)), 32.0 * 8.0 / 4.25);
    }

    /// The recorded headers of Kimi-K3, DeepSeek-V4 and DeepSeek-V4.1 plan over the GPUs of a machine before any file is here (or are refused, naming the model): the
    /// layers' bytes and the rest's are the tensors' less the vision tower and the prediction head, an FP8 tensor of other blocks than 128 x 128 (V4.1's) at its
    /// values in bf16 (twice its bytes, which is how its loader holds it), and the plan fits what its GPUs have free.
    #[test]
    fn the_recorded_dynamic_families_are_planned_from_their_headers() {
        let m = crate::plan::Machine::preset("8xh100").unwrap();
        let devs: Vec<crate::plan::Target> = m.devices.iter().enumerate().map(|(i, d)| crate::plan::Target::of(d, i as i32, Some(m.ram_free))).collect();
        let mut planned = 0;
        for (name, text) in HEADER_FIXTURES.iter().filter(|f| f.0.starts_with("Kimi-K3") || f.0.starts_with("DeepSeek")) {
            let v: serde_json::Value = serde_json::from_str(text).unwrap();
            let table = Table::expand(&groups_of(&v));
            let config = v["config"].as_str().unwrap();
            let family = crate::support::row(crate::runtime::config::family_of(config).unwrap()).name;
            let nl = crate::dynamic::split::config_num(config, "num_hidden_layers").unwrap();
            let (per, base) = crate::dynamic::split::layer_bytes_table(&table, nl, 100, 100, &|_| true);
            let shapes: std::collections::HashMap<&str, &[u64]> = table.rows.iter().map(|r| (r.name.as_str(), &r.shape[..])).collect();
            let other_blocks = |r: &Row| {
                r.dtype == "F8_E4M3"
                    && shapes
                        .get(r.name.replace(".weight", ".scale").as_str())
                        .is_some_and(|sc| crate::formats::scale_block(r.shape[0] as usize, r.shape[1] as usize, sc).is_some_and(|b| b != [128, 128]))
            };
            let counted: u64 = table
                .rows
                .iter()
                .filter(|r| !matches!(classify(&r.name, nl), Part::Vision | Part::Mtp))
                .map(|r| if other_blocks(r) { 2 * r.bytes } else { r.bytes })
                .sum();
            assert_eq!(per.iter().sum::<u64>() + base, counted, "{name}: every layer's bytes and the rest's");
            let args = crate::args::Args::from(["run".to_string(), name.to_string()]);
            match crate::plan::sizing::size_dynamic(&args, name, &table, None, &mc(config), family, &devs, Some(m.ram_free), &|_| true) {
                Ok(p) => {
                    assert!(p.gpu_total() <= p.free && p.spread.is_some(), "{name}");
                    // (each stage's share of the computer's memory: one a stage, adding up to all of it)
                    let sp = p.spread.as_ref().unwrap();
                    let stages = if sp.across { 1 } else { sp.cuts.len() + 1 };
                    assert_eq!(sp.host_per_stage.len(), stages, "{name}");
                    assert_eq!(sp.host_per_stage.iter().sum::<u64>(), sp.host_bytes, "{name}: {:?} of {}", sp.host_per_stage, sp.host_bytes);
                    assert!(sp.host_bytes == 0 || sp.host_per_stage.iter().filter(|&&b| b > 0).count() == stages.min(sp.places.len().max(1)), "{name}: {sp:?}");
                    planned += 1;
                }
                Err(r) => assert!(r.what.contains(name), "{name}: {}", r.what),
            }
        }
        assert!(planned >= 1, "one of them is planned on eight H100s");
    }
}
