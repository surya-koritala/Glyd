//! `glyd-engine addfamily [ORG/NAME ...] [--revision R] [--case CASE,...]`: the mechanical steps of adding a model family (#617; the routine is
//! docs/guide/src/adding-a-family.md), and `half_added`, every way the tree holds a family half added, each said in a sentence that names what to do.
//!
//! The command, in order:
//!   1. each Hub repo named is taken in (`intake`: its report printed) and its header recorded where the tests read it (tests/fixtures/headers/NAME.json);
//!   2. every fixture config with no record in tests/fixtures/descriptions.json gets one (`record_of`). A record that differs from the one recorded is said
//!      and left as it is: that is a change to a builder, which `fixture_descriptions_are_unchanged` records anew with GLYD_BLESS_DESCRIPTIONS=1;
//!   3. every case of src/logits.rs with a CPU reference and no reference fixture gets one, recorded from that reference on the case's own seed at the layer
//!      kinds' bound (`logitsrecord CASE --from cpu`); `--case` records the cases it names anew;
//!   4. the lists a case's name goes in are printed, then every finding of `half_added`. It ends 0 where there is none, 3 where there is one.
//!
//! The tree is the one this build was made from (`tree`): a development build, run in its own checkout. The records part is in the tests of every build
//! (`fixture_descriptions_are_unchanged` reads it); the command and the checks are a development build's.

use crate::ffi::{Error, Result};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// The engine crate's folder in the source tree, which these development commands read their fixtures from: `GLYD_SOURCE_DIR` where it is set, else
/// found from where the command runs (the current folder and the program's own, each and its parents: the folder that holds `tests/packs` beside a
/// `Cargo.toml`, or holds `glyd-engine` with them). Found when the command runs, not written into the program when it is built: the program's bytes do
/// not depend on the folder it was built in (#259). Where none is found: `glyd-engine` under the current folder, which the command's error then names.
pub fn tree() -> PathBuf {
    if let Some(dir) = std::env::var_os("GLYD_SOURCE_DIR").filter(|d| !d.is_empty()) {
        return PathBuf::from(dir);
    }
    let is_crate = |d: &Path| d.join("tests").join("packs").is_dir() && d.join("Cargo.toml").is_file();
    let starts = [std::env::current_dir().ok(), std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf))];
    for start in starts.into_iter().flatten() {
        for dir in start.ancestors() {
            if is_crate(dir) {
                return dir.to_path_buf();
            }
            if is_crate(&dir.join("glyd-engine")) {
                return dir.join("glyd-engine");
            }
        }
    }
    PathBuf::from("glyd-engine")
}

fn read_json(p: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
    serde_json::from_str(&text).map_err(|e| Error(format!("{}: {e}", p.display())))
}

/// The names of the files in `dir`, in order.
fn files(dir: &Path) -> Result<Vec<String>> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .map_err(|e| Error(format!("{}: {e}", dir.display())))?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    Ok(v)
}

/// Every model config the fixtures hold, by a name: tests/fixtures' (each entry of qwen35_configs.json apart), the recorded headers' and the tiny models' of
/// tests/runtime. These are the configs tests/fixtures/descriptions.json records.
pub fn fixture_configs(engine: &Path) -> Result<Vec<(String, Value)>> {
    let root = engine.join("tests");
    let mut out = Vec::new();
    for f in files(&root.join("fixtures"))?.into_iter().filter(|f| f.ends_with(".json") && f.contains("config") && !f.contains("generation_config")) {
        let v = read_json(&root.join("fixtures").join(&f))?;
        if f == "qwen35_configs.json" {
            let each = v.as_object().ok_or_else(|| Error(format!("{f}: not an object of configs")))?;
            out.extend(each.iter().map(|(repo, c)| (format!("{f}:{repo}"), c.clone())));
        } else {
            out.push((f, v));
        }
    }
    for f in files(&root.join("fixtures/headers"))?.into_iter().filter(|f| f.ends_with(".json")) {
        let h = read_json(&root.join("fixtures/headers").join(&f))?;
        let text = h["config"].as_str().ok_or_else(|| Error(format!("headers/{f}: no config in the record")))?;
        let c: Value = serde_json::from_str(text).map_err(|e| Error(format!("headers/{f}: its config: {e}")))?;
        // (a quantized release's, MLX's or bitsandbytes': the config of the 16-bit directory it is decoded into, which the engine reads: src/quantized.rs)
        out.push((format!("headers/{f}"), crate::quantized::made_config(&c).unwrap_or(c)));
    }
    for f in files(&root.join("runtime"))?.into_iter().filter(|f| f.ends_with("_model.json")) {
        out.push((format!("runtime/{f}"), read_json(&root.join("runtime").join(&f))?["config"].clone()));
    }
    Ok(out)
}

/// The first 8 bytes of a text's sha256, in hex.
fn digest(s: &str) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(s.as_bytes()).iter().take(8).map(|b| format!("{b:02x}")).collect()
}

/// A description as two digests: its layer kinds (with the draft layers it counts), and its weight map (the tensors, their roles, scales and shapes).
fn digests(d: &crate::runtime::describe::Described) -> (String, String) {
    // (looped depth is said where a description has it: the others' digests are of the text they were)
    let looped = d.looped.map_or(String::new(), |l| format!(" {l:?}"));
    // (and a tower of stages with its roles, likewise)
    let tower = d.tower.as_ref().map_or(String::new(), |t| format!(" {t:?} {:?}", d.vision.as_ref().map(|v| (&v.own, &v.blocks))));
    // (and an audio tower with its roles, likewise)
    let audio = d.audio.as_ref().map_or(String::new(), |(a, v)| format!(" {a:?} {:?}", (&v.own, &v.blocks)));
    (
        digest(&format!("{:?} {}{looped}{tower}{audio}", d.desc, d.mtp_layers)),
        digest(&format!("{:?}", (&d.embed, &d.final_norm, &d.head, &d.blocks, &d.extra, &d.scales, &d.shapes))),
    )
}

/// A config's record in tests/fixtures/descriptions.json: its description's blocks, tensors and the digests of its kinds and weight map (or the words it is
/// refused in), the digest of the shape the planner prices from the same file, and the family `run` takes it as.
pub fn record_of(cfg: &Value) -> Value {
    let mut entry = match crate::runtime::describe::describe(cfg) {
        Ok(d) => {
            let (kinds, weights) = digests(&d);
            serde_json::json!({ "blocks": d.desc.blocks.len(), "tensors": d.names().len(), "kinds": kinds, "weights": weights })
        }
        Err(e) => serde_json::json!({ "refused": e.msg }),
    };
    let text = cfg.to_string();
    entry["plan"] = match crate::plan::Shape::from_config(&text) {
        Ok(s) => digest(&format!("{s:?}")).into(),
        Err(e) => format!("refused: {e}").into(),
    };
    entry["family"] = match crate::support::family(&text, "m") {
        Ok(f) => format!("{f:?}").into(),
        Err(r) => format!("refused: {}", r.what).into(),
    };
    entry
}

/// The cases of the logits checks that kindcheck does not run, each with why.
#[cfg(feature = "dev")]
pub const NOT_KINDCHECKED: &[(&str, &str)] = &[
    (
        "embeddinggemma2",
        "its per-layer branch reads its token's per-layer input, which the reference of the layer kinds runs in the model, not as a block a check can run alone: its logits case holds the model whole, in order and read both ways",
    ),
    ("gemma4-e", "its layers read their token's per-layer input, which the reference of the layer kinds runs in the model, as embeddinggemma2's: its logits case holds the model whole"),
    ("gemma4-e4", "its layers read their token's per-layer input, which the reference of the layer kinds runs in the model, as embeddinggemma2's: its logits case holds the model whole"),
    (
        "qwen4x-cb",
        "its experts are read from a codes pack at two bits, not from the checkpoint the CPU reference of the layer kinds reads: its logits case holds the expert cache",
    ),
    ("qwen4x-precise", "Ibis's precise mode: its experts are read from a codes pack, as qwen4x-cb's; its logits case holds the mode through the expert cache"),
    ("qwen4x-best", "Ibis's best mode: its experts are read from a codes pack, as qwen4x-cb's; its logits case holds the mode through the expert cache"),
    ("qwen4x-fast", "Ibis's fast mode: its experts are read from a codes pack, as qwen4x-cb's; its logits case holds the mode through the expert cache"),
];

/// The cases whose small model holds tensors its description does not read, each with why. Any other may not: a save holds only what a description reads,
/// so a random model that holds more is not what its loader's save is held to (the dense loader's save test failed on Alpamayo 2's that way).
#[cfg(feature = "dev")]
pub const HOLDS_MORE: &[(&str, &str)] = &[
    (
        "minimax-released",
        "the release's stored form: beside each NVFP4 expert matrix the activations' `input_global_scale`, as the release holds it, which no reader of the weights takes",
    ),
    ("qwen35-wide", "a part of a vision tower beside the text model, to hold that the description leaves it; the Qwen3.5 loader's case"),
    ("minicpm", "a tensor of the vision tower and one of the merger beside the text model, to hold that the description leaves them; the Qwen3.5 loader's case"),
];

/// The README's families whose word is in none of their releases' model types or architectures, with the word that is; and those whose word is in another's
/// too (Ling's in Inkling's and in Docling's, A.X's in MiniMax's), with one that is theirs alone.
#[cfg(feature = "dev")]
const README_WORDS: &[(&str, &str)] = &[("Hunyuan", "hyv4"), ("Bienenelfe", "kolibri1"), ("Ling", "bailing"), ("A.X", "axk")];

/// The fixtures of tests/logits against the cases (`cases`: each id, and whether it wants a reference fixture: a random model with a CPU reference): a
/// case that wants one and has none, and a fixture of no case.
#[cfg(feature = "dev")]
pub fn fixtures_and_cases(cases: &[(&str, bool)], fixtures: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for (id, wants) in cases {
        if *wants && !fixtures.iter().any(|f| *f == format!("{id}.json.gz")) {
            out.push(format!(
                "the case {id} (src/logits.rs `cases`) has a CPU reference and no reference fixture, tests/logits/{id}.json.gz: `glyd-engine addfamily` records it from that reference on the case's seed"
            ));
        }
    }
    for f in fixtures.iter().filter(|f| f.ends_with(".json.gz")) {
        if !cases.iter().any(|(id, _)| *f == format!("{id}.json.gz") || f.starts_with(&format!("{id}."))) {
            out.push(format!("tests/logits/{f} is the fixture of no case of src/logits.rs (`cases`): add its case, or take the file out"));
        }
    }
    out
}

/// The fixture configs (`fixture_configs`' names) against tests/fixtures/descriptions.json: a config with no record, and a record of no config.
#[cfg(feature = "dev")]
pub fn configs_and_records(configs: &[String], recorded: &serde_json::Map<String, Value>) -> Vec<String> {
    let mut out: Vec<String> = configs
        .iter()
        .filter(|n| !recorded.contains_key(*n))
        .map(|n| format!("tests/fixtures/{n} has no record in tests/fixtures/descriptions.json: `glyd-engine addfamily` records its description"))
        .collect();
    out.extend(
        recorded
            .keys()
            .filter(|k| !configs.contains(k))
            .map(|k| format!("tests/fixtures/descriptions.json records {k}, which is no fixture now: take its record out, or put the fixture back")),
    );
    out
}

/// The cases of the logits checks against kindcheck's (`kindcheck::CASES`): a case kindcheck does not run and `NOT_KINDCHECKED` does not name, and a
/// kindcheck case that is no case.
#[cfg(feature = "dev")]
pub fn kindcheck_cases(ids: &[&str], kindcheck: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for id in ids.iter().filter(|id| !kindcheck.contains(id) && !NOT_KINDCHECKED.iter().any(|n| n.0 == **id)) {
        out.push(format!(
            "the case {id} (src/logits.rs) is not one of kindcheck's (src/dynamic/kindcheck.rs `CASES`): add it there, so that the GPU job holds its layer kinds to the CPU reference (or name it in `NOT_KINDCHECKED`, src/addfamily.rs, with why)"
        ));
    }
    for k in kindcheck.iter().filter(|k| !ids.contains(k)) {
        out.push(format!("kindcheck's case {k} (src/dynamic/kindcheck.rs `CASES`) is no case of src/logits.rs: add the case, or take the name out"));
    }
    for (n, _) in NOT_KINDCHECKED.iter().filter(|n| kindcheck.contains(&n.0)) {
        out.push(format!("{n} is one of kindcheck's cases and named in `NOT_KINDCHECKED` (src/addfamily.rs): take it out of the list"));
    }
    out
}

/// The tensors of a checkpoint (`have`) that its description (`d`) does not read, in order.
#[cfg(feature = "dev")]
pub fn not_read(d: &crate::runtime::describe::Described, have: &std::collections::BTreeSet<String>) -> Vec<String> {
    let names = d.names();
    have.iter().filter(|n| !names.contains(*n)).cloned().collect()
}

/// Each random case's small model, made: one that holds tensors its description does not read (`not_read`) and `HOLDS_MORE` does not name. A model that
/// does not describe from its directory is not held here (its family's loader reads it its own way). Sixteen cases at a time.
#[cfg(feature = "dev")]
pub fn small_models(cases: &[crate::logits::Case]) -> Vec<String> {
    use crate::logits::Weights;
    let random: Vec<(&str, fn(&Path) -> Result<()>)> = cases
        .iter()
        .filter_map(|c| match c.weights {
            Weights::Random(make) => Some((c.id, make)),
            Weights::Hub(_) => None,
        })
        .collect();
    let mut out = Vec::new();
    for part in random.chunks(16) {
        out.extend(std::thread::scope(|s| {
            let jobs: Vec<_> = part
                .iter()
                .map(|&(id, make)| {
                    s.spawn(move || -> Option<String> {
                        let dir = std::env::temp_dir().join(format!("glyd-addfamily-{id}-{}", std::process::id()));
                        let _ = std::fs::remove_dir_all(&dir);
                        let found = (|| -> Result<Option<String>> {
                            make(&dir)?;
                            let Ok((d, _)) = crate::runtime::describe::describe_dir(&dir) else { return Ok(None) };
                            let extra = not_read(&d, &crate::runtime::names::index_names(&dir)?);
                            let named = HOLDS_MORE.iter().any(|h| h.0 == id);
                            if extra.is_empty() {
                                return Ok(named.then(|| {
                                    format!("`HOLDS_MORE` (src/addfamily.rs) names the case {id}, whose small model holds only what its description reads: take it out")
                                }));
                            }
                            let first = extra.iter().take(3).cloned().collect::<Vec<_>>().join(", ");
                            Ok((!named).then(|| {
                                format!(
                                    "the small model of the case {id} (src/logits.rs) holds {} tensors its description does not read ({first}{}): a save holds only what a description reads, so a save of it is not its source; draw only the tensors the description reads (or name the case in `HOLDS_MORE`, src/addfamily.rs, with why)",
                                    extra.len(),
                                    if extra.len() > 3 { ", ..." } else { "" }
                                )
                            }))
                        })();
                        let _ = std::fs::remove_dir_all(&dir);
                        found.unwrap_or_else(|e| Some(format!("the small model of the case {id} (src/logits.rs) could not be made and read: {}", e.msg)))
                    })
                })
                .collect();
            jobs.into_iter().filter_map(|j| j.join().expect("a case's thread")).collect::<Vec<_>>()
        }));
    }
    out
}

/// The families README.md's table lists (`| Family | Levels |`), in order, without the logo before a name.
#[cfg(feature = "dev")]
pub fn readme_families(readme: &str) -> Vec<String> {
    let Some((_, after)) = readme.split_once("| Family | Levels |") else { return Vec::new() };
    after
        .lines()
        .skip(2)
        .take_while(|l| l.starts_with('|'))
        .filter_map(|l| l.split('|').nth(1)?.rsplit('>').next().map(|n| n.trim().to_string()))
        .filter(|n| !n.is_empty())
        .collect()
}

/// A name in lower case without spaces, dots, dashes or underscores: "Domyn Edge" and `domynedge`, "A.X" and `axk2`'s "ax".
#[cfg(feature = "dev")]
fn squashed(s: &str) -> String {
    s.chars().filter(|c| !matches!(c, ' ' | '.' | '-' | '_')).flat_map(char::to_lowercase).collect()
}

/// Whether the config `c` is a release of the README's family `f`: the family's word (`README_WORDS` where it is another) in its model type, its text model's
/// or its architecture's.
#[cfg(feature = "dev")]
pub fn is_of(f: &str, c: &Value) -> bool {
    let text_type = c.get("text_config").and_then(|t| t.get("model_type")).and_then(Value::as_str).unwrap_or("");
    let arch: Vec<&str> = c.get("architectures").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).collect();
    let said = squashed(&format!("{} {text_type} {}", c.get("model_type").and_then(Value::as_str).unwrap_or(""), arch.join(" ")));
    let word = README_WORDS.iter().find(|w| w.0 == f).map_or_else(|| squashed(f), |w| w.1.to_string());
    said.contains(&word)
}

/// README.md's families against the fixture configs (`configs`): a family no config a row of src/support.rs runs is of (`is_of`).
#[cfg(feature = "dev")]
pub fn readme_and_rows(families: &[String], configs: &[(String, Value)]) -> Vec<String> {
    families
        .iter()
        .filter(|f| !configs.iter().any(|(_, c)| is_of(f, c) && crate::support::family(&c.to_string(), "m").is_ok()))
        .map(|f| {
            format!(
                "README.md lists the family {f}, and no fixture config of it (its word in a model type or an architecture) is one a row of src/support.rs runs: record a release's header (`glyd-engine intake ORG/NAME --record glyd-engine/tests/fixtures/headers`), or take the row out"
            )
        })
        .collect()
}

/// Every way the tree (`engine`: glyd-engine/ of it) holds a family half added, each a sentence that names the file and what to do; none where every family
/// is whole. The small models are made (a minute in a debug build).
#[cfg(feature = "dev")]
pub fn half_added(engine: &Path) -> Result<Vec<String>> {
    let cases = crate::logits::cases();
    let wants: Vec<(&str, bool)> = cases.iter().map(|c| (c.id, c.cpu.is_some() && matches!(c.weights, crate::logits::Weights::Random(_)))).collect();
    let ids: Vec<&str> = cases.iter().map(|c| c.id).collect();
    let configs = fixture_configs(engine)?;
    let recorded = read_json(&engine.join("tests/fixtures/descriptions.json"))?;
    let recorded = recorded.as_object().ok_or_else(|| Error("tests/fixtures/descriptions.json: not an object".into()))?;
    let readme = std::fs::read_to_string(engine.join("../README.md")).map_err(|e| Error(format!("README.md: {e}")))?;
    let mut out = fixtures_and_cases(&wants, &files(&engine.join("tests/logits"))?);
    out.extend(configs_and_records(&configs.iter().map(|c| c.0.clone()).collect::<Vec<_>>(), recorded));
    out.extend(kindcheck_cases(&ids, &crate::dynamic::kindcheck::CASES));
    out.extend(readme_and_rows(&readme_families(&readme), &configs));
    out.extend(small_models(&cases));
    Ok(out)
}

/// The fixture configs' records added to tests/fixtures/descriptions.json where it has none (in `fixture_configs`' order, as the test writes the file),
/// each said; a record that differs from the one recorded is said and kept. The names recorded.
#[cfg(feature = "dev")]
fn record_new(engine: &Path) -> Result<Vec<String>> {
    let path = engine.join("tests/fixtures/descriptions.json");
    let was = read_json(&path)?;
    let was = was.as_object().ok_or_else(|| Error(format!("{}: not an object", path.display())))?;
    let (mut out, mut added) = (serde_json::Map::new(), Vec::new());
    for (name, cfg) in fixture_configs(engine)? {
        let now = record_of(&cfg);
        match was.get(&name) {
            Some(r) if *r != now => {
                println!("{name}: its description is not the one recorded (a builder changed it): kept; GLYD_BLESS_DESCRIPTIONS=1 and the test fixture_descriptions_are_unchanged record it, where the change is meant");
                out.insert(name, r.clone());
            }
            Some(r) => {
                out.insert(name, r.clone());
            }
            None => {
                println!(
                    "{name}: its description recorded ({})",
                    now.get("refused").map_or_else(|| format!("{} blocks, {} tensors", now["blocks"], now["tensors"]), |r| format!("refused: {r}"))
                );
                added.push(name.clone());
                out.insert(name, now);
            }
        }
    }
    // (records of no fixture are kept, and `half_added` says them)
    let stale: Vec<(String, Value)> = was.iter().filter(|(k, _)| !out.contains_key(*k)).map(|(k, v)| (k.clone(), v.clone())).collect();
    out.extend(stale);
    if !added.is_empty() {
        let text = serde_json::to_string_pretty(&Value::Object(out)).map_err(|e| Error(e.to_string()))? + "\n";
        std::fs::write(&path, text).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    }
    Ok(added)
}

/// The bound a reference fixture holds the engine's lossless level to: the layer kinds' (`logits::KIND_BOUND`), as `logitsrecord --bound` reads it.
#[cfg(feature = "dev")]
fn kind_bound() -> String {
    match crate::logits::KIND_BOUND {
        crate::logits::Bound::Kl { mean, max, top1 } => format!("kl:{mean}:{max}:{top1}"),
        crate::logits::Bound::Bits => "bits".into(),
    }
}

/// Each case's reference fixture recorded from its CPU reference where it has none (and anew for the cases `again` names).
#[cfg(feature = "dev")]
fn record_fixtures(engine: &Path, again: &[&str]) -> Result<()> {
    let dir = engine.join("tests/logits");
    if let Some(id) = again.iter().find(|id| !crate::logits::cases().iter().any(|c| c.id == **id)) {
        return Err(Error(format!("--case {id}: no case of src/logits.rs")));
    }
    for c in crate::logits::cases() {
        let out = dir.join(format!("{}.json.gz", c.id));
        let random = matches!(c.weights, crate::logits::Weights::Random(_));
        if c.cpu.is_none() || !random || (out.exists() && !again.contains(&c.id)) {
            continue;
        }
        let note = format!("{}: its small model on the CPU reference of its description; no GPU has run the case", c.family);
        let a = crate::args::Args::from(
            ["logitsrecord", c.id, "--from", "cpu", "--out", &out.display().to_string(), "--bound", &kind_bound(), "--note", &note].map(String::from),
        );
        crate::logits::record(&a)?;
    }
    Ok(())
}

/// The lists a new case's name goes in, as the command prints them.
#[cfg(feature = "dev")]
pub const LISTS: &[&str] = &[
    "src/logits.rs `cases`: the case (its id, its family's words, its random model, its engine and its CPU reference); `random_model` and `load_dyn` find it by it",
    "src/dynamic/kindcheck.rs `CASES`: its id, so that the GPU job's kindcheck holds its layer kinds (checked here)",
    "src/pack.rs `a_dense_loaders_save_loads_as_its_source`: its id, where the dense loader runs it (a family of `runtime::describe::LAYERS`: that test names one with no case)",
];

/// `glyd-engine addfamily [ORG/NAME ...] [--revision R] [--case CASE,...]`: whether nothing is half added after its steps.
#[cfg(feature = "dev")]
pub fn run(a: &crate::args::Args) -> Result<bool> {
    let engine = tree();
    if !engine.join("tests/fixtures/descriptions.json").is_file() {
        return Err(Error(format!("{}: not the source tree this build was made from (addfamily runs in its own checkout)", engine.display())));
    }
    let headers = engine.join("tests/fixtures/headers");
    let revision = a.flag("revision").filter(|r| !r.is_empty()).unwrap_or("main");
    for repo in a.pos.iter().skip(1) {
        if !repo.contains('/') {
            return Err(Error(format!("{repo}: a Hub repo, ORG/NAME")));
        }
        crate::intake::take_in(repo, revision, Some(&headers))?;
        println!();
    }
    let added = record_new(&engine)?;
    if added.is_empty() {
        println!("tests/fixtures/descriptions.json: every fixture config has its record");
    }
    let again: Vec<&str> = a.flag("case").unwrap_or("").split(',').filter(|s| !s.is_empty()).collect();
    record_fixtures(&engine, &again)?;
    println!("\nThe lists a case's name goes in:");
    for l in LISTS {
        println!("  {l}");
    }
    let found = half_added(&engine)?;
    if found.is_empty() {
        println!("\nNo family is half added.");
    } else {
        println!("\nHalf added ({}):", found.len());
        for f in &found {
            println!("  {f}");
        }
    }
    Ok(found.is_empty())
}

#[cfg(all(test, feature = "dev"))]
mod tests {
    use super::*;

    /// No family is half added in the tree: every case with a CPU reference has its reference fixture and every fixture its case, every fixture config its
    /// recorded description and every record its config, every case is one of kindcheck's (or says why not), every small model holds only the tensors its
    /// description reads, and every family README.md lists has a recorded config a support row runs. Each finding is a sentence that says what to do.
    #[test]
    fn no_family_is_half_added() {
        let found = half_added(&tree()).unwrap();
        assert!(found.is_empty(), "a family half added:\n{}", found.join("\n"));
    }

    /// Each check says what it finds, in a sentence that names the file and what to do: a case with no fixture and a fixture with no case; a config with no
    /// record and a record with no config; a case kindcheck lacks, a kindcheck case that is none, and a case `NOT_KINDCHECKED` names that kindcheck runs; a
    /// tensor a description does not read; a README family with no config a row runs.
    #[test]
    fn a_half_added_family_is_said() {
        let found = fixtures_and_cases(&[("a", true), ("b", false), ("c", true)], &["c.json.gz".into(), "c.sm89-l4-58sm.json.gz".into(), "d.json.gz".into()]);
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(found[0].contains("the case a ") && found[0].contains("tests/logits/a.json.gz") && found[1].starts_with("tests/logits/d.json.gz"), "{found:?}");

        let recorded: serde_json::Map<String, Value> =
            [("headers/x.json".to_string(), Value::Null), ("gone.json".to_string(), Value::Null)].into_iter().collect();
        let found = configs_and_records(&["headers/x.json".into(), "headers/new.json".into()], &recorded);
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(
            found[0].starts_with("tests/fixtures/headers/new.json has no record") && found[1].contains("records gone.json, which is no fixture"),
            "{found:?}"
        );

        let found = kindcheck_cases(&["a", "b", "qwen4x-cb"], &["a", "z", "qwen4x-cb"]);
        assert_eq!(found.len(), 3, "{found:?}");
        assert!(found[0].contains("the case b ") && found[0].contains("kindcheck.rs `CASES`"), "{found:?}");
        assert!(found[1].contains("kindcheck's case z ") && found[2].contains("qwen4x-cb is one of kindcheck's cases"), "{found:?}");

        let d = crate::runtime::describe::describe(&serde_json::json!({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 32, "num_hidden_layers": 1, "vocab_size": 64,
            "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 48, "rms_norm_eps": 1e-5, "tie_word_embeddings": true,
        }))
        .unwrap();
        let mut have = d.names();
        assert!(not_read(&d, &have).is_empty());
        have.insert("model.vision_tower.patch.weight".into());
        assert_eq!(not_read(&d, &have), ["model.vision_tower.patch.weight"]);

        let readme = "# x\n\n| Family | Levels |\n| :--- | :--- |\n| <img src=\"a.png\" alt=\"\"> Llama | penguin |\n| Nothing | penguin |\n\nmore\n";
        assert_eq!(readme_families(readme), ["Llama", "Nothing"]);
        let llama = serde_json::json!({"architectures": ["LlamaForCausalLM"], "model_type": "llama"});
        let found = readme_and_rows(&readme_families(readme), &[("runtime/llama_model.json".into(), llama)]);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].starts_with("README.md lists the family Nothing"), "{found:?}");
    }

    /// The kinds' bound is the one the reference fixtures hold, as `logitsrecord --bound` reads it.
    #[test]
    fn a_reference_fixture_is_recorded_at_the_kinds_bound() {
        assert_eq!(kind_bound(), "kl:0.0001:0.00025:0.85");
    }
}
