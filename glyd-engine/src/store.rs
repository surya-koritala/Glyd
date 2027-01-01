//! A model ready to run, made on first use: the Hub checkpoint packed into the engine's cache (its level's layout), once.
//!
//! The cache is `$GLYD_CACHE`, else `$XDG_CACHE_HOME/glyd`, else `~/.cache/glyd`; a packed model lives in `packed/<model>-<revision>-<layout>/`, made beside the final name and
//! renamed into it, so a run that stops leaves nothing half made. The executor's 12-bit KV tables are kept in `kv12/` (src/dynamic/kv12.rs).

use crate::ffi::{err, Error, Result};
use crate::hub::{self, Address, Answers, Entry, Hub, HubError, Remote};
use crate::pack::Behind;
use crate::ui::{fmt_time, gb, Bar, Done, Refusal, Ui};
use crate::weights::Layout;
use glyd_gpu::save::Source;
use std::cell::RefCell;
use std::path::{Path, PathBuf};

pub fn cache_root() -> PathBuf {
    if let Some(p) = std::env::var_os("GLYD_CACHE") {
        return p.into();
    }
    if let Some(p) = std::env::var_os("XDG_CACHE_HOME") {
        return Path::new(&p).join("glyd");
    }
    Path::new(&crate::os::home()).join(".cache").join("glyd")
}

fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| Error(e.to_string()))
}

/// The directory name of a packed model: the repo (or directory) name, the revision's first eight characters (where it has one) and the layout (the compact one, which glyd.json names as the tiered, `a`).
pub fn packed_name(source: &glyd_gpu::save::Source, layout: Layout) -> String {
    let base: String = source.repo.trim_end_matches('/').rsplit('/').take(2).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("--");
    let rev = source.revision.as_deref().map_or(String::new(), |r| format!("-{}", &r[..r.len().min(8)]));
    format!("{base}{rev}-{}", if layout == Layout::Compact { "a" } else { layout.name() })
}

/// `packed_name` with the parts' levels after the layout, where they are not the family's (`Parts::tag`: `-i4+attention.kestrel`).
pub fn packed_name_by(source: &glyd_gpu::save::Source, layout: Layout, table: Option<crate::parts::Parts>) -> String {
    packed_name(source, layout) + &table.map_or(String::new(), |t| t.tag())
}

/// The layout's name in the last word of a packed copy's name, without its parts' levels (`packed_name_by`).
pub fn layout_word(word: &str) -> &str {
    word.split('+').next().unwrap_or(word)
}

/// The new packed directory `tmp`, whole, put in the place of the old one `dir`, which is moved aside first and taken out last: a run stopped at any point
/// leaves one of the two, the new in its place or the old where `put_back` finds it. One that cannot take the old one's place leaves it there.
fn replace_old(dir: &Path, tmp: &Path) -> Result<()> {
    let old = aside(dir);
    io(std::fs::rename(dir, &old))?;
    if let Err(e) = std::fs::rename(tmp, dir) {
        let _ = std::fs::rename(&old, dir);
        return Err(Error(e.to_string()));
    }
    let _ = std::fs::remove_dir_all(&old);
    Ok(())
}

/// Where `replace_old` has the directory `dir` until the new one is in its place.
fn aside(dir: &Path) -> PathBuf {
    dir.with_file_name(format!(".old-{}", dir.file_name().unwrap_or_default().to_string_lossy()))
}

/// What a run stopped in `replace_old` left of the old directory: back in its place where the new one is not there, else taken out. With the cache's lock held, so
/// that no other run is between the two moves.
fn put_back(dir: &Path) {
    let old = aside(dir);
    if old.exists() && (dir.exists() || std::fs::rename(&old, dir).is_err()) {
        let _ = std::fs::remove_dir_all(&old);
    }
}

// ---- the pieces of a first run, in the order `glyd run` takes them ------------------------------------------------------------------------------------------

/// A Hub repo id: ORG/NAME, no more.
pub fn looks_like_repo(model: &str) -> bool {
    let ok = |p: &str| !p.is_empty() && p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    let mut it = model.split('/');
    matches!((it.next(), it.next(), it.next()), (Some(a), Some(b), None) if ok(a) && ok(b))
}

/// How the Hub at `hub` is given a token that it takes: by a login, or where a variable of the environment has one, which goes before a login, by that.
fn with_a_token(hub: &Address, whose: &str) -> String {
    let from = format!("{hub}/settings/tokens");
    match hub::token_variable() {
        Some(k) => format!("set {k} to a token{whose}, from {from}   (it goes before the one of glyd login)"),
        None => format!("run: glyd login   (it takes a token{whose} from {from})"),
    }
}

/// The refusal of `hub` to say anything of `model`, in words. Where it does not accept the token that was sent, that is said too: it may be the reason, and with a wrong name it is not.
pub fn hub_refusal<S: Answers>(hub: &Hub<S>, model: &str) -> Refusal {
    let at = hub.address();
    let what = format!("{} would not show {model}: the name is wrong, or it is a gated or private model", at.named());
    let name = "the name (ORG/NAME, as in google/gemma-4-12B-it)";
    if hub.has_token() && matches!(hub.whoami(), Err(HubError::Denied(401))) {
        return Refusal::new(format!("{what}. And it doesn't accept your token"), format!("{}. Then check {name}", hub::another_token()));
    }
    let mirror = if at.is_another() { ", and HF_ENDPOINT, the address that is asked in place of huggingface.co" } else { "" };
    Refusal::new(what, format!("Check {name}{mirror}. For a gated model, accept its licence at {at}/{model}, then {}", with_a_token(&at, "")))
}

/// The words that say a refusal is of a gated model the token cannot reach (`gated_refusal`): the service answers such a pull 403.
pub const GATED: &str = "is a gated model on the Hugging Face Hub";

/// A gated model whose files the token here cannot reach, refused in words (#243: the Hub's gate is the one that holds, and Glyd asks nothing of its own):
/// that the Hub gates it, and how access is had, its terms accepted on its page by an account whose token Glyd then sends (`glyd login`). `gate`: the
/// Hub's `gated` (`manual`: its authors grant access by hand); `token`: whether a token was sent; `hub`: the Hub's address.
pub fn gated_refusal(model: &str, gate: &str, token: bool, hub: &Address) -> Refusal {
    let what = if token {
        format!("{model} {GATED}, and the Hugging Face token here has no access to it")
    } else {
        format!("{model} {GATED}: its files are given only to an account that has accepted its terms, and no Hugging Face token is set here")
    };
    let wait = if gate == "manual" { " (its authors grant access by hand: its page says when they have)" } else { "" };
    Refusal::new(
        what,
        format!(
            "Accept its terms on its page, {}, signed in to the Hub{wait}; then {}",
            crate::license::card_url(model, hub),
            with_a_token(hub, " of that account")
        ),
    )
}

/// Whether a refusal is a gated model's (`gated_refusal`).
pub fn is_gated(r: &Refusal) -> bool {
    r.what.contains(GATED)
}

/// Why the Hub refused a file of `model` (`HubError::Denied`): where it says the repo is gated, a gated model's words (`gated_refusal`); else
/// `hub_refusal`'s. `remote`: the repo as listed, where it was, which says whether it is gated; else the Hub is asked.
pub fn refused<S: Answers>(hub: &Hub<S>, model: &str, remote: Option<&Remote<S>>) -> Refusal {
    let gate = match remote {
        Some(r) => r.gated.clone(),
        None => hub.about(model).ok().and_then(|(g, _)| g),
    };
    match gate {
        Some(g) => gated_refusal(model, &g, hub.has_token(), &hub.address()),
        None => hub_refusal(hub, model),
    }
}

/// Whether every parameter the Hub counts is a 32-bit float, a float16 or a bf16: what the loader reads as they are, each matrix rounded to bf16.
fn floats_alone(dtypes: &[(String, u64)]) -> bool {
    !dtypes.is_empty() && dtypes.iter().all(|(d, n)| *n == 0 || matches!(d.as_str(), "F32" | "F16" | "BF16" | "I64" | "I32"))
}

/// `check_dtypes` with the model's config.json (`config`, read where a refusal needs it): an encoder (`embed::is_encoder`) in whole floats is run, its
/// matrices rounded to bf16 as they are read; any other is refused as `check_dtypes` says.
pub fn dtypes_refused(
    model: &str,
    weights: u64,
    dtypes: &[(String, u64)],
    packed: bool,
    config: impl FnOnce() -> Option<serde_json::Value>,
) -> Option<Refusal> {
    let refused = check_dtypes(model, weights, dtypes, packed)?;
    match floats_alone(dtypes) && config().is_some_and(|c| crate::embed::is_encoder(&c)) {
        true => None,
        false => Some(refused),
    }
}

/// A checkpoint that is not bf16 (the Hub counts the parameters of each dtype; `weights` is the safetensors' bytes), refused in words: Glyd packs bf16 weights. `packed`: a repo whose glyd.json says
/// glyd-v7, whose buffers are bytes and words of packs, not weights.
pub fn check_dtypes(model: &str, weights: u64, dtypes: &[(String, u64)], packed: bool) -> Option<Refusal> {
    if packed || dtypes.is_empty() {
        return None;
    }
    let n = |k: &str| dtypes.iter().find(|(d, _)| d == k).map_or(0, |(_, n)| *n);
    let bf16 = 2 * (n("BF16") + n("F16"));
    if weights > bf16 && (weights - bf16) as f64 >= 0.05 * weights as f64 {
        if n("F32") * 4 > weights / 2 {
            return Some(Refusal::unsupported(
                format!("{model} is stored in 32-bit floats, and Glyd packs bf16 weights"),
                "Run a bf16 version of the model if there is one (most models publish one)",
            ));
        }
        let kind = if n("F8_E4M3") > n("U8").max(n("I8")) { "FP8" } else { "4-bit" };
        return Some(Refusal::unsupported(
            format!("{model} is already quantized ({kind}) in a stored form Glyd does not decode, and Glyd packs bf16 weights"),
            "Run the model's bf16 version (usually the same name without -FP8, -AWQ or -GPTQ), or a quantization of it Glyd decodes: AWQ, GPTQ, \
             bitsandbytes, ModelOpt NVFP4 or compressed-tensors (its config.json's quantization_config), MLX, or a quantized GGUF file",
        ));
    }
    if n("F16") > n("BF16") {
        return Some(Refusal::unsupported(
            format!("{model} is stored in float16, and Glyd packs bfloat16 weights"),
            "Use the model's bf16 version if it has one",
        ));
    }
    None
}

/// MODEL, a directory or a repo in the Hub's cache that lacks none of its files (`hub::lacking`). One that lacks some is none, to be downloaded (what is
/// missing alone is fetched), and offline is refused, naming the file and the command that fetches it.
pub fn held(model: &str) -> Done<Option<Source>> {
    let Ok(s) = Source::find(model) else { return Ok(None) };
    if Path::new(model).is_dir() || hub::lacking(&hub::hub_cache(), model).is_none() {
        return Ok(Some(s));
    }
    if hub::offline() {
        let (what, fix) = hub::offline_refusal(model);
        return Err(Refusal::new(what, fix));
    }
    Ok(None)
}

/// The model's files on the Hub, or why not: the repo listed, its weights counted by dtype (a checkpoint that is not bf16 is refused here, before any download).
pub fn hub_plan(model: &str, ui: &RefCell<Ui>) -> Done<(Hub, Remote, Vec<Entry>)> {
    hub_plan_as(model, ui, false)
}

/// `hub_plan` of a release the dynamic engine runs as it is (`exact`: an FP8 or FP4 checkpoint is not refused; GLY-354).
pub fn hub_plan_as(model: &str, ui: &RefCell<Ui>, exact: bool) -> Done<(Hub, Remote, Vec<Entry>)> {
    hub_plan_at(model, "main", ui, exact)
}

/// `hub_plan_as` of the model as it is at `revision` (a branch, a tag or a commit).
pub fn hub_plan_at(model: &str, revision: &str, ui: &RefCell<Ui>, exact: bool) -> Done<(Hub, Remote, Vec<Entry>)> {
    if !looks_like_repo(model) {
        return Err(Refusal::new(
            format!("{model}: no such directory, and not a Hugging Face name"),
            "Give a directory with the model, or its Hub name (ORG/NAME, as in google/gemma-4-12B-it)",
        ));
    }
    if hub::offline() {
        let (what, fix) = hub::offline_refusal(model);
        return Err(Refusal::new(what, fix));
    }
    ui.borrow_mut().status("Reading the model's details...");
    plan_at(Hub::from_env(), model, revision, exact)
}

/// `hub_plan_as` on `hub` (the environment's, or a test's): the repo `model` (a Hub id) listed, the files a download takes, its weights counted by dtype.
pub fn plan_on<S: Answers>(hub: Hub<S>, model: &str, exact: bool) -> Done<(Hub<S>, Remote<S>, Vec<Entry<S>>)> {
    plan_at(hub, model, "main", exact)
}

/// `plan_on` of the model as it is at `revision`.
fn plan_at<S: Answers>(hub: Hub<S>, model: &str, revision: &str, exact: bool) -> Done<(Hub<S>, Remote<S>, Vec<Entry<S>>)> {
    if !hub::is_revision(revision) {
        return Err(Refusal::new(format!("--revision {revision:?} is no revision of a model"), format!("Give {}", hub::REVISION)));
    }
    let remote = match hub.list(model, revision) {
        Ok(r) => r,
        Err(HubError::Denied(_)) => return Err(hub_refusal(&hub, model)),
        Err(e) => return Err(Refusal::new(format!("cannot read {model} from the Hugging Face Hub ({e})"), e.fix())),
    };
    // (a gated repo lists its files to anyone and gives them to an account with access alone: one the token here cannot reach is refused now, in words,
    // before anything is fetched)
    if remote.gated.is_some() {
        match hub.reach(&remote) {
            Err(HubError::Denied(_)) => return Err(refused(&hub, model, Some(&remote))),
            Err(e) => return Err(Refusal::new(format!("cannot read {model} from the Hugging Face Hub ({e})"), e.fix())),
            Ok(()) => {}
        }
    }
    let cannot = |e: HubError| match e {
        HubError::Denied(_) => refused(&hub, model, Some(&remote)),
        e => Refusal::new(format!("cannot read {model}'s index of its shards from the Hugging Face Hub ({e})"), e.fix()),
    };
    let wanted = match hub.folder_index(&remote).map_err(cannot)? {
        None => hub::wanted(&remote),
        Some(index) => {
            let config = hub.text(model, &remote.commit, "config.json").ok();
            hub::wanted_reading(&remote, &folder_shards(&remote, &index, config.as_deref()).map_err(cannot)?)
        }
    };
    let weights: u64 = wanted.iter().filter(|e| e.path.ends_with(".safetensors")).map(|e| e.size).sum();
    if weights == 0 {
        return Err(Refusal::unsupported(
            format!("{model} has no safetensors weights"),
            "Glyd reads .safetensors checkpoints, which most models on the Hub have",
        ));
    }
    let packed = remote.files.iter().any(|e| e.path == "glyd.json") && hub.text(model, revision, "glyd.json").ok().is_some_and(|t| glyd_v7_level(&t).is_some());
    let config = || hub.text(model, &remote.commit, "config.json").ok().and_then(|t| serde_json::from_str(&t).ok());
    if let Some(r) = dtypes_refused(model, weights, &remote.dtypes, packed || exact, config) {
        return Err(r);
    }
    Ok((hub, remote, wanted))
}

/// Of the shards in folders that `remote`'s root index (`index`, its text: `Hub::folder_index`) names, those a download takes: each that holds a tensor the
/// model's description reads (its config.json's text, `config`). Cosmos3-Edge's two shards of `transformer/` hold its text model, and its generator's
/// tensors beside it, which are downloaded with them (a shard is fetched whole); its vision encoder's shard holds the tower alone and is left. A model no
/// description builder takes (or no config) takes every shard its index names.
pub fn folder_shards<'a, S>(remote: &'a Remote<S>, index: &str, config: Option<&str>) -> std::result::Result<Vec<&'a Entry<S>>, HubError> {
    let named = |c: &str| {
        let v: serde_json::Value = serde_json::from_str(index).ok()?;
        let names = v.get("weight_map")?.as_object()?;
        Some(crate::runtime::config::ModelConfig::parse(c).ok()?.with_names(names.keys().map(String::as_str)))
    };
    let reads = config.and_then(named).and_then(|c| crate::runtime::describe::describe_config(&c).ok()).map(|d| d.names());
    let keep = |tensors: &[String]| reads.as_ref().is_none_or(|r| tensors.iter().any(|t| r.contains(t)));
    Ok(hub::shards(remote, Some(index), &keep)?.into_iter().filter(|e| e.path.contains('/')).collect())
}

/// The level a glyd.json (text) names where it is a glyd-v7 save's, by its name now (a save made under an earlier name of the level says that one).
fn glyd_v7_level(glyd_json: &str) -> Option<String> {
    let m = glyd_gpu::json::parse(glyd_json).ok()?;
    let level = (m.get("format")?.as_str()? == "glyd-v7").then(|| m.get("level")?.as_str())??;
    Some(crate::levels::by_name(level).map_or(level, |l| l.name).to_string())
}

/// The pre-packed repo `repo` of a model at `level` (kestrel or linnet), planned as `hub_plan` plans a model, or None where the Hub has no such repo or it is not a glyd-v7 save of that level
/// (the caller packs the bf16 model here instead). A repo the Hub would not show is none: it answers 401 for a name that is not there as for a private one.
pub fn hub_plan_packed(repo: &str, level: &str, ui: &RefCell<Ui>) -> Done<Option<(Hub, Remote, Vec<Entry>)>> {
    if !looks_like_repo(repo) || hub::offline() {
        return Ok(None);
    }
    ui.borrow_mut().status("Looking for a pre-packed download...");
    packed_plan_on(Hub::from_env(), repo, level)
}

/// `hub_plan_packed` on `hub` (the environment's, or a test's).
pub fn packed_plan_on<S: Answers>(hub: Hub<S>, repo: &str, level: &str) -> Done<Option<(Hub<S>, Remote<S>, Vec<Entry<S>>)>> {
    let remote = match hub.list(repo, "main") {
        Ok(r) => r,
        Err(HubError::Denied(_)) => return Ok(None),
        Err(e) => return Err(Refusal::new(format!("cannot read {repo} from the Hugging Face Hub ({e})"), e.fix())),
    };
    let wanted = packed_files(&remote, hub.text(repo, "main", "glyd.json").ok().as_deref(), level);
    Ok(wanted.map(|w| (hub, remote, w)))
}

/// The files to download of a repo whose glyd.json (text, where it has one) is a glyd-v7 save of `level`, else None.
fn packed_files<S: Clone>(remote: &Remote<S>, glyd_json: Option<&str>, level: &str) -> Option<Vec<Entry<S>>> {
    (remote.files.iter().any(|e| e.path == "glyd.json") && glyd_v7_level(glyd_json?).as_deref() == Some(level)).then(|| hub::wanted(remote))
}

/// `entries` of `remote` in the cache, with one bar; where they are all there already, nothing is read. A download that fetched something (a pull, or the
/// first run of a model that was not here) ends with the line of the model's license as the Hub states it (`license::line`, #243); `glyd pull` says it
/// where nothing was fetched too.
pub fn download(hub: &Hub, remote: &Remote, entries: &[Entry], model: &str, ui: &RefCell<Ui>) -> Done<()> {
    let need = hub.missing(remote, entries);
    let total: u64 = entries.iter().map(|e| e.size).sum();
    if need > 0 {
        let mut probe = hub.cache().to_path_buf();
        while !probe.exists() && probe.pop() {}
        if let Some(free) = hub::disk_free(&probe) {
            if free < need + (1 << 30) {
                return Err(Refusal::new(
                    format!("the disk holding {} has {} left, and {} are to be downloaded", hub.cache().display(), gb(free), gb(need)),
                    format!(
                        "Free some space, keep the models on another drive: HF_HOME=/path/on/that/drive glyd run {model}, or keep no copy of the weights: \
                         glyd run {model} --load-mode stream"
                    ),
                ));
            }
        }
    }
    let name = model.rsplit('/').next().unwrap_or(model);
    let bar = RefCell::new(Bar::new(&format!("Downloading {name}"), total));
    let shown = std::cell::Cell::new(false);
    let r = hub.fetch(remote, entries, &|done, _| {
        if need > 0 {
            shown.set(true);
            let mut bar = bar.borrow_mut();
            bar.here = hub.here();
            bar.update(&mut ui.borrow_mut(), done, false);
        }
    });
    match r {
        Ok(_) => {}
        Err(HubError::Denied(_)) => return Err(refused(hub, model, Some(remote))),
        Err(e @ (HubError::Network(_) | HubError::Busy(_))) => {
            return Err(Refusal::new(format!("the download of {model} stopped ({e})"), format!("{}: it resumes where it stopped", e.fix())))
        }
        Err(HubError::Other(e)) => return Err(Refusal::new(e, "")),
    }
    hub.pin(remote)?;
    if shown.get() {
        bar.borrow_mut().update(&mut ui.borrow_mut(), total, true);
        let copied = match hub.copied() {
            0 => String::new(),
            n => format!("; {} of it from packs already on this computer", gb(n)),
        };
        ui.borrow_mut().tell(&format!("Downloaded {name} ({}{copied}).", gb(total)));
        ui.borrow_mut().tell(&crate::license::line(&remote.repo, &remote.license, &hub.address()));
    } else {
        ui.borrow_mut().line(&format!("{name} is downloaded already."));
    }
    Ok(())
}

/// What a run that was stopped left in `dir` (the lock is held, so no other run is making anything): the entries whose names start with `prefix`.
fn remove_stale(dir: &Path, prefix: &str) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if e.file_name().to_string_lossy().starts_with(prefix) {
            let p = e.path();
            let _ = if p.is_dir() { std::fs::remove_dir_all(&p) } else { std::fs::remove_file(&p) };
        }
    }
}

/// Whether files can be made in `dir`.
fn writes(dir: &Path) -> bool {
    let probe = dir.join(format!(".writes-{}", std::process::id()));
    let made = std::fs::File::create(&probe).is_ok();
    let _ = std::fs::remove_file(&probe);
    made
}

/// The bytes in the files of a directory (not below it).
fn dir_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir).map_or(0, |d| d.flatten().filter_map(|e| e.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum())
}

/// The engine's cache of packed models.
pub fn packed_root() -> PathBuf {
    cache_root().join("engine")
}

/// Where `source` packed in `layout` is (or would be) in the cache.
pub fn packed_dir(source: &Source, layout: Layout) -> PathBuf {
    packed_root().join(packed_name(source, layout))
}

/// `packed_dir` of the copy whose parts are at the levels of `table`, where the plan has them at others than the family's (`LoadPlan::rest`): beside the other, for a run with less room.
pub fn packed_dir_by(source: &Source, layout: Layout, table: Option<crate::parts::Parts>) -> PathBuf {
    packed_root().join(packed_name_by(source, layout, table))
}

/// Whether `dir` holds a packed model of the layout of this glyd (one packed by glyd 0.27 and before is made again, once).
pub fn is_packed(dir: &Path) -> bool {
    dir.join("engine.safetensors").exists() && crate::weights::earlier_format(dir).is_none()
}

/// Whether `dir` holds a glyd-v7 save in `layout` (a lossy level's pack in the cache: it is there whole or not at all).
pub fn cached_pack(dir: &Path, layout: Layout) -> bool {
    matches!(crate::weights::v7_manifest(dir), Ok(Some((l, _))) if l == layout)
}

/// Whether `dir` holds the save a run reads at `layout` from the cache, whole: a glyd-v7 save in the layout (`cached_pack`), or at penguin the lossless
/// glyd-v4 save in the tiered layout with the embedding packed beside it, which is what the packer makes of a family whose row saves no glyd-v7 penguin
/// (the described layers' row: `pack::run_of`). Counting the second as not there packed such a model again at every start.
pub fn saved(dir: &Path, layout: Layout) -> bool {
    cached_pack(dir, layout) || (layout == Layout::Tiered && is_packed(dir) && matches!(crate::weights::lossless_manifest(dir), Ok(Some(_))))
}

/// A failure of what the engine does for itself (its cache, its packing, its tables), which the other runner does not need: the status that hands the model to it.
fn cannot(e: impl std::fmt::Display) -> Refusal {
    Refusal::unsupported(e.to_string(), "")
}

/// `source` packed for this GPU into the cache (once; a run that stops leaves nothing half made), with a bar by the bytes written. `expect`: about what it comes to.
/// `config`: its config.json, parsed once (the run's).
///
/// A copy that is there and lacks tensors a save made now keeps (`lacking`: an earlier glyd's, of a model whose vision tower it did not read) is made again from
/// the release's files, once, the reason said.
pub fn pack(source: &Source, model: &str, config: &crate::runtime::config::ModelConfig, layout: Layout, expect: u64, ui: &RefCell<Ui>) -> Done<PathBuf> {
    pack_by(source, model, config, layout, None, expect, ui)
}

/// `pack` with the parts at the levels of `table` (`packed_dir_by`).
pub fn pack_by(
    source: &Source,
    model: &str,
    config: &crate::runtime::config::ModelConfig,
    layout: Layout,
    table: Option<crate::parts::Parts>,
    expect: u64,
    ui: &RefCell<Ui>,
) -> Done<PathBuf> {
    pack_in_by(&packed_root(), source, model, config, layout, table, expect, ui)
}

/// The tensors the copy of `source` at `layout` in the cache `root` lacks that a save made now would keep as they are, or holds rounded (`pack::lacks`), by
/// name. None where there is no copy, where it holds them all, and where it cannot be told: the release's files are not all on this computer, so no save could
/// be made of them now.
pub fn lacking_in(root: &Path, source: &Source, config: &crate::runtime::config::ModelConfig, layout: Layout) -> Behind {
    lacking_at(&root.join(packed_name(source, layout)), source, config, layout)
}

/// `lacking_in` of the copy in `dir`.
pub fn lacking_at(dir: &Path, source: &Source, config: &crate::runtime::config::ModelConfig, layout: Layout) -> Behind {
    if !dir.join("glyd.json").exists() {
        return Behind::default();
    }
    crate::pack::lacks(source, Some(config), dir, layout).unwrap_or_default()
}

/// `lacking_in` the engine's cache.
pub fn lacking(source: &Source, config: &crate::runtime::config::ModelConfig, layout: Layout) -> Behind {
    lacking_in(&packed_root(), source, config, layout)
}

/// The line that says a copy is made again for what it lacks or holds rounded: how many tensors, and the first by name.
fn lacking_words(name: &str, behind: &Behind, layout: Layout, dir: &Path) -> String {
    let named = |n: &[String]| match n.len() {
        0 | 1 => n.concat(),
        k => format!("{} and {} more", n[0], k - 1),
    };
    let what = match (behind.gone.is_empty(), behind.rounded.is_empty()) {
        (false, true) => format!("lacks tensors this one keeps ({})", named(&behind.gone)),
        (true, _) => format!("holds its routers' choice biases rounded to 16 bits, where this one keeps the release's 32 ({})", named(&behind.rounded)),
        _ => format!(
            "lacks tensors this one keeps ({}) and holds its routers' choice biases rounded to 16 bits ({})",
            named(&behind.gone),
            named(&behind.rounded)
        ),
    };
    format!(
        "The packed copy of {name} was made by an earlier glyd and {what}: packing it again for this GPU ({}) from the release's files, once: {}",
        layout.name(),
        crate::os::tilde(dir)
    )
}

/// What a run says before it loads the save in `dir` whose routers' choice biases lost their differences when it was made (`pack::rounded_biases`), and how
/// a right one is had. None for any other directory. (A copy of the cache whose release is on this computer was made again before this: `pack`.)
pub fn rounded_words(name: &str, dir: &Path) -> Option<String> {
    rounded_words_in(&packed_root(), &hub::hub_cache(), name, dir)
}

fn rounded_words_in(root: &Path, hub: &Path, name: &str, dir: &Path) -> Option<String> {
    let c = crate::runtime::config::ModelConfig::load(dir).ok()?;
    let r = crate::pack::rounded_biases(dir, &c)?;
    let values = if r.values == 1 { "one value".to_string() } else { format!("at most {} values", r.values) };
    let what = format!(
        "This pack of {name} was made by an earlier glyd, which rounded its routers' choice biases to 16 bits: in {} of {} layers {} experts are left with {values}. For some tokens it takes other experts than the release does, and its replies are further from the release's than they need be.",
        r.layers, r.of, r.experts
    );
    // (a copy of the cache: made again at the next start once the release is here; a pack from the Hub: a newer one is its publisher's to make)
    if let Some(repo) = copy_of(root, dir) {
        return Some(format!("{what} Run: glyd pull {repo}   then start again: it is made again from the release's files, once"));
    }
    let published = dir
        .strip_prefix(hub)
        .ok()
        .and_then(|p| p.components().next())
        .and_then(|p| p.as_os_str().to_str()?.strip_prefix("models--").map(|n| n.replacen("--", "/", 1)));
    if let Some(repo) = published {
        return Some(format!("{what} Run: glyd pull {repo}   which fetches a newer one where there is one"));
    }
    Some(format!("{what} Pack the release again with this glyd to have them as the release holds them"))
}

/// The Hub repo whose release the copy `dir` of the cache `root` was made of, by the copy's name (ORG--NAME-REVISION-LAYOUT, `packed_name`); None for a
/// directory elsewhere, and for the copy of a directory of the user's own.
fn copy_of(root: &Path, dir: &Path) -> Option<String> {
    let name = dir.strip_prefix(root).ok()?.to_str()?;
    let mut parts = name.rsplitn(3, '-');
    let (_, rev, base) = (parts.next()?, parts.next()?, parts.next()?);
    (rev.len() == 8 && rev.bytes().all(|b| b.is_ascii_hexdigit())).then(|| base.replacen("--", "/", 1))
}

/// What `images are off` adds where a model's tower is not in the copy the run read, `dir`, a copy of the cache: the copy could not be brought up to date
/// (`pack` makes it again where the release's files are here), and what to run so that it is.
pub fn text_alone_hint(dir: &Path) -> Option<String> {
    text_alone_hint_in(&packed_root(), dir)
}

fn text_alone_hint_in(root: &Path, dir: &Path) -> Option<String> {
    let repo = copy_of(root, dir)?;
    Some(format!(
        "this packed copy ({}) holds the text model alone, and the release's files it is made again from are not all on this computer. Run: glyd pull {repo}   then start again: the copy is made again with the tower, once",
        crate::os::tilde(dir)
    ))
}

#[cfg(all(test, feature = "dev"))]
fn pack_in(
    root: &Path,
    source: &Source,
    model: &str,
    config: &crate::runtime::config::ModelConfig,
    layout: Layout,
    expect: u64,
    ui: &RefCell<Ui>,
) -> Done<PathBuf> {
    pack_in_by(root, source, model, config, layout, None, expect, ui)
}

#[allow(clippy::too_many_arguments)]
fn pack_in_by(
    root: &Path,
    source: &Source,
    model: &str,
    config: &crate::runtime::config::ModelConfig,
    layout: Layout,
    table: Option<crate::parts::Parts>,
    expect: u64,
    ui: &RefCell<Ui>,
) -> Done<PathBuf> {
    let io = |r: std::io::Result<()>| {
        r.map_err(|e| Refusal::unsupported(format!("{}: {e}", root.display()), "Check that the folder can be written, or set GLYD_CACHE to another"))
    };
    io(std::fs::create_dir_all(root))?;
    let dir = root.join(packed_name_by(source, layout, table));
    // (a packed copy of a format this glyd does not read is made again, once; a level's is a glyd-v7 directory, which a rename puts in its place whole: penguin's too, the
    // executor's, where the 12-bit layout and the compact one are glyd-v4 saves with the embedding beside them)
    // (and penguin of a row that saves no glyd-v7 one, the described layers': the tiered layout's glyd-v4 save, `saved`)
    let v7 = !matches!(layout, Layout::Twelve | Layout::Compact);
    let have = |d: &Path| if v7 { saved(d, layout) } else { is_packed(d) };
    if have(&dir) && lacking_at(&dir, source, config, layout).is_empty() {
        // (a copy made before its license files were kept, or before they were downloaded, has them from now: #243)
        crate::license::keep(&source.dir, &dir);
        return Ok(dir);
    }
    if let Some(free) = hub::disk_free(root) {
        if free < expect + (1 << 30) {
            return Err(Refusal::unsupported(
                format!("the disk holding {} has {} left, and the packed model takes {}", root.display(), gb(free), gb(expect)),
                "Free some space, or put the cache on another drive: GLYD_CACHE=/path/on/that/drive",
            ));
        }
    }
    // one process makes it at a time
    let lock = std::fs::File::create(root.join(".lock")).map_err(cannot)?;
    lock.lock().map_err(cannot)?;
    put_back(&dir);
    let lacking = if have(&dir) { lacking_at(&dir, source, config, layout) } else { Behind::default() };
    if have(&dir) && lacking.is_empty() {
        return Ok(dir);
    }
    let old = dir.join("glyd.json").exists();
    let name = &crate::plan::said_name(model);
    if !lacking.is_empty() {
        ui.borrow_mut().line(&lacking_words(name, &lacking, layout, &dir));
    } else if old {
        ui.borrow_mut().line(&format!(
            "The packed copy of {name} is of a format this glyd does not read (the earlier dense engine's, or glyd 0.27's): packing it again for this GPU ({}), once: {}",
            layout.name(),
            crate::os::tilde(&dir)
        ));
    } else {
        ui.borrow_mut().line(&format!("Packing {name} ({}), once: {}", layout.name(), crate::os::tilde(&dir)));
    }
    remove_stale(root, ".packing-");
    let tmp = root.join(format!(".packing-{}", std::process::id()));
    let t0 = std::time::Instant::now();
    let mut bar = Bar::new(&format!("Packing {name}"), expect);
    glyd_gpu::save::not_begun();
    let result = std::thread::scope(|s| {
        let work = s.spawn(|| crate::pack::run_by_table(source, config, &tmp, 16, layout, table));
        while !work.is_finished() {
            bar.update(&mut ui.borrow_mut(), packed_so_far(glyd_gpu::save::encoded(), dir_bytes(&tmp), expect), false);
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        work.join().unwrap_or_else(|_| err("the packing thread panicked"))
    });
    if let Err(e) = result {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(cannot(format!("packing {model} stopped: {e}")));
    }
    // (the release's LICENSE, use policy and NOTICE go with the pack, and out with it: #243)
    crate::license::keep(&source.dir, &tmp);
    bar.update(&mut ui.borrow_mut(), expect, true);
    if old {
        replace_old(&dir, &tmp).map_err(cannot)?;
    } else {
        io(std::fs::rename(&tmp, &dir))?;
    }
    ui.borrow_mut().line(&format!("Packed in {} ({}).", fmt_time(t0.elapsed().as_secs_f64()), gb(dir_bytes(&dir))));
    Ok(dir)
}

/// How far a packing is, as bytes of the `expect` that it writes: by what is encoded of its matrices (`done` of `all`), which takes most of its time and is written in pieces of
/// gigabytes, and by what is `written`.
fn packed_so_far((done, all): (u64, u64), written: u64, expect: u64) -> u64 {
    let part = |n: u64, of: u64| (n as f64 / of.max(1) as f64).min(1.0);
    let (encoded, written) = (if all == 0 { 0.0 } else { part(done, all) }, part(written, expect));
    (expect as f64 * (0.8 * encoded + 0.2 * written)) as u64
}

/// Where `source`'s routed experts at the block level `layout` are saved (`save_experts`), where they are: the cache's copy of the release at that layout.
pub fn experts_saved(source: &Source, layout: Layout) -> Option<PathBuf> {
    let dir = packed_dir(source, layout);
    matches!(crate::dynamic::experts::SavedExperts::open(&dir), Ok(Some(_))).then_some(dir)
}

/// `source`'s routed experts at the block level `layout` packed once from the release into the cache (`experts_saved`, `dynamic::experts::save_experts`), for a
/// row whose runs save no level and whose loader packs each matrix as it loads (Qwen4's: its n-gram table is read by rows from the release's files, so a run makes no
/// save of the whole model, `Saves::asked`): each later start reads them from there in place of packing them again (69 to 86 s a start of Qwen4's release on an RTX 4080
/// SUPER). `expect`: about the bytes they take. Where the disk has no room for them, said, and None: the run packs them as it loads, as before.
///
/// A copy whose codes an earlier packer chose (`SavedExperts::earlier`) is made again, once, so that the experts and the matrices packed at every start are of one
/// packer. The copy is there all the while, and where it cannot be made again it is what the run reads, and the run says so: never a reason not to start.
pub fn save_experts(
    source: &Source,
    model: &str,
    config: &crate::runtime::config::ModelConfig,
    layout: Layout,
    expect: u64,
    ui: &RefCell<Ui>,
) -> Done<Option<PathBuf>> {
    save_experts_in(&packed_root(), source, model, config, layout, expect, ui)
}

fn save_experts_in(
    root: &Path,
    source: &Source,
    model: &str,
    config: &crate::runtime::config::ModelConfig,
    layout: Layout,
    expect: u64,
    ui: &RefCell<Ui>,
) -> Done<Option<PathBuf>> {
    std::fs::create_dir_all(root)
        .map_err(|e| Refusal::unsupported(format!("{}: {e}", root.display()), "Check that the folder can be written, or set GLYD_CACHE to another"))?;
    let dir = root.join(packed_name(source, layout));
    // (the copy there: whether an earlier packer made it; None: no whole one)
    let there = || crate::dynamic::experts::SavedExperts::open(&dir).ok().flatten().map(|s| s.earlier());
    let earlier = match there() {
        Some(false) => {
            crate::license::keep(&source.dir, &dir);
            return Ok(Some(dir));
        }
        earlier => earlier.is_some(),
    };
    let name = &crate::plan::said_name(model);
    let level = crate::levels::name_of(layout);
    let as_it_is = |why: String| {
        ui.borrow_mut().line(&format!("{name}'s experts at {level} are read from the packed copy an earlier glyd made, and not packed again: {why}."));
        Ok(Some(dir.clone()))
    };
    if let Some(free) = hub::disk_free(root) {
        if free < expect + (1 << 30) {
            if earlier {
                return as_it_is(format!("the disk holding {} has {} left, and that takes about {}", crate::os::tilde(root), gb(free), gb(expect)));
            }
            ui.borrow_mut().line(&format!(
                "{name}'s experts at {level} are packed as it loads, at every start: the disk holding {} has {} left, and saving them once takes about {}.",
                crate::os::tilde(root),
                gb(free),
                gb(expect)
            ));
            return Ok(None);
        }
    }
    // (asked before the packing: a folder given to be read alone would refuse the new copy at its end, at every start)
    if earlier && !writes(&dir) {
        return as_it_is(format!("{} cannot be written", crate::os::tilde(&dir)));
    }
    // one process makes it at a time
    let lock = std::fs::File::create(root.join(".lock")).map_err(cannot)?;
    lock.lock().map_err(cannot)?;
    put_back(&dir);
    let earlier = match there() {
        Some(false) => return Ok(Some(dir)),
        earlier => earlier.is_some(),
    };
    ui.borrow_mut().line(&match earlier {
        true => format!(
            "The packed copy of {name}'s experts was made by an earlier glyd, whose codes are further from the release's weights: packing them again for this GPU ({level}, about {} on the disk), once: {}",
            gb(expect),
            crate::os::tilde(&dir)
        ),
        false => format!(
            "Packing {name}'s experts for this GPU ({level}, about {} on the disk), once; every later start reads them from there: {}",
            gb(expect),
            crate::os::tilde(&dir)
        ),
    });
    remove_stale(root, ".packing-");
    let tmp = root.join(format!(".packing-{}", std::process::id()));
    let t0 = std::time::Instant::now();
    let mut bar = Bar::new(&format!("Packing {name}'s experts"), expect);
    // (the layers packed, of how many, and when the last was: a layer may take longer than a pause in a download that is held to stand)
    let layers = std::sync::Mutex::new(None);
    let said = |done: usize, of: usize, _: u64| *layers.lock().unwrap_or_else(|e| e.into_inner()) = Some((done, of, std::time::Instant::now()));
    let result = std::thread::scope(|s| {
        let work = s.spawn(|| crate::dynamic::experts::save_experts(&source.dir, config, layout, &tmp, (&source.repo, source.revision.as_deref()), &said));
        while !work.is_finished() {
            let at = *layers.lock().unwrap_or_else(|e| e.into_inner());
            bar.left = Some(at.and_then(|(done, of, when)| crate::ui::left_of(done, of, when.duration_since(t0).as_secs_f64(), when.elapsed().as_secs_f64())));
            bar.update(&mut ui.borrow_mut(), dir_bytes(&tmp), false);
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        work.join().unwrap_or_else(|_| err("the packing thread panicked"))
    });
    let bytes = match result {
        Ok(b) => b,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&tmp);
            if earlier {
                return as_it_is(format!("that stopped: {}", e.msg));
            }
            return Err(cannot(format!("packing {model}'s experts at {level} stopped: {}", e.msg)));
        }
    };
    crate::license::keep(&source.dir, &tmp);
    bar.update(&mut ui.borrow_mut(), expect, true);
    if dir.exists() {
        if let Err(e) = replace_old(&dir, &tmp) {
            let _ = std::fs::remove_dir_all(&tmp);
            if earlier && there().is_some() {
                return as_it_is(format!("the new copy could not take its place: {}", e.msg));
            }
            return Err(cannot(e));
        }
    } else {
        std::fs::rename(&tmp, &dir).map_err(cannot)?;
    }
    ui.borrow_mut().line(&format!("Packed in {} ({}).", fmt_time(t0.elapsed().as_secs_f64()), gb(bytes)));
    Ok(Some(dir))
}

/// Where `source`'s hummingbird directory a run makes is (or would be) in the cache (`hummingbird`).
pub fn hb_dir_of(source: &Source) -> PathBuf {
    packed_root().join(packed_name(source, Layout::Hummingbird))
}

/// `source`'s hummingbird directory in the cache, where a run made it (a `glyd-hbg/1` directory whole: `hummingbird` renames it into place).
pub fn hb_made(source: &Source) -> Option<PathBuf> {
    let dir = hb_dir_of(source);
    // (an experts' directory, src/hb_pack.rs, or a dense model's, src/hb_dense.rs)
    let made = matches!(crate::hb_pack::HbDir::open(&dir), Ok(Some(_))) || matches!(crate::hb_dense::DenseDir::open(&dir), Ok(Some(_)));
    (made && !crate::hb_pack::is_planned(&dir)).then_some(dir)
}

/// The tokens of a document the corpus pass that makes a hummingbird directory runs at most (`hb_usage::run_watched`'s `ctx`).
pub const CORPUS_CTX: usize = 4096;

/// `source` (the release MODEL, here) at the hummingbird level, made once into the cache (`hb_dir_of`; a run that stops leaves nothing half made) the way the two
/// commands of a development build make it: the corpus pass counts each expert's use with the release on this machine's GPUs as `pass` says (src/hb_usage.rs:
/// every expert on them, or a block level's expert cache of some places a layer), then the packer codes each expert at 2 or 3 bits by its use and copies the rest
/// (src/hb_pack.rs), a bar by the bytes written of about `expect`. The counts are kept in the directory (`usage.json`). Its lines say each step and its time.
pub fn hummingbird(source: &Source, model: &str, pass: &crate::hb_usage::Plan, expect: u64, ui: &RefCell<Ui>) -> Done<PathBuf> {
    let root = packed_root();
    let io = |r: std::io::Result<()>| {
        r.map_err(|e| Refusal::unsupported(format!("{}: {e}", root.display()), "Check that the folder can be written, or set GLYD_CACHE to another"))
    };
    io(std::fs::create_dir_all(&root))?;
    if let Some(d) = hb_made(source) {
        crate::license::keep(&source.dir, &d);
        return Ok(d);
    }
    // (and a mixture of experts' kept inputs while it is made: `hb_usage::inputs_bytes`)
    let kept = crate::runtime::config::ModelConfig::load(&source.dir)
        .and_then(|c| crate::runtime::describe::describe_config(&c))
        .map_or(0, |d| crate::hb_usage::inputs_bytes(&d, pass.tokens));
    if let Some(free) = hub::disk_free(&root) {
        if free < expect + kept + (1 << 30) {
            return Err(Refusal::unsupported(
                format!("the disk holding {} has {} left, and the hummingbird directory takes about {}", root.display(), gb(free), gb(expect + kept)),
                "Free some space, or put the cache on another drive: GLYD_CACHE=/path/on/that/drive",
            ));
        }
    }
    // one process makes it at a time
    let lock = std::fs::File::create(root.join(".lock")).map_err(cannot)?;
    lock.lock().map_err(cannot)?;
    put_back(&hb_dir_of(source));
    if let Some(d) = hb_made(source) {
        return Ok(d);
    }
    let dir = hb_dir_of(source);
    let name = crate::plan::said_name(model);
    ui.borrow_mut().line(&format!("Making {name}'s hummingbird level here, once: {}", crate::os::tilde(&dir)));
    remove_stale(&root, ".packing-");
    let tmp = root.join(format!(".packing-{}", std::process::id()));
    let usage = root.join(format!(".packing-{}-usage.json", std::process::id()));
    let t0 = std::time::Instant::now();
    // 1. the corpus pass, on the GPUs (its engine let go when it returns): a mixture of experts' use counted, or a dense model's products' inputs summed
    // (src/hb_dense.rs: its statistics, a safetensors file under the usage file's name)
    let dense = crate::hb_dense::is_dense(model).map_err(cannot)?;
    let (what, doing, did) = if dense { ("products' inputs", "Summing", "summed") } else { ("experts' use", "Counting", "counted") };
    ui.borrow_mut().status(&format!("{doing} {name}'s {what}: loading it {}...", pass.words));
    let mut watch = |p: crate::hb_usage::Pass| match p {
        crate::hb_usage::Pass::Loaded { secs } => {
            ui.borrow_mut().line(&format!("{doing} its {what} over {} tokens of text: loaded {} in {}.", pass.tokens, pass.words, fmt_time(secs)))
        }
        crate::hb_usage::Pass::Counted { ran, tokens, secs } => ui.borrow_mut().line(&format!("  {ran} of {tokens} tokens {did} ({}).", fmt_time(secs))),
    };
    // (a mixture of experts' pass keeps each layer's experts' inputs beside the counts, for the pack's error feedback (GPTQ); deleted once it is made)
    let inputs = crate::hb_usage::inputs_dir(&usage);
    let counted = match dense {
        true => crate::hb_dense::pass_watched(model, &usage, pass.tokens, pass.devices.first().copied().unwrap_or(0), CORPUS_CTX, false, pass.at, &mut watch)
            .map(|st| format!("{} products' inputs", st.mats.len())),
        false => crate::hb_usage::keep_start(&inputs)
            .and_then(|_| crate::hb_usage::run_watched(model, &usage, pass.tokens, &pass.devices, &pass.cuts, CORPUS_CTX, false, pass.at, &mut watch))
            .and_then(|u| crate::hb_usage::keep_stop().map(|_| u))
            .map(|u| format!("{} layers' experts", u.layers.len())),
    };
    let _ = crate::hb_usage::keep_stop();
    crate::os::trim_heap();
    let counted = match counted {
        Ok(u) => u,
        Err(e) => {
            let _ = std::fs::remove_file(&usage);
            let _ = std::fs::remove_dir_all(&inputs);
            return Err(cannot(format!("the corpus pass of {model} stopped: {}", e.msg)));
        }
    };
    let pass_secs = t0.elapsed().as_secs_f64();
    ui.borrow_mut().line(&format!("{} {counted} in {}.", if dense { "Summed" } else { "Counted" }, fmt_time(pass_secs)));
    // 2. the pack, on the computer's cores, a bar by the bytes written (the packer writes `tmp`'s `.partial` beside it, then renames it)
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let partial = tmp.with_extension("partial");
    let mut bar = Bar::new(&format!("Packing {name}'s {}", if dense { "matrices by their error" } else { "experts by their use" }), expect);
    let result = std::thread::scope(|s| {
        let work = s.spawn(|| crate::hb_pack::run_with(model, &tmp, threads, &usage, &|_| {}));
        while !work.is_finished() {
            bar.update(&mut ui.borrow_mut(), dir_bytes(&partial).max(dir_bytes(&tmp)), false);
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        work.join().unwrap_or_else(|_| err("the packing thread panicked"))
    });
    let _ = std::fs::remove_dir_all(&inputs);
    if let Err(e) = result {
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&partial);
        let _ = std::fs::remove_file(&usage);
        return Err(cannot(format!("packing {model} at the hummingbird level stopped: {}", e.msg)));
    }
    bar.update(&mut ui.borrow_mut(), expect, true);
    io(std::fs::rename(&usage, tmp.join(if dense { "stats.safetensors" } else { "usage.json" })))?;
    crate::license::keep(&source.dir, &tmp);
    if dir.exists() {
        // (a directory of that name that is no hummingbird directory, or one half made by a glyd that left it: made again)
        replace_old(&dir, &tmp).map_err(cannot)?;
    } else {
        io(std::fs::rename(&tmp, &dir))?;
    }
    crate::os::trim_heap();
    let all = t0.elapsed().as_secs_f64();
    ui.borrow_mut().line(&format!(
        "Made in {}: the count {}, the pack {} ({}).",
        fmt_time(all),
        fmt_time(pass_secs),
        fmt_time(all - pass_secs),
        gb(dir_bytes(&dir))
    ));
    Ok(dir)
}

/// Removes the folders in `root` that a copy being made was written to (`.tmp-PID-...`) by a run that ended before it was whole: one whose process is gone and that nothing was written to for ten
/// minutes (a process of another container that shares the folder is not seen here, and writes all the time), or, where a process cannot be asked for, for an hour.
pub(crate) fn clear_unfinished(root: &Path) {
    #[cfg(unix)]
    fn gone(pid: i32) -> bool {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        // SAFETY: signal 0 is sent to no process; it asks whether there is one.
        pid > 0 && unsafe { kill(pid, 0) } != 0 && std::io::Error::last_os_error().raw_os_error() == Some(3)
    }
    #[cfg(not(unix))]
    fn gone(_pid: i32) -> bool {
        false
    }
    for e in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Some(pid) = name.strip_prefix(".tmp-").and_then(|r| r.split('-').next()?.parse::<i32>().ok()) else { continue };
        let files = std::fs::read_dir(e.path()).into_iter().flatten().flatten().filter_map(|f| f.metadata().ok()?.modified().ok());
        let last = files.chain(e.metadata().ok().and_then(|m| m.modified().ok())).max();
        let idle = last.and_then(|t| t.elapsed().ok()).map_or(0, |d| d.as_secs());
        if idle > if gone(pid) { 600 } else { 3600 } {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
}

/// The nearest folder of `path` that exists (a disk is asked about that one).
pub fn existing_ancestor(path: &Path) -> PathBuf {
    let mut p = path.to_path_buf();
    while !p.exists() && p.pop() {}
    p
}

/// Whether two folders that exist are on one filesystem.
#[cfg(unix)]
pub fn same_filesystem(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    matches!((std::fs::metadata(a), std::fs::metadata(b)), (Ok(x), Ok(y)) if x.dev() == y.dev())
}

/// Whether two folders that exist are on one volume (Windows: the same drive or share at the start of their full paths).
#[cfg(windows)]
pub fn same_filesystem(a: &Path, b: &Path) -> bool {
    let root = |p: &Path| std::fs::canonicalize(p).ok().and_then(|c| c.components().next().map(|x| x.as_os_str().to_ascii_lowercase()));
    matches!((root(a), root(b)), (Some(x), Some(y)) if x == y)
}

/// (WebAssembly, the guide's calculator: it has no folders)
#[cfg(not(any(unix, windows)))]
pub fn same_filesystem(_a: &Path, _b: &Path) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a run that was stopped left of a copy is removed; one being written now, one of a process that runs and a whole one are not.
    /// The bar moves from the first matrix on, though nothing is written yet, and is at its end when all is encoded and written.
    #[test]
    fn a_packing_moves_before_its_first_shard_is_written() {
        let at = |done, written| packed_so_far((done, 1000), written, 200);
        assert_eq!([at(0, 0), at(250, 0), at(1000, 0), at(1000, 100), at(1000, 200), at(1000, 260)], [0, 40, 160, 180, 200, 200]);
        assert_eq!(packed_so_far((0, 0), 0, 200), 0);
    }

    #[test]
    fn an_unfinished_copy_goes_and_no_other() {
        let root = std::env::temp_dir().join(format!("glyd-unfinished-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let made = |name: &str, age: u64| {
            let d = root.join(name);
            std::fs::create_dir_all(&d).unwrap();
            let f = std::fs::File::create(d.join("model.safetensors")).unwrap();
            let at = std::time::SystemTime::now() - std::time::Duration::from_secs(age);
            f.set_modified(at).unwrap();
            drop(f);
            let _ = std::fs::File::open(&d).and_then(|f| f.set_modified(at));
            d
        };
        // (no process has this number; ours is alive)
        let (dead, new) = (made(".tmp-2147483646-m-0", 7200), made(".tmp-2147483646-m-1", 0));
        let (ours, copy) = (made(&format!(".tmp-{}-m-2", std::process::id()), 600), made("m-3", 7200));
        clear_unfinished(&root);
        #[cfg(unix)]
        assert!(!dead.exists());
        let _ = &dead;
        assert!(new.exists() && ours.exists() && copy.exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A copy an earlier glyd packed of a model whose vision tower it did not read is not reused as it is: it lacks the tower's tensors, which a save
    /// made now keeps, and the model then answered text alone from it ("images are off: no tensor model.vision_tower.patchifier.weight") while a fresh
    /// cache read images. It is made again from the release's files, once, and the copy made is not made again. Where the release's files are gone the
    /// copy stays, and what to run is said.
    #[cfg(feature = "dev")]
    #[test]
    fn a_copy_that_lacks_what_this_glyd_keeps_is_made_again_once() {
        use glyd_gpu::safetensors::Checkpoint;
        let root = std::env::temp_dir().join(format!("glyd-store-lacking-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (src, cache) = (root.join("org").join("lfm3-vl"), root.join("cache"));
        crate::logits::random_model("lfm3-vl", &src).unwrap();
        let config = crate::runtime::config::ModelConfig::load(&src).unwrap();
        let source = Source::find(src.to_str().unwrap()).unwrap();
        let layout = Layout::Tiered;
        let dir = cache.join(packed_name(&source, layout));
        let ui = RefCell::new(Ui::silent());
        let tower = "model.vision_tower.patchifier.weight";
        // the earlier glyd's copy: the text model alone, a whole save at the level, which the cache took as the model's
        assert_eq!(crate::pack::run_as_an_earlier(&source, &config, &dir, layout).unwrap(), 43);
        assert!(saved(&dir, layout) && Checkpoint::open(&dir).unwrap().get(tower).is_none());
        let lacking = lacking_in(&cache, &source, &config, layout);
        assert!(lacking.gone.len() == 43 && lacking.gone[0] == tower && lacking.rounded.is_empty(), "{lacking:?}");
        assert_eq!(
            lacking_words("lfm3-vl", &lacking, layout, Path::new("/c/x")),
            "The packed copy of lfm3-vl was made by an earlier glyd and lacks tensors this one keeps (model.vision_tower.patchifier.weight and 42 more): packing it \
             again for this GPU (mma) from the release's files, once: /c/x"
        );
        // it is made again, with the tower; the old copy's files are gone with it
        std::fs::write(dir.join("left-by-the-old-copy"), "x").unwrap();
        assert_eq!(pack_in(&cache, &source, "org/lfm3-vl", &config, layout, 0, &ui).ok(), Some(dir.clone()));
        assert!(saved(&dir, layout) && Checkpoint::open(&dir).unwrap().get(tower).is_some() && !dir.join("left-by-the-old-copy").exists());
        assert!(lacking_in(&cache, &source, &config, layout).is_empty());
        // and once: the copy made now is kept as it is
        std::fs::write(dir.join("kept"), "x").unwrap();
        assert_eq!(pack_in(&cache, &source, "org/lfm3-vl", &config, layout, 0, &ui).ok(), Some(dir.clone()));
        assert!(dir.join("kept").exists());
        // the release's files gone (the Hub cache pruned): the earlier copy cannot be made again, and stays, for text
        let _ = std::fs::remove_dir_all(&dir);
        crate::pack::run_as_an_earlier(&source, &config, &dir, layout).unwrap();
        std::fs::write(dir.join("kept"), "x").unwrap();
        for f in std::fs::read_dir(&src).unwrap().flatten().filter(|f| f.path().extension().is_some_and(|x| x == "safetensors")) {
            std::fs::remove_file(f.path()).unwrap();
        }
        assert!(lacking_in(&cache, &source, &config, layout).is_empty());
        assert_eq!(pack_in(&cache, &source, "org/lfm3-vl", &config, layout, 0, &ui).ok(), Some(dir.clone()));
        assert!(dir.join("kept").exists() && Checkpoint::open(&dir).unwrap().get(tower).is_none());
        // what the run then says beside "images are off": the command that brings the copy up to date, for a copy of the cache made of a Hub release
        let hub = cache.join("LiquidAI--LFM3-VL-1.6B-0123abcd-mma");
        let hint = text_alone_hint_in(&cache, &hub).unwrap();
        assert!(hint.contains("holds the text model alone") && hint.contains("Run: glyd pull LiquidAI/LFM3-VL-1.6B   then start again"), "{hint}");
        // (a directory of the user's own, and a copy of one, have no release to pull)
        assert_eq!((text_alone_hint_in(&cache, &src), text_alone_hint_in(&cache, &dir)), (None, None));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A copy an earlier glyd packed of a model whose routers have a choice bias in fp32 holds it rounded to bf16, and chooses other experts than the release
    /// for ever: it is made again from the release's files, once, in words that say why. Where the release's files are gone the copy stays and runs, and what
    /// it lost and what to run is said (`rounded_words`); a pack downloaded from the Hub and one in a folder of the user's own are never made again, and say
    /// how a right one is had. A copy made now says nothing.
    #[cfg(feature = "dev")]
    #[test]
    fn a_copy_whose_choice_biases_were_rounded_is_made_again_once() {
        use glyd_gpu::safetensors::Checkpoint;
        let root = std::env::temp_dir().join(format!("glyd-store-rounded-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (src, cache, hub) = (root.join("org").join("moetoy"), root.join("cache"), root.join("hub"));
        crate::nemotron::tests::biased(&src, 47.0);
        let config = crate::runtime::config::ModelConfig::load(&src).unwrap();
        let source = Source::find(src.to_str().unwrap()).unwrap();
        let layout = Layout::Int4;
        let dir = cache.join(packed_name(&source, layout));
        let ui = RefCell::new(Ui::silent());
        let bias = "backbone.layers.1.mixer.gate.e_score_correction_bias";
        assert_eq!(crate::pack::run_as_rounding(&source, &config, &dir, layout).unwrap(), 3);
        let held = |d: &Path| Checkpoint::open(d).unwrap().get(bias).unwrap().1.dtype.clone();
        assert!(saved(&dir, layout) && held(&dir) == "BF16");
        let lacking = lacking_in(&cache, &source, &config, layout);
        assert!(lacking.gone.is_empty() && lacking.rounded.len() == 3 && lacking.rounded[0] == bias, "{lacking:?}");
        assert_eq!(
            lacking_words("moetoy", &lacking, layout, Path::new("/c/x")),
            format!(
                "The packed copy of moetoy was made by an earlier glyd and holds its routers' choice biases rounded to 16 bits, where this one keeps the release's 32 \
                 ({bias} and 2 more): packing it again for this GPU ({}) from the release's files, once: /c/x",
                layout.name()
            )
        );
        // what a run says of the same pack where it cannot be made again: downloaded from the Hub, a copy of a Hub release that is gone, a folder
        let what = "This pack of moetoy was made by an earlier glyd, which rounded its routers' choice biases to 16 bits: in 3 of 3 layers 16 experts are left with one value.";
        let (there, copy, own) = (
            hub.join("models--glyd--moetoy-wren").join("snapshots").join("0123"),
            cache.join(format!("org--moetoy-0123abcd-{}", layout.name())),
            root.join("own"),
        );
        for (d, fix) in [
            (&there, "Run: glyd pull glyd/moetoy-wren   which fetches a newer one where there is one"),
            (&copy, "Run: glyd pull org/moetoy   then start again: it is made again from the release's files, once"),
            (&own, "Pack the release again with this glyd to have them as the release holds them"),
        ] {
            crate::pack::run_as_rounding(&source, &config, d, layout).unwrap();
            let said = rounded_words_in(&cache, &hub, "moetoy", d).unwrap();
            assert!(said.starts_with(what) && said.ends_with(fix), "{said}");
        }
        // made again, with the release's biases; and once
        assert_eq!(pack_in(&cache, &source, "org/moetoy", &config, layout, 0, &ui).ok(), Some(dir.clone()));
        assert!(saved(&dir, layout) && held(&dir) == "F32" && lacking_in(&cache, &source, &config, layout).is_empty());
        assert_eq!(rounded_words_in(&cache, &hub, "moetoy", &dir), None);
        std::fs::write(dir.join("kept"), "x").unwrap();
        assert_eq!(pack_in(&cache, &source, "org/moetoy", &config, layout, 0, &ui).ok(), Some(dir.clone()));
        assert!(dir.join("kept").exists());
        // (a release's own directory is no pack, whatever it holds)
        assert_eq!(rounded_words_in(&cache, &hub, "moetoy", &src), None);
        // stopped on the way: whatever a start left, the next one gives the pack a fresh save of the release is, byte for byte, and nothing half written is read
        let weights = |d: &Path| -> std::collections::BTreeMap<String, Vec<u8>> {
            let files = std::fs::read_dir(d).unwrap().flatten().map(|f| f.path()).filter(|f| f.extension().is_some_and(|x| x == "safetensors"));
            files.map(|f| (f.file_name().unwrap().to_string_lossy().into_owned(), std::fs::read(&f).unwrap())).collect()
        };
        let fresh = root.join("fresh");
        crate::pack::run_of(&source, Some(&config), None, &fresh, 16, layout, true).unwrap();
        let want = weights(&fresh);
        assert!(!want.is_empty() && weights(&dir) == want);
        let half = cache.join(".packing-1");
        for moved in [false, true] {
            // the earlier copy, still in its place or moved aside for a new one that never came; and a packing that ended in the middle of its first file
            std::fs::remove_dir_all(&dir).unwrap();
            crate::pack::run_as_rounding(&source, &config, &dir, layout).unwrap();
            if moved {
                std::fs::rename(&dir, aside(&dir)).unwrap();
            }
            std::fs::create_dir_all(&half).unwrap();
            for (name, bytes) in &want {
                std::fs::write(half.join(name), &bytes[..bytes.len() / 2]).unwrap();
            }
            std::fs::copy(fresh.join("glyd.json"), half.join("glyd.json")).unwrap();
            let heard = RefCell::new(Ui::listening());
            assert_eq!(pack_in(&cache, &source, "org/moetoy", &config, layout, 0, &heard).ok(), Some(dir.clone()), "moved aside: {moved}");
            let again = heard.borrow().heard().iter().filter(|l| l.contains("choice biases rounded to 16 bits") && l.contains("once")).count();
            assert!(again == 1 && weights(&dir) == want && held(&dir) == "F32", "moved aside: {moved}, {:?}", heard.borrow().heard());
            assert!(!aside(&dir).exists() && !half.exists(), "moved aside: {moved}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The copy of a model's experts that an earlier packer made (its glyd.json names the first fit, or none, as every copy made before they were named) is packed
    /// again from the release, once, and the start says so; one of this packer's is kept as it is, and so are one of a later packer's and one of a level whose
    /// codes are chosen as before. Two starts at once make it once. Where it cannot be made again the start reads it as it is and says why, and a start stopped while the new copy
    /// takes the old one's place finds the old one.
    #[cfg(feature = "dev")]
    #[test]
    fn a_copy_of_experts_by_an_earlier_packer_is_made_again_once() {
        use crate::dynamic::experts::SavedExperts;
        let root = std::env::temp_dir().join(format!("glyd-store-experts-fit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (src, cache) = (root.join("org").join("small"), root.join("cache"));
        crate::logits::qwen4_random(&src).unwrap();
        let config = crate::runtime::config::ModelConfig::load(&src).unwrap();
        let source = Source::find(src.to_str().unwrap()).unwrap();
        // (a start: its copy, and what it says)
        let start = |layout: Layout| {
            let ui = RefCell::new(Ui::listening());
            let made = save_experts_in(&cache, &source, "org/small", &config, layout, 0, &ui).ok().unwrap();
            let said = ui.borrow().heard().to_vec();
            (made, said)
        };
        let again =
            |said: &[String]| said.iter().filter(|l| l.contains("made by an earlier glyd") && l.contains("packing them again") && l.contains("once")).count();
        let fit = |dir: &Path| SavedExperts::open(dir).unwrap().unwrap().fit;
        let name_fit = |dir: &Path, fit: Option<u64>| {
            let at = dir.join("glyd.json");
            let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&at).unwrap()).unwrap();
            v.as_object_mut().unwrap().remove("fit");
            if let Some(n) = fit {
                v["fit"] = n.into();
            }
            std::fs::write(at, v.to_string()).unwrap();
        };
        for (layout, now) in [(Layout::Int6, 2), (Layout::Int5, 1), (Layout::Int4, 2)] {
            let dir = cache.join(packed_name(&source, layout));
            let (made, said) = start(layout);
            assert!(made.as_deref() == Some(&*dir) && fit(&dir) == now && again(&said) == 0 && said.iter().any(|l| l.starts_with("Packing ")), "{said:?}");
            for planted in [None, Some(1), Some(now), Some(now + 1)] {
                let what = format!("{layout:?}, a copy whose fit is {planted:?}");
                name_fit(&dir, planted);
                std::fs::write(dir.join("of-the-old-copy"), "x").unwrap();
                let earlier = planted.unwrap_or(1) < now;
                let (made, said) = start(layout);
                assert_eq!(made.as_deref(), Some(&*dir), "{what}");
                assert_eq!((again(&said), said.is_empty()), (earlier as usize, !earlier), "{what}: {said:?}");
                assert_eq!((fit(&dir), dir.join("of-the-old-copy").exists()), (if earlier { now } else { planted.unwrap_or(1) }, !earlier), "{what}");
                // (once: the next start finds it)
                assert!(start(layout).1.is_empty(), "{what}");
            }
        }
        let layout = Layout::Int4;
        let dir = cache.join(packed_name(&source, layout));
        // two starts at once: one packs, the other waits for it and reads what it made
        name_fit(&dir, None);
        let said: Vec<Vec<String>> = std::thread::scope(|s| [s.spawn(|| start(layout)), s.spawn(|| start(layout))].map(|t| t.join().unwrap().1).into());
        assert!(said.iter().map(|l| again(l)).sum::<usize>() == 1 && fit(&dir) == 2, "{said:?}");
        // a start stopped between the two moves of `replace_old`: the old copy is back, and nothing is packed; stopped after them, the old one is taken out
        std::fs::rename(&dir, aside(&dir)).unwrap();
        name_fit(&aside(&dir), Some(2));
        assert!(!dir.exists());
        let (made, said) = start(layout);
        assert!(made.as_deref() == Some(&*dir) && said.is_empty() && !aside(&dir).exists(), "{said:?}");
        std::fs::create_dir(aside(&dir)).unwrap();
        put_back(&dir);
        assert!(!aside(&dir).exists() && fit(&dir) == 2);
        // the new copy cannot take its place (here: there is none): the old one stays
        assert!(replace_old(&dir, &cache.join("none")).is_err() && fit(&dir) == 2 && !aside(&dir).exists());
        // the release's experts gone: the old copy is read as it is, and said
        name_fit(&dir, None);
        for f in std::fs::read_dir(&src).unwrap().flatten().filter(|f| f.path().extension().is_some_and(|x| x == "safetensors")) {
            std::fs::remove_file(f.path()).unwrap();
        }
        let (made, said) = start(layout);
        assert!(made.as_deref() == Some(&*dir) && fit(&dir) == 1, "{said:?}");
        assert!(said.last().is_some_and(|l| l.contains("are read from the packed copy an earlier glyd made, and not packed again: that stopped")), "{said:?}");
        // a folder that cannot be written (nothing is packed to be refused at the end); whoever may write everywhere is not refused
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
            if !writes(&dir) {
                let (made, said) = start(layout);
                assert!(made.as_deref() == Some(&*dir) && said.len() == 1 && said[0].ends_with("cannot be written."), "{said:?}");
            }
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// #243: a gated model whose files the token here cannot reach is refused before anything is fetched, in words that say it is gated and how access
    /// is had (its terms accepted on its page, then glyd login), with a token and without; a file refused later says the same. One the token may reach is
    /// planned and downloaded with its card and license files, and the download ends with its license as the Hub states it, in one line with the card's
    /// link. A refusal of a model the Hub does not say is gated keeps its words.
    #[cfg(feature = "dev")]
    #[test]
    fn a_gated_model_the_token_cannot_reach_is_refused_in_words_and_one_it_can_is_downloaded_with_its_license() {
        let files = vec![
            ("config.json".to_string(), b"{}".to_vec()),
            ("model.safetensors".to_string(), vec![7u8; 2000]),
            ("LICENSE.txt".to_string(), b"the terms".to_vec()),
            ("USE_POLICY.md".to_string(), b"the policy".to_vec()),
            ("README.md".to_string(), b"---\nlicense: llama3.2\n---\n".to_vec()),
        ];
        let (m, hub, dir) = crate::hub::tests::mock_with(files);
        let endpoint = hub.endpoint().to_string();
        let fresh = |token: Option<&str>| Hub::new(&endpoint, token.map(str::to_string), dir.clone(), 1024, 2);
        *m.about.lock().unwrap() = r#","gated":"manual","cardData":{"license":"llama3.2"}"#.into();
        *m.closed.lock().unwrap() = true;
        let r = plan_on(fresh(Some("t")), "org/model", false).err().unwrap();
        assert!(is_gated(&r) && r.what == format!("org/model {GATED}, and the Hugging Face token here has no access to it"), "{r}");
        assert!(
            r.fix.starts_with(&format!("Accept its terms on its page, {endpoint}/org/model, signed in to the Hub (its authors grant access by hand"))
                && r.fix.contains("glyd login"),
            "{r}"
        );
        let r = plan_on(fresh(None), "org/model", false).err().unwrap();
        assert!(is_gated(&r) && r.what.ends_with("and no Hugging Face token is set here"), "{r}");
        // (nothing fetched: the listing, and a byte of its smallest file asked for)
        assert!(m.log.lock().unwrap().iter().all(|(p, _, _)| !p.starts_with("/store/")));
        assert!(!dir.join("models--org--model").exists());
        // a file refused later (its config read before a run plans it) says the same, the Hub asked whether it is gated
        assert!(is_gated(&refused(&fresh(None), "org/model", None)));
        // a model the Hub does not say is gated: the words as they were (a wrong name, or a private model)
        *m.about.lock().unwrap() = String::new();
        let r = refused(&fresh(None), "org/model", None);
        assert!(!is_gated(&r) && r.what.contains("would not show org/model") && !r.what.contains("token"), "{r}");
        // (this Hub knows no token, and says so: that is said beside the name, as either may be wrong; and that it is no Hugging Face's)
        assert!(r.what.contains("(HF_ENDPOINT)") && r.fix.contains("HF_ENDPOINT"), "{r}");
        *m.instead.lock().unwrap() = Some(("401 Unauthorized", "Content-Type: application/json\r\n"));
        let r = plan_on(fresh(Some("t")), "org/model", false).err().unwrap();
        assert!(
            r.what.ends_with("a gated or private model. And it doesn't accept your token")
                && r.fix.ends_with("Then check the name (ORG/NAME, as in google/gemma-4-12B-it)"),
            "{r}"
        );
        *m.instead.lock().unwrap() = None;
        // the gate open to the token: planned, downloaded with its card and license files, and the line of its license said at the end
        *m.about.lock().unwrap() = r#","gated":"auto","cardData":{"license":"llama3.2"}"#.into();
        *m.closed.lock().unwrap() = false;
        let (hub, remote, wanted) = plan_on(fresh(Some("t")), "org/model", false).ok().unwrap();
        let ui = RefCell::new(Ui::listening());
        download(&hub, &remote, &wanted, "org/model", &ui).ok().unwrap();
        assert_eq!(ui.borrow().heard().last().map(String::as_str), Some(format!("License: llama3.2. Model card: {endpoint}/org/model").as_str()));
        let snap = hub.snapshot(&remote);
        assert!(snap.join("LICENSE.txt").exists() && snap.join("USE_POLICY.md").exists() && snap.join("README.md").exists());
        // (downloaded already: the download says so, and `glyd pull` says the license itself)
        let ui = RefCell::new(Ui::listening());
        download(&hub, &remote, &wanted, "org/model", &ui).ok().unwrap();
        assert!(ui.borrow().heard().iter().all(|l| !l.starts_with("License:")), "{:?}", ui.borrow().heard());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `glyd fetch --revision`: what is no commit, branch or tag is refused in words, and nothing is asked of the Hub.
    #[cfg(feature = "dev")]
    #[test]
    fn a_revision_that_is_none_is_refused_in_words() {
        let files = vec![("config.json".to_string(), b"{}".to_vec()), ("model.safetensors".to_string(), vec![7u8; 2000])];
        let (m, hub, dir) = crate::hub::tests::mock_with(files);
        let endpoint = hub.endpoint().to_string();
        let at = |revision: &str| plan_at(Hub::new(&endpoint, None, dir.clone(), 1024, 2), "org/model", revision, false);
        for bad in ["../x", "/x", "a//b", "-x", "a/./b", ""] {
            let r = at(bad).err().unwrap_or_else(|| panic!("{bad:?} is taken"));
            assert!(r.what.contains("is no revision") && r.fix.contains("a commit"), "{bad:?}: {r}");
        }
        assert!(m.log.lock().unwrap().is_empty(), "{:?}", m.log.lock().unwrap());
        for good in ["refs/pr/1", "v1.0", "main", &"c".repeat(40)] {
            let (_, remote, wanted) = at(good).unwrap_or_else(|r| panic!("{good}: {r}"));
            assert_eq!((&*remote.revision, wanted.len()), (good, 2));
        }
    }

    /// #243: a pack made of a release keeps its LICENSE, use policy and NOTICE files beside its weights (a copy made before they were kept is given them
    /// at its next use, not packed again), and `glyd rm` takes them out with it.
    #[cfg(feature = "dev")]
    #[test]
    fn a_pack_keeps_the_releases_license_files_and_rm_takes_them_out_with_it() {
        let root = std::env::temp_dir().join(format!("glyd-store-license-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (src, cache) = (root.join("mine"), root.join("cache").join("engine"));
        crate::logits::random_model("granite", &src).unwrap();
        std::fs::write(src.join("LICENSE"), "the terms").unwrap();
        std::fs::write(src.join("NOTICE"), "notices").unwrap();
        std::fs::write(src.join("USE_POLICY.md"), "the policy").unwrap();
        let config = crate::runtime::config::ModelConfig::load(&src).unwrap();
        let source = Source::find(src.to_str().unwrap()).unwrap();
        let ui = RefCell::new(Ui::silent());
        let dir = pack_in(&cache, &source, "mine", &config, Layout::Tiered, 0, &ui).ok().unwrap();
        for f in ["LICENSE", "NOTICE", "USE_POLICY.md"] {
            assert_eq!(std::fs::read(dir.join(f)).unwrap(), std::fs::read(src.join(f)).unwrap(), "{f}");
        }
        // (a copy made before: given them at its next use, and kept)
        std::fs::remove_file(dir.join("NOTICE")).unwrap();
        std::fs::write(dir.join("kept"), "x").unwrap();
        assert_eq!(pack_in(&cache, &source, "mine", &config, Layout::Tiered, 0, &ui).ok(), Some(dir.clone()));
        assert!(dir.join("NOTICE").exists() && dir.join("kept").exists());
        // glyd rm of the pack takes them out with it
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let gone = crate::models::remove_in(&name, &crate::models::Manifest::load(), &root.join("hub"), &cache).unwrap();
        assert!(gone.iter().any(|g| g.packed.as_deref() == Some(name.as_str())) && !dir.exists(), "{gone:?}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn checkpoints_that_are_not_bf16_are_refused() {
        let d = |v: &[(&str, u64)]| v.iter().map(|(k, n)| (k.to_string(), *n)).collect::<Vec<_>>();
        // Qwen3-8B: 8.19 B parameters in bf16, 16.4 GB
        assert!(check_dtypes("Qwen/Qwen3-8B", 16_381_470_720, &d(&[("BF16", 8_190_735_360)]), false).is_none());
        assert!(check_dtypes("x", 1, &[], false).is_none());
        let fp8 = check_dtypes("Qwen/Qwen3-8B-FP8", 8_900_000_000, &d(&[("F8_E4M3", 6_950_000_000), ("BF16", 1_240_000_000)]), false).unwrap();
        assert!(fp8.what.contains("FP8"), "{}", fp8.what);
        let q4 = check_dtypes("x-AWQ", 5_700_000_000, &d(&[("I32", 1_100_000_000), ("F16", 600_000_000)]), false).unwrap();
        assert!(q4.what.contains("4-bit"), "{}", q4.what);
        let f32 = check_dtypes("x", 32_000_000_000, &d(&[("F32", 8_000_000_000)]), false).unwrap();
        assert!(f32.what.contains("32-bit"), "{}", f32.what);
        let f16 = check_dtypes("x", 16_000_000_000, &d(&[("F16", 8_000_000_000)]), false).unwrap();
        assert!(f16.what.contains("float16"), "{}", f16.what);
        // (an encoder in whole floats is run, its matrices rounded as they are read; a decoder, and an encoder stored in codes, are refused as before)
        let read =
            |kind: &'static str, dt: &[(&str, u64)]| dtypes_refused("x", 16_000_000_000, &d(dt), false, || Some(serde_json::json!({ "model_type": kind })));
        for dt in [[("F32", 4_000_000_000)], [("F16", 8_000_000_000)]] {
            assert!(read("modernbert", &dt).is_none() && read("llama", &dt).is_some(), "{dt:?}");
        }
        assert!(read("modernbert", &[("I8", 15_000_000_000), ("F32", 100_000_000)]).is_some());
        assert!(dtypes_refused("x", 16_000_000_000, &d(&[("F16", 8_000_000_000)]), false, || None).is_some());
    }

    #[test]
    fn what_a_stopped_run_left_goes() {
        let dir = std::env::temp_dir().join(format!("glyd-engine-stale-{}", std::process::id()));
        std::fs::create_dir_all(dir.join(".packing-1234")).unwrap();
        std::fs::write(dir.join(".packing-1234").join("shard"), b"x").unwrap();
        std::fs::write(dir.join(".tables-77"), b"x").unwrap();
        std::fs::create_dir_all(dir.join("Qwen--Qwen3-8B-mma")).unwrap();
        remove_stale(&dir, ".packing-");
        assert!(!dir.join(".packing-1234").exists() && dir.join(".tables-77").exists() && dir.join("Qwen--Qwen3-8B-mma").exists());
        remove_stale(&dir, ".tables-");
        assert!(!dir.join(".tables-77").exists());
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(
            looks_like_repo("Qwen/Qwen3-8B")
                && looks_like_repo("a-b/c_d.e")
                && !looks_like_repo("Qwen3-8B")
                && !looks_like_repo("a/b/c")
                && !looks_like_repo("/models/x")
        );
    }

    #[test]
    fn names_of_packed_models() {
        let s = glyd_gpu::save::Source { dir: "/x".into(), repo: "Qwen/Qwen3-8B".into(), revision: Some("b968826d9c46dd6066d109eabc6255188de91218".into()) };
        assert_eq!(packed_name(&s, Layout::Tiered), "Qwen--Qwen3-8B-b968826d-mma");
        let d = glyd_gpu::save::Source { dir: "/models/mine".into(), repo: "/models/mine".into(), revision: None };
        assert_eq!(packed_name(&d, Layout::Twelve), "models--mine-mma12");
        // each layout its own directory: the compact one is not the tiered one's, and the lossy levels have theirs
        let names: Vec<String> = [Layout::Tiered, Layout::Twelve, Layout::Compact, Layout::Int6, Layout::Int5, Layout::Int4, Layout::Int3]
            .iter()
            .map(|&l| packed_name(&s, l))
            .collect();
        let want = ["mma", "mma12", "a", "i6", "i5", "i4", "i3"].map(|l| format!("Qwen--Qwen3-8B-b968826d-{l}"));
        assert_eq!(names, want);
        // (a copy whose parts are at levels of their own is beside the other, of the same release and level)
        let table = crate::parts::steps(crate::support::Family::Gemma4, Layout::Int4, true)[0];
        let apart = packed_name_by(&s, Layout::Int4, Some(table));
        assert_eq!(apart, "Qwen--Qwen3-8B-b968826d-i4+attention.kestrel+embedding.kestrel");
        assert_eq!(packed_name_by(&s, Layout::Int4, None), packed_name(&s, Layout::Int4));
        assert_eq!(crate::levels::layout_of(layout_word(apart.rsplit('-').next().unwrap())), Some(Layout::Int4));
    }

    /// A glyd-v7 repo is taken whole (its buffers are not weights); the same counts of an unknown 4-bit repo are still refused.
    /// The address of a Hub may have a name and a password in it, a company's own: it is asked with them, and nothing that is said of it has them.
    #[test]
    fn a_password_in_the_hubs_address_is_in_no_word() {
        let (m, hub, dir) = crate::hub::tests::mock();
        let endpoint = hub.endpoint().replace("://", "://somebody:their-password@");
        let at = |endpoint: &str, token: Option<&str>| Hub::new(endpoint, token.map(str::to_string), dir.clone(), 1024, 2);
        let mut said: Vec<String> = Vec::new();
        let refuse = |code: &'static str, headers: &'static str| *m.instead.lock().unwrap() = Some((code, headers));
        for (code, headers) in [
            ("401 Unauthorized", "Content-Type: application/json\r\n"),
            ("403 Forbidden", ""),
            ("404 Not Found", ""),
            ("503 Service Unavailable", ""),
            ("302 Found", "Location: http://somebody:their-password@127.0.0.1:1/x\r\n"),
            ("200 OK", "Content-Type: text/html\r\n"),
            ("200 OK", "Content-Type: application/json\r\n"),
        ] {
            refuse(code, headers);
            for token in [None, Some("t")] {
                let hub = || at(&endpoint, token);
                said.push(plan_on(hub(), "org/model", false).err().unwrap().to_string());
                said.extend(packed_plan_on(hub(), "glyd/m-wren", "wren").err().map(|r| r.to_string()));
                said.push(refused(&hub(), "org/model", None).to_string());
                said.push(hub().list("org/model", "main").unwrap_err().to_string());
                said.push(hub().text("org/model", "main", "config.json").unwrap_or_else(|e| e.to_string()));
                said.extend(hub().whoami().err().map(|e| e.to_string()));
            }
        }
        *m.instead.lock().unwrap() = None;
        // (nobody there)
        let dead = || at("http://somebody:their-password@127.0.0.1:1", None);
        said.push(plan_on(dead(), "org/model", false).err().unwrap().to_string());
        said.push(dead().list("org/model", "main").unwrap_err().to_string());
        let address = at(&endpoint, None).address();
        said.push(gated_refusal("org/model", "auto", true, &address).to_string());
        let license = crate::license::License { id: Some("other".into()), name: None, link: Some("LICENSE".into()) };
        said.push(crate::license::line("org/model", &license, &address));
        said.push(license.json("org/model", &address).to_string());
        assert!(said.len() > 60);
        for s in &said {
            assert!(!s.contains("their-password") && !s.contains("somebody"), "{s}");
        }
        assert!(said.iter().any(|s| s.contains(&format!("the Hub at {} (HF_ENDPOINT)", hub.endpoint()))), "it is named all the same");
        // and it is asked by the whole address
        assert!(at(&endpoint, None).list("org/model", "main").is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_pre_packed_repo_is_planned_and_its_buffers_pass() {
        let d = |v: &[(&str, u64)]| v.iter().map(|(k, n)| (k.to_string(), *n)).collect::<Vec<_>>();
        let u8s = d(&[("U8", 7_000_000_000), ("I32", 300_000_000), ("BF16", 1_000_000_000)]);
        assert!(check_dtypes("glyd/Qwen3.5-9B-linnet", 6_000_000_000, &u8s, true).is_none());
        let q4 = check_dtypes("x-AWQ", 5_700_000_000, &d(&[("I32", 1_100_000_000), ("F16", 600_000_000)]), false).unwrap();
        assert!(q4.what.contains("4-bit"), "{}", q4.what);
        let e = |p: &str, size| Entry::new(p, size);
        let remote = |files: Vec<Entry>| Remote { repo: "glyd/m-linnet".into(), revision: "main".into(), commit: "c".repeat(40), ..Remote::of_files(files) };
        let files = vec![e("glyd.json", 9), e("config.json", 9), e("model-00001-of-00002.safetensors", 100), e("sub/x.safetensors", 5)];
        let v7 = |level: &str| format!("{{\"format\": \"glyd-v7\", \"layout\": \"i5\", \"level\": \"{level}\"}}");
        let paths = |w: Option<Vec<Entry>>| w.map(|w| w.iter().map(|e| e.path.clone()).collect::<Vec<_>>());
        assert_eq!(
            paths(packed_files(&remote(files.clone()), Some(&v7("linnet")), "linnet")),
            Some(vec!["glyd.json".to_string(), "config.json".into(), "model-00001-of-00002.safetensors".into()])
        );
        // the Hub's repo falls back to the bf16 model: another level, another format, no glyd.json, one that cannot be read
        assert!(packed_files(&remote(files.clone()), Some(&v7("kestrel")), "linnet").is_none());
        // (a repo packed before its level was renamed)
        assert!(packed_files(&remote(files.clone()), Some(&v7(crate::levels::FORMER[0].0)), "linnet").is_some());
        assert!(packed_files(&remote(files.clone()), Some("{\"format\": \"glyd-v4\", \"level\": \"linnet\"}"), "linnet").is_none());
        assert!(packed_files(&remote(files[1..].to_vec()), Some(&v7("linnet")), "linnet").is_none());
        assert!(packed_files(&remote(files), None, "linnet").is_none());
    }

    /// A lossy level's pack is in the cache when its directory is a glyd-v7 save of that layout, and not for the other level's.
    #[test]
    fn a_cached_lossy_pack_is_found_by_its_layout() {
        let dir = std::env::temp_dir().join(format!("glyd-engine-cached-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!cached_pack(&dir, Layout::Int5));
        std::fs::write(dir.join("glyd.json"), "{\"format\": \"glyd-v7\", \"layout\": \"i5\", \"level\": \"linnet\", \"packs\": {}}").unwrap();
        assert!(cached_pack(&dir, Layout::Int5) && !cached_pack(&dir, Layout::Int6) && !cached_pack(&dir, Layout::Int4));
        std::fs::write(dir.join("glyd.json"), "{\"format\": \"glyd-v7\", \"layout\": \"i4\", \"level\": \"wren\", \"packs\": {}}").unwrap();
        assert!(cached_pack(&dir, Layout::Int4) && !cached_pack(&dir, Layout::Int5) && !cached_pack(&dir, Layout::Int3));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Penguin of a family whose row saves no glyd-v7 one (the described layers': dense Granite's small model) is a glyd-v4 save in the tiered layout,
    /// as `pack::run_of` makes it into the cache: `saved` finds it, so a second start reads it and packs nothing; it is no glyd-v7 pack (`cached_pack`),
    /// and no other level's save.
    #[cfg(feature = "dev")]
    #[test]
    fn a_cached_lossless_save_of_the_described_row_is_found() {
        let root = std::env::temp_dir().join(format!("glyd-engine-saved-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (model, out) = (root.join("granite"), root.join("out"));
        crate::logits::random_model("granite", &model).unwrap();
        let config = crate::runtime::config::ModelConfig::load(&model).unwrap();
        let source = Source { dir: model.clone(), repo: "granite".into(), revision: None };
        assert!(!saved(&out, Layout::Tiered));
        crate::pack::run_of(&source, Some(&config), None, &out, 2, Layout::Tiered, true).unwrap();
        assert!(crate::weights::v7_manifest(&out).unwrap().is_none() && !cached_pack(&out, Layout::Tiered), "a glyd-v4 save");
        assert!(saved(&out, Layout::Tiered) && !saved(&out, Layout::Int6) && !saved(&model, Layout::Tiered));
        // (a save without the embedding beside it is not whole)
        std::fs::remove_file(out.join("engine.safetensors")).unwrap();
        assert!(!saved(&out, Layout::Tiered));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn folders_and_filesystems() {
        let dir = std::env::temp_dir().join(format!("glyd-engine-fs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(existing_ancestor(&dir.join("a").join("b")), dir);
        assert_eq!(existing_ancestor(&dir), dir);
        assert!(same_filesystem(&dir, &std::env::temp_dir()));
        assert!(!same_filesystem(&dir, &dir.join("missing")));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_checkpoint_that_does_not_run_is_for_the_other_runner() {
        let d = |v: &[(&str, u64)]| v.iter().map(|(k, n)| (k.to_string(), *n)).collect::<Vec<_>>();
        for r in [
            check_dtypes("x-FP8", 8_900_000_000, &d(&[("F8_E4M3", 6_950_000_000), ("BF16", 1_240_000_000)]), false).unwrap(),
            check_dtypes("x", 32_000_000_000, &d(&[("F32", 8_000_000_000)]), false).unwrap(),
            check_dtypes("x", 16_000_000_000, &d(&[("F16", 8_000_000_000)]), false).unwrap(),
        ] {
            assert_eq!(r.code, crate::ui::CANNOT, "{r}");
        }
    }
}
