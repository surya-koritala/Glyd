//! The commands a person runs: `glyd-engine run [MODEL]` (the first run makes the model ready, then a chat in the terminal and at one URL, or one answer with --prompt), `serve MODEL` (the API
//! and the page), `doctor`, `login` and `supports MODEL`. `glyd run` and `glyd serve` start these.

use crate::args::Args;
use crate::chat::{Chat, Message};
use crate::conv::{Gen, Part, Request, Talk};
use crate::dev::{Dev, Gpu};
use crate::dynamic::split::{Kept, KeptIn, OneGpuLoad};
use crate::gpu_ops::GpuOps;
use crate::hub::{self, Hub};
use crate::levels::{self, is_qat, layout_for, QAT_WREN};
pub use crate::levels::{packed_repo, ship_layout, short_name};
use crate::machine;
use crate::offload::ExpertStore;
use crate::plan::said_name;
use crate::plan::sizing::{bits, lossy_plan_over, qwen3_plan, rooms, size, size_dynamic, static_family, target};
use crate::plan::{Head, LoadPlan, Target, LOSSY_CTX};
use crate::runtime::config::ModelConfig;
use crate::sampler::{self, Params};
use crate::server::{self, Job, Piece};
use crate::status::{Status, STATUS};
use crate::store;
use crate::tok::Tok;
use crate::ui::{fmt_time, gb, gib, Done, Refusal, Ui};
use crate::weights::{v7_manifest, Config, Layout};
use glyd_gpu::json::{self, Value};
use glyd_gpu::save::Source;
use std::cell::RefCell;
use std::io::{BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Instant;

/// `glyd render` (src/cli/render.rs).
mod render;
pub use render::render;

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Ctrl-C: it stops the answer being written (and returns to the prompt) where a reply is running, else it leaves.
mod sig {
    use std::sync::atomic::{AtomicBool, Ordering};
    pub static BUSY: AtomicBool = AtomicBool::new(false);
    pub static INTERRUPT: AtomicBool = AtomicBool::new(false);
    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn _exit(code: i32) -> !;
        #[cfg_attr(windows, link_name = "_write")]
        fn write(fd: i32, buf: *const u8, n: usize) -> isize;
    }
    extern "C" fn on_int(_: i32) {
        // (Windows' C runtime takes a signal's handler away each time it calls it: set again first, or the chat's second Ctrl-C ends the program)
        #[cfg(windows)]
        install();
        if BUSY.load(Ordering::Relaxed) {
            INTERRUPT.store(true, Ordering::Relaxed);
        } else {
            // SAFETY: async-signal-safe calls only (write and _exit).
            unsafe {
                write(2, b"\n".as_ptr(), 1);
                _exit(130)
            }
        }
    }
    pub fn install() {
        // SAFETY: SIGINT's handler, a function that does nothing but the calls above.
        unsafe {
            signal(2, on_int as *const () as usize);
        }
    }
}

/// The answer's text on the standard output as it comes; where it cannot be written the command ends, said in a line (`crash::output_lost`).
fn out(s: &str) {
    let mut o = std::io::stdout();
    if let Err(e) = o.write_all(s.as_bytes()).and_then(|()| o.flush()) {
        crate::crash::output_lost(&e);
    }
}

fn dim(s: &str, on: bool) -> String {
    if on {
        format!("\x1b[2m{s}\x1b[0m")
    } else {
        s.to_string()
    }
}

/// The level MODEL asks for, as a refusal where its tag is no level this build runs (src/levels.rs has the table and the rules).
pub(crate) fn level(model: &str, lossy: bool) -> Done<(&str, Option<Layout>)> {
    levels::parse(model, lossy).map_err(|e| Refusal::new(e.what, e.fix))
}

/// A level's name from its layout.
pub(crate) fn level_name(layout: Layout) -> &'static str {
    levels::name_of(layout)
}

/// The wren repo of a model packed exact from its publisher's QAT checkpoint (src/levels.rs `QAT_WREN`), from its Hub name or its penguin repo's.
pub(crate) fn qat_wren(model: &str) -> Option<String> {
    let repo = match model.strip_prefix("glyd/").and_then(|n| n.strip_suffix("-penguin")) {
        Some(n) => format!("glyd/{n}-wren"),
        None if is_qat(model) => packed_repo(model, "wren"),
        None => return None,
    };
    QAT_WREN.iter().any(|m| packed_repo(m, "wren") == repo).then_some(repo)
}

/// The layout of MODEL where it is a local glyd-v7 directory (a lossy level's packs, saved).
fn v7_layout(model: &str) -> Done<Option<Layout>> {
    // (a dense model's hummingbird directory, src/hb_dense.rs: at its own level, as a save is)
    if crate::hb_dense::DenseDir::open(Path::new(model)).map_err(cannot)?.is_some() {
        return Ok(Some(Layout::Hummingbird));
    }
    Ok(v7_manifest(Path::new(model)).map_err(cannot)?.map(|m| m.0))
}

/// The level a run takes where MODEL is a glyd-v7 directory (`have`: its layout): its own where none is asked, else the one asked if it is the same, or refused naming both.
pub(crate) fn v7_level(model: &str, have: Option<Layout>, asked: Option<Layout>) -> Done<Option<Layout>> {
    match (have, asked) {
        (Some(h), Some(a)) if h != a && !(h == Layout::Int4H && a == Layout::Int4) => {
            Err(Refusal::new(format!("{model} is packed at the {} level, not :{}", level_name(h), level_name(a)), format!("Run it as it is: glyd run {model}")))
        }
        (Some(h), _) => Ok(Some(h)),
        (None, a) => Ok(a),
    }
}

/// Whether MODEL is a plain dense decoder (the dense kind on the executor: src/dynamic/dense.rs), by its config.json alone (`config_text`: the directory's, the
/// cache's, else the Hub's). A name says nothing of the kind: where the config is not to be had the model has no level here, and the path that reads it says why.
#[cfg(test)]
fn is_dense_model(model: &str) -> bool {
    model_config(model).is_ok_and(|c| c.is_dense())
}

/// The level run, serve and preflight take MODEL at: a glyd-v7 directory's own, else the one asked, else its row's first (`row_level`).
fn run_level(model: &str, asked: Option<Layout>) -> Done<Option<Layout>> {
    Ok(v7_level(model, v7_layout(model)?, asked)?.or_else(|| row_level(model)))
}

/// The first level of MODEL's row in the table (src/support.rs; penguin for every row: each runs on the description executor or the dynamic route, its packs
/// lossless), as a layout (penguin's the lossless one). The row is its config.json's (`model_config`: the directory's, the cache's, else the Hub's, the one parse
/// every later step reads), never its name's: no level needs choosing before the config can be read, since every step after this one reads it too. Where the
/// config is not to be had, or names no family, it has no level here, and the path that reads it says why (`unrun`: the Hub's refusal of a gated repo, ...).
fn row_level(model: &str) -> Option<Layout> {
    let row = crate::support::row(model_config(model).ok()?.family()?);
    levels::by_name(row.levels.first()?).map(|l| l.layout.unwrap_or(Layout::Tiered))
}

/// The refusal of MODEL where no engine of this build takes it (`run_level` gives it no level): what `supported` says of its config, in the words the program that hands
/// a model to another runner reads.
fn unrun(model: &str) -> Refusal {
    let name = said_name(model);
    match config_text(model).and_then(|text| supported(&name, &text)) {
        Err(r) => r,
        Ok(()) => Refusal::unsupported(format!("{name}: no engine of this build runs it"), unrun_fix()),
    }
}

/// The level `fit` plans for MODEL on this machine (plan.rs `planned`, with this command's own flags: --users, --ctx), as a layout: penguin's is the lossless one. None where the planner
/// chooses nothing (the run's own refusal says why) or cannot read the model now.
#[cfg(test)]
fn planner_level(a: &Args, model: &str) -> Option<Layout> {
    let chosen = planner(a, model)?.plan.chosen?;
    Some(levels::by_name(chosen.level)?.layout.unwrap_or(Layout::Tiered))
}

/// `fit`'s plan of MODEL with this command's flags, or None where it cannot be made now (no config to read: the run's own paths say why).
fn planner(a: &Args, model: &str) -> Option<crate::plan::Planned> {
    let mut q = a.clone();
    if let Some(m) = q.pos.get_mut(1) {
        *m = model.to_string();
    }
    crate::plan::planned(&q).ok()
}

/// The level run, serve and preflight load MODEL at (`run_level`), where nothing is asked the one `fit` printed: a Gemma 4 model or a family of the dynamic route takes
/// penguin by default (`run_level`), which a 16 GB card cannot hold for Gemma 4 12B; the planner's level is what the printed plan said would load (P16, #221). A tag, --lossy,
/// a glyd-v7 directory and a pre-packed repo are their own level.
/// A family whose default is penguin takes the planner's level where it is a lossy one: Qwen3.8-27B on a 24 GB card is linnet (the M1 gate on Windows, an A10G), its penguin
/// needing two such cards or a larger one; a model the planner keeps lossless stays at penguin.
fn load_level(a: &Args, model: &str, asked: Option<Layout>) -> Done<(Option<Layout>, Asked)> {
    let layout = run_level(model, asked)?;
    // (a tag is its own level, `:penguin` too, whose layout is the untagged one's: the ladder, not the planner, settles what a tagged model that does not fit loads at)
    let tagged = a.pos.get(1).is_some_and(|m| levels::split_tag(m).1.is_some());
    if asked.is_some() || tagged || a.has("lossy") {
        return Ok((layout, Asked::Named));
    }
    if asked.is_none()
        && !tagged
        && !a.has("lossy")
        && (layout.is_none() || layout == Some(Layout::Tiered))
        && v7_layout(model)?.is_none()
        && levels::repo_level(model).is_none()
    {
        if let Some(p) = planner(a, model) {
            match p.plan.chosen.as_ref().and_then(|c| levels::by_name(c.level)) {
                Some(l) => {
                    let planned = l.layout.unwrap_or(Layout::Tiered);
                    if layout.is_some() || planned != Layout::Tiered {
                        // (each level above the one chosen and why it does not load here, as `fit` lists them)
                        // (and a level of a dense model that loads only with more of its layers in the computer's memory than the one chosen keeps there)
                        let above = p.plan.options.iter().take_while(|o| o.level != l.name).filter_map(|o| match (&o.why, &o.placement) {
                            (Some(why), _) => Some(format!("{}: {why}", o.level)),
                            (None, Some(crate::plan::Placement::DenseInRam { layers, bytes, .. })) => Some(format!(
                                "{}: it loads only with its last {layers} layers' matrices ({}) in the computer's memory, more than {} keeps there",
                                o.level,
                                gib(*bytes),
                                l.name
                            )),
                            // (a GGUF as the file has it, which has less room)
                            (None, Some(_)) if o.level == "penguin" && crate::gguf_held::of(Path::new(model)).is_some() => Some(format!(
                                "penguin: as the file has it there is room for {} tokens of context, and --context {} runs it so",
                                o.context, o.context
                            )),
                            _ => None,
                        });
                        return Ok((Some(planned), Asked::Chosen(above.collect())));
                    }
                }
                // nothing fits this machine at any level the family runs: fit's refusal, before anything is downloaded (on a disk large enough, GLM-5.3-Flash's 328 GB
                // was downloaded and refused after; on Windows, whose free space was not read, until the disk was full)
                // (a problem of the machine itself, no GPU or a driver too old, is left to the run's own checks, which name its fix: "no NVIDIA driver", the driver to
                // install; the planner words them otherwise, and glyd-gpu's install check reads run's)
                None => {
                    if let Some(r) = p.refusal.filter(|_| crate::support::machine(&p.machine).is_none()) {
                        return Err(r);
                    }
                }
            }
        }
    }
    Ok((layout, Asked::Chosen(Vec::new())))
}

/// The family of a model the dynamic engine runs from its release (DeepSeek-V4, GLM-5.3-Flash, Muse Spark, Nemotron-H, the Qwen3.5 layout), by
/// its config; None for another path's, a glyd-v7 directory's, or a config not to be had (offline).
fn dynamic_family(model: &str) -> Option<&'static str> {
    if v7_layout(model).ok().flatten().is_some() {
        return None;
    }
    crate::dynamic::split::family_in(&*model_config(model).ok()?)
}

/// Whether a family of the dynamic route takes `layout` on the one-GPU path of the lossy levels instead (`load_lossy`'s own): every level but penguin of a
/// family whose row has lossy levels (Nemotron-H, the Qwen3.5 layout), and but hummingbird where the row runs it on the dynamic route (Qwen4's directory
/// of every family's format: `Support::hummingbird_dynamic`); the others run penguin and hummingbird on the dynamic route alone.
fn lossy_route(family: &str, layout: Layout) -> bool {
    layout != Layout::Tiered
        && crate::support::row_named(family).is_some_and(|r| r.allows("kestrel") && !(layout == Layout::Hummingbird && r.hummingbird_dynamic()))
}

// ---- the GPU --------------------------------------------------------------------------------------------------------------------------------------------

/// A failure of what this engine does that vLLM does not need: the status that hands the model to it.
pub(crate) fn cannot(e: impl std::fmt::Display) -> Refusal {
    Refusal::unsupported(e.to_string(), "")
}

/// A GPU that is there and that the driver could not read or use, in words.
pub(crate) fn unusable(e: &crate::ffi::Error) -> Refusal {
    let fix = match e.out_of_memory() {
        true => "Another program holds the GPU's memory: nvidia-smi lists it. Close it, or --device cpu for a small model",
        false => "Check that nvidia-smi shows it",
    };
    Refusal::unsupported(format!("the GPU cannot be used: {}", e.msg), fix)
}

/// The GPU a run uses: the one with the most free memory of those the driver shows (CUDA_VISIBLE_DEVICES applied), as the earlier release chose; the contexts the look at the others made are let go.
fn gpu_pick(a: &Args) -> Done<Gpu> {
    gpus_pick(a).map(|g| g.0)
}

/// `gpu_pick`'s GPU and every GPU of the Turing generation or newer the driver shows, that one among them (a lossy level's layers cut into stages over them:
/// `plan_level`); their contexts are made again by the stages that use them.
fn gpus_pick(a: &Args) -> Done<(Gpu, Vec<Gpu>)> {
    // (the GPUs the command names, where it names some: a model that one GPU holds went to the GPU with the most room of all the machine's whatever
    // `--devices` said, so the replicas of a model, each started with a GPU of its own, shared one. Found on four A10Gs, 2026-12-21)
    let asked = crate::plan::devices_asked(a)?;
    let gpus = Dev::probe_named(asked.as_deref()).map_err(|e| {
        if e.kind == crate::ffi::Kind::NoDriver {
            Refusal::unsupported(
                "no NVIDIA driver was found on this computer",
                "glyd run needs an NVIDIA GPU of the Turing generation or newer and its driver (https://www.nvidia.com/drivers). On a computer without one, glyd compresses files: glyd --help",
            )
        } else {
            unusable(&e)
        }
    })?;
    let mut g = machine::pick(&gpus).cloned().ok_or_else(|| Refusal::unsupported("the driver shows no GPU", "Check that nvidia-smi shows it"))?;
    for other in gpus.iter().map(|x| x.ordinal).filter(|&i| i != g.ordinal) {
        Dev::release(other);
    }
    let mut all: Vec<Gpu> = gpus.into_iter().filter(|x| machine::new_enough(x.cc)).collect();
    if !machine::new_enough(g.cc) {
        let (what, fix) = machine::too_old(&g.name, g.cc);
        return Err(Refusal::unsupported(what, fix));
    }
    // (a package of kernels asked for by name that does not run here: said before a plan or a download, not once the model is loading)
    crate::backend::named_runs(g.ordinal).map_err(|e| Refusal::unsupported(e.msg, "glyd backend list shows the packages and what each is worth here"))?;
    crate::kept::room(a, &mut g, &mut all)?;
    Ok((g, all))
}

/// The machine code this build carries (`sm_80 sm_86 ...`, build.rs), or "none" for a build without kernels.
pub fn build_code() -> &'static str {
    match env!("GLYD_ENGINE_SASS") {
        "" => "none",
        s => s,
    }
}

/// What is said of a GPU the build has no machine code for: its compute capability and the code the build carries (the driver is new enough, so the driver is not the fix).
pub fn no_code_for(gpu: &Gpu) -> String {
    format!(
        "this build has no code for {} (compute capability {}.{}): it carries {} and the PTX of compute_89, which the driver compiles for a newer GPU, and it failed here",
        gpu.name,
        gpu.cc.0,
        gpu.cc.1,
        build_code()
    )
}

/// The way out of `no_code_for`: a build of the engine for this GPU.
pub fn no_code_fix(gpu: &Gpu) -> String {
    let arch = format!("{}{}", gpu.cc.0, gpu.cc.1);
    format!("Build the engine for this GPU: GLYD_ENGINE_ARCHS={arch} cargo build --release -p glyd-engine (CUDA toolkit 13)")
}

/// An error from loading the engine in words (memory, a driver too old for the kernels), by its kind and the status of the call that failed (`ffi::Error`: "cuMemAlloc: out of memory (2)" is
/// the call, the driver's text and its status). Whatever it is, it is a status 3: the engine cannot run the model here.
fn engine_refusal(e: crate::ffi::Error, name: &str, fit: &LoadPlan, gpu: &Gpu) -> Refusal {
    let status = e.status();
    if e.out_of_memory() {
        return Refusal::unsupported(
            format!("the GPU ran out of memory loading {name} (about {} are needed; {} were free at the start)", gib(fit.gpu_total()), gib(gpu.free)),
            format!(
                "Close programs that use the GPU (nvidia-smi lists them), or ask for less context: --context {}, or run a smaller model",
                (fit.context / 2).max(2048) / 256 * 256
            ),
        );
    }
    // (209: no machine code for this GPU, where the driver is new enough for the build's kernels; the images the driver cannot read: 200 and 218; a toolchain newer than the driver: 222)
    if status == Some(209) && gpu.driver >= machine::driver_min(gpu.cc) {
        return Refusal::unsupported(no_code_for(gpu), no_code_fix(gpu));
    }
    if matches!(status, Some(200 | 209 | 218 | 222)) {
        let need = machine::driver_need(gpu.cc);
        let series = machine::driver_series(machine::driver_min(gpu.cc));
        return Refusal::unsupported(
            format!("the GPU's driver cannot run the engine's kernels ({})", e.msg),
            format!("Update the NVIDIA driver to {series} or newer (the engine's kernels need {need}): on Ubuntu `sudo apt install nvidia-driver-{series}` and reboot, elsewhere the installer at https://www.nvidia.com/drivers"),
        );
    }
    cannot(e.msg)
}

// ---- a model made ready -------------------------------------------------------------------------------------------------------------------------------

/// What a plain dense decoder's description holds that the dense kind's lowering refuses, in the words a refusal says it in: biases in the attention, a rope with
/// scaling, an activation other than silu. None for the rest, which the lowering's own sentence names.
fn dense_lacks(d: &crate::runtime::describe::Described) -> Option<&'static str> {
    use crate::runtime::kinds::{Act, Body, Ffn, Mixer, RopeScaling};
    d.desc.blocks.iter().find_map(|b| match &b.body {
        Body::Mixer(Mixer::Attention(a)) if a.bias => Some("biases in the attention"),
        Body::Mixer(Mixer::Attention(a)) if a.rope.as_ref().is_some_and(|r| r.scaling != RopeScaling::None) => Some("rope scaling"),
        Body::Ffn(Ffn::Mlp(m)) if m.act != Act::Silu => Some("an activation other than silu"),
        _ => None,
    })
}

/// What to do with a model the engine does not run (yet): another model, and how to tell which run.
pub(crate) fn unrun_fix() -> String {
    machine::ANOTHER_MODEL.to_string()
}

/// A model's config.json, parsed once (src/runtime/config.rs), against what the description executor runs of its kind, with no file read but the config. A
/// plain dense decoder (`dynamic::dense::is_dense`) is held to the dense kind's own lowering (`runtime::describe`, then `dynamic::lower::dense`): what that
/// takes runs, and what it refuses is refused here in the same words, before anything is downloaded. A family of another route is that route's to check; a
/// config the table has no family for is refused (exit 3) with what is missing: the description of its architecture (src/support.rs `family`).
pub(crate) fn supported_in(name: &str, c: &crate::runtime::config::ModelConfig) -> Done<()> {
    if !c.is_dense() {
        return crate::support::family_in(c, name).map(|_| ());
    }
    let d = crate::runtime::describe::describe_config(c).map_err(|e| Refusal::unsupported(format!("{name}: {}", e.msg), unrun_fix()))?;
    let max_pos = c.shared.max_position_embeddings.unwrap_or(crate::support::DEFAULT_CTX);
    // (what the plain dense row's sizes do not take is refused where the lowering would take it: a scaled rotary is a described family's, src/support.rs)
    // (Ministral 3's yarn rotary, which its description reads for its embedding releases alone (`describe::MINISTRAL3_TEXT_NOT_READ`): one table scaled
    // the same at every length, which the lowering makes, at a factor its release fixes)
    let lacks = dense_lacks(&d).filter(|w| !(*w == "rope scaling" && c.text_type == "ministral3"));
    let said = match (crate::dynamic::lower::dense(&d, Vec::new(), max_pos), lacks) {
        (Ok(_), None) => return Ok(()),
        (_, Some(what)) => format!("{name} has {what}, which this engine does not run yet"),
        (Err(e), None) => format!("{name}: {}", e.msg),
    };
    Err(Refusal::unsupported(said, unrun_fix()))
}

/// `supported_in` of a config.json's text.
pub(crate) fn supported(name: &str, cfg_text: &str) -> Done<()> {
    supported_in(name, &*model_config_of(cfg_text, name)?)
}

/// Whether the CPU backend takes a model of the config `c`, by what can be said before it is downloaded: its description is read, and its family is the table's.
fn cpu_takes(name: &str, c: &crate::runtime::config::ModelConfig) -> Done<&'static crate::support::Support> {
    // (the reference runs a description: a model of no described family is refused before anything is downloaded)
    crate::runtime::describe::describe_config(c)
        .map_err(|e| Refusal::unsupported(format!("{name}: the CPU backend runs a described model: {}", e.msg), ANOTHER_ON_CPU))?;
    Ok(crate::support::row(crate::support::family_in(c, name)?))
}

/// `supported_in` for a download, which may be for a computer with no GPU: a model that a GPU's route refuses and the CPU backend takes (`cpu_takes`) is
/// downloaded, with the line that says where it runs (`model`: as the run is given it). One neither takes is refused as `supported_in` refuses it.
pub(crate) fn worth_fetching(model: &str, name: &str, c: &crate::runtime::config::ModelConfig) -> Done<Option<String>> {
    match supported_in(name, c) {
        Ok(()) => Ok(None),
        Err(_) if cpu_takes(name, c).is_ok() => {
            // (what the GPU's route lacks, without the words that say the engine does not run it: the CPU backend does)
            let why = match crate::runtime::describe::describe_config(c).ok().and_then(|d| dense_lacks(&d)) {
                Some(what) => format!("{name} has {what}, which"),
                None => format!("{name} is of a form that"),
            };
            Ok(Some(format!("{why} the CPU backend alone runs: glyd run {model} --device cpu")))
        }
        Err(r) => Err(r),
    }
}

/// The model's shape against what the engine's KV cache takes: refused before anything is downloaded. (Its context is held to the model's own window by the
/// family table, `support::context_check`.)
pub(crate) fn shape_checks(name: &str, cfg: &Config) -> Done<()> {
    match machine::config_refusal(name, cfg) {
        Some(r) => Err(r),
        None => Ok(()),
    }
}

/// The bytes of the packed copy a first run writes into the engine's cache: `pack` (the plan's weights), and none where the copy is made already (a glyd-v7 save at
/// the layout in the model's place in the cache).
fn first_run_pack_bytes(pack: u64, layout: Layout, table: Option<crate::parts::Parts>, source: Option<&Source>) -> u64 {
    let made = source.is_some_and(|s| store::saved(&store::packed_dir_by(s, layout, table), layout));
    if made {
        0
    } else {
        pack
    }
}

/// What a first run writes (the download, and the packed copy of `pack` bytes: the plan's weights) against the disks: refused before anything is downloaded. `source`: the model
/// where it is on this computer already; `download`: the bytes still to fetch.
fn first_run_checks(name: &str, pack: u64, layout: Layout, table: Option<crate::parts::Parts>, source: Option<&Source>, download: u64) -> Done<()> {
    let pack = first_run_pack_bytes(pack, layout, table, source);
    let (models, cache) = (store::existing_ancestor(&hub::hub_cache()), store::existing_ancestor(&store::cache_root()));
    if let Some(r) = machine::disk_refusal(name, hub::disk_free(&models), hub::disk_free(&cache), store::same_filesystem(&models, &cache), download, pack) {
        return Err(r);
    }
    Ok(())
}

/// The directory a level's engine reads MODEL from at `layout` on `gpu`, made ready (a run's steps before its load, and all of `glyd prepare`): a glyd-v7 directory as
/// it is; else the pack in the cache or the pre-packed repo (`pre_packed`); else the model, downloaded where it is not here and packed once into the cache, its plan
/// made (`plan_level`) and the disks checked before anything is fetched; penguin of a release the packer makes no lossless save of (`pack::tiered_unsaved`:
/// experts stacked in one tensor a layer, Granite Swash's with experts, Ergo's, Inkling's) is the release's directory, read as stored, and nothing is packed.
/// The directory, the glyd-v7 directory it is (none for a release read as stored), and the layout as packed (wren of a QAT checkpoint is the exact four-bit one).
fn level_dir(a: &Args, model: &str, layout: Layout, gpu: &Gpu, gpus: &[Gpu], ui: &RefCell<Ui>) -> Done<(PathBuf, Option<PathBuf>, Layout)> {
    let name = said_name(model);
    let mut packed = v7_layout(model)?.map(|_| PathBuf::from(model));
    let first = match packed {
        None => Some(plan_level(a, model, layout, &*model_config(model)?, None, gpu, gpus, None)?),
        Some(_) => None,
    };
    // (the table of its parts that this GPU has the room for, where that is not the family's: its packed copy is another)
    let table = first.as_ref().and_then(|p| p.rest);
    // (a model streamed, `--load-mode stream`: its pre-packed repo is streamed in its place where the Hub has one, and nothing is looked for on this disk)
    let streamed = crate::stream::is(Path::new(model));
    if packed.is_none() {
        packed = if streamed { crate::stream::packed(a, model, layout, ui)? } else { pre_packed(model, layout, table, ui)? };
    }
    let pack_bytes = first.as_ref().map_or(0, |p| p.weights);
    let dir = match &packed {
        Some(d) => d.clone(),
        None if Path::new(model).join("config.json").exists() => PathBuf::from(model),
        None => match store::held(model)? {
            Some(s) => s.dir,
            None => {
                let (hub, remote, wanted) = store::hub_plan(model, ui)?;
                first_run_checks(&name, pack_bytes, layout, table, None, hub.missing(&remote, &wanted))?;
                store::download(&hub, &remote, &wanted, model, ui)?;
                Source::find(model).map_err(cannot)?.dir
            }
        },
    };
    // (a pre-packed repo given by its own name is a glyd-v7 directory once downloaded; a bf16 model is packed into the cache once, and read from there)
    if packed.is_none() {
        packed = v7_manifest(&dir).map_err(cannot)?.map(|_| dir.clone());
    }
    if let Some(d) = &packed {
        // (the layout as packed: wren of a QAT checkpoint is the exact four-bit one)
        let layout = v7_level(model, v7_manifest(d).map_err(cannot)?.map(|m| m.0), Some(layout))?.unwrap_or(layout);
        return Ok((dir, packed, layout));
    }
    // (a release streamed at a level with no pre-packed repo: each matrix packed as it loads, and nothing written; the hummingbird level's directory is made on
    // the disk, and is refused)
    if streamed {
        if let Some(r) = crate::stream::unmade(model, "hummingbird").filter(|_| layout == Layout::Hummingbird) {
            return Err(r);
        }
        ui.borrow_mut().line(&packed_as_it_loads(&name, layout, &dir));
        return Ok((dir, None, layout));
    }
    // (penguin of a release the packer makes no lossless save of, experts stacked in one tensor a layer or a matrix stored turned, interleaved or in
    // another type than bf16: the release's own files, read as stored, each matrix packed as it loads; nothing is written to the cache)
    if layout == Layout::Tiered && crate::pack::tiered_unsaved(&dir, &*model_config(model)?).is_some() {
        ui.borrow_mut().line(&as_stored(&name, &dir));
        return Ok((dir, None, layout));
    }
    // (matrices held at the size of the GGUF file or the FP4 release they come from: read from it as it loads, where a packed copy would hold them decoded)
    if (crate::gguf_held::of(&dir).is_some() && crate::gguf_held::lossless(layout))
        || (crate::fp4_held::of(&dir).is_some() && crate::fp4_held::lossless(layout))
    {
        ui.borrow_mut().line(&packed_as_it_loads(&name, layout, &dir));
        return Ok((dir, None, layout));
    }
    // (a server that takes new weights while it runs: at the lossless levels it reads the release as it loads, so that a checkpoint as it was trained can take its place)
    if a.has("weights-dir") && crate::gguf_held::lossless(layout) {
        ui.borrow_mut().line(&packed_as_it_loads(&name, layout, &dir));
        return Ok((dir, None, layout));
    }
    // (a lossy level of a row the packer saves only where it is asked to and whose loader packs each matrix at the level as it loads (Qwen4's, whose n-gram table is
    // read by rows from the release's files): the release's own files, read as stored; nothing is written to the cache)
    let row = crate::support::row(crate::support::family_in(&*model_config(model)?, &name)?);
    if row.saves.is_none_or(|s| s.asked) && row.lossy.is_some() && layout != Layout::Hummingbird {
        // (its routed experts at a block level saved once into the cache, which every later start reads in place of packing them again (`store::save_experts`):
        // the rest of it packed as it loads, from the release's files)
        if let (true, Ok(source)) = (saves_experts(&*model_config(model)?, layout), Source::find(model)) {
            let expect = experts_copy_bytes(&*model_config(model)?, layout).unwrap_or(0);
            if store::save_experts(&source, model, &*model_config(model)?, layout, expect, ui)?.is_some() {
                ui.borrow_mut().line(&experts_saved_words(&name, layout, &dir));
                return Ok((dir, None, layout));
            }
        }
        ui.borrow_mut().line(&packed_as_it_loads(&name, layout, &dir));
        return Ok((dir, None, layout));
    }
    // (a release of the dense loader's row at the hummingbird level, a dense model's or one with experts': its directory made here once (src/store.rs
    // `hummingbird`: the corpus pass at the first level that loads here, then the pack), then read as it is)
    if layout == Layout::Hummingbird && row.hummingbird_dense() && crate::plan::sizing::hb_release(model, row) {
        let source = Source::find(model).map_err(cannot)?;
        // (made here before: read as it is, nothing planned to make it)
        if let Some(d) = store::hb_made(&source) {
            crate::license::keep(&source.dir, &d);
            return Ok((d.clone(), Some(d), layout));
        }
        let c = model_config(model)?;
        let targets: Vec<Target> = gpus.iter().map(target).collect();
        let cores = std::thread::available_parallelism().map_or(8, |n| n.get());
        let m = crate::plan::sizing::hb_make(model, &c, &targets, &target(gpu), &crate::dynamic::tp::reach, cores)?
            .ok_or_else(|| cannot(format!("{name}: its files' headers cannot be read to plan its hummingbird directory")))?;
        ui.borrow_mut().line(&format!("{name} at the hummingbird level: its directory is made here first, once {}.", crate::plan::sizing::hb_make_steps(&m)));
        let dir = store::hummingbird(&source, model, &m.pass, m.bytes, ui)?;
        return Ok((dir.clone(), Some(dir), layout));
    }
    if layout == Layout::Hummingbird {
        return Err(Refusal::unsupported(
            format!("{name} at the hummingbird level comes as a finished download or directory only: its experts' codes are made apart"),
            format!("Download the pre-packed model: glyd/{}-hummingbird", short_name(model)),
        ));
    }
    let source = Source::find(model).map_err(cannot)?;
    first_run_checks(&name, pack_bytes, layout, table, Some(&source), 0)?;
    // (what the packer leaves of its own working memory is not the next plan's to count against the machine: the plan above read the machine before
    // the pack, and the one that follows, `prepare`'s or the load's, reads it the same way: src/offload.rs `pack_left`)
    let own = crate::offload::own_memory();
    let dir = store::pack_by(&source, model, &*model_config(model)?, layout, table, pack_bytes, ui)?;
    crate::os::trim_heap();
    let left = crate::offload::left_by_packing(own, crate::offload::own_memory());
    crate::offload::pack_left(left);
    if crate::tune!("GLYD_ENGINE_VERBOSE").is_some() {
        // (the figure the plan that follows reads: `host_memory` after `pack_left`, read here a moment before it)
        eprintln!("{}", crate::offload::pack_left_words(left, own, crate::offload::own_memory(), crate::offload::host_memory()));
    }
    Ok((dir.clone(), Some(dir), layout))
}

/// MODEL made ready at its level, the directory the engine reads (`glyd prepare`): a run's own steps up to its load, for every family this build runs. The level is
/// the one `serve` would load (`served`: the tag's, a packed directory's own, else the planner's; a step the ladder asks about needs --yes or GLYD_DEGRADE=yes), held to the
/// table as a run's is. A family of the dynamic route is its release's directory (downloaded where it is not here; its hummingbird directory at that level) sized
/// over this machine's GPUs as its load sizes it (`dynamic_dir`, `dynamic_plan`); every other is its level's glyd-v7 directory, pre-packed or packed here once, and
/// planned as the load plans it (`level_dir`, `plan_level`). What cannot be made ready is refused by the step that lacks something, in that step's own words.
fn prepare(a: &Args, ui: &RefCell<Ui>) -> Done<PathBuf> {
    a.need(1, "MODEL")?;
    let (a, layout) = served(a, ui)?;
    let model = a.need(1, "MODEL")?.to_string();
    let Some(layout) = layout else { return Err(unrun(&model)) };
    let name = said_name(&model);
    hb_dir_at(&model, layout)?;
    if let Some(family) = dynamic_family(&model).filter(|f| !lossy_route(f, layout)) {
        let layout = hb_level(&model, layout);
        if !matches!(layout, Layout::Tiered | Layout::Hummingbird) {
            return Err(penguin_only(&name, family, &model));
        }
        crate::plan::sizing::name_pack(&a);
        let dir = dynamic_dir(&a, &model, &name, family, layout == Layout::Hummingbird, ui)?;
        dynamic_plan(&a, &name, family, &dir, layout == Layout::Hummingbird)?;
        return Ok(dir);
    }
    let (gpu, gpus) = gpus_pick(&a)?;
    if let Some(r) = machine::gpu_refusal(&gpu, std::env::consts::ARCH) {
        return Err(r);
    }
    let (dir, packed, layout) = level_dir(&a, &model, layout_for(&model, layout), &gpu, &gpus, ui)?;
    // (the plan of the directory as it now is, the one the load makes: a refusal of it is said here, not at the run)
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).ok();
    let c = dir_config(&dir, &name)?;
    plan_level(&a, &model, layout, &c, read("generation_config.json").as_deref(), &gpu, &gpus, packed.as_deref())?;
    Ok(dir)
}

/// Sequences a server runs at once: --users, else 4 (1 to MAX_USERS; a level's engine as many as its memory holds).
pub(crate) fn users_of(a: &Args) -> Done<usize> {
    use crate::sched::MAX_USERS;
    let fix = || format!("Give a number from 1 to {MAX_USERS}: --users 4");
    let n: usize = a.num("users", 4usize).map_err(|e| Refusal::new(e.msg, fix()))?;
    if n > MAX_USERS {
        return Err(Refusal::new(format!("--users {n}: a server runs at most {MAX_USERS} requests at once, and the others wait their turn"), fix()));
    }
    if n == 0 {
        return Err(Refusal::new("--users 0: a server runs one request at once or more", fix()));
    }
    Ok(n)
}

/// What the load took of the GPU against the plan: the weights the engine counts and the memory the GPU lost since the plan was made. A development build
/// writes it as JSON to `GLYD_PLAN_REPORT` (the GPU check reads it) and says it with `GLYD_ENGINE_VERBOSE`: the numbers the planner is calibrated on.
fn loaded_report(model: &str, c: &ModelConfig, plan: &LoadPlan, gpus: &[&Gpu], weights: u64) {
    // (each GPU looked at made current in turn: the engine's own current again after, `keeping_context`)
    let used = crate::dev::keeping_context(|| gpus.iter().map(|gpu| Dev::probe(gpu.ordinal).map_or(0, |g| gpu.free.saturating_sub(g.free))).sum::<u64>());
    crate::plan::remember_in(&store::cache_root(), model, plan, weights, used);
    // (the replies that follow are measured against the plan's prediction and kept with it: src/plan.rs `observe`)
    if let Ok(mut sh) = crate::plan::shape_of(model, c) {
        // (a model whose step the planner has no figure for: its runs are its own, not the GPU's)
        sh.unmodelled = crate::plan::unmodelled_of(c);
        crate::plan::watch_in(&store::cache_root(), model, plan, sh, crate::plan::Machine::probe());
    }
    if let Some(path) = crate::tune!("GLYD_PLAN_REPORT") {
        let _ = std::fs::write(path, plan.report(model, weights, used));
    }
    if crate::tune!("GLYD_ENGINE_VERBOSE").is_some() {
        eprintln!(
            "planned {} of weights and {} of GPU memory; loaded {} of weights, the GPU lost {}",
            gib(plan.weights_on_gpu()),
            gib(plan.gpu_total() - plan.reserve),
            gib(weights),
            gib(used)
        );
    }
}

fn fail(ui: &RefCell<Ui>, r: &Refusal) -> i32 {
    refuse_to(ui, r, &STATUS)
}

/// A refusal said, and its status: to the terminal, or, where the program that started the engine named a status file and the engine is not up yet (it runs the model another way then), there, in a
/// line of its own, and nothing on the terminal.
fn refuse_to(ui: &RefCell<Ui>, r: &Refusal, status: &Status) -> i32 {
    if status.refuse(&r.what) {
        ui.borrow_mut().clear_live();
        return r.code;
    }
    ui.borrow_mut().refuse(r);
    r.code
}

/// `--status-file PATH`, which the program that starts `run` or `serve` gives: see status.rs.
fn status_file(a: &Args) {
    if let Some(p) = a.flag("status-file").filter(|p| !p.is_empty()) {
        STATUS.set(PathBuf::from(p));
    }
}

// ---- run and serve --------------------------------------------------------------------------------------------------------------------------------

/// The API key: --api-key, else GLYD_API_KEY or VLLM_API_KEY (the variable is the safer: a flag is in the process list).
pub(crate) fn api_key(a: &Args) -> Option<String> {
    key_of(a.flag("api-key"), &|k| std::env::var(k).ok())
}

/// `api_key` with the environment given (the flag first, then the variables in this order; an empty one is none).
fn key_of(flag: Option<&str>, env: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    flag.map(str::to_string).or_else(|| ["GLYD_API_KEY", "VLLM_API_KEY"].iter().find_map(|k| env(k))).filter(|k| !k.is_empty())
}

/// `--min-read-rate` and `--write-deadline-max` (#1443): the whole write of an answer of a stated length, by the slowest reader it is written for, and its ceiling. They are the
/// process's, set here.
pub(crate) fn write_rule(a: &Args) -> Done<()> {
    let zero_or = |name: &str, what: &str| -> Done<Option<u64>> {
        match a.flag(name) {
            None => Ok(None),
            Some(t) => t
                .trim()
                .parse::<u64>()
                .map(Some)
                .map_err(|_| Refusal::new(format!("--{name} {t}: not a number of {what}"), format!("Give {what} as a whole number, 0 or more"))),
        }
    };
    let rate = zero_or("min-read-rate", "bytes a second")?;
    let most = zero_or("write-deadline-max", "seconds")?;
    if rate.is_some() || most.is_some() {
        crate::server::set_write_rule(rate, most);
    }
    Ok(())
}

/// What the server says of each request (`server::logs`): `--access-log`, vLLM's `--enable-log-requests` and `--enable-log-outputs` (the requests' and the answers'
/// bodies, which hold the users' text; off unless given), each body cut at `--max-log-len N` characters (2,048 where not given). A length that is not a number
/// is a refusal, before the model loads.
fn logs_of(a: &Args) -> Done<server::logs::Logs> {
    let max_len = match a.flag("max-log-len") {
        None => server::logs::MAX_LEN,
        Some(t) => t
            .trim()
            .parse::<usize>()
            .map_err(|_| Refusal::new(format!("--max-log-len {t}: not a number of characters"), "Give the most characters of a body the log says, as 2048"))?,
    };
    Ok(server::logs::Logs {
        access: a.has("access-log"),
        requests: a.has("enable-log-requests"),
        outputs: a.has("enable-log-outputs"),
        max_len,
        passed: crate::service::by_a_service(),
    })
}

/// What `--host`, the key and `--insecure-no-auth` allow, and what the user let in (`--allowed-origins`, `--allowed-hosts`): the refusal where the server must not start. Called before the model is loaded, and again where the
/// server listens (`listen`); it also sets the lists the server's checks read.
fn access_check(a: &Args) -> std::result::Result<(), Refusal> {
    let host = a.flag("host").unwrap_or("127.0.0.1");
    if let Some(why) = server::bind_refusal(host, api_key(a).is_some(), a.has("insecure-no-auth")) {
        return Err(Refusal::new(why, "GLYD_API_KEY=KEY glyd serve MODEL --host ADDRESS"));
    }
    // (tool servers run programs: on an address others can reach they need the key, whatever --insecure-no-auth says)
    if let Some(why) = crate::config::current().and_then(|r| r.file.mcp.as_ref()).and_then(|m| m.refusal(host, api_key(a).is_some())) {
        return Err(Refusal::new(why, "GLYD_API_KEY=KEY glyd serve MODEL --host ADDRESS"));
    }
    server::set_access(server::parse_access(a.flag("allowed-origins"), a.flag("allowed-hosts")).map_err(|e| Refusal::new(e, ""))?);
    Ok(())
}

/// The address the first server of this process listens on, set once it does. `glyd batch` starts its server on port 0 (the system's choice, bound once by
/// the server itself) and learns the port here, in this process: never a port bound and let go of first, which another program could take (src/batch.rs).
static LISTENING: std::sync::OnceLock<std::net::SocketAddr> = std::sync::OnceLock::new();

/// `LISTENING`: None until this process's first server listens.
pub(crate) fn listening() -> Option<std::net::SocketAddr> {
    LISTENING.get().copied()
}

/// TLS on the server's listeners (`--tls-cert`, `--tls-key`, `--tls-client-ca`, `--tls-client-auth`): the files read and checked before the model loads,
/// set for every listener of the process, and watched for renewals. The refusal where they cannot be served (an expired certificate, a key of another).
fn tls_check(a: &Args) -> std::result::Result<(), Refusal> {
    server::tls::configure(&|k| a.flag(k).map(str::to_string), "glyd")
        .map(|_| ())
        .map_err(|e| Refusal::new(e, "Give a certificate and its key as PEM files: --tls-cert FILE --tls-key FILE (docs/serve-api.md)"))
}

/// `--ipv6-share-prefix BITS`: the IPv6 prefix that is one client address for the shares (1 to 128; a /64 where it is not given).
pub(crate) fn v6_prefix_of(a: &Args) -> Done<u8> {
    let bits: u8 = a
        .num("ipv6-share-prefix", server::conns::V6_PREFIX_DEFAULT)
        .map_err(|e| Refusal::new(e.msg, "Give the prefix's bits, 1 to 128: --ipv6-share-prefix 64"))?;
    if bits == 0 || bits > 128 {
        return Err(Refusal::new(
            format!("--ipv6-share-prefix {bits}: a prefix is 1 to 128 bits"),
            "--ipv6-share-prefix 64 counts one /64 as one client (the default)",
        ));
    }
    Ok(bits)
}

/// What every listener of a server sets before it listens, the port's or the socket's: the address and the key checked (and the lists the Host and Origin checks read),
/// the shares of one client's connections and bodies, and the SIGTERM drain.
fn listener_setup(a: &Args) -> Done<()> {
    access_check(a)?;
    // (the share of one client address of the connections and of the bodies: src/server/conns.rs)
    let per = a.flag("max-connections-per-address").map(|_| a.num::<usize>("max-connections-per-address", 0)).transpose()?;
    let body = a.flag("max-body-bytes-per-address").map(|_| a.num::<usize>("max-body-bytes-per-address", 0)).transpose()?;
    server::conns::set_shares(per, body);
    server::conns::set_v6_prefix(v6_prefix_of(a)?);
    // SIGTERM: /ready answers 503 for --drain-delay seconds while requests are still served, then the server stops taking requests and lets those in flight end
    // (up to --drain-timeout seconds), then ends the process
    crate::ops::drain_on_sigterm(
        crate::ops::Life::global(),
        std::time::Duration::from_secs(a.num("drain-delay", 0u64)?),
        std::time::Duration::from_secs(a.num("drain-timeout", crate::ops::DRAIN_SECONDS)?),
        |_| {},
    );
    Ok(())
}

/// `--uds PATH` (`GLYD_UDS`): the Unix socket the server listens on, in place of a port. None where it is not given (given empty is not given, as the TLS flags are).
pub(crate) fn uds_of(a: &Args) -> Option<&str> {
    a.flag("uds").filter(|p| !p.is_empty())
}

/// What `--uds` does not go with, refused before the model loads, in words: the platform where there is no Unix socket (Windows), `--with` (the second model's server would
/// want the same path), and TLS (the socket is the account's own; the certificate is for a port).
fn unix_check(a: &Args) -> Done<()> {
    let Some(path) = uds_of(a) else { return Ok(()) };
    if cfg!(not(unix)) {
        return Err(Refusal::new(
            format!("--uds {path}: a Unix socket listener is not available on Windows"),
            "Listen on this computer's own address instead, the default: glyd serve MODEL --port 8000",
        ));
    }
    if a.has("with") {
        return Err(Refusal::new(
            "--uds: one server listens on the socket; --with serves two models, each with a server of its own",
            "Give --uds to each model's own glyd serve, with its own path",
        ));
    }
    if a.has("grpc-port") {
        return Err(Refusal::new(
            "--uds: the server listens on the socket alone, and --grpc-port is a port",
            "Leave --uds out to serve gRPC: the HTTP API is then on a port beside it",
        ));
    }
    if ["tls-cert", "tls-key", "tls-client-ca"].iter().any(|f| a.flag(f).is_some_and(|v| !v.is_empty())) {
        return Err(Refusal::new(
            "--uds: a Unix socket takes no TLS: it is the account's own, and a certificate is for a port",
            "Leave --tls-cert, --tls-key and --tls-client-ca out (or give them empty), or serve on a port for TLS",
        ));
    }
    Ok(())
}

/// The server on the Unix socket `path` (`--uds`): set up as a port's is, the socket made owner-only (src/server/unix.rs). The path it listens on.
#[cfg(unix)]
fn listen_uds(a: &Args, name: &str, window: usize, tx: mpsc::Sender<Job>, path: &str) -> Done<PathBuf> {
    listener_setup(a)?;
    server::listen_unix(Path::new(path), name, window, api_key(a), tx)
        .map_err(|e| Refusal::new(e.msg, "Give a path in a folder only you can write, as --uds ~/.glyd/glyd.sock"))
}

/// The server of a model on --port (8000 where none is given, else the first free one after it), or where no --port is given the port after `after` (the first model's of
/// `serve --with`).
fn listen_after(a: &Args, name: &str, window: usize, tx: mpsc::Sender<Job>, after: Option<u16>) -> Done<std::net::SocketAddr> {
    listener_setup(a)?;
    let host = a.flag("host").unwrap_or("127.0.0.1").to_string();
    // (the port a managed platform gives, where no --port is given: the platform sends its requests there)
    let platform = platform_port(a, crate::runtime::context::Context::current().platforms.get(), &|k| std::env::var(k).ok().filter(|v| !v.is_empty()), after)?;
    let port: u16 = match platform {
        Some(p) => p,
        None => a.num("port", after.map_or(8000u16, |p| p.saturating_add(1)))?,
    };
    let explicit = a.has("port") || platform.is_some();
    // the checks of the Host and the Origin are on for every address of this computer's own, a loopback one the user names included; an address that is not is open to the network, with the key (or the user's word) it was let start with
    let local_only = server::is_loopback_addr(&host);
    for p in port..=port.saturating_add(if explicit { 0 } else { 20 }) {
        match server::listen(&format!("{host}:{p}"), name, window, api_key(a), local_only, tx.clone()) {
            Ok(addr) => {
                let _ = LISTENING.set(addr);
                also_on_ollamas_port(a, &host, name, window, local_only, &tx);
                listen_grpc(a, &host, name, window, local_only, &tx)?;
                return Ok(addr);
            }
            Err(e) if e.msg.to_lowercase().contains("in use") && !explicit => continue,
            Err(e) if e.msg.to_lowercase().contains("in use") => {
                return Err(Refusal::new(format!("port {p} is in use by another program"), format!("Choose another: --port {}", p + 1)))
            }
            Err(e) => return Err(Refusal::new(e.msg, "")),
        }
    }
    Err(Refusal::new(format!("ports {port} to {} are all in use", port + 20), "Choose another: --port N"))
}

/// The port the managed platforms' environment `env` gives the server of the platforms `platforms` (`Platforms::port`): Vertex's `AIP_HTTP_PORT`, SageMaker's
/// `SAGEMAKER_BIND_TO_PORT`, KServe's `PORT`, else 8080 where a platform is named. None where `--port` is given (the flag goes over the platform), where none is named,
/// and for the second model of `serve --with` (it is on the port after the first's); a variable that is no port is a refusal, in words.
fn platform_port(
    a: &Args,
    platforms: Option<&crate::server::platforms::Platforms>,
    env: &dyn Fn(&str) -> Option<String>,
    after: Option<u16>,
) -> Done<Option<u16>> {
    match platforms.filter(|_| !a.has("port") && after.is_none()).map(|p| p.port(env)).transpose() {
        Ok(p) => Ok(p.flatten()),
        Err(why) => Err(Refusal::new(why, "Leave the variable out, or give --port N (a flag goes over the platform's variable)")),
    }
}

/// `--ollama-port PORT` (Ollama's own is 11434): the same server also listens there, for the programs that look for Ollama at its port. Only where the port is free: where it is not (Ollama runs there), that is said and
/// the server goes on at its own port, where Ollama's API is too (`/api`). The address, the key and the checks of the Host and the Origin are the server's own.
fn also_on_ollamas_port(a: &Args, host: &str, name: &str, window: usize, local_only: bool, tx: &mpsc::Sender<Job>) {
    let Some(p) = a.flag("ollama-port") else { return };
    let Some(port) = p.parse::<u16>().ok().filter(|&p| p > 0) else {
        eprintln!("glyd: --ollama-port {p}: not a port (Ollama's is 11434)");
        return;
    };
    match server::listen(&format!("{host}:{port}"), name, window, api_key(a), local_only, tx.clone()) {
        Ok(addr) => eprintln!("glyd: Ollama's API is also at {}://{addr}", if server::tls::current().is_some() { "https" } else { "http" }),
        Err(e) => eprintln!("glyd: --ollama-port {port}: {}: Ollama's API stays at the server's own port", e.msg),
    }
}

/// `--grpc-port PORT`: the gRPC services a router speaks to its engines (src/server/grpc.rs), on a port of their own beside the HTTP API's, under the same address, key and
/// certificate. A port that cannot be had is a refusal: the router it was given for would find nothing there.
#[cfg(not(target_arch = "wasm32"))]
fn listen_grpc(a: &Args, host: &str, name: &str, window: usize, local_only: bool, tx: &mpsc::Sender<Job>) -> Done<()> {
    let Some(p) = a.flag("grpc-port") else { return Ok(()) };
    let fix = "Give a free port of its own, as --grpc-port 50051";
    let port = p.parse::<u16>().ok().filter(|&p| p > 0).ok_or_else(|| Refusal::new(format!("--grpc-port {p}: not a port"), fix))?;
    let at = server::grpc::listen(&format!("{host}:{port}"), name, window, api_key(a), local_only, tx.clone())
        .map_err(|e| Refusal::new(format!("--grpc-port {port}: {}", e.msg), fix))?;
    let tls = if server::tls::current().is_some() { " (TLS)" } else { "" };
    eprintln!("glyd: the gRPC services for routers are at {at}{tls}: vllm.Inference, vllm.Control, vllm.grpc.engine.VllmEngine and grpc.health.v1.Health");
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn listen_grpc(_a: &Args, _host: &str, _name: &str, _window: usize, _local_only: bool, _tx: &mpsc::Sender<Job>) -> Done<()> {
    Ok(())
}

/// The cache's events published where `--kv-events-zmq` and `--kv-events-replay` say, before the server listens: a router that asks it where they are (gRPC's
/// `GetKvEventSources`) is told from its first answer on.
#[cfg(not(target_arch = "wasm32"))]
fn publish_cache(ui: &RefCell<Ui>, a: &Args, topic: &str) -> Done<()> {
    use crate::kv_events::Published;
    let Some(endpoint) = a.flag("kv-events-zmq") else { return Ok(()) };
    let rt = crate::runtime::context::Context::current();
    let at = crate::kv_zmq::publish(rt.clone(), endpoint, topic.to_string()).map_err(|why| {
        Refusal::new(format!("--kv-events-zmq {endpoint}: {why}"), "Set GLYD_ENGINE_KV_EVENTS=1 and give a free endpoint: --kv-events-zmq tcp://*:5557")
    })?;
    ui.borrow_mut().line(&format!("The cache's events are published at tcp://{at} (ZeroMQ PUB, vLLM's KV event batches), topic {topic}."));
    // (and the socket a router that starts late, or missed some, asks for them again)
    let again = match a.flag("kv-events-replay") {
        None => None,
        Some(endpoint) => {
            let at = crate::kv_zmq::serve_replays(rt.clone(), endpoint, topic.to_string()).map_err(|why| {
                Refusal::new(
                    format!("--kv-events-replay {endpoint}: {why}"),
                    "Give a free endpoint of its own beside --kv-events-zmq's: --kv-events-replay tcp://*:5558",
                )
            })?;
            ui.borrow_mut().line(&format!("They are sent again to a router that asks at tcp://{at} (ZeroMQ ROUTER, vLLM's replay socket)."));
            Some(at)
        }
    };
    let _ = rt.kv_published.set(Published { endpoint: Published::endpoint_of(at), topic: topic.to_string(), replay: again.map(Published::endpoint_of) });
    let open: Vec<String> = [Some(at), again].into_iter().flatten().filter(|at| !at.ip().is_loopback()).map(|at| format!("tcp://{at}")).collect();
    if !open.is_empty() {
        ui.borrow_mut().line(&format!(
            "Note: no authentication on {} (ZeroMQ's, as vLLM's): whoever reaches it reads the tokens of every prompt in the cache. Keep it on \
             a network only the router is on.",
            open.join(" and ")
        ));
    }
    Ok(())
}

/// (no sockets in the WebAssembly build, which has no server of this kind)
#[cfg(target_arch = "wasm32")]
fn publish_cache(_ui: &RefCell<Ui>, _a: &Args, _topic: &str) -> Done<()> {
    Ok(())
}

/// The line that says a server is up: where it answers, and what to ask of it. A model that writes text has a chat page; an embedding model (`embedding`:
/// Some(false)) and a reranker (Some(true)) write none, and say the route to ask for their vectors or scores instead (a chat request to a reranker is refused).
/// `glyd service` reads the port from the start of it (`NAME is served at http://127.0.0.1:PORT:`).
fn served_line(name: &str, addr: &str, embedding: Option<bool>) -> String {
    let scheme = if server::tls::current().is_some() { "https" } else { "http" };
    format!("{name} is served at {scheme}://{addr}: {}. Ctrl-C stops it.", served_what(embedding))
}

/// What a server answers with, as the line that says it is up names it (`served_line`).
fn served_what(embedding: Option<bool>) -> &'static str {
    match embedding {
        None => "the chat page at /, the API at /v1 (OpenAI-compatible)",
        Some(false) => "the API at /v1 (OpenAI-compatible: POST /v1/embeddings; it writes no text, so no chat page)",
        Some(true) => "the API at /v1 (POST /v1/rerank, /v1/score; it writes no text, so no chat page)",
    }
}

/// The line that says a server is up on a Unix socket: HTTP over it, as a client that speaks a socket asks (`curl --unix-socket PATH http://localhost/v1/models`).
#[cfg(unix)]
fn served_line_unix(name: &str, path: &Path, embedding: Option<bool>) -> String {
    format!(
        "{name} is served on the Unix socket {} (HTTP over it, for this account's programs only; curl --unix-socket {} http://localhost/v1/models): {}. Ctrl-C stops it.",
        path.display(),
        path.display(),
        served_what(embedding)
    )
}

#[cfg(not(unix))]
fn served_line_unix(_name: &str, _path: &Path, _embedding: Option<bool>) -> String {
    String::new()
}

/// What the address and the key leave open, said where the server starts: an address that is not this computer's own opens the model to the network, and the origins the user let in are named.
fn access_notes(ui: &RefCell<Ui>, a: &Args) {
    let key = api_key(a).is_some();
    // (a server on a Unix socket listens on no address: --host is not used)
    if let Some(h) = a.flag("host").filter(|h| !server::is_loopback_addr(h) && uds_of(a).is_none()) {
        ui.borrow_mut().note(&format!(
            "listening on {h}: anyone who can reach this computer's network address can send the model prompts{} {} The chat page, /health and /stats stay open without a key.",
            if server::tls::current().is_some() {
                ", over TLS (--tls-cert)."
            } else {
                ", and the traffic is plain HTTP, not encrypted (serve TLS with --tls-cert and --tls-key, or use a VPN or an SSH tunnel)."
            },
            if key { "The API key guards /v1 only." } else { "There is NO API key (--insecure-no-auth): set one with  GLYD_API_KEY=KEY glyd serve ...  (the key goes in the environment, not on the command line, where ps and a log show it)." }
        ));
    }
    if let Some(o) = a.flag("allowed-origins").filter(|o| !o.is_empty()) {
        ui.borrow_mut().note(&format!("scripts of these web pages may call the API: {o}"));
    }
    if a.has("api-key") {
        ui.borrow_mut().note("the API key is on this program's command line, which ps shows: next time set GLYD_API_KEY=KEY in the environment (glyd run and glyd serve move a key given as --api-key there before they start the engine).");
    }
}

/// The level `given` (MODEL as typed) asks for: its tag's, --lossy's (kestrel), a pre-packed repo's own (glyd/NAME-linnet), penguin for `:penguin`; None where it names none.
fn requested(given: &str, lossy: bool) -> Option<&'static str> {
    level(given, lossy).ok().and_then(|(rest, l)| l.map(level_name).or_else(|| (rest != given).then_some("penguin")))
}

/// The NVIDIA driver's version (595.91.07) where the system says it (/proc/driver/nvidia/version, Linux).
pub(crate) fn driver_version() -> Option<String> {
    nv_version(&std::fs::read_to_string("/proc/driver/nvidia/version").ok()?)
}

/// The version in /proc/driver/nvidia/version's first line (`NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.91.07  Release Build ...`): its first word of numbers and dots.
fn nv_version(text: &str) -> Option<String> {
    let line = text.lines().next()?;
    line.split_whitespace().find(|w| w.contains('.') && w.split('.').all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))).map(str::to_string)
}

/// What /v1/glyd/info says of the model served and the GPU (server::Info's `about`): the name it is served as; the repo and revision where the Hub's cache holds the directory (`models--ORG--NAME/snapshots/REV`);
/// the model it was made from and the Glyd that made it (glyd.json); each file's size and SHA-256 (a large one's the cache's blob name, which the download checked; one of up to 64 MiB read now; else null); the level
/// asked for and the one that runs; the precision of the weights, the activations, the sums, the keys and values and the states; and the GPU.
#[allow(clippy::too_many_arguments)]
/// The Hub repo whose snapshot in the Hub's cache `dir` is (`models--ORG--NAME/snapshots/REV`: `ORG/NAME`), else None.
fn snapshot_repo(dir: &Path) -> Option<String> {
    dir.parent()
        .filter(|p| p.file_name().is_some_and(|n| n == "snapshots"))
        .and_then(Path::parent)
        .and_then(|p| p.file_name()?.to_str()?.strip_prefix("models--").map(|r| r.replacen("--", "/", 1)))
}

/// A directory of a model as a line a user reads names it: the Hub repo whose snapshot it is (`snapshot_repo`), else its path with `~` for the home
/// folder (`os::tilde`): never a path under the home folder.
fn dir_said(dir: &Path) -> String {
    snapshot_repo(dir).unwrap_or_else(|| crate::os::tilde(dir))
}

/// The name a model is served by: where `name` is a folder of the cache that stands for a model given as a GGUF or a quantized checkpoint
/// (`plan::note_folder`), the name it was given (`REPO-GGUF:Q4_K_M`, `ORG/NAME-GPTQ`), never that folder, a path under the home directory: in every
/// answer, the start line and what /v1/glyd/info says (`info`). Else `name`. Ollama's names are made from the folder still (`server::ollama`).
fn served_as_given(name: String, info: &mut Option<server::Info>) -> String {
    let Some(given) = crate::plan::given_for(&name) else { return name };
    if let Some(i) = info {
        named_as_given(&mut i.about, &name, &given);
    }
    given
}

/// `about` of a model served from `folder`, a folder of the cache that stands for the model given as `given` (a GGUF's, a quantized checkpoint's): its
/// `model.id`, and its `model.source.repo` where that is the folder (its level's tag aside), are `given`; and the same of its costs' `model`.
fn named_as_given(about: &mut [(&'static str, Value)], folder: &str, given: &str) {
    fn rename(model: &mut [(String, Value)], folder: &str, given: &str) {
        let path = levels::split_tag(folder).0;
        for (k, v) in model.iter_mut() {
            match (k.as_str(), v) {
                ("id", v) => *v = Value::from(given),
                ("source", Value::Object(source)) => {
                    for (k, v) in source.iter_mut() {
                        if k == "repo" && v.as_str().is_some_and(|r| r == path || r == folder) {
                            *v = Value::from(levels::split_tag(given).0);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    for (k, v) in about.iter_mut() {
        match (*k, v) {
            ("model", Value::Object(model)) => rename(model, folder, given),
            ("costs", Value::Object(costs)) => {
                if let Some((_, Value::Object(model))) = costs.iter_mut().find(|(k, _)| k == "model") {
                    rename(model, folder, given);
                }
            }
            _ => {}
        }
    }
}

fn about(
    served: &str,
    dir: &Path,
    asked: Option<&str>,
    level: &str,
    lossless: bool,
    weights: &str,
    held: Option<&crate::dev::Held>,
    gpu: Option<&Gpu>,
) -> Vec<(&'static str, Value)> {
    use crate::tools::obj;
    let (s, opt) = (|t: &str| Value::from(t), |t: Option<String>| t.map_or(Value::Null, Value::String));
    // (a directory made of a quantized GGUF file or a quantized checkpoint: no level of it is lossless, and the weights are said to be the file's)
    let source = crate::quantized::lossy_source(&dir.to_string_lossy()).or_else(|| crate::quantized::lossy_source(served));
    let lossless = lossless && source.is_none();
    let weights = &match &source {
        Some((q, kind)) => format!("{level} level: {}", crate::quantized::lossy_words(q, kind, crate::quantized::native_held(dir).is_some())),
        None => weights.to_string(),
    };
    // (a GGUF file in a converter's merged form: said too, with what was merged and where the release is)
    let merged = crate::gguf::merged_of(&dir.to_string_lossy()).or_else(|| crate::gguf::merged_of(served));
    let lossless = lossless && merged.is_none();
    let weights = &match &merged {
        Some(m) => format!("{weights}; {}", crate::gguf::merged_words(m)),
        None => weights.to_string(),
    };
    let of_kind = |k: &str| source.as_ref().filter(|(_, kind)| *kind == k).map(|(q, _)| q.clone());
    let manifest = std::fs::read_to_string(dir.join("glyd.json")).ok().and_then(|t| json::parse(&t).ok());
    let repo = snapshot_repo(dir);
    let revision = repo.as_ref().and(dir.file_name().and_then(|n| n.to_str()).map(str::to_string));
    let mut paths: Vec<PathBuf> =
        std::fs::read_dir(dir).map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_file()).collect()).unwrap_or_default();
    // (a directory that stands for an MLX checkpoint read as stored: the checkpoint's own weight files are what is served)
    paths.extend(crate::quantized::native_files(dir));
    paths.sort();
    let files = paths.iter().map(|p| {
        // (a weight file streamed: its header alone is here, and the whole file's checksum is nobody's to say)
        let away = glyd_gpu::safetensors::away(p);
        let bytes = away.as_ref().map_or_else(|| p.metadata().map_or(0, |m| m.len()), |x| x.size);
        let blob = std::fs::read_link(p)
            .ok()
            .and_then(|t| t.file_name()?.to_str().map(str::to_string))
            .filter(|b| b.len() == 64 && b.bytes().all(|c| c.is_ascii_hexdigit()));
        let sha256 = blob.or_else(|| (away.is_none() && bytes <= 64 << 20).then(|| hub::sha256_of(p).ok()).flatten());
        obj(vec![
            ("name", Value::String(p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())),
            ("bytes", Value::from(bytes)),
            ("sha256", opt(sha256)),
        ])
    });
    let made_by = manifest.as_ref().and_then(|m| m.get("glyd")).and_then(Value::as_str).map(|v| format!("glyd {v}"));
    // (a model no builder takes, recognised from its files (`runtime::generic`): said so, and no level of it is called lossless)
    let recognised = ModelConfig::load(dir).is_ok_and(|c| c.recognised());
    let lossless = lossless && !recognised;
    vec![
        (
            "model",
            obj(vec![
                ("id", s(served)),
                ("repo", opt(repo)),
                ("revision", opt(revision)),
                ("source", manifest.as_ref().and_then(|m| m.get("source")).cloned().unwrap_or(Value::Null)),
                ("made_by", opt(made_by)),
                ("gguf_quantized", opt(of_kind("GGUF file"))),
                ("checkpoint_quantized", opt(of_kind("checkpoint"))),
                ("recognised_from_files", Value::Bool(recognised)),
                ("note", if recognised { s(crate::runtime::generic::LABEL) } else { Value::Null }),
                ("files", Value::Array(files.collect())),
            ]),
        ),
        ("level", obj(vec![("requested", asked.map_or(Value::Null, s)), ("effective", s(level)), ("lossless", Value::Bool(lossless))])),
        (
            "precision",
            obj(vec![
                ("weights", s(weights)),
                // (the CPU backend's: the reference's arithmetic, f32 values and f64 sums)
                ("activations", s(if gpu.is_some() { "bf16" } else { "f32" })),
                ("sums", s(if gpu.is_some() { "fp32" } else { "fp64" })),
                ("kv", held.map_or(Value::Null, |h| s(h.kv_type))),
                ("state", held.map_or(Value::Null, |h| s(h.state_type))),
            ]),
        ),
        (
            "device",
            match gpu {
                Some(gpu) => obj(vec![
                    ("ordinal", Value::from(gpu.ordinal.max(0) as u64)),
                    ("name", s(&gpu.name)),
                    ("compute_capability", s(&format!("{}.{}", gpu.cc.0, gpu.cc.1))),
                    ("cuda", s(&format!("{}.{}", gpu.driver / 1000, gpu.driver % 1000 / 10))),
                    ("driver", opt(driver_version())),
                ]),
                // (the CPU backend, src/runtime/cpu.rs: the computer's cores)
                None => obj(vec![
                    ("kind", s("cpu")),
                    ("name", s("the CPU backend")),
                    ("arch", s(std::env::consts::ARCH)),
                    ("threads", Value::from(std::thread::available_parallelism().map_or(1, |n| n.get()) as u64)),
                ]),
            },
        ),
    ]
}

/// `about`'s device where the model runs on the Metal backend: the Apple GPU called `name`, in place of the CPU backend's cores (its arithmetic is f32, as `about` says without
/// an NVIDIA GPU; its sums are too).
fn on_metal(about: &mut [(&'static str, Value)], name: &str) {
    use crate::tools::obj;
    let text = |t: &str| Value::from(t);
    for (key, value) in about {
        match (*key, value) {
            ("device", device) => *device = obj(vec![("kind", text("metal")), ("name", text(name)), ("arch", text(std::env::consts::ARCH))]),
            ("precision", Value::Object(fields)) => {
                fields.iter_mut().filter(|(k, _)| *k == "sums").for_each(|(_, v)| *v = text("fp32"));
            }
            _ => (),
        }
    }
}

/// MODEL's level (its tag, or --lossy), before anything reads the model; the args are given back with the model without its tag. A glyd-v7 directory is a lossy level's packs: it runs at its own level, or the one asked if that is the same.
fn tagged(a: &Args) -> Done<(Args, Option<Layout>, Asked)> {
    // (this computer's margin for the system, for every plan and load of the command: `--host-margin`, else by its memory in all)
    crate::plan::margin_init(a)?;
    // (exact replies, for every model this command loads: `--exact-replies`, said before a load, which sizes its workspace by it)
    crate::dynamic::set_exact(a.has("exact-replies"));
    let (model, layout) = level(a.pos.get(1).map_or("", String::as_str), a.has("lossy")).map(|(m, l)| (m.to_string(), l))?;
    let (layout, asked) = load_level(a, &model, layout)?;
    table_check(&model, layout)?;
    let mut a = a.clone();
    if let Some(m) = a.pos.get_mut(1) {
        *m = model;
    }
    Ok((a, layout, asked))
}

/// How the level a load goes on at was come by: named by the user (a tag, `:penguin` too, or `--lossy`), which is then that level or a refusal and never
/// another; or chosen for this machine where none was named (`load_level`: the planner's, else the family's default), with what the planner said of each
/// level above the one it chose (`LEVEL: why it does not load`), for the line that says which level was chosen and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Asked {
    Named,
    Chosen(Vec<String>),
}

/// The family and the level against the table `fit` reads (src/support.rs), which `run`, `serve`, `preflight` and `fetch` all check first; a glyd-v7 directory or a
/// pre-packed repo is at its own level, and a config not to be had now is the paths' own to say.
fn table_check(model: &str, layout: Option<Layout>) -> Done<()> {
    if v7_layout(model)?.is_none() && levels::repo_level(model).is_none() {
        if let Ok(text) = config_text(model) {
            crate::support::check_in(&*model_config_of(&text, &short_name(model))?, model, &short_name(model), layout.map_or("penguin", level_name))?;
        }
    }
    Ok(())
}

/// What a command does with the degrade steps the ladder asks about (src/plan.rs `ladder`): take them (`--yes`, or `GLYD_DEGRADE=yes`), ask (a terminal, `run` alone;
/// the default), or refuse (`GLYD_DEGRADE=no`, or no one to ask: `serve`, the service, a run with no terminal). `GLYD_DEGRADE=experts` is `glyd code`'s word to the
/// servers it starts: the steps it takes with no question (`plan::taken_for_an_agent`), as the plan is when the model loads, and no other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Degrade {
    Take,
    Experts,
    Ask,
    Refuse,
}

/// The value of `GLYD_DEGRADE` that is `Degrade::Experts`.
pub(crate) const EXPERTS: &str = "experts";

/// `yes`: the flag `--yes`; `config`: GLYD_DEGRADE's value (`yes`, `ask`, `no`, `experts`); `can_ask`: this command may stop for an answer and has a terminal for it.
pub(crate) fn degrade_decision(yes: bool, config: Option<&str>, can_ask: bool) -> Degrade {
    match (yes, config.map(str::to_ascii_lowercase).as_deref()) {
        (true, _) | (_, Some("yes" | "y" | "true" | "1")) => Degrade::Take,
        (_, Some("no" | "n" | "false" | "0" | "refuse")) => Degrade::Refuse,
        (_, Some(EXPERTS)) => Degrade::Experts,
        _ if can_ask => Degrade::Ask,
        _ => Degrade::Refuse,
    }
}

/// How a load that was refused for want of a yes says it (`degrade_gate`): what a program that started the server knows it by.
pub(crate) const NEED_YOUR_WORD: &str = "the steps above, which need your word";

/// Before the model is loaded: the ladder from the level asked for (src/plan.rs), said in the first lines where a step is taken, and the steps the user must agree to
/// asked about (a step over a third of the speed, experts in the computer's memory that are copied in, or, where no level was named, a lower level): taken
/// with `--yes`, asked in `run` at a terminal, else refused with the steps named. A level that was named (`how`) is never changed for another: where it
/// does not load and a lower one does, the gate refuses in the level's own words and names the lower one, whatever `--yes` says (the same
/// status `run` gave before the ladder, so a program that started the engine can run the model another way). `interactive`: `run`, which may ask.
/// Returns the arguments and level the load goes on with: the lower level a step took, else those it was given.
pub(crate) fn degrade_gate(a: &Args, model: &str, layout: Option<Layout>, how: &Asked, interactive: bool, ui: &RefCell<Ui>) -> Done<(Args, Option<Layout>)> {
    gate_by(std::env::var("GLYD_DEGRADE").ok().as_deref(), a, model, layout, how, interactive, ui)
}

/// `degrade_gate`, by the value `word` of GLYD_DEGRADE.
fn gate_by(
    word: Option<&str>,
    a: &Args,
    model: &str,
    layout: Option<Layout>,
    how: &Asked,
    interactive: bool,
    ui: &RefCell<Ui>,
) -> Done<(Args, Option<Layout>)> {
    let same = || Ok((a.clone(), layout));
    // (the CPU backend, asked for: its one level is no GPU's ladder; `load_cpu` plans it in the computer's memory)
    if crate::plan::device_asked(a)?.is_some_and(crate::plan::RunsOn::in_host) {
        return same();
    }
    // (a glyd-v7 directory or a pre-packed repo is at its own level; a model whose config is not to be had is the paths' own to say)
    if v7_layout(model)?.is_some() || levels::repo_level(model).is_some() {
        return same();
    }
    let Ok(c) = model_config(model) else { return same() };
    let name = said_name(model);
    let Ok(family) = crate::support::family_in(&c, &name) else { return same() };
    let row = crate::support::row(family);
    // (the machine the planner that picks an untagged run's level plans for: --machine's preset, else this one)
    let machine = a.flag("machine").and_then(crate::plan::Machine::preset).unwrap_or_else(crate::plan::Machine::probe);
    let _margin = crate::plan::MarginFor::machine(&machine, a)?;
    // (the shape `fit` prices the steps on: the model's tensors where their headers can be had, so the run asks where fit says it will)
    let Ok(sh) = crate::plan::shape_of(model, &c) else { return same() };
    let asked = layout.map_or("penguin", level_name);
    if !row.levels_now(model).contains(&asked) {
        return same();
    }
    let users = if a.pos.first().is_some_and(|c| c == "serve") { users_of(a).unwrap_or(1) } else { 1 };
    let Some((main, target, devs, reach)) = crate::plan::sizing_inputs(a, &machine, true) else { return same() };
    // (the context wanted: `--context`, or `--ctx`, its other name)
    let want = a.flag("context").or(a.flag("ctx")).and_then(|c| c.parse().ok()).unwrap_or_else(|| row.default_ctx.unwrap_or(LOSSY_CTX).min(sh.max_ctx));
    let size = |l: &'static str, ctx: usize| {
        let q = if ctx == want { a.clone() } else { a.with(&["context", "ctx"], ctx.to_string()) };
        size(&q, model, &c, l, &devs, &target, &*reach, users)
    };
    let named = *how == Asked::Named;
    // (no level named and a lossy one chosen for this machine: which, that it is lossy, and why. The level is taken without a question, here and where no
    // one can be asked, so this line is what says the weights are not the release's)
    // (MODEL as a user types it with a level: the name a GGUF's or a quantized checkpoint's folder was given by, never the folder)
    let typed = crate::plan::typed_name(model);
    if let Asked::Chosen(above) = how {
        if let Some(words) = crate::plan::unnamed_words(&name, &typed, asked, above) {
            ui.borrow_mut().line(&words);
        }
    }
    let ladder = crate::plan::ladder(&sh, &machine, row, model, asked, named, want, &size);
    // (a named level that does not load where a lower one does: refused in the level's own words, the lower one named, with --yes or without)
    if let (None, Some((lower, ctx)), Some(r)) = (&ladder.plan, ladder.lower, &ladder.refusal) {
        return Err(Refusal::unsupported(
            r.what.clone(),
            format!("{}. It loads at the {lower} level ({ctx} tokens of context): glyd run {typed}:{lower}", crate::plan::NAMED_HOLDS),
        ));
    }
    if ladder.is_as_asked() || ladder.plan.is_none() || ladder.steps.is_empty() {
        return same();
    }
    ui.borrow_mut().line(ladder.report().trim_end());
    // (the load goes on at the context the ladder found: a shorter one is a step it takes)
    let at = ladder.plan.as_ref().map_or(want, |p| p.context);
    // (not one that the draft head left, which nobody named: named, it would be the user's own, and the loader's plan, the same as this one, would not say what the head took)
    let heads = ladder.plan.as_ref().and_then(|p| p.head.held()).is_some_and(|h| h.instead_of.is_some());
    let args = if at < want && !heads { a.with(&["context", "ctx"], at.to_string()) } else { a.clone() };
    if !ladder.needs_confirmation() {
        return Ok((args, layout));
    }
    let chosen = ladder.plan.as_ref().map(|p| p.level).unwrap_or(asked);
    let can_ask = interactive && std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
    let ask = || {
        ui.borrow_mut().say_kept();
        eprint!("Take these steps? [y/N] ");
        let mut answer = String::new();
        let _ = std::io::stdin().read_line(&mut answer);
        matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes")
    };
    let take = match degrade_decision(a.has("yes"), word, can_ask) {
        Degrade::Take => true,
        // (this plan, not the one that `glyd code` made before: another program may have taken memory since)
        Degrade::Experts => {
            let pace = ladder.plan.as_ref().and_then(|p| crate::plan::pace_of(p, &sh, &machine, main, model, !a.has("machine")));
            ladder.for_an_agent(pace) || can_ask && ask()
        }
        Degrade::Ask => ask(),
        Degrade::Refuse => false,
    };
    if !take {
        return Err(Refusal::unsupported(
            if chosen == asked {
                format!("{name} loads at the {asked} level on this machine only with {NEED_YOUR_WORD}")
            } else {
                format!("{name} does not load at the {asked} level on this machine; it loads at {chosen} with {NEED_YOUR_WORD}")
            },
            if chosen == asked {
                "Take them: add --yes (or set GLYD_DEGRADE=yes)".to_string()
            } else {
                format!("Take them: add --yes (or set GLYD_DEGRADE=yes); or name the level yourself: glyd run {typed}:{chosen}")
            },
        ));
    }
    let layout = if chosen == asked { layout } else { levels::layout_of(chosen).map(|l| layout_for(model, l)) };
    Ok((args, layout))
}

/// The operator's sampling defaults over the model's own (generation_config.json's): what a request that names none is sampled with. `--temperature X` (`--temp`
/// is the same), `--top-p X`, `--top-k N`, `--min-p X`, `--repetition-penalty X`, `--presence-penalty X` and `--frequency-penalty X`; a value that is not a number is a refusal.
pub fn sampling_defaults(a: &Args, d: &mut Params) -> Done<()> {
    let number = |names: &[&str]| -> Done<Option<f32>> {
        let Some((name, t)) = names.iter().find_map(|n| a.flag(n).map(|t| (*n, t))) else { return Ok(None) };
        t.parse::<f32>().ok().filter(|x| x.is_finite()).map(Some).ok_or_else(|| Refusal::new(format!("--{name} {t}: not a number"), ""))
    };
    if let Some(x) = number(&["temperature", "temp"])? {
        d.temperature = x;
    }
    if let Some(x) = number(&["top-p"])? {
        d.top_p = x;
    }
    if let Some(x) = number(&["top-k"])? {
        d.top_k = x.max(0.0) as usize;
    }
    if let Some(x) = number(&["min-p"])? {
        d.min_p = x;
    }
    if let Some(x) = number(&["repetition-penalty"])? {
        d.repetition_penalty = x;
    }
    if let Some(x) = number(&["presence-penalty"])? {
        d.presence_penalty = x;
    }
    if let Some(x) = number(&["frequency-penalty"])? {
        d.frequency_penalty = x;
    }
    // (llama.cpp's two names too: `--samplers` and the word of letters' `--sampling-seq`, `--sampler-seq`; each takes names, letters or a preset here)
    if let Some(s) = ["samplers", "sampling-seq", "sampler-seq"].iter().find_map(|n| a.flag(n)) {
        d.order = crate::sampler::order_of(s).map_err(|e| {
            Refusal::new(
                format!("--{e}"),
                "Give the samplers' names in the order they are to run (--samplers top_k,temperature,top_p,min_p), llama.cpp's letters (kypmxt) or a preset (glyd, llama.cpp)",
            )
        })?;
    }
    Ok(())
}

/// The operator's chat template file (`--chat-template FILE`; `--chat-template-file` is llama.cpp's name for the same).
pub(crate) fn template_file(a: &Args) -> Option<&Path> {
    a.flag("chat-template").or(a.flag("chat-template-file")).filter(|p| !p.is_empty()).map(Path::new)
}

/// A flag whose value is a JSON object (`--chat-template-kwargs '{"enable_thinking": false}'`): its keys and values in their order; None where the flag is not given.
fn json_object(a: &Args, names: &[&str]) -> Done<Option<Vec<(String, Value)>>> {
    let Some((name, text)) = names.iter().find_map(|n| a.flag(n).map(|t| (*n, t))) else { return Ok(None) };
    match json::parse(text) {
        Ok(Value::Object(o)) => Ok(Some(o)),
        Ok(_) => Err(Refusal::new(format!("--{name} {text}: not a JSON object"), format!("Give one, as --{name} '{{\"enable_thinking\": false}}'"))),
        Err(e) => Err(Refusal::new(format!("--{name} {text}: not JSON ({e})"), format!("Give a JSON object, as --{name} '{{\"enable_thinking\": false}}'"))),
    }
}

/// What the operator set for the chat template of every request (`server::Operator`): the default template arguments (`--chat-template-kwargs JSON`, llama.cpp's name;
/// `--default-chat-template-kwargs`, vLLM's, is the same), thinking off by default (`--no-think`: `enable_thinking` false among them) and the table from a request's
/// `reasoning_effort` to an effort or to template arguments (`--reasoning-effort-map JSON`). A value that is not what the flag takes is a refusal, before the model loads.
pub fn operator_of(a: &Args) -> Done<server::Operator> {
    let mut op = server::Operator {
        template_kwargs: json_object(a, &["chat-template-kwargs", "default-chat-template-kwargs"])?.unwrap_or_default(),
        ..Default::default()
    };
    if a.has("no-think") {
        op.template_kwargs.retain(|(k, _)| k != "enable_thinking");
        op.template_kwargs.push(("enable_thinking".to_string(), Value::Bool(false)));
    }
    op.effort_map = json_object(a, &["reasoning-effort-map"])?.unwrap_or_default();
    for (effort, to) in &op.effort_map {
        let fix = "Each key is an effort a request may name, each value an effort or an object of template arguments: --reasoning-effort-map '{\"xhigh\": \"high\", \"low\": {\"enable_thinking\": false}}'";
        if !server::EFFORTS.contains(&effort.as_str()) {
            return Err(Refusal::new(format!("--reasoning-effort-map: {effort} is not a reasoning effort ({})", server::EFFORTS.join(", ")), fix));
        }
        if !matches!(to, Value::String(_) | Value::Object(_)) {
            return Err(Refusal::new(format!("--reasoning-effort-map: the value of {effort} is neither an effort nor an object of template arguments"), fix));
        }
    }
    // (llama.cpp's flag and its values: -1 no bound, 0 no thinking, N the most tokens of thinking)
    if let Some(b) = a.flag("reasoning-budget") {
        op.reasoning_budget = match b.parse::<i64>() {
            Ok(-1) => None,
            Ok(n) if n >= 0 => Some(n as usize),
            _ => {
                return Err(Refusal::new(
                    format!("--reasoning-budget {b}: not a number of tokens"),
                    "Give the most tokens a reply's thinking may be: 0 for no thinking, -1 for no bound",
                ))
            }
        };
    }
    if let Some(l) = a.flag("tool-strict") {
        op.tool_strict = server::Strict::of(l).ok_or_else(|| {
            let fix = "Give how strictly tool calls are held to their tools' schemas: off, forced (the calls tool_choice forces), function (every call's envelope too) or all";
            match server::Strict::not_vllm(l) {
                Some(why) => Refusal::new(format!("--tool-strict {l}: {why} (docs/serve-api.md, the strict level)"), fix),
                None => Refusal::new(format!("--tool-strict {l}: not a strict level ({})", server::Strict::NAMES.join(", ")), fix),
            }
        })?;
    }
    // (llama.cpp's: what is put in before the closing mark where a budget ends the thinking)
    op.budget_message = a.flag("reasoning-budget-message").filter(|m| !m.is_empty()).map(str::to_string);
    // (vLLM's streaming flags: the tokens a delta carries where a request does not say, the usage in every stream, the seconds of silence before a comment)
    if let Some(t) = a.flag("stream-interval") {
        op.stream_interval = Some(t.trim().parse::<usize>().ok().filter(|&n| n >= 1).ok_or_else(|| {
            Refusal::new(format!("--stream-interval {t}: not a number of tokens"), "Give the tokens a streamed delta carries, 1 or more (1 by default)")
        })?);
    }
    op.force_usage = a.has("enable-force-include-usage");
    if let Some(t) = a.flag("sse-keep-alive-interval") {
        op.keep_alive = Some(t.trim().parse::<u64>().map_err(|_| {
            Refusal::new(
                format!("--sse-keep-alive-interval {t}: not a number of seconds"),
                "Give the seconds of a stream's silence before a comment, or 0 for none (1 by default)",
            )
        })?);
    }
    if a.has("fingerprint-mode") || a.has("fingerprint-value") {
        op.fingerprint = server::Fingerprint::of(a.flag("fingerprint-mode").unwrap_or("full"), a.flag("fingerprint-value"))
            .map_err(|e| Refusal::new(e, "--fingerprint-mode full, hash, none, or custom with --fingerprint-value TEXT"))?;
    }
    Ok(op)
}

/// What a server is told for its chat template, checked before the GPU is looked at and the model is read: the operator's template file parses and renders (a file
/// that does not stops the start with its line named), and the default arguments and the effort table are what their flags take.
pub(crate) fn template_check(a: &Args) -> Done<()> {
    if let Some(f) = template_file(a) {
        Chat::from_file(f, None).map_err(|e| Refusal::new(e.msg, "Fix the template, or leave the flag out to serve the model's own"))?;
    }
    sampling_defaults(a, &mut Params::default())?;
    max_logprobs_of(a)?;
    admission_of(a)?;
    responses_of(a)?;
    knobs_of(a)?;
    watchdog_of(a)?;
    #[cfg(not(target_arch = "wasm32"))]
    kv_events_check(a, crate::runtime::context::Context::current().kv_events.is_some())?;
    operator_of(a).map(|_| ())
}

/// The sockets of the cache's events (`--kv-events-zmq`, `--kv-events-replay`): each an endpoint, the second only beside the first, and the events `on`. Anything
/// else is a refusal, before the model loads.
#[cfg(not(target_arch = "wasm32"))]
fn kv_events_check(a: &Args, on: bool) -> Done<()> {
    let both = "--kv-events-zmq tcp://*:5557 --kv-events-replay tcp://*:5558";
    if a.has("kv-events-replay") && !a.has("kv-events-zmq") {
        return Err(Refusal::new(
            "--kv-events-replay sends again what --kv-events-zmq publishes, which is not given".to_string(),
            format!("Give both: {both}"),
        ));
    }
    for name in ["kv-events-zmq", "kv-events-replay"] {
        let Some(endpoint) = a.flag(name) else { continue };
        crate::kv_zmq::bind_address(endpoint).map_err(|why| Refusal::new(format!("--{name} {why}"), format!("Give an endpoint for each socket: {both}")))?;
        if !on {
            return Err(Refusal::new(format!("--{name}: {}", crate::kv_zmq::NOT_ON), "Set GLYD_ENGINE_KV_EVENTS=1 in the server's environment"));
        }
    }
    Ok(())
}

/// The operator's bound of the step watchdog (`--watchdog-timeout SECS`, SGLang's flag; 0: off), None where not given (the bound is then sized from the plan's
/// step: `server::watchdog::bound_of`). A value that is not a number of seconds is a refusal, before the model loads.
pub(crate) fn watchdog_of(a: &Args) -> Done<Option<std::time::Duration>> {
    let Some(t) = a.flag("watchdog-timeout") else { return Ok(None) };
    t.trim().parse::<u64>().map(|n| Some(std::time::Duration::from_secs(n))).map_err(|_| {
        Refusal::new(
            format!("--watchdog-timeout {t}: not a number of seconds"),
            "Give the seconds a step may run before the server ends (0: the watchdog off), or leave the flag out for 300 (docs/serve-api.md)",
        )
    })
}

/// When the server sleeps by itself, and at which level (`server::sleep`): `--sleep-idle-seconds N` (llama.cpp's flag: after N seconds with nothing to run;
/// -1, or not given: never) and `--sleep-level 1|2` (2, the weights off the GPU with the KV cache, unless it is given or the server keeps them:
/// `weights_stay`). A value of another kind, or level 2 of a server that keeps its weights, is a refusal, before the model loads.
pub(crate) fn sleep_of(a: &Args) -> Done<Option<(std::time::Duration, u8)>> {
    use crate::server::sleep::{CACHE, WEIGHTS};
    let stay = weights_stay(a);
    let level = match (a.flag("sleep-level").map(str::trim), &stay) {
        (Some("1"), _) => CACHE,
        (Some("2"), None) => WEIGHTS,
        (Some("2"), Some(why)) => {
            return Err(Refusal::new(format!("--sleep-level 2: this server keeps its weights on the GPU ({why})"), "Give 1: its KV cache leaves the GPU"))
        }
        (Some(l), _) => {
            return Err(Refusal::new(
                format!("--sleep-level {l}: not a level of sleep"),
                "Give 1 (the KV cache leaves the GPU) or 2 (the weights with it) (docs/serve-api.md, Sleep)",
            ))
        }
        (None, None) => WEIGHTS,
        (None, Some(_)) => CACHE,
    };
    match a.flag("sleep-idle-seconds").map(str::trim) {
        None | Some("-1") => Ok(None),
        Some(t) => match t.parse::<u64>() {
            Ok(n) if n > 0 => Ok(Some((std::time::Duration::from_secs(n), level))),
            _ => Err(Refusal::new(
                format!("--sleep-idle-seconds {t}: not a number of seconds"),
                "Give the seconds with no request after which the server gives its GPU memory back, or -1 for never (docs/serve-api.md, Sleep)",
            )),
        },
    }
}

/// Why a server started so does not take its weights off the GPU while it sleeps; None: it does.
fn weights_stay(a: &Args) -> Option<&'static str> {
    if a.has("lora-dir") {
        Some("--lora-dir: the adapters loaded while it runs are on it")
    } else if a.has("with") {
        Some("--with: two models share it")
    } else if a.has("keep-weights") {
        Some("--keep-weights: a process of their own holds them")
    } else if crate::dynamic::span::wanted(a) {
        Some("a group of machines: the others hold their part of them")
    } else {
        None
    }
}

/// What `--weights-dir` is refused with where new weights cannot be put in the place of the served ones: `why`.
fn no_new_weights(why: impl std::fmt::Display) -> Refusal {
    Refusal::unsupported(
        format!("--weights-dir: this server's weights are not replaced while it runs: {why}"),
        "Leave --weights-dir out, and start the server again for other weights (docs/serve-api.md, New weights while the server runs)",
    )
}

/// Why a server started so takes no new weights while it runs, by its flags; None: nothing of them stands in the way.
fn weights_fixed(a: &Args) -> Option<&'static str> {
    if a.has("lora") || a.has("lora-dir") {
        Some("LoRA adapters are served with them, trained on the ones it started with")
    } else if a.has("with") {
        Some("--with: two models share the GPU's memory")
    } else if a.has("keep-weights") {
        Some("--keep-weights: a process of their own holds them")
    } else if a.has("share-weights") {
        Some("--share-weights: other computers load them from here")
    } else if a.flag("load-mode").and_then(crate::load_mode::Mode::parse) == Some(crate::load_mode::Mode::Stream) {
        Some("--load-mode stream: they are not read from this disk")
    } else {
        None
    }
}

/// Why the model of `plan`, read from `dir` at `layout`, takes no new weights while it is served; None: it does.
fn plan_fixed(plan: &LoadPlan, dir: &Path, model: &str, layout: Layout) -> Option<&'static str> {
    let source = dir.to_string_lossy();
    let several = |s: &crate::plan::Spread| s.across || s.devices.iter().collect::<std::collections::BTreeSet<_>>().len() > 1;
    if crate::quantized::lossy_source(&source).or_else(|| crate::quantized::lossy_source(model)).is_some() {
        Some("they are a GGUF file's or a quantized checkpoint's")
    } else if layout == Layout::Hummingbird {
        Some("the hummingbird level's packs are made by a pass over the model")
    } else if plan.experts.is_some() || plan.spread.as_ref().is_some_and(|s| s.host_bytes > 0) {
        Some("some of its experts are in the computer's memory")
    } else if plan.spread.as_ref().is_some_and(|s| s.dense > 0) {
        Some("some of its layers are in the computer's memory")
    } else if plan.spread.as_ref().is_some_and(several) {
        Some("the model is on several GPUs")
    } else {
        None
    }
}

/// The operator's settings of the scheduler (`sched::Knobs`): vLLM's `--max-num-active-seqs N`, `--long-prefill-token-threshold N` (0: none) and
/// `--prefill-schedule-interval N` (1: every round), and TensorRT-LLM's `--batch-wait-timeout-ms N` (0: none). Each off where it is not given; a value that is
/// not a number of its kind is a refusal, before the model loads.
pub(crate) fn knobs_of(a: &Args) -> Done<crate::sched::Knobs> {
    let num = |name: &str, least: u64, what: &str| -> Done<Option<u64>> {
        let Some(t) = a.flag(name) else { return Ok(None) };
        t.trim().parse::<u64>().ok().filter(|&n| n >= least).map(Some).ok_or_else(|| {
            Refusal::new(
                format!("--{name} {t}: not a number of {what}"),
                format!("Give {least} or more, or leave the flag out (docs/serve-api.md, The scheduler)"),
            )
        })
    };
    let ms = num("batch-wait-timeout-ms", 0, "milliseconds")?.filter(|&n| n > 0);
    Ok(crate::sched::Knobs {
        max_active: num("max-num-active-seqs", 1, "sequences")?.map(|n| n as usize),
        long_prefill: num("long-prefill-token-threshold", 0, "tokens")?.filter(|&n| n > 0).map(|n| n as usize),
        prefill_interval: num("prefill-schedule-interval", 1, "rounds")?.filter(|&n| n > 1),
        batch_wait: ms.map(std::time::Duration::from_millis),
        // (vLLM's two that go with the threshold: its adaptive floor, a fair share of the step's prompt tokens, and its bound of the long prompts in a step)
        fair_share: a.has("long-prefill-token-threshold-adaptive"),
        max_long: num("max-long-partial-prefills", 1, "prompts")?.map(|n| n as usize),
    })
}

/// What the operator bounds the requests by (`ops::Admission`): `--max-in-flight N` (8,192 where not given), TGI's `--max-concurrent-requests N` (429), SGLang's
/// `--max-queued-requests N`, vLLM's `--max-queued-tokens N` (its own name, `--max-num-queued-tokens`, too), and SGLang's waiting and running bounds as
/// `--waiting-timeout SECS` and `--running-timeout SECS` (0: none, as SGLang's -1); each of these but the first has no bound where it is not given. And
/// `--max-body-bytes N` (TGI's `--payload-limit` too; 16 MiB where not given). And vLLM's `--scheduling-policy fcfs|priority` (fcfs where not given): the order the
/// requests are served in. A value that is not a number of its kind, or a policy that is not one of the two, is a refusal, before the model loads.
pub(crate) fn admission_of(a: &Args) -> Done<crate::ops::Admission> {
    let mut b = crate::ops::Admission::default();
    let count = |names: &[&str], what: &str| -> Done<Option<u64>> {
        let Some((name, t)) = names.iter().find_map(|n| a.flag(n).map(|t| (*n, t))) else { return Ok(None) };
        match t.trim().parse::<u64>() {
            Ok(n) if n >= 1 => Ok(Some(n)),
            _ => Err(Refusal::new(
                format!("--{name} {t}: not a number of {what}"),
                format!("Give the most {what}, 1 or more, or leave the flag out for no bound"),
            )),
        }
    };
    let secs = |name: &str| -> Done<Option<std::time::Duration>> {
        let Some(t) = a.flag(name) else { return Ok(None) };
        match t.trim().parse::<u64>() {
            Ok(0) => Ok(None),
            Ok(n) => Ok(Some(std::time::Duration::from_secs(n))),
            Err(_) => Err(Refusal::new(format!("--{name} {t}: not a number of seconds"), "Give whole seconds, or 0 for no bound")),
        }
    };
    if let Some(n) = count(&["max-in-flight"], "requests in flight")? {
        b.max_in_flight = n as usize;
    }
    b.max_concurrent = count(&["max-concurrent-requests"], "concurrent requests")?.map(|n| n as usize);
    b.max_queued = count(&["max-queued-requests"], "requests waiting")?.map(|n| n as usize);
    b.max_queued_tokens = count(&["max-queued-tokens", "max-num-queued-tokens"], "prompt tokens waiting")?;
    b.waiting_timeout = secs("waiting-timeout")?;
    b.running_timeout = secs("running-timeout")?;
    if let Some(n) = count(&["max-client-batch-size"], "inputs of a request")? {
        b.max_inputs = usize::try_from(n).unwrap_or(usize::MAX);
    }
    if let Some(n) = count(&["max-client-batch-tokens"], "tokens of a request's inputs")? {
        b.max_input_tokens = usize::try_from(n).unwrap_or(usize::MAX);
    }
    if let Some(t) = a.flag("embed-batch-wait") {
        b.embed_wait = match t.trim().parse::<u64>() {
            Ok(ms) if ms <= 1000 => std::time::Duration::from_millis(ms),
            _ => {
                return Err(Refusal::new(
                    format!("--embed-batch-wait {t}: not a number of milliseconds up to 1000"),
                    "Give whole milliseconds, 0 to 1000 (0: a pass of what waits at once)",
                ))
            }
        };
    }
    if let Some(n) = count(&["max-client-answer-bytes"], "bytes of an embedding, rerank, score or classify answer")? {
        b.max_answer_bytes = usize::try_from(n).unwrap_or(usize::MAX);
    }
    write_rule(a)?;
    if let Some(n) = count(&["max-body-bytes", "payload-limit"], "bytes of a request's body")? {
        b.max_body = usize::try_from(n).unwrap_or(usize::MAX);
    }
    b.priority = match a.flag("scheduling-policy").map(str::trim) {
        None | Some("fcfs") => false,
        Some("priority") => true,
        Some(t) => {
            return Err(Refusal::new(
                format!("--scheduling-policy {t}: not a policy"),
                "Give fcfs (arrival order, the default) or priority (each request's `priority`, the lower first, then arrival)",
            ))
        }
    };
    // (#578 to #580: a first-token target, the floor of the free pages, the wait cap, a preemption on arrival, the order within a priority and its aging, the keys' rules)
    let decimal = |name: &str, what: &str, ok: &dyn Fn(f64) -> bool| -> Done<Option<f64>> {
        let Some(t) = a.flag(name) else { return Ok(None) };
        t.trim()
            .parse::<f64>()
            .ok()
            .filter(|&x| x.is_finite() && ok(x))
            .map(Some)
            .ok_or_else(|| Refusal::new(format!("--{name} {t}: not {what}"), format!("Give {what}, or leave the flag out")))
    };
    b.first_token_target = decimal("first-token-target", "a number of seconds above 0", &|x| x > 0.0)?.map(std::time::Duration::from_secs_f64);
    b.kv_free_floor = decimal("kv-free-floor", "a share of the cache from 0 to 1", &|x| (0.0..=1.0).contains(&x))?.filter(|&x| x > 0.0);
    b.wait_cap = secs("wait-cap")?;
    if let Some(t) = a.flag("priority-scheduling-preemption-threshold") {
        let n = t.trim().parse::<i64>().ok().filter(|&n| n >= 0);
        b.preempt_over =
            Some(n.ok_or_else(|| {
                Refusal::new(format!("--priority-scheduling-preemption-threshold {t}: not a number"), "Give 0 or more (SGLang's default is 10)")
            })?);
    }
    if let Some(t) = a.flag("admission-order") {
        b.order = crate::ops::Order::of(t.trim()).ok_or_else(|| {
            Refusal::new(
                format!("--admission-order {t}: not an order"),
                "Give fcfs (the default), lpm (the most found in the KV cache first) or shortest-prefill-first",
            )
        })?;
    }
    if let Some(t) = secs("admission-aging")? {
        b.aging = t;
    }
    if let Some(t) = a.flag("key-policy") {
        b.keys = Some(crate::ops::KeyPolicy::parse(t).map_err(|e| {
            Refusal::new(format!("--key-policy: {e}"), "Give {\"sha256:HEX\": {\"weight\": 2, \"priority\": [0, 10]}, \"*\": {\"weight\": 1}}")
        })?);
    }
    Ok(b)
}

/// The bounds of the Responses API's store of finished responses (`server::stored::Bounds`): `--responses-store N` (0, none kept, where not given),
/// `--responses-store-bytes N` (256 MiB) and `--responses-store-ttl TIME` (30m; `never`: none). A value that is not one of its kind is a refusal, before the
/// model loads.
pub(crate) fn responses_of(a: &Args) -> Done<crate::server::stored::Bounds> {
    let mut b = crate::server::stored::Bounds::default();
    let num = |name: &str, least: u64, what: &str| -> Done<Option<u64>> {
        let Some(t) = a.flag(name) else { return Ok(None) };
        t.trim().parse::<u64>().ok().filter(|&n| n >= least).map(Some).ok_or_else(|| {
            Refusal::new(
                format!("--{name} {t}: not a number of {what}"),
                format!("Give {least} or more, or leave the flag out (docs/serve-api.md, /v1/responses)"),
            )
        })
    };
    if let Some(n) = num("responses-store", 0, "responses")? {
        b.count = usize::try_from(n).unwrap_or(usize::MAX);
    }
    if let Some(n) = num("responses-store-bytes", 1, "bytes")? {
        b.bytes = usize::try_from(n).unwrap_or(usize::MAX);
    }
    if let Some(t) = a.flag("responses-store-ttl") {
        b.idle = crate::service::parse_duration(t)
            .map_err(|_| Refusal::new(format!("--responses-store-ttl {t}: not a time"), "Give a time as 90s, 30m or 2h, or never"))?;
    }
    Ok(b)
}

/// `--max-logprobs N`: the most likeliest tokens a request's log-probabilities may list at a place (20 where not given, vLLM's default). -1, vLLM's word for the whole
/// vocabulary, is refused: each token would carry a list of the vocabulary's size (megabytes of JSON a token), read from the model's whole row each step.
pub(crate) fn max_logprobs_of(a: &Args) -> Done<i64> {
    let Some(t) = a.flag("max-logprobs") else { return Ok(crate::server::MAX_LOGPROBS) };
    let fix = "Give the most likeliest tokens a request may ask for at a place, as a number (20 by default)";
    match t.trim().parse::<i64>() {
        Ok(n) if n >= 0 => Ok(n),
        Ok(-1) => Err(Refusal::new(
            "--max-logprobs -1: the whole vocabulary at every place is not served (each token would list every token of the vocabulary, megabytes of JSON a token, read from the model's whole row each step)",
            fix,
        )),
        _ => Err(Refusal::new(format!("--max-logprobs {t}: not a number of tokens"), fix)),
    }
}

/// What the operator lets an image in a request fetch and how many a prompt may carry (`vision::Media`): `--allowed-media-domains`, `--media-allow-private-urls`,
/// `--limit-mm-per-prompt` (vLLM's JSON, `{"image": N, "audio": M}`; another modality is refused, the server reads images and audio), `--image-fetch-timeout` and
/// `--max-image-fetch-size`. Where none is given, the safe side (`Media::default`).
pub(crate) fn media_of(a: &Args) -> Done<crate::vision::Media> {
    let mut m = crate::vision::Media::default();
    if let Some(l) = a.flag("allowed-media-domains") {
        m.domains = l.split(',').map(|d| d.trim().to_ascii_lowercase()).filter(|d| !d.is_empty()).collect();
    }
    m.allow_private = a.has("media-allow-private-urls");
    if let Some(t) = a.flag("limit-mm-per-prompt") {
        let fix = "Give the most images and clips a prompt may carry as vLLM's flag does: {\"image\": 4, \"audio\": 2}";
        let v = glyd_gpu::json::parse(t).map_err(|e| Refusal::new(format!("--limit-mm-per-prompt {t}: not JSON ({e})"), fix))?;
        let Some(o) = v.as_object() else { return Err(Refusal::new(format!("--limit-mm-per-prompt {t}: not a JSON object"), fix)) };
        for (k, x) in o {
            // (vLLM's count, alone or as `{"count": N}` beside its size hints)
            let n = x.as_u64().or_else(|| x.get("count").and_then(glyd_gpu::json::Value::as_u64));
            match (k.as_str(), n) {
                ("image", Some(n)) => m.per_prompt = n as usize,
                ("audio", Some(n)) => m.per_prompt_audio = n as usize,
                ("image" | "audio", None) => return Err(Refusal::new(format!("--limit-mm-per-prompt {t}: the {k} count is not a number"), fix)),
                (other, _) => {
                    return Err(Refusal::new(format!("--limit-mm-per-prompt {t}: {other} is not read by this server (it reads images and audio)"), fix))
                }
            }
        }
    }
    if let Some(t) = a.flag("image-fetch-timeout") {
        let n = t.trim().parse::<u64>().ok().filter(|&n| n >= 1);
        m.timeout = std::time::Duration::from_secs(n.ok_or_else(|| {
            Refusal::new(
                format!("--image-fetch-timeout {t}: not a number of seconds"),
                "Give the most seconds an image's fetch may take, 1 or more (30 by default)",
            )
        })?);
    }
    if let Some(t) = a.flag("max-image-fetch-size") {
        m.max_bytes = t.trim().parse::<usize>().ok().filter(|&n| n >= 1).ok_or_else(|| {
            Refusal::new(format!("--max-image-fetch-size {t}: not a number of bytes"), "Give the most bytes an image may be, 1 or more (64 MiB by default)")
        })?;
    }
    if let Some(t) = a.flag("media-memory") {
        m.memory = Some(t.trim().parse::<usize>().ok().filter(|&n| n >= 1 << 20).ok_or_else(|| {
            Refusal::new(
                format!("--media-memory {t}: not a number of bytes, 1 MiB or more"),
                "Give the most bytes decoding images and audio may hold at once, 1048576 or more (a quarter of the computer's memory, at most 4 GiB, by default)",
            )
        })?);
    }
    Ok(m)
}

/// What a server started with `--exact-replies` says of itself: held the batched way, and one a pass (`dynamic::ExactWay`).
const EXACT_ON: &str =
    "Exact replies: a request's reply is the same bits alone, beside other requests and going on from the cache (prompts are read slower: docs/serve-api.md).";
const EXACT_ONE_A_PASS: &str = "Exact replies, one a pass: a request's reply is the same bits alone and beside other requests; prompts run one a pass and nothing is kept for a next turn (docs/serve-api.md).";

pub fn serve(a: &Args) -> i32 {
    // (log-probabilities name their tokens by id where a request does not say, and list at most so many at a place: the operator's word)
    crate::server::set_token_ids(a.has("return-tokens-as-token-ids"));
    if let Err(why) = crate::server::set_rerank_answer(a.flag("rerank-answer")) {
        return fail(&RefCell::new(Ui::new()), &Refusal::new(why, "Leave the flag out for the default"));
    }
    // (a line on the standard error for each request answered, and the requests' and answers' bodies: the operator's word)
    match logs_of(a) {
        Ok(l) => crate::server::logs::set(l),
        Err(r) => return fail(&RefCell::new(Ui::new()), &r),
    }
    match max_logprobs_of(a) {
        Ok(n) => crate::server::set_max_logprobs(n),
        Err(r) => return fail(&RefCell::new(Ui::new()), &r),
    }
    // (what an image in a request may fetch, and how many a prompt may carry: the operator's word, the safe side where none is given)
    match media_of(a) {
        Ok(m) => crate::vision::set_media(m),
        Err(r) => return fail(&RefCell::new(Ui::new()), &r),
    }
    // (this process one of several machines': its place, and NCCL's sockets on the interface named, before anything opens NCCL)
    let group = match crate::dynamic::span::asked(a).and_then(|p| p.map(|p| p.ready_nccl().map(|_| p)).transpose()) {
        Ok(p) => p,
        Err(r) => return fail(&RefCell::new(Ui::new()), &r),
    };
    // (the model's files for other computers: refused where they could not be given, before anything is read)
    if a.has("share-weights") {
        if let Err(r) = server::share::begin(a) {
            return fail(&RefCell::new(Ui::new()), &r);
        }
    }
    // (weights that stay on the GPU between servers: refused where they could not, before anything is read)
    if let Err(r) = crate::kept::asked(a) {
        return fail(&RefCell::new(Ui::new()), &r);
    }
    // (a role of the two that share one model's work, and what does not go with it)
    if let Err(r) = server::apart::asked(a) {
        return fail(&RefCell::new(Ui::new()), &r);
    }
    if let Some(with) = a.flag("with") {
        return serve_two(a, with.to_string());
    }
    let ui = RefCell::new(Ui::new());
    status_file(a);
    // (before the GPU is looked at and the model is read: an address that may not be served is refused first, and TLS's files that cannot be served; and a Unix
    // socket where there is none, or beside what it does not go with)
    if let Err(r) = unix_check(a).and_then(|_| access_check(a)).and_then(|_| tls_check(a)) {
        return fail(&ui, &r);
    }
    // (the routes glyd render asks by: refused where the address and the key do not allow them)
    if a.has("engine-api") {
        if let Err(r) = server::tokens::begin(a) {
            return fail(&ui, &r);
        }
    }
    // (and a chat template file that does not parse, or a default for it that is not one)
    if let Err(r) = template_check(a) {
        return fail(&ui, &r);
    }
    // (and a number of sequences it cannot serve: said here, as the earlier releases said it, not after the driver and the plan)
    if let Err(r) = users_of(a).and_then(|_| sleep_of(a)) {
        return fail(&ui, &r);
    }
    // (and a load mode that is none, or a host tier of KV pages that is no size)
    if let Err(r) = crate::load_mode::of(a).and(crate::plan::sizing::kv_check(a)).and(crate::kv_host::asked(a)).and_then(|_| crate::nccl::ask(a)) {
        return fail(&ui, &r);
    }
    if let Some(p) = group.as_ref().filter(|p| !p.leads()) {
        return match follow(a, p, &ui) {
            Ok(()) => {
                ui.borrow_mut().line("The leader ended the group.");
                0
            }
            Err(r) => fail(&ui, &r),
        };
    }
    // the level is run's, read before the GPU is looked at; the name served keeps the tag (a variant's is its own: its base is what loads)
    let given = crate::variant::served().map_or_else(|| a.pos.get(1).cloned().unwrap_or_default(), |v| v.name.clone());
    // (a server never stops for an answer: a step it asks about is taken only with --yes)
    let level = if group.is_some() { grouped(a).map(|a| (a, Some(Layout::Tiered))) } else { served(a, &ui) };
    let (a, layout) = match level {
        Ok(x) => x,
        Err(r) => return fail(&ui, &r),
    };
    let a = &a;
    // (every model this build runs is the description executor's, at a level; one with none is refused in the words the other runner reads)
    match layout {
        Some(layout) => serve_lossy(a, layout, given, &ui, Beside::Nothing),
        None => fail(&ui, &unrun(a.pos.get(1).map_or("", String::as_str))),
    }
}

/// What `serve` serves: the arguments with the level's tag read and its degrade steps taken, and the level's layout (None: no engine of this build takes the model).
fn served(a: &Args, ui: &RefCell<Ui>) -> Done<(Args, Option<Layout>)> {
    tagged(a).and_then(|(a, l, how)| {
        let model = a.pos.get(1).cloned().unwrap_or_default();
        degrade_gate(&a, &model, l, &how, false, ui)
    })
}

/// The two models of `serve --with`, each on its own thread, in step: the first loads and makes its sequences' memory, then tells the second, which loads in what is left (its plan
/// sees what the first holds) and makes its own of the rest; each tells the other when its server listens (its port). A model that fails says so and its thread ends, its end of the pair
/// with it: the other's wait ends there too (`hear` is None), so neither waits for a model that is not coming.
struct Pair {
    first: bool,
    tell: mpsc::Sender<u16>,
    hear: mpsc::Receiver<u16>,
}

impl Pair {
    fn tell(&self, v: u16) {
        let _ = self.tell.send(v);
    }

    fn hear(&self) -> Option<u16> {
        self.hear.recv().ok()
    }
}

/// `serve MODEL --with MODEL2 [--with-port P]`: two models in one process, each its own server (MODEL on --port, MODEL2 on --with-port, else the first free port after MODEL's),
/// scheduler and runtime context (its figures, requests, failure and /v1/glyd/info its own) on the one GPU. The first loads, as it would alone, and takes up to half of the memory left
/// for its sequences; the second then loads in what is left and takes the rest. Both are models of the description executor (a lossy level, or a family it runs at every level). A sticky
/// device error of either ends the process, as it ends a server of one model (the service starts the models again).
fn serve_two(a: &Args, with: String) -> i32 {
    let ui = RefCell::new(Ui::new());
    status_file(a);
    if let Err(r) = unix_check(a).and_then(|_| access_check(a)).and_then(|_| tls_check(a)) {
        return fail(&ui, &r);
    }
    if let Err(r) = template_check(a) {
        return fail(&ui, &r);
    }
    let mut b = a.clone();
    if b.pos.len() < 2 {
        return fail(&ui, &Refusal::new("serve --with: the first model is not named", "glyd serve MODEL --with MODEL2"));
    }
    b.pos[1] = with.clone();
    // (the adapters, `--lora`, are the first model's: another model's products are not theirs)
    b.flags.retain(|(k, _)| !matches!(k.as_str(), "with" | "with-port" | "port" | "status-file" | "ollama-port" | "grpc-port" | "lora"));
    if let Some(p) = a.flag("with-port") {
        b.flags.push(("port".into(), Some(p.into())));
    }
    let ((to_two, from_one), (to_one, from_two)) = (mpsc::channel(), mpsc::channel());
    let two = std::thread::Builder::new().name("glyd-serve-with".into()).spawn(move || {
        crate::runtime::context::Context::serve_here(crate::runtime::context::Context::new());
        let ui = RefCell::new(Ui::new());
        let pair = Pair { first: false, tell: to_one, hear: from_one };
        match served(&b, &ui) {
            Ok((b, Some(layout))) => serve_lossy(&b, layout, with, &ui, Beside::Model(&pair)),
            Ok(_) => fail(&ui, &Refusal::new(format!("{with}: --with serves a model of the description executor"), "Give it a lossy level, as MODEL:wren")),
            Err(r) => fail(&ui, &r),
        }
    });
    if let Err(e) = two {
        return fail(&ui, &Refusal::new(format!("a thread for the second model: {e}"), ""));
    }
    let pair = Pair { first: true, tell: to_two, hear: from_two };
    let given = a.pos.get(1).cloned().unwrap_or_default();
    match served(a, &ui) {
        Ok((a, Some(layout))) => serve_lossy(&a, layout, given, &ui, Beside::Model(&pair)),
        Ok(_) => fail(
            &ui,
            &Refusal::new(format!("{given}: --with serves a model of the description executor beside another"), "Give it a lossy level, as MODEL:wren"),
        ),
        Err(r) => fail(&ui, &r),
    }
}

/// What a model's server has beside it in this process.
#[derive(Clone, Copy)]
enum Beside<'a> {
    Nothing,
    /// The other model of `serve --with`.
    Model(&'a Pair),
    /// The chat at the terminal of a `glyd run`, whose page the server has: both from the one model, and the server ends with the chat. (The second: whether the
    /// model thinks, as the chat begins.)
    Chat(&'a Opening, Option<bool>),
}

/// `serve MODEL:kestrel` (or `:linnet`): the lossy level loaded as run loads it, served by the scheduler to up to --users sequences at once where the engine is a step of several (src/dynamic/rows.rs: Gemma 4),
/// else to one user at a time. `beside`: the other model of `serve --with`, or the chat at the terminal of `run`.
fn serve_lossy(a: &Args, layout: Layout, name: String, ui: &RefCell<Ui>, beside: Beside) -> i32 {
    let (pair, chatting) = match beside {
        Beside::Nothing => (None, None),
        Beside::Model(p) => (Some(p), None),
        Beside::Chat(opening, thinking) => (None, Some((opening, thinking))),
    };
    let gone = |what: &str| Refusal::new(format!("the other model of serve --with {what}"), "Its own lines say why");
    // (the second model loads once the first has its memory: its plan sees what the first holds)
    if let Some(p) = pair.filter(|p| !p.first) {
        if p.hear().is_none() {
            return fail(ui, &gone("did not load"));
        }
    }
    let operator = match operator_of(a) {
        Ok(o) => o,
        Err(r) => return fail(ui, &r),
    };
    // (the operator's bounds of the requests: this model's, its server's and its scheduler's)
    match admission_of(a) {
        Ok(b) => {
            let _ = crate::runtime::context::Context::current().admission.set(b);
        }
        Err(r) => return fail(ui, &r),
    }
    // (and the managed platforms' routes it serves, #593)
    match crate::server::platforms::Platforms::of(a.flag("platform-routes"), &|k| std::env::var(k).ok().filter(|v| !v.is_empty())) {
        Ok(mut p) => {
            if let Some(t) = a.flag("platform-answer-bytes") {
                match t.trim().parse::<usize>().ok().filter(|&n| n >= 1024) {
                    Some(n) => p.answer_bytes = Some(n),
                    None => {
                        return fail(
                            ui,
                            &Refusal::new(
                                format!("--platform-answer-bytes {t}: not a number of bytes of 1024 or more"),
                                "Give a number of bytes, as 33554432 for 32 MiB",
                            ),
                        )
                    }
                }
            }
            let _ = crate::runtime::context::Context::current().platforms.set(p);
        }
        Err(why) => {
            return fail(ui, &Refusal::new(format!("--platform-routes: {why}"), "Name vertex, kserve or sagemaker, between commas (docs/serve-api.md)"))
        }
    }
    crate::runtime::context::Context::current().metrics_open.store(a.has("metrics-no-auth"), std::sync::atomic::Ordering::Relaxed);
    // (and of its Responses API's store of finished responses)
    match responses_of(a) {
        Ok(b) => crate::runtime::context::Context::current().responses.set_bounds(b),
        Err(r) => return fail(ui, &r),
    }
    // (and the directory of its KV files, #594)
    if let Some(d) = a.flag("kv-file-dir") {
        match crate::server::kv_file_dir(d) {
            Ok(p) => {
                let _ = crate::runtime::context::Context::current().kv_files.set(p);
            }
            Err(why) => return fail(ui, &Refusal::new(format!("--kv-file-dir {d}: {why}"), "Give a directory that exists, for this account's KV files")),
        }
    }
    // (the config file's tool servers, whose tools the model is offered: src/mcp.rs)
    match crate::mcp::started() {
        Ok(Some(set)) => {
            let _ = crate::runtime::context::Context::current().tools.set(set);
        }
        Ok(None) => {}
        Err(why) => return fail(ui, &Refusal::new(why, "The config file's [mcp] section says the tool servers (docs/config.md)")),
    }
    // (a server with a key proves by the account's secret that it is this account's before `glyd connect` and the others send the key to it: made here where the account has
    // none, as on a computer where glyd service never ran; where it cannot be written the server serves, and they say that they cannot tell whose it is)
    if api_key(a).is_some() {
        let _ = crate::service::ensure_secret();
    }
    // (and the folder new weights are loaded from while it runs, #262)
    let weights = &crate::runtime::context::Context::current().weights;
    if let Some(d) = a.flag("weights-dir") {
        if let Some(why) = weights_fixed(a).or(pair.map(|_| "--with: two models share the GPU's memory")) {
            return fail(ui, &no_new_weights(why));
        }
        // (the requests that load them carry the account's secret: made here where the account has none, as on a computer where glyd service never ran)
        if let Err(why) = crate::service::ensure_secret() {
            return fail(
                ui,
                &Refusal::new(format!("--weights-dir: this account's secret, which a request for new weights carries, cannot be written: {why}"), ""),
            );
        }
        match crate::server::kv_file_dir(d) {
            Ok(p) => weights.allow(p),
            Err(why) => {
                return fail(
                    ui,
                    &Refusal::new(format!("--weights-dir {d}: {why}"), "Give a folder that exists, which holds each set of weights in a folder of its own"),
                )
            }
        }
    }
    // (when it sleeps by itself, and why it keeps its weights on the GPU where it does: a model beside another's keeps them, whichever of the two it is)
    let rest = &crate::runtime::context::Context::current().rest;
    if let Some(why) = weights_stay(a).or(pair.map(|_| "--with: two models share it")) {
        let _ = rest.weights_stay.set(why.to_string());
    }
    match sleep_of(a) {
        Ok(Some((after, level))) => {
            let level = if rest.weights_stay.get().is_some() { server::sleep::CACHE } else { level };
            let _ = rest.idle.set((after, level));
        }
        Ok(None) => {}
        Err(r) => return fail(ui, &r),
    }
    let (mut e, tok, chat, defaults, vocab, line, mut info) = match load_lossy(a, layout, &name, ui) {
        Ok(x) => x,
        Err(r) => return fail(ui, &r),
    };
    if weights.on() {
        // (what the server does with them besides is read once, as it starts: the pooling, a head of its own)
        if crate::runtime::context::Context::current().embedding.get().is_some() {
            return fail(ui, &no_new_weights("the model gives vectors or scores"));
        }
        if let Err(why) = rest.dir.get().map_or(Err("its directory is not known".to_string()), |d| weights.serves(&d)) {
            return fail(ui, &no_new_weights(why));
        }
    }
    let loaded_as = name.clone();
    let name = served_as_given(name, &mut info);
    // (#257: `--served-model-name A,B`: the model is served as A, and B is another name of it in the model list)
    let name = match a.flag("served-model-name").map(server::served_names) {
        None => name,
        Some(Ok(mut names)) => {
            let first = names.remove(0);
            if let Some(i) = &mut info {
                named_as_given(&mut i.about, &name, &first);
            }
            let _ = crate::runtime::context::Context::current().served_aliases.set(names);
            first
        }
        Some(Err(why)) => {
            let fix = "Give one name, or several with commas between: letters, digits and . _ - / : @ +, each beginning with a letter or a digit";
            return fail(ui, &Refusal::new(format!("--served-model-name: {why}"), fix));
        }
    };
    ui.borrow_mut().tell(&line);
    // (#203: the cache's events on a ZeroMQ PUB socket as vLLM publishes its own; the topic, unless given, is `kv@POD@MODEL`, as llm-d's subscriber
    // filters them: the pod's address or name where a cluster gives one)
    let kv_topic = a.flag("kv-events-topic").map(str::to_string).unwrap_or_else(|| {
        let pod = ["POD_IP", "POD_NAME", "HOSTNAME"].iter().find_map(|k| std::env::var(k).ok().filter(|v| !v.is_empty())).unwrap_or_else(|| "glyd".to_string());
        format!("kv@{pod}@{name}")
    });
    let users = match users_of(a) {
        Ok(u) => u,
        Err(r) => return fail(ui, &r),
    };
    // (the first takes up to half of what is free for its sequences, leaving the rest for the second)
    if pair.is_some_and(|p| p.first) {
        e.share_memory(0.5);
    }
    // (the step's window: the context, or less where its paged memory holds less for one sequence alone; an embedding model's step gives its hidden states,
    // both ways where the model reads so, or it is refused here)
    let context = crate::runtime::context::Context::current();
    let embedding = context.embedding.get();
    let (several, step_window, chunk) = match e.as_step(users) {
        Ok(s) => {
            if let (Some(spec), Some((_, st))) = (embedding, s.as_ref()) {
                if let Err(err) = st.embeds(spec.both_ways) {
                    return fail(ui, &cannot(format!("{name}, an embedding model: {err}")));
                }
            }
            (s.as_ref().map(|(k, _)| *k), s.as_ref().map(|(_, st)| st.window()), s.map(|(_, st)| st.both_most()))
        }
        Err(err) => return fail(ui, &cannot(err)),
    };
    // (exact replies asked for, and an engine that took neither way of holding them nor refused: not served with a promise no one keeps)
    if crate::dynamic::exact() && crate::dynamic::exact_way_taken().is_none() {
        return fail(ui, &exact_not_held("the engine this model runs on"));
    }
    e.share_memory(1.0);
    if let Some(line) = e.drafting() {
        ui.borrow_mut().line(&line);
    }
    if let Some(p) = pair.filter(|p| p.first) {
        p.tell(0);
    }
    let window = step_window.map_or(e.capacity(), |w| w.min(e.capacity()));
    // (an embedding model's input: one pass where it reads both ways, else what the context holds, and a place past it in either case: what the
    // engine's own check of an input takes, `dynamic::rows::input_fits`, so that a request is never let in for a pass that refuses it)
    if let Some(spec) = embedding {
        spec.set_most(if spec.both_ways { chunk.unwrap_or(window).min(window.saturating_sub(1)) } else { window.saturating_sub(1) });
        let line = match &spec.rank {
            // (a reranker lays out its query and document by its chat template: one with none is refused here, before a request finds it out)
            Some(r) if chat.is_none() && r.pairs == crate::embed::PairForm::Messages => {
                return fail(ui, &cannot(format!("{name}, a reranker: its release has no chat template to lay out a query and a document")))
            }
            Some(r) => format!(
                "A reranker: a query and a document laid out by its {}, their tokens read {}, pooled by {} and scored by its head ({} label{}, \
                 {}), up to {} tokens a pair: POST /v1/rerank, /score or /classify.",
                match r.pairs {
                    crate::embed::PairForm::Messages => "chat template",
                    crate::embed::PairForm::Texts => "tokenizer's pair template",
                },
                if spec.both_ways { "both ways" } else { "in order" },
                spec.pooling.name(),
                r.labels.len(),
                if r.labels.len() == 1 { "" } else { "s" },
                match r.act {
                    crate::embed::Act::Identity => "raw scores",
                    crate::embed::Act::Sigmoid => "scores through a sigmoid",
                    crate::embed::Act::Softmax => "scores through a softmax",
                    crate::embed::Act::Tanh => "scores through tanh",
                    crate::embed::Act::Gelu | crate::embed::Act::GeluTanh => "scores through a GELU",
                },
                spec.most()
            ),
            None => format!(
                "An embedding model: its vectors pooled by {}{}{}, its tokens read {}, up to {} tokens an input: POST /v1/embeddings, or Ollama's /api/embed.",
                spec.pooling.name(),
                if spec.dense.is_empty() {
                    String::new()
                } else {
                    format!(", through {} Dense module{}", spec.dense.len(), if spec.dense.len() == 1 { "" } else { "s" })
                },
                if spec.normalize { " and normalised" } else { "" },
                if spec.both_ways { "both ways" } else { "in order" },
                spec.most()
            ),
        };
        ui.borrow_mut().line(&line);
    }
    // (`--page DIR`: a chat page given with the server, its chat.html and the files in its web/, in place of the page built in (Ibis's: ibis/tools); the
    // pages' live numbers say the level, or the mode of the published packs a model is served as (/v1/glyd/status: src/monitor.rs))
    let mode = crate::plan::sizing::mode_named().map(crate::qwen4x::PackMode::name);
    if let Some(d) = a.flag("page") {
        if !Path::new(d).join("chat.html").exists() {
            return fail(ui, &Refusal::new(format!("--page {d}: no chat.html there"), "Give the directory that holds the page: --page ibis/tools"));
        }
        let _ = server::PAGE_DIR.set(d.into());
    }
    crate::monitor::start(mode.unwrap_or(level_name(layout)), e.capacity());
    // (a mode of the published packs keeps its own server's reading of a request's tools: `tool_choice: "none"` keeps them out of the prompt, and a call
    // required of one tool is a call of that tool, `server::STANDALONE`; ibis/tests/test_agents.py holds both)
    if mode.is_some() {
        server::STANDALONE.store(true, Ordering::Relaxed);
    }
    if let Some(k) = several {
        // (one where more were asked for: the GPU's memory holds one, or the model runs one sequence at a time, across GPUs or with a draft model)
        if chatting.is_none() {
            ui.borrow_mut().line(&match k {
                1 if users > 1 => format!("One user at a time, of the {users} asked for."),
                1 => "One user at a time.".to_string(),
                _ if k < users => format!("Up to {k} users at once (the GPU's free memory holds {k} of the {users} asked for)."),
                _ => format!("Up to {k} users at once."),
            });
        }
        if window < e.capacity() {
            ui.borrow_mut().line(&format!("A request holds up to {window} tokens of the {} of context: the GPU's memory holds no more for one.", e.capacity()));
        }
        if let Some(way) = crate::dynamic::exact_way_taken().filter(|_| crate::dynamic::exact()) {
            ui.borrow_mut().line(match way {
                crate::dynamic::ExactWay::OneAPass => EXACT_ONE_A_PASS,
                crate::dynamic::ExactWay::Batched => EXACT_ON,
            });
        }
        if let Some(i) = &mut info {
            (i.concurrency, i.refused, i.held, i.window) = (k, &[], e.held(), window);
        }
    }
    let (tx, rx) = mpsc::channel();
    // (the second model's server after the first's: its port the next free one where it names none)
    let after = match pair {
        Some(p) if !p.first => match p.hear() {
            Some(port) => Some(port),
            None => return fail(ui, &gone("did not start its server")),
        },
        _ => None,
    };
    // (what the server says of itself is whole before it listens: the description, and with it the fingerprint and the properties its first answer may be asked for)
    if let Some(i) = info {
        let _ = crate::runtime::context::Context::current().info.set(i);
    }
    // (the rate this model's prompts ran at on this GPU, as its plan's kept runs measured it: what a first-token target is read at until the server's own passes
    // have run, `Context::prefill_rate`)
    if let Some(r) = crate::plan::recorded_prefill() {
        let _ = crate::runtime::context::Context::current().recorded_prefill.set(r);
    }
    let chats = defaults.clone();
    let shared = Arc::new(server::Shared {
        vocab,
        tok,
        chat,
        name: name.clone(),
        defaults,
        window,
        operator,
        refused: &[],
        rt: crate::runtime::context::Context::current(),
    });
    server::describe(&shared);
    // (prompts read by one process and answered by another: which of the two this one is, checked before the load)
    if let Ok(Some((side, at))) = server::apart::asked(a) {
        let r = match side {
            _ if shared.rt.embedding.get().is_some() => Err("an embedding model or a reranker writes no answers".to_string()),
            server::apart::Side::Prompts => server::apart::listen(&shared, &tx, at).map(|_| ()),
            server::apart::Side::Answers => server::apart::answers(&shared, at),
        };
        if let Err(why) = r {
            return fail(
                ui,
                &Refusal::new(format!("--role: {why}"), "Serve it without --role and --handover, or give both servers a free port of this computer"),
            );
        }
        ui.borrow_mut().line(&match side {
            server::apart::Side::Prompts => format!("Reads prompts for the glyd serve of this model with --role answers --handover {at}."),
            server::apart::Side::Answers => format!("Its longer prompts are read by the glyd serve of this model with --role prompts --handover {at}."),
        });
    }
    crate::start::lap(crate::start::SERVER);
    if let Err(r) = publish_cache(ui, a, &kv_topic) {
        return fail(ui, &r);
    }
    // (on the Unix socket where `--uds` gives one, else on a port)
    #[cfg(unix)]
    let socket = match uds_of(a) {
        Some(path) => match listen_uds(a, &name, window, tx.clone(), path) {
            Ok(p) => Some(p),
            Err(r) => return fail(ui, &r),
        },
        None => None,
    };
    #[cfg(not(unix))]
    let socket: Option<PathBuf> = None;
    let addr = match &socket {
        Some(_) => None,
        None => match listen_after(a, &name, window, tx.clone(), after) {
            Ok(x) => Some(x),
            // (the chat at the terminal goes on without its page)
            Err(r) if chatting.is_some() => {
                ui.borrow_mut().note(&format!("no page in the browser this time: {}", r.what));
                None
            }
            Err(r) => return fail(ui, &r),
        },
    };
    if let (Some(p), Some(addr)) = (pair, addr) {
        p.tell(addr.port());
    }
    // (ready, for the status file, when every model this process serves is)
    match pair {
        Some(p) if p.first => {
            if p.hear().is_none() {
                return fail(ui, &gone("did not start its server"));
            }
            STATUS.ready();
        }
        Some(_) => {}
        None => STATUS.ready(),
    }
    let embedding = embedding.map(|s| s.rank.is_some());
    match (&socket, addr) {
        (Some(path), _) => {
            // (the port's flags are not read: said, where one was given)
            if ["host", "port", "ollama-port"].iter().any(|f| a.has(f)) {
                ui.borrow_mut().note("--uds: the server listens on the socket alone: --host, --port and --ollama-port are not used.");
            }
            access_notes(ui, a);
            ui.borrow_mut().line(&served_line_unix(&name, path, embedding));
        }
        (None, Some(addr)) if chatting.is_none() => {
            access_notes(ui, a);
            ui.borrow_mut().line(&served_line(&name, &addr.to_string(), embedding));
        }
        (None, _) => {}
    }
    hold_tables(ui, chatting.is_some());
    if let Some((opening, thinking)) = chatting {
        opening.opened();
        let page = addr.map(|at| format!("http://{at}"));
        opens_the_chat(ui, page.as_deref());
        if let Some(page) = page.filter(|_| opening.opens(a)) {
            std::thread::spawn(move || crate::code::open_the_page(&page));
        }
        let tx = tx.clone();
        std::thread::spawn(move || chat_loop(tx, chats, thinking, std::io::stdout().is_terminal(), window));
    }
    // (#451: one turn for each engine: a server that slept with its weights off the GPU loads another in this one's place)
    let mut engine = Some(e);
    let (mut kept, mut first) = (None, Vec::new());
    // (#262: the command as it loads the weights served now, once they were replaced: MODEL their directory)
    let mut replaced: Option<Args> = None;
    // (whether an engine made while the server runs holds a request of the context the server started with, by which requests are let in)
    let holds = |e: &mut Box<dyn Gen>| -> Done<()> {
        let whole = e.capacity();
        match e.as_step(users) {
            Ok(Some((_, step))) => match step.window().min(whole) {
                n if n < window => Err(cannot(format!("the GPU's free memory holds {n} tokens of context, where the server has {window}"))),
                _ => Ok(()),
            },
            Ok(None) => Err(cannot(crate::ffi::Error("this engine is not a scheduler's step".into()))),
            Err(err) => Err(cannot(err)),
        }
    };
    // (the engine of `load`'s weights, the old one gone, or of the first later update's that loads: until then no request is answered. None: the server stops)
    let replace = |load: server::weights::Load, first: &mut Vec<server::Job>| -> Option<(Box<dyn Gen>, Args)> {
        if let Some(log) = &shared.rt.kv_events {
            log.push(vec![crate::kv_events::Event::Cleared]);
        }
        let mut l = load;
        loop {
            let t = Instant::now();
            let mut with = Args { pos: a.pos.clone(), flags: a.flags.clone() };
            with.pos[1] = l.dir.to_string_lossy().into_owned();
            let made = load_lossy(&with, layout, &loaded_as, ui).map(|x| x.0).and_then(|mut e| {
                holds(&mut e)?;
                l.whole().map_err(|why| cannot(format!("its files were written to while they were read: {why}")))?;
                Ok(e)
            });
            match made {
                Ok(e) => {
                    weights.loaded(&l, matches!(shared.operator.fingerprint, server::Fingerprint::Full | server::Fingerprint::Hash));
                    ui.borrow_mut().line(&format!("New weights are served, from {}, after {:.1} s.", l.dir.display(), t.elapsed().as_secs_f64()));
                    hold_tables(ui, chatting.is_some());
                    l.tell(Ok(()));
                    return Some((e, with));
                }
                Err(r) => {
                    let why = format!("the new weights did not load: {}", r.what);
                    ui.borrow_mut().line(&format!("Note: {why}. No request is answered until an update succeeds."));
                    weights.broke(&why);
                    l.tell(Err((500, why.clone())));
                    l = server::weights::until_good(&shared, &rx, &tx, first, &why)?;
                }
            }
        }
    };
    loop {
        let Some(e) = engine.as_mut() else { return 0 };
        let left = match e.as_step(users) {
            Ok(Some((k, step))) => {
                // (the host tier of KV pages, #569: within what the computer has free after the experts' memory; where the engine does not copy its blocks to the host
                // it is off, and the start says why where the operator asked for it)
                let asked = crate::kv_host::asked(a).unwrap_or(None);
                // (and the operator's settings of the scheduler, checked before the load)
                let knobs = knobs_of(a).unwrap_or_default();
                // (the step watchdog's bound: the operator's, else sized where the engine runs from the longest pass a round may hold)
                crate::runtime::context::Context::current().watch.set_operator(watchdog_of(a).unwrap_or(None));
                let mut sched = crate::sched::Sched::new(step, k).host_tier(crate::plan::kv_host_tier(asked, crate::offload::host_memory(), 0)).knobs(knobs);
                match (sched.host_tier_state(), a.has("kv-host-memory")) {
                    ((false, Some(why)), _) if a.has("handover") => {
                        ui.borrow_mut().line(&format!("Note: --role: no prompt is handed over, for the host tier of KV pages is off: {why}."))
                    }
                    ((false, Some(why)), true) => ui.borrow_mut().line(&format!("Note: --kv-host-memory: the host tier of KV pages is off: {why}.")),
                    ((true, _), _) => ui.borrow_mut().line(&crate::runtime::context::Context::current().figures.kv_host.line()),
                    _ => {}
                }
                if let Some(k) = kept.take() {
                    sched.take_in(k);
                }
                server::work_until(&mut sched, shared.clone(), &rx, &tx, std::mem::take(&mut first))
            }
            Ok(None) => return fail(ui, &cannot(crate::ffi::Error("this engine is not a scheduler's step".into()))),
            Err(err) => return fail(ui, &cannot(err)),
        };
        let (blocks, jobs, out) = match left {
            server::sleep::Left::Stopped => return 0,
            server::sleep::Left::Asleep { kept, jobs, out } => (kept, jobs, out),
            server::sleep::Left::Replaced { load, jobs } => {
                // (nothing of the old weights is kept: the engine goes with its cache and the host tier's blocks, and what routes by them is told)
                drop(engine.take());
                first = jobs;
                let Some((e, with)) = replace(load, &mut first) else { return 0 };
                (engine, replaced) = (Some(e), Some(with));
                continue;
            }
        };
        (kept, first) = (blocks, jobs);
        // the weights leave the GPU, and their files are held in the computer's memory
        let on_gpu = || crate::dev::held_by_context().iter().map(|h| h.live).sum::<u64>();
        let before = on_gpu();
        drop(engine.take());
        let given = before.saturating_sub(on_gpu());
        let (files, held) = rest.dir.get().map(|d| server::sleep::hold(&d)).unwrap_or_default();
        rest.asleep(server::sleep::WEIGHTS, given, held);
        let where_ = if held > 0 {
            format!("its {} MiB of files are held in the computer's memory", held >> 20)
        } else {
            "it loads from the disk when it wakes".to_string()
        };
        ui.borrow_mut().line(&format!("Asleep: {} MiB of GPU memory given back; {where_}.", given >> 20));
        server::sleep::tell(out, Ok(()));
        while engine.is_none() {
            let Some(who) = server::sleep::until_wanted(&shared, &rx, &tx, &mut first) else { return 0 };
            let t = Instant::now();
            // (#262: the files it reads are those of the weights it served, before the load and after it, or it serves none)
            let mut changed = weights.again().err();
            let made = match &changed {
                Some(why) => Err(cannot(why)),
                None => load_lossy(replaced.as_ref().unwrap_or(a), layout, &loaded_as, ui).map(|x| x.0).and_then(|mut e| {
                    if weights.on() {
                        holds(&mut e)?;
                        changed = weights.again().err();
                        return changed.as_ref().map_or(Ok(e), |why| Err(cannot(why)));
                    }
                    match e.as_step(users) {
                        Ok(Some(_)) => Ok(e),
                        Ok(None) => Err(cannot(crate::ffi::Error("this engine is not a scheduler's step".into()))),
                        Err(err) => Err(cannot(err)),
                    }
                }),
            };
            if let Some(why) = changed {
                drop(made);
                let why = format!("the server slept, and the weights it served are not there to load again: {why}");
                ui.borrow_mut().line(&format!("Note: {why}. No request is answered until an update succeeds."));
                weights.broke(&why);
                server::sleep::tell(who, Err((503, why.clone())));
                let Some((e, with)) = server::weights::until_good(&shared, &rx, &tx, &mut first, &why).and_then(|l| replace(l, &mut first)) else { return 0 };
                // (the blocks kept over the sleep are the old weights')
                (engine, replaced, kept) = (Some(e), Some(with), None);
                rest.awake(t.elapsed());
                continue;
            }
            match made {
                Ok(e) => {
                    engine = Some(e);
                    crate::start::lap(crate::start::SERVER);
                    rest.awake(t.elapsed());
                    ui.borrow_mut().line(&format!("Awake after {:.1} s.", t.elapsed().as_secs_f64()));
                    hold_tables(ui, chatting.is_some());
                    server::sleep::tell(who, Ok(()));
                }
                Err(r) => {
                    // (another program has the GPU's memory, or its files are gone: it sleeps on, and the next request tries again)
                    let why = format!("the server sleeps and could not wake: {}", r.what);
                    ui.borrow_mut().line(&format!("Note: {why}."));
                    rest.failed(&why);
                    server::sleep::tell(who, Err((503, why.clone())));
                    first.drain(..).for_each(|job| server::sleep::refuse(job, &why));
                }
            }
        }
        drop(files);
        if let Some(d) = rest.dir.get() {
            crate::load_mode::woken(&d);
        }
    }
}

/// The model's tables read by rows brought into the computer's memory behind a server that is up, where it has the room (src/dynamic/held.rs), and what is
/// said of it.
/// (`chat`: a person is asked for messages at the terminal, where nothing is said later.)
fn hold_tables(ui: &RefCell<Ui>, chat: bool) {
    let later = move |l| {
        if !chat {
            eprintln!("glyd: {l}");
        }
    };
    if let Some(l) = crate::dynamic::held::begin(later) {
        ui.borrow_mut().line(&l);
    }
}

/// What a program that embeds the engine loads (src/library.rs, whose arguments are `serve`'s: its plan is a server's, of the sequences `--users` says):
/// MODEL loaded as `serve` loads it, its level and its degrade steps as `serve` takes them (a step that needs a word is refused: no one is asked), said
/// to `ui`. The engine, its tokenizer, its chat template, its sampling defaults and its vocabulary's size.
pub(crate) fn load_for_library(a: &Args, ui: &RefCell<Ui>) -> Done<(Box<dyn Gen>, Tok, Option<Chat>, Params, usize)> {
    let (a, layout) = served(a, ui)?;
    let Some(layout) = layout else { return Err(unrun(a.pos.get(1).map_or("", String::as_str))) };
    let (e, tok, chat, defaults, vocab, ..) = load_lossy(&a, layout, "", ui)?;
    Ok((e, tok, chat, defaults, vocab))
}

/// A prompt that is not there.
fn no_prompt() -> Refusal {
    Refusal::new("no prompt: standard input is empty", "Give one with --prompt TEXT, or run glyd in a terminal to chat")
}

/// Whether a file is known to hold nothing without reading it: no bytes, or /dev/null (a pipe is not asked: reading it is not undone).
fn is_empty_input(f: &std::fs::File) -> bool {
    #[cfg(unix)]
    use std::os::fd::AsRawFd;
    #[cfg(unix)]
    use std::os::unix::fs::FileTypeExt;
    match f.metadata() {
        Ok(m) if m.is_file() => m.len() == 0,
        #[cfg(unix)]
        Ok(m) if m.file_type().is_char_device() => std::fs::read_link(format!("/proc/self/fd/{}", f.as_raw_fd())).is_ok_and(|p| p == Path::new("/dev/null")),
        _ => false,
    }
}

#[cfg(unix)]
fn stdin_is_empty() -> bool {
    use std::os::fd::AsFd;
    std::io::stdin().as_fd().try_clone_to_owned().is_ok_and(|fd| is_empty_input(&std::fs::File::from(fd)))
}

#[cfg(windows)]
fn stdin_is_empty() -> bool {
    use std::os::windows::io::AsHandle;
    std::io::stdin().as_handle().try_clone_to_owned().is_ok_and(|h| is_empty_input(&std::fs::File::from(h)))
}

/// (WebAssembly, the guide's calculator: it reads no input)
#[cfg(not(any(unix, windows)))]
fn stdin_is_empty() -> bool {
    false
}

/// How a `glyd run` is opened, beside its arguments.
#[derive(Clone, Debug, Default)]
pub struct Opening {
    /// The model as the person named it, for the next `glyd run` that names none: kept once a chat at a terminal has it.
    pub keep: Option<String>,
    /// No model was named: what `glyd code` takes without a question is taken here too, and the page opens by itself (`--no-open`: it does not).
    pub by_itself: bool,
}

impl Opening {
    /// Whether the page is opened in the browser.
    pub(crate) fn opens(&self, a: &Args) -> bool {
        self.by_itself && !a.has("no-open")
    }

    /// The chat has its model: what is kept of it.
    pub(crate) fn opened(&self) {
        if let Some(m) = &self.keep {
            crate::code::remember_the_chats(m);
        }
    }
}

/// The first line of a chat at the terminal, with the page of the same model at `page`.
pub(crate) fn chat_line(page: Option<&str>) -> String {
    let there = page.map_or(String::new(), |p| format!(", or in your browser at {p}"));
    format!("Chat here{there}. /bye leaves, /clear starts again, /think turns thinking on or off, /? for more.")
}

/// The chat's first line, under which the person is asked for a message: what else its server has to say is not printed there.
fn opens_the_chat(ui: &RefCell<Ui>, page: Option<&str>) {
    let mut ui = ui.borrow_mut();
    ui.tell(&chat_line(page));
    ui.at_the_prompt();
}

/// Whether the chat of `glyd run` has the page beside it: where a person is at the terminal. One prompt, a pipe and a log have none.
pub(crate) fn has_a_page(a: &Args) -> bool {
    !a.has("prompt") && std::io::stdin().is_terminal() && std::io::stdout().is_terminal() && std::io::stderr().is_terminal()
}

/// `a`, a chat's, as the arguments of the server that has its page: of one user, as the chat is, for this computer alone.
fn as_a_server(a: &Args) -> Args {
    let mut a = a.with(&["users"], "1".to_string()).with(&["host"], "127.0.0.1".to_string());
    a.pos[0] = "serve".to_string();
    a
}

pub fn run(a: &Args, opening: &Opening) -> i32 {
    let ui = RefCell::new(Ui::new());
    status_file(a);
    if let Err(r) = access_check(a).and_then(|_| crate::nccl::ask(a)) {
        return fail(&ui, &r);
    }
    let paged = has_a_page(a);
    let server = paged.then(|| as_a_server(a));
    let given = a.pos.get(1).cloned().unwrap_or_default();
    let (a, layout) = match tagged(server.as_ref().unwrap_or(a)).and_then(|(a, l, how)| {
        let model = a.pos.get(1).cloned().unwrap_or_default();
        let word = std::env::var("GLYD_DEGRADE").ok();
        gate_by(word.as_deref().or(opening.by_itself.then_some(EXPERTS)), &a, &model, l, &how, true, &ui)
    }) {
        Ok(x) => x,
        Err(r) => return fail(&ui, &r),
    };
    let a = &a;
    let thinking = if a.has("no-think") { Some(false) } else { None };
    // (the bounds of a prompt answered once, read before the model loads: `--max-tokens`, `--reasoning-budget`)
    let bounds = match once_of(a) {
        Ok(b) => b,
        Err(r) => return fail(&ui, &r),
    };
    // one answer for a prompt given, or piped in: a pipe is read once the engine is up, for where it stops before that the program that runs the model another way finds standard input as it was
    // (a pipe that is known to hold nothing, a file of no bytes or /dev/null, is refused now)
    let prompt = a.flag("prompt").map(str::to_string);
    let piped = prompt.is_none() && !a.has("chat") && !std::io::stdin().is_terminal();
    if piped && stdin_is_empty() {
        return fail(&ui, &no_prompt());
    }
    if let Some(p) = &prompt {
        if p.trim().is_empty() {
            return fail(&ui, &Refusal::new("the prompt is empty", "Give one: --prompt \"Say hello\""));
        }
    }
    // (`--image PATH`, once for each image: read with the prompt, in order, where the model reads images)
    let images: Vec<String> = a.flags.iter().filter(|(k, _)| k == "image").filter_map(|(_, v)| v.clone()).collect();
    if !images.is_empty() && prompt.is_none() && !piped {
        return fail(&ui, &Refusal::new("--image is read with a prompt", "Give one: --image PATH --prompt \"What is in this picture?\""));
    }
    sig::install();
    match layout {
        Some(layout) if paged => serve_lossy(a, layout, given, &ui, Beside::Chat(opening, thinking)),
        Some(layout) => run_lossy(a, layout, &ui, prompt, piped, thinking, &images, bounds),
        None => fail(&ui, &unrun(a.pos.get(1).map_or("", String::as_str))),
    }
}

/// The bounds of a prompt answered once (`run --prompt TEXT`, or a prompt piped in): the most tokens of the reply (`--max-tokens N`; 2,048, and never more
/// than the context has left after the prompt) and the most of them its thinking may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Once {
    pub max_new: usize,
    pub thinking: Thought,
}

/// The most tokens a reply's thinking may take where a prompt is answered once. With nothing said it is half the reply's room, so the answer always has the
/// other half: a model that thinks by default (its template's `enable_thinking`) could think through all 2,048 tokens, and the command then ended with no
/// answer and status 1. `--reasoning-budget N` is that many tokens (0: the thinking is closed as it opens), `-1` no bound, as the server reads the flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Thought {
    Half,
    Within(usize),
    Unbounded,
}

impl Thought {
    /// The budget in a reply of `room` tokens; None: no bound.
    pub(crate) fn budget(self, room: usize) -> Option<usize> {
        match self {
            Thought::Half => Some(room / 2),
            Thought::Within(n) => Some(n),
            Thought::Unbounded => None,
        }
    }
}

/// `Once` of the command line; a value that is not a number of its kind is a refusal, before the model loads.
pub(crate) fn once_of(a: &Args) -> Done<Once> {
    let max_new = match a.flag("max-tokens") {
        None => Request::default().max_new,
        Some(t) => t.trim().parse::<usize>().ok().filter(|&n| n >= 1).ok_or_else(|| {
            Refusal::new(format!("--max-tokens {t}: not a number of tokens"), "Give the most tokens the reply may be, 1 or more: --max-tokens 512")
        })?,
    };
    let thinking = match a.flag("reasoning-budget") {
        None => Thought::Half,
        Some(b) => match b.trim().parse::<i64>() {
            Ok(n) if n < 0 => Thought::Unbounded,
            Ok(n) => Thought::Within(n as usize),
            Err(_) => {
                return Err(Refusal::new(
                    format!("--reasoning-budget {b}: not a number of tokens"),
                    "Give the most tokens the thinking may be: --reasoning-budget 512 (0: no thinking, -1: no bound)",
                ))
            }
        },
    };
    Ok(Once { max_new, thinking })
}

/// One answer on stdout (the thinking on stderr), and the exit status. `images`: the files of the prompt's images, in order, before its text (a model with a
/// vision tower reads them: `vision::PREP`). `bounds`: the reply's most tokens, and its thinking's (`Once`).
fn once(talk: &mut Talk, defaults: &Params, prompt: &str, thinking: Option<bool>, ui: &RefCell<Ui>, images: &[String], bounds: Once) -> i32 {
    let content = format!("{}{prompt}", crate::tools::image_place().repeat(images.len()));
    let messages = vec![Message::new("user", &content)];
    let mut request = Request { params: defaults.clone(), thinking, max_new: bounds.max_new, ..Request::default() };
    request.params.seeded(None);
    let mut split = talk.splitter(&messages, &request);
    // (the part shown last, and whether its line has ended)
    let (mut thought, mut answered, mut last) = (false, false, None::<(Part, bool)>);
    let tty_err = crate::term::styled(std::io::stderr().is_terminal());
    let mut show = |parts: Vec<(Part, String)>| {
        for (part, t) in parts {
            // (the thinking and the answer have lines of their own: the thinking ran into the answer's first words where it did not end in one)
            if last.is_some_and(|(p, ended)| p != part && !ended) {
                eprintln!();
            }
            last = Some((part, t.ends_with('\n')));
            match part {
                Part::Reasoning => {
                    thought = true;
                    eprint!("{}", dim(&crate::ui::clean(&t), tty_err));
                }
                Part::Content => {
                    answered = true;
                    out(&crate::ui::clean(&t));
                }
            }
        }
    };
    // (the images read, each one's place in the prompt made as long as its tokens, and given to the engine for this reply)
    let mut seen = || -> crate::ffi::Result<Option<Vec<u32>>> {
        if images.is_empty() {
            return Ok(None);
        }
        let prep = crate::vision::PREP.get().ok_or_else(|| crate::ffi::Error("this model reads no images (no vision tower is loaded)".into()))?;
        let read: Vec<std::sync::Arc<crate::vision::Image>> = images
            .iter()
            .map(|p| {
                let bytes = std::fs::read(p).map_err(|e| crate::ffi::Error(format!("{p}: {e}")))?;
                prep.image_among(&bytes, images.len()).map(std::sync::Arc::new)
            })
            .collect::<crate::ffi::Result<_>>()?;
        // (a page's route picked first, where the model has a router: its place is as long as its tokens)
        read.iter().try_for_each(|i| talk.e.look(i))?;
        let ids = crate::vision::expand(&talk.prompt_ids(&messages, &request)?, prep.image_token, &read)?;
        talk.e.see(read)?;
        Ok(Some(ids))
    };
    let ids = match seen() {
        Ok(Some(ids)) => Ok(ids),
        Ok(None) => talk.prompt_ids(&messages, &request),
        Err(e) => Err(e),
    };
    // (the thinking's budget: of the room the reply has, the tokens asked for or what the context has left after the prompt)
    let mut budget = None;
    let r = ids.and_then(|ids| {
        let room = request.max_new.min(talk.e.capacity().saturating_sub(ids.len()));
        let think = bounds.thinking.budget(room).and_then(|b| talk.thinking_within(&messages, &request, b));
        budget = think.as_ref().and_then(|t| t.budget);
        talk.reply_bounded(&ids, &request, think, &mut |t| {
            show(split.feed(t));
            true
        })
    });
    show(split.finish());
    match r {
        Ok(o) => {
            out("\n");
            // (a thinking that never reached an answer ends its line before what is said of it)
            if thought && !answered && last.is_some_and(|(_, ended)| !ended) {
                eprintln!();
            }
            // (the thinking was closed for the model, at its budget: said, with what sets the budget)
            if let Some(b) = budget.filter(|_| o.thinking_cut) {
                ui.borrow_mut().line(&thinking_cut_words(b));
            }
            if !answered {
                let why = if o.finish == crate::sched::Finish::Length && thought {
                    "The model was still thinking when it ran out of room: ask again with --no-think, or give it more room: --max-tokens N"
                } else {
                    "The model sent no answer"
                };
                ui.borrow_mut().line(why);
                return 1;
            }
            0
        }
        Err(e) => {
            ui.borrow_mut().refuse(&Refusal::new(e.msg, ""));
            1
        }
    }
}

/// What a prompt answered once says where its thinking was closed at the budget of `budget` tokens.
fn thinking_cut_words(budget: usize) -> String {
    format!(
        "(The thinking was closed after {budget} tokens so that the answer had room. --reasoning-budget N gives it N tokens, -1 no bound; --no-think turns it off.)"
    )
}

/// The terminal's chat: lines read, each sent to the engine's thread as a job, the pieces of the reply printed as they come (src/term.rs: the commands, the thinking
/// dimmed, the text cleaned). `window`: the tokens a conversation can take. Returns (and stops the engine's thread, with the page that it may have) at /bye or the
/// end of input.
fn chat_loop(tx: mpsc::Sender<Job>, defaults: Params, mut thinking: Option<bool>, tty: bool, window: usize) {
    use crate::term::{self, Line};
    let stdin = std::io::stdin();
    let mut messages: Vec<Message> = Vec::new();
    let mut input = stdin.lock();
    let mut read = |prompt: &str| -> Option<String> {
        eprint!("{prompt}");
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        (input.read_line(&mut line).unwrap_or(0) > 0).then_some(line)
    };
    let styled = term::styled(tty);
    // (the speed under each answer: hidden from a person until /speed asks for it; a script that talks through a pipe reads it as before)
    let mut speed = !tty;
    loop {
        let Some(typed) = read("> ") else {
            eprintln!(); // (Ctrl-D leaves the prompt's line)
            break;
        };
        let text = match term::line(&typed) {
            Line::Empty => continue,
            Line::Leave => break,
            Line::Clear => {
                messages.clear();
                eprintln!("Started a new chat.");
                continue;
            }
            Line::Think => {
                thinking = if thinking == Some(false) { None } else { Some(false) };
                eprintln!("Thinking {}.", if thinking == Some(false) { "off" } else { "on" });
                continue;
            }
            Line::Speed => {
                speed = !speed;
                eprintln!("The speed under each answer: {}.", if speed { "shown" } else { "hidden" });
                continue;
            }
            Line::Help => {
                eprintln!("{}", term::HELP);
                continue;
            }
            Line::Unknown(word) => {
                eprintln!("Unknown command {word}. /? lists them.");
                continue;
            }
            Line::Open(first) => match term::several(&first, &mut || read(". ")) {
                Some(t) if t.is_empty() => continue,
                Some(t) => t,
                None => break,
            },
            Line::Say(t) => t,
        };
        messages.push(Message::new("user", &text));
        let (otx, orx) = mpsc::channel();
        let abort = Arc::new(AtomicBool::new(false));
        sig::INTERRUPT.store(false, Ordering::Relaxed);
        sig::BUSY.store(true, Ordering::Relaxed);
        let mut request = Request { params: defaults.clone(), thinking, ..Request::default() };
        request.params.seeded(None);
        if tx.send(Job::Term { messages: messages.clone(), request, out: otx, abort: abort.clone() }).is_err() {
            break;
        }
        let t0 = Instant::now();
        let mut show = term::Show::new(std::io::stdout(), styled);
        let mut ended = None;
        loop {
            if sig::INTERRUPT.swap(false, Ordering::Relaxed) {
                abort.store(true, Ordering::Relaxed);
            }
            match orx.recv_timeout(std::time::Duration::from_millis(100)) {
                Ok(Piece::Text(part, t)) => show.part(part, &t),
                Ok(Piece::End(r)) => {
                    ended = Some(r);
                    break;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        sig::BUSY.store(false, Ordering::Relaxed);
        show.end();
        let said = std::mem::take(&mut show.answer);
        match ended {
            Some(Ok(o)) => {
                let secs = t0.elapsed().as_secs_f64();
                let stopped = abort.load(Ordering::Relaxed);
                match term::speed(o.completion_tokens, secs, stopped).filter(|_| speed) {
                    Some(line) => eprintln!("{line}"),
                    // (an answer that Ctrl-C ended says so all the same)
                    None if stopped => eprintln!("(stopped)"),
                    None => {}
                }
                let (used, length) = (o.prompt_tokens + o.completion_tokens, o.finish == crate::sched::Finish::Length);
                if said.trim().is_empty() {
                    messages.pop();
                    // (the window is named where the conversation filled it: a reply's own limit is not the window's)
                    let why = if length { term::still_thinking(if used >= window { window } else { 0 }) } else { "The model sent no answer".to_string() };
                    eprintln!("{why}");
                } else {
                    messages.push(Message::new("assistant", said.trim()));
                    if let Some(note) = term::after(used, window, length) {
                        eprintln!("{note}");
                    }
                }
            }
            Some(Err(e)) => {
                messages.pop();
                eprintln!("{}", if e.contains("maximum context length") { term::full(window) } else { crate::ui::clean(&e) });
            }
            None => break,
        }
    }
    let _ = tx.send(Job::Stop);
}

// ---- the lossy levels: a model of a family whose row has them (the plain dense kind, Gemma 4, the Qwen3.5 layout, the Nemotron-H layout) at about 6.5 bits per weight (:kestrel, which --lossy is: six-bit block codes), 5.5 (:linnet: five-bit) or 4.5 (:wren: four-bit; the Nemotron-H layout's experts alone, the rest six-bit), one user at a time ------

// (the lossy paths' work, context bounds, host margin and Gemma's draft and chunk are src/plan.rs's constants, with the one reserve)

/// The draft model to draft with (a row's own draft model, src/support.rs `Lossy::draft`: Gemma 4's "-assistant"): `--draft DIR`, else the model directory's `draft/`
/// where it has a config.json, or that of the folder MODEL names (a release at a level runs from its packed copy in the cache, which has none); none with
/// `--no-draft`.
pub(crate) fn draft_dir(a: &Args, dir: Option<&Path>) -> Option<PathBuf> {
    if a.has("no-draft") {
        return None;
    }
    let named = || a.pos.get(1).map(|m| PathBuf::from(level(m, false).map_or(m.as_str(), |(m, _)| m)));
    let beside = |d: PathBuf| Some(d.join("draft")).filter(|d| d.join("config.json").exists());
    a.flag("draft").map(PathBuf::from).or_else(|| dir.map(Path::to_path_buf).and_then(beside)).or_else(|| named().and_then(beside))
}

/// Whether the draft model in `d` is a row's own draft kind, which its family's loader loads beside the model (Gemma 4's "-assistant": src/dynamic/split.rs
/// `OneGpu::drafts`); else it is a model of any family the executor loads, drafting from a cache of its own (`dynamic::DraftModel`, `draft_model`).
pub(crate) fn own_draft_kind(d: &Path) -> bool {
    ModelConfig::load(d)
        .is_ok_and(|c| c.model_type.ends_with("_assistant") || c.text_type.ends_with("_assistant") || crate::runtime::drafter::is_block_drafter(&c))
}

/// Whether the draft model in `d` guesses a block of tokens in one pass from what the served model leaves after some of its layers (`runtime::drafter`):
/// loaded beside the model, as a row's own draft kind is, by the loaders that take one (`split::OneGpu::blocks`).
pub(crate) fn block_draft_kind(d: &Path) -> bool {
    ModelConfig::load(d).is_ok_and(|c| crate::runtime::drafter::is_block_drafter(&c))
}

/// The draft model in `d`, beside the model in `dir`, by its name: `--draft`'s directory or the named folder's, else the repo published beside the release that `dir` was packed from,
/// which its glyd.json names (a pre-packed repo's own name is a shorter one, and beside it no draft model is published); never a folder of the cache.
fn drafter_said(d: &Path, dir: &Path) -> String {
    // (one stored quantized is loaded from the cache's 16-bit copy of it: by the name it was given)
    if let Some(given) = crate::plan::given_for(&d.display().to_string()) {
        return dir_said(Path::new(&given));
    }
    if !d.starts_with(dir) {
        return dir_said(d);
    }
    let from = v7_manifest(dir).ok().flatten().and_then(|(_, m)| Some(m.get("source")?.get("repo")?.as_str()?.to_string()));
    from.as_deref().and_then(levels::draft_repo).unwrap_or_else(|| "the draft model packed with it".to_string())
}

/// What a server of several users says of a draft model of the row's own kind that lies in `dir`, or that `--draft` names, and that its plan leaves out
/// (`sizing::own_draft_for`: the one rule), and how it is loaded. None where the plan holds it, or there is none, or it is a block draft model, whose plan says itself why it is left out.
/// `every`: the GPU takes every guess of a head (`dynamic::takes_every_guess`), for more users.
pub(crate) fn draft_left(a: &Args, dir: &Path, every: bool) -> Option<String> {
    use crate::plan::sizing::{own_draft_for, users_asked};
    let users = users_asked(a).ok().filter(|&n| !own_draft_for(n, every))?;
    let d = draft_dir(a, Some(dir)).filter(|d| own_draft_kind(d) && !block_draft_kind(d))?;
    let drafter = drafter_said(&d, dir);
    Some(format!(
        "Not loaded for {users} users: {drafter}, which guesses for {most} at once and no more. With --users {most} it is loaded, and further requests wait in order.",
        most = crate::plan::sizing::draft_users(every)
    ))
}

/// The draft model in `d` (a model of any family the one-GPU route loads, `own_draft_kind` not), loaded on the served model's GPU at the plan's level for
/// one sequence of the plan's context (or its own longest, where that is shorter), drafting for the served model in `served` (config `m`, `vocab` tokens):
/// the memory the plan kept for it (src/plan.rs `sizing::draft_model_bytes`). Refused in words where its tokenizer is not the served model's
/// (`draft::same_vocabulary`), or the executor does not load it.
#[allow(clippy::too_many_arguments)]
fn draft_model(
    d: &Path,
    o: &crate::dynamic::Opts,
    plan: &LoadPlan,
    served: &Path,
    m: &ModelConfig,
    vocab: usize,
    most: usize,
) -> Done<crate::dynamic::DraftModel> {
    let said = dir_said(d);
    let words = |why: String| {
        Refusal::unsupported(
            format!("the draft model {said}: {why}"),
            "Name a smaller model with the served model's tokenizer that glyd runs (--draft DIR), or run without one: --no-draft",
        )
    };
    let dc = ModelConfig::load(d).map_err(|e| words(e.msg))?;
    let (dt, st) = (Tok::load_with(d, &dc).map_err(|e| words(e.msg))?, Tok::load_with(served, m).map_err(|e| words(e.msg))?);
    crate::draft::same_vocabulary(&dt, &st).map_err(&words)?;
    let dd = crate::runtime::describe::describe_config(&dc).map_err(|e| words(e.msg))?;
    let one = crate::dynamic::split::one_gpu(&dd).map_err(|e| words(e.msg))?;
    let ctx = plan.context.min(dc.shared.max_position_embeddings.unwrap_or(plan.context));
    let load = OneGpuLoad {
        o: crate::dynamic::Opts { ctx, ..o.clone() },
        level: plan.layout,
        draft: None,
        head: None,
        experts: None,
        saved: None,
        embed: false,
        layered: false,
        rest: None,
    };
    let e = (one.load)(d, &dc, &load).map_err(|e| words(e.msg))?;
    crate::dynamic::DraftModel::new(e, &said, vocab, most).map_err(words)
}

/// The terminal's replies on the one sequence of `e` (chat_loop's jobs, on this thread): the jobs a server would send never come, as no port is held.
fn work_lossy(e: &mut dyn Gen, tok: &Tok, chat: Option<&Chat>, rx: &mpsc::Receiver<Job>) {
    while let Ok(job) = rx.recv() {
        match job {
            Job::Term { messages, request, out, abort } => {
                let mut talk = Talk { e: &mut *e, tok, chat };
                let sink = out.clone();
                let r =
                    talk.reply_parts(&messages, &request, &mut |part, t| sink.send(Piece::Text(part, t.to_string())).is_ok() && !abort.load(Ordering::Relaxed));
                let _ = out.send(Piece::End(r.map_err(|e| e.to_string())));
            }
            Job::Stop => return,
            _ => {}
        }
    }
}

/// The line that says the Hub has no pre-packed repo of the model NAME at LEVEL. It says no more: whether the model is then packed here or read as
/// stored is in its tensors' headers, which are not on this computer before its download (`level_dir` says which once they are: `as_stored`, or the
/// packer's own lines).
fn no_pre_packed(name: &str, level: &str) -> String {
    format!("There is no pre-packed download of {name} at the {level} level.")
}

/// The line of a release whose penguin is its own files (`pack::tiered_unsaved`): nothing is packed and the cache gets no copy, at this start or a later one.
fn as_stored(name: &str, dir: &Path) -> String {
    if let Some(words) = held_words(name, Layout::Tiered, dir) {
        return words;
    }
    match crate::gguf::is_made(dir) {
        true => format!("{name} at the penguin level is read from its GGUF file: nothing is packed, and every start reads it."),
        false => format!("{name} at the penguin level is the release's own files, read as stored: nothing is packed, and every start reads them."),
    }
}

/// What a run says of a GGUF whose blocks are held as the file has them (src/gguf_held.rs), with what is held, what is unpacked and why, and the memory of each; None of any other.
fn held_words(name: &str, layout: Layout, dir: &Path) -> Option<String> {
    held_words_of(name, layout, dir, false, None)
}

/// `held_words`; `apart`: of a plan with its experts in the computer's memory; `context`: the plan's tokens, where nobody named them.
fn held_words_of(name: &str, layout: Layout, dir: &Path, apart: bool, context: Option<usize>) -> Option<String> {
    let held = crate::gguf_held::of(dir).filter(|_| crate::gguf_held::lossless(layout))?;
    let typed = crate::plan::typed_name(&dir.to_string_lossy());
    // (less than a coding agent's first message takes: `fit` says which level has more, and what that costs)
    let short = context.filter(|&c| c < crate::plan::sizing::REST_CTX).map(|c| {
        format!(
            "There is room for {c} tokens of context as the file has it. `glyd fit {}` says which level has more, and what that costs.",
            levels::split_tag(&typed).0
        )
    });
    let lines: Vec<String> = held.account(apart).lines().into_iter().chain(short).map(|l| format!("  {l}")).collect();
    Some(format!("{name} runs as its GGUF file has it: nothing is packed, and every start reads the file.\n{}", lines.join("\n")))
}

/// The line on the faster form of a GGUF that runs as the file has it (src/gguf_held.rs `faster`), by what `gpu` really runs; None where there is none to name: that form does not fit in `plan`'s place, or the
/// model has routed experts, of which no file was read beside its packs at that level.
fn faster_words(layout: Layout, dir: &Path, gpu: &Gpu, plan: &LoadPlan) -> Option<String> {
    let held = crate::gguf_held::of(dir).filter(|_| crate::gguf_held::lossless(layout))?;
    let (typed, c) = (crate::plan::typed_name(&dir.to_string_lossy()), ModelConfig::load(dir).ok()?);
    let dense = crate::runtime::describe::describe_config(&c).is_ok_and(|d| d.routed_experts().is_empty());
    let packed = (plan.bf16 as f64 * bits(Layout::Int6) / 16.0) as u64;
    let fits = plan.bf16 > 0 && plan.gpu_total() - plan.weights_on_gpu() + packed <= gpu.free;
    if !dense || !fits {
        return None;
    }
    crate::gguf_held::faster(&held, &typed, &c, crate::skinny::gguf_here(gpu.cc, gpu.sms))
}

/// Whether the model in `dir` at `layout` is a GGUF whose blocks are held as the file has them.
fn source_held(dir: &Path, layout: Layout) -> bool {
    crate::gguf_held::lossless(layout) && crate::gguf_held::of(dir).is_some()
}

/// Where the model in `dir` is read from, in words: its GGUF file, or the release.
fn read_from(dir: &Path) -> &'static str {
    match crate::gguf::is_made(dir) {
        true => "its GGUF file",
        false => "the release's own files",
    }
}

/// The words of the floats wider than bf16, or of another shape, that a directory's matrices are stored in ("float32", "float16"), where more of their
/// values are in one than in bf16: what the loader rounds as it reads them.
fn rounded_from(dir: &Path) -> Option<&'static str> {
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).ok()?;
    let mut n = [0u64; 3];
    for (_, t) in ck.files.iter().flat_map(|f| f.tensors.iter()).filter(|(_, t)| t.shape.len() > 1) {
        let at = match t.dtype.as_str() {
            "F32" => 0,
            "F16" => 1,
            _ => 2,
        };
        n[at] += t.shape.iter().product::<u64>();
    }
    match n {
        [a, b, c] if a > b && a > c => Some("float32"),
        [_, b, c] if b > c => Some("float16"),
        _ => None,
    }
}

/// What `run` says of a lossy level read from the release as stored (`level_dir`: a row the packer saves no level of).
fn packed_as_it_loads(name: &str, layout: Layout, dir: &Path) -> String {
    if let Some(words) = held_words(name, layout, dir) {
        return words;
    }
    format!(
        "{name} at the {} level is read from {}, each matrix packed as it loads: nothing is written to the cache, and every start packs them.",
        level_name(layout),
        read_from(dir)
    )
}

/// Whether a model of a row that saves no level (its config `c`) has its routed experts saved once at `layout` (`store::save_experts`): a block level, and a
/// model with experts.
fn saves_experts(c: &ModelConfig, layout: Layout) -> bool {
    matches!(layout, Layout::Int6 | Layout::Int5 | Layout::Int4)
        && crate::runtime::describe::describe_config(c).is_ok_and(|d| crate::hb_pack::moe_layers(&d).is_ok_and(|l| !l.is_empty()))
}

/// About the bytes of that copy of the routed experts, which the first start at `layout` writes into the cache: of a model whose row saves no level by itself; None: a start writes none.
pub(crate) fn experts_copy_bytes(c: &ModelConfig, layout: Layout) -> Option<u64> {
    let row = crate::support::row(c.family()?);
    let written = row.saves.is_none_or(|s| s.asked) && row.lossy.is_some() && saves_experts(c, layout);
    written.then(|| crate::plan::Shape::from_model(c).map_or(0, |s| (s.routed * bits(layout) / 8.0) as u64))
}

/// What `run` says of a release whose routed experts at a block level are saved in the cache (`store::save_experts`).
fn experts_saved_words(name: &str, layout: Layout, dir: &Path) -> String {
    format!(
        "{name} at the {} level is read from {}, its routed experts from their packed copy in the cache, the rest of its matrices packed as it loads.",
        level_name(layout),
        read_from(dir)
    )
}

/// The status while a level's engine loads NAME: from a glyd-v7 directory (`packed`), else from a release read as stored (`level_dir` gives no other).
fn loading_status(name: &str, packed: bool) -> String {
    format!("Reading {name}{} and loading it onto the GPU...", if packed { "" } else { " as stored" })
}

/// The weights in the line that says a model is ready: the bytes the engine holds on the GPU once loaded, and, where they print as another figure
/// than the plan's line gave (`LoadPlan::text`: `planned`, sized from the description before the load), both, each named.
fn weights_said(loaded: u64, planned: u64) -> String {
    if gib(loaded) == gib(planned) {
        format!("{} of weights", gib(loaded))
    } else {
        format!("{} of weights loaded (the plan counted {})", gib(loaded), gib(planned))
    }
}

/// What the Hub was asked for a pre-packed repo, or, where it cannot be reached and the release itself is on this computer (`here`), none and the line that says so:
/// a model that is here ran with no network only where HF_HUB_OFFLINE said there was none, and ended with "Check the network connection" otherwise.
fn or_the_release<T>(asked: Done<Option<T>>, here: bool) -> Done<(Option<T>, Option<String>)> {
    match asked {
        Err(r) if here => Ok((None, Some(format!("No pre-packed download was looked for: {}. The release on this computer is used.", r.what)))),
        r => Ok((r?, None)),
    }
}

/// The glyd-v7 directory of MODEL at `layout` that needs no packing here, or None (said in a line where the Hub has none and the release is not here either): the pack in the cache, else the pre-packed repo (`packed_repo`) in the Hub cache or downloaded.
/// A local directory, and a pre-packed repo given by its own name, are not looked up.
fn pre_packed(model: &str, layout: Layout, table: Option<crate::parts::Parts>, ui: &RefCell<Ui>) -> Done<Option<PathBuf>> {
    if Path::new(model).join("config.json").exists() || levels::repo_level(model).is_some() {
        return Ok(None);
    }
    let level = level_name(layout);
    if let Ok(s) = Source::find(model) {
        let dir = store::packed_dir_by(&s, layout, table);
        if store::cached_pack(&dir, layout) {
            // (a copy an earlier glyd made that lacks tensors this one keeps, a vision tower's, or rounded a router's choice bias: `store::pack` makes it again from the release's files, which are
            // here, and no pre-packed repo is asked for in its place)
            let current = store::lacking_at(&dir, &s, &*model_config(model)?, layout).is_empty();
            return Ok(current.then_some(dir));
        }
    }
    // (a pre-packed repo has the parts as the family's table does)
    if table.is_some() {
        return Ok(None);
    }
    let repo = packed_repo(model, level);
    let held = |r: &str| Source::find(r).ok().map(|s| s.dir).filter(|d| matches!(v7_manifest(d), Ok(Some((l, _))) if l == layout));
    if let Some(d) = held(&repo) {
        return Ok(Some(d));
    }
    let (planned, unasked) = or_the_release(store::hub_plan_packed(&repo, level, ui), Source::find(model).is_ok())?;
    if let Some(line) = unasked {
        ui.borrow_mut().line(&line);
    }
    let Some((hub, remote, wanted)) = planned else {
        // (said where the release itself is still to be downloaded, which it explains; one that is here is packed or read next, and that line says so)
        if Source::find(model).is_err() {
            ui.borrow_mut().line(&no_pre_packed(&said_name(model), level));
        }
        return Ok(None);
    };
    store::download(&hub, &remote, &wanted, &repo, ui)?;
    Ok(held(&repo))
}

/// The plan of MODEL (its config.json `c`, parsed once; its generation_config.json's `gen`) at `layout` on `gpu`, as `load_lossy`, `check_lossy` and `prepare` make it, by
/// the kind its config describes: a plain dense decoder's on the executor (`ModelConfig::is_dense`; sized as `fit` sizes it: penguin at the layout this GPU is fastest
/// in, a lossy level at its own; a server's sequences in shared pages), else the lossy levels' (`lossy_plan_over`, its layers in stages over `gpus`, the machine's,
/// where its row cuts them at this level and `gpu` does not hold it; `packed`: the glyd-v7 directory it is).
#[allow(clippy::too_many_arguments)]
fn plan_level(a: &Args, model: &str, layout: Layout, c: &ModelConfig, gen: Option<&str>, gpu: &Gpu, gpus: &[Gpu], packed: Option<&Path>) -> Done<LoadPlan> {
    if !c.is_dense() {
        let devs: Vec<crate::plan::Target> = gpus.iter().map(target).collect();
        return lossy_plan_over(a, model, layout, c, gen, gpu.free, &gpu.name, packed, crate::offload::host_memory(), &devs);
    }
    let name = said_name(model);
    supported_in(&name, c)?;
    let cfg = Config { held: crate::plan::sizing::dense_held(model, c), ..Config::of(c, "config.json", gen).map_err(cannot)? };
    let users = if a.pos.first().is_some_and(|c| c == "serve") { users_of(a)? } else { 1 };
    let (_, _, p) = qwen3_plan(a, &cfg, &name, gpu, Some(layout).filter(|l| *l != Layout::Tiered), users)?;
    shape_checks(&name, &cfg)?;
    Ok(p)
}

/// The level's engine as `run` loads it (Gemma 4's, the plain dense kind's, the Qwen3.5 layout's or the Nemotron-H layout's), with its tokenizer, chat template and sampling defaults, the size of its vocabulary, the line that says it is ready, and what
/// /v1/glyd/info says of it served as `served` (MODEL as typed).
fn load_lossy(a: &Args, layout: Layout, served: &str, ui: &RefCell<Ui>) -> Done<Loaded> {
    let loaded = load_at(a, layout, served, ui);
    ui.borrow_mut().clear_live();
    loaded
}

/// A model that is loaded: its engine, tokenizer, chat template, sampling defaults and vocabulary's size, the line that says it is ready, and what
/// `/v1/glyd/info` says of it where it is served.
type Loaded = (Box<dyn Gen>, Tok, Option<Chat>, Params, usize, String, Option<server::Info>);

/// The model's tokenizer and chat template, read on a thread of their own while the weights load (a large vocabulary takes a quarter of a second and more to
/// parse, and no weight waits for it). What fails in them is said where they are asked for (`join`), after what fails in the load.
struct Words(std::thread::JoinHandle<crate::ffi::Result<(Tok, Option<Chat>)>>);

impl Words {
    /// `dir`'s, by its config `c`; the template `own` where the release's files give none, the operator's `file` where one is given.
    fn read(dir: &Path, c: &ModelConfig, own: Option<&'static str>, file: Option<&Path>) -> Words {
        let (dir, c, file) = (dir.to_path_buf(), c.clone(), file.map(Path::to_path_buf));
        Words(std::thread::spawn(move || Ok((Tok::load_with(&dir, &c)?, Chat::serving(&dir, own, file.as_deref())?))))
    }

    fn join(self) -> Done<(Tok, Option<Chat>)> {
        self.0.join().unwrap_or_else(|p| std::panic::resume_unwind(p)).map_err(cannot)
    }
}

/// (`load_lossy`, whose moving line may still be there.)
fn load_at(a: &Args, layout: Layout, served: &str, ui: &RefCell<Ui>) -> Done<Loaded> {
    use crate::start::{self, lap};
    crate::runtime::context::Context::current().start.begin(crate::ops::start());
    lap(start::PROGRAM);
    let (t0, started) = (Instant::now(), crate::monitor::clock());
    let model = a.need(1, "MODEL")?.to_string();
    // (`--image-pixels N`: the most pixels an image is resized to, where the model reads images; before the model loads its tower)
    if let Some(p) = a.flag("image-pixels") {
        let n = p
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| Refusal::new(format!("--image-pixels {p}: a number of pixels"), "As --image-pixels 1048576"))?;
        let _ = crate::dynamic::images::MAX_PIXELS.set(n);
    }
    let replaces = crate::runtime::context::Context::current().weights.on();
    // (no GPU here, or --device cpu: the CPU backend)
    if on_cpu(a)? {
        if replaces {
            return Err(no_new_weights("the model runs on the processor or a Mac's GPU"));
        }
        return load_cpu(a, layout, served, ui);
    }
    match dynamic_family(&model) {
        Some(family) if lossy_route(family, layout) => hb_dir_at(&model, layout)?,
        Some(family) => return load_dynamic(a, &model, family, hb_level(&model, layout), served, ui),
        None => {}
    }
    let name = said_name(&model);
    if crate::dynamic::span::wanted(a) {
        return Err(not_across(&name));
    }
    let (gpu, gpus) = gpus_pick(a)?;
    lap(start::GPU);
    if let Some(r) = machine::gpu_refusal(&gpu, std::env::consts::ARCH) {
        return Err(r);
    }
    // (the LoRA adapters asked for, read and held to plain LoRA before the model is: a bad one is said before a long load)
    let adapters = lora_asked(a, served)?;
    // (the directory made ready, as `glyd prepare` makes it: downloaded, packed once)
    let (dir, packed, layout) = level_dir(a, &model, layout_for(&model, layout), &gpu, &gpus, ui)?;
    crate::runtime::context::Context::current().rest.dir.set(dir.clone());
    // (an embedding model or a reranker: known before the load, which then readies nothing for a reply, neither drafting nor its first reply timed)
    embedding_of(&model, &dir, served)?;
    say_rounded(&name, &dir, ui);
    say_no_template(a, &name, &dir, None, ui);
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).ok();
    // (the directory's config.json parsed once: the plan's, and the report's after the load; with its files' tensors where no builder takes it)
    let c = dir_config(&dir, &name)?;
    lap(start::FILES);
    let words = Words::read(&dir, &c, None, template_file(a));
    let plan = plan_level(a, &model, layout, &c, read("generation_config.json").as_deref(), &gpu, &gpus, packed.as_deref())?;
    lap(start::PLAN);
    if replaces {
        let cached = packed.is_none() && saves_experts(&c, layout);
        if let Some(why) = plan_fixed(&plan, &dir, &model, layout).or(cached.then_some("its experts' packs are kept in the cache")) {
            return Err(no_new_weights(why));
        }
    }
    // (the GPUs the plan's stages are on, where its layers are cut: `open_lossy` opens them)
    let used: Vec<&Gpu> = match &plan.spread {
        Some(sp) => gpus.iter().filter(|g| sp.devices.contains(&g.ordinal)).collect(),
        None => vec![&gpu],
    };
    // (a level that holds some parts of the model in another layout: the bits a weight are what its bytes come to, without the tables read by rows, which `bf16` leaves out too)
    let split = crate::parts::said(Some(&dir), &c, layout, plan.rest).map(|s| format!("not lossless: {s}"));
    let held = source_held(&dir, layout);
    // (nor with a table the plan has on the GPU, lossless whatever the level: its bytes in bf16 beside `bf16`)
    let tables = plan.embed + plan.layered;
    let whole = plan.bf16 + (tables as f64 * 16.0 / bits(Layout::Tiered)) as u64;
    let bits = if split.is_some() || held { (plan.weights - plan.tables - tables) as f64 * 16.0 / plan.bf16 as f64 } else { bits(layout) };
    let on_gpu = plan.weights_on_gpu();
    // (a directory made of a quantized GGUF file or a quantized checkpoint: its weights are the file's, decoded, never the release's)
    let source = crate::quantized::lossy_source(&dir.to_string_lossy()).or_else(|| crate::quantized::lossy_source(&model));
    let lossy = source.as_ref().map(|(_, kind)| {
        let how = if held { "its large matrices as the file has them" } else { "decoded" };
        format!("every weight is the quantized {kind}'s, {how}: as lossy as the {}", if *kind == "GGUF file" { "file" } else { "checkpoint" })
    });
    // (a GGUF file in a converter's merged form: its weights are the file's, in that form, never the release's)
    let merged = crate::gguf::merged_of(&dir.to_string_lossy()).or_else(|| crate::gguf::merged_of(&model));
    let lossy = match (&merged, lossy) {
        (Some(m), Some(l)) => Some(format!("{l}; {}", crate::gguf::merged_words(m))),
        (Some(m), None) => Some(format!("every weight is the GGUF file's; {}", crate::gguf::merged_words(m))),
        (None, l) => l,
    };
    // (a release in 32-bit floats or float16: each matrix is rounded to bf16 as it is read, and what is packed is that)
    let rounded = rounded_from(&dir).map(|f| format!("every weight is the original's {f} rounded to bf16"));
    let exact = match layout {
        Layout::Tiered if lossy.is_some() => lossy.as_deref().unwrap_or_default(),
        // (a model recognised from its files: its weights are the release's, and nothing more is claimed of what is computed with them)
        Layout::Tiered if c.recognised() => RECOGNISED_WEIGHTS,
        Layout::Tiered if rounded.is_some() => rounded.as_deref().unwrap_or_default(),
        Layout::Tiered => "lossless: every weight is the original's",
        Layout::Int4H => "the QAT checkpoint's weights bit for bit",
        _ if split.is_some() => split.as_deref().unwrap_or_default(),
        _ => "not lossless",
    };
    ui.borrow_mut().line(&format!(
        "{name}: about {} on the GPU at the {} level (about {bits:.1} bits per weight, {exact}), in place of {} of bf16.",
        gib(on_gpu),
        level_name(layout),
        gib(whole)
    ));
    if c.recognised() {
        ui.borrow_mut().note(&format!("{name}: {}.", crate::runtime::generic::LABEL));
    }
    if plan.experts.is_some() && held {
        ui.borrow_mut().line("Its experts are in the computer's memory unpacked to 16 bits: they are not held there as the file has them yet.");
    }
    if let Some(c) = plan.experts {
        let held = if c.ram < c.host_bytes() {
            format!("{} of experts in the computer's memory, {} read from the disk as needed", gib(c.ram), gib(c.disk_bytes()))
        } else {
            format!("all of them are in the computer's memory ({})", gib(c.host_bytes()))
        };
        ui.borrow_mut().line(&format!("{} experts of {} a layer are on the GPU, chosen as the router asks for them; {held}.", c.slots, c.experts));
    }
    match plan.spread.as_ref() {
        // (a dense model larger than the GPU's memory, #636: every token reads these layers whole over the link)
        Some(sp) if sp.dense_only() => ui.borrow_mut().line(&format!(
            "The last {} layers' matrices ({}) are in the computer's memory, each copied to the GPU before it runs, for every token: slower than the \
             model whole on the GPU.",
            sp.dense,
            gib(sp.dense_bytes)
        )),
        Some(sp) => {
            let nl = c.layers().unwrap_or(0);
            let b: Vec<usize> = std::iter::once(0).chain(sp.cuts.iter().copied()).chain(std::iter::once(nl)).collect();
            let stages: Vec<String> = sp.devices.iter().zip(b.windows(2)).map(|(d, w)| format!("layers {}..{} on GPU {d}", w[0], w[1])).collect();
            // (the stages hold the plan's users, each a sequence of its own, or one sequence at a time)
            let seqs = if plan.users > 1 { format!("{} users' sequences at once", plan.users) } else { "one sequence at a time".to_string() };
            ui.borrow_mut().line(&format!("Its layers in stages, {seqs}: {}.", stages.join(", ")));
        }
        None => {}
    }
    ui.borrow_mut().line(&format!("Plan: {}.", plan.text()));
    if let Some(faster) = faster_words(layout, &dir, &gpu, &plan) {
        ui.borrow_mut().line(&faster);
    }
    if let Some(n) = machine::cuda12_note(gpu.driver, crate::dev::has_kernels12()) {
        ui.borrow_mut().line(&format!("Note: {n}"));
    }
    // (how the weights are read and held: --load-mode, chosen for where the plan puts them)
    let devices: Vec<i32> = used.iter().map(|g| g.ordinal).collect();
    crate::kept::open(a, &dir, &devices)?;
    for l in crate::load_mode::begin(a, &plan, &devices, &|l| ui.borrow_mut().moving(l))? {
        ui.borrow_mut().line(&l);
    }
    // (a load a program watches counts its allocations against the plan's: src/load_watch.rs; so does the line)
    crate::load_watch::expect_gpu(on_gpu + plan.kv);
    ui.borrow_mut().moving_of(&loading_status(&name, packed.is_some()), Some(Box::new(crate::load_watch::on_the_gpu)));
    let opened = open_lossy(a, &plan, &dir, &c, &gpu, &name, ui);
    crate::load_mode::finish(&dir);
    lap(start::EXECUTOR);
    if let Some(l) = crate::stream::read_line(&dir) {
        ui.borrow_mut().line(&l);
    }
    let (mut e, bytes, vocab) = opened?;
    crate::kept::done().iter().chain(&server::share::loaded(a, &dir)).for_each(|l| ui.borrow_mut().line(l));
    lora_on(&mut *e, &dir, &c, adapters, served, ui)?;
    loaded_report(&model, &c, &plan, &used, if plan.spread.is_some() { 0 } else { bytes as u64 });
    crate::tune::started(a, &dir, &gpu.name).iter().for_each(|l| ui.borrow_mut().line(l));
    // (the model's first load on this GPU: a reply timed, its speeds measured here from then on)
    crate::plan::first_use(&mut *e, vocab);
    lap(start::TIMED);
    let (tok, chat) = words.join()?;
    lap(start::TOKENIZER);
    let mut defaults = sampler::generation_defaults(&dir);
    sampling_defaults(a, &mut defaults)?;
    // (served, the users it holds are said once its step is made: `serve_lossy`)
    let distinct = used.iter().map(|g| g.ordinal).collect::<std::collections::BTreeSet<_>>().len();
    let on = if distinct > 1 { format!("{distinct} GPUs") } else { format!("the {}", used.first().map_or(gpu.name.as_str(), |g| g.name.as_str())) };
    crate::plan::note_start(t0.elapsed().as_secs_f64());
    let line = format!(
        "Ready in {}: {name} on {on}, {}, {} tokens of context{}.",
        fmt_time(t0.elapsed().as_secs_f64()),
        weights_said(bytes as u64, on_gpu),
        plan.context,
        if served.is_empty() { ", one user at a time" } else { "" }
    );
    // (what /v1/glyd/info says of it, where it is served)
    let info = (!served.is_empty()).then(|| {
        let (held, lossless) = (e.held(), matches!(layout, Layout::Tiered | Layout::Int4H) && !c.recognised());
        let weights = format!("{} level: about {bits:.1} bits per weight, {exact}", level_name(layout));
        let mut about = about(served, &dir, requested(served, a.has("lossy")), level_name(layout), lossless, &weights, held.as_ref(), Some(&gpu));
        let first = used.first().map_or(gpu.ordinal, |g| g.ordinal);
        about.push(("costs", crate::costs::served(&dir, &c, served, requested(served, a.has("lossy")), e.capacity(), plan.chunk, held, first)));
        server::Info { about, gpu: Some(first), held, concurrency: 1, window: e.capacity(), refused: &[], started }
    });
    Ok((e, tok, chat, defaults, vocab, line, info))
}

/// The LoRA adapters `serve` is asked for (`--lora NAME=PATH_OR_REPO`, given once an adapter; a variant's `ADAPTER` comes as one under the variant's
/// name: src/variant.rs `serve_args`), each found (a Hub id downloaded) and held to plain LoRA (src/lora.rs), before the model loads, with how many the
/// GPU and the host hold (`--max-loras`, `--max-cpu-loras`). `served`: the name served (empty: `run`, which takes none). None asked: none.
fn lora_asked(a: &Args, served: &str) -> Done<(Vec<crate::lora::Adapter>, crate::lora::Pool)> {
    let asked = a
        .flags
        .iter()
        .filter(|(k, _)| k == "lora")
        .map(|(_, v)| crate::lora::parse_asked(v.as_deref().unwrap_or("")))
        .collect::<std::result::Result<Vec<_>, String>>()
        .map_err(|e| Refusal::new(e, "As --lora NAME=PATH (a PEFT adapter's directory) or --lora NAME=ORG/REPO (a Hub id), once an adapter"))?;
    let pool = crate::lora::Pool::of(a).map_err(|e| {
        Refusal::new(
            e,
            "As --max-loras N, --max-cpu-loras N and --lora-min-slot-ms MS: how many adapters the GPU and the host hold, and how long one stays in its slot",
        )
    })?;
    let mut asked = asked;
    // (the directory adapters are loaded from while the server runs, by name, #179: those in it as the server starts are served from the start, and the
    // adapters' stacks on the GPU are made for their modules and ranks)
    if let Some(d) = a.flag("lora-dir") {
        let fix = "Give the directory that holds the adapters, each as NAME/adapter_config.json and NAME/adapter_model.safetensors";
        if served.is_empty() {
            return Err(Refusal::new(
                "--lora-dir: adapters are served (glyd serve), where a request names one as its model",
                "glyd serve MODEL --lora-dir DIR",
            ));
        }
        let dir = std::fs::canonicalize(d).ok().filter(|p| p.is_dir()).ok_or_else(|| Refusal::new(format!("--lora-dir {d}: not a directory"), fix))?;
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .map_err(|e| Refusal::new(format!("--lora-dir {d}: {e}"), fix))?
            .flatten()
            .filter_map(|e| e.file_name().to_str().map(str::to_string))
            .filter(|n| crate::server::kvfile::valid_name(n) && [crate::lora::CONFIG, crate::lora::WEIGHTS].iter().all(|f| dir.join(n).join(f).is_file()))
            .collect();
        names.sort();
        for n in names {
            if !asked.iter().any(|x| x.name == n) {
                asked.push(crate::lora::Asked { source: dir.join(&n).display().to_string(), name: n });
            }
        }
        if asked.is_empty() {
            return Err(Refusal::new(
                format!("--lora-dir {d}: no adapter in it, and none given with --lora: the adapters' stacks on the GPU are made as the server starts, for the modules and ranks of the adapters it starts with"),
                "Put an adapter in the directory (NAME/adapter_config.json and NAME/adapter_model.safetensors) before the server starts, or give one with --lora",
            ));
        }
        if asked.len() > crate::lora::MOST_SERVED {
            return Err(Refusal::new(format!("--lora-dir {d}: {} adapters, past the {} a server serves", asked.len(), crate::lora::MOST_SERVED), fix));
        }
        let _ = crate::runtime::context::Context::current().lora_dir.set(dir);
    }
    if asked.is_empty() {
        return Ok((Vec::new(), pool));
    }
    if served.is_empty() {
        return Err(Refusal::new("--lora: adapters are served (glyd serve), where a request names one as its model", "glyd serve MODEL --lora NAME=PATH"));
    }
    if crate::dynamic::exact() {
        return Err(Refusal::new(crate::dynamic::adapters::EXACT_WITH_ADAPTERS, "Leave out --exact-replies"));
    }
    if let Some(x) = asked.iter().find(|x| x.name == served && crate::variant::served().is_none_or(|v| v.name != x.name)) {
        return Err(Refusal::new(format!("--lora {}: the model served has that name", x.name), "Give the adapter a name of its own: --lora NAME=PATH"));
    }
    crate::lora::read_all(&asked, pool.sized(asked.len()).1)
        .map(|set| (set, pool))
        .map_err(|e| Refusal::new(e, "--lora takes a PEFT LoRA adapter: a directory of adapter_config.json and adapter_model.safetensors, or its Hub id"))
}

/// The adapters `lora_asked` read, placed on the engine `e` loaded from `dir` (config `c`), and said to its server (`Context::adapters`: what `/v1/models`
/// lists beside the model, what a request's `model` selects, what `/v1/glyd/info` names). The default for a request that names none is the base model, or
/// the variant's own adapter where `glyd serve VARIANT` serves one.
fn lora_on(e: &mut dyn Gen, dir: &Path, c: &ModelConfig, asked: (Vec<crate::lora::Adapter>, crate::lora::Pool), served: &str, ui: &RefCell<Ui>) -> Done<()> {
    let (set, pool) = asked;
    if set.is_empty() {
        return Ok(());
    }
    e.adapt(dir, c, &set, pool).map_err(cannot)?;
    let (gpu, host) = pool.sized(set.len());
    if gpu < set.len() || host < set.len() {
        ui.borrow_mut().line(&format!(
            "LoRA adapters: {gpu} of the {} on the GPU at once (--max-loras), each there {} ms at least (--lora-min-slot-ms), {host} in the computer's memory (--max-cpu-loras); a request whose adapter is in no slot waits for one, the others read again on a thread of their own.",
            set.len(),
            pool.hold.as_millis()
        ));
    }
    let list: Vec<crate::lora::Served> = set.iter().map(crate::lora::Served::of).collect();
    // (the adapters as read let go, the host's packed copies kept: the memory freed given back, so that what stays is --max-cpu-loras adapters')
    drop(set);
    crate::os::trim_heap();
    let default = crate::variant::served()
        .filter(|v| v.adapter.is_some() && v.name == served)
        .and_then(|v| list.iter().position(|x| x.name == v.name))
        .map_or(0, |k| k as u32 + 1);
    for x in &list {
        ui.borrow_mut().line(&format!(
            "LoRA adapter {} ({}): rank {}, alpha {}{}, {} modules, {:.1} MiB on the GPU{}.",
            x.name,
            crate::os::tilde(Path::new(&x.source)),
            x.rank,
            x.alpha,
            if x.rslora { " (rsLoRA)" } else { "" },
            x.modules,
            x.bytes as f64 / (1u64 << 20) as f64,
            if default > 0 && list[default as usize - 1].name == x.name {
                format!("; every request to {served} runs with it")
            } else {
                format!("; a request runs with it where its model is {}", x.name)
            }
        ));
    }
    let _ = crate::runtime::context::Context::current().adapters.set(crate::lora::Set { list, default });
    Ok(())
}

/// Whether a run loads on the CPU backend (src/runtime/cpu.rs): `--device cpu`; or no `--device` and no GPU here (no NVIDIA driver, or one that shows no
/// GPU). `--device gpu` is a GPU's run, refused as one where there is none.
pub(crate) fn on_cpu(a: &Args) -> Done<bool> {
    Ok(match crate::plan::device_asked(a)? {
        Some(d) => d.in_host(),
        None => no_gpu_here(),
    })
}

/// No GPU here: no driver to ask, or one that shows none (`Error::no_gpu`). A driver that answers with an error is a GPU's problem, said by the GPU's
/// path. The contexts the look made are let go (the load makes its own).
pub(crate) fn no_gpu_here() -> bool {
    match Dev::probe_all() {
        Ok(gpus) => {
            gpus.iter().for_each(|g| Dev::release(g.ordinal));
            gpus.is_empty()
        }
        Err(e) => e.no_gpu(),
    }
}

/// The line that says a model runs on the CPU backend: in plain words what a Mac's GPU lacks for it (`lacks`), where that is why, else `why`.
fn on_the_cpu_line(name: &str, lacks: Option<&str>, why: &str) -> String {
    match lacks {
        Some(l) => format!("{name} runs on the processor, which is slower: {l}."),
        None => format!("{name} runs on {} ({why}).", crate::runtime::cpu::SLOW_WORDS),
    }
}

/// The directory of a pre-packed repo's files (`levels::repo_level`), which are packs at `layout` already; refused in words where they are not.
fn pack_of_repo(name: &str, dir: PathBuf, layout: Layout) -> Done<PathBuf> {
    match v7_layout(&dir.to_string_lossy())? {
        Some(have) => v7_level(name, Some(have), Some(layout)).map(|_| dir),
        None => Err(Refusal::unsupported(
            format!("{name}: its files are not packs that this Glyd reads"),
            "Name the model and its level instead, as glyd ls lists them",
        )),
    }
}

/// MODEL in the computer's memory: on a Mac's GPU where the Metal backend runs it (src/runtime/metal), else on the CPU backend (src/runtime/cpu.rs),
/// where no GPU was found or `--device` asks for it. At penguin the release's own files as stored; at a lossy level its packs, multiplied as they are on
/// the Mac's GPU, decoded to bf16 on the CPU (hummingbird is an NVIDIA GPU's: refused, naming the run that loads it). Planned in the computer's memory
/// before anything is downloaded (`plan::cpu_fit`: its weights, a sequence's keys and values in f32, the server's own and the margin kept for the system),
/// and refused where it does not fit; a model whose description the reference does not run is refused in its loader's words. The engine, its tokenizer,
/// chat template and sampling defaults, its vocabulary, the line that says it is ready, and what /v1/glyd/info says of it served as `served`.
fn load_cpu(a: &Args, layout: Layout, served: &str, ui: &RefCell<Ui>) -> Done<Loaded> {
    // (the CPU backend runs no LoRA adapter: `--lora`, and a variant's ADAPTER, which comes as one, are refused in words before anything is read; left
    // out, a request that named the adapter ran the model without it and nothing said so)
    if a.flags.iter().any(|(k, _)| k == "lora") {
        return Err(Refusal::unsupported(CPU_NO_ADAPTERS, "Serve the adapters on an NVIDIA GPU: glyd serve MODEL --lora NAME=PATH"));
    }
    // (nor does it, or a Mac's GPU, give the model's files to other computers: refused here too, as a server that shares nothing says so to nobody but the computers that ask it)
    if a.has("share-weights") {
        return Err(Refusal::unsupported(CPU_SHARES_NOTHING, CPU_READS_SHARED));
    }
    // (a GPU of AMD's that is here and would run it, but for one step)
    if a.flag("device").is_none() {
        if let Some((what, fix)) = crate::amd::state().step() {
            ui.borrow_mut().line(&format!("This computer has {what}: the model runs on the processor for now. {fix}."));
        }
    }
    let (t0, started) = (Instant::now(), crate::monitor::clock());
    let model = a.need(1, "MODEL")?.to_string();
    let name = said_name(&model);
    let base = levels::split_tag(&model).0.to_string();
    // (a saved directory, glyd-v7: at its own level, or the one asked if it is the same; its packs are decoded on the CPU, as a lossy level's are)
    let saved = v7_layout(&model)?;
    let layout = match saved {
        Some(have) => v7_level(&model, Some(have), Some(layout).filter(|&l| l != Layout::Tiered))?.unwrap_or(have),
        None => layout,
    };
    if layout == Layout::Hummingbird {
        return Err(Refusal::unsupported(
            format!("{name} at the hummingbird level on the CPU: {}", crate::plan::CPU_NO_HUMMINGBIRD),
            format!("Run it at another level on the CPU: glyd run {base}:wren --device cpu; :hummingbird runs on an NVIDIA GPU"),
        ));
    }
    // (a lossy level, or a saved directory at penguin: its packs, made here or taken from the cache or the Hub, decoded to bf16 as the model loads)
    let packed = saved.is_some() || layout != Layout::Tiered;
    // (--cpu-threads: the most threads a product takes, the computer's cores where it is not given; no bit of a reply depends on it)
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = match a.flag("cpu-threads") {
        None => cores,
        Some(v) => v
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| Refusal::new(format!("--cpu-threads {v}: not a number of threads"), format!("--cpu-threads {cores} (this computer's cores)")))?,
    };
    let c = model_config(&model)?;
    let fam = cpu_takes(&name, &c)?;
    let sh = crate::plan::shape_of(&model, &c).map_err(|e| Refusal::unsupported(format!("{name}: {e}"), ""))?;
    let asked = match a.flag("context").or(a.flag("ctx")) {
        Some(v) => Some(v.trim().parse::<usize>().map_err(|_| Refusal::new(format!("--context {v}: not a number of tokens"), "--context 4096"))?),
        None => None,
    };
    crate::support::context_check(&name, fam, sh.max_ctx, asked)?;
    let most = sh.max_ctx.min(fam.max_ctx.unwrap_or(usize::MAX));
    // (a Mac's GPU where it runs the model at the level: the Metal backend, planned within the GPU's working-set limit)
    let metal = crate::plan::metal_choice(a, &c, crate::plan::HostWeights::of(layout, saved.is_some(), true))?;
    // (exact replies: a Mac's GPU holds them, checked as the model loads (`MetalModel::take_exact`); the CPU backend has nothing that does, and is refused here
    // before anything is downloaded or packed)
    if a.has("exact-replies") && metal.is_none() {
        return Err(exact_not_held("the CPU backend"));
    }
    let held = crate::plan::HostWeights::of(layout, saved.is_some(), metal.is_some());
    let free = crate::offload::host_memory().unwrap_or(8 << 30);
    let free = metal.as_ref().map_or(free, |g| crate::runtime::metal::budget(g, free));
    // (`serve --users N`: N sequences at once, a slot each, their keys and values each their own; `run` has one)
    let users = if a.pos.first().is_some_and(|c| c == "serve") { users_of(a)? } else { 1 };
    // (an MLX checkpoint read as stored: its codes' bytes; another directory's tensors are looked at below, once its files are here)
    let native = Some(Path::new(&base)).filter(|p| metal.is_some() && !packed && crate::quantized::native_held(p).is_some());
    let made = Some(Path::new(&base)).filter(|p| native.is_some() || !packed && crate::quantized::lossy_source(&p.to_string_lossy()).is_some());
    let sh = if metal.is_some() { crate::plan::metal_shape(&sh, &c, made) } else { sh };
    let fit = crate::plan::cpu_fit_at(&sh, free, asked, most, held, users).map_err(|why| crate::plan::cpu_refusal(&name, &why, asked, users))?;
    // (a Mac whose GPU does not run this model or level: which part of it, in words)
    let lacks = match crate::plan::device_asked(a)? {
        None if metal.is_none() => crate::plan::metal_lacks(&c, crate::plan::HostWeights::of(layout, saved.is_some(), true)),
        _ => None,
    };
    let why = match crate::plan::device_asked(a)? {
        Some(crate::plan::RunsOn::Cpu) => "--device cpu".to_string(),
        // (a driver without a GPU may be a GPU that is lost: its words are said)
        _ => match Dev::count() {
            Err(e) if e.kind == crate::ffi::Kind::NoGpu => format!("no GPU was found: {}", e.msg),
            _ => "no GPU was found".to_string(),
        },
    };
    match &metal {
        Some(g) => {
            ui.borrow_mut().line(&format!("{name} runs on the Metal backend of the {} (its own kernels).", g.name));
            if crate::plan::slow_on_apple(&g.name, &sh, fit.weights) {
                ui.borrow_mut().line(&crate::plan::slow_words(&name));
            }
        }
        None => ui.borrow_mut().line(&on_the_cpu_line(&name, lacks.as_deref(), &why)),
    }
    // (a directory made of a quantized GGUF file or checkpoint: its weights are the file's, decoded, as lossy as it is, never the release's)
    let line = match packed {
        _ if metal.is_some() => {
            let fit = fit.text().replace("the computer's memory", "the unified memory");
            match packed {
                true => format!("Plan: {} on the Metal backend, its packs multiplied as they are: {fit}.", level_name(layout)),
                false => host_plan_line(crate::quantized::lossy_source(&base).as_ref(), "the Metal backend", native.is_some(), &fit),
            }
        }
        true => cpu_level_line(level_name(layout), &fit.text()),
        // (a directory made of a quantized GGUF file or checkpoint: its weights are the file's, decoded, as lossy as it is, never the release's)
        false => host_plan_line(crate::quantized::lossy_source(&base).as_ref(), "the CPU", false, &fit.text()),
    };
    ui.borrow_mut().line(&line);
    // (the release's own directory: here, in the cache, else downloaded, the disks checked first)
    let release = |ui: &RefCell<Ui>| -> Done<PathBuf> {
        if Path::new(&base).join("config.json").exists() {
            return Ok(PathBuf::from(&base));
        }
        match store::held(&base)? {
            Some(s) => Ok(s.dir),
            None => {
                let (hub, remote, wanted) = store::hub_plan_as(&base, ui, true)?;
                first_run_checks(&name, 0, Layout::Tiered, None, None, hub.missing(&remote, &wanted))?;
                store::download(&hub, &remote, &wanted, &base, ui)?;
                Ok(Source::find(&base).map_err(cannot)?.dir)
            }
        }
    };
    let dir = match (saved, packed) {
        (Some(_), _) => PathBuf::from(&model),
        (None, false) => release(ui)?,
        // (a lossy level: the pack in the cache or the Hub's pre-packed repo, else packed here from the release's files, once, into the cache, as a GPU's
        // first run packs it)
        (None, true) => {
            match if crate::stream::is(Path::new(&base)) { crate::stream::packed(a, &base, layout, ui)? } else { pre_packed(&base, layout, None, ui)? } {
                Some(d) => d,
                None if crate::stream::is(Path::new(&base)) => PathBuf::from(&base),
                // (a pre-packed repo by its own name, as the service and /v1/models name it: its files are the packs)
                None if levels::repo_level(&base).is_some() => pack_of_repo(&name, release(ui)?, layout)?,
                None => {
                    let src = release(ui)?;
                    // (by its Hub name where it has one, as a GPU's first run names its pack in the cache)
                    let s = Source::find(&base).or_else(|_| Source::find(&src.to_string_lossy())).map_err(cannot)?;
                    let cfg = crate::runtime::config::ModelConfig::load(&s.dir).map_err(cannot)?;
                    store::pack(&s, &base, &cfg, layout, fit.weights, ui)?
                }
            }
        }
    };
    crate::runtime::context::Context::current().rest.dir.set(dir.clone());
    // (an embedding model or a reranker: its pooling from the release's files, its inputs run whole by the reference, read both ways where it reads so)
    embedding_of(&model, &dir, served)?;
    say_rounded(&name, &dir, ui);
    say_no_template(a, &name, &dir, None, ui);
    let cd = dir_config(&dir, &name)?;
    ui.borrow_mut().moving(&loading_status(&name, packed));
    crate::runtime::reference::set_threads(threads);
    // (the Apple GPU: the model's weights on it, a slot's keys and values for each user)
    if let Some(g) = &metal {
        // (the release's own tensors: a matrix stored F16 or F32 is held as f32, twice what a config that said bf16 was planned at: planned again, and
        // refused where it no longer fits)
        if !packed && sh.release_bits <= 16.0 && crate::runtime::metal::wide_matrices(&dir) == Some(true) {
            let wide = crate::plan::Shape { release_bits: 32.0, ..sh.clone() };
            crate::plan::cpu_fit_at(&wide, free, Some(fit.context), most, held, users)
                .map_err(|why| crate::plan::cpu_refusal(&name, &why, Some(fit.context), users))?;
        }
        let e = crate::runtime::metal::load(&dir, &cd, fit.context, users)
            .map_err(|e| Refusal::unsupported(format!("{name} on the Metal backend: {}", e.msg), "Run it on the CPU backend: --device cpu"))?;
        let held = e.held();
        let tok = Tok::load_with(&dir, &cd).map_err(cannot)?;
        let chat = Chat::serving(&dir, None, template_file(a)).map_err(cannot)?;
        let mut defaults = sampler::generation_defaults(&dir);
        sampling_defaults(a, &mut defaults)?;
        let line = format!(
            "Ready in {}: {name} on the {} (Metal), {} of weights in its unified memory, {} tokens of context, {}.",
            fmt_time(t0.elapsed().as_secs_f64()),
            g.name,
            gib(held.as_ref().map_or(0, |h| h.weights)),
            fit.context,
            match users {
                1 => "one user at a time".to_string(),
                n => format!("{n} users at once (their steps share the GPU's passes)"),
            }
        );
        let info = (!served.is_empty()).then(|| {
            let level = level_name(layout);
            let weights = match packed {
                false => "penguin level: the release's weights as stored (lossless), on the Metal backend".to_string(),
                true => format!("{level} level: its packs as saved, on the Metal backend"),
            };
            let mut about = about(served, &dir, requested(served, a.has("lossy")), level, !packed, &weights, held.as_ref(), None);
            on_metal(&mut about, &g.name);
            server::Info { about, gpu: None, held, concurrency: users, window: fit.context, refused: &[], started }
        });
        let vocab = cd.num("vocab_size").unwrap_or(0);
        return Ok((e, tok, chat, defaults, vocab, line, info));
    }
    let e = match packed {
        true => crate::runtime::cpu::CpuModel::load_saved(&dir, &cd, fit.context, threads),
        false => crate::runtime::cpu::CpuModel::load(&dir, &cd, fit.context),
    }
    .map_err(|e| Refusal::unsupported(format!("{name} on the CPU backend: {}", e.msg), ANOTHER_ON_CPU))?;
    let mut e = e;
    e.set_users(users);
    let (bytes, vocab) = (e.weights_bytes(), e.vocab());
    let tok = Tok::load_with(&dir, &cd).map_err(cannot)?;
    let chat = Chat::serving(&dir, None, template_file(a)).map_err(cannot)?;
    let mut defaults = sampler::generation_defaults(&dir);
    sampling_defaults(a, &mut defaults)?;
    let line = format!(
        "Ready in {}: {name} on the CPU ({threads} threads), {} of weights in the computer's memory, {} tokens of context, {}.",
        fmt_time(t0.elapsed().as_secs_f64()),
        gib(bytes as u64),
        fit.context,
        match users {
            1 => "one user at a time".to_string(),
            n => format!("{n} users at once (each step runs their tokens one after another)"),
        }
    );
    let info = (!served.is_empty()).then(|| {
        let held = e.held();
        let level = level_name(layout);
        let weights = match packed {
            false => "penguin level: the release's weights as stored (lossless), on the CPU backend".to_string(),
            true => format!("{level} level: its packs decoded to bf16, on the CPU backend"),
        };
        let about = about(served, &dir, requested(served, a.has("lossy")), level, layout == Layout::Tiered, &weights, held.as_ref(), None);
        server::Info { about, gpu: None, held, concurrency: users, window: fit.context, refused: &[], started }
    });
    Ok((Box::new(e), tok, chat, defaults, vocab, line, info))
}

/// The plan line of a model in the computer's memory `on` the CPU backend or a Mac's GPU: penguin, lossless where the weights are the release's; where they
/// are a quantized GGUF file's or checkpoint's (`source`: `quantized::lossy_source`), decoded or held as stored (`native`), as lossy as it is, as the line
/// before it and `/v1/glyd/info` say.
fn host_plan_line(source: Option<&(String, &'static str)>, on: &str, native: bool, fit: &str) -> String {
    match source {
        None => format!("Plan: penguin (lossless) on {on}: {fit}."),
        Some((q, kind)) => {
            let what = if *kind == "GGUF file" { "file" } else { "checkpoint" };
            let how = if native { "as stored" } else { "decoded" };
            format!("Plan: penguin on {on}, the quantized {kind}'s weights ({q}) {how}, as lossy as the {what}: {fit}.")
        }
    }
}

/// The CPU backend's plan line at `level` from a save's packs (a lossy level's, or a saved directory's at penguin): the packs decoded to bf16, the level's
/// values with the reference's arithmetic.
fn cpu_level_line(level: &str, fit: &str) -> String {
    format!("Plan: {level} on the CPU, its packs decoded to bf16 (the level's values; held as bf16, so no smaller than penguin's): {fit}.")
}

/// What a refusal of a model on the CPU backend says to do instead.
const ANOTHER_ON_CPU: &str = "Run another model on the CPU, or this one on an NVIDIA GPU";

/// `--exact-replies` (or its variable, or the config file's key) for a model on `backend`, which nothing holds to it: a refusal, never a server that says
/// what no one checked.
fn exact_not_held(backend: &str) -> Refusal {
    Refusal::unsupported(
        format!(
            "exact replies (--exact-replies) are not held on {backend}: nothing there checks that a reply has the same bits beside other requests as alone"
        ),
        "Leave out --exact-replies (GLYD_EXACT_REPLIES, or exact_replies in the config file)",
    )
}

/// `--lora` on the CPU backend, refused (`load_cpu`).
const CPU_NO_ADAPTERS: &str = "--lora: the CPU backend runs no LoRA adapter yet (a request that named one would run the model without it)";

/// `--share-weights` on the CPU backend or a Mac's GPU, refused (`load_cpu`), and what to do instead.
const CPU_SHARES_NOTHING: &str =
    "--share-weights: only a server on an NVIDIA GPU gives its model's files to other computers yet, and this one would run on the processor or a Mac's GPU";
const CPU_READS_SHARED: &str = "Leave it out here, and share from a server on an NVIDIA GPU: one on the processor can read its weights from that, as glyd serve http://HOST:PORT/v1/glyd/weights --load-mode stream";

/// The line of a pack whose routers' choice biases an earlier glyd rounded, before it loads (`store::rounded_words`): it runs as it is.
fn say_rounded(name: &str, dir: &Path, ui: &RefCell<Ui>) {
    if let Some(line) = store::rounded_words(name, dir) {
        ui.borrow_mut().tell(&line);
    }
}

/// The line of a model that writes text and has no chat template, neither in its files nor of the family's (`own`) nor by `--chat-template`, before it loads: what
/// a chat is given to it as (`server::chat_text_of`), and what to do where it is a chat model whose folder lacks the file. A file that cannot be read is the load's to refuse.
fn say_no_template(a: &Args, name: &str, dir: &Path, own: Option<&'static str>, ui: &RefCell<Ui>) {
    // (an embedding model or a reranker writes no text)
    if crate::runtime::context::Context::current().embedding.get().is_none() {
        no_template(a, name, dir, own).iter().for_each(|l| ui.borrow_mut().line(l));
    }
}

fn no_template(a: &Args, name: &str, dir: &Path, own: Option<&'static str>) -> Option<String> {
    let none = template_file(a).is_none() && matches!(Chat::load_or(dir, own), Ok(None));
    none.then(|| {
        format!(
        "{name} has no chat template in its files: a chat reaches it as plain lines (user: ...), and requests with tools are refused. If it is a chat model, \
         a file of its release is missing from the folder: fetch the release whole (glyd pull ORG/NAME), or give the template with --chat-template FILE."
    )
    })
}

/// An embedding model's pooling, as its release's files say it (src/embed.rs): kept in the model's context, where `serve` answers `/v1/embeddings` and
/// Ollama's `/api/embed` with it and refuses a request for text; refused where nothing is served (`run`, which writes text). The release's own files are
/// read (the directory `model` names, or its download), and the level's directory `dir` where neither is there: a packed directory holds the top files alone.
fn embedding_of(model: &str, dir: &Path, served: &str) -> Done<()> {
    let source = match Path::new(model).join("config.json").exists() {
        true => PathBuf::from(model),
        false => Source::find(model).map(|s| s.dir).unwrap_or_else(|_| dir.to_path_buf()),
    };
    let Some(spec) = crate::embed::Spec::read(&source).map_err(cannot)? else { return Ok(()) };
    if served.is_empty() {
        let name = said_name(model);
        return Err(match spec.rank {
            Some(_) => Refusal::new(
                format!("{name} is a reranker: it scores documents and writes no text"),
                format!("Serve it and ask for its scores: glyd serve {model}, then POST /v1/rerank"),
            ),
            None => Refusal::new(
                format!("{name} is an embedding model: it gives vectors and writes no text"),
                format!("Serve it and ask for its vectors: glyd serve {model}, then POST /v1/embeddings"),
            ),
        });
    }
    let _ = crate::runtime::context::Context::current().embedding.set(spec);
    // (its images at the release's own size where `--image-pixels` says none: a vector is held against others made at that size)
    if let Some(n) = crate::vision::longest_edge_pixels(&source) {
        let _ = crate::dynamic::images::MAX_PIXELS.set(n);
    }
    Ok(())
}

/// The engine of a level's plan from the directory `dir`, on `gpu`, by the loader of its description's layer kinds (src/dynamic/split.rs `one_gpu`, chosen as the
/// dynamic route's loader is): everything it holds is the plan's (its context, its prompt chunk, its layout, its draft model where its loader takes one, its experts
/// the GPU does not hold in the form its loader keeps them, its sequences and their keys, values and states); nothing is sized here. The
/// engine, its weights' bytes and its vocabulary. A plan of stages (`LoadPlan::spread`) is opened as the dynamic route opens one (`split::open_plan`): each stage
/// its layers at the level on its GPU by the description's loader, the residual handed over between them, each stage's places of the experts where the plan has
/// them. `m`: the directory's config.json, parsed once (the plan's).
fn open_lossy(a: &Args, plan: &LoadPlan, dir: &Path, m: &ModelConfig, gpu: &Gpu, name: &str, ui: &RefCell<Ui>) -> Done<(Box<dyn Gen>, usize, usize)> {
    let o = crate::dynamic::Opts {
        ctx: plan.context,
        chunk: plan.pass.max(plan.chunk),
        part: plan.chunk,
        graph: true,
        device: gpu.ordinal,
        layout: Some(plan.layout),
    };
    let oom = |e: crate::ffi::Error| {
        if e.out_of_memory() {
            Refusal::unsupported(
                format!("the GPU ran out of memory loading {name} ({} were free at the start)", gib(gpu.free)),
                "Close programs that use the GPU (nvidia-smi lists them), or ask for less context: --context 4096",
            )
        } else {
            cannot(e.msg)
        }
    };
    // (the loader of the description's layer kinds, as the dynamic route's is chosen: src/dynamic/split.rs `one_gpu`)
    let d = crate::runtime::describe::describe_config(m).map_err(cannot)?;
    let one = crate::dynamic::split::one_gpu(&d).map_err(cannot)?;
    // (a dense model larger than its GPU, its last layers' matrices in the computer's memory (#636): one GPU's plan, which that loader loads where it keeps
    // the experts it is given in the expert cache's caching, the form that says those layers (`HbCaching::dense_only`))
    let dense_only = plan.spread.as_ref().filter(|s| s.dense_only() && one.kept == KeptIn::Cache).map(|s| s.dense);
    if plan.spread.is_some() && dense_only.is_none() {
        let offload = crate::offload::offload_args(a).map_err(|e| Refusal::new(e.msg, "--cpu-threads takes a number of threads: --cpu-threads 8"))?;
        let e = crate::dynamic::split::open_plan(dir, m, plan, offload).map_err(|e| {
            if e.out_of_memory() {
                Refusal::unsupported(
                    format!("a GPU ran out of memory loading {name} in stages"),
                    "Close programs that use the GPUs (nvidia-smi lists them), or ask for less context: --context 4096",
                )
            } else {
                cannot(e.msg)
            }
        })?;
        let vocab = crate::runtime::config::ModelConfig::load(dir).map_err(cannot)?.num("vocab_size").unwrap_or(0);
        return Ok((Box::new(e), plan.weights_on_gpu() as usize, vocab));
    }
    // (drafted where its loader takes a draft model and one is found: the big model checks every draft token, so the tokens are its own; greedy replies draft,
    // sampled ones step)
    let named = draft_dir(a, Some(dir));
    let block = named.as_deref().filter(|d| block_draft_kind(d));
    if let Some(d) = block.filter(|_| !one.blocks) {
        return Err(Refusal::unsupported(
            format!("{} guesses a block of tokens at once, and {name} has layers that are not run with such a draft model yet", drafter_said(d, dir)),
            "Run without it: --no-draft",
        ));
    }
    // (one that guesses beside a model that the GPU holds whole alone: the pass that checks a round's guesses takes every expert and every layer there. A server's plan has left it out and says so)
    let apart = block.filter(|_| plan.experts.is_some() || dense_only.is_some());
    if let Some(d) = apart.filter(|_| !matches!(plan.head, Head::Left(_))) {
        ui.borrow_mut().line(&format!(
            "Not loaded: {}, which guesses beside a model that the GPU holds whole. Part of {name} is in the computer's memory.",
            drafter_said(d, dir)
        ));
    }
    // (nor beside a model that a reply alone is not guessed for: `plan::sizing::level_of`)
    let served_only = block.filter(|_| apart.is_none() && plan.draft == 0 && plan.head == Head::None && a.pos.first().is_some_and(|c| c == "run"));
    if let Some(d) = served_only {
        ui.borrow_mut().line(&format!("Not loaded: {}, whose guesses beside {name} are made by a server: glyd serve.", drafter_said(d, dir)));
    }
    // (beside several users it follows them all, and guesses what rides in their steps: `Dyn::head_follows`; a block draft model beside one user too)
    let beside = plan.head.held().filter(|h| one.drafts || h.block);
    // (a block draft model's guesses a round: its whole block's, where no number is asked)
    let whole = || block.and_then(|d| ModelConfig::load(d).ok()).and_then(|c| crate::runtime::drafter::guesses_of(&c)).unwrap_or(8);
    let most = beside.map_or_else(whole, |h| h.guesses);
    let draft = named
        .clone()
        .filter(|d| apart.is_none() && (one.drafts || block.is_some()) && (plan.draft > 0 || beside.is_some()) && own_draft_kind(d))
        .map(|d| (d, a.num("draft-tokens", most).unwrap_or(most).clamp(1, if beside.is_some() { most } else { plan.chunk - 1 })));
    // (one made for another model is named before anything is loaded: where --draft asks for it the start ends here, and one that lies beside the model is left out. Several users' plan has left that one
    // out already, and says so itself)
    let found = named.clone().filter(|d| one.drafts && block.is_none() && own_draft_kind(d));
    let misfit = found.and_then(|at| Some((drafter_said(&at, dir), crate::dynamic::split::described_draft(&d, &at, m)?.err()?.msg)));
    if let Some((by, why)) = &misfit {
        let what = format!("{by} is not a draft model of {name}: {why}");
        if a.flag("draft").is_some() {
            return Err(Refusal::new(what, "--draft takes the draft model that was made for this model; --no-draft starts without one"));
        }
        if draft.is_some() {
            ui.borrow_mut().line(&format!("Not loaded: {what}. --draft DIR names the right one, and --no-draft leaves this one alone."));
        }
    }
    let draft = draft.filter(|_| misfit.is_none());
    // (a draft model of any family, where one is named or found beside the model and is not the row's own kind: the plan kept its memory)
    let other = named.clone().filter(|d| draft.is_none() && plan.draft > 0 && !own_draft_kind(d));
    // (a release's folder without the draft model its download would bring: planned for, and not there)
    if draft.is_none() && misfit.is_none() && other.is_none() && apart.is_none() && (plan.draft > 0 || beside.is_some()) {
        ui.borrow_mut()
            .line(&format!("No draft model lies beside {name}, though the plan has room for one: --draft DIR names it, --no-draft plans without one."));
    }
    // (the draft model by its name; what a server's guesses for all its users is said below, once the engine is there)
    let drafter = draft.as_ref().map(|(d, _)| drafter_said(d, dir));
    if let (Some(by), Some((_, k)), None) = (&drafter, &draft, beside) {
        ui.borrow_mut().line(&format!("Drafting with {by} ({k} tokens a round; --no-draft runs without it)."));
    } else if let Some(d) = block.filter(|_| draft.is_none() && plan.head.held().is_some()) {
        let by = drafter_said(d, dir);
        ui.borrow_mut().line(&format!(
            "Not loaded for {} users: {by}, which guesses for one at a time beside {name}. The model's own draft head guesses for them all.",
            plan.users
        ));
    } else if let Some(left) =
        draft_left(a, dir, crate::dynamic::takes_every_guess(crate::fold::gpu_code((crate::vendor::here().like)(gpu.cc), &gpu.name), gpu.sms))
            .filter(|_| one.drafts)
    {
        ui.borrow_mut().line(&left);
    }
    let store = ExpertStore::new();
    let experts = match one.kept {
        KeptIn::Gpu => None,
        // (the experts the GPU does not hold whole in the expert cache of the plan's places, every one in the computer's memory at the level: src/tiering.rs)
        KeptIn::Cache => match (plan.experts, dense_only) {
            (Some(c), _) => {
                let offload = crate::offload::offload_args(a).map_err(|e| Refusal::new(e.msg, "--cpu-threads takes a number of threads: --cpu-threads 8"))?;
                // (a hummingbird directory's experts the computer's memory does not hold, read from its expert files as the router asks: src/hbg_store.rs)
                let ram = (plan.level == "hummingbird" && c.ram < c.host_bytes()).then(|| crate::offload::HostMemory { bytes: c.ram, total: c.host_bytes() });
                Some(Kept::Cache(crate::hbg_store::HbCaching { places: c.slots, ram, offload, dense: 0 }))
            }
            // (no experts, the last layers' matrices in the computer's memory: src/dense_ram.rs)
            (None, Some(dense)) => Some(Kept::Cache(crate::hbg_store::HbCaching { places: 0, ram: None, offload: Default::default(), dense })),
            (None, None) => None,
        },
        KeptIn::Store => {
            // (the experts the computer's memory does not hold stay in the packed directory: src/offload.rs `Tier`)
            if let Some(c) = plan.experts.filter(|c| c.ram < c.host_bytes()) {
                store.set_host_memory(Some(crate::offload::HostMemory { bytes: c.ram, total: c.host_bytes() }));
            }
            // an expert that is not on the GPU is computed by the CPU (--cpu-threads) where the computer's memory holds a second copy of the experts' first matrices besides the experts; else it is copied
            let mut offload = crate::offload::offload_args(a).map_err(|e| Refusal::new(e.msg, "--cpu-threads takes a number of threads: --cpu-threads 8"))?;
            if let Some(c) = plan.experts {
                if offload.mode != crate::offload::Mode::Copy && c.copies(crate::offload::host_memory()) {
                    offload.mode = crate::offload::Mode::Copy;
                    ui.borrow_mut().line(&format!("The computer's memory holds the experts but not the {} more that the CPU needs to compute the experts that are not on the GPU: they are copied in as the router asks for them.", gib(c.host_half_bytes())));
                } else if offload.mode != crate::offload::Mode::Copy {
                    let more = if c.host_half_bytes() == 0 {
                        if c.ram < c.host_bytes() {
                            "from the computer's memory (read from the disk first where they are not in it)".to_string()
                        } else {
                            "from the computer's memory they are held in".to_string()
                        }
                    } else {
                        format!("{} more of the computer's memory", gib(c.host_half_bytes()))
                    };
                    ui.borrow_mut().line(&format!(
                        "The experts that are not on the GPU are computed by the CPU on {} threads (--cpu-threads N changes the count), {more}.",
                        offload.threads
                    ));
                }
            }
            store.set_offload(offload);
            plan.experts.map(|c| Kept::Store(c.slots, &store))
        }
    };
    // (the routed experts at this level saved once from the release, where its row saves no level of it (Qwen4's: `store::save_experts`))
    let saved = match a.pos.get(1).and_then(|m| Source::find(levels::split_tag(m).0).ok()).and_then(|s| store::experts_saved(&s, plan.layout)) {
        Some(d) => crate::dynamic::experts::SavedExperts::open(&d).map_err(cannot)?,
        None => None,
    };
    // (the model's own draft head, which the plan kept room for, where this directory holds it: a plan made before a download could not ask; and not for an embedding model, which writes no reply)
    let head = plan.head.held().filter(|h| {
        !h.block && one.heads && crate::runtime::describe::holds_head_in(dir, &d) && crate::runtime::context::Context::current().embedding.get().is_none()
    });
    let load = OneGpuLoad {
        o: o.clone(),
        level: plan.layout,
        draft: draft.as_ref().map(|(d, k)| (d.as_path(), *k)),
        head: head.map(|h| h.guesses),
        experts,
        saved: saved.as_ref(),
        embed: plan.embed > 0,
        layered: plan.layered > 0,
        rest: plan.rest,
    };
    let mut e = (one.load)(dir, m, &load).map_err(|e| if one.need_words { engine_refusal(e, name, plan, gpu) } else { oom(e) })?;
    // (the copies of its smaller matrices that the plan has room for, before anything is captured that reads them)
    if plan.copies > 0 {
        e.unpack_small(plan.copies).map_err(oom)?;
    }
    if e.drafts_with_head() && !((head.is_some() || beside.is_some()) && e.head_follows()) {
        // (the head's rounds are checked and gone back in in the same room. One that follows a server's sequences needs none: its guesses ride in the steps, and one that is not kept is left with the
        // row or the place its states are in)
        e.make_guess_room().map_err(oom)?;
    }
    if let Some(h) = beside.filter(|h| h.block && draft.is_some()) {
        e.take_guesses(h.places, plan.notes > 0);
    }
    if let Some(h) = head {
        e.take_guesses(h.places, plan.notes > 0);
        e.say_drafter("with the model's own draft head".to_string(), h.guesses);
    } else if let (Some(by), Some((_, k)), Some(_)) = (&drafter, &draft, beside) {
        // (which users it guesses for is said once the engine's room is made: `Gen::drafting`)
        e.say_drafter(format!("with {by}"), *k);
    } else if draft.is_none() {
        if let Head::Left(why) = &plan.head {
            let what = block.map_or_else(|| format!("The model's own {}", plan.drafter()), |d| drafter_said(d, dir));
            ui.borrow_mut().line(&format!("{what} is not loaded: {why}."));
        }
        twelve_bit_pages(&mut e, plan, dir, m, name, ui)?;
        // (no draft model: prompt lookup drafts the replies, or one that runs alone, where the model's state can be gone back in; --no-draft runs without it)
        // (a draft model of any family where one is named (src/dynamic/draft_model.rs), else prompt lookup; an embedding model or a reranker writes no reply)
        if !a.has("no-draft") && crate::runtime::context::Context::current().embedding.get().is_none() {
            let top = crate::dynamic::VERIFY_ROWS - 1;
            let (on, by, k): (Box<dyn crate::draft::Drafter>, String, usize) = match &other {
                Some(d) => {
                    let most = a.num("draft-tokens", 8usize).map_err(|x| Refusal::new(x.msg, "--draft-tokens takes a number: --draft-tokens 4"))?;
                    let dm = draft_model(d, &o, plan, dir, m, e.desc().vocab, most)?;
                    let by = format!("with the draft model {}", dm.said());
                    (Box::new(dm), by, most.clamp(1, top))
                }
                None => (Box::new(crate::draft::Lookup::default()), "by prompt lookup".to_string(), top),
            };
            // (which replies it guesses for is said once the engine's room is made, on which it can depend: `Gen::drafting`)
            // (the room of a round of guesses, where the model needs one, is made only where the plan has it: else it would be taken from what the plan keeps for the rest. A head that the plan
            // kept room for and this directory does not hold leaves its own)
            let headless = plan.head.held().map_or(0, |h| h.bytes);
            let made = match e.lookup_refusal() {
                None if plan.guesses + headless < e.guess_room() => Err(format!(
                    "the conversations take the GPU's memory, and none is left for the room in which a wrong guess is taken back ({}; a shorter --context or fewer --users leaves it)",
                    gib(e.guess_room())
                )),
                _ => e.set_drafter(Some(on)),
            };
            match made {
                Ok(()) => e.say_drafter(by, k),
                Err(why) => ui.borrow_mut().line(&format!("Not drafted: {why}.")),
            }
        }
    }
    let (bytes, vocab) = (e.weights_bytes(), e.desc().vocab);
    let mut e: Box<dyn Gen> = Box::new(e);
    // (its sequences, their keys, values and states the plan's: the pools take its bytes, no more)
    e.take_plan(plan.users, plan.kv);
    Ok((e, bytes, vocab))
}

/// The 12-bit lossless KV pages for `e` where its plan has them (`LoadPlan::kv12`: GLYD_KV=lossless asked for them for a server, its description's attention kinds
/// have rings they take, and they reserve no more than bf16 for the plan; off unless asked for), on every path that loads a plan on the executor: the tables made
/// on the model's first run and kept in the cache (`kv12::tables_for`).
fn twelve_bit_pages(e: &mut crate::dynamic::Dyn, plan: &LoadPlan, dir: &Path, m: &ModelConfig, name: &str, ui: &RefCell<Ui>) -> Done<()> {
    if !plan.kv12 {
        return Ok(());
    }
    let t0 = std::time::Instant::now();
    let (t, made) = crate::dynamic::kv12::tables_for(e, dir, m, name).map_err(cannot)?;
    if made {
        ui.borrow_mut().line(&format!("Made the 12-bit KV tables of {} in {:.0} s (once: kept in the cache).", name, t0.elapsed().as_secs_f64()));
    }
    e.set_kv12(Some(t));
    Ok(())
}

/// The GPUs the dynamic route uses (Turing or newer, as the driver lists them; those `--devices` names, where it names some) and the first, which the
/// machine's checks are of.
fn dynamic_gpus(a: &Args) -> Done<(Vec<Gpu>, Gpu)> {
    let gpus: Vec<Gpu> =
        Dev::probe_named(crate::plan::devices_asked(a)?.as_deref()).map_err(|e| unusable(&e))?.into_iter().filter(|g| machine::new_enough(g.cc)).collect();
    let first = gpus
        .first()
        .cloned()
        .ok_or_else(|| Refusal::unsupported("the driver shows no GPU of the Turing generation or newer", "Check that nvidia-smi shows it"))?;
    if let Some(r) = machine::gpu_refusal(&first, std::env::consts::ARCH) {
        return Err(r);
    }
    Ok((gpus, first))
}

// ponytail: penguin only on the dynamic route; GLM's and Nemotron-H's other levels when their packs run here
fn penguin_only(name: &str, family: &str, model: &str) -> Refusal {
    let base = model.split_once(':').map_or(model, |m| m.0);
    Refusal::new(format!("{name} ({family}) runs at the penguin level only: the release's weights exactly"), format!("glyd run {base}"))
}

/// The published download of the model `model` at the hummingbird level (`glyd/NAME-hummingbird`), into the Hub's cache: its `model/` folder (the weights
/// outside the experts, the tokenizer and the configs) and the experts of `mode`, the newest of the mode's folders the repo has; nothing else of the repo, and
/// nothing that is here already. Ok where the Hub has no such repo or folder (the caller's refusal says what is missing).
pub(crate) fn fetch_published(model: &str, mode: crate::qwen4x::PackMode, ui: &RefCell<Ui>) -> Done<()> {
    let repo = packed_repo(model, "hummingbird");
    if hub::offline() {
        return Ok(());
    }
    ui.borrow_mut().status("Looking for its published packs...");
    let hub = Hub::from_env();
    let remote = match hub.list(&repo, "main") {
        Ok(r) => r,
        Err(hub::HubError::Denied(_)) => return Ok(()),
        Err(e) => return Err(Refusal::new(format!("cannot read {repo} from the Hugging Face Hub ({e})"), e.fix())),
    };
    let under = |folder: &str| remote.files.iter().filter(|f| f.path.starts_with(&format!("{folder}/"))).cloned().collect::<Vec<_>>();
    let Some(experts) = mode.folders().iter().map(|f| under(f)).find(|v| !v.is_empty()) else { return Ok(()) };
    let mut wanted = under("model");
    if wanted.is_empty() {
        return Ok(());
    }
    wanted.extend(experts);
    ui.borrow_mut().line(&format!("{repo}: its {} pack.", mode.name()));
    store::download(&hub, &remote, &wanted, &repo, ui)
}

/// The hummingbird directory of a model on the dynamic route (src/hb_pack.rs): MODEL itself where it is one, else its pre-packed repo
/// (`glyd/NAME-hummingbird`) where it is here, else downloaded where `ui` is given and the Hub has it; or the refusal that says how to pack it.
fn hb_dir_for(a: &Args, model: &str, name: &str, family: &str, ui: Option<&RefCell<Ui>>) -> Done<PathBuf> {
    // (a release streamed: a codes pack is read from its files while the model runs, and a directory made here is made on the disk)
    if let Some(r) = crate::stream::unmade(model, "hummingbird").filter(|_| !Path::new(model).join("glyd.json").exists()) {
        return Err(r);
    }
    // (a family whose experts come from a codes pack at the hummingbird level: the model's own directory, its pack beside its weights)
    if codes_row(family) {
        let dir = if Path::new(model).join("config.json").exists() { Some(PathBuf::from(model)) } else { Source::find(model).ok().map(|s| s.dir) };
        if let Some(d) = dir.filter(|d| crate::plan::sizing::codes_of(d).is_some()) {
            return Ok(d);
        }
        // (a model of the Hub with no pack here: its published download, `glyd/NAME-hummingbird`, the weights outside the experts and the pack of the mode
        // named, precise where none is: found in the Hub's cache, else downloaded where `ui` is given)
        let published = store::looks_like_repo(model) && !Path::new(model).exists();
        let mode = crate::plan::sizing::mode_named().unwrap_or(crate::qwen4x::PackMode::Precise);
        let found = || crate::plan::sizing::published_pack(model, mode);
        let got = match (found(), ui) {
            (Some(x), _) => Some(x),
            (None, Some(ui)) if published => {
                fetch_published(model, mode, ui)?;
                found()
            }
            _ => None,
        };
        let (d, pack) = got.ok_or_else(|| crate::plan::sizing::no_codes_pack(name, family, model))?;
        crate::plan::sizing::set_pack(&pack);
        return Ok(d);
    }
    let is_hb = |d: &Path| matches!(crate::hb_pack::HbDir::open(d), Ok(Some(_))) && !crate::hb_pack::is_planned(d);
    if Path::new(model).join("glyd.json").exists() && is_hb(Path::new(model)) {
        return Ok(PathBuf::from(model));
    }
    // (a release whose hummingbird directory a run makes: the one made here before (src/store.rs `hummingbird`))
    let made_here = crate::support::row_named(family).is_some_and(|r| r.hummingbird_made_here());
    if let Some(d) = Source::find(model).ok().and_then(|s| store::hb_made(&s)).filter(|_| made_here) {
        return Ok(d);
    }
    let repo = packed_repo(model, "hummingbird");
    let held = |r: &str| Source::find(r).ok().map(|s| s.dir).filter(|d| is_hb(d));
    if let Some(d) = held(&repo) {
        return Ok(d);
    }
    if let Some(ui) = ui {
        if let Some((hub, remote, wanted)) = store::hub_plan_packed(&repo, "hummingbird", ui)? {
            store::download(&hub, &remote, &wanted, &repo, ui)?;
            if let Some(d) = held(&repo) {
                return Ok(d);
            }
        }
    }
    // (none here, none published: made here from the release by a run (`make_hb`); `preflight` sizes the directory it would make (`plan::sizing::hb_planned`))
    if made_here {
        return match ui {
            Some(ui) => make_hb(a, model, name, ui),
            None => crate::plan::sizing::hb_planned(model)?.map(|(d, _)| d).ok_or_else(|| {
                Refusal::unsupported(
                    format!("{name} ({family}) at the hummingbird level is made by its first run from the release, whose files' headers cannot be read now"),
                    "Check the network connection and run this again",
                )
            }),
        };
    }
    Err(Refusal::unsupported(
        format!("{name} ({family}) at the hummingbird level is packed ahead, from a count of each expert's use, and there is no pre-packed {repo}"),
        format!(
            "Pack it: glyd-engine calibrate-experts {model} usage.json (--level wren --places N where the GPU does not hold the model lossless), then glyd-engine pack {model} DIR --layout hummingbird --usage usage.json, and run DIR"
        ),
    ))
}

/// The release MODEL's hummingbird directory made here, once (src/store.rs `hummingbird`), where its row's runs make it (`Support::hummingbird_made_here`):
/// the release downloaded where it is not here (the disks checked first for it and the directory), the corpus pass planned on this machine's GPUs
/// (`plan::sizing::corpus_plan`: every expert on them, or a block level's expert cache of some places a layer), what it takes said before it starts
/// (`plan::sizing::hb_make_steps`), then the pass and the pack, each step's lines as it goes.
fn make_hb(a: &Args, model: &str, name: &str, ui: &RefCell<Ui>) -> Done<PathBuf> {
    let source = match store::held(model)? {
        Some(s) => s,
        None => {
            let (hub, remote, wanted) = store::hub_plan_as(model, ui, true)?;
            // (the download and the directory made of it, against the disks before anything is fetched: the directory's bytes from the release's headers)
            let dir_bytes = crate::plan::sizing::hb_planned(model)?
                .and_then(|(d, _)| crate::hb_pack::HbDir::open(&d).ok().flatten().map(|hb| (d, hb)))
                .map_or(0, |(d, hb)| hb.experts_bytes() + crate::sizes::Table::from_dir(&d).map_or(0, |t| t.rows.iter().map(|r| r.bytes).sum()));
            first_run_checks(name, dir_bytes, Layout::Hummingbird, None, None, hub.missing(&remote, &wanted))?;
            store::download(&hub, &remote, &wanted, model, ui)?;
            Source::find(model).map_err(cannot)?
        }
    };
    let c = model_config(model)?;
    let (gpus, first) = dynamic_gpus(a)?;
    let targets: Vec<Target> = gpus.iter().map(target).collect();
    let cores = std::thread::available_parallelism().map_or(8, |n| n.get());
    let m = crate::plan::sizing::hb_make(model, &c, &targets, &target(&first), &crate::dynamic::tp::reach, cores)?
        .ok_or_else(|| cannot(format!("{name}: its files' headers cannot be read to plan its hummingbird directory")))?;
    ui.borrow_mut().line(&format!("{name} at the hummingbird level: its directory is made here first, once {}.", crate::plan::sizing::hb_make_steps(&m)));
    store::hummingbird(&source, model, &m.pass, m.bytes, ui)
}

/// A hummingbird directory (src/hb_pack.rs) asked at a block level of the one-GPU route (Qwen4's kestrel, linnet or wren): refused in words, for its routed
/// experts are packed at the hummingbird level alone (the planner refuses the same: `plan::sizing::hb_dir_lossy`).
fn hb_dir_at(model: &str, layout: Layout) -> Done<()> {
    match crate::plan::sizing::hb_dir_lossy(&said_name(model), model, layout) {
        Some(r) => Err(r),
        None => Ok(()),
    }
}

/// The level a dynamic-route MODEL is run at: a hummingbird directory's own where no other level is asked.
fn hb_level(model: &str, layout: Layout) -> Layout {
    if layout == Layout::Tiered && matches!(crate::hb_pack::HbDir::open(Path::new(model)), Ok(Some(_))) {
        Layout::Hummingbird
    } else {
        layout
    }
}

/// The words a dynamic-route plan of the model in `dir` says its level in: lossless only of a release's weights, and of a quantized GGUF file's or checkpoint's what they are, as a converter's merged form.
fn dynamic_level_words(layout: Layout, dir: &Path) -> String {
    if layout == Layout::Hummingbird {
        return "the hummingbird level (the routed experts a few bits each, packed by their use, the rest the release's weights exactly)".into();
    }
    let at = dir.to_string_lossy();
    let merged = crate::gguf::merged_of(&at).map(|m| crate::gguf::merged_words(&m));
    match (crate::quantized::lossy_source(&at), merged) {
        (None, None) => "the penguin level (lossless: the release's weights exactly)".into(),
        // (held at the file's own size where its kernels read the blocks: src/gguf_held.rs)
        (Some((q, _)), m) if crate::gguf_held::of(dir).is_some() => format!(
            "the penguin level (the weights of a quantized GGUF file ({q}), its large matrices held as the file has them: as lossy as the file, not the release's weights{})",
            m.map_or(String::new(), |m| format!("; {m}"))
        ),
        (Some((q, kind)), m) => {
            let words = crate::quantized::lossy_words(&q, kind, crate::quantized::native_held(dir).is_some());
            format!("the penguin level ({words}{})", m.map_or(String::new(), |m| format!("; {m}")))
        }
        (None, Some(m)) => format!("the penguin level (every weight is the GGUF file's; {m})"),
    }
}

/// `preflight` of a model on the dynamic route: whether the GPUs here hold it (the cut `run` makes, where the model is downloaded; its download's
/// size against all their room, where not) and the disk its download.
/// What `preflight` says of the plan of a model of the dynamic route: the bytes on the GPUs (and the experts the computer's memory holds).
fn dynamic_line(name: &str, family: &str, p: &LoadPlan) -> String {
    let sp = p.spread.as_ref().expect("the dynamic route's plan spreads the model");
    let level = p.level;
    // (the tables its description reads on the host: src/dynamic/tables.rs)
    let tables = if p.tables > 0 { format!(", {} of tables read by rows from the checkpoint's files", gib(p.tables)) } else { String::new() };
    if sp.host_bytes > 0 && level == "hummingbird" {
        return format!(
            "{name} ({family}): about {} on {} GPUs at the hummingbird level, {} of experts in the computer's memory and {} on the disk{tables}",
            gib(p.weights_on_gpu()),
            sp.devices.len(),
            gib(p.ram_bytes()),
            gib(p.disk_bytes())
        );
    }
    if sp.host_bytes > 0 {
        return format!(
            "{name} ({family}): about {} on {} GPUs at the penguin level, {} of experts in the computer's memory{tables}",
            gib(p.weights_on_gpu()),
            sp.devices.len(),
            gib(sp.host_bytes)
        );
    }
    let n = sp.devices.len();
    format!(
        "{name} ({family}): about {} on {} at the {level} level{tables}",
        gib(p.weights_on_gpu()),
        if n == 1 { "one GPU".to_string() } else { format!("{n} GPUs") }
    )
}

fn check_dynamic(a: &Args, model: &str, family: &str, layout: Layout, ui: &RefCell<Ui>) -> Done<String> {
    let name = said_name(model);
    if !matches!(layout, Layout::Tiered | Layout::Hummingbird) {
        return Err(penguin_only(&name, family, model));
    }
    let hb = layout == Layout::Hummingbird;
    let level = if hb { "hummingbird" } else { "penguin" };
    crate::plan::sizing::name_pack(a);
    let (gpus, _) = dynamic_gpus(a)?;
    crate::ffi::Lib::find().map_err(cannot)?;
    let room = rooms(&gpus);
    let all = room.iter().map(|r| r.1).sum::<u64>();
    let local = if hb {
        Some(hb_dir_for(a, model, &name, family, None)?)
    } else if Path::new(model).join("config.json").exists() {
        Some(PathBuf::from(model))
    } else {
        Source::find(model).ok().map(|s| s.dir)
    };
    let (bytes, gpus_used) = match &local {
        Some(dir) => {
            let c = dir_config(dir, &name)?;
            let targets: Vec<Target> = gpus.iter().map(target).collect();
            // (the plan `run` loads, or the refusal it gives, with Kimi-K3's expert cache where the GPUs do not hold its experts)
            let p = plan_in(a, &name, family, dir, &c, hb, &targets)?;
            // (a release's hummingbird directory its first run makes: planned by the one it would make, and said so)
            if crate::hb_pack::is_planned(dir) {
                return Ok(format!(
                    "{}; its hummingbird directory is made by its first run at that level (glyd fit says how)",
                    dynamic_line(&name, family, &p)
                ));
            }
            return Ok(dynamic_line(&name, family, &p));
        }
        None => {
            let text = config_text(model)?;
            let c = model_config_of(&text, &name)?;
            // (a description the route's loaders do not lower is refused in their words before anything is asked of the Hub, headers or none)
            crate::plan::sizing::lowered(&name, &c, crate::plan::LOSSY_MIN_CTX + crate::plan::sizing::DYN_CHUNK + 16)?;
            let (hub, remote, wanted) = store::hub_plan_as(model, ui, true)?;
            let need = hub.missing(&remote, &wanted);
            let models = store::existing_ancestor(&hub::hub_cache());
            if let Some(free) = hub::disk_free(&models) {
                if free < need + (1 << 30) {
                    return Err(Refusal::unsupported(
                        format!("the disk holding {} has {} left, and {} are to be downloaded", models.display(), gb(free), gb(need)),
                        "Free some space, or set HF_HOME to a disk with room",
                    ));
                }
            }
            // the exact plan from the files' headers by ranges, nothing downloaded (src/sizes.rs)
            if let Some(table) = crate::sizes::Table::find(model) {
                let targets: Vec<Target> = gpus.iter().map(target).collect();
                let p = size_dynamic(a, &name, &table, None, &c, static_family(family), &targets, crate::offload::host_memory(), &crate::dynamic::tp::reach)?;
                return Ok(dynamic_line(&name, family, &p));
            }
            // (headers not to be had: a bf16 release at penguin's 72% at most; an FP8 or FP4 one as it is; the cut is made once it is here)
            let bytes = if text.contains("\"quantization_config\"") { need } else { need * 72 / 100 };
            // ponytail: a model not yet here whose row keeps its experts in the computer's memory at this level, larger than its GPUs: its experts (their share of
            // its release by its config's shape) there and the rest on the GPUs; the exact plan is made once it is here
            let row = crate::support::row_named(family).filter(|r| r.experts_in_ram_levels.contains(&level));
            let share =
                crate::plan::Shape::from_model(&c).ok().filter(|s| s.routed > 0.0).map(|s| s.routed * s.expert_bits_released() / 8.0 / s.release_bytes());
            if let (Some(_), Some(share), true) = (row, share, bytes > all) {
                let (experts, rest) = ((bytes as f64 * share) as u64, (bytes as f64 * (1.0 - share)) as u64);
                let host = crate::offload::host_memory().unwrap_or(0);
                if experts + crate::plan::host_keep(experts) > host || rest > all {
                    return Err(Refusal::unsupported(format!("{name} keeps the experts its GPUs do not hold in the computer's memory: about {} of experts, {} free, and about {} for the GPUs, {} free", gib(experts), gib(host), gib(rest), gib(all)), "A machine with that much memory runs it"));
                }
                return Ok(format!(
                    "{name} ({family}): about {} on the GPUs at the {level} level, about {} of experts in the computer's memory",
                    gib(rest),
                    gib(experts)
                ));
            }
            (bytes, (bytes <= all).then_some(gpus.len()))
        }
    };
    match gpus_used {
        Some(n) => {
            Ok(format!("{name} ({family}): about {} on {} at the {level} level", gib(bytes), if n == 1 { "one GPU".to_string() } else { format!("{n} GPUs") }))
        }
        None => Err(Refusal::unsupported(
            format!(
                "{name} needs about {} of GPU memory at {level}, and {}",
                gib(bytes),
                crate::plan::gpus_free_words(gpus.len(), &gib(gpus.iter().map(|g| g.free).sum::<u64>()))
            ),
            "A machine whose GPUs have that much memory free runs it (nvidia-smi lists what uses them)",
        )),
    }
}

/// The directory the dynamic route reads MODEL from, made ready (a run's first step, and `glyd prepare`'s): its hummingbird directory where `hb` (`hb_dir_for`),
/// else the model's own, the cache's copy, else downloaded.
fn dynamic_dir(a: &Args, model: &str, name: &str, family: &str, hb: bool, ui: &RefCell<Ui>) -> Done<PathBuf> {
    if hb {
        return hb_dir_for(a, model, name, family, Some(ui));
    }
    if Path::new(model).join("config.json").exists() {
        return Ok(PathBuf::from(model));
    }
    match store::held(model)? {
        Some(s) => Ok(s.dir),
        None => {
            let (hub, remote, wanted) = store::hub_plan_as(model, ui, true)?;
            store::download(&hub, &remote, &wanted, model, ui)?;
            Ok(Source::find(model).map_err(cannot)?.dir)
        }
    }
}

/// Whether the family's experts come from a codes pack at the hummingbird level (`ExpertCache::Codes`: src/moe_cb.rs).
fn codes_row(family: &str) -> bool {
    crate::support::row_named(family).is_some_and(|r| r.route.expert_cache == crate::support::ExpertCache::Codes)
}

/// The plan of the dynamic route's model in `dir` over this machine's GPUs (`size_dynamic` on its files' headers; at the hummingbird level (`hb`) of a family
/// whose experts come from a codes pack, that pack's beside its weights: `codes_plan`), or its refusal: the directory's config.json, the GPUs, the first of
/// them and the plan.
pub(crate) fn dynamic_plan(a: &Args, name: &str, family: &str, dir: &Path, hb: bool) -> Done<(Arc<ModelConfig>, Vec<Gpu>, Gpu, LoadPlan)> {
    let c = dir_config(dir, name)?;
    let (gpus, first) = dynamic_gpus(a)?;
    let targets: Vec<Target> = gpus.iter().map(target).collect();
    let plan = plan_in(a, name, family, dir, &c, hb, &targets)?;
    Ok((c, gpus, first, plan))
}

/// `dynamic_plan`'s plan of the model in `dir` (its config.json `c`, parsed once) on the GPUs `targets`.
fn plan_in(a: &Args, name: &str, family: &str, dir: &Path, c: &ModelConfig, hb: bool, targets: &[Target]) -> Done<LoadPlan> {
    let table = crate::sizes::Table::from_dir(dir).map_err(cannot)?;
    let host = crate::offload::host_memory();
    match crate::plan::sizing::codes_of(dir).filter(|_| hb && codes_row(family)) {
        Some(pack) => {
            let row = crate::support::row_named(family).ok_or_else(|| cannot(format!("no family named {family}")))?;
            crate::plan::sizing::codes_plan(a, name, &table, c, row, &pack, targets, host)
        }
        None => size_dynamic(a, name, &table, Some(dir), c, static_family(family), targets, host, &crate::dynamic::tp::reach),
    }
}

/// `run`/`serve` of a model the dynamic engine runs from its release's directory (`dynamic_family`), at penguin: the release's weights exactly (an FP8 or
/// FP4 release's as it has them, a bf16 one's lossless). The directory is the model's own, the cache's copy, else downloaded; its layers are cut over the
/// machine's GPUs as their free memory holds them (`--split CUTS --devices GPUS` chooses), and `--context N` (8,192) is the KV's. What load_lossy gives.
fn load_dynamic(a: &Args, model: &str, family: &str, layout: Layout, served: &str, ui: &RefCell<Ui>) -> Done<Loaded> {
    let (t0, started) = (Instant::now(), crate::monitor::clock());
    let name = said_name(model);
    if !matches!(layout, Layout::Tiered | Layout::Hummingbird) {
        return Err(penguin_only(&name, family, model));
    }
    let hb = layout == Layout::Hummingbird;
    crate::plan::sizing::name_pack(a);
    let adapters = lora_asked(a, served)?;
    let dir = dynamic_dir(a, model, &name, family, hb, ui)?;
    crate::runtime::context::Context::current().rest.dir.set(dir.clone());
    // (an embedding model or a reranker: known before the load, as `load`'s is)
    embedding_of(model, &dir, served)?;
    say_rounded(&name, &dir, ui);
    say_no_template(a, &name, &dir, own_template(Some(family)), ui);
    crate::start::lap(crate::start::FILES);
    if let Some(p) = crate::dynamic::span::asked(a)? {
        return load_group(a, &p, model, family, served, &dir, ui);
    }
    let (c, gpus, first, plan) = dynamic_plan(a, &name, family, &dir, hb)?;
    crate::start::lap(crate::start::PLAN);
    if let Some(why) = plan_fixed(&plan, &dir, model, layout).filter(|_| crate::runtime::context::Context::current().weights.on()) {
        return Err(no_new_weights(why));
    }
    let words = Words::read(&dir, &c, own_template(Some(family)), template_file(a));
    let nl = c.layers().unwrap_or(0);
    let sp = plan.spread.clone().expect("the dynamic route's plan spreads the model");
    let (total, coded, across) = (plan.weights_on_gpu(), sp.coded, sp.across);
    let (cuts, devices) = (sp.cuts.clone(), sp.devices.clone());
    let cache = (sp.host_bytes > 0).then_some(&sp);
    let gpu_name = |d: i32| gpus.iter().find(|g| g.ordinal == d).map_or_else(|| format!("GPU {d}"), |g| g.name.clone());
    let mut bounds: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).chain(std::iter::once(nl)).collect();
    bounds.dedup();
    let stages: Vec<String> = if across {
        vec![format!("every layer across GPUs {devices:?}")]
    } else {
        devices.iter().zip(bounds.windows(2)).map(|(&d, w)| format!("layers {}..{} on GPU {d} ({})", w[0], w[1], gpu_name(d))).collect()
    };
    ui.borrow_mut().line(&format!(
        "{name} ({family}): about {} on the GPU{} at {}; {}.",
        gib(total),
        if devices.len() == 1 { "" } else { "s" },
        dynamic_level_words(layout, &dir),
        stages.join(", ")
    ));
    ui.borrow_mut().line(&format!("Plan: {}.", plan.text()));
    if let Some(own) = held_words_of(&name, layout, &dir, sp.host_bytes > 0, (!a.has("context") && !a.has("ctx")).then_some(plan.context)) {
        ui.borrow_mut().line(&own);
    }
    if let Some(faster) = faster_words(layout, &dir, &first, &plan) {
        ui.borrow_mut().line(&faster);
    }
    // (a mode of the published packs: said, with the form it is served in, and its places told to the server's live numbers)
    if let (true, Some(mode), Some(pack)) = (hb, crate::plan::sizing::mode_named(), crate::plan::sizing::codes_of(&dir)) {
        let form = crate::dynamic::qwen4x::Form::of_mode(mode, &pack);
        let sides: Vec<String> = form.sides.iter().map(|p| p.file_name().map_or_else(|| crate::os::tilde(p), |n| n.to_string_lossy().into_owned())).collect();
        ui.borrow_mut().line(&format!(
            "Mode: {}; the experts' sidecars: {}; the matrices at {:?}{}.",
            mode.name(),
            if sides.is_empty() { "none".to_string() } else { sides.join(", ") },
            form.layout,
            form.hi.map_or(String::new(), |h| format!(", the attention's and the LM head at {h:?}"))
        ));
        if let Ok((gb, per_layer)) = crate::dynamic::qwen4x::monitor_places(&sp, &c, &pack, &form) {
            crate::monitor::places(gb, per_layer);
        }
    }
    if let Some(n) = machine::cuda12_note(first.driver, crate::dev::has_kernels12()) {
        ui.borrow_mut().line(&format!("Note: {n}"));
    }
    if let Some(k) = &cache {
        let (lo, hi) = (k.places.iter().min().copied().unwrap_or(0), k.places.iter().max().copied().unwrap_or(0));
        let n = if lo == hi { lo.to_string() } else { format!("{lo} to {hi}") };
        let held = if plan.disk_bytes() > 0 {
            format!("{} of them in the computer's memory and {} read from the disk as the router asks for them", gib(plan.ram_bytes()), gib(plan.disk_bytes()))
        } else {
            format!("all of them are in the computer's memory ({})", gib(k.host_bytes))
        };
        ui.borrow_mut().line(&format!("{n} experts of {} a layer are on the GPUs, chosen as the router asks for them; {held}.", k.experts_per_layer));
    }
    if sp.dense > 0 {
        // (P2d's rung after the experts: every step reads these layers whole over the link)
        let ms = sp.dense_bytes as f64 / (crate::plan::LINK_GBS * 1e9) * 1e3;
        ui.borrow_mut().line(&format!(
            "The last {} layers' dense matrices ({}) are in the computer's memory too, each copied to the GPU before it runs: about {ms:.0} ms more a token.",
            sp.dense,
            gib(sp.dense_bytes)
        ));
    }
    if coded {
        // (the release's FP8 bytes plain do not fit these GPUs: coded, exactly the same values, in about 7 of 8 bits)
        crate::ffi::Lib::find().and_then(|l| l.f8h_plain(Some(false))).map_err(cannot)?;
        ui.borrow_mut().line("Its FP8 matrices are held coded (the same values in about 7 bits of 8) for it to fit; as they are, they do not.");
    }
    crate::kept::open(a, &dir, &devices)?;
    for l in crate::load_mode::begin(a, &plan, &devices, &|l| ui.borrow_mut().moving(l))? {
        ui.borrow_mut().line(&l);
    }
    crate::load_watch::expect_gpu(total + plan.kv);
    ui.borrow_mut().moving_of(
        &format!("Reading {name} and loading it onto the GPU{}", if devices.len() == 1 { "" } else { "s" }),
        Some(Box::new(crate::load_watch::on_the_gpu)),
    );
    let opened = open_dynamic(a, &plan, &dir, &c);
    crate::load_mode::finish(&dir);
    crate::start::lap(crate::start::EXECUTOR);
    if let Some(l) = crate::stream::read_line(&dir) {
        ui.borrow_mut().line(&l);
    }
    let mut e = opened?.map_err(|e| {
        if e.out_of_memory() {
            Refusal::unsupported(
                format!("a GPU ran out of memory loading {name} ({})", stages.join(", ")),
                "Ask for less context (--context 4096), or cut the layers yourself: --split CUTS --devices GPUS",
            )
        } else {
            cannot(e.msg)
        }
    })?;
    // (its keys and values in 12-bit pages where the plan has them: a server's pools with the whole model on one GPU, `size_dynamic_at`)
    match &mut e {
        crate::dynamic::split::Run::One(d) => twelve_bit_pages(d, &plan, &dir, &c, &name, ui)?,
        _ if plan.kv12 => return Err(cannot("a plan of 12-bit KV pages holds the whole model on one GPU")),
        _ => {}
    }
    // (prompt lookup is turned on for the block levels alone, in `open_lossy`)
    if !e.drafts() && !a.has("no-draft") && crate::runtime::context::Context::current().embedding.get().is_none() {
        // (a block draft model that was named is said to be left out: src/dynamic/split.rs's loaders of this route take none)
        let named = draft_dir(a, Some(&dir)).filter(|d| block_draft_kind(d));
        let left = named.map_or(String::new(), |d| format!(", so {} is not loaded", drafter_said(&d, &dir)));
        let why = match &plan.head {
            Head::Left(why) => format!("the model's own draft head is not loaded: {why}"),
            _ => format!("at the {} level no reply is guessed ahead yet", plan.level),
        };
        ui.borrow_mut().line(&format!("Not drafted: {why}{left}."));
    }
    crate::kept::done().iter().chain(&server::share::loaded(a, &dir)).for_each(|l| ui.borrow_mut().line(l));
    lora_on(&mut e, &dir, &c, adapters, served, ui)?;
    // (the weights the engine holds on one GPU; stages and layers across GPUs hold theirs on their own threads and say none: 0)
    let weights = crate::conv::Gen::held(&e).map_or(0, |h| h.weights);
    loaded_report(model, &c, &plan, &gpus.iter().filter(|g| devices.contains(&g.ordinal)).collect::<Vec<_>>(), weights);
    crate::tune::started(a, &dir, &first.name).iter().for_each(|l| ui.borrow_mut().line(l));
    crate::plan::first_use(&mut e, c.num("vocab_size").unwrap_or(0));
    crate::start::lap(crate::start::TIMED);
    let distinct = devices.iter().collect::<std::collections::BTreeSet<_>>().len();
    let on = if distinct == 1 { format!("the {}", gpu_name(devices[0])) } else { format!("{distinct} GPUs") };
    let gpu = gpus.iter().find(|g| g.ordinal == devices[0]).unwrap_or(&first);
    dynamic_ready(a, e, words, &Ready { name: &name, served, dir: &dir, c: &c, hb, on, gpu, weights: total, t0, started })
}

/// What the last lines of a dynamic-route load say and give the server: the model, where it is and since when.
struct Ready<'a> {
    name: &'a str,
    served: &'a str,
    dir: &'a Path,
    c: &'a ModelConfig,
    hb: bool,
    on: String,
    gpu: &'a Gpu,
    weights: u64,
    t0: Instant,
    started: f64,
}

/// A dynamic-route model that is loaded, with its tokenizer, chat template and sampling defaults, as `load_lossy` gives one.
fn dynamic_ready(a: &Args, e: crate::dynamic::split::Run, words: Words, r: &Ready) -> Done<Loaded> {
    let Ready { name, served, dir, c, .. } = *r;
    let (tok, chat) = words.join()?;
    crate::start::lap(crate::start::TOKENIZER);
    let mut defaults = sampler::generation_defaults(dir);
    sampling_defaults(a, &mut defaults)?;
    // (served, the users it holds are said once its step is made: `serve_lossy`)
    crate::plan::note_start(r.t0.elapsed().as_secs_f64());
    let line = format!(
        "Ready in {}: {name} on {}, {} of weights, {} tokens of context{}.",
        fmt_time(r.t0.elapsed().as_secs_f64()),
        r.on,
        gib(r.weights),
        e.capacity(),
        if served.is_empty() { ", one user at a time" } else { "" }
    );
    let info = (!served.is_empty()).then(|| {
        let held = e.held();
        let (level, exact, words) = if r.hb {
            ("hummingbird", false, "hummingbird level: the routed experts a few bits each, packed by their use, the rest the release's weights exactly")
        } else {
            ("penguin", true, "penguin level: the release's weights exactly")
        };
        let about = about(served, dir, requested(served, a.has("lossy")), level, exact, words, held.as_ref(), Some(r.gpu));
        server::Info { about, gpu: Some(r.gpu.ordinal), held, concurrency: 1, window: e.capacity(), refused: &[], started: r.started }
    });
    let vocab = c.num("vocab_size").unwrap_or(0);
    Ok((Box::new(e), tok, chat, defaults, vocab, line, info))
}

/// The refusal of a model a group of machines does not run: its layers are not sliced across GPUs.
fn not_across(name: &str) -> Refusal {
    Refusal::unsupported(
        format!("{name} is not put across GPUs a layer at a time, so a group of machines has nothing to share of it"),
        "Leave out the --group options: one machine runs it, where its GPUs hold it",
    )
}

/// The arguments and the level of a model that a group of machines serves (src/dynamic/span/): penguin, every weight exact. Neither the planner's level nor the
/// ladder's is asked for, which are of this machine alone.
fn grouped(a: &Args) -> Done<Args> {
    crate::plan::margin_init(a)?;
    crate::dynamic::set_exact(a.has("exact-replies"));
    let (model, asked) = level(a.pos.get(1).map_or("", String::as_str), a.has("lossy")).map(|(m, l)| (m.to_string(), l))?;
    let layout = run_level(&model, asked)?;
    match layout {
        None => return Err(unrun(&model)),
        Some(Layout::Tiered) => {}
        Some(l) => {
            return Err(Refusal::new(
                format!("{}: a group of machines serves the penguin level alone, and this is {}", said_name(&model), level_name(l)),
                "Name the model with no level: every weight is then the release's",
            ))
        }
    }
    table_check(&model, layout)?;
    let mut a = a.clone();
    if let Some(m) = a.pos.get_mut(1) {
        *m = model;
    }
    Ok(a)
}

/// `load_dynamic` of the machine that leads a group: the others joined and the same, the plan made over every machine's GPUs, and the model loaded on all of them
/// at once. No speed is said or kept: the planner does not count the machines' network yet.
fn load_group(a: &Args, p: &crate::dynamic::span::Place, model: &str, family: &str, served: &str, dir: &Path, ui: &RefCell<Ui>) -> Done<Loaded> {
    let (t0, started, name) = (Instant::now(), crate::monitor::clock(), said_name(model));
    let c = dir_config(dir, &name)?;
    let (gpus, first) = dynamic_gpus(a)?;
    let line = |l: &str| ui.borrow_mut().line(l);
    // (whole experts a GPU, and the file of their counts: read before the other machines are waited for)
    let wide = match crate::dynamic::wide::asked(a)? {
        Some(_) => crate::dynamic::wide::Ask::of(a, &crate::runtime::describe::describe_dir_of(dir, &c).map_err(cannot)?.0, &name)?,
        None => None,
    };
    let me = crate::dynamic::span::hello(p, "penguin", dir, &gpus).map_err(cannot)?;
    let machines = crate::dynamic::span::gather(p, &me, &line).map_err(cannot)?;
    let mut targets: Vec<Target> = gpus.iter().map(target).collect();
    let host = targets.first().and_then(|t| t.host);
    targets.extend(machines.others().into_iter().map(|(ordinal, name, cc, total, free)| Target {
        ordinal,
        name,
        cc,
        total,
        free,
        host,
        cublas: None,
        rate: 0.0,
        own_host: None,
    }));
    let planned = plan_in(a, &name, family, dir, &c, false, &targets).and_then(|plan| group_holds(&name, &plan, &targets).map(|_| plan));
    let plan = match planned {
        Ok(plan) => plan,
        Err(r) => {
            machines.refuse(&r.what);
            return Err(r);
        }
    };
    let (total, all) = (plan.weights_on_gpu(), targets.len());
    let on = format!("{all} GPUs of {} machines", p.machines);
    line(&format!(
        "{name} ({family}): about {} on {on} at {}, every layer across them, gathered by NCCL over {} (not encrypted: a private network). Experimental.",
        gib(total),
        dynamic_level_words(Layout::Tiered, dir),
        p.interface
    ));
    if let Some(w) = &wide {
        line(&format!("Experimental: {}.", crate::dynamic::wide::counts_words(w)));
    }
    if plan.spread.as_ref().is_some_and(|s| s.coded) {
        crate::ffi::Lib::find().and_then(|l| l.f8h_plain(Some(false))).map_err(cannot)?;
    }
    let devices: Vec<i32> = gpus.iter().map(|g| g.ordinal).collect();
    for l in crate::load_mode::begin(a, &plan, &devices, &|l| ui.borrow_mut().moving(l))? {
        line(&l);
    }
    ui.borrow_mut().moving(&format!("Reading {name} and loading it onto the GPUs of every machine"));
    crate::load_watch::expect_gpu((total + plan.kv) / all as u64 * devices.len() as u64);
    let opened = crate::dynamic::split::open_group(dir, &c, &plan, machines, &devices, wide);
    crate::load_mode::finish(dir);
    let e = opened.map_err(cannot)?;
    let words = Words::read(dir, &c, own_template(Some(family)), template_file(a));
    dynamic_ready(a, e, words, &Ready { name: &name, served, dir, c: &c, hb: false, on, gpu: &first, weights: total, t0, started })
}

/// Whether a plan is one a group of machines runs: every layer across all of the GPUs `on`, nothing of it in a computer's memory, and each GPU with room for its share.
fn group_holds(name: &str, plan: &LoadPlan, on: &[Target]) -> Done<()> {
    let sp = plan.spread.as_ref().filter(|s| s.across && !plan.kv12).ok_or_else(|| not_across(name))?;
    if sp.host_bytes > 0 || sp.dense > 0 {
        return Err(Refusal::unsupported(
            format!("{name} does not fit the GPUs of these machines, and a group keeps no part of a model in the computers' memory yet"),
            "Add a machine or GPUs with more memory free, or ask for less context (--context 4096)",
        ));
    }
    for t in on {
        let share = sp.devices.iter().position(|&d| d == t.ordinal).and_then(|k| sp.stage_bytes.get(k)).copied().ok_or_else(|| not_across(name))?;
        if share > t.free {
            let (copies, fix) = match sp.wide.filter(|w| w.copies > 0) {
                Some(w) => (
                    format!(", {} copies of a layer's experts on each", w.copies),
                    "Ask for fewer copies (--expert-copies), or add a machine or GPUs with more memory free",
                ),
                None => (String::new(), "Add a machine or GPUs with more memory free, or ask for less context (--context 4096)"),
            };
            return Err(Refusal::unsupported(
                format!("{name} takes about {} of each GPU across these {}{copies}, and a {} of them has {} free", gib(share), on.len(), t.name, gib(t.free)),
                fix,
            ));
        }
    }
    Ok(())
}

/// `serve` of a machine that joins a group (`--group-rank` past 0): no server and no scheduler, the leader's steps on this machine's GPUs until it ends the group.
fn follow(a: &Args, p: &crate::dynamic::span::Place, ui: &RefCell<Ui>) -> Done<()> {
    let a = &grouped(a)?;
    let model = a.need(1, "MODEL")?.to_string();
    let name = said_name(&model);
    let family = dynamic_family(&model).ok_or_else(|| not_across(&name))?;
    let dir = dynamic_dir(a, &model, &name, family, false, ui)?;
    let c = dir_config(&dir, &name)?;
    let (gpus, _) = dynamic_gpus(a)?;
    let line = |l: &str| ui.borrow_mut().line(l);
    let me = crate::dynamic::span::hello(p, "penguin", &dir, &gpus).map_err(cannot)?;
    let joined = crate::dynamic::span::join(p, &me, &line).map_err(cannot)?;
    line("Joined: waiting for the other machines and the leader's plan.");
    let devices: Vec<i32> = gpus.iter().map(|g| g.ordinal).collect();
    let begun = || line(&format!("Loading this machine's part of {name}; the leader has the server."));
    crate::dynamic::split::follow_group(&dir, &c, joined, p.machine, &devices, &begun).map_err(|e| {
        let code = if e.sticky() { crate::ui::DEVICE_LOST } else { 1 };
        Refusal { code, ..cannot(e.msg) }
    })
}

/// Our chat template for a family whose releases have none: DeepSeek-V4's and Kimi-K3's have their chat formats in Python alone.
fn own_template(family: Option<&str>) -> Option<&'static str> {
    match family? {
        "DeepSeek-V4" => Some(crate::chat::DSV4_CHAT),
        "Kimi-K3" => Some(crate::chat::KIMI_CHAT),
        _ => None,
    }
}

/// The engine of a dynamic-route plan from the directory `dir` (src/dynamic/split.rs `open_plan`: it loads what the plan says), the flags' copy-or-compute policy
/// of its expert cache; `m`: the directory's config.json, parsed once (the plan's).
fn open_dynamic(a: &Args, plan: &LoadPlan, dir: &Path, m: &ModelConfig) -> Done<std::result::Result<crate::dynamic::split::Run, crate::ffi::Error>> {
    let offload = crate::offload::offload_args(a).map_err(|e| Refusal::new(e.msg, "--cpu-threads takes a number of threads: --cpu-threads 8"))?;
    Ok(crate::dynamic::split::open_plan(dir, m, plan, offload))
}

/// `run MODEL:kestrel` (or `:linnet`, or `--lossy`): the model (a directory in the Hub's layout, the cache's copy, else downloaded), every weight rounded and packed in `layout` once into the cache and read from there (a glyd-v7 directory: read
/// as it is, at its level; a model with a pre-packed repo on the Hub, `glyd/NAME-LEVEL`: that is downloaded in place of the bf16 model), then one answer or the terminal's chat.
#[allow(clippy::too_many_arguments)]
fn run_lossy(
    a: &Args,
    layout: Layout,
    ui: &RefCell<Ui>,
    mut prompt: Option<String>,
    piped: bool,
    thinking: Option<bool>,
    images: &[String],
    bounds: Once,
) -> i32 {
    let started = load_lossy(a, layout, "", ui);
    let (mut e, tok, chat, defaults, _vocab, line, _) = match started {
        Ok(x) => x,
        Err(r) => return fail(ui, &r),
    };
    if let Some(line) = e.drafting() {
        ui.borrow_mut().line(&line);
    }
    ui.borrow_mut().line(&line);
    STATUS.ready();
    if piped {
        let mut t = String::new();
        let _ = std::io::stdin().read_to_string(&mut t);
        if t.trim().is_empty() {
            return fail(ui, &no_prompt());
        }
        prompt = Some(t);
    }
    // (a development build's GLYD_PROF=1: the executor's GPU profile of the run, on stderr at its end: src/dynamic/prof.rs)
    let profile = || {
        if crate::dynamic::prof::on() {
            eprint!("{}", crate::dynamic::prof::text(&crate::dynamic::prof::snapshot(false)));
        }
    };
    if let Some(p) = prompt {
        let code = once(&mut Talk { e: &mut *e, tok: &tok, chat: chat.as_ref() }, &defaults, p.trim(), thinking, ui, images, bounds);
        profile();
        return code;
    }
    ui.borrow_mut().line(&chat_line(None));
    let (tx, rx) = mpsc::channel();
    let tty = std::io::stdout().is_terminal();
    let chat_defaults = defaults.clone();
    let window = e.capacity();
    let t = std::thread::spawn(move || chat_loop(tx, chat_defaults, thinking, tty, window));
    work_lossy(&mut *e, &tok, chat.as_ref(), &rx);
    let _ = t.join();
    profile();
    0
}

// ---- the other commands ---------------------------------------------------------------------------------------------------------------------------

/// The model's config.json as text: from the directory it is, or its snapshot in the cache, else from the Hub (that one file: nothing is downloaded).
pub(crate) fn config_text(model: &str) -> Done<String> {
    // (a release given by its files: the guide's calculator, `plan::Given`)
    if let Some(g) = crate::plan::given_release(Some(model)) {
        return Ok(g.config.clone());
    }
    let read = |p: PathBuf| std::fs::read_to_string(&p).map_err(|e| Refusal::new(format!("{}: {e}", p.display()), ""));
    if Path::new(model).join("config.json").exists() {
        return read(Path::new(model).join("config.json"));
    }
    if let Some(config) = Source::find(model).ok().map(|s| s.dir.join("config.json")).filter(|p| p.exists()) {
        return read(config);
    }
    // (a model of which a pack is here and the release is not: the config.json beside the pack's weights, the release's own. So a pack that was downloaded runs by its
    // model's name with no connection)
    if store::looks_like_repo(model) {
        if let Some(p) = config_of_a_pack(&|repo| Source::find(repo).ok().map(|s| s.dir), levels::split_tag(model).0) {
            return read(p);
        }
    }
    if store::looks_like_repo(model) && !hub::offline() {
        let hub = Hub::from_env();
        return hub.text(model, "main", "config.json").map_err(|e| match e {
            // (a gated model the token cannot reach: said so, and how to get access, #243)
            hub::HubError::Denied(_) => store::refused(&hub, model, None),
            e => Refusal::new(format!("cannot read {model} from the Hugging Face Hub ({e})"), "Check the network connection"),
        });
    }
    // (offline the Hub was not asked: nothing is said of what it has, but which file is missing here)
    if store::looks_like_repo(crate::gguf::split_quant(model).0) && crate::net::offline().is_some() {
        let (what, fix) = hub::offline_refusal(model);
        return Err(Refusal::new(what, fix));
    }
    Err(Refusal::new(
        format!("{model}: no such directory, and not a model on the Hugging Face Hub"),
        "Give a directory with the model, or its Hub name (ORG/NAME)",
    ))
}

/// The config.json beside a pack of `model` that `held` has (by its repo's name), at whichever level.
fn config_of_a_pack(held: &dyn Fn(&str) -> Option<PathBuf>, model: &str) -> Option<PathBuf> {
    levels::LEVELS.iter().find_map(|l| {
        let dir = held(&packed_repo(model, l.name))?;
        // (the published packs of a hummingbird have the release's small files in a folder of their own)
        let at = if l.name == "hummingbird" { dir.join("model") } else { dir };
        Some(at.join("config.json")).filter(|p| p.exists())
    })
}

/// MODEL's config.json (`config_text`) parsed once a process: every step of a command that reads it (its family, its level, its plan, its refusals) shares the one
/// parse (`model_config_of`), with its files' tensors where no builder takes it (`with_files_found`). The refusal `run` gives where it cannot be had, or a key is
/// of another type than the engine reads it as.
pub(crate) fn model_config(model: &str) -> Done<Arc<ModelConfig>> {
    let text = config_text(model)?;
    let c = model_config_of(&text, &short_name(model))?;
    Ok(with_files_found(&text, c, model))
}

/// The config.json of the model directory `dir` (`model_config_of`; `name`: the model's short name, for the words), with the tensors of its safetensors' headers
/// where no builder takes it (`ModelConfig::with_files_in`).
fn dir_config(dir: &Path, name: &str) -> Done<Arc<ModelConfig>> {
    // (a hummingbird directory's planning directory is held in memory: src/hb_pack.rs `plan_dir`)
    let text = match crate::hb_pack::planned_file(dir, "config.json") {
        Some(t) => t,
        None => std::fs::read_to_string(dir.join("config.json")).map_err(|e| cannot(format!("{}: {e}", dir.display())))?,
    };
    let c = model_config_of(&text, name)?;
    let c = files_kept(&text, c, |c| c.with_files_in(dir));
    Ok(named_by(c, |c| c.with_names_in(dir)))
}

/// The parses of config.json texts this process has made (`model_config_of`), each with its files where a step read them (`files_kept`).
static PARSED: std::sync::Mutex<Vec<(String, Arc<ModelConfig>)>> = std::sync::Mutex::new(Vec::new());

/// A config.json's `text` parsed once a process (`support::parsed`): the same text again is the same parse, whichever step of the command reads it (`name`: the
/// model's short name, for the words of a refusal). Where a step has read the files of a model no builder takes (`model_config`, `dir_config`), the parse is
/// the one with them.
pub(crate) fn model_config_of(text: &str, name: &str) -> Done<Arc<ModelConfig>> {
    if let Some(c) = PARSED.lock().ok().and_then(|m| m.iter().find(|(t, _)| t == text).map(|(_, c)| c.clone())) {
        return Ok(c);
    }
    let c = Arc::new(ModelConfig::parse(text).map_err(|e| Refusal::unsupported(format!("{name}: {}", e.msg), unrun_fix()))?);
    if let Ok(mut m) = PARSED.lock() {
        m.push((text.to_string(), c.clone()));
    }
    Ok(c)
}

/// `c`, the parse of `text`, with what MODEL's checkpoint's tensors say (`sizes::Table::find`: a directory's headers, or the Hub's by ranges, no weights) where
/// no builder takes it (`runtime::generic`); as it is elsewhere.
pub(crate) fn with_files_found(text: &str, c: Arc<ModelConfig>, model: &str) -> Arc<ModelConfig> {
    with_files_of(text, c, model, &|| crate::sizes::Table::find(model))
}

/// `with_files_found`, with MODEL's tensors by `table`.
pub(crate) fn with_files_of(text: &str, c: Arc<ModelConfig>, model: &str, table: &dyn Fn() -> Option<crate::sizes::Table>) -> Arc<ModelConfig> {
    let c = files_kept(text, c, |c| match table() {
        Some(t) => c.with_files(&crate::runtime::generic::of_table(&t)),
        None => c,
    });
    named_by(c, |c| {
        let name = levels::split_tag(model).0;
        let here = Some(PathBuf::from(name)).filter(|d| d.join("config.json").exists()).or_else(|| Source::find(name).ok().map(|s| s.dir));
        match here {
            Some(dir) => c.with_names_in(&dir),
            // (not here: the Hub's headers, which a plan reads too, asked for where the type is a wrapper's text model's by its name)
            None if c.text_type.ends_with("_text") => match table() {
                Some(t) => c.with_names(t.rows.iter().map(|r| r.name.as_str())),
                None => c,
            },
            None => c,
        }
    })
}

/// `c` with the prefix of its text model's tensors by `read` (`ModelConfig::with_names`), where the config is a text model's alone. Not kept as the text's
/// parse: two checkpoints of one config.json may name their tensors two ways.
fn named_by(c: Arc<ModelConfig>, read: impl FnOnce(ModelConfig) -> ModelConfig) -> Arc<ModelConfig> {
    if c.nested || c.wrapped {
        return c;
    }
    let read = read((*c).clone());
    if read.wrapped {
        Arc::new(read)
    } else {
        c
    }
}

/// `c` (the parse of `text`) read with its files by `read` where no builder takes it and they were not read yet, kept as the text's parse for the steps after.
fn files_kept(text: &str, c: Arc<ModelConfig>, read: impl FnOnce(ModelConfig) -> ModelConfig) -> Arc<ModelConfig> {
    if c.files.is_some() || !crate::runtime::generic::no_builder(&c) {
        return c;
    }
    let read = Arc::new(read((*c).clone()));
    if read.files.is_some() {
        if let Ok(mut m) = PARSED.lock() {
            for e in m.iter_mut().filter(|(t, _)| t == text) {
                e.1 = read.clone();
            }
        }
    }
    read
}

/// The words `run` and `serve` say of the weights at penguin of a model recognised from its files: the release's, and no more is claimed.
const RECOGNISED_WEIGHTS: &str = "the release's weights as stored; the arithmetic around them recognised from its files, not checked against a reference";

/// Whether the engine runs MODEL: exit 0 where it does, 3 (with the reason on stderr) where it does not, 1 where that cannot be told. The kind of model, and its level where one is asked (`MODEL:LEVEL`, or
/// `--lossy`), against the table `fit` and `run` read (src/support.rs): no GPU is looked at (`preflight` looks at the computer).
pub fn supports(a: &Args) -> i32 {
    let ui = RefCell::new(Ui::new());
    let Ok(model) = a.need(1, "MODEL") else { return 1 };
    match supports_check(model, a.has("lossy")) {
        Ok(()) if a.has("json") => {
            println!("{}", serde_json::json!({"model": model, "ok": true, "exit": 0, "supported": true}));
            0
        }
        Ok(()) => 0,
        Err(r) if a.has("json") => json_refusal(&ui, model, &r),
        Err(r) => fail(&ui, &r),
    }
}

/// `supports`' answer for `tagged` (MODEL with its level, if one is asked): the family, at the level where there is one, and for a plain dense decoder what the dense kind's lowering does not take
/// (`supported`). A model packed at a level (a glyd-v7 directory, a pre-packed repo) is at its own.
fn supports_check(tagged: &str, lossy: bool) -> Done<()> {
    let (model, layout) = level(tagged, lossy)?;
    // (a level is asked by a tag or --lossy; the lossless one has no layout, so a tag's presence says it)
    let asked = (model.len() != tagged.len() || layout.is_some()).then(|| layout.map_or("penguin", level_name));
    let name = said_name(model);
    config_text(model)?;
    if v7_layout(model)?.is_some() || levels::repo_level(model).is_some() {
        return Ok(());
    }
    // (config.json parsed once, with its files' tensors where no builder takes it: a model `fit` and `run` read from its files is one the engine runs,
    // `runtime::generic`; read from its config alone it was refused, "no description of it")
    let c = model_config(model)?;
    crate::support::family_in(&c, &name)?;
    if let Some(level) = asked {
        crate::support::check_in(&c, model, &name, level)?;
    }
    if c.is_dense() {
        supported_in(&name, &c)?;
    }
    Ok(())
}

/// A refusal as `--json` says it: on the standard output, with the exit status it has (3: not supported, 1: not told).
fn json_refusal(ui: &RefCell<Ui>, model: &str, r: &Refusal) -> i32 {
    ui.borrow_mut().clear_live();
    println!("{}", serde_json::json!({"model": model, "ok": false, "exit": r.code, "reason": r.what, "fix": r.fix}));
    r.code
}

/// Whether the engine will certainly run MODEL on this computer, said before anything is downloaded: exit 0 where it will (one line on stdout says on what), 3 where it will not (the reason on
/// stderr), 1 where that could not be told (the Hub did not answer). The checks are `supports`' (the kind of model), the GPU a run would use and its driver, the model's shape and the memory it
/// takes there at the context asked for (the other flags are `run`'s), what a first run writes to the disks, and the KV cache's tables. Without a MODEL: this computer's GPU alone.
pub fn preflight(a: &Args) -> i32 {
    let ui = RefCell::new(Ui::new());
    if a.has("costs") {
        // (the model's cost profile at the level, from its files: what glyd run's planner and the fit page read; docs/cost-profile.md)
        return match a.need(1, "MODEL[:LEVEL]").and_then(|m| crate::costs::costs_json(m, a)) {
            Ok(v) => {
                println!("{}", json::to_python(&v, 2));
                0
            }
            Err(e) => fail(&ui, &cannot(e.msg)),
        };
    }
    match check(a, &ui) {
        Ok(line) => {
            ui.borrow_mut().clear_live();
            if a.has("json") {
                println!("{}", serde_json::json!({"model": a.pos.get(1), "ok": true, "exit": 0, "line": line}));
            } else {
                println!("{line}");
            }
            0
        }
        Err(r) if a.has("json") => json_refusal(&ui, a.pos.get(1).map_or("", String::as_str), &r),
        Err(r) => fail(&ui, &r),
    }
}

fn check(a: &Args, ui: &RefCell<Ui>) -> Done<String> {
    // MODEL's level (its tag, or --lossy) before anything reads the model; below, the model is without its tag
    let (model, layout) = match a.pos.get(1) {
        Some(m) => level(m, a.has("lossy")).map(|(m, l)| (Some(m), l))?,
        None => (None, None),
    };
    let layout = match model {
        Some(m) => load_level(a, m, layout)?.0,
        None => layout,
    };
    if let Some(m) = model {
        table_check(m, layout)?;
    }
    match (model, layout) {
        (Some(m), Some(layout)) => check_lossy(a, m, layout, ui),
        (Some(m), None) => Err(unrun(m)),
        // the GPU a run would use and its driver, with no model
        (None, _) => {
            let gpu = gpu_pick(a)?;
            if let Some(r) = machine::gpu_refusal(&gpu, std::env::consts::ARCH) {
                return Err(r);
            }
            Ok(format!("{} ({} free)", gpu.name, gib(gpu.free)))
        }
    }
}

/// `preflight MODEL[:LEVEL]` (or `--lossy`): the kind of model, the GPU and its driver, the memory, the disk a download takes (a family of the dynamic route at its own levels: `check_dynamic`).
fn check_lossy(a: &Args, model: &str, layout: Layout, ui: &RefCell<Ui>) -> Done<String> {
    match dynamic_family(model) {
        Some(family) if lossy_route(family, layout) => hb_dir_at(model, layout)?,
        Some(family) => return check_dynamic(a, model, family, hb_level(model, layout), ui),
        None => {}
    }
    let c = model_config(model)?;
    let (gpu, gpus) = gpus_pick(a)?;
    if let Some(r) = machine::gpu_refusal(&gpu, std::env::consts::ARCH) {
        return Err(r);
    }
    let plan = plan_level(a, model, layout, &c, None, &gpu, &gpus, v7_layout(model)?.map(|_| Path::new(model)))?;
    crate::ffi::Lib::find().map_err(cannot)?;
    Dev::new(gpu.ordinal).map_err(|e| cannot(e.msg))?;
    let (level, repo) = (level_name(layout), packed_repo(model, level_name(layout)));
    if !Path::new(model).join("config.json").exists() && Source::find(model).is_err() && Source::find(&repo).is_err() {
        // (a model with a pre-packed repo downloads that one, which is smaller)
        let planned = if levels::repo_level(model).is_some() { None } else { store::hub_plan_packed(&repo, level, ui)? };
        let (hub, remote, wanted) = match planned {
            Some(p) => p,
            None => store::hub_plan(model, ui)?,
        };
        let need = hub.missing(&remote, &wanted);
        let models = store::existing_ancestor(&hub::hub_cache());
        if let Some(free) = hub::disk_free(&models) {
            if free < need + (1 << 30) {
                return Err(Refusal::unsupported(
                    format!("the disk holding {} has {} left, and {} are to be downloaded", models.display(), gb(free), gb(need)),
                    format!("Free some space, or keep the models on another drive: HF_HOME=/path/on/that/drive glyd run {model}:{}", level_name(layout)),
                ));
            }
        }
    }
    Ok(format!("{}: {}, {} tokens of context, {} level", gpu.name, said_name(model), plan.context, level_name(layout)))
}

/// MODEL made ready at its level (downloaded, packed for this GPU): what `run` does first, for any model it runs. The directory is printed.
pub fn prepare_cmd(a: &Args) -> i32 {
    let ui = RefCell::new(Ui::new());
    match prepare(a, &ui) {
        Ok(dir) => {
            println!("{}", dir.display());
            0
        }
        Err(r) => fail(&ui, &r),
    }
}

/// `glyd pack MODEL OUT --level LEVEL [--parts TABLE] [--calibrate [--texts FILE]] [--devices N] [--threads N]`: the release of MODEL (downloaded where it is not here) saved in OUT at a lossy level, its codes the
/// nearest ones, or with `--calibrate` those the model's own inputs choose (src/calibrate.rs).
pub fn pack_cmd(a: &Args) -> i32 {
    use crate::ffi::err;
    let packed = || -> crate::ffi::Result<()> {
        let (model, out) = (a.need(1, "MODEL")?, Path::new(a.need(2, "OUT")?));
        let asked = a.flag("level").unwrap_or_default();
        let layout = match asked {
            "kestrel" => Layout::Int6,
            "linnet" => Layout::Int5,
            "wren" => Layout::Int4,
            _ => return err(format!("--level {asked}: kestrel, linnet or wren, the levels the release is packed at")),
        };
        // (`MODEL:wren` says the level a second time: the same one, or it is not this pack that is meant)
        let name = match levels::split_tag(model) {
            (name, Some(tag)) if !Path::new(model).exists() && tag == asked => name,
            (_, Some(tag)) if !Path::new(model).exists() => return err(format!("{model}: the level {tag} in the model's name beside --level {asked}")),
            _ => model,
        };
        let texts = a.flag("texts").map(PathBuf::from);
        if texts.is_some() && !a.has("calibrate") {
            return err("--texts: the texts of --calibrate, which is not asked for");
        }
        let parts = match a.flag("parts") {
            None => None,
            Some(said) => Some(crate::parts::Parts::parse(said, layout).map_err(|e| crate::ffi::Error(format!("--parts {said}: {}", e.msg)))?),
        };
        let device = match a.flag("devices").map(|d| (d, d.trim().parse::<i32>())) {
            None => 0,
            Some((_, Ok(n))) => n,
            Some((d, Err(_))) => return err(format!("--devices {d}: a pack is made on one GPU, by its number")),
        };
        let threads = a.num("threads", 16usize)?;
        let here = store::held(name).map_err(|r| crate::ffi::Error(r.what))?;
        if here.is_none() && fetch(&Args::from(["fetch".to_string(), name.to_string()])) != 0 {
            return err(format!("{name} is not on this computer"));
        }
        let say = |l: &str| eprintln!("glyd pack: {l}");
        if a.has("calibrate") {
            crate::calibrate::pack(name, out, threads, layout, &crate::calibrate::Opts { device, texts, parts }, &say)?;
        } else if let Some(table) = parts {
            crate::pack::run_in_parts(name, out, threads, layout, table)?;
        } else {
            crate::pack::run(name, out, threads, layout)?;
        }
        crate::chunks::write(out, threads)?;
        println!("{}", out.display());
        Ok(())
    };
    match packed() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("glyd pack: {e}");
            1
        }
    }
}

/// MODEL's files downloaded into the Hub cache, no GPU needed (what `run` does first). `--revision R` (a commit, a branch or a tag): as they are there, which the cache then holds
/// beside the newest one (`glyd cluster fetch`: every machine brings the same files).
pub fn fetch(a: &Args) -> i32 {
    let ui = RefCell::new(Ui::new());
    let Ok(tagged) = a.need(1, "MODEL") else { return 1 };
    let r = (|| -> Done<()> {
        // MODEL:LEVEL fetches the level's pre-packed repo (google/gemma-4-12B-it:wren is glyd/gemma-4-12B-wren)
        let (rest, layout) = level(tagged, false)?;
        table_check(rest, layout)?;
        let dynamic = dynamic_family(rest).filter(|f| !layout.is_some_and(|l| lossy_route(f, l)));
        if let (Some(family), Some(l)) = (dynamic, layout) {
            if l != Layout::Tiered {
                return Err(penguin_only(&short_name(rest), family, rest));
            }
        }
        let packed = if dynamic.is_some() { None } else { layout.map(|l| packed_repo(rest, level_name(layout_for(rest, l)))) };
        let model = packed.as_deref().unwrap_or(rest);
        let revision = a.flag("revision").unwrap_or("main");
        // (offline, a model that is here whole has nothing to fetch; which revision that is nobody can say)
        let here = if hub::offline() && revision == "main" { store::held(model)? } else { None };
        if let Some(s) = here {
            ui.borrow_mut().line(&format!("{model} is on this computer already ({}); offline, the Hub was not asked for a newer one.", s.dir.display()));
            return Ok(());
        }
        let (hub, remote, wanted) = store::hub_plan_at(model, revision, &ui, dynamic.is_some())?;
        let text = hub.text(model, revision, "config.json").map_err(|e| match e {
            hub::HubError::Denied(_) => store::refused(&hub, model, Some(&remote)),
            e => Refusal::new(format!("cannot read {model} from the Hugging Face Hub ({e})"), e.fix()),
        })?;
        // (a pre-packed level's model is one the levels' engines run, which the run checks; any other is held to the table here, as `table_check` held its name)
        let c = model_config_of(&text, &short_name(model))?;
        if packed.is_none() && dynamic.is_none() {
            if let Some(line) = worth_fetching(model, &short_name(model), &c)? {
                ui.borrow_mut().line(&line);
            }
        }
        let fetched = hub.missing(&remote, &wanted) > 0;
        store::download(&hub, &remote, &wanted, model, &ui)?;
        // (the model's license as the Hub states it, with its card's link: said by every pull, and by a download's end where it fetched something, #243)
        if !fetched {
            ui.borrow_mut().line(&crate::license::line(&remote.repo, &remote.license, &hub.address()));
        }
        Ok(())
    })();
    match r {
        Ok(()) => 0,
        Err(r) => fail(&ui, &r),
    }
}

/// MODEL's glyd save (a directory, or a Hub repo id in the local cache) checked bit for bit: every pack decoded on the CPU and
/// every tensor against the sha256 glyd.json holds. Lossless (penguin) and wren of a checkpoint trained to four bits hold their
/// source's sha256 (the pack refuses a matrix it cannot give back exactly), so a pass there is the source's weights, every bit.
pub fn verify(a: &Args) -> i32 {
    let Ok(model) = a.need(1, "MODEL") else { return 1 };
    let dir = if Path::new(model).join("glyd.json").exists() {
        PathBuf::from(model)
    } else {
        match Source::find(model) {
            Ok(s) => s.dir,
            Err(e) => {
                eprintln!("glyd verify: {e}");
                return 1;
            }
        }
    };
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let t = Instant::now();
    // (first what its list of pieces says, where it has one: every byte of its weight files)
    match crate::chunks::check(&dir, threads) {
        Ok(None) => {}
        Ok(Some(n)) => println!("{}: its weight files match the SHA-256 of their {n} pieces in {}", dir.display(), crate::chunks::FILE),
        Err(e) => {
            eprintln!("glyd verify: FAILED: {}: {e}", dir.display());
            return 1;
        }
    }
    match glyd_gpu::save::verify(&dir, threads, &glyd_gpu::save::Decoder::Cpu) {
        Ok(v) => {
            let m = std::fs::read_to_string(dir.join("glyd.json")).ok().and_then(|t| json::parse(&t).ok());
            let field = |k: &str| m.as_ref().and_then(|m| m.get(k)).and_then(Value::as_str).map(str::to_string);
            let source = m.as_ref().and_then(|m| m.get("source")).and_then(|s| s.get("repo")).and_then(Value::as_str).unwrap_or("its source").to_string();
            let level = field("level").map_or("penguin".into(), |l| crate::levels::current_kept(&l));
            // (the exact four-bit layout is wren of a QAT checkpoint: its packs refuse anything but its source's weights)
            let exact = level == "penguin" || field("layout").as_deref() == Some(Layout::Int4H.name());
            println!(
                "{}: {} packed tensors decode to their sha256, {} kept as they are match theirs{} ({:.0} s, {threads} threads)",
                dir.display(),
                v.packed,
                v.hashed,
                if v.unchecked > 0 { format!(", {} with no sha256 (saved before glyd 0.25)", v.unchecked) } else { String::new() },
                t.elapsed().as_secs_f64()
            );
            println!(
                "{}",
                if exact {
                    format!("level {level}: every weight is {source}'s, bit for bit")
                } else {
                    format!("level {level}: the save is intact (its weights are rounded from {source}'s, as the level says)")
                }
            );
            // (what becomes of the matrices such a save keeps in 16 bits is the loader's to say; a save it cannot tell of is as intact)
            match crate::parts::kept_words(&dir) {
                Ok(Some(words)) => println!("{words}"),
                Ok(None) => {}
                Err(e) => eprintln!("glyd verify: at what levels its matrices kept in 16 bits are loaded could not be told: {e}"),
            }
            for k in &v.skipped {
                eprintln!("glyd verify: {k:?}: a key of a newer glyd's save than this one ({VERSION}), skipped");
            }
            0
        }
        Err(e) => {
            eprintln!("glyd verify: FAILED: {}: {e}", dir.display());
            1
        }
    }
}

/// What `doctor` says of a driver below `machine::driver_min` (this build's kernels are CUDA 13's, and CUDA 12's where it has them): what it runs, what the engine needs and the exact update; None where it is new enough.
pub fn driver_problem(g: &Gpu) -> Option<String> {
    (g.driver < machine::driver_min(g.cc)).then(|| format!("too old: {}", machine::driver_fix(g.driver, g.cc)))
}

/// `glyd doctor [--json] [--bundle [FILE]]`: src/doctor.rs.
pub fn doctor(a: &Args) -> i32 {
    crate::doctor::run(a)
}

/// The terminal's echo off while a secret is typed, and back on however the read ends (Ctrl-C included: the handler puts the terminal back before it leaves).
#[cfg(unix)]
mod echo {
    use std::sync::atomic::{AtomicBool, Ordering};
    // glibc's struct termios on Linux (x86-64 and aarch64): 60 bytes, c_lflag the fourth 32-bit word; ECHO is octal 10.
    static mut SAVED: [u32; 32] = [0; 32];
    static OFF: AtomicBool = AtomicBool::new(false);
    extern "C" {
        fn tcgetattr(fd: i32, t: *mut u32) -> i32;
        fn tcsetattr(fd: i32, how: i32, t: *const u32) -> i32;
        fn signal(sig: i32, handler: usize) -> usize;
        fn _exit(code: i32) -> !;
    }
    extern "C" fn on_int(_: i32) {
        restore();
        // SAFETY: _exit is async-signal-safe.
        unsafe { _exit(130) }
    }
    /// Echo off on standard input; false where it cannot be (not a terminal, or not Linux, whose termios this is).
    pub fn off() -> bool {
        if !cfg!(target_os = "linux") {
            return false;
        }
        // SAFETY: SAVED is only touched here and in `restore`, on this thread or in the handler this thread's read is waiting under; the buffer is larger than any platform's termios.
        unsafe {
            let saved = std::ptr::addr_of_mut!(SAVED) as *mut u32;
            if tcgetattr(0, saved) != 0 {
                return false;
            }
            let mut t = [0u32; 32];
            std::ptr::copy_nonoverlapping(saved, t.as_mut_ptr(), 32);
            t[3] &= !0o10;
            if tcsetattr(0, 0, t.as_ptr()) != 0 {
                return false;
            }
            OFF.store(true, Ordering::SeqCst);
            signal(2, on_int as *const () as usize);
        }
        true
    }
    pub fn restore() {
        if OFF.swap(false, Ordering::SeqCst) {
            // SAFETY: the terminal settings `off` saved.
            unsafe {
                tcsetattr(0, 0, std::ptr::addr_of!(SAVED) as *const u32);
            }
        }
    }
}

/// Windows: the console keeps its echo (`off` is false: the caller says the token will show).
// ponytail: SetConsoleMode without ENABLE_ECHO_INPUT would hide it, if a Windows user asks
#[cfg(not(unix))]
mod echo {
    pub fn off() -> bool {
        false
    }
    pub fn restore() {}
}

/// A Hugging Face token read from a line and saved where `hf login` keeps it.
pub fn login(_a: &Args) -> i32 {
    let ui = RefCell::new(Ui::new());
    let tty = std::io::stdin().is_terminal();
    if tty {
        eprintln!("Paste a Hugging Face token (a read token from https://huggingface.co/settings/tokens), then press Enter. It is not shown.");
    }
    let hidden = tty && echo::off();
    let mut line = String::new();
    let _ = std::io::stdin().lock().read_line(&mut line);
    if hidden {
        echo::restore();
        eprintln!();
    }
    let token = line.trim().to_string();
    if token.is_empty() {
        return fail(&ui, &Refusal::new("no token was given", "Run glyd login again and paste one"));
    }
    let h = Hub::new(hub::endpoint().as_str(), Some(token.clone()), hub::hub_cache(), 1 << 20, 1);
    match h.whoami() {
        Ok(who) => match hub::save_token(&token) {
            Ok(p) => {
                println!("Logged in{}; the token is saved in {}.", if who.is_empty() { String::new() } else { format!(" as {who}") }, p.display());
                if let Some(k) = hub::token_variable().filter(|k| std::env::var(k).is_ok_and(|v| v.trim() != token)) {
                    println!("{k} is set in the environment and goes before it: take it out there for this login to be used.");
                }
                0
            }
            Err(e) => fail(&ui, &Refusal::new(format!("cannot save the token: {e}"), "Set HF_TOKEN=TOKEN in the environment instead")),
        },
        Err(hub::HubError::Denied(_)) => {
            fail(&ui, &Refusal::new("the Hub did not accept that token", "Make a new one at https://huggingface.co/settings/tokens and run glyd login again"))
        }
        Err(e) => fail(&ui, &Refusal::new(format!("cannot reach the Hugging Face Hub ({e})"), e.fix())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::sizing::{expert_cache, expert_cache_for, hb_dir_experts, held_in_memory, lossy_plan, lossy_plan_with};
    use crate::plan::{Kind, GEMMA_CHUNK, LOSSY_MIN_CTX, LOSSY_WORK};
    use crate::runtime::config::mc;

    /// The audit of 2026-12-10: a reranker's start line ended "the chat page at /, the API at /v1", though it writes no text and a chat request to it is refused.
    /// A model that writes text still says its chat page; an embedding model and a reranker name the route they answer instead; every line keeps the words
    /// `glyd service` reads the port from.
    #[test]
    fn the_start_line_offers_a_chat_page_only_to_a_model_that_writes_text() {
        let chat = served_line("granite4.2:3b", "127.0.0.1:8000", None);
        assert_eq!(chat, "granite4.2:3b is served at http://127.0.0.1:8000: the chat page at /, the API at /v1 (OpenAI-compatible). Ctrl-C stops it.");
        let rerank = served_line("nvidia/Nemotron-3.5-Rerank-1B-BF16", "127.0.0.1:8000", Some(true));
        assert!(rerank.contains("POST /v1/rerank") && !rerank.contains("the chat page at /,") && rerank.ends_with("Ctrl-C stops it."), "{rerank}");
        let embed = served_line("org/embedder", "127.0.0.1:8000", Some(false));
        assert!(embed.contains("POST /v1/embeddings") && !embed.contains("the chat page at /,"), "{embed}");
        for line in [&chat, &rerank, &embed] {
            assert!(line.contains(" is served at http://127.0.0.1:8000: "), "{line}");
        }
    }

    /// A model's folder with no chat template is said before the load, with what to do; one that has a template in any of the places it is read from, a family's own
    /// or the operator's is not.
    #[test]
    fn a_folder_without_a_chat_template_is_said() {
        let dir = std::env::temp_dir().join(format!("glyd-cli-no-template-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("tokenizer-compat")).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type": "qwen3"}"#).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), r#"{"eos_token": "x"}"#).unwrap();
        let run = args(&["serve", "m"]);
        let said = no_template(&run, "m", &dir, None).expect("said");
        assert!(
            said.starts_with("m has no chat template in its files") && said.contains("glyd pull ORG/NAME") && said.contains("--chat-template FILE"),
            "{said}"
        );
        assert_eq!(no_template(&run, "m", &dir, Some("{{ messages }}")), None);
        assert_eq!(no_template(&args(&["serve", "m", "--chat-template", "t.jinja"]), "m", &dir, None), None);
        for file in ["chat_template.jinja", crate::chat::COMPAT_TEMPLATE] {
            std::fs::write(dir.join(file), "{{ messages }}").unwrap();
            assert_eq!(no_template(&run, "m", &dir, None), None, "{file}");
            std::fs::remove_file(dir.join(file)).unwrap();
        }
        std::fs::write(dir.join("tokenizer_config.json"), r#"{"chat_template": "{{ messages }}"}"#).unwrap();
        assert_eq!(no_template(&run, "m", &dir, None), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// #567: what the operator sets for the chat template is read from the flags (llama.cpp's and vLLM's names for the default arguments, `--no-think` as the one
    /// argument it is, the table from an effort), and a value a flag does not take, or a template file that does not parse, stops the start in words before the model loads.
    #[test]
    fn the_operators_flags_for_the_chat_template() {
        let args = |words: &[&str]| Args::from(["serve", "m:wren"].iter().chain(words).map(|w| w.to_string()));
        assert_eq!(operator_of(&args(&[])).ok().unwrap(), server::Operator::default());
        let op = operator_of(&args(&["--chat-template-kwargs", r#"{"lang":"fr","enable_thinking":true}"#, "--no-think"])).ok().unwrap();
        assert_eq!(
            (json::to_compact(&Value::Object(op.template_kwargs.clone())).as_str(), op.thinking()),
            (r#"{"lang":"fr","enable_thinking":false}"#, Some(false))
        );
        assert_eq!(operator_of(&args(&["--no-think"])).ok().unwrap(), server::Operator::no_think());
        // (vLLM's name for the default arguments, and its table)
        let op = operator_of(&args(&[
            "--default-chat-template-kwargs",
            r#"{"n":3}"#,
            "--reasoning-effort-map",
            r#"{"xhigh":"high","low":{"enable_thinking":false}}"#,
        ]))
        .ok()
        .unwrap();
        assert_eq!((op.template_kwargs.len(), op.effort_map.len(), op.thinking()), (1, 2, None));
        for (bad, says) in [
            (vec!["--chat-template-kwargs", "[1]"], "not a JSON object"),
            (vec!["--chat-template-kwargs", "{lang}"], "not JSON"),
            (vec!["--reasoning-effort-map", r#"{"extreme":"high"}"#], "extreme is not a reasoning effort"),
            (vec!["--reasoning-effort-map", r#"{"high":3}"#], "the value of high"),
        ] {
            let r = operator_of(&args(&bad)).err().unwrap();
            assert!(r.what.contains(says), "{bad:?}: {}", r.what);
        }
        // the default budget of a reply's thinking, with llama.cpp's values
        for (words, want) in [
            (vec!["--reasoning-budget", "256"], Some(256)),
            (vec!["--reasoning-budget", "0"], Some(0)),
            (vec!["--reasoning-budget", "-1"], None),
            (vec![], None),
        ] {
            assert_eq!(operator_of(&args(&words)).ok().unwrap().reasoning_budget, want, "{words:?}");
        }
        assert!(operator_of(&args(&["--reasoning-budget", "lots"])).err().unwrap().what.contains("--reasoning-budget lots"));
        // (llama.cpp's message where the budget ends the thinking)
        let m = operator_of(&args(&["--reasoning-budget", "64", "--reasoning-budget-message", "Time to answer."])).ok().unwrap();
        assert_eq!((m.reasoning_budget, m.budget_message.as_deref()), (Some(64), Some("Time to answer.")));
        // the strict level of tool calls: forced unless said
        assert_eq!(operator_of(&args(&[])).ok().unwrap().tool_strict, server::Strict::Forced);
        for (l, want) in
            [("off", server::Strict::Off), ("ALL", server::Strict::All), ("forced", server::Strict::Forced), ("function", server::Strict::Function)]
        {
            assert_eq!(operator_of(&args(&["--tool-strict", l])).ok().unwrap().tool_strict, want);
        }
        assert!(operator_of(&args(&["--tool-strict", "some"])).err().unwrap().what.contains("off, forced, function, all"));
        // vLLM's streaming flags and its fingerprint's modes: none set unless said
        let o = operator_of(&args(&["--stream-interval", "4", "--enable-force-include-usage", "--sse-keep-alive-interval", "0", "--fingerprint-mode", "hash"]))
            .ok()
            .unwrap();
        assert_eq!((o.stream_interval, o.force_usage, o.keep_alive, o.fingerprint), (Some(4), true, Some(0), server::Fingerprint::Hash));
        let d = operator_of(&args(&[])).ok().unwrap();
        assert_eq!((d.stream_interval, d.force_usage, d.keep_alive, d.fingerprint), (None, false, None, server::Fingerprint::Full));
        let c = operator_of(&args(&["--fingerprint-mode", "custom", "--fingerprint-value", "mine"])).ok().unwrap();
        assert_eq!(c.fingerprint, server::Fingerprint::Custom("mine".to_string()));
        for (words, said) in [
            (&["--stream-interval", "0"][..], "not a number of tokens"),
            (&["--fingerprint-mode", "custom"][..], "needs --fingerprint-value"),
            (&["--fingerprint-value", "mine"][..], "only with --fingerprint-mode custom"),
            (&["--fingerprint-mode", "some"][..], "one of full, hash, custom, none"),
        ] {
            assert!(operator_of(&args(words)).err().unwrap().what.contains(said), "{words:?}");
        }
        // the cap on a place's log-probabilities: 20 unless said; -1 (the whole vocabulary) refused in words
        assert_eq!((max_logprobs_of(&args(&[])).ok(), max_logprobs_of(&args(&["--max-logprobs", "100"])).ok()), (Some(20), Some(100)));
        assert!(max_logprobs_of(&args(&["--max-logprobs", "-1"])).err().unwrap().what.contains("whole vocabulary"));
        assert!(max_logprobs_of(&args(&["--max-logprobs", "many"])).err().unwrap().what.contains("not a number"));
        // what an image may fetch and how many a prompt may carry: the safe side unless said
        assert_eq!(media_of(&args(&[])).ok(), Some(crate::vision::Media::default()));
        let m = media_of(&args(&[
            "--allowed-media-domains",
            "Images.Example.org, cdn.example.org",
            "--media-allow-private-urls",
            "--limit-mm-per-prompt",
            r#"{"image": {"count": 3}, "audio": 2}"#,
            "--image-fetch-timeout",
            "5",
            "--max-image-fetch-size",
            "1000",
            "--media-memory",
            "1073741824",
        ]))
        .ok()
        .unwrap();
        assert_eq!(
            (m.domains, m.allow_private, m.per_prompt, m.per_prompt_audio, m.timeout.as_secs(), m.max_bytes, m.memory),
            (vec!["images.example.org".to_string(), "cdn.example.org".to_string()], true, 3, 2, 5, 1000, Some(1 << 30))
        );
        for (words, said) in [
            (["--limit-mm-per-prompt", r#"{"video": 1}"#], "video is not read"),
            (["--limit-mm-per-prompt", "4"], "not a JSON object"),
            (["--image-fetch-timeout", "0"], "not a number of seconds"),
            (["--max-image-fetch-size", "big"], "not a number of bytes"),
            (["--media-memory", "1000"], "1 MiB or more"),
        ] {
            assert!(media_of(&args(&words)).err().unwrap().what.contains(said), "{words:?}");
        }
        // the operator's bounds of the requests: none but the requests in flight unless said; vLLM's name of the tokens' bound too; 0 seconds is no bound
        assert_eq!(admission_of(&args(&[])).ok(), Some(crate::ops::Admission::default()));
        let b = admission_of(&args(&[
            "--max-in-flight",
            "64",
            "--max-concurrent-requests",
            "8",
            "--max-queued-requests",
            "16",
            "--max-num-queued-tokens",
            "40000",
            "--waiting-timeout",
            "30",
            "--running-timeout",
            "0",
            "--payload-limit",
            "2000000",
        ]))
        .ok()
        .unwrap();
        assert_eq!(
            (b.max_in_flight, b.max_concurrent, b.max_queued, b.max_queued_tokens, b.waiting_timeout, b.running_timeout, b.max_body),
            (64, Some(8), Some(16), Some(40_000), Some(std::time::Duration::from_secs(30)), None, 2_000_000)
        );
        assert!(!b.priority && admission_of(&args(&["--scheduling-policy", "priority"])).ok().is_some_and(|b| b.priority));
        for (words, said) in [
            (["--max-queued-requests", "0"], "not a number of requests waiting"),
            (["--waiting-timeout", "soon"], "not a number of seconds"),
            (["--scheduling-policy", "lpm"], "not a policy"),
            (["--first-token-target", "0"], "not a number of seconds above 0"),
            (["--kv-free-floor", "1.5"], "not a share of the cache"),
            (["--admission-order", "random"], "not an order"),
            (["--priority-scheduling-preemption-threshold", "-1"], "not a number"),
            (["--key-policy", "{\"abc\": {}}"], "16 to 64 hex digits"),
            (["--key-policy", "{\"*\": {\"weight\": 0}}"], "weight must be"),
            (["--key-policy", "{\"*\": {\"priority\": [3, 1]}}"], "the first no more than the second"),
        ] {
            assert!(admission_of(&args(&words)).err().unwrap().what.contains(said), "{words:?}");
        }
        // #578 to #580: a first-token target, the floor of the free pages, the wait cap, a preemption on arrival, the order and its aging, the keys' rules
        let key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let policy = format!(r#"{{"sha256:{key}": {{"weight": 3, "priority": [-5, 5]}}, "*": {{"priority": [0, 10]}}}}"#);
        let b = admission_of(&args(&[
            "--first-token-target",
            "0.5",
            "--kv-free-floor",
            "0.05",
            "--wait-cap",
            "20",
            "--priority-scheduling-preemption-threshold",
            "10",
            "--admission-order",
            "shortest-prefill-first",
            "--admission-aging",
            "3",
            "--key-policy",
            &policy,
        ]))
        .ok()
        .unwrap();
        assert_eq!(
            (b.first_token_target, b.kv_free_floor, b.wait_cap, b.preempt_over, b.order, b.aging),
            (
                Some(std::time::Duration::from_millis(500)),
                Some(0.05),
                Some(std::time::Duration::from_secs(20)),
                Some(10),
                crate::ops::Order::ShortestPrefill,
                std::time::Duration::from_secs(3)
            )
        );
        let keys = b.keys.unwrap();
        let id = u64::from_str_radix(&key[..16], 16).unwrap();
        assert_eq!((keys.rule(id).weight, keys.rule(id).priorities, keys.rule(id).label.as_str()), (3, Some((-5, 5)), "sha256:0123456789abcdef"));
        assert_eq!((keys.rule(7).weight, keys.rule(7).priorities, keys.rule(0).label.as_str()), (1, Some((0, 10)), "other"));
        // the Responses API's store: its defaults unless said; 0 responses keeps none, `never` no idle time
        assert_eq!(responses_of(&args(&[])).ok(), Some(crate::server::stored::Bounds::default()));
        let r = responses_of(&args(&["--responses-store", "0", "--responses-store-bytes", "4096", "--responses-store-ttl", "never"])).ok().unwrap();
        assert_eq!(r, crate::server::stored::Bounds { count: 0, bytes: 4096, idle: None });
        assert_eq!(responses_of(&args(&["--responses-store-ttl", "2h"])).ok().unwrap().idle, Some(std::time::Duration::from_secs(7200)));
        for (words, said) in [(["--responses-store-bytes", "0"], "not a number of bytes"), (["--responses-store-ttl", "soon"], "not a time")] {
            assert!(responses_of(&args(&words)).err().unwrap().what.contains(said), "{words:?}");
        }
        // the scheduler's: none unless said; 0 (and an interval of 1) is none
        assert_eq!(knobs_of(&args(&["--long-prefill-token-threshold", "0", "--prefill-schedule-interval", "1"])).ok(), Some(crate::sched::Knobs::default()));
        let k = knobs_of(&args(&[
            "--max-num-active-seqs",
            "2",
            "--long-prefill-token-threshold",
            "512",
            "--prefill-schedule-interval",
            "4",
            "--batch-wait-timeout-ms",
            "20",
            "--long-prefill-token-threshold-adaptive",
            "--max-long-partial-prefills",
            "1",
        ]))
        .ok()
        .unwrap();
        let want = crate::sched::Knobs {
            max_active: Some(2),
            long_prefill: Some(512),
            prefill_interval: Some(4),
            batch_wait: Some(std::time::Duration::from_millis(20)),
            fair_share: true,
            max_long: Some(1),
        };
        assert_eq!(k, want);
        assert!(knobs_of(&args(&["--max-num-active-seqs", "0"])).err().unwrap().what.contains("not a number of sequences"));
        // (vLLM's other two levels are refused with why: they hold some calls otherwise than the nearest of Glyd's)
        for (l, nearest) in [("auto", "forced"), ("parameter", "all")] {
            let what = operator_of(&args(&["--tool-strict", l])).err().unwrap().what;
            assert!(what.contains(&format!("vLLM's {l} is not read as {nearest}")), "{what}");
        }
        // the template file: checked before anything is loaded, its line named
        let file = std::env::temp_dir().join(format!("glyd-cli-template-{}.jinja", std::process::id()));
        std::fs::write(&file, "{% for m in messages %}{{ m.content }}{% endfor %}").unwrap();
        let path = file.to_str().unwrap();
        assert!(template_check(&args(&["--chat-template", path])).is_ok());
        assert_eq!(template_file(&args(&["--chat-template-file", path])), Some(file.as_path()));
        std::fs::write(&file, "one\ntwo {% if %}\n").unwrap();
        let r = template_check(&args(&["--chat-template", path])).err().unwrap();
        assert!(r.what.contains(path) && r.what.contains("line 2: the template does not parse"), "{}", r.what);
        let _ = std::fs::remove_file(&file);
        assert!(template_check(&args(&["--chat-template", path])).is_err(), "a file that is not there");
    }

    /// `serve --with`'s two models in step: what one tells the other arrives in order, and a model that fails (its thread ended, its end of the pair gone) ends the other's wait at
    /// once (None) instead of leaving it waiting for a model that is not coming.
    #[test]
    fn a_pair_hears_its_partner_in_order_and_hears_none_once_it_is_gone() {
        let ((to_two, from_one), (to_one, from_two)) = (mpsc::channel(), mpsc::channel());
        let one = Pair { first: true, tell: to_two, hear: from_two };
        let two = std::thread::spawn(move || {
            let two = Pair { first: false, tell: to_one, hear: from_one };
            let heard = (two.hear(), two.hear());
            two.tell(8001);
            heard
            // (its end of the pair goes with the thread)
        });
        one.tell(0);
        one.tell(8000);
        assert_eq!(two.join().unwrap(), (Some(0), Some(8000)), "the first's memory made, then its port");
        assert_eq!(one.hear(), Some(8001));
        let t = Instant::now();
        assert_eq!(one.hear(), None, "a partner that is gone ends the wait");
        assert!(t.elapsed() < std::time::Duration::from_secs(1));
    }

    /// R12: a release's expert cache on the dynamic route (`release_experts`, `expert_cache`), a small DeepSeek-V4's (`dsv4_ref::random`: the release's formats at
    /// widths the kernels take): with the GPU's room for its weights besides the experts and a third of the experts, places for some of each layer's on one GPU
    /// and every expert in memory; with less memory than its experts, refused (the disk tier is hummingbird's).
    #[cfg(feature = "dev")]
    #[test]
    fn a_releases_experts_are_cached_in_memory() {
        let dir = std::env::temp_dir().join(format!("glyd-cli-relcache-{}", std::process::id()));
        crate::dsv4_ref::random(&dir, None).unwrap();
        let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let nl = crate::dynamic::split::config_num(&text, "num_hidden_layers").unwrap();
        let expert = |n: &str| n.contains(".experts.");
        let (per, _) = crate::dynamic::split::layer_bytes_where(&dir, nl, 100, 100, &expert).unwrap();
        let (dense, base) =
            crate::dynamic::split::layer_bytes_where(&dir, nl, crate::dynamic::split::CODED_PCT, crate::dynamic::split::TIERED_PCT, &|n| !expert(n)).unwrap();
        let all: u64 = per.iter().sum();
        assert!(all > 0);
        // (one sequence's keys, values and states at 16 tokens, as the planner holds them: its lowered description's)
        let low = crate::plan::sizing::lowered("tiny", &mc(&text), 16 + crate::plan::sizing::DYN_CHUNK + 16).unwrap_or_else(|e| panic!("{e:?}"));
        let kv: u64 = crate::dynamic::layer_rooms(&low, 16, crate::plan::sizing::DYN_CHUNK).iter().sum();
        let room = vec![(0, dense.iter().sum::<u64>() + base + kv + all / 3)];
        let table = crate::sizes::Table::from_dir(&dir).unwrap();
        let src = crate::plan::sizing::release_experts(&table, &mc(&text), nl, false).unwrap();
        let k = expert_cache(&src, &room, "tiny", &[], Some(all + crate::plan::host_keep(all) + (1 << 30)), true).unwrap();
        let experts = k.experts;
        // (room for a token's experts beside the layers' weights: no dense layer in the computer's memory; DeepSeek-V4's loader keeps none there)
        assert_eq!(k.dense, (0, 0));
        assert!(k.cuts.is_empty() && k.devices == vec![0] && k.places[0] > 0 && k.places[0] < experts, "{:?} of {experts}", k.places);
        assert_eq!((k.all, k.ram), (all, all));
        assert!(k.on_gpus <= room[0].1);
        let e = expert_cache(&src, &room, "tiny", &[], Some(all / 2 + crate::plan::HOST_MARGIN), true).unwrap_err();
        assert!(e.what.contains("keeps the experts its GPUs do not hold in the computer's memory"), "{}", e.what);
        // (the plan `run` loads and `fit` prints, on a GPU of that room: the cache's layers are the model's layers of experts, and its bytes all the experts')
        let free = (0..40).fold((0u64, 64u64 << 30), |(lo, hi), _| {
            let mid = lo + (hi - lo) / 2;
            if crate::plan::dynamic_room_of(mid) >= room[0].1 {
                (lo, mid)
            } else {
                (mid + 1, hi)
            }
        });
        let gpu = Target {
            ordinal: 0,
            name: "NVIDIA GeForce RTX 4080 SUPER".into(),
            cc: (8, 9),
            total: free.1,
            free: free.1,
            host: None,
            cublas: Some(false),
            rate: 0.0,
            own_host: None,
        };
        let host = Some(all + crate::plan::host_keep(all) + (1 << 30));
        let p =
            size_dynamic(&args(&["run", "tiny", "--context", "16"]), "tiny", &table, Some(&dir), &mc(&text), "DeepSeek-V4", &[gpu], host, &|_| false).unwrap();
        let c = p.experts.expect("a release's expert cache is in the plan");
        assert_eq!((c.layers, c.experts), (per.iter().filter(|&&b| b > 0).count(), experts));
        assert_eq!((c.host_bytes(), p.ram_bytes(), p.disk_bytes()), (all, all, 0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A hummingbird directory's expert cache on the dynamic route (`hb_dir_experts`, `expert_cache`), a tiny GLM-5.3-Flash's: with the GPU's room for its weights besides the experts and a third of the experts, places for some of each layer's
    /// on one GPU and every expert in memory where the computer has room for them; its memory less than all of them, the rest on the disk; less than a token's experts in every layer, refused.
    #[test]
    fn a_hummingbird_directory_is_cached_in_memory_and_on_the_disk() {
        let dir = std::env::temp_dir().join(format!("glyd-cli-hbcache-{}", std::process::id()));
        let src = dir.join("src");
        let d = crate::hb_pack::tests::release(&src, "glm53flash_model");
        let u = crate::hb_codec::Usage {
            model: "tiny".into(),
            tokens: 1,
            layers: crate::hb_pack::moe_layers(&d)
                .unwrap()
                .iter()
                .map(|m| crate::hb_codec::LayerUse { block: m.block, counts: (0..m.experts as u64).collect() })
                .collect(),
        };
        std::fs::write(dir.join("usage.json"), u.to_json()).unwrap();
        let out = dir.join("out");
        crate::hb_pack::run(src.to_str().unwrap(), &out, 2, &dir.join("usage.json")).unwrap();
        let text = std::fs::read_to_string(out.join("config.json")).unwrap();
        let nl = crate::dynamic::split::config_num(&text, "num_hidden_layers").unwrap();
        let hb = crate::hb_pack::HbDir::open(&out).unwrap().unwrap();
        let all: u64 = hb.layers.iter().map(|r| crate::hbg_store::layer_store_bytes(r).unwrap()).sum();
        let (dense, base) =
            crate::dynamic::split::layer_bytes_with(&out, nl, crate::dynamic::split::CODED_PCT, crate::dynamic::split::TIERED_PCT, &|_| true, false).unwrap();
        let sh = crate::plan::Shape::from_config(&text).unwrap();
        let kv = ((sh.kv_full * 16.0 + sh.kv_sliding * 16f64.min(sh.window.max(1) as f64) + sh.state) / nl as f64) as u64 * nl as u64;
        let room = vec![(0, dense.iter().sum::<u64>() + base + kv + all / 3)];
        // (each layer's sequences beside its weights: here the room's share of them)
        let kv_layers = vec![kv / nl as u64; nl];
        let src = hb_dir_experts(&out, &mc(&text), nl, false).unwrap();
        let k = expert_cache(&src, &room, "tiny", &kv_layers, Some(all + crate::plan::host_keep(all) + (1 << 30)), true).unwrap();
        assert_eq!(k.dense, (0, 0));
        assert!(k.cuts.is_empty() && k.devices == vec![0] && k.places.len() == 1, "{:?} {:?} {:?}", k.cuts, k.devices, k.places);
        assert!(k.places[0] > 0 && k.places[0] < k.experts, "{:?} of {}", k.places, k.experts);
        assert_eq!((k.all, k.ram), (all, all));
        assert!(k.on_gpus <= room[0].1);
        // memory for half of them: the rest on the disk
        let k = expert_cache(&src, &room, "tiny", &kv_layers, Some(all / 2 + crate::plan::host_keep(all / 2) + 1), true).unwrap();
        assert_eq!(k.ram, all / 2);
        // none to give: refused
        let e = expert_cache(&src, &room, "tiny", &kv_layers, Some(crate::plan::HOST_MARGIN), true).unwrap_err();
        assert!(e.what.contains("in the computer's memory and on the disk"), "{}", e.what);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A model of which a pack is here and the release is not has its config.json from beside the pack, at whichever level: it runs by its name with no connection.
    #[test]
    fn a_downloaded_pack_tells_its_models_description() {
        let root = std::env::temp_dir().join(format!("glyd-cli-packconfig-{}", std::process::id()));
        let held = |repo: &str| Some(root.join(repo.replace('/', "--"))).filter(|d| d.is_dir());
        for (repo, at) in [("glyd/a-8B-wren", ""), ("glyd/b-8B-kestrel", ""), ("glyd/c-8B-hummingbird", "model"), ("glyd/d-8B-linnet", "elsewhere")] {
            let dir = root.join(repo.replace('/', "--")).join(at);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.json"), repo).unwrap();
        }
        let found =
            ["org/a-8B", "org/b-8B", "org/c-8B", "org/d-8B", "org/e-8B"].map(|m| config_of_a_pack(&held, m).map(|p| std::fs::read_to_string(p).unwrap()));
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(found.map(|f| f.unwrap_or_default()), ["glyd/a-8B-wren", "glyd/b-8B-kestrel", "glyd/c-8B-hummingbird", "", ""]);
    }

    /// The chat of a `glyd run` at a terminal is of a server's kind: of one user and for this computer alone, whatever else it was told, on the port it was given.
    #[test]
    fn a_chat_with_a_page_is_a_server_for_this_computer_alone() {
        let a = as_a_server(&Args::from(
            ["run", "org/m:wren", "--port", "8123", "--users", "8", "--host", "0.0.0.0", "--context", "4096"].map(String::from).to_vec(),
        ));
        assert_eq!(a.pos, ["serve", "org/m:wren"]);
        assert_eq!(["users", "host", "port", "context"].map(|f| a.flag(f)), [Some("1"), Some("127.0.0.1"), Some("8123"), Some("4096")]);
        let page = chat_line(Some("http://127.0.0.1:8000"));
        assert!(page.starts_with("Chat here, or in your browser at http://127.0.0.1:8000. /bye leaves"), "{page}");
        assert!(chat_line(None).starts_with("Chat here. /bye leaves"));
        // (nothing of the server is printed under the prompt, and what it said is there where it stops)
        let ui = RefCell::new(Ui::listening());
        opens_the_chat(&ui, None);
        ui.borrow_mut().line("Conversations that leave the GPU are kept.");
        assert_eq!(ui.borrow().heard(), [chat_line(None)]);
        fail(&ui, &Refusal::new("the GPU is gone", ""));
        assert_eq!(ui.borrow().heard()[1..], ["Conversations that leave the GPU are kept.", "glyd: the GPU is gone."]);
        // (the page opens by itself where no model was named, and not where the person says so)
        let opens = |by_itself, words: &[&str]| Opening { keep: None, by_itself }.opens(&Args::from(words.iter().map(|w| w.to_string()).collect::<Vec<_>>()));
        assert_eq!([opens(true, &["run"]), opens(true, &["run", "--no-open"]), opens(false, &["run", "m"])], [true, false, false]);
        assert!(!has_a_page(&Args::from(["run", "m", "--prompt", "hi"].map(String::from).to_vec())));
    }

    /// wren on a QAT checkpoint: the exact four-bit layout, its pre-packed repo by its short name, and a saved i4x directory taken as wren.

    #[test]
    fn wren_on_a_qat_checkpoint_is_exact() {
        let m = "google/gemma-4-31B-it-qat-q4_0-unquantized";
        let tagged = format!("{m}:wren");
        let (rest, layout) = level(&tagged, false).unwrap();
        assert_eq!((rest, layout), (m, Some(Layout::Int4)));
        assert_eq!(layout_for(m, Layout::Int4), Layout::Int4H);
        assert_eq!(layout_for("google/gemma-4-31B-it", Layout::Int4), Layout::Int4H);
        assert_eq!(layout_for("Qwen/Qwen3.8-27B", Layout::Int4), Layout::Int4);
        assert_eq!(layout_for(m, Layout::Int6), Layout::Int6);
        assert_eq!(packed_repo(m, level_name(Layout::Int4H)), "glyd/gemma-4-31B-wren");
        assert_eq!(packed_repo("google/gemma-4-12B-it", "penguin"), "glyd/gemma-4-12B-penguin");
        assert_eq!(packed_repo("glyd/gemma-4-12B-wren", "wren"), "glyd/gemma-4-12B-wren");
        assert!(level("google/gemma-4-12B-it:wren", false).is_ok() && is_qat("google/gemma-4-12B-it") && !is_qat("google/gemma-4-12B"));
        assert_eq!(packed_repo("google/gemma-4-12B", "penguin"), "glyd/gemma-4-12B-base-penguin");
        assert_eq!(v7_level(m, Some(Layout::Int4H), Some(Layout::Int4)).unwrap(), Some(Layout::Int4H));
        assert!(v7_level(m, Some(Layout::Int4H), Some(Layout::Int6)).is_err());
    }
    use crate::ui::CANNOT;

    /// The plain dense kind's sizing case (a pre-norm dense decoder of 36 layers of 4,096, 32 query heads over 8 of 128: no release's by name), and a config of a
    /// kind this engine has no description of. `architectures` and `model_type` are what the description builder reads: its input, not a subject.
    const OTHER: &str =
        r#"{"architectures": ["OtherForCausalLM"], "model_type": "other", "hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32}"#;
    const DENSE: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 12288,
        "vocab_size": 151936, "rms_norm_eps": 1e-06, "rope_theta": 1000000, "max_position_embeddings": 40960, "tie_word_embeddings": false, "rope_scaling": null, "sliding_window": null, "use_sliding_window": false}"#;

    fn dir_with(name: &str, config: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("glyd-engine-cli-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), config).unwrap();
        d
    }

    fn gpu(name: &str, cc: (i32, i32), free_gib: u64) -> Gpu {
        Gpu { name: name.to_string(), cc, sms: 58, total: (free_gib + 1) << 30, free: free_gib << 30, driver: 13000, count: 1, ordinal: 0, shares: None }
    }

    fn args(v: &[&str]) -> Args {
        Args::from(v.iter().map(|s| s.to_string()))
    }

    /// The checks that keep another web page's script, and a name that DNS points at this computer, away from the server are on for every address of this computer's own, the one the program chooses (no `--host`) and a
    /// loopback one the user names alike; the server listens on 127.0.0.1 unless told another address, and is not told another without a key (or `--insecure-no-auth`).
    #[test]
    fn the_host_checks_are_on_for_this_computers_own_address_and_a_server_opens_to_the_network_only_with_a_key() {
        let status = |addr: std::net::SocketAddr, host: &str| -> u16 {
            let mut c = std::net::TcpStream::connect(("127.0.0.1", addr.port())).unwrap(); // (a server on every address is reached by this computer's own)
            c.write_all(format!("GET /health HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").as_bytes()).unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            out.split_whitespace().nth(1).unwrap().parse().unwrap()
        };
        let (tx, _rx) = mpsc::channel();
        let own = listen_after(&args(&["serve", "m", "--port", "0"]), "m", 4096, tx.clone(), None).map_err(|r| r.to_string()).unwrap();
        assert!(own.ip().is_loopback(), "the default address is {own}");
        assert_eq!((status(own, "evil.example"), status(own, "localhost:8000"), status(own, "127.0.0.1")), (421, 200, 200));
        let chosen =
            listen_after(&args(&["serve", "m", "--host", "127.0.0.1", "--port", "0"]), "m", 4096, tx.clone(), None).map_err(|r| r.to_string()).unwrap();
        assert_eq!((status(chosen, "evil.example"), status(chosen, "localhost:8000")), (421, 200));
        // an address that is not this computer's own: refused with no key, answered with one or with the user's word (and then any Host is, there being no list of names)
        for host in ["0.0.0.0", "::", "192.168.1.5"] {
            let refused = listen_after(&args(&["serve", "m", "--host", host, "--port", "0"]), "m", 4096, tx.clone(), None).map(|_| ()).unwrap_err();
            assert!(refused.to_string().contains("--insecure-no-auth") && refused.to_string().contains("GLYD_API_KEY"), "{host}: {refused}");
        }
        let keyed = listen_after(&args(&["serve", "m", "--host", "0.0.0.0", "--port", "0", "--api-key", "k"]), "m", 4096, tx.clone(), None)
            .map_err(|r| r.to_string())
            .unwrap();
        assert_eq!((keyed.ip().is_unspecified(), status(keyed, "192.168.1.5:8000")), (true, 200));
        let said = listen_after(&args(&["serve", "m", "--host", "0.0.0.0", "--port", "0", "--insecure-no-auth"]), "m", 4096, tx.clone(), None)
            .map_err(|r| r.to_string())
            .unwrap();
        assert_eq!(status(said, "glyd.example.com"), 200);
        // the lists of what the user lets in are checked before the server starts
        for bad in ["*", "localhost:5173", "http://a/b"] {
            let e = listen_after(&args(&["serve", "m", "--port", "0", "--allowed-origins", bad]), "m", 4096, tx.clone(), None).map(|_| ()).unwrap_err();
            assert!(e.to_string().contains("--allowed-origins"), "{bad}: {e}");
        }
        // the refusal comes before the model is loaded, from `serve` and `run` themselves
        let a = args(&["serve", "m", "--host", "0.0.0.0"]);
        assert!(access_check(&a).is_err());
        assert_ne!(serve(&a), 0, "an open server with no key started");
    }

    /// `serve --host ::1` listens on the IPv6 loopback address, which is this computer's own: `/health` answers there under its name (`[::1]:PORT`), and the
    /// checks of the Host are on as they are for 127.0.0.1. On a machine with no IPv6 loopback the test says so and checks nothing.
    #[test]
    fn a_server_on_the_ipv6_loopback_answers_under_its_own_name() {
        if let Err(e) = std::net::TcpListener::bind("[::1]:0") {
            eprintln!("skipped: this machine has no IPv6 loopback address to listen on ([::1]:0: {e})");
            return;
        }
        let (tx, _rx) = mpsc::channel();
        let addr = listen_after(&args(&["serve", "m", "--host", "::1", "--port", "0"]), "m", 4096, tx, None).map_err(|r| r.to_string()).unwrap();
        assert!(addr.is_ipv6() && addr.ip().is_loopback() && addr.port() != 0, "it listens on {addr}");
        let status = |host: &str| -> u16 {
            let mut c = std::net::TcpStream::connect(addr).unwrap();
            c.write_all(format!("GET /health HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").as_bytes()).unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            out.split_whitespace().nth(1).unwrap().parse().unwrap()
        };
        assert_eq!(status(&format!("[::1]:{}", addr.port())), 200);
        assert_eq!((status("localhost"), status("evil.example")), (200, 421), "the Host check is on for the IPv6 loopback too");
    }

    /// `--uds PATH` makes the server listen on a socket made for the account alone, and on no port: the API answers on it (`/health` and a request that needs the key),
    /// and the flag is refused, before the model loads, where it is not served (Windows), beside `--with`, or beside TLS.
    #[cfg(unix)]
    #[test]
    fn uds_serves_on_a_private_socket_and_is_refused_beside_what_it_does_not_go_with() {
        use std::os::unix::fs::{FileTypeExt, PermissionsExt};
        use std::os::unix::net::UnixStream;
        let d = server::unix::tests::private_dir("cli");
        let p = d.join("glyd.sock");
        let ps = p.to_str().unwrap();
        let (tx, _rx) = mpsc::channel();
        let a = args(&["serve", "m", "--uds", ps, "--api-key", "sesame"]);
        assert!(unix_check(&a).is_ok());
        let at = listen_uds(&a, "m", 4096, tx, ps).map_err(|r| r.to_string()).unwrap();
        assert_eq!(at, p);
        let m = std::fs::symlink_metadata(&p).unwrap();
        assert!(m.file_type().is_socket() && m.permissions().mode() & 0o777 == 0o600, "{:o}", m.permissions().mode());
        let get = |path: &str, auth: &str| -> u16 {
            let mut c = UnixStream::connect(&p).unwrap();
            c.write_all(format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n{auth}Connection: close\r\n\r\n").as_bytes()).unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            out.split_whitespace().nth(1).unwrap().parse().unwrap()
        };
        assert_eq!((get("/health", ""), get("/v1/models", ""), get("/v1/models", "Authorization: Bearer sesame\r\n")), (200, 401, 200));
        // what it does not go with
        for (extra, words) in [
            (&["--with", "m2"][..], "--with"),
            (&["--tls-cert", "c.pem", "--tls-key", "k.pem"], "takes no TLS"),
            (&["--tls-client-ca", "ca.pem"], "takes no TLS"),
        ] {
            let mut v = vec!["serve", "m", "--uds", ps];
            v.extend_from_slice(extra);
            let e = unix_check(&args(&v)).unwrap_err().to_string();
            assert!(e.contains(words), "{e}");
        }
        // (empty is not given, as the TLS flags are; the TLS flags empty are off)
        assert!(unix_check(&args(&["serve", "m", "--uds", "", "--with", "m2"])).is_ok());
        assert!(unix_check(&args(&["serve", "m", "--uds", ps, "--tls-cert", "", "--tls-key", ""])).is_ok());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// `--ollama-port N` makes the server listen on N too, where N is free, with the checks the server's own address has; a port in use is said and does not stop the server.
    #[test]
    fn ollamas_port_is_taken_only_where_it_is_free() {
        let free = || std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let version = |port: u16, host: &str| -> String {
            let mut c = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
            c.write_all(format!("GET /api/version HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").as_bytes()).unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            out.lines().next().unwrap_or("").to_string()
        };
        let (tx, _rx) = mpsc::channel();
        let p = free();
        let own = listen_after(&args(&["serve", "m", "--port", "0", "--ollama-port", &p.to_string()]), "m", 4096, tx.clone(), None)
            .map_err(|r| r.to_string())
            .unwrap();
        assert_ne!(own.port(), p);
        // (the engine's thread is not running here: a connection that is answered by the listener alone, the Host check, shows the port is the server's)
        assert!(version(p, "evil.example").contains("421"), "the Host check is the server's own");
        // a port in use: the server starts all the same
        let busy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let q = busy.local_addr().unwrap().port();
        assert!(listen_after(&args(&["serve", "m", "--port", "0", "--ollama-port", &q.to_string()]), "m", 4096, tx.clone(), None).is_ok());
        // not a port: said, and the server starts
        assert!(listen_after(&args(&["serve", "m", "--port", "0", "--ollama-port", "x"]), "m", 4096, tx, None).is_ok());
    }

    /// A port another program holds is refused in words, with the next one to try, where `--port` names it, and passed over where no port is named, on every system
    /// (Windows has other words for a taken port than Unix: `server::not_bound`).
    #[test]
    fn a_taken_port_is_refused_where_it_is_named_and_passed_over_where_it_is_not() {
        let busy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let p = busy.local_addr().unwrap().port();
        let (tx, _rx) = mpsc::channel();
        let named = listen_after(&args(&["serve", "m", "--port", &p.to_string()]), "m", 4096, tx.clone(), None).map_err(|r| r.to_string()).unwrap_err();
        assert!(named.contains(&format!("port {p} is in use by another program")), "{named}");
        // (no port named: the one after another model's is where it begins, here the taken one)
        let next = listen_after(&args(&["serve", "m"]), "m", 4096, tx, Some(p - 1)).map_err(|r| r.to_string()).unwrap();
        assert!(next.port() > p && next.port() <= p + 20, "{next}");
    }

    /// Ctrl-C while a reply is written stops that reply, each time it is pressed: a handler that is called once and gone (Windows' C runtime takes it away at
    /// every call) left the second one to end the chat.
    #[test]
    fn every_ctrl_c_in_a_reply_stops_the_reply() {
        extern "C" {
            fn raise(sig: i32) -> i32;
            fn signal(sig: i32, handler: usize) -> usize;
        }
        sig::install();
        sig::BUSY.store(true, Ordering::Relaxed);
        for n in 1..=3 {
            // SAFETY: the handler `install` set takes SIGINT and only stores a flag while BUSY.
            assert_eq!(unsafe { raise(2) }, 0);
            assert!(sig::INTERRUPT.swap(false, Ordering::Relaxed), "Ctrl-C {n}");
        }
        sig::BUSY.store(false, Ordering::Relaxed);
        // SAFETY: SIGINT's default put back (0, SIG_DFL).
        unsafe { signal(2, 0) };
    }

    /// The port each platform sets is the port the server listens on where no `--port` is given, and the platform's own probe and route answer there (#593): SageMaker's
    /// `SAGEMAKER_BIND_TO_PORT` (`/ping`, `/invocations`), Vertex's `AIP_HTTP_PORT` (its health and prediction routes), KServe's `PORT` (its v2 health and model routes). A
    /// flag goes over the platform, a platform's variable that is no port is refused, and a variable of another platform is not read.
    #[test]
    fn a_server_listens_on_the_port_its_platform_gives_and_answers_its_routes() {
        use crate::server::platforms::Platforms;
        let free = || std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let ask = |port: u16, method: &str, path: &str, body: &str| -> u16 {
            let mut c = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
            let head = format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            c.write_all(head.as_bytes()).unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            out.split_whitespace().nth(1).unwrap().parse().unwrap()
        };
        // the port the platform gives (as `listen_after` computes it), and a server listening there, with the platform's routes on
        let serve = |extra: &[&str], flag: Option<&str>, env: Vec<(&'static str, String)>| -> Result<u16, String> {
            let get = move |k: &str| env.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone());
            let p = Platforms::of(flag, &get).unwrap();
            let mut v = vec!["serve", "m"];
            v.extend_from_slice(extra);
            let a = args(&v);
            let port = platform_port(&a, Some(&p), &get, None).map_err(|r| r.to_string())?.or_else(|| a.flag("port").and_then(|p| p.parse().ok())).unwrap_or(0);
            // (a runtime context of its own for each server, with the routes the platforms turn on)
            let rt = crate::runtime::context::Context::new();
            let _ = rt.platforms.set(p);
            let (tx, rx) = mpsc::channel();
            std::mem::forget(rx);
            let addr =
                server::listen_in(&format!("127.0.0.1:{port}"), "m", 4096, None, true, tx, Arc::new(AtomicBool::new(false)), crate::ops::Life::global(), rt)
                    .map_err(|e| e.msg)?;
            Ok(addr.port())
        };
        // SageMaker, a container of a multi-container endpoint: its variable names the port
        let port = free();
        assert_eq!(serve(&[], None, vec![("SAGEMAKER_BIND_TO_PORT", port.to_string())]), Ok(port));
        assert_eq!(
            (ask(port, "GET", "/ping", ""), ask(port, "POST", "/invocations", "{}")),
            (200, 400),
            "the probe, and the invocation route (a body of no kind is 400)"
        );
        // Vertex: its port and its health route, as the platform sets them (its prediction route runs the model, so it is answered by the engine's thread, which this
        // test has none of: server::platforms::tests send it requests through a made-up model)
        let port = free();
        let env = vec![
            ("AIP_HTTP_PORT", port.to_string()),
            ("AIP_HEALTH_ROUTE", "/v1/endpoints/1/deployedModels/2".to_string()),
            ("AIP_PREDICT_ROUTE", "/v1/endpoints/1/deployedModels/2:predict".to_string()),
        ];
        assert_eq!(serve(&[], None, env), Ok(port));
        assert!(matches!(ask(port, "GET", "/v1/endpoints/1/deployedModels/2", ""), 200 | 503), "its health route is the server's readiness");
        // KServe, run under Knative: PORT, with its v2 routes
        let port = free();
        assert_eq!(serve(&[], Some("kserve"), vec![("PORT", port.to_string())]), Ok(port));
        assert_eq!((ask(port, "GET", "/v2/health/live", ""), ask(port, "GET", "/v2/models/m", ""), ask(port, "GET", "/v2/models/other", "")), (200, 200, 404));
        // a flag goes over the platform's variable; a variable of a platform that is not named is not read; one that is no port is refused, in words
        let (flag, other) = (free(), free());
        assert_eq!(serve(&["--port", &flag.to_string()], None, vec![("SAGEMAKER_BIND_TO_PORT", other.to_string())]), Ok(flag));
        let (pa, vp) = (other.to_string(), other.to_string());
        let neither = |k: &str| ["PORT", "AIP_HTTP_PORT"].contains(&k).then(|| pa.clone());
        assert_eq!(
            platform_port(&args(&["serve", "m"]), Some(&Platforms::default()), &neither, None).map_err(|r| r.to_string()),
            Ok(None),
            "PORT is KServe's, AIP_HTTP_PORT Vertex's: neither is read where its platform is not named ({vp}): the server's own port"
        );
        let e = serve(&[], None, vec![("SAGEMAKER_BIND_TO_PORT", "http".to_string())]).unwrap_err();
        assert!(e.contains("SAGEMAKER_BIND_TO_PORT=http") && e.contains("not a port"), "{e}");
        // the second model of `serve --with` is on the port after the first's, whatever the platform says
        let p = Platforms::of(Some("sagemaker"), &|_| None).unwrap();
        assert_eq!(platform_port(&args(&["serve", "m"]), Some(&p), &|_| None, Some(9000)).map_err(|r| r.to_string()), Ok(None));
        assert_eq!(
            platform_port(&args(&["serve", "m"]), Some(&p), &|_| None, None).map_err(|r| r.to_string()),
            Ok(Some(8080)),
            "a platform named sets none: 8080"
        );
    }

    #[test]
    fn the_api_key_from_the_flag_or_the_environment() {
        let env = |pairs: &'static [(&'static str, &'static str)]| move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string());
        // the flag first, then GLYD_API_KEY, then VLLM_API_KEY; an empty one is none
        assert_eq!(key_of(Some("flag"), &env(&[("GLYD_API_KEY", "g"), ("VLLM_API_KEY", "v")])), Some("flag".to_string()));
        assert_eq!(key_of(None, &env(&[("GLYD_API_KEY", "g"), ("VLLM_API_KEY", "v")])), Some("g".to_string()));
        assert_eq!(key_of(None, &env(&[("VLLM_API_KEY", "v")])), Some("v".to_string()));
        assert_eq!(key_of(None, &env(&[])), None);
        assert_eq!(key_of(Some(""), &env(&[])), None);
        assert_eq!(key_of(None, &env(&[("GLYD_API_KEY", "")])), None);
    }

    /// The config decides, by its kind: a plain dense decoder runs whatever its architecture is called, and a kind with no description is refused with that, not
    /// with a list of families.
    #[test]
    fn what_the_engine_runs() {
        assert!(supported("dense-36l", DENSE).is_ok());
        assert!(supported("dense-36l", &DENSE.replace("Qwen3ForCausalLM", "AnotherNameForCausalLM")).is_ok(), "the architecture's name is not read");
        for other_type in ["mistral", "llama"] {
            assert!(supported("dense-36l", &DENSE.replace(r#""model_type": "qwen3""#, &format!(r#""model_type": "{other_type}""#))).is_ok(), "{other_type}");
        }
        let other = supported("other", OTHER).unwrap_err();
        assert_eq!(other.code, 3);
        assert_eq!(other.what, "other is a OtherForCausalLM model, which this engine does not support yet: it has no description of it");
        assert!(!other.what.contains("Qwen3") && !other.fix.contains("Qwen3 model") && !other.fix.contains("Qwen3-"), "{other:?}");
        assert_eq!(supported("x", "{}").unwrap_err().code, 3);
        assert_eq!(short_name("google/gemma-4-12B-it"), "gemma-4-12B-it");
        assert_eq!(short_name("/models/mine/"), "mine");
    }

    /// The dense route is taken by the config's kind alone: a directory whose name begins as an older release's did and whose config is another architecture has no
    /// level; a plain dense decoder under any name, of any of the builder's model types, is penguin; a name with no config to read says nothing.
    #[test]
    fn the_dense_route_is_the_configs_not_the_names() {
        let named = dir_with("qwen3-named-other", OTHER).join("qwen3-8b");
        std::fs::create_dir_all(&named).unwrap();
        std::fs::write(named.join("config.json"), OTHER).unwrap();
        let n = named.to_str().unwrap();
        assert!(short_name(n).starts_with("qwen3-") && !is_dense_model(n));
        assert_eq!(run_level(n, None).unwrap(), None);
        let ui = RefCell::new(Ui::silent());
        let r = check(&args(&["preflight", n]), &ui).unwrap_err();
        assert!(r.code == 3 && r.what.contains("OtherForCausalLM") && r.what.contains("no description"), "{r}");
        for model_type in ["qwen3", "mistral", "llama"] {
            let d = dir_with(&format!("any-name-{model_type}"), &DENSE.replace(r#""model_type": "qwen3""#, &format!(r#""model_type": "{model_type}""#)));
            let m = d.to_str().unwrap();
            assert!(is_dense_model(m), "{model_type}");
            assert_eq!(run_level(m, None).unwrap(), Some(Layout::Tiered), "{model_type}");
            assert!(table_check(m, None).is_ok() && table_check(m, Some(Layout::Int5)).is_ok(), "{model_type}");
            // (and its plan is the dense kind's, by the config: an A100's free memory holds it)
            let p =
                plan_level(&args(&["run", m]), m, Layout::Tiered, &mc(&config_text(m).unwrap()), None, &gpu("NVIDIA A100-SXM4-80GB", (8, 0), 70), &[], None)
                    .unwrap();
            assert!(p.kind == Kind::Qwen3 && p.family == crate::dynamic::dense::FAMILY, "{model_type}: {}", p.family);
            std::fs::remove_dir_all(&d).unwrap();
        }
        assert!(!is_dense_model("/nonexistent/qwen3-8b"));
        assert_eq!(run_level("/nonexistent/qwen3-8b", None).unwrap(), None);
        // (nor does any family's name: a Gemma 4 name with no config to read has no level, where it was penguin by its name; its config gives its row's first)
        assert_eq!(run_level("/nonexistent/gemma-4-12B-it", None).unwrap(), None);
        let g = dir_with("by-config", include_str!("../tests/fixtures/gemma4_12b_config.json"));
        assert_eq!(run_level(g.to_str().unwrap(), None).unwrap(), Some(Layout::Tiered));
        std::fs::remove_dir_all(&g).unwrap();
        std::fs::remove_dir_all(named.parent().unwrap()).unwrap();
    }

    /// `prepare` takes the path `run` and `serve` take, whatever the family: the level and the table are read first, from the config, and a refusal is a run's own
    /// (a kind with no description; a level the family does not run; a tag that is no level), said before a GPU is looked at. No family is told it is not the one
    /// the command serves.
    #[test]
    fn prepare_reads_the_level_and_the_table_as_a_run_does() {
        let ui = RefCell::new(Ui::silent());
        let other = dir_with("prepare-other", OTHER);
        let r = prepare(&args(&["prepare", other.to_str().unwrap()]), &ui).unwrap_err();
        assert!(r.code == CANNOT && r.what.contains("is a OtherForCausalLM model, which this engine does not support yet: it has no description of it"), "{r}");
        let g = fixture_dir("prepare-g4", "gemma4_12b_config.json");
        let gp = g.to_str().unwrap();
        let r = prepare(&args(&["prepare", &format!("{gp}:hummingbird")]), &ui).unwrap_err();
        assert!(r.code == CANNOT && r.what.ends_with("(Gemma 4) runs at the penguin, kestrel, linnet and wren levels in this engine, not hummingbird"), "{r}");
        let r = prepare(&args(&["prepare", &format!("{gp}:sparrow")]), &ui).unwrap_err();
        assert!(r.code == 1 && r.what == ":sparrow is not a level", "{r}");
        let dense = dir_with("prepare-dense", DENSE);
        let r = prepare(&args(&["prepare", &format!("{}:hummingbird", dense.to_str().unwrap())]), &ui).unwrap_err();
        assert!(r.code == CANNOT && r.what.contains("(plain dense) runs at the penguin, kestrel, linnet and wren levels"), "{r}");
        assert_eq!(prepare(&args(&["prepare"]), &ui).unwrap_err().code, 1);
        for d in [other, g, dense] {
            std::fs::remove_dir_all(d).unwrap();
        }
    }

    /// A plain dense decoder that sets what the dense kind's lowering does not take is refused before anything is downloaded, with the setting named: biases in the
    /// attention, a rope with scaling, another activation. A sliding window is the attention kind's parameter and runs; what a config sets off, or null, is nothing.
    #[test]
    fn a_dense_config_the_lowering_refuses_is_refused_with_what_it_sets() {
        let with = |extra: &str| DENSE.replacen('{', &format!("{{{extra}, "), 1);
        for fine in [r#""attention_bias": false, "hidden_act": "silu""#, r#""layer_types": null"#] {
            assert!(supported("m", &with(fine)).is_ok(), "{fine}");
        }
        for (setting, said) in [
            (r#""attention_bias": true"#, "m has biases in the attention, which this engine does not run yet"),
            (r#""hidden_act": "gelu""#, "m has an activation other than silu, which this engine does not run yet"),
        ] {
            let r = supported("m", &with(setting)).unwrap_err();
            assert!(r.code == CANNOT && r.what == said, "{setting}: {r}");
        }
        let scaled = DENSE.replace(r#""rope_scaling": null"#, r#""rope_scaling": {"rope_type": "linear", "factor": 2.0}"#);
        let r = supported("m", &scaled).unwrap_err();
        assert!(r.code == CANNOT && r.what == "m has rope scaling, which this engine does not run yet", "{r}");
        // (Ministral 3's yarn rotary, read for its embedding releases alone: Nemotron 3 Embed's config runs)
        let ministral3 = r#"{"architectures": ["Ministral3Model"], "head_dim": 128, "hidden_act": "silu", "hidden_size": 2048, "intermediate_size": 6144,
            "is_causal": false, "llama_4_scaling": {"beta": 0.1, "original_max_position_embeddings": 16384}, "max_position_embeddings": 262144,
            "model_type": "ministral3", "num_attention_heads": 24, "num_hidden_layers": 16, "num_key_value_heads": 8, "pooling": "avg", "rms_norm_eps": 1e-05,
            "rope_parameters": {"apply_yarn_scaling": false, "beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0, "llama_4_scaling_beta": 0.1, "mscale": 1.0,
            "mscale_all_dim": 1.0, "original_max_position_embeddings": 16384, "rope_theta": 1000000.0, "rope_type": "yarn", "type": "yarn"},
            "rope_theta": 1000000.0, "sliding_window": null, "tie_word_embeddings": true, "vocab_size": 131072}"#;
        supported("nemotron-3-embed", ministral3).unwrap_or_else(|r| panic!("{r}"));
        // (a window is a parameter of the attention kind: the lowering takes it)
        let windowed = DENSE
            .replace(r#""model_type": "qwen3""#, r#""model_type": "mistral""#)
            .replace(r#""sliding_window": null, "use_sliding_window": false"#, r#""sliding_window": 4096"#);
        assert!(supported("m", &windowed).is_ok());
    }

    /// A model that a GPU's route refuses and the CPU backend runs is downloaded, with the line that says so; one of no described family is refused as it was.
    #[test]
    fn a_model_the_cpu_alone_runs_is_downloaded_and_says_so() {
        let with = |extra: &str| model_config_of(&DENSE.replacen('{', &format!("{{{extra}, "), 1), "m").unwrap();
        for (setting, what) in [(r#""attention_bias": true"#, "biases in the attention"), (r#""hidden_act": "gelu""#, "an activation other than silu")] {
            let c = with(setting);
            assert!(supported_in("m", &c).is_err(), "{setting}");
            let line = worth_fetching("org/m", "m", &c).unwrap_or_else(|r| panic!("{setting}: {r}"));
            assert_eq!(line, Some(format!("m has {what}, which the CPU backend alone runs: glyd run org/m --device cpu")));
        }
        assert_eq!(worth_fetching("org/m", "m", &model_config_of(DENSE, "m").unwrap()).unwrap(), None);
        let r = worth_fetching("org/m", "m", &model_config_of(OTHER, "m").unwrap()).unwrap_err();
        assert!(r.what.contains("it has no description of it"), "{r}");
    }

    fn fixture_dir(name: &str, file: &str) -> PathBuf {
        dir_with(name, &std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/").to_string() + file).unwrap())
    }

    /// `supports` takes MODEL:LEVEL and every family the table has: a recent family at a lossy level runs, and a refusal says the levels the family does run.
    #[test]
    fn supports_takes_a_level_and_every_family_of_the_table() {
        let g = fixture_dir("supports-g4", "gemma4_12b_config.json");
        let gp = g.to_str().unwrap();
        // Gemma 4 12B: no level, a lossy one, --lossy, every level of its row
        assert!(supports_check(gp, false).is_ok());
        for l in ["penguin", "kestrel", "linnet", "wren"] {
            assert!(supports_check(&format!("{gp}:{l}"), false).is_ok(), "{l}");
        }
        assert!(supports_check(gp, true).is_ok());
        let e = supports_check(&format!("{gp}:hummingbird"), false).unwrap_err();
        assert!(
            e.code == 3
                && e.what.ends_with("(Gemma 4) runs at the penguin, kestrel, linnet and wren levels in this engine, not hummingbird")
                && e.fix.starts_with("Run it lossless: glyd run "),
            "{e:?}"
        );
        // a tag that is no level is an error of the command line, not "not supported"
        let e = supports_check(&format!("{gp}:sparrow"), false).unwrap_err();
        assert!(e.code == 1 && e.what.contains(":sparrow is not a level"), "{e:?}");
        let e = supports_check(&format!("{gp}:linnet"), true).unwrap_err();
        assert!(e.what.contains("--lossy is :kestrel"), "{e:?}");
        // Qwen3.5 to 3.8 runs lossless and at the lossy levels; not at hummingbird, which is for experts
        let q35: Value = json::parse(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen35_configs.json")).unwrap()).unwrap();
        let first = match &q35 {
            Value::Object(m) => m[0].1.clone(),
            Value::Array(a) => a[0].clone(),
            other => other.clone(),
        };
        let q = dir_with("supports-q35", &json::to_compact(&first));
        let qp = q.to_str().unwrap();
        assert!(supports_check(qp, false).is_ok());
        assert!(supports_check(&format!("{qp}:linnet"), false).is_ok());
        assert!(supports_check(&format!("{qp}:penguin"), false).is_ok());
        let e = supports_check(&format!("{qp}:hummingbird"), false).unwrap_err();
        assert!(
            e.code == 3
                && e.what.ends_with("(Qwen3.5) runs at the penguin, kestrel, linnet and wren levels in this engine, not hummingbird")
                && e.fix == format!("Run it lossless: glyd run {qp}"),
            "{e:?}"
        );
        // a plain dense decoder runs at penguin and the block levels, and keeps the dense kind's own refusals; a kind with no description keeps its words at any level
        let dense = dir_with("supports-dense", DENSE);
        let dp = dense.to_str().unwrap();
        assert!(
            supports_check(dp, false).is_ok()
                && supports_check(&format!("{dp}:penguin"), false).is_ok()
                && supports_check(&format!("{dp}:linnet"), false).is_ok()
        );
        let e = supports_check(&format!("{dp}:hummingbird"), false).unwrap_err();
        assert!(e.code == 3 && e.what.ends_with("(plain dense) runs at the penguin, kestrel, linnet and wren levels in this engine, not hummingbird"), "{e:?}");
        let biased = dir_with("supports-biased", &DENSE.replacen('{', r#"{"attention_bias": true, "#, 1));
        assert!(supports_check(biased.to_str().unwrap(), false).unwrap_err().what.contains("biases in the attention"));
        let l = dir_with("supports-llama", OTHER);
        for tag in ["", ":kestrel"] {
            let e = supports_check(&format!("{}{tag}", l.to_str().unwrap()), false).unwrap_err();
            assert!(
                e.code == 3 && e.what.contains("is a OtherForCausalLM model, which this engine does not support yet: it has no description of it"),
                "{e:?}"
            );
        }
        // a model that cannot be read is "not told", whatever the level
        assert_eq!(supports_check("/nonexistent/model:kestrel", false).unwrap_err().code, 1);
        for d in [g, q, dense, biased, l] {
            std::fs::remove_dir_all(d).unwrap();
        }
    }

    /// The dynamic route takes the Qwen3.5 layout at penguin; its lossy levels stay on the one-GPU lossy path; Kimi-K3's and Qwen4's hummingbird stay on the
    /// dynamic route, Nemotron-H's on the one-GPU path.
    #[test]
    fn the_route_of_each_level() {
        let q35: Value = json::parse(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen35_configs.json")).unwrap()).unwrap();
        let q38 = json::to_compact(q35.get("Qwen/Qwen3.8-27B").unwrap());
        assert_eq!(crate::dynamic::split::family(&q38), Some("Qwen3.5"));
        for (family, layout, lossy) in [
            ("Qwen3.5", Layout::Tiered, false),
            ("Qwen3.5", Layout::Int6, true),
            ("Qwen3.5", Layout::Int4, true),
            ("Kimi-K3", Layout::Hummingbird, false),
            ("GLM-5.3-Flash", Layout::Tiered, false),
            // (Qwen4: its block levels on the one-GPU path, its hummingbird directory on the dynamic route)
            ("Qwen4", Layout::Int4, true),
            ("Qwen4", Layout::Hummingbird, false),
            ("Nemotron-H", Layout::Hummingbird, true),
        ] {
            assert_eq!(lossy_route(family, layout), lossy, "{family} {layout:?}");
        }
    }

    /// The path each level takes for the families whose releases stack a layer's experts in one tensor a matrix, by the logits checks' small models.
    /// Granite Swash with experts, Ergo and Inkling are of the described layers' row, on the one-GPU path at every level: penguin is the release's own
    /// directory, read as stored (`level_dir` packs nothing: the packer makes no lossless save of stacked experts, `pack::tiered_unsaved`), and kestrel,
    /// linnet and wren are a save packed once, which the packer plans. Intern-S2, of the Qwen3.5 layout's row, runs penguin on the dynamic route (its
    /// release as stored) and the lossy levels from a save. Dense Granite, of the described layers' row too, keeps its penguin save.
    #[cfg(feature = "dev")]
    #[test]
    fn the_path_of_each_level_of_a_release_with_stacked_experts() {
        let root = std::env::temp_dir().join(format!("glyd-stacked-paths-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let ui = RefCell::new(Ui::silent());
        let g = gpu("NVIDIA GeForce RTX 4080 SUPER", (8, 9), 15);
        let lossy = [Layout::Int6, Layout::Int5, Layout::Int4];
        for (case, family) in [("granite-moe", None), ("ergo", None), ("inkling", None), ("intern", Some("Qwen3.5"))] {
            let dir = root.join(case);
            crate::logits::random_model(case, &dir).unwrap();
            let model = dir.to_str().unwrap();
            let c = model_config(model).unwrap();
            assert_eq!(dynamic_family(model), family, "{case}");
            match family {
                // (the dynamic route at penguin, which reads the release as stored and saves nothing; the one-GPU path at the lossy levels)
                Some(f) => {
                    assert!(!lossy_route(f, Layout::Tiered) && lossy.iter().all(|&l| lossy_route(f, l)), "{case}");
                    assert_eq!(crate::pack::tiered_unsaved(&dir, &c), None, "{case}: its penguin is no save of the packer's");
                }
                // (the one-GPU path at every level: penguin the release's directory, nothing packed)
                None => {
                    let why = crate::pack::tiered_unsaved(&dir, &c).unwrap_or_else(|| panic!("{case}: a lossless save of stacked experts"));
                    assert!(why.ends_with(crate::pack::STACKED_NOT_SAVED), "{case}: {why}");
                    let at =
                        level_dir(&args(&["run", model]), model, Layout::Tiered, &g, std::slice::from_ref(&g), &ui).unwrap_or_else(|r| panic!("{case}: {r}"));
                    assert_eq!(at, (dir.clone(), None, Layout::Tiered), "{case}");
                }
            }
            for l in lossy {
                assert!(crate::pack::level_plan(&dir, l, Some(&c), None).unwrap_or_else(|e| panic!("{case}: {}", e.msg)).is_some(), "{case} at {}", l.name());
            }
        }
        // (a release of the row the packer does save lossless keeps that save: dense Granite's)
        let granite = root.join("granite");
        crate::logits::random_model("granite", &granite).unwrap();
        assert_eq!(dynamic_family(granite.to_str().unwrap()), None);
        assert_eq!(crate::pack::tiered_unsaved(&granite, &model_config(granite.to_str().unwrap()).unwrap()), None);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// What a start says of a release whose penguin is its own files: one line, that they are read as stored and nothing is packed, for a directory
    /// given by its path and for a model of the Hub by its name's last part; and no line or status of that path says it packs or downloads. The line
    /// before a download says only that the Hub has no pre-packed repo, which is true of a release that is then packed here and of one read as stored:
    /// which of the two it is stands in its tensors' headers, not on this computer until the download. The texts hold no path, so they read the same
    /// on every system.
    #[cfg(feature = "dev")]
    #[test]
    fn a_release_read_as_stored_says_so_and_says_nothing_of_packing() {
        let root = std::env::temp_dir().join(format!("glyd-as-stored-lines-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let g = gpu("NVIDIA GeForce RTX 4080 SUPER", (8, 9), 15);
        // (routed experts a tensor each, and experts stacked in one tensor a layer: both read as stored)
        for case in ["unlimited-ocr-2", "granite-moe"] {
            let dir = root.join(case);
            crate::logits::random_model(case, &dir).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            let model = dir.to_str().unwrap();
            let ui = RefCell::new(Ui::listening());
            let at = level_dir(&args(&["serve", model]), model, Layout::Tiered, &g, std::slice::from_ref(&g), &ui).unwrap_or_else(|r| panic!("{case}: {r}"));
            assert_eq!(at, (dir.clone(), None, Layout::Tiered), "{case}");
            let said = format!("{case} at the penguin level is the release's own files, read as stored: nothing is packed, and every start reads them.");
            assert_eq!(ui.borrow().heard(), [said], "{case}");
        }
        // (a dense release of the row is packed, and is not said to be read as stored: the packer's own lines are its)
        let dense = root.join("granite");
        crate::logits::random_model("granite", &dense).unwrap();
        assert_eq!(crate::pack::tiered_unsaved(&dense, &model_config(dense.to_str().unwrap()).unwrap()), None);
        std::fs::remove_dir_all(&root).unwrap();
        // (a model of the Hub: its name's last part, as the other lines of a start name it)
        assert_eq!(
            as_stored(&short_name("baidu/Unlimited-OCR-2"), Path::new("a-release")),
            "Unlimited-OCR-2 at the penguin level is the release's own files, read as stored: nothing is packed, and every start reads them."
        );
        // (before its download: no more than that the Hub has no pre-packed repo)
        let before = no_pre_packed(&short_name("baidu/Unlimited-OCR-2"), "penguin");
        assert_eq!(before, "There is no pre-packed download of Unlimited-OCR-2 at the penguin level.");
        // (the status while it loads: "as stored" where no glyd-v7 directory is read)
        assert_eq!(loading_status("Unlimited-OCR-2", false), "Reading Unlimited-OCR-2 as stored and loading it onto the GPU...");
        assert_eq!(loading_status("Unlimited-OCR-2", true), "Reading Unlimited-OCR-2 and loading it onto the GPU...");
        for line in [before, as_stored("Unlimited-OCR-2", Path::new("a-release")), loading_status("Unlimited-OCR-2", false)] {
            let l = line.to_lowercase();
            assert!(!l.contains("packing") && !l.contains("downloading"), "{line}");
        }
    }

    /// The weights of the line that says a model is ready, against the plan's line before the load. The two are two counts: the plan sizes the
    /// description's matrices before anything is read (`sizing::level_of`), the ready line has the bytes of the buffers the engine then holds on the
    /// GPU (`Dyn::weights_bytes`). Where they print the same there is one figure; where they do not (1.6 GiB planned and 1.5 GiB loaded, a real
    /// model's wren), the ready line gives both and names each.
    #[test]
    fn the_ready_line_names_its_weights_where_they_are_not_the_plan_s() {
        let gib_of = |g: f64| (g * (1u64 << 30) as f64) as u64;
        assert_eq!(weights_said(gib_of(3.71), gib_of(3.74)), "3.7 GiB of weights");
        assert_eq!(weights_said(gib_of(1.56), gib_of(1.56)), "1.6 GiB of weights");
        assert_eq!(weights_said(gib_of(1.54), gib_of(1.56)), "1.5 GiB of weights loaded (the plan counted 1.6 GiB)");
        assert_eq!(weights_said(gib_of(15.26), gib_of(15.0)), "15.3 GiB of weights loaded (the plan counted 15.0 GiB)");
    }

    /// Penguin through the run path (`level_dir`, what `run`, `serve` and `prepare` load from) of small random models of the described layers' row
    /// with routed experts: the release's own directory, read as stored, and no save. The row's loader reads a release's experts at the lossless level
    /// from its own tensors alone (`dynamic::experts`), so a save of them, which the packer does make where an expert is a tensor of its own
    /// (Unlimited OCR's two releases, Mellum's, Cohere's with experts), ended a run at the first expert asked for, while the checks that load the
    /// release's directory themselves passed. Every random case of the logits checks' table of this row with experts was swept so once: 17 cases, of
    /// which the packer planned such a save for six (these four, Flint's and Bienenelfe's); the others' experts are stacked or stored in a form it does
    /// not save, and were read as stored already (Granite Swash's with experts here).
    #[cfg(feature = "dev")]
    #[test]
    fn penguin_of_a_described_release_with_experts_is_read_as_stored() {
        use crate::runtime::kinds::{Body, Ffn};
        let root = std::env::temp_dir().join(format!("glyd-experts-paths-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let ui = RefCell::new(Ui::silent());
        let g = gpu("NVIDIA GeForce RTX 4080 SUPER", (8, 9), 15);
        // (whether the packer plans a save of the case's experts, a tensor each: where it does not, the release was read as stored before too)
        const SWEEP: [(&str, bool); 5] = [("unlimited-ocr", true), ("unlimited-ocr-2", true), ("mellum", true), ("cohere2-moe", true), ("granite-moe", false)];
        for (case, an_expert_a_tensor) in SWEEP {
            let dir = root.join(case);
            crate::logits::random_model(case, &dir).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            let model = dir.to_str().unwrap();
            let c = model_config(model).unwrap();
            assert!(dynamic_family(model).is_none() && c.family().and_then(|f| crate::support::row(f).saves).is_some_and(|s| s.plain && !s.penguin), "{case}");
            let (d, _) = crate::runtime::describe::describe_dir_of(&dir, &c).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            assert!(d.desc.blocks.iter().any(|b| matches!(&b.body, Body::Ffn(Ffn::Moe(_)))), "{case}: routed experts");
            // (the packer does plan a save of an expert a tensor, and the run does not take it)
            let why = crate::pack::tiered_unsaved(&dir, &c).unwrap_or_else(|| panic!("{case}: a save of its experts, which no loader reads"));
            assert_eq!(why == crate::pack::EXPERTS_READ_AS_STORED, an_expert_a_tensor, "{case}: {why}");
            let at = level_dir(&args(&["run", model]), model, Layout::Tiered, &g, std::slice::from_ref(&g), &ui).unwrap_or_else(|r| panic!("{case}: {r}"));
            assert_eq!(at, (dir.clone(), None, Layout::Tiered), "{case}");
            std::fs::remove_dir_all(&dir).unwrap();
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn supports_is_the_kind_of_model_alone() {
        let q = dir_with("supports-q", DENSE);
        let l = dir_with("supports-l", OTHER);
        assert_eq!(supports(&args(&["supports", q.to_str().unwrap()])), 0);
        assert_eq!(supports(&args(&["supports", l.to_str().unwrap()])), 3);
        assert_eq!(supports(&args(&["supports", "/nonexistent/model"])), 1); // (cannot be told: the engine's own refusal comes with the run)
        assert_eq!(supports(&args(&["supports"])), 1);
        // the preflight says the same of a model of another kind before it looks at a GPU
        let ui = RefCell::new(Ui::silent());
        let r = check(&args(&["preflight", l.to_str().unwrap()]), &ui).unwrap_err();
        assert!(r.code == 3 && r.what.contains("OtherForCausalLM"), "{r}");
        assert_eq!(config_text(q.to_str().unwrap()).unwrap(), DENSE);
        std::fs::remove_dir_all(&q).unwrap();
        std::fs::remove_dir_all(&l).unwrap();
    }

    /// A model no builder takes, read from its files (`runtime::generic`), is one the engine runs: `supports` says so (exit 0), as `fit` plans it and
    /// `run` runs it. Before, `supports` read its config.json alone and refused it, exit 3, "no description of it" (alea-r4-3B-A0.7B-Base in the
    /// audit of 2026-12-09, which `run` answered).
    #[cfg(feature = "dev")]
    #[test]
    fn supports_says_a_model_read_from_its_files_runs() {
        let dir = std::env::temp_dir().join(format!("glyd-engine-cli-supports-generic-{}", std::process::id()));
        crate::logits::random_model("dense-generic", &dir).unwrap_or_else(|e| panic!("{}", e.msg));
        let model = dir.to_str().unwrap();
        let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
        assert!(crate::runtime::generic::no_builder(&crate::runtime::config::ModelConfig::parse(&text).unwrap()), "no builder takes the case");
        assert_eq!(supports(&args(&["supports", model])), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The CPU backend runs no LoRA adapter: `serve --device cpu --lora` (and a variant's ADAPTER, which comes as `--lora`) is refused in words before
    /// anything is read. Before, the adapter was left out: `/v1/models` listed none and a request naming it ran the model without it, nothing said
    /// (Granite 4.2 3B in the audit of 2026-12-09).
    #[test]
    fn the_cpu_backend_refuses_lora_adapters() {
        let ui = RefCell::new(Ui::silent());
        let a = args(&["serve", "/nonexistent/model", "--device", "cpu", "--lora", "a=/nonexistent/adapter"]);
        let r = load_cpu(&a, Layout::Tiered, "m", &ui).err().expect("refused");
        assert!(r.what == CPU_NO_ADAPTERS && r.code == 3, "{r}");
        // (without --lora the same arguments reach the model, which is not there)
        let r = load_cpu(&args(&["serve", "/nonexistent/model", "--device", "cpu"]), Layout::Tiered, "m", &ui).err().expect("no model");
        assert!(r.what != CPU_NO_ADAPTERS, "{r}");
    }

    /// `--share-weights` where a server shares nothing is refused before anything is read, with where it can be done and what this one can do; a server that is to read from one that
    /// shares is not.
    #[test]
    fn a_server_on_the_cpu_that_is_to_share_its_weights_is_refused() {
        let ui = RefCell::new(Ui::silent());
        let load = |more: &[&str]| {
            load_cpu(&args(&[&["serve", "/nonexistent/model", "--device", "cpu"], more].concat()), Layout::Tiered, "m", &ui).err().expect("refused")
        };
        let r = load(&["--share-weights"]);
        assert!(r.what == CPU_SHARES_NOTHING && r.code == 3 && r.fix.contains("on an NVIDIA GPU") && r.fix.contains("--load-mode stream"), "{r}");
        for with in [&[][..], &["--load-mode", "stream"], &["--weights-address", "http://gpu-1:8000"]] {
            assert!(load(with).what != CPU_SHARES_NOTHING, "{with:?}");
        }
    }

    /// On a Mac whose GPU lacks a kind of the model's layers the line names that kind, once, and what happens instead; it said that no GPU was found. Anywhere
    /// else it says why as before.
    #[test]
    fn a_mac_says_why_a_model_runs_on_its_processor() {
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/headers/Unlimited-OCR-2.json")).unwrap();
        let h: serde_json::Value = serde_json::from_str(&text).unwrap();
        let c = crate::runtime::config::ModelConfig::parse(h["config"].as_str().unwrap()).unwrap();
        let lacks = crate::runtime::metal::takes::runs_all(&crate::runtime::describe::describe_config(&c).unwrap()).unwrap_err().msg;
        let line = on_the_cpu_line("m", Some(&lacks), "no GPU was found");
        assert!(line.starts_with("m runs on the processor, which is slower: a Mac's GPU does not run "), "{line}");
        assert!(line.matches("an indexer by the entmax of its blocks").count() == 1 && line.ends_with('.') && !line.contains('\n'), "{line}");
        assert!(!line.contains("no GPU was found"), "{line}");
        assert!(on_the_cpu_line("m", None, "no GPU was found").ends_with("(no GPU was found)."));
    }

    /// The CPU backend does not hold exact replies: `--exact-replies` there is refused in words that name the backend and the flag to leave out, for `serve` and
    /// `run`, before the model's weights are read. Before, the server started, said `Exact replies: a request's reply is the same bits alone, beside other
    /// requests` and `/v1/glyd/info` said true, and nothing there held it. A Mac's GPU holds them, checked as the weights are loaded: it goes on to them.
    #[test]
    fn exact_replies_are_refused_where_nothing_holds_them() {
        let ui = RefCell::new(Ui::silent());
        let d = dir_with("exact-refused", DENSE);
        let m = d.to_str().unwrap();
        let c = model_config(m).unwrap();
        for command in ["serve", "run"] {
            for device in [&["--device", "cpu"][..], &[]] {
                let plain = args(&[&[command, m][..], device].concat());
                let asked = args(&[&[command, m, "--exact-replies"][..], device].concat());
                let on = match crate::plan::metal_choice(&plain, &c, crate::plan::HostWeights::of(Layout::Tiered, false, true)).unwrap() {
                    Some(_) => "the Metal backend",
                    None => "the CPU backend",
                };
                assert!(device.is_empty() || on == "the CPU backend", "--device cpu is the CPU backend");
                let r = load_cpu(&asked, Layout::Tiered, "m", &ui).err().expect("refused");
                if on == "the Metal backend" {
                    assert!(!r.what.contains("exact replies"), "{command} {device:?}: the weights, which are not there: {r}");
                    continue;
                }
                assert!(r.code == 3 && r.what.starts_with(&format!("exact replies (--exact-replies) are not held on {on}: ")), "{command} {device:?}: {r}");
                assert!(r.fix.contains("Leave out --exact-replies") && r.fix.contains("GLYD_EXACT_REPLIES"), "{command} {device:?}: {r}");
                // (without the flag the same arguments go on to the weights, which are not there)
                let r = load_cpu(&plain, Layout::Tiered, "m", &ui).err().expect("no weights");
                assert!(!r.what.contains("exact replies"), "{command} {device:?}: {r}");
            }
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// `--cpu-threads N` is the CPU backend's thread count: a count that is no number of threads (0, a word) is refused in words before the model is
    /// read; a number reaches the model. Before, the flag was taken and left unread there.
    #[test]
    fn the_cpu_backend_reads_cpu_threads() {
        let ui = RefCell::new(Ui::silent());
        for bad in ["0", "many", "-2"] {
            let r = load_cpu(&args(&["run", "/nonexistent/model", "--device", "cpu", "--cpu-threads", bad]), Layout::Tiered, "m", &ui).err().expect("refused");
            assert!(r.what == format!("--cpu-threads {bad}: not a number of threads"), "{r}");
        }
        let r = load_cpu(&args(&["run", "/nonexistent/model", "--device", "cpu", "--cpu-threads", "3"]), Layout::Tiered, "m", &ui).err().expect("no model");
        assert!(!r.what.contains("--cpu-threads"), "{r}");
    }

    /// A level is the tag after the model's last ':' when that is all ASCII letters, in any case, and it comes off; --lossy is kestrel; a name that is no level, and --lossy with another level, are
    /// refused (status 1); a model with no tag (a Hub name, a path whose text after a ':' has a '/' or more) is as it is.
    /// The Hub repo of a model at a level is `glyd/NAME-LEVEL`, and a pre-packed repo's own name is its level.
    #[test]
    fn a_pre_packed_repo_is_named_by_its_model_and_level() {
        for (model, level, repo) in [
            ("Qwen/Qwen3.5-9B", "linnet", "glyd/Qwen3.5-9B-linnet"),
            ("Qwen/Qwen3.8-27B", "kestrel", "glyd/Qwen3.8-27B-kestrel"),
            ("Qwen/Qwen3.5-9B", "penguin", "glyd/Qwen3.5-9B-penguin"),
            ("Qwen/Qwen3.5-9B", "wren", "glyd/Qwen3.5-9B-wren"),
            ("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", "hummingbird", "glyd/nemotron-3-hummingbird"),
        ] {
            assert_eq!(packed_repo(model, level), repo);
        }
        assert_eq!(level("glyd/Qwen3.5-9B-linnet", false).unwrap(), ("glyd/Qwen3.5-9B-linnet", Some(Layout::Int5)));
        assert_eq!(level("glyd/Qwen3.8-27B-kestrel", false).unwrap().1, Some(Layout::Int6));
        assert_eq!(level("glyd/Qwen3.5-9B-wren", false).unwrap(), ("glyd/Qwen3.5-9B-wren", Some(Layout::Int4)));
        for plain in ["glyd/Qwen3.5-9B", "glyd/Qwen3.5-9B-penguin", "Qwen/Qwen3.5-9B-linnet", "glyd/a/b-linnet"] {
            assert_eq!(level(plain, false).unwrap().1, None, "{plain}");
        }
    }

    /// A pre-packed repo by its own name (the service's name for it): its files are the packs, taken as they are and never packed again; another level's, and
    /// files that are no packs, are refused in words.
    #[test]
    fn a_pre_packed_repos_files_are_taken_as_they_are() {
        let dir = std::env::temp_dir().join(format!("glyd-repo-packs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let of = |layout| pack_of_repo("glyd/m-kestrel", dir.clone(), layout);
        assert!(of(Layout::Int6).unwrap_err().what.contains("are not packs"));
        std::fs::write(dir.join("glyd.json"), r#"{"format": "glyd-v7", "layout": "i6"}"#).unwrap();
        assert_eq!(of(Layout::Int6).unwrap(), dir);
        assert!(of(Layout::Int4).unwrap_err().what.contains("kestrel"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_level_is_the_tag_after_the_models_last_colon() {
        let m = "Qwen/Qwen3.8-27B";
        // the tags, in any case: the model without them, and the layout the level packs in (none: lossless)
        for (tag, layout) in [
            ("penguin", None),
            ("kestrel", Some(Layout::Int6)),
            ("linnet", Some(Layout::Int5)),
            ("wren", Some(Layout::Int4)),
            ("hummingbird", Some(Layout::Hummingbird)),
            ("Penguin", None),
            ("KESTREL", Some(Layout::Int6)),
            ("lInNeT", Some(Layout::Int5)),
            ("Wren", Some(Layout::Int4)),
            ("HUMMINGBIRD", Some(Layout::Hummingbird)),
        ] {
            assert_eq!(level(&format!("{m}:{tag}"), false).unwrap(), (m, layout), "{tag}");
        }
        assert_eq!(level("/models/mine:linnet", false).unwrap(), ("/models/mine", Some(Layout::Int5)));
        assert_eq!(level("a:b:kestrel", false).unwrap(), ("a:b", Some(Layout::Int6))); // (the last ':' only)
                                                                                       // no tag: as it was; --lossy is kestrel, with its tag or without
        assert_eq!(level(m, false).unwrap(), (m, None));
        assert_eq!(level(m, true).unwrap(), (m, Some(Layout::Int6)));
        assert_eq!(level(&format!("{m}:Kestrel"), true).unwrap(), (m, Some(Layout::Int6)));
        // a name that is no level: refused with the levels there are (sparrow, once proposed, is no level)
        for (tag, said) in [("sparrow", "not a level"), ("falcon", "not a level"), ("x", "not a level"), ("mma", "not a level")] {
            let r = level(&format!("{m}:{tag}"), false).unwrap_err();
            assert!(
                r.code == 1
                    && r.what == format!(":{} is {said}", tag.to_lowercase())
                    && r.fix == format!("The levels available now: {}", levels::names_now().join(", ")),
                "{tag}: {r}"
            );
        }
        // what is not all letters after the last ':' is no tag: the model is left alone, --lossy or not
        for plain in [
            "org/dense-36l",
            "/models/mine/",
            "mine",
            "/mnt/disk:1/model",
            "./a:b/c",
            "/data/x:kestrel/model",
            "C:\\models\\Qwen",
            "org/dense-36l:",
            "m:v2",
            "m:4bit",
            "m:ké",
            "m: linnet",
            ":",
            "",
        ] {
            assert_eq!(level(plain, false).unwrap(), (plain, None), "{plain}");
            assert_eq!(level(plain, true).unwrap(), (plain, Some(Layout::Int6)), "{plain}");
        }
        // --lossy is :kestrel: with another level it is refused; a name that is no level is refused as it is
        for tag in ["penguin", "linnet", "LINNET", "wren", "hummingbird"] {
            let r = level(&format!("{m}:{tag}"), true).unwrap_err();
            assert!(r.code == 1 && r.what == format!("--lossy is :kestrel, not :{}", tag.to_lowercase()), "{tag}: {r}");
        }
        assert_eq!(level(&format!("{m}:sparrow"), true).unwrap_err().what, ":sparrow is not a level");
        assert_eq!(level(&format!("{m}:hello"), true).unwrap_err().what, ":hello is not a level");
        // the names the messages use, and the bits they say
        assert_eq!(
            (level_name(Layout::Int6), level_name(Layout::Int5), level_name(Layout::Int4), level_name(Layout::Int3), level_name(Layout::Hummingbird)),
            ("kestrel", "linnet", "wren", "i3", "hummingbird")
        );
        assert_eq!(
            (format!("{:.1}", bits(Layout::Int6)), format!("{:.1}", bits(Layout::Int5)), format!("{:.1}", bits(Layout::Int4))),
            ("6.5".to_string(), "5.5".to_string(), "4.5".to_string())
        );
    }

    /// `run` and `preflight` read the level before they look at the model, the GPU or standard input; the model they look up is the one without its tag. `serve` reads it the same way.
    #[test]
    fn run_preflight_and_serve_read_the_level_first() {
        let ui = RefCell::new(Ui::silent());
        let r = check(&args(&["preflight", "Qwen/Qwen3.8-27B:sparrow"]), &ui).unwrap_err();
        assert!(r.code == 1 && r.what == ":sparrow is not a level", "{r}");
        let r = check(&args(&["preflight", "Qwen/Qwen3.8-27B:linnet", "--lossy"]), &ui).unwrap_err();
        assert!(r.code == 1 && r.what.starts_with("--lossy is :kestrel"), "{r}");
        assert_eq!(run(&args(&["run", "Qwen/Qwen3.8-27B:sparrow", "--prompt", "hi"]), &Opening::default()), 1);
        assert_eq!(run(&args(&["run", "Qwen/Qwen3.8-27B:penguin", "--lossy", "--prompt", "hi"]), &Opening::default()), 1);
        // (serve: the tags run refuses are refused, before the GPU is looked at)
        for tag in ["sparrow", "falcon"] {
            assert_eq!(serve(&args(&["serve", &format!("Qwen/Qwen3.8-27B:{tag}")])), 1, "{tag}");
        }
        // penguin's tag is off the model that is looked up: the directory it names is the one read (a kind with no description: status 3), whatever the tag's case
        let l = dir_with("level-l", OTHER);
        let m = l.to_str().unwrap();
        for tagged in [m.to_string(), format!("{m}:penguin"), format!("{m}:PENGUIN")] {
            let r = check(&args(&["preflight", &tagged]), &ui).unwrap_err();
            assert!(r.code == 3 && r.what.contains("OtherForCausalLM"), "{tagged}: {r}");
        }
        std::fs::remove_dir_all(&l).unwrap();
    }

    /// A glyd-v7 directory runs at its own level where none is asked, and is refused, naming both, at another.
    #[test]
    fn a_packed_directory_runs_at_its_own_level() {
        let m = "/models/q-linnet";
        assert_eq!(v7_level(m, Some(Layout::Int5), None).unwrap(), Some(Layout::Int5));
        assert_eq!(v7_level(m, Some(Layout::Int5), Some(Layout::Int5)).unwrap(), Some(Layout::Int5));
        let r = v7_level(m, Some(Layout::Int5), Some(Layout::Int6)).unwrap_err();
        assert!(r.code == 1 && r.what == "/models/q-linnet is packed at the linnet level, not :kestrel", "{r}");
        assert_eq!(v7_level(m, None, Some(Layout::Int6)).unwrap(), Some(Layout::Int6));
        assert_eq!(v7_level(m, None, None).unwrap(), None);
        let r = v7_level("/models/q-wren", Some(Layout::Int4), Some(Layout::Int5)).unwrap_err();
        assert!(r.code == 1 && r.what == "/models/q-wren is packed at the wren level, not :linnet", "{r}");
    }

    /// A lossy level's plan sizes the weights in its layout (plan.rs `sizing::bits`), and its refusals name the level.
    #[test]
    fn a_lossy_plan_is_sized_in_its_levels_layout() {
        let text = include_str!("../../research/lossy-2026/qwen38-config.json");
        let (a, model) = (args(&["run", "Qwen/Qwen3.8-27B"]), "Qwen/Qwen3.8-27B");
        let plan = |layout, free_gib: u64| lossy_plan(&a, model, layout, &mc(text), None, free_gib << 30, "NVIDIA A100", None);
        let (six, five, four) = (plan(Layout::Int6, 80).unwrap(), plan(Layout::Int5, 80).unwrap(), plan(Layout::Int4, 80).unwrap());
        assert_eq!(six.bf16, five.bf16);
        assert_eq!(five.bf16, four.bf16);
        // (what is packed is bits/16 of its bf16 bytes, the rest as it is: the ratio is a little above the layouts')
        let ratio = five.weights as f64 / six.weights as f64;
        assert!(ratio > bits(Layout::Int5) / bits(Layout::Int6) && ratio < 0.9, "{ratio}");
        let ratio = four.weights as f64 / five.weights as f64;
        assert!(ratio > bits(Layout::Int4) / bits(Layout::Int5) && ratio < 0.9, "{ratio}");
        for (layout, level) in [(Layout::Int6, "kestrel"), (Layout::Int5, "linnet"), (Layout::Int4, "wren")] {
            // (2 GiB: too little for it even with every layer's matrices in the computer's memory, #636)
            let r = plan(layout, 2).err().unwrap();
            assert!(r.code == CANNOT && r.what.starts_with(&format!("Qwen3.8-27B at the {level} level takes about ")), "{r}");
            let r = lossy_plan(&a, "org/dense-36l", layout, &mc(DENSE), None, 80 << 30, "NVIDIA A100", None).err().unwrap();
            // (the plain dense kind's lossy levels are its own sizer's, `dense_fit`: this path takes the rows sized on one GPU, by the table)
            assert!(
                r.code == CANNOT
                    && r.what
                        == format!(
                            "dense-36l: the {level} level on this path takes the Qwen3.5, Nemotron-H, Gemma 4, Qwen4, described layers rows, not the plain dense one"
                        )
                    && r.fix == "Run it lossless: glyd run org/dense-36l",
                "{r}"
            );
        }
    }

    /// Nemotron 3 Super at the kestrel, linnet and wren levels is sized by its packs in their layouts (120.58 billion matrix weights, 241 GB of bf16), with 8 KiB of KV a token; it is refused with the memory it needs and
    /// the GPU's where that is short (the 80 GB cards hold wren alone, a 96 GB card linnet too). At wren the 112.7 billion weights of its experts are four-bit codes (4.53 bits a weight) and the other 7.84 billion six-bit ones
    /// (6.53), 70.4 GB with the small tensors: it fits the 79 GiB an A100 or H100 80 GB reports free, with room for the longest context the plan takes, and not 60 GiB.
    #[test]
    fn gemma4_plans_at_penguin_and_the_block_levels() {
        // (Google's gemma-4-12B-it config.json: penguin, a lossless save of it, is planned as the block levels are; i3 is not built for Gemma 4)
        let text = include_str!("../tests/fixtures/gemma4_12b_config.json");
        let model = "google/gemma-4-12B-it";
        let plan = |layout| lossy_plan_with(&args(&["run", model]), model, layout, &mc(text), None, 22 << 30, "NVIDIA RTX 4090", None, None);
        let (penguin, kestrel) = (plan(Layout::Tiered).unwrap(), plan(Layout::Int6).unwrap());
        assert!((penguin.kind == Kind::Gemma4) && (kestrel.kind == Kind::Gemma4) && penguin.bf16 == kestrel.bf16);
        let ratio = penguin.weights as f64 / penguin.bf16 as f64;
        assert!((0.66..0.69).contains(&ratio), "penguin at {ratio} of bf16");
        assert!(penguin.weights > kestrel.weights && penguin.context >= LOSSY_MIN_CTX);
        let r = plan(Layout::Int3).err().unwrap();
        assert!(r.code == CANNOT && r.what.ends_with("(Gemma 4) runs at the penguin, kestrel, linnet and wren levels in this engine, not i3"), "{r}");
        // (penguin short of room on a 16 GB card: the wren repo, which fits, is named first; at 6 GiB nothing fits and the fix is the plain one; the base model has no wren)
        let small = |m: &str, free_gib: u64| {
            lossy_plan_with(&args(&["run", m]), m, Layout::Tiered, &mc(text), None, free_gib << 30, "NVIDIA GeForce RTX 4080 SUPER", None, None).err().unwrap()
        };
        for m in [model, "google/gemma-4-12B-it:penguin", "glyd/gemma-4-12B-penguin"] {
            let r = small(m, 15);
            assert!(
                r.code == CANNOT && r.fix.starts_with("glyd run glyd/gemma-4-12B-wren fits: the wren level, about ") && r.fix.contains("\nOr close programs"),
                "{m}: {r}"
            );
        }
        assert!(small(model, 6).fix.starts_with("Close programs") && small("google/gemma-4-12B", 15).fix.starts_with("Close programs"));
        assert_eq!(
            (qat_wren("google/gemma-4-31B-it").as_deref(), qat_wren("glyd/gemma-4-31B-penguin").as_deref()),
            (Some("glyd/gemma-4-31B-wren"), Some("glyd/gemma-4-31B-wren"))
        );
        assert_eq!((qat_wren("glyd/gemma-4-12B-base-penguin"), qat_wren("Qwen/Qwen3.8-27B")), (None, None));
        // (served to --users at once with no draft model: each user's room and context fit beside the others'; run, and a context asked for, keep one user's)
        let free = 14u64 << 30;
        let at = |argv: &[&str]| lossy_plan_with(&args(argv), model, Layout::Int4, &mc(text), None, free, "NVIDIA GeForce RTX 4080 SUPER", None, None).unwrap();
        let cfg = crate::gemma4::ConfigG4::parse(text, None, false).unwrap();
        let (one, eight) = (at(&["run", model, "--no-draft"]), at(&["serve", model, "--users", "8", "--no-draft"]));
        assert_eq!((one.context, one.users), (LOSSY_CTX, 1));
        assert!(eight.context >= LOSSY_MIN_CTX && eight.context < one.context && eight.users == 8, "{}", eight.context);
        // (each user's rings and context, and the pools' block 0 of the sliding and the global layers, `rows::SeqRoom`)
        let (rings, per) = cfg.kv_bytes(GEMMA_CHUNK, eight.context, false);
        assert_eq!(eight.kv, 8 * (rings + eight.context as u64 * per) + crate::plan::sizing::block_zero(&cfg.group_token_bytes()));
        assert!(eight.weights + LOSSY_WORK + eight.reserve + eight.kv <= free, "8 users at {} tokens", eight.context);
        assert_eq!(at(&["serve", model, "--users", "1", "--no-draft"]).context, LOSSY_CTX);
        assert_eq!(at(&["serve", model, "--users", "8", "--no-draft", "--ctx", "8192"]).context, 8192);
        // (a draft model to come with the download: one user drafted in rounds of its own, the context of one; eight held as asked, the draft model following them all as a draft head does, whose room comes
        // before a context nobody named and after one that was)
        let one = at(&["serve", model, "--users", "1"]);
        assert!(one.users == 1 && one.draft > 0, "{one:?}");
        // (that GPU has less than 16,384 tokens for each of the eight without it: it is left out, and the context it is had with is said)
        let left = at(&["serve", model, "--users", "8"]);
        assert!(matches!(&left.head, crate::plan::Head::Left(why) if why.contains(" makes room for it)")), "{left:?}");
        assert_eq!((left.context, left.users), (eight.context, 8), "{left:?}");
        // (the first larger one that has: a shorter context than without it, and never less than those)
        let on = |free: u64, argv: &[&str]| {
            lossy_plan_with(&args(argv), model, Layout::Int4, &mc(text), None, free, "NVIDIA GeForce RTX 4080 SUPER", None, None).unwrap()
        };
        let follows = |p: &LoadPlan| p.head.held().map(|h| (h.bytes, h.instead_of));
        let free = (57..=96u64).map(|x| x << 28).find(|&f| follows(&on(f, &["serve", model, "--users", "8"])).is_some()).expect("a GPU with room for both");
        let (eight, eight_drafted) = (on(free, &["serve", model, "--users", "8", "--no-draft"]), on(free, &["serve", model, "--users", "8"]));
        assert_eq!(
            (follows(&eight_drafted), eight_drafted.users, eight_drafted.draft),
            (Some((crate::plan::GEMMA_DRAFT_BYTES, Some(eight.context))), 8, 0),
            "{eight_drafted:?} against {eight:?}"
        );
        assert!(
            eight_drafted.context >= crate::plan::sizing::REST_CTX && eight_drafted.context < eight.context && eight_drafted.gpu_total() <= free,
            "{eight_drafted:?}"
        );
        // (fit --users N plans that server; fit alone run's one user, drafted)
        assert_eq!(on(free, &["fit", model, "--users", "8"]), eight_drafted);
        assert!(at(&["fit", model]).users == 1 && at(&["fit", model]).draft > 0);
        // (run, serve and preflight alike: Gemma 4 without a tag is penguin, with one the level asked; so is a plain dense decoder, on the executor too)
        // (the config in a directory: by its Hub name this asked the Hub for the file where no cache held it, and one answer that did not come failed the test)
        let gemma = dir_with("run-level-gemma4", text);
        let gemma = gemma.to_str().unwrap();
        assert_eq!(run_level(gemma, None).unwrap(), Some(Layout::Tiered));
        assert_eq!(run_level(gemma, Some(Layout::Int4)).unwrap(), Some(Layout::Int4));
        let dense = dir_with("run-level-dense", DENSE);
        assert_eq!(run_level(dense.to_str().unwrap(), None).unwrap(), Some(Layout::Tiered));
    }

    /// A run whose context does not fit at the level asked loads at the shorter one the ladder takes (on a 16 GB card, gemma-4-12B at kestrel with 262144 tokens loads
    /// at 131072): the gate's arguments carry it, where the load refused at the context asked for after the ladder said it would not.
    #[test]
    fn the_gate_hands_the_ladders_shorter_context_to_the_load() {
        let dir = std::env::temp_dir().join(format!("glyd-gate-ctx-{}", std::process::id())).join("gemma-4-12B-it");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), include_str!("../tests/fixtures/gemma4_12b_config.json")).unwrap();
        let m = dir.to_str().unwrap();
        let tagged = format!("{m}:kestrel");
        let ui = RefCell::new(Ui::new());
        let a = Args::from(["run", tagged.as_str(), "--context", "262144", "--machine", "rtx4080s"].iter().map(|s| s.to_string()));
        let (b, layout) = degrade_gate(&a, m, Some(Layout::Int6), &Asked::Named, false, &ui).unwrap();
        assert_eq!((b.flag("context"), layout), (Some("131072"), Some(Layout::Int6)));
        // (one that fits as asked keeps its arguments)
        let a = Args::from(["run", tagged.as_str(), "--context", "32768", "--machine", "rtx4080s"].iter().map(|s| s.to_string()));
        assert_eq!(degrade_gate(&a, m, Some(Layout::Int6), &Asked::Named, false, &ui).unwrap().0.flag("context"), Some("32768"));
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// `--yes` takes the steps a level asks about and never another level: Nemotron 3.5 Bolt's release (its recorded header) on the 16 GB preset (56 GiB
    /// of memory free), `serve --users 1 --ctx 4096 --no-draft`. Linnet named, with `--yes`, is linnet; without it the gate refuses and says the level
    /// loads only with its steps. Kestrel (56.1 GiB of memory needed) and penguin named are refused with `--yes` too, in the level's own words, and the
    /// refusal names linnet. With no level named the planner's level is said with why not the ones above it.
    #[cfg(feature = "dev")]
    #[test]
    fn yes_takes_a_named_levels_steps_and_never_another_level() {
        let v: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/headers/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16.json")).unwrap();
        let dir = dir_with("named-bolt", v["config"].as_str().unwrap());
        crate::sizes::Table::expand(&crate::sizes::groups_of(&v).unwrap()).write(&dir.join(crate::sizes::GGUF_TENSORS));
        let m = dir.to_str().unwrap();
        let gate = |tag: &str, yes: bool| {
            let model = format!("{m}{tag}");
            let mut words = vec!["serve", model.as_str(), "--users", "1", "--ctx", "4096", "--no-draft", "--machine", "rtx4080s"];
            if yes {
                words.push("--yes");
            }
            let ui = RefCell::new(Ui::listening());
            let a = Args::from(words.iter().map(|s| s.to_string()));
            let r = tagged(&a).and_then(|(a, l, how)| degrade_gate(&a, m, l, &how, false, &ui).map(|x| (x.1, how)));
            let heard = ui.borrow().heard().join("\n");
            (r, heard)
        };
        let (r, heard) = gate(":linnet", true);
        assert_eq!(r.unwrap(), (Some(Layout::Int5), Asked::Named));
        assert!(
            heard.contains("it loads at the linnet level") && heard.contains("experts in the computer's memory") && !heard.contains("lower level:"),
            "{heard}"
        );
        // (and the context asked with `--ctx` is the one wanted: no step from a context no one asked for)
        assert!(heard.contains("from linnet at 4096 tokens") && !heard.contains("shorter context:"), "{heard}");
        let (r, _) = gate(":linnet", false);
        let r = r.unwrap_err();
        assert!(
            r.code == CANNOT && r.what.contains("loads at the linnet level on this machine only with the steps above") && !r.fix.contains("glyd run"),
            "{r}"
        );
        for tag in [":kestrel", ":penguin"] {
            for yes in [true, false] {
                let r = gate(tag, yes).0.unwrap_err();
                assert!(
                    r.code == CANNOT && r.fix.contains(crate::plan::NAMED_HOLDS) && r.fix.contains(&format!("glyd run {}:linnet", crate::plan::typed_name(m))),
                    "{tag} {yes}: {r}"
                );
            }
        }
        assert!(gate(":kestrel", true).0.unwrap_err().what.contains("of the computer's memory"));
        // (no level named: linnet is chosen, and the line says so and why not penguin and kestrel)
        let (r, heard) = gate("", true);
        let (layout, how) = r.unwrap();
        assert_eq!(layout, Some(Layout::Int5));
        assert!(matches!(&how, Asked::Chosen(above) if above.len() == 2 && above[0].starts_with("penguin: ") && above[1].starts_with("kestrel: ")), "{how:?}");
        assert!(
            heard.contains("No level was named: ")
                && heard.contains(
                    "runs at the linnet level, which is lossy (about 5.5 bits a weight, not the release's weights bit for bit): the first of its levels that loads on this machine (penguin: "
                ),
            "{heard}"
        );
        assert!(heard.contains(&format!("Name a level to hold it: {}:linnet", crate::plan::typed_name(m))), "{heard}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `glyd code` says a model with part of its experts in the computer's memory before it loads it, and its server takes that step by the plan of the load, not by the
    /// one that was said (`GLYD_DEGRADE=experts`). From two releases' recorded headers, at wren: Nemotron 3.5 Lightning on the 16 GB preset is experts alone, at 71
    /// tokens a second, and is taken. On the 8 GB one, as where another program took the rest since, its experts are copied as they are read and nobody knows the
    /// speed; Qwen3.8-27B on the 16 GB one has whole layers there: each is refused, in the words of a server with no word at all. A `no` refuses all three, a `yes`
    /// takes them.
    #[cfg(feature = "dev")]
    #[test]
    fn what_glyd_code_said_of_a_model_is_held_to_when_it_loads() {
        let release = |tag: &str, header: &str| {
            let v: serde_json::Value = serde_json::from_str(header).unwrap();
            let dir = dir_with(tag, v["config"].as_str().unwrap());
            crate::sizes::Table::expand(&crate::sizes::groups_of(&v).unwrap()).write(&dir.join(crate::sizes::GGUF_TENSORS));
            dir
        };
        let moe = release("said-lightning", include_str!("../tests/fixtures/headers/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.json"));
        let dense = release("said-dense", include_str!("../tests/fixtures/headers/Qwen3.8-27B.json"));
        let gate = |word: Option<&str>, dir: &std::path::Path, machine: &str| {
            let m = dir.to_str().unwrap();
            let model = format!("{m}:wren");
            let words = ["serve", model.as_str(), "--users", "2", "--context", "32768", "--machine", machine];
            let ui = RefCell::new(Ui::listening());
            let a = Args::from(words.iter().map(|s| s.to_string()));
            let r = tagged(&a).and_then(|(a, l, how)| gate_by(word, &a, m, l, &how, false, &ui).map(|x| x.1));
            r.map_err(|r| (r.code, r.to_string()))
        };
        let taken = Ok(levels::layout_of("wren"));
        for (dir, machine, by_glyd_code) in [(&moe, "rtx4080s", true), (&moe, "rtx4060-laptop", false), (&dense, "rtx4080s", false)] {
            let asks = gate(None, dir, machine);
            assert!(asks.as_ref().is_err_and(|(code, why)| *code == CANNOT && why.contains(NEED_YOUR_WORD)), "{machine}: {asks:?}");
            assert_eq!(gate(Some("experts"), dir, machine), if by_glyd_code { taken.clone() } else { asks.clone() }, "{machine}");
            assert_eq!(gate(Some("no"), dir, machine), asks, "{machine}");
            assert_eq!(gate(Some("yes"), dir, machine), taken, "{machine}");
        }
        for dir in [moe, dense] {
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A model given as a GGUF repo's file, read from a folder of the cache: the line that says which lossy level a run takes names it as it was given, with
    /// the level's tag after its file's (`ORG/NAME-GGUF:Q8_0:linnet`, a name `glyd run` takes), and so does the refusal of a level that does not load; never
    /// the folder, a path under the home folder (the audit of 2026-12-09 read `Name a level to hold it: /home/USER/.cache/glyd/gguf/...:kestrel`).
    #[cfg(feature = "dev")]
    #[test]
    fn a_gguf_s_level_lines_name_it_as_it_was_given() {
        let v: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/headers/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16.json")).unwrap();
        let dir = dir_with("said-bolt", v["config"].as_str().unwrap());
        crate::sizes::Table::expand(&crate::sizes::groups_of(&v).unwrap()).write(&dir.join(crate::sizes::GGUF_TENSORS));
        let m = dir.to_str().unwrap();
        let given = "said-org/Bolt-GGUF:Q8_0";
        crate::plan::note_folder(m, given);
        let gate = |tag: &str| {
            let model = format!("{m}{tag}");
            let words = ["serve", model.as_str(), "--users", "1", "--ctx", "4096", "--no-draft", "--machine", "rtx4080s", "--yes"];
            let ui = RefCell::new(Ui::listening());
            let a = Args::from(words.iter().map(|s| s.to_string()));
            let r = tagged(&a).and_then(|(a, l, how)| degrade_gate(&a, m, l, &how, false, &ui).map(|x| x.1));
            let heard = ui.borrow().heard().join("\n");
            (r, heard)
        };
        let (r, heard) = gate("");
        assert_eq!(r.unwrap(), Some(Layout::Int5));
        assert!(heard.contains(&format!("No level was named: {given} runs at the linnet level")), "{heard}");
        assert!(heard.contains(&format!("Name a level to hold it: {given}:linnet")), "{heard}");
        assert!(!heard.contains(m), "{heard}");
        let r = gate(":kestrel").0.unwrap_err();
        assert!(r.fix.contains(&format!("glyd run {given}:linnet")) && !r.fix.contains(m) && !r.what.contains(m), "{r}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The network lost, with a model on this computer: the pre-packed repo the Hub is asked for first cannot be looked for, and the release here runs; a model
    /// that is not here is still refused. Found with a firewall's rule on Windows (error 10013), and the same for any address that does not answer.
    #[test]
    fn a_model_that_is_here_runs_where_the_hub_cannot_be_reached() {
        let asked = || {
            let dead = hub::Hub::new("http://127.0.0.1:1", None, std::env::temp_dir().join("glyd-no-hub"), 1024, 1);
            store::packed_plan_on(dead, "glyd/LFM3-1.7B-penguin", "penguin")
        };
        let (planned, line) = or_the_release(asked(), true).unwrap_or_else(|r| panic!("{}", r.what));
        let line = line.expect("said in a line");
        assert!(planned.is_none() && line.contains("glyd/LFM3-1.7B-penguin") && line.ends_with("The release on this computer is used."), "{line}");
        let refused = or_the_release(asked(), false).err().expect("refused where the model is not here");
        assert!(refused.what.starts_with("cannot read glyd/LFM3-1.7B-penguin"), "{}", refused.what);
        // (an answer is taken as it is, and nothing is said)
        assert!(matches!(or_the_release(Ok(Some(7)), true), Ok((Some(7), None))) && matches!(or_the_release::<u8>(Ok(None), true), Ok((None, None))));
    }

    /// A prompt given once is answered by a model that thinks by default (`glyd run MODEL --prompt TEXT`, the README's first command): its thinking takes at
    /// most half the reply's room, is closed for it there, and the answer follows. Without the bound such a model thought through all its room, and the
    /// command ended with "The model was still thinking when it ran out of room" and status 1 (Granite 4.2 3B's release, whose template opens the
    /// thinking unless told not to). `--no-think`, `--reasoning-budget N` and `--max-tokens N` are read as given.
    #[cfg(feature = "dev")]
    #[test]
    fn a_prompt_given_once_is_answered_by_a_model_that_thinks_by_default() {
        use crate::sched::{Finish, Reply};
        /// A model that thinks until its thinking is closed: one token over and over while its prompt has no closing mark, then its answer and its end.
        struct Thinks {
            window: usize,
            close: Vec<u32>,
            thought: u32,
            /// It closes its thinking itself after this many tokens of it (None: never).
            own: Option<usize>,
            answer: Vec<u32>,
            prompts: Vec<Vec<u32>>,
            asked: Vec<usize>,
        }
        impl Gen for Thinks {
            fn capacity(&self) -> usize {
                self.window
            }
            fn reply(&mut self, prompt: &[u32], o: &Reply, each: &mut dyn FnMut(u32) -> bool) -> crate::ffi::Result<(Vec<u32>, Finish)> {
                self.prompts.push(prompt.to_vec());
                self.asked.push(o.max_new);
                let closed = prompt.windows(self.close.len()).any(|w| w == self.close);
                let mut out = Vec::new();
                for i in 0.. {
                    let t = match (closed, self.own) {
                        (true, _) => self.answer.get(i).copied(),
                        (false, Some(n)) if i >= n => self.close.iter().chain(&self.answer).nth(i - n).copied(),
                        (false, _) => Some(self.thought),
                    };
                    let Some(t) = t else { return Ok((out, Finish::Stop)) };
                    out.push(t);
                    if !each(t) {
                        return Ok((out, Finish::Stopped));
                    }
                    if out.len() >= o.max_new || prompt.len() + out.len() + 1 > self.window {
                        break;
                    }
                }
                Ok((out, Finish::Length))
            }
        }
        // (a servable random model's tokenizer, a token a character, with Qwen3.8's template: its prompt ends in `<think>` unless thinking is turned off,
        // and the marks are tokens of their own, as Granite 4.2's are)
        let dir = std::env::temp_dir().join(format!("glyd-once-thinks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        crate::logits::write_serving_files(&dir, include_str!("../tests/fixtures/chat_qwen38_tools.jinja")).unwrap();
        let (tok, chat) = (Tok::load(&dir).unwrap(), Chat::load(&dir).unwrap().unwrap());
        let (open, close) = crate::conv::thinking_ids(chat.row(), &tok).expect("the marks, as tokens");
        assert_eq!((open.len(), close.len()), (1, 1));
        let model = || Thinks {
            window: 4096,
            close: close.clone(),
            thought: tok.encode("a").unwrap()[0],
            own: None,
            answer: tok.encode("ok").unwrap(),
            prompts: Vec::new(),
            asked: Vec::new(),
        };
        let ui = RefCell::new(Ui::silent());
        let run = |m: &mut Thinks, thinking: Option<bool>, bounds: Once| {
            once(&mut Talk { e: m, tok: &tok, chat: Some(&chat) }, &Params::default(), "Say hello", thinking, &ui, &[], bounds)
        };
        // nothing said: the thinking has half of the 64 tokens, the mark closes it, and the answer comes in what is left
        let mut m = model();
        assert_eq!(run(&mut m, None, Once { max_new: 64, thinking: Thought::Half }), 0);
        let first = m.prompts[0].clone();
        assert!(tok.decode(&first).unwrap().trim_end().ends_with("<think>"), "the template opens the thinking");
        let again: Vec<u32> = first.iter().copied().chain(std::iter::repeat_n(m.thought, 32)).chain(close.iter().copied()).collect();
        assert_eq!((m.prompts.len(), &m.prompts[1], &m.asked), (2, &again, &vec![64, 31]));
        // (what the caller is given: the thinking, the mark and the answer as one reply, counted whole, and that the budget closed the thinking)
        let mut m = model();
        let mut talk = Talk { e: &mut m, tok: &tok, chat: Some(&chat) };
        let messages = [Message::new("user", "Say hello")];
        let request = Request { max_new: 64, ..Request::default() };
        let think = talk.thinking_within(&messages, &request, 32).unwrap();
        assert!(think.inside && think.budget == Some(32));
        let ids = talk.prompt_ids(&messages, &request).unwrap();
        let o = talk.reply_bounded(&ids, &request, Some(think), &mut |_| true).unwrap();
        assert_eq!(
            (o.text.as_str(), o.finish, o.completion_tokens, o.thinking_cut),
            (format!("{}</think>ok", "a".repeat(32)).as_str(), Finish::Stop, 35, true)
        );
        // as it was, and as `--reasoning-budget -1` still asks: no bound, the room spent thinking, no answer, status 1
        let mut m = model();
        assert_eq!(run(&mut m, None, Once { max_new: 64, thinking: Thought::Unbounded }), 1);
        assert_eq!((m.prompts.len(), &m.asked), (1, &vec![64]));
        // a budget given is that budget; none at all closes the thinking as it opens, and nothing is read twice
        let mut m = model();
        assert_eq!(run(&mut m, None, Once { max_new: 64, thinking: Thought::Within(5) }), 0);
        assert_eq!((m.prompts[1].len(), &m.asked), (first.len() + 5 + 1, &vec![64, 58]));
        let mut m = model();
        assert_eq!(run(&mut m, None, Once { max_new: 64, thinking: Thought::Within(0) }), 0);
        assert_eq!((m.prompts.len(), m.prompts[0].len(), &m.asked), (1, first.len() + 1, &vec![63]));
        // the chat's replies (`Job::Term`): the thinking that the template opened is thinking there too, and neither it nor its closing mark is the answer
        let (tx, rx) = mpsc::channel();
        let (otx, orx) = mpsc::channel();
        let request = Request { max_new: 64, ..Request::default() };
        tx.send(Job::Term { messages: messages.to_vec(), request, out: otx, abort: Arc::new(AtomicBool::new(false)) }).unwrap();
        tx.send(Job::Stop).unwrap();
        work_lossy(&mut Thinks { own: Some(7), ..model() }, &tok, Some(&chat), &rx);
        let (mut thought, mut answer) = (String::new(), String::new());
        for p in orx.iter() {
            match p {
                Piece::Text(Part::Reasoning, t) => thought.push_str(&t),
                Piece::Text(Part::Content, t) => answer.push_str(&t),
                Piece::End(r) => assert!(r.is_ok()),
            }
        }
        assert_eq!((thought.as_str(), answer.as_str()), ("aaaaaaa", "ok"));
        // a model that closes its thinking itself is left alone, and so is one told not to think
        let mut m = Thinks { own: Some(7), ..model() };
        assert_eq!(run(&mut m, None, Once { max_new: 64, thinking: Thought::Half }), 0);
        assert_eq!((m.prompts.len(), &m.asked), (1, &vec![64]), "it closed its thinking within the budget: one reply, read once");
        let mut m = model();
        assert_eq!(run(&mut m, Some(false), Once { max_new: 64, thinking: Thought::Half }), 0);
        assert!(m.prompts.len() == 1 && m.prompts[0].windows(1).any(|w| w == close), "--no-think: the template closes the thinking in the prompt");
        // the room is what the context has left where that is less than the tokens asked for
        let mut m = Thinks { window: first.len() + 21, ..model() };
        assert_eq!(run(&mut m, None, Once { max_new: 2048, thinking: Thought::Half }), 0);
        assert_eq!(m.asked, vec![21, 10]);
        // the flags: the defaults, each given, and a value that is no number refused before the model loads
        let of = |w: &[&str]| once_of(&Args::from(["run", "m"].iter().chain(w).map(|s| s.to_string())));
        assert_eq!(of(&[]).ok(), Some(Once { max_new: 2048, thinking: Thought::Half }));
        assert_eq!(of(&["--max-tokens", "64", "--reasoning-budget", "8"]).ok(), Some(Once { max_new: 64, thinking: Thought::Within(8) }));
        assert_eq!(of(&["--reasoning-budget", "-1"]).ok().map(|b| b.thinking), Some(Thought::Unbounded));
        assert_eq!(of(&["--reasoning-budget=0"]).ok().map(|b| b.thinking), Some(Thought::Within(0)));
        assert!(
            of(&["--max-tokens", "0"]).unwrap_err().what.contains("--max-tokens 0")
                && of(&["--reasoning-budget", "lots"]).unwrap_err().what.contains("--reasoning-budget lots")
        );
        assert_eq!((Thought::Half.budget(2048), Thought::Within(7).budget(2048), Thought::Unbounded.budget(2048)), (Some(1024), Some(7), None));
        assert!(thinking_cut_words(1024).contains("closed after 1024 tokens") && thinking_cut_words(1024).contains("--reasoning-budget N"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The sockets of the cache's events (#203): both endpoints read before the model loads; the replay socket without the published one, an endpoint that is
    /// not one, and either with the events off, refused in words.
    #[test]
    fn the_cache_events_sockets_are_checked_before_the_load() {
        let of = |w: &[&str], on| kv_events_check(&Args::from(["serve", "m"].iter().chain(w).map(|s| s.to_string())), on).map_err(|r| r.what);
        let (zmq, replay) = (["--kv-events-zmq", "tcp://*:5557"], ["--kv-events-replay", "tcp://*:5558"]);
        assert_eq!((of(&[], false), of(&zmq, true), of(&[zmq, replay].concat(), true)), (Ok(()), Ok(()), Ok(())));
        assert!(of(&replay, true).unwrap_err().contains("--kv-events-zmq"));
        assert!(of(&zmq, false).unwrap_err().contains("GLYD_ENGINE_KV_EVENTS=1"));
        assert!(of(&[&zmq[..], &["--kv-events-replay", "ipc:///tmp/x"]].concat(), true).unwrap_err().contains("--kv-events-replay ipc:///tmp/x"));
    }

    /// Run, serve and preflight without a tag load the level `fit` plans (P16, the M1 gate on an 8 GB card): Gemma 4 12B on a 16 GB card is kestrel, which the card holds,
    /// not penguin, which it does not; on a 24 GB card penguin. A tag is its own level.
    #[test]
    fn an_untagged_model_loads_the_level_fit_plans() {
        let dir = std::env::temp_dir().join(format!("glyd-load-level-{}", std::process::id())).join("gemma-4-12B-it");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), include_str!("../tests/fixtures/gemma4_12b_config.json")).unwrap();
        let m = dir.to_str().unwrap();
        let on = |machine: &str| Args::from(["serve", m, "--machine", machine].iter().map(|s| s.to_string()));
        assert_eq!(planner_level(&on("rtx4080s"), m), Some(Layout::Int6));
        let (l, how) = load_level(&on("rtx4080s"), m, None).unwrap();
        assert_eq!(l, Some(Layout::Int6));
        // (and it says why not the level above: penguin's own refusal on this card)
        assert!(matches!(&how, Asked::Chosen(above) if above.len() == 1 && above[0].starts_with("penguin: ")), "{how:?}");
        assert_eq!(load_level(&on("rtx4090"), m, None).unwrap(), (Some(Layout::Tiered), Asked::Chosen(Vec::new())));
        assert_eq!(load_level(&on("rtx4080s"), m, Some(Layout::Int4)).unwrap(), (Some(Layout::Int4), Asked::Named));
        // `:penguin` is asked for, not planned (its layout is the untagged one's): the 16 GB card's run goes to the ladder, which asks before kestrel
        let tagged = format!("{m}:penguin");
        let on_tag = Args::from(["run", tagged.as_str(), "--machine", "rtx4080s"].iter().map(|s| s.to_string()));
        assert_eq!(load_level(&on_tag, m, None).unwrap(), (Some(Layout::Tiered), Asked::Named));
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
        // Qwen3.8-27B untagged loads the planner's level: a lossy one on a 24 GB card (its penguin does not fit one), which the table takes, as it takes penguin
        let q35: Value = json::parse(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen35_configs.json")).unwrap()).unwrap();
        let q38 = match &q35 {
            Value::Object(m) => m.iter().find(|(k, _)| k.as_str() == "Qwen/Qwen3.8-27B").map(|(_, v)| v.clone()).unwrap(),
            _ => panic!("qwen35_configs.json is an object of configs"),
        };
        let q = dir_with("load-level-q38", &json::to_compact(&q38));
        let qp = q.to_str().unwrap();
        let onq = |machine: &str| Args::from(["serve", qp, "--machine", machine].iter().map(|s| s.to_string()));
        let l = load_level(&onq("rtx4090"), qp, None).unwrap().0;
        assert!(matches!(l, Some(Layout::Int6 | Layout::Int5 | Layout::Int4)), "{l:?}");
        assert!(table_check(qp, l).is_ok() && table_check(qp, None).is_ok());
        assert_eq!(run_level(qp, None).unwrap(), Some(Layout::Tiered), "penguin where nothing is asked, as the dynamic route's families");
        assert_eq!(l, planner_level(&onq("rtx4090"), qp));
        // on a 16 GB card no level fits whole: wren loads with its last layers' matrices in the computer's memory (#636), the levels above keeping more there
        let (l16, _) = load_level(&onq("rtx4080s"), qp, None).unwrap();
        assert_eq!(l16, Some(Layout::Int4));
        // a machine the planner refuses for itself (this preset's driver is CUDA 12.7) is left to the run's own checks, which say it in their words
        if crate::support::machine(&crate::plan::Machine::preset("rtx4060-laptop").unwrap()).is_some() {
            assert!(load_level(&onq("rtx4060-laptop"), qp, None).is_ok());
        }
        // a plain dense decoder the planner keeps lossless loads at penguin, on the executor
        let dense = dir_with("load-level-dense", DENSE);
        let dp = dense.to_str().unwrap();
        assert_eq!(load_level(&Args::from(["serve", dp, "--machine", "rtx4090"].iter().map(|s| s.to_string())), dp, None).unwrap().0, Some(Layout::Tiered));
    }

    #[test]
    fn a_lossy_plan_of_nemotron_is_sized_by_its_packs() {
        let text = include_str!("../tests/fixtures/nemotron_h_config.json");
        let (a, model) = (args(&["run", "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"]), "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16");
        // (a computer of 8 GiB cannot take the experts in its memory: the GPU has to hold the model whole)
        let lossy_plan = |a: &Args, model: &str, layout: Layout, text: &str, gen: Option<&str>, free: u64, gpu: &str, packed: Option<&Path>| {
            lossy_plan_with(a, model, layout, &mc(text), gen, free, gpu, packed, Some(8 << 30))
        };
        let plan = |layout, free_gib: u64| lossy_plan(&a, model, layout, text, None, free_gib << 30, "NVIDIA H200", None);
        let (six, five, four) = (plan(Layout::Int6, 140).unwrap(), plan(Layout::Int5, 140).unwrap(), plan(Layout::Int4, 140).unwrap());
        assert!(
            (six.kind == Kind::NemotronH)
                && (five.kind == Kind::NemotronH)
                && (four.kind == Kind::NemotronH)
                && six.bf16 == five.bf16
                && five.bf16 == four.bf16
        );
        assert!((241_300_000_000..241_400_000_000).contains(&six.bf16), "{}", six.bf16);
        // (6.53 and 5.53 bits a weight of the 120.58 B, and the small tensors as they are)
        assert!((98_500_000_000..98_700_000_000).contains(&six.weights), "{}", six.weights);
        assert!((83_400_000_000..83_600_000_000).contains(&five.weights), "{}", five.weights);
        // (wren: the experts' 112,742,891,520 weights at 4.53 bits, the other 7,839,154,176 at 6.53, and the small tensors, 173 MB, as they are)
        let wren = (112_742_891_520f64 * 4.53 + 7_839_154_176f64 * 6.53) / 8.0 + 173_324_288.0;
        assert!((four.weights as f64 - wren).abs() < 2e6, "{} against {wren}", four.weights);
        assert!((70_300_000_000..70_500_000_000).contains(&four.weights), "{}", four.weights);
        assert_eq!((six.context, five.context, four.context), (LOSSY_CTX, LOSSY_CTX, LOSSY_CTX));
        for (layout, level) in [(Layout::Int6, "kestrel"), (Layout::Int5, "linnet")] {
            let r = plan(layout, 70).err().unwrap();
            assert!(
                r.code == CANNOT
                    && r.what.starts_with(&format!("NVIDIA-Nemotron-3-Super-120B-A12B-BF16 at the {level} level takes about "))
                    && r.what.contains("NVIDIA H200 has 70.0 GiB free"),
                "{r}"
            );
        }
        assert!(plan(Layout::Int5, 78).is_err() && plan(Layout::Int5, 82).is_ok(), "linnet takes about 80 GiB");
        assert!(plan(Layout::Int6, 92).is_err() && plan(Layout::Int6, 96).is_ok(), "kestrel takes about 94 GiB");
        // wren on the 80 GB cards (79 GiB free): the weights 65.6 GiB, and the context the plan allows at most; refused at 60 GiB, with the memory it needs and the card's
        let a100 = lossy_plan(&a, model, Layout::Int4, text, None, 79 << 30, "NVIDIA A100-SXM4-80GB", None).unwrap();
        assert!((a100.kind == Kind::NemotronH) && a100.context >= LOSSY_MIN_CTX.max(4096) && a100.context == LOSSY_CTX, "{}", a100.context);
        let r = lossy_plan(&a, model, Layout::Int4, text, None, 60 << 30, "NVIDIA A100-SXM4-80GB", None).err().unwrap();
        assert!(
            r.code == CANNOT
                && r.what.starts_with("NVIDIA-Nemotron-3-Super-120B-A12B-BF16 at the wren level takes about 6")
                && r.what.contains("NVIDIA A100-SXM4-80GB has 60.0 GiB free"),
            "{r}"
        );
        assert!(plan(Layout::Int4, 66).is_err() && plan(Layout::Int4, 68).is_ok(), "wren takes about 67 GiB");
        // (a context asked for is taken where it fits and refused where it does not: 4,096 tokens at 68 GiB, not the model's 262,144)
        let asked = |ctx: &str| lossy_plan(&args(&["run", model, "--context", ctx]), model, Layout::Int4, text, None, 68 << 30, "NVIDIA A100-SXM4-80GB", None);
        assert_eq!(asked("4096").unwrap().context, 4096);
        assert!(asked("262144").is_err());
        // the three-bit layout is no level of it
        let r = plan(Layout::Int3, 140).err().unwrap();
        assert!(
            r.code == CANNOT && r.what.ends_with("(Nemotron-H) runs at the penguin, kestrel, linnet, wren and hummingbird levels in this engine, not i3"),
            "{r}"
        );
        // and penguin, the dynamic route's, is no level of its experts on this path
        let r = plan(Layout::Tiered, 140).err().unwrap();
        assert!(
            r.code == CANNOT
                && r.what.contains("its experts are held at the kestrel, linnet and wren levels on this path")
                && r.fix.ends_with(&format!("{model}:kestrel")),
            "{r}"
        );
        // a config the engine does not run (here one with a convolution without its bias) is said in the config's own words
        let r = plan_of(&a, model, text.replace("\"use_conv_bias\": true", "\"use_conv_bias\": false")).err().unwrap();
        assert!(r.code == CANNOT && r.what.contains("a convolution without its bias"), "{r}");
    }

    /// The one level reader reads Nemotron-H's description: its weights at each level are its typed reader's packs and kept tensors (`ConfigNemotronH::packs`,
    /// `kept`) at the layouts its loader packs them in (`pack_layout`), to the byte, and its states and keys and values a token its typed reader's.
    #[test]
    fn the_level_reader_reads_nemotron_from_its_description() {
        let text = include_str!("../tests/fixtures/nemotron_h_config.json");
        let cfg = crate::nemotron::ConfigNemotronH::parse(text, "n", None).unwrap();
        let a = args(&["run", "nvidia/N"]);
        for layout in [Layout::Int6, Layout::Int5, Layout::Int4, Layout::Hummingbird] {
            let lv = crate::plan::sizing::level_of(&a, "nvidia/N", "N", layout, &mc(text), None, None, None).unwrap();
            let at = |p: &crate::qwen35::Pack35| {
                let b = (p.rows() * p.cols * 2) as u64;
                (b as f64 * bits(crate::nemotron::pack_layout(layout, &p.key)) / 16.0) as u64
            };
            let kept: u64 = cfg.kept().iter().map(|t| t.shape.iter().product::<u64>() * if t.dtype == "F32" { 4 } else { 2 }).sum();
            assert_eq!(lv.weights, cfg.packs().iter().map(at).sum::<u64>() + kept, "{layout:?}");
            assert_eq!((lv.state, lv.per[0]), (cfg.state_bytes(), cfg.kv_bytes_per_token()), "{layout:?}");
        }
    }

    /// Nemotron 3 Super at linnet on a GPU that cannot hold it whole runs with its experts in the computer's memory (77.5 GB of them pinned, and a margin) and a cache of them on the GPU: the cache is what the GPU has left
    /// besides the rest of the model (5.6 GiB), the states, the workspaces and the 32,768 tokens' keys and values: 56 experts a layer of 512 on a 16 GB card, 106 on a 24 GB card (23 GiB free), 163 on a 32 GB card
    /// (31 GiB), 276 on 47; the least is two steps' choices (44 a layer). The computer's memory decides too: it is refused, in words, with 70 GiB where the experts and the margin want 78.
    #[test]
    fn a_nemotron_that_does_not_fit_the_gpu_keeps_its_experts_in_the_computers_memory() {
        let text = include_str!("../tests/fixtures/nemotron_h_config.json");
        let (a, model) = (args(&["run", "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"]), "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16");
        let plan = |layout, free_gib: f64, host_gib: u64| {
            lossy_plan_with(&a, model, layout, &mc(text), None, (free_gib * (1u64 << 30) as f64) as u64, "NVIDIA RTX 4090", None, Some(host_gib << 30))
        };
        for (free, slots) in [(16.0, 56), (23.0, 106), (31.0, 163), (47.0, 276)] {
            let p = plan(Layout::Int5, free, 128).unwrap();
            let c = p.experts.expect("a cache");
            assert_eq!((c.slots, c.layers, c.experts, c.expert_bytes, p.context), (slots, 40, 512, 3_784_704, LOSSY_CTX), "{free} GiB free");
            assert_eq!(c.host_bytes(), 40 * 512 * 3_784_704);
            assert!(c.gpu_bytes() < (free * (1u64 << 30) as f64) as u64 - (5 << 30), "the cache and the rest of the model are inside what is free");
        }
        // kestrel: 4,472,832 bytes an expert
        let c = plan(Layout::Int6, 23.0, 128).unwrap().experts.unwrap();
        assert_eq!((c.slots, c.expert_bytes), (84, 4_472_832));
        // a GPU that holds it whole needs no cache; a GPU too small for the rest of the model and the least cache is refused, with both memories
        assert!(plan(Layout::Int5, 140.0, 128).unwrap().experts.is_none());
        let r = plan(Layout::Int5, 12.0, 128).err().unwrap();
        assert!(r.code == CANNOT && r.what.contains("it needs at least 14.2 GiB of GPU memory (and 82.2 GiB of the computer's)"), "{r}");
        assert!(plan(Layout::Int6, 16.0, 128).is_err() && plan(Layout::Int6, 17.0, 128).is_ok());
        // the computer: 82.2 GiB of memory (72.2 of experts, 4 the server's own, its most, and 6 of margin) is the least
        let r = plan(Layout::Int5, 23.0, 64).err().unwrap();
        assert!(
            r.code == CANNOT
                && r.what.contains("it needs 82.2 GiB of the computer's memory (72.2 GiB of experts, 4.0 GiB the server's own besides them and 6.0 GiB kept for the system, which --host-margin GIB sets) besides at least 14.2 GiB of GPU memory, and this computer has 64.0 GiB free"),
            "{r}"
        );
        assert!(plan(Layout::Int5, 23.0, 82).is_err() && plan(Layout::Int5, 23.0, 83).is_ok());
        // a computer that does not say how much it has is taken to have enough (the allocation says if it has not)
        assert!(lossy_plan_with(&a, model, Layout::Int5, &mc(text), None, 23 << 30, "NVIDIA RTX 4090", None, None).unwrap().experts.is_some());
        // (a server's plan, `fit --users N`, at the gate's 4,096 tokens: every user's states, their copies at its mark and its context beside the cache, which holds
        // fewer places for more users, all within what is free; its Mamba-2 states are large, so 64 users do not fit here and 8 do)
        let served = |users: &str| {
            let w = ["fit", model, "--users", users, "--context", "4096"];
            lossy_plan_with(&args(&w), model, Layout::Int5, &mc(text), None, 23 << 30, "NVIDIA RTX 4090", None, Some(128 << 30)).unwrap()
        };
        let (one, two, many) = (served("1"), served("2"), served("8"));
        let (c1, c8) = (one.experts.expect("a cache"), many.experts.expect("a cache"));
        // (beside them, where what the cache leaves has the room, the rows held beside the states: `with_notes`)
        let own = |p: &LoadPlan| p.kv - p.notes;
        assert!((one.users, many.users) == (1, 8) && own(&many) == own(&one) + 7 * (own(&two) - own(&one)) && c8.slots < c1.slots, "{one:?} {two:?} {many:?}");
        assert!(one.notes == 0 && two.notes > 0, "{one:?} {two:?}");
        assert!(many.gpu_total() <= 23 << 30, "{}", many.text());
    }

    /// `expert_cache_for` is what `run` would give the directory: the plan of its own config on the memory the GPU has free (a directory of a config alone is sized by the plan's bits a weight), the places of 23 GiB
    /// free as the plan test above has them, none where the GPU holds the model whole, and a refusal where the computer has too little memory.
    #[test]
    fn the_cache_a_directory_gets_is_the_plans() {
        let dir = std::env::temp_dir().join(format!("glyd-engine-cache-for-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), include_str!("../tests/fixtures/nemotron_h_config.json")).unwrap();
        let gib = 1u64 << 30;
        assert_eq!(expert_cache_for(&dir, Layout::Int5, 23 * gib, "a GPU", Some(128 * gib)).unwrap().unwrap().slots, 106);
        assert_eq!(expert_cache_for(&dir, Layout::Int5, 31 * gib, "a GPU", Some(128 * gib)).unwrap().unwrap().slots, 163);
        // wren: 3,096,576 bytes an expert, and the rest of the model (six-bit) a little over 7 GiB
        let wren = expert_cache_for(&dir, Layout::Int4, 23 * gib, "a GPU", Some(128 * gib)).unwrap().unwrap();
        assert_eq!((wren.slots, wren.expert_bytes, wren.host_bytes()), (122, 3_096_576, 40 * 512 * 3_096_576), "a 24 GB card");
        assert_eq!(expert_cache_for(&dir, Layout::Int4, 31 * gib, "a GPU", Some(128 * gib)).unwrap().unwrap().slots, 191, "a 32 GB card");
        assert!(expert_cache_for(&dir, Layout::Int4, 140 * gib, "a GPU", Some(128 * gib)).unwrap().is_none());
        let r = expert_cache_for(&dir, Layout::Int4, 23 * gib, "a GPU", Some(40 * gib)).err().unwrap();
        assert!(r.code == CANNOT && r.what.contains("this computer has 40.0 GiB free"), "{r}");
        // Hummingbird: 2,056,068 bytes an expert (the mean of the recipe hb40), no memory for the host's half; the 15 GiB a 16 GB card (RTX 4080) leaves hold 84 experts a layer of 512 (6.43 GiB of cache), a 24 GB card's 23 GiB
        // 188 and a 32 GB card's 31 GiB 293 (the figures of a config alone, sized at the plan's bits a weight; a directory's own bytes are what `run` uses)
        let hb = |f: u64| expert_cache_for(&dir, Layout::Hummingbird, f * gib, "a GPU", Some(128 * gib)).unwrap().unwrap();
        assert_eq!((hb(15).slots, hb(23).slots, hb(31).slots), (84, 188, 293));
        let c = hb(15);
        assert_eq!((c.expert_bytes, c.host_bytes(), c.host_half_bytes(), c.in_place), (2_056_068, 40 * 512 * 2_056_068, 0, true));
        // the pod job asks for these (tools/cards/nh_offload_job.sh): a 48 GB card at linnet holds the caches of a 24 GB and a 32 GB card, the 24 and 32 GB cards their own at wren
        let job = include_str!("../../tools/cards/nh_offload_job.sh");
        assert!(
            job.contains("CAPS=\"24g:auto:23 32g:auto:31 48g:auto\"") && job.contains("CAPS=\"card:auto\"") && job.contains("CAP16=\"16g:auto:15\""),
            "the job's caches"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `--expert-cache GIB` gives the places of the cache that much of the GPU's memory (and a cache to a GPU that would hold the model whole): 12 GiB are 85 experts a layer of 512; more than the GPU has free, or
    /// fewer than a step's choices a layer, are refused; what is not a number is the user's (status 1), and a model with no experts to keep is told so.
    #[test]
    fn an_expert_cache_is_asked_for_in_gib() {
        let text = include_str!("../tests/fixtures/nemotron_h_config.json");
        let model = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16";
        let plan = |cache: &str, free_gib: u64| {
            lossy_plan_with(
                &args(&["run", model, "--expert-cache", cache]),
                model,
                Layout::Int5,
                &mc(text),
                None,
                free_gib << 30,
                "NVIDIA L40S",
                None,
                Some(128 << 30),
            )
        };
        let c = plan("12", 46).unwrap().experts.unwrap();
        assert_eq!(c.slots, 85);
        assert_eq!(
            plan("12", 140).unwrap().experts.unwrap().slots,
            85,
            "a cache is asked for of a GPU that would hold the model: the experts are in the computer's memory all the same"
        );
        let r = plan("40", 46).err().unwrap();
        assert!(
            r.code == CANNOT
                && r.what
                    .contains("a cache of 40.0 GiB for the experts and the 8.0 GiB the rest of the model takes are more than the NVIDIA L40S's 46.0 GiB free"),
            "{r}"
        );
        assert!(plan("3", 46).is_err() && plan("3.5", 46).is_ok(), "22 experts a layer are 3.1 GiB");
        for bad in ["abc", "0", "-2", "nan"] {
            let r = plan(bad, 46).err().unwrap();
            assert!(r.code == 1 && r.what.contains(&format!("--expert-cache {bad}: not a number of GiB")), "{r}");
        }
        let qwen = include_str!("../../research/lossy-2026/qwen38-config.json");
        let r = lossy_plan_with(
            &args(&["run", "Qwen/Qwen3.8-27B", "--expert-cache", "8"]),
            "Qwen/Qwen3.8-27B",
            Layout::Int5,
            &mc(qwen),
            None,
            80 << 30,
            "NVIDIA A100",
            None,
            Some(128 << 30),
        )
        .err()
        .unwrap();
        assert!(r.code == 1 && r.what.contains("has no experts to keep in the computer's memory"), "{r}");
    }

    /// `--host-memory GIB|auto` is the computer's memory the experts may take: a number of GiB or `auto` (the default: what the computer has free, less the 6 GiB reserve), at most all the experts. Nemotron 3 Super at the
    /// Hummingbird level on a computer of 32 GB (26 GiB to give, 39.2 GiB of experts) keeps 26 of them in memory and reads the rest from the packed directory; with 128 GiB all of them are in memory, as ever; `--host-memory 20`
    /// holds 20 GiB of them whatever the computer has (and 100 is all of them); more than the computer has free less the reserve, and less than a step's choices in each width of each layer (3.4 GiB), are refused with the
    /// figures; the wren level, which has no packed directory to read experts from, keeps its refusal; a model with no experts is told so.
    #[test]
    fn the_computers_memory_for_the_experts_is_asked_for_in_gib() {
        let text = include_str!("../tests/fixtures/nemotron_h_config.json");
        let model = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16";
        let gib = 1u64 << 30;
        let plan = |flag: &[&str], layout, host_gib: f64| {
            let mut v = vec!["run", model];
            v.extend_from_slice(flag);
            lossy_plan_with(&args(&v), model, layout, &mc(text), None, 23 * gib, "NVIDIA RTX 4090", None, Some((host_gib * gib as f64) as u64))
        };
        let hb = Layout::Hummingbird;
        let all = 40 * 512 * 2_056_068u64;
        // (auto: a computer of 128 GiB holds the experts, one of 32 GB gives 26 GiB of them)
        let c = plan(&[], hb, 128.0).unwrap().experts.unwrap();
        assert_eq!((c.ram, c.disk_bytes(), c.host_bytes()), (all, 0, all));
        let c = plan(&[], hb, 32.0).unwrap().experts.unwrap();
        // (32 GiB less the 6 kept for the system and the server's own of what is held: 23.8 GiB of them, where 26 were held with none counted)
        let held = crate::plan::sizing::held_in_memory(all, None, Some(32 * gib));
        assert!(
            held > 23 * gib && held < 24 * gib && held + crate::plan::host_keep(held) <= 32 * gib && held + crate::plan::host_keep(held) > 32 * gib - (1 << 20)
        );
        assert_eq!((c.ram, c.disk_bytes(), c.slots), (held, all - held, 188), "a computer of 32 GiB: the places on the GPU are the same");
        assert_eq!(plan(&["--host-memory", "auto"], hb, 32.0).unwrap().experts.unwrap().ram, held);
        // (asked for)
        assert_eq!(plan(&["--host-memory", "20"], hb, 128.0).unwrap().experts.unwrap().ram, 20 * gib);
        assert_eq!(plan(&["--host-memory", "19.5"], hb, 32.0).unwrap().experts.unwrap().ram, 19 * gib + gib / 2);
        assert_eq!(plan(&["--host-memory", "100"], hb, 128.0).unwrap().experts.unwrap().ram, all);
        // (refused: more than the computer has free less the reserve; fewer than a step's choices in each width of each layer; not a number; the wren level; a model with no experts)
        let r = plan(&["--host-memory", "30"], hb, 32.0).err().unwrap();
        assert!(r.code == CANNOT && r.what.contains("--host-memory 30.0 GiB: the computer has 32.0 GiB free and keeps 6.0 GiB of them for the system"), "{r}");
        let r = plan(&["--host-memory", "2"], hb, 128.0).err().unwrap();
        assert!(r.code == CANNOT && r.what.contains("with its experts read from the disk it needs at least 10.5 GiB of the computer's memory for them (3.4 GiB for a step's choices in each width of each layer), and 2.0 GiB are to be given"), "{r}");
        assert!(plan(&["--host-memory", "3.5"], hb, 128.0).is_ok());
        let r = plan(&[], hb, 8.0).err().unwrap();
        assert!(r.code == CANNOT && r.what.contains("with its experts read from the disk it needs at least"), "a computer that gives 2 GiB: {r}");
        for bad in ["abc", "0", "-2", "nan"] {
            let r = plan(&["--host-memory", bad], hb, 128.0).err().unwrap();
            assert!(r.code == 1 && r.what.contains(&format!("--host-memory {bad}: not a number of GiB")), "{r}");
        }
        let r = plan(&[], Layout::Int4, 40.0).err().unwrap();
        assert!(r.code == CANNOT && r.what.contains("this computer has 40.0 GiB free"), "wren keeps its experts in memory or is refused: {r}");
        let qwen = include_str!("../../research/lossy-2026/qwen38-config.json");
        let r = lossy_plan_with(
            &args(&["run", "Qwen/Qwen3.8-27B", "--host-memory", "8"]),
            "Qwen/Qwen3.8-27B",
            Layout::Int5,
            &mc(qwen),
            None,
            80 << 30,
            "NVIDIA A100",
            None,
            Some(128 << 30),
        )
        .err()
        .unwrap();
        assert!(r.code == 1 && r.what.contains("has no experts to keep in the computer's memory"), "{r}");
        // (the share of the experts held, in bytes, for a 128 GiB computer and 32 GiB: what `held_in_memory` says)
        assert_eq!(
            (
                held_in_memory(all, None, Some(128 * gib)),
                held_in_memory(all, None, Some(32 * gib)),
                held_in_memory(all, None, None),
                held_in_memory(all, Some(gib), None)
            ),
            (all, held, all, gib)
        );
    }

    fn plan_of(a: &Args, model: &str, text: String) -> Done<LoadPlan> {
        lossy_plan(a, model, Layout::Int5, &mc(&text), None, 140 << 30, "NVIDIA H200", None)
    }

    /// `run`, `serve`, `preflight` and `fetch` all check the family and the level against the table first (src/support.rs), in its words: a kind the engine does not run, a
    /// level its family does not run at, and nothing for a model at a level it runs.
    #[test]
    fn the_table_is_read_before_anything_else() {
        let dir = std::env::temp_dir().join(format!("glyd-table-check-{}", std::process::id()));
        let model = |name: &str, config: &str| {
            let d = dir.join(name);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("config.json"), config).unwrap();
            d.to_string_lossy().into_owned()
        };
        let other = model("other", OTHER);
        let r = table_check(&other, None).unwrap_err();
        assert!(r.code == CANNOT && r.what.contains("is a OtherForCausalLM model"), "{r}");
        let dense = model("dense-36l", DENSE);
        assert!(table_check(&dense, None).is_ok() && table_check(&dense, Some(Layout::Tiered)).is_ok());
        assert!(table_check(&dense, Some(Layout::Int5)).is_ok());
        let r = table_check(&dense, Some(Layout::Hummingbird)).unwrap_err();
        assert!(r.code == CANNOT && r.what.contains("runs at the penguin, kestrel, linnet and wren levels in this engine, not hummingbird"), "{r}");
        // (a model whose config is not to be had is the paths' own to say)
        assert!(table_check(&dir.join("nowhere").to_string_lossy(), Some(Layout::Int5)).is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// What a command does with a step it asks about: `--yes` and `GLYD_DEGRADE=yes` take it; a terminal in `run` is asked; `serve`, the service, a pipe and `GLYD_DEGRADE=no` refuse.
    #[test]
    fn a_step_that_asks_is_taken_asked_or_refused_by_who_can_answer() {
        use Degrade::*;
        assert_eq!(degrade_decision(true, None, false), Take, "--yes, whoever runs");
        assert_eq!(degrade_decision(false, Some("yes"), false), Take);
        assert_eq!(degrade_decision(false, Some("YES"), true), Take);
        assert_eq!(degrade_decision(false, None, true), Ask, "a terminal in run");
        assert_eq!(degrade_decision(false, Some("ask"), true), Ask);
        assert_eq!(degrade_decision(false, None, false), Refuse, "serve, the service, a pipe: nobody to ask");
        assert_eq!(degrade_decision(false, Some("ask"), false), Refuse);
        assert_eq!(degrade_decision(false, Some("no"), true), Refuse, "the config says never");
        assert_eq!(degrade_decision(true, Some("no"), true), Take, "the flag is this run's word");
        assert_eq!(degrade_decision(false, Some("experts"), true), Experts, "glyd code's word to its servers");
    }

    /// The plan of a model on a GPU is a status 3 wherever it fails for the computer or the model (not for what the user typed): the memory, the context, the shape.
    #[test]
    fn what_a_model_needs_of_a_gpu_is_decided_before_anything_is_downloaded() {
        let cfg = Config::parse(DENSE, "config.json", None).unwrap();
        let l4 = gpu("NVIDIA L4", (8, 9), 22);
        let (layout, _, fit) = qwen3_plan(&args(&["run", "org/dense-36l"]), &cfg, "dense-36l", &l4, None, 1).unwrap();
        assert!(fit.context == 8192 && layout == Layout::Tiered && shape_checks("dense-36l", &cfg).is_ok());
        // a card with too little room, even with every layer's matrices in the computer's memory (#636: on 8 GiB it loads so, where this computer has the
        // memory): the vLLM way, with the numbers
        let small = qwen3_plan(&args(&["run", "org/dense-36l"]), &cfg, "dense-36l", &gpu("NVIDIA L4", (8, 9), 2), None, 1).unwrap_err();
        assert!(small.code == CANNOT && small.what.contains("takes about") && small.what.contains("has 2.0 GiB free"), "{small}");
        assert!(small.what.contains("with every layer's matrices in the computer's memory it needs about"), "{small}");
        // a context that does not fit, on a computer with no memory to spare for the last layers' matrices (where it has, they go there: #636)
        let none = Target { host: Some(0), ..target(&gpu("NVIDIA L4", (8, 9), 13)) };
        let big = crate::plan::sizing::dense_plan_on(&args(&["run", "org/dense-36l", "--context", "40960"]), &cfg, "dense-36l", &none, None, 1).unwrap_err();
        assert!(big.code == CANNOT && big.fix.contains("--context"), "{big}");
        // a context past 40,960 on a model whose own window is longer: planned, its keys and values counted (#181); past the window, refused by the window
        let long = Config { max_pos: 262_144, ..cfg.clone() };
        let a100 = gpu("NVIDIA A100-SXM4-80GB", (8, 0), 70);
        let (_, _, far) = qwen3_plan(&args(&["run", "m", "--context", "100000"]), &long, "m", &a100, None, 1).unwrap();
        assert!(far.context == 100_000 && shape_checks("m", &long).is_ok(), "{far:?}");
        // (every layer's keys and values of every token of it, bf16)
        assert!(far.kv >= (100_000 * long.layers * 2 * long.kv_heads * long.head_dim * 2) as u64, "{far:?}");
        // (the table's limit, which `fit` and `preflight` give in the same words)
        let r = qwen3_plan(&args(&["run", "m", "--context", "300000"]), &long, "m", &a100, None, 1).unwrap_err();
        assert!(r.code == CANNOT && r.what.contains("300000") && r.what.contains("262144"), "{r}");
        let (_, _, fit) = qwen3_plan(&args(&["run", "m"]), &long, "m", &l4, None, 1).unwrap();
        assert_eq!(fit.context, 8192); // (the default context is the engine's, whatever the window)
        assert!(shape_checks("m", &long).is_ok());
        // what the user typed is the user's to fix: status 1
        assert_eq!(qwen3_plan(&args(&["run", "m", "--layout", "tiny"]), &cfg, "m", &l4, None, 1).unwrap_err().code, 1);
        assert_eq!(qwen3_plan(&args(&["run", "m", "--context", "abc"]), &cfg, "m", &l4, None, 1).unwrap_err().code, 1);
    }

    /// What a first run writes is held to the disks before anything is downloaded: a packed copy that is made already (a glyd-v7 save at the level) is not written again.
    /// (This test is the only one that reads GLYD_CACHE.)
    #[test]
    fn a_first_run_counts_the_pack_it_has_not_made() {
        let root = std::env::temp_dir().join(format!("glyd-engine-first-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        std::env::set_var("GLYD_CACHE", &root);
        // (the packed copy's bytes: the plan's weights at the level)
        let pack = (Config::parse(DENSE, "config.json", None).unwrap().matrix_bytes() as f64 * bits(Layout::Tiered) / 16.0) as u64;
        let source = Source { dir: "/x".into(), repo: "org/model".into(), revision: Some("0123456789abcdef0123456789abcdef01234567".into()) };
        // (not made yet: the copy's bytes are counted, and a disk that has not that much left over refuses the run)
        assert!(
            pack > 0
                && first_run_pack_bytes(pack, Layout::Tiered, None, Some(&source)) == pack
                && first_run_pack_bytes(pack, Layout::Tiered, None, None) == pack
        );
        assert!(machine::disk_refusal("model", Some(pack), Some(pack), true, 0, pack).is_some());
        assert!(first_run_checks("model", pack, Layout::Tiered, None, Some(&source), 0).is_ok());
        let d = store::packed_dir(&source, Layout::Tiered);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("glyd.json"), r#"{"format": "glyd-v7", "layout": "mma", "level": "penguin", "packs": {}}"#).unwrap();
        // (made: nothing is counted for it, at that layout alone, and the same disk takes the run)
        assert!(store::cached_pack(&d, Layout::Tiered));
        assert_eq!(first_run_pack_bytes(pack, Layout::Tiered, None, Some(&source)), 0);
        assert_eq!(first_run_pack_bytes(pack, Layout::Int6, None, Some(&source)), pack);
        assert!(machine::disk_refusal("model", Some(pack), Some(pack), true, 0, 0).is_none());
        assert!(first_run_checks("model", pack, Layout::Tiered, None, Some(&source), 0).is_ok());
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Every way of loading the engine failing says it in words, and hands the model to the other runner.
    #[test]
    fn a_failure_to_load_the_engine_hands_the_model_to_vllm() {
        let cfg = Config::parse(DENSE, "config.json", None).unwrap();
        let g = gpu("NVIDIA L4", (8, 9), 22);
        let f = crate::plan::sizing::qwen3_fit(&cfg, "dense-36l", &g.name, g.free, Layout::Tiered, None, 1, true).unwrap();
        let said = |e: &str| engine_refusal(crate::ffi::Error(e.to_string()), "dense-36l", &f, &g);
        // (an error of the kind, whatever its words; then errors that come as words alone, as from another process: the status their words end in)
        let r = engine_refusal(crate::ffi::Error::of(crate::ffi::Kind::OutOfMemory, "no room for a KV cache"), "dense-36l", &f, &g);
        assert!(r.code == CANNOT && r.what.contains("ran out of memory"), "{r}");
        let r = engine_refusal(crate::ffi::Error::of(crate::ffi::Kind::of_status(2), "cuMemAlloc: no words for it"), "dense-36l", &f, &g);
        assert!(r.what.contains("ran out of memory"), "{r}");
        for (e, text) in [
            ("cuMemAlloc: out of memory (2)", "ran out of memory"),
            ("cuMemAlloc: CUDA error 2 (2)", "ran out of memory"),
            ("cuModuleLoadData: device kernel image is invalid (200)", "driver cannot run the engine's kernels"),
            // (no machine code for this GPU, on a driver the build runs on: the GPU is what the build lacks, not the driver)
            ("cuModuleLoadData: no kernel image is available for execution on the device (209)", "this build has no code for NVIDIA L4"),
            ("cuModuleLoadData: the provided PTX was compiled with an unsupported toolchain. (222)", "driver cannot run"),
            ("cuModuleLoadData: CUDA error 222 (222)", "driver cannot run"),
            ("Glyd's GPU library not found (set GLYD_GPU_LIB): nothing", "library not found"),
            ("cuLaunchKernel: an illegal memory access was encountered (700)", "illegal memory access"),
        ] {
            let r = said(e);
            assert!(r.code == CANNOT && r.what.contains(text), "{e}: {r}");
        }
        assert!(said("cuMemAlloc: out of memory (2)").what.contains("22.0 GiB were free"));
        // the same error on a driver below the build's minimum is the driver's
        let old = Gpu { driver: machine::driver_min(g.cc) - 1, ..g.clone() };
        let r =
            engine_refusal(crate::ffi::Error("cuModuleLoadData: no kernel image is available for execution on the device (209)".into()), "dense-36l", &f, &old);
        assert!(r.what.contains("driver cannot run the engine's kernels") && r.fix.contains("Update the NVIDIA driver"), "{r}");
    }

    /// A refusal before the engine is up goes into the file `--status-file` names, as one line, and not to the terminal, whatever its status (the program that started the engine runs the model
    /// another way); once the engine is up it is said where it always was. With no file named, nothing is written.
    #[test]
    fn the_reason_goes_where_the_caller_asked() {
        let dir = std::env::temp_dir().join(format!("glyd-engine-reason-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("why");
        let ui = RefCell::new(Ui::silent());
        let cannot = Refusal::unsupported("dense-36l does not fit this GPU: it needs about 14.2 GiB.", "Close programs that use the GPU");
        let own = Refusal::new("port 8000 is in use by another program", "Choose another: --port 8001");
        // no file named: said on the terminal, nothing written
        let none = Status::new();
        assert_eq!(refuse_to(&ui, &cannot, &none), 3);
        // a file named, the engine not up: the reason there, for either status, the status as it was
        let st = Status::new();
        st.set(file.clone());
        assert_eq!(refuse_to(&ui, &cannot, &st), 3);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "dense-36l does not fit this GPU: it needs about 14.2 GiB\n");
        assert_eq!(refuse_to(&ui, &own, &st), 1);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "port 8000 is in use by another program\n");
        // up: the file says so, and a refusal leaves it so
        st.ready();
        assert_eq!(refuse_to(&ui, &own, &st), 1);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "ready\n");
        // the flag, as the program that starts the engine gives it, among the user's own
        let a = args(&["run", "--status-file", file.to_str().unwrap(), "org/dense-36l", "--prompt", "hi"]);
        assert_eq!(
            (a.pos.clone(), a.flag("status-file"), a.flag("prompt")),
            (vec!["run".to_string(), "org/dense-36l".to_string()], Some(file.to_str().unwrap()), Some("hi"))
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Standard input is read once the engine is up, so it is not asked before: only what is known to be empty is refused now.
    #[test]
    fn what_is_known_to_hold_nothing_is_not_read() {
        let dir = std::env::temp_dir().join(format!("glyd-engine-stdin-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (empty, full) = (dir.join("empty"), dir.join("full"));
        std::fs::write(&empty, b"").unwrap();
        std::fs::write(&full, b"Say hello\n").unwrap();
        assert!(is_empty_input(&std::fs::File::open(&empty).unwrap()));
        assert!(!is_empty_input(&std::fs::File::open(&full).unwrap()));
        if cfg!(target_os = "linux") {
            assert!(is_empty_input(&std::fs::File::open("/dev/null").unwrap()) && !is_empty_input(&std::fs::File::open("/dev/zero").unwrap()));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The lines a user reads of a model given as a GGUF repo's file or a quantized checkpoint name it as it was given (`plan::said_name`, and with a level's
    /// tag `plan::typed_name`), never by the folder of the cache that stands for it, a path under the home folder: the audit of 2026-12-09 read
    /// `Ready in 2s: Aion-1.0-Instruct-2.3B-Q4_K_M-831d86bca948`, `Ready in 3s: 16309dc60b1e` and `Name a level to hold it: /home/USER/.cache/glyd/gguf/...:kestrel`.
    /// A path under the home folder that a line says is written with `~` for it (`os::tilde_in`), and a draft model's directory by its repo (`dir_said`).
    #[test]
    fn the_lines_a_user_reads_name_a_gguf_or_a_quantized_checkpoint_as_given() {
        let root = std::env::temp_dir().join(format!("glyd-engine-cli-said-{}", std::process::id()));
        let gguf = root.join("gguf").join("Said-1B-Q4_K_M-636e3b211411");
        let quantized = root.join("quantized").join("16309dc60b1e");
        for (folder, given) in [(&gguf, "said-org/Said-1B-GGUF:Q4_K_M"), (&quantized, "said-org/Said-2B-GPTQ")] {
            let path = folder.display().to_string();
            let own = folder.file_name().unwrap().to_str().unwrap();
            // (a folder no model was given for is said by its last part, as before)
            assert_eq!(said_name(&path), own);
            crate::plan::note_folder(&path, given);
            for model in [path.clone(), format!("{path}:kestrel")] {
                assert_eq!(said_name(&model), given, "{model}");
                assert_eq!(crate::plan::typed_name(&model), given, "{model}");
                assert!(!said_name(&model).contains(own) && !crate::plan::typed_name(&model).contains(&path));
            }
            // (given with a level, its folder with the same: the name without the level, which the lines say beside it)
            crate::plan::note_folder(&format!("{path}:wren"), &format!("{given}:wren"));
            assert_eq!(said_name(&format!("{path}:wren")), given);
        }
        // (a Hub id is its name after the org, as before; a directory given by its path, its last part)
        assert_eq!(said_name("google/gemma-4-12B-it"), "gemma-4-12B-it");
        assert_eq!(crate::plan::typed_name("google/gemma-4-12B-it:kestrel"), "google/gemma-4-12B-it");
        if cfg!(unix) {
            let tilde = |p: &str, home: &str| crate::os::tilde_in(Path::new(p), Path::new(home));
            assert_eq!(tilde("/home/u/.cache/glyd/engine/x-mma", "/home/u"), "~/.cache/glyd/engine/x-mma");
            assert_eq!(tilde("/home/u", "/home/u"), "~");
            assert_eq!(tilde("/home/uv/x", "/home/u"), "/home/uv/x");
            assert_eq!(tilde("/data/models/x", "/home/u"), "/data/models/x");
            assert_eq!(tilde("/home/u/x", ""), "/home/u/x");
            assert_eq!(tilde("/home/u/x", "/"), "/home/u/x");
        }
        let snapshot = Path::new("hub").join("models--google--gemma-4-12B-it-assistant").join("snapshots").join("0123abcd");
        assert_eq!(dir_said(&snapshot), "google/gemma-4-12B-it-assistant");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The first line of a load on the dynamic route calls the penguin level lossless of a release alone: a file at four bits was said to be the release's weights exactly, one line after it was said to be
    /// as lossy as the file.
    #[test]
    fn the_first_line_of_a_quantized_file_does_not_say_lossless() {
        let root = std::env::temp_dir().join(format!("glyd-first-line-{}", std::process::id()));
        let of = |name: &str, record: Option<&str>| {
            let dir = root.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            if let Some(r) = record {
                std::fs::write(dir.join("gguf-source.json"), r).unwrap();
            }
            dynamic_level_words(Layout::Tiered, &dir)
        };
        assert_eq!(of("release", None), "the penguin level (lossless: the release's weights exactly)");
        assert_eq!(of("bf16", Some(r#"{"file": "m-BF16.gguf"}"#)), "the penguin level (lossless: the release's weights exactly)");
        let four = of("four", Some(r#"{"file": "m-Q4_K_S.gguf", "quantized": "Q4_K (330 tensors), Q8_0 (12 tensors)"}"#));
        assert!(four.starts_with("the penguin level (the weights of a quantized GGUF file (Q4_K (330 tensors), Q8_0 (12 tensors))"), "{four}");
        assert!(four.contains("as lossy as the file, not the release's weights") && !four.contains("lossless") && !four.contains("exactly"), "{four}");
        // (and where it is read from)
        let lines = |dir: &Path| [as_stored("M", dir), packed_as_it_loads("M", Layout::Int4, dir), experts_saved_words("M", Layout::Int4, dir)];
        assert!(lines(&root.join("four")).iter().all(|l| l.contains("from its GGUF file") && !l.contains("release")), "{:?}", lines(&root.join("four")));
        assert!(lines(&root.join("release")).iter().all(|l| l.contains("the release's own files")), "{:?}", lines(&root.join("release")));
        let merged = of("merged", Some(r#"{"file": "m.gguf", "merged": "its gates are folded"}"#));
        assert!(merged.contains("every weight is the GGUF file's") && !merged.contains("lossless"), "{merged}");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The plan line of the CPU backend and a Mac's GPU says lossless only of the release's weights: of a quantized GGUF file's or checkpoint's, decoded, it says they are as
    /// lossy as the file (the audit of 2026-12-09 read `Plan: penguin (lossless) on the CPU` of LFM3-1.7B-GGUF:Q4_K_M, after the line that said it was lossy).
    #[test]
    fn the_host_plan_line_says_lossless_only_of_the_releases_weights() {
        assert_eq!(host_plan_line(None, "the CPU", false, "F"), "Plan: penguin (lossless) on the CPU: F.");
        let gguf = host_plan_line(Some(&("Q4_K".to_string(), "GGUF file")), "the CPU", false, "F");
        assert!(!gguf.contains("lossless") && gguf.contains("quantized GGUF file's weights (Q4_K)") && gguf.contains("as lossy as the file"), "{gguf}");
        let ckpt = host_plan_line(Some(&("GPTQ int4".to_string(), "checkpoint")), "the CPU", false, "F");
        assert!(!ckpt.contains("lossless") && ckpt.contains("as lossy as the checkpoint"), "{ckpt}");
        // (a Mac's GPU: the same of what it holds, an MLX checkpoint's matrices as stored; it said lossless of every one)
        let mlx = host_plan_line(Some(&("MLX affine INT4".to_string(), "checkpoint")), "the Metal backend", true, "F");
        assert!(!mlx.contains("lossless") && mlx.contains("on the Metal backend") && mlx.contains("as stored, as lossy as the checkpoint"), "{mlx}");
    }

    /// The start lines of run, serve and prepare name a model by `plan::said_name`: no function of this file takes `short_name` of MODEL for the name its
    /// lines say, which of a GGUF's or a quantized checkpoint's folder of the cache is that folder's name.
    #[test]
    fn no_line_names_a_model_by_the_folder_that_stands_for_it() {
        let src = include_str!("cli.rs");
        let src = &src[..src.find("#[cfg(test)]\nmod tests").unwrap()];
        assert!(!src.contains("let name = short_name("), "name the model by plan::said_name");
        assert!(!src.contains("Drafting with {} ("), "the draft model by its name");
    }

    /// `glyd fit --machine 8xh100` and `glyd run` take GPU 0 of GPUs with equal room, at every level (`plan::first_most`): penguin's plan was on GPU 7 and the
    /// lossy levels' on GPU 0 of the same eight H100s (the audit of 2026-12-09).
    #[test]
    fn of_equal_gpus_the_first_is_taken() {
        let room = [(0, 79u64), (1, 79), (2, 79), (7, 79)];
        assert_eq!(crate::plan::first_most(room.iter().copied(), |r| r.1), Some((0, 79)));
        assert_eq!(crate::plan::first_most([(0, 10u64), (1, 79), (2, 79)], |r| r.1), Some((1, 79)));
        assert_eq!(crate::plan::first_most(Vec::<(i32, u64)>::new(), |r| r.1), None);
        assert_eq!(crate::plan::sizing::plan_cuts(&[10, 10], 5, &room), Some((Vec::new(), vec![0])));
        assert_eq!(crate::plan::gpus_free_words(1, "15.2 GiB"), "the GPU here has 15.2 GiB free");
        assert_eq!(crate::plan::gpus_free_words(8, "632.0 GiB"), "the 8 GPUs here have 632.0 GiB free");
    }

    /// A GGUF repo's file (`REPO-GGUF:Q4_K_M`) and a quantized checkpoint (`ORG/NAME-GPTQ`) are served from a folder of the cache that stands for each
    /// (`gguf::resolve_args`, `quantized::resolve_args`); the server names the model as it was given, and /v1/glyd/info's `model.id` and
    /// `model.source.repo` too, never by that folder, which is under the home directory. Before, all three were the folder.
    #[test]
    fn a_gguf_or_a_quantized_checkpoint_is_served_by_the_name_it_was_given() {
        let root = std::env::temp_dir().join(format!("glyd-engine-cli-given-{}", std::process::id()));
        let gguf = root.join("gguf").join("Given-1B-Q4_K_M-636e3b211411");
        let quantized = root.join("quantized").join("models--given-org--Given-2B-GPTQ").join("bf258ae18e83");
        for (folder, given) in [(&gguf, "given-org/Given-1B-GGUF:Q4_K_M"), (&quantized, "given-org/Given-2B-GPTQ")] {
            std::fs::create_dir_all(folder).unwrap();
            let path = folder.display().to_string();
            let manifest = format!(r#"{{"format":"glyd-v4","source":{{"repo":{},"revision":null}},"layout":"mma","level":"penguin"}}"#, server::jstr(&path));
            std::fs::write(folder.join("glyd.json"), manifest).unwrap();
            let mut about = about(&path, folder, None, "penguin", true, "w", None, Some(&gpu("g", (8, 9), 15)));
            // (the costs' model, as `costs::served` names it: by the folder and its glyd.json's source)
            let named = |id: &str| crate::tools::obj(vec![("id", Value::from(id)), ("source", crate::tools::obj(vec![("repo", Value::from(id))]))]);
            about.push(("costs", crate::tools::obj(vec![("model", named(&path))])));
            let info = || Some(server::Info { about: about.clone(), gpu: None, held: None, concurrency: 1, window: 4096, refused: &[], started: 0.0 });
            let get = |i: &Option<server::Info>, path: &[&str]| {
                let v = crate::tools::obj(i.as_ref().unwrap().about.clone());
                path.iter().fold(Some(&v), |v, k| v?.get(k)).cloned()
            };
            // (a folder no model was given for stands for nothing: its name is its own)
            let mut before = info();
            assert_eq!(served_as_given(path.clone(), &mut before), path);
            assert_eq!(get(&before, &["model", "id"]), Some(Value::from(path.as_str())));
            crate::plan::note_folder(&path, given);
            let mut after = info();
            assert_eq!(served_as_given(path.clone(), &mut after), given);
            assert_eq!(
                (get(&after, &["model", "id"]), get(&after, &["model", "source", "repo"]), get(&after, &["costs", "model"])),
                (Some(Value::from(given)), Some(Value::from(given)), Some(named(given))),
                "{given}"
            );
            // (a level's tag is kept in the name served, and not in the source's repo)
            let tagged = format!("{path}:wren");
            crate::plan::note_folder(&tagged, &format!("{given}:wren"));
            let mut wren = Some(server::Info { about: about.clone(), ..info().unwrap() });
            assert_eq!(served_as_given(tagged, &mut wren), format!("{given}:wren"));
            assert_eq!(get(&wren, &["model", "source", "repo"]), Some(Value::from(given)));
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// What /v1/glyd/info says of a model served from the Hub's cache (`models--ORG--NAME/snapshots/REV`): the repo and the revision; the model it was made from and the Glyd that made it (glyd.json); each file's
    /// SHA-256, a blob link's from its name (the download checked it) and a small file's read; the level asked for (a tag, --lossy, a pre-packed repo's name; none) and the one that runs; the GPU; and the driver's
    /// version as /proc says it.
    #[test]
    fn a_served_model_is_described_by_its_files_its_levels_and_its_gpu() {
        let root = std::env::temp_dir().join(format!("glyd-engine-cli-about-{}", std::process::id()));
        let snap = root.join("models--glyd--Qwen3.5-9B-linnet").join("snapshots").join("073a2132");
        let blob = "ea1b678c4787351b59de96915373a4a2aecc9eea49df70a64baf707b3e6f3830";
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(root.join("models--glyd--Qwen3.5-9B-linnet").join("blobs")).unwrap();
        std::fs::write(root.join("models--glyd--Qwen3.5-9B-linnet").join("blobs").join(blob), b"weights").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(format!("../../blobs/{blob}"), snap.join("model-00001-of-00001.safetensors")).unwrap();
        std::fs::write(
            snap.join("glyd.json"),
            r#"{"format":"glyd-v7","glyd":"0.29.3","source":{"repo":"Qwen/Qwen3.5-9B","revision":"c202236"},"layout":"i5","level":"linnet"}"#,
        )
        .unwrap();
        std::fs::write(snap.join("config.json"), "{}").unwrap();
        let held = crate::dev::Held { kv_type: "bf16", state_type: "fp32", ..Default::default() };
        let v = crate::tools::obj(about(
            "Qwen/Qwen3.5-9B:linnet",
            &snap,
            Some("linnet"),
            "linnet",
            false,
            "linnet level: about 5.5 bits per weight, not lossless",
            Some(&held),
            Some(&gpu("NVIDIA GeForce RTX 4080 SUPER", (8, 9), 15)),
        ));
        let get = |path: &[&str]| path.iter().fold(&v, |v, k| v.get(k).unwrap_or_else(|| panic!("no {k}"))).clone();
        assert_eq!(
            (get(&["model", "id"]), get(&["model", "repo"]), get(&["model", "revision"])),
            (Value::from("Qwen/Qwen3.5-9B:linnet"), Value::from("glyd/Qwen3.5-9B-linnet"), Value::from("073a2132"))
        );
        assert_eq!((get(&["model", "source", "revision"]), get(&["model", "made_by"])), (Value::from("c202236"), Value::from("glyd 0.29.3")));
        let files = get(&["model", "files"]);
        let sha =
            |name: &str| files.as_array().unwrap().iter().find(|f| f.get("name").and_then(Value::as_str) == Some(name)).and_then(|f| f.get("sha256")).cloned();
        assert_eq!(sha("config.json"), Some(Value::from("44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"))); // (SHA-256 of "{}")
        #[cfg(unix)]
        assert_eq!(sha("model-00001-of-00001.safetensors"), Some(Value::from(blob)));
        assert_eq!(
            (get(&["level", "requested"]), get(&["level", "effective"]), get(&["level", "lossless"])),
            (Value::from("linnet"), Value::from("linnet"), Value::Bool(false))
        );
        assert_eq!(
            (get(&["precision", "kv"]), get(&["precision", "state"]), get(&["device", "compute_capability"]), get(&["device", "cuda"])),
            (Value::from("bf16"), Value::from("fp32"), Value::from("8.9"), Value::from("13.0"))
        );
        // a directory out of the Hub's cache has no repo or revision
        let plain = crate::tools::obj(about("m", &root, None, "linnet", false, "w", None, Some(&gpu("g", (8, 9), 15))));
        assert_eq!(
            (plain.get("model").and_then(|m| m.get("repo")), plain.get("level").and_then(|l| l.get("requested"))),
            (Some(&Value::Null), Some(&Value::Null))
        );
        std::fs::remove_dir_all(&root).unwrap();
        // the level asked for
        for (given, lossy, want) in [
            ("Qwen/Qwen3.5-9B:linnet", false, Some("linnet")),
            ("Qwen/Qwen3.5-9B:PENGUIN", false, Some("penguin")),
            ("Qwen/Qwen3.5-9B", true, Some("kestrel")),
            ("glyd/Qwen3.5-9B-linnet", false, Some("linnet")),
            ("/models/q-linnet", false, None),
            ("Qwen/Qwen3.5-9B:sparrow", false, None),
        ] {
            assert_eq!(requested(given, lossy), want, "{given}");
        }
        // the driver's version, from /proc/driver/nvidia/version's first line
        assert_eq!(nv_version("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.91.07  Release Build  (dvs-builder@U22-I3-AF03-09-1)  Thu Sep 11 22:53:16 UTC 2025\nGCC version:  gcc version 13.2.0"), Some("595.91.07".to_string()));
        assert_eq!(nv_version("NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.65.06  Sun Jul 27 07:09:24 UTC 2025"), Some("580.65.06".to_string()));
        assert_eq!(nv_version(""), None);
    }

    /// /v1/glyd/info's `precision.kv` is the format the keys and values were loaded in, in the words of the plan's `kv_format` (`fit --json`): `bf16`, or `12-bit` where the engine holds them in
    /// the executor's lossless 12-bit pages (`Dyn::held`: the tables the loader set from the plan's `kv12`). Before, it said `bf16` for every model.
    #[test]
    fn the_info_says_the_format_the_keys_and_values_were_loaded_in() {
        let root = std::env::temp_dir().join(format!("glyd-engine-cli-kvformat-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let said = |twelve: bool| {
            let held = crate::dev::Held { kv_type: crate::plan::kv_format_of(twelve), state_type: "fp32", ..Default::default() };
            let v = crate::tools::obj(about("m", &root, None, "penguin", true, "w", Some(&held), Some(&gpu("g", (8, 9), 15))));
            v.get("precision").and_then(|p| p.get("kv")).cloned()
        };
        assert_eq!((said(false), said(true)), (Some(Value::from("bf16")), Some(Value::from("12-bit"))));
        // (no engine's account of itself: null, as before)
        let none = crate::tools::obj(about("m", &root, None, "penguin", true, "w", None, Some(&gpu("g", (8, 9), 15))));
        assert_eq!(none.get("precision").and_then(|p| p.get("kv")), Some(&Value::Null));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// On a Mac's GPU /v1/glyd/info names that GPU, and nothing of the CPU backend's.
    #[test]
    fn the_info_names_a_macs_gpu() {
        let root = std::env::temp_dir().join(format!("glyd-engine-cli-metalinfo-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let mut said = about("m", &root, None, "penguin", true, "w", None, None);
        on_metal(&mut said, "Apple M1 Max");
        std::fs::remove_dir_all(&root).unwrap();
        let said = crate::tools::obj(said);
        let field = |a: &str, b: &str| said.get(a).and_then(|x| x.get(b)).cloned();
        assert_eq!((field("device", "kind"), field("device", "name")), (Some(Value::from("metal")), Some(Value::from("Apple M1 Max"))));
        assert_eq!(
            (field("device", "threads"), field("precision", "sums"), field("precision", "activations")),
            (None, Some(Value::from("fp32")), Some(Value::from("f32")))
        );
    }

    /// #177: a model read from a quantized GGUF file is never called lossless: /v1/glyd/info lists the file's quantized types (`model.gguf_quantized`, kept in
    /// the directory by `gguf::materialize`), says the level is not lossless at penguin too, and says whose weights they are. Another directory: null.
    #[test]
    fn the_info_says_a_quantized_gguf_is_not_lossless() {
        let root = std::env::temp_dir().join(format!("glyd-engine-cli-ggufq-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let said = || {
            let v = crate::tools::obj(about("m", &root, None, "penguin", true, "penguin level: lossless", None, Some(&gpu("g", (8, 9), 15))));
            let at = |a: &str, b: &str| v.get(a).and_then(|x| x.get(b)).cloned().unwrap();
            (at("model", "gguf_quantized"), at("level", "lossless"), at("precision", "weights"))
        };
        assert_eq!(said(), (Value::Null, Value::Bool(true), Value::from("penguin level: lossless")));
        std::fs::write(root.join("gguf-source.json"), r#"{"file": "m-Q4_K_M.gguf", "size": 1, "files": "x", "quantized": "Q4_K (2 tensors)"}"#).unwrap();
        let (types, lossless, weights) = said();
        assert_eq!((types, lossless), (Value::from("Q4_K (2 tensors)"), Value::Bool(false)));
        let weights = weights.as_str().unwrap().to_string();
        assert!(
            weights.starts_with("penguin level: the weights of a quantized GGUF file (Q4_K (2 tensors))") && weights.ends_with("not the release's weights"),
            "{weights}"
        );
        // #178: a directory made of a quantized safetensors checkpoint (`quantized::materialize`) is said the same way, under its own key
        std::fs::remove_file(root.join("gguf-source.json")).unwrap();
        std::fs::write(root.join("quantized-source.json"), r#"{"model": "m", "method": "AWQ INT4", "quantized": "AWQ INT4 (7 matrices)", "files": "x"}"#)
            .unwrap();
        let v = crate::tools::obj(about("m", &root, None, "penguin", true, "penguin level: lossless", None, Some(&gpu("g", (8, 9), 15))));
        let at = |a: &str, b: &str| v.get(a).and_then(|x| x.get(b)).cloned().unwrap();
        assert_eq!(
            (at("model", "gguf_quantized"), at("model", "checkpoint_quantized"), at("level", "lossless")),
            (Value::Null, Value::from("AWQ INT4 (7 matrices)"), Value::Bool(false))
        );
        let weights = at("precision", "weights").as_str().unwrap().to_string();
        assert!(
            weights.starts_with("penguin level: the weights of a quantized checkpoint (AWQ INT4 (7 matrices))")
                && weights.ends_with("not the release's weights"),
            "{weights}"
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// #136: a model's config.json is parsed once by `fit`, `run` and `serve`: the planner's parse is the loaders' and every typed reader's, not read and parsed
    /// again at each stage (the stage loaders, the family readers, the description, the images and the tokenizer's end tokens). Counted on this thread by
    /// `ModelConfig::parse`, on every family's random model: `fit`'s plan; `run`'s and `serve`'s (the plan their level makes and the engine it opens from the
    /// directory, as far as a computer with no GPU goes: its first call), on the dynamic route and on the lossy levels'.
    #[cfg(feature = "dev")]
    #[test]
    fn a_models_config_is_parsed_once_by_fit_run_and_serve() {
        use crate::runtime::config::parses;
        let dir = std::env::temp_dir().join(format!("glyd-cli-parsed-once-{}", std::process::id()));
        let big = Target {
            ordinal: 0,
            name: "NVIDIA GeForce RTX 4080 SUPER".into(),
            cc: (8, 9),
            total: 16 << 30,
            free: 15 << 30,
            host: None,
            cublas: Some(false),
            rate: 0.0,
            own_host: None,
        };
        let (mut counts, mut bad) = (Vec::new(), Vec::new());
        // (the text of each model's config.json is its own in this process: the planner's cache of a text parsed would hide its parse)
        let fresh = |case: &str, what: &str| {
            let _ = std::fs::remove_dir_all(&dir);
            crate::logits::random_model(case, &dir).unwrap();
            let path = dir.join("config.json");
            let mut c: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            c["_name_or_path"] = format!("parsed-once-{}-{case}-{what}", std::process::id()).into();
            std::fs::write(&path, c.to_string()).unwrap();
        };
        let name = dir.to_string_lossy().into_owned();
        for case in ["qwen35", "qwen35moe", "glm", "glm-dsa", "kimi", "kimi-dsa", "deepseek-v4", "muse", "qwen4x", "nemotron"] {
            for what in ["fit", "run", "serve"] {
                fresh(case, what);
                let before = parses();
                if what == "fit" {
                    let _ = crate::plan::planned(&args(&["fit", &name, "--machine", "rtx4080s", "--users", "4"]));
                } else {
                    // (what `load_dynamic` does: the directory's config, its plan on the GPU, the engine the plan opens)
                    let c = dir_config(&dir, &name).unwrap();
                    let family = crate::dynamic::split::family_in(&c).unwrap();
                    let plan = plan_in(&args(&[what, &name, "--context", "64"]), &name, family, &dir, &c, false, std::slice::from_ref(&big))
                        .unwrap_or_else(|r| panic!("{case}: {}", r.what));
                    let _ = crate::dynamic::split::open_plan(&dir, &c, &plan, Default::default());
                }
                let n = parses() - before;
                counts.push(format!("{what} {case}: {n}"));
                if n != 1 {
                    bad.push(format!("{what} {case}: {n}"));
                }
            }
        }
        // (`load_lossy`'s: the plan of the directory's config at a level, and the engine of that plan: the lossy route's families, Nemotron-H at kestrel)
        let (gpu, ui) = (gpu("NVIDIA GeForce RTX 4080 SUPER", (8, 9), 15), RefCell::new(Ui::silent()));
        for (case, layout) in [("gemma4", Layout::Tiered), ("dense", Layout::Tiered), ("qwen35", Layout::Tiered), ("nemotron", Layout::Int6)] {
            for what in ["run", "serve"] {
                fresh(case, &format!("lossy-{what}"));
                let before = parses();
                let a = args(&[what, &name, "--context", "64"]);
                let c = dir_config(&dir, &name).unwrap();
                let plan = plan_level(&a, &name, layout, &c, None, &gpu, std::slice::from_ref(&gpu), None).unwrap_or_else(|r| panic!("{case}: {}", r.what));
                let _ = open_lossy(&a, &plan, &dir, &c, &gpu, &name, &ui);
                let n = parses() - before;
                counts.push(format!("{what} {case} (lossy route): {n}"));
                if n != 1 {
                    bad.push(format!("{what} {case} (lossy route): {n}"));
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
        eprintln!("parses of a model's config.json:\n{}", counts.join("\n"));
        assert!(bad.is_empty(), "a config.json parsed more than once (or not at all): {bad:?}");
    }

    /// #136: `pack` parses the model's config.json once too, a GLM-5.3-Flash release's whose keys do not parse included: it was parsed again there to say which key
    /// (the refusal's words are the same). GLM-5.3-Flash's row runs no block level: its save at kestrel is refused in run's words, from that one parse.
    /// `fit` of a pack given by its own name (a glyd-v7 directory here; a `glyd/NAME-LEVEL` repository's snapshot is one too) plans the pack's own
    /// level and no other, says that it is a pack and at which level, and counts the model's parameters from its config (a pack's files are smaller
    /// than the release's, and scaling the shape to them made a 12B model a 3.4B one that planned at kestrel, of a wren pack). Another level asked of
    /// it is refused in `run`'s words.
    #[cfg(feature = "dev")]
    #[test]
    fn fit_of_a_pack_plans_the_packs_own_level() {
        let root = std::env::temp_dir().join(format!("glyd-fit-pack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (release, pack) = (root.join("release"), root.join("release-wren"));
        crate::logits::random_model("dense", &release).unwrap();
        let config = crate::runtime::config::ModelConfig::load(&release).unwrap();
        let source = Source { dir: release.clone(), repo: "release".into(), revision: None };
        crate::pack::run_of(&source, Some(&config), None, &pack, 2, Layout::Int4, true).unwrap();
        let (release, pack) = (release.to_str().unwrap(), pack.to_str().unwrap());
        let fit = |model: &str| crate::plan::planned(&args(&["fit", model, "--machine", "rtx4080s"]));
        // the release: every level of its row, no word of a pack
        let whole = fit(release).unwrap_or_else(|r| panic!("{r}"));
        assert!(whole.packed.is_none() && whole.plan.options.len() > 1, "{:?}", whole.plan.options.iter().map(|o| o.level).collect::<Vec<_>>());
        // the pack by its own name: its level alone, said so, the parameters the release's
        let p = fit(pack).unwrap_or_else(|r| panic!("{r}"));
        assert_eq!(p.packed, Some("wren"));
        assert_eq!(p.plan.options.iter().map(|o| o.level).collect::<Vec<_>>(), ["wren"]);
        assert_eq!(p.plan.chosen.as_ref().map(|c| c.level), Some("wren"));
        // (the model's parameters, by the weights its packs hold: not its packed files' bytes, which are a quarter of the release's)
        assert!(
            (p.shape.params() / whole.shape.params() - 1.0).abs() < 0.01,
            "{} parameters, where the release has {}",
            p.shape.params(),
            whole.shape.params()
        );
        let text = crate::plan::text(pack, &p.shape, &p.machine, &p.plan);
        assert!(text.contains("is a pack at the wren level"), "{text}");
        // the level it is at asked by a tag: the same plan; another: refused as `run` refuses it
        assert_eq!(fit(&format!("{pack}:wren")).unwrap_or_else(|r| panic!("{r}")).plan.options.len(), 1);
        for other in ["kestrel", "penguin"] {
            let Err(r) = fit(&format!("{pack}:{other}")) else { panic!("{other} of a wren pack") };
            assert!(r.what.contains("is packed at the wren level") && r.what.ends_with(&format!(":{other}")), "{r}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[cfg(feature = "dev")]
    #[test]
    fn pack_parses_a_models_config_once() {
        use crate::runtime::config::parses;
        let dir = std::env::temp_dir().join(format!("glyd-cli-pack-parsed-once-{}", std::process::id()));
        let mut counts = Vec::new();
        for (case, key_of_another_type) in [("qwen35", false), ("glm", false), ("glm", true)] {
            let _ = std::fs::remove_dir_all(&dir);
            crate::logits::random_model(case, &dir).unwrap();
            if key_of_another_type {
                let path = dir.join("config.json");
                let mut c: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
                c["text_config"]["num_hidden_layers"] = "eight".into();
                std::fs::write(&path, c.to_string()).unwrap();
            }
            let before = parses();
            let packed = crate::pack::run_with(&dir.to_string_lossy(), &dir.join("packed"), 1, Layout::Int6, true);
            counts.push((case, key_of_another_type, parses() - before));
            if key_of_another_type {
                assert!(packed.unwrap_err().msg.contains("num_hidden_layers"), "the key is named");
            } else if case == "glm" {
                assert!(packed.unwrap_err().msg.contains("runs at the penguin and hummingbird levels in this engine, not kestrel"), "refused by its row");
            } else {
                packed.unwrap();
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(counts, [("qwen35", false, 1), ("glm", false, 1), ("glm", true, 1)]);
    }
}
