//! `glyd-engine towercheck DIR IMAGE... [--pixels N] [--out D] [--patches=1]` (development): the vision tower of stages (`runtime::kinds::TowerDesc`) of the model in
//! DIR on the executor (src/tower.rs), held to its CPU reference (src/runtime/reference/tower.rs) on each image: every stage on the engine's own input
//! at its kinds' bound (the patch stage, each layer, the projector; a layer at twice the reference's own noise on that input where that is larger), and
//! the whole tower against the reference's, beside the reference's own noise
//! floor (its rounding points against f32). With --out, the image's patches (D/NAME.patches.bf16, [patches, a patch's pixels], in the blocks' order),
//! its grid (D/NAME.json), its rows (D/NAME.rows.bf16, [tokens, the text's width]) and each stage's rows (D/NAME.stageI.bf16: the patch stage's,
//! then each layer's) are written, to set the patches beside another reader's
//! (--patches=1: those two files of the preprocessing alone, on no GPU). A tower of tiles with window projectors (Granite Vision's): each projector
//! is a stage, held on the engine's own rows of the layer it reads at a layer's bound; the whole tower is every projector's rows before they are
//! packed for the text; the patches written are every tile's, the base tile first. A tower of slices (MiniCPM-V 4.7's): each crop's patches through
//! the stages one crop after another, the window merge a layer of its own; the patches written are every crop's, the thumbnail first, and the
//! grid's file names the crops and the image's tokens in the text. A tower of pages (Granite Docling's): the last norm, each route's rows and each tap's
//! are stages, and the route its router picks is held to the reference's; the grid's file names the page's tokens in the text by each route. A tower after a
//! tower of its own (Unlimited OCR's): the first one's patch stage, layers and neck are stages before the others, every square of an image through each. A model whose tower is the Qwen-VL kind (`runtime::kinds::VisionDesc`, North's)
//! is held by the vision check's case (`vision_check::tower_case`): the patch stage, each block, the merger and each deepstack merger, on the engine's
//! own input at the same bounds. A model with an audio tower (`runtime::kinds::AudioDesc`, Muse Spark's) given WAV files: each step of the tower (each
//! stage's patch stage and blocks, the projection) on the engine's own input against its CPU reference (`--samples=1 --out D`: each clip as a request's
//! reading of it alone, on no GPU: its samples and the ids of a chat that carries it, to set beside the release's processor's). A tower of windowed layers (Muse Spark's: `runtime::kinds::TowerMixer::Windowed`, its adapter `runtime::kinds::Adapter`):
//! the patch stage with its table and norm, each layer over its windows or its image, the adapter, likewise; Hy4's (its patch stage of a bias and a
//! table resized by (size + 0.1) / side, layers over the image with no rotary, the merger and its line ends), likewise.

use crate::args::Args;
use crate::dev::Dev;
use crate::ffi::{err, Error, Result};
use crate::kern::Kern;
use crate::runtime::kinds::{Rounding, TowerMixer};
use crate::runtime::reference::tower::RefTower;
use crate::tower::Stages;
use crate::vision::Prep;
use std::path::Path;

/// The largest difference of `got` (bf16) from `want` over `want`'s largest magnitude.
fn far(got: &[u16], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0f32, |m, x| m.max(x.abs())).max(f32::MIN_POSITIVE);
    got.iter().zip(want).map(|(&g, &w)| (f32::from_bits((g as u32) << 16) - w).abs()).fold(0f32, f32::max) / scale
}

/// The largest difference of the reference rounded at a bf16 reader's points (`once`) from itself in f32 (`exact`), over `exact`'s largest magnitude.
fn noise_of(once: &[f32], exact: &[f32]) -> f32 {
    let scale = exact.iter().fold(0f32, |m, x| m.max(x.abs())).max(f32::MIN_POSITIVE);
    once.iter().zip(exact).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / scale
}

fn f32s(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect()
}

/// The kinds' bounds (kindcheck's table): a product with its norm or activation, and a layer of a mixer and an MLP with their residuals and norms.
const PRODUCT_BOUND: f32 = 1e-2;
const LAYER_BOUND: f32 = 2e-2;

/// An image's grid as the files beside its patches say it: its patches' grid and its tokens, and its tiles where it is read as tiles.
fn grid_json(img: &crate::vision::Image) -> String {
    let tiles = img.tiles.map_or(String::new(), |g| format!(",\"tiles\":[{},{}],\"rows_a_tile\":{},\"keep\":{:?}", g.rows, g.cols, g.per, g.keep));
    // (an image of slices: its crops' patches, its grid of slices and its place in the text as the first image of its prompt)
    let slices = img.slices.as_ref().map_or(String::new(), |g| {
        let crops: Vec<[usize; 2]> = g.crops.iter().map(|&(r, c)| [r, c]).collect();
        format!(",\"crops\":{crops:?},\"slices\":[{},{}],\"ids\":{:?}", g.grid.0, g.grid.1, g.ids(0))
    });
    // (a page's tiles: their grid, and its place in the text by the coarse route and by the fine one)
    let page = img.page.as_ref().map_or(String::new(), |p| {
        let fine = p.fine.map_or(String::new(), |side| format!(",\"fine_ids\":{:?}", p.ids_by(0, side)));
        format!(",\"page\":[{},{}],\"ids\":{:?}{fine}", p.rows, p.cols, p.ids_by(0, p.per))
    });
    format!("{{\"grid_thw\":[1,{},{}],\"tokens\":{}{tiles}{slices}{page}}}\n", img.gh, img.gw, img.tokens())
}

/// An audio tower (`runtime::kinds::AudioDesc`) on each clip (`files`, WAV at the tower's rate): every step on the engine's own input against its CPU
/// reference (src/runtime/reference/audio.rs), a stage's patch stage and the projection at a product's bound and a block at a layer's (or twice the
/// reference's own noise on that input, where that is larger), and the whole tower beside the reference's noise floor. True where every step is within.
fn audio_case(
    label: &str,
    dir: &Path,
    a: &crate::runtime::kinds::AudioDesc,
    roles: &crate::runtime::describe::VisionRoles,
    files: &[String],
    out: Option<&Path>,
) -> Result<bool> {
    use crate::runtime::reference::audio::{RefAudio, Step};
    let dev = Dev::new(0)?;
    let kern = Kern::load(&dev)?;
    let tower = crate::audio::AudioTower::open(dir, a, roles, &dev)?;
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| Error(e.to_string()))?;
    let reference = RefAudio::load(a, roles, &|n| crate::runtime::reference::model::checkpoint_tensor(&ck, n))?;
    println!(
        "{label}: an audio tower of {} stages (patches of {:?}, widths {:?}), {} samples a token, rows of {}; {} steps",
        a.stages.len(),
        a.stages.iter().map(|s| s.patch).collect::<Vec<_>>(),
        a.stages.iter().map(|s| s.width).collect::<Vec<_>>(),
        a.samples_per_token(),
        a.out,
        tower.steps.len()
    );
    let mut ok = true;
    for path in files {
        let bytes = std::fs::read(path).map_err(|e| Error(format!("{path}: {e}")))?;
        let wave = crate::audio::wav_samples(&bytes, a.rate).map_err(|e| e.context(path))?;
        let tokens = a.tokens(wave.len());
        // (the processor pads the clip with zeros to whole tokens; the model reads its samples in bf16)
        let mut samples: Vec<u16> = wave.iter().map(|&v| (f32::to_bits(v).wrapping_add(0x7fff + ((f32::to_bits(v) >> 16) & 1)) >> 16) as u16).collect();
        samples.resize(tokens * a.samples_per_token(), 0);
        let mut stages: Vec<Vec<u16>> = Vec::new();
        let t0 = std::time::Instant::now();
        let rows = tower.run_seen(
            &dev,
            &kern,
            &samples,
            Some(&mut |_, r| {
                stages.push(r);
                Ok(())
            }),
        )?;
        let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        let px = f32s(&samples);
        let t1 = std::time::Instant::now();
        let (once, f) = (reference.run(&px, Rounding::Once)?, reference.run(&px, Rounding::F32)?);
        let ref_ms = t1.elapsed().as_secs_f64() * 1e3;
        let mut worst = (0f32, String::new());
        let mut judge = |name: String, x: f32, bound: f32| {
            println!("  {name}: {x:.3e} (bound {bound:.0e})");
            if x.is_nan() || x > bound {
                ok = false;
                println!("FAIL {path}: {name}: {x:.3e} past its bound {bound:.0e}");
            }
            if x / bound > worst.0 {
                worst = (x / bound, format!("{name} {x:.3e} (bound {bound:.0e})"));
            }
        };
        let steps = reference.steps();
        for (i, step) in steps.iter().enumerate() {
            let input = if i == 0 { px.clone() } else { f32s(&stages[i - 1]) };
            let got: &[u16] = if i + 1 == steps.len() { &rows } else { &stages[i] };
            let (want, exact) = (reference.step_at(*step, &input, Rounding::Once)?, reference.step_at(*step, &input, Rounding::F32)?);
            let noise = noise_of(&want, &exact);
            let (name, bound) = match step {
                Step::Patch(s) => (format!("stage {s}'s patch stage"), PRODUCT_BOUND),
                Step::Block(s, j) => (format!("stage {s}'s block {j} (the reference's own noise {noise:.1e})"), LAYER_BOUND.max(2.0 * noise)),
                Step::Out => ("the projection".to_string(), PRODUCT_BOUND),
            };
            judge(name, far(got, &want), bound);
        }
        let scale = f.out.iter().fold(0f32, |m, x| m.max(x.abs())).max(f32::MIN_POSITIVE);
        let floor = once.out.iter().zip(&f.out).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / scale;
        println!(
            "{path}: {} samples, {tokens} tokens; each step on the engine's own input within its bound, the nearest {:.2} of it ({}); the whole tower {:.3e} from the reference and {:.3e} from the reference in f32, the reference's own noise floor {floor:.3e}; the tower {gpu_ms:.0} ms, the reference {ref_ms:.0} ms",
            wave.len(),
            worst.0,
            worst.1,
            far(&rows, &once.out),
            far(&rows, &f.out)
        );
        // (with --out: the clip's samples as read, in bf16, and its rows for the text, bf16 [tokens, out])
        if let Some(out) = out {
            let name = Path::new(path).file_stem().map_or("clip".into(), |s| s.to_string_lossy().to_string());
            let bytes_of = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let io = |r: std::io::Result<()>| r.map_err(|e| Error(format!("{}: {e}", out.display())));
            io(std::fs::create_dir_all(out))?;
            io(std::fs::write(out.join(format!("{name}.samples.bf16")), bytes_of(&samples)))?;
            io(std::fs::write(out.join(format!("{name}.rows.bf16")), bytes_of(&rows)))?;
        }
    }
    Ok(ok)
}

/// `towercheck DIR CLIP.wav... --samples=1 --out D`: each clip read as a request's clip is read (`audio::Hearing::clip`: decoded, resampled to the tower's
/// rate, padded to whole tokens), on no GPU, and the ids of a chat whose user's message is the clip and a question, made as the server makes a prompt
/// (`server::messages_for`, the model's template given `current_date` 2026-12-11 and a reply's opening, its tokenizer, `vision::expand_media`): D/NAME.samples.f32
/// (before the cast to bf16), D/NAME.samples.bf16 and D/NAME.json (its tokens, its samples, the ids). To set beside the release's processor's.
fn audio_samples(dir: &Path, d: &crate::runtime::describe::Described, a: &crate::runtime::kinds::AudioDesc, files: &[String], out: &Path) -> Result<()> {
    use glyd_gpu::json::{self, Value};
    let io = |r: std::io::Result<()>| r.map_err(|e| Error(format!("{}: {e}", out.display())));
    io(std::fs::create_dir_all(out))?;
    let hearing = crate::audio::Hearing::load(dir, a)?;
    let _ = crate::audio::PREP.set(hearing.clone());
    // (the images' place too, where the model reads images: the server's own place for one in the messages it hands the template)
    let image_token = match (d.tower.as_ref(), d.vision.as_ref()) {
        (Some(t), Some(_)) => {
            let prep = Prep::load_stages(dir, t, Some(1 << 20))?;
            let token = prep.image_token;
            let _ = crate::vision::PREP.set(prep);
            token
        }
        _ => u32::MAX,
    };
    let tok = crate::tok::Tok::load(dir)?;
    let chat = crate::chat::Chat::load(dir)?.ok_or_else(|| Error(format!("{}: no chat template", dir.display())))?;
    for path in files {
        let bytes = std::fs::read(path).map_err(|e| Error(format!("{path}: {e}")))?;
        let img = hearing.clip(&bytes).map_err(|e| e.context(path))?;
        let (tokens, bf16s) = img.clip.as_ref().map(|c| (c.tokens, c.samples.clone())).expect("a clip");
        let w = crate::audio::wav(&bytes)?;
        let mut f = crate::audio::resample(&w.samples, w.rate, hearing.rate)?;
        f.resize(tokens * hearing.per_token, 0.0);
        let name = Path::new(path).file_stem().map_or("clip".into(), |s| s.to_string_lossy().to_string());
        io(std::fs::write(out.join(format!("{name}.samples.f32")), f.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()))?;
        io(std::fs::write(out.join(format!("{name}.samples.bf16")), bf16s.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()))?;
        // (the request: the clip, then the question; its prompt as the server makes it)
        let request = json::parse(
            r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"","format":"wav"}},{"type":"text","text":"What is said in this clip?"}]}]}"#,
        )
        .map_err(|e| Error(e.to_string()))?;
        let mut media = crate::tools::Media { sees: image_token != u32::MAX, hears: true, ..Default::default() };
        let messages = crate::server::messages_for(Some(&chat), &request, Some(&mut media), false, false).map_err(Error)?;
        let mut o = crate::chat::Options::new(true);
        o.kwargs.push(("current_date".to_string(), Value::from("2026-12-11")));
        let text = chat.render_json(&Value::Array(messages), &o)?;
        let ids = tok.encode_with(&text, false)?;
        let (ids, _) = crate::vision::expand_media(&ids, image_token, Some(hearing.token), &[], &[std::sync::Arc::new(img)])?;
        let said = format!(
            "{{\"samples\":{},\"tokens\":{},\"rate\":{},\"file_rate\":{},\"channels\":{},\"text\":{},\"ids\":{:?}}}\n",
            f.len(),
            tokens,
            hearing.rate,
            w.rate,
            w.channels,
            json::to_compact(&Value::from(text.as_str())),
            ids
        );
        io(std::fs::write(out.join(format!("{name}.json")), said))?;
        println!(
            "{path}: {} samples at {} a second, {} channels: {} samples at {}, {} tokens; a prompt of {} ids",
            w.samples.len(),
            w.rate,
            w.channels,
            f.len(),
            hearing.rate,
            tokens,
            ids.len()
        );
    }
    Ok(())
}

pub fn run(a: &Args) -> Result<()> {
    let dir = Path::new(a.need(1, "DIR")?);
    let images: Vec<String> = a.pos.iter().skip(2).cloned().collect();
    if images.is_empty() {
        return err("towercheck DIR IMAGE...: no image");
    }
    let pixels = a.flag("pixels").map(|v| v.parse::<usize>().map_err(|_| Error(format!("--pixels {v}: a number")))).transpose()?;
    let out = a.flag("out").map(Path::new);
    let (d, label) = crate::runtime::describe::describe_dir(dir)?;
    // (an audio tower's clips, WAV files: each step of the tower held to its CPU reference, `audio_case`; with --samples=1 the reading alone)
    if let (Some((a, _)), true, true) = (d.audio.as_ref(), images.iter().all(|p| p.to_ascii_lowercase().ends_with(".wav")), a.has("samples")) {
        let out = out.ok_or_else(|| Error("towercheck --samples=1: --out D".into()))?;
        return audio_samples(dir, &d, a, &images, out);
    }
    if let (Some((a, roles)), true) = (d.audio.as_ref(), images.iter().all(|p| p.to_ascii_lowercase().ends_with(".wav"))) {
        if !audio_case(&label, dir, a, roles, &images, out)? {
            return err("towercheck: a step past its bound");
        }
        println!("PASS towercheck");
        return Ok(());
    }
    // (the Qwen-VL tower kind, North's (`kinds::VisionDesc`): its patch stage, each block, the merger and each deepstack merger held as stages by the
    // vision check's case, `vision_check::tower_case`)
    if let (None, Some(v), Some(roles)) = (d.tower.as_ref(), d.desc.vision.as_ref(), d.vision.as_ref()) {
        if a.has("patches") {
            let out = out.ok_or_else(|| Error("towercheck --patches=1: --out D".into()))?;
            let prep = Prep::load(dir, v, pixels.or(Some(1 << 20)))?;
            std::fs::create_dir_all(out).map_err(|e| Error(format!("{}: {e}", out.display())))?;
            for path in &images {
                let img = prep.image(&std::fs::read(path).map_err(|e| Error(format!("{path}: {e}")))?)?;
                let name = Path::new(path).file_stem().map_or("image".into(), |s| s.to_string_lossy().to_string());
                let bytes: Vec<u8> = img.patches.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(out.join(format!("{name}.patches.bf16")), bytes).map_err(|e| Error(e.to_string()))?;
                std::fs::write(out.join(format!("{name}.json")), grid_json(&img)).map_err(|e| Error(e.to_string()))?;
                println!("{path}: {} x {} patches, {} tokens", img.gh, img.gw, img.tokens());
            }
            return Ok(());
        }
        if !crate::vision_check::tower_case(&label, dir, v, roles, &images, out)? {
            return err("towercheck: a stage past its bound");
        }
        println!("PASS towercheck");
        return Ok(());
    }
    let (Some(t), Some(roles)) = (d.tower.as_ref(), d.vision.as_ref()) else { return err(format!("{label}: no vision tower of stages")) };
    // (--patches=1: the preprocessing alone, each image's patches and grid written, no GPU)
    if a.has("patches") {
        let out = out.ok_or_else(|| Error("towercheck --patches=1: --out D".into()))?;
        let prep = Prep::load_stages(dir, t, pixels.or(Some(1 << 20)))?;
        std::fs::create_dir_all(out).map_err(|e| Error(format!("{}: {e}", out.display())))?;
        for path in &images {
            let img = prep.image(&std::fs::read(path).map_err(|e| Error(format!("{path}: {e}")))?)?;
            let name = Path::new(path).file_stem().map_or("image".into(), |s| s.to_string_lossy().to_string());
            let bytes: Vec<u8> = img.patches.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(out.join(format!("{name}.patches.bf16")), bytes).map_err(|e| Error(e.to_string()))?;
            std::fs::write(out.join(format!("{name}.json")), grid_json(&img)).map_err(|e| Error(e.to_string()))?;
            println!("{path}: {} x {} patches, {} tokens", img.gh, img.gw, img.tokens());
        }
        return Ok(());
    }
    let dev = Dev::new(0)?;
    let kern = Kern::load(&dev)?;
    let tower = Stages::open(dir, t, roles, &d.shapes, &dev)?;
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| Error(e.to_string()))?;
    let reference = RefTower::load(t, roles, &|n| crate::runtime::reference::model::checkpoint_tensor(&ck, n))?;
    let prep = Prep::load_stages(dir, t, pixels.or(Some(1 << 20)))?;
    let kinds: Vec<&str> = t
        .layers
        .iter()
        .map(|l| match l.mixer {
            TowerMixer::Attention { .. } => "attention",
            TowerMixer::Axial { .. } => "attention over the image",
            TowerMixer::GatedConv { .. } => "convolution",
            TowerMixer::Plain { .. } => "plain",
            TowerMixer::WindowMerge { .. } => "window merge",
            TowerMixer::Windowed { window: 0, .. } => "attention over the image",
            TowerMixer::Windowed { .. } => "attention over windows",
            TowerMixer::Clamped { .. } => "attention with clamped MLP",
            TowerMixer::Scaled { .. } => "attention over the image with layer scales",
            TowerMixer::Slim { .. } => "attention over the image, RMS norms and no biases",
            TowerMixer::Triaxial { .. } => "attention over the image turned by three axes",
            TowerMixer::Fused { experts: None, .. } => "attention of one product over the image",
            TowerMixer::Fused { .. } => "attention of one product over the image with routed experts",
        })
        .collect();
    // (the layers the tower runs: all of them, or those up to the last one a window projector reads)
    let taps = t.projector.windows().map(|w| w.taps.clone()).unwrap_or_default();
    let ran = if taps.is_empty() { t.layers.len() } else { taps.iter().map(|tap| tap.after).max().unwrap_or(0) };
    let routes = t.projector.routes();
    println!(
        "{label}: a tower of {} layers over {} ({}), rows of {}; {} steps",
        t.layers.len(),
        t.hidden,
        kinds.join(", "),
        t.projector.out(),
        tower.steps.len()
    );
    let mut ok = true;
    for path in &images {
        let bytes = std::fs::read(path).map_err(|e| Error(format!("{path}: {e}")))?;
        let img = prep.image(&bytes)?;
        let mut stages: Vec<Vec<u16>> = Vec::new();
        let mut windows: Vec<Vec<u16>> = vec![Vec::new(); taps.len()];
        // (the stages of a tower before the layers: `Stages::STEM_STAGE`)
        let mut stem: Vec<Vec<u16>> = Vec::new();
        // (a page's stages past its layers: the last norm's rows, each route's sets: `Stages::route_stage`)
        let mut sets: std::collections::BTreeMap<usize, Vec<u16>> = Default::default();
        let t0 = std::time::Instant::now();
        let rows = tower.run_seen(
            &dev,
            &kern,
            &img,
            Some(&mut |stage, r| {
                if stage >= Stages::STEM_STAGE {
                    stem.push(r);
                    return Ok(());
                }
                match stage.checked_sub(Stages::WINDOW_STAGE) {
                    Some(_) if routes.is_some() => drop(sets.insert(stage, r)),
                    Some(k) => windows[k] = r,
                    None => stages.push(r),
                }
                Ok(())
            }),
        )?;
        let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        if (stages.len(), stem.len()) != (ran + 1, reference.stem_stages()) {
            return err(format!("the tower showed {} and {} stages of its {} and {}", stem.len(), stages.len(), reference.stem_stages(), ran + 1));
        }
        // (a tower of window projectors: the whole tower is the projectors' rows one after another, before an image's are packed)
        let packed = rows.len();
        let rows = if taps.is_empty() { rows } else { windows.concat() };
        let px = f32s(&img.patches);
        let t1 = std::time::Instant::now();
        // (an image of slices: its crops through the tower one after another, each layer of them)
        let crops = img.slices.as_ref().map(|g| g.crops.clone());
        let whole = |r: Rounding| match &crops {
            Some(c) => reference.run_crops(&px, c, r),
            None => reference.run(&px, img.gh, img.gw, r),
        };
        let layer = |l: usize, x: &[f32], r: Rounding| match &crops {
            Some(c) => reference.layer_at_crops(l, x, c, r),
            None => reference.layer_at(l, x, img.gh, img.gw, r),
        };
        let mut once = whole(Rounding::Once)?;
        let mut f = whole(Rounding::F32)?;
        // (a page's rows by the route the engine's router picked, whichever the reference's would)
        if let (Some(_), Some(page)) = (routes, &img.page) {
            once.out = reference.routed(&once.after, &once.embedded, Some(page.is_fine()), Rounding::Once)?;
            f.out = reference.routed(&f.after, &f.embedded, Some(page.is_fine()), Rounding::F32)?;
        }
        // (an image of lines of squares: the reference's rows laid out as the engine's are)
        let laid = |rows: Vec<f32>| -> Result<Vec<f32>> {
            let Some(g) = img.slices.as_ref().filter(|g| g.lined) else { return Ok(rows) };
            let one = |role: &str| -> Result<Vec<f32>> {
                let name = roles.tensor(None, role)?;
                Ok(crate::runtime::reference::model::checkpoint_tensor(&ck, name).ok_or_else(|| Error(format!("no tensor {name}")))?.1)
            };
            g.lay(&rows, &one("newline")?, &one("closing")?)
        };
        (once.out, f.out) = (laid(once.out)?, laid(f.out)?);
        let ref_ms = t1.elapsed().as_secs_f64() * 1e3;
        // each stage on the engine's own input
        let mut worst = (0f32, String::new());
        let mut judge = |name: String, x: f32, bound: f32| {
            println!("  {name}: {x:.3e} (bound {bound:.0e})");
            if x.is_nan() || x > bound {
                ok = false;
                println!("FAIL {path}: {name}: {x:.3e} past its bound {bound:.0e}");
            }
            if x / bound > worst.0 {
                worst = (x / bound, format!("{name} {x:.3e} (bound {bound:.0e})"));
            }
        };
        let first = |k: usize, r: Rounding| -> Result<Vec<f32>> {
            let before = k.checked_sub(1).map(|b| f32s(&stem[b]));
            reference.stem_at(k, before.as_deref().unwrap_or(&px), crops.as_deref().unwrap_or(&[]), r)
        };
        for (k, got) in stem.iter().enumerate() {
            let want = first(k, Rounding::Once)?;
            if k == 0 {
                judge("the first tower's patch stage".into(), far(got, &want), PRODUCT_BOUND);
                continue;
            }
            let noise = noise_of(&want, &first(k, Rounding::F32)?);
            let name = if k + 1 == stem.len() { "the first tower's neck".into() } else { format!("the first tower's layer {}", k - 1) };
            judge(format!("{name} (the reference's own noise {noise:.1e})"), far(got, &want), LAYER_BOUND.max(2.0 * noise));
        }
        let embedded = match stem.last() {
            Some(x) => reference.deep_embed(&f32s(x), crops.as_deref().unwrap_or(&[]), Rounding::Once)?,
            None => std::mem::take(&mut once.embedded),
        };
        judge("the patch stage".into(), far(&stages[0], &embedded), PRODUCT_BOUND);
        for l in 0..ran {
            // (a stage is held to its kind's bound, or to twice the reference's own noise on the same input (its rounding points against f32) where that
            // is the larger: no engine in bf16 comes nearer the reference than the reference's own roundings leave it)
            let x = f32s(&stages[l]);
            let (want, exact) = (layer(l, &x, Rounding::Once)?, layer(l, &x, Rounding::F32)?);
            let noise = noise_of(&want, &exact);
            judge(format!("layer {l} ({}; the reference's own noise {noise:.1e})", kinds[l]), far(&stages[l + 1], &want), LAYER_BOUND.max(2.0 * noise));
        }
        if let Some(g) = routes {
            let last = f32s(&sets[&Stages::LAST_STAGE]);
            judge("the last norm".into(), far(&sets[&Stages::LAST_STAGE], &reference.last_at(&f32s(&stages[ran]), Rounding::Once)?), PRODUCT_BOUND);
            for fine in [false, true].into_iter().filter(|&x| !x || g.fine.is_some()) {
                let by = if fine { "fine" } else { "coarse" };
                let main = &sets[&Stages::route_stage(fine, None)];
                judge(format!("the main rows by the {by} route"), far(main, &reference.main_at(&last, fine, Rounding::Once)?), LAYER_BOUND);
                for (k, tap) in g.taps.iter().enumerate() {
                    let want = reference.tap_at(k, &f32s(&stages[tap.after]), fine, Rounding::Once)?;
                    let name = format!("tap {k}'s rows by the {by} route (after layer {}, for the text's layer {})", tap.after, tap.layer);
                    judge(name, far(&sets[&Stages::route_stage(fine, Some(k))], &want), LAYER_BOUND);
                }
            }
            let picked = img.page.as_ref().is_some_and(|p| p.is_fine());
            if let (Some((score, fine)), Some((exact, _))) = (reference.route_at(&last, Rounding::Once)?, reference.route_at(&last, Rounding::F32)?) {
                println!("  the router: {score} ({exact} in f32): the {} route", if fine { "fine" } else { "coarse" });
                judge("the router's route against the reference's (0: the same)".into(), f32::from(u8::from(fine != picked)), 0.5);
            }
        } else if taps.is_empty() {
            let x = f32s(&stages[ran]);
            let want = match &crops {
                Some(c) if !stem.is_empty() => laid(reference.deep_project(&x, &f32s(&stem[stem.len() - 1]), c, Rounding::Once)?)?,
                Some(c) => reference.project_crops(&x, c, Rounding::Once)?,
                None => reference.project_grid(&x, img.gw, Rounding::Once),
            };
            judge("the projector".into(), far(&rows, &want), PRODUCT_BOUND);
        }
        for (k, tap) in taps.iter().enumerate() {
            let want = reference.window_at(k, &f32s(&stages[tap.after]), Rounding::Once)?;
            let name = format!("window projector {k} (after layer {}, {:?}, for the text's layer {})", tap.after, tap.pick, tap.layer);
            judge(name, far(&windows[k], &want), LAYER_BOUND);
        }
        let scale = f.out.iter().fold(0f32, |m, x| m.max(x.abs())).max(f32::MIN_POSITIVE);
        let (whole, floor) = (far(&rows, &once.out), once.out.iter().zip(&f.out).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / scale);
        let from_f32 = far(&rows, &f.out);
        let bits = rows.iter().zip(&once.out).filter(|(&g, &w)| f32::from_bits((g as u32) << 16) == w).count();
        println!(
            "{path}: {} x {} patches, {} tokens; each stage on the engine's own input within its bound, the nearest {:.2} of it ({}); the whole tower {whole:.3e} from the reference ({bits} of {} values the same bits) and {from_f32:.3e} from the reference in f32, the reference's own noise floor (its rounding points against f32) {floor:.3e}; the tower {gpu_ms:.0} ms, the reference {ref_ms:.0} ms",
            img.gh,
            img.gw,
            img.tokens(),
            worst.0,
            worst.1,
            rows.len()
        );
        if !taps.is_empty() {
            println!("  packed for the text: {} sets of {} tokens, {packed} values", taps.len(), img.tokens());
        }
        if let Some(out) = out {
            let name = Path::new(path).file_stem().map_or("image".into(), |s| s.to_string_lossy().to_string());
            let bytes_of = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let io = |r: std::io::Result<()>| r.map_err(|e| Error(format!("{}: {e}", out.display())));
            io(std::fs::create_dir_all(out))?;
            io(std::fs::write(out.join(format!("{name}.patches.bf16")), bytes_of(&img.patches)))?;
            io(std::fs::write(out.join(format!("{name}.rows.bf16")), bytes_of(&rows)))?;
            // (each stage's rows as the engine left them: the patch stage's, then each layer's)
            for (i, st) in stages.iter().enumerate() {
                io(std::fs::write(out.join(format!("{name}.stage{i}.bf16")), bytes_of(st)))?;
            }
            io(std::fs::write(out.join(format!("{name}.json")), grid_json(&img)))?;
        }
    }
    if !ok {
        return err("towercheck: a stage past its bound");
    }
    println!("PASS towercheck");
    Ok(())
}
