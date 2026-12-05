//! `glyd-engine towercheck DIR IMAGE... [--pixels N] [--out D] [--patches=1]` (development): the vision tower of stages (`runtime::kinds::TowerDesc`) of the model in
//! DIR on the executor (src/tower.rs), held to its CPU reference (src/runtime/reference/tower.rs) on each image: every stage on the engine's own input
//! at its kinds' bound (the patch stage, each layer, the projector), and the whole tower against the reference's, beside the reference's own noise
//! floor (its rounding points against f32). With --out, the image's patches (D/NAME.patches.bf16, [patches, a patch's pixels], in the blocks' order),
//! its grid (D/NAME.json) and its rows (D/NAME.rows.bf16, [tokens, the text's width]) are written, to set the patches beside another reader's
//! (--patches=1: those two files of the preprocessing alone, on no GPU).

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

fn f32s(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect()
}

/// The kinds' bounds (kindcheck's table): a product with its norm or activation, and a layer of a mixer and an MLP with their residuals and norms.
const PRODUCT_BOUND: f32 = 1e-2;
const LAYER_BOUND: f32 = 2e-2;

pub fn run(a: &Args) -> Result<()> {
    let dir = Path::new(a.need(1, "DIR")?);
    let images: Vec<String> = a.pos.iter().skip(2).cloned().collect();
    if images.is_empty() {
        return err("towercheck DIR IMAGE...: no image");
    }
    let pixels = a.flag("pixels").map(|v| v.parse::<usize>().map_err(|_| Error(format!("--pixels {v}: a number")))).transpose()?;
    let out = a.flag("out").map(Path::new);
    let (d, label) = crate::runtime::describe::describe_dir(dir)?;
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
            let grid = format!("{{\"grid_thw\":[1,{},{}],\"tokens\":{}}}\n", img.gh, img.gw, img.tokens());
            std::fs::write(out.join(format!("{name}.patches.bf16")), bytes).map_err(|e| Error(e.to_string()))?;
            std::fs::write(out.join(format!("{name}.json")), grid).map_err(|e| Error(e.to_string()))?;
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
    let kinds: Vec<&str> = t.layers.iter().map(|l| if matches!(l.mixer, TowerMixer::Attention { .. }) { "attention" } else { "convolution" }).collect();
    println!(
        "{label}: a tower of {} layers over {} ({}), rows of {}; {} steps",
        t.layers.len(),
        t.hidden,
        kinds.join(", "),
        t.projector.out,
        tower.steps.len()
    );
    let mut ok = true;
    for path in &images {
        let bytes = std::fs::read(path).map_err(|e| Error(format!("{path}: {e}")))?;
        let img = prep.image(&bytes)?;
        let mut stages: Vec<Vec<u16>> = Vec::new();
        let t0 = std::time::Instant::now();
        let rows = tower.run_seen(
            &dev,
            &kern,
            &img,
            Some(&mut |_, r| {
                stages.push(r);
                Ok(())
            }),
        )?;
        let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        if stages.len() != t.layers.len() + 1 {
            return err(format!("the tower showed {} stages of its {}", stages.len(), t.layers.len() + 1));
        }
        let px = f32s(&img.patches);
        let t1 = std::time::Instant::now();
        let once = reference.run(&px, img.gh, img.gw, Rounding::Once)?;
        let f = reference.run(&px, img.gh, img.gw, Rounding::F32)?;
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
        judge("the patch stage".into(), far(&stages[0], &once.embedded), PRODUCT_BOUND);
        for l in 0..t.layers.len() {
            let want = reference.layer_at(l, &f32s(&stages[l]), img.gh, img.gw, Rounding::Once)?;
            judge(format!("layer {l} ({})", kinds[l]), far(&stages[l + 1], &want), LAYER_BOUND);
        }
        judge("the projector".into(), far(&rows, &reference.project_at(&f32s(&stages[t.layers.len()]), Rounding::Once)), PRODUCT_BOUND);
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
        if let Some(out) = out {
            let name = Path::new(path).file_stem().map_or("image".into(), |s| s.to_string_lossy().to_string());
            let bytes_of = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let io = |r: std::io::Result<()>| r.map_err(|e| Error(format!("{}: {e}", out.display())));
            io(std::fs::create_dir_all(out))?;
            io(std::fs::write(out.join(format!("{name}.patches.bf16")), bytes_of(&img.patches)))?;
            io(std::fs::write(out.join(format!("{name}.rows.bf16")), bytes_of(&rows)))?;
            io(std::fs::write(out.join(format!("{name}.json")), format!("{{\"grid_thw\":[1,{},{}],\"tokens\":{}}}\n", img.gh, img.gw, img.tokens())))?;
        }
    }
    if !ok {
        return err("towercheck: a stage past its bound");
    }
    println!("PASS towercheck");
    Ok(())
}
