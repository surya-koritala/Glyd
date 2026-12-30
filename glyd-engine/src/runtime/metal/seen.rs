//! A prompt with pictures on the Metal backend, on small models that read images, each with its own processor's files (`logits::SEEING`): the text's logits,
//! its keys and values and its greedy tokens the CPU reference's, where the reference is given the same rows of the pictures at their tokens' places (the
//! tower itself is held in `pictured`) and turns each token by its positions (`vision::laid`).
use super::families::{reference, stops};
use super::gpu::{Gpu, Three, SOURCE};
use super::model::tests::{f32_reference, head_in_f32, held_to_by, slot_held_to_by};
use super::model::MetalModel;
use super::pools::{PoolForm, PoolShape};
use super::takes::runs_all;
use super::towers::{way, Way};
use crate::ffi::Result;
use crate::runtime::config::ModelConfig;
use crate::runtime::describe::Described;
use crate::runtime::reference::model::RefModel;
use crate::runtime::reference::rope::places;
use crate::sched::{ModelStep, PrefillJob, Row};
use crate::vision::{Image, Prep};
use crate::weights::Layout;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A model that reads images; a small one's folder, made for a check, is removed with it.
struct Eyed {
    dir: PathBuf,
    made: bool,
    c: ModelConfig,
    prep: Prep,
    way: Way,
}

impl Drop for Eyed {
    fn drop(&mut self) {
        if self.made {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

/// The small model `case`; or why the backend does not run it, or not with images, in its own words.
fn eyed(case: &str) -> std::result::Result<Eyed, String> {
    // (a folder of its own each time: the tests of one process run side by side, and each removes its own)
    static MADE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let no = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("glyd-metal-seen-{case}-{}-{no}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    crate::logits::seeing(case, &dir).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
    let c = ModelConfig::load(&dir).unwrap();
    let d = crate::runtime::describe::describe_dir_of(&dir, &c).unwrap().0;
    let why = match (runs_all(&d), way(&d)) {
        (Err(e), _) | (_, Err(e)) => e.msg,
        (_, Ok(None)) => "it has no vision tower".into(),
        (Ok(()), Ok(Some(way))) => return Ok(Eyed { prep: prep(&dir, &d).unwrap(), dir, made: true, c, way }),
    };
    std::fs::remove_dir_all(&dir).unwrap();
    Err(why)
}

fn prep(dir: &Path, d: &Described) -> Result<Prep> {
    match (&d.tower, &d.desc.vision) {
        (Some(t), _) => Prep::load_stages(dir, t, None),
        (_, Some(v)) => Prep::load(dir, v, None),
        _ => unreachable!("a model with a way of its pictures has a tower"),
    }
}

/// A picture of `w` x `h` pixels, each block of 8 of a color of its own.
fn picture(e: &Eyed, w: usize, h: usize, seed: usize) -> Arc<Image> {
    let color = |i: usize| ((i.wrapping_mul(0x9e37_79b1) >> 13) & 0xff) as u8;
    let rgb: Vec<u8> = (0..w * h).flat_map(|p| (0..3).map(move |c| color((p / w / 8 * 64 + p % w / 8) * 3 + c + seed * 7919 + 1))).collect();
    Arc::new(e.prep.image(&crate::pixels::tests::png_rgb(w, h, &rgb)).unwrap_or_else(|e| panic!("a picture of {w} x {h}: {}", e.msg)))
}

/// `n` tokens of a text, none of them a token of the images.
fn words(n: usize, from: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 37 + from * 101 + 11) % 400 + 20) as u32).collect()
}

/// A prompt with pictures as the reference reads it: where each picture's rows go, the rows, and every token's three positions.
struct Looks {
    prompt: Vec<u32>,
    images: Vec<Arc<Image>>,
    /// Each run of the prompt a picture's rows go to: its first position, how many, the picture, the first of its rows.
    runs: Vec<(usize, usize, usize, usize)>,
    /// Each picture's rows, a set after another.
    rows: Vec<Vec<f32>>,
    /// The block each set of rows goes before, and whether the first stands in the embeddings' place before their norm.
    blocks: Vec<usize>,
    over: bool,
    at: Vec<[i32; 3]>,
    hidden: usize,
}

impl Looks {
    fn of(m: &MetalModel, gpu: &Gpu, e: &Eyed, text: &[u32], images: Vec<Arc<Image>>) -> Looks {
        let eyes = m.eyes().expect("a model with eyes");
        let prompt = crate::vision::expand(text, e.prep.image_token, &images).unwrap();
        let laid = crate::vision::laid(&e.prep, e.way.turned, None, &prompt, &images).unwrap();
        let mut runs = Vec::new();
        for (k, of) in laid.runs.iter().enumerate() {
            let mut from = 0;
            for &(at, n) in of {
                runs.push((at, n, k, from));
                from += n;
            }
        }
        let wide = |v: Vec<u16>| v.into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect::<Vec<f32>>();
        let rows = images.iter().map(|i| wide(eyes.tower.run(gpu, i).unwrap())).collect();
        // (the text after the prompt goes on from where its positions end)
        let at = match e.way.turned {
            false => Vec::new(),
            true => laid.pos.iter().copied().chain((laid.next..).map(|p| [p; 3]).take(64)).collect(),
        };
        Looks { prompt, images, runs, rows, blocks: eyes.blocks().to_vec(), over: eyes.over_embeddings(), at, hidden: eyes.hidden() }
    }

    /// The reference on `tokens` from position `start` on, the pictures' rows in their places; the logits of the last.
    fn run(&self, r: &mut RefModel, tokens: &[u32], start: u32) -> Vec<f32> {
        let (d, mut block) = (self.hidden, 0);
        let streams = r.desc.embed.streams.max(1);
        let first: Vec<Vec<f32>> = match self.over {
            true => self.rows.iter().map(|x| x.chunks(d).flat_map(|row| r.at_the_embedding(row)).collect()).collect(),
            false => self.rows.clone(),
        };
        let mut put = |x: &mut [f32]| {
            for (set, _) in self.blocks.iter().enumerate().filter(|b| *b.1 == block) {
                for &(at, n, k, from) in &self.runs {
                    for i in (0..n).filter(|i| (start as usize..start as usize + tokens.len()).contains(&(at + i))) {
                        let row = &(if set == 0 { &first } else { &self.rows })[k][(set * self.images[k].tokens() + from + i) * d..][..d];
                        for s in 0..streams {
                            let own = &mut x[((at + i - start as usize) * streams + s) * d..][..d];
                            own.iter_mut().zip(row).for_each(|(x, v)| *x = if set == 0 { *v } else { *x + v });
                        }
                    }
                }
            }
            block += 1;
        };
        places::within(&self.at, || r.forward_seen(tokens, start, &mut put)).unwrap().pop().unwrap()
    }
}

/// A prompt with two pictures: text, a small one, text, one higher than wide, text.
fn two(e: &Eyed) -> (Vec<u32>, Vec<Arc<Image>>) {
    let t = e.prep.image_token;
    ([words(7, 1), vec![t], words(5, 2), vec![t], words(9, 3)].concat(), vec![picture(e, 64, 48, 1), picture(e, 40, 72, 2)])
}

/// The model of `e` on `gpu`, for `ctx` tokens; it reads pictures.
fn loaded(gpu: &Arc<Gpu>, e: &Eyed, ctx: usize) -> MetalModel {
    let m = MetalModel::load(gpu.clone(), &e.dir, &e.c, ctx).unwrap();
    assert!(m.eyes().is_some(), "a tower that `way` takes, and the model is blind");
    m
}

/// `m` held to the reference `r` on the prompt of `two` and nine steps after it (`held_to_by`); the largest distance, and the prompt.
fn held(gpu: &Gpu, m: &mut MetalModel, e: &Eyed, mut r: RefModel, what: &str) -> (f32, Looks) {
    let (text, images) = two(e);
    let looks = Looks::of(m, gpu, e, &text, images);
    ModelStep::images(m, 0, &looks.prompt, &looks.images).unwrap();
    let off = held_to_by(m, &mut r, (&looks.prompt, &mut |r, t, at| looks.run(r, t, at)), what);
    // (and it is these pictures at these positions that the check holds: without either the reference is far off)
    r.clear();
    let own = looks.run(&mut r, &looks.prompt, 0);
    r.clear();
    let blind = r.forward_last(&looks.prompt, 0).unwrap();
    let apart = |a: &[f32], b: &[f32]| crate::runtime::reference::testing::rel(a, b);
    let mut told = format!("{what}: {} tokens, {} of pictures; without them off by {:.1e}", looks.prompt.len(), looks.tokens(), apart(&blind, &own));
    assert!(apart(&blind, &own) > 1e-2, "{told}");
    if e.way.turned {
        r.clear();
        let flat = Looks { at: Vec::new(), ..looks.again() }.run(&mut r, &looks.prompt, 0);
        told += &format!(", turned by their places alone by {:.1e}", apart(&flat, &own));
        assert!(apart(&flat, &own) > 1e-3, "{told}");
    }
    println!("{told}");
    (off, looks)
}

impl Looks {
    fn tokens(&self) -> usize {
        self.images.iter().map(|i| i.tokens()).sum()
    }

    fn again(&self) -> Looks {
        Looks {
            prompt: self.prompt.clone(),
            images: self.images.clone(),
            runs: self.runs.clone(),
            rows: self.rows.clone(),
            blocks: self.blocks.clone(),
            at: self.at.clone(),
            ..*self
        }
    }
}

/// The context a check's prompts need.
const CTX: usize = 1024;

/// Every small model that reads images, as released: a prompt with two pictures in passes of 16, and nine steps after it. Those it does not run are said, with
/// why.
#[test]
fn a_prompt_with_pictures_gives_the_references_logits_and_tokens() {
    let gpu = Arc::new(Gpu::open().unwrap());
    let (mut ran, mut failed) = (Vec::new(), Vec::new());
    for case in crate::logits::SEEING {
        match eyed(case) {
            Err(why) => println!("SEEN {case} | refused: {why}"),
            Ok(e) => {
                let mut worst = 0f32;
                let why = stops(|| worst = held(&gpu, &mut loaded(&gpu, &e, CTX), &e, reference(&e.dir, &e.c), case).0);
                match why {
                    Some(why) => failed.push(format!("FAIL {case}: {why}")),
                    None => println!("SEEN {case} | {:?}: off by at most {worst:.2e}", e.way),
                }
                ran.push(e.way.clone());
            }
        }
    }
    let of = |f: &dyn Fn(&Way) -> bool| ran.iter().filter(|w| f(w)).count();
    let kinds = [of(&|w| w.turned), of(&|w| !w.turned), of(&|w| w.before.is_none()), of(&|w| w.before.as_ref().is_some_and(|b| b.len() > 1))];
    println!(
        "{} small models read pictures: {} turned by three positions, {} by one, {} over the embeddings, {} with rows for later layers",
        ran.len(),
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3]
    );
    assert!(failed.is_empty(), "{} of {}:\n{}", failed.len(), ran.len(), failed.join("\n"));
    assert!(kinds.iter().all(|&n| n > 0), "{kinds:?}: a way of pictures that no small model has");
}

/// The same of the small models as mlx-vlm converts them (`quantized::mlx_form`): from the 16-bit copy that is made of one, and, where the backend runs the text
/// from the checkpoint's own codes, from those. The tower's rows are the release's to the bit.
#[test]
fn an_mlx_checkpoint_reads_pictures_as_its_release_does() {
    use crate::quantized::{materialize, mlx_form, stand_in, Native};
    let gpu = Arc::new(Gpu::open().unwrap());
    let root = std::env::temp_dir().join(format!("glyd-metal-seen-mlx-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (mut ran, mut own, mut failed) = (Vec::new(), Vec::new(), Vec::new());
    for case in crate::logits::SEEING {
        let Ok(release) = eyed(case) else { continue };
        let src = root.join(case);
        if !mlx_form(&release.dir, &src, &|_| true).unwrap() {
            continue;
        }
        let quiet = |_: &str| ();
        let img = picture(&release, 64, 48, 1);
        let rows = |m: &MetalModel| m.eyes().unwrap().tower.run(&gpu, &img).unwrap();
        let want = rows(&loaded(&gpu, &release, CTX));
        let copy = materialize(&src, case, &root.join("made"), &quiet).unwrap().unwrap();
        let c = ModelConfig::load(&copy).unwrap();
        let d = crate::runtime::describe::describe_dir_of(&copy, &c).unwrap().0;
        let Some(way) = way(&d).unwrap() else {
            println!("SEEN {case} of an MLX checkpoint: its tower is not read");
            continue;
        };
        let e = Eyed { prep: prep(&copy, &d).unwrap(), dir: copy, made: true, c, way };
        let mut models = vec![(format!("{case}, the 16-bit copy of an MLX checkpoint"), loaded(&gpu, &e, CTX))];
        if let Some(on) = stand_in(&src, case, &root.join("made"), &quiet).unwrap() {
            let n = Native::open(&on).unwrap().unwrap();
            let c = ModelConfig::load(&on).unwrap();
            models.push((format!("{case}, an MLX checkpoint's own codes"), MetalModel::load_native(gpu.clone(), &on, &n, &c, CTX).unwrap().0));
            own.push(case);
        }
        for (what, mut m) in models {
            assert!(rows(&m) == want, "{what}: the tower's rows are not the release's");
            let mut worst = 0f32;
            if let Some(why) = stops(|| worst = held(&gpu, &mut m, &e, reference(&e.dir, &e.c), &what).0) {
                failed.push(format!("FAIL {what}: {why}"));
            }
            println!("SEEN {what}: off by at most {worst:.2e}");
        }
        ran.push(case);
    }
    let _ = std::fs::remove_dir_all(&root);
    println!("{} small models as MLX checkpoints read pictures: {ran:?}; from their own codes: {own:?}", ran.len());
    assert!(failed.is_empty(), "{}", failed.join("\n"));
    assert!(ran.contains(&"minicpm-v") && !own.is_empty(), "{ran:?}, {own:?}");
}

/// The same of a save of each, at kestrel, linnet and wren in turn: its processor's files and its tower are the save's, its text the packs'.
#[test]
fn a_save_reads_pictures_as_its_release_does() {
    let gpu = Arc::new(Gpu::open().unwrap());
    let levels = [Layout::Int6, Layout::Int5, Layout::Int4];
    let mut held_at = [0usize; 3];
    for case in crate::logits::SEEING {
        let Ok(e) = eyed(case) else { continue };
        let (at, save) = (held_at.iter().sum::<usize>() % 3, e.dir.join("save"));
        match crate::pack::run_with(&e.dir.to_string_lossy(), &save, 2, levels[at], true) {
            Ok(()) => {}
            // (a family the packer makes no lossy level of)
            Err(why) if why.msg.contains("runs at the penguin") => {
                println!("SEEN {case} | {}", why.msg);
                continue;
            }
            Err(why) => panic!("{case}: {}", why.msg),
        }
        let c = ModelConfig::load(&save).unwrap();
        let d = crate::runtime::describe::describe_dir_of(&save, &c).unwrap().0;
        let of = Eyed { prep: prep(&save, &d).unwrap(), way: way(&d).unwrap().expect("a tower"), c, dir: save, made: true };
        let (mut m, layouts) = MetalModel::load_saved(gpu.clone(), &of.dir, &of.c, CTX).unwrap();
        assert!(m.eyes().is_some() && of.way == e.way, "{case}: the save's pictures go in as {:?}", of.way);
        let what = format!("{case} at {} ({layouts:?})", levels[at].name());
        let off = held(&gpu, &mut m, &of, f32_reference(&of.dir, &of.c), &what).0;
        println!("SEEN {what}: off by at most {off:.2e}");
        held_at[at] += 1;
    }
    assert!(held_at.iter().all(|&n| n > 0), "models at each level: {held_at:?}");
}

/// Two users with pictures of their own and one with text alone, their prompts' parts and their steps in the same passes: each its own logits, keys and values;
/// then the first slot emptied and given to a text, which sees no picture.
#[test]
fn users_with_pictures_are_each_their_own() {
    let gpu = Arc::new(Gpu::open().unwrap());
    let (mut models, mut judged) = (0, 0);
    for case in crate::logits::SEEING {
        let Ok(e) = eyed(case) else { continue };
        let mut m = loaded(&gpu, &e, CTX);
        m.set_users(3).unwrap();
        head_in_f32(&mut m);
        let mut r = reference(&e.dir, &e.c);
        let t = e.prep.image_token;
        let (first, images) = two(&e);
        let mut of = vec![
            Looks::of(&m, &gpu, &e, &first, images),
            Looks::of(&m, &gpu, &e, &[words(3, 4), vec![t], words(12, 5)].concat(), vec![picture(&e, 56, 56, 3)]),
            Looks::of(&m, &gpu, &e, &words(29, 6), Vec::new()),
        ];
        let mut text: Vec<Vec<u32>> = of.iter().map(|l| l.prompt.clone()).collect();
        let lengths: Vec<usize> = text.iter().map(Vec::len).collect();
        let slots = [[0i32], [1], [2]];
        for s in 0..3 {
            m.images(s as i32, &of[s].prompt, &of[s].images).unwrap();
            m.prompt_len(s as i32, lengths[s]).unwrap();
        }
        let mut read = [0usize; 3];
        let mut steps = 0;
        while steps < 4 {
            let going: Vec<usize> = (0..3).filter(|&s| read[s] == lengths[s]).collect();
            let coming: Vec<usize> = (0..3).filter(|&s| read[s] < lengths[s]).collect();
            steps += coming.is_empty() as usize;
            let rows: Vec<Row> = going.iter().map(|&s| Row::new(*text[s].last().unwrap(), text[s].len() - 1, &slots[s])).collect();
            let ends: Vec<usize> = coming.iter().map(|&s| (read[s] + 24).min(lengths[s])).collect();
            let jobs: Vec<PrefillJob> = coming
                .iter()
                .zip(&ends)
                .map(|(&s, &e)| PrefillJob { pages: &slots[s], start: read[s], tokens: &text[s][read[s]..e], last: e == lengths[s] })
                .collect();
            let (a, b) = ModelStep::round(&mut m, &rows, &jobs).unwrap();
            let mut heads: Vec<(usize, u32)> = going.iter().zip(&a).map(|(&s, x)| (s, x.token)).collect();
            for ((&s, &e), x) in coming.iter().zip(&ends).zip(&b) {
                read[s] = e;
                heads.extend(x.iter().map(|x| (s, x.token)));
            }
            for (row, (s, token)) in heads.into_iter().enumerate() {
                // (the replies' first steps and their last are judged; the reference reads each talk anew)
                if text[s].len() == lengths[s] || steps == 4 {
                    let got = ModelStep::logits(&mut m, row).unwrap();
                    let what = format!("{case}, user {s} at {}", text[s].len());
                    let want = slot_held_to_by(&mut r, &m, s, (&text[s], &mut |r, t, at| of[s].run(r, t, at)), &got, &what).1;
                    assert_eq!(token, crate::runtime::cpu::largest(&want).token, "{what}: the token");
                    judged += 1;
                }
                text[s].push(token);
            }
        }
        // (a text in the first user's slot)
        ModelStep::release(&mut m, &[0]).unwrap();
        m.images(0, &words(20, 7), &[]).unwrap();
        m.prompt_len(0, 20).unwrap();
        of[0] = Looks::of(&m, &gpu, &e, &words(20, 7), Vec::new());
        let got = m.forward_last(0, &words(20, 7), 0).unwrap();
        slot_held_to_by(&mut r, &m, 0, (&words(20, 7), &mut |r, t, at| of[0].run(r, t, at)), &got, &format!("{case}, a text after pictures"));
        (models, judged) = (models + 1, judged + 1);
    }
    println!("{models} models with users of their own pictures, {judged} rows of logits held");
    assert!(models > 0 && judged >= 7 * models, "{judged} rows of {models} models");
}

/// A release on a real picture: the model in GLYD_METAL_MODEL (its folder) reads the PNG file GLYD_METAL_PICTURE. Its tower's rows are the reference tower's, on
/// the release's weights in f32, and the text after them is held to the reference as the small models' is. Needs a downloaded model and minutes of the CPU.
#[test]
#[ignore]
fn a_release_reads_a_picture_as_the_reference_does() {
    use crate::runtime::kinds::Rounding;
    let of = |k: &str| PathBuf::from(std::env::var(k).unwrap_or_else(|_| panic!("{k}: a path")));
    let (dir, file) = (of("GLYD_METAL_MODEL"), of("GLYD_METAL_PICTURE"));
    let (gpu, c) = (Arc::new(Gpu::open().unwrap()), ModelConfig::load(&dir).unwrap());
    let d = crate::runtime::describe::describe_dir_of(&dir, &c).unwrap().0;
    runs_all(&d).unwrap();
    let e = Eyed { prep: prep(&dir, &d).unwrap(), way: way(&d).unwrap().expect("a vision tower"), dir, made: false, c };
    let mut m = loaded(&gpu, &e, CTX);
    let img = Arc::new(e.prep.image(&std::fs::read(&file).unwrap()).unwrap());
    let wide = |v: &[u16]| v.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect::<Vec<f32>>();
    let (px, roles) = (wide(&img.patches), d.vision.as_ref().unwrap());
    let ck = glyd_gpu::safetensors::Checkpoint::open(&e.dir).unwrap();
    let src = crate::runtime::reference::model::described_source(&ck, &d);
    let want: Vec<f32> = match (&d.tower, &d.desc.vision) {
        (Some(t), _) => {
            let t = crate::runtime::reference::tower::RefTower::load(t, roles, &src).unwrap();
            match &img.slices {
                Some(g) => t.run_crops(&px, &g.crops, Rounding::F32).unwrap().out,
                None => t.run(&px, img.gh, img.gw, Rounding::F32).unwrap().out,
            }
        }
        (_, Some(v)) => {
            let r = crate::runtime::reference::vision::RefTower::load(v, roles, &src).unwrap().run(&px, img.gh, img.gw, Rounding::F32).unwrap();
            r.out.into_iter().chain(r.deep.concat()).collect()
        }
        _ => unreachable!("a model with a way of its pictures has a tower"),
    };
    let got = wide(&m.eyes().unwrap().tower.run(&gpu, &img).unwrap());
    let off = super::pictured::far(&got, &want);
    println!("{} tokens of {}: the tower's rows within {off:.1e} of the reference's", img.tokens(), file.display());
    assert!(off <= super::pictured::ROUNDED, "the tower's rows are off by {off:.2e}");
    let text = [words(7, 1), vec![e.prep.image_token], words(9, 3)].concat();
    let looks = Looks::of(&m, &gpu, &e, &text, vec![img]);
    ModelStep::images(&mut m, 0, &looks.prompt, &looks.images).unwrap();
    let mut r = reference(&e.dir, &e.c);
    held_to_by(&mut m, &mut r, (&looks.prompt, &mut |r, t, at| looks.run(r, t, at)), "the release");
}

/// Wrong kernels, each seen by a small model that reads pictures and passed with the kernels as they are.
#[test]
fn a_wrong_kernel_of_a_text_with_pictures_is_seen() {
    let plants = [("a row turned by its time alone", "float a = float(at[axis[i]]) * inv[i];", "float a = float(at[0]) * inv[i];")];
    let gpu = Gpu::open().unwrap();
    for (what, from, to) in plants {
        assert_eq!(SOURCE.matches(from).count(), 1, "{what}: the words to change");
        let wrong = Arc::new(Gpu::built_from(gpu.registers, &SOURCE.replace(from, to)).unwrap());
        let (mut tried, mut why) = (0, None);
        for case in crate::logits::SEEING {
            let Some(e) = eyed(case).ok().filter(|e| e.way.turned) else { continue };
            tried += 1;
            why = stops(|| {
                held(&wrong, &mut loaded(&wrong, &e, CTX), &e, reference(&e.dir, &e.c), case);
            });
            if let Some(w) = &why {
                println!("PLANT {what} | {case}: {w}");
                break;
            }
        }
        let why = why.unwrap_or_else(|| panic!("{what}: not seen by {tried} models"));
        assert!(
            ["is kept as", "off the f32 reference", "the greedy token"].iter().any(|w| why.contains(w)),
            "{what}: the check stopped, and not at what it judges: {why}"
        );
    }
}

/// The keys of pools of four positions whose sequence has pictures, on `gpu`: each the mean of its positions' keys, turned by the three positions of its first
/// place, an angle by the one its axis names; the largest distance from the same made here.
fn pools_off(gpu: &Gpu) -> f32 {
    let (d, block, dim, ctx, af) = (48, 4, 32, 40, 1.0);
    let (at, half, many) = (d - dim, dim / 2, ctx / block);
    let keys: Vec<f32> = (0..ctx * d).map(|i| ((i * 7919 % 1009) as f32 / 504.5) - 1.0).collect();
    // (a text, a picture of three by four blocks from place 10 on, a text: rows and columns are not the time, and no axis is another's)
    let turns: Vec<[i32; 3]> = (0..ctx as i32)
        .map(|p| match p {
            0..10 => [p; 3],
            10..22 => [10, 10 + (p - 10) / 4, 10 + (p - 10) % 4],
            _ => [p - 8; 3],
        })
        .collect();
    let axis: Vec<u32> = (0..half as u32).map(|i| i % 3).collect();
    let inv: Vec<f32> = (0..half).map(|i| 1e4f32.powf(-(i as f32) / half as f32)).collect();
    let [k, f] = [&keys, &inv].map(|v| gpu.upload(v).unwrap());
    let (t, a) = (gpu.upload(&turns).unwrap(), gpu.upload(&axis).unwrap());
    let out = gpu.buffer(4 * many * d).unwrap();
    let s = PoolShape { d, block, form: PoolForm::Mean, dim, at, style: 0, af };
    let mut p = gpu.pass().unwrap();
    p.pool(&s, &k, None, None, Some((&f, Some(Three { turns: &t, ctx, axis: &a }))), &out, 0..many, ctx).unwrap();
    p.wait().unwrap();
    let mut off = 0f32;
    for (j, got) in out.read::<f32>()[..many * d].chunks(d).enumerate() {
        let mut want: Vec<f32> = (0..d).map(|c| (0..block).map(|i| keys[(j * block + i) * d + c]).sum::<f32>() / block as f32).collect();
        for i in 0..half {
            let angle = turns[j * block][axis[i] as usize] as f32 * inv[i];
            let (x, y) = (want[at + i], want[at + i + half]);
            (want[at + i], want[at + i + half]) = (x * angle.cos() - y * angle.sin(), y * angle.cos() + x * angle.sin());
        }
        off = got.iter().zip(&want).fold(off, |o, (g, w)| o.max((g - w).abs()));
    }
    off
}

/// A sparse attention's pools of several positions in a sequence with pictures: no small model that reads pictures has them, so the kernel is held to its
/// arithmetic by itself, and one that turns a pool by its place in the sequence is seen.
#[test]
fn a_pool_turns_by_the_three_positions_of_its_first_place() {
    let gpu = Gpu::open().unwrap();
    let off = pools_off(&gpu);
    let (from, to) = ("p.three != 0 ? float(turns[(ulong)j * p.block * 3 + axis[i]])", "p.three != 0 ? float(j * p.block)");
    assert_eq!(SOURCE.matches(from).count(), 1, "the words to change");
    let wrong = pools_off(&Gpu::built_from(gpu.registers, &SOURCE.replace(from, to)).unwrap());
    println!("pools of a sequence with pictures: within {off:.1e}; turned by their place in the sequence {wrong:.1e}");
    assert!(off < 2e-6 && wrong > 0.1, "{off:e}, {wrong:e}");
}
