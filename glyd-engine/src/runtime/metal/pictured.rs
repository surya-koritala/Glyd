//! Pictures on the Apple GPU held to the CPU reference: each small tower of the recorded releases' (`towers::tests::small`) with weights drawn here, on random
//! patches of several shapes, each stage on the backend's own rows before it and the whole of it on the picture; a picture read in several goes the same rows as
//! in one; and a kernel made wrong on purpose seen at the tower that has the part.
use super::gpu::{Gpu, SOURCE};
use super::tower::{Tower, STEM};
use super::towers::tests::{small, Small};
use super::towers::{runs, RUNS};
use crate::ffi::{Error, Result};
use crate::runtime::describe::VisionRoles;
use crate::runtime::kinds::{self, PatchEmbed, Rounding, TowerOut};
use crate::runtime::reference::{tower, vision};
use crate::vision::{Image, Page, SliceGrid, TileGrid};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

/// How far a stage's rows may be from the reference's on the same rows before it, over the largest of them: both sum in f32, in another order.
const STAGE: f32 = 5e-5;
/// The same of the rows for the text of the whole tower, whose stages each read rows that far off already.
const WHOLE: f32 = 5e-4;
/// The rows for the text as the text reads them, bf16: a rounding of eight bits more.
pub const ROUNDED: f32 = 5e-3;

/// Numbers from a seed, the same on every computer.
struct Dice(u64);

impl Dice {
    /// The next one, from -1 to 1.
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u32 << 23) as f32 - 1.0
    }
}

fn bf16(x: f32) -> f32 {
    tower::bf16_value(x)
}

/// The largest distance of `got` from `want` over `want`'s largest value; a count that differs, or a value that is no number, is as far as can be.
pub fn far(got: &[f32], want: &[f32]) -> f32 {
    let top = want.iter().fold(0f32, |m, x| m.max(x.abs()));
    if got.len() != want.len() || !(top > 0.0 && top.is_finite()) || got.iter().any(|x| !x.is_finite()) {
        return f32::INFINITY;
    }
    got.iter().zip(want).map(|(g, w)| (g - w).abs()).fold(0f32, f32::max) / top
}

/// A tower on the GPU and its reference, on the same weights: each tensor drawn when the backend first asks for it, a matrix's values such that its product
/// leaves a row about as large as it was, a norm's near one, a bias's small.
fn made(gpu: &Gpu, t: &Small, roles: &VisionRoles) -> Result<(Tower, Reference, HashMap<String, Vec<f32>>)> {
    let drawn: RefCell<HashMap<String, Vec<f32>>> = Default::default();
    let dice = RefCell::new(Dice(0x2026_1227_0000_0001));
    let src = |name: &str, n: usize| -> Option<(Vec<usize>, Vec<f32>)> {
        let mut all = drawn.borrow_mut();
        let v = all.entry(name.to_string()).or_insert_with(|| {
            let mut d = dice.borrow_mut();
            let wide = (n as f32).sqrt();
            let flat = n <= 1024 && !name.contains("pos") && !name.contains("rel_");
            (0..n)
                .map(|_| {
                    bf16(match () {
                        _ if name.ends_with("bias") => 0.1 * d.next(),
                        _ if flat => 1.0 + 0.1 * d.next(),
                        _ => 1.7 / wide.sqrt() * d.next(),
                    })
                })
                .collect()
        });
        Some((vec![v.len()], v.clone()))
    };
    let on = match t {
        Small::Stages(t) => Tower::of_stages(gpu, t, roles, &src)?,
        Small::Vit(v) => Tower::of_vit(gpu, v, roles, &src)?,
    };
    let drawn = drawn.into_inner();
    let read = |name: &str| drawn.get(name).map(|v| (vec![v.len()], v.clone()));
    let reference = match t {
        Small::Stages(t) => Reference::Stages(Box::new(tower::RefTower::load(t, roles, &read)?)),
        Small::Vit(v) => Reference::Vit(Box::new(vision::RefTower::load(v, roles, &read)?)),
    };
    Ok((on, reference, drawn))
}

enum Reference {
    Stages(Box<tower::RefTower>),
    Vit(Box<vision::RefTower>),
}

/// The reference's rows of a picture: after the patch stage and each layer, and those for the text, set after set.
struct Rows {
    stages: Vec<Vec<f32>>,
    out: Vec<f32>,
}

impl Reference {
    fn run(&self, img: &Image) -> Result<Rows> {
        let px = values(&img.patches);
        match self {
            Reference::Stages(t) => {
                let r = match &img.slices {
                    Some(g) => t.run_crops(&px, &g.crops, Rounding::F32)?,
                    None => t.run(&px, img.gh, img.gw, Rounding::F32)?,
                };
                // (a page's rows by the route it took)
                let out = match &img.page {
                    Some(p) => t.routed(&r.after, &r.embedded, Some(p.is_fine()), Rounding::F32)?,
                    None => r.out,
                };
                Ok(Rows { stages: std::iter::once(r.embedded).chain(r.after).collect(), out })
            }
            Reference::Vit(t) => {
                let r = t.run(&px, img.gh, img.gw, Rounding::F32)?;
                Ok(Rows { stages: std::iter::once(r.embedded).chain(r.after).collect(), out: r.out.into_iter().chain(r.deep.concat()).collect() })
            }
        }
    }

    /// Stage `k` of the tower before the layers alone on the rows `x` (the pixels, for the first), and how many it has.
    fn before(&self, k: usize, x: &[f32], img: &Image) -> Result<Vec<f32>> {
        match (self, &img.slices) {
            (Reference::Stages(t), Some(g)) => t.stem_at(k, x, &g.crops, Rounding::F32),
            _ => Err(Error("a tower before the layers of a picture that is not of squares".into())),
        }
    }

    fn stages_before(&self) -> usize {
        if let Reference::Stages(t) = self {
            return t.stem_stages();
        }
        0
    }

    /// Layer `l` alone on the rows `x`.
    fn layer(&self, l: usize, x: &[f32], img: &Image) -> Result<Vec<f32>> {
        match (self, &img.slices) {
            (Reference::Stages(t), Some(g)) => t.layer_at_crops(l, x, &g.crops, Rounding::F32),
            (Reference::Stages(t), None) => t.layer_at(l, x, img.gh, img.gw, Rounding::F32),
            (Reference::Vit(t), _) => t.block_at(l, x, img.gh, img.gw, Rounding::F32),
        }
    }
}

fn values(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect()
}

/// Pictures of `t`, each with what it is: of random patches, in the shapes the tower reads (whole blocks one way longer than the other, tiles, slices, crops,
/// a page by each route and by the router's).
fn pictures(t: &Small, seed: u64) -> Vec<(String, Image)> {
    let mut dice = Dice(seed);
    let (dim, merge, newline) = match t {
        Small::Stages(t) => (t.patches.dim(), t.patches.merge, matches!(t.projector, TowerOut::Merger(_))),
        Small::Vit(v) => (v.patch_dim(), v.merge, false),
    };
    let mut of = |gh: usize, gw: usize, n: usize| Image {
        patches: (0..n * dim).map(|_| (bf16(dice.next()).to_bits() >> 16) as u16).collect(),
        merge,
        newline,
        ..Image::made_up(seed, gh, gw)
    };
    let m = merge;
    let whole = |of: &mut dyn FnMut(usize, usize, usize) -> Image| {
        [(m, m), (2 * m, 3 * m), (5 * m, 2 * m), (8, 8)]
            .into_iter()
            .filter(|(h, w)| h % m == 0 && w % m == 0)
            .map(|(h, w)| (format!("{h} x {w} patches"), of(h, w, h * w)))
            .collect::<Vec<_>>()
    };
    let Small::Stages(t) = t else { return whole(&mut of) };
    let crops = |of: &mut dyn FnMut(usize, usize, usize) -> Image, crops: Vec<(usize, usize)>, cell: usize| {
        let n = crops.iter().map(|c| c.0 * c.1).sum();
        let what = format!("squares of {crops:?} patches");
        let grid = (1, crops.len() - 1);
        (what, Image { slices: Some(SliceGrid { crops, grid, text: Vec::new(), numbered: None, cell, lined: false }), ..of(n, 1, n) })
    };
    // (an overview alone, of the tables' side; and two crops and a larger overview, laid out as lines)
    if t.views.is_some() {
        let lined = |(what, img): (String, Image), grid| {
            let slices = img.slices.map(|g| SliceGrid { lined: true, grid, ..g });
            (format!("{what} as lines"), Image { slices, ..img })
        };
        let c = kinds::DeepStem::CELL;
        return vec![
            lined(crops(&mut of, vec![(2 * c, 2 * c)], c), (0, 0)),
            lined(crops(&mut of, vec![(c, c), (c, c), (4 * c, 4 * c)], c), (1, 2)),
            lined(crops(&mut of, vec![(2 * c, 2 * c), (2 * c, 2 * c), (3 * c, 3 * c)], c), (2, 1)),
        ];
    }
    if let Some(s) = &t.slices {
        let c = s.cell(t.patches.patch);
        return vec![crops(&mut of, vec![(2 * c, c)], c), crops(&mut of, vec![(c, 2 * c), (3 * c, 2 * c), (2 * c, 2 * c)], c)];
    }
    if t.crops.is_some() {
        return vec![crops(&mut of, vec![(2 * m, 2 * m)], m), crops(&mut of, vec![(2 * m, 2 * m), (2 * m, 2 * m), (4 * m, 4 * m)], m)];
    }
    let PatchEmbed::BiasPositions { side } = t.embed else { return whole(&mut of) };
    match &t.projector {
        TowerOut::Windows(w) => {
            let per = side / w.window * w.queries;
            let grid = |rows: usize, cols: usize, keep: [usize; 4]| TileGrid { rows, cols, per, keep };
            let mut tiles = |g: TileGrid| {
                let n = 1 + g.rows * g.cols;
                (format!("{n} tiles of {side} x {side} patches"), Image { tiles: Some(g), ..of(n * side, side, n * side * side) })
            };
            vec![tiles(grid(1, 1, [0, per, 0, per])), tiles(grid(1, 2, [0, per, 1, 2 * per - 1]))]
        }
        TowerOut::Routes(g) => {
            let mut page = |rows: usize, cols: usize, fine: Option<bool>| {
                let p = Page::of_tiles(rows, cols, side / g.block, g.fine.map(|b| side / b), g.router.is_some());
                if let Some(f) = fine {
                    p.decide(f).expect("a route the tower has");
                }
                let n = p.tiles();
                let by = fine.map_or("the router's route", |f| if f { "the fine route" } else { "the coarse route" });
                (format!("a page of {n} tiles by {by}"), Image { page: Some(p), ..of(n * side, side, n * side * side) })
            };
            let mut all = vec![page(1, 1, Some(false)), page(1, 2, Some(false))];
            if g.fine.is_some() {
                all.push(page(1, 2, Some(true)));
            }
            if g.router.is_some() {
                all.push(page(2, 1, None));
            }
            all
        }
        _ => whole(&mut of),
    }
}

/// The tower `t` on `gpu` held to its reference on each of its pictures; the largest distances of a stage, and of the whole. An error says which stage of which
/// picture is past its bound, with its words first `off by`.
fn held(gpu: &Gpu, t: &Small, roles: &VisionRoles) -> Result<(f32, f32)> {
    let (mut on, reference, drawn) = made(gpu, t, roles)?;
    let (mut stage_off, mut whole_off) = (0f32, 0f32);
    let past = |what: &str, stage: &str, off: f32, most: f32| Err(Error(format!("off by {off:.2e}, past {most:.0e}: {what}: {stage}")));
    for (what, img) in pictures(t, 0x5eed_0001) {
        let mut seen: Vec<(usize, Vec<f32>)> = Vec::new();
        // (a stage of a picture read a square at a time: the squares' rows one after another)
        let mut look = |i: usize, x: Vec<f32>| match seen.iter_mut().find(|s| s.0 == i) {
            Some(s) => s.1.extend(x),
            None => seen.push((i, x)),
        };
        let rows = on.run_seen(gpu, &img, Some(&mut look)).map_err(|e| e.context(&what))?;
        let stem: Vec<(usize, Vec<f32>)>;
        (stem, seen) = seen.into_iter().partition(|s| s.0 >= STEM);
        // (a set tapped after an earlier layer is shown before the main one)
        seen.sort_by_key(|s| s.0);
        // (and in the room a plan keeps for its patches)
        let (took, patches) = (on.most.swap(0, std::sync::atomic::Ordering::Relaxed), img.patches.len() / t.dim());
        let room = t.room(patches);
        if took == 0 || took > room {
            return Err(Error(format!("{what}: {took} bytes of rows for {patches} patches, where a plan keeps {room}")));
        }
        let want = reference.run(&img).map_err(|e| e.context(&what))?;
        let n = want.stages.len();
        for (k, (i, x)) in stem.iter().enumerate() {
            assert_eq!(*i, STEM + k, "{what}: the stages in turn");
            let px = values(&img.patches);
            let off = far(x, &reference.before(k, if k == 0 { &px } else { &stem[k - 1].1 }, &img)?);
            if off > STAGE || off.is_nan() {
                return past(&what, &format!("stage {k} of the tower before the layers"), off, STAGE);
            }
            stage_off = stage_off.max(off);
        }
        assert_eq!(stem.len(), reference.stages_before(), "{what}: the stages of the tower before the layers");
        for (l, (i, x)) in seen.iter().take(n).enumerate() {
            assert_eq!(*i, l, "{what}: the stages in turn");
            let of = if l == 0 { want.stages[0].clone() } else { reference.layer(l - 1, &seen[l - 1].1, &img)? };
            let off = far(x, &of);
            if off > STAGE || off.is_nan() {
                return past(&what, &if l == 0 { "the patch stage".into() } else { format!("layer {}", l - 1) }, off, STAGE);
            }
            stage_off = stage_off.max(off);
        }
        // (the sets of the route the picture took, one after another; a merger's rows with their lines' ends, tiles' before they are packed)
        let sets = on.sets();
        let route = usize::from(img.page.as_ref().is_some_and(|p| p.is_fine()));
        let open = seen.len() - n > sets;
        let from = n + if open { route * sets } else { 0 };
        let mine: Vec<Vec<f32>> = seen[from..from + sets].iter().map(|s| s.1.clone()).collect();
        let wide = mine[0].len();
        let newline: Vec<f32> = match roles.tensor(None, "newline") {
            Ok(name) => drawn[name].clone(),
            Err(_) => Vec::new(),
        };
        let closing = roles.tensor(None, "closing").map_or(Vec::new(), |name| drawn[name].clone());
        let lined = |s: &Vec<f32>| if img.newline { tower::with_newlines(s, &newline, img.gw / img.merge) } else { s.clone() };
        let all: Vec<f32> = mine.iter().flat_map(lined).collect();
        let off = far(&all, &want.out);
        if off > WHOLE || off.is_nan() {
            return past(&what, "the rows for the text", off, WHOLE);
        }
        whole_off = whole_off.max(off);
        // (as the text reads them: bf16, a tile's kept rows in its picture's)
        let bits = |v: &[f32]| v.iter().map(|&x| (bf16(x).to_bits() >> 16) as u16).collect::<Vec<u16>>();
        let packed: Vec<f32> = match (&img.tiles, img.slices.as_ref().filter(|g| g.lined)) {
            (None, Some(g)) => values(&g.lay(&bits(&want.out), &bits(&newline), &bits(&closing))?),
            (None, None) => want.out.clone(),
            (Some(g), _) => {
                let mut out = Vec::new();
                for s in want.out.chunks(wide) {
                    out.extend(values(&g.pack(&bits(s), newline.len(), &bits(&newline))?));
                }
                out
            }
        };
        let off = far(&values(&rows), &packed);
        if off > ROUNDED || off.is_nan() {
            return past(&what, "the rows for the text as the text reads them", off, ROUNDED);
        }
        // (the same picture some patches at a time: the squares of a picture read as squares go in several goes, and the rows are the same bits)
        on.at_once = 1;
        assert_eq!(on.run(gpu, &img).map_err(|e| e.context(&what))?, rows, "{what}: read in several goes");
        on.at_once = super::towers::AT_ONCE;
    }
    Ok((stage_off, whole_off))
}

/// Every small tower whose parts the backend runs, stage by stage and whole; each part of `RUNS` held at least once.
#[test]
fn every_small_tower_gives_the_references_rows() {
    let gpu = Gpu::open().unwrap();
    let mut with = BTreeMap::<&str, (usize, f32)>::new();
    let (mut ran, mut failed) = (0, Vec::new());
    for (name, t, roles) in small().into_iter().filter(|(_, t, _)| runs(&t.parts()).is_ok()) {
        ran += 1;
        match held(&gpu, &t, &roles) {
            Ok((stage, whole)) => {
                println!("PICTURE {name}: a stage within {stage:.1e}, the rows for the text within {whole:.1e}");
                for p in t.parts() {
                    let w = with.entry(p).or_default();
                    *w = (w.0 + 1, w.1.max(whole));
                }
            }
            Err(e) => failed.push(format!("FAIL {name}: {}", e.msg)),
        }
    }
    for p in RUNS {
        let (n, off) = with.get(p).copied().unwrap_or_default();
        println!("PART {p}: {n} small towers, the largest distance {off:.1e}");
    }
    assert!(failed.is_empty(), "{} of {ran} towers:\n{}", failed.len(), failed.join("\n"));
    let none: Vec<_> = RUNS.iter().filter(|p| !with.contains_key(*p)).collect();
    assert!(none.is_empty() && ran > 0, "held in no small tower: {none:?}");
}

/// Wrong kernels, each with a part it is asked for by: the check of the small towers that have the part stops, at what it judges, and passes with the kernels as
/// they are.
#[test]
fn a_wrong_kernel_of_a_picture_is_seen() {
    let plants = [
        ("rows by a page's route", "a block's rows by the first one's", "k = p.woven != 0 ? i % p.each : i / p.wide", "k = p.woven != 0 ? i % p.each : 0"),
        ("rows through an adapter", "channels woven as rows are set", "c = p.woven != 0 ? i / p.each : i % p.wide", "c = i % p.wide"),
        ("rows through two convolutions", "past the edge the first row", "from == NO_ROW ? 0.0f : x[", "from == NO_ROW ? x[c] : x["),
        (
            "a table of places resized with a first row",
            "a table's rows with no weight",
            "* p.wide + c] * w[at];\n    }\n    device",
            "* p.wide + c];\n    }\n    device",
        ),
        ("attention turned by the column and the row", "turned the other way", "y[a] = u * co - v * si;", "y[a] = u * co + v * si;"),
        ("plain attention", "a tail of keys weighed by the start's", "acc[d / 32] * keep + a", "acc[d / 32] + a"),
        ("attention over windows", "every window's keys the first's", "uint first = span[2 * g.y]", "uint first = 0"),
        ("attention of fewer keys than queries", "a key head for each query head", "kh = g.x / (p.heads / p.kv)", "kh = min(g.x, p.kv - 1)"),
        ("a gated convolution over the picture", "one channel's taps for all", "taps[(ulong)c * p.each + j]", "taps[j]"),
        ("a tower's routed experts", "an expert's rows without its weight", "+= w[g.y] * x[", "+= x["),
        ("a tower before the tower", "a key's distance across by the one down", "beside[p.side + i % p.side]", "beside[i % p.side]"),
        ("a tower before the tower", "a query's place in its square forgotten", "uint own = at_[g.y], rows", "uint own = 0, rows"),
    ];
    let gpu = Gpu::open().unwrap();
    let towers = small();
    let mut seen = 0;
    for (part, what, from, to) in plants {
        assert_eq!(SOURCE.matches(from).count(), 1, "{what}: the words to change");
        let wrong = Gpu::built_from(gpu.registers, &SOURCE.replace(from, to)).unwrap();
        let of: Vec<_> = towers.iter().filter(|(_, t, _)| t.parts().contains(&part) && runs(&t.parts()).is_ok()).collect();
        assert!(!of.is_empty(), "{part}: no small tower has it");
        let mut why = None;
        for (name, t, roles) in of {
            held(&gpu, t, roles).unwrap_or_else(|e| panic!("{name}, with the kernels as they are: {}", e.msg));
            why = why.or(held(&wrong, t, roles).err().map(|e| format!("{name}: {}", e.msg)));
        }
        let why = why.unwrap_or_else(|| panic!("{what}: a wrong kernel was not seen"));
        assert!(why.contains("off by "), "{what}: the check stopped, and not at what it judges: {why}");
        println!("PLANT {what} | {why}");
        seen += 1;
    }
    assert_eq!(seen, plants.len(), "every planted fault");
}
