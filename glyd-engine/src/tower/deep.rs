//! Unlimited OCR's two towers in a row on the GPU (`kinds::DeepStem`, `kinds::Beside`; the CPU reference: src/runtime/reference/tower/deep.rs): the squares
//! of an image (`kinds::Views`) through the first tower's patch stage, its layers over windows or the whole square with learned rows of relative places, its
//! neck, whose rows the second tower's plain layers read as their patches (`Flat`, a square a tile); then both towers' rows side by side through one product.
//! The squares are run a size at a time, at most `PATCHES` patches at once. Every product with a bias here is rounded once, after its bias.

use super::tiled::{code, grid_of, ints, Flat, Seen};
use super::{lower_plain, weight_elems, wide, Stages, Step, MAX_HEAD, STEP};
use crate::dev::{copy_h2d_async, Buf, Dev};
use crate::ffi::{err, Result};
use crate::kern::Kern;
use crate::launch;
use crate::runtime::describe::VisionRoles;
use crate::runtime::kinds::{conv_taps_by, Act, DeepStem, TowerDesc, TowerMixer, TowerOut, Views};
use crate::runtime::reference::tower::{bf16_value, line_table, square_table};
use crate::vision::Image;

/// The most patches the first tower holds on the GPU at once: an overview's of 64 x 64, or of two crops of 40 x 40.
const PATCHES: usize = 4096;
/// The widest square of patches or window a layer attends over (kernels/tower.cu TW_REL).
const SIDE: usize = 64;

/// The tensors of a layer of the first tower: each product's weight and its bias, its norms', its learned rows of relative places.
#[derive(Clone, Debug, PartialEq)]
pub struct DeepNames {
    pub norm_in: [String; 2],
    pub qkv: [String; 2],
    pub o: [String; 2],
    pub rel: [String; 2],
    pub norm_ffn: [String; 2],
    pub up: [String; 2],
    pub down: [String; 2],
}

/// Whether this engine's kernels run the tower `t` whose patch stage is `d`: the squares of `views` whole blocks of the stem's, no larger than the attention
/// takes; heads of up to 80 channels; every product's widths multiples of 128.
pub(super) fn takes(t: &TowerDesc, d: &DeepStem) -> Result<()> {
    let (Some(v), TowerOut::Beside(p)) = (&t.views, &t.projector) else {
        return err("a vision tower after a tower of its own that reads no squares, or whose rows go into the text by another way than beside its rows: not this engine's");
    };
    let c = &t.patches;
    let sides = [v.whole, v.side].map(|s| s / c.patch.max(1));
    let square = |s: usize| s * c.patch == v.whole || s * c.patch == v.side;
    if c.patch == 0 || !sides.iter().all(|&s| s > 0 && s <= SIDE && s % DeepStem::CELL == 0 && square(s)) || c.channels != 3 || c.frames != 1 || c.merge != 1 {
        return err(format!("a vision tower of squares of {} and {} pixels over patches of {c:?}: not this engine's", v.whole, v.side));
    }
    let hd = d.hidden.checked_div(d.heads).unwrap_or(0);
    if d.layers == 0 || d.every == 0 || d.window == 0 || d.window > SIDE || hd == 0 || hd * d.heads != d.hidden || hd > MAX_HEAD || d.side == 0 || d.table == 0
    {
        return err(format!("{d:?}: not this engine's"));
    }
    let h = t.hidden;
    for (l, layer) in t.layers.iter().enumerate() {
        let TowerMixer::Plain { heads, act } = layer.mixer else {
            return err(format!("a vision tower after a tower of its own whose layer {l} is {:?}: not this engine's", layer.mixer));
        };
        let hd = h.checked_div(heads).unwrap_or(0);
        if hd == 0 || heads * hd != h || hd > MAX_HEAD || hd % 8 != 0 || !matches!(act, Act::GeluTanh | Act::Gelu | Act::QuickGelu) || layer.inter == 0 {
            return err(format!("a vision tower whose layer {l} has {heads} heads over {h} and an MLP of {act:?}: not this engine's"));
        }
    }
    let widths = [h, d.hidden, d.inter, d.neck, d.mid, c.dim(), p.out];
    if widths.iter().any(|&x| x == 0 || x % STEP != 0) {
        return err(format!("a vision tower with products {widths:?} wide: the engine's products take multiples of {STEP}"));
    }
    Ok(())
}

/// The steps of the two towers whose tensors `roles` names.
pub(super) fn lower(t: &TowerDesc, roles: &VisionRoles, d: &DeepStem) -> Result<Vec<Step>> {
    let own = |r: &str| roles.tensor(None, r).map(str::to_string);
    let pair = |r: &str| -> Result<[String; 2]> { Ok([own(r)?, own(&format!("{r}_bias"))?]) };
    let mut steps = vec![Step::DeepEmbed { patch: pair("patch")?, pos: own("pos")? }];
    for i in 0..d.layers {
        let of = |r: &str| pair(&format!("stem.{i}.{r}"));
        steps.push(Step::DeepLayer {
            i,
            names: Box::new(DeepNames {
                norm_in: of("norm_in")?,
                qkv: of("qkv")?,
                o: of("o")?,
                rel: [own(&format!("stem.{i}.rel_h"))?, own(&format!("stem.{i}.rel_w"))?],
                norm_ffn: of("norm_ffn")?,
                up: of("up")?,
                down: of("down")?,
            }),
        });
    }
    steps.push(Step::DeepNeck {
        neck: own("neck")?,
        norm: pair("neck_norm")?,
        mix: own("neck_mix")?,
        mix_norm: pair("neck_mix_norm")?,
        half: own("half")?,
        quarter: own("quarter")?,
    });
    steps.push(Step::DeepClass { class: own("class")?, pos: own("class_pos")?, norm: pair("embed_norm")? });
    for l in 0..t.layers.len() {
        lower_plain(t, roles, l, &mut steps)?;
    }
    steps.push(Step::ProjectBeside { down: pair("proj_down")?, newline: own("newline")?, closing: own("closing")? });
    Ok(steps)
}

/// The most patches of the squares of `v` run at once, and the most rows a layer of the first tower makes of them (its windows' rows past the edges too).
fn at_once(t: &TowerDesc, d: &DeepStem, v: &Views) -> (usize, usize) {
    let of = |side: usize| {
        let g = side / t.patches.patch.max(1);
        let k = (PATCHES / (g * g).max(1)).max(1);
        (k * g * g, k * (g.div_ceil(d.window) * d.window).max(g).pow(2))
    };
    let (a, b) = (of(v.whole), of(v.side));
    (a.0.max(b.0), a.1.max(b.1))
}

/// Elements of the weights' buffer the first tower's steps and the last product take (`weight_elems`'s part), a step's tensors at once.
pub(super) fn deep_weights(t: &TowerDesc, d: &DeepStem) -> usize {
    let (h, w) = (d.hidden, t.hidden);
    let most = t.views.map_or(d.side, |v| (v.whole.max(v.side) / t.patches.patch.max(1)).max(d.side));
    let embed = h * t.patches.dim() + h + most * most * h;
    let layer = 4 * h * h + 4 * h + 4 * 2 * SIDE.max(d.window) * (h / d.heads.max(1)) + 2 * d.inter * h + d.inter + h + 4 * h;
    let neck = d.neck * h + 4 * d.neck + 9 * d.neck * d.neck + 9 * d.mid * d.neck + 9 * w * d.mid;
    let class = (most * most / 16 + 1) * w + 2 * w;
    embed.max(layer).max(neck).max(class).max(2 * w * t.projector.out() + t.projector.out()) + (8 << 10)
}

/// GPU memory of an image of any count of squares (`Stages::bytes`): the weights, the first tower's rows, products and sums of the most patches run at once, the
/// second tower's of theirs.
pub(super) fn deep_bytes(t: &TowerDesc, d: &DeepStem) -> usize {
    let Some(v) = &t.views else { return 0 };
    let (n, m) = at_once(t, d, v);
    let rows = n / DeepStem::CELL.pow(2) + PATCHES.div_ceil((v.side / t.patches.patch.max(1)).pow(2).max(1));
    let heads = t.layers.iter().filter_map(|l| if let TowerMixer::Plain { heads, .. } = l.mixer { Some(heads) } else { None }).max().unwrap_or(0);
    2 * weight_elems(t)
        + (256 << 10)
        + 2 * Rooms::of(t, d, n, m).all()
        + 4 * (m + 10 * n)
        + rows * (2 * (4 * t.hidden + wide(t) + t.projector.out()) + 4 * t.projector.out() + 16)
        + 3 * heads * rows * MAX_HEAD * 2
        + (1 << 20)
}

/// The bf16 values of the first tower's buffers for `n` patches in windows of `m` rows, each the most any stage writes in it: the rows X; H, a norm's rows,
/// the pixels, the neck's rows or the first convolution's; Z, the windows' rows or a norm's of the neck's; the wide buffer, which a product writes or a
/// convolution's rows are gathered in; the products' sums, in fp32, the last product's among them.
struct Rooms {
    x: usize,
    h: usize,
    z: usize,
    big: usize,
    sums: usize,
}

impl Rooms {
    fn of(t: &TowerDesc, d: &DeepStem, n: usize, m: usize) -> Rooms {
        let (own, small) = (d.hidden, (n * d.neck).max(n.div_ceil(4) * d.mid));
        Rooms {
            x: n * own,
            h: (n * own.max(t.patches.dim())).max(small),
            z: (m * own).max(small),
            big: (3 * own * m).max(d.inter * n).max(9 * d.neck * n).max(9 * d.mid * n.div_ceil(4)),
            sums: 2 * (3 * own * m).max(d.inter * n).max(n.div_ceil(DeepStem::CELL.pow(2)) * t.projector.out()),
        }
    }

    fn all(&self) -> usize {
        self.x + self.h + self.z + self.big + self.sums
    }
}

impl Stages {
    /// The first tower's stages as `run_seen` shows them (`kinds::PatchEmbed::Deep`): `STEM_STAGE + k` the rows after its stage k, as
    /// `RefTower::stem_at` counts them.
    pub const STEM_STAGE: usize = 1 << 17;

    /// An image's squares on the GPU (`run_seen`'s). `seen` is given each stage's rows of every square, a square after a square: the first tower's
    /// (`STEM_STAGE`), those the second's layers read (stage 0) and after each of them. The rows for the text, laid out as lines
    /// (`vision::SliceGrid::lay`).
    pub(super) fn run_deep(&self, dev: &Dev, kern: &Kern, img: &Image, mut seen: Seen) -> Result<Vec<u16>> {
        let t = &self.t;
        let (Some(d), Some(v), Some(cut)) = (t.embed.deep(), t.views, img.slices.as_ref()) else {
            return err("an image that is not of squares, or a tower with no tower before it");
        };
        let (hid, pd, out, own) = (t.hidden, t.patches.dim(), t.projector.out(), d.hidden);
        let squares = &cut.crops;
        let known = |&(a, b): &(usize, usize)| a == b && (a * t.patches.patch == v.whole || a * t.patches.patch == v.side);
        if !squares.iter().all(known) || squares.is_empty() || img.patches.len() != squares.iter().map(|&(a, b)| a * b).sum::<usize>() * pd {
            return err("an image whose patches are not its squares', or not this tower's");
        }
        let (most, padded) = at_once(t, d, &v);
        let s = dev.stream;
        let room = Rooms::of(t, d, most, padded);
        let of = |values: usize| Buf::new(values * 2);
        let (x, h, z, big, sums) = (of(room.x)?, of(room.h)?, of(room.z)?, of(room.big)?, of(room.sums)?);
        let as_bf16 = |t: Vec<f32>| -> Vec<u16> { t.into_iter().map(|x| (bf16_value(x).to_bits() >> 16) as u16).collect() };
        let table = |name: &str, n: usize| -> Result<Vec<f32>> { Ok(self.values(name, n)?.into_iter().map(|x| f32::from_bits((x as u32) << 16)).collect()) };
        let mut shown: std::collections::BTreeMap<usize, Vec<u16>> = Default::default();
        let mut rows = Vec::with_capacity(img.tokens() * out);
        let (mut from, mut at) = (0, 0);
        while from < squares.len() {
            let g = squares[from].0;
            let k = squares[from..].iter().take_while(|q| q.0 == g).count().min((PATCHES / (g * g)).max(1));
            let (n, side) = (k * g * g, g / DeepStem::CELL);
            let patches = &img.patches[at * pd..][..n * pd];
            let cells = side * side;
            // (the rows of the windows over each square, -1 past its edges, and the row of them each patch is)
            let windows = d.windows(g);
            let area = windows.len();
            let picks: Vec<i32> = (0..k * area).map(|i| windows[i % area].map_or(-1, |p| (i / area * g * g + p) as i32)).collect();
            let mut place = vec![0i32; n];
            picks.iter().enumerate().filter(|(_, &p)| p >= 0).for_each(|(i, &p)| place[p as usize] = i as i32);
            let (picks_b, place_b) = (ints(&picks)?, ints(&place)?);
            let spots = ints(&(0..n).map(|i| (i % (g * g)) as i32).collect::<Vec<_>>())?;
            // (a convolution's nine rows a place, of every square)
            let taps = |g: usize, by: usize| -> Result<Buf> {
                let one = conv_taps_by(g, g, by);
                ints(&(0..k).flat_map(|q| one.iter().flatten().map(move |t| t.map_or(-1, |(r, c)| (q * g * g + r * g + c) as i32))).collect::<Vec<_>>())
            };
            let (near, half, quarter) = (taps(g, 1)?, taps(g, 2)?, taps(g / 2, 2)?);
            let flat = Flat::new(self, dev, kern, k, cells + 1)?;
            // (the first tower's rows, then the class's; each row the layers read: a square's class, then its rows; each patch's row after them)
            let first = Buf::new((k * cells + 1) * hid * 2)?;
            let (mut reads, mut spot) = (Vec::with_capacity(k * (cells + 1)), Vec::with_capacity(k * (cells + 1)));
            for q in 0..k {
                reads.push((k * cells) as i32);
                reads.extend((0..cells).map(|c| (q * cells + c) as i32));
                spot.extend(0..=cells as i32);
            }
            let last: Vec<i32> = (0..k * cells).map(|i| (i / cells * (cells + 1) + 1 + i % cells) as i32).collect();
            let (reads_b, spot_b, last_b) = (ints(&reads)?, ints(&spot)?, ints(&last)?);
            let outp = Buf::new(k * cells * out * 2)?;
            let mut show = |stage: usize, buf: &Buf, r: usize, c: usize, flat: &Flat| -> Result<()> {
                if seen.is_some() {
                    shown.entry(stage).or_default().extend(flat.read(buf, r, c)?);
                }
                Ok(())
            };
            // SAFETY: the buffers above and `Flat`'s, of the sizes the kernels and products read and write for the squares run now: X and H [n, own] (H the
            // pixels before them), Z the windows' rows or a convolution's [n, neck], the wide buffer, the sums (`Rooms`); a step's tensors within the
            // weights' buffer (`Flat::room`), each of the size `open` checked; the tables' values copied before they are dropped (synchronized below).
            unsafe {
                // to = the rows' product with its bias rounded once, then `act`; with `plus`, plus += that
                let lin = |flat: &Flat, from: u64, w: &[String; 2], to: u64, rows: usize, cols: usize, inp: usize, act: i32, plus: u64| -> Result<()> {
                    let (a, b) = (flat.put(&w[0])?, flat.put(&w[1])?);
                    kern.gemm_f32(s, from, a, sums.ptr, rows as i32, cols as i32, inp as i32)?;
                    launch!(self.k.bias32, grid_of(rows * cols), [256, 1, 1], s; sums.ptr, b, to, plus, cols as i32, act, (rows * cols) as i64)
                };
                let send = |flat: &Flat, v: &[u16]| -> Result<u64> {
                    let to = flat.room(v.len())?;
                    copy_h2d_async(to, v.as_ptr() as *const _, v.len() * 2, s)?;
                    dev.sync()?;
                    Ok(to)
                };
                for step in &self.steps {
                    flat.begin();
                    match step {
                        Step::DeepEmbed { patch, pos } => {
                            let rows = as_bf16(square_table(&table(pos, d.side * d.side * own)?, d.side, g, own));
                            let (w, b, places) = (flat.put(&patch[0])?, flat.put(&patch[1])?, send(&flat, &rows)?);
                            copy_h2d_async(h.ptr, patches.as_ptr() as *const _, patches.len() * 2, s)?;
                            kern.gemm_f32(s, h.ptr, w, sums.ptr, n as i32, own as i32, pd as i32)?;
                            launch!(self.k.embed32, [n as u32, 1, 1], [256, 1, 1], s; sums.ptr, b, places, spots.ptr, x.ptr, own as i32)?;
                            show(Self::STEM_STAGE, &x, n, own, &flat)?;
                        }
                        Step::DeepLayer { i, names } => {
                            let (whole, hd) = (d.whole(*i), own / d.heads);
                            let wide = if whole { g } else { d.window };
                            flat.ln(x.ptr, h.ptr, &names.norm_in, n, own, d.eps)?;
                            // (the windows' rows, zeros past the square's edges)
                            let (read, count) = if whole { (h.ptr, n) } else { (z.ptr, picks.len()) };
                            if !whole {
                                launch!(self.k.pick, [count as u32, 1, 1], [256, 1, 1], s; h.ptr, picks_b.ptr, 1i32, 0u64, 0u64, z.ptr, own as i32)?;
                            }
                            lin(&flat, read, &names.qkv, big.ptr, count, 3 * own, own, 0, 0)?;
                            let span = 2 * if whole { d.side } else { d.window } - 1;
                            let near = |name: &str| -> Result<u64> { send(&flat, &as_bf16(line_table(&table(name, span * hd)?, 2 * wide - 1, hd))) };
                            let (down, across) = (near(&names.rel[0])?, near(&names.rel[1])?);
                            let (at, scale) = (if whole { 0 } else { place_b.ptr }, 1.0 / (hd as f32).sqrt());
                            launch!(self.k.rel, [n as u32, d.heads as u32, 1], [256, 1, 1], s; big.ptr, at, down, across, h.ptr, wide as i32, hd as i32, scale, i32::from(!whole))?;
                            lin(&flat, h.ptr, &names.o, 0, n, own, own, 0, x.ptr)?;
                            flat.begin();
                            flat.ln(x.ptr, h.ptr, &names.norm_ffn, n, own, d.eps)?;
                            lin(&flat, h.ptr, &names.up, big.ptr, n, d.inter, own, code(Act::Gelu), 0)?;
                            lin(&flat, big.ptr, &names.down, 0, n, own, d.inter, 0, x.ptr)?;
                            show(Self::STEM_STAGE + i + 1, &x, n, own, &flat)?;
                        }
                        Step::DeepNeck { neck, norm, mix, mix_norm, half: by_two, quarter: by_four } => {
                            // to = the convolution `w` of the rows `from` ([., inp]) into `cols` channels at its `m` places
                            let conv = |from: u64, taps: &Buf, w: &str, to: u64, m: usize, cols: usize, inp: usize| -> Result<()> {
                                launch!(self.k.nine, [m as u32, 1, 1], [256, 1, 1], s; from, taps.ptr, big.ptr, inp as i32)?;
                                kern.gemm_fill(s, big.ptr, flat.put(w)?, to, m as i32, cols as i32, 9 * inp as i32)
                            };
                            kern.gemm_fill(s, x.ptr, flat.put(neck)?, h.ptr, n as i32, d.neck as i32, own as i32)?;
                            flat.ln(h.ptr, z.ptr, norm, n, d.neck, d.eps)?;
                            conv(z.ptr, &near, mix, h.ptr, n, d.neck, d.neck)?;
                            flat.ln(h.ptr, z.ptr, mix_norm, n, d.neck, d.eps)?;
                            conv(z.ptr, &half, by_two, h.ptr, n / 4, d.mid, d.neck)?;
                            conv(h.ptr, &quarter, by_four, first.ptr, n / 16, hid, d.mid)?;
                            show(Self::STEM_STAGE + d.layers + 1, &first, n / 16, hid, &flat)?;
                        }
                        Step::DeepClass { class, pos, norm } => {
                            flat.copy(class, first.ptr + (k * cells * hid * 2) as u64)?;
                            let all = table(pos, (d.table * d.table + 1) * hid)?;
                            let mut rows = all[..hid].to_vec();
                            rows.extend(square_table(&all[hid..], d.table, side, hid));
                            let places = send(&flat, &as_bf16(rows))?;
                            let m = flat.n();
                            launch!(self.k.pick, [m as u32, 1, 1], [256, 1, 1], s; first.ptr, reads_b.ptr, 1i32, places, spot_b.ptr, flat.h.ptr, hid as i32)?;
                            flat.ln(flat.h.ptr, flat.x.ptr, norm, m, hid, d.pre_eps)?;
                            show(0, &flat.x, m, hid, &flat)?;
                        }
                        Step::Seen { after } => show(*after, &flat.x, flat.n(), hid, &flat)?,
                        Step::ProjectBeside { down, .. } => {
                            let m = k * cells;
                            launch!(self.k.beside, [m as u32, 1, 1], [256, 1, 1], s; flat.x.ptr, last_b.ptr, first.ptr, flat.big.ptr, hid as i32)?;
                            lin(&flat, flat.big.ptr, down, outp.ptr, m, out, 2 * hid, 0, 0)?;
                            rows.extend(flat.read(&outp, m, out)?);
                        }
                        other => {
                            if !flat.step(other, &[])? {
                                return err(format!("a tower after a tower of its own has no step {other:?}"));
                            }
                        }
                    }
                }
            }
            dev.sync()?;
            from += k;
            at += n;
        }
        if let Some(f) = seen.as_mut() {
            for (stage, rows) in shown {
                f(stage, rows)?;
            }
        }
        let Some(Step::ProjectBeside { newline, closing, .. }) = self.steps.last() else { return err("the tower has no last product") };
        cut.lay(&rows, &self.values(newline, out)?, &self.values(closing, out)?)
    }
}
