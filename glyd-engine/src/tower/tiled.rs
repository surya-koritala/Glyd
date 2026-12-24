//! The towers of plain layers over tiles of one size, on the GPU: what they run alike (`Flat`: the patch stage with its places and the plain layers, every
//! tile's patches at once and the attention a tile at a time), and a page of tiles whose way into the text is `kinds::Routes` (Granite Docling's:
//! `Stages::run_page`), its tiles run `TILES` at a time.

use super::{lower_plain, weight_elems, wide, Stages, Step, ATTN_SMEM, MAX_HEAD, STEP};
use crate::dev::{copy_h2d_async, memset_async, Buf, Dev};
use crate::ffi::{err, Error, Result};
use crate::kern::{Kern, Rows};
use crate::launch;
use crate::runtime::describe::VisionRoles;
use crate::runtime::kinds::{sincos_rows, Act, PatchEmbed, Rounding, Routes, TowerDesc, TowerMixer};
use crate::runtime::reference::tower::{bf16_value, RouterWeights};
use crate::vision::Image;

/// The most tiles of a page the tower holds on the GPU at once.
pub const TILES: usize = 16;

/// A check's look at the tower's rows as a step leaves them: the stage, its rows.
pub(super) type Seen<'a> = Option<&'a mut dyn FnMut(usize, Vec<u16>) -> Result<()>>;

/// The buffers and steps of a tower of plain layers over tiles: X, H and the wide buffer of every patch, a tile's heads, the weights of a step.
pub(super) struct Flat<'a> {
    st: &'a Stages,
    dev: &'a Dev,
    kern: &'a Kern,
    /// The patches of a tile, and the tiles run now (at most as many as the buffers were made for).
    tile: usize,
    pub(super) tiles: usize,
    wb: Buf,
    cur: std::cell::Cell<usize>,
    pub(super) x: Buf,
    pub(super) h: Buf,
    pub(super) big: Buf,
    qkv: [Buf; 3],
    /// Each patch's place in its tile (the learned row it takes), and no rotary: every angle 0.
    idx: Buf,
    pos: Buf,
    rot: Buf,
}

/// `v` on the GPU.
pub(super) fn ints(v: &[i32]) -> Result<Buf> {
    let b = Buf::new(v.len().max(1) * 4)?;
    b.write(0, v)?;
    Ok(b)
}

/// The blocks of a launch over `total` values.
pub(super) fn grid_of(total: usize) -> [u32; 3] {
    [(total as u64).div_ceil(256).min(8192) as u32, 1, 1]
}

/// The activation as vis_bias takes it.
pub(super) fn code(a: Act) -> i32 {
    match a {
        Act::GeluTanh => 1,
        Act::QuickGelu => 4,
        _ => 2,
    }
}

impl<'a> Flat<'a> {
    pub(super) fn new(st: &'a Stages, dev: &'a Dev, kern: &'a Kern, tiles: usize, tile: usize) -> Result<Flat<'a>> {
        let (t, n) = (&st.t, tiles * tile);
        let heads = t.layers.iter().filter_map(|l| if let TowerMixer::Plain { heads, .. } = l.mixer { Some(heads) } else { None }).max().unwrap_or(1);
        let head = || Buf::new(heads * tile * MAX_HEAD * 2);
        let idx: Vec<i32> = (0..n).map(|i| (i % tile) as i32).collect();
        let rot: Vec<f32> = (0..MAX_HEAD / 4).flat_map(|_| [1.0f32, 0.0]).collect();
        let rot_b = Buf::new(rot.len() * 4)?;
        rot_b.write(0, &rot)?;
        Ok(Flat {
            st,
            dev,
            kern,
            tile,
            tiles,
            wb: Buf::new(2 * weight_elems(t) + (256 << 10))?,
            cur: std::cell::Cell::new(0),
            x: Buf::new(n * t.hidden * 2)?,
            // (the patches' pixels too, before the patch stage)
            h: Buf::new(n * t.hidden.max(t.patches.dim()) * 2)?,
            big: Buf::new(n * wide(t) * 2)?,
            qkv: [head()?, head()?, head()?],
            idx: ints(&idx)?,
            pos: ints(&vec![0i32; 2 * tile])?,
            rot: rot_b,
        })
    }

    /// The patches run now.
    pub(super) fn n(&self) -> usize {
        self.tiles * self.tile
    }

    /// The next step: its tensors from the weights' buffer's start.
    pub(super) fn begin(&self) {
        self.cur.set(0);
    }

    /// The next place in the weights' buffer, of `elems` values.
    pub(super) fn room(&self, elems: usize) -> Result<u64> {
        let p = self.cur.get();
        if p + elems * 2 > self.wb.bytes {
            return err("the vision weights' buffer is too small");
        }
        self.cur.set((p + elems * 2).next_multiple_of(256));
        Ok(self.wb.ptr + p as u64)
    }

    fn bytes(&self, name: &str) -> Result<usize> {
        Ok(self.st.src.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?.2)
    }

    /// The tensor `name` copied to `to`, a place `room` gave of at least its size: its bytes.
    pub(super) fn copy(&self, name: &str, to: u64) -> Result<usize> {
        let (map, off, bytes) = self.st.src.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?;
        // SAFETY: the mapped tensor's bytes (within its file, checked at `open`) into the weights' buffer at a place `room` gave of at least its size (each
        // caller's); the copy has read them when it returns.
        unsafe { copy_h2d_async(to, (map.ptr as *const u8).add(*off) as *const _, *bytes, self.dev.stream)? };
        Ok(*bytes)
    }

    /// The tensor `name` copied into the next place.
    pub(super) fn put(&self, name: &str) -> Result<u64> {
        let to = self.room(self.bytes(name)? / 2)?;
        self.copy(name, to)?;
        Ok(to)
    }

    /// Tensors one after another with nothing between: a matrix stacked by rows, or its biases.
    pub(super) fn stack(&self, names: &[String]) -> Result<u64> {
        let total = names.iter().map(|x| self.bytes(x)).sum::<Result<usize>>()?;
        let to = self.room(total / 2)?;
        let mut at = 0;
        for nm in names {
            at += self.copy(nm, to + at as u64)?;
        }
        Ok(to)
    }

    /// `rows` rows of `cols` at `at`, once the work queued so far is done.
    pub(super) fn read(&self, at: &Buf, rows: usize, cols: usize) -> Result<Vec<u16>> {
        let mut r = vec![0u16; rows * cols];
        self.dev.sync()?;
        at.read(0, &mut r)?;
        Ok(r)
    }

    /// to = LayerNorm(from) by `norm` (its weight and its bias), `rows` rows of `cols`.
    ///
    /// # Safety
    /// `from` and `to` hold the rows.
    pub(super) unsafe fn ln(&self, from: u64, to: u64, norm: &[String; 2], rows: usize, cols: usize, eps: f32) -> Result<()> {
        let (s, a, b) = (self.dev.stream, self.put(&norm[0])?, self.put(&norm[1])?);
        self.st.k.rows.run(s, &Rows::layer_norm((from, cols as i32), (a, b), (to, cols as i32), rows as u32, cols as i32, eps))
    }

    /// to = from W^T + its bias, `rows` rows of `inp` values into `cols`, then `act` (`code`'s; 0: none); with `plus`, plus += that and `to` is left.
    ///
    /// # Safety
    /// `from`, `to` and `plus` hold the rows, `weight` and `bias` the product's tensors.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn lin(&self, from: u64, weight: u64, bias: u64, to: u64, rows: usize, cols: usize, inp: usize, act: i32, plus: u64) -> Result<()> {
        let s = self.dev.stream;
        self.kern.gemm_fill(s, from, weight, to, rows as i32, cols as i32, inp as i32)?;
        launch!(self.st.k.bias, grid_of(rows * cols), [256, 1, 1], s; to, bias, plus, cols as i32, act, (rows * cols) as i64)
    }

    /// The step where it is one every tower of plain layers has: the patch stage of `patches`, a LayerNorm of X into H, a plain layer's attention or MLP. False:
    /// another, not run.
    ///
    /// # Safety
    /// `patches` holds the pixels of the patches run now.
    pub(super) unsafe fn step(&self, step: &Step, patches: &[u16]) -> Result<bool> {
        let (s, k, n, tile) = (self.dev.stream, &self.st.k, self.n(), self.tile);
        let (hid, pd) = (self.st.t.hidden, self.st.t.patches.dim());
        let (x, h, big) = (self.x.ptr, self.h.ptr, self.big.ptr);
        match step {
            Step::EmbedPos { patch, bias, pos, .. } => {
                if patches.len() != n * pd {
                    return err(format!("{} values of patches of {pd} for {n} patches", patches.len()));
                }
                let (pw, pb, table) = (self.put(patch)?, self.put(bias)?, self.put(pos)?);
                // (the product's f32 sums in the wide buffer, which holds three rows of bf16 a patch at the least; the product and its bias rounded once, as
                // the release's convolution is, then the learned row added)
                copy_h2d_async(h, patches.as_ptr() as *const _, patches.len() * 2, s)?;
                self.kern.gemm_f32(s, h, pw, big, n as i32, hid as i32, pd as i32)?;
                launch!(k.embed32, [n as u32, 1, 1], [256, 1, 1], s; big, pb, table, self.idx.ptr, x, hid as i32)?;
            }
            Step::Ln { norm, eps } => self.ln(x, h, norm, n, hid, *eps)?,
            Step::PlainAttention { qkv: names, biases, o, heads } => {
                let hd = hid / heads;
                let (qw, qbias, ow, ob) = (self.stack(names)?, self.stack(biases)?, self.put(&o[0])?, self.put(&o[1])?);
                self.lin(h, qw, qbias, big, n, 3 * hid, hid, 0, 0)?;
                let sl2 = (1.0 / (hd as f32).sqrt()) * std::f32::consts::LOG2_E;
                let q = &self.qkv;
                for tl in 0..self.tiles {
                    let (from, to) = (big + (tl * tile * 3 * hid * 2) as u64, h + (tl * tile * hid * 2) as u64);
                    launch!(k.rope, [tile as u32, 1, 1], [256, 1, 1], s; from, self.pos.ptr, self.rot.ptr, q[0].ptr, q[1].ptr, q[2].ptr, tile as i32, *heads as i32, hd as i32)?;
                    launch!(k.attn, [(tile as u32).div_ceil(64), *heads as u32, 1], [128, 1, 1], smem ATTN_SMEM, s; q[0].ptr, q[1].ptr, q[2].ptr, to, tile as i32, sl2, hd as i32)?;
                }
                self.lin(h, ow, ob, big, n, hid, hid, 0, x)?;
            }
            Step::PlainMlp { up, down, inter, act, .. } => {
                let pad = inter.next_multiple_of(STEP);
                let (uw, ub, dw, db, raw) = (self.room(pad * hid)?, self.room(pad)?, self.room(hid * pad)?, self.room(hid)?, self.room(hid * inter)?);
                // (the first product's rows past the MLP's neurons and their biases: zero; the second's columns padded with zeros)
                memset_async(uw, 0, pad * hid * 2, s)?;
                memset_async(ub, 0, pad * 2, s)?;
                self.copy(&up[0], uw)?;
                self.copy(&up[1], ub)?;
                self.copy(&down[0], raw)?;
                self.copy(&down[1], db)?;
                launch!(k.pad, grid_of(hid * pad), [256, 1, 1], s; raw, dw, *inter as i32, pad as i32, (hid * pad) as i64)?;
                self.lin(h, uw, ub, big, n, pad, hid, code(*act), 0)?;
                self.lin(big, dw, db, h, n, hid, pad, 0, x)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// The steps of a tower of pages: the patch stage, each plain layer (`lower_plain`), after a tapped one each route's merger of it; then the last norm, the
/// router where there is one, and each route's main set.
pub(super) fn lower_page(t: &TowerDesc, roles: &VisionRoles, side: usize, g: &Routes) -> Result<Vec<Step>> {
    let own = |r: &str| roles.tensor(None, r).map(str::to_string);
    let pair = |r: &str| -> Result<[String; 2]> { Ok([own(r)?, own(&format!("{r}_bias"))?]) };
    let routes: Vec<(bool, &str, usize)> =
        [(false, "coarse", Some(g.block)), (true, "fine", g.fine)].iter().filter_map(|&(f, n, b)| Some((f, n, b?))).collect();
    let mut steps = vec![Step::EmbedPos { patch: own("patch")?, bias: own("patch_bias")?, pos: own("pos")?, side }];
    for l in 0..t.layers.len() {
        lower_plain(t, roles, l, &mut steps)?;
        for (k, _) in g.taps.iter().enumerate().filter(|(_, tap)| tap.after == l + 1) {
            for &(fine, name, block) in &routes {
                let of = |r: &str| pair(&format!("{name}.{k}.{r}"));
                steps.push(Step::RouteTap { fine, k, block, norm: of("norm")?, up: of("up")?, down: of("down")? });
            }
        }
    }
    steps.push(Step::Ln { norm: pair("proj_norm")?, eps: g.norm_eps });
    if g.router.is_some() {
        steps.push(Step::Router);
    }
    for &(fine, name, block) in &routes {
        steps.push(Step::RouteMain {
            fine,
            block,
            norm: pair("route_in")?,
            up: own(&format!("{name}.up"))?,
            mid: pair("route_mid")?,
            down: own("route_down")?,
            out: pair("route_out")?,
        });
    }
    Ok(steps)
}

/// The rows of tokens the largest route makes, and the widest row a tap's merger reads, of a tower of `side` x `side` patches a tile.
fn sizes(t: &TowerDesc, g: &Routes) -> (usize, usize) {
    let least = g.fine.unwrap_or(g.block).min(g.block);
    (least * least, t.hidden * g.block * g.block)
}

/// Elements of the weights' buffer a page's own steps take (`weight_elems`'s part): the patch stage's; a merger's norm and two products; the main set's
/// norms, its product, its places, the product after and the zeros of a product with no bias.
pub(super) fn page_weights(t: &TowerDesc, g: &Routes, side: usize) -> usize {
    let (h, (_, w)) = (t.hidden, sizes(t, g));
    let embed = h * t.patches.dim() + h + side * side * h;
    let tap = 2 * w + g.out * w + g.out + g.out * g.out + g.out;
    let main = 2 * h + g.out * w + side * side * g.out + 5 * g.out + g.out * g.out;
    embed.max(tap).max(main) + (8 << 10)
}

/// GPU memory of a page of any count of tiles (`Stages::bytes`): `TILES` of them at once at the most, X, H and the wide buffer of every patch, the blocks'
/// rows gathered, two buffers of a route's rows, a tile's heads and each patch's places.
pub(super) fn page_bytes(t: &TowerDesc, g: &Routes, side: usize, patches: usize) -> usize {
    let (h, (cell, _)) = (t.hidden, sizes(t, g));
    let heads = t.layers.iter().filter_map(|l| if let TowerMixer::Plain { heads, .. } = l.mixer { Some(heads) } else { None }).max().unwrap_or(0);
    let n = patches.min(TILES * side * side);
    2 * weight_elems(t)
        + (256 << 10)
        + n * (2 * (2 * h + h.max(t.patches.dim()) + wide(t) + 2 * g.out.div_ceil(cell)) + 48)
        + 3 * heads * side * side * MAX_HEAD * 2
        + (1 << 20)
}

impl Stages {
    /// The stages of a page as `run_seen` shows them besides the patches' rows after the patch stage and each layer: the rows after the last norm, then
    /// the main set's and each tap's, by the coarse route and by the fine one (`route_stage`).
    pub const LAST_STAGE: usize = 1 << 16;

    /// The stage of a set's rows by a route: the main set's (`tap` None), before the text's scale, or a tap's.
    pub fn route_stage(fine: bool, tap: Option<usize>) -> usize {
        Self::LAST_STAGE + 1 + 2 * tap.map_or(0, |k| k + 1) + usize::from(fine)
    }

    /// The router's weights, read on the CPU from the files mapped.
    fn router(&self, g: &Routes) -> Result<Option<RouterWeights>> {
        let Some(kind) = g.router else { return Ok(None) };
        let get = |role: &str, size: usize| -> Result<Vec<f32>> {
            let name = self.router.get(role).ok_or_else(|| Error(format!("the tower names no {role}")))?;
            let (map, off, bytes) = self.src.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?;
            if *bytes != 2 * size {
                return err(format!("{name}: {bytes} bytes, where {size} values are wanted"));
            }
            // SAFETY: the mapped tensor's bytes, within its file (checked at `open`), read as they are.
            let b = unsafe { std::slice::from_raw_parts((map.ptr as *const u8).add(*off), *bytes) };
            Ok(b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect())
        };
        RouterWeights::load(kind, g.eps, self.t.hidden, &get).map(Some)
    }

    /// The route of the page `img` picked by the router where it is still open (`vision::Page::open`), its rows made with it and kept for the pass that
    /// reads them; another image, or a page whose route is decided, is left as it is.
    pub fn look(&self, dev: &Dev, kern: &Kern, img: &Image) -> Result<()> {
        match &img.page {
            Some(p) if p.open() => {
                let t0 = std::time::Instant::now();
                p.keep(self.run_page(dev, kern, img, None)?);
                eprintln!("a page of {} tiles, {} tokens: the vision tower {:.0} ms", p.tiles(), img.tokens(), t0.elapsed().as_secs_f64() * 1e3);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// A page of tiles on the GPU (`run_seen`'s): its tiles `TILES` at a time through the patch stage and the plain layers, each tap's merger after its
    /// layer, the last norm, the main set; by the page's route where it is decided, else by each of them until the router has read every tile, whose route
    /// is then the page's. The sets' rows for the text, a set after another, each a tile's in row order, a tile after a tile: the main one times the text's
    /// scale, then each tap's.
    pub(super) fn run_page(&self, dev: &Dev, kern: &Kern, img: &Image, mut seen: Seen) -> Result<Vec<u16>> {
        let t = &self.t;
        let (Some(g), PatchEmbed::BiasPositions { side }, Some(page)) = (t.projector.routes(), t.embed, img.page.as_ref()) else {
            return err("an image that is not a page of tiles, or a tower with no connector of routes");
        };
        let (hid, pd, tile, all) = (t.hidden, t.patches.dim(), side * side, page.tiles());
        if img.patches.len() != all * tile * pd || page.per != side / g.block || page.fine != g.fine.map(|b| side / b) {
            return err("an image whose patches are not its tiles', or not this tower's");
        }
        let router = if page.open() { self.router(g)? } else { None };
        // (a check reads every route's rows)
        let wanted = |fine: bool| seen.is_some() || router.is_some() || fine == page.is_fine();
        let wants = [wanted(false), g.fine.is_some() && wanted(true)];
        let mut flat = Flat::new(self, dev, kern, all.min(TILES), tile)?;
        let (cell, _) = sizes(t, g);
        let most = flat.n();
        let (cells, a, b) = (Buf::new(most * hid * 2)?, Buf::new((most / cell) * g.out * 2)?, Buf::new((most / cell) * g.out * 2)?);
        // (a route's blocks: the patches each is made of, in its row order; and each block's place in its tile)
        let gathers = [Some(g.block), g.fine]
            .iter()
            .map(|b| {
                let Some(b) = *b else { return Ok(None) };
                let per = side / b;
                let of = |i: usize| {
                    let (tl, r, c) = (i / (per * per), i / per % per, i % per);
                    (0..b * b).map(move |j| (tl * tile + (r * b + j / b) * side + c * b + j % b) as i32)
                };
                let m = most / (b * b);
                let places: Vec<i32> = (0..m).map(|i| (i % (per * per)) as i32).collect();
                let own: Vec<i32> = (0..m as i32).collect();
                let table: Vec<u16> = sincos_rows(per, g.out).iter().map(|&x| (bf16_value(x).to_bits() >> 16) as u16).collect();
                Ok(Some((ints(&(0..m).flat_map(of).collect::<Vec<_>>())?, ints(&own)?, ints(&places)?, table)))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut sets: Vec<[Vec<u16>; 2]> = (0..=g.taps.len()).map(|_| [Vec::new(), Vec::new()]).collect();
        let mut shown: std::collections::BTreeMap<usize, Vec<u16>> = Default::default();
        let mut pools: Vec<Vec<f32>> = Vec::new();
        let (s, ci) = (dev.stream, hid as i32);
        // SAFETY: the buffers above and `Flat`'s, of the sizes the kernels and products read and write for `most` patches (the tiles run now are at most as
        // many: X, H and the gathered rows [n, hidden], a route's rows [n / its block's patches, out]); a step's tensors within the weights' buffer
        // (`Flat::room`); synchronized before a read; the tables copied before the call returns.
        unsafe {
            for from in (0..all).step_by(TILES) {
                flat.tiles = (all - from).min(TILES);
                let n = flat.n();
                let patches = &img.patches[from * tile * pd..][..n * pd];
                // the blocks' rows of `rows` side by side: [n / block^2, block^2 hidden]
                let gather = |rows: u64, fine: bool| -> Result<()> {
                    let (idx, ..) = gathers[fine as usize].as_ref().ok_or_else(|| Error("the tower has no fine route".into()))?;
                    launch!(self.k.pick, [n as u32, 1, 1], [256, 1, 1], s; rows, idx.ptr, 1i32, 0u64, 0u64, cells.ptr, ci)
                };
                for step in &self.steps {
                    flat.begin();
                    if flat.step(step, patches)? {
                        if seen.is_some() && matches!(step, Step::EmbedPos { .. }) {
                            shown.entry(0).or_default().extend(flat.read(&flat.x, n, hid)?);
                        }
                        continue;
                    }
                    match step {
                        Step::Seen { after } if seen.is_some() => shown.entry(*after).or_default().extend(flat.read(&flat.x, n, hid)?),
                        Step::Seen { .. } => {}
                        Step::RouteTap { fine, k, block, norm, up, down } => {
                            if !wants[*fine as usize] {
                                continue;
                            }
                            let (m, wide) = (n / (block * block), hid * block * block);
                            gather(flat.x.ptr, *fine)?;
                            flat.ln(cells.ptr, flat.big.ptr, norm, m, wide, g.eps)?;
                            let (uw, ub, dw, db) = (flat.put(&up[0])?, flat.put(&up[1])?, flat.put(&down[0])?, flat.put(&down[1])?);
                            flat.lin(flat.big.ptr, uw, ub, a.ptr, m, g.out, wide, code(Act::Gelu), 0)?;
                            flat.lin(a.ptr, dw, db, b.ptr, m, g.out, g.out, 0, 0)?;
                            sets[k + 1][*fine as usize].extend(flat.read(&b, m, g.out)?);
                        }
                        Step::Router => {
                            if let Some(w) = &router {
                                let rows: Vec<f32> = flat.read(&flat.h, n, hid)?.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect();
                                pools.extend(rows.chunks(tile * hid).map(|t| w.pool(t, Rounding::Once)));
                            }
                        }
                        Step::RouteMain { fine, block, norm, up, mid, down, out } => {
                            if seen.is_some() && !*fine {
                                shown.entry(Self::LAST_STAGE).or_default().extend(flat.read(&flat.h, n, hid)?);
                            }
                            if !wants[*fine as usize] {
                                continue;
                            }
                            let (m, wide) = (n / (block * block), hid * block * block);
                            let (_, own, places, table) = gathers[*fine as usize].as_ref().ok_or_else(|| Error("the tower has no fine route".into()))?;
                            flat.ln(flat.h.ptr, flat.big.ptr, norm, n, hid, g.eps)?;
                            gather(flat.big.ptr, *fine)?;
                            let (uw, sines, none) = (flat.put(up)?, flat.room(table.len())?, flat.room(g.out)?);
                            memset_async(none, 0, g.out * 2, s)?;
                            copy_h2d_async(sines, table.as_ptr() as *const _, table.len() * 2, s)?;
                            kern.gemm_fill(s, cells.ptr, uw, a.ptr, m as i32, g.out as i32, wide as i32)?;
                            launch!(self.k.pick, [m as u32, 1, 1], [256, 1, 1], s; a.ptr, own.ptr, 1i32, sines, places.ptr, b.ptr, g.out as i32)?;
                            flat.ln(b.ptr, a.ptr, mid, m, g.out, g.eps)?;
                            launch!(self.k.bias, grid_of(m * g.out), [256, 1, 1], s; a.ptr, none, 0u64, g.out as i32, code(Act::Gelu), (m * g.out) as i64)?;
                            kern.gemm_fill(s, a.ptr, flat.put(down)?, b.ptr, m as i32, g.out as i32, g.out as i32)?;
                            flat.ln(b.ptr, a.ptr, out, m, g.out, g.eps)?;
                            sets[0][*fine as usize].extend(flat.read(&a, m, g.out)?);
                        }
                        other => return err(format!("a tower of pages has no step {other:?}")),
                    }
                }
            }
        }
        dev.sync()?;
        if let Some(w) = &router {
            page.decide(w.fine(w.score(&pools, Rounding::Once)))?;
        }
        if let Some(f) = seen.as_mut() {
            for (stage, rows) in shown {
                f(stage, rows)?;
            }
            for (k, set) in sets.iter().enumerate() {
                for fine in [false, true].into_iter().filter(|&f| wants[f as usize]) {
                    f(Self::route_stage(fine, k.checked_sub(1)), set[fine as usize].clone())?;
                }
            }
        }
        let fine = page.is_fine() as usize;
        let scaled = |x: u16| (bf16_value(f32::from_bits((x as u32) << 16) * g.scale).to_bits() >> 16) as u16;
        let mut out: Vec<u16> = Vec::with_capacity(sets.len() * img.tokens() * g.out);
        for (k, set) in sets.into_iter().enumerate() {
            let [coarse, more] = set;
            let rows = if fine == 1 { more } else { coarse };
            if rows.len() != img.tokens() * g.out {
                return err(format!("the tower made {} rows of its set {k}, where the page is {} tokens", rows.len() / g.out, img.tokens()));
            }
            match k {
                0 => out.extend(rows.into_iter().map(scaled)),
                _ => out.extend(rows),
            }
        }
        Ok(out)
    }
}
