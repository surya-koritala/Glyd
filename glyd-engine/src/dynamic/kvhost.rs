//! The description executor's blocks in the host tier of KV pages (#569; src/kv_host.rs, docs/serve-api.md "The host tier of KV pages"). A named block that the
//! pools take for another use or drop for room is told as leaving (`Pages::take_leaving`) and copied to the host before the step that writes it (`Dyn::host_out`):
//! in every layer group that holds its name, each ring's bytes of it as the pools hold them, the copy a swap makes of a sequence (src/dynamic/swap.rs): a ring in
//! bf16 pages as its bytes (a ring of keys alone, a latent cache's or compressed entries', its keys), a ring in 12-bit pages as `Lib::kv_save` images its page
//! (the page, the escape chunks its directory names, its raw slab where it is raw), with the places of chunks and of a slab it does not hold left out. A model
//! with recurrent states (the delta rule's, Mamba-2's, Kimi delta attention's, the short convolutions', DeepSeek-V4's compressors' open windows) has the states
//! the pool of them keeps at the block's end go with it, where the block ends a boundary and the pool still keeps them (src/dynamic/snaps.rs); a block that ends
//! no kept boundary goes without, and is found again only as part of a start that reaches a block that has them.
//!
//! A prompt whose start the host holds past what the pools hold by name has those blocks copied back (`Dyn::adopt_host_of`): the sequence takes what the pools
//! hold by name and blocks of its own for the rest, named as they were (`Pages::hold_named`, `take_named`), the bytes are copied in before anything reads them,
//! a recurrent model's states into the pool of them and the sequence, and it goes on from there: the bytes are what they were, bit for bit.
//!
//! A host block is this engine's bytes (`encode`): a mark, the engine's fingerprint (its description, its rings' groups and forms, its 12-bit tables and its
//! states' sizes: `Shape`), the block's name, then each group's section, its rings in order. Before any is used it is read whole against this engine's shape
//! (`decode`): a length, a layout, a name or a fingerprint that is not this engine's is refused in words, and nothing past the block's bytes is read.

use super::pages::{Lack, Leaving, BLOCK};
use super::Dyn;
use crate::dev::{copy_d2d_async, Buf};
use crate::ffi::{Error, Result};
use crate::kv_host::{Form, HostBlock};
use crate::sched::ModelStep;

/// The mark a host block of this executor begins with (its format's first version), and the bytes before its sections: the mark, the fingerprint, the name
/// and the count of sections.
const MAGIC: &[u8; 8] = b"glydkvh1";
const HEAD: usize = 8 + 16 + 16 + 4;
/// A 12-bit page's image past the page: the places of its 16 escape chunks of 64 entries of 4 bytes (glyd_gpu.h `glyd_gpu_kv_image_bytes`), then its raw slab's.
const CHUNKS: usize = 16 * 64 * 4;
/// A 12-bit page's used word's flags: the page is raw (its values in a slab of the raw pool), or void (what it holds is not what was written).
const RAW: u32 = 1 << 31;
const VOID: u32 = 1 << 30;

/// How a ring holds a block, on the GPU as on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RingForm {
    /// bf16 pages: `per` bytes of keys a block, and as many of values where it has them.
    Bf16 { per: usize, values: bool },
    /// 12-bit pages: a page of `page` bytes of `heads` head-pages (heads of 128 channels), whose image (`Lib::kv_save`) is `image` bytes.
    Twelve { page: usize, image: usize, heads: usize },
}

impl RingForm {
    /// The bytes it takes of a host block: bf16 a block's keys and values, 12-bit a page and its chunks' places (and their length's word; a raw page's slab more).
    fn bytes(&self) -> usize {
        match *self {
            RingForm::Bf16 { per, values } => per * (1 + values as usize),
            RingForm::Twelve { page, .. } => 4 + page + CHUNKS,
        }
    }
}

/// What this engine's host blocks hold: its fingerprint, each layer group's blocks (in blocks of BLOCK tokens: a compressed group's are its ratio of them) and its
/// rings in use, in order, with their forms; and the sizes of a sequence's recurrent states (none: the model has none).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    pub fingerprint: [u8; 16],
    pub groups: Vec<(usize, Vec<(usize, RingForm)>)>,
    pub states: Vec<usize>,
}

impl Shape {
    /// A block's bytes on the host as a copy back is priced: each group's rings (a group of larger blocks' share of one), its head and section words.
    pub fn block_bytes(&self) -> usize {
        let rings: usize = self.groups.iter().map(|(r, rs)| (4usize + rs.iter().map(|x| x.1.bytes()).sum::<usize>()).div_ceil((*r).max(1))).sum();
        HEAD + rings
    }

    fn form(&self) -> Form {
        if self.groups.iter().flat_map(|g| &g.1).any(|r| matches!(r.1, RingForm::Twelve { .. })) {
            Form::Lossless12
        } else {
            Form::Bf16
        }
    }
}

/// The first 16 bytes of the SHA-256 of `parts`, each after its length: an engine's fingerprint, of what its blocks' bytes mean.
pub(crate) fn fingerprint(parts: &[&[u8]]) -> [u8; 16] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for p in parts {
        h.update((p.len() as u64).to_le_bytes());
        h.update(p);
    }
    let d: [u8; 32] = h.finalize().into();
    d[..16].try_into().expect("16 bytes")
}

/// A host block read against an engine's shape: each group's section that it has (the group, each of its rings' bytes in order), and its states (each one's
/// bytes) where it has them.
#[derive(Debug)]
pub(crate) struct Decoded<'a> {
    pub sections: Vec<(usize, Vec<&'a [u8]>)>,
    pub states: Option<Vec<&'a [u8]>>,
}

impl Decoded<'_> {
    /// The groups whose sections it has, a bit each.
    pub fn groups(&self) -> u64 {
        self.sections.iter().fold(0, |m, s| m | 1 << s.0)
    }

    /// Group `g`'s section: its rings' bytes.
    pub fn section(&self, g: usize) -> Option<&[&[u8]]> {
        self.sections.iter().find(|s| s.0 == g).map(|s| &s.1[..])
    }
}

/// A host block of `shape`'s engine: the block named `key`, the sections it has (each group's rings' bytes, in order: a bf16 ring's keys then values, a 12-bit
/// ring's page `compact`ed), in the order of their groups, and the states at its end where it has them (each state's bytes, one after another).
pub(crate) fn encode(shape: &Shape, key: u128, sections: &[(usize, Vec<Vec<u8>>)], states: Option<Vec<u8>>) -> HostBlock {
    let size: usize = sections.iter().map(|(_, rs)| 4 + rs.iter().map(|r| 4 + r.len()).sum::<usize>()).sum();
    let mut b = Vec::with_capacity(HEAD + size);
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&shape.fingerprint);
    b.extend_from_slice(&key.to_le_bytes());
    b.extend_from_slice(&(sections.len() as u32).to_le_bytes());
    for (g, rings) in sections {
        b.extend_from_slice(&(*g as u32).to_le_bytes());
        for (bytes, (_, form)) in rings.iter().zip(&shape.groups[*g].1) {
            if matches!(form, RingForm::Twelve { .. }) {
                b.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            }
            b.extend_from_slice(bytes);
        }
    }
    HostBlock { form: shape.form(), bytes: b, states }
}

/// The bytes of a block, read in order: each read is checked against what is left, never past it.
struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize, what: &str) -> std::result::Result<&'a [u8], String> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&e| e <= self.b.len())
            .ok_or_else(|| format!("{what}: {n} bytes at {}, where the block has {}", self.at, self.b.len()))?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }

    fn word(&mut self, what: &str) -> std::result::Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4, what)?.try_into().expect("4 bytes")))
    }
}

/// Host block `b`, kept under the name `key`, read whole as a block of `shape`'s engine: its sections and states. Err, in words, where it is not one: another
/// mark, fingerprint or name; a group the engine does not have, or one twice or out of order; a ring's bytes not its form's (a 12-bit page's length not its page
/// and chunks' places, or its image's where it is raw; a void page); states not the engine's; bytes left over.
pub(crate) fn decode<'a>(shape: &Shape, key: u128, b: &'a HostBlock) -> std::result::Result<Decoded<'a>, String> {
    let mut r = Reader { b: &b.bytes, at: 0 };
    if r.take(8, "the mark")? != MAGIC {
        return Err("not a host block of the description executor (its mark)".into());
    }
    if r.take(16, "the fingerprint")? != shape.fingerprint {
        return Err("a block of another engine: its fingerprint is not this model's (its description, its rings or its 12-bit tables differ)".into());
    }
    let named = u128::from_le_bytes(r.take(16, "the name")?.try_into().expect("16 bytes"));
    if named != key {
        return Err(format!("a block of the name {named:032x}, kept under {key:032x}"));
    }
    if b.form != shape.form() {
        return Err(format!("a block in the form {:?}, where this engine's are {:?}", b.form, shape.form()));
    }
    let count = r.word("the count of sections")? as usize;
    if count > shape.groups.len() {
        return Err(format!("{count} sections, where this engine has {} layer groups", shape.groups.len()));
    }
    let mut sections = Vec::with_capacity(count);
    let mut last: Option<usize> = None;
    for _ in 0..count {
        let g = r.word("a section's group")? as usize;
        if g >= shape.groups.len() || last.is_some_and(|l| g <= l) {
            return Err(format!("a section of group {g}: the engine has {} groups, and a block's sections are each once, in order", shape.groups.len()));
        }
        last = Some(g);
        let mut rings = Vec::with_capacity(shape.groups[g].1.len());
        for &(ring, form) in &shape.groups[g].1 {
            let what = format!("ring {ring} of group {g}");
            let bytes = match form {
                RingForm::Bf16 { per, values } => r.take(per * (1 + values as usize), &what)?,
                RingForm::Twelve { page, image, heads } => {
                    let n = r.word(&what)? as usize;
                    let bytes = r.take(n, &what)?;
                    let (used, _) = page_words(bytes, page, heads).ok_or_else(|| format!("{what}: {n} bytes, short of its page's {page}"))?;
                    if used & VOID != 0 {
                        return Err(format!("{what}: a void page"));
                    }
                    let want = if used & RAW != 0 { image } else { page + CHUNKS };
                    if n != want {
                        return Err(format!("{what}: {n} bytes, where its page {} takes {want}", if used & RAW != 0 { "raw" } else { "with its chunks" }));
                    }
                    bytes
                }
            };
            rings.push(bytes);
        }
        sections.push((g, rings));
    }
    if r.at != b.bytes.len() {
        return Err(format!("{} bytes left over past the block's sections", b.bytes.len() - r.at));
    }
    let states = match &b.states {
        None => None,
        Some(s) => {
            let want: usize = shape.states.iter().sum();
            if shape.states.is_empty() || s.len() != want {
                return Err(format!("states of {} bytes, where this engine's are {want}", s.len()));
            }
            let mut at = 0;
            Some(
                shape
                    .states
                    .iter()
                    .map(|&n| {
                        at += n;
                        &s[at - n..at]
                    })
                    .collect(),
            )
        }
    };
    Ok(Decoded { sections, states })
}

/// A 12-bit page's used word (its flags) and its directory (each escape chunk it holds, a chunk's number + 1; 0: none), past its `heads` head-pages' headers of
/// 16 bytes: None where the bytes are shorter than its page of `page` bytes, or than those words.
fn page_words(bytes: &[u8], page: usize, heads: usize) -> Option<(u32, [u32; 16])> {
    let at = 16 * heads;
    if bytes.len() < page || at + 68 > page {
        return None;
    }
    let w = |i: usize| u32::from_le_bytes(bytes[at + 4 * i..at + 4 * i + 4].try_into().expect("4 bytes"));
    Some((w(0), std::array::from_fn(|i| w(1 + i))))
}

/// A 12-bit page's image (`Lib::kv_save`'s: the page, its chunks' places, its slab's) as the host keeps it: the page and its chunks' places, its slab's too where
/// it is raw. None where it is void (its block is not kept), or shorter than its image.
pub(crate) fn compact(image: &[u8], form: RingForm) -> Option<Vec<u8>> {
    let RingForm::Twelve { page, image: whole, heads } = form else { return None };
    if image.len() != whole || whole < page + CHUNKS {
        return None;
    }
    let (used, _) = page_words(image, page, heads)?;
    if used & VOID != 0 {
        return None;
    }
    Some(image[..if used & RAW != 0 { whole } else { page + CHUNKS }].to_vec())
}

/// A page `compact` kept, as an image again (the slab's places of a page that is not raw are zeros, which the load does not read).
pub(crate) fn expand(kept: &[u8], image: usize) -> Vec<u8> {
    let mut v = kept.to_vec();
    v.resize(image.max(kept.len()), 0);
    v
}

/// What a 12-bit page `compact` kept takes of the pools as it is loaded: a slab where it is raw, else a chunk for each its directory names.
pub(crate) fn takes(kept: &[u8], form: RingForm) -> (bool, usize) {
    let RingForm::Twelve { page, heads, .. } = form else { return (false, 0) };
    match page_words(kept, page, heads) {
        Some((used, _)) if used & RAW != 0 => (true, 0),
        Some((_, dir)) => (false, dir.iter().filter(|&&d| d != 0).count()),
        None => (false, 0),
    }
}

/// The executor's side of the host tier: the shape of its blocks there, and the blocks copied out that the scheduler has not taken yet (`ModelStep::host_spilled`).
pub(crate) struct HostKv {
    pub shape: Shape,
    pub out: Vec<(u128, HostBlock)>,
}

impl Dyn {
    /// Each layer group's blocks (in blocks of BLOCK tokens) and its rings in use with their forms (`Shape::groups`): None where the keys and values are not paged.
    fn host_groups(&self) -> Option<Vec<(usize, Vec<(usize, RingForm)>)>> {
        let pg = self.paged.as_ref()?;
        let mut groups: Vec<(usize, Vec<(usize, RingForm)>)> = (0..pg.pages.groups()).map(|g| (pg.pages.covers(g) / BLOCK, Vec::new())).collect();
        for (r, ring) in self.big.d.rings.iter().enumerate() {
            if self.ring_cap[r] == 0 {
                continue;
            }
            let form = match self.lossless.as_ref().and_then(|x| x.rings[r].as_ref()) {
                Some(rp) => {
                    let page = crate::fold::kv_page_bytes(rp.geom.heads, rp.geom.dim, rp.geom.arena).ok()? as usize;
                    RingForm::Twelve { page, image: rp.image, heads: rp.shape.heads * rp.shape.channels / 128 }
                }
                None => RingForm::Bf16 { per: BLOCK * ring.nk * ring.d * 2, values: ring.values },
            };
            groups[pg.group[r]].1.push((r, form));
        }
        Some(groups)
    }

    /// The shape of this engine's host blocks, with its fingerprint: of its description, its rings' groups and forms, its 12-bit tables and its states' sizes and
    /// boundaries. None where its keys and values are not paged, or it finds no block by name.
    fn host_shape(&self) -> Option<Shape> {
        if !ModelStep::shares_starts(self) || self.paged.as_ref()?.pages.groups() > 64 {
            return None;
        }
        let groups = self.host_groups()?;
        let desc = format!("{:?}", self.big.d);
        let forms = format!("{groups:?} every {}", self.named.every);
        let states: Vec<usize> = self.states.iter().map(|b| b.bytes).collect();
        let sizes: Vec<u8> = states.iter().flat_map(|&n| (n as u64).to_le_bytes()).collect();
        let mut parts: Vec<&[u8]> = vec![b"glyd-kv-host-1", desc.as_bytes(), forms.as_bytes(), &sizes];
        if self.lossless.is_some() {
            for t in self.kv12.iter().flat_map(|t| t.layers.iter().flatten()) {
                parts.extend([&t.k[..], &t.v[..]]);
            }
        }
        Some(Shape { fingerprint: fingerprint(&parts), groups, states })
    }

    /// `ModelStep::host_block_bytes`: a block's bytes on the host where the keys and values are paged.
    pub(super) fn host_bytes(&self) -> Option<usize> {
        let groups = self.host_groups()?;
        Some(Shape { fingerprint: [0; 16], groups, states: self.states.iter().map(|b| b.bytes).collect() }.block_bytes())
    }

    /// `ModelStep::host_spill`: the named blocks the pools let go copied to the host from now on (`on`), or no longer; off where the engine finds no block by name.
    pub(super) fn host_on(&mut self, on: bool) {
        let shape = if on { self.host_shape() } else { None };
        if let Some(pg) = self.paged.as_mut() {
            pg.pages.host_keep(shape.is_some());
        }
        self.host_kv = shape.map(|shape| HostKv { shape, out: Vec::new() });
    }

    /// The named blocks the pools let go since the last call (`Pages::take_leaving`) copied to the host, for the scheduler to keep (`ModelStep::host_spilled`):
    /// before the step that writes a block taken, which is the step after this (every growth's tables are copied before its step: `fence_wait`). A group
    /// whose 12-bit page of the block is void goes without it.
    pub(super) fn host_out(&mut self) -> Result<()> {
        if self.host_kv.is_none() {
            return Ok(());
        }
        let leaving = match self.paged.as_mut() {
            Some(pg) => pg.pages.take_leaving(),
            None => return Ok(()),
        };
        if leaving.is_empty() {
            return Ok(());
        }
        // (the steps queued are done: none of them writes these blocks, a named block being never written and a taken one only by a step after this; what
        // they wrote is read)
        self.dev.sync()?;
        let images = self.host_images(&leaving)?;
        let shape = &self.host_kv.as_ref().expect("on").shape;
        let mut made = Vec::with_capacity(leaving.len());
        for l in &leaving {
            let mut sections = Vec::new();
            'group: for &(g, blk) in &l.blocks {
                let mut rings = Vec::with_capacity(shape.groups[g].1.len());
                for &(r, form) in &shape.groups[g].1 {
                    match form {
                        RingForm::Bf16 { per, values } => {
                            let (ko, vo) = self.ring_off[r];
                            let mut v = vec![0u8; per * (1 + values as usize)];
                            self.kc.read(ko as usize + blk as usize * per, &mut v[..per])?;
                            if values {
                                self.vc.read(vo as usize + blk as usize * per, &mut v[per..])?;
                            }
                            rings.push(v);
                        }
                        RingForm::Twelve { .. } => match images.iter().find(|x| x.0 == r && x.1 == blk).and_then(|x| compact(&x.2, form)) {
                            Some(c) => rings.push(c),
                            None => continue 'group,
                        },
                    }
                }
                sections.push((g, rings));
            }
            // (a recurrent model's states at the block's end, where the pool keeps them: the copy made while group 0's block held the name)
            let mut states = None;
            if !self.cuts() && self.pooled() {
                let blk0 = l.blocks.iter().find(|x| x.0 == 0).map(|x| x.1);
                if let Some(i) = blk0.and_then(|b| self.named.lru.find(l.key, b)) {
                    let mut all = Vec::with_capacity(shape.states.iter().sum());
                    for (j, &n) in shape.states.iter().enumerate() {
                        let mut v = vec![0u8; n];
                        self.named.bufs[i][j].read(0, &mut v)?;
                        all.extend(v);
                    }
                    states = Some(all);
                }
            }
            if !sections.is_empty() {
                made.push((l.key, encode(shape, l.key, &sections, states)));
            }
        }
        self.host_kv.as_mut().expect("on").out.extend(made);
        Ok(())
    }

    /// The 12-bit pages of the leaving blocks, every ring that has them, as `Lib::kv_save` images them: (ring, block, image). The steps before are waited for.
    fn host_images(&self, leaving: &[Leaving]) -> Result<Vec<(usize, u32, Vec<u8>)>> {
        let mut out = Vec::new();
        let Some(lx) = &self.lossless else { return Ok(out) };
        for (r, rp) in lx.rings.iter().enumerate() {
            let Some(rp) = rp else { continue };
            let mut list: Vec<i32> = leaving.iter().flat_map(|l| &l.blocks).filter(|x| x.0 == rp.group).map(|x| x.1 as i32).collect();
            list.sort_unstable();
            list.dedup();
            if list.is_empty() {
                continue;
            }
            let n = list.len();
            if list.iter().any(|&b| b <= 0 || b as usize >= rp.blocks) {
                return Err(Error(format!("a leaving block of ring {r} outside its pool of {} blocks: {list:?}", rp.blocks)));
            }
            let (pages, img, moved) = (Buf::new(4 * n)?, Buf::zeroed(n * rp.image)?, Buf::zeroed(4 * n)?);
            pages.write(0, &list)?;
            // SAFETY: the ring's pool and its escape and raw pools (its geometry's), its pages read, not changed; `pages` holds n int32 block numbers within the pool
            // (checked above), `img` n images' room (kv_image_bytes each: a multiple of 16, on the allocation's 256-byte line), `moved` n uint32; all three live until
            // the stream is waited for below, before they are read and dropped.
            unsafe { self.lib.kv_save(&rp.geom, rp.pool.ptr, rp.blocks as i64, pages.ptr, n as i64, rp.layer, img.ptr, moved.ptr, self.dev.stream)? };
            self.dev.sync()?;
            let mut all = vec![0u8; n * rp.image];
            img.read(0, &mut all)?;
            for (j, &b) in list.iter().enumerate() {
                out.push((r, b as u32, all[j * rp.image..(j + 1) * rp.image].to_vec()));
            }
        }
        Ok(out)
    }

    /// `ModelStep::host_reach`: the tokens of the start named `keys` the pools hold by name with the blocks `host` holds copied back (a recurrent model's to the
    /// newest boundary whose states are kept on the GPU or with the host's block that ends there), and the indices of the names whose blocks are to be copied back
    /// (those a group lacks by name, and the boundary's where its states come from the host). A block of the host that does not read as this engine's is none.
    pub(super) fn host_reach_of<'a>(&self, keys: &[u128], host: &dyn Fn(u128) -> Option<&'a HostBlock>) -> (usize, Vec<usize>) {
        let (Some(hx), Some(pg)) = (&self.host_kv, &self.paged) else { return (0, Vec::new()) };
        if keys.is_empty() || !ModelStep::shares_starts(self) {
            return (0, Vec::new());
        }
        let held: Vec<(u64, bool)> =
            keys.iter().map(|&k| host(k).and_then(|b| decode(&hx.shape, k, b).ok()).map_or((0, false), |d| (d.groups(), d.states.is_some()))).collect();
        let has = |g: usize, i: usize| held[i].0 & (1 << g) != 0 || pg.pages.named(g, keys[i]).is_some();
        let n = if self.cuts() {
            pg.pages.fit_by(keys, self.chunk, has)
        } else {
            let kept = |j: usize| self.kept_copy(keys, j).is_some() || held[j - 1].1;
            super::snaps::hit(keys, self.named.every, BLOCK, kept, |j| pg.pages.fit_by(&keys[..j], self.chunk, has)) / BLOCK
        };
        if n == 0 {
            return (0, Vec::new());
        }
        let mut want: Vec<usize> = pg.pages.lacks(keys, n, self.chunk).into_iter().map(|l| l.key).collect();
        if !self.cuts() && self.kept_copy(keys, n).is_none() {
            want.push(n - 1);
        }
        want.sort_unstable();
        want.dedup();
        (n * BLOCK, want)
    }

    /// `ModelStep::adopt_host`: the empty slot `t` given the start named `keys` that the pools hold by name with `blocks` (the host tier's, `host_reach`'s) copied
    /// back: the tokens it holds. Every block given is read whole as this engine's first (one that is not is refused in words, before anything changes). Where
    /// the copies reach no further than the pools hold, the start the pools hold is taken as `adopt` takes it. None, the slot empty as it was: the pools have no
    /// room for the copies now (a block for each a group lacks, free or named and held by no one; a 12-bit page's slab and chunks): what a kept sequence holds is
    /// not to take until its slot is emptied, which is the scheduler's to do before it asks again.
    pub(super) fn adopt_host_of(&mut self, t: usize, keys: &[u128], blocks: &[(u128, HostBlock)]) -> Result<Option<usize>> {
        let alone = |e: &mut Dyn| ModelStep::adopt(e, t as i32, keys).map(Some);
        let Some(hx) = &self.host_kv else { return alone(self) };
        if !ModelStep::shares_starts(self) || self.seq_n(t) != 0 {
            return alone(self);
        }
        let shape = hx.shape.clone();
        let mut read = Vec::with_capacity(blocks.len());
        for (k, b) in blocks {
            read.push((*k, decode(&shape, *k, b).map_err(|e| Error(format!("the host tier's block {k:032x}: {e}")))?));
        }
        let find = |k: u128| blocks.iter().find(|x| x.0 == k).map(|x| &x.1);
        let (to, want) = self.host_reach_of(keys, &find);
        if to <= ModelStep::held_by_name(self, keys) || want.iter().any(|&i| find(keys[i]).is_none()) {
            return alone(self);
        }
        self.settle_slot(t)?;
        let (n, chunk) = (to / BLOCK, self.chunk);
        let pg = self.paged.as_mut().expect("paged");
        let lacks = pg.pages.lacks(keys, n, chunk);
        if !pg.pages.hold_named(t, keys, n, chunk) {
            return alone(self);
        }
        // (12-bit pages: a slab for each raw page and a chunk for each a page holds, beside what the step's growths have promised, as a swap's copy back is
        // let in: `pages::Ledger`; else not now)
        let need = self.host_need(&shape, keys, &lacks, &read);
        let room = match (need, self.lossless.as_mut()) {
            (Some((slabs, chunks)), Some(lx)) => {
                let mut ledger = std::mem::take(&mut lx.ledger);
                let fits = ledger.copy_back(&mut super::kvpages::Gpu(self, None), t, &slabs, chunks);
                self.lossless.as_mut().expect("12-bit pages").ledger = ledger;
                fits?
            }
            _ => true,
        };
        let pg = self.paged.as_mut().expect("paged");
        if !room || !pg.pages.can_take(&lacks) {
            pg.pages.release(t);
            self.upload_tables(t)?;
            return Ok(None);
        }
        let Some(fresh) = pg.pages.take_named(t, keys, &lacks) else {
            pg.pages.release(t);
            self.upload_tables(t)?;
            return alone(self);
        };
        // (the blocks taken from names no one held go to the host before they are written)
        self.host_out()?;
        if let Err(e) = self.host_load(&shape, t, keys, n, &fresh, &read) {
            // (copies that did not land: their names taken off, so nothing finds them, and the slot empty again)
            let pg = self.paged.as_mut().expect("paged");
            pg.pages.forget(&fresh.iter().map(|x| (x.0, x.1)).collect::<Vec<_>>());
            pg.pages.release(t);
            return Err(e);
        }
        self.set_seq_n(t, n * BLOCK);
        self.dev.sync()?;
        self.upload_tables(t)?;
        Ok(Some(n * BLOCK))
    }

    /// The slabs (of each raw pool) and the escape chunks the 12-bit pages of `lacks` take as they load, from their blocks' bytes: None where no ring is in 12-bit pages.
    fn host_need(&self, shape: &Shape, keys: &[u128], lacks: &[Lack], read: &[(u128, Decoded)]) -> Option<(Vec<i64>, i64)> {
        let lx = self.lossless.as_ref()?;
        let (mut slabs, mut chunks) = (vec![0i64; lx.raw_pools.len()], 0i64);
        for l in lacks {
            let Some(sec) = read.iter().find(|x| x.0 == keys[l.key]).and_then(|x| x.1.section(l.group)) else { continue };
            for (j, &(r, form)) in shape.groups[l.group].1.iter().enumerate() {
                let (raw, c) = takes(sec[j], form);
                match (raw, lx.ring_raw.get(r).copied().flatten()) {
                    (true, Some(p)) => slabs[p] += 1,
                    _ => chunks += c as i64,
                }
            }
        }
        Some((slabs, chunks))
    }

    /// The host's bytes of the blocks `fresh` ((group, block, index of its name)) copied into them, which slot `t` holds by those names: each bf16 ring's keys and
    /// values, each 12-bit ring's pages loaded with chunks and slabs lent anew (`Lib::kv_load`); and a recurrent model's states at the start's end of `n` blocks,
    /// from the pool where it keeps them, else from the host's block into the pool, then into the slot.
    fn host_load(&mut self, shape: &Shape, t: usize, keys: &[u128], n: usize, fresh: &[(usize, u32, usize)], read: &[(u128, Decoded)]) -> Result<()> {
        // (the steps queued and the swap's copies are done: the blocks taken are no one's, and a copy out that read one has read it)
        self.dev.sync()?;
        self.swap_sync()?;
        let section = |g: usize, i: usize| -> Result<&[&[u8]]> {
            read.iter()
                .find(|x| x.0 == keys[i])
                .and_then(|x| x.1.section(g))
                .ok_or_else(|| Error(format!("the host tier's block {:032x} has no section of group {g}", keys[i])))
        };
        let mut twelve: Vec<(usize, Vec<i32>, Vec<u8>)> = Vec::new();
        for &(g, blk, i) in fresh {
            let sec = section(g, i)?;
            for (j, &(r, form)) in shape.groups[g].1.iter().enumerate() {
                match form {
                    RingForm::Bf16 { per, values } => {
                        let (ko, vo) = self.ring_off[r];
                        self.kc.write(ko as usize + blk as usize * per, &sec[j][..per])?;
                        if values {
                            self.vc.write(vo as usize + blk as usize * per, &sec[j][per..])?;
                        }
                    }
                    RingForm::Twelve { image, .. } => {
                        let at = match twelve.iter().position(|x| x.0 == r) {
                            Some(at) => at,
                            None => {
                                twelve.push((r, Vec::new(), Vec::new()));
                                twelve.len() - 1
                            }
                        };
                        twelve[at].1.push(blk as i32);
                        twelve[at].2.extend(expand(sec[j], image));
                    }
                }
            }
        }
        if let Some(lx) = &self.lossless {
            for (r, dst, images) in &twelve {
                let rp = lx.rings[*r].as_ref().ok_or_else(|| Error(format!("ring {r} has no 12-bit pages")))?;
                if images.len() != dst.len() * rp.image || dst.iter().any(|&b| b <= 0 || b as usize >= rp.blocks) {
                    return Err(Error(format!("ring {r}: {} bytes of images for {} blocks of {:?}", images.len(), dst.len(), dst)));
                }
                let (img, list) = (Buf::new(images.len())?, Buf::new(4 * dst.len())?);
                img.write(0, images)?;
                list.write(0, dst)?;
                // SAFETY: the ring's pool and its escape and raw pools (its geometry's), and its group's status; `img` holds dst.len() images of the ring's form
                // (checked above: kv_image_bytes each, a multiple of 16, on the allocation's 256-byte line), `list` as many int32 blocks within the pool (checked
                // above), each taken for this slot (`take_named`), which no step reads or writes until the slot's tables are copied after this; both live until the
                // stream is waited for below.
                unsafe {
                    self.lib.kv_load(
                        &rp.geom,
                        img.ptr,
                        list.ptr,
                        dst.len() as i64,
                        rp.pool.ptr,
                        rp.blocks as i64,
                        rp.layer,
                        lx.status[rp.group].ptr,
                        super::kvpages::RING,
                        self.dev.stream,
                    )?
                };
                self.dev.sync()?;
            }
        } else if !twelve.is_empty() {
            return Err(Error("a 12-bit page copied back to an engine with no 12-bit pages".into()));
        }
        if !self.cuts() {
            let key = keys[n - 1];
            let i = match self.kept_copy(keys, n) {
                Some(i) => i,
                None => {
                    let what = |w: &str| Error(format!("the host tier's block {key:032x}: {w}"));
                    let states = read.iter().find(|x| x.0 == key).and_then(|x| x.1.states.as_ref()).ok_or_else(|| what("no states at its end"))?;
                    let blk0 = self.paged.as_ref().and_then(|pg| pg.pages.named(0, key)).ok_or_else(|| what("no block of group 0 holds its name"))?;
                    let i = self.named.lru.place(key, blk0).ok_or_else(|| what("no copy of the pool of states takes it"))?;
                    for (j, s) in states.iter().enumerate() {
                        self.named.bufs[i][j].write(0, s)?;
                    }
                    i
                }
            };
            let to = self.part_of(t, 0, 0, 0)?.states;
            for (j, &dst) in to.iter().enumerate() {
                // SAFETY: a kept copy's buffer and the sequence's state, of the state's bytes.
                unsafe { copy_d2d_async(dst, self.named.bufs[i][j].ptr, self.states[j].bytes, self.dev.stream)? };
            }
            self.named.lru.touch(i);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::pages::{Pages, BLOCK};
    use super::*;
    use crate::kv_host::{HostPages, Part};
    use std::collections::HashMap;

    /// A made-up engine's shape: group 0 full, a bf16 ring of keys and values and a 12-bit ring; group 1 sliding, a bf16 ring of keys alone; and two states.
    fn shape() -> Shape {
        let twelve = RingForm::Twelve { page: 512, image: 512 + CHUNKS + 2 * 2048, heads: 2 };
        Shape {
            fingerprint: fingerprint(&[b"made up"]),
            groups: vec![(1, vec![(0, RingForm::Bf16 { per: 64, values: true }), (1, twelve)]), (1, vec![(2, RingForm::Bf16 { per: 32, values: false })])],
            states: vec![24, 40],
        }
    }

    /// A 12-bit page's image as `kv_save` makes one: the page's bytes from `seed`, its used word's flags and directory, its chunks' places and its slab's.
    fn image(seed: u8, flags: u32, chunks: usize) -> Vec<u8> {
        let mut v: Vec<u8> = (0..512 + CHUNKS + 2 * 2048).map(|i| seed.wrapping_add(i as u8)).collect();
        v[32..36].copy_from_slice(&flags.to_le_bytes());
        for d in 0..16u32 {
            let w = if (d as usize) < chunks { 100 + d } else { 0 };
            v[36 + 4 * d as usize..40 + 4 * d as usize].copy_from_slice(&w.to_le_bytes());
        }
        v
    }

    /// A host block is read back as it was written: its sections by group and its states, a raw 12-bit page with its slab and one that is not without it. A block of
    /// another engine, another name, one cut short or with bytes over, a 12-bit page's length not its form's, a void page, states not the engine's, sections out of
    /// order: each refused in words, nothing read past its bytes.
    #[test]
    fn a_host_block_is_read_back_as_written_and_refused_where_it_is_not_this_engines() {
        let s = shape();
        let (bf, kv) = (|n: usize, x: u8| (0..n).map(|i| x ^ i as u8).collect::<Vec<u8>>(), s.groups[0].1[1].1);
        let raw = image(7, RAW, 0);
        let plain = image(9, 0, 3);
        assert_eq!(takes(&compact(&raw, kv).unwrap(), kv), (true, 0));
        assert_eq!((compact(&plain, kv).unwrap().len(), takes(&compact(&plain, kv).unwrap(), kv)), (512 + CHUNKS, (false, 3)));
        assert_eq!(compact(&image(1, VOID, 0), kv), None, "a void page is not kept");
        let sections = vec![(0, vec![bf(128, 1), compact(&plain, kv).unwrap()]), (1, vec![bf(32, 2)])];
        let states: Vec<u8> = (0..64).collect();
        let b = encode(&s, 77, &sections, Some(states.clone()));
        assert_eq!(b.form, Form::Lossless12);
        let d = decode(&s, 77, &b).unwrap();
        assert_eq!((d.groups(), d.section(0).unwrap()[0], d.section(1).unwrap()[0]), (3, &bf(128, 1)[..], &bf(32, 2)[..]));
        assert_eq!(expand(d.section(0).unwrap()[1], 512 + CHUNKS + 4096)[..512 + CHUNKS], plain[..512 + CHUNKS]);
        assert_eq!(d.states.unwrap(), vec![&states[..24], &states[24..]]);
        // a raw page keeps its slab; a block of group 1 alone, no states
        let b2 = encode(&s, 78, &[(0, vec![bf(128, 3), compact(&raw, kv).unwrap()])], None);
        assert_eq!(expand(decode(&s, 78, &b2).unwrap().section(0).unwrap()[1], raw.len()), raw);
        let refused = |b: &HostBlock, key: u128| decode(&s, key, b).unwrap_err();
        assert!(refused(&b, 78).contains("kept under"));
        let other = Shape { fingerprint: fingerprint(&[b"another"]), ..s.clone() };
        assert!(decode(&other, 77, &b).unwrap_err().contains("fingerprint"));
        let mut short = b.clone();
        short.bytes.truncate(b.bytes.len() - 1);
        assert!(refused(&short, 77).contains("bytes at"));
        let mut over = b.clone();
        over.bytes.push(0);
        assert!(refused(&over, 77).contains("left over"));
        let mut cut = b.clone();
        cut.states = Some(vec![0; 63]);
        assert!(refused(&cut, 77).contains("states of 63 bytes"));
        // a 12-bit page given the length of a raw one, though its page says it is not raw
        let long = encode(&s, 79, &[(0, vec![bf(128, 1), plain.clone()])], None);
        assert!(refused(&long, 79).contains("with its chunks"));
        let mut void = compact(&plain, kv).unwrap();
        void[32..36].copy_from_slice(&VOID.to_le_bytes());
        assert!(refused(&encode(&s, 80, &[(0, vec![bf(128, 1), void])], None), 80).contains("void"));
        let twice = encode(&s, 81, &[(1, vec![bf(32, 2)]), (1, vec![bf(32, 2)])], None);
        assert!(refused(&twice, 81).contains("each once, in order"));
        let mut odd = b.clone();
        odd.bytes[..8].copy_from_slice(b"notakvh1");
        assert!(refused(&odd, 77).contains("mark"));
        let bf_only = Shape { groups: vec![(1, vec![(0, RingForm::Bf16 { per: 64, values: true })])], ..s.clone() };
        assert!(decode(&bf_only, 77, &b).unwrap_err().contains("form"));
    }

    /// The executor's side of #569 with the kernels absent: a made-up GPU's pools (`Pages`, a full group and a sliding one, as `Dyn::page` makes them) and their
    /// blocks' bytes, a block's bytes the tokens it holds. A conversation's blocks are named as it runs; other sequences then take the pools' blocks, and each named
    /// block taken is said to be leaving with its blocks in every group (`take_leaving`), whose bytes go to the host tier as `host_out` sends them (`encode`), and the
    /// store keeps them. The conversation's next turn finds on the GPU only what is left by name, and with the host's blocks copied back the whole of its start
    /// (`fit_by`): it holds what the pools hold, takes blocks of its own for the rest (`hold_named`, `take_named`), their bytes copied in from the host (`decode`), and
    /// every entry a step at its end reads holds the tokens of a sequence that ran them and never lost a block. Its blocks are found by name afterwards as any are.
    #[test]
    fn a_conversations_blocks_that_left_the_pools_come_back_from_the_host() {
        let (slots, ctx, slack, window) = (3, 1024, 32, 48);
        let mut p = Pages::new(&[24, 24], &[None, Some(window + slack)], slots, ctx);
        p.host_keep(true);
        let s = Shape {
            fingerprint: fingerprint(&[b"pages"]),
            groups: vec![(1, vec![(0, RingForm::Bf16 { per: 4 * BLOCK, values: false })]), (1, vec![(1, RingForm::Bf16 { per: 4 * BLOCK, values: false })])],
            states: Vec::new(),
        };
        // the made-up GPU: each group's blocks' bytes (a token's 4 bytes at its place), written as a step writes them
        let mut gpu: [HashMap<u32, Vec<u8>>; 2] = Default::default();
        let write = |gpu: &mut [HashMap<u32, Vec<u8>>; 2], p: &Pages, slot: usize, from: usize, toks: &[u32]| {
            for (g, mem) in gpu.iter_mut().enumerate() {
                for (i, &t) in toks.iter().enumerate().skip(from) {
                    let blk = p.table(slot, g)[i / BLOCK];
                    if blk != 0 {
                        mem.entry(blk).or_insert_with(|| vec![0; 4 * BLOCK])[4 * (i % BLOCK)..4 * (i % BLOCK) + 4].copy_from_slice(&t.to_le_bytes());
                    }
                }
            }
        };
        let mut store = HostPages::new(1 << 20);
        // the copy out, before the step that writes a block taken: each leaving block's every group's bytes, kept by its name
        let out = |gpu: &[HashMap<u32, Vec<u8>>; 2], p: &mut Pages, store: &mut HostPages| -> usize {
            let leaving = p.take_leaving();
            for l in &leaving {
                let sections: Vec<(usize, Vec<Vec<u8>>)> = l.blocks.iter().map(|&(g, b)| (g, vec![gpu[g][&b].clone()])).collect();
                store.put(l.key, None, Part::Prompt, encode(&s, l.key, &sections, None)).unwrap();
            }
            leaving.len()
        };
        let toks = |seed: u32, n: usize| -> Vec<u32> { (0..n as u32).map(|i| 1 + (seed * 7919 + i * 104_729) % 4000).collect() };
        let root = crate::kv::block_root(0);
        // the conversation: 160 tokens in passes of 32, its full blocks named after each pass (as the scheduler does)
        let conv = toks(1, 160);
        let keys = crate::kv::block_names(root, &conv);
        for to in (32..=160).step_by(32) {
            assert!(p.grow(0, to));
            assert_eq!(out(&gpu, &mut p, &mut store), 0, "nothing leaves while there is room");
            write(&mut gpu, &p, 0, to - 32, &conv[..to]);
            for b in (to - 32) / BLOCK..to / BLOCK {
                p.name(0, b, keys[b]);
            }
        }
        p.release(0);
        // two other sequences take every block: the conversation's named blocks leave, each with its blocks in both groups where the group still held them
        let mut left = 0;
        for (slot, seed) in [(1, 2), (2, 3)] {
            let other = toks(seed, 176);
            for to in (32..=176).step_by(32) {
                if !p.grow(slot, to) {
                    break;
                }
                left += out(&gpu, &mut p, &mut store);
                write(&mut gpu, &p, slot, to - 32, &other[..to]);
            }
        }
        // (a chain loses its end first: the blocks kept on the host are its last ones, its start still the pools')
        let kept = keys.iter().filter(|&&k| store.contains(k)).count();
        assert!(left > 0 && kept == left && store.contains(keys[9]) && !store.contains(keys[0]), "{left} blocks left, {kept} kept");
        p.release(1);
        p.release(2);
        let gpu_only = p.fit(&keys, slack);
        // the next turn: the start found with the host's blocks, all ten of them
        let reach = |p: &Pages, store: &HostPages| {
            p.fit_by(&keys, slack, |g, i| {
                p.named(g, keys[i]).is_some() || store.peek(keys[i]).is_some_and(|b| decode(&s, keys[i], b).is_ok_and(|d| d.section(g).is_some()))
            })
        };
        let n = reach(&p, &store);
        assert!(gpu_only < n && n == 10, "{gpu_only} blocks on the GPU, {n} with the host's");
        let lacks = p.lacks(&keys, n, slack);
        assert!(p.hold_named(0, &keys, n, slack) && p.can_take(&lacks));
        let fresh = p.take_named(0, &keys, &lacks).unwrap();
        // (the blocks taken for them were free or named and no one's: those named leave, and go to the host before the copies are written)
        out(&gpu, &mut p, &mut store);
        for &(g, blk, i) in &fresh {
            let b = store.take(&[keys[i]]).pop().unwrap();
            let d = decode(&s, keys[i], &b).unwrap();
            gpu[g].insert(blk, d.section(g).unwrap()[0].to_vec());
        }
        // every entry a step at its end reads holds the tokens a sequence that never lost a block holds there
        for g in 0..2 {
            let from = if g == 0 { 0 } else { (n * BLOCK).saturating_sub(window) / BLOCK };
            for e in from..n {
                let blk = p.table(0, g)[e];
                let want: Vec<u8> = conv[e * BLOCK..(e + 1) * BLOCK].iter().flat_map(|t| t.to_le_bytes()).collect();
                assert!(blk != 0 && gpu[g][&blk] == want, "entry {e} of group {g}");
            }
        }
        // and the start is found by name on the GPU again, by another sequence after this one ends
        p.release(0);
        assert_eq!(p.adopt(1, &keys, slack), n * BLOCK);
        // a copy that did not land: its names taken off before the slot gives its blocks up, so that nothing finds them
        let mut q = Pages::new(&[24, 24], &[None, Some(window + slack)], slots, ctx);
        assert!(q.hold_named(0, &keys, 2, slack));
        let lacks = q.lacks(&keys, 2, slack);
        let got = q.take_named(0, &keys, &lacks).unwrap();
        assert_eq!((got.len(), q.fit(&keys, slack)), (4, 2));
        q.forget(&got.iter().map(|x| (x.0, x.1)).collect::<Vec<_>>());
        q.release(0);
        assert_eq!((q.fit(&keys, slack), q.take_gone(), q.free(0).0), (0, Vec::new(), 23));
    }
}
