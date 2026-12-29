//! What pictures the Metal backend reads: the parts of a description's vision tower, each in words (`parts`), those it has kernels for (`RUNS`) and those it
//! lacks. As `takes` it reads descriptions alone, so every system's build answers it. Its tests hold every tower of the recorded releases, made small, to the CPU
//! reference stage by stage and whole (a Mac's build), and a part that none of them has is not named in `RUNS`.
use crate::ffi::{err, Result};
use crate::runtime::describe::Described;
use crate::runtime::kinds::{Block, Body, ImagePositions, IndexForm, Mixer, PatchEmbed, Residual, Rope, TowerDesc, TowerMixer, TowerOut, VisionDesc};

/// The parts of a tower the backend runs, each held to the CPU reference in a small tower that has it.
pub const RUNS: &[&str] = &[
    "patches with an RMS norm",
    "patches with a LayerNorm",
    "patches with a bias",
    "patches with a bias and an RMS norm",
    "a tile's learned places",
    "learned places by bucket",
    "a table of places resized across",
    "a table of places resized with a first row",
    "a table of places resized smoothly",
    "a table of places cut to the picture",
    "a table of places held at its edge",
    "a table of places read at its corners",
    "rows before the picture's",
    "attention with normed heads",
    "attention of fewer keys than queries",
    "attention with a clamped MLP",
    "attention of one product",
    "a tower's routed experts",
    "attention turned by the row and the column in turn",
    "a gated convolution over the picture",
    "plain attention",
    "a window merged to a row",
    "attention over windows",
    "attention turned by the column and the row",
    "attention with layer scales",
    "attention with RMS norms and no biases",
    "attention turned by three axes",
    "rows through an MLP",
    "a merging product before the MLP",
    "a norm of a block's row",
    "a second last norm",
    "a last RMS norm",
    "an MLP with no norm before it",
    "a norm of the rows for the text",
    "rows through windows of queries",
    "rows through an adapter",
    "rows through a merger, a line's end after each line",
    "rows shuffled to blocks",
    "rows through a convolution and a gated MLP",
    "rows by a page's route",
    "a page's fine route",
    "a page's router",
    "rows through two convolutions",
    "rows through an MLP a patch and one a block",
    "rows for the text's later layers",
    "a picture laid out as lines of squares",
    "a tower before the tower",
    "rows beside the first tower's",
];

/// The most patches in one go of a picture read as squares that know nothing of one another (its tiles, its crops): the rest go after them.
pub const AT_ONCE: usize = 8192;

/// The most patches the vision tower of the model `d` reads in one go: a whole picture of the most pixels, or `AT_ONCE` of its squares, or the largest of them;
/// one square alone where a tower goes before the layers.
pub fn most(d: &Described) -> usize {
    let whole = crate::plan::sizing::most_patches(d);
    let Some(t) = &d.tower else { return whole };
    let square = |side: usize| (side / t.patches.patch.max(1)).pow(2);
    if let Some(v) = &t.views {
        return square(v.whole.max(v.side));
    }
    let any = |largest: usize| AT_ONCE.max(largest);
    match (&t.crops, &t.slices, &t.tiles) {
        (Some(c), ..) => any(square(c.whole.max(c.side))),
        (_, Some(s), _) => whole.min(any(2 * square(s.scale))),
        (.., Some(x)) if x.grids.is_empty() => any(square(x.side)),
        (.., Some(x)) => whole.min(any(square(x.side))),
        _ => whole,
    }
}

/// The parts of the tower of stages `t`, each once.
pub fn parts(t: &TowerDesc) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    let mut put = |is: bool, what: &'static str| {
        if is && !out.contains(&what) {
            out.push(what);
        }
    };
    put(t.views.is_some(), "a picture laid out as lines of squares");
    put(
        true,
        match t.embed {
            PatchEmbed::LinearRms { .. } => "patches with an RMS norm",
            PatchEmbed::LinearNorm { .. } => "patches with a LayerNorm",
            PatchEmbed::LinearBias => "patches with a bias",
            PatchEmbed::BiasRms { .. } => "patches with a bias and an RMS norm",
            PatchEmbed::BiasPositions { .. } => "a tile's learned places",
            PatchEmbed::BiasBuckets { .. } => "learned places by bucket",
            PatchEmbed::LinearTable { .. } => "a table of places resized across",
            PatchEmbed::BiasTable { .. } => "a table of places resized with a first row",
            PatchEmbed::BiasSmooth { .. } => "a table of places resized smoothly",
            PatchEmbed::LinearCropTable { .. } => "a table of places cut to the picture",
            PatchEmbed::LinearEdgeTable { .. } => "a table of places held at its edge",
            PatchEmbed::Deep(_) => "a tower before the tower",
        },
    );
    put(t.embed.prefix() > 0, "rows before the picture's");
    for l in &t.layers {
        match l.mixer {
            TowerMixer::Attention { heads, kv_heads, .. } => {
                put(true, "attention with normed heads");
                put(kv_heads < heads, "attention of fewer keys than queries");
            }
            TowerMixer::Clamped { .. } => put(true, "attention with a clamped MLP"),
            TowerMixer::Fused { experts, .. } => {
                put(true, "attention of one product");
                put(experts.is_some(), "a tower's routed experts");
            }
            TowerMixer::Axial { .. } => put(true, "attention turned by the row and the column in turn"),
            TowerMixer::GatedConv { .. } => put(true, "a gated convolution over the picture"),
            TowerMixer::Plain { .. } => put(true, "plain attention"),
            TowerMixer::WindowMerge { .. } => put(true, "a window merged to a row"),
            TowerMixer::Windowed { theta, window, .. } => {
                put(window > 0, "attention over windows");
                put(theta != 0.0, "attention turned by the column and the row");
                put(window == 0 && theta == 0.0, "plain attention");
            }
            TowerMixer::Scaled { .. } => put(true, "attention with layer scales"),
            TowerMixer::Slim { .. } => put(true, "attention with RMS norms and no biases"),
            TowerMixer::Triaxial { .. } => put(true, "attention turned by three axes"),
        }
    }
    match &t.projector {
        TowerOut::Mlp(p) => {
            put(true, "rows through an MLP");
            put(p.merging, "a merging product before the MLP");
            put(p.merged_norm.is_some(), "a norm of a block's row");
            put(p.post_norm.is_some(), "a second last norm");
            put(p.post_rms.is_some(), "a last RMS norm");
            put(p.bare, "an MLP with no norm before it");
            put(p.out_rms.is_some(), "a norm of the rows for the text");
        }
        TowerOut::Windows(w) => {
            put(true, "rows through windows of queries");
            put(w.taps.len() > 1, "rows for the text's later layers");
        }
        TowerOut::Adapter(_) => put(true, "rows through an adapter"),
        TowerOut::Merger(_) => put(true, "rows through a merger, a line's end after each line"),
        TowerOut::Shuffle(_) => put(true, "rows shuffled to blocks"),
        TowerOut::Downsample(_) => put(true, "rows through a convolution and a gated MLP"),
        TowerOut::Routes(g) => {
            put(true, "rows by a page's route");
            put(g.fine.is_some(), "a page's fine route");
            put(g.router.is_some(), "a page's router");
            put(!g.taps.is_empty(), "rows for the text's later layers");
        }
        TowerOut::Convs(_) => put(true, "rows through two convolutions"),
        TowerOut::Twofold(_) => put(true, "rows through an MLP a patch and one a block"),
        TowerOut::Beside(_) => put(true, "rows beside the first tower's"),
    }
    out
}

/// The parts of the vision transformer `v`.
pub fn vit_parts(v: &VisionDesc) -> Vec<&'static str> {
    let mut out = vec!["a table of places read at its corners", "plain attention", "rows through an MLP"];
    if !v.deep.is_empty() {
        out.push("rows for the text's later layers");
    }
    out
}

/// Whether the backend runs a tower of these parts, or which of them it lacks, in words.
pub fn runs(parts: &[&str]) -> Result<()> {
    let lacks: Vec<&str> = parts.iter().copied().filter(|p| !RUNS.contains(p)).collect();
    if lacks.is_empty() {
        return Ok(());
    }
    err(format!("a Mac's GPU does not read this model's pictures yet: its vision tower has {}", lacks.join(" and ")))
}

/// The memory `patches` patches take on their way through the vision tower of the model `d`, beside its weights: every buffer `tower` makes for them, all of f32
/// (a buffer nothing holds any more is written again, so each kind of row is counted by how many are held at once).
pub fn room(d: &Described, patches: usize) -> u64 {
    let each = match (&d.tower, &d.desc.vision) {
        (Some(t), _) => patch_room(t),
        (None, Some(v)) => vit_room(v),
        (None, None) => 0,
    };
    (each * (patches + d.tower.as_ref().map_or(0, ahead))) as u64
}

/// The learned rows the layers of the tower `t` read before a picture's patches.
fn ahead(t: &TowerDesc) -> usize {
    match t.embed {
        PatchEmbed::LinearCropTable { prefix, .. } => prefix,
        PatchEmbed::LinearEdgeTable { class, .. } => class as usize,
        _ => 0,
    }
}

/// The bytes a patch of the tower `t` takes on its way.
pub fn patch_room(t: &TowerDesc) -> usize {
    let own = |l: &crate::runtime::kinds::TowerLayer| if let TowerMixer::Slim { width, .. } = l.mixer { width } else { 0 };
    let wide = t.layers.iter().map(own).max().unwrap_or(0).max(t.hidden);
    let inter = t.layers.iter().map(|l| l.inter).max().unwrap_or(0);
    let sets = t.set_layers().map_or(1, |s| s.len());
    if let PatchEmbed::Deep(s) = &t.embed {
        // (the first tower's rows, a half more of them where windows go past an edge, and a convolution's nine side by side; then the layers', of a patch in
        // sixteen and the class's)
        let first = rows_room(s.hidden, s.inter, t.patches.dim(), 9 * s.neck, 1) * 3 / 2;
        return first + rows_room(wide, inter, 0, 2 * wide.max(t.projector.out()), 1) / 4;
    }
    // (a page read by both routes until its router has seen all of it)
    let routes = if matches!(&t.projector, TowerOut::Routes(g) if g.router.is_some()) { 2 } else { 1 };
    rows_room(wide, inter, t.patches.dim(), t.projector.out(), sets * routes)
}

/// The bytes a patch of the vision transformer `v` takes on its way.
pub fn vit_room(v: &VisionDesc) -> usize {
    rows_room(v.hidden, v.inter, v.patch_dim(), v.out.max(v.mid), v.sets())
}

/// A patch's rows of a tower `wide` values wide: twelve of them at once in a layer (what goes in, normed, its queries, keys and values, those normed or put in
/// their windows' order, what comes out), three of its feed-forward's `inter`, its `dim` pixels, and the projector's, two to a patch and one a set to a block.
fn rows_room(wide: usize, inter: usize, dim: usize, out: usize, sets: usize) -> usize {
    4 * (12 * wide + 3 * inter + dim + 2 * out + (sets * out).div_ceil(4))
}

/// How a picture's rows go into the text.
#[derive(Clone, Debug, PartialEq)]
pub struct Way {
    /// The text's rows turn by three positions a token (`kinds::Rope::mrope`); else by their places in the sequence.
    pub turned: bool,
    /// The layers of the text its sets of rows go before, the first of them the text's first, its tokens' rows taken out; None: the one set is written over its
    /// tokens' embeddings, before their norm.
    pub before: Option<Vec<usize>>,
}

/// What each refusal of `way` begins with.
const NOT_READ: &str = "a Mac's GPU does not read this model's pictures yet: ";

/// How the pictures of the model `d` are read by the Metal backend; None: a model with no tower. Refused in words where a part of the tower, the rows' positions
/// or the layers they go before are none it runs.
pub fn way(d: &Described) -> Result<Option<Way>> {
    let (turned, before, out) = match (&d.tower, &d.desc.vision) {
        (Some(t), _) => {
            runs(&parts(t))?;
            let turned = match t.splice.positions {
                ImagePositions::Sequence | ImagePositions::Lines => false,
                ImagePositions::Canvas | ImagePositions::Rows | ImagePositions::Grid => true,
                ImagePositions::Pages { .. } => return err(format!("{NOT_READ}they are pages, and a page's rows turn by the page's own place")),
            };
            (turned, t.set_layers(), t.projector.out())
        }
        (None, Some(v)) => {
            runs(&vit_parts(v))?;
            (true, (!v.deep.is_empty()).then(|| (0..v.sets()).collect()), v.out)
        }
        (None, None) => return Ok(None),
    };
    if out != d.desc.hidden {
        return err(format!("a vision tower whose rows are {out} wide, where the text's are {}", d.desc.hidden));
    }
    let ropes: Vec<&Rope> = d.desc.blocks.iter().filter_map(rope).collect();
    if turned && (ropes.is_empty() || ropes.iter().any(|r| r.mrope.is_none())) {
        return err(format!("{NOT_READ}their rows turn by three positions, and a rotary of its text has one"));
    }
    if turned && d.desc.blocks.iter().any(by_place) {
        return err(format!("{NOT_READ}their rows turn by three positions, and its text scales its queries by one"));
    }
    if turned && d.desc.blocks.iter().any(by_regions) {
        return err(format!("{NOT_READ}their rows turn by three positions, and an indexer of its text turns by one"));
    }
    if d.desc.embed.per_layer.is_some() {
        return err(format!("{NOT_READ}each layer of its text has an input of its own made of the token, and a picture's rows are of no token"));
    }
    if let Some(at) = &before {
        // (the sets go into a residual of one row a token, which nothing at the embedding is made of)
        let plain = |b: &Block| {
            let own = matches!(&b.body, Body::Mixer(Mixer::Attention(a)) if a.v_res);
            !own && !matches!(b.residual, Residual::Streams(_) | Residual::GatedStreams(_)) && (at.len() == 1 || !matches!(b.residual, Residual::DepthMix(_)))
        };
        let embed = &d.desc.embed;
        if at.first() != Some(&0) || embed.streams > 1 || embed.ngram.is_some() || !d.desc.blocks.iter().all(plain) {
            return err(format!("{NOT_READ}their rows go in after the embedding, which other layers of its text are made of"));
        }
        if at.len() > 1 && d.looped.is_some() {
            return err(format!("{NOT_READ}their rows go in before later layers of a text whose layers run more than once"));
        }
    }
    Ok(Some(Way { turned, before }))
}

/// Whether a block's attention scales what it asks by its token's place in the sequence.
fn by_place(b: &Block) -> bool {
    match &b.body {
        Body::Mixer(Mixer::Attention(a)) => a.q_pos_scale.is_some() || a.log_scale.is_some(),
        Body::Mixer(Mixer::Mla(m)) => m.pos_scale || m.indexer.as_ref().is_some_and(|x| x.pos_scale),
        _ => false,
    }
}

/// Whether a block's attention chooses closed regions of the sequence, by keys that turn on a table of the indexer's own of one position a token.
fn by_regions(b: &Block) -> bool {
    matches!(&b.body, Body::Mixer(Mixer::Attention(a)) if a.indexer.as_ref().is_some_and(|x| matches!(x.form, IndexForm::Regions { .. })))
}

/// The rotary of a block's attention.
fn rope(b: &Block) -> Option<&Rope> {
    match &b.body {
        Body::Mixer(Mixer::Attention(a)) => a.rope.as_ref(),
        Body::Mixer(Mixer::Mla(m)) => m.rope.as_ref(),
        _ => None,
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::runtime::describe::{Described, VisionRoles};
    use crate::runtime::kinds::{PageRouter, TowerExperts};
    use std::collections::BTreeMap;

    /// A small tower: its name (the first release that has it), what it is and its roles.
    pub enum Small {
        Stages(TowerDesc),
        Vit(VisionDesc),
    }

    impl Small {
        pub fn parts(&self) -> Vec<&'static str> {
            match self {
                Small::Stages(t) => parts(t),
                Small::Vit(v) => vit_parts(v),
            }
        }

        /// The values of a patch.
        pub fn dim(&self) -> usize {
            match self {
                Small::Stages(t) => t.patches.dim(),
                Small::Vit(v) => v.patch_dim(),
            }
        }

        /// The room a plan keeps for `patches` of its patches.
        pub fn room(&self, patches: usize) -> usize {
            match self {
                Small::Stages(t) => patch_room(t) * (patches + ahead(t)),
                Small::Vit(v) => vit_room(v) * patches,
            }
        }

        fn said(&self) -> String {
            match self {
                Small::Stages(t) => format!("{t:?}"),
                Small::Vit(v) => format!("{v:?}"),
            }
        }
    }

    /// The width of a small tower's rows for the text, its projectors' own widths, and a feed-forward's.
    const OUT: usize = 48;
    const MID: usize = 80;
    const INTER: usize = 96;

    /// `t` made small: a layer of each mixer it has and its last, two heads of the release's own size (four over two key heads where
    /// they share them), a table of eight places a side (a tile's as many as two
    /// blocks of its largest take), windows of two blocks. Every kind and every number that is not a size is the release's.
    fn stages(mut t: TowerDesc, roles: &VisionRoles) -> (TowerDesc, VisionRoles) {
        let mut keep: Vec<usize> = Vec::new();
        for (l, x) in t.layers.iter().enumerate() {
            if l + 1 == t.layers.len() || !keep.iter().any(|&k| t.layers[k].mixer == x.mixer) {
                keep.push(l);
            }
        }
        if keep.len() == 1 && t.layers.len() > 1 {
            keep.insert(0, 0);
        }
        let after = |n: usize| keep.iter().filter(|&&k| k < n).count();
        let old = t.hidden;
        let head = t.layers.iter().find_map(|l| match l.mixer {
            TowerMixer::Attention { heads, .. }
            | TowerMixer::Plain { heads, .. }
            | TowerMixer::WindowMerge { heads, .. }
            | TowerMixer::Windowed { heads, .. }
            | TowerMixer::Axial { heads, .. }
            | TowerMixer::Clamped { heads, .. }
            | TowerMixer::Fused { heads, .. }
            | TowerMixer::Scaled { heads, .. }
            | TowerMixer::Triaxial { heads, .. } => Some(old / heads),
            TowerMixer::Slim { heads, width, .. } => Some(width / heads),
            TowerMixer::GatedConv { .. } => None,
        });
        let head = head.unwrap_or(32);
        // (four query heads over two key heads where they share them: over one, each would have the right key head whatever the grouping)
        let shared = t.layers.iter().any(|l| matches!(l.mixer, TowerMixer::Attention { heads, kv_heads, .. } if kv_heads < heads));
        let many = if shared { 4 } else { 2 };
        t.hidden = many * head;
        for l in &mut t.layers {
            l.inter = INTER;
            match &mut l.mixer {
                TowerMixer::Attention { heads, kv_heads, .. } => (*heads, *kv_heads) = (many, if kv_heads < heads { 2 } else { many }),
                TowerMixer::Plain { heads, .. }
                | TowerMixer::Axial { heads, .. }
                | TowerMixer::Clamped { heads, .. }
                | TowerMixer::Scaled { heads, .. }
                | TowerMixer::Triaxial { heads, .. }
                | TowerMixer::WindowMerge { heads, .. } => *heads = 2,
                TowerMixer::Windowed { heads, window, .. } => (*heads, *window) = (2, if *window > 0 { 2 * t.patches.merge } else { 0 }),
                TowerMixer::Fused { heads, experts, .. } => {
                    *heads = 2;
                    if let Some(TowerExperts { count, picks, .. }) = experts {
                        (*count, *picks) = (6.min(*count), 3.min(*picks));
                    }
                }
                TowerMixer::Slim { heads, width, .. } => {
                    // (heads of a width of their own: rows of another)
                    if *width != old {
                        t.hidden = 2 * head + 32;
                    }
                    (*heads, *width) = (2, 2 * head);
                }
                TowerMixer::GatedConv { .. } => {}
            }
        }
        t.layers = keep.iter().map(|&k| t.layers[k]).collect();
        let tile = match &mut t.projector {
            TowerOut::Mlp(p) => {
                (p.hidden, p.out) = (if p.merging { OUT } else { MID }, OUT);
                8
            }
            TowerOut::Windows(w) => {
                (w.heads, w.inter, w.out) = (2, INTER, OUT);
                w.taps.iter_mut().for_each(|x| x.after = after(x.after));
                2 * w.window
            }
            TowerOut::Adapter(a) => {
                (a.hidden, a.out) = (MID, OUT);
                8
            }
            TowerOut::Merger(g) => {
                (g.hidden, g.out) = (MID, OUT);
                8
            }
            TowerOut::Shuffle(g) => {
                (g.hidden, g.out) = (MID, OUT);
                8
            }
            TowerOut::Downsample(g) => {
                (g.inter, g.out) = (INTER, OUT);
                8
            }
            TowerOut::Routes(g) => {
                g.out = OUT;
                g.taps.iter_mut().for_each(|x| x.after = after(x.after));
                if let Some(PageRouter { hidden, .. }) = &mut g.router {
                    *hidden = 16;
                }
                2 * g.block.max(g.fine.unwrap_or(1))
            }
            TowerOut::Convs(c) => {
                (c.mid, c.wide, c.out) = (40, 56, OUT);
                8
            }
            TowerOut::Twofold(g) => {
                (g.hidden, g.out) = (MID, OUT);
                8
            }
            TowerOut::Beside(b) => {
                b.out = OUT;
                8
            }
        };
        match &mut t.embed {
            PatchEmbed::BiasPositions { side }
            | PatchEmbed::BiasBuckets { side }
            | PatchEmbed::LinearTable { side, .. }
            | PatchEmbed::BiasTable { side }
            | PatchEmbed::BiasSmooth { side }
            | PatchEmbed::LinearEdgeTable { side, .. }
            | PatchEmbed::LinearCropTable { side, .. } => *side = tile,
            // (four layers, every second over the whole square; windows that go past its edges; tables of other sizes than most of the squares)
            PatchEmbed::Deep(s) => {
                let head = s.hidden / s.heads;
                (s.hidden, s.heads, s.inter, s.layers, s.every, s.window, s.side) = (2 * head, 2, INTER, 4, 2, 3, tile);
                (s.neck, s.mid, s.table) = (24, 40, 3);
            }
            PatchEmbed::LinearRms { .. } | PatchEmbed::BiasRms { .. } | PatchEmbed::LinearNorm { .. } | PatchEmbed::LinearBias => {}
        }
        let blocks = keep.iter().map(|&k| roles.blocks[k].clone()).collect();
        (t, VisionRoles { own: roles.own.clone(), blocks })
    }

    /// `v` made small likewise: three layers, two of them read for the text's later layers where it reads any.
    fn vit(mut v: VisionDesc, roles: &VisionRoles) -> (VisionDesc, VisionRoles) {
        let head = v.hidden / v.heads;
        (v.blocks, v.hidden, v.heads, v.inter, v.out, v.mid, v.table) = (3, 2 * head, 2, INTER, OUT, MID, 8);
        v.deep = (0..v.deep.len().min(2)).collect();
        (v, VisionRoles { own: roles.own.clone(), blocks: roles.blocks[..3].to_vec() })
    }

    /// Every tower of the recorded releases made small, each once, by the first release that has it.
    pub fn small() -> Vec<(String, Small, VisionRoles)> {
        let engine = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut out: Vec<(String, Small, VisionRoles)> = Vec::new();
        for (name, c) in crate::addfamily::fixture_configs(engine).expect("the fixtures' configs") {
            let Ok(d) = crate::runtime::describe::describe(&c) else { continue };
            let Described { tower, vision: Some(roles), desc, .. } = d else { continue };
            let (t, roles) = match (tower, desc.vision) {
                (Some(t), _) => {
                    let (t, r) = stages(t, &roles);
                    (Small::Stages(t), r)
                }
                (None, Some(v)) => {
                    let (v, r) = vit(v, &roles);
                    (Small::Vit(v), r)
                }
                _ => continue,
            };
            // (one tower of each form: its place in the text and its tokens are not the tower's)
            let form = |s: &Small| {
                let mut said = s.said();
                if let Some(at) = said.find("splice:") {
                    said.truncate(at);
                }
                (said, s.parts())
            };
            if !out.iter().any(|(_, s, _)| form(s) == form(&t)) {
                out.push((name.trim_start_matches("headers/").trim_end_matches(".json").to_string(), t, roles));
            }
        }
        out
    }

    /// Which small models that read images do so on a Mac's GPU, and how their rows go into the text (`way`), each that does not with why; and that the ways the
    /// check on a Mac holds (`seen`) are each one of a model's whose text runs there.
    #[cfg(feature = "dev")]
    #[test]
    fn the_small_models_that_read_pictures_are_named() {
        let (mut ways, mut faults) = (Vec::new(), 0);
        for case in crate::logits::SEEING {
            let dir = std::env::temp_dir().join(format!("glyd-metal-ways-{case}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            crate::logits::seeing(case, &dir).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            let c = crate::runtime::config::ModelConfig::load(&dir).unwrap();
            let d = crate::runtime::describe::describe_dir_of(&dir, &c).unwrap().0;
            std::fs::remove_dir_all(&dir).unwrap();
            let index: Vec<String> = d.desc.blocks.iter().filter_map(forms).collect();
            match (super::super::takes::runs_all(&d), way(&d)) {
                (Ok(()), Ok(Some(w))) => {
                    println!("WAY {case} | {w:?} | {:?}", index.first());
                    faults += refused(&d, w.turned);
                    ways.push(w);
                }
                (Err(e), w) => println!("WAY {case} | its text: {} | its pictures: {w:?}", e.msg),
                (_, Err(e)) => println!("WAY {case} | {}", e.msg),
                (_, Ok(None)) => panic!("{case}: no tower"),
            }
        }
        let of = |f: &dyn Fn(&Way) -> bool| ways.iter().filter(|w| f(w)).count();
        let kinds = [of(&|w| w.turned), of(&|w| !w.turned), of(&|w| w.before.is_none()), of(&|w| w.before.as_ref().is_some_and(|b| b.len() > 1))];
        assert!(kinds.iter().all(|&n| n > 0), "turned by three positions, by one, over the embeddings, before later layers: {kinds:?}");
        assert!(faults > 0, "no text of three positions whose queries are scaled was refused");
    }

    /// `d`, whose pictures are read, is refused where its text is given what a picture's rows do not go with; how many of these it has the place for.
    #[cfg(feature = "dev")]
    fn refused(d: &Described, turned: bool) -> usize {
        type Fault = fn(&mut Described) -> bool;
        fn attention(d: &mut Described, f: fn(&mut crate::runtime::kinds::Attn)) -> bool {
            let mut has = false;
            for b in &mut d.desc.blocks {
                if let Body::Mixer(Mixer::Attention(a)) = &mut b.body {
                    f(a);
                    has = true;
                }
            }
            has
        }
        let faults: [(Fault, &str); 2] = [
            (|d| attention(d, |a| a.q_pos_scale = Some((2048.0, 0.1))), "its text scales its queries by one"),
            (|d| attention(d, |a| a.rope.iter_mut().for_each(|r| r.mrope = None)), "a rotary of its text has one"),
        ];
        let mut n = 0;
        for (fault, want) in faults.iter().filter(|_| turned) {
            let mut of = d.clone();
            if fault(&mut of) {
                let e = way(&of).unwrap_err().msg;
                assert!(e.starts_with(NOT_READ) && e.contains(want), "{e}");
                n += 1;
            }
        }
        n
    }

    /// An attention's indexer, in words.
    #[cfg(feature = "dev")]
    fn forms(b: &Block) -> Option<String> {
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => a.indexer.as_ref().map(|x| format!("{:?} of {}", x.form, x.block)),
            Body::Mixer(Mixer::Mla(a)) => a.indexer.as_ref().map(|x| format!("{:?} of {}, latent", x.form, x.block)),
            _ => None,
        }
    }

    /// Every recorded release with a tower: whether a Mac's GPU reads its pictures, or why not (its text aside).
    #[test]
    fn the_releases_whose_pictures_are_read_are_named() {
        let engine = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let (mut read, mut not) = (0, 0);
        for (name, c) in crate::addfamily::fixture_configs(engine).expect("the fixtures' configs") {
            let Ok(d) = crate::runtime::describe::describe(&c) else { continue };
            if let Some(why) = &d.blind {
                println!("RELEASE {name} | blind: {why}");
            }
            match way(&d) {
                Ok(None) => {}
                Ok(Some(w)) => {
                    read += 1;
                    println!("RELEASE {name} | reads | {w:?} | {} MB a picture", room(&d, most(&d)) >> 20);
                }
                Err(e) => {
                    not += 1;
                    println!("RELEASE {name} | {}", e.msg);
                }
            }
        }
        println!("{read} releases' pictures are read, {not} are not");
        assert!(read > 0);
    }

    /// Every part the backend says it runs is one of a small tower that its checks hold (`pictured`): with none of them its check would hold nothing. The others are
    /// named, and refused in words.
    #[test]
    fn a_towers_parts_are_named_and_each_is_one_of_a_small_tower() {
        let mut with = BTreeMap::<&str, usize>::new();
        let (mut ran, mut refused) = (0, 0);
        for (name, t, _) in small() {
            let of = t.parts();
            println!("TOWER {name} | {} | {}", if runs(&of).is_ok() { "runs" } else { "refused" }, of.join("; "));
            match runs(&of) {
                Ok(()) => {
                    ran += 1;
                    of.iter().for_each(|p| *with.entry(p).or_default() += 1);
                }
                Err(e) => {
                    refused += 1;
                    assert!(e.msg.contains("its vision tower has ") && of.iter().any(|p| e.msg.contains(p)), "{}", e.msg);
                }
            }
        }
        println!("{ran} small towers run, {refused} refused");
        for p in RUNS {
            println!("PART {p}: {} small towers", with.get(p).copied().unwrap_or(0));
        }
        let none: Vec<_> = RUNS.iter().filter(|p| !with.contains_key(*p)).collect();
        assert!(none.is_empty(), "no small tower has {none:?}");
        assert!(ran >= 15, "{ran} small towers");
    }
}
