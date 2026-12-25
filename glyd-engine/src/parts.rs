//! The layout each kind of part of a model is held in at a level (`Parts`): the routed experts and the feed-forwards at the level's bits, attention and everything else at more, where a
//! level is split so. The feed-forwards are most of a model's weights; the rest is what every token reads whatever it is, and a small share. A part is what a matrix is by its block's kind and
//! its role there (`Part`), never a layer's number or a model's name. One table for the packer (src/pack.rs), the planner (src/plan.rs, src/costs.rs) and the loader (src/dynamic/mod.rs
//! `load_part`, src/dynamic/experts.rs `held`), so that what is planned is what is saved and loaded.

use crate::ffi::{err, Result};
use crate::runtime::config::ModelConfig;
use crate::runtime::kinds::{Block, Body, Ffn, Mixer};
use crate::support::Family;
use crate::weights::Layout;
use std::collections::BTreeMap;

/// What a matrix of a model is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// A routed expert's matrices.
    Experts,
    /// The other matrices of a block of experts: the shared expert's, a latent's own projections.
    Shared,
    /// A dense feed-forward's.
    Mlp,
    /// Those of an attention over the context, its gate's and its indexer's with them.
    Attention,
    /// A recurrent mixer's: Mamba-2's, a linear attention's, a short convolution's.
    Recurrent,
    Embedding,
    /// The LM head, where it is not the embedding.
    Head,
    /// None of these: an n-gram embedding's, the residual streams', a draft head's own projections.
    Other,
}

/// The parts a table names, in the order it says them.
const NAMED: [(Part, &str); 7] = [
    (Part::Experts, "experts"),
    (Part::Shared, "shared"),
    (Part::Mlp, "mlp"),
    (Part::Attention, "attention"),
    (Part::Recurrent, "recurrent"),
    (Part::Embedding, "embedding"),
    (Part::Head, "head"),
];

impl Part {
    /// What the tensor of the role `role` in the block `b` is a part of.
    pub fn of(b: &Block, role: &str) -> Part {
        match &b.body {
            _ if b.residual.roles().contains(&role) => Part::Other,
            Body::Ffn(Ffn::Moe(_)) if role.starts_with("experts_") => Part::Experts,
            Body::Ffn(Ffn::Moe(_)) => Part::Shared,
            Body::Ffn(Ffn::Mlp(_)) => Part::Mlp,
            Body::Mixer(Mixer::Attention(_) | Mixer::Mla(_) | Mixer::Compressed(_)) => Part::Attention,
            Body::Mixer(Mixer::Linear(_) | Mixer::Mamba2(_) | Mixer::ShortConv(_)) => Part::Recurrent,
            Body::Ngram(_) | Body::PerLayer(_) => Part::Other,
        }
    }
}

/// What a matrix of the tensors `members` is a part of, by `of` (`Described::parts`): the first of them it names, where each is read as stored, turned, from two halves or as rows of a stack.
pub fn of_members<'a>(of: &BTreeMap<String, Part>, members: impl IntoIterator<Item = &'a String>) -> Part {
    members.into_iter().find_map(|m| of.get(tensor_of(m)).copied()).unwrap_or(Part::Other)
}

/// The release's tensor that the member `m` of a matrix is read from: an expert's rows of a stack of them all are of the stack.
fn tensor_of(m: &str) -> &str {
    use crate::weights::{member_halves, member_rows, member_turned};
    let m = member_halves(m).unwrap_or(m);
    let m = member_turned(m).unwrap_or(m);
    member_rows(m).map_or(m, |(t, _, _)| t)
}

/// Whether the level `level` of a model of `family` holds the routed experts and the feed-forwards alone at its bits and everything else at six: the one line that says which levels are split
/// so, and for which models. A model of the family with neither (its layers all mixers) is all at six bits there.
fn splits(family: Family, level: Layout) -> bool {
    matches!(level, Layout::Int4 | Layout::Hummingbird) && family == Family::NemotronH
}

/// The layout of each part of a model at a level: a layout for some kinds of part, and one for everything else.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Parts {
    own: [Option<Layout>; NAMED.len()],
    rest: Layout,
}

impl Parts {
    /// Every part at `layout`.
    pub fn all(layout: Layout) -> Parts {
        Parts { own: [None; NAMED.len()], rest: layout }
    }

    /// The parts of a model of `family` at `level`, `experts`: whether it has routed experts. Where the level is split (`splits`), the routed experts and the feed-forwards at the level and the
    /// rest in six-bit codes: that is a small share of the weights, and most of what four bits move a model's scores comes from it. A checkpoint trained to four bits (`Int4H`) is held as it
    /// was trained, whole. A development build's GLYD_ENGINE_PARTS (`parse`) says another table for any model at a block level, and for one with routed experts at hummingbird.
    pub fn of(family: Family, experts: bool, level: Layout) -> Parts {
        let block = matches!(level, Layout::Int6 | Layout::Int5 | Layout::Int4);
        if !block && !(experts && level == Layout::Hummingbird) {
            return Parts::all(level);
        }
        if let Some(said) = crate::tune!("GLYD_ENGINE_PARTS") {
            return Parts::parse(&said, level).unwrap_or_else(|e| panic!("GLYD_ENGINE_PARTS: {}", e.msg));
        }
        match splits(family, level) {
            true => Parts::all(Layout::Int6).with(Part::Experts, level).with(Part::Mlp, level),
            false => Parts::all(level),
        }
    }

    /// `of` the model of a config.json: whether it has routed experts by its description (a model no builder takes has none that is known).
    pub fn of_config(m: &ModelConfig, level: Layout) -> Parts {
        let table = |experts| m.family().map_or(Parts::all(level), |f| Parts::of(f, experts, level));
        table(table(true).one().is_none() && crate::runtime::describe::describe_config(m).is_ok_and(|d| !d.routed_experts().is_empty()))
    }

    /// The table a saved directory's packs were made by, from its glyd.json (`manifest`, `level`: `weights::v7_manifest`'s), each pack's layout its own entry's or the level's, and `of`, what each
    /// tensor is a part of. None where the packs of one kind are not all in one layout: no table says that.
    pub fn held(manifest: &glyd_gpu::json::Value, level: Layout, of: &BTreeMap<String, Part>) -> Option<Parts> {
        use glyd_gpu::json::Value;
        let saved: BTreeMap<&str, Part> = of.iter().map(|(n, &p)| (crate::qwen35::Pack35::saved(n), p)).collect();
        let (mut own, mut rest) = ([None; NAMED.len()], None);
        for (key, entry) in manifest.get("packs").and_then(Value::as_object).unwrap_or(&[]) {
            let layout = match entry.get("layout").and_then(Value::as_str) {
                None => level,
                // (a row layout holds the same bits a weight as the block layout of its name: a kind of part may have both)
                Some(name) => crate::weights::entry_layout(name).map(|l| match l.row_bits() {
                    Some(4) => Layout::Int4,
                    Some(5) => Layout::Int5,
                    Some(6) => Layout::Int6,
                    _ => l,
                })?,
            };
            let part = saved.get(key.as_str()).or_else(|| saved.get(tensor_of(key))).copied().unwrap_or(Part::Other);
            let place = NAMED.iter().position(|x| x.0 == part).map_or(&mut rest, |i| &mut own[i]);
            if *place.get_or_insert(layout) != layout {
                return None;
            }
        }
        // (hummingbird's experts lie beside the packs, in its own file)
        if of.values().any(|&p| p == Part::Experts) {
            own[0].get_or_insert(level);
        }
        // (nothing but named kinds in it: the rest is what most of those besides the experts are in, which leaves the fewest to say)
        let rest = rest.or_else(|| own[1..].iter().flatten().copied().max_by_key(|l| own[1..].iter().flatten().filter(|x| *x == l).count())).unwrap_or(level);
        Some(Parts { own, rest })
    }

    /// The table in words, for a model whose level is split: "the routed experts and the feed-forwards in four bits, everything else in six".
    /// `experts`: whether the model has routed experts to name.
    pub fn words(&self, experts: bool) -> Option<String> {
        const SAID: [&str; NAMED.len()] =
            ["the routed experts", "the shared experts", "the feed-forwards", "the attention", "the recurrent layers", "the embedding", "the LM head"];
        let bits = |l: Layout| match l {
            Layout::Int6 => "six bits".to_string(),
            Layout::Int5 => "five bits".to_string(),
            Layout::Int4 => "four bits".to_string(),
            l => format!("{}'s codes", word(l)),
        };
        let mut said: Vec<(Layout, Vec<&str>)> = Vec::new();
        for (name, l) in SAID.iter().zip(&self.own).skip(usize::from(!experts)).filter_map(|(n, l)| l.filter(|&l| l != self.rest).map(|l| (*n, l))) {
            match said.iter_mut().find(|x| x.0 == l) {
                Some(x) => x.1.push(name),
                None => said.push((l, vec![name])),
            }
        }
        let list = |names: &[&str]| match names {
            [one] => one.to_string(),
            [first @ .., last] => format!("{} and {last}", first.join(", ")),
            [] => String::new(),
        };
        let kinds: Vec<String> = said.iter().map(|(l, names)| format!("{} in {}", list(names), bits(*l))).collect();
        (!kinds.is_empty()).then(|| format!("{}, everything else in {}", kinds.join(", "), bits(self.rest)))
    }

    /// The same table with `part` at `layout`.
    pub fn with(mut self, part: Part, layout: Layout) -> Parts {
        if let Some(i) = NAMED.iter().position(|x| x.0 == part) {
            self.own[i] = Some(layout);
        }
        self
    }

    /// The layout `part` is held in.
    pub fn at(&self, part: Part) -> Layout {
        NAMED.iter().position(|x| x.0 == part).and_then(|i| self.own[i]).unwrap_or(self.rest)
    }

    /// The one layout every part is held in, where it is one.
    pub fn one(&self) -> Option<Layout> {
        self.own.iter().flatten().all(|&l| l == self.rest).then_some(self.rest)
    }

    /// The table `text` says for a model at `level`: `KIND=LEVEL` entries by commas, the kinds `NAMED`'s and `rest` for everything they leave ("mlp=wren,rest=kestrel"), a level by its name.
    /// `rest` is always said, a kind at most once. The routed experts are always at the level, which is what the level says of a model with experts. Anything else is refused in words.
    pub fn parse(text: &str, level: Layout) -> Result<Parts> {
        let (mut own, mut rest) = ([None; NAMED.len()], None);
        for entry in text.split(',').map(str::trim) {
            let Some((kind, word)) = entry.split_once('=') else { return err(format!("{entry:?}: not KIND=LEVEL")) };
            let Some(layout) = crate::levels::layout_of(word).filter(|l| matches!(l, Layout::Int6 | Layout::Int5 | Layout::Int4) || *l == level) else {
                return err(format!("{entry:?}: {word:?} is not a level a part can be held at (kestrel, linnet, wren)"));
            };
            let place = match NAMED.iter().position(|x| x.1 == kind) {
                Some(i) => &mut own[i],
                None if kind == "rest" => &mut rest,
                None => {
                    let known: Vec<&str> = NAMED.iter().map(|x| x.1).chain(["rest"]).collect();
                    return err(format!("{entry:?}: no kind of part {kind:?} (the kinds: {})", known.join(", ")));
                }
            };
            if place.replace(layout).is_some() {
                return err(format!("{kind:?} is said twice"));
            }
        }
        let Some(rest) = rest else { return err("no entry \"rest\", the level of everything the others leave".to_string()) };
        let parts = Parts { own, rest }.with(Part::Experts, own[0].unwrap_or(level));
        match parts.at(Part::Experts) {
            l if l == level => Ok(parts),
            l => err(format!("the routed experts at {} in a table of the level {}: they are at the level", word(l), word(level))),
        }
    }
}

fn word(l: Layout) -> &'static str {
    crate::levels::name_of(l)
}

/// What the model of the config.json `m` is at a level where its parts are not all in one layout, in words (`Parts::words`): as the saved directory `dir` holds it, or as it is packed. None where
/// the level holds every matrix in one layout.
pub fn said(dir: Option<&std::path::Path>, m: &ModelConfig, level: Layout) -> Option<String> {
    let saved = dir.and_then(|d| crate::weights::v7_manifest(d).ok().flatten());
    let table = Parts::of_config(m, level);
    if saved.is_none() && table.one().is_some() {
        return None;
    }
    let of = crate::runtime::describe::describe_config(m).ok()?.parts();
    let parts = match saved {
        Some((level, manifest)) => Parts::held(&manifest, level, &of)?,
        None => table,
    };
    parts.words(of.values().any(|&p| p == Part::Experts))
}

/// The table in words, as `Parts::parse` reads it: the kinds that are not at the rest's level, then the rest.
impl std::fmt::Display for Parts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, (_, name)) in NAMED.iter().enumerate() {
            if let Some(l) = self.own[i].filter(|&l| l != self.rest) {
                write!(f, "{name}={},", word(l))?;
            }
        }
        write!(f, "rest={}", word(self.rest))
    }
}

impl std::fmt::Debug for Parts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A family whose level is split holds its routed experts and its feed-forwards at the level and everything else at six bits, at wren and hummingbird alone, and so at wren where a model of
    /// it has no routed experts; a family whose level is not split and a checkpoint trained to four bits hold every part at one layout.
    #[test]
    fn a_split_level_holds_the_experts_at_its_bits_and_the_rest_at_six() {
        for level in [Layout::Int4, Layout::Hummingbird] {
            let p = Parts::of(Family::NemotronH, true, level);
            assert_eq!([Part::Experts, Part::Mlp].map(|x| p.at(x)), [level; 2]);
            for x in [Part::Shared, Part::Attention, Part::Recurrent, Part::Embedding, Part::Head, Part::Other] {
                assert_eq!(p.at(x), Layout::Int6, "{x:?} at {level:?}");
            }
            assert_eq!(p.one(), None);
        }
        for level in [Layout::Tiered, Layout::Twelve, Layout::Int6, Layout::Int5, Layout::Int4H] {
            assert_eq!(Parts::of(Family::NemotronH, true, level).one(), Some(level));
        }
        // (its mixers are at six bits with experts beside them or none)
        assert_eq!(Parts::of(Family::NemotronH, false, Layout::Int4), Parts::of(Family::NemotronH, true, Layout::Int4));
        assert_eq!(Parts::of(Family::Qwen35, true, Layout::Int4).one(), Some(Layout::Int4));
    }

    /// A table is read from words and says itself in the same words; an unknown kind, a level no part is held at, a kind said twice, a table with no rest and experts at another level than the
    /// table's are refused, each in words that name it.
    #[test]
    fn a_table_is_read_from_words_and_refused_in_words() {
        let p = Parts::parse("mlp=wren, attention=linnet,rest=kestrel", Layout::Int4).unwrap();
        assert_eq!([Part::Experts, Part::Mlp, Part::Attention, Part::Head].map(|x| p.at(x)), [Layout::Int4, Layout::Int4, Layout::Int5, Layout::Int6]);
        assert_eq!(p.to_string(), "experts=wren,mlp=wren,attention=linnet,rest=kestrel");
        assert_eq!(Parts::parse(&p.to_string(), Layout::Int4).unwrap(), p);
        assert_eq!(Parts::parse("rest=wren", Layout::Int4).unwrap().one(), Some(Layout::Int4));
        assert_eq!(Parts::of(Family::NemotronH, true, Layout::Hummingbird).to_string(), "experts=hummingbird,mlp=hummingbird,rest=kestrel");
        assert_eq!(p.words(true).unwrap(), "the routed experts and the feed-forwards in four bits, the attention in five bits, everything else in six bits");
        assert_eq!(Parts::all(Layout::Int4).words(true), None);
        assert_eq!(
            Parts::parse("mlp=wren,rest=kestrel", Layout::Int4).unwrap().words(false).unwrap(),
            "the feed-forwards in four bits, everything else in six bits"
        );
        for (text, why) in [
            ("layers.3=wren,rest=kestrel", "no kind of part \"layers.3\""),
            ("mlp=penguin,rest=kestrel", "\"penguin\" is not a level a part can be held at"),
            ("mlp=wren,mlp=linnet,rest=kestrel", "\"mlp\" is said twice"),
            ("mlp=wren", "no entry \"rest\""),
            ("kestrel", "not KIND=LEVEL"),
            ("experts=linnet,rest=kestrel", "the routed experts at linnet in a table of the level wren"),
        ] {
            let e = Parts::parse(text, Layout::Int4).unwrap_err().msg;
            assert!(e.contains(why), "{text}: {e}");
        }
    }

    /// A saved directory's table is read from its packs: experts saved one by one from a stack of them all are the stack's part, the model's and its draft head's, so a save with its experts in
    /// four bits and the rest in six says so; one whose experts are in two layouts has no table.
    #[test]
    fn a_saves_table_is_read_from_its_packs() {
        let of: BTreeMap<String, Part> = [
            ("m.layers.1.mlp.experts.gate_up_proj", Part::Experts),
            ("m.layers.1.mlp.experts.down_proj", Part::Experts),
            ("m.layers.1.mlp.shared_expert.gate_proj.weight", Part::Shared),
            ("m.layers.1.ple.key_proj.weight", Part::Other),
            ("mtp.layers.0.mlp.experts.gate_up_proj", Part::Experts),
            ("lm_head.weight", Part::Head),
        ]
        .map(|(n, p)| (n.to_string(), p))
        .into();
        let table = |down: &str, shared: &str| {
            let packs = format!(
                r#"{{"packs": {{"m.layers.1.mlp.experts.gate_up_proj[0..1024]": {{"layout": "i4"}}, "m.layers.1.mlp.experts.gate_up_proj[1024..2048]": {{"layout": "i4"}},
                    "m.layers.1.mlp.experts.down_proj[0..2048]": {{"layout": "{down}"}}, "m.layers.1.mlp.shared_expert.gate_proj": {{"layout": "{shared}"}},
                    "m.layers.1.ple.key_proj": {{"layout": "i6"}}, "mtp.layers.0.mlp.experts.gate_up_proj[0..1024]": {{"layout": "i4"}}, "lm_head": {{"layout": "i6"}}}}}}"#
            );
            Parts::held(&glyd_gpu::json::parse(&packs).unwrap(), Layout::Int4, &of)
        };
        let split = table("i4", "i6").expect("a table");
        assert_eq!(split.words(true).unwrap(), "the routed experts in four bits, everything else in six bits");
        assert_eq!([Part::Experts, Part::Shared, Part::Head, Part::Other].map(|p| split.at(p)), [Layout::Int4, Layout::Int6, Layout::Int6, Layout::Int6]);
        assert!(table("i6", "i6").is_none(), "the experts' two matrices in two layouts");
    }

    /// The packer, the planner and the loader read one table by the same parts: over every fixture config whose layers are described and lowered, what the packer takes a matrix for (its
    /// block's kind and role, `pack::Own`) is what the planner and the loader find by its tensors' names (`of_members`), and no matrix of a save or of the executor joins tensors of two parts,
    /// which a split level would hold in two layouts.
    #[test]
    fn a_matrix_is_the_same_part_to_the_packer_the_planner_and_the_loader() {
        use crate::pack::Own;
        let mut seen = std::collections::BTreeSet::new();
        for (name, cfg) in crate::addfamily::fixture_configs(&crate::addfamily::tree()).unwrap() {
            let Ok(m) = ModelConfig::parse(&cfg.to_string()) else { continue };
            let max_pos = m.shared.max_position_embeddings.unwrap_or(4096);
            let Ok(d) = crate::runtime::describe::describe_config(&m) else { continue };
            let Ok(low) = crate::dynamic::split::lowered_described(&d, m.layers().unwrap_or(0), max_pos) else { continue };
            let of = d.parts();
            let each = |members: &[String], what: &str| -> Part {
                let named: Vec<Part> = members.iter().filter(|n| !n.is_empty() && *n != crate::weights::ZERO_ROWS).map(|n| of_members(&of, [n])).collect();
                assert!(named.windows(2).all(|w| w[0] == w[1]), "{name}: {what} joins {named:?}: {members:?}");
                named.first().copied().unwrap_or(Part::Other)
            };
            for it in &low.mats {
                assert_eq!(each(&it.members, "a matrix of the executor"), of_members(&of, &it.members), "{name}: {:?}", it.members);
            }
            for (p, own) in crate::pack::described_groups(&d, &low).iter().flatten().flat_map(|g| &g.packs) {
                let members: Vec<String> = p.parts.iter().map(|x| x.0.clone()).collect();
                let part = match own {
                    Own::Expert { .. } => Part::Experts,
                    Own::Rest(part) => *part,
                };
                assert_eq!(each(&members, "a pack"), part, "{name}: {members:?}");
                seen.insert(format!("{part:?}"));
            }
        }
        assert_eq!(seen.into_iter().collect::<Vec<_>>(), ["Attention", "Embedding", "Experts", "Head", "Mlp", "Other", "Recurrent", "Shared"]);
    }
}
