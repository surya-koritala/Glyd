//! The attention of a step's rows in tiles of keys, the rows of a sequence together and its keys in parts beside each other (kernels/step_attn.cu): the layers and the GPUs that take it, and the parts.

use crate::dev::{ArgsOf, ByArgs, Dev};
use crate::dynamic::attn::{AttnArgs, SPLITS};
use crate::ffi::{Result, Stream};
use crate::launch;

use super::prompt_attn::{more, more_forms, scores, smem, Scores};

#[cfg(feature = "dev")]
pub(crate) mod bench;
#[cfg(feature = "dev")]
mod ends;
#[cfg(feature = "dev")]
mod firsts;

/// The most parts of a row's keys, for each of which a step has room (`AttnArgs::part`).
const PLACES: usize = SPLITS;

/// The keys of the shortest part. (A part costs a block's start beside its keys, a few tiles' time.)
const SHORTEST: usize = 256;

/// The most rows of a step whose keys are cut into more parts, each shorter: a step of so few rows leaves most of the GPU's processors without a block, and lasts as long as its longest part. As many as the products of the first
/// rows take as one tile (src/skinny.rs), so that a row has the same bits in every step of up to so many rows, whatever is beside it.
const FEW_ROWS: usize = 16;

/// The most parts of a row's keys in such a step, the keys of the shortest, and the places it has room for: one more than the parts, for a row that an indexer leaves 2,048 keys and the ones after its last pool (`Picks::leave`).
const FEW_PLACES: usize = 32;
const FEW_SHORTEST: usize = 64;
const FEW_ROOM: usize = FEW_PLACES + 1;

/// Whether steps of a few rows have their keys cut so. GLYD_ENGINE_STEP_PARTS=0 (a development build's): into the parts of a step of many.
fn few_parts() -> bool {
    crate::tune!("GLYD_ENGINE_STEP_PARTS").as_deref() != Some("0")
}

/// The places for the parts of one query head (`AttnArgs::part`, of the head's width and two numbers more each) that any step of up to `rows` rows writes.
pub(crate) fn places_of(rows: usize) -> usize {
    (rows * PLACES).max(if few_parts() { rows.min(FEW_ROWS) * FEW_ROOM } else { 0 })
}

/// The fewest query heads to a key head that take it, but for the attentions of `AHEAD`. A block's 64 packed rows are a sequence's rows times these: with two, a step of a row a sequence leaves most of the block
/// empty. Timed on an H100 (`stepattnbench`) at 16 query heads over 8 key heads, a row a sequence, over 256 to 16,000 keys: a row alone and 32 rows took the tiles longer than the GPU library's decode.
const FEWEST_HEADS: i32 = 4;

/// The GPU classes whose steps take it: the class, and the fewest processors. Hopper's: there a step spent much of its time in the attention of layers of many query heads to several key heads.
/// A class belongs here once a whole model's steps were timed on it and its replies held to the release's.
const CLASSES: &[((i32, i32), i32)] = &[((9, 0), 114)];

/// Whether a GPU of the class `cc` with `sms` processors takes it (`CLASSES`).
pub(crate) fn class_takes(cc: (i32, i32), sms: i32) -> bool {
    CLASSES.iter().any(|&(class, fewest)| class == cc && sms >= fewest)
}

/// Attentions that the GPU library's decode has a kernel for too, and whose rows take the tiles all the same.
#[derive(Clone, Copy, Debug)]
struct Ahead {
    /// The GPU class, and the fewest processors.
    class: ((i32, i32), i32),
    /// A head's width, and the query heads to a key head.
    d: i32,
    heads: i32,
    /// The windows (from, to); (0, 0) is an attention that reads every key.
    window: (usize, usize),
    /// Only where a sequence has several rows beside each other in a step, its own token and the guesses after it.
    several: bool,
    /// The rows of a launch (from, to): in a captured step those it was captured for, with its padding.
    rows: (usize, usize),
}

const HOPPER: ((i32, i32), i32) = ((9, 0), 114);

/// The ones where the tiles were the faster of the two on an H100, each kernel alone (`stepattnbench`), at 1 to 64 rows with one and four of them a sequence, over 256 to 16,000 keys, and 96 and 128 with four, over 700 to 2,000; everywhere else the decode's kernel stays, and with it
/// every step of up to 16 rows: the two have other bits, and a row's are the same in every step of so many (`FEW_ROWS`), whether guesses are beside it or not. A step is captured once for its number of rows and replayed whatever its sequences' lengths are, so a line cannot ask for the keys: these win from 1,024 keys on, and lose at 256 by little.
/// Each with where the tiles were the faster ones at 1,024 keys and more.
const AHEAD: &[Ahead] = &[
    // (from 16 rows on; with a row a sequence the decode's was the faster one from 32 rows on. To 128 rows, which a step of 32 sequences with three guesses each has: no slower at any length read there)
    Ahead { class: HOPPER, d: 256, heads: 2, window: (513, 1_024), several: true, rows: (FEW_ROWS + 1, 128) },
    // (with four rows a sequence and with one; at 16 rows of four a sequence from 4,000 keys on, and not at 1,024)
    Ahead { class: HOPPER, d: 512, heads: 16, window: (0, 0), several: false, rows: (32, 64) },
    // (and the faster at every length read of 96 and 128 rows, four of them a sequence)
    Ahead { class: HOPPER, d: 512, heads: 16, window: (0, 0), several: true, rows: (65, 128) },
    // (from 8 rows on, but for 8 rows of 1,024 keys; with a row a sequence the two cross between 1,024 and 4,000 keys, up to 48 rows)
    Ahead { class: HOPPER, d: 128, heads: 4, window: (0, 0), several: true, rows: (FEW_ROWS + 1, 64) },
    // (up to 4,000 keys, and not at 16,000)
    Ahead { class: HOPPER, d: 128, heads: 4, window: (0, 0), several: false, rows: (64, 64) },
    // (from 16 rows on)
    Ahead { class: HOPPER, d: 256, heads: 4, window: (0, 0), several: true, rows: (FEW_ROWS + 1, 64) },
    Ahead { class: HOPPER, d: 256, heads: 4, window: (0, 0), several: false, rows: (64, 64) },
];

/// Whether a line of `of` has `n` rows of an attention of `heads` query heads of `d` to a key head over a window of `window` keys, `several` of them a sequence's or not.
fn ahead(of: &[Ahead], (d, heads, window): (i32, i32, usize), n: usize, several: bool) -> bool {
    let within = |(from, to): (usize, usize), x: usize| (from..=to).contains(&x);
    of.iter().any(|l| (l.d, l.heads) == (d, heads) && within(l.window, window) && within(l.rows, n) && (several || !l.several))
}

/// What makes the attention of a step of `rows` rows on a GPU of the class `cc` with `sms` processors, for heads of `d` values, `heads` query heads to a key head and a window of `window` keys: whether the tiles come before the
/// GPU library's decode, and the unit and the places of the keys' parts. For the test that holds a step's first rows to one kernel each (`dynamic::choice`).
#[cfg(test)]
pub(crate) fn of_a_step((cc, sms): ((i32, i32), i32), (d, heads, window): (i32, i32, usize), rows: usize, several: bool) -> (bool, i32, usize) {
    let lines: Vec<Ahead> = AHEAD.iter().filter(|l| l.class.0 == cc && sms >= l.class.1).copied().collect();
    let cut = Cut::of(window, rows <= FEW_ROWS);
    (ahead(&lines, (d, heads, window), rows, several), cut.unit, cut.places)
}

/// How the keys of a step's rows are cut into parts, for each of which a block of its own reads them.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cut {
    /// The keys of a part of a window: a power of two. Where a row reads every key, the parts' length follows from the row's position (kernels/step_attn.cu `sa_unit`): 0, or -1 for a step of a few rows.
    unit: i32,
    /// The places of a launch's parts: those of a window as long as its parts reach, with the rows of its block; else all.
    places: usize,
    /// The places from one query head's to the next one's, at least as many.
    room: usize,
}

impl Cut {
    /// Of an attention over a window of `window` keys (0: over every key). few: of a step of a few rows (`FEW_ROWS`).
    fn of(window: usize, few: bool) -> Cut {
        let (most, shortest, room) = if few { (FEW_PLACES, FEW_SHORTEST, FEW_ROOM) } else { (PLACES, SHORTEST, PLACES) };
        if window == 0 {
            return Cut { unit: -(few as i32), places: most, room };
        }
        // (half as many parts as there is room for, and two for a window that begins and ends inside of one)
        let unit = (window.next_power_of_two() / (most / 2)).max(shortest);
        Cut { unit: unit as i32, places: window.div_ceil(unit) + 2, room }
    }

    /// The same of a window that reaches as far after a row as before it (`AttnArgs::two`), whose rows read up to `after` keys past their own. None where those have more parts than there is room for.
    fn of_both(window: usize, few: bool, after: usize) -> Option<Cut> {
        let cut = Cut::of(window, few);
        let places = cut.places + after.min(window).div_ceil(cut.unit.max(1) as usize);
        (window > 0 && places <= cut.room).then_some(Cut { places, ..cut })
    }

    /// The keys of a part of a row whose last key is at `p` (`sa_unit`, the same).
    #[cfg(any(test, feature = "dev"))]
    fn unit_at(self, p: usize) -> usize {
        let next = (p + 1).next_power_of_two();
        match self.unit {
            0 => (next / PLACES).max(SHORTEST),
            unit if unit < 0 => (next / FEW_PLACES).max(FEW_SHORTEST),
            unit => unit as usize,
        }
    }
}

/// The sequences of a step's rows: each row's slot, the first slot's block table, and the entries from one slot's to the next's.
#[derive(Clone, Copy)]
pub(crate) struct Slots {
    pub slots: u64,
    pub tab: u64,
    pub stride: usize,
    /// Whether a sequence has several rows in such steps, its own token and the guesses after it: what a kernel is chosen by (`AHEAD`), where a captured step cannot ask the rows.
    pub several: bool,
    /// Where the rows are blocks of so many of a sequence each, side by side from the first row on (a draft model's): how many. 1: a sequence's may begin at any row.
    pub apart: usize,
}

/// Whether the rows of the attention `a` are several of a sequence: as their list says, or all of them the one sequence's (None).
fn several(a: &AttnArgs, of: Option<Slots>) -> bool {
    of.map_or(a.n > 1, |x| x.several)
}

/// The rows of a step that the tiles leave to another launch: those at the position `from` and past it, each of `parts` parts that the launch has left in `AttnArgs::part` (`Picks::leave`: rows for which an indexer
/// picks among their keys), for the merge to add as it adds the tiles'.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Others {
    pub from: usize,
    pub parts: usize,
}

type Kern = ByArgs<ArgsOf<crate::kt::attn_step_64>>;

/// A form of the kernel: its warps, the packed rows of a block and its shared memory.
struct Form {
    d: i32,
    by: Scores,
    keys: u32,
    kern: Kern,
    warps: u32,
    rows: i32,
    smem: u32,
}

/// The forms' shapes (kernels/step_attn.cu): a head's width, the warps that share 16 rows, how many times 16 rows a block has, and the keys of a tile.
const FORMS: [(u32, u32, u32, u32); 5] = [(64, 1, 4, 64), (128, 1, 4, 32), (192, 1, 4, 32), (256, 2, 2, 32), (512, 4, 2, 32)];

/// The forms, loaded where a GPU takes them.
pub(crate) struct StepTiles {
    forms: Vec<Form>,
    /// Whether they take the rows of an attention over an indexer's picks that read every key (a development build's GLYD_ENGINE_STEP_PICKED=0: those stay the picks' kernel's).
    pub picked: bool,
    /// The fewest query heads to a key head they take (`FEWEST_HEADS`; a development build's GLYD_ENGINE_STEP_HEADS: another number, to time them against the library's decode).
    fewest: i32,
    /// The lines of `AHEAD` of this GPU's class; none where a development build's GLYD_ENGINE_STEP_ATTN=1 leaves those attentions to the library's decode.
    ahead: Vec<Ahead>,
    /// Whether they come before the GPU library's decode at every shape they take (a development build's GLYD_ENGINE_STEP_ATTN=first, to time one against the other).
    first: bool,
    /// The most rows of a step whose keys are cut into more and shorter parts (`Cut::of`), 0: no step's.
    few: usize,
    /// The fewest rows of a launch whose windows reach after them as before them (`AttnArgs::two`: a block draft model's, whose rows read each other) that they take. A development build's
    /// GLYD_ENGINE_STEP_BOTH=N: from so many rows on, 0 none, which stay the parts kernel's, a block and a reading of the keys for each row and head.
    both: usize,
    /// Whether a launch over blocks of a sequence's rows may have blocks for their first rows alone (`StepTiles::apart`; a development build's GLYD_ENGINE_STEP_APART=0: for every row, most of which find nothing to do).
    firsts: bool,
    /// A check's planted fault: for their first rows alone whatever the lengths of their parts.
    #[cfg(feature = "dev")]
    any_parts: bool,
    merge: crate::kt::attn_step_merge,
    /// (the same with registers for the parts of a step of a few rows)
    merge_few: crate::kt::attn_step_merge_few,
}

impl StepTiles {
    /// The forms for the GPU `dev`, None where its class keeps the kernels before (`CLASSES`). They come before the library's decode where they were the faster ones (`before_the_library`). A development build's GLYD_ENGINE_STEP_ATTN=0 asks for
    /// them on none, =1 on any but nowhere before that decode, =rows on any and before it by the same lines, =64 by those lines to 64 rows, =first on any and before it at every shape they take.
    pub fn load(dev: &Dev) -> Result<Option<StepTiles>> {
        let on = match crate::tune!("GLYD_ENGINE_STEP_ATTN").as_deref() {
            Some(way) => way != "0",
            None => class_takes(dev.cc, dev.sms),
        };
        // (blocks of 64 KiB, AMD's and Turing's, hold none of the wide heads' forms)
        if on && !crate::dev::smem64() {
            StepTiles::new(dev).map(Some)
        } else {
            Ok(None)
        }
    }

    /// The forms that a block of the GPU has the shared memory for.
    fn new(dev: &Dev) -> Result<StepTiles> {
        let room = dev.smem_optin()?;
        let kernels = [
            dev.by_args::<crate::kt::attn_step_64>()?,
            dev.by_args::<crate::kt::attn_step_128>()?,
            dev.by_args::<crate::kt::attn_step_192>()?,
            dev.by_args::<crate::kt::attn_step_256>()?,
            dev.by_args::<crate::kt::attn_step_512>()?,
        ];
        let mut forms = Vec::new();
        for (kern, (d, warps, groups, keys)) in kernels.into_iter().zip(FORMS) {
            let smem = smem(d, warps, groups, keys, false);
            if smem <= room {
                kern.allow_smem(smem)?;
                forms.push(Form { d: d as i32, by: Scores::Plain, keys, kern, warps: warps * groups, rows: 16 * groups as i32, smem });
            }
        }
        // (the same tiles for rows that read by a mask, and with a bias by distance)
        let wider = [
            (dev.by_args::<crate::kt::attn_step_mask_64>()?, 64, 64, Scores::Mask),
            (dev.by_args::<crate::kt::attn_step_mask_128>()?, 128, 32, Scores::Mask),
            (dev.by_args::<crate::kt::attn_step_bias_64>()?, 64, 64, Scores::Bias),
            (dev.by_args::<crate::kt::attn_step_bias_128>()?, 128, 32, Scores::Bias),
        ];
        for (kern, d, keys, by) in wider.into_iter().filter(|_| more_forms()) {
            let smem = smem(d, 1, 4, keys, false) + more(4, keys, by);
            if smem <= room {
                kern.allow_smem(smem)?;
                forms.push(Form { d: d as i32, by, keys, kern, warps: 4, rows: 64, smem });
            }
        }
        let picked = crate::tune!("GLYD_ENGINE_STEP_PICKED").is_none_or(|v| v != "0");
        let fewest = crate::tune!("GLYD_ENGINE_STEP_HEADS").and_then(|v| v.parse().ok()).unwrap_or(FEWEST_HEADS);
        let asked = crate::tune!("GLYD_ENGINE_STEP_ATTN");
        let of_class = |l: &Ahead| matches!(asked.as_deref(), None | Some("rows" | "64")) && l.class.0 == dev.cc && dev.sms >= l.class.1;
        // (GLYD_ENGINE_STEP_ATTN=64: the lines as far as 64 rows, as they were before steps of more were timed)
        let most = if asked.as_deref() == Some("64") { 64 } else { usize::MAX };
        let up_to = |l: Ahead| Ahead { rows: (l.rows.0, l.rows.1.min(most)), ..l };
        Ok(StepTiles {
            forms,
            picked,
            fewest,
            ahead: AHEAD.iter().copied().filter(of_class).map(up_to).collect(),
            first: asked.as_deref() == Some("first"),
            few: if few_parts() { FEW_ROWS } else { 0 },
            both: match crate::tune!("GLYD_ENGINE_STEP_BOTH").and_then(|v| v.parse().ok()) {
                Some(0) => usize::MAX,
                Some(n) => n,
                None => 1,
            },
            firsts: crate::tune!("GLYD_ENGINE_STEP_APART").as_deref() != Some("0"),
            #[cfg(feature = "dev")]
            any_parts: false,
            merge: dev.typed()?,
            merge_few: dev.typed()?,
        })
    }

    /// How the keys of a step of `rows` rows over a window of `window` keys are cut.
    fn cut(&self, window: usize, rows: usize) -> Cut {
        Cut::of(window, rows <= self.few)
    }

    /// How the keys of the rows of `a` are cut: where a window reaches after a row too, the keys there are the ones of the launch's own rows. None where they have more parts than there is room for.
    fn cut_of(&self, a: &AttnArgs) -> Option<Cut> {
        let (window, rows) = (a.window.max(0) as usize, a.n.max(0) as usize);
        match a.two != 0 && window > 0 {
            true => Cut::of_both(window, rows <= self.few, rows),
            false => Some(self.cut(window, rows)),
        }
    }

    /// The places from one query head's parts to the next one's in a step of `rows` rows: what another launch that leaves parts for the same merge has to keep to (`Picks::leave`).
    pub(crate) fn room(&self, rows: usize) -> usize {
        self.cut(0, rows).room
    }

    /// The form of an attention: by its shape alone, but that one of fewer query heads to a key head has one where a line of `AHEAD` names it, `several` rows a sequence or one. None for one whose scores no form
    /// has (`scores`), and for heads of other widths or numbers.
    fn form(&self, a: &AttnArgs, several: bool) -> Option<&Form> {
        let whole = (a.dv == 0 || a.dv == a.d || a.gate == 0) && a.S as usize >= PLACES;
        let heads = a.nq / a.nk;
        let enough = heads >= self.fewest || self.listed(a, several);
        let window = a.two == 0 || (a.n.max(0) as usize >= self.both && self.cut_of(a).is_some());
        // (a window on both sides is asked for above: the scores are those of one behind the row)
        let behind = AttnArgs { two: 0, ..*a };
        self.forms.iter().find(|f| f.d == a.d && whole && window && scores(&behind, f.keys) == Some(f.by) && enough && heads <= f.rows)
    }

    /// Whether the attention's shape and rows are in `ahead`.
    fn listed(&self, a: &AttnArgs, several: bool) -> bool {
        ahead(&self.ahead, (a.d, a.nq / a.nk, a.window.max(0) as usize), a.n.max(0) as usize, several)
    }

    /// Whether they take the rows of an attention that the GPU library's decode has a kernel for too. of: the rows' sequences, as `launch` has them.
    pub(crate) fn before_the_library(&self, a: &AttnArgs, of: Option<Slots>) -> bool {
        (self.first || self.listed(a, several(a, of))) && self.takes(a, of)
    }

    /// Whether it takes such an attention (`form`).
    pub(crate) fn takes(&self, a: &AttnArgs, of: Option<Slots>) -> bool {
        self.form(a, several(a, of)).is_some()
    }

    /// The attention of `a.n` rows, each at its own position (`a.kpos`; negative: no row), into `a.out`, with the gate where there is one. of: their sequences, those of one side by side at rising
    /// positions; None: one sequence's rows, over the ring or through the table `a` names. Where a window reaches after a row too (`AttnArgs::two`), the last key it reads is one of the launch's rows'. others: the rows that another launch has left the parts of. False, and nothing done, where the attention is not one it takes
    /// (`form`).
    ///
    /// # Safety
    /// As `KernAttn::decode`, with `places_of` places a query head at `a.part`; the slots' tables hold the places of every key the rows read.
    pub unsafe fn launch(&self, s: Stream, a: &AttnArgs, of: Option<Slots>, others: Option<Others>) -> Result<bool> {
        let Some(cut) = self.cut_of(a) else { return Ok(false) };
        self.launch_cut(s, a, of, others, cut)
    }

    /// The rows from one block of the launch to the next. As many as a sequence has beside each other (`Slots::apart`), blocks for the first rows alone, where all of a sequence's rows are one run: the parts of a window are all of
    /// `unit` keys, while those of a row that reads every key follow from its position, so that a longer part may begin at any row; `whole`, no row is left to another launch; and a block of the kernel holds them all. Else 1.
    fn apart(&self, a: &AttnArgs, f: &Form, of: Option<Slots>, unit: i32, whole: bool) -> usize {
        #[cfg(feature = "dev")]
        let unit = if self.any_parts { 1 } else { unit };
        let one_run = |x: &Slots| self.firsts && unit > 0 && whole && x.apart as i32 * (a.nq / a.nk) <= f.rows;
        of.filter(one_run).map_or(1, |x| x.apart.max(1))
    }

    /// `launch` with the keys cut as `cut` says.
    unsafe fn launch_cut(&self, s: Stream, a: &AttnArgs, of: Option<Slots>, others: Option<Others>, cut: Cut) -> Result<bool> {
        let Some(f) = self.form(a, several(a, of)) else { return Ok(false) };
        let Cut { unit, places, room } = cut;
        let apart = self.apart(a, f, of, unit, others.is_none());
        let (below, parts) = others.map_or((i32::MAX, 0), |o| (o.from as i32, o.parts as i32));
        let (slots, a) = match of {
            Some(x) => (x.slots, AttnArgs { S: room as i32, tab: x.tab, tstride: x.stride as i64, ..*a }),
            None => (0, AttnArgs { S: room as i32, tstride: 0, ..*a }),
        };
        launch!(f.kern, [(a.n as u32).div_ceil(apart as u32), a.nk as u32, places as u32], [32 * f.warps, 1, 1], smem f.smem, s; a, slots, unit, below, apart as i32)?;
        let merge = if room > PLACES { self.merge_few.sig() } else { self.merge.sig() };
        launch!(merge, [a.n as u32, a.nq as u32, 1], [a.d as u32, 1, 1], s; a, unit, places as i32, below, parts)?;
        Ok(true)
    }
}

/// Which keys attncheck's rows read, and how they score them.
#[cfg(feature = "dev")]
#[derive(Clone, Copy, PartialEq)]
enum Reads {
    Every,
    /// An indexer picks among the keys of a row from this position on.
    Picks(usize),
    /// The blocks of so many positions that a mask of the row and key head holds: about one in six, the row's own and the one that has position 102.
    Blocks(usize),
    /// Every key, each score with a bias by the key's distance from the row, over so many distances, with a temperature by the row's position.
    Bias(usize),
}

/// attncheck's shapes: what, a head's width, the query heads, the key heads, the window, the soft-cap, whether there is a sink a query head, whether there is a gate, and which keys a row reads.
#[cfg(feature = "dev")]
type Shape = (&'static str, usize, usize, usize, usize, f32, bool, bool, Reads);
#[cfg(feature = "dev")]
const SHAPES: [Shape; 15] = [
    ("32 query heads of 128 over 2", 128, 32, 2, 0, 0.0, false, false, Reads::Every),
    ("20 query heads of 64 over 4, a sink each", 64, 20, 4, 0, 0.0, true, false, Reads::Every),
    ("20 query heads of 64 over 4, a window of 1,024, a sink each", 64, 20, 4, 1_024, 0.0, true, false, Reads::Every),
    ("32 query heads of 128 over 2, a window of 4,000, gated", 128, 32, 2, 4_000, 0.0, false, true, Reads::Every),
    ("64 query heads of 192 over 4, a window of 128, a sink each", 192, 64, 4, 128, 0.0, true, false, Reads::Every),
    ("8 query heads of 256 over 2, scores capped at 5", 256, 8, 2, 0, 5.0, false, false, Reads::Every),
    ("16 query heads of 512 over 2", 512, 16, 2, 0, 0.0, false, false, Reads::Every),
    ("16 query heads of 256 over 8, a window of 1,024", 256, 16, 8, 1_024, 0.0, false, false, Reads::Every),
    ("16 query heads of 128 over 8", 128, 16, 8, 0, 0.0, false, false, Reads::Every),
    ("16 query heads of 256 over 2, gated, an indexer's picks from position 4,094 on", 256, 16, 2, 0, 0.0, false, true, Reads::Picks(4_094)),
    ("64 query heads of 128 over 4, blocks of 128 positions by a mask", 128, 64, 4, 0, 0.0, false, false, Reads::Blocks(128)),
    ("32 query heads of 128 over 2, blocks of 8 positions by a mask", 128, 32, 2, 0, 0.0, true, false, Reads::Blocks(8)),
    ("16 query heads of 64 over 2, positions by a mask", 64, 16, 2, 0, 0.0, false, true, Reads::Blocks(1)),
    ("36 query heads of 128 over 4, a bias over 1,024 distances, a sink each", 128, 36, 4, 0, 0.0, true, false, Reads::Bias(1_024)),
    ("16 query heads of 64 over 4, a window of 1,000, a bias over 40 distances", 64, 16, 4, 1_000, 0.0, false, false, Reads::Bias(40)),
];

/// attncheck's steps of sequences of 1 to 5,000 tokens in pages, each with its own token and some guesses, one of them past the length at which the parts of its keys become longer (`Cut::unit_at`), with padding rows
/// between and after them. Every row of every head is held to the sums in fp64 by itself; the rows alone, through the slots and through their own table, and the sequences in another order give the step's
/// bits; a padding row is zeros; the blocks a row may not read hold no numbers; and one key read from the place beside its own has to be seen. Each shape with the keys cut as a step of many rows has them and as one of a few has
/// (`Cut`). Where an indexer picks among the keys of rows from a position on, a
/// sequence has rows on both sides of it, those from it on are the picks' kernel's (`Picks::leave`, every key up to the row's own picked, so the sums are the same ones), and a row that neither launch takes has to be
/// seen; where a row reads by a mask, the mask of another row, and where its scores have a bias, the bias of the distance beside. False where one of these is not so, or where a GPU whose steps take the tiles has no room for one of them.
#[cfg(feature = "dev")]
pub(crate) fn check(dev: &Dev, rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>) -> Result<bool> {
    if crate::dev::smem64() {
        println!("     a step's rows in tiles: not on a GPU whose blocks have 64 KiB");
        return Ok(true);
    }
    use crate::{dev::Buf, muse::bf};
    // (each sequence's slot, the tokens before its rows, and its rows)
    const SEQS: [(usize, usize, usize); 6] = [(4, 0, 1), (1, 300, 4), (5, 1_290, 5), (0, 4_092, 7), (2, 4_990, 3), (3, 15, 9)];
    // The distance of one row's values from the exact ones, a share of their size: the probabilities' rounding to bf16 and the output's.
    const OFF: f64 = 0.006;
    let (mut tiles, picks) = (StepTiles::new(dev)?, crate::kern::picks::Picks::load(dev)?);
    // (the shapes of fewer query heads a key head too, which a model's steps leave to the kernels before)
    tiles.fewest = 1;
    let up = |v: &[f32]| -> Result<Buf> {
        let b = Buf::new(v.len() * 2)?;
        b.write(0, &v.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>())?;
        Ok(b)
    };
    let ints = |v: &[i32]| -> Result<Buf> {
        let b = Buf::new(4 * v.len())?;
        b.write(0, v)?;
        Ok(b)
    };
    let blocks = SEQS.map(|(_, start, n)| (start + n).div_ceil(16));
    let (all, tlen) = (blocks.iter().sum::<usize>(), blocks.into_iter().max().unwrap_or(1) + 3);
    // the step's rows: (sequence, position), None a padding row
    let rows: Vec<Option<(usize, usize)>> = SEQS
        .iter()
        .enumerate()
        .flat_map(|(i, &(_, start, n))| (0..n).map(move |j| Some((i, start + j))).chain((i == 2).then_some(None)))
        .chain([None, None])
        .collect();
    let (mut ok, room, takes) = (true, dev.smem_optin()?, class_takes(dev.cc, dev.sms));
    // (the most rows of a step whose keys are cut as a few rows' are: none, then every step here)
    for ((what, d, nq, nk, window, softcap, sinks, gated, reads), few) in SHAPES.into_iter().flat_map(|x| [(x, 0), (x, usize::MAX)]) {
        tiles.few = few;
        let what = format!("{what}, the keys in {} parts at most", tiles.cut(window, 1).places);
        let from = if let Reads::Picks(p) = reads { p } else { 0 };
        let by = match reads {
            Reads::Blocks(_) => Scores::Mask,
            Reads::Bias(_) => Scores::Bias,
            _ => Scores::Plain,
        };
        let needs =
            FORMS.iter().find(|f| f.0 as usize == d).map_or(0, |&(d, warps, groups, keys)| smem(d, warps, groups, keys, false) + more(groups, keys, by));
        if let Some((held, line)) = super::no_room(needs, room, takes) {
            println!("{line} a step's rows of {what}");
            ok &= held;
            continue;
        }
        let (g, w, row, scale) = (nq / nk, nk * d, nq * d, (d as f32).powf(-0.5));
        // (queries so wide that the scores spread by about 1.3: a row reads hundreds of its keys)
        let wide = 2.0 / (scale * (d as f32).sqrt());
        // (the last block is no sequence's: no numbers, where the tables point for every block that no row may read)
        let (mut kk, mut vv) = (rnd((all + 1) * 16 * w, -2.0, 2.0), rnd((all + 1) * 16 * w, -2.0, 2.0));
        kk[all * 16 * w..].fill(f32::NAN);
        vv[all * 16 * w..].fill(f32::NAN);
        let mut tab = vec![all as i32; tlen * SEQS.len()];
        for (i, &(slot, start, _)) in SEQS.iter().enumerate() {
            let (first, base) = (if window > 0 { (start + 1).saturating_sub(window) } else { 0 }, blocks[..i].iter().sum::<usize>());
            (first / 16..blocks[i]).for_each(|b| tab[slot * tlen + b] = (all - 1 - base - b) as i32);
        }
        let place = |seq: usize, p: usize| tab[SEQS[seq].0 * tlen + p / 16] as usize * 16 + p % 16;
        let (q, gates, sink) = (rnd(rows.len() * row, -wide, wide), rnd(rows.len() * row, -4.0, 4.0), rnd(nq, 0.0, 4.0));
        // (a mask's blocks of positions and its words, whether row t's key head j reads block b; the bias's mixes, a row's MIX values a head, the bank, and the temperature)
        let (block, words) = if let Reads::Blocks(b) = reads { (b, (tlen * 16).div_ceil(32 * b)) } else { (1, 0) };
        let kept = |t: usize, j: usize, b: usize| {
            let own = rows[t].map_or(0, |r| r.1) / block;
            b == own || b == 102 / block || (t * 7_919 + j * 104_729 + b * 1_299_709).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40 & 0xffff < 0x2aaa
        };
        const MIX: usize = 16;
        const TAU: (f32, f32) = (0.1, 700.0);
        let far = if let Reads::Bias(n) = reads { n } else { 0 };
        let (mixes, bank) = (rnd(rows.len() * nq * MIX, -1.0, 1.0), rnd(MIX * far, -0.6, 0.6));
        let bias = |t: usize, h: usize, p: usize, r: usize| -> f64 {
            if r >= far {
                return 0.0;
            }
            let tau = 1.0 + TAU.0 as f64 * ((p + 1) as f64 / TAU.1 as f64).max(1.0).ln();
            mixes[(t * nq + h) * MIX..][..MIX].iter().enumerate().map(|(j, m)| *m as f64 * bank[j * far + r] as f64).sum::<f64>() * tau
        };
        let exact = |t: usize, seq: usize, p: usize, h: usize| -> Vec<f64> {
            let (qr, at) = (&q[t * row + h * d..][..d], |j: usize| (place(seq, j) * nk + h / g) * d);
            let first = if window > 0 { (p + 1).saturating_sub(window) } else { 0 };
            let score = |j: usize| {
                if words > 0 && !kept(t, h / g, j / block) {
                    return f64::NEG_INFINITY;
                }
                let s = qr.iter().zip(&kk[at(j)..][..d]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale as f64 + bias(t, h, p, p - j);
                if softcap > 0.0 {
                    softcap as f64 * (s / softcap as f64).tanh()
                } else {
                    s
                }
            };
            let sc: Vec<f64> = (first..=p).map(score).collect();
            let most = sc.iter().cloned().fold(f64::MIN, f64::max);
            let (mut o, mut sum) = (vec![0f64; d], if sinks { (sink[h] as f64 - most).exp() } else { 0.0 });
            for (i, x) in sc.iter().enumerate() {
                let e = (x - most).exp();
                sum += e;
                o.iter_mut().zip(&vv[at(first + i)..][..d]).for_each(|(o, v)| *o += e * *v as f64);
            }
            for (c, x) in o.iter_mut().enumerate() {
                *x /= sum;
                if gated {
                    *x = bf(*x as f32) as f64 / (1.0 + (-gates[t * row + h * d + c] as f64).exp());
                }
            }
            o
        };
        let want: Vec<Vec<f64>> = rows
            .iter()
            .enumerate()
            .flat_map(|(t, r)| (0..nq).map(move |h| (t, *r, h)))
            .map(|(t, r, h)| r.map_or_else(Vec::new, |(seq, p)| exact(t, seq, p, h)))
            .collect();
        // (the first key of the longest sequence's last window in the place of the one after it)
        let beside = |x: &[f32]| -> Vec<f32> {
            let (mut x, p) = (x.to_vec(), if window > 0 { SEQS[4].1 + 1 - window.min(SEQS[4].1) } else { 100 });
            let (to, from) = (place(4, p + 2) * w, place(4, p + 3) * w);
            x.copy_within(from..from + w, to);
            x
        };
        let (kb, vb, kf, vf, sb, tb) = (up(&kk)?, up(&vv)?, up(&beside(&kk))?, up(&beside(&vv))?, up(&sink)?, ints(&tab)?);
        let part = Buf::zeroed(rows.len() * nq * FEW_ROOM * (d + 2) * 4)?;
        // (the bank, and the same with every distance's values in the place of the one before)
        let turned = bank.chunks(far.max(1)).flat_map(|x| x.iter().skip(1).chain([&0.0]).copied()).collect::<Vec<f32>>();
        let banks = if far > 0 { Some((up(&bank)?, up(&turned)?)) } else { None };
        // (the picks' kernel has a head's gate behind its query)
        let (g_step, g_at) = if from > 0 { (2 * d, d) } else { (d, 0) };
        // The outputs of the rows `of` (numbers of `rows`) in one launch, or none where the kernel does not take the attention. own: through the first row's own table and no slots. lost: the row at the position
        // `from` is left out of the picks' launch, each row reads by the mask of the row after it, or a score takes the bias of the distance beside its own.
        let run = |of: &[usize], keys: (u64, u64), own: bool, lost: bool| -> Result<Vec<u16>> {
            let pick = |x: &[f32]| of.iter().flat_map(|&t| x[t * row..][..row].iter().copied()).collect::<Vec<f32>>();
            let behind = pick(&gates).chunks(d).flat_map(|g| vec![0f32; g_at].into_iter().chain(g.iter().copied()).collect::<Vec<f32>>()).collect::<Vec<f32>>();
            let (qb, gb, out) = (up(&pick(&q))?, up(&behind)?, Buf::zeroed(of.len() * row * 2)?);
            // (a part that no launch writes is no number)
            part.fill_async(0xff, dev.stream)?;
            let pb = ints(&of.iter().map(|&t| rows[t].map_or(-1, |r| r.1 as i32)).collect::<Vec<i32>>())?;
            let slots = ints(&of.iter().map(|&t| rows[t].map_or(-1, |r| SEQS[r.0].0 as i32)).collect::<Vec<i32>>())?;
            let mut mask = vec![0u32; (of.len() * nk * words).max(1)];
            for (i, &t) in of.iter().enumerate() {
                let t = if lost { (t + 1) % rows.len() } else { t };
                for (j, b) in (0..nk).flat_map(|j| (0..words * 32).map(move |b| (j, b))).filter(|&(j, b)| kept(t, j, b)) {
                    mask[(i * nk + j) * words + b / 32] |= 1 << (b % 32);
                }
            }
            let mb = Buf::new(4 * mask.len())?;
            mb.write(0, &mask)?;
            let rel = up(&of.iter().flat_map(|&t| mixes[t * nq * MIX..][..nq * MIX].iter().copied()).collect::<Vec<f32>>())?;
            let a = AttnArgs {
                pick: if words > 0 { mb.ptr } else { 0 },
                pblock: block as i32,
                pwords: words as i32,
                rel: if far > 0 { rel.ptr } else { 0 },
                rtab: banks.as_ref().map_or(0, |b| if lost { b.1.ptr } else { b.0.ptr }),
                drel: MIX as i32,
                rext: far as i32,
                stride: (nq * MIX) as i32,
                ls_alpha: if far > 0 { TAU.0 } else { 0.0 },
                ls_floor: TAU.1,
                d: d as i32,
                n: of.len() as i32,
                nq: nq as i32,
                nk: nk as i32,
                window: window as i32,
                cap: (tlen * 16) as i32,
                os: row as i32,
                gs: (nq * g_step) as i32,
                g_step: g_step as i32,
                S: SPLITS as i32,
                q_scale: 1.0,
                eps: 1e-6,
                scale,
                sl2: crate::dynamic::attn::sl2(scale),
                softcap,
                qo: qb.ptr,
                kc: keys.0,
                vc: keys.1,
                kpos: pb.ptr,
                part: part.ptr,
                out: out.ptr,
                sink: if sinks { sb.ptr } else { 0 },
                gate: if gated { gb.ptr + 2 * g_at as u64 } else { 0 },
                tab: match (own, rows[of[0]]) {
                    (true, Some((seq, _))) => tb.ptr + (4 * tlen * SEQS[seq].0) as u64,
                    _ => 0,
                },
                ..AttnArgs::default()
            };
            // (every key up to a row's own, and each row's table: of the rows from `from` on)
            let most = if from > 0 { tlen * 16 } else { 0 };
            let upto = |t: usize| {
                let last = rows[t].map_or(0, |r| r.1);
                (0..most).map(move |j| j.min(last) as i32)
            };
            let table = |t: usize| rows[t].map_or(vec![all as i32; tlen], |r| tab[SEQS[r.0].0 * tlen..][..tlen].to_vec());
            let (sel, cnt) = (
                ints(&of.iter().flat_map(|&t| upto(t)).chain([0]).collect::<Vec<i32>>())?,
                ints(&of.iter().map(|&t| rows[t].map_or(0, |r| r.1 as i32 + 1)).collect::<Vec<i32>>())?,
            );
            let tabs = ints(&of.iter().flat_map(|&t| table(t)).collect::<Vec<i32>>())?;
            let ask = crate::kern::picks::Ask {
                q: qb.ptr,
                qs: row,
                gate: gb.ptr,
                gs: nq * g_step,
                kc: keys.0,
                vc: keys.1,
                tab: tabs.ptr,
                ts: tlen,
                sel: sel.ptr,
                cnt: cnt.ptr,
                tmax: most,
                out: out.ptr,
                os: row,
                nq,
                nk,
                part: part.ptr,
                rows: of.len(),
            };
            // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
            let taken = unsafe {
                let others = if from > 0 {
                    picks.leave(dev.stream, &ask, pb.ptr, from + lost as usize, tiles.room(of.len()))?.map(|o| Others { from, ..o })
                } else {
                    None
                };
                (from == 0 || others.is_some())
                    && tiles.launch(
                        dev.stream,
                        &a,
                        (!own).then_some(Slots { slots: slots.ptr, tab: tb.ptr, stride: tlen, several: false, apart: 1 }),
                        others,
                    )?
            };
            dev.sync()?;
            let mut got = vec![0u16; if taken { of.len() * row } else { 0 }];
            out.read(0, &mut got)?;
            Ok(got)
        };
        let whole: Vec<usize> = (0..rows.len()).collect();
        let step = run(&whole, (kb.ptr, vb.ptr), false, false)?;
        if step.is_empty() {
            println!("FAIL a step's rows of {what}: the kernel does not take them");
            ok = false;
            continue;
        }
        // The row and head furthest from its exact values, a share of their size.
        let furthest = |got: &[u16]| -> f64 {
            let off = |(i, want): (usize, &Vec<f64>)| {
                let (mut e, mut w) = (0f64, 0f64);
                for (g, x) in got[i * d..][..d].iter().zip(want) {
                    e += (f32::from_bits((*g as u32) << 16) as f64 - x).powi(2);
                    w += x * x;
                }
                if (e / w).is_nan() {
                    f64::INFINITY
                } else {
                    (e / w).sqrt()
                }
            };
            want.iter().enumerate().filter(|(_, w)| !w.is_empty()).map(off).fold(0f64, f64::max)
        };
        let (off, fault) = (furthest(&step), furthest(&run(&whole, (kf.ptr, vf.ptr), false, false)?));
        let missed = if reads != Reads::Every { Some(furthest(&run(&whole, (kb.ptr, vb.ptr), false, true)?)) } else { None };
        // (rows whose values are not the step's bits: each alone; each through its own table; and the step's sequences from the last to the first)
        let mut differ = [0usize; 3];
        for (t, _) in rows.iter().enumerate().filter(|(_, r)| r.is_some()) {
            differ[0] += (run(&[t], (kb.ptr, vb.ptr), false, false)?[..] != step[t * row..][..row]) as usize;
            differ[1] += (run(&[t], (kb.ptr, vb.ptr), true, false)?[..] != step[t * row..][..row]) as usize;
        }
        let mut turned = whole.clone();
        turned.sort_by_key(|&t| rows[t].map_or(0, |r| SEQS.len() - r.0));
        let other = run(&turned, (kb.ptr, vb.ptr), false, false)?;
        differ[2] = turned.iter().enumerate().filter(|&(i, &t)| other[i * row..][..row] != step[t * row..][..row]).count();
        let padding = rows.iter().enumerate().filter(|(t, r)| r.is_none() && step[t * row..][..row].iter().any(|v| v & 0x7fff != 0)).count();
        let held = off <= OFF && fault > OFF && missed.is_none_or(|x| x > OFF) && differ == [0; 3] && padding == 0;
        ok &= held;
        println!(
            "{} a step's {} rows of {what}, of {} sequences: the furthest row {off:.2e} (bound {OFF:.1e}), with a key read beside its place {fault:.2e} ({}); rows not the step's bits: {} alone, {} through \
             their own table, {} with the sequences in another order; {padding} padding rows not zero{}",
            if held { "ok  " } else { "FAIL" },
            rows.iter().flatten().count(),
            SEQS.len(),
            if fault > OFF { "seen" } else { "NOT SEEN" },
            differ[0],
            differ[1],
            differ[2],
            missed.map_or(String::new(), |x| {
                let what = match reads {
                    Reads::Blocks(_) => "a row that reads by another's mask",
                    Reads::Bias(_) => "a bias of the distance beside",
                    _ => "a row that neither launch takes",
                };
                format!("; {what}: {}", if x > OFF { "seen" } else { "NOT SEEN" })
            }),
        );
    }
    ok &= ends::check(dev, &mut tiles, rnd)?;
    ok &= firsts::check(dev, &mut tiles, rnd)?;
    Ok(ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_steps_attention_in_tiles_runs_only_on_the_gpus_it_was_made_for() {
        assert!(class_takes((9, 0), 114) && class_takes((9, 0), 132));
        assert!(!class_takes((9, 0), 92), "each processor would have more of the blocks");
        assert!(!class_takes((8, 9), 142) && !class_takes((8, 6), 84) && !class_takes((12, 0), 188));
    }

    #[test]
    fn every_form_fits_the_blocks_of_the_gpus_that_take_it() {
        // (227 KiB a block on Hopper, 99 on Ada and Ampere's smaller GPUs, whose blocks lack the room for heads of 512 alone)
        for (d, keys, by) in [(64, 64, Scores::Mask), (128, 32, Scores::Mask), (64, 64, Scores::Bias), (128, 32, Scores::Bias)] {
            assert!(smem(d, 1, 4, keys, false) + more(4, keys, by) <= 99 << 10, "{d} {by:?}");
        }
        let over = |room: u32| FORMS.iter().filter(|&&(d, warps, groups, keys)| smem(d, warps, groups, keys, false) > room).map(|f| f.0).collect::<Vec<u32>>();
        assert_eq!((over(227 << 10), over(99 << 10)), (vec![], vec![512]));
    }

    /// The kernel that adds the parts of a few rows' keys is held to the registers of a block with a thread for each value of the widest heads: without a bound it had too many for heads of 512, and the driver refused the launch.
    #[test]
    fn the_parts_of_the_widest_heads_have_room_for_their_registers() {
        let widest = FORMS.iter().map(|f| f.0).max();
        let bound = crate::kt::BOUNDS.iter().find(|b| b.0 == "attn_step_merge_few").map(|b| b.1.parse().expect("a number"));
        assert_eq!((widest, bound), (Some(512), Some(512u32)));
    }

    /// An attention that the GPU library's decode has a kernel for takes the tiles at the shapes, the rows and the number of rows a sequence that a line names, and at no others.
    #[test]
    fn the_tiles_come_before_the_library_only_where_a_line_says_so() {
        let takes = |shape: (i32, i32, usize), several: bool| (1..=128).filter(|&n| ahead(AHEAD, shape, n, several)).collect::<Vec<usize>>();
        let (sliding, every) = ((256, 2, 1_024), (512, 16, 0));
        assert_eq!(takes(sliding, true), (17..=128).collect::<Vec<_>>());
        assert!(takes(sliding, false).is_empty(), "a row a sequence is the decode's");
        assert_eq!((takes(every, true), takes(every, false)), ((32..=128).collect(), (32..=64).collect()));
        assert_eq!((takes((128, 4, 0), true), takes((128, 4, 0), false)), ((17..=64).collect(), vec![64]));
        assert_eq!((takes((256, 4, 0), true), takes((256, 4, 0), false)), ((17..=64).collect(), vec![64]));
        // (another window, no window, and other heads are not a line's)
        assert!([(256, 2, 4_096), (256, 2, 0), (512, 16, 1_024), (128, 2, 0), (512, 2, 0)].iter().all(|&s| takes(s, true).is_empty()));
        for l in AHEAD {
            assert!(class_takes(l.class.0, l.class.1) && FEW_ROWS < l.rows.0 && l.rows.0 <= l.rows.1 && l.window.0 <= l.window.1, "{l:?}");
            assert!(FORMS.iter().any(|f| f.0 as i32 == l.d && l.heads >= 1 && l.heads <= 16 * f.2 as i32), "no form: {l:?}");
        }
    }

    #[test]
    fn a_rows_parts_have_places_of_their_own() {
        // (most, shortest: of a step of many rows, and of one of a few; block: the most rows of one sequence in a block)
        for (few, most, shortest, block) in [(false, PLACES, SHORTEST, 64), (true, FEW_PLACES, FEW_SHORTEST, FEW_ROWS)] {
            // (every key read: so many parts at most, of whole tiles, at any position)
            let every = Cut::of(0, few);
            assert!(every.places == most && every.room >= most);
            for p in (0..20_000).chain([65_535, 65_536, 131_071, 262_143, 1_048_575]) {
                let unit = every.unit_at(p);
                assert!(p / unit < most && unit >= shortest && unit.is_multiple_of(64), "{p}: {unit}");
            }
            // (a window's: from the first row's first key to the last key of the last row of a block)
            for window in [1, 32, 256, 1_000, 1_024, 4_000, 4_096, 32_768] {
                let cut = Cut::of(window, few);
                let (unit, places) = (cut.unit_at(0), cut.places);
                assert!(places <= most && unit.is_multiple_of(64), "{window}: {places}");
                for p in 0..3 * window.max(300) {
                    let first = (p + 1).saturating_sub(window) / unit;
                    assert!((p + block - 1) / unit - first < places, "a window of {window}, a block from {p} on");
                }
            }
        }
        // (a window on both sides of a row whose last key is some rows on: from its first row's first key to the last)
        for (few, after) in [(true, FEW_ROWS), (false, 64), (false, 128), (false, 512)] {
            for window in [6, 300, 1_024, 2_048, 2_049, 4_096] {
                let cut = Cut::of_both(window, few, after).expect("room for its parts");
                assert!(cut.places <= if few { FEW_ROOM } else { PLACES } && cut.unit == Cut::of(window, few).unit, "{window}: {cut:?}");
                for p in 0..3 * window {
                    let (first, last) = ((p + 1).saturating_sub(window), p + after.min(window) - 1);
                    assert!(last / cut.unit as usize - first / (cut.unit as usize) < cut.places, "a window of {window} on both sides, a row at {p}");
                }
            }
        }
        // (more rows than there are places for the parts of their keys: another kernel's)
        assert!(Cut::of_both(4_096, false, 4_096).is_none() && Cut::of_both(0, false, 4).is_none());
        // (2,048 keys are a part for each 64 of them in a step of a few rows)
        assert_eq!(
            (Cut::of(0, true).unit_at(2_047), Cut::of(1_024, true).unit, Cut::of(0, false).unit_at(2_047), Cut::of(1_024, false).unit),
            (64, 64, 256, 256)
        );
    }
}
