//! Which kernel makes a product of a packed matrix: the order in which `Dyn::lin_whole` asks for one, apart from the GPU, so that a test holds it for every number of rows and every GPU class.
//!
//! What each kernel takes is said where it is made: src/skinny.rs (the few-row products, and the tiles that all processors share), src/dense_hopper.rs (Hopper's of a step's rows and of many), `Dyn::decodes`
//! (the matrix decoded, then a dense product), and src/fold.rs (the library's, which take the rest).

use super::rows::EXACT_ROWS;
use crate::ffi::Result;

/// The kernel of a product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Way {
    /// The tile of 1 to 16 rows on Hopper (`SkinnyKern::first`).
    First,
    /// The products of so many rows by the smaller matrices there, a block a few whole outputs (`SkinnyKern::whole`).
    Whole,
    /// The tile of 17 to 64 rows that decode, on Ada (`SkinnyKern::tile`); on Hopper, of any so many: those that only make guesses, by a draft model's own matrices, and the model's where it is asked for (`dense_hopper::Steps`).
    Tile,
    /// Hopper's of 17 to 64 rows, and of some matrices to 96 or 128 (`DenseHopper::run_step`).
    Step,
    /// The few-row products (`SkinnyKern::gemv`).
    Few,
    /// Launches of 16 rows, each by the kernel of so many.
    Sixteens,
    /// Hopper's of many rows (`DenseHopper::run`).
    Many,
    /// The matrix decoded into memory, then a dense product.
    Decoded,
    /// The library's packed product.
    Library,
}

/// What a kernel's own rule is asked of the matrix, the rows and the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ask {
    First,
    Whole,
    Tile,
    Step,
    /// Whether the few-row products take so many rows.
    Few,
    /// Whether they take longer than the library's at so many (`SkinnyKern::lags`).
    Lags,
    /// Whether a row's bits are not to turn on how many such rows there are (`Dyn::same_rows_most`).
    Same,
    Many,
    Decoded,
}

/// The kernel of a product of `m` rows, the first `dec` of its pass rows that decode, by what `takes` says of the matrix.
///
/// Over 16 rows, where every one decodes and no tile takes the matrix: the few-row product where the matrix has it, and where a row's bits are not to turn on how many such rows there are every other
/// matrix's product in launches of 16; where they may, the few-row product where it is the faster one. A prompt's rows over 16 take the product of many rows or the library's, alone or beside rows that decode.
pub(super) fn way(m: usize, dec: usize, takes: impl Fn(Ask) -> Result<bool>) -> Result<Way> {
    for (ask, way) in [(Ask::Whole, Way::Whole), (Ask::First, Way::First), (Ask::Tile, Way::Tile), (Ask::Step, Way::Step)] {
        if takes(ask)? {
            return Ok(way);
        }
    }
    let few = m <= EXACT_ROWS || dec >= m;
    let same = few && takes(Ask::Same)?;
    if few && takes(Ask::Few)? && (same || !takes(Ask::Lags)?) {
        return Ok(Way::Few);
    }
    if same && m > EXACT_ROWS {
        return Ok(Way::Sixteens);
    }
    Ok(if takes(Ask::Many)? {
        Way::Many
    } else if takes(Ask::Decoded)? {
        Way::Decoded
    } else {
        Way::Library
    })
}

/// The most rows of a launch of a product that has `streams` rows for each of a pass's `n` tokens, which all decode or not (`decode`): where every token of so many has the bits of its own pass (16 of any
/// kind, or `own` that decode: `Dyn::exact_rows_most`), as many rows as have theirs; else all at once.
pub(super) fn stream_rows(n: usize, streams: usize, decode: bool, own: usize) -> usize {
    match n {
        _ if decode && n <= own => own,
        _ if n <= EXACT_ROWS => EXACT_ROWS,
        _ => n * streams,
    }
}

/// Whether a head's rows of a launch are by the tile of 1 to 16 rows where it takes the matrix (`first`): by the one that a head's sums may have (`SkinnyKern::heads_take`), or where a development build asks for it (`head_at_once`).
pub(super) fn head_by_tile(first: bool, heads: bool) -> bool {
    first && heads
}

/// Whether a head's `m` rows are the library's product all at once, by one of its kernels at every number of them (`fold::linear_wide_alike`): where Hopper's own product makes the rows of a step past 16
/// (`steps`), which is not the head's, and a row's bits are not to turn on how many such rows there are (`same`). `sliced`: in launches of 16 rows by their own tile (GLYD_ENGINE_HEAD_SLICES=1, a development build's).
pub(super) fn head_at_once(m: usize, same: bool, steps: bool, sliced: bool) -> bool {
    same && steps && !sliced && (EXACT_ROWS + 1..=crate::fold::WIDE_ROWS as usize).contains(&m)
}

/// The rows of a head's next launch, `left` of them still to be made: past the most of a step's products (`fold::WIDE_ROWS`) as many as Hopper's product of many rows has in a tile (`DenseHopper::run_wide`), where
/// `many` says it takes so many; else a step's products' most. So a head's rows up to those have the bits they had, and in a longer pass a row's turn on how many there are, as its layers' do.
pub(super) fn head_launch(left: usize, many: impl Fn(usize) -> bool) -> usize {
    let (step, n) = (crate::fold::WIDE_ROWS as usize, left.min(crate::dense_hopper::HEAD_ROWS));
    if n > step && many(n) {
        n
    } else {
        left.min(step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense_hopper::Steps;
    use crate::{dense_hopper, experts_core, experts_hopper, experts_tile, fold, skinny};
    use glyd_gpu::pack::{INT4H_TAG, INT4_TAG, INT5_TAG, INT6_TAG};

    /// A GPU: its compute capability, processors and name.
    type Gpu = ((i32, i32), i32, &'static str);
    const H100: Gpu = ((9, 0), 114, "NVIDIA H100 PCIe");
    /// (a slice of a Hopper GPU is a class of its own: nothing was measured on one)
    const SLICE: Gpu = ((9, 0), 60, "NVIDIA H100 PCIe MIG 3g.40gb");
    const OTHERS: [Gpu; 10] = [
        ((8, 9), 58, "NVIDIA L4"),
        ((8, 9), 80, "NVIDIA GeForce RTX 4080 SUPER"),
        ((8, 9), 128, "NVIDIA GeForce RTX 4090"),
        ((8, 9), 142, "NVIDIA L40S"),
        ((8, 0), 108, "NVIDIA A100-SXM4-40GB"),
        ((8, 6), 72, "NVIDIA A10G"),
        ((8, 6), 82, "NVIDIA GeForce RTX 3090"),
        SLICE,
        ((10, 0), 148, "NVIDIA B200"),
        ((12, 0), 168, "NVIDIA GeForce RTX 5090"),
    ];
    /// The block layouts; None: the 12-bit one.
    const LAYOUTS: [Option<u32>; 5] = [Some(INT4_TAG), Some(INT5_TAG), Some(INT6_TAG), Some(INT4H_TAG), None];

    /// What a pass is of (rows that decode, or a prompt's), and what the model says: whether it has experts, and whether its products of a few rows are the engine's on a GPU nobody measured
    /// (`ModelDesc::few_rows_as_before`); and which kernels a whole Hopper GPU's steps past 16 rows are to have.
    #[derive(Clone, Copy, Debug)]
    struct Pass {
        step: bool,
        experts: bool,
        before: bool,
        steps: Steps,
        /// By a draft model's own matrices (`PackBuf::guesses`).
        drafts: bool,
        /// By a shared expert's, on an engine that launches it beside the other experts (`Dyn::keeps_the_tile`).
        beside: bool,
    }
    const STEP: Pass = Pass { step: true, experts: false, before: false, steps: Steps::Tiles, drafts: false, beside: false };
    const PROMPT: Pass = Pass { step: false, ..STEP };
    const EXPERTS: Pass = Pass { experts: true, ..STEP };
    const BEFORE: Pass = Pass { before: true, ..STEP };

    /// `way` by the rules alone, for a matrix of (rows, cols) in `layout`.
    fn of((cc, sms, name): Gpu, layout: Option<u32>, (rows, cols): (usize, usize), m: usize, pass: Pass) -> Way {
        let code = fold::gpu_code(cc, name);
        let (known, blocks) = (skinny::measured(cc, sms), layout.is_some());
        let (first, many) = (skinny::first_measured(cc, sms), dense_hopper::measured(cc, sms));
        let few = |m: usize| {
            let most = if known { skinny::MOST_ROWS } else { EXACT_ROWS };
            m <= most && layout.is_some_and(|l| skinny::ours(l, (rows, cols), known, sms, pass.before && !first))
        };
        let route = |m: i64| fold::route(code, !blocks, rows as i64, cols as i64, m);
        let unpacker = match layout {
            None => fold::Unpacker::Twelve { hb4: 0, xmax: 4 },
            Some(INT4_TAG) => fold::Unpacker::Int4,
            Some(INT5_TAG) => fold::Unpacker::Int5,
            Some(INT6_TAG) => fold::Unpacker::Int6,
            Some(_) => fold::Unpacker::Int4H(16),
        };
        // (`SkinnyKern::first_takes`, and a step's rows past 16)
        let shaped = first && skinny::first_shape(rows, cols);
        let steps = if many { pass.steps } else { Steps::Library };
        // (`Dyn::as_a_step`: on a whole Hopper GPU a prompt's pass of so few rows too)
        let past = (pass.step || steps != Steps::Library) && (EXACT_ROWS + 1..=dense_hopper::STEP_ROWS).contains(&m);
        let step = blocks
            && (past && steps == Steps::Own && dense_hopper::step_shape(rows, cols)
                || steps == Steps::Tiles && (dense_hopper::tiles_take(rows, cols, m, dense_hopper::STEP_ROWS) || dense_hopper::fed_take(rows, cols, m, false)));
        let slices = past && shaped && blocks && rows >= skinny::LARGE && steps == Steps::First;
        way(m, if pass.step || slices { m } else { 0 }, |ask| {
            Ok(match ask {
                // (Hopper's own are the block layouts': the lossless one has them where a development build asks for them, `dense_hopper::lossless_asked`)
                Ask::First => m <= skinny::FIRST_ROWS && shaped && skinny::first_rows(rows, cols) && blocks,
                Ask::Whole => m <= skinny::FIRST_ROWS && first && skinny::whole::shape(rows, cols) && blocks,
                Ask::Tile => {
                    // (`SkinnyKern::guesses_take`)
                    let guesses =
                        pass.drafts && matches!(steps, Steps::Library | Steps::Anew) && shaped && blocks && (EXACT_ROWS + 1..=skinny::TILE_ROWS).contains(&m);
                    past && (known && few(1) || matches!(steps, Steps::Shared | Steps::Anew) && shaped && blocks)
                        || guesses
                        || pass.beside && step && shaped && m <= skinny::TILE_ROWS
                }
                Ask::Step => step,
                Ask::Few => few(m),
                Ask::Lags => skinny::lagging(rows, cols, m, sms),
                // (a model in the 12-bit layout has the library's product at 17 to 64 rows: `Dyn::few_rows_most`)
                Ask::Same => {
                    let one = blocks && (known || steps != Steps::Library);
                    m <= if pass.experts || !one { EXACT_ROWS } else { skinny::TILE_ROWS } || slices
                }
                Ask::Many => many && blocks && dense_hopper::enough(rows, cols, m, false),
                Ask::Decoded => !(blocks && many) && m > 64 && super::super::decodes_by(m, !blocks, super::super::unpacks_from(code, unpacker), &route)?,
            })
        })
        .expect("a rule")
    }

    /// Every number of rows of a pass has one kernel on a whole Hopper GPU, and which: for the largest matrices of a layer, for those whose work is worth a launch of many rows from 128 rows on, for a small one
    /// (`skinny::LARGE`), and for one too small for any of Hopper's own at a few rows.
    #[test]
    fn a_product_of_any_number_of_rows_has_its_kernel_on_hopper() {
        use Way::*;
        const M: [usize; 13] = [1, 16, 17, 64, 65, 128, 255, 256, 512, 1024, 2048, 4096, 8192];
        let row = |layout, shape, pass| M.map(|m| of(H100, layout, shape, m, pass));
        // (17 to 64 rows of a step or of a prompt: the tiles of as many rows, and what each of the others is where it is asked for)
        assert_eq!(
            [None, Some("0"), Some("null"), Some("own"), Some("anew")].map(Steps::of),
            [Steps::Tiles, Steps::Library, Steps::Library, Steps::Own, Steps::Anew]
        );
        for layout in &LAYOUTS {
            // (a lossless matrix has the library's product whatever a step's rows are to have, and past the 1,024 rows that one takes at once the decoded matrix's)
            if layout.is_none() {
                for shape in [(30720, 3840), (3840, 4096), (512, 4096)] {
                    for steps in [Steps::Library, Steps::Own, Steps::Tiles, Steps::Shared, Steps::Anew, Steps::First] {
                        for pass in [STEP, EXPERTS, BEFORE, PROMPT].map(|p| Pass { steps, ..p }) {
                            let ways = row(*layout, shape, pass);
                            assert!(M.iter().zip(ways).all(|(&m, w)| w == if m <= 1024 { Library } else { Decoded }), "{shape:?}, {pass:?}: {ways:?}");
                        }
                    }
                }
                continue;
            }
            for (steps, by) in
                [(Steps::Library, Library), (Steps::Own, Step), (Steps::Tiles, Step), (Steps::Shared, Tile), (Steps::Anew, Tile), (Steps::First, Sixteens)]
            {
                for pass in [STEP, EXPERTS, BEFORE, PROMPT].map(|p| Pass { steps, ..p }) {
                    // (the tiles that a thread feeds take both up to 128)
                    let past = |else_by| if steps == Steps::Tiles { Step } else { else_by };
                    assert_eq!(
                        row(*layout, (30720, 3840), pass),
                        [First, First, by, by, past(Many), past(Many), Many, Many, Many, Many, Many, Many, Many],
                        "{pass:?}"
                    );
                    assert_eq!(
                        row(*layout, (3840, 4096), pass),
                        [First, First, by, by, past(Library), past(Many), Many, Many, Many, Many, Many, Many, Many],
                        "{pass:?}"
                    );
                }
            }
            // (1 to 16 rows by a small matrix have a block for a few outputs, whatever 17 to 64 are to have)
            let small = |few| [Whole, Whole, few, few, Library, Library, Library, Library, Library, Many, Many, Many, Many];
            for (steps, of_replies, of_a_prompt) in [
                (Steps::Library, Library, Library),
                (Steps::Own, Sixteens, Library),
                (Steps::Tiles, Step, Step),
                (Steps::Shared, Tile, Tile),
                (Steps::Anew, Tile, Tile),
                (Steps::First, Sixteens, Library),
            ] {
                assert_eq!(row(*layout, (512, 4096), Pass { steps, ..STEP }), small(of_replies), "{steps:?}");
                // (a prompt's rows by a matrix that the form asked for does not take: the library's, all at once)
                assert_eq!(row(*layout, (512, 4096), Pass { steps, ..PROMPT }), small(of_a_prompt), "{steps:?}");
            }
            assert_eq!(row(*layout, (512, 4096), EXPERTS), small(Step));
            // (one too small for the tile: the library's product, and under 17 to 64 rows that decode of a model without experts, whose bits are not to turn on how many they are, that product in launches of 16)
            for (pass, few) in [(STEP, Sixteens), (EXPERTS, Library), (PROMPT, Library), (Pass { steps: Steps::Library, ..STEP }, Library)] {
                assert_eq!(row(*layout, (192, 8192), pass)[..4], [Library, Library, few, few], "{layout:?}, {pass:?}");
            }
        }
    }

    /// A draft model's own matrices have what the model's have, at every number of rows and on every GPU; but where the model's are asked to be the library's they have the shared tile at 17 to 64 rows on a whole Hopper GPU, by
    /// their shape and layout, whatever the pass's rows are.
    #[test]
    fn a_draft_models_own_matrices_have_the_tile_on_hopper() {
        const SHAPES: [(usize, usize); 8] = [(4096, 2688), (512, 2688), (2688, 4096), (6144, 2688), (2688, 6144), (256, 2048), (192, 8192), (30720, 3840)];
        for gpu in std::iter::once(H100).chain(OTHERS) {
            for (layout, shape) in LAYOUTS.iter().flat_map(|l| SHAPES.map(|s| (*l, s))) {
                for m in (1..=70).chain([128, 255, 256, 1024]) {
                    for pass in [STEP, PROMPT, EXPERTS] {
                        assert_eq!(
                            of(gpu, layout, shape, m, Pass { drafts: true, ..pass }),
                            of(gpu, layout, shape, m, pass),
                            "{gpu:?}, {layout:?}, {shape:?}, {m} rows, {pass:?}"
                        );
                        let pass = Pass { steps: Steps::Library, ..pass };
                        let (own, model) = (of(gpu, layout, shape, m, Pass { drafts: true, ..pass }), of(gpu, layout, shape, m, pass));
                        let tile = gpu == H100 && layout.is_some() && shape != (192, 8192) && (17..=64).contains(&m);
                        assert_eq!(own, if tile { Way::Tile } else { model }, "{gpu:?}, {layout:?}, {shape:?}, {m} rows, {pass:?}");
                        assert!(gpu != H100 || model != Way::Tile, "{layout:?}, {shape:?}, {m} rows, {pass:?}");
                    }
                }
            }
        }
        // (a development build that asks for one of the forms has it for every matrix)
        for (steps, way) in
            [(Steps::Own, Way::Step), (Steps::Tiles, Way::Step), (Steps::Shared, Way::Tile), (Steps::Anew, Way::Tile), (Steps::First, Way::Sixteens)]
        {
            assert_eq!(of(H100, Some(INT6_TAG), (4096, 2688), 32, Pass { drafts: true, steps, ..STEP }), way, "{steps:?}");
        }
    }

    /// A shared expert's two matrices, which the engine asks for as it does for its own (src/dynamic/shared.rs): up to 16 rows by the products of whole rows, more of a step by those of a step up to 128, a prompt's by its product
    /// of many rows from the work that is worth a launch, and one too small for them by the library's as before.
    #[test]
    fn a_shared_experts_matrices_have_their_kernels_on_hopper() {
        use Way::*;
        const M: [usize; 12] = [1, 16, 17, 64, 65, 128, 180, 181, 859, 1024, 2048, 8192];
        let row = |shape, pass| M.map(|m| of(H100, Some(INT6_TAG), shape, m, pass));
        let own = Pass { steps: Steps::Own, ..EXPERTS };
        for shape in [(3712, 2688), (2688, 3712)] {
            assert_eq!(row(shape, own), [Whole, Whole, Step, Step, Library, Library, Library, Many, Many, Many, Many, Many], "{shape:?}");
            for pass in [EXPERTS, PROMPT] {
                assert_eq!(row(shape, pass), [Whole, Whole, Step, Step, Step, Step, Library, Many, Many, Many, Many, Many], "{shape:?}, {pass:?}");
                // (beside the other experts, on a second stream: a kernel whose blocks do not wait for one another; of more rows than go there, the step's own again)
                let beside = Pass { beside: true, ..pass };
                assert_eq!(row(shape, beside), [Whole, Whole, Tile, Tile, Step, Step, Library, Many, Many, Many, Many, Many], "{shape:?}, {pass:?}");
                assert!((17..=64).all(|m| super::super::aside::stands_aside(of(H100, Some(INT6_TAG), shape, m, beside))), "{shape:?}, {pass:?}");
            }
        }
        assert_eq!(row((2048, 512), own), [Whole, Whole, Step, Step, Library, Library, Library, Library, Library, Library, Many, Many]);
        assert_eq!(row((1024, 2048), own), [Whole, Whole, Library, Library, Library, Library, Library, Library, Many, Many, Many, Many]);
        // (a small one's products of a step of any size may go beside the other experts)
        for (shape, m) in [(2048, 512), (1024, 2048)].into_iter().flat_map(|shape| (1..=128).map(move |m| (shape, m))) {
            assert!(super::super::aside::stands_aside(of(H100, Some(INT6_TAG), shape, m, Pass { beside: true, ..EXPERTS })), "{shape:?}, {m} rows");
        }
    }

    /// No other class of GPU takes a kernel of Hopper's, at any shape, layout or number of rows, and a slice of a Hopper GPU keeps the few-row products of a model that has them.
    #[test]
    fn no_other_gpu_takes_hoppers_products() {
        for gpu in OTHERS {
            for layout in LAYOUTS {
                for shape in [(30720, 3840), (3840, 15360), (3840, 4096), (2048, 512), (512, 4096), (262_144, 2688)] {
                    for m in (1..=70).chain([128, 255, 256, 512, 1024, 2048, 4096, 8192]) {
                        for pass in [
                            STEP,
                            PROMPT,
                            EXPERTS,
                            BEFORE,
                            Pass { steps: Steps::Own, ..STEP },
                            Pass { steps: Steps::Tiles, ..STEP },
                            Pass { steps: Steps::Library, ..STEP },
                            Pass { steps: Steps::First, ..STEP },
                        ] {
                            let w = of(gpu, layout, shape, m, pass);
                            assert!(!matches!(w, Way::First | Way::Whole | Way::Step | Way::Many), "{gpu:?}, {layout:?}, {shape:?}, {m} rows, {pass:?}: {w:?}");
                        }
                    }
                }
            }
        }
        for m in 1..=EXACT_ROWS {
            assert_eq!(of(SLICE, Some(INT4_TAG), (30720, 3840), m, BEFORE), Way::Few, "{m}");
            assert_eq!(of(H100, Some(INT4_TAG), (30720, 3840), m, BEFORE), Way::First, "{m}");
        }
    }

    /// A head's rows past 16 are the library's at once on a GPU whose step has Hopper's own product, and nowhere else; those up to 16 are by the layers' tile only where that one is a head's too.
    #[test]
    fn a_heads_rows_past_sixteen_are_at_once_where_a_steps_are_hoppers() {
        for m in 1..=80 {
            assert_eq!(head_at_once(m, true, true, false), (17..=64).contains(&m), "{m}");
            assert!(!head_by_tile(true, false) && head_by_tile(true, true) && !head_by_tile(false, true));
            assert!(!head_at_once(m, true, true, true) && !head_at_once(m, true, false, false) && !head_at_once(m, false, true, false), "{m}");
        }
    }

    /// A head's rows in launches: all of them, in order; up to 64 as they were, past them as many as Hopper's product has in a tile, and where it takes none a step's products' most at a time.
    #[test]
    fn a_heads_rows_are_launched_as_many_as_their_product_takes() {
        let launches = |m: usize, many: &dyn Fn(usize) -> bool| {
            let mut left = m;
            std::iter::from_fn(|| {
                let n = if left > 0 { head_launch(left, many) } else { 0 };
                left -= n;
                (n > 0).then_some(n)
            })
            .collect::<Vec<usize>>()
        };
        let (all, none) = (|_: usize| true, |_: usize| false);
        for m in 1..=64 {
            assert_eq!((launches(m, &all), launches(m, &none)), (vec![m], vec![m]));
        }
        assert_eq!([65, 100, 128].map(|m| launches(m, &all)), [vec![65], vec![100], vec![128]]);
        assert_eq!([129, 192, 193, 256].map(|m| launches(m, &all)), [vec![128, 1], vec![128, 64], vec![128, 65], vec![128, 128]]);
        assert_eq!([65, 128, 256].map(|m| launches(m, &none)), [vec![64, 1], vec![64, 64], vec![64; 4]]);
        // (a matrix too small for it up to a hundred rows)
        assert_eq!(launches(228, &|n| n > 100), [128, 64, 36]);
    }

    /// A step of 1 to 16 rows has one kernel of each kind for all of them, or kernels of the same bits: a conversation's next token has the same scores alone, beside others' and beside its own guesses. Every kind that is chosen by
    /// a step's rows is asked here, over the shapes of the families that have it; where one changes inside of those rows, this says which and at how many.
    #[test]
    fn a_row_has_the_same_kernels_in_every_step_of_up_to_16_rows() {
        /// The numbers of rows at which what `of` says of a step changes, with what it says from there on.
        fn borders<T: PartialEq + std::fmt::Debug>(of: impl Fn(usize) -> T) -> Vec<(usize, T)> {
            (2..=EXACT_ROWS).filter(|&t| of(t) != of(t - 1)).map(|t| (t, of(t))).collect()
        }
        let mut found = Vec::new();
        for gpu in std::iter::once(H100).chain(OTHERS) {
            // (the products: a layer's, a head's, a shared expert's, a draft model's)
            for layout in LAYOUTS {
                for shape in [(30720, 3840), (3840, 15360), (9856, 2048), (3840, 4096), (2048, 512), (512, 4096), (192, 8192), (1024, 2048), (262_144, 2688)] {
                    for pass in [STEP, PROMPT, EXPERTS, BEFORE, Pass { drafts: true, ..STEP }] {
                        for b in borders(|m| of(gpu, layout, shape, m, pass)) {
                            found.push(format!("{}: a product by {shape:?} in {layout:?}, {pass:?}: {b:?}", gpu.2));
                        }
                    }
                }
            }
            // (the experts: 256 and 48 with a gate, as wide ones as Gemma's, and those with none whose second matrix is in blocks or by rows, as Nemotron's. The launches of `experts_core` have the step products' bits)
            for (experts, hidden, inter, gated, second, k) in [
                (256, 2048, 512, true, true, 8),
                (48, 1280, 512, true, true, 4),
                (128, 2816, 704, true, true, 8),
                (128, 2688, 1856, false, true, 6),
                (128, 2688, 1856, false, false, 6),
            ] {
                for layout in 0..3 {
                    let l = Layer { tile: experts_tile::Layer { layout, experts, hidden, inter, gated, second }, k };
                    let kind = |t| match self::experts(gpu, l, t, true, false) {
                        Experts::Two | Experts::Four => Experts::Steps,
                        other => other,
                    };
                    // (one border there is: experts without a gate have the launch of a round's rows from 2 rows on, on a whole Hopper GPU, where a row alone would wait for it. Every step of more has one set of bits)
                    let alone = |b: &(usize, Experts)| !gated && gpu == H100 && *b == (2, Experts::Tile);
                    found.extend(borders(kind).iter().filter(|b| !alone(b)).map(|b| format!("{}: the experts of {l:?}: {b:?}", gpu.2)));
                }
            }
            // (the attention: Qwen's, Gemma's sliding and global layers, Granite's, Dory's and Cosmos's; a sequence's own token alone, or with guesses beside it)
            for shape in [(256, 4, 0), (256, 2, 1_024), (512, 16, 0), (512, 4, 0), (128, 4, 0), (128, 16, 0), (128, 8, 4_096)] {
                let of = |t: usize, several: bool| crate::kern::step_attn::of_a_step((gpu.0, gpu.1), shape, t, several);
                found.extend(borders(|t| of(t, false)).iter().map(|b| format!("{}: the attention {shape:?}, a row a sequence: {b:?}", gpu.2)));
                found.extend(
                    (1..=EXACT_ROWS).filter(|&t| of(t, true) != of(1, false)).map(|t| format!("{}: the attention {shape:?} with guesses, {t} rows", gpu.2)),
                );
            }
        }
        // (the mix of several streams, on the one class of GPU that has its matrices in bf16)
        found.extend(borders(crate::mix_parts::plain::of_a_step).iter().map(|b| format!("the mix by plain matrices: {b:?}")));
        assert!(found.is_empty(), "{} borders inside of a step's first {EXACT_ROWS} rows:\n{}", found.len(), found.join("\n"));
    }

    /// A pass of up to 16 tokens, or of as many as have their own bits where all decode, has a product of several rows a token in launches of no more rows than have theirs; one token has its one launch.
    #[test]
    fn a_product_of_several_rows_a_token_keeps_each_tokens_bits() {
        for streams in [1, 2, 4] {
            for own in [EXACT_ROWS, skinny::MOST_ROWS] {
                for n in 1..=80 {
                    for decode in [true, false] {
                        let most = stream_rows(n, streams, decode, own);
                        let held = if decode { own } else { EXACT_ROWS };
                        assert_eq!(most, if n <= held { held } else { n * streams }, "{n} x {streams}, {decode}, {own}");
                        assert!(n > held || most <= held);
                    }
                }
            }
        }
        assert!(stream_rows(4, 4, true, EXACT_ROWS) >= 16, "a user with three guesses has one launch");
    }

    /// A layer of experts as Hopper's one launch of a round takes it, and the choices of a row.
    #[derive(Clone, Copy, Debug)]
    struct Layer {
        tile: experts_tile::Layer,
        k: usize,
    }

    /// What computes the experts of a pass.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Experts {
        /// Hopper's own of many rows (src/experts_hopper.rs).
        Hopper,
        /// One launch of a round of replies on Hopper (src/experts_tile.rs).
        Tile,
        /// One launch, two blocks a processor, or four (src/experts_core.rs `Form::Few`).
        Two,
        Four,
        /// One launch for many rows (`Form::Many`).
        Many,
        /// The two step products (`fold::moe`).
        Steps,
    }

    /// The experts of a pass of `t` rows, as `moe::MoeLayer::experts_products` asks for them; `may`: the pass may give a row other bits by how many come beside it; `exact`: replies are exact.
    fn experts((cc, sms, name): Gpu, l: Layer, t: usize, may: bool, exact: bool) -> Experts {
        let (code, sms, may) = (fold::gpu_code(cc, name), sms as i64, may && !exact);
        if experts_hopper::takes(experts_hopper::rows_of(code, sms), t, may, false, exact) {
            return Experts::Hopper;
        }
        if may && experts_tile::rows_of(code, sms, &l.tile, l.k).is_some_and(|rows| rows.contains(&t)) {
            return Experts::Tile;
        }
        // (the other launches are for experts with a gate, at four bits, both of whose matrices are in blocks)
        let (e, core) = (l.tile.experts, l.tile.gated && l.tile.layout == 0 && l.tile.second);
        match experts_core::pairs_for(code, sms, exact).filter(|_| core) {
            Some(_) if t <= experts_core::ROWS => Experts::Two,
            Some(_) if experts_core::few(code, sms, e, (t, l.k)) => Experts::Four,
            Some(pairs) if (pairs.start * e..pairs.end * e).contains(&(t * l.k)) => Experts::Many,
            _ => Experts::Steps,
        }
    }

    /// Where a step's experts change from the step products to the one launch of a round's rows, by a layer's shape and layout: with a gate at five and six bits past the first 16 rows, at four bits past the 64 that another launch with the
    /// step products' bits has, and without a gate at two. A row alone always has the step products' bits, and no other GPU has the launch.
    #[test]
    fn a_steps_experts_change_products_by_their_shape() {
        use Experts::*;
        const T: [usize; 9] = [1, 2, 8, 16, 17, 32, 48, 64, 128];
        let gated = |layout| Layer { tile: experts_tile::Layer { layout, experts: 256, hidden: 2048, inter: 512, gated: true, second: true }, k: 8 };
        let plain = |layout, second| Layer { tile: experts_tile::Layer { layout, experts: 128, hidden: 2688, inter: 1856, gated: false, second }, k: 6 };
        let row = |gpu, l| T.map(|t| experts(gpu, l, t, true, false));
        for l in [gated(1), gated(2)] {
            assert_eq!(row(H100, l), [Steps, Steps, Steps, Steps, Tile, Tile, Tile, Tile, Tile], "{l:?}");
        }
        assert_eq!(row(H100, gated(0)), [Two, Two, Two, Two, Four, Four, Four, Four, Tile]);
        for l in [plain(0, false), plain(0, true), plain(1, false), plain(1, true)] {
            assert_eq!(row(H100, l), [Steps, Tile, Tile, Tile, Tile, Tile, Tile, Tile, Tile], "{l:?}");
        }
        assert_eq!(row(H100, plain(2, false)), [Steps, Steps, Steps, Steps, Steps, Steps, Tile, Tile, Tile]);
        for gpu in OTHERS.into_iter().chain([SLICE]) {
            for l in [gated(0), gated(1), gated(2), plain(0, false), plain(0, true), plain(2, false)] {
                assert!(row(gpu, l).iter().all(|e| *e != Tile), "{gpu:?}, {l:?}");
            }
        }
    }

    /// The experts of any number of rows on a whole Hopper GPU; where replies are exact the step products it had, and in an embedding's pass only launches with their bits; and none of Hopper's on another GPU.
    #[test]
    fn the_experts_of_any_number_of_rows_have_their_products() {
        use Experts::*;
        const T: [usize; 12] = [1, 2, 4, 16, 17, 64, 65, 128, 255, 256, 2048, 8192];
        let gated = Layer { tile: experts_tile::Layer { layout: 0, experts: 256, hidden: 2048, inter: 512, gated: true, second: true }, k: 8 };
        let few = Layer { tile: experts_tile::Layer { experts: 48, hidden: 1280, ..gated.tile }, k: 4 };
        let six = Layer { tile: experts_tile::Layer { layout: 2, ..gated.tile }, k: 8 };
        let plain = Layer { tile: experts_tile::Layer { layout: 0, experts: 128, hidden: 2688, inter: 1856, gated: false, second: false }, k: 6 };
        let row = |l, may, exact| T.map(|t| experts(H100, l, t, may, exact));
        assert_eq!(row(gated, true, false), [Two, Two, Two, Two, Four, Four, Tile, Tile, Tile, Hopper, Hopper, Hopper]);
        // (few experts: from 12 pairs an expert the older launch of many rows)
        assert_eq!(row(few, true, false), [Two, Two, Two, Two, Four, Four, Tile, Tile, Many, Hopper, Hopper, Hopper]);
        assert_eq!(row(six, true, false), [Steps, Steps, Steps, Steps, Tile, Tile, Tile, Tile, Tile, Hopper, Hopper, Hopper]);
        assert_eq!(row(plain, true, false), [Steps, Tile, Tile, Tile, Tile, Tile, Tile, Tile, Tile, Hopper, Hopper, Hopper]);
        for l in [gated, few, six, plain] {
            for (may, exact) in [(true, true), (false, false), (false, true)] {
                assert!((1..=8192).all(|t| !matches!(experts(H100, l, t, may, exact), Hopper | Tile)), "{l:?}");
                // (exact replies have what they had on a Hopper GPU before any of these)
                assert!(!exact || (1..=8192).all(|t| experts(H100, l, t, may, exact) == Steps), "{l:?}");
            }
            for gpu in OTHERS {
                assert!((1..=8192).all(|t| !matches!(experts(gpu, l, t, true, false), Hopper | Four | Tile)), "{gpu:?}, {l:?}");
            }
            assert!((1..=8192).all(|t| experts(SLICE, l, t, true, false) == Steps), "{l:?}");
        }
    }
}
