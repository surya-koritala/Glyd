//! Which kernels a prompt's pass and a step launch: `glyd-engine launchcheck CASE[:LEVEL] ... | CASE --dir DIR [--level L] [--rows 100,700] [--users 1,8,16,17,32,64]`. For each model one line for every
//! kind of pass, with the kernels of the older products and attention that it still launches, by name; then all others it launched. A piece that is in the engine and not asked for by a kind of layer is
//! read off it: its layers' passes name an older kernel where they should name the piece's.
//!
//! With --dir, a release or a pack with its real widths, on a whole Hopper GPU, an older kernel that is not one of those known to stay (`stays`) fails the check. A small random model's
//! matrices and heads are narrower than the newer kernels take, and on other GPUs most of them are not chosen: there the lines are told and nothing is judged.

use super::*;
use crate::dynamic::products::{Launched, Of};
use crate::sched::{ModelStep, PrefillJob, Row};

/// Whether a kernel is one of the older products or attention: the library's, without those that unpack a matrix's rows, move the cache's pages, sort a pass's rows by their sequences or their experts, or time a shape at the
/// start, which the newer kernels are served by too.
fn older(name: &str) -> bool {
    const SERVES: [&str; 11] = [
        "fold_unpack_",
        "fold_rows_",
        "fold_kv_load",
        "fold_kv_save",
        "fold_kv_release",
        "fold_kv_unpack",
        "fold_kv_write",
        "fold_kv_joined",
        "fold_moe_route",
        "fold_f8_unpack",
        "fold_f8h_unpack",
    ];
    name.starts_with("fold_") && !SERVES.iter().any(|s| name.starts_with(s))
}

/// The reason an older kernel stays on a whole Hopper GPU in the part of a pass that launched it (None: a launch that is no part's, `Products::hear`), if it is known to. Everything else of `older` is a piece not asked for.
fn stays(name: &str, part: Option<&Launched>) -> Option<&'static str> {
    // (the last two: the lossless 12-bit layout's on Hopper, of 17 to 1,024 rows)
    let product = ["fold_gemm_", "fold_big_", "fold_finish", "fold_tma12_", "fold_wgp12_"].iter().any(|s| name.starts_with(s));
    let lossless_experts = || part.is_some_and(|p| p.kernels.iter().any(|k| k.contains("_twelve_")));
    match part.map(|p| (p.of, p.m)) {
        // (`dense_hopper::lossless_asked`: at every number of rows, unless a development build asks for the newer ones)
        Some((Of::Product { lossless: true, .. }, m)) if product && !crate::dense_hopper::lossless_asked(m) => {
            Some("the lossless layout's products are the library's, which were the faster ones")
        }
        // (`experts_tile::lossless_asked`, `experts_hopper::TWELVE_FROM`)
        Some((Of::Experts, m))
            if name.starts_with("fold_moe")
                && m < crate::experts_hopper::TWELVE_FROM
                && (m > crate::experts_tile::MOST || !crate::experts_tile::lossless_asked())
                && lossless_experts() =>
        {
            Some("a lossless layout's experts are the step products' up to the rows from which Hopper's own were faster")
        }
        // (`Dyn::wide_packed`)
        Some((Of::Head { .. }, _)) if product => Some("a head's sums lean by the newer tiles more than they may"),
        // (`Dyn::tile_takes`)
        Some((Of::Product { rows, cols, lossless }, 17..=64)) if product && (lossless || !crate::skinny::first_shape(rows, cols)) => {
            Some("the tile of 17 to 64 rows takes neither the lossless layout nor a matrix so small")
        }
        Some((Of::Product { rows, cols, .. }, 1..=16)) if product && !crate::skinny::first_rows(rows, cols) && !crate::skinny::whole::shape(rows, cols) => {
            Some("a matrix too small for the products of 1 to 16 rows")
        }
        Some((Of::Product { rows, cols, lossless }, m @ 65..)) if product && !crate::dense_hopper::enough(rows, cols, m, lossless) => {
            Some("a product too small for the tiles of many rows")
        }
        // (`experts_tile::rows_of`)
        Some((Of::Experts, 1..=16)) if name.starts_with("fold_moe_") => {
            Some("the experts of a step's first 16 rows, which have one set of bits and were as fast by the step products")
        }
        // (`AttnOp::lib_decode`, `KernAttn::steps_first`)
        None if name.starts_with("fold_kv_attn_bf16") || name.starts_with("fold_kv_merge") => {
            Some("a decode that reads a sequence's rows together too; the tiles of a step's rows have the shapes it leaves")
        }
        _ => None,
    }
}

/// A part of a pass as the lines name it.
fn part_name(p: &Launched) -> String {
    match p.of {
        Of::Product { rows, cols, .. } => format!("{} rows by {rows} x {cols}", p.m),
        Of::Head { rows, cols } => format!("the head's {} rows by {rows} x {cols}", p.m),
        Of::Experts => format!("the experts of {} rows", p.m),
        Of::Attention => format!("the attention of {} rows", p.m),
    }
}

/// A kind of pass: its words, the kernels of its launches that are no part's, and its parts with theirs.
struct Pass {
    what: String,
    alone: Vec<String>,
    parts: Vec<Launched>,
}

impl Pass {
    /// Each older kernel with why it stays, or None and the part that launched it: a line each, once.
    fn older(&self) -> Vec<(String, bool)> {
        let alone = self.alone.iter().map(|k| (k, None));
        let parts = self.parts.iter().flat_map(|p| p.kernels.iter().map(move |k| (k, Some(p))));
        let mut out: Vec<(String, bool)> = alone
            .chain(parts)
            .filter(|(k, _)| older(k))
            .map(|(k, p)| match stays(k, p) {
                Some(why) => (format!("{k} (stays: {why})"), true),
                None => (p.map_or(k.clone(), |p| format!("{k} ({})", part_name(p))), false),
            })
            .collect();
        out.sort();
        out.dedup();
        out
    }

    fn others(&self) -> Vec<&str> {
        let mut out: Vec<&str> = self.alone.iter().chain(self.parts.iter().flat_map(|p| &p.kernels)).filter(|k| !older(k)).map(|k| k.as_str()).collect();
        out.sort();
        out.dedup();
        out
    }
}

/// `launchcheck`: the models one after another.
pub fn check(a: &crate::args::Args) -> Result<()> {
    let list = |flag: &str, default: &str| -> Result<Vec<usize>> {
        let number = |r: &str| r.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| Error(format!("--{flag} {r}: counts of 1 and more, by commas")));
        a.flag(flag).unwrap_or(default).split(',').map(number).collect()
    };
    let (prompts, users) = (list("rows", "100,700")?, list("users", "1,8,16,17,32,64")?);
    let (long, most) = (prompts.iter().copied().max().unwrap_or(1), users.iter().copied().max().unwrap_or(1));
    let dir = a.flag("dir");
    let names = &a.pos[1.min(a.pos.len())..];
    if names.is_empty() || (dir.is_some() && names.len() > 1) {
        return err("launchcheck CASE[:LEVEL] ..., or one CASE with --dir DIR".to_string());
    }
    let (mut left, mut judged) = (0, false);
    for name in names {
        let (case, level) = name.split_once(':').unwrap_or((name, a.flag("level").unwrap_or("wren")));
        // (without graphs: a pass launches its kernels itself each time, where a graph captured before would replay them unseen)
        let o = DynOpts { ctx: long + 64, chunk: long + BESIDE, graph: false, ..dyn_opts(level_layout(level)?) };
        let mut e = match dir {
            Some(d) => load_dyn(case, Path::new(d), &o, level)?,
            None => random_dyn_with(case, level, "launched", &o)?.0,
        };
        if e.serve_rows(most)?.is_none_or(|n| n < most) {
            return err(format!("{case}: no scheduler's step for {most} sequences"));
        }
        // (asked of the GPU once a model holds it: before that no GPU is the thread's, and one that cannot be read is an error, never a check that judges nothing)
        let (code, sms) = (crate::fold::this_gpu()?, crate::fold::sm_count()?);
        judged = dir.is_some() && crate::fold::whole_hopper(code, sms);
        println!("{case} at {level} on {}, {sms} processors", e.dev.name);
        for pass in passes(&mut e, &prompts, &users)? {
            let (old, new) = (pass.older(), pass.others());
            if old.is_empty() && new.is_empty() {
                return err(format!("{case}: {}: no kernel was seen", pass.what));
            }
            let lost = old.iter().filter(|(_, stays)| !stays).count();
            left += if judged { lost } else { 0 };
            let old: Vec<&str> = old.iter().map(|(k, _)| k.as_str()).collect();
            println!(
                "{} {case}: {}: older kernels: {}\n       the others: {}",
                if !judged { "TOLD" } else { ["PASS", "FAIL"][(lost > 0) as usize] },
                pass.what,
                if old.is_empty() { "none".to_string() } else { old.join(", ") },
                new.join(", ")
            );
        }
    }
    match left {
        0 if judged => println!("LAUNCH PASS: no older kernel but those that stay"),
        0 => println!("LAUNCH TOLD: nothing is judged but a release's own widths (--dir) on a whole Hopper GPU"),
        n => return err(format!("launchcheck: {n} times an older kernel in a pass that should not ask for it")),
    }
    Ok(())
}

/// The tokens of each user's own prompt, and the most rows that decode beside the longest one.
const SHORT: usize = 8;
const BESIDE: usize = 8;

/// A step's rows for the first `n` users, a token each behind the `held` ones of theirs.
fn step_of<'a>(e: &mut Dyn, n: usize, held: &mut [usize], slots: &'a [[i32; 1]], text: &[u32]) -> Result<Vec<Row<'a>>> {
    let mut rows = Vec::with_capacity(n);
    for (held, slot) in held.iter_mut().zip(slots).take(n) {
        room(e, slot[0], *held + 2)?;
        rows.push(Row::new(text[*held % text.len()], *held, slot));
        *held += 1;
    }
    Ok(rows)
}

/// What `run` gave, the kernels it launched by itself and its parts with theirs.
fn launched(e: &mut Dyn, run: impl FnOnce(&mut Dyn) -> Result<()>) -> (Result<()>, Vec<String>, Vec<Launched>) {
    let products = e.products();
    products.hear(true);
    let (ran, alone) = crate::dev::launched_in(|| run(e));
    (ran, alone, products.hear(false))
}

/// Every kind of pass and the kernels it launched.
fn passes(e: &mut Dyn, prompts: &[usize], users: &[usize]) -> Result<Vec<Pass>> {
    let vocab = e.desc().vocab as u32;
    let (long, most) = (prompts.iter().copied().max().unwrap_or(1), users.iter().copied().max().unwrap_or(1));
    let text = user_prompt(0, long, vocab);
    let slots: Vec<[i32; 1]> = (0..most as i32).map(|s| [s]).collect();
    // (a prompt's slot: the last user's, before that user is there and after it has left)
    let own = &slots[most - 1];
    let mut out = Vec::new();
    let mut seen = |noted: bool, what: String, (ran, alone, parts): (Result<()>, Vec<String>, Vec<Launched>)| -> Result<()> {
        ran?;
        if noted {
            out.push(Pass { what, alone, parts });
        }
        Ok(())
    };
    // (each pass twice, and the second is read: the first of its shape may time kernels to choose between them)
    for &n in prompts {
        for noted in [false, true] {
            room(e, own[0], n + 1)?;
            let pass = launched(e, |e| ModelStep::prefill(e, own, 0, &text[..n], true).map(|_| ()));
            seen(noted, format!("a prompt of {n} tokens"), pass)?;
            ModelStep::release(e, own)?;
        }
    }
    // (a short prompt each, by itself, for the steps)
    for (u, s) in slots.iter().enumerate() {
        room(e, s[0], SHORT + 1)?;
        ModelStep::prefill(e, s, 0, &user_prompt(u + 1, SHORT, vocab), true)?;
    }
    let mut held = vec![SHORT; most];
    for &n in users {
        for noted in [false, true] {
            let step = step_of(e, n, &mut held, &slots, &text)?;
            let pass = launched(e, |e| ModelStep::decode(e, &step).map(|_| ()));
            seen(noted, format!("a step of {n} rows"), pass)?;
        }
    }
    ModelStep::release(e, own)?;
    // (none beside it where one user was asked for)
    let beside = (most - 1).min(BESIDE);
    for noted in [false, true].into_iter().filter(|_| beside > 0) {
        let step = step_of(e, beside, &mut held, &slots, &text)?;
        room(e, own[0], long + 1)?;
        let job = PrefillJob { pages: own, start: 0, tokens: &text, last: true };
        let pass = launched(e, |e| e.round(&step, &[job]).map(|_| ()));
        seen(noted, format!("a prompt of {long} tokens beside {beside} rows that decode"), pass)?;
        ModelStep::release(e, own)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(of: Of, m: usize) -> Launched {
        Launched { of, m, kernels: Vec::new() }
    }

    #[test]
    fn the_older_kernels_are_told_from_those_that_serve_them() {
        for k in ["fold_kv_prefill_1", "fold_kv_attn_2", "fold_moe_int4_1_0_0", "fold_gemm_int4h_4", "fold_big_4", "fold_sk_tiered_v1"] {
            assert!(older(k), "{k}");
        }
        for k in [
            "fold_unpack_int4",
            "fold_rows_tiered",
            "fold_kv_save",
            "fold_kv_joined",
            "fold_moe_route_block",
            "attn_tile_64",
            "rowtile1wl4",
            "fewrows2l4h",
            "manyrows4l4h",
            "experts_tile_int4",
        ] {
            assert!(!older(k), "{k}");
        }
    }

    #[test]
    fn an_older_kernel_stays_by_the_part_that_launched_it() {
        let product = |rows, cols, lossless| move |m| part(Of::Product { rows, cols, lossless }, m);
        let (large, small, head) = (product(8_192, 2_048, false), product(8_192, 256, false), part(Of::Head { rows: 131_072, cols: 2_048 }, 1));
        let gemm = |p: &Launched| stays("fold_gemm_int4h_4", Some(p)).is_some();
        // (a product too small for the newer tiles is the library's, by its rows and columns)
        assert!(![1, 16, 17, 64, 128, 700].into_iter().any(|m| gemm(&large(m))));
        assert!([1, 16, 17, 64, 700].into_iter().all(|m| gemm(&small(m))) && !gemm(&small(2_000)));
        assert!(gemm(&head) && stays("fold_big_int6_v2", Some(&small(700))).is_some() && stays("fold_big_int6_v2", Some(&large(700))).is_none());
        // (the same kernel launched by no product at all; the smallest lossless layout's, which has no newer product; the experts of a step's first 16 rows, which keep the step products, and of more, which do not)
        assert!(stays("fold_gemm_int4h_4", None).is_none() && stays("fold_sk_tiered_v1", Some(&large(1))).is_none());
        assert!([1, 2, 16, 17, 64].into_iter().all(|m| stays("fold_moe_int4_1_0_10", Some(&part(Of::Experts, m))).is_some() == (m <= 16)));
        // (the lossless 12-bit layout: a whole matrix's at every number of rows, its experts' up to `TWELVE_FROM`, their sums with them; experts in blocks by the rule above)
        let exact = product(8_192, 2_048, true);
        for m in [1, 16, 17, 64, 65, 128, 700] {
            for k in ["fold_gemm_twelve_4", "fold_tma12_64", "fold_wgp12_256"] {
                assert!(stays(k, Some(&exact(m))).is_some(), "{k}, {m} rows");
            }
        }
        let experts = |m, k: &str| Launched { kernels: vec![k.to_string(), "fold_moe_sum".into()], ..part(Of::Experts, m) };
        for (m, held) in [(2, true), (64, true), (255, true), (511, true), (512, false), (1_200, false)] {
            let (p, blocks) = (experts(m, "fold_moe_twelve_4_1_2"), experts(m, "fold_moe_int6_4_1_2"));
            assert!(
                p.kernels.iter().all(|k| stays(k, Some(&p)).is_some() == held) && blocks.kernels.iter().all(|k| stays(k, Some(&blocks)).is_some() == (m <= 16)),
                "{m} rows"
            );
        }
        // (the attention of a step's rows and of a prompt's)
        assert!(stays("fold_kv_attn_bf16_2", None).is_some() && stays("fold_kv_prefill_1", None).is_none());
        assert!(stays("fold_kv_prefill_1", Some(&part(Of::Attention, 100))).is_none());
        // a kernel that two products launch is told for the one that should not
        let pass = Pass {
            what: String::new(),
            alone: vec!["fold_kv_joined".into()],
            parts: [small(17), large(128)].map(|p| Launched { kernels: vec!["fold_gemm_int6_2".into()], ..p }).into(),
        };
        assert_eq!(pass.older().iter().map(|o| o.1).collect::<Vec<_>>(), [false, true], "{:?}", pass.older());
        assert_eq!(pass.others(), ["fold_kv_joined"]);
    }
}
