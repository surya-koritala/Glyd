//! `glyd-engine promptbench [--shapes 30720x3840,...] [--m 380,1024,...] [--bits 4,5,6,13,11] [--mb N (512)] [--reps N (20)] [--rest MS (100)]` (a development build's; no model): a prompt's product on
//! one matrix of random weights alone on the GPU, by each way there is, and the time of each in milliseconds, there and back again: `rules` is the product as the engine
//! runs it on this GPU (`GpuOps::linear`); `narrow` and `wide` are the prompt kernel in blocks of 256 tokens by 64 matrix rows and in the layout's wide block, K cut alike
//! (`fold::wide_pays`), their results held to each other bit for bit; `unpacked` is the matrix unpacked to bf16 and multiplied dense. What a class of GPU joins two
//! tables by: `fold::wide_class`, where wide is under narrow wherever `rules` takes it, and `dynamic::unpacks_from`, the row count from which unpacked is under rules. `--bits`: 11
//! is the tiered layout, 13 the exact four-bit one. The matrix is on the GPU in as many copies as make --mb megabytes, taken in turn, so that the weights come from memory as
//! a model's do and not from the L2 cache, which would hold one small matrix whole. The GPU rests --rest milliseconds before each reading, as before a lone prompt: one that is
//! never idle runs into its power limit, where its clock falls by what was read before (0: no rest, a GPU under load).
use crate::dev::{Buf, Dev};
use crate::ffi::{err, Error, Lib, Result};
use crate::fold;
use crate::gpu_ops::GpuOps as _;
use crate::weights::{upload_bytes, PackBuf};

/// The layout `--bits` names.
fn layout(bits: &str) -> Result<crate::weights::Layout> {
    let word = match bits {
        "4" => "wren",
        "5" => "linnet",
        "6" => "kestrel",
        "11" => "penguin",
        "13" => "i4x",
        _ => return err(format!("--bits {bits}: 4, 5, 6, 11 (the tiered layout) or 13 (the exact four-bit one)")),
    };
    crate::levels::layout_of(word).ok_or_else(|| Error(format!("--bits {bits}: no layout")))
}

pub fn run(a: &crate::args::Args) -> Result<()> {
    let list = |k: &str, d: &str| a.flag(k).unwrap_or(d).split(',').map(|s| s.trim().to_string()).collect::<Vec<_>>();
    let number = |k: &str, s: &str| s.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| Error(format!("--{k} {s}: not a number of 1 or more")));
    let ms: Vec<usize> = list("m", "200,380,640,1024,2048,4096").iter().map(|s| number("m", s)).collect::<Result<_>>()?;
    let (reps, mb) = (a.num("reps", 20usize)?.max(1), a.num("mb", 512usize)?);
    let rest = std::time::Duration::from_millis(a.num("rest", 100u64)?);
    let mut shapes = Vec::new();
    for s in list("shapes", "30720x3840,3840x15360,8192x3840") {
        let (n, k) = s.split_once('x').ok_or_else(|| Error(format!("--shapes {s}: ROWSxCOLUMNS")))?;
        shapes.push((number("shapes", n)?, number("shapes", k)?));
    }
    if let Some((n, k)) = shapes.iter().find(|(n, k)| n % 64 != 0 || k % 64 != 0) {
        return err(format!("--shapes {n}x{k}: rows and columns in multiples of 64"));
    }
    let most = ms.iter().copied().max().unwrap_or(1);
    let (dev, lib) = (Dev::new(0)?, Lib::find()?);
    let (kern, s) = (crate::kern::Kern::load(&dev)?, dev.stream);
    println!("{}: sm_{}{}, {} processors, class {}", dev.name, dev.cc.0, dev.cc.1, dev.sms, lib.gpu()?);
    println!("bits\trows x columns\tm\trules\tnarrow\twide\tunpacked\tback: rules\tnarrow\twide\tunpacked\tvalues that differ, wide and narrow");
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut draw = |n: usize, by: f32| -> Vec<u16> {
        let mut one = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        (0..n).map(|_| (((0..4).map(|_| one()).sum::<f32>() * by).to_bits() >> 16) as u16).collect()
    };
    let mut differ = 0;
    for (n, k) in shapes {
        let w = draw(n * k, 0.05);
        let x = Buf::new(most * k * 2)?;
        x.write(0, &draw(most * k, 2.0))?;
        let (y, bf16) = (Buf::zeroed(most * n * 2)?, Buf::zeroed(n * k * 2)?);
        for bits in list("bits", "11,4") {
            // (the exact four-bit layout takes only weights trained to four bits: codes of -7 to 7, a 7 in every run, by a scale a run of 32)
            let exact = |i: usize| {
                let (run, r) = ((i / 32) as u32, (i as u32).wrapping_mul(2_654_435_761) >> 16);
                glyd_gpu::pack::int4h_value(if i % 32 == 0 { 15 } else { 1 + (r % 15) as u8 }, ((run.wrapping_mul(40503) >> 4) & 0xFFF) as u16, 118)
            };
            let four: Vec<u16> = if bits == "13" { (0..n * k).map(exact).collect() } else { Vec::new() };
            let host = crate::weights::pack_words(if four.is_empty() { &w } else { &four }, n, k, layout(&bits)?, "promptbench")?;
            let bytes = host.data.len() + host.b1.len() + host.b2.len();
            let copy = || Ok(PackBuf::of([upload_bytes(&host.data)?, upload_bytes(&host.b1)?, upload_bytes(&host.b2)?], host.words, n, k));
            let packs: Vec<PackBuf> = (0..(mb << 20).div_ceil(bytes).max(1)).map(|_| copy()).collect::<Result<_>>()?;
            let (p, turn) = (&packs[0], std::cell::Cell::new(0));
            for &m in &ms {
                let rows = m as i64;
                let (narrow, wide) = (fold::block_run(&p.pack, rows, false)?, fold::block_run(&p.pack, rows, true)?);
                let own = lib.linear_workspace(p.pack.is_twelve(), n as i64, k as i64, rows)?;
                let ws = Buf::zeroed([own, narrow.map_or(0, |r| r.1), wide.map_or(0, |r| r.1), 16].into_iter().max().unwrap_or(16))?;
                let done = Buf::zeroed(4 << 18)?;
                // SAFETY: the pack, X [most, k], Y [most, n], the bf16 matrix [n, k] and a workspace of the largest way's size, all live until the synchronize; one stream.
                let way = |way: usize| -> Result<bool> {
                    let p = &packs[turn.replace((turn.get() + 1) % packs.len())];
                    unsafe {
                        match (way, narrow, wide) {
                            (0, ..) => lib.linear(&p.pack, x.ptr, rows, y.ptr, ws.ptr, ws.bytes, done.ptr, s).map(|_| true),
                            (1, Some((r, _)), _) | (2, _, Some((r, _))) => fold::run_block(r, &p.pack, x.ptr, rows, y.ptr, (ws.ptr, ws.bytes), s),
                            (3, ..) => {
                                lib.unpack(&p.pack, 0, n as i64, bf16.ptr, s)?;
                                kern.gemm(s, kern.pick_tile(m, n, k), x.ptr, bf16.ptr, y.ptr, m as i32, n as i32, k as i32).map(|_| true)
                            }
                            _ => Ok(false),
                        }
                    }
                };
                let mut line = format!("{bits}\t{n} x {k}\t{m}");
                let mut kept: [Vec<u16>; 2] = Default::default();
                for which in [0, 1, 2, 3, 0, 1, 2, 3] {
                    dev.sync()?;
                    std::thread::sleep(rest);
                    // (once before the clock starts: the kernel's first launch)
                    if !way(which)? {
                        line += "\t-";
                        continue;
                    }
                    dev.sync()?;
                    let t = std::time::Instant::now();
                    for _ in 0..reps {
                        way(which)?;
                    }
                    dev.sync()?;
                    line += &format!("\t{:.4}", t.elapsed().as_secs_f64() * 1e3 / reps as f64);
                    if let (1 | 2, true) = (which, kept[which.clamp(1, 2) - 1].is_empty()) {
                        kept[which - 1] = vec![0u16; m * n];
                        y.read(0, &mut kept[which - 1])?;
                    }
                }
                let bad = kept[0].iter().zip(&kept[1]).filter(|(a, b)| a != b).count();
                differ += bad;
                println!("{line}\t{}", if kept[0].is_empty() { "-".to_string() } else { bad.to_string() });
            }
        }
    }
    if differ > 0 {
        return err(format!("{differ} values of the wide blocks are not the narrow block's"));
    }
    Ok(())
}
