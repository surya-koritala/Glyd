//! `glyd-engine headbench [--shapes 202048x6656,...] [--m 17,48,...] [--bits 4,5,6] [--reps N (60)] [--plant swapped]` (a development build's; no model): an LM head's rows on a Hopper GPU, their sums as floats, by the tile that
//! all processors share (`SkinnyKern::tile`) and by the tiles that a thread feeds (`DenseHopper::run_head`). First the values: each float of the second rounds to what the same tile gives rounded, and is the same to the bit
//! beside the most rows asked for; how far the two launches' sums lie apart, all of them as one vector, is said and has a limit. Then the times, us a launch on a stream that is never idle, each way twice, in turn. The matrix is
//! one of the size said, made of 4,096 random rows over and over: larger than the GPU's cache by far, so its weights come from memory every time. `--plant swapped`: two sums exchanged by hand, which has to be found. Its last
//! line, HEADBENCH-DONE, has the number of values looked at; it ends in an error on a difference.
use crate::dense_hopper::{DenseHopper, Leaves};
use crate::dev::{Buf, Dev};
use crate::ffi::{err, Error, Lib, Result};
use crate::gpu_ops::GpuOps as _;
use crate::skinny::SkinnyKern;
use crate::weights::{upload_bytes, PackBuf};

/// The rows that are made and packed: the rest of a matrix repeats them.
const MADE: usize = 4096;
/// The farthest that two ways' sums may lie apart, as a part of their size: both add fp32 products of the same values in another order.
const APART: f64 = 1e-3;

/// A finite float in bf16, to nearest and to even.
fn rounded_to(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7FFF + (b >> 16 & 1)) >> 16) as u16
}

pub fn run(a: &crate::args::Args) -> Result<()> {
    let list = |k: &str, d: &str| a.flag(k).unwrap_or(d).split(',').map(|s| s.trim().to_string()).collect::<Vec<_>>();
    let number = |k: &str, s: &str| s.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| Error(format!("--{k} {s}: not a number of 1 or more")));
    let ms: Vec<usize> = list("m", "17,32,48,64").iter().map(|s| number("m", s)).collect::<Result<_>>()?;
    let (reps, plant) = (a.num("reps", 60usize)?.max(1), a.flag("plant") == Some("swapped"));
    let mut shapes = Vec::new();
    for s in list("shapes", "202048x6656,248320x2560,131072x2688") {
        let (n, k) = s.split_once('x').ok_or_else(|| Error(format!("--shapes {s}: ROWSxCOLUMNS")))?;
        let (n, k) = (number("shapes", n)?, number("shapes", k)?);
        if n % 64 != 0 || k % 64 != 0 {
            return err(format!("--shapes {n}x{k}: rows and columns in multiples of 64"));
        }
        shapes.push((n, k));
    }
    let most = ms.iter().copied().max().unwrap_or(1);
    let (dev, lib) = (Dev::new(0)?, Lib::find()?);
    let (skinny, s) = (SkinnyKern::load(&dev)?, dev.stream);
    let Some(mut tiles) = DenseHopper::load(&dev)? else { return err(format!("{}: no tiles of a step's rows here", dev.name)) };
    println!("{}: {} processors, class {}", dev.name, dev.sms, lib.gpu()?);
    println!("bits\trows x columns\tm\tvalues that round otherwise, that differ beside the most rows\tthe two ways apart\tus: the shared tile, fed, the shared tile, fed");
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
    let (mut differ, mut looked, mut timed) = (0usize, 0usize, 0usize);
    for (n, k) in shapes {
        let made = MADE.min(n);
        let w = draw(made * k, 0.05);
        let x = Buf::new(most * k * 2)?;
        x.write(0, &draw(most * k, 2.0))?;
        let y = Buf::zeroed(most * n * 4)?;
        for bits in list("bits", "6") {
            let word = match bits.as_str() {
                "4" => "wren",
                "5" => "linnet",
                "6" => "kestrel",
                _ => return err(format!("--bits {bits}: 4, 5 or 6")),
            };
            let layout = crate::levels::layout_of(word).ok_or_else(|| Error(format!("--bits {bits}: no layout")))?;
            let host = crate::weights::pack_words(&w, made, k, layout, "headbench")?;
            // (a pack's codes and scales lie by blocks of 64 rows, so a matrix of the made rows over and over is their bytes over and over)
            let (blocks, scales) = (made / 64, made * k / 32 * 2);
            if !host.data.len().is_multiple_of(blocks) || host.b1.len() < scales {
                return err(format!("a pack of {} and {} bytes for {made} rows: not in blocks of 64", host.data.len(), host.b1.len()));
            }
            let over = |b: &[u8]| -> Vec<u8> { b.chunks(b.len() / blocks).cycle().take(n / 64).flatten().copied().collect() };
            let steps = vec![0u8; (n / 64 * (k / 16) + 1) * 4];
            let pack = PackBuf::of([upload_bytes(&over(&host.data))?, upload_bytes(&over(&host.b1[..scales]))?, upload_bytes(&steps)?], host.words, n, k);
            tiles.read_scales(s, std::iter::once(((), &pack.pack)), std::iter::empty())?;
            let ws = Buf::zeroed(lib.linear_workspace(false, n as i64, k as i64, most as i64)?.max(tiles.room()))?;
            let done = Buf::zeroed(4 << 18)?;
            let read = |m: usize| -> Result<Vec<f32>> {
                let mut v = vec![0f32; m * n];
                dev.sync()?;
                y.read(0, &mut v)?;
                Ok(v)
            };
            // SAFETY (all of these): a pack [n, k], X [most, k], Y [most, n] of floats, a workspace of the kernels' size and their counts, live until the stream is waited for; one stream.
            let fed = |m: usize| unsafe { tiles.run_head(s, &pack.pack, x.ptr, (y.ptr, Leaves::Sums), m, &ws, &done) };
            let shared = |m: usize| unsafe { skinny.tile(s, &pack.pack, x.ptr, (y.ptr, true), m) };
            if let Some(m) = ms.iter().find(|&&m| !tiles.runs_head(&pack.pack, m) || !skinny.head_takes(&pack.pack, n, m)) {
                return err(format!("{m} rows of a head of {n} x {k}: not by both launches"));
            }
            fed(most)?;
            let beside = read(most)?;
            for &m in &ms {
                // SAFETY: as above.
                unsafe { tiles.run_head(s, &pack.pack, x.ptr, (y.ptr, Leaves::SumsRounded), m, &ws, &done)? };
                let mut rounded = vec![0u16; m * n];
                dev.sync()?;
                y.read(0, &mut rounded)?;
                fed(m)?;
                let mut sums = read(m)?;
                if plant {
                    sums.swap(0, n + 1);
                }
                let other = sums.iter().zip(&rounded).filter(|(v, r)| rounded_to(**v) != **r).count();
                let moved = sums.iter().zip(&beside).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                shared(m)?;
                let (far, size) = read(m)?.iter().zip(&sums).fold((0f64, 0f64), |(d, z), (&a, &b)| (d + (a as f64 - b as f64).powi(2), z + (a as f64).powi(2)));
                let apart = (far / size.max(f64::MIN_POSITIVE)).sqrt();
                (differ, looked) = (differ + other + moved + usize::from(!(plant || apart < APART)), looked + 2 * sums.len());
                let mut line = format!("{bits}\t{n} x {k}\t{m}\t{other}\t{moved}\t{apart:.1e}");
                for way in [0, 1, 0, 1] {
                    let run = |reps: usize| (0..reps).try_for_each(|_| if way == 0 { shared(m) } else { fed(m) });
                    run(4)?;
                    dev.sync()?;
                    let t = std::time::Instant::now();
                    run(reps)?;
                    dev.sync()?;
                    line += &format!("\t{:.1}", t.elapsed().as_secs_f64() * 1e6 / reps as f64);
                    timed += 1;
                }
                println!("{line}");
            }
        }
    }
    println!("HEADBENCH-DONE {looked} values, {differ} differ, {timed} times");
    if differ > 0 {
        return err(format!("{differ} sums of a head's launch are not the ones they should be"));
    }
    Ok(())
}
