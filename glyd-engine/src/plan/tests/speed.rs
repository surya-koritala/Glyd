//! The speed a plan predicts: the measured records, each GPU class's figures, the rates probed and runs observed, the draft gain.
//! A part of src/plan.rs's tests (`plan::tests`), kept in a file of its own.

use super::*;

#[test]
fn predictions_match_what_was_measured() {
    // tokens/s measured with one user and a short prompt (CHANGELOG; starlings/benchmarks; ibis/README.md)
    let within = |p: &Plan, want: f64, tol: f64| {
        let got = chosen(p).tok_s;
        assert!((got / want - 1.0).abs() < tol, "{got:.1} tok/s, measured {want}");
    };
    let m4080 = Machine::preset("rtx4080s").unwrap();
    let m4090 = Machine::preset("rtx4090").unwrap();
    // Gemma 4 12B at wren (Google's QAT weights, 4.5 bits) on an RTX 4080 SUPER: 82.5
    let g = Shape::from_config(&fixture("gemma4_12b_config.json")).unwrap();
    within(&plan(&g, &m4080, Ask { level: Some("wren"), ..Default::default() }), 82.5, 0.25);
    // Qwen3.8-27B at linnet on an RTX 4090: 46.0 (the model has a draft head; the measurement ran without drafting)
    let mut q = qwen35("Qwen/Qwen3.8-27B");
    q.mtp = false;
    within(&plan(&q, &m4090, Ask { level: Some("linnet"), ..Default::default() }), 46.0, 0.25);
    // Qwen3.8-Flash-Next at hummingbird on an RTX 4080 SUPER with 64 GB of RAM, experts in RAM, drafting: 91 (precise mode)
    let qx = Shape::from_config(&fixture("qwen4x_config.json")).unwrap();
    let p = plan(&qx, &m4080, Ask { level: Some("hummingbird"), ..Default::default() });
    assert!(matches!(chosen(&p).placement, Some(Placement::ExpertsInRam { .. })), "{p:?}");
    within(&p, 91.0, 0.30);
    // (the large dense shape lossless on an RTX A6000, the tiered layout there: its weights read at the class's lossless share and its keys and values at
    // theirs, and its floor; a release's own measurement on this class is a benchmark's, phase 3)
    let (big, a6000) = (Shape::from_config(DENSE_64L).unwrap(), Machine::preset("a6000").unwrap());
    let (c, d) = (chosen(&plan(&big, &a6000, Ask::default())).clone(), &a6000.devices[0]);
    let (bits, ebits) = level_bits("penguin", &big, d, false).unwrap();
    let (w, kv) = reads_of(&big, bits, ebits, POSITIONS, 1.0);
    let want = 1.0 / ((w * d.consts.wl + kv * d.consts.kv) / d.rate() + d.consts.floor_s(big.layers as f64, big.hidden as f64, 1.0, 0.0));
    assert!(c.level == "penguin" && (c.prior / want - 1.0).abs() < 1e-9, "{} at {}: {} against {want}", c.level, c.bits, c.prior);
}

/// P2c: decode and prefill predicted from the rates of an RTX 4080 SUPER (the preset's stream is the one `glyd-engine rates` measured there, 697 GB/s) against
/// what `glyd-engine bench --loads 1k:1 --no-draft` measured on one (2026-11-23, three runs each, the median): gemma-4-12B at wren 86.2 tokens/s and kestrel 63.3,
/// prompts of 936 tokens at 3,570 and 3,580; Qwen3.5-0.8B at kestrel 561.9 and wren 657.9, prompts of 1,002 tokens at 27,073 and 27,372. Each within the fit's own error (below), with
/// the shapes `fit` reads (the checkpoints' own headers) and the family's path (Qwen3.5's does not draft with its head); the measurement in the band.
/// FITTED, IN-SAMPLE: `EFF_LOSSY`, `LAYER_S`, `PROMPT_EFF` and `PROMPT_LAYER_S` were set from these very runs, so this pins the constants (`FIT_DECODE`,
/// `FIT_PREFILL`: a little over the fit's own error on them) and is no evidence that they predict other runs. The held-out measurement (other levels, 4k and
/// 8k positions, other prompt lengths, each predicted before it is measured) is scripts/planner_heldout_check.sh on the 4080 SUPER, not run yet: the 15% the
/// planner states for a prediction is that run's to hold.
/// The fits' own errors on the runs they were fitted on, each a little over the largest: the 4080 SUPER's four runs are within 0.6% (decode) and 0.7%
/// (prompts) of their figures, the A100's eight within 9.5% (seven of them within 4.7%). A change to a constant that moves a fitted point past these is seen.
const FIT_DECODE: f64 = 0.02;

const FIT_PREFILL: f64 = 0.02;

const FIT_A100: f64 = 0.11;

#[test]
fn the_fit_on_the_4080_supers_runs_is_pinned() {
    let gemma: serde_json::Value = serde_json::from_str(&fixture("headers/gemma-4-12B-it.json")).unwrap();
    let groups: Vec<crate::sizes::Group> = gemma["groups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| crate::sizes::Group {
            mask: g["mask"].as_str().unwrap().to_string(),
            dtype: g["dtype"].as_str().unwrap().to_string(),
            shape: g["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect(),
            bytes: g["bytes"].as_u64().unwrap(),
            layers: g["layers"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
            experts: g["experts"].as_u64().unwrap() as usize,
        })
        .collect();
    let gemma_text = gemma["config"].as_str().unwrap().to_string();
    let gemma_sh = Shape::from_config(&gemma_text).unwrap().with_table(&crate::sizes::Table::expand(&groups));
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let q08_text = json::to_compact(q35.get("Qwen/Qwen3.5-0.8B").unwrap());
    let q08_sh =
        Shape::from_config(&q08_text).unwrap().with_table(&table_of(json::parse(&fixture("qwen35_tensors.json")).unwrap().get("Qwen/Qwen3.5-0.8B").unwrap()));
    let m = Machine::preset("rtx4080s").unwrap();
    assert!((m.devices[0].rate() / GB - 697.35).abs() < 0.5, "the preset's stream is the one measured");
    for (sh, text, level, decode, prefill) in [
        (&gemma_sh, &gemma_text, "wren", 86.2, 3570.3),
        (&gemma_sh, &gemma_text, "kestrel", 63.3, 3579.7),
        (&q08_sh, &q08_text, "kestrel", 561.9, 27073.4),
        (&q08_sh, &q08_text, "wren", 657.9, 27372.1),
    ] {
        let fam = crate::support::row(crate::support::family(text, "m").unwrap());
        let c = chosen(&plan(sh, &m, Ask { level: Some(level), family: Some(fam), ..Default::default() })).clone();
        let p = c.prefill.unwrap();
        eprintln!(
            "{level}: decode {:.1} against {decode} ({:+.1}%), prefill {p:.0} against {prefill} ({:+.1}%)",
            c.tok_s,
            100.0 * (c.tok_s / decode - 1.0),
            100.0 * (p / prefill - 1.0)
        );
        assert!((c.tok_s / decode - 1.0).abs() < FIT_DECODE, "{level}: {:.1} tokens/s predicted, {decode} measured", c.tok_s);
        assert!(c.range.0 <= decode && decode <= c.range.1, "{level}: {decode} outside {:?}", c.range);
        assert!((p / prefill - 1.0).abs() < FIT_PREFILL, "{level}: prefill {p:.0} predicted, {prefill} measured");
    }
    // (a GPU whose tensor rate the planner does not know has no prefill prediction)
    let mut odd = m.clone();
    odd.devices[0].tflops = 0.0;
    assert!(chosen(&plan(&gemma_sh, &odd, Ask { level: Some("wren"), ..Default::default() })).prefill.is_none());
}

/// The header-table shapes of gemma-4-12B and Qwen3.5-0.8B (the checkpoints' own, as `fit` reads them).
fn measured_shapes() -> (Shape, Shape) {
    let gemma: serde_json::Value = serde_json::from_str(&fixture("headers/gemma-4-12B-it.json")).unwrap();
    let gemma_sh = Shape::from_config(gemma["config"].as_str().unwrap()).unwrap().with_table(&crate::sizes::Table::expand(&header_groups(&gemma)));
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let q08_sh = Shape::from_config(&json::to_compact(q35.get("Qwen/Qwen3.5-0.8B").unwrap()))
        .unwrap()
        .with_table(&table_of(json::parse(&fixture("qwen35_tensors.json")).unwrap().get("Qwen/Qwen3.5-0.8B").unwrap()));
    (gemma_sh, q08_sh)
}

/// granite-4.2-3b's shape from its recorded header (the release's own table of tensors, as `fit` reads it).
fn granite_shape() -> Shape {
    let h: serde_json::Value = serde_json::from_str(&fixture("headers/granite-4.2-3b.json")).unwrap();
    Shape::from_config(h["config"].as_str().unwrap()).unwrap().with_table(&crate::sizes::Table::expand(&header_groups(&h)))
}

/// A release's shape from its recorded header (tests/fixtures/headers: its config and its own table of tensors, as `fit` reads them).
fn header_shape(name: &str) -> Shape {
    let h: serde_json::Value = serde_json::from_str(&fixture(&format!("headers/{name}.json"))).unwrap();
    Shape::from_config(h["config"].as_str().unwrap()).unwrap().with_table(&crate::sizes::Table::expand(&header_groups(&h)))
}

/// The plancheck runs of 2026-12-05 on the RTX 4080 SUPER of the two releases with experts that fit it (one user, 8,192 tokens of context, the median of
/// 3, 128 made; 683.14 GB/s measured there): Granite Swash 3B (28 layers of 48 experts, 4 a token, beside a shared expert; 1,280 wide) at its four
/// levels and Mellum 2.1 12B (28 layers of 64 experts, 8 a token; 2,304 wide) at its three lossy ones (penguin does not fit the card), each at 1k and
/// at 85% of the context: the model, the level, the prompt's tokens, the tokens a second made.
const MOE_RUNS: [(&str, &str, f64, f64); 14] = [
    (SWASH, "penguin", 984.0, 343.921763),
    (SWASH, "penguin", 6798.0, 326.287621),
    (SWASH, "kestrel", 984.0, 451.293993),
    (SWASH, "kestrel", 6798.0, 416.136082),
    (SWASH, "linnet", 984.0, 467.125782),
    (SWASH, "linnet", 6798.0, 429.378087),
    (SWASH, "wren", 984.0, 486.383873),
    (SWASH, "wren", 6798.0, 445.550109),
    (MELLUM, "kestrel", 932.0, 257.824869),
    (MELLUM, "kestrel", 6381.0, 247.241179),
    (MELLUM, "linnet", 932.0, 286.271705),
    (MELLUM, "linnet", 6381.0, 273.131111),
    (MELLUM, "wren", 932.0, 321.349381),
    (MELLUM, "wren", 6381.0, 301.374563),
];

const SWASH: &str = "ibm-granite/granite-swash-3b-a600m";

const MELLUM: &str = "JetBrains/Mellum2.1-12B-A2.5B-Instruct";

/// The rate the RTX 4080 SUPER's probe measured at `MOE_RUNS`.
const MOE_RUNS_GBS: f64 = 683.14;

/// Granite Swash 3B ran 21 to 27% under what `fit` said at every level (2026-12-05: 452 tokens a second said at penguin, 344 made), and Mellum
/// 2.1 12B 5 to 8% under: the step's time had no term for a layer of experts, and no calibration record is of one. With `MOE_LAYER_S` a
/// layer of experts on the GPU, every one of the fourteen plancheck runs of the two (`MOE_RUNS`) is within the range a plan with experts on the
/// GPU now has (`MOE_SPREAD` at the least), where before it eight of Swash's were outside the class's band; the ten at lossy levels are within 8%
/// either way. The figure is between the two releases' own (Swash's lossy runs alone are closed by 17 to 18 us a layer, Mellum's by 6 to 8), so
/// this pins it and the range, and is no evidence of a third release. The figures of the dense models' runs do not move: no record has a layer
/// of experts, so the class's fit is as it was. A plan whose experts are in the computer's memory has no such term (its own, `SYNC_PER_MOE_LAYER`).
#[test]
fn the_experts_term_and_its_range_hold_the_two_releases_that_ran() {
    let records = records_of(CALIBRATION);
    assert!(records.iter().all(|r| r["features"]["moe_layers"] == 0), "no shipped record is of a mixture of experts");
    let (swash, mellum) = (header_shape("granite-swash-3b-a600m"), header_shape("Mellum2.1-12B-A2.5B-Instruct"));
    assert_eq!((swash.moe_layers, swash.experts, swash.topk, mellum.moe_layers, mellum.experts, mellum.topk), (28, 48, 4, 28, 64, 8));
    let m = Machine::preset("rtx4080s").unwrap();
    let now = prior_from(&records, "sm89").consts;
    assert_eq!(now.moe_s, MOE_LAYER_S, "no record moves the figure");
    let before = Consts { moe_s: 0.0, ..now };
    // (a run's step from a class's figures: the plan's features at its positions, the rate the machine measured)
    let at = |c: Consts, model: &str, level: &'static str, prompt: f64| -> f64 {
        let sh = if model == SWASH { &swash } else { &mellum };
        let r = serde_json::json!({"stream_gbs": MOE_RUNS_GBS, "users": 1, "measured": {"decode": 1.0},
            "features": features(sh, &m, 0, &loaded(Kind::Qwen3, level, [8, 9]), prompt + 64.0, 1)});
        1.0 / c.decode_s(&rows_of(&[&r]).0[0].0)
    };
    let (mut lo, mut hi) = (f64::MAX, 0f64);
    for (model, level, prompt, made) in MOE_RUNS {
        let (was, is) = (at(before, model, level, prompt), at(now, model, level, prompt));
        eprintln!(
            "{model} {level} at {prompt}: {was:.1} before ({:+.1}%), {is:.1} now ({:+.1}%), {made:.1} made",
            100.0 * (was / made - 1.0),
            100.0 * (is / made - 1.0)
        );
        // (before: Swash said 27 to 38% faster than it ran, Mellum 5 to 9%)
        assert_eq!(model == SWASH, was / made > 1.2, "{model} {level} {prompt}: {was} against {made}");
        assert!(was / made > 1.04 && was / made < 1.4, "{model} {level} {prompt}: {was} against {made}");
        assert!(made / is >= MOE_SPREAD[0] && made / is <= MOE_SPREAD[1], "{model} {level} {prompt}: {made} made of {is}, outside the range");
        assert!(level == "penguin" || (is / made - 1.0).abs() < 0.08, "{model} {level} {prompt}: {is} against {made}");
        (lo, hi) = (lo.min(made / is), hi.max(made / is));
    }
    assert!(lo < MOE_SPREAD[0] + 0.02 && hi > MOE_SPREAD[1] - 0.02, "the range is the runs': {lo:.3} to {hi:.3}");
    // (what `fit` gives: the figure in the plan's speed, and the range at least the runs')
    for (sh, family) in [(&swash, "granitemoe_swa"), (&mellum, "mellum")] {
        let _ = family;
        let c = chosen(&plan(sh, &m, Ask { level: Some("kestrel"), ..Default::default() })).clone();
        assert!(matches!(c.placement, Some(Placement::Gpu(_))), "{:?}", c.placement);
        assert!(
            c.range.0 <= c.prior * MOE_SPREAD[0] && c.range.1 >= c.prior * MOE_SPREAD[1] && c.basis.contains("a mixture of experts"),
            "{:?} {}",
            c.range,
            c.basis
        );
        let d = &m.devices[0];
        let (bits, ebits) = level_bits("kestrel", sh, d, false).unwrap();
        let (w, kv) = reads_of(sh, bits, ebits, POSITIONS, 1.0);
        let want = 1.0 / ((w * d.consts.w + kv * d.consts.kv) / d.rate() + d.consts.floor_s(28.0, sh.hidden as f64, 1.0, 0.0) + 28.0 * MOE_LAYER_S);
        assert!((c.prior / want - 1.0).abs() < 1e-9, "{} against {want}", c.prior);
    }
    // (a dense model's plan has the class's band and nothing of experts)
    let (g, _) = measured_shapes();
    let c = chosen(&plan(&g, &m, Ask { level: Some("wren"), ..Default::default() })).clone();
    assert!(!c.basis.contains("experts") && c.range == (c.prior * m.devices[0].band()[0], c.prior * m.devices[0].band()[2]));
}

/// The shipped calibration records (calibration/records.jsonl), with the features the planner reads of them: the RTX 4080 SUPER's runs (two of
/// 2026-11-23, bench --loads 1k:1 --no-draft, the median of 3; prompts of 936 and 1,002 tokens, 128 made) and the A100 SXM4 40GB's runs at 63bdcdcb
/// (2026-11-24, bench's gate suite with GLYD_KV=bf16, the median of 3, 128 made: one user and eight on short prompts, one at 1k and 4k; the
/// prompts of the short loads too short to time a prompt, so their prompt rates are not kept; the rate the A100's probe measured), and the A10's
/// plancheck runs (15: 8 users, Qwen3.5-0.8B kestrel, gemma-4-12B wren and linnet at 1k, 4k, 8k, 1k for eight and 85% of the context). Only
/// releases of the last six months: the runs of older releases measured beside them are not kept. `GLYD_WRITE_CALIB=1` writes the file anew; the other machines'
/// `plancheck` records are added to it. And the RTX 4080 SUPER's plancheck runs of granite-4.2-3b at penguin (2026-12-04: 997 and 6,811 prompt
/// tokens, one user, 128 made), the first runs of a lossless level among the records. Their decode alone: their prompt rates (11,038 tokens a
/// second at 997 tokens and 9,908 at 6,811, where the class's figures say 9,061) are not kept, because the three prompt figures cannot hold this
/// shape and gemma-4-12B's at once (fitted with them, gemma-4-12B's fitted prompt rate is 16% over its run's): the prompt model's error on this
/// shape is stated in the benchmark's record and left to a change of that model. The same day's runs at kestrel, linnet and wren, which the
/// figures already predicted within 2.3%, are not records either (six more runs of one model would narrow the class's band, the error of one record
/// predicted from the others, to that model's own): `the_lossless_layout_reads_at_its_measured_share_on_ada` holds them.
#[test]
fn the_shipped_records_are_the_measured_runs() {
    let (gemma_sh, q08_sh) = measured_shapes();
    let granite_sh = granite_shape();
    let mut lines = String::new();
    let (g, q, gr) = ("google/gemma-4-12B-it", "Qwen/Qwen3.5-0.8B", "ibm-granite/granite-4.2-3b");
    type Run<'a> = (&'a str, &'a Shape, Kind, &'static str, &'a str, f64, usize, f64, Option<f64>);
    let a100: Vec<Run> = vec![
        (g, &gemma_sh, Kind::Gemma4, "wren", "short:1", 38.0, 1, 86.972518, None),
        (g, &gemma_sh, Kind::Gemma4, "wren", "short:8", 37.5, 8, 48.504754, None),
        (g, &gemma_sh, Kind::Gemma4, "wren", "1k:1", 935.0, 1, 84.771883, Some(5070.099763)),
        (g, &gemma_sh, Kind::Gemma4, "wren", "4k:1", 3753.0, 1, 83.624592, Some(4436.882222)),
        (q, &q08_sh, Kind::Qwen35, "kestrel", "short:1", 37.0, 1, 454.88434, None),
        (q, &q08_sh, Kind::Qwen35, "kestrel", "short:8", 36.0, 8, 189.34745, None),
        (q, &q08_sh, Kind::Qwen35, "kestrel", "1k:1", 1005.0, 1, 451.127571, Some(20317.583028)),
        (q, &q08_sh, Kind::Qwen35, "kestrel", "4k:1", 4012.0, 1, 439.503543, Some(19963.700121)),
    ];
    let a10: Vec<Run> = vec![
        (q, &q08_sh, Kind::Qwen35, "kestrel", "1k:1", 995.0, 1, 399.443361, Some(17034.02874)),
        (q, &q08_sh, Kind::Qwen35, "kestrel", "4k:1", 4010.0, 1, 385.092413, Some(17844.658907)),
        (q, &q08_sh, Kind::Qwen35, "kestrel", "8k:1", 8005.0, 1, 369.578705, Some(16368.974123)),
        (q, &q08_sh, Kind::Qwen35, "kestrel", "1k:8", 994.5, 8, 152.281159, Some(17351.977334)),
        (q, &q08_sh, Kind::Qwen35, "kestrel", "27852t:1", 27220.0, 1, 300.336779, Some(11598.584925)),
        (g, &gemma_sh, Kind::Gemma4, "wren", "1k:1", 935.0, 1, 57.028112, Some(2178.736128)),
        (g, &gemma_sh, Kind::Gemma4, "wren", "4k:1", 3754.0, 1, 56.254122, Some(2060.675388)),
        (g, &gemma_sh, Kind::Gemma4, "wren", "8k:1", 7511.0, 1, 55.140277, Some(1878.440661)),
        (g, &gemma_sh, Kind::Gemma4, "wren", "1k:8", 935.0, 8, 23.383665, Some(2096.645192)),
        (g, &gemma_sh, Kind::Gemma4, "wren", "27852t:1", 25548.0, 1, 51.465418, Some(1334.308805)),
        (g, &gemma_sh, Kind::Gemma4, "linnet", "1k:1", 935.0, 1, 50.202928, Some(2182.203677)),
        (g, &gemma_sh, Kind::Gemma4, "linnet", "4k:1", 3754.0, 1, 49.525424, Some(2055.072626)),
        (g, &gemma_sh, Kind::Gemma4, "linnet", "8k:1", 7511.0, 1, 48.866016, Some(1883.56461)),
        (g, &gemma_sh, Kind::Gemma4, "linnet", "1k:8", 935.0, 8, 22.060678, Some(2095.481739)),
        (g, &gemma_sh, Kind::Gemma4, "linnet", "27852t:1", 25548.0, 1, 46.112267, Some(1340.026958)),
    ];
    for (at, gpu, preset, class, cc, sms, stream, ram, tflops, source, runs) in [
        (
            "2026-11-23",
            "NVIDIA GeForce RTX 4080 SUPER",
            "rtx4080s",
            "sm89",
            [8, 9],
            80,
            697.35,
            73.91,
            104.5,
            "glyd-pc: bench --loads 1k:1 --no-draft, the median of 3",
            vec![
                (g, &gemma_sh, Kind::Gemma4, "wren", "1k:1", 936.0, 1usize, 86.167488, Some(3570.250176)),
                (g, &gemma_sh, Kind::Gemma4, "kestrel", "1k:1", 936.0, 1, 63.290554, Some(3579.659425)),
                (q, &q08_sh, Kind::Qwen35, "kestrel", "1k:1", 1002.0, 1, 561.9, Some(27073.4)),
                (q, &q08_sh, Kind::Qwen35, "wren", "1k:1", 1002.0, 1, 657.9, Some(27372.1)),
            ],
        ),
        (
            "2026-12-04",
            "NVIDIA GeForce RTX 4080 SUPER",
            "rtx4080s",
            "sm89",
            [8, 9],
            80,
            682.95,
            52.3,
            104.5,
            "glyd-pc: plancheck --users 1 --ctx 8192 (1k and 85% of the context), the median of 3; decode alone",
            vec![
                (gr, &granite_sh, Kind::Qwen3, "penguin", "1k:1", 997.0, 1, 122.724912, None),
                (gr, &granite_sh, Kind::Qwen3, "penguin", "6963t:1", 6811.0, 1, 109.601103, None),
            ],
        ),
        (
            "2026-11-24",
            "NVIDIA A100-SXM4-40GB",
            "a100-80g",
            "sm80",
            [8, 0],
            108,
            1274.41,
            61.49,
            312.0,
            "Lambda A100 SXM4 40GB: bench at 63bdcdcb, gate suite, GLYD_KV=bf16, the median of 3",
            a100,
        ),
        ("2026-11-24", "NVIDIA A10", "a6000", "sm86", [8, 6], 72, 518.53, 116.68, 125.0, "Lambda A10: plancheck at 87023bbc, 8 users, the median of 3", a10),
    ] {
        let m = Machine::preset(preset).unwrap();
        for (model, sh, kind, level, load, prompt, users, decode, prefill) in runs {
            let positions = prompt + 64.0;
            let r = serde_json::json!({
                "schema": CALIB_SCHEMA, "at": at, "source": source, "gpu": gpu, "cc": cc, "class": class, "driver": null, "sms": sms,
                "stream_gbs": stream, "measured_rate": true, "ram_gbs": ram, "tflops": tflops, "model": model, "level": level, "load": load, "users": users,
                "positions": positions, "features": features(sh, &m, 0, &loaded(kind, level, cc), positions, users),
                "made": 128, "predicted": null, "measured": {"decode": decode, "prefill": prefill, "prompt_tokens": prompt},
            });
            lines += &format!("{r}\n");
        }
    }
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("calibration/records.jsonl");
    if std::env::var_os("GLYD_WRITE_CALIB").is_some() {
        std::fs::write(&file, &lines).unwrap();
        return;
    }
    let shipped = records_of(CALIBRATION);
    for r in &records_of(&lines) {
        assert!(shipped.contains(r), "{r}");
    }
}

/// The share a record's features say its weights were read at.
fn read_in(f: &serde_json::Value) -> Read {
    match (f["lossless"] == true, f["twelve"] == true) {
        (true, true) => Read::Twelve,
        (true, false) => Read::Tiered,
        _ => Read::Packs,
    }
}

/// Records of a class made at figures `c` from the features of real plans (gemma-4-12B, Qwen3.5-0.8B and 9B at two lossy levels and lossless, 1k and 8k
/// positions, one and eight users): what `fit_consts` reads.
fn records_at(class: &str, c: Consts) -> Vec<serde_json::Value> {
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let shapes = [
        Shape::from_config(&fixture("gemma4_12b_config.json")).unwrap(),
        Shape::from_config(&json::to_compact(q35.get("Qwen/Qwen3.5-0.8B").unwrap())).unwrap(),
        Shape::from_config(&json::to_compact(q35.get("Qwen/Qwen3.5-9B").unwrap())).unwrap(),
    ];
    let m = Machine::preset("rtx4080s").unwrap();
    let (stream, tflops) = (700.0, 100.0);
    let mut out = Vec::new();
    for sh in &shapes {
        for (level, users, positions) in [("wren", 1, 1088.0), ("kestrel", 1, 8256.0), ("wren", 8, 1088.0), ("kestrel", 1, 1088.0), ("penguin", 1, 1088.0)] {
            let f = features(sh, &m, 0, &one_gpu_plan(Kind::Qwen35, level), positions, users);
            let x = |k: &str| f[k].as_f64().unwrap();
            let decode = 1.0 / c.step_s(stream * GB, x("weight_bytes"), x("kv_bytes"), x("layers"), x("hidden"), read_in(&f), users as f64, x("moe_layers"));
            let prefill = 1.0 / c.token_s(x("prompt_flops"), x("layers"), x("attn_bytes"), stream * GB);
            out.push(serde_json::json!({"schema": CALIB_SCHEMA, "class": class, "stream_gbs": stream, "tflops": tflops, "users": users, "features": f,
                "measured": {"decode": decode, "prefill": prefill}}));
        }
    }
    out
}

/// A class with records of its own is a fitted point: its figures are fitted on them (each of its runs predicted within 5%, the fit held a little toward the
/// others'), its band what each run came to
/// against the figures fitted without it. A class with none takes the other classes' fit, its band how each class with records fared predicted from the others
/// (leave-one-class-out): here two classes made at figures 40% apart, so it is wide. No records at all: the defaults and `SPREAD`.
#[test]
fn a_class_is_its_own_records_fit_and_an_unseen_one_the_others_with_their_error() {
    let a = Consts { w: 1.0, wl: 1.4, kv: 1.5, layer_s: 35e-6, width_s: 0.0, row_s: 20e-6, w12: 1.0, moe_s: 0.0, f: 0.008, prompt_layer_s: 1.1e-6, attn: 0.0 };
    let b = Consts { w: 1.6, wl: 1.1, kv: 6.0, layer_s: 60e-6, width_s: 8e-9, row_s: 50e-6, w12: 1.0, moe_s: 0.0, f: 0.02, prompt_layer_s: 2e-6, attn: 3.0 };
    let mut records = records_at("smA", a);
    records.extend(records_at("smB", b));
    let rows = |k: &str| records.iter().filter(|r| r["class"] == k).collect::<Vec<_>>();
    for (k, truth) in [("smA", a), ("smB", b)] {
        let p = prior_from(&records, k);
        assert_eq!((p.source, p.records), (Source::Own, 15), "{k}");
        for r in rows(k) {
            let f = |n: &str| r["features"][n].as_f64().unwrap();
            let (read, users) = (read_in(&r["features"]), r["users"].as_f64().unwrap());
            let (want, got) = (
                truth.step_s(700e9, f("weight_bytes"), f("kv_bytes"), f("layers"), f("hidden"), read, users, f("moe_layers")),
                p.consts.step_s(700e9, f("weight_bytes"), f("kv_bytes"), f("layers"), f("hidden"), read, users, f("moe_layers")),
            );
            assert!((got / want - 1.0).abs() < 0.05, "{k}: {got} against {want}");
            let (want, got) = (
                truth.token_s(f("prompt_flops"), f("layers"), f("attn_bytes"), 700e9),
                p.consts.token_s(f("prompt_flops"), f("layers"), f("attn_bytes"), 700e9),
            );
            assert!((got / want - 1.0).abs() < 0.05, "{k} prompt: {got} against {want}");
        }
        assert!(p.band[0] < 1.05 && p.band[2] > 0.95 && p.band[2] / p.band[0] < 1.3, "{k}: {:?}", p.band);
    }
    let unseen = prior_from(&records, "smC");
    assert_eq!((unseen.source, unseen.records), (Source::Others, 30));
    assert!(unseen.band[2] / unseen.band[0] > 1.5, "the other classes disagree: {:?}", unseen.band);
    let none = prior_from(&[], "smA");
    assert_eq!((none.source, none.consts, none.band), (Source::Default, DEFAULT_CONSTS, SPREAD));
    // the score: each class from the other's figures (far off) and from its own less the one predicted (close: within 12%, a run of eight rows predicted
    // from the two other models' at 10.2%)
    for (k, dec, pre, loo) in score_classes(&records) {
        assert!(dec.iter().any(|e| e.abs() > 0.2) && pre.iter().any(|e| e.abs() > 0.2), "{k}: {dec:?}");
        assert!(loo.iter().all(|e| e.abs() < 0.12), "{k}: {loo:?}");
    }
    // (the shipped records: the 4080 SUPER and the A100 are fitted points, a class with no record the others' fit)
    assert_eq!(prior_for((8, 9)).source, Source::Own);
    assert_eq!(prior_for((8, 0)).source, Source::Own);
    assert_eq!(prior_for((9, 0)).source, Source::Others);
    assert_eq!(Machine::preset("h100").unwrap().devices[0].prior, prior_for((9, 0)));
}

/// The lossless layout's share of the rate on Ada is measured, not the default. Until granite-4.2-3b's runs (2026-12-04) no shipped record was of a
/// lossless level, so every class's share for the tiered layout was the packs' over `EFF_LOSSLESS` (0.72), and `fit` said 94 tokens a second (85 to
/// 104) for that release at penguin on an RTX 4080 SUPER where its runs made 126.1 to 126.3 at prompts of 5 to 17 tokens and 120.8 to 121.0 at 1,742
/// (benchmarks/gpu/rtx4080s-granite-4.2-3b-2026-12-04), while the three lossy levels were inside their ranges: the tiered layout reads at the packs'
/// share there. With the release's two plancheck runs at penguin among the records, the class's figures predict those runs, the record's own two
/// speeds, and the lossy levels' runs of the same day as before.
#[test]
fn the_lossless_layout_reads_at_its_measured_share_on_ada() {
    let records = records_of(CALIBRATION);
    let granite = |r: &serde_json::Value| r["model"] == "ibm-granite/granite-4.2-3b";
    let before: Vec<serde_json::Value> = records.iter().filter(|r| !granite(r)).cloned().collect();
    assert!(before.iter().all(|r| r["features"]["lossless"] == false), "the records before it had no lossless run");
    let (old, new) = (prior_from(&before, "sm89").consts, prior_from(&records, "sm89").consts);
    assert!((old.wl / old.w - 1.0 / EFF_LOSSLESS).abs() < 1e-9, "the tiered layout's share was the default's: {old:?}");
    let (sh, m) = (granite_shape(), Machine::preset("rtx4080s").unwrap());
    // (a run's tokens a second from a class's figures: the plan's features at its positions, the rate the machine measured)
    let at = |c: Consts, level: &'static str, positions: f64, gbs: f64| -> f64 {
        let r = serde_json::json!({"stream_gbs": gbs, "users": 1, "features": features(&sh, &m, 0, &loaded(Kind::Qwen3, level, [8, 9]), positions, 1),
            "measured": {"decode": 1.0}});
        1.0 / c.decode_s(&rows_of(&[&r]).0[0].0)
    };
    // the record's own runs at penguin (680 GB/s measured there): 94 was said; 126.1 to 126.3 and 120.8 to 121.0 were made
    let said = at(old, "penguin", 1000.0, 680.0);
    assert!((said - 94.0).abs() < 2.0, "the figures before predict what fit said: {said}");
    for (positions, made) in [(5.0 + 64.0, 126.2), (1742.0 + 64.0, 120.9)] {
        let p = at(new, "penguin", positions, 680.0);
        eprintln!("penguin at {positions} positions: {p:.1} predicted, {made} made ({:+.1}%)", 100.0 * (p / made - 1.0));
        assert!((p / made - 1.0).abs() < 0.05, "{p} against {made}");
    }
    // the plancheck runs of the four levels (683 GB/s; tokens a second at 997 and at 6,811 prompt tokens): each within 5% (penguin's within
    // 0.4%, the lossy levels' within 1.9%); before, the lossy levels' within 2.3% and penguin's 21% and 23% under
    for (level, made) in
        [("penguin", [122.724912, 109.601103]), ("kestrel", [182.378903, 154.317286]), ("linnet", [205.509755, 170.830785]), ("wren", [234.328178, 190.831994])]
    {
        for (positions, made) in [997.0 + 64.0, 6811.0 + 64.0].into_iter().zip(made) {
            let (was, is) = (at(old, level, positions, 682.95), at(new, level, positions, 682.95));
            eprintln!("{level} at {positions}: {was:.1} before, {is:.1} now, {made:.1} made ({:+.1}%)", 100.0 * (is / made - 1.0));
            assert!((is / made - 1.0).abs() < 0.05, "{level} {positions}: {is} against {made}");
            assert_eq!(level == "penguin", (was / made - 1.0).abs() > 0.15, "{level} {positions}: {was} against {made}");
            assert!(level == "penguin" || (was / made - 1.0).abs() < 0.03, "{level} {positions}: {was} against {made}");
        }
    }
    // (the two penguin runs are the records)
    let kept: Vec<f64> = records.iter().filter(|r| granite(r)).map(|r| r["measured"]["decode"].as_f64().unwrap()).collect();
    assert_eq!(kept, [122.724912, 109.601103]);
    assert!(records.iter().filter(|r| granite(r)).all(|r| r["level"] == "penguin" && r["features"]["lossless"] == true));
    assert!((new.wl / new.w - 1.0).abs() < 0.1, "the tiered layout reads at the packs' share on Ada: {new:?}");
}

/// The A100's shipped runs (one user and eight; every one at a lossy level), which the RTX 4080 SUPER's figures predicted far too fast: its own figures
/// predict each within `FIT_A100` (a fitted point, in-sample: this pins the fit and is no evidence of other runs), and the leave-one-class-out score says how
/// far the other class's figures were (the error an unseen class may expect).
#[test]
fn the_a100s_runs_are_its_figures_fit() {
    let records = records_of(CALIBRATION);
    let p = prior_from(&records, "sm80");
    let sm80: Vec<&serde_json::Value> = records.iter().filter(|r| r["class"] == "sm80").collect();
    assert!(!sm80.is_empty() && sm80.iter().all(|r| r["features"]["lossless"] == false), "the shipped A100 records are lossy levels'");
    let (dec, _) = rows_of(&sm80);
    for (x, y) in &dec {
        let t = p.consts.decode_s(x);
        eprintln!("sm80 in-sample: {t:.6} s against {y:.6} ({:+.1}%)", 100.0 * (t / y - 1.0));
        assert!((t / y - 1.0).abs() < FIT_A100, "{t} against {y}");
    }
    // (the 4080 SUPER's figures predict the A100's packs 60-283% too fast)
    let s = score_classes(&records);
    let a100 = s.iter().find(|c| c.0 == "sm80").unwrap();
    assert_eq!(sm80.len(), a100.1.len());
    for (r, e) in sm80.iter().zip(&a100.1) {
        assert!(*e > 0.3, "the 4080 SUPER's figures predict the A100's packs too fast: {} {e}", r["load"]);
    }
}

/// A step of several rows reads the weights once for all of them: each row past the first adds its keys' and values' reads and its class's time a layer, no
/// weights. On the A100 (its records: one user and eight, at 63bdcdcb) eight users at 1k positions are each predicted at 1 / (the one user's step + 7 rows).
#[test]
fn a_step_of_several_rows_reads_the_weights_once() {
    let (_, q08) = measured_shapes();
    let m = Machine::preset("a100-80g").unwrap();
    let (c, rate, layers) = (m.devices[0].consts, m.devices[0].rate(), q08.layers as f64);
    assert!(c.row_s > 5e-6, "the A100's records hold steps of eight rows: {c:?}");
    let lp = one_gpu_plan(Kind::Qwen35, "kestrel");
    let (one, eight) = (speed_users(&q08, &m, 0, &lp, 1088.0, 1), speed_users(&q08, &m, 0, &lp, 1088.0, 8));
    let more = 7.0 * (layers * c.row_s + kv_at(&q08, 1088.0) * c.kv / rate);
    assert!((1.0 / eight - 1.0 / one - more).abs() < 1e-9, "{one} {eight}");
    // (the weights' bytes a step reads are the same for one row and eight)
    let (w1, _) = reads_of(&q08, 6.5, 6.5, 1088.0, 1.0);
    let (w8, kv8) = reads_of(&q08, 6.5, 6.5, 1088.0, 8.0);
    assert_eq!((w1, kv8), (w8, 8.0 * kv_at(&q08, 1088.0)));
}

/// Users who send their prompts at once each wait in their replies for the prompts read after theirs (`prompt_wait`): on the A100, Qwen3.5-0.8B's
/// eight users took 127.3 tokens/s each on 1k prompts (994 tokens, 20,206 tokens/s) and 154.5 on short ones; the first, its wait taken out of its 127 steps,
/// is the second within 1%. A record of such a run is fitted on its steps.
#[test]
fn the_prompts_a_user_waits_for_are_not_its_steps() {
    let step = 1.0 / 127.3 - prompt_wait(8, 994.0, 20206.0) / 127.0;
    assert!((1.0 / step / 154.5 - 1.0).abs() < 0.01, "{}", 1.0 / step);
    assert_eq!((prompt_wait(1, 994.0, 20206.0), prompt_wait(8, 994.0, 0.0)), (0.0, 0.0));
    let r = serde_json::json!({"stream_gbs": 1000.0, "users": 8, "made": 128, "features": {"weight_bytes": 1e9, "kv_bytes": 1e8, "layers": 24, "hidden": 1024, "in_vram": true},
        "measured": {"decode": 127.3, "prefill": 20206.0, "prompt_tokens": 994.0}});
    let (dec, _) = rows_of(&[&r]);
    assert!((dec[0].1 - step).abs() < 1e-12 && dec[0].0[5] == 7.0 * 24.0, "{dec:?}");
}

/// The prediction is for `Ask::positions` positions (fit's `GLYD_FIT_POSITIONS` in a development build): a longer conversation reads more keys and values a step,
/// and is predicted slower by exactly their bytes at the GPU's rate (the sliding layers read their window either way).
#[test]
fn a_longer_conversation_is_predicted_slower() {
    let g = Shape::from_config(&fixture("gemma4_12b_config.json")).unwrap();
    let m = Machine::preset("rtx4080s").unwrap();
    let at = |positions: usize| chosen(&plan(&g, &m, Ask { level: Some("wren"), positions, ..Default::default() })).prior;
    assert_eq!(at(0), at(1024));
    let (short, long) = (1.0 / at(1024), 1.0 / at(8192));
    let more = g.kv_full * (8192.0 - 1024.0);
    assert!(((long - short) - more * m.devices[0].consts.kv / m.devices[0].rate()).abs() < 1e-9, "{short} {long}");
}

/// A plan's draft gain is its family's row's flag, whichever engine path loads the plan: the same model at the same placement makes `MTP_GAIN` tokens a
/// step under a row that drafts and one under a row that does not.
#[test]
fn a_plans_draft_gain_is_its_family_rows() {
    let (_, q08) = measured_shapes();
    let sh = Shape { mtp: true, ..q08 };
    let m = Machine::preset("a100-80g").unwrap();
    let drafting = crate::support::TABLE.iter().find(|r| r.drafts).unwrap().name;
    let plain = crate::support::TABLE.iter().find(|r| !r.drafts).unwrap().name;
    for kind in [Kind::Dynamic, Kind::Qwen35] {
        let of = |family: &'static str| LoadPlan { family, ..one_gpu_plan(kind, "kestrel") };
        let gain = |family| features(&sh, &m, 0, &of(family), 1000.0, 1)["gain"].as_f64().unwrap();
        assert_eq!((gain(drafting), gain(plain), gain("")), (MTP_GAIN, 1.0, 1.0), "{kind:?}");
        let (fast, slow) = (speed_users(&sh, &m, 0, &of(drafting), 1000.0, 1), speed_users(&sh, &m, 0, &of(plain), 1000.0, 1));
        assert!((fast / slow - MTP_GAIN).abs() < 1e-9, "{kind:?}: {fast} against {slow}");
    }
}

/// The reply a model's first load times (`first_use`): a prompt of 512 tokens of ids past the special ones, 33 made with no end, and the times of its first
/// token and of the rest; nothing on an engine whose context or vocabulary is too small.
#[test]
fn the_first_use_times_one_reply() {
    struct Fake(usize, Vec<usize>);
    impl crate::conv::Gen for Fake {
        fn capacity(&self) -> usize {
            self.0
        }
        fn reply(
            &mut self,
            prompt: &[u32],
            o: &crate::sched::Reply,
            each: &mut dyn FnMut(u32) -> bool,
        ) -> crate::ffi::Result<(Vec<u32>, crate::sched::Finish)> {
            self.1.push(prompt.len());
            assert!(o.ignore_eos && prompt.iter().all(|&t| (1000..32000).contains(&t)));
            std::thread::sleep(std::time::Duration::from_millis(20));
            for _ in 0..o.max_new {
                std::thread::sleep(std::time::Duration::from_millis(1));
                each(7);
            }
            Ok((vec![7; o.max_new], crate::sched::Finish::Length))
        }
    }
    let mut e = Fake(32768, Vec::new());
    let (n, first_s, made, decode_s) = first_reply(&mut e, 32000).unwrap();
    assert_eq!((n, made, e.1.clone()), (512, 33, vec![512]));
    assert!(first_s >= 0.02 && decode_s >= 0.03 && decode_s < 1.0, "{first_s} {decode_s}");
    assert!(first_reply(&mut Fake(300, Vec::new()), 32000).is_none() && first_reply(&mut Fake(32768, Vec::new()), 1000).is_none());
}

/// P2c: a GPU's rates are measured on its first use and kept in the cache by its name and number; later uses read them and measure nothing; where they cannot be
/// measured nothing is kept.
#[test]
fn the_rates_are_probed_once_and_kept() {
    let root = std::env::temp_dir().join(format!("glyd-plan-rates-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let calls = std::cell::Cell::new(0);
    let measure = || {
        calls.set(calls.get() + 1);
        Some(Probed { stream_gbs: 697.35, link_gbs: 26.9, ram_gbs: 73.9 })
    };
    let gpu = "NVIDIA GeForce RTX 4080 SUPER";
    assert_eq!(rates_in(&root, gpu, 0, &measure).map(|r| r.stream_gbs), Some(697.35));
    assert_eq!(rates_in(&root, gpu, 0, &measure).map(|r| r.ram_gbs), Some(73.9));
    assert_eq!(calls.get(), 1, "measured once");
    let kept: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("rates/NVIDIA_GeForce_RTX_4080_SUPER-0.json")).unwrap()).unwrap();
    assert_eq!((kept["schema"].as_str(), kept["link_gbs"].as_f64()), (Some(RATES_SCHEMA), Some(26.9)));
    // (another GPU of the computer is its own; a probe that fails keeps nothing)
    assert!(rates_in(&root, gpu, 1, &|| None).is_none() && !root.join("rates/NVIDIA_GeForce_RTX_4080_SUPER-1.json").exists());
    // (a GPU's measured rate is the one its predictions read, not the maker's figure)
    let mut d = Machine::preset("rtx4080s").unwrap().devices.remove(0);
    d.stream = Some(600.0);
    assert!((d.rate() - 600e9).abs() < 1.0);
    let _ = std::fs::remove_dir_all(&root);
}

/// P2c: a run's replies are kept with its plan against the prediction at their positions; the runs on a GPU then refine every prediction there (the median of what
/// they reached against theirs, and their p10-p90 as the band), a model's own runs its own, a run with a draft model only its own; the plan kept anew keeps them.
#[test]
fn runs_observed_here_refine_the_prediction() {
    let root = std::env::temp_dir().join(format!("glyd-plan-observed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let dir = model_dir("observed", "gemma-4-12B", &fixture("gemma4_12b_config.json"));
    let model = format!("{}:kestrel", dir.to_str().unwrap());
    let f = planned(&args(&["fit", &model, "--machine", "rtx4080s"])).unwrap();
    // (run with no draft model: --no-draft)
    let lp = LoadPlan { draft: 0, ..f.plan.chosen.as_ref().unwrap().load.clone().unwrap() };
    let m = f.machine.clone();
    remember_in(&root, &model, &lp, lp.weights, 0);
    let w = watch_of(&root, &model, &lp, f.shape.clone(), m.clone()).unwrap();
    let predicted = speed_at(&f.shape, &m, 0, &lp, 1000.0 + 64.5);
    // (four replies of 1,000 prompt tokens and 129 made, at 0.9, 0.95, 1.0 and 1.05 of the prediction; one too short to say anything)
    for k in [0.9, 0.95, 1.0, 1.05] {
        keep(&w, 1000, 0.25, 129, 128.0 / (predicted * k));
    }
    keep(&w, 10, 0.01, 3, 0.02);
    let kept = recall_in(&root, &model, lp.level, &lp.gpu).unwrap();
    let seen = kept["observed"].as_array().unwrap();
    assert_eq!(seen.len(), 4, "the short reply says nothing");
    assert!((seen[2]["decode_ratio"].as_f64().unwrap() - 1.0).abs() < 1e-9 && seen[0]["prefill_tok_s"].as_f64() == Some(4000.0));
    // the GPU's band from them, and a prediction refined by it
    let (band, prefill) = observed_on(&root, &lp.gpu);
    let b = band.unwrap();
    assert!((b[1] - 0.975).abs() < 1e-9 && b[0] < b[1] && b[1] < b[2] && b[2] <= 1.05, "{b:?}");
    assert!(prefill.is_some());
    let mut d = m.devices[0].clone();
    d.observed = band;
    let c = Candidate::speeds(100.0, &d, None);
    assert!((c.tok_s - 97.5).abs() < 1e-9 && c.range == (100.0 * b[0], 100.0 * b[2]));
    // (and said as a prediction: these are the GPU's runs, any model's, and "measured" is a model's own runs at the level, below)
    assert!(
        c.basis.starts_with("predicted, and scaled by what the runs kept on this GPU, any model's, reached against their predictions (p10-p90 of their error ")
            && !c.basis.contains("measured"),
        "{}",
        c.basis
    );
    // (no run observed: the prediction in its class's band)
    let b0 = m.devices[0].prior.band;
    assert_eq!(Candidate::speeds(100.0, &m.devices[0], None).range, (100.0 * b0[0], 100.0 * b0[2]));
    // the model's own runs, and the plan kept anew keeps them
    assert_eq!(observed_for(&root, &model, lp.level, &lp.gpu, false).map(|x| x.0), band);
    // `fit` says "measured" of the level this model ran at here, and of no other level and no other model: a fresh `fit` of a model that had never
    // run said its speeds were "measured: the runs on this GPU", which were other models' runs
    let said = |plan: &Plan| plan.options.iter().chain(&plan.chosen).map(|o| (o.level, o.basis.starts_with("measured: "))).collect::<Vec<_>>();
    // (every level's plan: the model with no level named, whose runs are kept by the level each ran at)
    let every = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"])).unwrap().plan;
    let mut own = every.clone();
    assert_eq!(measured_here(&root, dir.to_str().unwrap(), &lp.gpu, &mut own), vec![lp.level; 2], "the level's option and the plan chosen");
    assert!(said(&own).iter().all(|(level, measured)| *measured == (*level == lp.level)) && said(&own).len() > 2, "{:?}", said(&own));
    assert_eq!(own.chosen.as_ref().unwrap().basis, "measured: 4 replies of this model at this level on this GPU");
    let mut other = every.clone();
    assert!(measured_here(&root, "another/model", &lp.gpu, &mut other).is_empty() && said(&other).iter().all(|x| !x.1), "{:?}", said(&other));
    assert!(measured_here(&root, &model, "NVIDIA GeForce RTX 4090", &mut other).is_empty(), "another GPU's runs are not this one's");
    remember_in(&root, &model, &lp, lp.weights, 1 << 30);
    assert_eq!(observed_for(&root, &model, lp.level, &lp.gpu, false).map(|x| x.0), band);
    // samples kept against other figures (an earlier build's, which named none, or another's) are not this build's to count: with every sample so,
    // nothing is observed, for the GPU or the model; put back, they are
    let file = memo_file(&root, &model, lp.level, &lp.gpu);
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(seen.iter().all(|s| s["figures"] == figures_id()) && figures_id().len() == 16);
    for other in [None, Some("0000000000000000")] {
        let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
        for s in v["observed"].as_array_mut().unwrap() {
            match other {
                Some(id) => s["figures"] = id.into(),
                None => drop(s.as_object_mut().unwrap().remove("figures")),
            }
        }
        std::fs::write(&file, v.to_string()).unwrap();
        assert_eq!(observed_on(&root, &lp.gpu), (None, None), "{other:?}");
        assert_eq!(observed_for(&root, &model, lp.level, &lp.gpu, false), None, "{other:?}");
    }
    std::fs::write(&file, &text).unwrap();
    assert_eq!(observed_on(&root, &lp.gpu).0, band);
    // a run with a draft model is its own model's, not the GPU's
    let drafted = LoadPlan { level: "wren", draft: 640 << 20, ..lp.clone() };
    remember_in(&root, &model, &drafted, lp.weights, 0);
    let at_wren = speed_at(&f.shape, &m, 0, &drafted, 1064.5);
    keep(&watch_of(&root, &model, &drafted, f.shape.clone(), m.clone()).unwrap(), 1000, 0.25, 129, 128.0 / (at_wren * 1.6));
    assert_eq!(observed_on(&root, &lp.gpu).0, band);
    assert!(observed_for(&root, &model, "wren", &lp.gpu, false).is_some_and(|b| b.0[1] > 1.5));
    // and so are the runs of a model whose step the planner has no figure for (`Shape::unmodelled`): half its prediction says nothing of another's
    let apart = LoadPlan { level: "linnet", ..lp.clone() };
    remember_in(&root, &model, &apart, lp.weights, 0);
    let unmodelled = Shape { unmodelled: Some(DASH_UNMODELLED), ..f.shape.clone() };
    let at_linnet = speed_at(&unmodelled, &m, 0, &apart, 1064.5);
    keep(&watch_of(&root, &model, &apart, unmodelled, m.clone()).unwrap(), 1000, 0.25, 129, 128.0 / (at_linnet * 0.5));
    assert_eq!(observed_on(&root, &lp.gpu).0, band);
    assert!(observed_for(&root, &model, "linnet", &lp.gpu, false).is_some_and(|b| (b.0[1] - 0.5).abs() < 1e-9));
    let _ = std::fs::remove_dir_all(&root);
}

/// `fit` gives no speed for a model whose decode step its figures do not cover, an attention with a DASH router (Unlimited OCR's second release:
/// its small random model here): the plan, its sizes and its level are said as for any model, the speeds "no estimate" with the reason, the
/// JSON's null. On an RTX 4080 SUPER the release's own figures were 827, 907 and 1,004 tokens a second at kestrel, linnet and wren where 433,
/// 452 and 584 were measured. The family's first release, whose attention reads a window and has no router, keeps its estimate.
#[cfg(feature = "dev")]
#[test]
fn no_speed_is_given_for_a_step_the_figures_do_not_cover() {
    let root = std::env::temp_dir().join(format!("glyd-plan-unmodelled-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let fit = |case: &str| {
        let dir = root.join(case);
        crate::logits::random_model(case, &dir).unwrap();
        planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"])).unwrap_or_else(|r| panic!("{case}: {r:?}"))
    };
    let f = fit("unlimited-ocr-2");
    assert_eq!(f.shape.unmodelled, Some(DASH_UNMODELLED));
    let c = f.plan.chosen.as_ref().expect("a plan");
    assert!(c.unmodelled.is_some() && !f.plan.options.is_empty() && f.plan.options.iter().all(|o| o.why.is_some() || o.unmodelled.is_some()));
    let t = text("m", &f.shape, &f.machine, &f.plan);
    assert!(t.contains("tokens of context · no speed estimate\n") && t.contains("  speeds: no estimate: its sparse attention's router"), "{t}");
    assert!(!t.contains("tokens/s") && !t.contains("tok/s") && t.contains(" ctx   no estimate  "), "{t}");
    let j: serde_json::Value = serde_json::from_str(&c.json("m", &f.machine)).unwrap();
    assert!(j["tokens_per_second"].is_null() && j["tokens_per_second_p90"].is_null() && j["prefill_tokens_per_second"].is_null(), "{j}");
    assert!(j["prediction_basis"].as_str().is_some_and(|b| b.starts_with("no estimate: ")) && j["weights_bytes"].as_u64().is_some_and(|w| w > 0), "{j}");
    // (the first release: a window and no router)
    let first = fit("unlimited-ocr");
    let c = first.plan.chosen.as_ref().expect("a plan");
    assert!(first.shape.unmodelled.is_none() && c.unmodelled.is_none() && c.tok_s > 0.0);
    assert!(text("m", &first.shape, &first.machine, &first.plan).contains("tokens/s"));
    let _ = std::fs::remove_dir_all(&root);
}

/// What the last load took beyond its plan is the next plan's already-used memory: nothing before a load, nothing where it took less than planned or said nothing
/// of the GPU, the difference where it took more, and at most 1 GiB.
#[test]
fn the_planner_is_calibrated_by_the_last_load() {
    let dir = model_dir("calib", "gemma-4-12B", &fixture("gemma4_12b_config.json"));
    let model = format!("{}:kestrel", dir.to_str().unwrap());
    let lp = planned(&args(&["fit", &model, "--machine", "rtx4080s"])).unwrap().plan.chosen.unwrap().load.unwrap();
    let root = std::env::temp_dir().join(format!("glyd-plan-calib-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let planned_used = lp.gpu_total() - lp.reserve;
    let calib = |used: u64| {
        remember_in(&root, &model, &lp, lp.weights, used);
        calibration_in(&root, &model, lp.level, &lp.gpu)
    };
    assert_eq!(calibration_in(&root, &model, lp.level, &lp.gpu), 0, "no load yet");
    assert_eq!(calib(planned_used - (200 << 20)), 0, "took less than planned");
    assert_eq!(calib(0), 0, "said nothing of the GPU");
    assert_eq!(calib(planned_used + (300 << 20)), 300 << 20, "took 300 MiB more");
    assert_eq!(calib(planned_used + (5 << 30)), 1 << 30, "at most a GiB: another program's");
    assert_eq!(calibration_in(&root, &model, "linnet", &lp.gpu), 0, "another level");
    let _ = std::fs::remove_dir_all(&root);
    // (and it is the reserve's: the plan says the free memory as it was)
    let mut p = lp.clone();
    let before = (p.gpu_total(), p.free);
    sizing::calibrated(&mut p, lp.free, 300 << 20);
    assert_eq!((p.gpu_total(), p.free, p.reserve), (before.0 + (300 << 20), before.1, lp.reserve + (300 << 20)));
}
