//! A family's release sized and planned on one GPU from its recorded configuration and headers.
//! A part of src/plan.rs's tests (`plan::tests`), kept in a file of its own.

use super::*;

/// #641: a family its description is the whole of (`Family::Layers`: Domyn Edge, Granite Swash, Mellum 2) is sized from that description as every
/// one-GPU row is, with no reader of its own: from each one's released config (its recorded header), `level_of` gives its weights at each level (fewer
/// bytes at each lower one, penguin's under bf16's), a ring a layer of that layer's own head width and window (Domyn Edge's 12 layers of 256 over the whole
/// context and 24 of 64 in a window, where one head width for every layer would be wrong), no state, and the dense engine as its loader; Mellum 2's experts
/// are placed. LFM's short convolutions keep a state a sequence, which the description gives and the plan counts: each of its 13 conv layers' 2,048
/// channels' last 6 values, fp32. The plain dense kind's own models keep their row. MiMo as released (its fused q-k-v matrices FP8 with block scales
/// that start again at every shard, its experts packed 4-bit codes: forms the loader dequantises to bf16 and packs at the level) is sized at each
/// level as the bf16 model its description makes, not at its files' bytes, and planned where a level's weights have room.
/// Cosmos3-Edge as released, by its recorded header (the 7.72 GB of tensors in the shards its root index names: 3.89 GB of the text model, 0.98 GB
/// of the vision encoder and its projector, 2.85 GB of the diffusion generator) is a family of described layers, sized from its description as the
/// text model it runs: 3,892,547,584 bytes of bf16, its 227 tensors' and no more, the tower and the generator held at no level. Its weights at
/// penguin, kestrel, linnet and wren: 2.63, 1.59, 1.35 and 1.10 GB; no state; a token's keys and values 28 layers of 8 heads of 128, 114,688 bytes
/// in bf16 (87,780 in the 12-bit pages). `fit` plans it at penguin, one user over 32,768 tokens (its keys and values 3.76 GB), on the 16 and 24 GB
/// cards, an L4 and an H100 alike; on a laptop's RTX 4060 of 8 GB at penguin too, over 26,169 tokens (its tower's working memory held beside them).
/// MiniCPM-V as released, by its recorded headers, is the Qwen3.5 layout's row by its wrapper's model type, sized as the text model it runs: its vision
/// tower and merger (1.10 GB in the 1B's files, 1.11 GB in the 35B-A3B's) at no level. MiniCPM-V 4.7 1B: 3.11 GB of files, 2.01 GB of bf16 in its text
/// model; `fit` plans its penguin on the dynamic route, one GPU, over 32,768 tokens on the 16 and 24 GB cards, an L4 and a laptop's RTX 4060 (its
/// matrices in the 12-bit layout, 1.49 GB) and an H100 (1.61 GB), its keys and values 422 MB. MiniCPM-V 4.7 35B-A3B: 70.4 GB of files, 69.3 GB of bf16;
/// penguin on one H100 or A100 of 80 GB (68.3 GB), on one GPU of a machine of eight H100s, and on an RTX 4080 SUPER with its 40 layers of 256 experts
/// in the computer's memory and 46 places a layer on the GPU (38 before the route's work was the executor's measured one, #1081); wren on an RTX 4090
/// (21.1 GB) over 13,722 tokens. Its tower of slices takes the room of an image of the most pixels (its thumbnail and its slices) while it reads one,
/// which the executor keeps free beside its pools (#996): 44 places and 32,768 tokens before that room was planned.
#[test]
fn minicpm_v_is_planned_as_its_text_model() {
    type Got = (&'static str, usize, u64, Option<(usize, usize, usize, u64)>, Vec<i32>);
    let plan = |name: &str, machines: &[&str]| -> (u64, u64, u64, Vec<Got>) {
        let (text, table) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Qwen35);
        let d = crate::runtime::describe::describe_config(&mc(&text)).unwrap();
        let left = |n: &str| n.starts_with("model.vision_tower.") || n.starts_with("model.merger.");
        let tower: u64 = table.rows.iter().filter(|r| left(&r.name)).map(|r| r.bytes).sum();
        let dir = model_dir(&format!("released-{name}"), name, &text);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        let got = machines
            .iter()
            .map(|m| {
                let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", m])).unwrap_or_else(|e| panic!("{name} on {m}: {e:?}"));
                assert_eq!(f.plan.options.iter().map(|o| o.level).collect::<Vec<_>>(), ["penguin", "kestrel", "linnet", "wren"], "{name} on {m}");
                let lp = f.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{name} on {m}: no plan"));
                assert_eq!((lp.family, lp.users), ("Qwen3.5", 1), "{name} on {m}");
                let ex = lp.experts.as_ref().map(|x| (x.layers, x.experts, x.slots, x.ram));
                (lp.level, lp.context, lp.weights, ex, lp.spread.map_or_else(Vec::new, |s| s.devices))
            })
            .collect();
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
        (table.total_bytes(), tower, text_bf16(&d), got)
    };
    let (files, tower, text, got) = plan("MiniCPM-V-4.7-1B", &["rtx4080s", "rtx4090", "l4", "rtx4060-laptop", "h100"]);
    assert_eq!((files, tower, text), (3_108_952_544, 1_096_532_832, 2_012_419_712));
    let twelve = ("penguin", 32_768, 1_486_952_530, None, vec![0]);
    assert_eq!(got, [twelve.clone(), twelve.clone(), twelve.clone(), twelve, ("penguin", 32_768, 1_610_681_364, None, vec![0])]);
    let (files, tower, text, got) = plan("MiniCPM-V-4.7-35B-A3B", &["8xh100", "h100", "a100-80g", "rtx4080s", "rtx4090"]);
    assert_eq!((files, tower, text), (70_425_751_648, 1_105_972_064, 69_319_779_584));
    let whole = |gpu: i32| ("penguin", 32_768, 68_292_974_766, None, vec![gpu]);
    // (of eight equal H100s the first, as at every other level: `first_most`)
    assert_eq!(
        got,
        [
            whole(0),
            whole(0),
            whole(0),
            ("penguin", 32_768, 58_292_256_596, Some((40, 256, 46, 46_385_646_760)), vec![0]),
            ("wren", 13_722, 21_120_913_574, None, Vec::new())
        ]
    );
}

/// The dense Granite layout as released, by the recorded headers of its releases of the last six months: a family of described layers, each sized as its
/// text model from its description, a token's keys and values its layers' (bf16, and the 12-bit pages' where they take heads of 128), no state. Granite
/// 4.2 3B (7.32 GB of bf16: penguin 4.94 GB, wren 2.07) is planned at penguin on every preset GPU, over 13,088 tokens on a laptop's RTX 4060; 8B (17.6
/// GB) at penguin on the 24 GB cards, an L4 and an H100, over 14,065 tokens on an RTX 4080 SUPER, and at wren on the laptop; 30B (58.6 GB) at penguin
/// on an H100, linnet on an RTX 4090 (8,813 tokens), wren on an L4 (18,677), and on a 16 GB card and the laptop at wren with its last layers' matrices in
/// the computer's memory (wren whole takes about 18.4 GiB; #636). Granite Speech 5.0 2B:
/// 5.04 GB of files, 3.67 GB of them its text model (the speech encoder, its projector and the encoder's projection onto the vocabulary held at no
/// level), penguin over its 16,384 positions on every preset GPU. Granite Docling v2 500M and 2B: 1.15 and 5.37 GB of files, 0.77 and 3.47 GB their text
/// models (the vision tower with its connector and router is a tower of stages', read from the save for each page and held on no GPU between pages; the
/// draft layers and the 2B's copy of its tied head are held at no level), penguin over 32,768 tokens everywhere.
/// Granite Vision 5.0 4B: 7.99 GB of files, 6.81 GB of them its text model (the SigLIP tower, the newline row and the window projectors are a
/// tower of stages', read from the save for each image and held on no GPU between images; penguin 4.59 GB, wren 1.93), penguin on every preset
/// GPU, over 14,068 tokens on the laptop's RTX 4060 (17,321 before the room its tower takes for an image of the most pixels was planned, #996).
#[test]
fn granite_dense_releases_are_sized_as_their_text_models() {
    use crate::weights::Layout;
    type Fit = Result<(&'static str, usize, u64), String>;
    let fit = |name: &str, text: &str, machine: &str| -> Fit {
        let dir = model_dir("described", name, text);
        let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap_or_else(|e| panic!("{name} {machine}: {e:?}"));
        match p.plan.chosen.and_then(|c| c.load) {
            Some(lp) => {
                assert_eq!((lp.kind, lp.family, lp.users), (Kind::Qwen3, "described layers", 1), "{name} {machine}");
                Ok((lp.level, lp.context, lp.weights))
            }
            None => Err(p.plan.options.last().and_then(|o| o.why.clone()).unwrap_or_default()),
        }
    };
    let machines = ["rtx4060-laptop", "rtx4080s", "rtx4090", "l4", "h100"];
    // (each release: its files, its text model's bf16, its weights at penguin, kestrel, linnet and wren, its layers, a token's keys and values (bf16, the
    // 12-bit pages'), and its plan on each machine)
    let releases: [(&str, u64, u64, [u64; 4], usize, [u64; 2], [Fit; 5]); 7] = [
        (
            "granite-4.2-3b",
            7_319_475_200,
            7_319_475_200,
            [4_940_780_544, 2_987_506_238, 2_530_064_958, 2_072_623_678],
            40,
            [81_920, 81_920],
            [
                Ok(("penguin", 13_088, 4_940_780_544)),
                Ok(("penguin", 32_768, 4_940_780_544)),
                Ok(("penguin", 32_768, 4_940_780_544)),
                Ok(("penguin", 32_768, 4_940_780_544)),
                Ok(("penguin", 32_768, 4_940_780_544)),
            ],
        ),
        (
            "granite-4.2-8b",
            17_583_185_920,
            17_583_185_920,
            [11_868_866_110, 7_176_530_436, 6_077_622_788, 4_978_715_140],
            40,
            [163_840, 125_400],
            [
                Ok(("wren", 6_312, 4_978_715_140)),
                Ok(("penguin", 14_065, 11_868_866_110)),
                Ok(("penguin", 32_768, 11_868_866_110)),
                Ok(("penguin", 32_768, 11_868_866_110)),
                Ok(("penguin", 32_768, 11_868_866_110)),
            ],
        ),
        (
            "granite-4.2-30b",
            58_553_540_608,
            58_553_540_608,
            [39_523_983_206, 23_897_789_052, 20_238_258_812, 16_578_728_572],
            64,
            [262_144, 200_640],
            [
                // (wren with its last layers' matrices in the computer's memory, #636: 48 of 64 on the laptop, 15 on the 16 GB card)
                Ok(("wren", 4_831, 16_578_728_572)),
                Ok(("wren", 4_269, 16_578_728_572)),
                Ok(("linnet", 8_813, 20_238_258_812)),
                Ok(("wren", 18_677, 16_578_728_572)),
                Ok(("penguin", 32_768, 39_523_983_206)),
            ],
        ),
        (
            "granite-speech-5.0-2b",
            5_037_861_692,
            3_674_550_272,
            [2_747_608_992, 1_986_447_672, 1_808_189_752, 1_629_931_832],
            40,
            [81_920, 63_040],
            [0; 5].map(|_| Ok(("penguin", 16_384, 2_747_608_992))),
        ),
        (
            "granite-docling-v2-500m",
            1_153_149_444,
            773_261_312,
            [611_046_560, 477_843_336, 446_648_200, 415_453_064],
            28,
            [28_672, 28_672],
            [0; 5].map(|_| Ok(("penguin", 32_768, 611_046_560))),
        ),
        (
            "granite-docling-v2-2b",
            5_367_045_088,
            3_467_481_088,
            [2_518_729_480, 1_739_658_472, 1_557_206_248, 1_374_754_024],
            24,
            [49_152, 37_824],
            [0; 5].map(|_| Ok(("penguin", 32_768, 2_518_729_480))),
        ),
        (
            "granite-vision-5.0-4b",
            7_994_407_808,
            6_805_672_960,
            [4_593_964_032, 2_777_810_699, 2_352_482_059, 1_927_153_419],
            40,
            [81_920, 81_920],
            [
                Ok(("penguin", 14_068, 4_593_964_032)),
                Ok(("penguin", 32_768, 4_593_964_032)),
                Ok(("penguin", 32_768, 4_593_964_032)),
                Ok(("penguin", 32_768, 4_593_964_032)),
                Ok(("penguin", 32_768, 4_593_964_032)),
            ],
        ),
    ];
    for (name, files, bf16, levels, layers, per, fits) in releases {
        let (text, table) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers, "{name}");
        let d = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
        // (a tower of stages' tensors are read for each image and held on no GPU: the text model's are what a level sizes)
        let tower: std::collections::BTreeSet<String> =
            d.vision.iter().flat_map(|v| v.own.iter().chain(v.blocks.iter().flatten())).flat_map(|(_, s)| s.names()).collect();
        let of_tower = match name {
            "granite-vision-5.0-4b" => 708,
            "granite-docling-v2-500m" => 250,
            "granite-docling-v2-2b" => 463,
            _ => 0,
        };
        assert_eq!(tower.len(), of_tower, "{name}");
        let names = d.names();
        let read: u64 = table.rows.iter().filter(|r| names.contains(&r.name) && !tower.contains(&r.name)).map(|r| r.bytes).sum();
        assert_eq!((table.total_bytes(), read), (files, bf16), "{name}");
        for (l, want) in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4].into_iter().zip(levels) {
            let lv =
                sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{name} {l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.draft, lv.experts.is_none(), lv.state), (Kind::Qwen3, "described layers", None, true, 0), "{name}");
            assert_eq!((lv.weights, lv.bf16, [lv.per[0], lv.per[1]], lv.layers.as_ref().unwrap().low.layers.len()), (want, bf16, per, layers), "{name} {l:?}");
        }
        for (machine, want) in machines.iter().zip(fits) {
            assert_eq!(fit(name, &text, machine), want, "{name} {machine}");
        }
    }
}

/// The beginnings of the names of Unlimited OCR's encoders', projector's and laid-out lines' tensors.
const UNLIMITED_TOWERS: [&str; 5] = ["model.sam_model.", "model.vision_model.", "model.projector.", "model.image_newline", "model.view_seperator"];

/// Unlimited OCR as released, by its recorded header: a family of described layers sized as its text model from its description, 6.67 GB of files
/// (the release's second copy of its one shard is not in the header's table) of which 5.87 GB are its text model (the SAM and CLIP encoders, the
/// projector and the two vectors, 0.80 GB, are read for each image and held at no level); its weights at penguin, kestrel, linnet and wren 3.96, 2.40, 2.03 and 1.66 GB; no state; a
/// token's keys and values 12 layers of 10 heads of 128 in bf16 (61,440 bytes), every layer's ring the whole context's (its window keeps the
/// prompt), and no 12-bit pages (its attention reads a mask a row, on the warp kernels); `fit` plans it at penguin on every preset GPU, over its
/// 32,768 positions, 31,249 on the 8 GB laptop card, which keeps room for an image's crops through the encoders.
#[test]
fn unlimited_ocr_is_sized_as_its_text_model() {
    use crate::weights::Layout;
    let name = "Unlimited-OCR";
    let (text, table) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    let d = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
    // (the text model's, which a level sizes; the encoders' and the projector's are read for each image and held on no GPU)
    let names = d.names();
    let seen = |n: &str| UNLIMITED_TOWERS.iter().any(|t| n.starts_with(t));
    let of = |tower: bool| -> u64 { table.rows.iter().filter(|r| names.contains(&r.name) && seen(&r.name) == tower).map(|r| r.bytes).sum() };
    let read = of(false);
    assert_eq!(of(true), 801_540_096);
    let mut weights = Vec::new();
    for l in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4] {
        let lv = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
        assert_eq!((lv.kind, lv.row.name, lv.draft, lv.state), (Kind::Qwen3, "described layers", None, 0), "{l:?}");
        let low = &lv.layers.as_ref().unwrap().low;
        assert_eq!((lv.bf16, low.layers.len(), low.rings.len()), (read, 12, 12), "{l:?}");
        assert!(low.rings.iter().all(|r| r.window == 0 && r.token_bytes() == 2 * 10 * 128 * 2), "{l:?}");
        // (a token's keys and values: bf16 either way, no ring of 12-bit pages)
        assert_eq!([lv.per[0], lv.per[1]], [12 * 2 * 10 * 128 * 2; 2], "{l:?}");
        weights.push(lv.weights);
    }
    let machines = ["rtx4060-laptop", "rtx4080s", "rtx4090", "l4", "h100"];
    let fits: Vec<(String, usize, u64)> = machines
        .iter()
        .map(|machine| {
            let dir = model_dir("described", name, &text);
            let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap_or_else(|e| panic!("{machine}: {e:?}"));
            let lp = p.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{machine}: no plan"));
            assert_eq!((lp.kind, lp.family, lp.users), (Kind::Qwen3, "described layers", 1), "{machine}");
            (lp.level.to_string(), lp.context, lp.weights)
        })
        .collect();
    let penguin = 3_962_497_536;
    assert_eq!((table.total_bytes(), read, weights), (6_672_212_480, 5_869_468_160, vec![penguin, 2_396_580_278, 2_029_855_158, 1_663_130_038]));
    let most = |m: &str| if m == "rtx4060-laptop" { 31_249 } else { 32_768 };
    assert_eq!(fits, machines.iter().map(|m| ("penguin".to_string(), most(m), penguin)).collect::<Vec<_>>());
}

/// Unlimited OCR's second release, by its recorded header: a family of described layers sized as its text model from its description (the
/// encoders, the projector and the two vectors are read for each image, and with the earlier indexer's tensors held at no level); no state; a token's keys and values 12 layers of
/// 10 heads of 128 in bf16 and, a layer, its router's key in fp32 and its share of a block's summary (128 fp32 over the block's last 16 positions:
/// 5,664 bytes a layer, 67,968 in all), every ring the whole context's, and no 12-bit pages (its attention reads a mask a row and a bias a block,
/// on the warp kernels); 6.69 GB of files of which 5.88 GB are its text model, its weights at penguin, kestrel, linnet and wren 3.97, 2.40, 2.04
/// and 1.67 GB; `fit` plans it at penguin on every preset GPU, over 32,768 positions, 28,132 on the 8 GB laptop card.
#[test]
fn unlimited_ocr_2_is_sized_with_its_dash_router() {
    use crate::weights::Layout;
    let name = "Unlimited-OCR-2";
    let (text, table) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    let d = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
    // (the text model's, which a level sizes; the encoders' and the projector's are read for each image and held on no GPU)
    let names = d.names();
    let seen = |n: &str| UNLIMITED_TOWERS.iter().any(|t| n.starts_with(t));
    let of = |tower: bool| -> u64 { table.rows.iter().filter(|r| names.contains(&r.name) && seen(&r.name) == tower).map(|r| r.bytes).sum() };
    let read = of(false);
    assert_eq!(of(true), 801_540_096);
    let mut weights = Vec::new();
    for l in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4] {
        let lv = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
        assert_eq!((lv.kind, lv.row.name, lv.draft, lv.state), (Kind::Qwen3, "described layers", None, 0), "{l:?}");
        let low = &lv.layers.as_ref().unwrap().low;
        assert_eq!((lv.bf16, low.layers.len(), low.rings.len()), (read, 12, 36), "{l:?}");
        assert!(low.rings.iter().all(|r| r.window == 0), "{l:?}");
        assert_eq!(low.rings.iter().take(3).map(|r| r.token_bytes()).collect::<Vec<_>>(), [2 * 10 * 128 * 2, 4 * 128, 4 * 128 / 16], "{l:?}");
        // (a token's keys and values and its router's: bf16 and fp32 either way, no ring of 12-bit pages)
        assert_eq!([lv.per[0], lv.per[1]], [12 * (2 * 10 * 128 * 2 + 4 * 128 + 4 * 128 / 16); 2], "{l:?}");
        weights.push(lv.weights);
    }
    let machines = ["rtx4060-laptop", "rtx4080s", "rtx4090", "l4", "h100"];
    let fits: Vec<(String, usize, u64)> = machines
        .iter()
        .map(|machine| {
            let dir = model_dir("described-dash", name, &text);
            table.write(&dir.join(crate::sizes::GGUF_TENSORS));
            let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap_or_else(|e| panic!("{machine}: {e:?}"));
            let _ = std::fs::remove_dir_all(dir.parent().unwrap());
            let lp = p.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{machine}: no plan"));
            assert_eq!((lp.kind, lp.family, lp.users), (Kind::Qwen3, "described layers", 1), "{machine}");
            (lp.level.to_string(), lp.context, lp.weights)
        })
        .collect();
    let penguin = 3_970_371_072;
    assert_eq!((table.total_bytes(), read, weights), (6_687_958_536, 5_877_341_696, vec![penguin, 2_404_453_814, 2_037_728_694, 1_671_003_574]));
    // (an 8 GB card holds 28,132 positions of it beside the weights and the room an image's crops take; the others the planner's 32,768)
    let most = |m: &str| if m == "rtx4060-laptop" { 28_132 } else { 32_768 };
    assert_eq!(fits, machines.iter().map(|m| ("penguin".to_string(), most(m), penguin)).collect::<Vec<_>>());
}

/// Hy4's first release, by its recorded header: `fit` plans it within the positions where its indexers keep every key (2,048: its epsilon is not
/// the other reader's) and says so in a note, in the words of the readers' two epsilons; a longer context is refused.
#[test]
fn hy4s_first_release_is_held_to_the_positions_its_indexers_keep_every_key_within() {
    let name = "Hy4-preview";
    let (text, header) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Hunyuan);
    let dir = model_dir("released-hy4-preview", name, &text);
    header.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "h100"])).unwrap().plan;
    let note = "runs up to 2048 tokens of context in this release: its indexers keep every key that far";
    assert!(plan.notes.iter().any(|n| n.contains(note) && n.contains("two epsilons")), "{:?}", plan.notes);
    assert!(planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "h100", "--context", "4096"])).is_err());
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// Step5 as released, by its recorded header: its model type is the described layers' row's, and its routed experts (stacks in FP8 with an fp32
/// scale a block of each expert's matrix) are held as released at penguin alone: `run` refuses each block level in those words, and `fit` the
/// three on every preset GPU; penguin is sized with those stacks as stored (their FP8 bytes at the FP8 format's share and their scales, not
/// bf16 matrices), 554.3 GB of weights, its context the model's own (1,048,576: its sparse layers run at any length, their indexer over closed
/// regions on the executor), and no preset GPU holds it (`fit` says what it takes). The same config with no quantization (the model in bf16,
/// which is what the small case is) is sized at the same context, and one past it is refused in the words of any context past a model's.
#[test]
fn step5_is_sized_at_its_own_context_with_its_stacks_as_stored() {
    use crate::weights::Layout;
    let words = crate::dynamic::lower::STACKED_F8_BLOCKS_PENGUIN_ONLY;
    let name = "Step-5-Preview";
    let (text, header) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    for l in [Layout::Int6, Layout::Int5, Layout::Int4] {
        let e = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, None).map(|_| ()).unwrap_err();
        assert!(e.what.contains(words), "{l:?}: {}", e.what);
    }
    let lv = sizing::level_of(&args(&["run", "m"]), "m", name, Layout::Tiered, &mc(&text), None, None, None).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(lv.max_pos, 1 << 20);
    // (its 85 layers of FP8 stacks as stored: 352 experts of 3 x 1536 x 4096 bytes at the FP8 format's share and their scales, 508.4 GB of the
    // 554.3; sized as bf16 matrices at penguin they were 762.4 GB of 808.3)
    let packs =
        crate::pack::described(&crate::runtime::describe::describe_config(&mc(&text)).unwrap(), &sizing::lowered(name, &mc(&text), 4104).unwrap()).unwrap().0;
    let stacks = sizing::stored_f8_stacks(&crate::runtime::describe::describe_config(&mc(&text)).unwrap(), &packs);
    let share = |bytes: u64| bytes * crate::dynamic::split::CODED_PCT / 100;
    let each = share(2 * 1536 * 4096) + 2 * 12 * 32 * 4 + share(4096 * 1536) + 32 * 12 * 4;
    assert_eq!((stacks.len(), stacks.values().sum::<u64>()), (85 * 352 * 2, 85 * 352 * each));
    assert_eq!(lv.weights, 554_337_921_874);
    let dir = model_dir("released-step5", name, &text);
    header.write(&dir.join(crate::sizes::GGUF_TENSORS));
    for machine in ["rtx4060-laptop", "rtx4080s", "rtx4090", "l4", "h100"] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        assert!(plan.chosen.as_ref().and_then(|c| c.load.as_ref()).is_none(), "{machine}: {plan:?}");
        let why = |level: &str| plan.options.iter().find(|o| o.level == level).and_then(|o| o.why.clone()).unwrap_or_default();
        assert!(why("penguin").contains("at the penguin level takes about 519.9 GiB of GPU memory at 4096 tokens"), "{machine}: {}", why("penguin"));
        assert!(["kestrel", "linnet", "wren"].iter().all(|l| why(l).contains(words)), "{machine}: {plan:?}");
        assert!(!plan.notes.iter().any(|n| n.contains("tokens of context in this release")), "{machine}: {:?}", plan.notes);
    }
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    // (in bf16: sized, its context the model's)
    let mut cfg: serde_json::Value = serde_json::from_str(&text).unwrap();
    cfg.as_object_mut().unwrap().remove("quantization_config");
    let bf16 = cfg.to_string();
    let lv = sizing::level_of(&args(&["run", "m"]), "m", name, Layout::Tiered, &mc(&bf16), None, None, None).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(lv.max_pos, 1 << 20);
    assert!(sizing::level_of(&args(&["run", "m"]), "m", name, Layout::Tiered, &mc(&bf16), None, None, Some(8192)).is_ok());
    let dir = model_dir("bf16-step5", name, &bf16);
    let e = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "h100", "--context", "1048577"])).map(|_| ()).unwrap_err();
    assert!(e.what.contains("takes at most 1048576 tokens of context here, and 1048577 were asked for"), "{}", e.what);
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// Alpamayo 2 as released, by its recorded headers, is a family of described layers sized as the text model of its vision-language model, its vision tower
/// and its action expert held at no level. Edge: 5.30 GB of files (0.40 GB of them the action expert), 3.93 GB of bf16 in its text model; its weights at
/// penguin, kestrel, linnet and wren 2.65, 1.60, 1.36 and 1.11 GB, no state, a token's keys and values 28 layers of 8 heads of 128 (114,688 bytes in bf16,
/// 87,780 in the 12-bit pages); `fit` plans it at penguin over 32,768 tokens on the 16 and 24 GB cards, an L4 and an H100, over 25,971 on a laptop's RTX
/// 4060 (its tower's working memory held beside them). Super: 71.6 GB of files (4.83 GB the action expert), 65.6 GB of bf16; penguin over 32,768 tokens on an H100, wren on an RTX 4090 (over 13,773
/// tokens) and an L4 (9,677); an RTX 4080 SUPER and a laptop's RTX 4060 hold no level of it whole (wren takes about 20.3 GiB), and run it at wren with
/// its last layers' matrices in the computer's memory (#636).
#[test]
fn alpamayo2_is_planned_as_its_text_model() {
    use crate::weights::Layout;
    let sized = |name: &str| -> (String, u64, u64, u64) {
        let (text, table) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let d = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
        let names = d.names();
        // (the text model's; the tower's are read beside, and sized apart)
        let of = |tower: bool| -> u64 {
            let seen = |n: &str| n.contains(".visual.") || n.contains(".projector.");
            table.rows.iter().filter(|r| names.contains(&r.name) && seen(&r.name) == tower).map(|r| r.bytes).sum()
        };
        let read = of(false);
        assert_eq!(of(true), if name == "Alpamayo2-Edge" { 978_685_408 } else { 1_190_533_600 }, "{name}: the tower");
        let expert: u64 = table.rows.iter().filter(|r| r.name.starts_with("expert.")).map(|r| r.bytes).sum();
        (text, table.total_bytes(), read, expert)
    };
    let fit = |name: &str, text: &str, machine: &str| -> Result<(&'static str, usize, u64), String> {
        let dir = model_dir("described", name, text);
        let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap_or_else(|e| panic!("{name} {machine}: {e:?}"));
        match p.plan.chosen.and_then(|c| c.load) {
            Some(lp) => {
                assert_eq!((lp.kind, lp.family, lp.users), (Kind::Qwen3, "described layers", 1), "{name} {machine}");
                Ok((lp.level, lp.context, lp.weights))
            }
            None => Err(p.plan.options.last().and_then(|o| o.why.clone()).unwrap_or_default()),
        }
    };
    let (text, files, read, expert) = sized("Alpamayo2-Edge");
    assert_eq!((files, read, expert), (5_302_326_756, 3_926_102_016, 397_539_332));
    let by_level: Vec<(u64, u64, u64, [u64; 2], usize)> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
        .into_iter()
        .map(|l| {
            let lv = sizing::level_of(&args(&["run", "m"]), "m", "Alpamayo2-Edge", l, &mc(&text), None, None, Some(LOSSY_CTX))
                .unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.draft, lv.experts.is_none()), (Kind::Qwen3, "described layers", None, true));
            (lv.weights, lv.bf16, lv.state, [lv.per[0], lv.per[1]], lv.layers.as_ref().unwrap().low.layers.len())
        })
        .collect();
    let per = [28 * 2 * 8 * 128 * 2, 87_780];
    assert_eq!(
        by_level,
        [(2_650_194_660, read, 0, per, 28), (1_602_478_496, read, 0, per, 28), (1_357_111_712, read, 0, per, 28), (1_111_744_928, read, 0, per, 28)]
    );
    for (machine, context) in [("rtx4080s", 32_768), ("rtx4090", 32_768), ("l4", 32_768), ("h100", 32_768), ("rtx4060-laptop", 25_971)] {
        assert_eq!(fit("Alpamayo2-Edge", &text, machine), Ok(("penguin", context, 2_650_194_660)), "{machine}");
    }
    let (text, files, read, expert) = sized("Alpamayo2-Super");
    assert_eq!((files, read, expert), (71_627_868_644, 65_602_889_728, 4_834_445_316));
    let got: Vec<_> = ["h100", "rtx4090", "l4", "rtx4080s", "rtx4060-laptop"].iter().map(|m| fit("Alpamayo2-Super", &text, m)).collect();
    assert_eq!(got[..3], [Ok(("penguin", 32_768, 44_282_390_528)), Ok(("wren", 13_773, 18_574_788_582)), Ok(("wren", 9_677, 18_574_788_582))]);
    assert!(got[3..].iter().all(|r| matches!(r, Ok(("wren", _, 18_574_788_582)))), "{got:?}");
    let dir = model_dir("described", "Alpamayo2-Super", &text);
    let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"])).unwrap().plan;
    assert!(p.chosen.as_ref().is_some_and(|c| matches!(c.placement, Some(Placement::DenseInRam { .. }))), "{:?}", p.chosen);
    let wren = p.options.iter().find(|o| o.level == "wren").and_then(|o| o.load.as_ref()).expect("wren loads");
    assert!(wren.weights_on_gpu() < wren.weights && wren.gpu_total() <= wren.free, "{wren:?}");
}

#[test]
fn cosmos3_edge_is_planned_from_its_description_not_its_files() {
    use crate::weights::Layout;
    let (text, table) = recorded_release("Cosmos3-Edge");
    assert_eq!(crate::support::family(&text, "Cosmos3-Edge").unwrap(), crate::support::Family::Layers);
    let d = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
    let names = d.names();
    // (the text model's and, read beside it, the tower's)
    let of = |tower: bool| -> u64 {
        let seen = |n: &str| n.starts_with("model.visual.") || n.starts_with("model.projector.");
        table.rows.iter().filter(|r| names.contains(&r.name) && seen(&r.name) == tower).map(|r| r.bytes).sum()
    };
    let (read, tower) = (of(false), of(true));
    assert_eq!((table.total_bytes(), read, tower), (7_717_999_456, 3_892_547_584, 978_685_408));
    let by_level: Vec<(u64, u64, u64, [u64; 2])> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
        .into_iter()
        .map(|l| {
            let lv = sizing::level_of(&args(&["run", "m"]), "m", "Cosmos3-Edge", l, &mc(&text), None, None, Some(LOSSY_CTX))
                .unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
            assert_eq!(
                (lv.kind, lv.row.name, lv.draft, lv.experts.is_none(), lv.layers.as_ref().unwrap().low.layers.len()),
                (Kind::Qwen3, "described layers", None, true, 28)
            );
            (lv.weights, lv.bf16, lv.state, [lv.per[0], lv.per[1]])
        })
        .collect();
    let per = [28 * 2 * 8 * 128 * 2, 87_780];
    assert_eq!(by_level, [(2_627_545_418, read, 0, per), (1_588_784_092, read, 0, per), (1_345_514_460, read, 0, per), (1_102_244_828, read, 0, per)]);
    let dir = model_dir("described", "Cosmos3-Edge", &text);
    for (machine, context) in [("rtx4080s", 32_768), ("rtx4090", 32_768), ("l4", 32_768), ("h100", 32_768), ("rtx4060-laptop", 26_169)] {
        let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap_or_else(|e| panic!("{machine}: {e:?}"));
        let lp = p.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{machine}: no plan"));
        assert_eq!(
            (lp.level, lp.kind, lp.family, lp.users, lp.context, lp.weights, lp.bf16, lp.kv),
            ("penguin", Kind::Qwen3, "described layers", 1, context, 2_627_545_418, read, context as u64 * 114_688),
            "{machine}"
        );
    }
}

#[test]
fn a_described_family_is_sized_from_its_description() {
    use crate::weights::Layout;
    let level = |name: &str, layout: Layout| {
        let (text, _) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers, "{name}");
        sizing::level_of(&args(&["run", "m"]), "m", name, layout, &mc(&text), None, None, Some(LOSSY_CTX))
    };
    for (name, layers, moe, state) in [
        ("Domyn-Edge-Base", 36, false, 0),
        ("granite-swash-2b", 24, false, 0),
        ("Mellum2.1-12B-A2.5B-Instruct", 28, true, 0),
        ("Aion-1.0-Instruct-2.3B", 28, false, 0),
        ("LFM3-1.7B", 24, false, 13 * 2048 * 6 * 4),
        ("LFM3-VL-2B", 24, false, 13 * 2048 * 6 * 4),
    ] {
        // (a mixture of experts too: the dense engine holds its experts lossless at penguin, and at the block levels in their layout)
        let levels: &[Layout] = &[Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4];
        let by_level: Vec<u64> = levels
            .iter()
            .map(|&l| {
                let lv = level(name, l).unwrap_or_else(|e| panic!("{name} at {l:?}: {e:?}"));
                assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft), (Kind::Qwen3, "described layers", state, None), "{name}");
                assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), layers, "{name}");
                assert_eq!(lv.experts.is_some(), moe, "{name}");
                if let Some(e) = &lv.experts {
                    let c = e.as_ref().unwrap_or_else(|m| panic!("{name}: its experts at {l:?}: {m}"));
                    assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (64, 8, 28), "{name}");
                }
                assert!(lv.weights < lv.bf16, "{name} at {l:?}: {} of bf16 {}", lv.weights, lv.bf16);
                lv.weights
            })
            .collect();
        assert!(by_level.windows(2).all(|w| w[0] > w[1]) && *by_level.last().unwrap() > 0, "{name}: {by_level:?}");
    }
    // (MiMo as released, by its recorded header: its fused matrices FP8 with a grid of scales a shard and its experts 4-bit codes, which the loader
    // dequantises to bf16 and packs at the level. Sized as the bf16 model the description's shapes make, 617.6 GB of it, at each level's bits: more
    // at every level than the 172.9 GB the release's files hold, wren's 4.5 bits a weight included)
    let (_, header) = recorded_release("MiMo-V2.6-Flash-RL");
    let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
    let mut before = u64::MAX;
    for l in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4] {
        let lv = level("MiMo-V2.6-Flash-RL", l).unwrap_or_else(|e| panic!("MiMo as released at {l:?}: {e:?}"));
        assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 617_557_585_792), "{l:?}");
        assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 48, "{l:?}");
        let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts at {l:?}: {m}"));
        assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (256, 8, 47), "{l:?}");
        assert!(released < lv.weights && lv.weights < before.min(lv.bf16), "{l:?}: {} after {before}, of bf16 {} and {released} released", lv.weights, lv.bf16);
        before = lv.weights;
    }
    assert_eq!((released, before), (172_923_364_096, 174_917_248_679));
    // (Mellum's experts at penguin: 64 of them in each of 28 layers, a place the two matrices' bf16 bytes at the penguin share)
    let lv = level("Mellum2.1-12B-A2.5B-Instruct", Layout::Tiered).unwrap();
    let cache = lv.experts.as_ref().unwrap().as_ref().unwrap();
    assert_eq!(cache.place, 2 * (2 * 896 * 2304 + 2304 * 896) as u64 * crate::dynamic::split::TIERED_PCT / 100);
    assert!(cache.all == 28 * 64 * cache.place && cache.all < lv.weights, "{} of {}", cache.all, lv.weights);
    let lv = level("Domyn-Edge-Base", Layout::Tiered).unwrap();
    let low = &lv.layers.as_ref().unwrap().low;
    let rings: Vec<(usize, usize, usize)> = low.rings.iter().map(|r| (r.d, r.nk, r.window)).collect();
    assert_eq!(rings.iter().filter(|r| **r == (256, 8, 0)).count(), 12, "{rings:?}");
    assert_eq!(rings.iter().filter(|r| **r == (64, 8, 1025)).count(), 24, "{rings:?}");
    // (a window's ring is a sequence's fixed cost, the whole-context layers' a token's: both counted)
    assert!(lv.rings[0] > 0 && lv.per[0] == 12 * 2 * 8 * 256 * 2, "{:?} {:?}", lv.rings, lv.per);
    let dense: serde_json::Value = serde_json::from_str(&fixture("dense_tiny_manifest.json")).unwrap();
    assert_eq!(crate::support::family(dense["config"].as_str().unwrap(), "q").unwrap(), crate::support::Family::Qwen3);
    // (and `fit` plans them as it plans every family: on an RTX 4080 SUPER, Domyn Edge and Granite Swash lossless, Mellum 2 at kestrel, the level `run` loads)
    for (name, want) in [
        ("Domyn-Edge-Base", "penguin"),
        ("granite-swash-2b", "penguin"),
        ("Mellum2.1-12B-A2.5B-Instruct", "kestrel"),
        ("Aion-1.0-Instruct-2.3B", "penguin"),
        ("LFM3-1.7B", "penguin"),
        ("LFM3-VL-2B", "penguin"),
    ] {
        let (text, _) = recorded_release(name);
        let dir = model_dir("described", name, &text);
        let words = ["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"];
        let p =
            planned(&args(&words)).unwrap_or_else(|e| panic!("{name}: {e:?}")).plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{name}: no plan"));
        assert_eq!((p.level, p.kind), (want, Kind::Qwen3), "{name}: {p:?}");
    }
    // (MiMo's layout in bf16, its small model's config: sized at every level, each fused q-k-v matrix counted once, as stored; bf16's bytes are its
    // tensors', the three layers' choice biases held in fp32; its experts placed)
    let manifest: serde_json::Value = serde_json::from_str(&fixture("mimo_tiny_manifest.json")).unwrap();
    let text = manifest["config"].as_str().unwrap();
    let values = |t: &serde_json::Value| t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).product::<u64>();
    let all: u64 = manifest["tensors"].as_array().unwrap().iter().map(|t| values(t) * 2).sum();
    let mut before = u64::MAX;
    for l in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4] {
        let lv = sizing::level_of(&args(&["run", "m"]), "m", "mimo", l, &mc(text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
        assert_eq!((lv.kind, lv.row.name, lv.state, lv.bf16), (Kind::Qwen3, "described layers", 0, all + 3 * 8 * 2), "{l:?}");
        let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts at {l:?}: {m}"));
        assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (8, 2, 3), "{l:?}");
        assert!(lv.weights < before && lv.weights < lv.bf16, "{l:?}: {} after {before}, of bf16 {}", lv.weights, lv.bf16);
        before = lv.weights;
    }
    // (MiMo as released: `fit` plans it where a level's weights have room, its experts in the computer's memory with places on the GPU. On an A100 of
    // 80 GB with 200 GB of memory, linnet (kestrel's experts are 235 GiB). On a machine of eight H100s, penguin cut into eight stages with every expert
    // on the GPUs (#194; before, on one of them with its experts in the computer's memory). Penguin, 391 GiB with every expert on the GPU, fits no GPU
    // whole; an RTX 4080 SUPER and an RTX 4090 hold no level)
    let (text, _) = recorded_release("MiMo-V2.6-Flash-RL");
    let dir = model_dir("described", "MiMo-V2.6-Flash-RL", &text);
    // (an A100 with 200 GiB of memory free held its linnet's experts there with 6 GiB kept; with the server's own counted and a tenth of the
    // machine's memory kept for the system, wren's)
    for (machine, want) in [("a100-80g", Some("wren")), ("8xh100", Some("penguin")), ("rtx4080s", None), ("rtx4090", None)] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        // (penguin, the three block levels and its experts' hummingbird, #429, which the planner takes where it is named alone)
        assert_eq!(plan.options.len(), 5, "{machine}: {plan:?}");
        let chosen = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
        assert_eq!(chosen.map(|p| p.level), want, "{machine}: {chosen:?}");
        if let Some(p) = chosen.filter(|_| machine == "8xh100") {
            let sp = p.spread.as_ref().unwrap_or_else(|| panic!("{machine}: not in stages: {p:?}"));
            assert!(p.experts.is_none() && sp.host_bytes == 0 && sp.devices.len() == 8, "{machine}: {p:?}");
        } else if let Some(p) = chosen {
            let x = p.experts.as_ref().unwrap_or_else(|| panic!("{machine}: its experts on the GPU: {p:?}"));
            assert!(
                p.kind == Kind::Qwen3 && p.spread.is_none() && (x.layers, x.experts) == (47, 256) && x.slots >= 16 && x.ram > 150 << 30,
                "{machine}: {p:?}"
            );
        }
        let penguin = plan.options.iter().find(|o| o.level == "penguin").unwrap();
        assert!(
            want == Some("penguin") || penguin.load.is_none() && penguin.why.as_deref().is_some_and(|w| w.contains("takes about 390.9 GiB of GPU memory")),
            "{penguin:?}"
        );
        assert!(plan.options.iter().all(|o| o.why.as_deref().is_none_or(|w| !w.contains("stored"))), "{machine}: {plan:?}");
    }
    // (MiniMax M3 as released, by its recorded header: its products FP8 with a byte's scale a run of 32, its routed experts NVFP4 and its routers
    // fp32, which the loader dequantises to bf16 (the routers rounded to it) and packs at the level. Sized as the bf16 model its description makes,
    // 852.4 GB of it, at each level's bits: penguin 575.5 GB, kestrel 348.2, linnet 295.0, wren 241.7, where the release's files hold 250.1 GB (its
    // experts NVFP4, 4.5 bits a weight, its products FP8). 57 of its 60 layers' feed-forwards are 128 experts, 4 a token)
    let (_, header) = recorded_release("MiniMax-M3.1-Flash");
    let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
    let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
        .into_iter()
        .map(|l| {
            let lv = level("MiniMax-M3.1-Flash", l).unwrap_or_else(|e| panic!("MiniMax as released at {l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 852_372_754_944), "{l:?}");
            assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 60, "{l:?}");
            let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts at {l:?}: {m}"));
            assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (128, 4, 57), "{l:?}");
            lv.weights
        })
        .collect();
    assert_eq!((released, sizes), (250_103_411_200, vec![575_534_603_442, 348_207_897_317, 294_969_793_253, 241_731_689_189]));
    // (and `fit` plans it where a level's weights have room with its experts in the computer's memory: on a machine of H100s with 1,800 GiB of it,
    // penguin cut into eight stages with every expert on the GPUs (#194; before, on one H100 (#648), its 57 layers of experts in the computer's memory
    // (554.0 GiB) with 12 places a layer on the GPU). An A100 or an H100 of 80 GB with 200 GiB of memory holds no level: wren's experts alone are 222.4 GiB; nor do
    // an RTX 4080 SUPER and an RTX 4090. Penguin with every expert on the GPU fits none)
    let (text, _) = recorded_release("MiniMax-M3.1-Flash");
    let dir = model_dir("described", "MiniMax-M3.1-Flash", &text);
    for (machine, want) in [("8xh100", Some("penguin")), ("a100-80g", None), ("h100", None), ("rtx4090", None), ("rtx4080s", None)] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        // (penguin, the three block levels and its experts' hummingbird, #429, which the planner takes where it is named alone)
        assert_eq!(plan.options.len(), 5, "{machine}: {plan:?}");
        let chosen = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
        assert_eq!(chosen.map(|p| p.level), want, "{machine}: {chosen:?}");
        if let Some(p) = chosen {
            assert!(p.kind == Kind::Qwen3 && p.experts.is_none(), "{machine}: {p:?}");
            assert!(p.spread.as_ref().is_some_and(|sp| sp.host_bytes == 0 && sp.devices.len() == 8), "{machine}: {p:?}");
        }
        let penguin = plan.options.iter().find(|o| o.level == "penguin").unwrap();
        assert!(
            want == Some("penguin") || penguin.load.is_none() && penguin.why.as_deref().is_some_and(|w| w.contains("takes about 539.3 GiB of GPU memory")),
            "{penguin:?}"
        );
        assert!(plan.options.iter().all(|o| o.why.as_deref().is_none_or(|w| !w.contains("stored") && !w.contains("F32"))), "{machine}: {plan:?}");
    }
    // (and Mellum lossless where the GPU holds it whole: an A100 of 80 GB, every expert on it, none in the computer's memory)
    let (text, _) = recorded_release("Mellum2.1-12B-A2.5B-Instruct");
    let dir = model_dir("described", "Mellum2.1-12B-A2.5B-Instruct", &text);
    let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "a100-80g"])).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan on an A100");
    assert!(p.level == "penguin" && p.kind == Kind::Qwen3 && p.experts.is_none(), "{p:?}");
    // (#648: and lossless where its GPU does not hold every expert: on an RTX 4080 SUPER penguin keeps its experts in the computer's memory, each the
    // place's bytes the planner gives it on the GPU (`MoeShape::place`), with places of them on the GPU, the misses copied in as they are read: the
    // ladder's step to it is asked about first and its speed not said until it has run here. With no level named, kestrel, whole on the GPU, is the
    // planner's choice, as before)
    let f = planned(&args(&["fit", &format!("{}:penguin", dir.to_str().unwrap()), "--machine", "rtx4080s"])).unwrap();
    let o = f.plan.chosen.as_ref().expect("penguin on an RTX 4080 SUPER");
    let p = o.load.as_ref().expect("its plan");
    let x = p.experts.expect("its experts in the computer's memory");
    assert!(p.level == "penguin" && p.kind == Kind::Qwen3 && p.spread.is_none() && p.layout == Layout::Tiered, "{p:?}");
    assert!((x.layers, x.experts, x.expert_bytes, x.host_bytes()) == (28, 64, cache.place, cache.all) && x.copied, "{x:?}");
    assert!(x.slots >= 16 && x.slots < 64 && x.ram == x.host_bytes() && p.gpu_total() <= p.free, "{p:?}");
    assert!(matches!(o.placement, Some(Placement::ExpertsInRam { copied: true, .. })) && o.unmodelled == Some(COPIED_UNMODELLED), "{o:?}");
    let steps = &f.ladder.as_ref().expect("its ladder").steps;
    assert!(steps.iter().any(|s| s.kind == StepKind::ExpertsInRam && s.confirm && s.unpriced), "{steps:?}");
    let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"])).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan");
    assert!(p.level == "kestrel" && p.experts.is_none(), "{p:?}");
}

/// Muse Glimmer as released (#549), by its recorded header: a family of the described layers, sized from its description at each level (its text model's
/// 55.7 GB of bf16; the release's files hold 59.6 GB, its vision tower among them, which the description leaves): penguin 38.5 GB, kestrel 24.4, linnet
/// 21.1, wren 17.8, its 52 layers on the dense engine, no experts, a ring a layer (its 13 layers over the whole context a token's 13,312 bytes, its 39
/// windowed ones a sequence's). `fit` plans it where a level's weights have room: on an A100 of 80 GB lossless, on an RTX 4090 at linnet; an RTX 4080 SUPER
/// holds no level whole (wren takes about 18.8 GiB at 4,096 tokens), and runs it at wren with its last layers' matrices in the computer's memory (#636).
#[test]
fn muse_glimmer_is_sized_and_planned_from_its_release() {
    use crate::weights::Layout;
    let name = "Muse-Glimmer-30B";
    let (text, header) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
    let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
        .into_iter()
        .map(|l| {
            let lv = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 55_709_561_856), "{l:?}");
            assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 52, "{l:?}");
            assert!(lv.experts.is_none() && lv.per[0] == 13 * 2 * 2 * 128 * 2 && lv.rings[0] > 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
            lv.weights
        })
        .collect();
    assert_eq!((released, sizes), (59_553_253_376, vec![38_526_346_912, 24_416_284_052, 21_111_819_668, 17_807_355_284]));
    let dir = model_dir("described", name, &text);
    for (machine, want) in [("a100-80g", Some("penguin")), ("rtx4090", Some("linnet")), ("rtx4080s", Some("wren"))] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        // (penguin, the three block levels and a dense model's hummingbird, #636)
        assert_eq!(plan.options.len(), 5, "{machine}: {plan:?}");
        let chosen = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
        assert_eq!(chosen.map(|p| (p.level, p.kind, p.experts.is_none())), want.map(|l| (l, Kind::Qwen3, true)), "{machine}: {chosen:?}");
    }
    let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"])).unwrap().plan;
    let wren = plan.options.iter().find(|o| o.level == "wren").unwrap();
    assert!(wren.why.is_none() && matches!(wren.placement, Some(Placement::DenseInRam { .. })), "{wren:?}");
    let lp = wren.load.as_ref().unwrap();
    assert!(lp.weights == 17_807_355_284 && lp.weights_on_gpu() < lp.weights && lp.gpu_total() <= lp.free, "{lp:?}");
}

/// Flint as released (#549), by its recorded header: a family of the described layers, sized from its description at each level (its 79.6 GB of bf16,
/// the release's files): penguin 53.7 GB, kestrel 32.5, linnet 27.5, wren 22.6, its 49 layers on the dense engine, 47 of them 256 experts of which a
/// token takes 6, a ring a layer (its 14 layers over the whole context a token's 28,672 bytes, its 35 windowed ones a sequence's). `fit` plans it where a
/// level's weights have room: on an A100 of 80 GB lossless with every expert on the GPU; on an RTX 4090 and an RTX 4080 SUPER at kestrel, its experts in
/// the computer's memory with places of them on the GPU.
#[test]
fn flint_is_sized_and_planned_from_its_release() {
    use crate::weights::Layout;
    let name = "flint";
    let (text, header) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
    let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
        .into_iter()
        .map(|l| {
            let lv = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, released), "{l:?}");
            assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 49, "{l:?}");
            let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts at {l:?}: {m}"));
            assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (256, 6, 47), "{l:?}");
            assert!(lv.per[0] == 14 * 2 * 4 * 128 * 2 && lv.rings[0] > 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
            lv.weights
        })
        .collect();
    assert_eq!((released, sizes), (79_570_574_912, vec![53_726_286_331, 32_504_161_148, 27_534_107_516, 22_564_053_884]));
    let dir = model_dir("described", name, &text);
    for (machine, want, in_ram) in [("a100-80g", "penguin", false), ("rtx4090", "kestrel", true), ("rtx4080s", "kestrel", true)] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        // (penguin, the three block levels and its experts' hummingbird, #429, which the planner takes where it is named alone)
        assert_eq!(plan.options.len(), 5, "{machine}: {plan:?}");
        let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref()).unwrap_or_else(|| panic!("{machine}: no plan: {plan:?}"));
        assert_eq!((p.level, p.kind, p.spread.is_none(), p.experts.is_some()), (want, Kind::Qwen3, true, in_ram), "{machine}: {p:?}");
        if let Some(x) = &p.experts {
            assert_eq!((x.layers, x.experts), (47, 256), "{machine}: {p:?}");
        }
    }
}

/// Granite Swash with experts as released (#632), granite-swash-3b-a600m by its recorded header: a family of the described layers, sized from its
/// description at penguin, 4.1 GB of the release's 6.0 GB of bf16: its 28 layers on the dense engine, each 48 experts of which a token
/// takes 4 beside a shared MLP whose gate and up are one stored matrix, counted once; a ring a layer (its 8 layers over the whole context a token's 4 x 64
/// keys and values, its 20 windowed ones a sequence's). Its lossy levels are saves of its experts a pack an expert, each expert's rows cut from the
/// stacks: kestrel 2.5 GB, linnet 2.1, wren 1.7. `fit` plans every level on every preset GPU, lossless chosen, every expert on it.
#[test]
fn granite_swash_moe_is_sized_and_planned_from_its_release() {
    use crate::weights::Layout;
    let name = "granite-swash-3b-a600m";
    let (text, header) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
    let lv = sizing::level_of(&args(&["run", "m"]), "m", name, Layout::Tiered, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16, lv.weights), (Kind::Qwen3, "described layers", 0, None, released, 4_078_681_696));
    assert_eq!((released, lv.layers.as_ref().unwrap().low.layers.len(), lv.per[0]), (6_040_764_000, 28, 8 * 2 * 4 * 64 * 2));
    let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts: {m}"));
    assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (48, 4, 28));
    // (its lossy levels: saves of its experts a pack an expert, each expert's rows cut from the stacks)
    let lossy: Vec<u64> = [Layout::Int6, Layout::Int5, Layout::Int4]
        .iter()
        .map(|&l| {
            sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}")).weights
        })
        .collect();
    assert_eq!(lossy, [2_467_509_173, 2_090_185_653, 1_712_862_133], "kestrel, linnet and wren");
    let dir = model_dir("described", name, &text);
    for machine in ["rtx4080s", "rtx4090", "l4", "h100"] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref()).unwrap_or_else(|| panic!("{machine}: no plan: {plan:?}"));
        assert_eq!((p.level, p.kind, p.experts.is_none()), ("penguin", Kind::Qwen3, true), "{machine}: {p:?}");
        let levels: Vec<(&str, bool)> = plan.options.iter().map(|o| (o.level, o.load.is_some())).collect();
        // (and its experts' hummingbird, #429, which the planner takes where it is named alone)
        assert_eq!(levels, [("penguin", true), ("kestrel", true), ("linnet", true), ("wren", true), ("hummingbird", true)], "{machine}: {plan:?}");
    }
}

/// Ergo as released, Ergo-bf16 by its recorded header: a family of the described layers, sized from its description at penguin, 1,492.9 GB of the
/// release's 2,211.4 GB of bf16 (its files 2,215.7 GB, the embedding fp32): its 64 layers on the dense engine, 63 of them 256 experts of which a token
/// takes 8, beside a shared expert; a ring a layer (its 16 full layers a token's 8 x 128 keys and values, its 48 windowed ones a sequence's). Its lossy
/// levels are saves of its experts a pack an expert, each expert's matrices cut from the stacks as stored and turned: kestrel 903.0 GB, linnet 764.8,
/// wren 626.7. `fit` plans it on no preset machine: its penguin takes 1,393.1 GiB of GPU memory at 4,096 tokens of context, and its row's route is one
/// GPU's (an H100's 79 GiB, a GB10's 112). Its MXFP8 release, its experts FP8 stacked a layer with a byte's scale a run of 32, is sized as the bf16
/// release is at each level (the loader decodes each expert to bf16 as it reads it), and is refused on every machine by its size alone.
#[test]
fn ergo_is_sized_and_refused_from_its_releases() {
    use crate::weights::Layout;
    let name = "Ergo-bf16";
    let (text, header) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
    let lv = sizing::level_of(&args(&["run", "m"]), "m", name, Layout::Tiered, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft), (Kind::Qwen3, "described layers", 0, None));
    assert_eq!((released, lv.bf16, lv.weights), (2_215_668_481_024, 2_211_368_238_080, 1_492_934_287_998));
    assert_eq!((lv.layers.as_ref().unwrap().low.layers.len(), lv.per[0]), (64, 16 * 2 * 8 * 128 * 2));
    let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts: {m}"));
    assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (256, 8, 63));
    // (its lossy levels: saves of its experts a pack an expert, each expert's matrices cut from the stacks as stored, turned)
    let lossy: Vec<u64> = [Layout::Int6, Layout::Int5, Layout::Int4]
        .iter()
        .map(|&l| {
            sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}")).weights
        })
        .collect();
    assert_eq!(lossy, [902_989_494_602, 764_829_120_842, 626_668_747_082], "kestrel, linnet and wren");
    let release = |name: &str| {
        let (text, header) = recorded_release(name);
        let dir = model_dir("released-ergo", name, &text);
        header.write(&dir.join(crate::sizes::GGUF_TENSORS));
        dir
    };
    let dir = release(name);
    // (eight H100s: wren, 584 GiB, cut into eight stages with every expert on the GPUs (#194; before, no plan: its experts do not fit the computer's memory))
    let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "8xh100"])).unwrap().plan;
    let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref()).unwrap_or_else(|| panic!("8xh100: {plan:?}"));
    assert!(p.level == "wren" && p.experts.is_none() && p.spread.as_ref().is_some_and(|sp| sp.host_bytes == 0 && sp.devices.len() == 8), "{p:?}");
    for machine in ["rtx4080s", "rtx4090", "l4", "a100-80g", "h100", "dgx-spark"] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        assert!(plan.chosen.as_ref().and_then(|c| c.load.as_ref()).is_none(), "{machine}: {plan:?}");
        let why = plan.options[0].why.clone().unwrap_or_default();
        assert!(why.contains("at the penguin level takes about 1393.1 GiB of GPU memory"), "{machine}: {why}");
    }
    // (the MXFP8 release: its experts' stacks decoded to bf16 an expert at a time, sized as the bf16 release's are at each level, and planned on no
    // preset machine for its size alone)
    let (fp8_text, _) = recorded_release("Ergo-mxfp8");
    let sized: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
        .iter()
        .map(|&l| {
            sizing::level_of(&args(&["run", "m"]), "m", "Ergo-mxfp8", l, &mc(&fp8_text), None, None, Some(LOSSY_CTX))
                .unwrap_or_else(|e| panic!("{l:?}: {e:?}"))
                .weights
        })
        .collect();
    assert_eq!(sized, [lv.weights, lossy[0], lossy[1], lossy[2]], "the MXFP8 release's levels the bf16 release's");
    // (the MXFP4 release, its header as its intake read it: its experts' codes decoded to bf16 the same way, each level's weights the bf16 release's)
    let h4 = crate::runtime::describe_tests::ergo_mxfp4_header();
    let fp4_text = h4["config"].as_str().unwrap();
    let sized4: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
        .iter()
        .map(|&l| {
            sizing::level_of(&args(&["run", "m"]), "m", "Ergo", l, &mc(fp4_text), None, None, Some(LOSSY_CTX))
                .unwrap_or_else(|e| panic!("{l:?}: {e:?}"))
                .weights
        })
        .collect();
    assert_eq!(sized4, sized, "the MXFP4 release's levels the bf16 release's");
    // (and where a table's bytes are counted, a stack of codes is the bf16 it decodes to: four times its bytes, its scales nothing)
    let table4 = crate::sizes::Table::expand(&crate::sizes::groups_of(&h4).unwrap());
    let decoded = sizing::decoded_stacks(&table4);
    assert!(decoded.len() == 2 * 63 && decoded.values().all(|x| x.1 == 4), "{}", decoded.len());
    let fp8 = release("Ergo-mxfp8");
    let fp4 = model_dir("released-ergo", "Ergo", fp4_text);
    table4.write(&fp4.join(crate::sizes::GGUF_TENSORS));
    for (form, machine) in [(&fp8, "h100"), (&fp8, "8xh100"), (&fp4, "h100"), (&fp4, "8xh100")] {
        let plan = planned(&args(&["fit", form.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        assert_eq!(plan.options.len(), 5, "{machine}: {plan:?}");
        // (eight H100s: wren in eight stages, every expert on the GPUs, as the bf16 release's (#194))
        if machine == "8xh100" {
            let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref()).unwrap_or_else(|| panic!("{machine}: {plan:?}"));
            assert!(p.level == "wren" && p.experts.is_none() && p.spread.as_ref().is_some_and(|sp| sp.host_bytes == 0), "{p:?}");
            continue;
        }
        // (hummingbird refused in words: its experts' outputs normed by their own weights, which the level's experts are not, #429)
        let (hb, blocks): (Vec<_>, Vec<_>) = plan.options.iter().partition(|o| o.level == "hummingbird");
        assert!(blocks.iter().all(|o| o.load.is_none() && o.why.as_deref().is_some_and(|w| w.contains("GiB of GPU memory"))), "{machine}: {plan:?}");
        assert!(hb.iter().all(|o| o.load.is_none() && o.why.as_deref().is_some_and(|w| w.contains("normed by a weight of their own"))), "{machine}: {hb:?}");
        assert!(plan.options[0].why.as_deref().is_some_and(|w| w.contains("at the penguin level takes about 1393.1 GiB of GPU memory")), "{machine}: {plan:?}");
    }
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    let _ = std::fs::remove_dir_all(fp8.parent().unwrap());
    let _ = std::fs::remove_dir_all(fp4.parent().unwrap());
}

/// Command A+ (Cohere2 MoE) as released (#556), North-Mini-Code-1.0 by its recorded header: a family of the described layers, sized from its description at
/// each level (its 61.0 GB of bf16): penguin 41.2 GB, kestrel 24.9, linnet 21.1, wren 17.3, its 49 layers parallel blocks on the dense engine, 48 of them 128
/// experts of which a token takes 8, a ring a layer (its 13 full layers a token's 4 x 128 keys and values, its 36 windowed ones a sequence's). `fit` plans it
/// where a level's weights have room, every expert on the GPU: penguin on an A100 of 80 GB and an H100, linnet on an RTX 4090, wren on an L4; and on an RTX
/// 4080 SUPER penguin (#648), its experts in the computer's memory with places of them on the GPU.
#[test]
fn cohere2_moe_is_sized_and_planned_from_its_release() {
    use crate::weights::Layout;
    let name = "North-Mini-Code-1.0";
    let (text, header) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
    let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
        .into_iter()
        .map(|l| {
            let lv = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, released), "{l:?}");
            assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 49, "{l:?}");
            let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts at {l:?}: {m}"));
            assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (128, 8, 48), "{l:?}");
            assert!(lv.per[0] == 13 * 2 * 4 * 128 * 2 && lv.rings[0] > 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
            lv.weights
        })
        .collect();
    assert_eq!((released, sizes), (60_968_607_744, vec![41_162_048_267, 24_897_824_804, 21_088_872_484, 17_279_920_164]));
    let dir = model_dir("described", name, &text);
    for (machine, want, in_ram) in
        [("a100-80g", "penguin", false), ("h100", "penguin", false), ("rtx4090", "linnet", false), ("rtx4080s", "penguin", true), ("l4", "wren", false)]
    {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        // (penguin, the three block levels and its experts' hummingbird, #429, which the planner takes where it is named alone)
        assert_eq!(plan.options.len(), 5, "{machine}: {plan:?}");
        let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref()).unwrap_or_else(|| panic!("{machine}: no plan: {plan:?}"));
        assert_eq!((p.level, p.kind, p.spread.is_none(), p.experts.is_some()), (want, Kind::Qwen3, true, in_ram), "{machine}: {p:?}");
        if let Some(x) = &p.experts {
            assert_eq!((x.layers, x.experts), (48, 128), "{machine}: {p:?}");
        }
    }
}

/// North as released (#556), North-Micro-Vision-Instruct by its recorded header: a family of the described layers, sized from its description as the text
/// model it runs, 3.89 GB of bf16 of the 4.97 GB its file holds (the vision tower's beside it): penguin 2.63 GB, kestrel 1.59, linnet 1.35, wren 1.10, its
/// 28 layers parallel blocks on the dense engine, a ring a layer (its 7 full layers a token's 8 x 128 keys and values, its 21 windowed ones a sequence's).
/// `fit` plans penguin over 32,768 tokens on a laptop's RTX 4060, an RTX 4080 SUPER, an RTX 4090, an L4 and an H100.
#[test]
fn north_is_sized_and_planned_from_its_release() {
    use crate::weights::Layout;
    let name = "North-Micro-Vision-Instruct";
    let (text, header) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
    let sizes: Vec<(u64, u64)> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
        .into_iter()
        .map(|l| {
            let lv = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft), (Kind::Qwen3, "described layers", 0, None), "{l:?}");
            assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 28, "{l:?}");
            assert!(lv.experts.is_none(), "{l:?}");
            assert!(lv.per[0] == 7 * 2 * 8 * 128 * 2 && lv.rings[0] > 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
            (lv.weights, lv.bf16)
        })
        .collect();
    let bf16 = 3_892_432_896;
    assert_eq!((released, sizes), (4_969_695_712, vec![(2_627_430_759, bf16), (1_588_669_405, bf16), (1_345_399_773, bf16), (1_102_130_141, bf16)]));
    let dir = model_dir("described", name, &text);
    for machine in ["rtx4060-laptop", "rtx4080s", "rtx4090", "l4", "h100"] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        // (penguin, the three block levels and a dense model's hummingbird, #636)
        assert_eq!(plan.options.len(), 5, "{machine}: {plan:?}");
        let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref()).unwrap_or_else(|| panic!("{machine}: no plan: {plan:?}"));
        assert_eq!((p.level, p.kind, p.spread.is_none(), p.experts.is_none(), p.context), ("penguin", Kind::Qwen3, true, true, 32_768), "{machine}: {p:?}");
    }
}

/// Kolibri-1 as released (#555), by its recorded header: a family of the described layers, its products and experts FP8 with fp32 scales a block of 128
/// (78.8 GB of files), which the loader dequantises to bf16 and packs at the level. Sized from its description as the bf16 model it makes, 156.2 GB:
/// penguin 105.5 GB, kestrel 63.8, linnet 54.1, wren 44.3; its 50 layers on the dense engine, every one 384 experts of which a token takes 6 (by the
/// logits plus the choice bias), a ring a layer (its 10 layers over the whole context a token's 20,480 bytes, its 40 windowed ones a sequence's). `fit`
/// plans it where a level's weights have room: on an A100 of 80 GB and an H100 at kestrel with every expert on the GPU; on an RTX 4090 and an RTX 4080
/// SUPER at linnet, its experts in the computer's memory with places of them on the GPU; an L4 and a laptop's RTX 4060 (the machines' 14 and 24 GiB of
/// memory free) none.
#[test]
fn kolibri_is_sized_and_planned_from_its_release() {
    use crate::weights::Layout;
    let name = "Kolibri-1";
    let (text, header) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
    let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
        .into_iter()
        .map(|l| {
            let lv = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 156_206_187_520), "{l:?}");
            assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 50, "{l:?}");
            let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts at {l:?}: {m}"));
            assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (384, 6, 50), "{l:?}");
            assert!(lv.per[0] == 10 * 2 * 4 * 128 * 2 && lv.rings[0] > 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
            lv.weights
        })
        .collect();
    assert_eq!((released, sizes), (78_827_029_120, vec![105_471_493_120, 63_810_492_070, 54_053_820_070, 44_297_148_070]));
    let dir = model_dir("described", name, &text);
    for (machine, want, in_ram) in [
        ("a100-80g", Some("kestrel"), false),
        ("h100", Some("kestrel"), false),
        // (56 GiB free of 64: linnet's experts were held with 6 GiB kept; with the server's own and 6.4 GiB kept, wren's are)
        ("rtx4090", Some("wren"), true),
        ("rtx4080s", Some("wren"), true),
        ("l4", None, false),
        ("rtx4060-laptop", None, false),
    ] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        // (penguin, the three block levels and its experts' hummingbird, #429, which the planner takes where it is named alone)
        assert_eq!(plan.options.len(), 5, "{machine}: {plan:?}");
        let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
        assert_eq!(p.map(|p| (p.level, p.kind, p.spread.is_none(), p.experts.is_some())), want.map(|w| (w, Kind::Qwen3, true, in_ram)), "{machine}: {p:?}");
        if let Some(x) = p.and_then(|p| p.experts.as_ref()) {
            assert_eq!((x.layers, x.experts), (50, 384), "{machine}: {p:?}");
        }
        if want.is_none() {
            // (its experts' hummingbird (#429) loads there, taken where it is named alone: its experts at 2 to 3 bits in the computer's memory and on the disk)
            let (hb, others): (Vec<_>, Vec<_>) = plan.options.iter().partition(|o| o.level == "hummingbird");
            assert!(others.iter().all(|o| o.why.as_deref().is_some_and(|w| w.contains("GiB of GPU memory"))), "{machine}: {plan:?}");
            assert!(hb.iter().all(|o| o.load.is_some() && matches!(o.placement, Some(Placement::ExpertsInRam { disk, .. }) if disk > 0)), "{machine}: {hb:?}");
        }
    }
}

/// Ripple as released (#554), Ricursive's, by its recorded header: a family of the described layers, bf16 as released (129.6 GB of files). Sized from
/// its description as that bf16 model: penguin 87.5 GB, kestrel 52.9, linnet 44.8, wren 36.7 (its attention's gate matrix is packed with the queries
/// and keys it is one product with); its 80 layers on the dense engine, a ring a layer: its 16 layers over the whole context a token's 65,536 bytes
/// (8 key heads of 128, keys and values, bf16), its 64 windowed ones a sequence's 1,024 positions each. `fit` plans it where a level's weights have
/// room on one GPU: on an A100 of 80 GB and an H100 at kestrel over 32,768 tokens (penguin's weights are past their 79.0 GiB); wren's weights are past
/// an RTX 4090's, an RTX 4080 SUPER's, an L4's and a laptop's RTX 4060's, and the first two run it at wren with its last layers' matrices in the
/// computer's memory (#636), which the L4's 14 GiB and the laptop's 24 do not hold.
#[test]
fn ripple_is_sized_and_planned_from_its_release() {
    use crate::weights::Layout;
    let name = "Ripple-65B-Preview";
    let (text, header) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
    let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
        .into_iter()
        .map(|l| {
            let lv = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 129_565_378_880), "{l:?}");
            assert_eq!((lv.layers.as_ref().unwrap().low.layers.len(), lv.experts.is_none()), (80, true), "{l:?}");
            assert!(lv.per[0] == 16 * 2 * 8 * 128 * 2 && lv.rings[0] > 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
            lv.weights
        })
        .collect();
    assert_eq!((released, sizes), (129_565_378_720, vec![87_457_712_448, 52_880_840_076, 44_783_211_916, 36_685_583_756]));
    let dir = model_dir("described", name, &text);
    for (machine, want) in [("a100-80g", Some("kestrel")), ("h100", Some("kestrel")), ("l4", None), ("rtx4060-laptop", None)] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        // (penguin, the three block levels and a dense model's hummingbird, #636)
        assert_eq!(plan.options.len(), 5, "{machine}: {plan:?}");
        let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
        assert_eq!(
            p.map(|p| (p.level, p.kind, p.family, p.users, p.context, p.bf16, p.kv, p.spread.is_none(), p.experts.is_none())),
            want.map(|w| (w, Kind::Qwen3, "described layers", 1, 32_768, 129_565_378_880, 2_956_984_320, true, true)),
            "{machine}: {p:?}"
        );
        if want.is_none() {
            assert!(plan.options.iter().all(|o| o.why.as_deref().is_some_and(|w| w.contains("GiB of GPU memory"))), "{machine}: {plan:?}");
            let wren = plan.options.iter().find(|o| o.level == "wren").and_then(|o| o.why.as_deref()).unwrap_or_default();
            assert!(wren.contains("layers' matrices in the computer's memory it needs"), "{machine}: {wren}");
        }
    }
    // (the 24 and 16 GB cards: wren, its last layers' matrices in the computer's memory)
    let held: Vec<(&str, usize, u64)> = ["rtx4090", "rtx4080s"]
        .into_iter()
        .map(|machine| {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            let c = plan.chosen.as_ref().unwrap_or_else(|| panic!("{machine}: {plan:?}"));
            match (c.level, &c.placement) {
                ("wren", Some(Placement::DenseInRam { layers, bytes, .. })) => (machine, *layers, *bytes),
                _ => panic!("{machine}: {c:?}"),
            }
        })
        .collect();
    assert_eq!(held, vec![("rtx4090", 37, 16_696_423_160), ("rtx4080s", 55, 24_819_007_400)]);
}

/// Apertus 1.5's 8B layout (#555), by the config its release publishes beside its processor (its weights are gated, so no header of them is recorded): a
/// family of the described layers, sized from its description as the bf16 model it makes, 17.2 GB (its embedding of 266,752 rows, its head of the
/// first 131,072): penguin 11.6 GB, kestrel 7.0, linnet 6.0, wren 4.9; its 32 layers on the dense engine, a token's keys and values 32 layers of 8
/// heads of 128 (131,072 bytes in bf16). `fit` plans it at penguin over 32,768 tokens on an A100 of 80 GB, an H100, an RTX 4090 and an L4, over 19,462
/// on an RTX 4080 SUPER; on a laptop's RTX 4060 at wren over 8,679.
#[test]
fn apertus_is_sized_and_planned_from_its_config() {
    use crate::weights::Layout;
    let name = "Apertus-v1.5-8B";
    let text = fixture("apertus1p5_config.json");
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
        .into_iter()
        .map(|l| {
            let lv = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 17_218_167_040), "{l:?}");
            assert_eq!((lv.layers.as_ref().unwrap().low.layers.len(), lv.experts.is_none(), lv.per[0]), (32, true, 32 * 2 * 8 * 128 * 2), "{l:?}");
            lv.weights
        })
        .collect();
    assert_eq!(sizes, [11_622_441_158, 7_027_489_359, 5_951_388_239, 4_875_287_119]);
    let dir = model_dir("described", name, &text);
    for (machine, level, context) in [
        ("a100-80g", "penguin", 32_768),
        ("h100", "penguin", 32_768),
        ("rtx4090", "penguin", 32_768),
        ("l4", "penguin", 32_768),
        ("rtx4080s", "penguin", 19_462),
        ("rtx4060-laptop", "wren", 8_679),
    ] {
        let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap_or_else(|e| panic!("{machine}: {e:?}"));
        let lp = p.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{machine}: no plan"));
        assert_eq!(
            (lp.level, lp.kind, lp.family, lp.users, lp.context, lp.bf16, lp.kv),
            (level, Kind::Qwen3, "described layers", 1, context, 17_218_167_040, context as u64 * 131_072),
            "{machine}"
        );
    }
}

/// Nanbeige4.2 as released (#552), by its recorded header: a family of the described layers with looped depth, its 22 layers run twice over the same
/// weights; bf16 as released (8.3 GB of files). Sized from its description as that bf16 model, the weights counted once: penguin 5.6 GB, kestrel 3.4,
/// linnet 2.9, wren 2.4. On the dense engine it is 44 layers that run, a ring each: a token's keys and values are 180,224 bytes (two passes of 22
/// layers of 8 key heads of 128, keys and values, bf16), twice a model of its layers with no loop. `fit` plans penguin over 32,768 tokens (5.9 GB of
/// keys and values) on an A100 of 80 GB, an H100, an RTX 4090, an RTX 4080 SUPER and an L4, and kestrel over 14,477 tokens on a laptop's RTX 4060.
#[test]
fn nanbeige_is_sized_and_planned_from_its_release() {
    use crate::weights::Layout;
    let name = "Nanbeige4.2-3B";
    let (text, header) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
    let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
        .into_iter()
        .map(|l| {
            let lv = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 8_339_601_408), "{l:?}");
            // (the layers that run, and the rings: a pass's each)
            let low = &lv.layers.as_ref().unwrap().low;
            assert_eq!((low.layers.len(), low.rings.len(), low.mats.len(), lv.experts.is_none()), (44, 44, 22 * 4 + 2, true), "{l:?}");
            assert!(lv.per[0] == 2 * 22 * 2 * 8 * 128 * 2 && lv.rings[0] == 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
            lv.weights
        })
        .collect();
    assert_eq!((released, sizes), (8_339_601_408, vec![5_629_320_752, 3_403_763_424, 2_882_555_616, 2_361_347_808]));
    let dir = model_dir("described", name, &text);
    for (machine, level, context, kv) in [
        ("a100-80g", "penguin", 32_768, 5_905_580_032u64),
        ("h100", "penguin", 32_768, 5_905_580_032),
        ("rtx4090", "penguin", 32_768, 5_905_580_032),
        ("rtx4080s", "penguin", 32_768, 5_905_580_032),
        ("l4", "penguin", 32_768, 5_905_580_032),
        ("rtx4060-laptop", "kestrel", 14_477, 2_609_102_848),
    ] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        // (penguin, the three block levels and a dense model's hummingbird, #636)
        assert_eq!(plan.options.len(), 5, "{machine}: {plan:?}");
        let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
        assert_eq!(
            p.map(|p| (p.level, p.kind, p.family, p.users, p.context, p.bf16, p.kv, p.spread.is_none(), p.experts.is_none())),
            Some((level, Kind::Qwen3, "described layers", 1, context, 8_339_601_408, kv, true, true)),
            "{machine}: {p:?}"
        );
        // (a token's keys and values, the passes counted: the plan's bytes over its context)
        assert_eq!(kv, context as u64 * 180_224, "{machine}");
    }
}

/// Nemotron-Labs Dory as released, by its recorded header: a family of the described layers on the normalized layers' lowering (`dynamic::ngpt`),
/// its 36 layers' middle 20 run twice over the same weights, each pass from the entry's norm; bf16 as released (7.95 GB of tensors). Sized from its
/// description, the weights counted once, 7.95 GB in bf16 (the release's 2.25 MB more: the rates and scales a channel, which the loader makes fp32
/// factors of, kept as fp32): penguin 5.4 GB, kestrel 3.2, linnet 2.8, wren 2.3. On the dense engine it is 56 layers that run, a ring each: the 14
/// over the whole context hold a token's keys and values (4 key heads of 256, bf16) at 57,344 bytes a token, the 42 windowed ones 1,024 positions
/// each and a chunk. `fit` plans penguin over 32,768 tokens (2.4 GB of keys and values) on an A100 of 80 GB, an H100, an RTX 4090, an RTX 4080
/// SUPER and an L4, and kestrel over as many on a laptop's RTX 4060.
#[test]
fn dory_is_sized_and_planned_from_its_release() {
    use crate::weights::Layout;
    let name = "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16";
    let (text, header) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
    let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
        .into_iter()
        .map(|l| {
            let lv = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 7_952_711_680), "{l:?}");
            // (the layers that run, and the rings: a pass's each)
            let low = &lv.layers.as_ref().unwrap().low;
            assert_eq!((low.layers.len(), low.rings.len(), low.mats.len(), lv.experts.is_none()), (56, 56, 36 * 5 + 2, true), "{l:?}");
            assert!(lv.per[0] == 14 * 2 * 4 * 256 * 2 && lv.rings[0] == 531_234_816, "{l:?}: {:?} {:?}", lv.per, lv.rings);
            lv.weights
        })
        .collect();
    assert_eq!((released, sizes), (7_950_458_880, vec![5_369_544_704, 3_248_367_098, 2_751_604_218, 2_254_841_338]));
    let dir = model_dir("described", name, &text);
    for (machine, level) in
        [("a100-80g", "penguin"), ("h100", "penguin"), ("rtx4090", "penguin"), ("rtx4080s", "penguin"), ("l4", "penguin"), ("rtx4060-laptop", "kestrel")]
    {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        // (penguin, the three block levels and a dense model's hummingbird, #636)
        assert_eq!(plan.options.len(), 5, "{machine}: {plan:?}");
        let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
        assert_eq!(
            p.map(|p| (p.level, p.kind, p.family, p.users, p.context, p.bf16, p.kv, p.spread.is_none(), p.experts.is_none())),
            Some((level, Kind::Qwen3, "described layers", 1, 32_768, 7_952_711_680, 2_410_283_008, true, true)),
            "{machine}: {p:?}"
        );
        // (a token's keys and values over the whole context, the passes counted, and the windowed rings' fixed bytes: the plan's over its context)
        assert_eq!(2_410_283_008u64, 32_768 * 57_344 + 531_234_816, "{machine}");
    }
}

/// Looped depth on the GLM layout's route (the dynamic route's plan, `lower::latent_moe`): the glm-looped case's config (GLM-5.3's small one, its layers
/// 1 and 2 run twice by its manifest's key of Glyd's own) against that config with no loop, each sized from its description's tensors in bf16 on an
/// RTX 4090 at 4,096 tokens. The weights are the same bytes, counted once however many passes read them. A sequence's keys and values are the model's
/// with no loop and one more pass of layers 1 and 2's (their latents' rings and layer 1's indexer keys'), by the executor's rule (`layer_rooms`) of the
/// layers that run. Its layers cut over two GPUs, and a GPU that holds it only with its experts in the expert cache, are refused by name, as its loader
/// refuses them.
#[cfg(feature = "dev")]
#[test]
fn a_looped_glm_layout_is_planned_with_its_weights_once_and_keys_and_values_a_pass() {
    use crate::runtime::kinds::Looped;
    let manifest: serde_json::Value = serde_json::from_str(&fixture("glm_looped_tiny_manifest.json")).unwrap();
    let (looped, plain) = (manifest["config"].as_str().unwrap().to_string(), fixture("glm_moe_dsa_toy_config.json"));
    // (each config's table: its description's tensors, bf16 at the shapes it gives; the same tensors with a loop and without)
    let table_of = |text: &str| {
        let d = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let row = |name: String| {
            let shape: Vec<u64> = d.shapes[&name].iter().map(|&x| x as u64).collect();
            crate::sizes::Row { bytes: shape.iter().product::<u64>() * 2, dtype: "BF16".into(), name, shape }
        };
        crate::sizes::Table { rows: d.names().into_iter().map(row).collect() }
    };
    assert_eq!(format!("{:?}", table_of(&looped).rows), format!("{:?}", table_of(&plain).rows));
    let gpu = Target {
        ordinal: 0,
        name: "NVIDIA GeForce RTX 4090".into(),
        cc: (8, 9),
        total: 24 << 30,
        free: 23 << 30,
        host: None,
        cublas: Some(true),
        rate: 0.0,
        own_host: None,
    };
    let plan = |text: &str, devs: &[Target], more: &[&str], host: Option<u64>| {
        let w = [&["run", "m", "--context", "4096"][..], more].concat();
        sizing::size_dynamic(&args(&w), "m", &table_of(text), None, &mc(text), "GLM-5.3", devs, host, &|_| false)
    };
    let one = std::slice::from_ref(&gpu);
    let (lp, pp) = (plan(&looped, one, &[], None).unwrap(), plan(&plain, one, &[], None).unwrap());
    assert_eq!((lp.kind, lp.context, lp.users, lp.weights), (Kind::Dynamic, 4096, 1, pp.weights), "the weights once");
    let sp = lp.spread.as_ref().unwrap();
    assert!(sp.cuts.is_empty() && sp.devices == [0] && !sp.across && lp.experts.is_none(), "{sp:?}");
    // (a sequence's keys and values: the model's with no loop, and layers 1 and 2's again)
    let low = |text: &str| crate::dynamic::split::lowered_of(&mc(text), 4096 + sizing::DYN_CHUNK + 16).unwrap();
    let (rooms, again) =
        (crate::dynamic::layer_rooms(&low(&plain), 4096, sizing::DYN_CHUNK), crate::dynamic::layer_rooms(&low(&looped), 4096, sizing::DYN_CHUNK));
    assert_eq!(again, [rooms[0], rooms[1], rooms[2], rooms[1], rooms[2], rooms[3]], "the rooms of the layers that run");
    assert!(rooms[1] > rooms[2] && rooms[2] > 0, "layer 1's indexer keys beside its latents: {rooms:?}");
    assert_eq!((pp.kv, lp.kv), (rooms.iter().sum::<u64>(), rooms.iter().sum::<u64>() + rooms[1] + rooms[2]), "keys and values a pass");
    // (its layers cut over two GPUs: refused by name)
    let two = [gpu.clone(), Target { ordinal: 1, ..gpu.clone() }];
    assert!(plan(&plain, &two, &["--split", "1", "--devices", "0,1"], None).is_ok());
    let e = plan(&looped, &two, &["--split", "1", "--devices", "0,1"], None).unwrap_err();
    assert!(e.what.contains(Looped::SPLIT_NOT_RUN), "{}", e.what);
    // (a GPU whose room holds the looped model's weights besides its experts, its sequence and half its experts: its experts would be in the expert cache
    // there, which is refused by name; the model with no loop is planned there)
    let src = sizing::release_experts(&crate::dynamic::tables::off_gpu(&table_of(&looped), &mc(&looped)).0, &mc(&looped), 4, false).unwrap();
    let want = src.dense.iter().sum::<u64>() + src.base + lp.kv + src.all / 2;
    let free = (0..48).fold((0u64, 1u64 << 40), |(lo, hi), _| {
        let mid = lo + (hi - lo) / 2;
        if crate::plan::dynamic_room_of(mid) >= want {
            (lo, mid)
        } else {
            (mid + 1, hi)
        }
    });
    let small = Target { total: free.1, free: free.1, ..gpu.clone() };
    plan(&plain, std::slice::from_ref(&small), &[], Some(64 << 30)).unwrap_or_else(|e| panic!("{}", e.what));
    let e = plan(&looped, std::slice::from_ref(&small), &[], Some(64 << 30)).unwrap_err();
    assert!(e.what.contains(Looped::CACHED_NOT_RUN), "{}", e.what);
}

/// Beam as released (#553, #554, #555), by its recorded header: a family of the described layers, bf16 but its routers, 1,002.7 GB of files. Sized from
/// its description as the bf16 model it is, 1,002.5 GB: penguin 677.8 GB, kestrel 411.2, linnet 348.7, wren 286.3; its 52 layers on the dense engine,
/// 49 of them 256 experts of which a token takes 8, a ring a layer (its 9 layers over the whole context a token's 36,864 bytes, its 43 windowed ones a
/// sequence's). `fit` plans it where a level's weights have room: on a machine of H100s with 1,800 GiB of memory lossless (#648), on one GPU with its
/// experts in the computer's memory and places of them on the GPU; one A100 or H100 of 80 GB with 200 GiB of memory, an RTX 4090, an RTX 4080 SUPER,
/// an L4 and a laptop's RTX 4060 none.
#[test]
fn beam_is_sized_and_planned_from_its_release() {
    use crate::weights::Layout;
    let name = "Beam-1.0-501B-A23B";
    let (text, header) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
    let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
        .into_iter()
        .map(|l| {
            let lv = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 1_002_535_249_792), "{l:?}");
            assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 52, "{l:?}");
            let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts at {l:?}: {m}"));
            assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (256, 8, 49), "{l:?}");
            assert!(lv.per[0] == 9 * 2 * 8 * 128 * 2 && lv.rings[0] > 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
            lv.weights
        })
        .collect();
    assert_eq!((released, sizes), (1_002_663_700_352, vec![677_817_018_240, 411_173_393_422, 348_727_579_662, 286_281_765_902]));
    let dir = model_dir("described", name, &text);
    for (machine, want) in
        [("8xh100", Some("kestrel")), ("a100-80g", None), ("h100", None), ("rtx4090", None), ("rtx4080s", None), ("l4", None), ("rtx4060-laptop", None)]
    {
        // (eight H100s: kestrel cut into eight stages with every expert on the GPUs, the first level the GPUs hold alone (#194; before, penguin on one of
        // them with its experts in the computer's memory, as the ladder takes a level in GPU memory first: `choose`); no other machine holds a level)
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        // (penguin, the three block levels and its experts' hummingbird, #429, which the planner takes where it is named alone)
        assert_eq!(plan.options.len(), 5, "{machine}: {plan:?}");
        let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
        assert_eq!(p.map(|p| (p.level, p.kind, p.spread.is_some(), p.experts.is_none())), want.map(|w| (w, Kind::Qwen3, true, true)), "{machine}: {p:?}");
        assert!(p.is_none_or(|p| p.spread.as_ref().is_some_and(|sp| sp.host_bytes == 0 && sp.devices.len() == 8)), "{machine}: {p:?}");
        if let Some(x) = p.and_then(|p| p.experts.as_ref()) {
            assert_eq!((x.layers, x.experts), (49, 256), "{machine}: {p:?}");
        }
        if want.is_none() {
            // (its experts' hummingbird (#429), taken where it is named alone, loads on an A100 and an H100 of 80 GB, its experts at 2 to 3 bits in the
            // computer's memory; on the others its weights besides the experts are past the GPU's memory)
            let (hb, others): (Vec<_>, Vec<_>) = plan.options.iter().partition(|o| o.level == "hummingbird");
            assert!(others.iter().all(|o| o.why.as_deref().is_some_and(|w| w.contains("GiB of GPU memory"))), "{machine}: {plan:?}");
            let loads = ["a100-80g", "h100"].contains(&machine);
            assert!(hb.iter().all(|o| o.load.is_some() == loads), "{machine}: {hb:?}");
            assert!(loads || hb.iter().all(|o| o.why.as_deref().is_some_and(|w| w.contains("GiB of GPU memory"))), "{machine}: {hb:?}");
        }
    }
}

/// Inkling-Small as released, by its recorded header: a family of the described layers, bf16 as released but its routers' choice bias and scalar fp32,
/// 531.9 GB of files. Sized from its description, its 42 layers on the dense engine (a ring a layer: its 7 full layers' keys and values 28,672 bytes a
/// token, its 35 sliding ones' a window's), 527.3 GB of bf16 in its text model: penguin 357.4 GB, every expert on the GPU (the expert cache places none
/// of the shared experts its router weighs among the routed ones), and a sequence's states 5.2 MB (four convolutions a layer, each its last three inputs,
/// fp32). Its lossy levels are saves of its experts a pack an expert, each expert's rows cut from the stacks and put back from their interleaved
/// halves (its dense MLPs' gate and up too): kestrel 218.0 GB, linnet 185.3, wren 152.6. No preset machine has a GPU of that room: `fit` plans none
/// and says why for each level.
#[test]
fn inkling_is_sized_and_planned_from_its_release() {
    use crate::weights::Layout;
    let name = "Inkling-Small";
    let (text, header) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
    let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
    let lv = sizing::level_of(&args(&["run", "m"]), "m", name, Layout::Tiered, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(
        (lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16, lv.weights),
        (Kind::Qwen3, "described layers", 5_160_960, None, 527_310_419_032, 357_446_728_740)
    );
    let low = &lv.layers.as_ref().unwrap().low;
    assert_eq!((released, low.layers.len(), low.rings.len(), lv.per[0]), (531_912_898_740, 42, 42, 7 * 2 * 8 * 128 * 2));
    assert!(lv.experts.as_ref().is_some_and(|x| x.as_ref().is_err_and(|m| m.contains("places no expert every token takes"))), "{:?}", lv.experts.is_some());
    // (its lossy levels: saves of its experts a pack an expert, each expert's rows cut from the stacks and put back from their interleaved halves, its
    // dense MLPs' gate and up too; the experts every token takes kept stacked as released)
    let lossy: Vec<u64> = [Layout::Int6, Layout::Int5, Layout::Int4]
        .iter()
        .map(|&l| {
            sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}")).weights
        })
        .collect();
    assert_eq!(lossy, [217_962_523_704, 185_296_432_184, 152_630_340_664], "kestrel, linnet and wren");
    let dir = model_dir("described", name, &text);
    // (eight H100s: penguin, 333 GiB, cut into stages over seven of them with every expert on the GPUs (#194; before, no plan: its experts every token
    // takes keep it from the expert cache))
    let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "8xh100"])).unwrap().plan;
    let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref()).unwrap_or_else(|| panic!("8xh100: {plan:?}"));
    assert!(p.level == "penguin" && p.experts.is_none() && p.spread.as_ref().is_some_and(|sp| sp.host_bytes == 0 && sp.devices.len() == 7), "{p:?}");
    for machine in ["a100-80g", "h100", "rtx4090", "rtx4080s", "l4"] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        assert_eq!((plan.options.len(), plan.chosen.as_ref().and_then(|c| c.load.as_ref()).is_none()), (5, true), "{machine}: {plan:?}");
        assert!(plan.options[0].why.as_deref().is_some_and(|w| w.contains("at the penguin level takes about 335.4 GiB of GPU memory")), "{machine}: {plan:?}");
        // (hummingbird refused in words: experts every token takes beside the routed ones, which the level's experts are not, #429)
        let (hb, blocks): (Vec<_>, Vec<_>) = plan.options.iter().partition(|o| o.level == "hummingbird");
        assert!(blocks.iter().all(|o| o.why.as_deref().is_some_and(|w| w.contains("GiB of GPU memory"))), "{machine}: {plan:?}");
        assert!(hb.iter().all(|o| o.why.as_deref().is_some_and(|w| w.contains("experts every token takes"))), "{machine}: {hb:?}");
    }
}

/// LLaDA2.2-mini, a text diffusion model: a level below 16 bits is refused by the plan, before anything is packed, and penguin is planned.
#[test]
fn a_text_diffusion_model_is_planned_at_penguin_alone() {
    use crate::weights::Layout;
    let c = mc(&crate::runtime::describe_tests::llada22_mini().to_string());
    for l in [Layout::Int6, Layout::Int5, Layout::Int4] {
        let e = sizing::level_of(&args(&["run", "m"]), "m", "LLaDA2.2-mini", l, &c, None, None, None).map(|_| ()).unwrap_err();
        assert!(e.what.contains(crate::denoise::PENGUIN_ONLY), "{l:?}: {}", e.what);
    }
    assert!(sizing::level_of(&args(&["run", "m"]), "m", "LLaDA2.2-mini", Layout::Tiered, &c, None, None, None).is_ok());
    // (and no speed is said of it: the planner's figures are of a token a pass)
    assert_eq!(unmodelled_of(&c), Some(BLOCKS_UNMODELLED));
}

/// A server's only sequence of a model whose replies are guessed ahead in the steps alone (LFM3's short convolutions, `dynamic::guessed_in_steps_alone`) has places for the states after its guesses beside
/// its one whole context, which stays as it was: without them the pools hold that context and no more, and nothing is guessed. None with `--no-draft`, for `run`, for several users, who have them of the
/// room they share, and where the GPU has nothing left.
#[test]
fn a_servers_only_user_has_places_for_the_states_after_its_guesses() {
    let (config, _) = recorded_release("LFM3-1.7B");
    let (c, name, layout) = (mc(&config), "LFM3-1.7B", crate::weights::Layout::Tiered);
    let state = 13 * 2048 * 6 * 4u64;
    let mut with = 0;
    for ctx in [2048usize, 32_768] {
        let asked = ctx.to_string();
        let words = |users: &'static str| ["serve", name, "--users", users, "--context", &asked].map(str::to_string);
        let a = crate::args::Args::from(words("1"));
        let lv = sizing::level_of(&a, name, name, layout, &c, None, None, Some(ctx)).unwrap_or_else(|r| panic!("{}", r.what));
        let low = &lv.layers.as_ref().expect("its layers").low;
        assert!(crate::dynamic::guessed_in_steps_alone(low) && crate::dynamic::notes_of_one(low).is_none());
        let plan = |a: &crate::args::Args, free: u64| sizing::lossy_plan_of(a, name, layout, &c, free, "g", None, &[], Some(ctx), &lv).ok();
        let least = (1..4000u64).map(|x| x << 22).find(|&free| plan(&a, free).is_some()).expect("a GPU that holds the model");
        for free in (0..40u64).map(|x| least + (x << 19)) {
            let p = plan(&a, free).expect("a larger GPU holds it too");
            let w = sizing::with_notes(&a, p.clone(), low, &[]);
            let sr = crate::dynamic::SeqRoom::of(low, w.context, w.chunk);
            // (nothing else moves; where the plan says the bytes of its GPU, the places are among them)
            let mut as_it_was = LoadPlan { kv: p.kv, places: 0, ..w.clone() };
            as_it_was.spread.iter_mut().flat_map(|s| s.stage_bytes.first_mut()).for_each(|b| *b -= w.kv - p.kv);
            assert_eq!(as_it_was, p, "{}", w.text());
            assert!(w.gpu_total() <= free.max(p.gpu_total()) && w.places % state == 0 && w.places <= 15 * state, "{}", w.text());
            assert_eq!(w.text().contains("for the recurrent states after guessed tokens"), w.places > 0, "{}", w.text());
            // (by the engine's own rule, `Dyn::page`: the pools hold one whole context beside the places; without the bytes that the plan has for them they do not)
            assert!(w.places == 0 || sr.holds_notes(1, w.kv, w.places) && !sr.holds_notes(1, p.kv, w.places), "{}", w.text());
            assert!(w.places > 0 || free.saturating_sub(p.gpu_total()) < state, "{}", w.text());
            with += (w.places > 0) as usize;
            // (the same plan on a GPU that it fills to the last byte: none, and nothing else is given up for them)
            let full = LoadPlan { free: p.gpu_total(), ..p.clone() };
            assert_eq!(sizing::with_notes(&a, full.clone(), low, &[]), full);
            // (and one with fewer of the copies of the states that save reading a prompt again: more bytes are more of those, by the engine's rule, and hold no places)
            let fewer = LoadPlan { kv: p.kv - 3 * state, ..p.clone() };
            assert_eq!(sr.copies(1, p.kv) - sr.copies(1, fewer.kv), 3, "{}", p.text());
            assert_eq!(sizing::with_notes(&a, fewer.clone(), low, &[]), fewer);
        }
        for words in
            [&words("4")[..], &[&words("1")[..], &["--no-draft".to_string()]].concat(), &["run".into(), name.into(), "--context".into(), asked.clone()]]
        {
            let a = crate::args::Args::from(words.iter().cloned());
            let p = plan(&a, 24 << 30).expect("a plan");
            assert_eq!(sizing::with_notes(&a, p.clone(), low, &[]).places, 0, "{words:?}");
        }
    }
    assert!(with > 20, "{with} with places");
}
