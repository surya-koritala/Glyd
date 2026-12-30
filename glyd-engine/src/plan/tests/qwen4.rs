//! Qwen4's release on the presets and its hummingbird directory.
//! A part of src/plan.rs's tests (`plan::tests`), kept in a file of its own.

use super::*;

/// The released tensors of a fixture model of the dynamic route's families whose penguin is planned from its files' headers (GLM-5.3-Flash's, Qwen3.8-Flash-Next's).
/// Qwen4's release (its recorded headers, 105.8 GiB of files) as `glyd fit` plans it on the presets. Its n-gram table (128 shards, 39 GiB) and its
/// embedding are read by rows from the checkpoint's files on every route, on no GPU (`tables::host_names`). The 16 GB card (rtx4080s, 64 GB of RAM):
/// kestrel, the first of its levels that loads, its experts in the computer's memory at the level's block layout and a cache of them on the GPU; a
/// 24 GB card: wren on the GPU, every expert on it; an H100: penguin on the dynamic route, every expert on it.
#[test]
fn qwen4_on_the_presets() {
    let (config, table) = recorded_release("Qwen4-35B-A3B");
    let dir = model_dir("qwen4", "Qwen4-35B-A3B", &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let fit = |m: &str| {
        let words = ["fit", dir.to_str().unwrap(), "--machine", m].map(String::from);
        fit_report(&crate::args::Args::from(words)).unwrap_or_else(|r| panic!("{m}: {}", r.what))
    };
    let f = fit("rtx4080s");
    let j = &f.json;
    assert_eq!((j["family"].as_str(), j["level"].as_str()), (Some("Qwen4"), Some("kestrel")), "{}", f.text);
    let host = j["experts"]["host_bytes"].as_u64().or(j["experts"]["ram_bytes"].as_u64()).unwrap_or(0);
    assert!(!j["experts"].is_null() && host > 20 << 30 && j["gpu_total_bytes"].as_u64().unwrap() <= 16 << 30, "{}", f.text);
    assert!(f.text.contains("penguin        0.0 GiB  does not fit"), "{}", f.text);
    let f = fit("rtx4090");
    assert_eq!(f.json["level"].as_str(), Some("wren"), "{}", f.text);
    assert!(f.json["experts"].is_null(), "{}", f.text);
    // (the one copy that a first start writes, said before it: 40 layers of 256 experts of 2,048 x 512 three times at 4.x bits)
    let copy = f.json["experts_copy"]["disk_bytes"].as_u64().unwrap();
    assert!(
        (16 << 30..20 << 30).contains(&copy) && f.text.contains("the first start at wren packs its experts once into the cache, about "),
        "{copy}: {}",
        f.text
    );
    let f = fit("h100");
    assert_eq!(f.json["level"].as_str(), Some("penguin"), "{}", f.text);
    assert!(f.text.contains("its tables read by rows"), "{}", f.text);
    assert!(f.json["experts_copy"].is_null(), "{}", f.text);
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// A Qwen4 hummingbird directory as `glyd fit` plans it: its release's recorded headers less each decoder layer's routed experts, and each layer's record
/// as `pack --layout hummingbird --usage` writes it (256 experts of 2,048 x 512, a third of them and more at three bits, the rest at two). On the 16 GB card
/// (rtx4080s, 64 GB of memory): the hummingbird level, which the dynamic route sizes from the directory (its experts' bytes, the n-gram table and the
/// embedding read on the host), the experts in the computer's memory with places of them on the GPU. A block level is refused for it.
#[test]
fn a_qwen4_hummingbird_directory_on_the_16_gb_card() {
    let (config, table) = recorded_release("Qwen4-35B-A3B");
    let dir = model_dir("qwen4-hb", "Qwen4-35B-A3B-hummingbird", &config);
    let d = crate::runtime::describe::describe_config(&mc(&config)).unwrap();
    let moe = crate::hb_pack::moe_layers(&d).unwrap();
    let routed: std::collections::BTreeSet<String> = moe
        .iter()
        .flat_map(|l| [&l.gate_up, &l.down])
        .flat_map(|x| match x {
            crate::hb_pack::Experts::Each(v) => v.iter().flatten().cloned().collect::<Vec<_>>(),
            crate::hb_pack::Experts::Stacked(n) => vec![n.clone()],
        })
        .collect();
    let rest = crate::sizes::Table { rows: table.rows.into_iter().filter(|r| !routed.contains(&r.name)).collect() };
    rest.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let bits: Vec<u64> = (0..256).map(|e| if e < 103 { 3 } else { 2 }).collect();
    let layers: Vec<serde_json::Value> = moe
        .iter()
        .map(|l| {
            serde_json::json!({"block": l.block, "layer": l.layer, "file": format!("experts-{:04}.safetensors", l.block), "width": 2048, "rot": 1024,
                "inter": 512, "gated": true, "expert_bits": bits})
        })
        .collect();
    let manifest = serde_json::json!({"format": crate::hb_pack::FORMAT, "level": "hummingbird",
        "experts": {"format": crate::hb_pack::FORMAT, "recipe": "hb40", "rounding": "nearest", "layers": layers}});
    std::fs::write(dir.join("glyd.json"), manifest.to_string()).unwrap();
    let hb = crate::hb_pack::HbDir::open(&dir).unwrap().unwrap();
    assert_eq!(hb.layers.len(), 40);
    let fit = |m: &str, level: Option<&str>| {
        let model = match level {
            Some(l) => format!("{}:{l}", dir.display()),
            None => dir.display().to_string(),
        };
        fit_report(&crate::args::Args::from(["fit", &model, "--machine", m].map(String::from)))
    };
    let f = fit("rtx4080s", None).unwrap_or_else(|r| panic!("{}", r.what));
    let j = &f.json;
    assert_eq!((j["family"].as_str(), j["level"].as_str()), (Some("Qwen4"), Some("hummingbird")), "{}", f.text);
    let host = j["experts"]["host_bytes"].as_u64().or(j["experts"]["ram_bytes"].as_u64()).unwrap_or(0);
    assert!(host > 8 << 30 && host <= hb.experts_bytes() * 11 / 10, "{host} of {}: {}", hb.experts_bytes(), f.text);
    assert!(j["gpu_total_bytes"].as_u64().unwrap() <= 16 << 30, "{}", f.text);
    // (its parameters the release's, its experts' counted from the records (files of their own, which its table does not list); the bits a weight of the
    // plan its experts' 2 and 3 and the rest's lossless, the n-gram table read by rows left out: it said 24.2B parameters and 21.7 bits)
    let sh = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"])).unwrap().shape;
    let routed = 40.0 * 256.0 * 3.0 * 512.0 * 2048.0;
    assert!((sh.routed - routed).abs() < 1.0 && sh.params() > 50e9, "{} parameters, {} routed: {}", sh.params(), sh.routed, f.text);
    let said = f.text.split("Plan: hummingbird (").nth(1).and_then(|t| t.split(" bits)").next()).and_then(|b| b.parse::<f64>().ok());
    assert!(said.is_some_and(|b| (3.0..7.0).contains(&b)), "{said:?} bits a weight: {}", f.text);
    let r = fit("rtx4080s", Some("kestrel")).map(|f| f.text).unwrap_or_else(|r| r.what);
    assert!(r.contains("is a hummingbird directory"), "{r}");
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// The Qwen4 release asked at hummingbird where no directory of it is made (its recorded headers in a model directory): `fit` plans the level by the
/// directory its first run makes (`sizing::hb_planned`: the release's tensors but its routed experts, each layer's experts at the recipe's bits), the
/// experts in the computer's memory with places of them on the 16 GB card, and says what that run does: the corpus pass at kestrel with that plan's
/// places, then the pack, about how long each takes and the directory's bytes. It planned penguin, the release as stored, and refused it there. With no
/// level named it is kestrel, as before: a run does not start the pass of its own accord.
#[test]
fn a_qwen4_release_at_hummingbird_is_planned_by_the_directory_its_first_run_makes() {
    let (config, table) = recorded_release("Qwen4-35B-A3B");
    let dir = model_dir("qwen4-hb-make", "Qwen4-35B-A3B", &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let model = format!("{}:hummingbird", dir.display());
    let f = fit_report(&args(&["fit", &model, "--machine", "rtx4080s"])).unwrap_or_else(|r| panic!("{}", r.what));
    let j = &f.json;
    assert_eq!((j["family"].as_str(), j["level"].as_str()), (Some("Qwen4"), Some("hummingbird")), "{}", f.text);
    assert!(j["experts"]["ram_bytes"].as_u64().or(j["experts"]["host_bytes"].as_u64()).is_some_and(|b| b > 8 << 30), "{}", f.text);
    assert!(j["gpu_total_bytes"].as_u64().unwrap() <= 16 << 30, "{}", f.text);
    let m = &j["hummingbird_make"];
    assert_eq!((m["pass_level"].as_str(), m["pass_tokens"].as_u64()), (Some("kestrel"), Some(32768)), "{}", f.text);
    assert!(m["pass_places"].as_u64().is_some_and(|p| p > 0 && p < 256), "{}", f.text);
    // (the directory packed from the release on the PC was 57 GB)
    assert!(m["bytes"].as_u64().is_some_and(|b| (50e9..65e9).contains(&(b as f64))), "{}", f.text);
    assert!(m["pass_seconds"].as_f64().is_some_and(|s| s > 60.0) && m["pack_seconds"].as_f64().is_some_and(|s| s > 60.0), "{}", f.text);
    assert!(f.text.contains("makes its hummingbird directory here, once (about") && f.text.contains("with the release at kestrel, "), "{}", f.text);
    // (a planning directory is no directory a run loads)
    let (plan_dir, made) = sizing::hb_planned(dir.to_str().unwrap()).unwrap().unwrap();
    assert!(!made && crate::hb_pack::is_planned(&plan_dir));
    // (held in memory, #449: `fit` writes nothing in the cache, and the guide's calculator, which writes no file, plans the level so too)
    assert!(!plan_dir.exists() && plan_dir.starts_with(crate::hb_pack::PLANNED_ROOT), "{}", plan_dir.display());
    // (no level named: kestrel, as before)
    let un = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"])).unwrap();
    assert_eq!(un.plan.chosen.as_ref().map(|c| c.level), Some("kestrel"), "{:?}", un.plan.options.iter().map(|o| o.level).collect::<Vec<_>>());
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// #1009: the lines `fit` prints of Qwen4's release agree with its plan. On the 8 GB laptop (rtx4060-laptop) no level loads: its hummingbird directory is
/// made by a first run that counts its experts' use at a level that loads, and none does there, so the header's "Plan: none fits", the hummingbird row
/// and the ladder say so alike, with the level named or not. Before, the row was a plan of 53.9 GiB, and the ladder said it loaded at hummingbird after a
/// yes, a step `run` never takes for a directory not made (`fit` chooses it only where it is named). On the Apple preset (m4max-64g, a planned backend's
/// GPU, as an AMD preset's is) the dynamic route's levels are planned on its GPU as the lossy route's are: before, that route counted no GPU of it and said
/// "the 0 GPUs here have 0.0 GiB free" (penguin) and "0.0 GiB of memory is free" (hummingbird) under a header listing the GPU with 44.0 GiB free and 12.0
/// GiB of memory.
#[test]
fn qwen4s_lines_agree_with_its_plan_on_the_laptop_and_the_apple_preset() {
    let (config, table) = recorded_release("Qwen4-35B-A3B");
    let dir = model_dir("qwen4-lines", "Qwen4-35B-A3B", &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let fit = |m: &str, level: Option<&str>| {
        let model = level.map_or_else(|| dir.display().to_string(), |l| format!("{}:{l}", dir.display()));
        fit_report(&args(&["fit", &model, "--machine", m])).unwrap_or_else(|r| panic!("{m} {level:?}: {}", r.what))
    };
    for level in [None, Some("hummingbird")] {
        let f = fit("rtx4060-laptop", level);
        let row = f.text.lines().find(|l| l.trim_start().starts_with("hummingbird ") && l.contains(" GiB ")).unwrap_or_else(|| panic!("{}", f.text));
        assert!(f.text.contains("Plan: none fits"), "{level:?}: {}", f.text);
        assert!(row.contains("does not fit: its first run at this level makes its hummingbird directory here, and cannot:"), "{level:?}: {row}");
        assert!(!f.text.contains("it loads at the hummingbird level") && !f.text.contains("lower level: hummingbird"), "{level:?}: {}", f.text);
    }
    let f = fit("m4max-64g", None);
    assert!(!f.text.contains("0 GPUs here") && !f.text.contains("0.0 GiB of memory is free"), "{}", f.text);
    let penguin = f.text.lines().find(|l| l.trim_start().starts_with("penguin ")).unwrap_or_else(|| panic!("{}", f.text));
    assert!(penguin.contains("the GPU here has 44.0 GiB free"), "{penguin}");
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// The draft head the release ships, beside a server's plan of the whole model on one GPU: its matrices at the level's layout, its blocks' experts among them, its norms and mixer as they are, and
/// the keys, values and pooled keys of its two blocks for every token the pools hold. Its guesses ride in the steps beside the rows each sequence holds, which the plan counts, and take no places for
/// the states after them: the n-gram embedding's have none. It never costs the plan a token of a context that was named; a GPU with less left has the plan without it, which says so, and `--no-draft`
/// leaves it out.
#[test]
fn the_releases_draft_head_is_planned_beside_a_server() {
    let (config, _) = recorded_release("Qwen4-35B-A3B");
    let (c, layout, ctx) = (mc(&config), crate::weights::Layout::Int4, 8192usize);
    let level = |words: &[&str]| {
        let a = args(&[&["serve", "Qwen/Qwen4-35B-A3B", "--context", "8192"], words].concat());
        sizing::level_of(&a, "Qwen/Qwen4-35B-A3B", "Qwen4-35B-A3B", layout, &c, None, None, Some(ctx)).unwrap_or_else(|r| panic!("{}", r.what))
    };
    assert!(level(&["--no-draft"]).head.is_none());
    let lv = level(&[]);
    let h = lv.head.clone().expect("a release with a head").expect("its bytes");
    // (two blocks of 256 experts of 2,048 x 512 at 4.x bits are 0.42 GiB; the rest of the head a tenth)
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    assert!((0.45..0.60).contains(&gib(h.weights)), "{:.3} GiB", gib(h.weights));
    assert!((1024..4096).contains(&h.per_token), "{} bytes a token", h.per_token);
    assert!(h.held_alone && h.held > 0 && h.experts, "{h:?}");
    let state = 128 << 20;
    for users in [1usize, 4] {
        let n = lv.needs(layout, users, false, true, 0);
        let least = (60..400u64).map(|x| x << 27).find(|&free| sizing::one_gpu(&n, free, Some(ctx), "g").is_ok()).expect("a GPU that holds the model");
        let (mut left, mut held) = (0, 0);
        for free in (0..24).map(|x| least + (x << 27)) {
            let p = sizing::one_gpu(&n, free, Some(ctx), "g").unwrap();
            let w = sizing::head_first(p.clone(), &n, &h, state, true);
            assert!(w.gpu_total() <= free && (w.context, w.users, w.weights) == (p.context, p.users, p.weights), "{free}: {w:?}");
            match &w.head {
                Head::Held(x) => {
                    assert!(w.notes == h.notes(users) && x.place == 0 && x.bytes >= h.weights && x.instead_of.is_none(), "{x:?}");
                    held += 1;
                }
                Head::Left(why) => {
                    assert!(held == 0 && w.kv == p.kv, "{why}");
                    left += 1;
                }
                Head::None => panic!("the plan says nothing of the head"),
            }
        }
        assert!(left > 0 && held > 0, "{users} users: left out {left} times, held {held} times");
    }
}

/// At the lossless level the release's draft head is beside a server's plan of the whole model on one GPU by the same rule: the users, their context and the weights are the plan's without it, the pools
/// that the engine makes of its bytes hold every user's whole context, and a GPU with less left says why it is left out. A run has none to say, two GPUs and `--no-draft` load none.
#[test]
fn the_lossless_level_has_the_releases_draft_head() {
    let (config, table) = recorded_release("Qwen4-35B-A3B");
    let c = mc(&config);
    let d = crate::runtime::describe::describe_config(&c).unwrap();
    let plan = |words: &[&str], gib: &[u64]| {
        let one = |(i, g): (usize, &u64)| Target {
            ordinal: i as i32,
            name: "NVIDIA H100 PCIe".into(),
            cc: (9, 0),
            total: 80 << 30,
            free: g << 27,
            host: None,
            cublas: None,
            rate: 0.0,
            own_host: None,
        };
        let devs: Vec<Target> = gib.iter().enumerate().map(one).collect();
        let words: Vec<&str> = [&words[..1], &["Qwen/Qwen4-35B-A3B", "--context", "8192"], &words[1..]].concat();
        sizing::size_dynamic(&args(&words), "Qwen4-35B-A3B", &table, None, &c, "Qwen4", &devs, Some(200 << 30), &|_| false)
    };
    for users in ["1", "4"] {
        let (mut left, mut held) = (0, 0);
        // (in eighths of a GiB)
        for free in 440..640u64 {
            let Ok(p) = plan(&["serve", "--users", users, "--no-draft"], &[free]) else { continue };
            assert_eq!(p.head, Head::None);
            let w = plan(&["serve", "--users", users], &[free]).unwrap_or_else(|r| panic!("{}", r.what));
            assert_eq!((w.context, w.users, w.weights, w.level), (p.context, p.users, p.weights, "penguin"), "{free}");
            assert!(w.gpu_total() <= w.free, "{free}: {} of {}", w.gpu_total(), w.free);
            match &w.head {
                Head::Held(x) => {
                    assert!(x.bytes > 1 << 30 && x.places > 0 && w.notes > 0, "{x:?}");
                    let most = w.context + w.chunk + 16;
                    let low = crate::dynamic::split::lowered_of(&c, most).unwrap();
                    let head = crate::dynamic::split::lowered_head(&d, most).unwrap().expect("its head, lowered");
                    let sr = crate::dynamic::SeqRoom::beside(&low, &head.rings, w.context, w.chunk);
                    let (keep, all) = (vec![None; sr.per.len()], sr.least.iter().map(|l| l * w.users).collect::<Vec<_>>());
                    let blocks =
                        crate::dynamic::pool_blocks(sr.pool_budget(w.users, w.kv, 0).saturating_sub(w.notes), &sr.per, &sr.covers, &keep, &all, &sr.least);
                    assert!(
                        blocks.iter().zip(&sr.covers).all(|(&b, &t)| b >= w.users * w.context.div_ceil(t)),
                        "{free}: {blocks:?} blocks of {:?} tokens",
                        sr.covers
                    );
                    assert!(w.text().contains("draft head"), "{}", w.text());
                    held += 1;
                }
                Head::Left(why) => {
                    assert!(held == 0 && w.kv == p.kv && why.starts_with("it takes "), "{why}");
                    left += 1;
                }
                Head::None => panic!("the plan says nothing of the head"),
            }
        }
        assert!(left > 0 && held > 0, "{users} users: left out {left} times, held {held} times");
    }
    assert_eq!(plan(&["run"], &[632]).unwrap().head, Head::None);
    let two = plan(&["serve"], &[360, 360]).unwrap();
    assert!(matches!(&two.head, Head::Left(why) if why == "the whole model is not on one GPU"), "{:?}", two.head);
}

/// Where a server's users share pools of fewer whole contexts than there are users, the release's draft head at the lossless level takes none of those contexts: the pools that the engine makes of the
/// plan's bytes hold as many with the head as without it, on every size of GPU.
#[test]
fn the_lossless_levels_draft_head_takes_no_shared_context() {
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let dir = model_dir("head-shares", "Qwen3.8-27B", &json::to_compact(q35.get("Qwen/Qwen3.8-27B").unwrap()));
    header_only_checkpoint(&dir, &qwen35_tensors("Qwen3.8-27B").unwrap());
    let table = crate::sizes::Table::from_dir(&dir).unwrap();
    let c = mc(&std::fs::read_to_string(dir.join("config.json")).unwrap());
    let d = crate::runtime::describe::describe_config(&c).unwrap();
    let plan = |words: &[&str], free: u64| {
        let gpu =
            Target { ordinal: 0, name: "NVIDIA RTX A6000".into(), cc: (8, 6), total: 96 << 30, free, host: None, cublas: None, rate: 0.0, own_host: None };
        let words: Vec<&str> = [&["serve", "Qwen/Qwen3.8-27B", "--context", "32768", "--users", "4"], words].concat();
        sizing::size_dynamic(&args(&words), "Qwen3.8-27B", &table, None, &c, "Qwen3.5", &[gpu], Some(200 << 30), &|_| false)
    };
    // (the whole contexts the pools of `p` hold, by the engine's own blocks: src/dynamic/rows.rs)
    let whole = |p: &LoadPlan, head: bool| {
        let most = p.context + p.chunk + 16;
        let low = crate::dynamic::split::lowered_of(&c, most).unwrap();
        let sr = match head {
            true => crate::dynamic::SeqRoom::beside(&low, &crate::dynamic::split::lowered_head(&d, most).unwrap().unwrap().rings, p.context, p.chunk),
            false => crate::dynamic::SeqRoom::of(&low, p.context, p.chunk),
        };
        let (keep, all) = (vec![None; sr.per.len()], sr.least.iter().map(|l| l * p.users).collect::<Vec<_>>());
        let blocks = crate::dynamic::pool_blocks(sr.pool_budget(p.users, p.kv, 0).saturating_sub(p.notes), &sr.per, &sr.covers, &keep, &all, &sr.least);
        blocks.iter().zip(&sr.covers).map(|(&b, &t)| b / p.context.div_ceil(t)).min().unwrap().min(p.users)
    };
    let (mut shared, mut beside, mut wrong) = (0, 0, Vec::new());
    for free in (330..640u64).map(|x| x << 27) {
        let Ok(p) = plan(&["--no-draft"], free) else { continue };
        let w = plan(&[], free).unwrap_or_else(|r| panic!("{}", r.what));
        if (p.users, p.context) != (4, 32768) {
            continue;
        }
        let (was, now) = (whole(&p, false), whole(&w, w.head.held().is_some()));
        shared += (was < 4) as usize;
        beside += (was < 4 && w.head.held().is_some()) as usize;
        if now < was || (w.users, w.context) != (p.users, p.context) {
            wrong.push(format!(
                "{:.3} GiB: {was} whole contexts without the head, {now} with it (cache {} and {})",
                free as f64 / (1u64 << 30) as f64,
                p.kv,
                w.kv
            ));
        }
    }
    std::fs::remove_dir_all(&dir).ok();
    assert!(wrong.is_empty(), "{} sizes:\n{}", wrong.len(), wrong.join("\n"));
    assert!(shared > 0 && beside > 0, "{shared} sizes where the users share, {beside} of them with the head");
}

/// The pools the engine makes of such a plan's bytes (src/dynamic/rows.rs `page`: less the users' states and each group's block 0, the head's rings among them) hold a whole context in every group,
/// the group of pooled keys too, whose block is as many tokens as its 16 entries stand for. A plan that is short of one block is refused only after the model is loaded. The head's block 0 counted as
/// 16 tokens, as it is where every row is a token's, is such a plan.
#[test]
fn the_pools_of_a_plan_with_the_draft_head_hold_a_whole_context() {
    let (config, _) = recorded_release("Qwen4-35B-A3B");
    let (c, layout) = (mc(&config), crate::weights::Layout::Int4);
    let d = crate::runtime::describe::describe_config(&c).unwrap();
    for ctx in [4096usize, 5000, 9216, 32768] {
        let a = args(&["serve", "Qwen/Qwen4-35B-A3B", "--context", &ctx.to_string()]);
        let lv = sizing::level_of(&a, "Qwen/Qwen4-35B-A3B", "Qwen4-35B-A3B", layout, &c, None, None, Some(ctx)).unwrap_or_else(|r| panic!("{}", r.what));
        let h = lv.head.clone().expect("a release with a head").expect("its bytes");
        for users in [1usize, 4, 16] {
            let n = lv.needs(layout, users, false, true, 0);
            let least = (60..400u64).map(|x| x << 27).find(|&free| sizing::one_gpu(&n, free, Some(ctx), "g").is_ok()).expect("a GPU that holds the model");
            // (from one whole context for all of them to one for each, and some room more)
            let more = (users * ctx) as u64 * (n.per_token + h.per_token) + (4u64 << 30);
            let short = |h: &sizing::HeadOf| -> (usize, Vec<String>) {
                let (mut held, mut short) = (0, Vec::new());
                for free in (0..=40).map(|x| least + more * x / 40) {
                    let p = sizing::head_first(sizing::one_gpu(&n, free, Some(ctx), "g").unwrap(), &n, h, 0, true);
                    if p.head.held().is_none() {
                        continue;
                    }
                    held += 1;
                    let most = p.context + lv.chunk + 16;
                    let low = crate::dynamic::split::lowered_of(&c, most).unwrap();
                    let head = crate::dynamic::split::lowered_head(&d, most).unwrap().expect("its head, lowered");
                    assert!(head.rings.iter().any(|r| r.ratio > 1), "{:?}", head.rings);
                    let sr = crate::dynamic::SeqRoom::beside(&low, &head.rings, p.context, lv.chunk);
                    let (keep, all) = (vec![None; sr.per.len()], sr.least.iter().map(|l| l * users).collect::<Vec<_>>());
                    let blocks =
                        crate::dynamic::pool_blocks(sr.pool_budget(users, p.kv, 0).saturating_sub(p.notes), &sr.per, &sr.covers, &keep, &all, &sr.least);
                    if blocks.iter().zip(&sr.covers).any(|(&b, &t)| b < p.context.div_ceil(t)) {
                        short.push(format!("{} tokens, {free} bytes free: {blocks:?} blocks of {:?} tokens", p.context, sr.covers));
                    }
                }
                (held, short)
            };
            let (held, missing) = short(&h);
            assert!(held > 0, "{users} users at {ctx}: no plan with the head");
            assert!(missing.is_empty(), "{users} users: {missing:?}");
            if users == 1 {
                assert!(
                    !short(&sizing::HeadOf { zero: 16 * h.per_token, ..h.clone() }).1.is_empty(),
                    "a head's block 0 of 16 tokens is not seen to be short at {ctx}"
                );
            }
        }
    }
}

/// The notes a server's sequences keep beside their recurrent states (`sizing::with_notes`) come after everything else the plan counts. Over GPUs from one that just holds the model to one with room to
/// spare, for a context that was asked and one that was not, guessed ahead and not: the plan with them is the plan without them in every other word; on a full GPU they are of the
/// conversations' room, an eighth of it at most, and the plan's bytes do not move; between the two they take what is left and the rest from there; and where there is enough left, all of it. The engine
/// decides the same of the same bytes (`SeqRoom::holds_notes`, which `Dyn::page` goes by); a plan that counts notes and has no bytes for them, and one that has the bytes and does not say so, are seen
/// not to agree with it. A plan with the model's draft head has counted the rows of its guesses with it (`with_head`), and nothing is added.
#[test]
fn the_notes_of_the_states_take_what_everything_else_leaves() {
    let (config, _) = recorded_release("Qwen4-35B-A3B");
    let (c, layout, users) = (mc(&config), crate::weights::Layout::Int4, 16usize);
    let name = "Qwen/Qwen4-35B-A3B";
    // (how many plans leave the notes no room, have them of the conversations' room, of what is left and of that, and of what is left alone)
    let (mut seen, mut planted, mut headed) = ([0usize; 4], 0, 0);
    for (ctx, more) in [(Some(2048usize), "--no-draft"), (Some(2048), ""), (Some(12_288), "--no-draft"), (None, "--no-draft"), (None, "")] {
        let asked = ctx.map(|c| c.to_string());
        let words: Vec<&str> =
            ["serve", name, "--users", "16", more].into_iter().filter(|w| !w.is_empty()).chain(asked.iter().flat_map(|c| ["--context", c.as_str()])).collect();
        let a = args(&words);
        let lv = sizing::level_of(&a, name, "Qwen4-35B-A3B", layout, &c, None, None, ctx).unwrap_or_else(|r| panic!("{}", r.what));
        let low = &lv.layers.as_ref().expect("its layers").low;
        let rings = lv.head.as_ref().map_or(Vec::new(), |h| h.as_ref().expect("its head").rings.clone());
        let notes = crate::dynamic::notes_planned(low, users, more.is_empty()).expect("a model whose states take notes");
        assert_eq!(notes == 179_863_552, !more.is_empty(), "{notes} bytes, {words:?}");
        // (nine rows a sequence, and sixteen with those of its guesses)
        let says = if more.is_empty() { "304 MiB of it for notes" } else { "171 MiB of it for notes" };
        let plan = |free: u64| sizing::lossy_plan_of(&a, "Qwen4-35B-A3B", layout, &c, free, "g", Some(0), &[], ctx, &lv).ok().filter(|p| p.experts.is_none());
        let least = (60..800u64).map(|x| x << 26).find(|&free| plan(free).is_some()).expect("a GPU that holds the model");
        for free in (0..=160u64).map(|x| least + (x << 25)) {
            let p = plan(free).expect("a larger GPU holds it too");
            let w = sizing::with_notes(&a, p.clone(), low, &rings);
            let said = format!("{words:?} on {free} bytes: {}", w.text());
            if p.head.held().is_some() {
                assert!(p.notes == notes && w == p && w.gpu_total() <= free, "{said}");
                headed += 1;
                continue;
            }
            assert!(p.notes == 0 && w.gpu_total() <= free.max(p.gpu_total()), "{said}");
            // (nothing is given up for them: the context, the users, the head, the work and the reserve are as they were)
            assert_eq!(LoadPlan { kv: p.kv, notes: 0, ..w.clone() }, p, "{said}");
            let sr = crate::dynamic::SeqRoom::beside(low, &[], w.context, w.chunk);
            let agrees = |w: &LoadPlan| sr.holds_notes(users, w.kv, notes) == (w.notes > 0);
            assert!(agrees(&w) && [0, notes].contains(&w.notes), "{said}");
            let (spare, more) = (free.saturating_sub(p.gpu_total()), w.kv - p.kv);
            // (what the conversations can never fill of the bytes the plan had: a group's last block may be more than the tokens the plan counts, or fewer)
            let (budget, whole) = (sr.pool_budget(users, p.kv, 0), sr.budget_of(users));
            let beside = budget.saturating_sub(whole);
            // (a full GPU: an eighth of the pools at most, as long as one whole context stays)
            if spare == 0 && beside == 0 && budget >= sr.budget_of(1) + notes {
                assert_eq!(w.notes > 0, notes <= budget / 8, "{said}");
            }
            match w.notes {
                0 => {
                    assert!(spare + beside < notes && more == 0, "{said}: {spare} bytes left, {budget} of the pools");
                    seen[0] += 1;
                }
                _ if more == 0 => {
                    assert!(spare == 0 || beside >= notes, "{said}");
                    seen[1] += 1;
                }
                _ => {
                    assert_eq!(more, spare.min(notes - beside), "{said}");
                    seen[if more + beside < notes { 2 } else { 3 }] += 1;
                    // (planted: counted and not given the bytes; given them and not said)
                    if notes > budget / 8 && beside == 0 {
                        assert!(!agrees(&LoadPlan { kv: p.kv, ..w.clone() }), "{said}");
                        planted += 1;
                    }
                    assert!(!agrees(&LoadPlan { notes: 0, ..w.clone() }), "{said}");
                }
            }
            assert_eq!(w.text().contains(says), w.notes > 0, "{said}");
            assert_eq!(w.json("m").contains(&format!("\"state_notes_bytes\":{notes}")), w.notes > 0, "{said}");
        }
    }
    assert!(seen.iter().all(|&n| n > 0) && planted > 0 && headed > 0, "{seen:?}, {planted} planted, {headed} with the head");
}

/// The token embedding of a model whose description reads it on the host is on the GPU where the plan leaves room for it, after everything else has its own (`sizing::with_embedding`). Over GPUs from
/// one that just holds the model to one with room to spare, for a context that was asked and one that was not, guessed ahead and not: it is there exactly where what is left holds its lossless
/// bytes, and the plan is then the plan without it in every other word: no user, token of context, note, place of a guess or byte of the reserve is given up for it. Not beside experts in the
/// computer's memory, nor over several GPUs.
#[test]
fn the_token_embedding_is_on_the_gpu_where_everything_else_leaves_room() {
    let (config, _) = recorded_release("Qwen4-35B-A3B");
    let (c, layout) = (mc(&config), crate::weights::Layout::Int4);
    let name = "Qwen/Qwen4-35B-A3B";
    let (mut there, mut not) = (0, 0);
    for (ctx, more) in [(Some(2048usize), "--no-draft"), (Some(2048), ""), (Some(12_288), ""), (None, "--no-draft"), (None, "")] {
        let asked = ctx.map(|c| c.to_string());
        let words: Vec<&str> =
            ["serve", name, "--users", "16", more].into_iter().filter(|w| !w.is_empty()).chain(asked.iter().flat_map(|c| ["--context", c.as_str()])).collect();
        let a = args(&words);
        let lv = sizing::level_of(&a, name, "Qwen4-35B-A3B", layout, &c, None, None, ctx).unwrap_or_else(|r| panic!("{}", r.what));
        let e = lv.embed.expect("an embedding read on the host, which its loader can hold on the GPU");
        let d = crate::runtime::describe::describe_config(&c).unwrap();
        let bf16 = 2 * d.shapes[&d.embed].iter().product::<usize>() as u64;
        // (lossless whatever the level: about two thirds of its bf16, not the level's quarter)
        assert!(e.stored == bf16 && lv.tables > e.stored && (0.65..0.76).contains(&(e.held as f64 / bf16 as f64)), "{e:?} of {bf16}");
        let low = &lv.layers.as_ref().expect("its layers").low;
        let rings = lv.head.as_ref().map_or(Vec::new(), |h| h.as_ref().expect("its head").rings.clone());
        let plan = |free: u64| {
            let p = sizing::lossy_plan_of(&a, "Qwen4-35B-A3B", layout, &c, free, "g", Some(0), &[], ctx, &lv).ok().filter(|p| p.experts.is_none())?;
            Some(sizing::with_notes(&a, p, low, &rings).with_tables(lv.tables))
        };
        let least = (60..800u64).map(|x| x << 26).find(|&free| plan(free).is_some()).expect("a GPU that holds the model");
        for free in (0..=160u64).map(|x| least + (x << 25)).chain([80 << 30, 400 << 30]) {
            let p = plan(free).expect("a larger GPU holds it too");
            let w = sizing::with_embedding(p.clone(), lv.embed);
            let said = format!("{words:?} on {free} bytes: {}", w.text());
            assert_eq!(w.embed > 0, p.gpu_total() + e.held <= free, "{said}");
            assert_eq!(w.text().contains("its token embedding ("), w.embed > 0, "{said}");
            assert_eq!(w.json("m").contains(&format!("\"embedding_on_gpu_bytes\":{}", e.held)), w.embed > 0, "{said}");
            if w.embed == 0 {
                assert_eq!(w, p, "{said}");
                not += 1;
                continue;
            }
            assert!(w.embed == e.held && w.weights_on_gpu() == p.weights_on_gpu() + e.held && w.gpu_total() <= free, "{said}");
            assert_eq!(LoadPlan { weights: p.weights, tables: p.tables, embed: 0, ..w.clone() }, p, "{said}");
            assert_eq!(p.tables - w.tables, e.stored, "{said}");
            there += 1;
        }
        // (the card it fits by a few MB and the one it just does not, found to a MB: on both the same users, context and all the rest as without it)
        let fits = |free: u64| sizing::with_embedding(plan(free).expect("a larger GPU holds it too"), lv.embed).embed > 0;
        let (mut no, mut yes) = (least, 400 << 30);
        assert!(!fits(no) && fits(yes), "{words:?}");
        while yes - no > 1 << 20 {
            let mid = no + (yes - no) / 2;
            *(if fits(mid) { &mut yes } else { &mut no }) = mid;
        }
        for (free, has) in [(yes, true), (no, false)] {
            let p = plan(free).unwrap();
            let w = sizing::with_embedding(p.clone(), lv.embed);
            let left = free as i64 - (p.gpu_total() + e.held) as i64;
            assert!((w.embed > 0) == has && (left >= 0) == has && left.abs() < 4 << 20, "{words:?}: {left} bytes left of {free}: {}", w.text());
            assert_eq!((w.users, w.context, w.kv, w.notes, w.guesses, w.level), (p.users, p.context, p.kv, p.notes, p.guesses, p.level), "{}", w.text());
            assert!(ctx.is_none_or(|c| w.context == c) && w.users == 16, "{}", w.text());
        }
        // (nor is it moved twice, or without its bytes among the tables' of the host)
        let w = sizing::with_embedding(plan(400 << 30).unwrap(), lv.embed);
        assert_eq!(sizing::with_embedding(LoadPlan { tables: e.stored - 1, ..w.clone() }, lv.embed).tables, e.stored - 1);
    }
    assert!(there > 100 && not > 100, "{there} with it on the GPU, {not} without");
    // (the whole way, of a machine: on a GPU with room, and not where the experts are in the computer's memory)
    let (config, table) = recorded_release("Qwen4-35B-A3B");
    let dir = model_dir("qwen4-embed", "Qwen4-35B-A3B", &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let fit = |level: &str, machine: &str| {
        let words = ["fit".to_string(), format!("{}:{level}", dir.display()), "--machine".into(), machine.into(), "--context".into(), "8192".into()];
        fit_report(&crate::args::Args::from(words)).unwrap_or_else(|r| panic!("{level} on {machine}: {}", r.what))
    };
    let f = fit("wren", "h100");
    assert!(f.json["embedding_on_gpu_bytes"].as_u64().is_some_and(|b| b > 500 << 20) && f.text.contains("its token embedding ("), "{}", f.text);
    let f = fit("kestrel", "rtx4080s");
    assert!(!f.json["experts"].is_null() && f.json["embedding_on_gpu_bytes"].is_null(), "{}", f.text);
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// The copies in bf16 of a model's smaller matrices (`sizing::with_copies`): two bytes for each weight of the matrices of its layers and of its shared experts that the products of whole rows take, and none of the tile's, the
/// embedding's, the head's or a routed expert's. A plan has all of them where what everything else leaves free holds them, and is then the plan without them in every other word; where they are a byte too many, for a model
/// whose experts are in the computer's memory, or for one across GPUs, it has none.
#[test]
fn the_smaller_matrices_are_copied_where_everything_else_leaves_room() {
    let (config, _) = recorded_release("Qwen4-35B-A3B");
    let (c, name) = (mc(&config), "Qwen/Qwen4-35B-A3B");
    let a = args(&["serve", name, "--users", "16", "--context", "8192"]);
    let level = |layout| sizing::level_of(&a, name, "Qwen4-35B-A3B", layout, &c, None, None, Some(8192)).unwrap_or_else(|r| panic!("{}", r.what));
    let lv = level(crate::weights::Layout::Int4);
    // (the output of each layer's mixer, 2,048 x 4,096, and its shared expert's two, 1,024 x 2,048 and 2,048 x 512)
    let layers = c.layers().unwrap() as u64;
    let bytes = |rows: u64, cols: u64| 2 * rows * cols;
    assert_eq!((layers, lv.copies), (40, layers * (bytes(2048, 4096) + bytes(1024, 2048) + bytes(2048, 512))));
    // (whatever the block layout; the lossless one has none of these products)
    assert_eq!(level(crate::weights::Layout::Int6).copies, lv.copies);
    let plan = |free: u64| {
        sizing::lossy_plan_of(&a, "Qwen4-35B-A3B", crate::weights::Layout::Int4, &c, free, "g", Some(0), &[], Some(8192), &lv)
            .ok()
            .filter(|p| p.experts.is_none())
    };
    let least = (60..800u64).map(|x| x << 26).find(|&free| plan(free).is_some()).expect("a GPU that holds the model");
    let (mut with, mut without) = (0, 0);
    for free in (0..=80u64).map(|x| least + (x << 25)).chain([80 << 30, 400 << 30]) {
        let p = plan(free).expect("a larger GPU holds it too");
        for (free, has) in [(p.gpu_total() + lv.copies, true), (p.gpu_total() + lv.copies - 1, false), (p.free, p.free >= p.gpu_total() + lv.copies)] {
            let p = LoadPlan { free, ..p.clone() };
            let w = sizing::with_copies(p.clone(), lv.copies);
            let said = w.text();
            assert_eq!(
                (w.copies, w.weights_on_gpu(), w.gpu_total()),
                if has { (lv.copies, p.weights_on_gpu() + lv.copies, p.gpu_total() + lv.copies) } else { (0, p.weights_on_gpu(), p.gpu_total()) },
                "{said}"
            );
            assert_eq!(LoadPlan { copies: 0, ..w.clone() }, p, "{said}");
            assert_eq!(said.contains("its smaller matrices once more in 16 bits ("), has, "{said}");
            assert_eq!(w.json("m").contains(&format!("\"unpacked_copies_bytes\":{}", lv.copies)), has, "{said}");
            *(if has { &mut with } else { &mut without }) += 1;
        }
        assert_eq!(sizing::with_copies(p.clone(), 0), p);
    }
    assert!(with > 80 && without > 80, "{with} with them, {without} without");
}

/// Where a plan counts no notes (`sizing::with_notes`): `run`, one user without guesses, two models on one GPU, and a model none of whose states a step moves; and the whole way, of a machine, `serve`
/// at the context the graph of many short conversations has. With guesses, which ride in the steps beside held rows alone, for one user too, and with the rows of up to seven guesses.
#[test]
fn the_notes_of_the_states_are_a_servers_of_several_users() {
    let (config, table) = recorded_release("Qwen4-35B-A3B");
    let dir = model_dir("qwen4-notes", "Qwen4-35B-A3B", &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let model = format!("{}:wren", dir.to_str().unwrap());
    let plan = |words: &[&str]| planned(&args(words)).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan");
    for (users, notes) in [("1", 0), ("2", 22_482_944), ("16", 179_863_552)] {
        let words = ["serve", &model, "--machine", "a6000", "--context", "2048", "--users", users];
        let (guessed, plain) = (plan(&words), plan(&[&words[..], &["--no-draft"]].concat()));
        assert_eq!(plain.notes, notes, "{users} users: {}", plain.text());
        // (a sequence's 16 rows in place of 9, and 24 of a server's only one, each user's rounded up to 256 bytes)
        let users = users.parse::<u64>().unwrap();
        let rows = if users == 1 { 24 } else { 16 };
        assert!((users * 11_241_472 * rows).abs_diff(guessed.notes * 9) <= users * rows * 256, "{users} users: {}", guessed.text());
    }
    // (the release's own weights, whose plan says its GPU's bytes: the notes among them, and with its draft head the rows of its guesses, the head's own bytes and its keys and values)
    let penguin = model.replace(":wren", ":penguin");
    let at = |users: &str, more: &[&str]| plan(&[&["serve", &penguin, "--machine", "h100", "--context", "2048", "--users", users][..], more].concat());
    let on_gpu = |p: &LoadPlan| p.spread.as_ref().map(|s| s.stage_bytes[0]).expect("its GPU's bytes");
    let (lossless, one) = (at("16", &["--no-draft"]), at("1", &["--no-draft"]));
    assert!(lossless.notes == 179_863_552 && one.notes == 0 && on_gpu(&lossless) >= on_gpu(&one) + lossless.notes, "{}", lossless.text());
    let guessed = at("16", &[]);
    let head = guessed.head.held().expect("its draft head").bytes;
    assert!((16 * 11_241_472 * 16u64).abs_diff(guessed.notes * 9) <= 16 * 16 * 256, "{}", guessed.text());
    assert_eq!(on_gpu(&guessed) - on_gpu(&lossless), head + guessed.kv - lossless.kv, "{}", guessed.text());
    assert_eq!(plan(&["run", &model, "--machine", "a6000", "--context", "2048"]).notes, 0);
    // (of two models on one GPU the first has none for its states alone; the rows of a head's guesses are counted with the head, as its weights are)
    let first = ["serve", &model, "--machine", "a6000", "--context", "2048", "--users", "16", "--with", "m"];
    let (guessed, plain) = (plan(&first), plan(&[&first[..], &["--no-draft"]].concat()));
    assert!(plain.notes == 0 && guessed.notes > 0 && guessed.head.held().is_some(), "{}, and {}", plain.text(), guessed.text());
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}
