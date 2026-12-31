//! Codes packs and the Ibis server: the plan a pack's mode makes, the sidecars, the batch prefill switch.
//! A part of src/plan.rs's tests (`plan::tests`), kept in a file of its own.

use super::*;

/// The release's codes packs beside its shapes (its config and its files' headers) at the hummingbird level (`ExpertCache::Codes`): `fit` plans the RTX 4080
/// SUPER (16 GB) and the L4 (24 GB) with each pack (precise-v2, best-v2, fast) on one GPU, the always-on matrices and places a layer of the pack's largest
/// expert on it, every expert of the model's layers in the computer's memory as the pack's files mapped (the L4's 14 GiB free holds part of them, the files the
/// rest), within the GPU's free memory; the plan `run` loads (one GPU, its places, the pack's bytes beside: `split::open_plan`). Penguin, every expert on the
/// GPU, stays refused there, and with no level asked `fit` takes the hummingbird level.
#[test]
fn the_newest_qwen_familys_packs_are_planned_on_16_and_24_gb_cards() {
    let text = fixture("qwen4x_config.json");
    let nl = crate::dynamic::split::config_num(&text, "num_hidden_layers").unwrap();
    let dir = model_dir("qx-packs", "Qwen3.8-Flash-Next", &text);
    header_only_checkpoint(&dir, &fixture("qwen4x_tensors.json"));
    let hb = format!("{}:hummingbird", dir.to_str().unwrap());
    for pack in ["precise-v2", "best-v2", "fast"] {
        release_pack(&dir.join("pack"), pack);
        let cb = crate::cb_pack::CbPack::open_dims(&dir.join("pack"), 2560, 640).unwrap();
        let (place, held) = ((0..nl).map(|l| cb.place_bytes(l)).max().unwrap() as u64, (0..nl).map(|l| cb.layer_bytes(l) as u64).sum::<u64>());
        for machine in ["rtx4080s", "l4"] {
            let f = planned(&args(&["fit", &hb, "--machine", machine])).unwrap();
            let p = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{pack} on {machine}: {:?}", f.refusal));
            let (sp, c) = (p.spread.as_ref().unwrap(), p.experts.unwrap());
            let m = Machine::preset(machine).unwrap();
            assert_eq!(
                (p.family, p.level, sp.devices.as_slice(), sp.cuts.len(), sp.experts_per_layer),
                ("Qwen3.8-Flash-Next", "hummingbird", &[0][..], 0, 512)
            );
            assert!(c.slots >= 1 && c.slots < 512 && sp.places == [c.slots], "{pack} on {machine}: {} places a layer", c.slots);
            assert_eq!((sp.host_bytes, sp.gpu_bytes - (nl * c.slots) as u64 * place), (held, p.weights - held - p.tables), "{pack} on {machine}");
            assert!(p.gpu_total() <= p.free && p.free == m.devices[0].free, "{pack} on {machine}: {p:?}");
            // (one more place a layer does not fit)
            assert!(p.gpu_total() + nl as u64 * place > p.free, "{pack} on {machine}: room for more places");
            assert_eq!(
                c.ram,
                held.min(host_holds(m.ram_free - margin_of(Some(m.ram_total), None))),
                "{pack} on {machine}: the computer's memory holds what it can"
            );
            eprintln!(
                "{pack} on {machine}: {} places a layer of {:.2} MB, {:.2} GiB on the GPU of {:.2} free, {:.2} GiB of experts ({:.2} in memory)",
                c.slots,
                place as f64 / 1e6,
                (p.gpu_total() - p.reserve) as f64 / (1u64 << 30) as f64,
                p.free as f64 / (1u64 << 30) as f64,
                held as f64 / (1u64 << 30) as f64,
                c.ram as f64 / (1u64 << 30) as f64
            );
            let penguin = planned(&args(&["fit", &format!("{}:penguin", dir.to_str().unwrap()), "--machine", machine])).unwrap();
            assert!(penguin.refusal.is_some_and(|r| r.what.contains("needs about")), "{pack} on {machine}: penguin planned");
            let any = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap();
            assert_eq!(any.plan.chosen.map(|c| c.level), Some("hummingbird"), "{pack} on {machine}");
        }
    }
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// A GPU of `gib` GiB free, numbered `ordinal`, in a computer of `host` bytes free.
pub(super) fn free_gpu(ordinal: i32, gib: u64, host: u64) -> Target {
    Target {
        ordinal,
        name: format!("GPU of {gib} GiB"),
        cc: (8, 9),
        total: gib << 30,
        free: gib << 30,
        host: Some(host),
        cublas: None,
        rate: 0.0,
        own_host: None,
    }
}

/// A codes pack's plan is the one expert-cache rule's (`expert_cache_with` of the pack's source, `codes_experts`, as every other source's): `run`'s places
/// are the rule's on the GPU's room past its floor and the scratch, beside the users' keys, values and states; a computer whose memory holds less than a
/// token's experts in every layer is refused by the rule in words (the plan's own rule planned it, reading every expert from the disk); over two GPUs named
/// (Ibis's server's `--gpus 0,1`) the rule cuts the layers where one GPU leaves fewer places, each part its own places and its share of one sequence; the
/// cut and the places asked (`--split`, `--places`) are held, or refused in the plan's words.
#[test]
fn a_codes_packs_plan_is_the_one_expert_cache_rules() {
    let (dir, c, table, pack) = qx_release("qx-rule");
    let row = crate::support::row_named("Qwen3.8-Flash-Next").unwrap();
    let name = "Qwen3.8-Flash-Next";
    let nl = c.num("num_hidden_layers").unwrap();
    let host = 64u64 << 30;
    let l4 = [free_gpu(0, 22, host)];
    let p = sizing::codes_plan(&args(&["serve", name, "--users", "4"]), name, &table, &c, row, &pack, &l4, Some(host)).unwrap();
    let cb = crate::cb_pack::CbPack::open_dims(&pack, 2560, 640).unwrap();
    let src = sizing::codes_experts(&crate::dynamic::tables::off_gpu(&table, &c).0, &c, &cb, nl, crate::dynamic::split::TIERED_PCT, None).unwrap();
    let mut kv = vec![0; nl];
    kv[0] = p.kv;
    // (the GPU's room past its floor, the scratch and its vision tower's room for an image, #996)
    let tower = sizing::tower_room(&crate::runtime::describe::describe_config(&c).unwrap(), &c);
    let room = [(0, (22u64 << 30) - CONTEXT_FLOOR - sizing::CACHE_SCRATCH - tower)];
    let ask = sizing::CacheAsk { least: Some(1), ..Default::default() };
    let rule = sizing::expert_cache_with(&src, ask, &room, &kv, Some(host)).unwrap();
    let sp = p.spread.as_ref().unwrap();
    assert_eq!((p.users, &sp.places, &sp.cuts, rule.cuts.len()), (4, &rule.places, &Vec::new(), 0));
    assert!(p.gpu_total() <= p.free && rule.places[0] > 1 && rule.places[0] < 512, "{p:?}");
    // (a computer of too little memory for a token's experts in every layer: the rule refuses it)
    let r = sizing::codes_plan(&args(&["run", name]), name, &table, &c, row, &pack, &l4, Some(HOST_MARGIN + (1 << 20))).unwrap_err();
    assert!(r.what.contains("keeps at least") && r.what.contains("in the computer's memory"), "{r:?}");
    // (two GPUs of 8 GiB named: the layers cut over them by the rule, each part its places, one sequence at a time)
    let ask = |split: Option<Vec<usize>>, places: Option<usize>| sizing::CodesAsk {
        ctx: 8192,
        users: 4,
        served: true,
        chunk: 1024,
        layout: crate::weights::Layout::Int4,
        hi: None,
        sides: Vec::new(),
        cut: true,
        split,
        places,
        host_memory: None,
    };
    let two = [free_gpu(0, 8, host), free_gpu(1, 8, host)];
    let plan = |k: &sizing::CodesAsk| sizing::codes_plan_with(name, &table, &c, row, &pack, &two, Some(host), k);
    let cut = plan(&ask(None, None)).unwrap();
    let s = cut.spread.as_ref().unwrap();
    assert!(s.cuts.len() == 1 && s.devices == [0, 1] && s.places.len() == 2 && s.places.iter().all(|&x| x >= 1), "{s:?}");
    assert!(cut.users == 1 && cut.layout == crate::weights::Layout::Int4 && cut.gpu_total() <= cut.free && cut.free == 16 << 30, "{cut:?}");
    // (the cut asked and the places asked held; more places than the GPUs hold refused in the plan's words)
    let at = plan(&ask(Some(vec![30]), Some(3))).unwrap();
    assert_eq!((at.spread.as_ref().unwrap().cuts.clone(), at.spread.as_ref().unwrap().places.clone()), (vec![30], vec![3, 3]));
    let r = plan(&ask(None, Some(500))).unwrap_err();
    assert!(r.what.contains("no room for 500 places a layer"), "{r:?}");
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// GLYD_ENGINE_BATCH_PREFILL (a product's switch: at 0 prompts run one a pass and no finished sequence is kept) is read in one place, which the engine's
/// steps, the plan's sequences and the checks share (`dynamic::batch_prefill`): `fit --users 8` plans what `serve --users 8` does with it at 0 and at 1,
/// and each sequence's states have a copy at its mark at 1 alone. On a model with states, the release's shapes with its codes pack (planned as `glyd serve`
/// and Ibis's server plan it).
#[test]
fn fit_and_serve_plan_alike_with_the_batch_prefill_switch_at_0_and_1() {
    let (dir, c, table, pack) = qx_release("qx-switch");
    let row = crate::support::row(crate::support::Family::FlashNext);
    let host = 64u64 << 30;
    let devs = [free_gpu(0, 22, host)];
    let model = dir.to_str().unwrap();
    let plan = |cmd: &str, on: bool| {
        crate::dynamic::BATCH_PREFILL_ASKED.with(|a| a.set(Some(on)));
        let a = args(&[cmd, model, "--users", "8", "--context", "4096"]);
        let p = sizing::codes_plan(&a, "m", &table, &c, row, &pack, &devs, Some(host));
        crate::dynamic::BATCH_PREFILL_ASKED.with(|a| a.set(None));
        p.unwrap_or_else(|r| panic!("{cmd} at {on}: {}", r.what))
    };
    let (off, on) = (plan("serve", false), plan("serve", true));
    assert_eq!(plan("fit", false), off, "the switch at 0");
    assert_eq!(plan("fit", true), on, "the switch at 1");
    assert_eq!((off.users, on.users), (8, 8));
    assert!(off.kv < on.kv, "the marks' copies at 1 alone: {} and {}", off.kv, on.kv);
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// Ibis's server (`qwenserve`) loads by its plan (`qwen4x::serve_plan`, the planned route's rule): its users and context, the always-on matrices at its
/// level (four bits: more places than the lossless layout leaves on the same GPU), `--places` held; a GPU named twice shares its memory between its two
/// parts; a GPU too small, and a cut that does not name a layer for each GPU after the first, refused in words.
#[test]
fn ibis_server_loads_by_its_plan() {
    let (dir, _, _, pack) = qx_release("qx-serve");
    let host = 64u64 << 30;
    let words = |more: &[&str]| -> crate::args::Args {
        let mut w = vec!["qwenserve", dir.to_str().unwrap(), pack.to_str().unwrap(), "--port", "8080"];
        w.extend(more);
        args(&w)
    };
    let serve_for = |users: usize, a: &crate::args::Args, devs: &[Target], layout: crate::weights::Layout| {
        let form = crate::dynamic::qwen4x::Form { mode: crate::qwen4x::PackMode::Precise, sides: Vec::new(), layout, hi: None };
        crate::dynamic::qwen4x::serve_plan(&dir, &ModelConfig::load(&dir).unwrap(), &pack, &form, a, (32768, users, 1024), devs, Some(host))
    };
    let serve = |a: &crate::args::Args, devs: &[Target], layout: crate::weights::Layout| serve_for(4, a, devs, layout);
    let l4 = [free_gpu(0, 22, host)];
    let p = serve(&words(&[]), &l4, crate::weights::Layout::Int4).unwrap();
    let sp = p.spread.as_ref().unwrap();
    assert_eq!((p.users, p.context, p.chunk, p.layout, p.level, sp.cuts.len()), (4, 32768, 1024, crate::weights::Layout::Int4, "hummingbird", 0));
    assert!(p.gpu_total() <= p.free && sp.places[0] >= 1, "{p:?}");
    let lossless = serve(&words(&[]), &l4, crate::weights::Layout::Tiered).unwrap();
    assert!(lossless.spread.as_ref().unwrap().places[0] < sp.places[0], "{lossless:?}");
    let held = serve(&words(&["--places", "7"]), &l4, crate::weights::Layout::Int4).unwrap();
    assert_eq!(held.spread.as_ref().unwrap().places, [7]);
    // (sixteen users, past the release's eight: the plan holds them where the GPU does (a 48 GiB one), and names the most a 22 GiB one holds)
    assert_eq!(serve_for(16, &words(&[]), &[free_gpu(0, 48, host)], crate::weights::Layout::Int4).unwrap().users, 16);
    let r = serve_for(16, &words(&[]), &l4, crate::weights::Layout::Int4).unwrap_err().msg;
    assert!(r.contains("Ask for fewer users (--users "), "{r}");
    // (one GPU named twice: two parts, each half of its memory past the floor)
    let twice = serve(&words(&["--split", "24"]), &[free_gpu(0, 22, host), free_gpu(0, 22, host)], crate::weights::Layout::Int4).unwrap();
    let t = twice.spread.as_ref().unwrap();
    assert!(t.cuts == [24] && t.devices == [0, 0] && twice.users == 1 && twice.free == 22 << 30 && twice.gpu_total() <= twice.free, "{twice:?}");
    // (two GPUs with none named, as `http` plans with none named: the model whole on the one with the most room, GPU 1 here, as `fit` and `serve` plan the
    // pack; on a machine of two RTX A6000s `qwenserve` planned on GPU 0 and `fit` on GPU 1, 2026-11-26)
    let two = [free_gpu(0, 22, host), free_gpu(1, 40, host)];
    let both = serve(&words(&[]), &two, crate::weights::Layout::Int4).unwrap();
    let b = both.spread.as_ref().unwrap();
    assert!(b.cuts.is_empty() && b.devices == [1] && both.free == 40 << 30, "{both:?}");
    assert_eq!(serve(&words(&["--gpus", "0,1"]), &two, crate::weights::Layout::Int4).unwrap().spread.unwrap().devices.len(), 2, "named: cut over both");
    // (too small a GPU, and a cut of no layer for the second GPU: refused in words)
    let r = serve(&words(&[]), &[free_gpu(0, 2, host)], crate::weights::Layout::Int4).unwrap_err().msg;
    assert!(r.contains("no room for a place a layer for its experts") && r.contains("Ask for less context"), "{r}");
    let r = serve(&words(&["--split", "24"]), &l4, crate::weights::Layout::Int4).unwrap_err().msg;
    assert!(r.contains("--split 24: 0 first layers in order"), "{r}");
    // (a GPU that holds one user's context and places but not four's: the refusal names the most users it holds)
    let int4 = crate::weights::Layout::Int4;
    let g = (2..24).find(|&g| serve_for(1, &words(&[]), &[free_gpu(0, g, host)], int4).is_ok()).unwrap();
    let four = (g..24).find(|&g| serve(&words(&[]), &[free_gpu(0, g, host)], int4).is_ok()).unwrap();
    assert!(four > g, "one user and four fit from {g} GiB");
    let r = serve(&words(&[]), &[free_gpu(0, four - 1, host)], int4).unwrap_err().msg;
    assert!(r.contains("Ask for fewer users (--users "), "{r}");
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// Ibis's server's `--hi` is planned where the loader puts it (`Placing::hi`): the release's attention blocks' own matrices and its LM head
/// (`Described::attention_and_head`: the head and each full-attention layer's q, k, v, o and indexer products, nothing of a Gated DeltaNet layer, a gated
/// residual or the experts) at the second layout's share of their bf16 bytes, every other at the layout's; the default form's plan (four bits, five for
/// those) holds those bytes more and no more places than four bits alone. The plan opens the sidecars the form names (`--no-side`: none).
#[test]
fn ibis_server_plans_its_second_layout_and_sidecars() {
    use crate::weights::Layout::{Int4, Int5};
    let (dir, c, table, pack) = qx_release("qx-hi");
    let (nl, every) = (c.num("num_hidden_layers").unwrap(), c.num("full_attention_interval").unwrap());
    let names = crate::runtime::describe::describe_config(&c).unwrap().attention_and_head();
    let products: Vec<&String> = names.iter().filter(|n| n.ends_with("_proj.weight") || *n == "lm_head.weight").collect();
    assert_eq!(products.len(), nl / every * 5 + 1, "{products:?}");
    assert!(names.contains("lm_head.weight") && names.iter().all(|n| n == "lm_head.weight" || n.contains(".self_attn.")), "{names:?}");
    let cb = crate::cb_pack::CbPack::open_dims(&pack, 2560, 640).unwrap();
    let on_gpu = crate::dynamic::tables::off_gpu(&table, &c).0;
    let (p4, p5) = (sizing::layout_pct(Int4), sizing::layout_pct(Int5));
    let always = |hi| {
        let s = sizing::codes_experts(&on_gpu, &c, &cb, nl, p4, hi).unwrap();
        s.dense.iter().sum::<u64>() + s.base
    };
    let matrix = |r: &crate::sizes::Row| r.dtype == "BF16" && r.shape.len() == 2 && r.shape.iter().all(|&d| d >= 256);
    let more: u64 = on_gpu.rows.iter().filter(|r| names.contains(&r.name) && matrix(r)).map(|r| r.bytes * p5 / 100 - r.bytes * p4 / 100).sum();
    assert!(more > 100 << 20 && always(Some((p5, &names))) == always(None) + more, "{more}");
    let host = 64u64 << 30;
    let a = args(&["qwenserve", dir.to_str().unwrap(), pack.to_str().unwrap(), "--port", "8080"]);
    let plan = |hi, sides: Vec<std::path::PathBuf>| {
        let form = crate::dynamic::qwen4x::Form { mode: crate::qwen4x::PackMode::Fast, sides, layout: Int4, hi };
        crate::dynamic::qwen4x::serve_plan(&dir, &c, &pack, &form, &a, (32768, 4, 1024), &[free_gpu(0, 22, host)], Some(host)).unwrap()
    };
    let (with, without) = (plan(Some(Int5), Vec::new()), plan(None, Vec::new()));
    assert_eq!(with.weights, without.weights + more);
    assert!(with.spread.as_ref().unwrap().places[0] <= without.spread.as_ref().unwrap().places[0]);
    // (the Monitor's places, as v0.34.2's server gave them: the plan's places a layer and their GB, a place the pack's largest expert)
    let form = crate::dynamic::qwen4x::Form { mode: crate::qwen4x::PackMode::Fast, sides: Vec::new(), layout: Int4, hi: Some(Int5) };
    let sp = with.spread.as_ref().unwrap();
    let (gb, per) = crate::dynamic::qwen4x::monitor_places(sp, &c, &pack, &form).unwrap();
    let place = (0..nl).map(|l| cb.place_bytes(l)).max().unwrap();
    assert!(per == sp.places[0] && per > 0 && (gb - (per * nl * place) as f64 / 1e9).abs() < 1e-9, "{gb} GB, {per} a layer");
    // (a sidecar the form names is opened: one that is not there is refused, none is the pack's own)
    let r = crate::dynamic::qwen4x::serve_plan(
        &dir,
        &c,
        &pack,
        &crate::dynamic::qwen4x::Form { mode: crate::qwen4x::PackMode::Fast, sides: vec![pack.join("hot")], layout: Int4, hi: None },
        &a,
        (32768, 4, 1024),
        &[free_gpu(0, 22, host)],
        Some(host),
    );
    assert!(r.unwrap_err().msg.contains("meta.json"));
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}
