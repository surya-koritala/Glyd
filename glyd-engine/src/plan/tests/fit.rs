//! `fit` and `run` alike: the ladder of levels, the machine read, users and context, the JSON, the calculator and intake.
//! A part of src/plan.rs's tests (`plan::tests`), kept in a file of its own.

use super::*;

/// A GPU that is there and could not be read (no context can be made on one whose memory another program holds) is that error, which `fit` refuses in `run`'s words:
/// it was a computer with no GPU, whose plan is the CPU backend's. No driver, or one that shows no GPU, is such a computer.
#[test]
fn a_gpu_that_cannot_be_read_is_not_a_computer_without_one() {
    use crate::ffi::{cu, Error, Kind};
    let full = cu("cuDevicePrimaryCtxRetain", 2).unwrap_err();
    let e = gpus_read(Err(full.clone())).unwrap_err();
    assert_eq!(e, full);
    let r = crate::cli::unusable(&e);
    assert!(r.what.starts_with("the GPU cannot be used: ") && r.fix.contains("Another program holds the GPU's memory"), "{} {}", r.what, r.fix);
    assert_eq!(crate::cli::unusable(&cu("cuInit", 999).unwrap_err()).fix, "Check that nvidia-smi shows it");
    for kind in [Kind::NoDriver, Kind::NoGpu] {
        assert!(gpus_read(Err(Error::of(kind, "none"))).unwrap().is_empty());
    }
}

#[test]
fn the_ladder_picks_lossless_then_lossy_then_experts_in_ram() {
    let q9 = qwen35("Qwen/Qwen3.5-9B");
    // a 24 GB card holds the 9B lossless; an 8 GB laptop card takes a lossy level, and says the driver is too old today
    let p = plan(&q9, &Machine::preset("rtx4090").unwrap(), Ask::default());
    assert_eq!((chosen(&p).level, chosen(&p).placement.clone()), ("penguin", Some(Placement::Gpu(0))));
    let p = plan(&q9, &Machine::preset("rtx4060-laptop").unwrap(), Ask::default());
    // (the lossy engines keep 2 GiB of an 8 GB card: linnet's 5.8 GiB of weights do not fit beside them, so only wren does)
    assert!(chosen(&p).level != "penguin" && p.options[0].why.is_some(), "{p:?}");
    // (the preset's driver is CUDA 12's: a build with CUDA 13's kernels alone says what it needs; one with CUDA 12's runs on it)
    assert_eq!(p.notes.iter().any(|n| n.contains("the engine's kernels need CUDA 13.0 (driver 580 or newer)")), !crate::machine::KERNELS12, "{:?}", p.notes);
    // the large dense shape lossless on one 48 GB card (its bf16 needs two); two 24 GB cards hold it at kestrel, split; one 24 GB card at a lower level
    let q32 = Shape::from_config(DENSE_64L).unwrap();
    let p = plan(&q32, &Machine::preset("a6000").unwrap(), Ask::default());
    assert_eq!((chosen(&p).level, chosen(&p).placement.clone()), ("penguin", Some(Placement::Gpu(0))));
    let p = plan(&q32, &Machine::preset("2x3090").unwrap(), Ask::default());
    assert_eq!((chosen(&p).level, chosen(&p).placement.clone()), ("kestrel", Some(Placement::Split(vec![0, 1]))));
    // (one 24 GB card: only wren holds it)
    let p = plan(&q32, &Machine::preset("rtx4090").unwrap(), Ask::default());
    assert_eq!(chosen(&p).level, "wren");
    // the 180B MoE fits no 16 GB card at any level but in RAM; on eight H100s it is lossless, split
    let qx = Shape::from_config(&fixture("qwen4x_config.json")).unwrap();
    let p = plan(&qx, &Machine::preset("rtx4080s").unwrap(), Ask::default());
    assert!(matches!(chosen(&p).placement, Some(Placement::ExpertsInRam { .. })) && chosen(&p).level == "hummingbird", "{p:?}");
    let p = plan(&qx, &Machine::preset("8xh100").unwrap(), Ask::default());
    assert!(chosen(&p).level == "penguin" && matches!(chosen(&p).placement, Some(Placement::Gpu(_) | Placement::Split(_))));
    // the context is the most that fits, to 32,768 (or what is asked); a machine with no GPU plans the CPU backend: the lossless level alone, every
    // weight in its memory, at its own context (src/runtime/cpu.rs `CPU_CTX`), no speed predicted
    assert_eq!(chosen(&plan(&q9, &Machine::preset("rtx4090").unwrap(), Ask::default())).context, TARGET_CTX);
    let none = Machine {
        name: "cpu".into(),
        devices: vec![],
        ram_free: 64 << 30,
        ram_total: 64 << 30,
        ram_bandwidth: 80.0,
        cores: 16,
        arch: "x86_64".into(),
        peer: true,
        pairs: vec![],
    };
    let p = plan(&q9, &none, Ask::default());
    let c = chosen(&p);
    assert_eq!((c.level, c.placement.clone(), c.context, c.unmodelled), ("penguin", Some(Placement::Cpu), crate::runtime::cpu::CPU_CTX, Some(CPU_UNMODELLED)));
    // (the lossy levels fit too, their packs decoded to bf16, held twice while they load; hummingbird is the GPU's)
    for o in p.options.iter().filter(|o| o.level != "penguin") {
        match o.level {
            "hummingbird" => assert_eq!(o.why.as_deref(), Some(CPU_NO_HUMMINGBIRD)),
            _ => assert!(o.why.is_none() && o.placement == Some(Placement::Cpu) && o.weights == c.weights, "{o:?}"),
        }
    }
}

/// The CPU backend's plan (`cpu_fit`): its weights two bytes a parameter, its keys and values in f32 for the context, the server's own and the margin
/// kept for the system; the context asked alone, else 8,192 and the shorter ones that fit; refused in words, naming the parts, where none does.
/// `--device` is cpu, gpu or metal, another word refused.
#[test]
fn the_cpu_backend_plans_in_the_computers_memory() {
    let sh = Shape { embed: 1e8, dense: 9e8, kv_full: 1000.0, release_bits: 16.0, max_ctx: 32768, ..Default::default() };
    let gib = 1u64 << 30;
    let f = cpu_fit(&sh, 64 * gib, None, 32768).unwrap();
    assert_eq!((f.context, f.weights, f.kv, f.own, f.margin), (8192, 2_000_000_000, 2 * 1000 * 8192, host_own(f.weights), host_margin()));
    // (a lossy level: its packs decoded to bf16, two bytes a parameter even of a release in f32, and held twice while they load)
    let l = cpu_fit_at(&sh, 64 * gib, None, 32768, HostWeights::Decoded, 1).unwrap();
    assert_eq!((l.weights, l.decoding, l.need()), (2_000_000_000, 2_000_000_000, f.need() + 2_000_000_000));
    assert!(l.text().contains("more while its packs are decoded"), "{}", l.text());
    let wide = Shape { release_bits: 32.0, ..sh.clone() };
    assert_eq!(cpu_fit_at(&wide, 64 * gib, None, 32768, HostWeights::Decoded, 1).unwrap().weights, 2_000_000_000);
    // (a Mac's GPU holds the packs as they are: kestrel's 6.5 bits a parameter and its scales', held once)
    let k = cpu_fit_at(&sh, 64 * gib, None, 32768, HostWeights::Packed(crate::weights::Layout::Int6), 1).unwrap();
    assert_eq!((k.weights, k.decoding), ((1e9 * sizing::bits(crate::weights::Layout::Int6) / 8.0) as u64, 0));
    assert_eq!(f.decoding, 0);
    // (four users: four sequences' keys and values)
    let four = cpu_fit_at(&sh, 64 * gib, None, 32768, HostWeights::Stored, 4).unwrap();
    assert_eq!((four.kv, four.need()), (4 * f.kv, f.need() + 3 * f.kv));
    assert!(four.text().contains(" for 8192 tokens for each of 4 users in ") && f.text().contains(" for 8192 tokens in "), "{}", four.text());
    // (what helps is less than what was asked: no context below the shortest one tried, no fewer users than one)
    assert_eq!(host_advice(None, 1, false), "a smaller model, more memory; --host-margin GIB keeps less for the system");
    assert_eq!(host_advice(Some(1024), 16, false), "a smaller model, more memory, fewer users (--users 8); --host-margin GIB keeps less for the system");
    assert_eq!(host_advice(Some(8192), 1, false), "a smaller model, more memory, less context (--context 2048); --host-margin GIB keeps less for the system");
    // (a model's server that a service started is given no flag by anybody: the settings file is the way)
    assert_eq!(
        host_advice(Some(8192), 2, true),
        "a smaller model, more memory, fewer users (glyd config set users 1), less context (glyd config set context 2048); glyd config set host_margin GIB keeps less for the system"
    );
    // (room for 4,096 tokens and not 8,192: the shorter context; asked for 8,192: refused)
    let tight = f.need() - f.kv + cpu_bytes(&sh, 4096).1;
    assert_eq!(cpu_fit(&sh, tight, None, 32768).unwrap().context, 4096);
    assert!(cpu_fit(&sh, tight, Some(8192), 32768).is_err());
    let why = cpu_fit(&sh, gib, None, 32768).unwrap_err();
    assert!(why.contains("it needs ") && why.contains("kept for the system") && why.contains("are free"), "{why}");
    // (a release in f32: four bytes a parameter)
    assert_eq!(cpu_bytes(&Shape { release_bits: 32.0, ..sh.clone() }, 0).0, 4_000_000_000);
    let a = |v: &str| crate::args::Args::from(["run", "m", "--device", v].map(String::from));
    assert_eq!((device_asked(&a("cpu")).unwrap(), device_asked(&a("GPU")).unwrap()), (Some(RunsOn::Cpu), Some(RunsOn::Gpu)));
    assert!(device_asked(&a("tpu")).is_err());
    assert_eq!(device_asked(&a("Metal")).unwrap(), Some(RunsOn::Metal));
    assert!(RunsOn::Metal.in_host() && RunsOn::Cpu.in_host() && !RunsOn::Gpu.in_host());
    assert_eq!(device_asked(&crate::args::Args::from(["run", "m"].map(String::from))).unwrap(), None);
}

#[test]
fn unified_memory_is_counted_once() {
    // the 180B MoE on machines whose GPU shares the computer's memory: never "experts in RAM" (the same memory, counted twice)
    let qx = Shape::from_config(&fixture("qwen4x_config.json")).unwrap();
    for name in ["dgx-spark", "strix-halo-128g", "m4max-64g"] {
        let m = Machine::preset(name).unwrap();
        assert!(m.devices.iter().all(|d| d.unified), "{name}");
        let p = plan(&qx, &m, Ask::default());
        assert!(!p.options.iter().any(|o| matches!(o.placement, Some(Placement::ExpertsInRam { .. }))), "{name}: {p:?}");
    }
    assert!(!Machine::preset("rtx4080s").unwrap().devices[0].unified);
    let m = Machine::from_json(r#"{"gpus": [{"name": "Some APU", "vendor": "amd", "total_gib": 64, "unified": true}]}"#).unwrap();
    assert!(m.devices[0].unified);
}

#[test]
fn a_plan_for_a_family_is_one_run_would_load() {
    // every preset, every model fixture, every level its family runs at: no option outside the family's levels,
    // placements and context (the table run reads, src/support.rs)
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let mut configs = vec![("dense-64l".to_string(), DENSE_64L.to_string()), ("Qwen/Qwen3.5-9B".to_string(), json::to_compact(&q35.as_object().unwrap()[0].1))];
    for (f, m) in [("gemma4_12b_config.json", "google/gemma-4-12B-it"), ("glm5_next_config.json", "zai-org/GLM-5.3-Flash")] {
        configs.push((m.to_string(), fixture(f)));
    }
    // (the mixtures of experts with their experts in the computer's memory: the released configs of the recorded headers)
    for h in ["Kimi-K3", "DeepSeek-V4-Flash-0731"] {
        let v: serde_json::Value = serde_json::from_str(&fixture(&format!("headers/{h}.json"))).unwrap();
        configs.push((h.to_string(), v["config"].as_str().unwrap().to_string()));
    }
    let mut checked = 0;
    for (model, text) in &configs {
        let row = crate::support::row(crate::support::family(text, model).unwrap());
        let sh = Shape::from_config(text).unwrap();
        let qat = levels::is_qat(model);
        for preset in Machine::PRESETS {
            let m = Machine::preset(preset).unwrap();
            for level in std::iter::once(None).chain(row.levels_now(model).into_iter().map(Some)) {
                let p = plan(&sh, &m, Ask { level, family: Some(row), qat, ..Default::default() });
                for o in &p.options {
                    assert!(row.allows(o.level), "{model} on {preset}: {} is not a level {} runs at", o.level, row.name);
                    match &o.placement {
                        Some(Placement::Split(_)) => assert!(row.split_levels.contains(&o.level), "{model} on {preset}: split at {}", o.level),
                        Some(Placement::ExpertsInRam { .. }) => {
                            assert!(row.experts_in_ram_levels.contains(&o.level), "{model} on {preset}: experts in RAM at {}", o.level)
                        }
                        _ => {}
                    }
                    if let Some(d) = row.default_ctx {
                        assert!(o.context <= d, "{model} on {preset}: {} tokens where run takes {d}", o.context);
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 100, "{checked}");
}

#[test]
fn a_machine_reads_from_json_and_presets_name_their_gpus() {
    let m = Machine::from_json(
        r#"{"name": "mine", "ram_free_gib": 30, "gpus": [{"name": "NVIDIA GeForce RTX 3090", "cc": [8, 6], "total_gib": 24, "free_gib": 23}]}"#,
    )
    .unwrap();
    assert_eq!((m.devices.len(), m.devices[0].bandwidth, m.devices[0].cc), (1, 936.0, (8, 6)));
    for p in Machine::PRESETS {
        let m = Machine::preset(p).unwrap();
        assert!(m.devices.iter().all(|d| bandwidth_of(&d.name).is_some()), "{p}");
    }
    assert_eq!(
        (bandwidth_of("NVIDIA GeForce RTX 4080 SUPER"), bandwidth_of("NVIDIA GeForce RTX 4080"), bandwidth_of("NVIDIA L40S"), bandwidth_of("NVIDIA L4")),
        (Some(736.0), Some(717.0), Some(864.0), Some(300.0))
    );
}

/// A context named that no level holds, even with the dense layers the card cannot keep in the computer's memory (Granite 4.2 8B at penguin and
/// 131,072 tokens on the RTX 4080 SUPER preset, by its recorded headers), is planned at the longest shorter context the ladder loads, as `run --yes`
/// and `serve` load it: `fit` has that plan and no refusal (exit 0), the ladder's steps the shorter context first. Before, it refused ("Plan: none
/// fits", exit 3) beside a ladder that said it loads at 65,536 tokens. A named context the plan holds (65,536) is held, with no step, as before; the
/// level and the context are the same with no level named.
#[test]
fn a_named_context_no_level_holds_is_planned_as_run_loads_it() {
    let (text, table) = recorded_release("granite-4.2-8b");
    let dir = model_dir("named-context", "granite-4.2-8b", &text);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let fit = |model: String, ctx: &str| fit_report(&args(&["fit", &model, "--context", ctx, "--machine", "rtx4080s"])).unwrap();
    let penguin = format!("{}:penguin", dir.display());
    let long = fit(penguin.clone(), "131072");
    assert!(long.refusal.is_none(), "{}", long.text);
    let steps: Vec<&str> = long.json["degrade"]["steps"].as_array().unwrap().iter().filter_map(|s| s["kind"].as_str()).collect();
    assert_eq!(steps.first(), Some(&"shorter_context"), "{}", long.json["degrade"]);
    let planned = (&long.json["level"], &long.json["context"]);
    assert_eq!(planned, (&serde_json::json!("penguin"), &serde_json::json!(65536)), "{}", long.text);
    assert_eq!(planned, (&long.json["degrade"]["level"], &long.json["degrade"]["context"]), "the plan is the ladder's, which run loads");
    assert!(long.text.contains("Plan: penguin") && !long.text.contains("none fits") && long.text.contains("<- chosen"), "{}", long.text);
    // (no level named: the same plan)
    let untagged = fit(dir.display().to_string(), "131072");
    assert!(untagged.refusal.is_none() && (&untagged.json["level"], &untagged.json["context"]) == planned, "{}", untagged.text);
    // (a context the plan holds is held, as before)
    let held = fit(penguin, "65536");
    assert!(held.refusal.is_none() && held.json["context"] == 65536, "{}", held.text);
    assert!(held.json["degrade"]["steps"].as_array().is_none_or(|s| s.iter().all(|s| s["kind"] != "shorter_context")), "{}", held.json["degrade"]);
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

fn gpu_of(d: &Device, ordinal: i32) -> crate::dev::Gpu {
    crate::dev::Gpu { name: d.name.clone(), cc: d.cc, sms: 0, total: d.total, free: d.free, driver: d.driver, count: 1, ordinal, shares: None }
}

/// A GGUF repo's quantization tag or a quantized checkpoint is planned from a folder of the cache that stands for it (`gguf::resolve_args`,
/// `quantized::resolve_args`); `fit` names the model as it was given, in its first line and its JSON, and never by that folder, which is under the
/// home directory. Before, both said the folder.
#[test]
fn fit_names_a_model_as_it_was_given_not_by_the_cache_folder_for_it() {
    let folder = "/home/someone/.cache/glyd/gguf-plan/org_m-GGUF_m-Q4_K_M-0123456789ab";
    let _g = GivenFor::new(Given { model: folder.into(), config: DENSE_36L.into(), table: None, machine: None, packs: None });
    let words = || crate::args::Args::from(["fit", folder, "--machine", "rtx4080s"].map(String::from));
    let plain = fit_report(&words()).unwrap();
    assert!(plain.text.starts_with(&format!("{folder}: ")), "{}", plain.text);
    note_given_name("org/m-GGUF:Q4_K_M:kestrel");
    let f = fit_report(&words()).unwrap();
    assert!(f.text.starts_with("org/m-GGUF:Q4_K_M: ") && !f.text.lines().next().unwrap_or_default().contains(".cache"), "{}", f.text);
    assert_eq!(f.json["model"], "org/m-GGUF:Q4_K_M");
    assert_eq!((&f.json["level"], &f.json["context"]), (&plain.json["level"], &plain.json["context"]), "the plan is the same");
}

/// What `fit` prints for each family at each level it runs at, on each NVIDIA preset, is the plan `run` builds from the same GPU (the functions
/// `run` calls: `sizing::qwen3_plan` for Qwen3, `sizing::lossy_plan_with` for the lossy families), or the refusal `run` gives; and what it plans fits the GPU.
#[test]
fn fit_is_the_plan_run_builds() {
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let configs = [
        ("dense-64l", with_rope(DENSE_64L)),
        ("Qwen3.5-9B", json::to_compact(&q35.as_object().unwrap()[0].1)),
        ("gemma-4-12B", fixture("gemma4_12b_config.json")),
    ];
    let mut sized = 0;
    for (name, text) in &configs {
        let dir = model_dir("run", name, text);
        let model = dir.to_str().unwrap();
        let row = crate::support::row(crate::support::family(text, name).unwrap());
        for preset in Machine::PRESETS {
            let m = Machine::preset(preset).unwrap();
            if m.devices.iter().any(|d| d.vendor != Vendor::Nvidia) || m.devices.len() != 1 {
                continue;
            }
            let d = &m.devices[0];
            let gpu = gpu_of(d, 0);
            // (what is kept for the system is the machine's own, as `fit` takes it: less on a small one)
            let _margin = MarginFor::machine(&m, &args(&["fit"])).unwrap();
            for level in row.levels_now(model) {
                let tag = format!("{model}:{level}");
                let a = args(&["fit", &tag, "--machine", preset]);
                let f = planned(&a).unwrap();
                let run = match row.family {
                    crate::support::Family::Qwen3 => {
                        let cfg = crate::weights::Config::parse(text, "config.json", None).unwrap();
                        let layout = crate::levels::layout_of(level).filter(|l| *l != crate::weights::Layout::Tiered);
                        // (run's plan on the preset's GPU with the preset's word on cuBLAS and its memory, as run on that machine plans it; on Windows the
                        // name of a path is the whole path)
                        let t = Target { cublas: d.cublas, host: Some(m.ram_free), ..sizing::target(&gpu) };
                        sizing::dense_plan_on(&args(&["run", model]), &cfg, &crate::cli::short_name(model), &t, layout, 1).map(|p| p.2)
                    }
                    _ => {
                        let layout = crate::levels::layout_for(model, crate::levels::layout_of(level).unwrap());
                        if layout == crate::weights::Layout::Tiered && row.penguin_dynamic() {
                            continue; // (the dynamic route's, sized from the files' headers: a directory of a config.json alone has none)
                        }
                        sizing::lossy_plan_with(&args(&["run", model]), model, layout, &mc(text), None, d.free, &d.name, None, Some(m.ram_free))
                    }
                };
                match (run, f.plan.options.iter().find(|o| o.level == level)) {
                    (Ok(want), Some(o)) => {
                        let got = o.load.as_ref().unwrap_or_else(|| panic!("{name} {preset} {level}: no loader plan"));
                        assert_eq!(*got, want, "{name} on {preset} at {level}");
                        assert!(got.gpu_total() <= d.free, "{name} on {preset} at {level}: {} on {} free", got.gpu_total(), d.free);
                        assert!(got.context >= MIN_CTX.min(row.max_ctx.unwrap_or(usize::MAX)), "{name} on {preset} at {level}: {}", got.context);
                        sized += 1;
                    }
                    (Err(want), Some(o)) => {
                        assert_eq!(o.why.as_deref(), Some(want.what.as_str()), "{name} on {preset} at {level}");
                        // (the one level asked: fit refuses with the words run has)
                        let r = f.refusal.as_ref().unwrap_or_else(|| panic!("{name} on {preset} at {level}: fit plans what run refuses"));
                        // (`run` checks the GPU and its driver before it sizes anything)
                        let want = crate::support::machine(&m).unwrap_or(want);
                        assert_eq!(
                            (r.what.as_str(), r.fix.as_str(), r.code),
                            (want.what.as_str(), want.fix.as_str(), want.code),
                            "{name} on {preset} at {level}"
                        );
                        sized += 1;
                    }
                    (_, None) => panic!("{name} on {preset} at {level}: no option"),
                }
            }
        }
    }
    assert!(sized > 60, "{sized}");
}

/// The plan holds `users` sequences of the context (a server's pool), which the Qwen3 path sized for one until the plan drove it: four users on a 24 GB card
/// keep four contexts of cache and still fit.
#[test]
fn users_are_in_the_plan() {
    let dir = model_dir("users", "dense-36l", DENSE_36L);
    let one = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "l4"])).unwrap().plan.chosen.unwrap().load.unwrap();
    let four = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "l4", "--users", "4"])).unwrap().plan.chosen.unwrap().load.unwrap();
    assert_eq!((one.users, four.users), (1, 4));
    assert_eq!(four.kv, 4 * (four.kv / 4), "four whole contexts");
    assert!(four.kv / four.context as u64 >= 3 * (one.kv / one.context as u64), "the cache of four users per token of context");
    assert!(four.gpu_total() <= four.free && one.gpu_total() <= one.free);
}

/// `fit --json` is `glyd-plan/1`: the numbers the text has, under names that stay.
#[test]
fn fit_json_is_a_stable_schema() {
    let dir = model_dir("json", "gemma-4-12B", &fixture("gemma4_12b_config.json"));
    let f = planned(&args(&["fit", &format!("{}:kestrel", dir.to_str().unwrap()), "--machine", "rtx4080s"])).unwrap();
    let c = f.plan.chosen.unwrap();
    let v: serde_json::Value = serde_json::from_str(&c.json("google/gemma-4-12B-it", &f.machine)).unwrap();
    for k in [
        "schema",
        "model",
        "family",
        "level",
        "context",
        "users",
        "chunk",
        "gpu",
        "free_bytes",
        "weights_bytes",
        "weights_on_gpu_bytes",
        "kv_bytes",
        "work_bytes",
        "draft_bytes",
        "reserve_bytes",
        "gpu_total_bytes",
        "experts",
        "exact",
        "tokens_per_second",
        "tokens_per_second_p10",
        "tokens_per_second_p90",
        "prefill_tokens_per_second",
    ] {
        assert!(v.get(k).is_some(), "{k} is in glyd-plan/1: {v}");
    }
    assert_eq!((v["schema"].as_str(), v["level"].as_str(), v["exact"].as_bool()), (Some("glyd-plan/1"), Some("kestrel"), Some(true)));
    assert_eq!(v["gpu_total_bytes"].as_u64(), Some(c.load.as_ref().unwrap().gpu_total()));
}

/// A GPU under WDDM keeps `WDDM_EXTRA` more free than another (its plans take that much less), and the room a plan has shrinks by it.
#[test]
fn a_wddm_gpu_keeps_more_free() {
    let free = 15u64 << 30;
    assert_eq!(reserve_with(free, false), CONTEXT_FLOOR);
    assert_eq!(reserve_with(free, true), CONTEXT_FLOOR + WDDM_EXTRA);
    assert!(reserve_with(free, true) > reserve_with(free, false));
    assert_eq!(free - reserve_with(free, false) - (free - reserve_with(free, true)), WDDM_EXTRA);
}

/// What `run` decides for MODEL at `level` on `m`, in the order it decides it (src/cli.rs `tagged`, `gpu_pick`'s checks, then the loader's sizing): the refusal,
/// or the plan it loads (None: a family sized by the planner's estimate alone).
fn run_decides(model: &str, text: &str, level: &str, m: &Machine) -> Result<Option<LoadPlan>, crate::ui::Refusal> {
    let name = crate::cli::short_name(model);
    crate::support::check(text, model, &name, level)?;
    if let Some(r) = crate::support::machine(m) {
        return Err(r);
    }
    let main = (0..m.devices.len()).min_by_key(|&i| (std::cmp::Reverse(m.devices[i].free), i)).unwrap();
    let target = Target::of(&m.devices[main], main as i32, Some(m.ram_free));
    let devs: Vec<Target> =
        m.devices.iter().enumerate().filter(|(_, d)| crate::machine::new_enough(d.cc)).map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
    let linked = m.devices.iter().all(|d| d.cc.1 == 0 && (8..=10).contains(&d.cc.0));
    let a = args(&["run", model]);
    sizing::size(&a, model, &mc(text), crate::levels::LEVELS.iter().map(|l| l.name).find(|n| *n == level).unwrap(), &devs, &target, &|_| linked, 1)
}

/// P16: no preset by fixture model by level where `fit` and `run` disagree: for every one, `fit` refuses exactly where `run` does, in `run`'s words and with its
/// status, and where `run` loads a plan `fit` prints that plan. The models are the families' fixtures, one of a dense architecture the engine does not run, and
/// Qwen3.8-Flash-Next (Ibis's); every machine preset, AMD, Apple, Arm and the multi-GPU ones among them; every level this build has, those a family does not run at too.
#[test]
fn fit_and_run_agree_on_every_preset_and_model() {
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let unknown = r#"{"architectures": ["DenseForCausalLM"], "model_type": "dense", "hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8}"#;
    let glm = fixture("glm5_next_config.json");
    let configs = [
        ("dense-64l", with_rope(DENSE_64L)),
        ("Qwen3.5-9B", json::to_compact(&q35.as_object().unwrap()[0].1)),
        ("gemma-4-12B", fixture("gemma4_12b_config.json")),
        ("GLM-5.3-Flash", glm.clone()),
        ("Qwen3.8-Flash-Next", fixture("qwen4x_config.json")),
        ("dense-unknown", unknown.to_string()),
    ];
    let (mut pairs, mut loads, mut refusals) = (0, 0, 0);
    for (name, text) in &configs {
        let dir = model_dir("agree", name, text);
        // (the dynamic route sizes a model from its files' headers (src/sizes.rs, P2b): a directory with a config alone has none, so these get a header-only
        // checkpoint of their release's tensors)
        if let Some(t) = released_tensors(name) {
            header_only_checkpoint(&dir, &t);
        }
        let model = dir.to_str().unwrap();
        for preset in Machine::PRESETS {
            let m = Machine::preset(preset).unwrap();
            let _margin = MarginFor::machine(&m, &args(&["fit"])).unwrap();
            for level in crate::levels::names_now() {
                let tag = format!("{model}:{level}");
                let (fit, run) = (planned(&args(&["fit", &tag, "--machine", preset])), run_decides(model, text, level, &m));
                pairs += 1;
                let same = |a: &crate::ui::Refusal, b: &crate::ui::Refusal| {
                    assert_eq!((&a.what, &a.fix, a.code), (&b.what, &b.fix, b.code), "{name} {preset} {level}")
                };
                match (fit, run) {
                    (Err(f), Err(r)) => {
                        same(&f, &r);
                        refusals += 1;
                    }
                    (Ok(f), Err(r)) => {
                        same(f.refusal.as_ref().unwrap_or_else(|| panic!("{name} on {preset} at {level}: fit exits 0 where run refuses: {}", r.what)), &r);
                        refusals += 1;
                    }
                    (Ok(f), Ok(want)) => {
                        assert!(f.refusal.is_none(), "{name} on {preset} at {level}: fit refuses where run loads: {:?}", f.refusal);
                        let got = f.plan.chosen.as_ref().and_then(|c| c.load.clone());
                        assert_eq!(got, want, "{name} on {preset} at {level}");
                        loads += usize::from(got.is_some());
                    }
                    (Err(f), Ok(_)) => panic!("{name} on {preset} at {level}: fit refuses where run loads: {}", f.what),
                }
            }
        }
    }
    assert!(pairs == configs.len() * Machine::PRESETS.len() * crate::levels::names_now().len() && loads > 40 && refusals > 200, "{pairs} {loads} {refusals}");
}

/// The context limits come from the table: past the family's own limit, or the model's, `fit`, `run`'s sizing and the table give one refusal; the default
/// context is the table's, whichever path sizes it.
#[test]
fn context_limits_and_defaults_are_the_tables() {
    let row = crate::support::row(crate::support::Family::Qwen3);
    let r = crate::support::context_check("dense-36l", row, 40960, Some(100_000)).unwrap_err();
    assert_eq!(
        (r.what.as_str(), r.fix.as_str()),
        ("dense-36l takes at most 40960 tokens of context here, and 100000 were asked for", "Ask for less: --context 40960")
    );
    // (no limit but the model's own: a longer window takes a longer context, #181)
    assert!(crate::support::context_check("m", row, 262_144, Some(100_000)).is_ok() && row.max_ctx.is_none());
    assert!(crate::support::context_check("m", row, 262_144, Some(300_000)).unwrap_err().what.contains("at most 262144"), "the window");
    assert!(crate::support::context_check("m", row, 8192, None).is_ok() && crate::support::context_check("m", row, 8192, Some(8192)).is_ok());
    assert_eq!(crate::support::default_context(row, 40960), sizing::CTX_WANT);
    assert_eq!(crate::support::default_context(crate::support::row(crate::support::Family::Gemma4), 262_144), LOSSY_CTX);
    assert_eq!(crate::support::default_context(crate::support::row(crate::support::Family::Gemma4), 8192), 8192, "never more than the model has");
    // (fit, the Qwen3 path and the lossy path say the same thing of an impossible context)
    let dir = model_dir("ctx", "dense-36l", DENSE_36L);
    let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4090", "--context", "100000"])).err().unwrap();
    let a = args(&["run", "dense-36l", "--context", "100000"]);
    let cfg = crate::weights::Config::parse(DENSE_36L, "config.json", None).unwrap();
    let m = Machine::preset("rtx4090").unwrap();
    let r = sizing::qwen3_plan(&a, &cfg, &crate::cli::short_name(dir.to_str().unwrap()), &gpu_of(&m.devices[0], 0), None, 1).unwrap_err();
    assert_eq!((f.what, f.fix, f.code), (r.what, r.fix, r.code));
}

/// A server of a model whose experts are in the expert cache, on one GPU (#239, the planner's rule for every route): every user's keys, values and states at the
/// context first, as the pools take them (`rows::SeqRoom`, each user's whole context), the engine's work kept apart, the cache's places what is left; `--users`
/// held (eight here, where the plan held one and its pools then had no block), or refused in words with the numbers where the GPU leaves no place for a token's
/// experts beside them. GLM-5.3 as released (its headers), on a GPU of the room asked for.
#[test]
fn a_cached_models_users_come_before_its_places() {
    let (config, table) = (fixture("glm_moe_dsa_config.json"), glm53_table());
    let nl = crate::dynamic::split::config_num(&config, "num_hidden_layers").unwrap();
    let src = sizing::release_experts(&crate::dynamic::tables::off_gpu(&table, &mc(&config)).0, &mc(&config), nl, false).unwrap();
    let (layers, ctx) = (src.moe.iter().filter(|&&m| m).count() as u64, 4096usize);
    // (eight users' whole contexts as the pools hold them: the executor's rule)
    let c = crate::runtime::config::ModelConfig::parse(&config).unwrap();
    let low = crate::dynamic::split::lowered_of(&c, ctx + sizing::DYN_CHUNK + 16).unwrap();
    let seq = crate::dynamic::SeqRoom::of(&low, ctx, sizing::DYN_CHUNK);
    let eight = seq.plan(8, u64::MAX).unwrap();
    assert!(eight.0 == 8 && eight.1 > seq.least_bytes(1), "{eight:?}");
    let weights = src.dense.iter().sum::<u64>() + src.base;
    // (the least free memory whose room for eight users at the context holds `want`: the executor's work theirs, `dynamic_work_for`)
    let gpu_for = |want: u64| {
        let (_, free) = (0..48).fold((0u64, 1u64 << 40), |(lo, hi), _| {
            let mid = lo + (hi - lo) / 2;
            if crate::plan::dynamic_room_for(mid, 8, ctx) >= want {
                (lo, mid)
            } else {
                (mid + 1, hi)
            }
        });
        Target { ordinal: 0, name: "NVIDIA A10".into(), cc: (8, 6), total: free, free, host: None, cublas: Some(false), rate: 0.0, own_host: None }
    };
    let host = Some(src.all + host_keep(src.all) + (1 << 30));
    let at = ctx.to_string();
    let plan_on = |gpu: &Target, w: &[&str]| {
        sizing::size_dynamic(&args(w), "GLM-5.3", &table, None, &mc(&config), "GLM-5.3", std::slice::from_ref(gpu), host, &|_| false)
    };
    // a GPU whose room holds the weights besides the experts, the eight users and a third of the experts
    let gpu = gpu_for(weights + eight.1 + src.all / 3);
    let room = crate::plan::dynamic_room_for(gpu.free, 8, ctx);
    let served = plan_on(&gpu, &["serve", "GLM-5.3", "--context", &at, "--users", "8"]).unwrap();
    // the eight users held, their bytes the pools' for each one's whole context
    assert_eq!((served.users, served.kv, served.context), (8, eight.1, ctx), "{}", served.text());
    // the places what is left of the room after the weights besides the experts and the users' bytes, every layer's alike on one GPU
    let places = ((room - weights - eight.1) / (layers * src.place)) as usize;
    assert!(places > src.top_k && places < src.experts, "{places} of {}", src.experts);
    let sp = served.spread.as_ref().unwrap();
    assert_eq!((sp.cuts.len(), sp.places.clone()), (0, vec![places]), "{}", served.text());
    assert!(served.weights_on_gpu() + served.kv <= room, "{}", served.text());
    // one sequence (a run) takes the places that are left beside it; `fit --users 8` plans what `serve` loads
    let run = plan_on(&gpu, &["run", "GLM-5.3", "--context", &at]).unwrap();
    assert!(run.users == 1 && run.kv < served.kv && run.spread.as_ref().unwrap().places[0] >= places, "{}", run.text());
    let fit = plan_on(&gpu, &["fit", "GLM-5.3", "--context", &at, "--users", "8"]).unwrap();
    assert_eq!(fit, served);
    // a GPU whose room holds the eight users and a token's experts a layer: eight served with the least places, sixty-four refused with the numbers
    let small = gpu_for(weights + eight.1 + src.token_bytes());
    let p = plan_on(&small, &["serve", "GLM-5.3", "--context", &at, "--users", "8"]).unwrap();
    assert_eq!((p.users, p.spread.as_ref().unwrap().places.clone()), (8, vec![src.top_k]), "{}", p.text());
    let e = plan_on(&small, &["serve", "GLM-5.3", "--context", &at, "--users", "64"]).unwrap_err();
    assert!(e.what.contains(&format!("for 64 users at {ctx} tokens of context")) && e.what.contains("keys, values and states for the users"), "{}", e.what);
    assert!(e.fix.contains("Ask for fewer users (--users 8)"), "{}", e.fix);
}

/// The ladder, on a loader's answers made up: nothing to say where the model loads as asked; a shorter context is a step that costs nothing; experts in the computer's
/// memory a step with its cost, asked about over 30%; a lower level always asked about; and the first refusal where no level loads.
#[test]
fn the_ladder_takes_its_steps_in_order_and_prices_them() {
    let dir = model_dir("ladder", "Nemotron-H", &fixture("nemotron_h_config.json"));
    let model = format!("{}:linnet", dir.to_str().unwrap());
    let f = planned(&args(&["fit", &model, "--machine", "a100-80g"])).unwrap();
    let (sh, m, fam) = (&f.shape, &f.machine, f.family);
    // (linnet's 78 GiB with its experts in the computer's memory on an 80 GB card: made whole here, the loader's answers are made up below)
    let base = LoadPlan { experts: None, ..f.plan.chosen.as_ref().and_then(|c| c.load.clone()).expect("linnet loads on 80 GB") };
    let name = dir.to_str().unwrap();
    let named = std::cell::Cell::new(false);
    let go = |asked: &'static str, want: usize, answers: Vec<(&'static str, Result<Option<LoadPlan>, String>)>| {
        let size = |l: &'static str, _ctx: usize| match answers.iter().find(|a| a.0 == l) {
            Some((_, Ok(p))) => Ok(p.clone()),
            Some((_, Err(w))) => Err(crate::ui::Refusal::unsupported(w.clone(), "")),
            None => Err(crate::ui::Refusal::unsupported(format!("no answer for {l}"), "")),
        };
        ladder(sh, m, fam, name, asked, named.get(), want, &size)
    };
    // as asked: no step, nothing said
    let l = go("linnet", base.context, vec![("linnet", Ok(Some(base.clone())))]);
    assert!(l.is_as_asked() && l.steps.is_empty() && !l.needs_confirmation() && l.report().is_empty());
    // a shorter context: the loader's, said, no cost, not asked about
    let short = LoadPlan { context: 4096, ..base.clone() };
    let l = go("linnet", 32768, vec![("linnet", Ok(Some(short.clone())))]);
    assert_eq!(l.steps.iter().map(|s| (s.kind, s.cost_pct, s.confirm)).collect::<Vec<_>>(), vec![(StepKind::ShorterContext, 0.0, false)]);
    assert!(l.text().contains("1. shorter context: 4096 tokens where 32768 were wanted (no change in speed)"), "{}", l.text());
    // experts in the computer's memory: a cache of a few places is far slower than the GPU alone, a cache of most of them is not
    let cache = |slots: usize| crate::offload::CachePlan {
        layers: 40,
        experts: 512,
        slots,
        expert_bytes: 3 << 20,
        in_place: false,
        ram: 40 * 512 * (3 << 20),
        own: None,
        copied: false,
    };
    let tight = LoadPlan { experts: Some(cache(26)), ..base.clone() };
    let roomy = LoadPlan { experts: Some(cache(500)), ..base.clone() };
    let l = go("linnet", base.context, vec![("linnet", Ok(Some(tight)))]);
    assert_eq!(l.steps.len(), 1);
    assert!(
        l.steps[0].kind == StepKind::ExpertsInRam && l.steps[0].cost_pct > CONFIRM_COST_PCT && l.steps[0].confirm && l.needs_confirmation(),
        "{:?}",
        l.steps
    );
    let tight_cost = l.steps[0].cost_pct;
    let l = go("linnet", base.context, vec![("linnet", Ok(Some(roomy)))]);
    // (a cache of nearly every expert is the cheaper step, though the host and the GPU meeting in every layer still costs: the planner's calibrated sync)
    assert!(l.steps[0].cost_pct < tight_cost && l.steps[0].cost_pct > 0.0, "{:?} against {tight_cost}", l.steps);
    // a lower level where the first is refused and no level was named: asked about, whatever it costs, after the context and the experts at that
    // level in the order
    let lower = LoadPlan { level: "wren", context: 8192, experts: Some(cache(500)), ..base.clone() };
    let answers = || vec![("linnet", Err("it needs 90 GiB".into())), ("wren", Ok(Some(lower.clone())))];
    let l = go("linnet", 32768, answers());
    assert_eq!(l.steps.iter().map(|s| s.kind).collect::<Vec<_>>(), vec![StepKind::ShorterContext, StepKind::ExpertsInRam, StepKind::LowerLevel]);
    assert!(l.steps[2].confirm && l.needs_confirmation() && l.plan.as_ref().unwrap().level == "wren" && !l.named && l.lower.is_none());
    assert!(l.report().contains("it loads at the wren level") && l.report().contains("not available: the KV cache's type"), "{}", l.report());
    assert!(l.text().contains("lower level: wren where linnet does not load (no level was named"), "{}", l.text());
    // the same answers for a level that was named: no step to another level, no plan; the refusal is the level's own and the lower one is told
    named.set(true);
    let l = go("linnet", 32768, answers());
    assert!(l.named && l.plan.is_none() && l.steps.is_empty() && !l.needs_confirmation() && !l.is_as_asked());
    assert_eq!((l.lower, l.refusal.as_ref().map(|r| r.what.as_str())), (Some(("wren", 8192)), Some("it needs 90 GiB")));
    let report = l.report();
    assert!(
        report.starts_with("The ladder, from linnet at 32768 tokens: no step loads it (it needs 90 GiB).\n")
            && report.contains("  It loads at the wren level (8192 tokens). A level that is named is that level or a refusal, never another, with --yes or without: name wren to run it.\n"),
        "{report}"
    );
    assert_eq!((l.json()["named"].as_bool(), l.json()["lower"].as_str(), l.json()["loads"].as_bool()), (Some(true), Some("wren"), Some(false)));
    // (a named level that loads keeps its own steps: the context, the experts in memory)
    let l = go("linnet", 32768, vec![("linnet", Ok(Some(short.clone())))]);
    assert_eq!((l.plan.as_ref().map(|p| p.level), l.steps.len(), l.lower), (Some("linnet"), 1, None));
    named.set(false);
    // a shorter context before a lower level: a loader that refuses the context wanted and takes a shorter one (Gemma 4's, which does not shorten it itself) is taken at
    // the longest that fits, and below the floor the lower level is
    let at = |most: usize| {
        let b = base.clone();
        move |l: &'static str, ctx: usize| match l {
            "linnet" if ctx <= most => Ok(Some(LoadPlan { context: ctx, ..b.clone() })),
            "wren" => Ok(Some(LoadPlan { level: "wren", ..b.clone() })),
            _ => Err(crate::ui::Refusal::unsupported(format!("{l} at {ctx} tokens"), "")),
        }
    };
    let l = ladder(sh, m, fam, name, "linnet", false, 262144, &at(65536));
    assert_eq!(l.plan.as_ref().map(|p| (p.level, p.context)), Some(("linnet", 65536)));
    assert_eq!(l.steps.iter().map(|s| s.kind).collect::<Vec<_>>(), vec![StepKind::ShorterContext]);
    let l = ladder(sh, m, fam, name, "linnet", false, 262144, &at(4096));
    assert_eq!(l.plan.as_ref().map(|p| p.level), Some("wren"), "4096 is below the floor of {PREFERRED_CTX}");
    // dense layers in the computer's memory (the dynamic route's plan, src/dense_ram.rs): a step after the experts, priced by itself (their bytes over the link, every token)
    let spread = |dense: usize, dense_bytes: u64| Spread {
        cuts: vec![],
        devices: vec![0],
        across: false,
        nccl: false,
        wide: None,
        coded: false,
        twelve: false,
        places: vec![26],
        experts_per_layer: 512,
        host_bytes: 40 * 512 * (3 << 20),
        host_per_stage: vec![40 * 512 * (3 << 20)],
        gpu_bytes: base.weights,
        dense,
        dense_bytes,
        stage_bytes: Vec::new(),
    };
    let without = go("linnet", base.context, vec![("linnet", Ok(Some(LoadPlan { spread: Some(spread(0, 0)), ..base.clone() })))]);
    assert_eq!(without.steps.iter().map(|s| s.kind).collect::<Vec<_>>(), vec![StepKind::ExpertsInRam]);
    let with = go("linnet", base.context, vec![("linnet", Ok(Some(LoadPlan { spread: Some(spread(2, 2 << 30)), ..base.clone() })))]);
    assert_eq!(with.steps.iter().map(|s| s.kind).collect::<Vec<_>>(), vec![StepKind::ExpertsInRam, StepKind::DenseInRam]);
    assert_eq!(with.steps[0].cost_pct, without.steps[0].cost_pct, "the experts' step costs what it does without the dense one");
    // (2 GiB over a 25 GB/s link is 86 ms a token more: over 30% of any speed this model has on the card)
    assert!(with.steps[1].cost_pct > CONFIRM_COST_PCT && with.steps[1].confirm, "{:?}", with.steps);
    assert!(with.text().contains("dense layers in the computer's memory: the last 2 layers' matrices (2.0 GiB) there"), "{}", with.text());
    assert_eq!(with.json()["steps"][1]["kind"], "dense_in_ram");
    // (`glyd code` takes the experts alone, at an agent's pace that the plan knows; with the dense layers there too it takes neither, whatever the pace)
    let asked = |l: &Ladder| Ladder {
        steps: l.steps.iter().map(|s| Step { confirm: true, ..s.clone() }).collect(),
        ..go("linnet", base.context, vec![("linnet", Ok(None))])
    };
    let (alone, both) = (asked(&without), asked(&with));
    assert!(alone.for_an_agent(Some(AGENT_PACE)) && !alone.for_an_agent(Some(AGENT_PACE - 0.1)) && !alone.for_an_agent(None));
    assert!(!both.for_an_agent(Some(200.0)));
    let unknown = Ladder { steps: vec![Step { unpriced: true, ..alone.steps[0].clone() }], ..asked(&without) };
    assert!(!unknown.for_an_agent(Some(200.0)));
    // nothing loads: the first refusal, no plan
    let l = go("linnet", 32768, vec![("linnet", Err("first".into())), ("wren", Err("second".into())), ("hummingbird", Err("third".into()))]);
    assert!(l.plan.is_none() && l.refusal.as_ref().is_some_and(|r| r.what == "first") && l.report().contains("no step loads it (first)"));
    // a path not sized by its loader: the ladder says nothing
    let l = go("linnet", 32768, vec![("linnet", Ok(None))]);
    assert!(l.plan.is_none() && l.steps.is_empty() && l.refusal.is_none());
}

/// A machine one does not have says itself whether it has cuBLAS, so its plan never turns on the computer that plans it: every preset says it has none (the
/// engine never ships cuBLAS; a computer has it where NVIDIA's toolkit is installed), a described machine says so where its JSON does, and this computer's GPU
/// leaves it to its loader. A preset off Ampere, Ada and Hopper (DGX Spark's GB10) takes the decoded product and its larger chunk only where it says it has cuBLAS.
#[test]
fn a_machine_one_does_not_have_says_whether_it_has_cublas() {
    for name in Machine::PRESETS {
        let m = Machine::preset(name).unwrap();
        assert!(m.devices.iter().all(|d| d.cublas == Some(false) && Target::of(d, 0, None).cublas == Some(false)), "{name}");
    }
    let spark = Machine::preset("dgx-spark").unwrap().devices[0].cc;
    assert!(!sizing::dense_product(spark, Some(false)) && sizing::dense_product(spark, Some(true)));
    let said = r#"{"name": "x", "gpus": [{"name": "NVIDIA GB10", "cc": [12, 1], "total_gib": 119, "cublas": true}, {"name": "NVIDIA GB10", "cc": [12, 1], "total_gib": 119}]}"#;
    let m = Machine::from_json(said).unwrap();
    assert_eq!(m.devices.iter().map(|d| d.cublas).collect::<Vec<_>>(), vec![Some(true), Some(false)]);
    assert_eq!(Device::listed("NVIDIA GB10".into(), Vendor::Nvidia, (12, 1), 1, 1, 13000).cublas, None);
}

/// `fit` prints the ladder: Gemma 4 12B lossless does not fit a 16 GB card, kestrel does. With no level named the ladder is from the level the planner
/// chose, kestrel, the one `run` takes without asking (it printed a lower level as a step that asks first, which `run` never asked about); with
/// penguin named there is no step to another level, and the ladder says where it loads; as JSON too.
#[test]
fn fit_shows_every_step_and_the_json_has_them() {
    let dir = model_dir("ladderfit", "gemma-4-12B", &fixture("gemma4_12b_config.json"));
    let f = planned(&args(&["fit", &format!("{}:penguin", dir.to_str().unwrap()), "--machine", "rtx4080s"])).unwrap();
    let l = f.ladder.as_ref().expect("a ladder");
    assert!(l.named && l.plan.is_none() && l.steps.is_empty() && l.lower.is_some_and(|x| x.0 != "penguin"), "{l:?}");
    let report = l.report();
    assert!(report.starts_with("The ladder, from penguin at ") && report.contains(": no step loads it (") && report.contains(NAMED_HOLDS), "{report}");
    assert_eq!((l.json()["loads"].as_bool(), l.json()["named"].as_bool(), l.json()["lower"].as_str()), (Some(false), Some(true), l.lower.map(|x| x.0)));
    let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"])).unwrap();
    let l = f.ladder.as_ref().expect("a ladder");
    assert_eq!((l.asked, l.named, f.plan.chosen.as_ref().map(|c| c.level)), ("kestrel", false, Some("kestrel")));
    assert!(l.plan.as_ref().is_some_and(|p| p.level == "kestrel") && l.steps.iter().all(|s| s.kind != StepKind::LowerLevel), "{:?}", l.steps);
    assert!(!l.report().contains("asks first") && !l.needs_confirmation(), "{}", l.report());
    let v = l.json();
    assert_eq!(
        (v["asked"].as_str(), v["loads"].as_bool(), v["needs_confirmation"].as_bool(), v["named"].as_bool()),
        (Some("kestrel"), Some(true), Some(false), Some(false))
    );
    // (and the line that says the level is lossy, as `run` says it: `cli::degrade_gate`)
    let words = unnamed_words("gemma-4-12B", "google/gemma-4-12B-it", "kestrel", &["penguin: too large".to_string()]).unwrap();
    assert_eq!(
        words,
        "No level was named: gemma-4-12B runs at the kestrel level, which is lossy (about 6.5 bits a weight, not the release's weights bit for bit): the first \
             of its levels that loads on this machine (penguin: too large). Name a level to hold it: google/gemma-4-12B-it:kestrel"
    );
    assert!(unnamed_words("m", "m", "hummingbird", &[])
        .unwrap()
        .contains("which is lossy (its experts at 2-3 bits, not the release's weights bit for bit): the first of its levels that loads on this machine. Name"));
    assert_eq!(unnamed_words("m", "m", "penguin", &[]), None);
    // (a model that loads as asked has nothing to say)
    let ok = planned(&args(&["fit", &format!("{}:kestrel", dir.to_str().unwrap()), "--machine", "rtx4090"])).unwrap();
    assert!(ok.ladder.as_ref().is_some_and(Ladder::is_as_asked) && ok.ladder.unwrap().report().is_empty());
}

/// The guide's calculator says what `fit` says (src/calculator.rs: `fit`'s functions, built for WebAssembly there). For recorded releases of the families
/// the catalog lists, on presets from a laptop's GPU to eight H100s, Apple's and AMD's, and on a preset changed, alone, served to 4 users, at a long
/// context and at a level named, its answer (the release given by its files, `Given`) is `fit --json`'s and `fit`'s text and refusal of the release's
/// planning directory (its config.json and its tensors' table: what `the_plans_are_the_recorded_ones` plans), the model's name aside.
/// `GLYD_FITCALC_WRITE=FILE` writes the requests and the answers, with the answers of a wider set (every preset, alone, served to 4, at a long context and
/// at each level, for the dense releases; every preset for a mixture of experts), which scripts/fitcalc_check.mjs asks of the WebAssembly build and
/// compares.
#[test]
fn the_calculator_says_what_fit_says() {
    let changed = serde_json::json!({"preset": "rtx4080s", "gpus": 2, "gpu_gib": 24, "ram_free_gib": 100});
    let cases: Vec<(&str, serde_json::Value, serde_json::Value)> = vec![
        ("gemma-4-12B-it", "rtx4060-laptop".into(), serde_json::json!({})),
        ("gemma-4-12B-it", "rtx4080s".into(), serde_json::json!({})),
        ("gemma-4-12B-it", "rtx4080s".into(), serde_json::json!({"level": "penguin"})),
        ("gemma-4-12B-it", "rtx4090".into(), serde_json::json!({"users": 4})),
        ("gemma-4-12B-it", "rtx4090".into(), serde_json::json!({"context": 131072})),
        ("gemma-4-12B-it", "m4max-64g".into(), serde_json::json!({})),
        ("gemma-4-12B-it", "rx7900xtx".into(), serde_json::json!({})),
        ("gemma-4-12B-it", changed.clone(), serde_json::json!({})),
        ("Qwen3.8-27B", "rtx4080s".into(), serde_json::json!({})),
        ("Qwen3.8-27B", "2x3090".into(), serde_json::json!({})),
        ("Qwen3.8-27B", "h100".into(), serde_json::json!({"users": 4})),
        ("DeepSeek-V4-Flash-0731", "rtx4090".into(), serde_json::json!({})),
        ("DeepSeek-V4-Flash-0731", changed, serde_json::json!({})),
        ("DeepSeek-V4-Flash-0731", "h100".into(), serde_json::json!({})),
        ("Kimi-K3", "dgx-spark".into(), serde_json::json!({})),
        ("GLM-5.3-Flash", "8xh100".into(), serde_json::json!({})),
        // (its hummingbird level its published codes pack's, the pack's meta.json given with the record and held in memory, as `fit` holds the Hub's
        // (`sizing::codes_pack`, #449); `fit` of the planning directory reads the same pack beside its weights)
        ("Qwen3.8-Flash-Next", "rtx4080s".into(), serde_json::json!({})),
        ("Qwen3.8-Flash-Next", "rtx4080s".into(), serde_json::json!({"level": "hummingbird"})),
        ("Qwen3.8-Flash-Next", "h100".into(), serde_json::json!({"users": 4})),
    ];
    let mut written = Vec::new();
    // (a release's record as the page has it (cargo xtask gen-fit-models): Qwen3.8-Flash-Next's with its published packs' meta.json, `codes_packs`)
    let packs: serde_json::Value = serde_json::from_str(&fixture("qwen4x_packs.json")).unwrap();
    let record_of = |name: &str| -> serde_json::Value {
        let mut r: serde_json::Value = serde_json::from_str(&fixture(&format!("headers/{name}.json"))).unwrap();
        if name == "Qwen3.8-Flash-Next" {
            r["codes_packs"] = packs["packs"].clone();
        }
        r
    };
    for (name, machine, extra) in cases {
        let record = record_of(name);
        let repo = record["repo"].as_str().unwrap().to_string();
        let mut request = serde_json::json!({"model": repo, "record": record, "machine": machine});
        for (k, v) in extra.as_object().unwrap() {
            request[k] = v.clone();
        }
        let answer: serde_json::Value = serde_json::from_str(&crate::calculator::answer(&request.to_string())).unwrap();
        // (the same release as a planning directory: its config.json and its tensors' table, and a changed machine as the file the answer gives)
        let dir = model_dir("fitcalc", name, record["config"].as_str().unwrap());
        recorded_release(name).1.write(&dir.join(crate::sizes::GGUF_TENSORS));
        if record.get("codes_packs").is_some() {
            release_pack(&dir.join("pack"), "precise-v2");
        }
        let machine = match request["machine"].as_str() {
            Some(preset) => preset.to_string(),
            None => {
                let file = dir.parent().unwrap().join(format!("machine-{name}.json"));
                std::fs::write(&file, answer["machine_file"].to_string()).unwrap();
                file.to_str().unwrap().to_string()
            }
        };
        let model = match extra["level"].as_str() {
            Some(l) => format!("{}:{l}", dir.to_str().unwrap()),
            None => dir.to_str().unwrap().to_string(),
        };
        let mut words = vec!["fit".to_string(), model, "--machine".to_string(), machine];
        for k in ["context", "users"] {
            if let Some(n) = extra[k].as_u64() {
                words.extend([format!("--{k}"), n.to_string()]);
            }
        }
        let case = format!("{name} {} {extra}", request["machine"]);
        let here = dir.to_str().unwrap();
        let named = |t: &str| t.replace(&serde_json::to_string(here).unwrap().trim_matches('"').to_string(), &repo).replace(here, &repo);
        match fit_report(&crate::args::Args::from(words)) {
            Ok(f) => {
                let json: serde_json::Value = serde_json::from_str(&named(&f.json.to_string())).unwrap();
                assert_eq!(answer["json"], json, "{case}: the JSON");
                assert_eq!(answer["text"].as_str(), Some(named(&f.text).as_str()), "{case}: the text");
                let code = f.refusal.as_ref().map_or(0, |r| r.code);
                let refusal = f.refusal.map(|r| serde_json::json!({"what": named(&r.what), "fix": named(&r.fix)}));
                assert_eq!((answer["code"].as_i64(), &answer["refusal"]), (Some(code as i64), &refusal.unwrap_or_default()), "{case}: the refusal");
            }
            Err(r) => {
                assert_eq!((answer["code"].as_i64(), answer["refusal"]["what"].as_str()), (Some(r.code as i64), Some(named(&r.what).as_str())), "{case}")
            }
        }
        assert!(answer["json"]["schema"] == SCHEMA || answer["code"] != 0, "{case}: {answer}");
        // (a release's hummingbird level, its published codes pack's: the page's answer has it, #449)
        if extra["level"] == "hummingbird" {
            assert_eq!((answer["code"].as_i64(), answer["json"]["level"].as_str()), (Some(0), Some("hummingbird")), "{case}: {}", answer["text"]);
        }
        written.push(serde_json::json!({"request": request, "answer": answer}));
    }
    if let Some(file) = std::env::var_os("GLYD_FITCALC_WRITE") {
        let mut variants = vec![serde_json::json!({}), serde_json::json!({"users": 4}), serde_json::json!({"context": 131072})];
        variants.extend(crate::levels::names_now().into_iter().map(|l| serde_json::json!({"level": l})));
        for (name, variants) in [
            ("gemma-4-12B-it", &variants[..]),
            ("Qwen3.8-27B", &variants[..]),
            ("DeepSeek-V4-Flash-0731", &variants[..2]),
            ("GLM-5.3-Flash", &variants[..2]),
            ("Qwen3.8-Flash-Next", &variants[..2]),
        ] {
            let record = record_of(name);
            for preset in Machine::PRESETS {
                for v in variants {
                    let mut request = serde_json::json!({"model": record["repo"], "record": record, "machine": preset});
                    for (k, x) in v.as_object().unwrap() {
                        request[k] = x.clone();
                    }
                    let answer: serde_json::Value = serde_json::from_str(&crate::calculator::answer(&request.to_string())).unwrap();
                    written.push(serde_json::json!({"request": request, "answer": answer}));
                }
            }
        }
        std::fs::write(file, serde_json::Value::Array(written).to_string()).unwrap();
    }
    let _ = std::fs::remove_dir_all(model_dir("fitcalc", "x", "{}").parent().unwrap());
}

/// `glyd-engine intake` says what `fit` says of a release at each level (`release_levels`, `fit`'s own functions: src/intake.rs prints it), and never
/// more. For every recorded header: the levels intake lists are the ones `fit` lists, in its order; a level intake says runs, `fit` plans on a machine
/// that holds any release (one GPU of 4 PiB, the computer's memory as much); a level it refuses, `fit` refuses in the same words there and on an H100
/// (where a level that runs may be refused for its memory alone). Intake read the support row's levels before, and said more than `fit` of twelve
/// releases: Ergo-mxfp8 ran at the four levels `fit` refused in the lowering's words; Ergo-bf16, Granite Swash 3B-A600M, Inkling and Inkling-Small at
/// the three lossy levels the packer did not save; Intern-S2-Mobius and Inkling 2 Small MXFP8 at levels the executor did not run; Nemotron 3.5
/// Lightning at a hummingbird its experts' width does not take; DeepSeek-V4's and Kimi-K3's releases at a hummingbird `fit` takes as their penguin.
/// Since the packer saves experts stacked a layer and the loaders decode MXFP8 stacks, both say each of those releases runs at every level of its row.
#[test]
#[cfg(feature = "dev")]
fn intake_says_what_fit_says() {
    let headers = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers");
    let mut names: Vec<String> =
        std::fs::read_dir(&headers).unwrap().filter_map(|e| e.unwrap().file_name().to_string_lossy().strip_suffix(".json").map(str::to_string)).collect();
    names.sort();
    let any = {
        let mut d = gpu("NVIDIA H100 80GB HBM3", Vendor::Nvidia, (9, 0), 80.0, 79.0, 13000);
        (d.total, d.free) = (1 << 52, 1 << 52);
        Machine {
            name: "any release".into(),
            devices: vec![d],
            ram_free: 1 << 52,
            ram_total: 0,
            ram_bandwidth: 300.0,
            cores: 64,
            arch: "x86_64".into(),
            peer: true,
            pairs: vec![],
        }
    };
    let h100 = Machine::preset("h100").unwrap();
    let mut refused = Vec::new();
    let mut parent = None;
    for name in &names {
        let (text, header) = recorded_release(name);
        let dir = model_dir("intake-fit", name, &text);
        header.write(&dir.join(crate::sizes::GGUF_TENSORS));
        parent = dir.parent().map(std::path::Path::to_path_buf);
        let model = dir.to_str().unwrap();
        let r = crate::intake::inspect(model, &text, &header).unwrap();
        let Some(Ok((row, levels))) = &r.runs else { panic!("{name}: {:?} {:?}", r.refusal, r.runs) };
        let c = mc(&text);
        let fam = crate::support::row_named(row).unwrap();
        let sh = shape_of(model, &c).unwrap();
        let a = args(&["fit", model]);
        let said: Vec<(&str, Option<&str>)> = levels.iter().map(|(l, no)| (l.as_str(), no.as_deref())).collect();
        let on_any = exact_options(&a, model, &c, None, fam, &sh, &any, 1, false, 1024.0).unwrap().0;
        assert_eq!(said, on_any.iter().map(|o| (o.level, o.why.as_deref())).collect::<Vec<_>>(), "{name}: intake, then fit where a machine holds it");
        // (each level refused, on a machine of today: the plan `fit` prints of that level is its refusal, in the same words)
        let (_, target, devs, reach) = sizing_inputs(&a, &h100, false).unwrap();
        for o in on_any.iter().filter(|o| o.why.is_some()) {
            let on_h100 = sizing::size(&a, model, &c, o.level, &devs, &target, &*reach, 1).map(|_| ()).unwrap_err().what;
            assert_eq!(Some(on_h100.as_str()), o.why.as_deref(), "{name} at {}: fit on an H100", o.level);
            refused.push(format!("{name} {}", o.level));
        }
    }
    if let Some(p) = parent {
        let _ = std::fs::remove_dir_all(p);
    }
    // (the releases whose experts are stacked a layer run at every level of their rows: the lossy ones saves of their experts a pack an expert, the
    // MXFP8 ones' stacks decoded as they are read)
    let lossy = ["kestrel", "linnet", "wren"];
    let stacked = ["Ergo-bf16", "Ergo-mxfp8", "granite-swash-3b-a600m", "Inkling", "Inkling-Small", "Intern-S2-Mobius"];
    let run: Vec<String> = stacked.iter().flat_map(|n| lossy.iter().map(move |l| format!("{n} {l}"))).chain(["Ergo-mxfp8 penguin".into()]).collect();
    let run: Vec<String> = run.into_iter().chain(["Inkling-2-Small-MXFP8 penguin".to_string()]).collect();
    for want in &run {
        assert!(!refused.contains(want), "{want}: {refused:?}");
    }
    // (and what is still refused is said so: Nemotron 3.5 Lightning at a hummingbird its experts' width does not take)
    assert!(refused.iter().any(|r| r == "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 hummingbird"), "{refused:?}");
}

/// The Apple GPU runs a dense model the Metal backend runs, at penguin from the release's files or a save of its packs and at the lossy levels from their
/// packs, where a Mac has one: `--device cpu` and `gpu` never take it, hummingbird leaves the CPU backend's plan (and `--device metal` refuses it in
/// words), and a computer with no Apple GPU refuses `--device metal`.
#[test]
fn the_apple_gpu_takes_the_dense_models_its_backend_runs() {
    let dense = crate::runtime::config::ModelConfig::parse(
        r#"{"architectures": ["GraniteForCausalLM"], "model_type": "granite", "hidden_size": 256, "intermediate_size": 704, "num_hidden_layers": 2,
        "num_attention_heads": 8, "num_key_value_heads": 2, "vocab_size": 512, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "max_position_embeddings": 4096,
        "attention_multiplier": 0.125, "embedding_multiplier": 4.0, "residual_multiplier": 0.5, "logits_scaling": 2.0, "tie_word_embeddings": false}"#,
    )
    .unwrap();
    let a = |v: Option<&str>| {
        let mut w = vec!["run", "m"];
        w.extend(v.map(|v| ["--device", v]).into_iter().flatten());
        crate::args::Args::from(w.into_iter().map(String::from))
    };
    use crate::weights::Layout;
    let penguin = HostWeights::of(Layout::Tiered, false, true);
    for d in ["cpu", "gpu"] {
        assert!(metal_choice(&a(Some(d)), &dense, penguin).unwrap().is_none());
    }
    match crate::runtime::metal::probe() {
        Some(g) => {
            let saved = HostWeights::of(Layout::Tiered, true, true);
            for held in [penguin, saved].into_iter().chain([Layout::Int6, Layout::Int5, Layout::Int4].map(|l| HostWeights::of(l, false, true))) {
                assert_eq!(metal_choice(&a(None), &dense, held).unwrap().map(|g| g.name), Some(g.name.clone()), "{held:?}");
                assert_eq!(metal_choice(&a(Some("metal")), &dense, held).unwrap().map(|g| g.name), Some(g.name.clone()), "{held:?}");
            }
            let hummingbird = HostWeights::Packed(Layout::Hummingbird);
            assert!(metal_choice(&a(None), &dense, hummingbird).unwrap().is_none());
            assert!(metal_choice(&a(Some("metal")), &dense, hummingbird).unwrap_err().what.contains("hummingbird"));
        }
        None => {
            assert!(metal_choice(&a(None), &dense, penguin).unwrap().is_none());
            assert!(metal_choice(&a(Some("metal")), &dense, penguin).unwrap_err().what.contains("Metal names no GPU"));
        }
    }
}

/// A model with a kind of layer the Metal backend has no kernel for is refused by that kind's name, with the block it is first at, on every system: what a
/// Mac says as it runs the model on its processor instead (`metal_lacks`), where it said that no GPU was found.
#[test]
fn a_mac_names_the_kind_its_gpu_lacks() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/headers/Unlimited-OCR-2.json")).unwrap();
    let h: serde_json::Value = serde_json::from_str(&text).unwrap();
    let c = crate::runtime::config::ModelConfig::parse(h["config"].as_str().unwrap()).unwrap();
    let why = crate::runtime::metal::takes::runs_all(&crate::runtime::describe::describe_config(&c).unwrap()).unwrap_err().msg;
    assert!(why.starts_with("a Mac's GPU does not run ") && why.contains("an indexer by the entmax of its blocks"), "{why}");
    assert!(!why.contains('\n') && why.len() < 300, "{why}");
    let held = HostWeights::of(crate::weights::Layout::Int6, false, true);
    assert_eq!(metal_lacks(&c, held), crate::runtime::metal::probe().map(|_| why));
}

/// A Mac's GPU plans each level it runs in the memory it shares with the CPU, at the level's own size: the most faithful that fits is chosen, so a model
/// too large for the GPU at penguin runs at kestrel; hummingbird is listed with why.
#[test]
fn a_macs_gpu_plans_every_level_it_runs() {
    let g = crate::runtime::metal::AppleGpu { name: "Apple M4".into(), unified: true, working_set: 18 << 30, allocated: 0, max_buffer: 14 << 30 };
    let sh = Shape { embed: 1e8, dense: 3.4e9, kv_full: 1000.0, release_bits: 16.0, max_ctx: 32768, ..Default::default() };
    let on = |free: u64| host_plan(&sh, &Machine { ram_free: free, ram_total: 24 << 30, ..Machine::cpu_only() }, Ask::default(), Some(&g));
    let p = on(18 << 30);
    let c = chosen(&p);
    assert_eq!((c.level, c.placement.clone(), c.unmodelled), ("penguin", Some(Placement::Metal { slow: true }), Some(METAL_UNMODELLED)));
    let sizes: Vec<u64> = p.options.iter().filter(|o| o.why.is_none()).map(|o| o.weights).collect();
    assert_eq!(sizes.len(), 4);
    assert!(sizes.windows(2).all(|w| w[1] < w[0]), "each level smaller than the one before: {sizes:?}");
    assert_eq!(p.options.iter().find(|o| o.level == "hummingbird").and_then(|o| o.why.as_deref()), Some(METAL_NO_HUMMINGBIRD));
    let tight = on(sizes[0] + host_margin());
    assert_eq!(chosen(&tight).level, "kestrel");
    // (a server's users: each has keys and values of its own, so a level that fits for one may not fit for sixteen, as `serve` has it)
    let served = |users: usize, free: u64| {
        let ask = Ask { context: Some(32768), users, ..Ask::default() };
        host_plan(&sh, &Machine { ram_free: free, ram_total: 24 << 30, ..Machine::cpu_only() }, ask, Some(&g))
    };
    let one = chosen(&served(1, 18 << 30)).host.clone().unwrap();
    let sixteen = served(16, one.need());
    assert_eq!((chosen(&served(1, one.need())).level, chosen(&served(16, one.need() + 15 * one.kv)).level), ("penguin", "penguin"));
    let penguin = sixteen.options.iter().find(|o| o.level == "penguin").unwrap();
    assert!(penguin.why.as_deref().is_some_and(|w| w.contains("for 32768 tokens for each of 16 users")), "{:?}", penguin.why);
}

/// Where nothing says how fast a Mac is, what it reads for a token against what its memory brings says whether a model is slow there: a lower level reads less,
/// and of a mixture of experts the active ones alone are read.
#[test]
fn a_macs_plan_says_what_its_memory_is_slow_with() {
    let slow = |chip: &str, sh: &Shape| -> Vec<(&'static str, bool)> {
        let g = crate::runtime::metal::AppleGpu { name: chip.into(), unified: true, working_set: 200 << 30, allocated: 0, max_buffer: 14 << 30 };
        let p = host_plan(sh, &Machine { ram_free: 200 << 30, ram_total: 256 << 30, ..Machine::cpu_only() }, Ask::default(), Some(&g));
        let slow = |o: &Candidate| matches!(o.placement, Some(Placement::Metal { slow: true }));
        p.options.iter().filter(|o| o.why.is_none()).map(|o| (o.level, slow(o))).collect()
    };
    let small = Shape { embed: 1e8, dense: 3.4e9, kv_full: 1000.0, release_bits: 16.0, max_ctx: 32768, ..Default::default() };
    let on = |chip: &str, sh: &Shape| slow(chip, sh).into_iter().filter(|(_, s)| !s).map(|(l, _)| l).collect::<Vec<_>>();
    assert_eq!((on("Apple M1", &small), on("Apple M4", &small)), (vec!["wren"], vec!["kestrel", "linnet", "wren"]));
    assert_eq!(on("Apple M4 Pro", &small), ["penguin", "kestrel", "linnet", "wren"]);
    let large = Shape { dense: 27e9, ..small.clone() };
    assert_eq!((on("Apple M4 Pro", &large), on("Apple M3 Ultra", &large)), (vec![], vec!["kestrel", "linnet", "wren"]));
    // (as large, and a token reads a sixteenth of its experts)
    let experts = Shape { dense: 1e9, routed: 26e9, experts: 128, topk: 8, ..small.clone() };
    assert!(on("Apple M4", &experts).contains(&"wren"), "{:?}", slow("Apple M4", &experts));
    let brings = |n: &str| apple_bandwidth(n);
    assert_eq!(["Apple M1", "Apple M2 Pro", "Apple M3 Max", "Apple M5 Ultra", "Apple A18 Pro"].map(brings), [68.0, 200.0, 300.0, 1200.0, 60.0]);
    // (a chip that came out after this table: its generation's plain one, else the newest)
    assert_eq!(["Apple M6 Max", "Apple M9 Pro", ""].map(brings), [153.0; 3]);
}

/// The Metal backend's plan counts what it holds: a bf16 release's weights at two bytes, an f16 release's at four (held as f32), an f32 release's at four;
/// its keys and values in bf16, half the CPU backend's f32.
#[test]
fn the_metal_plan_counts_an_f16_release_at_four_bytes_a_weight() {
    let cfg = |dtype: &str| {
        crate::runtime::config::ModelConfig::parse(&format!(
            r#"{{"architectures": ["GraniteForCausalLM"], "model_type": "granite", "hidden_size": 256, "intermediate_size": 704, "num_hidden_layers": 2,
            "num_attention_heads": 8, "num_key_value_heads": 2, "vocab_size": 512, "rms_norm_eps": 1e-5, "max_position_embeddings": 4096, "torch_dtype": "{dtype}"}}"#
        ))
        .unwrap()
    };
    let at = |dtype: &str| {
        let c = cfg(dtype);
        let sh = Shape::from_model(&c).unwrap();
        (cpu_bytes(&sh, 1024), cpu_bytes(&metal_shape(&sh, &c, None), 1024))
    };
    let ((cb, kb), (mb, mkv)) = at("bfloat16");
    assert_eq!((mb, 2 * mkv), (cb, kb), "bf16: the weights as the CPU backend counts them, the keys and values at half");
    let ((cf, _), (mf, mfkv)) = at("float16");
    assert_eq!((cf, mf, mfkv), (cb, 2 * cb, mkv), "f16: twice its two bytes a weight on Metal");
    let ((_, _), (m32, _)) = at("float32");
    assert_eq!(m32, 2 * cb);
}
