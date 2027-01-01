//! The plans of Gemma 4's two smallest sizes, whose layers read a table by token (`kinds::PerLayerIn::own`): the table in the computer's memory at the bytes it is stored in, or on the GPU, lossless, in
//! what every other part of the plan leaves free; and the tensors no layer reads left out. A part of src/plan.rs's tests (`plan::tests`), kept in a file of its own.

use super::*;
use crate::runtime::config::mc;
use crate::weights::Layout;

const TABLE: &str = "model.language_model.embed_tokens_per_layer.weight";

/// The two releases' headers: their table is the one tensor read on the host, 262,144 rows of a layer's 256 values for each layer; the weights a level counts are the tensors the description reads, without
/// the table and without the keys, values and key norms that the files hold for the layers on another's keys.
#[test]
fn the_smallest_gemma4_sizes_count_what_a_run_reads() {
    for (name, layers, shared, table_bytes) in [("gemma-4-E2B-it", 35u64, 20usize, 4_697_620_480u64), ("gemma-4-E4B-it", 42, 18, 5_637_144_576)] {
        let (config, table) = recorded_release(name);
        let c = mc(&config);
        assert_eq!((crate::dynamic::tables::host_names(&c), crate::dynamic::tables::ngram_names(&c)), (vec![TABLE.to_string()], vec![TABLE.to_string()]));
        assert_eq!(table_bytes, 262_144 * layers * 256 * 2);
        let d = crate::runtime::describe::describe_config(&c).unwrap();
        let read: std::collections::BTreeSet<String> = d.names().into_iter().collect();
        let dead = |n: &str| !read.contains(n) && [".k_proj.", ".v_proj.", ".k_norm."].iter().any(|x| n.contains(x)) && n.contains("language_model.layers.");
        assert_eq!(table.rows.iter().filter(|r| dead(&r.name)).count(), 3 * shared, "{name}");
        let bytes: u64 = table.rows.iter().filter(|r| read.contains(&r.name) && r.name != TABLE).map(|r| r.bytes).sum();
        let a = args(&["run", name]);
        // (no level's save packs a layer's branch, nor the table: they are kept as the release has them, and the branch packed lossless as it loads)
        let low = crate::dynamic::split::lowered_described(&d, layers as usize, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let (packs, kept) = crate::pack::described(&d, &low).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(packs.iter().flat_map(|p| &p.parts).all(|(n, _)| !n.contains("per_layer")), "{name}");
        assert_eq!(kept.iter().filter(|t| t.name.contains(".per_layer_input_gate.") || t.name.contains(".per_layer_projection.")).count(), 2 * layers as usize);
        // (the table, and three products a layer)
        let own = low.lossless();
        assert_eq!((own.len(), own[0]), (1 + 3 * layers as usize, low.layer_table().unwrap()));
        assert!(own[1..].iter().all(|&k| low.mats[k].members[0].contains("per_layer")), "{name}");
        for l in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4] {
            let lv = sizing::level_of(&a, name, name, l, &c, None, None, None).unwrap_or_else(|r| panic!("{}", r.what));
            let t = lv.layered.expect("a table its loader can hold on the GPU");
            assert_eq!((lv.bf16, lv.tables, t.stored, lv.embed), (bytes, table_bytes, table_bytes, None), "{name} {l:?}");
            // (lossless at every level: about two thirds of its bf16)
            assert!((0.65..0.76).contains(&(t.held as f64 / table_bytes as f64)), "{t:?}");
            assert_eq!(lv.draft, None, "{name}: no draft model comes with it");
        }
    }
}

/// The table is on the GPU exactly where what the rest of the plan leaves free holds it, and the plan is then the one without it in every other word: no user and no token of context is given up for it.
#[test]
fn the_per_layer_table_is_on_the_gpu_where_everything_else_leaves_room() {
    let (config, _) = recorded_release("gemma-4-E4B-it");
    let (c, name) = (mc(&config), "gemma-4-E4B-it");
    let (mut there, mut not) = (0, 0);
    for (users, layout) in [("1", Layout::Int4), ("4", Layout::Int4), ("4", Layout::Tiered)] {
        let a = args(&["serve", name, "--users", users]);
        let lv = sizing::level_of(&a, name, name, layout, &c, None, None, None).unwrap_or_else(|r| panic!("{}", r.what));
        let t = lv.layered.unwrap();
        for free in (4..=48u64).map(|g| g << 29) {
            let Ok(p) = sizing::lossy_plan_of(&a, name, layout, &c, free, "g", None, &[], None, &lv) else { continue };
            let p = p.with_tables(lv.tables);
            let w = sizing::with_layered(p.clone(), lv.layered);
            assert_eq!(w.layered > 0, p.gpu_total() + t.held <= free, "{}", w.text());
            assert_eq!(w.text().contains("its per-layer table ("), w.layered > 0, "{}", w.text());
            if w.layered == 0 {
                assert_eq!(w, p);
                not += 1;
                continue;
            }
            assert!(w.gpu_total() <= free && w.weights_on_gpu() == p.weights_on_gpu() + t.held && w.tables == 0, "{}", w.text());
            assert_eq!(LoadPlan { weights: p.weights, tables: p.tables, layered: 0, ..w }, p);
            there += 1;
        }
    }
    // (cut over GPUs: refused in words)
    let a = args(&["run", name, "--split", "21"]);
    let lv = sizing::level_of(&a, name, name, Layout::Tiered, &c, None, None, None).unwrap_or_else(|r| panic!("{}", r.what));
    let said = sizing::lossy_plan_of(&a, name, Layout::Tiered, &c, 22 << 30, "g", None, &[], None, &lv).err().map(|r| r.what).unwrap_or_default();
    assert!(said.contains("loads on one GPU"), "{said}");
    assert!(there > 20 && not > 5, "{there} with it on the GPU, {not} without");
}

/// The whole way, of three machines: an 8 GB card holds the model at a block level with the table in the computer's memory; one of 16 GB and one of 24 GB hold every weight lossless, the table with them.
#[test]
fn the_smallest_gemma4_sizes_fit_small_cards() {
    let (config, table) = recorded_release("gemma-4-E4B-it");
    let dir = model_dir("gemma-e4b", "gemma-4-E4B-it", &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let fit = |machine: &str| {
        let words = ["fit".to_string(), dir.display().to_string(), "--machine".into(), machine.into()];
        fit_report(&crate::args::Args::from(words)).unwrap_or_else(|r| panic!("{machine}: {}", r.what))
    };
    let f = fit("rtx4060-laptop");
    assert_eq!((f.json["level"].as_str(), f.json["tables_bytes"].as_u64()), (Some("kestrel"), Some(5_637_144_576)), "{}", f.text);
    assert!(f.json["layer_table_on_gpu_bytes"].is_null(), "{}", f.text);
    for m in ["rtx4080s", "rtx4090"] {
        let f = fit(m);
        assert_eq!((f.json["level"].as_str(), f.json["tables_bytes"].as_u64()), (Some("penguin"), None), "{}", f.text);
        assert!(f.json["layer_table_on_gpu_bytes"].as_u64().is_some_and(|b| b > 3 << 30), "{}", f.text);
    }
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// At wren the attention and the embedding are at six bits where the GPU has the room for that beside the context, and at four where it has not; the plan says so, a larger GPU never has fewer
/// of them at six.
#[test]
fn the_attention_and_the_embedding_are_at_six_bits_where_there_is_room() {
    let (config, table) = recorded_release("gemma-4-E4B-it");
    let dir = model_dir("gemma-e4b-parts", "gemma-4-E4B-it", &config);
    // (the release's files by their headers, which say what a pack takes on the disk)
    let tensors: serde_json::Map<String, serde_json::Value> = table.rows.iter().map(|r| (r.name.clone(), serde_json::json!([r.dtype, r.shape]))).collect();
    header_only_checkpoint(&dir, &serde_json::json!({ "tensors": tensors }).to_string());
    let (c, at) = (mc(&config), dir.to_str().unwrap());
    let a = args(&["serve", at]);
    let plan = |gib: u64| sizing::lossy_plan_over(&a, at, Layout::Int4, &c, None, gib << 30, "g", None, None, &[]);
    let (mut six, mut four) = (0, 0);
    for gib in 3..=24u64 {
        let Ok(p) = plan(gib) else { continue };
        assert!(p.gpu_total() <= gib << 30, "{}", p.text());
        match p.rest {
            Some(t) => {
                use crate::parts::Part;
                assert_eq!([Part::Attention, Part::Embedding, Part::Mlp].map(|x| t.at(x)), [Layout::Int6, Layout::Int6, Layout::Int4]);
                six += 1;
            }
            None => {
                assert_eq!(six, 0, "{gib} GiB has the room a smaller GPU had");
                four += 1;
            }
        }
    }
    assert!(six > 10, "{six} at six bits, {four} at four");
    // (`fit` says which parts, and the pack it names is of the same)
    let f = fit_report(&crate::args::Args::from(["fit".to_string(), format!("{at}:wren"), "--machine".into(), "rtx4080s".into()]))
        .unwrap_or_else(|r| panic!("{}", r.what));
    assert!(f.text.contains("note: at this level the attention and the embedding in six bits, everything else in four bits"), "{}", f.text);
    assert!(f.text.contains(" OUT --level wren --parts attention=kestrel,embedding=kestrel,rest=wren)"), "{}", f.text);
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// A step is timed by what it reads: the tables of which it reads a few rows are in neither the embedding nor the dense matrices that it reads whole, whichever of the two their names count them in (Gemma
/// 4's table by token among the embeddings, Qwen4's n-gram table among the layers' matrices), and everything else is.
#[test]
fn a_step_is_not_timed_by_the_tables_it_reads_rows_of() {
    for (name, in_embed) in [("gemma-4-E4B-it", true), ("Qwen4-35B-A3B", false)] {
        let (config, table) = recorded_release(name);
        let c = mc(&config);
        let names = crate::dynamic::tables::ngram_names(&c);
        let plain = Shape::from_model(&c).unwrap().with_table(&table);
        let sh = plain.clone().with_tables(&table, &names);
        assert!(!names.is_empty() && sh.tables > 1e9 && (sh.embed, sh.dense) == (plain.embed, plain.dense), "{name}: {sh:?}");
        assert_eq!(sh.tables_embed, if in_embed { sh.tables } else { 0.0 }, "{name}");
        // (the matrices themselves, by their names; not the integers beside a table, its offsets, which are no weights)
        let of = |part: &dyn Fn(crate::sizes::Part) -> bool| -> f64 {
            let rows = table.rows.iter().filter(|r| !names.contains(&r.name) && part(crate::sizes::classify(&r.name, sh.layers)));
            rows.filter_map(crate::sizes::Row::params).map(|n| n as f64).sum()
        };
        use crate::sizes::Part;
        let want =
            (of(&|p| p == Part::Embedding), of(&|p| matches!(p, Part::Attention | Part::Mlp | Part::SharedExperts | Part::Other) || p == Part::Mtp && sh.mtp));
        assert_eq!(sh.read_whole(), want, "{name}");
        // (and the step's bytes: less by the table, a prompt's products too)
        let (with, without) = (reads_of(&plain, 4.5, 4.5, 1000.0, 1.0), reads_of(&sh, 4.5, 4.5, 1000.0, 1.0));
        let less = if in_embed && sh.head > 0.0 { 0.0 } else { sh.tables * 4.5 / 8.0 };
        assert!((with.0 - without.0 - less).abs() < 1.0 && with.1 == without.1, "{name}: {with:?} and {without:?}");
    }
    // (a model with no such table is timed as it was)
    let (config, table) = recorded_release("LFM3-1.7B");
    let sh = Shape::from_model(&mc(&config)).unwrap().with_table(&table);
    assert_eq!(sh.read_whole(), (sh.embed, sh.dense));
}

/// What `fit` says of the models that read rows of large tables, beside what they ran at with one user: Gemma 4's smallest sizes on an L4 (benchmarks/gpu/l4-gemma4-e4b-e2b-2026-12-30; at wren as it was
/// then, every part in four bits), Qwen4 on an RTX 4080 SUPER with experts in the computer's memory (benchmarks/gpu/rtx4080s-qwen4-35b-a3b-2026-12-08) and whole on an L4, from a GGUF packed at the level.
#[test]
fn a_model_with_tables_is_predicted_as_it_was_read() {
    let mut said = Vec::new();
    for (name, level, machine, read) in [
        ("gemma-4-E4B-it", "penguin", "l4", 34.1),
        ("gemma-4-E4B-it", "wren", "l4", 74.7),
        ("gemma-4-E2B-it", "penguin", "l4", 62.6),
        ("gemma-4-E2B-it", "wren", "l4", 125.9),
        ("Qwen4-35B-A3B", "kestrel", "rtx4080s", 77.8),
        ("Qwen4-35B-A3B", "wren", "rtx4080s", 111.4),
        ("Qwen4-35B-A3B", "wren", "l4", 82.4),
    ] {
        let (config, table) = recorded_release(name);
        let dir = model_dir("read-speeds", name, &config);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        let words = [
            "fit".to_string(),
            format!("{}:{level}", dir.display()),
            "--machine".into(),
            machine.into(),
            "--context".into(),
            "8192".into(),
            "--users".into(),
            "1".into(),
        ];
        let f = fit_report(&crate::args::Args::from(words)).unwrap_or_else(|r| panic!("{name}: {}", r.what));
        let says = f.json["tokens_per_second"].as_f64().unwrap_or_else(|| panic!("{name}: {}", f.text));
        said.push((name, level, machine, says, read));
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }
    assert!(said.iter().all(|(.., says, read)| (0.75..1.25).contains(&(says / read))), "{said:#?}");
}
