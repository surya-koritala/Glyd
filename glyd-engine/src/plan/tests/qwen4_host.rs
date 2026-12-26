//! Qwen4's plan at a block level against what its load takes besides the GPU's weights (#970, #996): the tables it reads by rows on the host and
//! its vision tower's room for an image. A part of src/plan.rs's tests (`plan::tests`), kept in a file of its own.

use super::*;
use crate::runtime::config::mc;

/// #970: Qwen4's release at a block level (its recorded headers) counts the tables it reads by rows on the host, its n-gram table (128 members of 305 MiB)
/// and its embedding, 41,978,036,224 bytes as stored, as its penguin and hummingbird levels do: among its weights and not the GPU's, `lockable_bytes` what
/// a load maps and `lock` locks (a load under a limit of 64 KiB refused a lock of exactly these bytes), in the page cache where they are not locked. Under
/// `--load-mode lock` the plan's memory check counts them: on the 16 GB card's machine (56 GiB free) wren is refused, its 39.1 GiB of tables beside its
/// 16.9 GiB of experts, where without the mode it loads; on an H100's machine the n-gram table is locked, the embedding being on the GPU there. Before, a block level's plan had no tables: 0 lockable.
#[test]
fn a_block_level_of_qwen4_counts_its_tables_on_the_host() {
    let (config, table) = recorded_release("Qwen4-35B-A3B");
    let dir = model_dir("qwen4-tables", "Qwen4-35B-A3B", &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let host: std::collections::HashSet<String> = crate::dynamic::tables::host_names(&mc(&config)).into_iter().collect();
    let tables: u64 = table.rows.iter().filter(|r| host.contains(&r.name)).map(|r| r.bytes).sum();
    assert_eq!((host.len(), tables), (129, 40_960_917_504 + 1_017_118_720));
    let fit = |level: &str, machine: &str, more: &[&str]| {
        let mut words: Vec<String> = ["fit", &format!("{}:{level}", dir.to_str().unwrap()), "--machine", machine].map(String::from).to_vec();
        words.extend(more.iter().map(|s| s.to_string()));
        fit_report(&crate::args::Args::from(words))
    };
    for level in ["kestrel", "linnet", "wren"] {
        let f = fit(level, "rtx4080s", &[]).unwrap_or_else(|r| panic!("{level}: {}", r.what));
        let (j, load) = (&f.json, &f.json["load"]);
        let n = |v: &serde_json::Value, k: &str| v[k].as_u64().unwrap_or_else(|| panic!("{level}: {k} in {v}"));
        assert_eq!((j["level"].as_str(), n(j, "tables_bytes"), n(load, "lockable_bytes")), (Some(level), tables, tables), "{}", f.text);
        // (the weights the GPU holds are the text model's and the places' alone; the experts pinned; the tables in the page cache under auto)
        let (ram, places) = (n(&j["experts"], "ram_bytes"), n(&j["experts"], "gpu_bytes"));
        assert_eq!(n(j, "weights_bytes") - n(j, "weights_on_gpu_bytes"), tables + ram - places, "{}", f.text);
        assert_eq!((n(load, "pinned_bytes"), n(load, "locked_bytes")), (ram, 0), "{level}");
        assert!(n(load, "page_cache_bytes") >= tables && f.text.contains("its tables read by rows (39.1 GiB)"), "{}", f.text);
    }
    // (under lock, on the 16 GB card's machine: what it locks beside the experts is more than the computer has free)
    let said = match fit("wren", "rtx4080s", &["--load-mode", "lock"]) {
        Err(r) => r.what,
        Ok(f) => format!("{} {}", f.text, f.refusal.map_or(String::new(), |r| r.what)),
    };
    assert!(said.contains("with --load-mode lock locks its 39.1 GiB of tables read by rows") && said.contains("56.0 GiB free"), "{said}");
    let f = fit("wren", "h100", &["--load-mode", "lock"]).unwrap();
    assert!(f.refusal.is_none(), "{:?}", f.refusal.map(|r| r.what));
    // (there the plan has room for the token embedding on the GPU, so the n-gram table alone is read, and locked, on the host)
    let grams = 40_960_917_504;
    assert_eq!((f.json["load"]["locked_bytes"].as_u64(), f.json["load"]["lockable_bytes"].as_u64()), (Some(grams), Some(grams)), "{}", f.text);
    assert!(f.json["tables_bytes"].as_u64() == Some(grams) && f.json["embedding_on_gpu_bytes"].as_u64().is_some_and(|b| b < tables - grams), "{}", f.text);
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// #996: Qwen4's vision tower (333 tensors, 893,142,496 bytes of bf16 in its files) is read from its files for each image, one block's weights at a time
/// (src/vision.rs `Tower::run_seen`), so no GPU holds its weights; what an image takes while the tower reads it, the room the executor keeps free beside
/// its pools from the load on (src/dynamic/rows.rs), is the plan's at every level that loads it: the engine's work and the tower's room for an image of
/// the most pixels (1,048,576: 1,024 image tokens; on an RTX 4080 SUPER such an image took 148 MiB at its peak). Before, a block level's plan counted the
/// engine's work alone and the tower fit only by the plan's slack.
#[test]
fn every_level_of_qwen4_counts_its_vision_towers_room() {
    let (config, table) = recorded_release("Qwen4-35B-A3B");
    let c = mc(&config);
    let d = crate::runtime::describe::describe_config(&c).unwrap();
    let room = sizing::tower_room(&d, &c);
    let v = d.desc.vision.as_ref().expect("a Qwen-VL tower");
    assert_eq!(room, crate::vision::Tower::bytes(v, (1 << 20) / (v.patch * v.patch)) as u64);
    assert!(((100 << 20)..(300 << 20)).contains(&room), "{room}");
    let tower: u64 = table.rows.iter().filter(|r| matches!(crate::sizes::classify(&r.name, 40), crate::sizes::Part::Vision)).map(|r| r.bytes).sum();
    assert_eq!(tower, 893_142_496);
    let dir = model_dir("qwen4-tower", "Qwen4-35B-A3B", &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    for (level, machine) in [("kestrel", "rtx4080s"), ("linnet", "rtx4080s"), ("wren", "rtx4080s"), ("wren", "rtx4090")] {
        let words = ["fit", &format!("{}:{level}", dir.to_str().unwrap()), "--machine", machine].map(String::from);
        let f = fit_report(&crate::args::Args::from(words)).unwrap_or_else(|r| panic!("{level} on {machine}: {}", r.what));
        let j = &f.json;
        // (one GPU that holds the whole model has the room of a round of guesses too; with experts in the computer's memory none is made)
        let guesses = if machine == "rtx4090" { crate::dynamic::guess_room(&sizing::lowered("Qwen4-35B-A3B", &c, 32_768).unwrap()) } else { 0 };
        assert_eq!((j["level"].as_str(), j["work_bytes"].as_u64()), (Some(level), Some(LOSSY_WORK + room + guesses)), "{level} on {machine}: {}", f.text);
        assert!(j["gpu_total_bytes"].as_u64() <= j["free_bytes"].as_u64(), "{}", f.text);
    }
    // (a model with no tower: none)
    let dense = mc(DENSE_36L);
    assert_eq!(crate::runtime::describe::describe_config(&dense).map_or(0, |d| sizing::tower_room(&d, &dense)), 0);
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}
