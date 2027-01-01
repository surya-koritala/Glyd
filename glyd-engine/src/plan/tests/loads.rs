//! A plan against its load: loaded and measured on the GPU it names, remembered, read by the GPU check.
//! A part of src/plan.rs's tests (`plan::tests`), kept in a file of its own.

use super::*;

/// The GPU a plan names is the GPU its model loads on and is measured on, whichever it is: on two RTX A6000s, a Qwen3.5-layout model one of them holds is
/// planned on the one with more memory free, at penguin (the dynamic route: `Spread::devices`) and at kestrel (one GPU: the ladder's `Placement`); the dynamic
/// route's opener loads it there (`split::plan_opts`) and `usercheck --ctx plan` loads and measures it there (`LoadPlan::first_gpu`), not on GPU 0 for being
/// the first. (A machine of two GPUs, 2026-11-26: usercheck took GPU 0 for a plan of GPU 1, read 0 MiB taken there and launched GPU 0's kernels.)
#[test]
fn a_plan_is_loaded_and_measured_on_the_gpu_it_names() {
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let dir = model_dir("q35-two-gpus", "Qwen3.5-9B", &json::to_compact(q35.get("Qwen/Qwen3.5-9B").unwrap()));
    header_only_checkpoint(&dir, &qwen35_tensors("Qwen3.5-9B").unwrap());
    let model = dir.to_str().unwrap();
    let gpu = |free: f64| format!(r#"{{"name": "NVIDIA RTX A6000", "cc": [8, 6], "total_gib": 48, "free_gib": {free}}}"#);
    for (frees, want) in [([30.0, 46.0], 1usize), ([46.0, 30.0], 0)] {
        let machine = dir.parent().unwrap().join(format!("2xa6000-{want}.json"));
        std::fs::write(&machine, format!(r#"{{"name": "2xa6000", "gpus": [{}, {}], "ram_free_gib": 200}}"#, gpu(frees[0]), gpu(frees[1]))).unwrap();
        for level in ["penguin", "kestrel"] {
            let f = planned(&args(&["fit", &format!("{model}:{level}"), "--machine", machine.to_str().unwrap()])).unwrap();
            let c = f.plan.chosen.unwrap_or_else(|| panic!("{level} {frees:?}: {:?}", f.refusal));
            let lp = c.load.clone().unwrap_or_else(|| panic!("{level} {frees:?}: an estimate alone"));
            assert_eq!(c.placement.as_ref().map(Placement::first_gpu), Some(want), "{level} {frees:?}: the ladder's GPU");
            assert_eq!(lp.first_gpu(c.placement.as_ref()), want as i32, "{level} {frees:?}: usercheck's GPU");
            if let Some(sp) = &lp.spread {
                assert_eq!(sp.devices, vec![want as i32], "{level} {frees:?}: whole on one GPU");
                assert_eq!(crate::dynamic::split::plan_opts(&lp).unwrap().device, want as i32, "{level} {frees:?}: the opener's GPU");
            }
        }
    }
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// The plan that loaded is kept by model, level and GPU, and `fit` says what it took here before and whether the plan it makes now is the same.
#[test]
fn the_plan_that_loaded_is_remembered() {
    let dir = model_dir("memo", "gemma-4-12B", &fixture("gemma4_12b_config.json"));
    let model = format!("{}:kestrel", dir.to_str().unwrap());
    let f = planned(&args(&["fit", &model, "--machine", "rtx4080s"])).unwrap();
    let c = f.plan.chosen.unwrap();
    let lp = c.load.clone().unwrap();
    let root = std::env::temp_dir().join(format!("glyd-plan-memo-root-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    assert!(remembered(&root, &model, &c).is_none(), "nothing loaded yet");
    remember_in(&root, &model, &lp, lp.weights, lp.gpu_total() - lp.reserve - (200 << 20));
    let again = recall_in(&root, &model, lp.level, &lp.gpu).unwrap();
    assert_eq!((again["plan"]["context"].as_u64(), again["schema"].as_str()), (Some(lp.context as u64), Some(SCHEMA)));
    assert!(remembered(&root, &model, &c).unwrap().contains("the same plan"));
    // (another context asked for: a different plan)
    let f = planned(&args(&["fit", &model, "--machine", "rtx4080s", "--context", "8192"])).unwrap();
    assert!(remembered(&root, &model, f.plan.chosen.as_ref().unwrap()).unwrap().contains("a different plan"));
    // (another GPU, another level: not the same memory)
    assert!(recall_in(&root, &model, "linnet", &lp.gpu).is_none() && recall_in(&root, &model, lp.level, "NVIDIA L4").is_none());
    // a ready-made download's is found by the model's name, and the model's by the download's; so is one that an earlier version kept under the download's own name
    let (named, repo) = ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "glyd/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16-wren");
    let there = |model: &str| recall_in(&root, model, "wren", "NVIDIA L4").is_some();
    assert!(![named, repo].into_iter().any(there));
    std::fs::write(memo_under(&root, repo, "wren", "NVIDIA L4"), "{}").unwrap();
    assert_eq!([named, repo].map(there), [false, true]);
    let at = memo_file(&root, repo, "wren", "NVIDIA L4");
    assert_eq!(at, memo_file(&root, &format!("{named}:wren"), "wren", "NVIDIA L4"));
    std::fs::write(&at, "{}").unwrap();
    assert_eq!([named, repo].map(there), [true, true]);
    let _ = std::fs::remove_dir_all(&root);
}

/// The GPU job's check (cargo xtask ci-plan-check: xtask/src/ci_plan_check.rs) accepts the report of a load that took what the plan said, from the JSON `fit --json` prints, and fails one that took
/// more of the GPU than planned or loaded another plan.
#[test]
fn the_gpu_check_reads_the_plan_and_the_report() {
    let dir = model_dir("check", "gemma-4-12B", &fixture("gemma4_12b_config.json"));
    let model = format!("{}:kestrel", dir.to_str().unwrap());
    let f = planned(&args(&["fit", &model, "--machine", "rtx4080s"])).unwrap();
    let c = f.plan.chosen.as_ref().unwrap();
    let lp = c.load.as_ref().unwrap();
    let out = std::env::temp_dir().join(format!("glyd-plan-check-{}", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    let run = |report: String| {
        std::fs::write(out.join("fit.json"), c.json("m", &f.machine)).unwrap();
        std::fs::write(out.join("loaded.json"), report).unwrap();
        // (the task as the job runs it: cargo builds xtask, the standard library only, beside this build)
        let workspace = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../Cargo.toml");
        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
        let task = ["run", "--quiet", "--package", "xtask", "--manifest-path"];
        let files = [out.join("fit.json"), out.join("loaded.json")];
        std::process::Command::new(cargo).args(task).arg(workspace).args(["--", "ci-plan-check"]).args(files).output()
    };
    let Ok(ok) = run(lp.report("m", lp.weights_on_gpu() + 1000, lp.gpu_total() - lp.reserve - (300 << 20))) else { return }; // (no cargo here)
    assert!(ok.status.success(), "{}", String::from_utf8_lossy(&ok.stdout));
    let over = run(lp.report("m", lp.weights_on_gpu(), lp.gpu_total() - lp.reserve + (1 << 30))).unwrap();
    assert!(!over.status.success() && String::from_utf8_lossy(&over.stdout).contains("the load took"), "{}", String::from_utf8_lossy(&over.stdout));
    let mut other = lp.clone();
    other.context = 4096;
    let wrong = run(other.report("m", other.weights_on_gpu(), 0)).unwrap();
    assert!(!wrong.status.success() && String::from_utf8_lossy(&wrong.stdout).contains("context"));
    let _ = std::fs::remove_dir_all(&out);
}
