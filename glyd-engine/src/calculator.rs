//! The user guide's fit calculator (docs/guide/src/fit-calculator.md): what `glyd fit MODEL --machine PRESET|FILE` says of a release, made by `fit`'s own
//! functions (`plan::fit_report`) of a release given by its files (`plan::Given`). This library built for WebAssembly (scripts/build_fitcalc.sh) runs it in
//! the reader's browser; the page's script (docs/guide/src/fit/calculator.js) sends a request and shows the answer, and computes nothing itself.
//!
//! A request is JSON. `{"lists": true}` gives the presets as `--machine FILE` reads them, and the levels' names. A plan's is `{"model": "ORG/NAME",
//! "record": RECORD, "level": "kestrel", "context": 8192, "users": 4, "machine": "rtx4080s"}`: RECORD is the release's recorded header
//! (`sizes::header_record`: its config.json and its tensors as groups, and where its hummingbird level is a published codes pack, those packs' meta.json
//! in their recorded form as `codes_packs`: `plan::Given::packs`), or `{"config": "..."}` alone (the planner's estimate from the config), and the
//! machine is a preset's name or `{"preset": "rtx4080s", "gpus": 2, "gpu_gib": 24, "ram_free_gib": 64}` (the preset with its GPUs' count, their
//! memory or the computer's free memory changed). The answer is JSON too: `fit`'s exit status (0, 3 where `run` would refuse, 1), its `--json` and its
//! text, the refusal it says after them, the command that says the same on a computer, the machine file a changed machine is (null for a preset), and
//! the `glyd run` of the level the plan loads at (null where it loads none).

use crate::args::Args;
use crate::plan::{fit_report, Given, GivenFor, Machine};
use serde_json::{json, Value};

/// The answer to a request (above), as JSON text.
pub fn answer(request: &str) -> String {
    let r: Value = match serde_json::from_str(request) {
        Ok(r) => r,
        Err(e) => return json!({"code": 1, "error": format!("the request is not JSON: {e}")}).to_string(),
    };
    if r["lists"].as_bool() == Some(true) {
        let presets: Vec<Value> = Machine::PRESETS.iter().filter_map(|n| Machine::preset(n).map(|m| m.json())).collect();
        return json!({"machines": presets, "levels": crate::levels::names_now()}).to_string();
    }
    match plan_of(&r) {
        Ok(v) => v.to_string(),
        Err(e) => json!({"code": 1, "error": e}).to_string(),
    }
}

/// The machine of a request: a preset by its name (and no file), or a preset changed (its file, `Machine::json`, as `from_json` reads it).
fn machine_of(m: &Value) -> Result<(String, Option<Value>), String> {
    if let Some(name) = m.as_str() {
        return Machine::preset(name).map(|_| (name.to_string(), None)).ok_or_else(|| format!("{name}: not a preset ({})", Machine::PRESETS.join(", ")));
    }
    let name = m["preset"].as_str().ok_or("the machine: a preset's name, or {\"preset\": NAME, ...}")?;
    let base = Machine::preset(name).ok_or_else(|| format!("{name}: not a preset ({})", Machine::PRESETS.join(", ")))?;
    let mut file = base.json();
    let positive = |k: &str| m.get(k).and_then(Value::as_f64).filter(|x| x.is_finite() && *x > 0.0);
    let mut gpus: Vec<Value> = file["gpus"].as_array().cloned().unwrap_or_default();
    if let Some(n) = m.get("gpus").and_then(Value::as_u64).filter(|n| (1..=64).contains(n)) {
        let one = gpus.first().cloned().unwrap_or_default();
        gpus = vec![one; n as usize];
    }
    // (another size of GPU memory: its free memory as `from_json` takes it where a file does not say it)
    if let Some(g) = positive("gpu_gib") {
        for d in &mut gpus {
            if d["total_gib"].as_f64() != Some(g) {
                d["total_gib"] = g.into();
                d.as_object_mut().map(|o| o.remove("free_gib"));
            }
        }
    }
    file["gpus"] = gpus.into();
    if let Some(r) = positive("ram_free_gib") {
        file["ram_free_gib"] = r.into();
        file.as_object_mut().map(|o| o.remove("ram_total_gib"));
    }
    if file == base.json() {
        return Ok((name.to_string(), None));
    }
    file["name"] = format!("{name}, changed").into();
    Ok(("machine.json".to_string(), Some(file)))
}

/// `fit`'s answer for a plan's request (`answer`).
fn plan_of(r: &Value) -> Result<Value, String> {
    let model = r["model"].as_str().filter(|m| !m.trim().is_empty()).ok_or("no model: {\"model\": \"ORG/NAME\", ...}")?.trim().to_string();
    let record = &r["record"];
    let config = match &record["config"] {
        Value::String(t) => t.clone(),
        Value::Object(_) => record["config"].to_string(),
        _ => return Err("no config.json: {\"record\": {\"config\": \"...\"}}".into()),
    };
    let table = crate::sizes::groups_of(record).filter(|g| !g.is_empty()).map(|g| crate::sizes::Table::expand(&g));
    let (machine, file) = machine_of(&r["machine"])?;
    let given = format!("{model}{}", r["level"].as_str().filter(|l| !l.is_empty()).map_or(String::new(), |l| format!(":{l}")));
    let mut words = vec!["fit".to_string(), given, "--machine".to_string(), machine];
    let mut asked = String::new();
    for k in ["context", "users"] {
        if let Some(n) = r.get(k).and_then(Value::as_u64).filter(|n| *n > 0) {
            words.extend([format!("--{k}"), n.to_string()]);
            asked += &format!(" --{k} {n}");
        }
    }
    let command = format!("glyd {}", words.join(" "));
    // (a release whose hummingbird level is a published codes pack: its packs' meta.json in their recorded form, `codes_packs`, as gen-fit-models gives them)
    let packs = record.get("codes_packs").filter(|p| p.is_object()).cloned();
    let _given = GivenFor::new(Given { model: model.clone(), config, table, machine: file.as_ref().map(Value::to_string), packs });
    let (code, json, text, refusal) = match fit_report(&Args::from(words)) {
        Ok(f) => (f.refusal.as_ref().map_or(0, |r| r.code), f.json, f.text, f.refusal),
        Err(r) => (r.code, Value::Null, String::new(), Some(r)),
    };
    // (the level named, so that `run` loads that one or says why not)
    let run = json["level"].as_str().filter(|_| code == 0).map(|l| format!("glyd run {model}:{l}{asked}"));
    Ok(json!({
        "code": code, "command": command, "json": json, "text": text, "machine_file": file, "run": run,
        "refusal": refusal.map(|r| json!({"what": r.what, "fix": r.fix})),
    }))
}

/// The calculator's entry points in WebAssembly (the page's worker calls them through the module's memory): `glyd_alloc` a buffer of the request's
/// length, the request's UTF-8 bytes written to it, `glyd_answer` of it (which frees it) gives the answer's length and `glyd_out` where it is. A
/// panic's message is the answer of the call that panicked: the call traps, and `glyd_out` and `glyd_out_len` say where the message is.
#[cfg(target_arch = "wasm32")]
mod wasm {
    use std::cell::RefCell;

    std::thread_local! {
        static OUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }

    fn keep(text: String) -> usize {
        OUT.with(|o| {
            let mut o = o.borrow_mut();
            *o = text.into_bytes();
            o.len()
        })
    }

    fn layout(len: usize) -> std::alloc::Layout {
        std::alloc::Layout::array::<u8>(len.max(1)).unwrap_or(std::alloc::Layout::new::<u8>())
    }

    #[no_mangle]
    pub extern "C" fn glyd_alloc(len: usize) -> *mut u8 {
        // SAFETY: a layout of one byte or more.
        unsafe { std::alloc::alloc(layout(len)) }
    }

    /// # Safety
    /// `ptr` is `glyd_alloc(len)`'s, and `len` bytes of it are written.
    #[no_mangle]
    pub unsafe extern "C" fn glyd_answer(ptr: *mut u8, len: usize) -> usize {
        std::panic::set_hook(Box::new(|p| {
            keep(serde_json::json!({"code": 1, "error": format!("the planner stopped: {p}")}).to_string());
        }));
        // SAFETY: the caller's `len` bytes in `glyd_alloc(len)`'s buffer, freed here once read.
        let request = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(ptr, len) }).into_owned();
        unsafe { std::alloc::dealloc(ptr, layout(len)) };
        keep(super::answer(&request))
    }

    #[no_mangle]
    pub extern "C" fn glyd_out() -> *const u8 {
        OUT.with(|o| o.borrow().as_ptr())
    }

    #[no_mangle]
    pub extern "C" fn glyd_out_len() -> usize {
        OUT.with(|o| o.borrow().len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every preset as a machine file is that preset: `from_json` reads `Machine::json` back to the same machine (its GPUs, its memory, its rates).
    #[test]
    fn a_preset_written_out_reads_back_as_itself() {
        for name in Machine::PRESETS {
            let m = Machine::preset(name).unwrap();
            let back = Machine::from_json(&m.json().to_string()).unwrap();
            let gpus = |m: &Machine| {
                m.devices
                    .iter()
                    .map(|d| (d.name.clone(), d.vendor, d.cc, d.total, d.free, d.bandwidth, d.tflops, d.driver, d.unified, d.cublas))
                    .collect::<Vec<_>>()
            };
            assert_eq!(gpus(&back), gpus(&m), "{name}");
            assert_eq!(
                (back.ram_free, back.ram_total, back.ram_bandwidth, back.cores, &back.arch),
                (m.ram_free, m.ram_total, m.ram_bandwidth, m.cores, &m.arch),
                "{name}"
            );
        }
    }

    /// A changed machine is the preset's file with what was changed: its GPUs' count and memory (their free memory then `from_json`'s), the computer's
    /// free memory (its memory in all then `from_json`'s); a request that changes nothing is the preset.
    #[test]
    fn a_changed_machine_is_its_preset_with_the_change() {
        assert_eq!(machine_of(&json!("rtx4080s")).unwrap(), ("rtx4080s".to_string(), None));
        assert_eq!(machine_of(&json!({"preset": "rtx4080s", "gpu_gib": 16, "gpus": 1})).unwrap(), ("rtx4080s".to_string(), None));
        let (flag, file) = machine_of(&json!({"preset": "rtx4080s", "gpus": 2, "gpu_gib": 24, "ram_free_gib": 100})).unwrap();
        let m = Machine::from_json(&file.unwrap().to_string()).unwrap();
        assert_eq!(flag, "machine.json");
        assert_eq!(m.devices.len(), 2);
        assert!(m
            .devices
            .iter()
            .all(|d| d.name == "NVIDIA GeForce RTX 4080 SUPER" && d.total == 24 << 30 && d.free == ((24.0 * 0.95) * (1u64 << 30) as f64) as u64));
        assert_eq!((m.ram_free, m.ram_total), (100 << 30, crate::plan::total_of_free(100 << 30)));
        assert!(machine_of(&json!("no-such-machine")).unwrap_err().contains("not a preset"));
        assert!(answer("{").contains("\"code\":1"));
    }
}
