//! The models the guide's fit calculator offers (docs/guide/src/fit-calculator.md): the catalog's releases (glyd-engine/models.json, legacy families
//! aside) whose files' headers the repository records (glyd-engine/tests/fixtures/headers: their config.json and their tensors, which `fit` plans from).
//!
//!     cargo xtask gen-fit-models OUT.json
//!
//! Each is `{"family", "size", "repo", "default", "record"}`, the record as it is recorded; the calculator sends it to the planner (src/calculator.rs).
//! A catalog release with no recorded header is not offered (the page plans a pasted config.json instead); the task stops where none is. A gated
//! release recorded from a public copy of its files (the build machines hold no Hub credentials: Muse-Spark-Open's header is unsloth's copy) is
//! offered by the record of the same name, with `recorded_from` naming the copy.

use crate::json::Json;
use crate::{fail, py, usage, Res};
use std::path::Path;

pub fn main(repo: &Path, args: &[String], out: &mut String) -> Res<()> {
    let [file] = args else { return Err(usage("usage: cargo xtask gen-fit-models OUT.json")) };
    let catalog = Json::parse(&py::read(&repo.join("glyd-engine/models.json"))?)?;
    let dir = repo.join("glyd-engine/tests/fixtures/headers");
    let mut records = Vec::new();
    let mut names: Vec<_> = std::fs::read_dir(&dir).map_err(|e| fail(format!("{}: {e}", dir.display())))?.flatten().map(|e| e.path()).collect();
    names.sort();
    for p in names.iter().filter(|p| p.extension().is_some_and(|x| x == "json")) {
        let r = Json::parse(&py::read(p)?).map_err(|e| fail(format!("{}: {}", p.display(), e.msg)))?;
        records.push(r);
    }
    let mut offered = Vec::new();
    for family in catalog.get("families").map_or(&[][..], Json::arr) {
        if family.get("legacy").is_some_and(Json::truthy) {
            continue;
        }
        let name = family.get("name").and_then(Json::str).unwrap_or_default();
        for m in family.get("models").map_or(&[][..], Json::arr) {
            let Some(repo_id) = m.get("repo").and_then(Json::str) else { continue };
            let base = |r: &str| r.rsplit('/').next().unwrap_or_default().to_string();
            let recorded = |r: &Json| r.get("repo").and_then(Json::str).map(str::to_string);
            let Some(record) = records
                .iter()
                .find(|r| recorded(r).as_deref() == Some(repo_id))
                .or_else(|| records.iter().find(|r| recorded(r).is_some_and(|x| base(&x) == base(repo_id))))
            else {
                continue;
            };
            let mut entry = vec![
                ("family".into(), Json::Str(name.to_string())),
                ("size".into(), m.get("size").cloned().unwrap_or(Json::Null)),
                ("repo".into(), Json::Str(repo_id.to_string())),
                ("default".into(), Json::Bool(m.get("default").is_some_and(Json::truthy))),
                ("record".into(), record.clone()),
            ];
            if let Some(from) = recorded(record).filter(|x| x != repo_id) {
                entry.push(("recorded_from".into(), Json::Str(from)));
            }
            offered.push(Json::Obj(entry));
        }
    }
    if offered.is_empty() {
        return Err(fail("gen-fit-models: no release of the catalog has a recorded header"));
    }
    let n = offered.len();
    if let Some(d) = Path::new(file).parent() {
        std::fs::create_dir_all(d).map_err(|e| fail(format!("{}: {e}", d.display())))?;
    }
    py::write(Path::new(file), &Json::Arr(offered).compact())?;
    out.push_str(&format!("{file}: {n} releases\n"));
    Ok(())
}

#[cfg(test)]
mod tests {
    /// The catalog's recent releases with a recorded header are offered, each with its record; a legacy family's are not.
    #[test]
    fn offers_the_catalogs_recorded_releases() {
        let out = std::env::temp_dir().join(format!("glyd-fit-models-{}.json", std::process::id()));
        let mut said = String::new();
        super::main(&crate::repo(), &[out.to_string_lossy().into_owned()], &mut said).unwrap();
        let v = crate::json::Json::parse(&std::fs::read_to_string(&out).unwrap()).unwrap();
        let _ = std::fs::remove_file(&out);
        let repos: Vec<&str> = v.arr().iter().filter_map(|m| m.get("repo").and_then(crate::json::Json::str)).collect();
        assert!(repos.contains(&"ibm-granite/granite-4.2-3b"), "{repos:?}");
        // (every release of the catalog's families of the last six months, the legacy ones aside, has a recorded header and is offered)
        let catalog = crate::json::Json::parse(&std::fs::read_to_string(crate::repo().join("glyd-engine/models.json")).unwrap()).unwrap();
        for family in catalog.get("families").unwrap().arr().iter().filter(|f| !f.get("legacy").is_some_and(crate::json::Json::truthy)) {
            for m in family.get("models").unwrap().arr() {
                let r = m.get("repo").and_then(crate::json::Json::str).unwrap();
                assert!(
                    repos.contains(&r),
                    "{r} is in the catalog and not offered (record its header: glyd-engine intake {r} --record glyd-engine/tests/fixtures/headers)"
                );
            }
        }
        assert!(!repos.iter().any(|r| r.starts_with("Qwen/Qwen3.5-") || r.starts_with("Qwen/Qwen3-") || r.starts_with("google/gemma-4-")), "{repos:?}");
        assert!(v.arr().iter().all(|m| m.get("record").and_then(|r| r.get("config")).is_some()), "{said}");
        // (the gated Muse-Spark-Open, recorded from a public copy of its files, is offered under the catalog's name, the copy named)
        let muse = v.arr().iter().find(|m| m.get("repo").and_then(crate::json::Json::str) == Some("meta-models/Muse-Spark-Open-816B-A42B")).unwrap();
        assert_eq!(muse.get("recorded_from").and_then(crate::json::Json::str), Some("unsloth/Muse-Spark-Open-816B-A42B"));
    }
}
