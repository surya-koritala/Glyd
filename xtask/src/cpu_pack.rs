//! The small tasks of the CPU pack action (.github/actions/cpu-pack): what it lists of the directory it packed, and what it asks of one a pod packed.
//!
//!     cargo xtask pack-listing PACKED_DIR OUT_DIR        # OUT_DIR/tensors.json and files.json: the sha256 of every tensor and of every file of the pack
//!
//! `pack-listing` is the Python script that stood in the action's pack step, in Rust: it wrote the same two files, byte for byte, and said the same line. The
//! tensors are those of the `*.safetensors` files of the directory, in the order of their names and of their headers (each with its file, name, dtype, shape and the
//! sha256 of its bytes); the files are those same safetensors files, then every other file of the directory, each with its size and sha256. `json.dumps(indent=0)`
//! writes them: a line to each value, no indent. The files are read in pieces, not whole, since a pack's shards are several GB each.

use crate::json::Json;
use crate::sha256::Sha256;
use crate::{fail, usage, Res};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const LISTING: &str = "usage: cargo xtask pack-listing PACKED_DIR OUT_DIR";

/// `pack-listing PACKED_DIR OUT_DIR`: writes `tensors.json` and `files.json` into OUT_DIR, and says how many tensors in how many shards.
pub fn listing_main(args: &[String], out: &mut String) -> Res<()> {
    match args {
        [h] if h == "-h" || h == "--help" => {
            *out += &format!("{LISTING}\n(xtask/src/cpu_pack.rs says what the files hold)\n");
            Ok(())
        }
        [packed, dest] if !packed.starts_with("--") && !dest.starts_with("--") => {
            *out += &listing(Path::new(packed), Path::new(dest))?;
            Ok(())
        }
        _ => Err(usage(LISTING)),
    }
}

/// The entries of `dir` by name, as the files they are: (name, path, size). A name that is not text, or an entry that is not a file where its bytes are read, is a failure.
fn entries(dir: &Path) -> Res<Vec<(String, PathBuf, u64)>> {
    let mut v = Vec::new();
    for e in std::fs::read_dir(dir).map_err(|e| fail(format!("pack-listing: {}: {e}", dir.display())))? {
        let e = e.map_err(|e| fail(format!("pack-listing: {}: {e}", dir.display())))?;
        let name = e.file_name().into_string().map_err(|n| fail(format!("pack-listing: a file name that is not text: {n:?}")))?;
        let path = e.path();
        // (a link is what it points to; a folder has no bytes to read)
        let meta = std::fs::metadata(&path).map_err(|e| fail(format!("pack-listing: {}: {e}", path.display())))?;
        if meta.is_dir() {
            return Err(fail(format!("pack-listing: {}: is a folder, not a file", path.display())));
        }
        v.push((name, path, meta.len()));
    }
    v.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(v)
}

/// A file's suffix as Python's pathlib has it: from its last dot, unless that is its first character or it has none.
fn suffix(name: &str) -> &str {
    match name.rfind('.') {
        Some(i) if i > 0 && i + 1 < name.len() => &name[i..],
        _ => "",
    }
}

/// The sha256 of `len` bytes of the file from `start` (fewer where it ends first), in hexadecimal, read in pieces.
fn hash_range(f: &mut std::fs::File, start: u64, len: u64) -> std::io::Result<String> {
    f.seek(SeekFrom::Start(start))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut left = len;
    while left > 0 {
        let want = buf.len().min(usize::try_from(left).unwrap_or(usize::MAX));
        let got = f.read(&mut buf[..want])?;
        if got == 0 {
            break;
        }
        h.update(&buf[..got]);
        left -= got as u64;
    }
    Ok(h.finish().iter().map(|b| format!("{b:02x}")).collect())
}

/// One safetensors file's tensors, in the order of its header: (name, dtype, shape, sha256) for each but `__metadata__`.
fn tensors(path: &Path, size: u64) -> Res<Vec<(String, Json, Json, String)>> {
    let bad = |what: &str| fail(format!("pack-listing: {}: {what}", path.display()));
    let io = |e: std::io::Error| fail(format!("pack-listing: {}: {e}", path.display()));
    let mut f = std::fs::File::open(path).map_err(io)?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n).map_err(|_| bad("shorter than a safetensors header's length"))?;
    let n = u64::from_le_bytes(n);
    if n > size - 8 {
        return Err(bad("its header is longer than the file"));
    }
    let mut head = vec![0u8; n as usize];
    f.read_exact(&mut head).map_err(io)?;
    let head = Json::parse(std::str::from_utf8(&head).map_err(|_| bad("its header is not UTF-8 text"))?).map_err(|e| bad(&format!("its header: {}", e.msg)))?;
    let Json::Obj(items) = head else { return Err(bad("its header is not a JSON object")) };
    let mut rows = Vec::new();
    for (k, v) in items {
        if k == "__metadata__" {
            continue;
        }
        let key = |name: &str| v.get(name).ok_or_else(|| bad(&format!("the tensor {k}: no {name}")));
        let (offsets, dtype, shape) = (key("data_offsets")?, key("dtype")?.clone(), key("shape")?.clone());
        let [a, b] = offsets.arr() else { return Err(bad(&format!("the tensor {k}: data_offsets is not two numbers"))) };
        let (a, b) = match (a.num(), b.num()) {
            (Some(crate::json::Num::Int(a)), Some(crate::json::Num::Int(b))) if a >= 0 && b >= 0 => (a as u64, b as u64),
            _ => return Err(bad(&format!("the tensor {k}: data_offsets are not whole numbers from 0"))),
        };
        // (the data part starts after the length and the header; a range past the file's end is cut at it, as a slice of the file's bytes is)
        let (from, to) = ((8 + n).saturating_add(a).min(size), (8 + n).saturating_add(b).min(size));
        let sha = hash_range(&mut f, from, to.saturating_sub(from)).map_err(io)?;
        rows.push((k, dtype, shape, sha));
    }
    Ok(rows)
}

/// The two files, written, and the line to say.
pub fn listing(packed: &Path, dest: &Path) -> Res<String> {
    let all = entries(packed)?;
    let shards: Vec<&(String, PathBuf, u64)> = all.iter().filter(|e| e.0.ends_with(".safetensors")).collect();
    let mut rows = Vec::new();
    let mut with_tensors = std::collections::BTreeSet::new();
    for (name, path, size) in &shards {
        for (k, dtype, shape, sha) in tensors(path, *size)? {
            with_tensors.insert(name.clone());
            let s = |t: &str| Json::Str(t.to_string());
            rows.push(Json::Obj(vec![
                ("file".into(), s(name)),
                ("name".into(), s(&k)),
                ("dtype".into(), dtype),
                ("shape".into(), shape),
                ("sha256".into(), s(&sha)),
            ]));
        }
    }
    let count = rows.len();
    let mut files = Vec::new();
    for (name, path, size) in shards.iter().copied().chain(all.iter().filter(|e| suffix(&e.0) != ".safetensors")) {
        let mut f = std::fs::File::open(path).map_err(|e| fail(format!("pack-listing: {}: {e}", path.display())))?;
        let sha = hash_range(&mut f, 0, *size).map_err(|e| fail(format!("pack-listing: {}: {e}", path.display())))?;
        files.push(Json::Obj(vec![("file".into(), Json::Str(name.clone())), ("bytes".into(), Json::Num(size.to_string())), ("sha256".into(), Json::Str(sha))]));
    }
    std::fs::create_dir_all(dest).map_err(|e| fail(format!("pack-listing: {}: {e}", dest.display())))?;
    for (name, list) in [("tensors.json", Json::Arr(rows)), ("files.json", Json::Arr(files))] {
        let p = dest.join(name);
        std::fs::write(&p, list.dump(Some(0), true) + "\n").map_err(|e| fail(format!("pack-listing: {}: {e}", p.display())))?;
    }
    Ok(format!("{count} tensors in {} shards\n", with_tensors.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("xtask-cpu-pack-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A safetensors file: its header (JSON text as written) and its data.
    fn safetensors(header: &str, data: &[u8]) -> Vec<u8> {
        let mut v = (header.len() as u64).to_le_bytes().to_vec();
        v.extend(header.as_bytes());
        v.extend(data);
        v
    }

    /// A pack's directory as `glyd-engine pack` leaves one, small: two shards (the second with a tensor of several chunks of the hash's reading, one of no bytes and one of no
    /// shape), a file with no tensor, the index and the other files, one with a name past ASCII and one that sorts before the lowercase.
    fn fixture(dir: &Path) {
        let bytes = |n: usize, seed: u32| -> Vec<u8> { (0..n as u32).map(|i| (i.wrapping_add(seed).wrapping_mul(2_654_435_761) >> 13) as u8).collect() };
        std::fs::create_dir_all(dir).unwrap();
        let w = |name: &str, data: Vec<u8>| std::fs::write(dir.join(name), data).unwrap();
        let first = r#"{"__metadata__":{"format":"pt"},"layers.0.weight":{"dtype":"U8","shape":[2,3],"data_offsets":[0,6]},"layers.0.scales":{"dtype":"F16","shape":[2],"data_offsets":[6,10]}}"#;
        w("model-00001-of-00002.safetensors", safetensors(first, &bytes(10, 1)));
        let second = r#"{"big.codes":{"dtype":"U8","shape":[2621447],"data_offsets":[0,2621447]},"none":{"dtype":"F32","shape":[0],"data_offsets":[2621447,2621447]},"scalar":{"dtype":"F32","shape":[],"data_offsets":[2621447,2621451]}}"#;
        w("model-00002-of-00002.safetensors", safetensors(second, &bytes(2_621_451, 2)));
        w("empty.safetensors", safetensors("{}", b""));
        w("model.safetensors.index.json", b"{\"metadata\": {\"total_size\": 2621461}}\n".to_vec());
        w("glyd.json", b"{\"format\": \"glyd-v7\", \"source\": {\"repo\": \"org/model\", \"revision\": \"abc\"}, \"level\": \"kestrel\"}\n".to_vec());
        w("tokenizer.model", bytes(70_000, 3));
        w("Config.json", b"{}".to_vec());
        w("\u{e9}.txt", b"caf\xc3\xa9\n".to_vec());
        w("zero", Vec::new());
    }

    /// The files of the fixture as the action's Python script (the heredoc of its pack step, through v0.37.0) wrote them, recorded from it once (Python 3.15.2) on the same
    /// directory: tests/pack/tensors.json and files.json, byte for byte, and the line it printed.
    #[test]
    fn the_listing_is_what_the_python_script_wrote() {
        let d = tmp("listing");
        let (packed, out) = (d.join("packed"), d.join("out"));
        fixture(&packed);
        let said = listing(&packed, &out).unwrap();
        assert_eq!(said, "5 tensors in 2 shards\n");
        for name in ["tensors.json", "files.json"] {
            let want = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/pack").join(name)).unwrap();
            assert_eq!(std::fs::read_to_string(out.join(name)).unwrap(), want, "{name}");
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn suffixes_as_pathlib_has_them() {
        for (name, want) in
            [("a.safetensors", ".safetensors"), (".safetensors", ""), ("model.safetensors.index.json", ".json"), ("glyd", ""), ("a.", ""), ("a.b.c", ".c")]
        {
            assert_eq!(suffix(name), want, "{name}");
        }
    }

    #[test]
    fn what_is_refused() {
        let d = tmp("refused");
        let (packed, out) = (d.join("packed"), d.join("out"));
        std::fs::create_dir_all(&packed).unwrap();
        let run = || listing(&packed, &out).unwrap_err().msg;
        std::fs::write(packed.join("a.safetensors"), b"short").unwrap();
        assert!(run().contains("shorter than a safetensors header"), "{}", run());
        std::fs::write(packed.join("a.safetensors"), safetensors("{\"x\":{\"dtype\":\"F32\"}}", b"")).unwrap();
        assert!(run().contains("the tensor x: no data_offsets"), "{}", run());
        std::fs::write(packed.join("a.safetensors"), safetensors("not json", b"")).unwrap();
        assert!(run().contains("its header"), "{}", run());
        let mut cut = safetensors("{}", b"");
        cut[0] = 200;
        std::fs::write(packed.join("a.safetensors"), cut).unwrap();
        assert!(run().contains("longer than the file"), "{}", run());
        std::fs::write(packed.join("a.safetensors"), safetensors("[1]", b"")).unwrap();
        assert!(run().contains("not a JSON object"), "{}", run());
        std::fs::remove_file(packed.join("a.safetensors")).unwrap();
        std::fs::create_dir(packed.join("sub")).unwrap();
        assert!(run().contains("is a folder"), "{}", run());
        assert!(listing(&d.join("none"), &out).is_err());
        let mut s = String::new();
        assert_eq!(listing_main(&["a".into()], &mut s).unwrap_err().code, 2);
        assert_eq!(listing_main(&["--a".into(), "b".into()], &mut s).unwrap_err().code, 2);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
