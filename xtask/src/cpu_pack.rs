//! The small tasks of the CPU pack action (.github/actions/cpu-pack): what it lists of the directory it packed, and what it asks of one a pod packed.
//!
//!     cargo xtask pack-listing PACKED_DIR OUT_DIR        # OUT_DIR/tensors.json and files.json: the sha256 of every tensor and of every file of the pack
//!     cargo xtask pack-check GLYD_JSON MODEL REVISION LEVEL   # a pack a pod made is of this model, revision and level, or it would be published as another's
//!     cargo xtask peak COMMAND [ARGS...]                 # the command run as it is, then its peak resident memory and its time said on the standard error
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

const PEAK: &str = "usage: cargo xtask peak COMMAND [ARGS...]";

/// `peak COMMAND [ARGS...]`: the command runs with this process's standard streams, and when it ends the standard error says `peak resident X.XX GB, N s` (the most
/// resident memory of the processes it started that were waited for, and the seconds it took), and the task ends with the command's status (a command ended by signal N
/// ends it with 256-N, as Python's `sys.exit(-N)` did). It was `python -c` in the action: `resource.getrusage(RUSAGE_CHILDREN).ru_maxrss / 1e6` and the clock.
pub fn peak_main(args: &[String], out: &mut String) -> Res<()> {
    match args {
        [h] if h == "-h" || h == "--help" => {
            *out += &format!("{PEAK}\n");
            Ok(())
        }
        [] => Err(usage(PEAK)),
        [command, rest @ ..] => {
            let (code, line) = peak(command, rest)?;
            eprintln!("{line}");
            if code == 0 {
                Ok(())
            } else {
                Err(crate::Exit { code, msg: String::new() })
            }
        }
    }
}

/// The command run and waited for: its exit status for this task, and the line that says its peak memory and its time.
fn peak(command: &str, args: &[String]) -> Res<(i32, String)> {
    let started = std::time::Instant::now();
    let status = std::process::Command::new(command).args(args).status().map_err(|e| fail(format!("peak: {command}: {e}")))?;
    let secs = started.elapsed().as_secs_f64();
    let memory = children_peak_gb().map_or("unknown".to_string(), |gb| format!("{gb:.2} GB"));
    #[cfg(unix)]
    let code = status.code().unwrap_or_else(|| -std::os::unix::process::ExitStatusExt::signal(&status).unwrap_or(0) & 0xff);
    #[cfg(not(unix))]
    let code = status.code().unwrap_or(1);
    Ok((code, format!("peak resident {memory}, {secs:.0} s")))
}

/// The largest resident set of the processes this one started and waited for, in GB as Python's line said it: `ru_maxrss` is kilobytes on Linux (divided by 1e6) and
/// bytes on macOS (by 1e9). None where the system has no `getrusage`.
#[cfg(all(unix, target_pointer_width = "64"))]
fn children_peak_gb() -> Option<f64> {
    /// `struct rusage` of 64-bit Linux and macOS: two `timeval`s of 16 bytes, then fourteen longs, `ru_maxrss` the first.
    #[repr(C)]
    struct Rusage {
        times: [i64; 4],
        maxrss: i64,
        counters: [i64; 13],
    }
    extern "C" {
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }
    const RUSAGE_CHILDREN: i32 = -1;
    let mut u = Rusage { times: [0; 4], maxrss: 0, counters: [0; 13] };
    // SAFETY: getrusage writes a `struct rusage`, which `Rusage` is the layout of on these systems, into the memory it is given.
    if unsafe { getrusage(RUSAGE_CHILDREN, &mut u) } != 0 {
        return None;
    }
    Some(u.maxrss as f64 / if cfg!(target_os = "macos") { 1e9 } else { 1e6 })
}

#[cfg(not(all(unix, target_pointer_width = "64")))]
fn children_peak_gb() -> Option<f64> {
    None
}

const CHECK: &str = "usage: cargo xtask pack-check GLYD_JSON MODEL REVISION LEVEL";

/// `pack-check GLYD_JSON MODEL REVISION LEVEL`: the `glyd.json` of a directory a pod packed names this model, revision and level (a level it does not name is penguin), or
/// the task fails with what it names and what is wanted. It was a line of Python in the action (`python -c`), whose message this is, with Python's repr of each value.
pub fn check_main(args: &[String], out: &mut String) -> Res<()> {
    match args {
        [h] if h == "-h" || h == "--help" => {
            *out += &format!("{CHECK}\n");
            Ok(())
        }
        [file, model, revision, level] if !file.starts_with("--") => check(Path::new(file), model, revision, level),
        _ => Err(usage(CHECK)),
    }
}

fn check(file: &Path, model: &str, revision: &str, level: &str) -> Res<()> {
    let text = std::fs::read_to_string(file).map_err(|e| fail(format!("pack-check: {}: {e}", file.display())))?;
    let m = Json::parse(&text).map_err(|e| fail(format!("pack-check: {}: {}", file.display(), e.msg)))?;
    let source = m.get("source").ok_or_else(|| fail(format!("pack-check: {}: no \"source\"", file.display())))?;
    let key = |k: &str| source.get(k).ok_or_else(|| fail(format!("pack-check: {}: source has no \"{k}\"", file.display())));
    let got = [key("repo")?.clone(), key("revision")?.clone(), m.get("level").cloned().unwrap_or_else(|| Json::Str("penguin".into()))];
    let want = [model, revision, level];
    if got.iter().zip(want).all(|(g, w)| g.str() == Some(w)) {
        return Ok(());
    }
    let tuple = |v: Vec<String>| format!("({})", v.join(", "));
    Err(fail(format!(
        "the prebuilt directory is {}, where this publish is {}",
        tuple(got.iter().map(Json::repr).collect()),
        tuple(want.iter().map(|w| crate::py::repr(w)).collect())
    )))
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

    /// Each case is a `glyd.json` and what the action's Python line (`python -c`, through v0.37.0) did with it for this model, revision and level, recorded from it once
    /// (Python 3.15.2): its message, or nothing where it passed. A file it fails on with a traceback (no source, no file, not JSON) fails here, with this task's own words.
    #[test]
    fn the_prebuilt_directory_is_checked_as_the_python_line_checked_it() {
        let d = tmp("check");
        let f = d.join("glyd.json");
        let run = |json: &str, model: &str, revision: &str, level: &str| {
            std::fs::write(&f, json).unwrap();
            check(&f, model, revision, level).map_err(|e| (e.code, e.msg))
        };
        let (ok, src) = ("org/m", r#""source":{"repo":"org/m","revision":"abc"}"#);
        assert_eq!(run(&format!(r#"{{{src},"level":"kestrel"}}"#), ok, "abc", "kestrel"), Ok(()));
        assert_eq!(run(&format!("{{{src}}}"), ok, "abc", "penguin"), Ok(()));
        let cases = [
            (format!("{{{src}}}"), (ok, "abc", "kestrel"), "('org/m', 'abc', 'penguin'), where this publish is ('org/m', 'abc', 'kestrel')"),
            (
                r#"{"source":{"repo":"org/other","revision":"abc"},"level":"kestrel"}"#.into(),
                (ok, "abc", "kestrel"),
                "('org/other', 'abc', 'kestrel'), where this publish is ('org/m', 'abc', 'kestrel')",
            ),
            (
                r#"{"source":{"repo":"org/m","revision":"abd"},"level":"kestrel"}"#.into(),
                (ok, "abc", "kestrel"),
                "('org/m', 'abd', 'kestrel'), where this publish is ('org/m', 'abc', 'kestrel')",
            ),
            (format!(r#"{{{src},"level":null}}"#), (ok, "abc", "kestrel"), "('org/m', 'abc', None), where this publish is ('org/m', 'abc', 'kestrel')"),
            (
                r#"{"source":{"repo":1,"revision":"abc"},"level":"kestrel"}"#.into(),
                (ok, "abc", "kestrel"),
                "(1, 'abc', 'kestrel'), where this publish is ('org/m', 'abc', 'kestrel')",
            ),
            (
                r#"{"source":{"repo":"org/m'x","revision":"abc"},"level":"kestrel"}"#.into(),
                ("org/m'x", "abd", "kestrel"),
                "(\"org/m'x\", 'abc', 'kestrel'), where this publish is (\"org/m'x\", 'abd', 'kestrel')",
            ),
        ];
        for (json, (m, r, l), say) in cases {
            assert_eq!(run(&json, m, r, l), Err((1, format!("the prebuilt directory is {say}"))), "{json}");
        }
        for json in [r#"{"level":"kestrel"}"#, r#"{"source":{"repo":"org/m"}}"#, "x", ""] {
            assert_eq!(run(json, ok, "abc", "kestrel").unwrap_err().0, 1, "{json:?}");
        }
        assert_eq!(check(&d.join("none"), ok, "abc", "kestrel").unwrap_err().code, 1);
        let mut s = String::new();
        assert_eq!(check_main(&["a".into(), "b".into()], &mut s).unwrap_err().code, 2);
        std::fs::write(&f, format!("{{{src}}}")).unwrap();
        assert!(check_main(&[f.display().to_string(), ok.into(), "abc".into(), "penguin".into()], &mut s).is_ok());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The command's status is the task's, a command ended by a signal gives 256 less the signal (what `sys.exit(-9)` gave), and the line has the form the Python line printed
    /// (`peak resident 0.00 GB, 0 s`: the number is the system's `ru_maxrss` of the child it waited for, a shell here).
    #[cfg(unix)]
    #[test]
    fn the_command_runs_and_its_status_is_the_tasks() {
        let sh = |script: &str| peak("sh", &["-c".to_string(), script.to_string()]).unwrap();
        for (script, code) in [("exit 0", 0), ("exit 3", 3), ("exit 255", 255), ("kill -9 $$", 247), ("kill -15 $$", 241)] {
            let (got, line) = sh(script);
            assert_eq!(got, code, "{script}");
            let (memory, secs) = line.strip_prefix("peak resident ").and_then(|l| l.split_once(" GB, ")).expect(&line);
            assert!(memory.split_once('.').is_some_and(|(a, b)| a.parse::<u32>().is_ok() && b.len() == 2 && b.parse::<u32>().is_ok()), "{line}");
            assert!(secs.strip_suffix(" s").is_some_and(|n| n.parse::<u32>().is_ok()), "{line}");
        }
        // (a command that is not there, and a command line with none)
        assert_eq!(peak("/nonexistent/program", &[]).unwrap_err().code, 1);
        let mut s = String::new();
        assert_eq!(peak_main(&[], &mut s).unwrap_err().code, 2);
        assert_eq!(peak_main(&["sh".into(), "-c".into(), "exit 4".into()], &mut s).unwrap_err().code, 4);
        assert!(peak_main(&["true".into()], &mut s).is_ok());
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
