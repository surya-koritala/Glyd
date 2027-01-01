//! Models' downloads that were cut off and are kept to go on from (`blobs/NAME.incomplete` in the Hub's folder): which there are, and those a person has done with taken away.
//!
//! The folder is shared with every program that loads from the Hub, so a file here may be another program's, and may be growing now. Only one that nobody has written to for a
//! day (`REST`) and whose lock nobody holds is offered. It is looked at again with those locks held as it goes, and nothing goes but that file and Glyd's own notes beside it
//! (what of it has come, and which file of the model it is): no finished file, no folder.

use std::path::Path;
use std::time::{Duration, Instant};

/// How long nobody has written to a download that may be taken away.
pub(crate) const REST: Duration = Duration::from_secs(24 * 3600);

/// How long a lock that somebody has is asked for again, in one look at all of them: two looks at once have them for a moment, and so has a program that another thread of this one
/// starts, whose copy of the file ends as it begins. One that writes has it for longer.
const MOMENT: Duration = Duration::from_millis(300);

/// A download that is not whole.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Part {
    /// Where it is under the Hub's folder, with `/` between: what names it to a person's yes.
    pub file: String,
    /// The model by its name on the Hub.
    pub model: String,
    /// The room it takes on the disk.
    pub bytes: u64,
    /// When it was last written to, in seconds since 1970.
    pub written: u64,
    /// The bytes still to come, where the download is Glyd's own: it goes on from there. None: another program began it, and that one goes on with it.
    pub left: Option<u64>,
    /// It may be growing now: written to within a day, or its lock is held. It is not offered.
    pub busy: bool,
}

fn seconds(t: std::io::Result<std::time::SystemTime>) -> Option<u64> {
    Some(t.ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs())
}

/// The bytes of the disk that a file of this length takes: Glyd makes it as long as the whole at once, and what has not come is a hole in it. `had`: what its notes count.
fn room(m: &std::fs::Metadata, had: Option<u64>) -> u64 {
    #[cfg(unix)]
    {
        let _ = had;
        std::os::unix::fs::MetadataExt::blocks(m) * 512
    }
    #[cfg(not(unix))]
    had.unwrap_or(m.len()).min(m.len())
}

/// Glyd's own notes beside the download `at`, of what of it has come.
fn notes(at: &Path) -> Vec<std::fs::Metadata> {
    let all = crate::hub::NOTES.iter().filter(|n| **n != crate::hub::NOTE);
    all.filter_map(|n| std::fs::symlink_metadata(at.with_extension(n)).ok()).filter(|m| m.is_file()).collect()
}

/// The bytes of the download `at` that its notes count.
fn counted(at: &Path, m: &std::fs::Metadata) -> u64 {
    crate::hub::come_of(at, m.len()).unwrap_or(0)
}

/// The bytes of the disk that the file `at` of a model takes: its length, but for a download that is not whole.
pub(crate) fn taken(at: &Path, m: &std::fs::Metadata) -> u64 {
    match at.extension().is_some_and(|e| e == "incomplete") {
        true => room(m, (!notes(at).is_empty()).then(|| counted(at, m))).min(m.len()),
        false => m.len(),
    }
}

/// The locks of the download `name` in the folder `of` of the Hub's folder `hub`, held until they are dropped: the one that Hugging Face's own programs take (`.locks`), and
/// the download itself, which Glyd holds while it writes. None: somebody still has one of them at `until`, or it cannot be told.
fn held(hub: &Path, of: &str, name: &str, until: Instant) -> Option<Vec<std::fs::File>> {
    loop {
        match held_now(hub, of, name) {
            None if Instant::now() < until => std::thread::sleep(Duration::from_millis(10)),
            locks => return locks,
        }
    }
}

fn held_now(hub: &Path, of: &str, name: &str) -> Option<Vec<std::fs::File>> {
    let mut locks = Vec::new();
    let mut take = |f: std::io::Result<std::fs::File>| {
        let f = f.ok()?;
        f.try_lock().ok()?;
        locks.push(f);
        Some(())
    };
    let stem = name.strip_suffix(".incomplete")?;
    // (some versions put a word of the process between the two)
    let short = stem.split('.').next().unwrap_or(stem);
    for lock in std::collections::BTreeSet::from([stem, short]) {
        let at = hub.join(".locks").join(of).join(format!("{lock}.lock"));
        if at.exists() {
            take(std::fs::OpenOptions::new().read(true).write(true).open(at))?;
        }
    }
    let mut o = std::fs::OpenOptions::new();
    o.read(true).write(true);
    // (Windows: opened for this one alone, which fails while any program has it open)
    #[cfg(windows)]
    std::os::windows::fs::OpenOptionsExt::share_mode(&mut o, 0);
    take(o.open(hub.join(of).join("blobs").join(name)))?;
    Some(locks)
}

/// The download `name` as it is now. None: it is no file of its own there (a link is none).
fn look(hub: &Path, of: &str, name: &str) -> Option<Part> {
    let at = hub.join(of).join("blobs").join(name);
    let m = std::fs::symlink_metadata(&at).ok().filter(|m| m.is_file())?;
    let notes = notes(&at);
    // (Glyd's own from its start, when nothing has come yet: `hub::NOTE`)
    let had = (!notes.is_empty()).then(|| counted(&at, &m)).or_else(|| at.with_extension(crate::hub::NOTE).exists().then_some(0));
    let written = std::iter::once(&m).chain(&notes).filter_map(|m| seconds(m.modified())).max()?;
    Some(Part {
        file: format!("{of}/blobs/{name}"),
        model: of.strip_prefix("models--")?.replace("--", "/"),
        bytes: room(&m, had),
        written,
        left: had.map(|n| m.len() - n),
        busy: false,
    })
}

/// Whether nobody has written to it for a day, by the clock `now`. (One written in the future is not old.)
fn rests(p: &Part, now: u64) -> bool {
    now.checked_sub(p.written).is_some_and(|s| s >= REST.as_secs())
}

/// Every download in the Hub's folder `hub` that is not whole, the largest first.
pub fn scan(hub: &Path, now: u64) -> Vec<Part> {
    scan_within(hub, now, MOMENT)
}

/// That, with `most` for the locks that somebody has: for all of them together, and only for downloads that rest, so that a look at those that run takes no longer.
fn scan_within(hub: &Path, now: u64, most: Duration) -> Vec<Part> {
    let until = Instant::now() + most;
    let names = |d: &Path| -> Vec<String> {
        let own = |e: &std::fs::DirEntry| e.file_type().is_ok_and(|t| !t.is_symlink());
        std::fs::read_dir(d).into_iter().flatten().flatten().filter(own).filter_map(|e| e.file_name().into_string().ok()).collect()
    };
    let mut found = Vec::new();
    for of in names(hub).into_iter().filter(|n| n.starts_with("models--")) {
        let blobs = hub.join(&of).join("blobs");
        if !std::fs::symlink_metadata(&blobs).is_ok_and(|m| m.is_dir()) {
            continue;
        }
        for name in names(&blobs).into_iter().filter(|n| n.ends_with(".incomplete")) {
            if let Some(mut p) = look(hub, &of, &name) {
                p.busy = !rests(&p, now) || held(hub, &of, &name, until).is_none();
                found.push(p);
            }
        }
    }
    found.sort_by(|a, b| b.bytes.cmp(&a.bytes).then(a.file.cmp(&b.file)));
    found
}

/// Takes away the downloads that a person was shown and said yes to: how many went, and the room that is free. Err, and nothing went: one of them is another by now, or is
/// being written to, so the person has to be shown them again.
pub fn free(hub: &Path, shown: &[Part], now: u64) -> Result<(usize, u64), String> {
    let here = scan(hub, now);
    // (what goes is taken from this look, never from the names in the request)
    let picked: Vec<&Part> = shown.iter().filter_map(|s| here.iter().find(|h| *h == s && !h.busy)).collect();
    if shown.is_empty() || picked.len() != shown.len() {
        return Err("These downloads are not as they were shown any more.".into());
    }
    let (mut n, mut bytes) = (0, 0);
    for p in picked {
        let Some((of, name)) = p.file.split_once("/blobs/") else { continue };
        let Some(locks) = held(hub, of, name, Instant::now() + MOMENT) else { continue };
        if look(hub, of, name).is_none_or(|now| now != *p) {
            continue;
        }
        // (Windows does not remove what is held open; the lock of the Hub's programs is held on)
        #[cfg(windows)]
        let locks = {
            let mut locks = locks;
            locks.pop();
            locks
        };
        let at = hub.join(of).join("blobs").join(name);
        if std::fs::remove_file(&at).is_ok() {
            for note in crate::hub::NOTES {
                let _ = std::fs::remove_file(at.with_extension(note));
            }
            (n, bytes) = (n + 1, bytes + p.bytes);
        }
        drop(locks);
    }
    Ok((n, bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const DAY: u64 = 24 * 3600;

    struct Hub(PathBuf);

    impl Drop for Hub {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    impl Hub {
        fn new() -> Hub {
            let d = std::env::temp_dir().join(format!("glyd-unfinished-{}-{}", std::process::id(), crate::service::random_hex(6)));
            std::fs::create_dir_all(&d).unwrap();
            Hub(d)
        }
        fn at(&self, file: &str) -> PathBuf {
            self.0.join(file)
        }
        /// The file `file`, last written to `ago` seconds before `now`.
        fn put(&self, file: &str, bytes: &[u8], ago: u64) {
            let at = self.at(file);
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::write(&at, bytes).unwrap();
            self.touch(file, ago);
        }
        fn touch(&self, file: &str, ago: u64) {
            let f = std::fs::OpenOptions::new().write(true).open(self.at(file)).unwrap();
            f.set_modified(std::time::UNIX_EPOCH + Duration::from_secs(now() - ago)).unwrap();
        }
        fn files(&self) -> Vec<String> {
            fn all(d: &Path, out: &mut Vec<PathBuf>) {
                for e in std::fs::read_dir(d).unwrap().flatten() {
                    match e.file_type().unwrap().is_dir() {
                        true => all(&e.path(), out),
                        false => out.push(e.path()),
                    }
                }
            }
            let mut v = Vec::new();
            all(&self.0, &mut v);
            let mut v: Vec<String> = v.iter().map(|p| p.strip_prefix(&self.0).unwrap().to_string_lossy().replace('\\', "/")).collect();
            v.sort();
            v
        }
    }

    fn now() -> u64 {
        2_000_000_000
    }

    /// A finished file, a download of Glyd's and one of another program's, both cut off two days ago, and one that is written to now.
    fn hub() -> Hub {
        let h = Hub::new();
        h.put("models--org--one/blobs/aaaa", b"whole", 9 * DAY);
        h.put("models--org--one/blobs/bbbb.incomplete", &[7; 9000], 2 * DAY);
        h.put("models--org--one/blobs/bbbb.ranges", &[0; 4], 2 * DAY);
        h.put("models--org--one/blobs/bbbb.pieces", &[0; 16], 2 * DAY);
        h.put("models--org--one/blobs/bbbb.of", b"model.safetensors", 2 * DAY);
        h.put("models--org--two/blobs/cccc.incomplete", &[7; 5000], 3 * DAY);
        h.put("models--org--three/blobs/dddd.incomplete", &[7; 100], 60);
        h
    }

    /// A download is made as long as the whole at once: what has not come takes no room, and is not counted as a model's.
    #[test]
    fn what_has_not_come_is_not_counted() {
        let h = Hub::new();
        let size = |file: &str| taken(&h.at(file), &std::fs::metadata(h.at(file)).unwrap());
        for (file, note) in [("m/blobs/a.incomplete", "m/blobs/a.ranges"), ("m/blobs/whole", "m/blobs/whole.ranges")] {
            h.put(file, &[1; 9000], DAY);
            std::fs::OpenOptions::new().write(true).open(h.at(file)).unwrap().set_len(64 << 20).unwrap();
            h.put(note, b"", DAY);
        }
        assert!(size("m/blobs/a.incomplete") < 1 << 20, "{}", size("m/blobs/a.incomplete"));
        assert_eq!(size("m/blobs/whole"), 64 << 20);
        h.put("m/blobs/small.incomplete", b"x", DAY);
        assert!(size("m/blobs/small.incomplete") <= 1);
    }

    /// Glyd's own download goes on from its start too, when nothing of it has come yet.
    #[test]
    fn a_download_with_nothing_yet_is_known_by_the_file_that_it_is() {
        let h = Hub::new();
        h.put("models--org--one/blobs/aaaa.incomplete", &[7; 5000], 2 * DAY);
        let left = || scan(&h.0, now())[0].left;
        assert_eq!(left(), None, "another program's, for all that is known");
        h.put("models--org--one/blobs/aaaa.of", b"model.safetensors", 2 * DAY);
        assert_eq!(left(), Some(5000));
        assert_eq!(free(&h.0, &scan(&h.0, now()), now()).unwrap().0, 1);
        assert!(h.files().is_empty(), "{:?}", h.files());
    }

    #[test]
    fn what_rests_is_offered_and_what_is_written_to_is_not() {
        let h = hub();
        // (what is no download of a model's: a data set's, a link, a file beside)
        h.put("datasets--org--x/blobs/eeee.incomplete", b"x", 9 * DAY);
        h.put("models--org--one/refs/ffff.incomplete", b"x", 9 * DAY);
        #[cfg(unix)]
        std::os::unix::fs::symlink(h.at("models--org--one/blobs/aaaa"), h.at("models--org--one/blobs/link.incomplete")).unwrap();
        let v = scan(&h.0, now());
        let short: Vec<(&str, &str, bool, bool)> = v.iter().map(|p| (p.model.as_str(), p.file.as_str(), p.busy, p.left.is_some())).collect();
        assert_eq!(
            short,
            [
                ("org/one", "models--org--one/blobs/bbbb.incomplete", false, true),
                ("org/two", "models--org--two/blobs/cccc.incomplete", false, false),
                ("org/three", "models--org--three/blobs/dddd.incomplete", true, false),
            ]
        );
        assert!(v[0].bytes >= 9000 && v[0].written == now() - 2 * DAY, "{v:?}");
        // (Glyd's note was written later than the file: it is the download that goes on)
        h.touch("models--org--one/blobs/bbbb.ranges", 60);
        assert!(scan(&h.0, now()).iter().find(|p| p.model == "org/one").unwrap().busy);
        // (a clock that went back makes nothing old)
        assert!(scan(&h.0, now() - 30 * DAY).iter().all(|p| p.busy));
        assert!(scan(&h.at("none"), now()).is_empty());
    }

    #[test]
    fn a_download_whose_lock_is_held_is_left() {
        let h = hub();
        let two = |h: &Hub| scan(&h.0, now()).into_iter().find(|p| p.model == "org/two").unwrap();
        // the lock of Hugging Face's programs
        h.put(".locks/models--org--two/cccc.lock", b"", 3 * DAY);
        let shown = two(&h);
        assert!(!shown.busy, "nobody holds it");
        let lock = std::fs::OpenOptions::new().write(true).open(h.at(".locks/models--org--two/cccc.lock")).unwrap();
        lock.lock().unwrap();
        assert!(two(&h).busy);
        assert!(free(&h.0, std::slice::from_ref(&shown), now()).is_err());
        lock.unlock().unwrap();
        // Glyd's, on the download itself
        let own = std::fs::OpenOptions::new().read(true).write(true).open(h.at("models--org--two/blobs/cccc.incomplete")).unwrap();
        #[cfg(unix)]
        own.lock().unwrap();
        assert!(two(&h).busy);
        assert!(free(&h.0, std::slice::from_ref(&shown), now()).is_err() && h.at("models--org--two/blobs/cccc.incomplete").is_file());
        drop(own);
        assert_eq!(free(&h.0, &[shown], now()).unwrap().0, 1);
    }

    /// A lock that somebody has for a moment is no download that runs. And a look at one that is written to does not wait for its lock.
    #[test]
    fn a_lock_held_for_a_moment_is_waited_for() {
        let h = hub();
        let at = h.at("models--org--two/blobs/cccc.incomplete");
        let two = |most| scan_within(&h.0, now(), most).into_iter().find(|p| p.model == "org/two").unwrap().busy;
        let ((has, had), (go, told)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel());
        let other = std::thread::spawn(move || {
            let own = std::fs::OpenOptions::new().read(true).write(true).open(at).unwrap();
            own.lock().unwrap();
            has.send(()).unwrap();
            told.recv().unwrap();
            std::thread::sleep(Duration::from_millis(100));
        });
        had.recv().unwrap();
        // (a long wait, so that a slow computer changes nothing; with none it is taken for one that runs)
        assert!(two(Duration::ZERO));
        go.send(()).unwrap();
        assert!(!two(Duration::from_secs(60)));
        other.join().unwrap();
        // (the one that is written to, its lock held throughout)
        let own = std::fs::OpenOptions::new().read(true).write(true).open(h.at("models--org--three/blobs/dddd.incomplete")).unwrap();
        own.lock().unwrap();
        let began = Instant::now();
        assert!(scan_within(&h.0, now(), Duration::from_secs(60)).iter().find(|p| p.model == "org/three").unwrap().busy);
        assert!(began.elapsed() < Duration::from_secs(30));
    }

    #[test]
    fn those_that_were_shown_go_and_nothing_else() {
        let h = hub();
        let v = scan(&h.0, now());
        let (n, bytes) = free(&h.0, &v[..1], now()).unwrap();
        assert_eq!((n, bytes), (1, v[0].bytes));
        assert_eq!(h.files(), ["models--org--one/blobs/aaaa", "models--org--three/blobs/dddd.incomplete", "models--org--two/blobs/cccc.incomplete"]);
        // a yes for one that is written to, for none, and for one that is not there: nothing goes, not even the one beside it that could
        for shown in [vec![v[1].clone(), v[2].clone()], vec![], vec![v[1].clone(), v[0].clone()]] {
            assert!(free(&h.0, &shown, now()).is_err(), "{shown:?}");
        }
        // one that has changed since it was shown: its size, or when it was written to
        let old = scan(&h.0, now()).into_iter().find(|p| p.model == "org/two").unwrap();
        h.touch("models--org--two/blobs/cccc.incomplete", 2 * DAY);
        assert!(free(&h.0, &[old], now()).is_err());
        // names that lead elsewhere are names of nothing that is here
        for file in ["models--org--one/blobs/aaaa", "models--org--one/blobs/../blobs/aaaa", "../x.incomplete", "/etc/hosts"] {
            let made_up = Part { file: file.into(), ..scan(&h.0, now())[0].clone() };
            assert!(free(&h.0, &[made_up], now()).is_err(), "{file}");
        }
        assert_eq!(h.files().len(), 3);
    }
}
