//! Scripts that stand in for a program in the tests and wait there until the test says go.

use std::path::Path;

/// The shell's words that wait until the file `go` is there. They end the script where nobody can make it any more: its folder is gone, as after a test that failed, or this process is, as
/// after one that was killed.
pub(crate) fn until(go: &Path) -> String {
    until_of(go, std::process::id())
}

fn until_of(go: &Path, test: u32) -> String {
    format!("while [ ! -e '{}' ]; do [ -d '{}' ] && kill -0 {test} 2> /dev/null || exit 1; sleep 0.02; done", go.display(), go.parent().unwrap().display())
}

/// It goes on when it is told to, and ends when the folder or the test is gone.
#[test]
fn a_stand_in_ends_with_its_test() {
    use std::process::{Command, Stdio};
    let dir = std::env::temp_dir().join(format!("glyd-stand-in-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let start = |words: String| Command::new("sh").args(["-c", &format!("{words}; exit 7")]).stdin(Stdio::null()).spawn().unwrap();
    let code = |mut c: std::process::Child| {
        let since = std::time::Instant::now();
        loop {
            match c.try_wait().unwrap() {
                Some(s) => return s.code(),
                None if since.elapsed().as_secs() > 20 => {
                    c.kill().unwrap();
                    c.wait().unwrap();
                    return None;
                }
                None => std::thread::sleep(std::time::Duration::from_millis(10)),
            }
        }
    };
    let go = dir.join("go");
    let mut other = Command::new("sleep").arg("60").spawn().unwrap();
    let (told, left, killed) = (start(until(&go)), start(until(&dir.join("never"))), start(until_of(&dir.join("never"), other.id())));
    std::fs::write(&go, "").unwrap();
    assert_eq!(code(told), Some(7));
    other.kill().unwrap();
    other.wait().unwrap();
    assert_eq!(code(killed), Some(1), "its test was killed");
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(code(left), Some(1), "its folder is gone");
}
