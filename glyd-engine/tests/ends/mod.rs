//! What a test starts ends with it, however the test ends: passed, failed or killed. A background service and a model's server are made to outlive the program that starts them, so a
//! test that is gone without a word would leave them on the computer.
//!
//! They are known by the test's own folder, which each of them has as its home (or as its settings', where a test is about an account with no home), and never by a name: a person's own Glyd may run beside them. A second copy of the test program
//! (`as_the_guard`) waits for the test's end at a pipe that only the test holds, and ends them then. Where that copy was killed too, the next start of a program of tests does it.
//!
//! This is Linux's, where /proc says what home a program has. What is left on Windows and a Mac: a test that fails there ends the programs that it holds itself, by their `Drop`; one that is
//! killed ends nothing, and no next start looks for what stayed. No test starts a background service there that outlives it (`code_service` is Linux's alone); a `glyd serve` or a service that
//! a test holds would stay where the test is killed.
#![allow(dead_code)]

use std::path::Path;

#[cfg(target_os = "linux")]
pub use on_linux::*;

/// From here on, the programs that have the folder `home` as their home end with this, and the folder goes.
#[cfg(not(target_os = "linux"))]
pub struct Ends;

#[cfg(not(target_os = "linux"))]
impl Ends {
    pub fn with(_home: &Path) -> Ends {
        Ends
    }
}

#[cfg(target_os = "linux")]
mod on_linux {
    use super::Path;
    use std::fs::File;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command, Stdio};
    use std::sync::Once;
    use std::time::{Duration, Instant};

    /// Names the folder to the copy that guards it.
    const GUARDS: &str = "GLYD_TEST_GUARDS";
    /// The file in a test's folder whose lock says that the test is there.
    const HELD: &str = ".held";

    /// From here on, the programs that have the folder `home` as their home end with this, and the folder goes.
    pub struct Ends {
        guard: Child,
        _held: File,
    }

    impl Ends {
        pub fn with(home: &Path) -> Ends {
            static ONCE: Once = Once::new();
            ONCE.call_once(|| left_by_earlier_ones(&std::env::temp_dir()));
            // (locked before it has its name: another start would take it for one that nobody holds)
            let new = home.join(".held.new");
            let held = File::create(&new).unwrap();
            held.lock().unwrap();
            std::fs::rename(new, home.join(HELD)).unwrap();
            let mut c = Command::new(std::env::current_exe().unwrap());
            // (a group of its own: what ends the test's group does not end it)
            c.args(["ends::on_linux::as_the_guard", "--exact"]).env(GUARDS, home).process_group(0);
            let guard = c.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
            Ends { guard, _held: held }
        }

        /// The copy that guards the folder.
        pub fn guard(&self) -> u32 {
            self.guard.id()
        }
    }

    impl Drop for Ends {
        fn drop(&mut self) {
            drop(self.guard.stdin.take());
            let _ = self.guard.wait();
        }
    }

    /// The guard of the folder that its environment names, where one is named: it waits until the test is gone.
    #[test]
    fn as_the_guard() {
        let Some(home) = std::env::var_os(GUARDS) else { return };
        let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
        end_all(Path::new(&home));
    }

    /// The programs of this computer that have the folder `home` as their home.
    pub fn at_home_in(home: &Path) -> Vec<i32> {
        let marks = [[b"HOME=", home.as_os_str().as_bytes()].concat(), [b"XDG_CONFIG_HOME=", home.join("config").as_os_str().as_bytes()].concat()];
        let all = std::fs::read_dir("/proc").unwrap().flatten().filter_map(|e| e.file_name().to_str()?.parse::<i32>().ok());
        all.filter(|p| std::fs::read(format!("/proc/{p}/environ")).is_ok_and(|e| e.split(|b| *b == 0).any(|v| marks.iter().any(|m| v == m)))).collect()
    }

    /// Ends every program whose home is `home`, those too that one of them starts meanwhile, and takes the folder away.
    fn end_all(home: &Path) {
        let (until, mut quiet) = (Instant::now() + Duration::from_secs(20), 0);
        while quiet < 2 && Instant::now() < until {
            let there = at_home_in(home);
            quiet = if there.is_empty() { quiet + 1 } else { 0 };
            for p in there {
                // SAFETY: a signal to a program of this account's that has the test's folder as its home.
                unsafe { libc::kill(p, libc::SIGKILL) };
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = std::fs::remove_dir_all(home);
    }

    /// Ends what tests that are gone have left, by their folders in `dir`: this account's own, with the lock's file and nobody who holds it.
    pub fn left_by_earlier_ones(dir: &Path) {
        // SAFETY: it only asks who runs this.
        let me = unsafe { libc::getuid() };
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let of_a_test = e.file_name().as_bytes().starts_with(b"glyd-") && e.metadata().is_ok_and(|m| m.is_dir() && m.uid() == me);
            if of_a_test && File::open(e.path().join(HELD)).is_ok_and(|f| f.try_lock().is_ok()) {
                end_all(&e.path());
            }
        }
    }
}
