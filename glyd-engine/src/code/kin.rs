//! The program that `glyd code` opened and what came from it, as far as the address of the model concerns them. An OpenCode that npm put there is a script that starts the real one: where
//! the script ends and the real one goes on, that one still asks at the address it was given. The port is nobody else's until it has ended too (`Guard`), and what it asks is answered, with the
//! words that `glyd code` has ended.
//!
//! On Linux and a Mac these are the processes of the terminal's own group that have the address in their environment, as the program was given it. What was put into a group of its own, a
//! command that is to outlive the window, has no business with the address and is waited for by nobody. On Windows they are what is in the job the program was started into: a command that is
//! to outlive the window is among them, so nobody waits longer than `MOST` there.

use std::process::{Child, Command};
use std::time::{Duration, Instant};

/// How long the port is kept for them at the most, where they are not told from what is to outlive the window.
const MOST: Option<Duration> = if cfg!(windows) { Some(Duration::from_secs(600)) } else { None };

pub(super) struct Kin {
    /// The group of the terminal's processes that the program is started into, this process's own.
    #[cfg(unix)]
    group: u32,
    /// The address in their environment, on `port`.
    #[cfg(unix)]
    at: String,
    /// None: Windows gave none, and they are what `taskkill` finds.
    #[cfg(windows)]
    job: Option<crate::os::Job>,
}

impl Kin {
    /// For the program that this process is about to open, whose address is on `port`.
    #[cfg(unix)]
    pub(super) fn new(port: u16) -> Kin {
        extern "C" {
            fn getpgrp() -> i32;
        }
        // SAFETY: a number of this process's own; no memory is read.
        Kin { group: unsafe { getpgrp() } as u32, at: format!("127.0.0.1:{port}/") }
    }

    #[cfg(windows)]
    pub(super) fn new(_port: u16) -> Kin {
        Kin { job: crate::os::Job::new().ok() }
    }

    /// What `guard` knows them by (`told`).
    #[cfg(unix)]
    pub(super) fn tell(&self, _guard: &Child) -> u64 {
        self.group.into()
    }

    #[cfg(windows)]
    pub(super) fn tell(&self, guard: &Child) -> u64 {
        self.job.as_ref().and_then(|j| j.give(guard).ok()).unwrap_or(0)
    }

    /// In the guard, which was told `word`, and has the address on `port`.
    #[cfg(unix)]
    pub(super) fn told(word: u64, port: u16) -> Kin {
        Kin { group: word as u32, ..Kin::new(port) }
    }

    #[cfg(windows)]
    pub(super) fn told(word: u64, _port: u16) -> Kin {
        Kin { job: (word != 0).then(|| crate::os::Job::given(word)) }
    }

    // (elsewhere no program is opened)
    #[cfg(not(any(unix, windows)))]
    pub(super) fn new(_port: u16) -> Kin {
        Kin {}
    }

    #[cfg(not(any(unix, windows)))]
    pub(super) fn tell(&self, _guard: &Child) -> u64 {
        0
    }

    #[cfg(not(any(unix, windows)))]
    pub(super) fn told(_word: u64, port: u16) -> Kin {
        Kin::new(port)
    }

    #[cfg(not(any(unix, windows)))]
    pub(super) fn left(&self) -> Vec<u32> {
        Vec::new()
    }

    /// The program, started.
    pub(super) fn start(&self, c: &mut Command) -> std::io::Result<Child> {
        #[cfg(windows)]
        if let Some(j) = &self.job {
            return j.start(c);
        }
        c.spawn()
    }

    /// What goes on when this process and its guard have ended may do so. (Windows ends it else.)
    pub(super) fn let_go(&self) {
        #[cfg(windows)]
        let _ = self.job.as_ref().map(|j| j.let_go());
    }

    /// Those that run. (On Windows: a number for each, not which they are.)
    #[cfg(target_os = "linux")]
    pub(super) fn left(&self) -> Vec<u32> {
        let of = |pid: u32| {
            let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
            // (its name, in brackets, may have any sign in it; then its state, the one it comes from, its group)
            let mut f = stat.rsplit_once(')')?.1.split_whitespace();
            let (state, group) = (f.next()?, f.nth(1)?);
            let has = || std::fs::read(format!("/proc/{pid}/environ")).is_ok_and(|e| e.windows(self.at.len()).any(|w| w == self.at.as_bytes()));
            (!matches!(state, "Z" | "X") && group.parse() == Ok(self.group) && has()).then_some(pid)
        };
        std::fs::read_dir("/proc").into_iter().flatten().flatten().filter_map(|e| of(e.file_name().to_str()?.parse().ok()?)).collect()
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    pub(super) fn left(&self) -> Vec<u32> {
        use std::process::Stdio;
        let said = Command::new("/bin/ps").args(["-axwwE", "-o", "pid=,pgid=,state=,command="]).stdin(Stdio::null()).stderr(Stdio::null()).output();
        let said = said.map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
        let head = |l: &str| {
            let mut f = l.split_whitespace();
            Some((f.next()?.parse::<u32>().ok()?, f.next()?.parse::<u32>().ok()?, f.next()?.starts_with('Z')))
        };
        let (mut of, mut all) = (None, Vec::new());
        for l in said.lines() {
            // (a line's end that is in an environment ends the line here too)
            of = head(l).or(of);
            all.extend(of.filter(|(_, group, ended)| *group == self.group && !ended && l.contains(&self.at)).map(|(pid, ..)| pid));
        }
        all
    }

    #[cfg(windows)]
    pub(super) fn left(&self) -> Vec<u32> {
        self.job.as_ref().map_or(Vec::new(), |j| (0..j.running()).collect())
    }

    /// The program `first` and all of these, ended.
    pub(super) fn end(&self, first: u32) {
        #[cfg(windows)]
        if let Some(j) = self.job.as_ref().filter(|j| j.running() > 0) {
            return j.end();
        }
        let mut all = vec![first];
        if cfg!(unix) {
            all.extend(self.left());
        }
        super::end_all(&all);
    }

    /// Until none of them runs any more, or `MOST` is over.
    pub(super) fn wait(&self) {
        let (since, mut pause) = (Instant::now(), Duration::from_millis(50));
        while !self.left().is_empty() && MOST.is_none_or(|m| since.elapsed() < m) {
            std::thread::sleep(pause);
            pause = (pause * 2).min(Duration::from_secs(2));
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::process::CommandExt;

    /// What the test below starts: it runs until it is ended.
    #[test]
    fn one_that_runs() {
        if std::env::var_os("GLYD_KIN_RUNS").is_some() {
            std::thread::sleep(Duration::from_secs(60));
        }
    }

    /// Those of the terminal's own group that were given the address are the program's; neither what was put into a group of its own, nor what has another address, or none.
    #[test]
    fn the_programs_own_are_told_from_what_is_to_outlive_it() {
        let run = |address: &str, apart: bool| {
            let mut c = Command::new(std::env::current_exe().unwrap());
            c.args(["--exact", "code::kin::tests::one_that_runs"])
                .stdout(std::process::Stdio::null())
                .env("GLYD_KIN_RUNS", format!("{{\"a\":\n\"{address}\"}}"));
            if apart {
                c.process_group(0);
            }
            c.spawn().unwrap()
        };
        // (ports that no service has: the lowest two)
        let kin = Kin::new(1);
        let mut all = [run("http://127.0.0.1:1/v1", false), run("http://127.0.0.1:1/v1", true), run("http://127.0.0.1:11/v1", false), run("", false)];
        let until = Instant::now() + Duration::from_secs(20);
        // (between its start and its own program a process has the environment of this one)
        while kin.left().is_empty() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(kin.left(), [all[0].id()]);
        assert_eq!(Kin::told(kin.tell(&all[0]), 1).left(), [all[0].id()], "as the guard knows it");
        let _ = (all[0].kill(), all[0].wait());
        assert!(kin.left().is_empty());
        for c in &mut all[1..] {
            assert!(matches!(c.try_wait(), Ok(None)));
            let _ = (c.kill(), c.wait());
        }
    }
}
