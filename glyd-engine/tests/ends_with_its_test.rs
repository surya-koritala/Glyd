//! The guard of the tests that start programs which would outlive them (`ends`): nothing of a test that fails or is killed stays, and what stayed all the same goes at the next start.
#![cfg(target_os = "linux")]

mod ends;

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const AS: &str = "GLYD_TEST_AS";

/// A test of its own process, where its environment names a folder: it starts a program there that nothing ends, as a service is started, and fails or waits to be killed.
#[test]
#[allow(clippy::zombie_processes)] // (it is left on purpose: ending it is what is tested)
fn as_a_test() {
    let Some(home) = std::env::var_os(AS).map(PathBuf::from) else { return };
    let ends = ends::Ends::with(&home);
    let mut c = Command::new("setsid");
    c.args(["sleep", "1000"]).env("HOME", &home).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    let started = c.spawn().unwrap();
    std::fs::write(home.join("new"), format!("{} {}", started.id(), ends.guard())).unwrap();
    std::fs::rename(home.join("new"), home.join("there")).unwrap();
    let until = Instant::now() + Duration::from_secs(60);
    while !home.join("fail").exists() && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("it fails");
}

fn soon(what: &str, is: impl Fn() -> bool) {
    let until = Instant::now() + Duration::from_secs(60);
    while !is() {
        assert!(Instant::now() < until, "{what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// `as_a_test` in the new folder `home`, with its guard's number, once its program runs.
fn begun(home: &Path) -> (std::process::Child, i32) {
    std::fs::create_dir_all(home).unwrap();
    let mut c = Command::new(std::env::current_exe().unwrap());
    let test = c.args(["as_a_test", "--exact"]).env(AS, home).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    soon("its program runs", || home.join("there").exists() && !ends::at_home_in(home).is_empty());
    let guard = std::fs::read_to_string(home.join("there")).unwrap().split_once(' ').unwrap().1.parse().unwrap();
    (test, guard)
}

fn folder(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("glyd-ends-{name}-{}", std::process::id()))
}

#[test]
fn nothing_stays_of_a_test_that_fails_or_is_killed() {
    for how in ["fails", "killed"] {
        let home = folder(how);
        let (mut test, _) = begun(&home);
        match how {
            "fails" => std::fs::write(home.join("fail"), "").unwrap(),
            _ => test.kill().unwrap(),
        }
        assert!(!test.wait().unwrap().success());
        soon(how, || ends::at_home_in(&home).is_empty() && !home.exists());
    }
}

#[test]
fn what_stayed_goes_at_the_next_start_and_nothing_of_a_test_that_runs() {
    // (in a folder of their own: the tests beside this one look through the usual one)
    let all = folder("all");
    let (gone, runs) = (all.join("glyd-gone"), all.join("glyd-runs"));
    let (mut killed, guard) = begun(&gone);
    let (mut running, _) = begun(&runs);
    // SAFETY: the guard that the test above has started, and the test.
    unsafe { libc::kill(guard, libc::SIGKILL) };
    killed.kill().unwrap();
    killed.wait().unwrap();
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(ends::at_home_in(&gone).len(), 1, "it has stayed");
    ends::left_by_earlier_ones(&all);
    assert!(ends::at_home_in(&gone).is_empty() && !gone.exists());
    assert_eq!(ends::at_home_in(&runs).len(), 1, "the other test runs on");
    running.kill().unwrap();
    running.wait().unwrap();
    soon("the other's too", || !runs.exists());
    std::fs::remove_dir_all(&all).unwrap();
}
