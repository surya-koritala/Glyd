//! Glyd's icon in the menu bar or the system tray (docs/tray.md): the background service's state, the chat page, the models loaded, unloaded, downloaded and
//! deleted, and the few settings a person changes. It is a program of its own beside `glyd` (`glyd tray` starts it), holds none of the engine, and does everything
//! by the service's HTTP API with this account's own authorization, or by running `glyd`.
#![cfg_attr(windows, windows_subsystem = "windows")]

mod app;
mod autostart;
mod client;
mod glyd;
mod icon;
mod menu;
mod state;
#[cfg(any(target_os = "linux", target_os = "macos", windows))]
mod ui;

const HELP: &str = "glyd-tray: Glyd's icon in the menu bar or the system tray (docs/tray.md)

    glyd-tray            show the icon until it is quit (one for each account)
    glyd-tray --print    look at the service once, print the menu as text and end
    glyd-tray --version";

fn main() {
    autostart::start();
    let words: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(match words.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] => show(1),
        // (as it is started at login, on Linux: the desktop's panel may come up after it)
        ["--login"] => show(60),
        ["--print"] => {
            let app = app::App::new();
            app.once();
            print!("{}", menu::text(&app.shown().2));
            0
        }
        ["--version" | "-V"] => {
            println!("glyd-tray {}", version());
            0
        }
        #[cfg(all(debug_assertions, target_os = "macos"))]
        ["--try", model] => {
            ui::check(model);
            0
        }
        ["--help" | "-h" | "help"] => {
            println!("{HELP}");
            0
        }
        _ => {
            eprintln!("{HELP}");
            2
        }
    })
}

/// Glyd's version, which is the root crate's: every program of a release is of one version.
fn version() -> &'static str {
    include_str!("../../Cargo.toml").lines().find_map(|l| l.strip_prefix("version = \"")?.strip_suffix('"')).unwrap_or("?")
}

#[cfg(any(target_os = "linux", target_os = "macos", windows))]
fn show(tries: usize) -> i32 {
    use std::io::Write;
    // (one icon an account: the lock is held as long as this program runs, and goes with it)
    let dir = client::state_dir();
    let _ = std::fs::create_dir_all(&dir);
    let lock = std::fs::File::options().create(true).truncate(false).write(true).open(dir.join("tray.lock"));
    if lock.as_ref().is_ok_and(|f| matches!(f.try_lock(), Err(std::fs::TryLockError::WouldBlock))) {
        println!("glyd-tray: the icon is shown already");
        return 0;
    }
    let mut shown = ui::run(app::App::new());
    for _ in 1..tries {
        if shown.is_ok() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_secs(2));
        shown = ui::run(app::App::new());
    }
    match shown {
        Ok(()) => 0,
        Err(e) => {
            // (written so that a reader who has left is no panic)
            let _ = writeln!(std::io::stderr(), "glyd-tray: {e}");
            1
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn show(_tries: usize) -> i32 {
    eprintln!("glyd-tray: this system has no tray it knows");
    1
}
