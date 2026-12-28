//! The file codec's command words: `glyd compress FILE -o OUT` and `glyd decompress FILE -o OUT` are `-c` and `-d`, and what they write is what the old forms write, byte for byte (no format changed);
//! a file named `compress` is still a file to compress (`./compress`).

use std::fs;
use std::process::Command;

fn glyd(dir: &std::path::Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_glyd")).current_dir(dir).args(args).output().unwrap()
}

#[test]
fn compress_and_decompress_are_the_codecs_words() {
    let d = std::env::temp_dir().join(format!("glyd-cli-codec-{}", std::process::id()));
    fs::create_dir_all(&d).unwrap();
    let text: Vec<u8> =
        (0..4000).flat_map(|i| format!("2026-11-20 10:{:02}:{:02} INFO request {i} served in {} ms\n", i / 60 % 60, i % 60, 3 + i % 17).into_bytes()).collect();
    fs::write(d.join("in.log"), &text).unwrap();
    // the words and the flags write the same bytes
    assert!(glyd(&d, &["compress", "in.log", "-o", "a.glyd"]).status.success());
    assert!(glyd(&d, &["-c", "in.log", "-o", "b.glyd"]).status.success());
    assert!(glyd(&d, &["in.log", "-o", "c.glyd"]).status.success());
    let a = fs::read(d.join("a.glyd")).unwrap();
    assert!(a.len() < text.len() / 2, "{} bytes of {}", a.len(), text.len());
    assert_eq!(a, fs::read(d.join("b.glyd")).unwrap());
    assert_eq!(a, fs::read(d.join("c.glyd")).unwrap());
    // and decompress gives the file back, from the words or the flag
    assert!(glyd(&d, &["decompress", "a.glyd", "-o", "out1.log"]).status.success());
    assert!(glyd(&d, &["-d", "a.glyd", "-o", "out2.log"]).status.success());
    assert_eq!(fs::read(d.join("out1.log")).unwrap(), text);
    assert_eq!(fs::read(d.join("out2.log")).unwrap(), text);
    // a levels' flag goes with the word
    assert!(glyd(&d, &["compress", "--max", "in.log", "-o", "m.glyd"]).status.success());
    assert!(glyd(&d, &["decompress", "m.glyd", "-o", "m.log"]).status.success());
    assert_eq!(fs::read(d.join("m.log")).unwrap(), text);
    // a file named compress is a file, as `./run` is
    fs::write(d.join("compress"), &text).unwrap();
    assert!(glyd(&d, &["compress", "-o", "cf.glyd"]).status.success());
    assert_eq!(fs::read(d.join("cf.glyd")).unwrap(), a);
    // the usage says what the program is for, the engine's commands first
    let help = String::from_utf8_lossy(&glyd(&d, &["--help"]).stderr).into_owned();
    let (engine, codec) = (help.find("glyd run [MODEL").expect("run"), help.find("glyd compress|decompress").expect("compress"));
    assert!(engine < codec && help.contains("docs/codec/README.md"), "{help}");
    let _ = fs::remove_dir_all(&d);
}

/// `glyd help compress` and `glyd help decompress` print the codec's options, as the usage's last line names those words (before, "is not a command of glyd", exit 1).
#[test]
fn help_compress_and_decompress_print_the_codecs_options() {
    let d = std::env::temp_dir();
    for word in ["compress", "decompress"] {
        let o = glyd(&d, &["help", word]);
        let out = String::from_utf8_lossy(&o.stdout);
        assert!(o.status.success(), "{word}: {}", String::from_utf8_lossy(&o.stderr));
        assert!(out.starts_with(&format!("Usage: glyd {word} FILE [-o OUT]")), "{out}");
        assert!(out.contains("-9, --max") && out.contains("-o, --output <FILE>") && out.contains("glyd decompress input.tar.glyd -o input.tar"), "{out}");
    }
}

/// `glyd` alone and `glyd help` are the first screen, in which every line fits 80 columns; `glyd help --all` is everything `glyd --help` says, on the standard output (for
/// `less` and `grep`). `glyd` alone writes nothing there: its help is not taken for data by the next program of a pipe.
#[test]
fn glyd_alone_is_a_first_screen_and_help_all_is_everything() {
    let d = std::env::temp_dir();
    let said = |args: &[&str]| {
        let o = glyd(&d, args);
        assert!(o.status.success(), "{args:?}");
        (String::from_utf8(o.stdout).unwrap(), String::from_utf8(o.stderr).unwrap())
    };
    let (out, first) = said(&[]);
    assert!(out.is_empty() && first.contains("glyd help --all") && first.lines().all(|l| l.chars().count() <= 80), "{out}{first}");
    assert_eq!(said(&["help"]), (first, String::new()));
    let (all, err) = said(&["help", "--all"]);
    assert!(err.is_empty() && all.contains("-9, --max") && all.contains("glyd backend"), "{all}{err}");
    assert_eq!(said(&["--help"]).1.trim_end(), all.trim_end());
}

/// The program's own output (the help, the manual page) on a file that refuses writes (Linux's /dev/full: a full disk) is one line that says so and status 1, not a
/// panic (status 101).
#[cfg(target_os = "linux")]
#[test]
fn output_that_cannot_be_written_is_a_line_and_status_1() {
    if !std::path::Path::new("/dev/full").exists() {
        return;
    }
    for words in [&["help", "serve"][..], &["man"], &["help", "compress"]] {
        let full = fs::OpenOptions::new().write(true).open("/dev/full").unwrap();
        let o = Command::new(env!("CARGO_BIN_EXE_glyd")).args(words).stdout(full).output().unwrap();
        let said = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(1), "{words:?}: {said}");
        assert!(said.contains("glyd: the output could not be written: No space left on device") && !said.contains("panicked"), "{words:?}: {said}");
    }
}

/// A first word that is no file and no command is said to be that, in words, with status 1: not Rust's print of the error (`glyd version` said
/// `Error: Os { code: 2, kind: NotFound, ... }`).
#[test]
fn a_word_that_is_no_file_and_no_command_is_said_in_words() {
    let d = std::env::temp_dir().join(format!("glyd-cli-words-{}", std::process::id()));
    fs::create_dir_all(&d).unwrap();
    for word in ["version", "no-such-file.txt"] {
        let o = Command::new(env!("CARGO_BIN_EXE_glyd")).current_dir(&d).arg(word).output().unwrap();
        let said = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(1), "{word}: {said}");
        assert!(said.contains(&format!("glyd: {word}: no such file, and not a command of glyd")) && !said.contains("Os {"), "{word}: {said}");
    }
    let _ = fs::remove_dir_all(&d);
}
