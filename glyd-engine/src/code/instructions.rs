//! How long a chat has to be for a project whose instructions are long. Glyd Code puts a project's `AGENTS.md` (and the person's own) before every question, in full: with a long one a
//! chat of the usual length has no room left for the work, or none for the first question. What they come to is known before the model is loaded.

use super::{CONTEXTS, TIGHT};
use std::path::{Path, PathBuf};

/// The files of a folder that are one, the first that is there: as Glyd Code looks for them (OpenCode's `InstructionDiscovery.filenames`).
const NAMES: [&str; 2] = ["AGENTS.md", "CLAUDE.md"];
/// A larger one is no instructions, and Glyd Code leaves it out (`SessionInstructions.MAX_BYTES`).
const LARGEST: u64 = 512 * 1024;
/// A chat is made longer by this much, or several times that.
const STEP: usize = 32_768;

fn size(at: &Path) -> Option<u64> {
    std::fs::metadata(at).ok().filter(|m| m.is_file()).map(|m| m.len()).filter(|n| *n <= LARGEST)
}

/// The bytes of the instructions that a conversation in `folder` begins with: one file of it and of each folder above, up to the home folder, or to the project's own where that is not
/// under it; and the person's own, in Glyd Code's folder `own`, or else what they wrote for Claude Code.
fn bytes(folder: &Path, home: &Path, own: &Path) -> u64 {
    let first = |dir: &Path| NAMES.iter().find_map(|n| size(&dir.join(n))).unwrap_or(0);
    let stop = if folder.starts_with(home) {
        home.to_path_buf()
    } else {
        folder.ancestors().find(|d| d.join(".git").exists()).map_or_else(|| folder.ancestors().last().unwrap_or(folder).to_path_buf(), Path::to_path_buf)
    };
    let theirs = size(&own.join(NAMES[0])).or_else(|| size(&home.join(".claude").join(NAMES[1]))).unwrap_or(0);
    let mut all = theirs;
    for dir in folder.ancestors() {
        all += first(dir);
        if dir == stop {
            break;
        }
    }
    all
}

/// The chat length that `bytes` of instructions need: room for them, three letters a token as dense text has, and for as much of a conversation as the shortest chat that an agent works
/// well in. None: the usual one has that.
fn needed(bytes: u64) -> Option<usize> {
    let tokens = (bytes / 3) as usize + TIGHT;
    (tokens > CONTEXTS[0]).then(|| tokens.div_ceil(STEP) * STEP)
}

/// `needed` for a conversation in `folder`.
pub(super) fn needs(folder: &Path) -> Option<usize> {
    let real = |p: PathBuf| std::fs::canonicalize(&p).unwrap_or(p);
    needed(bytes(&real(folder.to_path_buf()), &real(PathBuf::from(crate::os::home())), &super::tool_servers::folder()))
}

/// The line for the person, where the chat is longer for it.
pub(crate) fn words(tokens: usize) -> String {
    format!("This project's instructions are long, so this chat uses {} tokens", crate::term::grouped(tokens))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The files that Glyd Code puts before a question are counted, and no other; the chat is longer only where they need it.
    #[test]
    fn a_projects_long_instructions_need_a_longer_chat() {
        let t = std::env::temp_dir().join(format!("glyd-instructions-{}-{}", std::process::id(), crate::service::random_hex(6)));
        let (home, own) = (t.join("home"), t.join("home/.config/glyd/code"));
        let (project, deep) = (home.join("work/project"), home.join("work/project/src/deep"));
        for d in [&own, &deep, &home.join(".claude"), &t.join("else/where/.git"), &t.join("else/where/in")] {
            std::fs::create_dir_all(d).unwrap();
        }
        let write = |at: PathBuf, n: usize| std::fs::write(at, "x".repeat(n)).unwrap();
        assert_eq!(bytes(&deep, &home, &own), 0);
        write(project.join("AGENTS.md"), 1_000);
        write(project.join("CLAUDE.md"), 50); // (beside an AGENTS.md it is not read)
        write(deep.join("CLAUDE.md"), 200);
        write(home.join(".claude/CLAUDE.md"), 30);
        write(t.join("AGENTS.md"), 7); // (above the home folder)
        assert_eq!((bytes(&deep, &home, &own), bytes(&project, &home, &own)), (1_230, 1_030));
        write(own.join("AGENTS.md"), 4);
        assert_eq!(bytes(&project, &home, &own), 1_004);
        // (a folder that is not under the home folder: up to where its project begins)
        write(t.join("else/where/AGENTS.md"), 500);
        write(t.join("else/AGENTS.md"), 9);
        assert_eq!(bytes(&t.join("else/where/in"), &home, &own), 504);
        write(project.join("AGENTS.md"), LARGEST as usize + 1);
        assert_eq!(bytes(&project, &home, &own), 54, "one that is too large is not read, and the next is");
        std::fs::remove_dir_all(&t).unwrap();
        // the usual chat holds 96 KiB of them beside the room for the work; what needs more gets it in steps
        assert_eq!([0, 1_000, 98_304].map(needed), [None; 3]);
        assert_eq!([98_400, 196_000, 200_000, 524_288].map(needed), [Some(98_304), Some(98_304), Some(131_072), Some(229_376)]);
        assert_eq!(words(131_072), "This project's instructions are long, so this chat uses 131,072 tokens");
    }
}
