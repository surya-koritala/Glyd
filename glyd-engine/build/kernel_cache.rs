// The compiled kernels a build leaves in GLYD_ENGINE_FATBIN_CACHE's folder for the next one (build.rs), each file with a line at its end that says what it was made of: the sources, the
// compiler's options and the toolkit. A file is taken for a build of the same alone. By its name alone, a folder left from older sources gave a program that built, and stopped at the first launch
// of a kernel written since ("named symbol not found"). The line is in the file, and not in its name or beside it: the release counts the files, asks for them by name and hands on `*.fatbin`.

use sha2::Digest as _;
use std::path::{Path, PathBuf};

/// What a package of kernels is made of.
pub struct Of {
    /// `sources_digest`.
    pub sources: String,
    /// The compiler's options which make the machine code what it is, in order.
    pub options: Vec<String>,
    /// The toolkit and its release (`cuda 13.0`, `hip 7.2`). None: no compiler here can be asked (the release links AMD's packages where there is no hipcc), and a file of any is taken.
    pub toolkit: Option<String>,
}

const NOTE: &[u8] = b"\nglyd-kernels ";

fn hex(h: sha2::Sha256) -> String {
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

impl Of {
    fn digest(&self) -> String {
        let mut h = sha2::Sha256::new();
        for part in std::iter::once(&self.sources).chain(&self.options) {
            h.update((part.len() as u64).to_le_bytes());
            h.update(part.as_bytes());
        }
        hex(h)
    }
}

fn files_of(dir: &Path, kinds: &[&str]) -> Vec<PathBuf> {
    let files = std::fs::read_dir(dir).into_iter().flatten().filter_map(|e| e.ok().map(|e| e.path()));
    files.filter(|p| p.extension().is_some_and(|x| kinds.iter().any(|k| x == *k))).collect()
}

/// The sources of the engine's kernels in order of name: those in the folder `kernels`, and the headers of the GPU library in `gpu`, which they include. (The library's own kernels, gpu/glyd_gpu.cu,
/// are not the engine's. The workflows' caches are keyed by these files too: what counts here and not there would be compiled where a job found its cache and has no compiler.)
pub fn sources(kernels: &Path, gpu: &Path) -> Vec<PathBuf> {
    let mut files = files_of(kernels, &["cu", "h"]);
    files.extend(files_of(gpu, &["h"]));
    files.sort_by_key(|p| p.file_name().map(|n| n.to_owned()));
    files
}

/// What the build script runs again for when it changes: the kernels' folder, whatever is in it, and the headers beside it.
pub fn watched(kernels: &Path, gpu: &Path) -> Vec<PathBuf> {
    std::iter::once(kernels.to_path_buf()).chain(files_of(gpu, &["h"])).collect()
}

/// The sha256 of `sources` (the files' names and bytes), which a package's manifest names too.
pub fn sources_digest(kernels: &Path, gpu: &Path) -> String {
    let mut h = sha2::Sha256::new();
    for f in &sources(kernels, gpu) {
        let bytes = std::fs::read(f).unwrap_or_default();
        h.update(f.file_name().unwrap_or_default().to_string_lossy().as_bytes());
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(&bytes);
    }
    hex(h)
}

/// The toolkit in what a compiler's `--version` says: nvcc's "Cuda compilation tools, release 13.0, V13.0.88", hipcc's "HIP version: 7.2.53211-e1a6bc5663". The release alone: a package compiled
/// on Linux is taken by the Windows build of the same release, whose nvcc has a build number of its own.
pub fn toolkit(says: &str) -> Option<String> {
    let after = |mark: &str| {
        let rest = says.split(mark).nth(1)?;
        let mut numbers = rest.split(|c: char| !c.is_ascii_digit());
        let (major, minor) = (numbers.next()?, numbers.next()?);
        (!major.is_empty() && !minor.is_empty()).then(|| format!("{major}.{minor}"))
    };
    after("release ").map(|r| format!("cuda {r}")).or_else(|| after("HIP version: ").map(|r| format!("hip {r}")))
}

/// The kernels in `file`, without its line. None: there is no such file; an error: why it is not one for this build.
pub fn take(file: &Path, of: &Of) -> Option<Result<Vec<u8>, String>> {
    let mut bytes = std::fs::read(file).ok()?;
    // (the line is under 200 bytes, the kernels some 25 million)
    let end = bytes.len().saturating_sub(512);
    let Some(at) = bytes[end..].windows(NOTE.len()).rposition(|w| w == NOTE).map(|at| end + at) else {
        return Some(Err("does not say what it was made of".to_string()));
    };
    let note = String::from_utf8_lossy(&bytes[at + NOTE.len()..]).into_owned();
    let Some((digest, by)) = note.strip_suffix('\n').and_then(|n| n.split_once(' ')) else { return Some(Err("does not say what it was made of".to_string())) };
    if digest != of.digest() {
        return Some(Err("was made of other sources, or with other options".to_string()));
    }
    if let Some(ours) = of.toolkit.as_deref().filter(|t| *t != by) {
        return Some(Err(format!("was compiled by {by}, and this build has {ours}")));
    }
    bytes.truncate(at);
    Some(Ok(bytes))
}

/// `kernels` left in `file` with the line that says what they are of; whole or not at all, for another build may read the folder.
pub fn keep(file: &Path, kernels: &[u8], of: &Of) -> std::io::Result<()> {
    let mut bytes = kernels.to_vec();
    bytes.extend_from_slice(NOTE);
    bytes.extend_from_slice(format!("{} {}\n", of.digest(), of.toolkit.as_deref().unwrap_or("an unknown compiler")).as_bytes());
    let part = file.with_extension(format!("{}.part", std::process::id()));
    std::fs::write(&part, bytes)?;
    std::fs::rename(&part, file)
}
