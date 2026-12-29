//! A machine that joined leaves its cluster: `leave` marks it and says what stays here, the `join`
//! that runs ends, and the next `join` (or `up`) starts anew, with a new key that a coordinator has
//! not approved yet.
use super::*;
use starlings_security::StateLock;

/// Where a machine that joined has its worker: `stage`, or `stage0` where it coordinated before.
const WORKERS: [&str; 2] = ["stage", "stage0"];
const LEFT: &str = "left.json";

/// Whether the machine whose state directory is `state` left the cluster kept there. (Not one that
/// coordinates it.)
pub(crate) fn has_left(state: &Path) -> bool {
    !state.join("up.json").exists() && WORKERS.iter().any(|w| state.join(w).join(LEFT).exists())
}
/// Sets `stop` once this machine leaves: whatever `join` waits for then ends as at a Ctrl-C.
pub(super) fn ends(stop: &Arc<AtomicBool>, state: &Path) {
    let (stop, state) = (Arc::downgrade(stop), state.to_owned());
    thread::spawn(move || {
        while let Some(stop) = stop.upgrade() {
            if has_left(&state) {
                stop.store(true, Ordering::Relaxed);
                return;
            }
            drop(stop);
            thread::sleep(Duration::from_millis(200));
        }
    });
}
/// What a `join` that ended says: one whose machine left the cluster ended for that.
pub(super) fn ended(state: &Path, result: Result<()>) -> Result<()> {
    if !has_left(state) {
        return result;
    }
    println!("This machine has left the cluster.");
    Ok(())
}
/// What is kept of the cluster this machine left is removed, its key too: it joins as a new
/// machine. The model's files stay.
pub(super) fn begin_anew(state: &Path) -> Result<()> {
    if !has_left(state) {
        return Ok(());
    }
    state_root(state)?;
    // (its `join` may still be ending)
    let mut locks = Vec::new();
    for dir in ["stage", "stage0", "coordinator"].map(|d| state.join(d)) {
        if dir.exists() {
            let lock = StateLock::acquire(&dir).map_err(|_| {
                "this machine left its cluster, and its part there still ends: try again in a \
                 moment"
            })?;
            locks.push(lock);
        }
    }
    drop(locks);
    let gone = |done: std::io::Result<()>, path: &Path| match done {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(format!("{}: {e}", path.display()))
        }
        _ => Ok(()),
    };
    for file in ["join.json", "model.json", "invitation.json"].map(|f| state.join(f)) {
        gone(fs::remove_file(&file), &file)?;
    }
    // (the marked ones last: a removal cut short is done again)
    for dir in ["coordinator", "client", "plan", "stage0", "stage"].map(|d| state.join(d)) {
        gone(fs::remove_dir_all(&dir), &dir)?;
    }
    println!("This machine left its last cluster: it begins anew, with a new key.");
    Ok(())
}
/// The words that name `state` in a command, where it is not the usual state directory.
pub(super) fn place(state: &Path) -> String {
    match crate::cluster::usual_state().is_ok_and(|usual| usual == state) {
        true => String::new(),
        false => format!(" --state-dir '{}'", state.display()),
    }
}
/// The command that takes `node` out of its cluster, on the machine that coordinates.
pub(super) fn revoke(node: &str) -> String {
    let host = crate::app::host();
    let cluster = if host.prefix.is_empty() {
        " cluster"
    } else {
        ""
    };
    format!("{}{cluster} revoke {node}", host.name)
}
/// The files of the model this machine took from a first one: their folder and bytes.
fn taken(state: &Path) -> Option<(PathBuf, u64)> {
    let folder = state.join("model");
    let bytes = fs::read_dir(folder.join("blobs"))
        .ok()?
        .flatten()
        .filter_map(|f| f.metadata().ok())
        .map(|m| m.len())
        .sum();
    (bytes > 0).then_some((folder, bytes))
}

/// `leave` for the cluster that `join` keeps in `state`.
pub(crate) fn run(state: &Path) -> Result<()> {
    if state.join("up.json").exists()
        || state.join("coordinator").exists() && !state.join("join.json").exists()
    {
        return Err(
            "this machine coordinates its cluster, and does not leave it: Ctrl-C where the \
             cluster runs stops it"
                .into(),
        );
    }
    let worker = WORKERS
        .iter()
        .map(|w| state.join(w))
        .find(|w| w.join("config.json").exists())
        .ok_or_else(|| {
            format!(
                "this machine has joined no cluster in {}: --state-dir names another directory",
                state.display()
            )
        })?;
    let config: serde_json::Value = crate::cluster::read(&private(&worker)?, "config.json")?;
    let node = config["node"]
        .as_str()
        .ok_or("the saved stage has no node")?;
    if worker.join(LEFT).exists() {
        println!("This machine left the cluster before.");
    } else {
        let told = cli(&worker, &["cluster", "status"]).is_ok();
        cli(&worker, &["cluster", "leave"])?;
        println!("This machine has left the cluster.");
        if !told {
            println!("Its part there did not run, so the machine that coordinates is not told.");
        }
    }
    println!(
        "To take it out there as well, run on the machine that coordinates:\n  {}",
        revoke(node)
    );
    if let Some((folder, bytes)) = taken(state) {
        println!(
            "The model's files stay here, {} in {}: another `join` uses them where the model is \
             the same. Remove that folder to have the space back.",
            gib(bytes),
            folder.display()
        );
    } else if let Some(own) = read_json(&state.join("model.json"))["model"].as_str() {
        println!("The model's files stay where this machine had them: {own}");
    }
    println!(
        "To join a cluster again: {} join{}",
        crate::app::host().name,
        place(state)
    );
    Ok(())
}
