//! Development-only stand-in for `glyd-engine rangeworker` (glyd-range/1 over stdio): a
//! two-layer, hidden-4, vocab-64 "model" with zero boundaries and a fixed sampled token. Its
//! boundary is the residual and the MLP's output, 4 wide each, or the widths
//! COMPUTE_FIXTURE_BOUNDARY lists ("8,4,16": three tensors, the first the residual), as the
//! engine's layouts of more tensors and other widths hand over.
//! A prompt containing "HANG" makes the first stage hang inside that run_chunk; "SLOW" makes
//! it take 6.5 s, and "LONG" 10 s (a long prompt's chunk), after which it reads a pending cancel
//! like the real engine. A model directory's `fixture-prepare-ms` makes prepare (the load) take
//! that long, `fixture/prepare-ms-N` that of the stage whose first layer is N. "REPEAT" switches
//! the sampled token to `repeat` of the tokens the session holds (the first stage writes each
//! row's token into its boundary row), so drafts sometimes miss and a wrong rewind shows. A model
//! directory's `fixture-letters` (`FIRST COUNT`, token ids) switches it to `letter` of them, for a
//! check that reads a reply's text through the model's own tokenizer.
use serde_json::{Value, json};
use std::io::{Read, Write};

const HIDDEN: u64 = 4;
const VOCAB: u32 = 64;
const HANG: u32 = 63;
const SLOW: u32 = 62;
/// Never made from text: marks a "REPEAT" prompt.
const REPEAT: u32 = 0;

/// The next token after `held`: mostly the token three back, a new one every seventh position.
fn repeat(held: &[u32]) -> u32 {
    let n = held.len();
    if n >= 3 && !n.is_multiple_of(7) {
        held[n - 3]
    } else {
        (n as u32 * 5) % 50 + 2
    }
}

/// The next token after `held` among the `count` ids from `first`: a digest (FNV-1a, 32 bits) of
/// every token before it, so that one dropped or doubled anywhere changes all that follow.
fn letter(held: &[u32], (first, count): (u32, u32)) -> u32 {
    let digest = held
        .iter()
        .flat_map(|t| t.to_le_bytes())
        .fold(0x811c_9dc5_u32, |d, b| {
            (d ^ u32::from(b)).wrapping_mul(0x0100_0193)
        });
    first + digest % count
}

/// A token's text. A token made from text has the character that gives it again (`bytes` of
/// "tokenize"), so an answer sent back as a conversation's turn is the tokens it was; 5, the
/// answer to a prompt that is no "REPEAT", is an `f`.
fn shown(id: u64) -> char {
    match id {
        5 => 'f',
        2..=61 => char::from(58 + id as u8),
        _ => char::from(b'a' + (id % 26) as u8),
    }
}

fn read(input: &mut impl Read) -> Option<(Value, Vec<u8>)> {
    let mut prefix = [0; 8];
    input.read_exact(&mut prefix).ok()?;
    let head = u32::from_le_bytes(prefix[..4].try_into().ok()?) as usize;
    let body = u32::from_le_bytes(prefix[4..].try_into().ok()?) as usize;
    let mut bytes = vec![0; head + body];
    input.read_exact(&mut bytes).ok()?;
    let body = bytes.split_off(head);
    Some((serde_json::from_slice(&bytes).ok()?, body))
}
fn write(output: &mut impl Write, mut head: Value, id: &Value, body: &[u8]) -> Option<()> {
    head["id"] = id.clone();
    // (a reply that carries an error is a refusal, as the engine's)
    head["ok"] = head.get("error").is_none().into();
    let head = serde_json::to_vec(&head).ok()?;
    output.write_all(&(head.len() as u32).to_le_bytes()).ok()?;
    output.write_all(&(body.len() as u32).to_le_bytes()).ok()?;
    output.write_all(&head).ok()?;
    output.write_all(body).ok()?;
    output.flush().ok()
}

/// One open session's state (`--sessions` of them at most).
struct Seq {
    handle: String,
    position: u64,
    held: Vec<u32>,
    rewind: Option<u64>,
    cancelled: bool,
    /// What it held at its mark: the place it goes back to where the model has states.
    mark: Vec<u32>,
}
/// Put the working state back into its session.
fn save(
    open: &mut [Seq],
    at: Option<usize>,
    (position, held, rewind, cancelled): (u64, &mut Vec<u32>, Option<u64>, bool),
) {
    if let Some(s) = at.and_then(|i| open.get_mut(i)) {
        s.position = position;
        s.held = std::mem::take(held);
        s.rewind = rewind;
        s.cancelled = cancelled;
    }
}

/// The device the stand-in describes, as the engine does on this platform: on a Mac its Apple GPU
/// on Metal (unified memory, a working set of 16 GiB), which `glyd cluster up` and `join` read for
/// a Mac's member; elsewhere a GPU named "fixture" (an NVIDIA machine's member comes from its
/// driver, `nvidia-smi`, which the tests stand in for).
fn device() -> Value {
    if cfg!(target_os = "macos") {
        json!({"name": "Apple fixture", "backend": "metal", "unified_memory": true,
            "working_set_bytes": 16u64 << 30, "memory_bytes": 24u64 << 30})
    } else {
        json!({"name": "fixture"})
    }
}

/// A model directory's layer count, as its config.json says (`num_hidden_layers`, at its top or
/// in its `text_config`).
pub fn config_layers(model: &std::path::Path) -> Option<u64> {
    config_size(model, "num_hidden_layers")
}
fn config_size(model: &std::path::Path, key: &str) -> Option<u64> {
    let config: Value =
        serde_json::from_slice(&std::fs::read(model.join("config.json")).ok()?).ok()?;
    config
        .get("text_config")
        .unwrap_or(&config)
        .get(key)?
        .as_u64()
}

/// The experts a layer has, as the model's config.json says (`num_experts`): the stand-in then plans
/// them in each machine's memory, half of a layer's with a place on the GPU, a MiB each (#194).
fn config_experts(model: &std::path::Path) -> Option<u64> {
    let config: Value =
        serde_json::from_slice(&std::fs::read(model.join("config.json")).ok()?).ok()?;
    config["num_experts"].as_u64().filter(|&n| n > 1)
}

/// The stand-in's `fit MODEL --machine FILE --json`: the model's layers over the described GPUs
/// in order, each GPU's share as its share of the free memory, as the engine's planner cuts a
/// model no one GPU holds. Where a GPU is described with 1000 GiB or more free the model fits it
/// whole (no stages); where one has less than 1 GiB free the plan is refused, in the engine's
/// form.
pub fn fit() {
    let args: Vec<String> = std::env::args().collect();
    let value = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
            .unwrap_or_default()
    };
    let machine: Value = std::fs::read(value("--machine"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    let free: Vec<f64> = machine["gpus"]
        .as_array()
        .map(|g| g.iter().filter_map(|g| g["free_gib"].as_f64()).collect())
        .unwrap_or_default();
    // (the model as `MODEL:LEVEL`; the stand-in plans penguin where none is named)
    let level = args
        .get(2)
        .and_then(|m| m.rsplit_once(':'))
        .map_or("penguin", |(_, l)| l)
        .to_owned();
    let model = args
        .get(2)
        .map(|m| std::path::Path::new(m.rsplit_once(':').map_or(m.as_str(), |(dir, _)| dir)));
    let layers = model.and_then(config_layers).unwrap_or(2);
    let experts = model.and_then(config_experts);
    let plan = if free.is_empty() || free.len() as u64 > layers || free.iter().any(|&f| f < 1.0) {
        json!({"plan": null, "notes": ["nothing fits this machine"]})
    } else if free.iter().any(|&f| f >= 1000.0) {
        // (as the engine says a model one GPU holds on its own route: no stages, the GPU whole)
        json!({"experts": null, "spread": null, "placement_gpus": {"peer": false, "devices":
            [{"gpu": 0, "holds": "whole", "layers": [], "bytes": layers << 20}]}})
    } else {
        let all: f64 = free.iter().sum();
        let mut cuts = Vec::new();
        let mut held = 0.0;
        for f in &free[..free.len() - 1] {
            held += f;
            let cut = ((layers as f64) * held / all).round() as u64;
            cuts.push(cut.clamp(cuts.last().map_or(1, |c| c + 1), layers - 1));
        }
        let bounds: Vec<u64> = std::iter::once(0)
            .chain(cuts.clone())
            .chain([layers])
            .collect();
        // (each GPU holds a MiB a layer)
        let devices: Vec<Value> = bounds
            .windows(2)
            .enumerate()
            .map(|(k, w)| {
                json!({"gpu": k, "holds": "stages", "layers": [[w[0], w[1]]],
                    "bytes": (w[1] - w[0]) << 20})
            })
            .collect();
        let mut plan = json!({"experts": null, "spread": {"cuts": cuts,
            "devices": (0..free.len()).collect::<Vec<_>>(), "across": false, "coded": false,
            "twelve": false, "host_bytes": 0},
            "placement_gpus": {"peer": false, "devices": devices}});
        if let Some(experts) = experts {
            let host: Vec<u64> = bounds
                .windows(2)
                .map(|w| ((w[1] - w[0]) * experts) << 20)
                .collect();
            plan["experts"] =
                json!({"places_per_layer": experts / 2, "experts_per_layer": experts});
            plan["spread"]["places"] = json!(vec![experts / 2; host.len()]);
            plan["spread"]["host_bytes"] = host.iter().sum::<u64>().into();
            plan["spread"]["host_per_stage"] = json!(host);
        }
        plan
    };
    let mut plan = plan;
    if plan.get("plan").is_none() {
        plan["level"] = level.into();
        // (every session asked, held at once, as the engine's plan says them)
        plan["users"] = value("--users").parse::<u64>().unwrap_or(1).into();
        plan["context"] = value("--context").parse::<u64>().unwrap_or(4096).into();
    }
    println!("{plan}");
    // (a refusal, as the engine's: its words on standard error, exit 3)
    if plan["plan"].is_null() && plan.get("plan").is_some() {
        eprintln!("glyd: it does not fit these GPUs");
        std::process::exit(3);
    }
}

/// The weight files a stage of `layers` [a, b) reads, as the engine's `describe` says them
/// (#1316): where the model has an index, a tensor named `...layers.N....` is layer N's and any
/// other every stage's; a file is the stage's where it holds one of its tensors. None where there
/// is no index (the engine then names every file, and the cluster reads them all).
fn files(model: &std::path::Path, layers: &[u64]) -> Option<Value> {
    let index = std::fs::read(model.join("model.safetensors.index.json")).ok()?;
    let index: Value = serde_json::from_slice(&index).ok()?;
    let (a, b) = (*layers.first()?, *layers.last()?);
    let mut shards = std::collections::BTreeMap::<String, bool>::new();
    for (name, file) in index["weight_map"].as_object()? {
        let layer = name
            .split_once("layers.")
            .and_then(|(_, r)| r.split('.').next()?.parse::<u64>().ok());
        let mine = layer.is_none_or(|l| (a..b).contains(&l));
        *shards.entry(file.as_str()?.to_owned()).or_default() |= mine;
    }
    let read: Vec<Value> = shards
        .iter()
        .filter(|(_, mine)| **mine)
        .map(|(f, _)| {
            let bytes = std::fs::metadata(model.join(f)).map_or(0, |m| m.len());
            json!({"name": f, "bytes": bytes, "ranges": [[0, bytes]]})
        })
        .collect();
    let withheld: Vec<&String> = shards
        .iter()
        .filter(|(_, m)| !**m)
        .map(|(f, _)| f)
        .collect();
    Some(json!({"all": withheld.is_empty(), "read": read, "withheld": withheld}))
}

/// The folder of the GPU kernels a default installation fetches, by the engine's rule: `backends`
/// in Glyd's cache folder, else in the folder this process happens to run in.
fn kernels() -> std::path::PathBuf {
    let set = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    let under =
        |name: &str, folder: &str| set(name).map(|at| std::path::PathBuf::from(at).join(folder));
    under("GLYD_CACHE", "")
        .or_else(|| under("XDG_CACHE_HOME", "glyd"))
        .or_else(|| under("HOME", ".cache/glyd"))
        .unwrap_or_else(|| ".cache/glyd".into())
        .join("backends")
}
/// The names of what this process was given of the environment, a line each.
fn given() -> String {
    let names: Vec<String> = std::env::vars().map(|(name, _)| name).collect();
    names.join("\n")
}

/// `backend fetch`: the kernels that COMPUTE_FIXTURE_KERNELS names are fetched where they are not
/// here, unless the user is offline; without it this engine has its kernels in the program.
pub fn backend() {
    let Ok(name) = std::env::var("COMPUTE_FIXTURE_KERNELS") else {
        println!("fixture is in the program: nothing to fetch.");
        return;
    };
    let file = kernels().join(&name);
    if file.exists() {
        println!("{name} is here already: {}", file.display());
        return;
    }
    if std::env::var_os("HF_HUB_OFFLINE").is_some() {
        eprintln!("the kernels {name} could not be fetched: nothing is downloaded offline");
        std::process::exit(1);
    }
    println!("Fetching this GPU's kernels: {name}");
    std::fs::create_dir_all(kernels()).unwrap();
    std::fs::write(file, given()).unwrap();
}

/// Explicit fault-injection barrier, compiled only in the development fixture. The test arms a
/// phase, observes this engine's PID, then kills or releases it.
fn gate(phase: Option<&str>, position: Option<u64>) {
    let Ok(directory) = std::env::var("STARLINGS_TEST_PHASE_GATE") else {
        return;
    };
    let directory = std::path::Path::new(&directory);
    // ("decode", or "decode 40": from that position on)
    if let Ok(arm) = std::fs::read_to_string(directory.join("arm"))
        && let mut words = arm.split_whitespace()
        && phase == words.next()
        && position >= words.next().and_then(|n| n.parse().ok())
    {
        std::fs::write(directory.join("reached"), std::process::id().to_string()).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while directory.join("arm").exists() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
}
/// COMPUTE_FIXTURE_PASS: a file with how many milliseconds a pass of the answers' next tokens
/// takes now, of however many rows (as a GPU's does, nearly); none where it is not there. Of
/// several numbers the next pass takes the first, and the file keeps the others for those after it.
/// COMPUTE_FIXTURE_CHUNK: the same of a pass of a prompt's chunk.
fn pass(of: &str) {
    let Ok(file) = std::env::var(of) else {
        return;
    };
    let times = std::fs::read_to_string(&file).unwrap_or_default();
    let mut times = times.split_whitespace();
    let Some(ms) = times.next().and_then(|ms| ms.parse().ok()) else {
        return;
    };
    let after: Vec<&str> = times.collect();
    if !after.is_empty() {
        let _ = std::fs::write(&file, after.join(" "));
    }
    std::thread::sleep(std::time::Duration::from_millis(ms));
}
/// The token the last stage makes after the tokens `held`.
fn made(held: &[u32], letters: Option<(u32, u32)>) -> u32 {
    match (letters, held.get(1)) {
        (Some(ids), _) => letter(held, ids),
        (None, Some(&REPEAT)) => repeat(held),
        _ => 5,
    }
}

pub fn run() {
    // (what the engine says of its GPU before any model: `rangeworker --rate`)
    if std::env::args().any(|a| a == "--rate") {
        println!(
            "{}",
            json!({"schema": "glyd-rate/1", "name": "fixture", "reads_gbs": 640.25})
        );
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    let value = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
            .unwrap_or_default()
    };
    let layers: Vec<u64> = value("--layers")
        .split("..")
        .filter_map(|n| n.parse().ok())
        .collect();
    let (ctx, chunk): (u64, u64) = (
        value("--ctx").parse().unwrap_or(0),
        value("--chunk").parse().unwrap_or(0),
    );
    // (the model's layers: COMPUTE_FIXTURE_LAYERS for a pipeline of more stages, else its
    // config.json's num_hidden_layers, else 2)
    let total: u64 = std::env::var("COMPUTE_FIXTURE_LAYERS")
        .ok()
        .and_then(|n| n.parse().ok())
        .or_else(|| config_layers(std::path::Path::new(&value("--model"))))
        .filter(|&n| n >= 2)
        .unwrap_or(2);
    let (first, last) = (layers.first() == Some(&0), layers.last() == Some(&total));
    // (a model's own, where its config.json says one: its tokenizer's tokens then pass through)
    let vocabulary =
        config_size(std::path::Path::new(&value("--model")), "vocab_size").unwrap_or(VOCAB.into());
    let hidden =
        config_size(std::path::Path::new(&value("--model")), "hidden_size").unwrap_or(HIDDEN);
    let letters =
        std::fs::read_to_string(std::path::Path::new(&value("--model")).join("fixture-letters"))
            .ok()
            .and_then(|t| {
                let mut n = t.split_whitespace().map(|n| n.parse::<u32>().ok());
                Some((n.next()??, n.next()??.max(1)))
            });
    // (the boundary's tensors' widths; the residual's holds a row's token in its first bytes)
    let widths: Vec<u64> = std::env::var("COMPUTE_FIXTURE_BOUNDARY")
        .ok()
        .map(|v| {
            v.split(',')
                .filter_map(|n| n.parse().ok())
                .collect::<Vec<u64>>()
        })
        .filter(|w| !w.is_empty() && w[0] >= 2 && w.iter().all(|&n| n > 0))
        .unwrap_or(vec![hidden, hidden]);
    let words: u64 = widths.iter().sum();
    // (the form the stage holds its weights in, as the engine describes it: the level of its
    // `--layout`, penguin where none; a saved pack's own, its glyd.json's)
    let layout = value("--layout");
    let level = match layout.as_str() {
        "i6" => "kestrel",
        "i5" => "linnet",
        "i4" => "wren",
        _ => "penguin",
    };
    let saved = std::fs::read(std::path::Path::new(&value("--model")).join("glyd.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .and_then(|m| m["level"].as_str().map(str::to_owned));
    let weights = json!({
        "level": saved.unwrap_or_else(|| level.into()),
        "layout": if layout.is_empty() { "own" } else { layout.as_str() },
        "fp8": if args.iter().any(|a| a == "--fp8-coded") { "coded" } else { "gpu" },
    });
    let tensors: Vec<Value> = widths
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let name = if i == 0 {
                "residual".to_owned()
            } else {
                format!("t{i}")
            };
            json!({"name": name, "shape": ["rows", w]})
        })
        .collect();
    let incarnation = format!("{:016x}", std::process::id());
    let (mut input, mut output) = (std::io::stdin().lock(), std::io::stdout().lock());
    let most: usize = value("--sessions").parse().unwrap_or(1);
    let (mut open, mut begun) = (Vec::<Seq>::new(), 0u64);
    // The named session's working state: its position, the tokens at its positions, the last
    // chunk's start when it can be rewound, and whether it was cancelled.
    let (mut position, mut cancelled) = (0u64, false);
    let (mut held, mut rewind) = (Vec::<u32>::new(), None::<u64>);
    while let Some((request, body)) = read(&mut input) {
        let id = &request["id"];
        // A call names its session; status without one reports the earliest open one.
        let at = match request["session"].as_str() {
            Some(handle) => match open.iter().position(|s| s.handle == handle) {
                Some(i) => Some(i),
                None => return,
            },
            None => (request["op"] == "status" && !open.is_empty()).then_some(0),
        };
        if let Some(s) = at.and_then(|i| open.get_mut(i)) {
            (position, cancelled, rewind) = (s.position, s.cancelled, s.rewind);
            held = std::mem::take(&mut s.held);
        }
        // A stage of a mixture whose experts the plan keeps in the computer's memory loads only
        // where it is told how many of them (#194).
        if request["op"] == "prepare"
            && let Some(experts) = config_experts(std::path::Path::new(&value("--model")))
        {
            let mine = layers.last().unwrap_or(&0) - layers.first().unwrap_or(&0);
            assert_eq!(value("--places"), (experts / 2).to_string());
            assert_eq!(value("--host-bytes"), ((mine * experts) << 20).to_string());
        }
        // A model directory with a file `fixture-dies-OP` ends this engine at that op with the
        // file's words on its standard error, as one that cannot run on this computer ends.
        if let Some(words) = request["op"].as_str().and_then(|op| {
            let model = std::path::PathBuf::from(value("--model"));
            std::fs::read_to_string(model.join(format!("fixture-dies-{op}"))).ok()
        }) {
            eprintln!("{words}");
            std::process::exit(9);
        }
        // A model directory with a file `fixture-prepare-ms` (a number) takes that long to
        // prepare, as the engine takes to load a release's layers; with `fixture/prepare-ms-N`,
        // the stage whose first layer is N does. (In a directory of its own, which is none of the
        // files a cluster approves: a test can add it to a saved one.)
        if request["op"] == "prepare" {
            let model = std::path::PathBuf::from(value("--model"));
            let own = format!("fixture/prepare-ms-{}", layers.first().unwrap_or(&0));
            let ms = ["fixture-prepare-ms", own.as_str()]
                .iter()
                .filter_map(|name| std::fs::read_to_string(model.join(name)).ok())
                .find_map(|t| t.trim().parse::<u64>().ok());
            std::thread::sleep(std::time::Duration::from_millis(ms.unwrap_or(0)));
        }
        // A model directory with a file `fixture-hang-up-N` (a number of milliseconds), where N
        // is this stage's first layer, ends this engine at its next session call as an engine
        // killed on a GPU ends: its pipes close at once, and the process lingers that long (the
        // driver giving back the card's memory) before it exits. Once: the file is removed.
        #[cfg(unix)]
        if !matches!(
            request["op"].as_str(),
            Some("describe" | "prepare" | "commit" | "tokenize")
        ) {
            let trigger = std::path::Path::new(&value("--model")).join(format!(
                "fixture-hang-up-{}",
                layers.first().copied().unwrap_or(0)
            ));
            if let Ok(ms) = std::fs::read_to_string(&trigger) {
                let _ = std::fs::remove_file(&trigger);
                if let Ok(null) = std::fs::File::options()
                    .read(true)
                    .write(true)
                    .open("/dev/null")
                {
                    let _ = rustix::stdio::dup2_stdin(&null);
                    let _ = rustix::stdio::dup2_stdout(&null);
                }
                std::thread::sleep(std::time::Duration::from_millis(
                    ms.trim().parse().unwrap_or(0),
                ));
                std::process::exit(9);
            }
        }
        // A model directory with a file `fixture-kernels` (their name) loads only where they are
        // on this computer, as the engine that has none in the program does; what the stage was
        // given of the environment is left beside them.
        let lacks = std::fs::read_to_string(
            std::path::Path::new(&value("--model")).join("fixture-kernels"),
        )
        .ok()
        .map(|name| kernels().join(name.trim()))
        .filter(|file| {
            let here = file.exists();
            if here {
                std::fs::write(file.with_extension("given"), given()).unwrap();
            }
            !here
        });
        // A model directory with a file `fixture-states-N` is one of a model with recurrent
        // states, which the stage whose first layer is N has: it goes back to a session's end or
        // its mark, and to nowhere else.
        let states = |layer: Option<u64>| {
            let of = |l: u64| {
                std::path::Path::new(&value("--model")).join(format!("fixture-states-{l}"))
            };
            layer.map_or(0..total, |l| l..l + 1).any(|l| of(l).exists())
        };
        let reply = match request["op"].as_str().unwrap_or("") {
            "describe" => json!({"protocol": "glyd-range/1", "build": {"version": "fixture"},
                "incarnation": incarnation, "pid": std::process::id(),
                "model": {"dir": value("--model"), "family": "Fixture", "layers": total,
                    "hidden": hidden, "vocab": vocabulary, "level": "fixture",
                    "weights": weights},
                "stage": {"layers": layers, "first": first, "last": last},
                "boundary": {"dtype": "bf16", "bytes_per_row": 2 * words, "tensors": tensors,
                    "tokens": false},
                "state": {"reset": "fixture", "marks": states(None)},
                "limits": {"sessions": most, "context_tokens": ctx, "chunk_tokens": chunk,
                    "max_head_bytes": 1 << 20, "max_body_bytes": 1 << 20},
                "ops": ["describe", "prepare", "commit", "begin_session", "run_chunk", "run_step",
                    "status", "end_session", "tokenize", "detokenize"],
                "files": files(std::path::Path::new(&value("--model")), &layers),
                "device": device(),
                "topology": {"gpus": [{"address": "0000:01:00.0", "vendor": "NVIDIA",
                    "link": {"generation": 4, "width": 16}, "numa_node": 0}], "pairs": [],
                    "numa_nodes": 1, "nics": [{"name": "fix0", "mbps": 25000, "rdma": true}]}}),
            "prepare" if let Some(file) = &lacks => {
                json!({"error": format!("the kernels {} are not on this computer", file.display())})
            }
            // A model directory with a file `fixture-prepare-error` is refused at prepare in its
            // words (as the engine refuses an allocation the GPU does not have).
            "prepare"
                if std::path::Path::new(&value("--model"))
                    .join("fixture-prepare-error")
                    .exists() =>
            {
                let words = std::fs::read_to_string(
                    std::path::Path::new(&value("--model")).join("fixture-prepare-error"),
                )
                .unwrap_or_default();
                json!({"error": words.trim_end()})
            }
            // Each session's room is a byte of keys and values and a byte of state.
            "prepare" => json!({"instance": "i-1", "weights_bytes": 1, "kv_bytes": most,
                "state_bytes": most, "scratch_bytes": 1, "engine_bytes": 2 + 2 * most,
                "peak_bytes": 2 + 2 * most,
                "device": {"name": "fixture", "free_bytes": 1u64 << 30, "total_bytes": 2u64 << 30}}),
            "commit" => json!({"committed": true, "ready": true}),
            "tokenize" => {
                // A chat's turns read as their contents, one after the other: an answer and
                // what follows it go on from the prompt it was to.
                let joined = request["messages"].as_array().map(|turns| {
                    turns
                        .iter()
                        .filter_map(|t| t["content"].as_str())
                        .collect::<String>()
                });
                let text = joined
                    .as_deref()
                    .unwrap_or(request["text"].as_str().unwrap_or(""));
                let ids: Vec<u32> = if text.contains("HANG") {
                    vec![1, HANG]
                } else if text.contains("SLOW") {
                    vec![1, SLOW]
                } else if text.contains("LONG") {
                    // (two of SLOW's: no prompt's own bytes make it)
                    vec![1, SLOW, SLOW]
                } else if text.contains("REPEAT") {
                    [1, REPEAT]
                        .into_iter()
                        .chain(text.bytes().map(|b| u32::from(b) % 60 + 2))
                        .collect()
                } else {
                    std::iter::once(1)
                        .chain(text.bytes().map(|b| u32::from(b) % 60 + 2))
                        .collect()
                };
                json!({"ids": ids})
            }
            "detokenize" => {
                let ids = request["ids"].as_array().cloned().unwrap_or_default();
                let text: String = ids.iter().filter_map(|id| id.as_u64()).map(shown).collect();
                json!({"text": text})
            }
            // An open session goes on under a new handle after its first `keep` tokens. A model
            // directory with a file `fixture-forgets-N`, where N is this stage's first layer, is
            // one of a model that goes on at a session's end alone; with `fixture-mistakes-N`
            // the last token it keeps is another than it was.
            "begin_session" if !request["from"].is_null() => {
                let from = &request["from"];
                let named = from["session"].as_str();
                let keep = from["keep"].as_u64().unwrap_or(0);
                let Some(seq) = open.iter_mut().find(|s| Some(s.handle.as_str()) == named) else {
                    return;
                };
                if keep == 0 || keep > seq.position || seq.cancelled {
                    return;
                }
                let says = |what: &str| {
                    let layer = layers.first().copied().unwrap_or(0);
                    std::path::Path::new(&value("--model"))
                        .join(format!("fixture-{what}-{layer}"))
                        .exists()
                };
                let inside = keep < seq.position;
                let keep = match inside && says("forgets") {
                    true => 0,
                    false => keep,
                };
                let keep = match inside && states(Some(layers.first().copied().unwrap_or(0))) {
                    true if seq.mark.len() as u64 <= keep => {
                        seq.held = seq.mark.clone();
                        seq.mark.len() as u64
                    }
                    true => 0,
                    false => keep,
                };
                begun += 1;
                seq.handle = format!("s-{begun}");
                seq.held.truncate(keep as usize);
                if seq.mark.len() as u64 > keep {
                    seq.mark.clear();
                }
                if says("mistakes")
                    && let Some(token) = seq.held.last_mut()
                {
                    *token = *token % 50 + 3;
                }
                (seq.position, seq.rewind) = (keep, None);
                json!({"session": seq.handle, "context_tokens": ctx, "tokens": keep,
                    "kv_bytes": 1, "state_bytes": 1})
            }
            "begin_session" => {
                if open.len() >= most {
                    return;
                }
                begun += 1;
                let handle = format!("s-{begun}");
                open.push(Seq {
                    handle: handle.clone(),
                    position: 0,
                    held: Vec::new(),
                    rewind: None,
                    cancelled: false,
                    mark: Vec::new(),
                });
                json!({"session": handle, "context_tokens": ctx, "tokens": 0,
                    "kv_bytes": 1, "state_bytes": 1})
            }
            "run_chunk" => {
                gate(
                    request["phase"].as_str(),
                    request["position_start"].as_u64(),
                );
                pass(match request["phase"] == "decode" {
                    true => "COMPUTE_FIXTURE_PASS",
                    false => "COMPUTE_FIXTURE_CHUNK",
                });
                // A chunk continues the session, or keeps `keep_previous` rows of a multi-row
                // decode chunk and starts after them.
                let start = request["position_start"].as_u64().unwrap_or(0);
                let keep = request["keep_previous"].as_u64();
                match (rewind, keep) {
                    (_, None) if start == position => {}
                    (Some(from), Some(keep)) if start == from + keep && start < position => {
                        held.truncate(start as usize);
                    }
                    _ => return,
                }
                let rows = if first {
                    let tokens = request["tokens"].as_array().cloned().unwrap_or_default();
                    held.extend(tokens.iter().filter_map(|t| t.as_u64()).map(|t| t as u32));
                    // (none of these words where the tokens are a real tokenizer's)
                    let word =
                        |t: &&Value, w: u32| letters.is_none() && t.as_u64() == Some(u64::from(w));
                    if tokens.iter().any(|t| word(&t, HANG)) {
                        loop {
                            std::thread::sleep(std::time::Duration::from_secs(60));
                        }
                    }
                    match tokens.iter().filter(|t| word(t, SLOW)).count() {
                        0 => {}
                        1 => std::thread::sleep(std::time::Duration::from_millis(6500)),
                        _ => std::thread::sleep(std::time::Duration::from_secs(10)),
                    }
                    tokens.len() as u64
                } else {
                    request["rows"].as_u64().unwrap_or(0)
                };
                if !first && body.len() as u64 != rows * 2 * words {
                    return;
                }
                // Each row's token rides in the first bytes of its residual row.
                let row = |i: u64| (i * 2 * widths[0]) as usize;
                if !first {
                    held.extend(
                        (0..rows).map(|i| {
                            u32::from_le_bytes(body[row(i)..row(i) + 4].try_into().unwrap())
                        }),
                    );
                }
                position = start + rows;
                if request["mark"] == true {
                    if request["phase"] != "prefill" {
                        return;
                    }
                    if let Some(seq) = at.and_then(|i| open.get_mut(i)) {
                        seq.mark.clone_from(&held);
                    }
                }
                // As the engine: a multi-row decode chunk is a `verify` chunk, the only kind a
                // later chunk may rewind.
                let verify = request["verify"] == true;
                if verify != (request["phase"] == "decode" && rows > 1) {
                    return;
                }
                rewind = verify.then_some(start);
                if !last {
                    let mut bytes = vec![0; (rows * 2 * words) as usize];
                    for i in 0..rows {
                        let token = held[(start + i) as usize];
                        bytes[row(i)..row(i) + 4].copy_from_slice(&token.to_le_bytes());
                    }
                    save(&mut open, at, (position, &mut held, rewind, cancelled));
                    let reply = json!({"rows": rows, "position_end": position,
                        "body": {"what": "boundary", "rows": rows, "bytes": bytes.len()}});
                    if write(&mut output, reply, id, &bytes).is_none() {
                        return;
                    }
                    continue;
                }
                if request["head"] == true {
                    let next = |end: u64| made(&held[..end as usize], letters);
                    let mut reply = json!({"rows": rows, "position_end": position, "token": next(position), "logit": 0.5});
                    if let Some(k) = request["head_rows"].as_u64() {
                        let tokens: Vec<u32> = (position - k + 1..=position).map(next).collect();
                        reply["tokens"] = json!(tokens);
                    }
                    reply
                } else {
                    json!({"rows": rows, "position_end": position})
                }
            }
            // The next token of several sessions, a row each, as the engine runs them together.
            "run_step" => {
                let entries = request["rows"].as_array().cloned().unwrap_or_default();
                let row = 2 * words as usize;
                if entries.is_empty()
                    || entries.len() > most
                    || !first && body.len() != entries.len() * row
                {
                    return;
                }
                for entry in &entries {
                    gate(Some("decode"), entry["position_start"].as_u64());
                }
                pass("COMPUTE_FIXTURE_PASS");
                let (mut heads, mut handed) = (Vec::new(), Vec::new());
                for (i, entry) in entries.iter().enumerate() {
                    let named = entry["session"].as_str();
                    let Some(seq) = open.iter_mut().find(|s| Some(s.handle.as_str()) == named)
                    else {
                        return;
                    };
                    if entry["position_start"].as_u64() != Some(seq.position) {
                        return;
                    }
                    let token = if first {
                        entry["token"].as_u64().unwrap_or(0) as u32
                    } else {
                        u32::from_le_bytes(body[i * row..i * row + 4].try_into().unwrap())
                    };
                    seq.held.push(token);
                    (seq.position, seq.rewind) = (seq.position + 1, None);
                    let mut head = json!({"ok": true, "position_end": seq.position});
                    if last {
                        head["token"] = json!(made(&seq.held, letters));
                        head["logit"] = json!(0.5);
                    } else {
                        let at = handed.len();
                        handed.resize(at + row, 0);
                        handed[at..at + 4].copy_from_slice(&token.to_le_bytes());
                    }
                    heads.push(head);
                }
                let mut reply = json!({"rows": heads, "passes": 1});
                if !last {
                    reply["body"] =
                        json!({"what": "boundary", "rows": entries.len(), "bytes": handed.len()});
                }
                if write(&mut output, reply, id, &handed).is_none() {
                    return;
                }
                continue;
            }
            "status" => {
                let named = at.map(|i| open[i].handle.clone());
                json!({"state": "idle", "incarnation": incarnation, "instance": "i-1",
                    "session": named, "session_cancelled": named.is_some() && cancelled,
                    "tokens": if named.is_some() { position } else { 0 }, "running": null,
                    "sessions": open.iter().map(|s| json!({"session": s.handle,
                        "tokens": s.position, "cancelled": s.cancelled})).collect::<Vec<_>>()})
            }
            "cancel" => {
                cancelled = true;
                json!({"state": "cancelling", "incarnation": incarnation, "instance": "i-1",
                    "session": request["session"], "session_cancelled": true, "tokens": position,
                    "running": null})
            }
            "end_session" => {
                let reply = json!({"ended": true, "tokens": position, "cancelled": cancelled});
                open.retain(|s| Some(s.handle.as_str()) != request["session"].as_str());
                reply
            }
            _ => return,
        };
        save(
            &mut open,
            at.filter(|_| request["op"] != "end_session"),
            (position, &mut held, rewind, cancelled),
        );
        if write(&mut output, reply, id, &[]).is_none() {
            return;
        }
    }
}
