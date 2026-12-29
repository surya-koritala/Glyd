//! `glyd render --engine URL[,URL...]`: the server of `glyd serve` with its engines in other processes (src/server/render.rs). It reads the model's small files
//! (tokenizer, chat template, generation settings) and no weights, and asks nothing of a GPU's driver.

use super::*;
use crate::server::render::{self, Engines};

/// The files of a model a front reads it by: the folder that holds its tokenizer.
fn with_tokenizer(dir: PathBuf) -> Option<PathBuf> {
    // (a hummingbird pack keeps the release's small files in a folder of its own)
    let inner = dir.join("model");
    [dir, inner].into_iter().find(|d| d.join("tokenizer.json").exists() || d.join("tiktoken.model").exists())
}

/// The folder of the small files of `model`, a folder or a Hub repo at `revision`: on this computer, else downloaded without its weights.
fn small_files(model: &str, revision: Option<&str>, ui: &RefCell<Ui>) -> Done<PathBuf> {
    let none = |what: String| Refusal::new(what, "Name the engine's model, a folder or its name on the Hub: glyd render MODEL --engine URL");
    // (a commit that is asked for is that one's files, not those of another that is here)
    let here = Source::find(model).ok().filter(|s| revision.is_none() || s.revision.as_deref() == revision);
    if let Some(d) = here.and_then(|s| with_tokenizer(s.dir)) {
        return Ok(d);
    }
    if Path::new(model).is_dir() || !store::looks_like_repo(model) {
        return Err(none(format!("{model}: no folder with a tokenizer, and no name on the Hub")));
    }
    if crate::net::offline().is_some() {
        let (what, fix) = hub::offline_refusal(model);
        return Err(Refusal::new(what, fix));
    }
    let hub = Hub::from_env();
    let said = |e: hub::HubError, remote: Option<&hub::Remote>| match e {
        hub::HubError::Denied(_) => store::refused(&hub, model, remote),
        e => none(format!("{model}: {e}")),
    };
    let remote = hub.list(model, revision.unwrap_or("main")).map_err(|e| said(e, None))?;
    let mut small = hub::wanted(&remote);
    small.retain(|e| !e.path.ends_with(".safetensors") && !e.path.starts_with("draft/"));
    ui.borrow_mut().line(&format!("Reading the tokenizer and the chat template of {model} from the Hub: no weights."));
    let dir = hub.fetch(&remote, &small, &|_, _| {}).map_err(|e| said(e, Some(&remote)))?;
    with_tokenizer(dir).ok_or_else(|| none(format!("{model}: its files on the Hub have no tokenizer")))
}

pub fn render(a: &Args) -> i32 {
    let ui = RefCell::new(Ui::new());
    match open(a, &ui) {
        Ok(()) => 0,
        Err(r) => fail(&ui, &r),
    }
}

fn open(a: &Args, ui: &RefCell<Ui>) -> Done<()> {
    let list = a.flag("engine").filter(|l| !l.is_empty()).ok_or_else(|| {
        Refusal::new("glyd render needs the engines it renders for", "glyd render --engine http://HOST:PORT (a glyd serve MODEL started with --engine-api)")
    })?;
    // (what `serve` checks before it loads a model, in its order)
    server::set_token_ids(a.has("return-tokens-as-token-ids"));
    server::logs::set(logs_of(a)?);
    server::set_max_logprobs(max_logprobs_of(a)?);
    access_check(a)?;
    tls_check(a)?;
    template_check(a)?;
    let operator = operator_of(a)?;
    let context = crate::runtime::context::Context::current();
    let bounds = admission_of(a)?;
    // (the turns among the keys are the scheduler's, and the engines are asked with one key)
    if bounds.keys.as_ref().is_some_and(|p| p.other.weight != 1 || p.keys.iter().any(|(_, r)| r.weight != 1)) {
        return Err(Refusal::new(
            "--key-policy: glyd render does not share its engines' turns by a key's weight",
            "Leave out each weight; a key's priority, requests_per_minute and tokens_per_minute hold here",
        ));
    }
    let _ = context.admission.set(bounds);
    context.metrics_open.store(a.has("metrics-no-auth"), Ordering::Relaxed);
    context.responses.set_bounds(responses_of(a)?);
    crate::dynamic::set_media_off(" (glyd render sends its engines token ids alone: images, audio and video are not passed on yet)".to_string());

    let engines = Engines::of(list, std::env::var(render::KEY).ok().filter(|k| !k.is_empty()))?;
    let clear = engines.in_the_clear().join(", ");
    if !clear.is_empty() {
        ui.borrow_mut().note(&format!(
            "the requests' token ids{} go to {clear} in plain HTTP, not encrypted: serve the engines with TLS (--tls-cert, --tls-key) or use a private network.",
            if std::env::var_os(render::KEY).is_some() { " and the engines' key" } else { "" }
        ));
    }
    ui.borrow_mut().line("Asking the engines what they serve.");
    let started = crate::monitor::clock();
    let (repo, vocab) = engines.meet()?;
    // (the model named here, else the one the engine says it serves)
    let (model, revision) = match (a.pos.get(1), repo) {
        (Some(m), _) => (level(m, false)?.0.to_string(), None),
        (None, Some((r, rev))) if store::looks_like_repo(&r) => (r, rev.filter(|r| r.len() == 40 && r.bytes().all(|b| b.is_ascii_hexdigit()))),
        _ => {
            return Err(Refusal::new(
                "the engine does not say which model of the Hub it serves",
                "Name it, a folder or its name on the Hub: glyd render MODEL --engine URL",
            ))
        }
    };
    let dir = small_files(&model, revision.as_deref(), ui)?;
    let tok = Tok::load(&dir).map_err(cannot)?;
    let chat = Chat::serving(&dir, own_template(dynamic_family(&dir.to_string_lossy())), template_file(a)).map_err(cannot)?;
    let mut defaults = sampler::generation_defaults(&dir);
    sampling_defaults(a, &mut defaults)?;
    let front = engines.settle(vocab, tok.digest(vocab).map_err(|e| Refusal::new(e, ""))?, tok.ends(chat.as_ref()))?;

    let mut names = match a.flag("served-model-name").map(server::served_names) {
        None => vec![a.pos.get(1).cloned().unwrap_or(model)],
        Some(Ok(names)) => names,
        Some(Err(why)) => return Err(Refusal::new(format!("--served-model-name: {why}"), "Give one name, or several with commas between")),
    };
    let name = names.remove(0);
    let _ = context.served_aliases.set(names);
    let (window, (count, concurrency)) = (front.window(), front.engines());
    let _ = context.render.set(front);
    let text = |t: &str| Value::from(t);
    let _ = context.info.set(server::Info {
        about: vec![
            ("model", crate::tools::obj(vec![("id", text(&name))])),
            ("device", crate::tools::obj(vec![("kind", text("render")), ("name", text(&format!("{count} engine{}", if count == 1 { "" } else { "s" })))])),
        ],
        gpu: None,
        held: None,
        concurrency,
        window,
        refused: &[],
        started,
    });
    let shared = Arc::new(server::Shared { vocab, tok, chat, name: name.clone(), defaults, window, operator, refused: &[], rt: context });
    server::describe(&shared);
    let (tx, rx) = mpsc::channel();
    let at = listen_after(a, &name, window, tx.clone(), None)?;
    access_notes(ui, a);
    ui.borrow_mut().line(&format!("Rendering for {count} engine{}, up to {window} tokens of context.", if count == 1 { "" } else { "s" }));
    ui.borrow_mut().line(&served_line(&name, &at.to_string(), None));
    render::work(shared, &rx, &tx);
    Ok(())
}
