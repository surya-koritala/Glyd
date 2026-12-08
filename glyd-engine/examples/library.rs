//! The engine from Rust (`glyd_engine::library`): a load stopped midway (the GPU's memory back where it was), a model opened, a reply of 16 tokens told
//! token by token, a second reply stopped from its callback, tokens and text, the model closed (the GPU's memory back where it was before it). It exits
//! 0 where all of it held; glyd-engine-c/examples/generate.c does the same through the C library.
//!
//!     cargo run --release -p glyd-engine --example library -- MODEL [LEVEL]

use glyd_engine::library::{gpu_bytes, ChatMessage, ErrorKind, Event, Finish, GenerateOptions, LoadProgress, LoadStage, Model, OpenOptions, Prompt};
use std::io::Write;

fn main() {
    if let Err(e) = run() {
        eprintln!("library: {e}");
        std::process::exit(1);
    }
}

fn told(p: &LoadProgress) {
    eprintln!("  load: {} ({} of {}): {} of {} bytes", p.stage.name(), p.stage.index(), LoadStage::COUNT, p.bytes_done, p.bytes_total);
}

/// A reply's tokens printed as they come; the callback says stop after `stop_after` of them (0: never). The tokens told.
fn reply(m: &Model, prompt: Prompt<'_>, o: &GenerateOptions, stop_after: usize) -> Result<(glyd_engine::library::Generation, usize), String> {
    let mut tokens = 0;
    let g = m
        .generate(prompt, o, |e| match e {
            Event::Prompt { .. } => true,
            Event::Token { text, .. } => {
                tokens += 1;
                print!("{text}");
                let _ = std::io::stdout().flush();
                stop_after == 0 || tokens < stop_after
            }
        })
        .map_err(|e| e.to_string())?;
    println!();
    Ok((g, tokens))
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let model = args.next().ok_or("usage: library MODEL [LEVEL]")?;
    let options = OpenOptions { level: args.next(), ..OpenOptions::default() };
    println!("glyd engine {}", glyd_engine::library::version());

    // A load stopped once half of the weights are on the GPU: cancelled, and the GPU's memory as it was.
    let before = gpu_bytes();
    let stopped = Model::open(&model, &options, |p| {
        told(p);
        !(p.stage == LoadStage::Weights && p.bytes_total > 0 && p.bytes_done * 2 >= p.bytes_total)
    });
    match stopped {
        Err(e) if e.kind == ErrorKind::Cancelled => {}
        Err(e) => return Err(format!("the load stopped midway failed otherwise: {e}")),
        Ok(_) => return Err("the load stopped midway was not stopped".into()),
    }
    println!("load stopped midway: GPU memory {before} bytes before, {} after", gpu_bytes());
    if gpu_bytes() != before {
        return Err("the stopped load left GPU memory held".into());
    }

    let m = Model::open(&model, &options, |p| {
        told(p);
        true
    })
    .map_err(|e| e.to_string())?;
    let opened = gpu_bytes();
    println!("opened: {} tokens of context, {opened} bytes of GPU memory", m.context());

    // A reply of 16 tokens, told token by token.
    let o = GenerateOptions { max_tokens: 16, temperature: Some(0.0), thinking: Some(false), ..GenerateOptions::default() };
    let turns = [ChatMessage { role: "user", content: "Write one sentence about the sea." }];
    let (g, tokens) = reply(&m, Prompt::Chat(&turns), &o, 0)?;
    println!("reply: {:?}, {} prompt tokens, {tokens} tokens told", g.finish, g.prompt_tokens);
    if tokens != g.completion_tokens || (g.finish == Finish::Length && tokens != 16) {
        return Err("the reply's tokens are not the ones told".into());
    }

    // A second reply, stopped from its callback at its fourth token: the GPU's memory as it was before it.
    let replied = gpu_bytes();
    let (g, _) = reply(&m, Prompt::Text("Once upon a time"), &GenerateOptions { max_tokens: 64, ..o }, 4)?;
    println!("stopped reply: {:?}, {} tokens", g.finish, g.completion_tokens);
    if g.finish != Finish::Cancelled || g.completion_tokens != 4 {
        return Err("the reply was not stopped at its fourth token".into());
    }
    println!("GPU memory before the stopped reply {replied} bytes, after {}", gpu_bytes());
    if gpu_bytes() != replied {
        return Err("the stopped reply left GPU memory held".into());
    }

    // Tokens and text.
    let sample = "The sea is wide.";
    let ids = m.tokenize(sample, false).map_err(|e| e.to_string())?;
    let back = m.detokenize(&ids, true).map_err(|e| e.to_string())?;
    println!("{} tokens, back to {back:?}", ids.len());
    if !back.contains(sample) {
        return Err("the text did not come back".into());
    }

    drop(m);
    println!("closed: GPU memory {} bytes ({before} before the open)", gpu_bytes());
    if gpu_bytes() != before {
        return Err("the closed model left GPU memory held".into());
    }
    println!("ok");
    Ok(())
}
