# The engine as a library: the Rust API and the C library

A program can run models inside its own process: open a model, generate from a text or a conversation with a callback for each token, turn text
into token ids and back, and close it. The Rust API is the module `glyd_engine::library`; the C library over it is `glyd-engine-c`, with the header
[`include/glyd_engine.h`](../include/glyd_engine.h). Both load a model as `glyd serve MODEL --users 1` does (its level named or chosen for the machine, downloaded and
packed where it must be, planned for the GPU) and make its replies with the scheduler `glyd serve` runs.

Two programs do every step below and exit 0 where it all held: [`glyd-engine/examples/library.rs`](../glyd-engine/examples/library.rs) (Rust) and
[`glyd-engine-c/examples/generate.c`](../glyd-engine-c/examples/generate.c) (C).

## Building

The engine needs an NVIDIA GPU of the Turing generation (compute capability 7.5) or newer at run time, and its CUDA kernels are compiled into it when it is built: build on
a computer with the CUDA toolkit (`nvcc` on `PATH`, or `NVCC` or `CUDA_HOME` set). Without one the build succeeds and says
`built without its CUDA kernels`, and such a library refuses to load a model. `GLYD_ENGINE_ARCHS=89` builds for one architecture (here an
RTX 40 series card) instead of all of them, which is faster. Nothing of CUDA is linked: the driver is loaded when a model is opened.

The C library, from the repository's root:

```sh
cargo build --release -p glyd-engine-c --no-default-features
```

`--no-default-features` is the engine's release build (without its development checks and tuning variables). The library is in `target/release/`:
`libglydengine.so` (Linux), `glydengine.dll` with `glydengine.dll.lib` (Windows), `libglydengine.dylib` (macOS, which has no CUDA: it builds, and
opens no model), and the static `libglydengine.a` (`glydengine.lib` on Windows).

From Rust, depend on the engine and use `glyd_engine::library`:

```toml
[dependencies]
glyd-engine = { git = "https://github.com/surya-koritala/Glyd", default-features = false }
```

```sh
cargo run --release -p glyd-engine --example library -- MODEL [LEVEL]
```

## Linking

```sh
cc -std=c99 -I include app.c -L target/release -lglydengine -o app
LD_LIBRARY_PATH=target/release ./app
```

Ship the shared library beside the program (or set an rpath: `-Wl,-rpath,'$ORIGIN'`). To link the static library instead, add the system
libraries Rust's standard library needs; `cargo rustc --release -p glyd-engine-c --no-default-features --crate-type staticlib -- --print
native-static-libs` prints them (on Linux, `-lgcc_s -lutil -lrt -lpthread -lm -ldl -lc`).

## The API

| Rust (`glyd_engine::library`) | C (`glyd_engine.h`) | |
|---|---|---|
| `version()`, `ABI_VERSION` | `glyd_engine_version()`, `glyd_engine_abi_version()`, `GLYD_ENGINE_ABI_VERSION` | the engine's version; the C interface's number |
| `Model::open(model, &OpenOptions, on_progress)` | `glyd_engine_open(model, &options, on_load, user, &out)` | open a model, told the load's stages; the callback can stop it |
| `drop(model)` | `glyd_engine_close(model)` | close it: its thread ends and its GPU memory is freed before this returns |
| `model.generate(Prompt::Text(..), &GenerateOptions, on_event)` | `glyd_engine_generate(model, prompt, &options, on_event, user, &out)` | a reply to a text, continued as it is |
| `model.generate(Prompt::Chat(..), ..)` | `glyd_engine_chat(model, messages, count, ..)` | a reply to a conversation, through the model's chat template |
| `model.generate(Prompt::Tokens(..), ..)` | | a reply to token ids |
| `model.tokenize(text, add_special)` | `glyd_engine_tokenize(..)` | text to token ids |
| `model.detokenize(ids, skip_special)` | `glyd_engine_detokenize(..)` | token ids to text |
| `model.context()` | `glyd_engine_context(model)` | the tokens a prompt and its reply may take together |
| `gpu_bytes()` | `glyd_engine_gpu_bytes()` | the GPU memory the engine's buffers hold now |
| `Error { kind, message }` | the status returned, `glyd_engine_last_error()` | why a call failed |

`model` is a directory in the Hugging Face layout, a Hub name `ORG/NAME`, a short name `glyd names` lists, or a GGUF file, as `glyd run` and `glyd serve` take it;
a level is given after a colon (`ORG/NAME:wren`) or in the options. The open options are the level, the context in tokens and the GPU (by the
driver's number); left out, each is what `glyd serve MODEL --users 1` does. A level whose plan needs a step that `glyd run` would ask about (a shorter context,
experts in the computer's memory) is refused, as `glyd serve` refuses it, unless `GLYD_DEGRADE=yes` is set.

The generation options are the most tokens (2,048 by default), the temperature, top-p, top-k, min-p, the seed and, for a conversation, the chat
template's thinking switch. Left out (in C: negative, or a seed of 0), each is the model's own default from its `generation_config.json`. In C,
start from `glyd_engine_generate_options_default()` and `glyd_engine_open_options_default()`: a zeroed struct is not the defaults.

### Callbacks

The load callback is told each stage, its name and its bytes done of the total, as the stage begins and at each hundredth of it:

| stage | name | bytes |
|---|---|---|
| 1 | `files` | a download's or a packing's, where the model's files are not here yet |
| 2 | `weights` | the GPU memory allocated, of what the plan holds (the weights and the cache) |
| 3 | `ready` | what the load took on the GPU |

Returning false (0 in C) stops the load: its next allocation fails, everything it had allocated is freed as the load unwinds, and the open returns
`ErrorKind::Cancelled` (`GLYD_ENGINE_CANCELLED`). A stop asked for while a model downloads or packs takes effect when that step ends.

The generation callback is told how far the prompt has been read (as it is read, before the first token; tokens the model's cache held count as
read at once), then each token with the text it completes. A token that ends inside a character has an empty text, and the character comes with
the token that completes it, so the reply's text is the tokens' texts in order. Returning false stops the reply at the model's next step;
`generate` then returns normally with the finish `Cancelled` (`GLYD_ENGINE_FINISH_CANCELLED`) once the model has let the reply go.

## Threads

A `Model` is `Send` and `Sync`. Its methods may be called from several threads at once (in C, every function that takes a
`const glyd_engine_model *`): the model makes one reply at a time, on a thread of its own, and replies asked for together wait their turn.
`glyd_engine_close` must not run beside another call on the same model. Every callback runs on the thread that called the function it was given to,
before that function returns; a C callback must return (no `longjmp` out of it, no C++ exception through it). Several models may be open in one
process.

## Errors

A Rust call returns `Result<_, library::Error>`: its `kind` (`Cancelled`, `InvalidArgument`, `Failed`) and its `message` in words. A C call returns a
status, and `glyd_engine_last_error()` says why in words on the thread that made the call, until that thread's next call:

| status | |
|---|---|
| `GLYD_ENGINE_OK` | done |
| `GLYD_ENGINE_ERROR` | the engine could not do it (a model it does not run, no GPU, the GPU's memory ...) |
| `GLYD_ENGINE_CANCELLED` | the load callback stopped the open |
| `GLYD_ENGINE_INVALID_ARGUMENT` | a NULL that may not be, a string that is not UTF-8, a value the call does not take |
| `GLYD_ENGINE_TOO_SMALL` | the buffer holds less than the call has: the size it needs is written, nothing else (ask with a capacity of 0 first) |
| `GLYD_ENGINE_PANIC` | a bug in the library, caught at the boundary: close the model |

No panic crosses into the caller. Strings given to the library are UTF-8 and NUL-terminated (the text of `glyd_engine_tokenize` has its length
beside it instead); strings the library gives are UTF-8 and NUL-terminated, and its own: the version for as long as the library is loaded, the last
error until the thread's next call, an event's text for the length of the callback (its length is beside it).

## Versions

`glyd_engine_abi_version()` is the number of the library's interface, and `GLYD_ENGINE_ABI_VERSION` the header's: a program compares them before
anything else. The number changes with any change to the header that a program built against an earlier one could not use. A test
(`library::tests::the_header_is_the_c_interface`) holds the header to the library: every function it exports, every struct with its fields in order,
every callback and every constant, with their types.
