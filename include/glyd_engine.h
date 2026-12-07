/*
 * Glyd engine C API: open a model, generate with a callback for each token, tokenize, close.
 *
 * The library is glyd-engine-c (libglydengine.so, libglydengine.dylib, glydengine.dll, and libglydengine.a): docs/embedding.md says how to
 * build and link it. Its functions are the Rust API's, glyd_engine::embed, and this header is held to them by a test.
 *
 * Strings: every string given to the library is UTF-8, NUL-terminated unless a length is given beside it. Every string the library gives is
 * UTF-8 and NUL-terminated, and is the library's own: glyd_engine_version()'s for as long as the library is loaded, glyd_engine_last_error()'s
 * until the thread's next call, an event's or a progress's for the length of the callback.
 *
 * Errors: a function that can fail returns a glyd_engine status (GLYD_ENGINE_OK, or why not), and glyd_engine_last_error() then says why in
 * words (on the thread that called it). No panic crosses into the caller: one is caught and returned as GLYD_ENGINE_PANIC.
 *
 * Threads: a model may be used from several threads at once by the functions that take a `const glyd_engine_model *` (generations asked for
 * together wait their turn: the model makes one at a time). glyd_engine_close must not run beside another call on the same model. Every callback
 * is called on the thread that called the function it was given to, before that function returns. A callback returns nonzero to go on and 0
 * to stop; it must return (no longjmp out of it, no C++ exception through it).
 *
 * Versions: a program compares glyd_engine_abi_version() with GLYD_ENGINE_ABI_VERSION before anything else; the number changes with any change
 * to this header that a program built against an earlier one could not use.
 *
 * License: Apache-2.0 (see LICENSE).
 */

#ifndef GLYD_ENGINE_H
#define GLYD_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GLYD_ENGINE_ABI_VERSION 1

/* Statuses. */
#define GLYD_ENGINE_OK 0
/* The engine could not do it: glyd_engine_last_error() says why (a model it does not run, no GPU, the GPU's memory ...). */
#define GLYD_ENGINE_ERROR 1
/* A load callback returned 0: the open stopped, and what it had allocated is freed. */
#define GLYD_ENGINE_CANCELLED 2
/* A pointer that may not be NULL was, a string was not UTF-8, or a value is not one the call takes (an empty prompt, a temperature below 0). */
#define GLYD_ENGINE_INVALID_ARGUMENT 3
/* The buffer given holds less than the call has: what it needs is written to the count or length given, and nothing else is written. */
#define GLYD_ENGINE_TOO_SMALL 4
/* A bug in the library, caught: close the model. */
#define GLYD_ENGINE_PANIC 5

/* A load's stages, in order (glyd_engine_load_progress.stage). */
#define GLYD_ENGINE_STAGES 3
/* The model's files found, downloaded or packed where they must be (bytes: a download's or a packing's). */
#define GLYD_ENGINE_STAGE_FILES 1
/* The weights, the cache and the working memory on the GPU (bytes: what is allocated, of what the plan holds). */
#define GLYD_ENGINE_STAGE_WEIGHTS 2
/* Loaded (bytes: what the load took on the GPU). */
#define GLYD_ENGINE_STAGE_READY 3

/* What an event of a generation is (glyd_engine_event.kind). */
#define GLYD_ENGINE_EVENT_PROMPT 1
#define GLYD_ENGINE_EVENT_TOKEN 2

/* How a generation ended (glyd_engine_generation.finish). */
#define GLYD_ENGINE_FINISH_STOP 1
#define GLYD_ENGINE_FINISH_LENGTH 2
#define GLYD_ENGINE_FINISH_CANCELLED 3

/* A model open. Opaque: made by glyd_engine_open, freed by glyd_engine_close. */
typedef struct glyd_engine_model glyd_engine_model;

/* What a model is opened with: glyd_engine_open_options_default() is what `glyd serve MODEL --users 1` does. */
typedef struct glyd_engine_open_options {
    /* The level ("penguin", "wren", ...: `glyd levels` lists them); NULL: the level glyd serve chooses for this machine. */
    const char *level;
    /* The tokens of context; 0: the plan's. */
    uint32_t context;
    /* The GPU, by the driver's number for it; negative: the one glyd serve chooses (the most free memory). */
    int32_t device;
} glyd_engine_open_options;

/* What a generation is asked to be: start from glyd_engine_generate_options_default(). A negative value is the model's own default
 * (its generation_config.json); a zeroed struct is not the defaults. */
typedef struct glyd_engine_generate_options {
    /* The most tokens the reply may be (1 or more; never more than the context has room for after the prompt). Default 2048. */
    uint32_t max_tokens;
    /* 0: greedy. */
    float temperature;
    /* Above 0, at most 1. */
    float top_p;
    /* 0: every token. */
    int32_t top_k;
    float min_p;
    /* glyd_engine_chat only: the chat template's thinking (enable_thinking), 0 off, 1 on; negative: as the template does by default. */
    int32_t thinking;
    /* The sampler's seed; 0: a fresh one each generation. */
    uint64_t seed;
} glyd_engine_generate_options;

/* What a load callback is told: the stage (1 to stages), its name ("files", "weights", "ready"), and its bytes done of bytes_total (0: not
 * known). Told as a stage begins and at each hundredth of it. */
typedef struct glyd_engine_load_progress {
    uint32_t stage;
    uint32_t stages;
    const char *stage_name;
    uint64_t bytes_done;
    uint64_t bytes_total;
} glyd_engine_load_progress;

/* What a generation's callback is told. GLYD_ENGINE_EVENT_PROMPT: prompt_done of prompt_total tokens are read (told as the prompt is read,
 * before the first token; tokens the model's cache held count as read at once). GLYD_ENGINE_EVENT_TOKEN: a token of the reply and the text it
 * completes, text_len bytes with a NUL after them; empty where the token ends inside a character (the character comes with the token that ends
 * it) or is a special token. The reply's text is the tokens' texts in order. */
typedef struct glyd_engine_event {
    uint32_t kind;
    uint32_t token;
    const char *text;
    size_t text_len;
    uint64_t prompt_done;
    uint64_t prompt_total;
} glyd_engine_event;

/* A turn of a conversation: its role ("system", "user", "assistant") and its text. */
typedef struct glyd_engine_message {
    const char *role;
    const char *content;
} glyd_engine_message;

/* How a generation ended, and its tokens: the prompt's, and the reply's the callback was told. */
typedef struct glyd_engine_generation {
    uint32_t finish;
    uint32_t prompt_tokens;
    uint32_t completion_tokens;
} glyd_engine_generation;

/* Called as a load goes on; nonzero: go on, 0: stop the load. */
typedef int (*glyd_engine_load_callback)(const glyd_engine_load_progress *progress, void *user);

/* Called for each event of a generation; nonzero: go on, 0: stop the reply (it ends at the model's next step, as GLYD_ENGINE_FINISH_CANCELLED). */
typedef int (*glyd_engine_event_callback)(const glyd_engine_event *event, void *user);

/* The engine's version ("0.37.0"). */
const char *glyd_engine_version(void);

/* GLYD_ENGINE_ABI_VERSION of the library loaded. */
uint32_t glyd_engine_abi_version(void);

/* The words of this thread's last call that failed ("" after one that did not). */
const char *glyd_engine_last_error(void);

/* The GPU memory the engine's buffers hold now, in bytes: every model of the process together (the CUDA context and the kernels' code are not in it). */
uint64_t glyd_engine_gpu_bytes(void);

glyd_engine_open_options glyd_engine_open_options_default(void);

glyd_engine_generate_options glyd_engine_generate_options_default(void);

/* Opens `model` (a directory in the Hugging Face layout, a Hub name ORG/NAME, a short name `glyd names` lists, a GGUF file; a level after a colon,
 * or in options): loads it as `glyd serve --users 1` does, downloading and packing where it must. `options` NULL: the defaults. `on_load` (may be NULL) is told
 * each stage and its bytes, with `user`; 0 from it stops the load (GLYD_ENGINE_CANCELLED). Blocks until the model is loaded, or the load fails or is
 * stopped. On GLYD_ENGINE_OK *out is the model; else NULL. */
int glyd_engine_open(const char *model, const glyd_engine_open_options *options, glyd_engine_load_callback on_load, void *user, glyd_engine_model **out);

/* Closes a model: its thread ends and the GPU memory it held is freed before this returns. NULL: nothing. */
void glyd_engine_close(glyd_engine_model *model);

/* The tokens a prompt and its reply may take together (0 for NULL). */
uint32_t glyd_engine_context(const glyd_engine_model *model);

/* A reply to `prompt`, a text continued as it is (no chat template; the tokenizer's special tokens added as it adds them). `options` NULL: the
 * defaults. `on_event` (may be NULL) is told the prompt read and each token, with `user`; 0 from it stops the reply, and the call returns
 * GLYD_ENGINE_OK with finish GLYD_ENGINE_FINISH_CANCELLED. Blocks until the reply ends. `out` (may be NULL) is how it ended. */
int glyd_engine_generate(const glyd_engine_model *model, const char *prompt, const glyd_engine_generate_options *options, glyd_engine_event_callback on_event,
                         void *user, glyd_engine_generation *out);

/* glyd_engine_generate of a conversation of `count` messages, through the model's chat template (a model with none: "role: text" lines), the
 * assistant's turn to follow. */
int glyd_engine_chat(const glyd_engine_model *model, const glyd_engine_message *messages, size_t count, const glyd_engine_generate_options *options,
                     glyd_engine_event_callback on_event, void *user, glyd_engine_generation *out);

/* The token ids of `text_len` bytes of `text` (not NUL-terminated), the tokenizer's special tokens added where `add_special` is nonzero. *count
 * is the number of ids; they are written to `tokens` where `capacity` holds them, else GLYD_ENGINE_TOO_SMALL (ask with capacity 0 first). */
int glyd_engine_tokenize(const glyd_engine_model *model, const char *text, size_t text_len, int add_special, uint32_t *tokens, size_t capacity,
                         size_t *count);

/* The text of `count` token ids, the special tokens left out where `skip_special` is nonzero. *length is its bytes; they and a NUL after them
 * are written to `text` where `capacity` holds them (length + 1), else GLYD_ENGINE_TOO_SMALL. */
int glyd_engine_detokenize(const glyd_engine_model *model, const uint32_t *tokens, size_t count, int skip_special, char *text, size_t capacity,
                           size_t *length);

#ifdef __cplusplus
}
#endif

#endif /* GLYD_ENGINE_H */
