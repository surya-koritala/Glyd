- The engine can be embedded (#249): a Rust API (`glyd_engine::library`) and a C library over it (`glyd-engine-c`, `libglydengine`, its header
  `include/glyd_engine.h`). A program opens a model as `glyd serve` loads it (by directory, Hub name, short name or GGUF file, with a level, a context
  and a GPU), generates from a text, token ids or a conversation with a callback for each token, tokenizes, detokenizes and closes it.
  - A load callback is told the stages and their bytes (files, weights on the GPU, ready) and can stop the load: what it had allocated is freed.
    A generation callback is told the prompt as it is read, then each token with its text, and can stop the reply.
  - The C interface: opaque handles, status codes with the last error in words, no panic across the boundary, UTF-8 strings with stated
    lifetimes, a version and an interface number; a test holds the header to the library's exports. docs/library.md says how to build and link
    it, and the rules for threads and errors.
