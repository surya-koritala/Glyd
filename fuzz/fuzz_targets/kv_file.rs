#![no_main]
use glyd_engine::server;
use libfuzzer_sys::fuzz_target;

// A KV file's bytes as a restore reads them (glyd serve's POST /v1/glyd/kv/restore reads a file of the directory the operator gave): its mark, version and
// checksum, its header, its tokens and its blocks, every length within the file, and the blocks as many as the tokens' full blocks.
fuzz_target!(|data: &[u8]| {
    if let Ok((tokens, blocks)) = server::fuzzing::kv_file(data) {
        assert!(tokens <= 1 << 20 && blocks <= tokens);
    }
});
