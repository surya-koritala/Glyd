#![no_main]
use glyd_engine::server;
use libfuzzer_sys::fuzz_target;

// A KV file's bytes as a restore reads them (glyd serve's POST /v1/glyd/kv/restore reads a file of the directory the operator gave): its mark, version and
// checksum, its header, its tokens and its blocks, every length within the file, and the blocks as many as the tokens' full blocks. The input is read as
// it is, and with its checksum put on (`kv_file_framed`), so that what lies past the checksum is fuzzed too.
fuzz_target!(|data: &[u8]| {
    // (the same bytes as a transfer between engines reads them, src/server/kvwire.rs: every length within the receiver's bounds)
    if let Ok(blocks) = server::fuzzing::kv_wire(data) {
        assert!(blocks <= 1 << 16);
    }
    for read in [server::fuzzing::kv_file(data), server::fuzzing::kv_file_framed(data)] {
        if let Ok((tokens, blocks)) = read {
            assert!(tokens <= 1 << 20 && blocks <= tokens);
        }
    }
});
