#![no_main]
use libfuzzer_sys::fuzz_target;

// The request line and headers of an HTTP request, as the server reads them off a socket; and a body in chunks, which is the same however its bytes come.
fuzz_target!(|data: &[u8]| {
    let mut r = std::io::Cursor::new(data);
    let _ = glyd_engine::server::read_head(&mut r);
    let whole = glyd_engine::server::fuzzing::chunked(data, data.len().max(1));
    assert_eq!(whole, glyd_engine::server::fuzzing::chunked(data, 1));
});
