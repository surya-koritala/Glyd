#![no_main]
use libfuzzer_sys::fuzz_target;

// A GBNF text read into the Lark grammar llguidance compiles (`constrain::gbnf_to_lark`), and told GBNF or not (`is_gbnf`): never a panic, and a text that reads
// begins at its root.
fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else { return };
    if let Ok(lark) = glyd_engine::constrain::gbnf_to_lark(text) {
        assert!(lark.starts_with("start: r"), "{lark}");
    }
    let _ = glyd_engine::constrain::is_gbnf(text);
});
