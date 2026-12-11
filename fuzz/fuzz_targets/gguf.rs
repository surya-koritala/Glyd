#![no_main]
use libfuzzer_sys::fuzz_target;

// The GGUF reader: header, metadata and tensor table, and what is made of them (the model's description, a config.json, the release's tensors the
// file's are, the tokenizer's files), and the quantized types' decoders over the bytes as blocks of each type.
fuzz_target!(|data: &[u8]| {
    if let Ok(g) = glyd_engine::gguf::Gguf::parse(data) {
        let _ = g.types();
        let _ = glyd_engine::gguf::quantized(&g);
        if let Ok(d) = g.description() {
            let _ = glyd_engine::gguf::config_json(&g, &d);
        }
        // (the family's row of the file: its config, the release's tensors the file's are, held to the description; a tensor's values where a key reads them)
        let _ = glyd_engine::gguf::read(&g, &|t| Some(vec![1.0; (t.elements() as usize).min(1 << 12)]));
        let _ = glyd_engine::gguf::generation_json(&g);
        let _ = glyd_engine::gguf::tokenizer_files(&g);
    }
    let _ = glyd_engine::gguf::Gguf::parse_header(data, data.len() as u64 + 1000);
    let mut values = Vec::new();
    for ty in 0..64 {
        if let Some((_, size)) = glyd_engine::gguf_quant::block(ty) {
            values.clear();
            let _ = glyd_engine::gguf_quant::dequantize(ty, &data[..data.len().min(1 << 14) / size * size], &mut values);
        }
    }
});
