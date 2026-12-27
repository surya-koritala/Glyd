//! Two models by one name: the one that is downloaded, and a folder of a project.

use std::path::Path;

/// In the home `home`: the model org/model downloaded, and a folder by that name in the project, each with a kind of its own that no engine has. What a command
/// says of the kind is which of the two it read.
pub fn both(home: &Path) {
    let revision = "c".repeat(40);
    let snapshot = home.join("hub/models--org--model/snapshots").join(&revision);
    for (at, kind) in [(snapshot, "of_the_hub"), (home.join("project/org/model"), "of_the_project")] {
        std::fs::create_dir_all(&at).unwrap();
        std::fs::write(at.join("config.json"), format!(r#"{{"model_type":"{kind}","architectures":["{kind}"]}}"#)).unwrap();
        std::fs::write(at.join("tokenizer_config.json"), r#"{"chat_template":"{% for t in tools %}{{ t }}{% endfor %}{{ messages[0].content }}"}"#).unwrap();
        // (one tensor of four bytes, by the format's own words: the length of its header, the header, the bytes)
        let header = r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let bytes = [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &[0; 4]].concat();
        std::fs::write(at.join("model.safetensors"), bytes).unwrap();
    }
    std::fs::create_dir_all(home.join("hub/models--org--model/refs")).unwrap();
    std::fs::write(home.join("hub/models--org--model/refs/main"), revision).unwrap();
}
