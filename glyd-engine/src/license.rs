//! A model's license as the Hugging Face Hub states it, and the release's license files kept beside what Glyd makes of the model (#243).
//!
//! The policy is the Hub's: a model the user's token may download is a model Glyd runs, with no step of Glyd's own to accept and no license refused. What
//! Glyd adds is here: the license's name read from the Hub for the model (its card's `license`, or the name the card gives an `other` one), said in one line
//! with the model card's link where the model is pulled and where a run first downloads it, and given by the service's pulls and listings. Where the Hub
//! states none, that is what is said: no name of Glyd's own is put in its place. The release's LICENSE, use policy and NOTICE files are downloaded with it
//! and copied into every directory Glyd makes of it (a pack, a decoded copy, its saved experts, its hummingbird directory), which `glyd rm` takes out whole.

use crate::hub::Address;
use glyd_gpu::json::Value;
use std::path::Path;

/// What is said where the Hub states no license for a model.
pub const NONE: &str = "no license stated on the Hub";

/// What the Hub states of a model's license: its card's `license` (the Hub's id of it, `apache-2.0`, `llama3.2`, `gemma`, or `other`), the name the card
/// gives an `other` one (`license_name`) and where it says the text is (`license_link`). All three empty: the Hub states none.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct License {
    pub id: Option<String>,
    pub name: Option<String>,
    pub link: Option<String>,
}

/// A value of the card's as text: a string, or a list of them joined by ", "; None where it is empty or neither.
fn text_of(v: Option<&Value>) -> Option<String> {
    let s = match v? {
        Value::String(s) => s.trim().to_string(),
        Value::Array(xs) => xs.iter().filter_map(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).collect::<Vec<_>>().join(", "),
        _ => return None,
    };
    (!s.is_empty()).then_some(s)
}

impl License {
    /// The license of the Hub's answer about a model (`/api/models/ORG/NAME`, its revision's too): the card's `license`, `license_name` and
    /// `license_link`; where the card has no `license`, the Hub's own tag of it (`license:apache-2.0`), which it makes from the card.
    pub fn from_hub(v: &Value) -> License {
        let card = v.get("cardData");
        let tag = || {
            let tags = v.get("tags").and_then(Value::as_array).unwrap_or(&[]);
            tags.iter().filter_map(Value::as_str).find_map(|t| t.strip_prefix("license:")).map(str::to_string).filter(|t| !t.is_empty())
        };
        License {
            id: text_of(card.and_then(|c| c.get("license"))).or_else(tag),
            name: text_of(card.and_then(|c| c.get("license_name"))),
            link: text_of(card.and_then(|c| c.get("license_link"))),
        }
    }

    /// The license a model card states (its README.md: the YAML front matter the Hub reads its `cardData` from), as `from_hub` reads it from the Hub.
    pub fn from_card(text: &str) -> License {
        let m = front_matter(text);
        let get = |k: &str| m.iter().find(|(key, _)| key == k).map(|(_, v)| v.clone()).filter(|v| !v.is_empty());
        License { id: get("license"), name: get("license_name"), link: get("license_link") }
    }

    /// The license's name as the Hub states it: the card's name of an `other` one where it gives one, else its `license`; None where the Hub states none.
    pub fn named(&self) -> Option<&str> {
        match (self.id.as_deref(), self.name.as_deref()) {
            (Some("other") | None, Some(n)) => Some(n),
            (Some(id), _) => Some(id),
            (None, None) => None,
        }
    }

    /// The name, or that the Hub states none (`NONE`).
    pub fn said(&self) -> &str {
        self.named().unwrap_or(NONE)
    }

    /// Where the card says the text is, as a link: a link as it is, a file of the repo (`LICENSE`) as that file's page on the Hub at `address`.
    pub fn link_of(&self, repo: &str, address: &Address) -> Option<String> {
        let l = self.link.as_deref()?;
        if l.starts_with("http://") || l.starts_with("https://") {
            return Some(l.to_string());
        }
        Some(format!("{}/blob/main/{}", card_url(repo, address), l.trim_start_matches("./").trim_start_matches('/')))
    }

    /// The license as the service's answers and `glyd ls --json` give it: `name` (null where the Hub states none), the card's `license` as `id`, `link`
    /// and the model card's address, `card`.
    pub fn json(&self, repo: &str, address: &Address) -> serde_json::Value {
        serde_json::json!({"name": self.named(), "id": self.id, "link": self.link_of(repo, address), "card": card_url(repo, address)})
    }
}

/// The model card's page of `repo` on the Hub at `address`.
pub fn card_url(repo: &str, address: &Address) -> String {
    format!("{address}/{repo}")
}

/// The one line that says a model's license: its name as the Hub states it (or that it states none) and the model card's link.
pub fn line(repo: &str, license: &License, address: &Address) -> String {
    format!("License: {}. Model card: {}", license.said(), card_url(repo, address))
}

/// The front matter of a model card (`---` lines around YAML at its top): each top-level key with its value, a scalar as written without its quotes, a
/// list's items joined by ", ". What is not a `key: value` line at the top level is passed over; a card with no front matter has none.
fn front_matter(text: &str) -> Vec<(String, String)> {
    let mut lines = text.lines().map(|l| l.trim_end_matches('\r'));
    if lines.by_ref().find(|l| !l.trim().is_empty()) != Some("---") {
        return Vec::new();
    }
    let unquote = |v: &str| -> String {
        let v = v.trim();
        for q in ['"', '\''] {
            if v.len() >= 2 && v.starts_with(q) && v.ends_with(q) {
                return v[1..v.len() - 1].to_string();
            }
        }
        // (a comment after a plain value)
        v.split(" #").next().unwrap_or(v).trim().to_string()
    };
    let mut out: Vec<(String, String)> = Vec::new();
    // (whether the key above holds a block of text, `>` or `|`: its lines are its value)
    let mut block = false;
    for l in lines {
        if l == "---" || l == "..." {
            break;
        }
        if !l.starts_with([' ', '\t', '-']) {
            block = false;
            if let Some((k, v)) = l.split_once(':').filter(|(k, _)| !k.is_empty() && !k.starts_with('#')) {
                let v = v.trim();
                block = v.starts_with(['>', '|']);
                let v = match v.strip_prefix('[').and_then(|v| v.strip_suffix(']')) {
                    Some(list) => list.split(',').map(unquote).filter(|s| !s.is_empty()).collect::<Vec<_>>().join(", "),
                    None if block => String::new(),
                    None => unquote(v),
                };
                out.push((k.trim().to_string(), v));
            }
            continue;
        }
        // (a line under the key above: a line of its block, or an item of its list)
        let Some((_, v)) = out.last_mut() else { continue };
        let t = l.trim();
        let (piece, sep) = match t.strip_prefix('-').filter(|_| !block) {
            Some(item) => (unquote(item), ", "),
            None if block => (t.to_string(), " "),
            None => continue,
        };
        if !piece.is_empty() {
            v.push_str(if v.is_empty() { "" } else { sep });
            v.push_str(&piece);
        }
    }
    out
}

/// Whether a file of a release (its name, at the release's top) is one of its license files: a LICENSE or LICENCE (`LICENSE.txt`, `LICENSE-MODEL`), a
/// NOTICE, or a use policy (`USE_POLICY.md`, an acceptable use policy). Case is not read.
pub fn is_license_file(name: &str) -> bool {
    let up = name.to_ascii_uppercase().replace('-', "_");
    !name.starts_with('.')
        && !name.contains(['/', '\\'])
        && (up.starts_with("LICENSE") || up.starts_with("LICENCE") || up.starts_with("NOTICE") || up.contains("USE_POLICY") || up.contains("ACCEPTABLE_USE"))
}

/// The largest license file kept (a policy as a PDF is a few MB; a file larger than this is no license text).
pub const MOST: u64 = 16 << 20;

/// Whether a file of a repo (its path in the repo, its size) is one a download takes for the license: the model card (`README.md`, which states it) and
/// the license files at the repo's top.
pub fn card_file(path: &str, size: u64) -> bool {
    !path.contains('/') && size <= MOST && (path == "README.md" || is_license_file(path))
}

/// The release's license files in `from` (its top), copied into `to` where they are not there: what Glyd made of the release carries them. How many
/// were copied. A file that cannot be read or written is passed over and said on the standard error; the copy itself goes on.
pub fn keep(from: &Path, to: &Path) -> usize {
    let Ok(rd) = std::fs::read_dir(from) else { return 0 };
    let mut n = 0;
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        // (the Hub's cache links its snapshots' files to its blobs: the file's own size and bytes)
        let file = std::fs::metadata(e.path()).is_ok_and(|m| m.is_file() && m.len() <= MOST);
        if !file || !is_license_file(&name) || to.join(&name).exists() {
            continue;
        }
        match std::fs::copy(e.path(), to.join(&name)) {
            Ok(_) => n += 1,
            Err(err) => eprintln!("glyd: {} not copied beside {}: {err}", e.path().display(), to.display()),
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #243: the license is the Hub's, read from its answer about the model: the card's `license`, the name it gives an `other` one, its link; the Hub's tag
    /// where the card has no `license`; and none where the Hub states none, said as that and not as a name of Glyd's own.
    #[test]
    fn the_license_is_the_one_the_hub_states_and_none_is_said_as_none() {
        let hub = |t: &str| License::from_hub(&glyd_gpu::json::parse(t).unwrap());
        let qwen = hub(
            r#"{"cardData": {"license": "apache-2.0", "license_link": "https://huggingface.co/Qwen/Qwen3-8B/blob/main/LICENSE"}, "tags": ["license:apache-2.0"]}"#,
        );
        assert_eq!(qwen.named(), Some("apache-2.0"));
        assert_eq!(line("Qwen/Qwen3-8B", &qwen, &"https://huggingface.co".into()), "License: apache-2.0. Model card: https://huggingface.co/Qwen/Qwen3-8B");
        let nv = hub(
            r#"{"cardData": {"license": "other", "license_name": "nvidia-open-model-license", "license_link": "https://www.nvidia.com/x/"}, "tags": ["license:other"]}"#,
        );
        assert_eq!((nv.said(), nv.id.as_deref()), ("nvidia-open-model-license", Some("other")));
        assert_eq!(nv.link_of("nvidia/m", &"https://huggingface.co".into()).as_deref(), Some("https://www.nvidia.com/x/"));
        // (an `other` license the card gives no name: what the Hub states, `other`)
        assert_eq!(hub(r#"{"cardData": {"license": "other"}}"#).said(), "other");
        // (no `license` on the card: the Hub's tag of it; a list of licenses, all of them)
        assert_eq!(hub(r#"{"cardData": {}, "tags": ["text-generation", "license:mit"]}"#).said(), "mit");
        assert_eq!(hub(r#"{"cardData": {"license": ["mit", "apache-2.0"]}}"#).said(), "mit, apache-2.0");
        // the Hub states none: said as that, with no name put in its place
        for none in [r#"{"cardData": {"language": ["en"]}, "tags": ["text-generation"]}"#, r#"{"id": "org/m"}"#, r#"{"cardData": {"license": ""}}"#] {
            let l = hub(none);
            assert_eq!((l.named(), l.said()), (None, NONE), "{none}");
            assert_eq!(line("org/m", &l, &"https://huggingface.co/".into()), "License: no license stated on the Hub. Model card: https://huggingface.co/org/m");
        }
        // (a file of the repo named as the link: its page on the Hub, a mirror's where the Hub is one)
        let rel = License { id: Some("llama3.2".into()), name: None, link: Some("LICENSE.txt".into()) };
        assert_eq!(
            rel.link_of("meta-llama/Llama-3.2-1B", &"https://hf-mirror.example".into()).as_deref(),
            Some("https://hf-mirror.example/meta-llama/Llama-3.2-1B/blob/main/LICENSE.txt")
        );
        let j = rel.json("meta-llama/Llama-3.2-1B", &"https://huggingface.co".into());
        assert_eq!((j["name"].as_str(), j["card"].as_str()), (Some("llama3.2"), Some("https://huggingface.co/meta-llama/Llama-3.2-1B")));
        assert!(License::default().json("a/b", &"https://huggingface.co".into())["name"].is_null());
    }

    /// The card's front matter is what the Hub reads its `cardData` from: the same license read from a downloaded README.md, with quotes, lists, comments
    /// and Windows line ends; a card with no front matter states none.
    #[test]
    fn a_model_cards_front_matter_states_the_same_license() {
        let card = "---\r\nlicense: \"other\"\r\nlicense_name: nvidia-open-model-license # the name\r\nlicense_link: >-\r\n  https://example.com/terms\r\nlanguage:\r\n- en\r\n  - fr\r\ntags: [a, 'b']\r\n---\r\n# license: mit\r\n";
        let l = License::from_card(card);
        assert_eq!((l.id.as_deref(), l.named(), l.link.as_deref()), (Some("other"), Some("nvidia-open-model-license"), Some("https://example.com/terms")));
        assert_eq!(front_matter(card).iter().find(|(k, _)| k == "language").map(|(_, v)| v.as_str()), Some("en, fr"));
        assert_eq!(front_matter(card).iter().find(|(k, _)| k == "tags").map(|(_, v)| v.as_str()), Some("a, b"));
        let list = License::from_card("\n---\nlicense:\n  - mit\n  - apache-2.0\nlicense_link: LICENSE\n---\n");
        assert_eq!((list.said(), list.link.as_deref()), ("mit, apache-2.0", Some("LICENSE")));
        for none in ["# A model\n\nlicense: mit\n", "", "---\nlanguage: en\n---\n", "---\nlicense:\n---\n"] {
            assert_eq!(License::from_card(none).said(), NONE, "{none:?}");
        }
    }

    /// The release's license files are its LICENSE (or LICENCE, with any ending), NOTICE and use policies; a file of another kind, a folder's file or one
    /// larger than a license is not one. They are copied beside what is made of the release where they are not there already.
    #[test]
    fn the_license_files_of_a_release_are_copied_beside_what_is_made_of_it() {
        for yes in ["LICENSE", "LICENSE.txt", "license.md", "LICENCE", "LICENSE-MODEL", "NOTICE", "Notice.txt", "USE_POLICY.md", "ACCEPTABLE-USE-POLICY.pdf"] {
            assert!(is_license_file(yes) && card_file(yes, 100), "{yes}");
        }
        for no in ["config.json", "README.md", "licenses/x", ".LICENSE", "tokenizer.json", "policy.md"] {
            assert!(!is_license_file(no), "{no}");
        }
        assert!(card_file("README.md", 100) && !card_file("docs/README.md", 100) && !card_file("LICENSE", MOST + 1) && !card_file("sub/LICENSE", 1));
        let dir = std::env::temp_dir().join(format!("glyd-license-keep-{}", std::process::id()));
        let (from, to) = (dir.join("release"), dir.join("pack"));
        std::fs::create_dir_all(&from).unwrap();
        std::fs::create_dir_all(&to).unwrap();
        for (f, t) in [("LICENSE", "the terms"), ("USE_POLICY.md", "the policy"), ("NOTICE", "notices"), ("config.json", "{}"), ("README.md", "card")] {
            std::fs::write(from.join(f), t).unwrap();
        }
        std::fs::create_dir_all(from.join("LICENSES")).unwrap();
        std::fs::write(to.join("NOTICE"), "kept as it is").unwrap();
        assert_eq!(keep(&from, &to), 2);
        assert_eq!(std::fs::read_to_string(to.join("LICENSE")).unwrap(), "the terms");
        assert_eq!(std::fs::read_to_string(to.join("USE_POLICY.md")).unwrap(), "the policy");
        assert_eq!(std::fs::read_to_string(to.join("NOTICE")).unwrap(), "kept as it is");
        assert!(!to.join("config.json").exists() && !to.join("README.md").exists() && !to.join("LICENSES").exists());
        assert_eq!(keep(&from, &to), 0, "once");
        assert_eq!(keep(&dir.join("gone"), &to), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
