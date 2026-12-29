//! The fields of /v1/glyd/info's answer, each said once, with the `info_version` it came in: docs/serve-api.md's table of the fields is made from this one.
//! `info_version` is not a number raised by hand: it is 21, the last one raised so, and one more for each field said `Added`. A change that adds a field adds
//! its line here, at its place in the order; two such changes add two lines, and the version counts both.

/// When a field came into the answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Since {
    /// In the answer of this `info_version` and of every one after it: 1 is before the answer said a version, 2 to 21 the versions raised by hand.
    V(usize),
    /// Added after version 21. It has no number of its own: a client tells it by its key. Each one raises `info_version` by one.
    Added,
}

#[allow(unused_imports)]
use Since::{Added, V};

/// The last `info_version` raised by hand: every field that came after it is `Added`.
pub(crate) const BY_HAND: usize = 21;

/// Every field of the answer to its second level (an object's own fields, `limits.max_in_flight`; the object itself where it is none), and to its third in an
/// object of the second level whose fields are listed (`memory.pressure.cache_bytes`: then each of its fields is), sorted by the path, one a line: two
/// changes that each add a field touch two lines. A field the answer gains is a line here with `Added`; the server's tests fail without it
/// (`the_answer_has_the_fields_of_its_table_and_no_other`).
pub(crate) const INFO_FIELDS: &[(&str, Since)] = &[
    ("adapters", V(19)),
    ("api", V(1)),
    ("build.commit", V(1)),
    ("build.development", V(1)),
    ("build.version", V(1)),
    ("capabilities", V(2)),
    ("chat_template.bos_token", V(2)),
    ("chat_template.enable_thinking", Added),
    ("chat_template.eos_token", V(2)),
    ("chat_template.source", V(2)),
    ("chat_template.system_role", V(2)),
    ("chat_template.text", V(2)),
    ("chat_template.thinking", V(2)),
    ("chat_template.tools", V(2)),
    ("costs", V(1)),
    ("defaults.chat_template_kwargs", V(3)),
    ("defaults.completions_max_tokens", V(2)),
    ("defaults.exact_replies", V(13)),
    ("defaults.frequency_penalty", V(2)),
    ("defaults.max_logprobs", V(8)),
    ("defaults.max_tokens", V(2)),
    ("defaults.min_p", V(2)),
    ("defaults.presence_penalty", V(2)),
    ("defaults.reasoning_budget", V(3)),
    ("defaults.reasoning_effort_map", V(3)),
    ("defaults.repetition_penalty", V(2)),
    ("defaults.return_tokens_as_token_ids", V(6)),
    ("defaults.samplers", V(4)),
    ("defaults.temperature", V(2)),
    ("defaults.thinking", V(2)),
    ("defaults.top_k", V(2)),
    ("defaults.top_p", V(2)),
    ("device.arch", V(19)),
    ("device.compute_capability", V(1)),
    ("device.cuda", V(1)),
    ("device.driver", V(1)),
    ("device.kind", V(19)),
    ("device.name", V(1)),
    ("device.ordinal", V(1)),
    ("device.threads", V(19)),
    ("error", V(1)),
    ("fields.no_effect", V(1)),
    ("fields.read", V(1)),
    ("fields.refused", V(1)),
    ("info_version", V(2)),
    ("instance_id", V(9)),
    ("kv_host.back_bytes_per_s", Added),
    ("kv_host.declined", Added),
    ("kv_host.limit_bytes", Added),
    ("kv_host.measured_again", Added),
    ("kv_host.out_bytes_per_s", Added),
    ("kv_host.state", Added),
    ("kv_host.why", Added),
    ("level.effective", V(1)),
    ("level.lossless", V(1)),
    ("level.requested", V(1)),
    ("limits.admission_aging_seconds", V(20)),
    ("limits.admission_order", V(20)),
    ("limits.concurrency", V(1)),
    ("limits.context_tokens", V(1)),
    ("limits.first_token_target_seconds", V(20)),
    ("limits.key_rules", V(20)),
    ("limits.kv_free_floor", V(20)),
    ("limits.max_body_bytes", V(1)),
    ("limits.max_choices", V(1)),
    ("limits.max_concurrent_requests", V(10)),
    ("limits.max_connections", V(9)),
    ("limits.max_header_bytes", V(1)),
    ("limits.max_headers", V(1)),
    ("limits.max_in_flight", V(10)),
    ("limits.max_output_tokens", V(2)),
    ("limits.max_queued_requests", V(10)),
    ("limits.max_queued_tokens", V(10)),
    ("limits.priority_preemption_threshold", V(20)),
    ("limits.read_timeout_seconds", V(1)),
    ("limits.running_timeout_seconds", V(10)),
    ("limits.scheduling_policy", V(11)),
    ("limits.stored_response_bytes", V(12)),
    ("limits.stored_response_idle_seconds", V(12)),
    ("limits.stored_responses", V(12)),
    ("limits.wait_cap_seconds", V(20)),
    ("limits.waiting_timeout_seconds", V(10)),
    ("load.host_weights_bytes", Added),
    ("load.lock", V(7)),
    ("load.lock_limit", V(7)),
    ("load.lock_limit_bytes", V(7)),
    ("load.lock_refused_bytes", V(7)),
    ("load.locked_bytes", V(7)),
    ("load.mode", V(7)),
    ("load.parts", Added),
    ("load.pinned_bytes", V(7)),
    ("load.streamed", Added),
    ("load.uncached", V(7)),
    ("load.warnings", V(7)),
    ("memory.device_free_bytes", V(1)),
    ("memory.device_total_bytes", V(1)),
    ("memory.devices", V(1)),
    ("memory.engine_bytes", V(1)),
    ("memory.gpu", V(1)),
    ("memory.kv_bytes", V(1)),
    ("memory.measured_at", V(1)),
    ("memory.not_counted", V(1)),
    ("memory.peak_at", V(1)),
    ("memory.peak_bytes", V(1)),
    ("memory.peak_since", V(1)),
    ("memory.pressure", V(15)),
    ("memory.pressure.base_bytes", V(15)),
    ("memory.pressure.cache_bytes", V(21)),
    ("memory.pressure.cache_given_back_bytes", V(21)),
    ("memory.pressure.cache_planned_bytes", V(21)),
    ("memory.pressure.cache_resizes", V(21)),
    ("memory.pressure.cache_smaller_since", V(21)),
    ("memory.pressure.ended", V(15)),
    ("memory.pressure.expert_cache_bytes", Added),
    ("memory.pressure.expert_cache_planned_bytes", Added),
    ("memory.pressure.holding", V(15)),
    ("memory.pressure.last_seen", V(15)),
    ("memory.pressure.measured_at", V(15)),
    ("memory.pressure.most_bytes", V(15)),
    ("memory.pressure.sent_back", V(15)),
    ("memory.pressure.short_at", V(15)),
    ("memory.pressure.short_error", V(15)),
    ("memory.pressure.short_steps", V(15)),
    ("memory.pressure.since", V(15)),
    ("memory.pressure.taken_bytes", V(15)),
    ("memory.pressure.words", V(15)),
    ("memory.scratch_bytes", V(1)),
    ("memory.sleep", Added),
    ("memory.state_bytes", V(1)),
    ("memory.weights_bytes", V(1)),
    ("modalities.audio", Added),
    ("modalities.input", V(2)),
    ("modalities.output", V(2)),
    ("model.checkpoint_quantized", V(16)),
    ("model.files", V(1)),
    ("model.gguf_quantized", V(14)),
    ("model.id", V(1)),
    ("model.made_by", V(1)),
    ("model.note", V(18)),
    ("model.recognised_from_files", V(18)),
    ("model.repo", V(1)),
    ("model.revision", V(1)),
    ("model.source", V(1)),
    ("object", V(1)),
    ("precision.activations", V(1)),
    ("precision.kv", V(1)),
    ("precision.state", V(1)),
    ("precision.sums", V(1)),
    ("precision.weights", V(1)),
    ("reply_forms", V(2)),
    ("requests.cancelling", V(1)),
    ("requests.running", V(1)),
    ("state", V(1)),
    ("system_fingerprint", V(2)),
    ("tool_calls.by_id", V(8)),
    ("tool_calls.forced", V(2)),
    ("tool_calls.list_marks", V(17)),
    ("tool_calls.reader", V(2)),
    ("tool_calls.refused", V(5)),
    ("tool_calls.result_marks", V(17)),
    ("tool_calls.row", V(5)),
    ("tool_calls.strict", V(5)),
    ("weights.can_update", Added),
    ("weights.failed", Added),
    ("weights.paused", Added),
    ("weights.updated_at", Added),
    ("weights.updates", Added),
    ("weights.updating", Added),
    ("weights.version", Added),
];

/// `info_version`: the last version raised by hand, and one for each field added since.
pub(crate) const fn version() -> usize {
    let (mut n, mut i) = (BY_HAND, 0);
    while i < INFO_FIELDS.len() {
        if matches!(INFO_FIELDS[i].1, Since::Added) {
            n += 1;
        }
        i += 1;
    }
    n
}

/// The marks docs/serve-api.md's table of the fields stands between.
#[cfg(test)]
const DOC_FROM: &str = "<!-- made from INFO_FIELDS (glyd-engine/src/server/info_fields.rs); GLYD_WRITE_DOCS=1 and its test write it -->\n";
#[cfg(test)]
const DOC_TO: &str = "<!-- end of the table of the fields -->";

/// docs/serve-api.md's table of the fields: each with its version, `after 20` for one added since.
#[cfg(test)]
fn doc_table() -> String {
    let rows: Vec<String> = INFO_FIELDS
        .iter()
        .map(|(path, since)| match since {
            Since::V(n) => format!("| `{path}` | {n} |"),
            Since::Added => format!("| `{path}` | after {BY_HAND} |"),
        })
        .collect();
    format!("\n| Field | `info_version` |\n| :--- | :--- |\n{}\n", rows.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table is in the order of its paths, each once; a version is one raised by hand (1 to 20), and `INFO_VERSION` is the table's count. A branch of before
    /// this table that raised the number for its field fails here, and says what to do instead.
    #[test]
    fn the_fields_are_in_order_and_the_version_is_their_count() {
        for w in INFO_FIELDS.windows(2) {
            assert!(w[0].0 < w[1].0, "INFO_FIELDS is in the order of the paths, each once: {} before {}", w[0].0, w[1].0);
        }
        for (path, since) in INFO_FIELDS {
            assert!(
                matches!(since, Since::Added) || matches!(since, Since::V(n) if (1..=BY_HAND).contains(n)),
                "{path}: {since:?}: a field added now is `Added` (no number is taken by hand after {BY_HAND})"
            );
            // (a field of the third level is one of an object of the second whose own line there is)
            let parts: Vec<&str> = path.split('.').collect();
            assert!(!path.is_empty() && parts.len() <= 3, "{path}: a field to its second level, or its third in a listed object");
            assert!(parts.len() < 3 || INFO_FIELDS.iter().any(|(p, _)| *p == parts[..2].join(".")), "{path}: its object has no line of its own");
        }
        assert_eq!(
            super::super::INFO_VERSION,
            version(),
            "info_version is not raised by hand any more: INFO_VERSION is info_fields::version(), {BY_HAND} and one for each line of INFO_FIELDS said `Added` \
             (src/server/info_fields.rs): give a new field its line there with `Added`, at its place in the order"
        );
        assert!(version() >= BY_HAND);
    }

    /// docs/serve-api.md's table of the fields is this table (GLYD_WRITE_DOCS=1 writes it).
    #[test]
    fn the_docs_list_every_field_with_its_version() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("docs").join("serve-api.md");
        let doc = std::fs::read_to_string(&path).unwrap().replace("\r\n", "\n");
        let (head, rest) = doc.split_once(DOC_FROM).expect("docs/serve-api.md's mark where the table of the fields begins");
        let (_, tail) = rest.split_once(DOC_TO).expect("docs/serve-api.md's mark where the table of the fields ends");
        let made = format!("{head}{DOC_FROM}{}{DOC_TO}{tail}", doc_table());
        if std::env::var_os("GLYD_WRITE_DOCS").is_some() {
            std::fs::write(&path, &made).unwrap();
        }
        assert!(made == doc, "docs/serve-api.md's table of the fields is not INFO_FIELDS: run this test with GLYD_WRITE_DOCS=1 to write it");
    }
}
