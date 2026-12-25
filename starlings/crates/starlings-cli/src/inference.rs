//! One admitted client, one enrolled worker, one backend attempt. Never retry output.
use serde::{Deserialize, Serialize};
use starlings_adapters::service::Service;
use starlings_protocol::{
    ChatRequest, ControlRequest, FixtureMode, GenerationId, InvocationId, Operation, RequestId,
};
use starlings_security::{
    Action, Begun, ClientAdmission, ClientResponse, EnrolledWorker, Error, GenerationBinding,
    GenerationStream, IncomingClient, PassedChat, Scope,
};
use std::{
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

mod dispatch;
pub use dispatch::Dispatch;

type Result<T> = std::result::Result<T, Error>;
const FRAGMENT: usize = 16 * 1024;
const POLL: Duration = Duration::from_millis(20);

#[cfg(all(test, feature = "test-backend"))]
mod tests;

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Command {
    Count { request: Box<ChatRequest> },
    Apply { request: Box<ControlRequest> },
    Poll { generation: GenerationId },
}
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Reply {
    Counted {
        request: starlings_protocol::Digest,
        tokens: u32,
    },
    Applied {
        request: RequestId,
    },
    Pending,
    Fragment {
        text: String,
        end: bool,
    },
    Finished,
    Rejected,
}

/// Fixed immutable model route. Authentication precedes parsing the chat body.
pub fn admit(
    incoming: IncomingClient,
    admission: &ClientAdmission,
    binding: &GenerationBinding,
) -> Result<(ChatRequest, ClientResponse)> {
    let (chat, _, response) = admit_from(incoming, admission, binding, false)?;
    Ok((chat, response))
}
/// How a request came: from its client (None), or passed by a machine of the cluster, with what
/// its client has of the answer where another coordinator began it (#582).
pub type Passed = Option<Option<Begun>>;
/// `admit`, of a cluster's API, where the cluster's machines pass requests too (`passes`).
pub fn admit_from(
    incoming: IncomingClient,
    admission: &ClientAdmission,
    binding: &GenerationBinding,
    passes: bool,
) -> Result<(ChatRequest, Passed, ClientResponse)> {
    let mut chat = None;
    let mut passed = None;
    let (_, response) = incoming.prepare_with_reasons(
        admission,
        &Scope {
            model: binding.model.clone(),
            action: Action::Infer,
        },
        |request| {
            let given;
            let body = match request.path.as_str() {
                "/v1/chat/completions" if request.method == "POST" => &request.body,
                path if request.method == "POST"
                    && passes
                    && starlings_security::is_passed(path) =>
                {
                    let PassedChat { request, begun } =
                        serde_json::from_value(request.body.clone())
                            .map_err(|e| (Error::from(e), None))?;
                    (given, passed) = (request, Some(begun));
                    &given
                }
                _ => return Err((Error::Invalid, None)),
            };
            // #1316: a field missing or not taken is named (a bare 403 before)
            if let Some((error, why)) = refused_field(body, binding.model.as_str()) {
                return Err((error, Some(why)));
            }
            let validated: ChatRequest = starlings_protocol::decode(
                &serde_json::to_vec(body).map_err(|e| (Error::from(e), None))?,
                FixtureMode::Reject,
            )
            .map_err(|e| {
                (
                    Error::from(e),
                    Some(format!(
                        "a field's value is not one this cluster takes ({FIELDS})"
                    )),
                )
            })?;
            if let Some(Some(begun)) = &passed
                && !goes_on(begun, &validated)
            {
                return Err((Error::Invalid, None));
            }
            chat = Some(validated);
            Ok(())
        },
    )?;
    Ok((chat.ok_or(Error::Invalid)?, passed, response))
}

/// Whether `begun` can be the start of a streamed answer to `chat` (its tokens are the first
/// stage's to check).
fn goes_on(begun: &Begun, chat: &ChatRequest) -> bool {
    chat.stream == Some(true)
        && (1..=64).contains(&begun.id.len())
        && begun.id.bytes().all(|b| b.is_ascii_graphic())
        && (1..=chat.max_tokens.get() as usize).contains(&begun.made.len())
}

/// The fields a cluster's chat request takes, in words.
const FIELDS: &str = "it takes model, messages (each a role and its content), max_tokens, temperature, top_p, \
seed, stream and cache_salt";
/// Why a chat request's body is refused, naming the field (#1316), where its fields are not the
/// ones a cluster takes: a field it does not take, one it needs that is missing, or another
/// model. Only field names the server knows, or one of the request's own if it is a plain short
/// name, are said; never a value. None where the fields are right (their values are decoded
/// after).
pub(crate) fn refused_field(body: &serde_json::Value, served: &str) -> Option<(Error, String)> {
    let named = |key: &str| {
        if !key.is_empty()
            && key.len() <= 64
            && key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            format!("`{key}`")
        } else {
            "a field".to_owned()
        }
    };
    let Some(fields) = body.as_object() else {
        return Some((Error::Invalid, "the body is not a JSON object".into()));
    };
    const TAKEN: [&str; 8] = [
        "model",
        "messages",
        "max_tokens",
        "temperature",
        "top_p",
        "seed",
        "stream",
        "cache_salt",
    ];
    if let Some(key) = fields.keys().find(|k| !TAKEN.contains(&k.as_str())) {
        return Some((
            Error::Invalid,
            format!("{} is not taken by this cluster: {FIELDS}", named(key)),
        ));
    }
    for (key, what) in [
        ("model", "the model this cluster serves"),
        ("messages", "the conversation"),
        ("max_tokens", "the most tokens to answer with"),
        ("temperature", "0 for the most likely tokens"),
        ("top_p", "1 for all of them"),
        ("seed", "any number, for a sampled answer to repeat"),
    ] {
        if fields.get(key).is_none_or(serde_json::Value::is_null) {
            return Some((Error::Invalid, format!("`{key}` is required here ({what})")));
        }
    }
    if fields["model"].as_str() != Some(served) {
        return Some((
            Error::Denied,
            format!("`model` must be {served}, the model this cluster serves"),
        ));
    }
    // (null is none, as `glyd serve` has it, and so are its words)
    if fields
        .get("cache_salt")
        .is_some_and(|salt| !salt.is_null() && salt.as_str().is_none_or(str::is_empty))
    {
        return Some((
            Error::Invalid,
            "`cache_salt` must be a string that is not empty".into(),
        ));
    }
    for (i, message) in fields["messages"].as_array()?.iter().enumerate() {
        if let Some(key) = message.as_object().and_then(|m| {
            m.keys()
                .find(|k| !["role", "content"].contains(&k.as_str()))
        }) {
            return Some((
                Error::Invalid,
                format!(
                    "messages[{i}]: {} is not taken by this cluster: {FIELDS}",
                    named(key)
                ),
            ));
        }
    }
    None
}

/// Count on the selected worker before building its lease/session controls. Keep
/// this connection for relay; no reservation or backend generation starts yet.
pub fn count_prompt(
    response: &ClientResponse,
    chat: &ChatRequest,
    worker: &mut GenerationStream,
) -> Result<u32> {
    let result = (|| {
        let watch = response.watch()?;
        watch.check()?;
        if chat.model != worker.binding().model.as_str() {
            return Err(Error::Denied);
        }
        check_response_scope(response, chat)?;
        starlings_protocol::encode(chat, FixtureMode::Reject)?;
        worker.send_record(&Command::Count {
            request: Box::new(chat.clone()),
        })?;
        let (request, tokens) = match worker.receive_record()? {
            Reply::Counted { request, tokens } => (request, tokens),
            Reply::Rejected => return Err(Error::Invalid),
            _ => return Err(Error::Invalid),
        };
        watch.check()?;
        if request != starlings_protocol::content_hash(chat)? || !(1..=1_048_576).contains(&tokens)
        {
            return Err(Error::Invalid);
        }
        Ok(tokens)
    })();
    if result.is_err() {
        worker.watch().cancel();
    }
    result
}

/// The caller builds these controls from qualified placement and count_prompt on
/// this same connection. The worker checks the count and exact request again.
/// This relay cannot invent token counts, qualification, lease times or sequence IDs.
/// `told`: whether the client named the scope of its request, and hears what was found in it.
pub fn relay(
    response: ClientResponse,
    chat: &ChatRequest,
    controls: [ControlRequest; 3],
    mut worker: GenerationStream,
    told: bool,
) -> Result<()> {
    check_response_scope(&response, chat)?;
    let [prepare, commit, start] = &controls;
    if !matches!(prepare.operation, Operation::Prepare { .. })
        || !matches!(commit.operation, Operation::Commit { .. })
    {
        return Err(Error::Invalid);
    }
    let Operation::StartRequest {
        session, request, ..
    } = &start.operation
    else {
        return Err(Error::Invalid);
    };
    if request.as_ref() != chat
        || chat.model != worker.binding().model.as_str()
        || session.client_id.to_string() != response.client().to_string()
    {
        return Err(Error::Denied);
    }
    let generation = session.generation_id;
    let session_id = session.session_id;
    let request_id = start.request_id;
    let watch = response.watch()?;
    let admitted = (|| {
        for request in controls {
            request.validate(FixtureMode::Reject)?;
            watch.check()?;
            let id = request.request_id;
            worker.send_record(&Command::Apply {
                request: Box::new(request),
            })?;
            if !matches!(worker.receive_record()?, Reply::Applied { request } if request == id) {
                return Err(Error::Invalid);
            }
            watch.check()?;
        }
        Ok(())
    })();
    if let Err(error) = admitted {
        worker.watch().cancel();
        let _ = response.fail(&failure(error, request_id));
        return Err(error);
    }
    let streaming = chat.stream == Some(true);
    let mut response = Some(response);
    let mut stream = if streaming {
        Some(
            response
                .take()
                .ok_or(Error::Invalid)?
                .stream_for(session_id)?,
        )
    } else {
        None
    };
    let mut event = Vec::new();
    let mut json = None;
    let mut events = 0;
    let result = (|| loop {
        watch.check()?;
        worker.send_record(&Command::Poll { generation })?;
        let reply = worker.receive_record()?;
        watch.check()?;
        match reply {
            Reply::Pending => thread::sleep(POLL),
            Reply::Fragment { text, end } => {
                let bytes = text.as_bytes();
                let limit = if streaming {
                    64 * 1024
                } else {
                    starlings_protocol::MAX_JSON_BYTES
                };
                if json.is_some()
                    || bytes.is_empty()
                    || bytes.len() > FRAGMENT
                    || event.len() + bytes.len() > limit
                {
                    return Err(Error::Capacity);
                }
                event.extend_from_slice(bytes);
                if end {
                    let mut value = starlings_protocol::parse_json(&event)?;
                    if !told && untold(&mut value) {
                        event = serde_json::to_vec(&value)?;
                    }
                    events += 1;
                    if let Some(stream) = &mut stream {
                        stream.event(&event)?;
                        event.clear();
                    } else {
                        json = Some(std::mem::take(&mut event));
                    }
                }
            }
            Reply::Finished => {
                if !event.is_empty() || events == 0 {
                    return Err(Error::Invalid);
                }
                return if let Some(stream) = &mut stream {
                    stream.finish()
                } else {
                    response
                        .take()
                        .ok_or(Error::Invalid)?
                        .json(&json.ok_or(Error::Invalid)?)
                };
            }
            Reply::Applied { .. } | Reply::Counted { .. } | Reply::Rejected => {
                return Err(Error::Invalid);
            }
        }
    })();
    if result.is_err() {
        worker.watch().cancel();
        if let Some(stream) = &mut stream {
            let _ = stream.fail(&failure(Error::Transport, request_id));
        } else if let Some(response) = response {
            let _ = response.fail(&failure(Error::Transport, request_id));
        }
    }
    result
}

/// What an answer, or an event of a streamed one, says to a request without a `cache_salt`: the
/// fields below and no other. How many of its prompt's tokens the machine had kept tells of an
/// earlier prompt, so only a request with a `cache_salt` hears it. Whether something was left out.
fn untold(answer: &mut serde_json::Value) -> bool {
    const ANSWER: [&str; 8] = [
        "id",
        "object",
        "created",
        "model",
        "system_fingerprint",
        "choices",
        "usage",
        "error",
    ];
    const USAGE: [&str; 4] = [
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "completion_tokens_details",
    ];
    let keep = |fields: &mut serde_json::Map<String, serde_json::Value>, said: &[&str]| {
        let all = fields.len();
        fields.retain(|name, _| said.contains(&name.as_str()));
        fields.len() < all
    };
    let Some(answer) = answer.as_object_mut() else {
        return false;
    };
    let less = keep(answer, &ANSWER);
    let usage = answer.get_mut("usage").and_then(|u| u.as_object_mut());
    usage.is_some_and(|usage| keep(usage, &USAGE)) || less
}

pub fn failure(error: Error, request_id: RequestId) -> starlings_protocol::WireError {
    use starlings_protocol::ErrorDetailCode as Code;
    let code = match error {
        Error::Invalid => Code::InvalidRequest,
        Error::Denied => Code::Forbidden,
        Error::Expired => Code::DeadlineExceeded,
        Error::Replay | Error::ReplayExpired => Code::StaleEpoch,
        Error::Capacity | Error::Busy => Code::CapacityUnavailable,
        Error::Transport => Code::WorkerLost,
        _ => Code::Internal,
    };
    starlings_protocol::WireError {
        error: starlings_protocol::ErrorDetail {
            code,
            message: "Generation stopped before completion".into(),
            request_id,
            retryable: false,
        },
    }
}

fn check_response_scope(response: &ClientResponse, chat: &ChatRequest) -> Result<()> {
    if response.scope().action != Action::Infer || response.scope().model.as_str() != chat.model {
        return Err(Error::Denied);
    }
    Ok(())
}

/// Backend completion is not device/process-tree drain. Keep the reservation until
/// a qualified local supervisor confirms cleanup with EnrolledWorker::drained.
pub struct WorkerCompletion {
    pub generation: GenerationId,
    pub invocation: InvocationId,
}

/// Service and profile must already be locally approved and loaded. The worker
/// samples its own monotonic clock under its state lock. No model starts here.
/// None means no Count was accepted and the runtime has no reservations. Close
/// only that connection. Other outcomes retain their cancellation/drain policy;
/// work is never replayed.
pub fn serve_worker(
    service: &mut Service,
    worker: &EnrolledWorker,
    channel: GenerationStream,
) -> Result<Option<WorkerCompletion>> {
    serve_worker_with(service, worker, channel, None, None)
}

/// Apply the approved envelope, complete plan identity and live CPU slot drain.
pub fn serve_worker_qualified(
    service: &mut Service,
    worker: &EnrolledWorker,
    channel: GenerationStream,
    qualification: &crate::routes::Qualification,
) -> Result<Option<WorkerCompletion>> {
    qualification.validate()?;
    serve_worker_with(service, worker, channel, Some(qualification), None)
}
pub fn serve_worker_qualified_guarded(
    service: &mut Service,
    worker: &EnrolledWorker,
    channel: GenerationStream,
    qualification: &crate::routes::Qualification,
    resources: Option<&crate::contribution::ContributionGate>,
) -> Result<Option<WorkerCompletion>> {
    qualification.validate()?;
    serve_worker_with(service, worker, channel, Some(qualification), resources)
}
fn serve_worker_with(
    service: &mut Service,
    worker: &EnrolledWorker,
    mut channel: GenerationStream,
    qualification: Option<&crate::routes::Qualification>,
    resources: Option<&crate::contribution::ContributionGate>,
) -> Result<Option<WorkerCompletion>> {
    let cancel = service.cancellation();
    let mut rejected = false;
    let mut count_accepted = false;
    let mut request_cancel = None;
    let result = (|| {
        let config = service.configuration();
        let profile = worker.profile();
        if config.manifest_digest != profile.manifest
            || config.execution_profile != profile.profile
            || config.executable_sha256 != profile.build
            || config.request_timeout_ms > 60_000
        {
            return Err(Error::Denied);
        }
        let Command::Count { request } = channel.receive_record()? else {
            return Err(Error::Invalid);
        };
        count_accepted = true;
        if qualification.is_some_and(|q| q.admit(request.max_tokens.get()).is_err())
            || resources.is_some_and(|g| g.check().is_err())
        {
            channel.send_record(&Reply::Rejected)?;
            rejected = true;
            return Err(Error::Capacity);
        }
        let request_hash = starlings_protocol::content_hash(request.as_ref())?;
        let prompt_tokens = service.count_prompt(&request).map_err(|_| Error::Invalid)?;
        request_cancel = service.request_cancellation();
        if prompt_tokens
            .checked_add(request.max_tokens.get())
            .is_none_or(|n| n > profile.context_limit)
        {
            channel.send_record(&Reply::Rejected)?;
            rejected = true;
            return Err(Error::Capacity);
        }
        channel.send_record(&Reply::Counted {
            request: request_hash.clone(),
            tokens: prompt_tokens,
        })?;
        drop(request);
        let mut started = None;
        for phase in 0..3 {
            let Command::Apply { request } = channel.receive_record()? else {
                return Err(Error::Invalid);
            };
            let expected = match phase {
                0 => matches!(request.operation, Operation::Prepare { .. }),
                1 => matches!(request.operation, Operation::Commit { .. }),
                _ => matches!(request.operation, Operation::StartRequest { .. }),
            };
            if let (Some(q), Operation::Prepare { plan, .. }) = (qualification, &request.operation)
            {
                q.check_plan(plan)?;
            }
            if let Operation::StartRequest {
                session, request, ..
            } = &request.operation
                && (session.prompt_token_count.get() != prompt_tokens
                    || starlings_protocol::content_hash(request.as_ref())? != request_hash)
            {
                return Err(Error::Denied);
            }
            if !expected {
                return Err(Error::Invalid);
            }
            let applied = || worker.apply(&channel, &request);
            let replay = if let Some(gate) = resources {
                gate.with_eligible(applied)?
            } else {
                applied()?
            };
            if replay {
                return Err(Error::Replay);
            }
            channel.send_record(&Reply::Applied {
                request: request.request_id,
            })?;
            if let Operation::StartRequest {
                session,
                invocation_id,
                request,
            } = request.operation
            {
                started = Some((session.generation_id, invocation_id, request));
            }
        }
        let (generation, invocation, request) = started.ok_or(Error::Invalid)?;
        thread::scope(|threads| {
            let (sender, receiver) = mpsc::sync_channel(1);
            let watch = channel.watch();
            let producer_watch = watch.clone();
            let producer = threads.spawn(move || {
                service.generate(&request, |bytes| {
                    let text = std::str::from_utf8(bytes)
                        .map_err(|_| starlings_adapters::service::Error::Invalid)?;
                    let mut offset = 0;
                    while offset < text.len() {
                        let end = text.floor_char_boundary((offset + FRAGMENT).min(text.len()));
                        let mut reply = Reply::Fragment {
                            text: text[offset..end].into(),
                            end: end == text.len(),
                        };
                        let deadline = Instant::now() + Duration::from_secs(2);
                        loop {
                            if producer_watch.check().is_err() || Instant::now() >= deadline {
                                return Err(starlings_adapters::service::Error::Cancelled);
                            }
                            match sender.try_send(reply) {
                                Ok(()) => break,
                                Err(mpsc::TrySendError::Full(value)) => reply = value,
                                Err(_) => {
                                    return Err(starlings_adapters::service::Error::Cancelled);
                                }
                            }
                            thread::sleep(Duration::from_millis(1));
                        }
                        offset = end;
                    }
                    Ok(())
                })?;
                if qualification.is_some() {
                    service.confirm_request_idle()?;
                }
                Ok::<(), starlings_adapters::service::Error>(())
            });
            let mut producer = Some(producer);
            let result = (|| {
                loop {
                    let Command::Poll {
                        generation: requested,
                    } = channel.receive_record()?
                    else {
                        return Err(Error::Invalid);
                    };
                    if requested != generation {
                        return Err(Error::Denied);
                    }
                    if let Some(gate) = resources {
                        gate.maintain()?;
                    }
                    // Take only the short local queue operation under the output fence.
                    let event = worker.with_output(&channel, generation, || receiver.try_recv())?;
                    let reply = match event {
                        Ok(reply) => reply,
                        Err(mpsc::TryRecvError::Empty) => Reply::Pending,
                        Err(mpsc::TryRecvError::Disconnected) => {
                            producer
                                .take()
                                .ok_or(Error::Invalid)?
                                .join()
                                .map_err(|_| Error::Transport)?
                                .map_err(|_| Error::Transport)?;
                            channel.send_record(&Reply::Finished)?;
                            return Ok(WorkerCompletion {
                                generation,
                                invocation,
                            });
                        }
                    };
                    channel.send_record(&reply)?;
                }
            })();
            if result.is_err() {
                watch.cancel();
                if let Some(control) = &request_cancel {
                    let _ = control.cancel();
                } else {
                    let _ = cancel.cancel();
                }
            }
            drop(receiver);
            // Scoped join observes the backend result before the runtime can be reused.
            if let Some(producer) = producer {
                let _ = producer.join();
            }
            result
        })
    })();
    if !count_accepted
        && matches!(
            result,
            Err(Error::Transport | Error::Invalid | Error::Capacity)
        )
        && worker.snapshot().is_ok_and(|s| s.reserved_bytes.0 == 0)
    {
        channel.watch().cancel();
        return Ok(None);
    }
    if result.is_err() && !rejected {
        if let Some(control) = &request_cancel {
            let _ = control.cancel();
        } else {
            let _ = cancel.cancel();
        }
    }
    channel.watch().cancel();
    let withdrawn = worker.withdraw(&channel);
    match result {
        Ok(done) => {
            withdrawn?;
            Ok(Some(done))
        }
        Err(error) => Err(error),
    }
}
