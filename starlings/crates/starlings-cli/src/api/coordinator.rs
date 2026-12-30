//! What the coordinator's own listener takes: a chat, whose template and tokens the first stage
//! makes, or the tokens themselves, which another machine of the cluster made of its client's
//! request (`tokens`), and the question what is served here.
use crate::{
    inference::{Passed, chat_of},
    routes::PipelineRoute,
};
use serde::{Deserialize, Serialize};
use starlings_protocol::{ChatRequest, TokenIds};
use starlings_security::{
    Action, ClientAdmission, ClientResponse, Error, GenerationBinding, IncomingClient, Scope,
    tokens::{
        FRONT_PATH, Fault, MOST_ID, PassedTokens, Served, TOKENS_PATH, Why, is_id, is_record,
    },
};

type Result<T> = std::result::Result<T, Error>;

/// What is asked of a run of the stages.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "form", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Asked {
    Chat {
        chat: Box<ChatRequest>,
    },
    /// (what its `made` was is said beside it, as of a chat that goes on)
    Tokens {
        ask: Box<PassedTokens>,
    },
}
impl Asked {
    pub fn tokens(&self) -> Option<&PassedTokens> {
        match self {
            Self::Chat { .. } => None,
            Self::Tokens { ask } => Some(ask),
        }
    }
    pub fn chat(&self) -> Option<&ChatRequest> {
        match self {
            Self::Chat { chat } => Some(chat),
            Self::Tokens { .. } => None,
        }
    }
    pub fn model(&self) -> &str {
        match self {
            Self::Chat { chat } => &chat.model,
            Self::Tokens { ask } => ask.model.as_str(),
        }
    }
    /// What the client named its requests' scope by, beside its token (`cache_salt`).
    pub fn salt(&self) -> Option<&str> {
        match self {
            Self::Chat { chat } => chat.cache_salt.as_deref(),
            Self::Tokens { ask } => ask.cache_salt.as_deref(),
        }
    }
    /// The request as a stage is told it, which has the scope in the salt's place.
    pub fn without_salt(&self) -> Self {
        let mut asked = self.clone();
        match &mut asked {
            Self::Chat { chat } => chat.cache_salt = None,
            Self::Tokens { ask } => ask.cache_salt = None,
        }
        asked
    }
    /// The tokens that end a run: the request's own, or the route's.
    pub fn ends<'a>(&'a self, route: &'a PipelineRoute) -> &'a [u32] {
        self.tokens().map_or(&route.stop_tokens, |ask| &ask.ends)
    }
    pub fn temperature(&self) -> f64 {
        match self {
            Self::Chat { chat } => chat.temperature.unwrap_or(0.0),
            Self::Tokens { ask } => ask.temperature,
        }
    }
    /// How the last stage draws.
    pub fn sampling(&self) -> Result<starlings_protocol::Sampling> {
        let bounded = |n| starlings_protocol::BoundedU32::new(n).map_err(|_| Error::Invalid);
        let (top_p, top_k, min_p) = match self {
            Self::Chat { chat } => (chat.top_p.unwrap_or(1.0), None, None),
            Self::Tokens { ask } => (ask.top_p, Some(ask.top_k), Some(ask.min_p)),
        };
        Ok(starlings_protocol::Sampling {
            profile: "sample-v1".into(),
            temperature: self.temperature(),
            top_p,
            seed: match self {
                Self::Chat { chat } => chat.seed.ok_or(Error::Invalid)?,
                Self::Tokens { ask } => bounded(ask.seed)?,
            },
            top_k: top_k
                .map(starlings_protocol::BoundedU32::new)
                .transpose()
                .map_err(|_| Error::Invalid)?,
            min_p,
        })
    }
}

/// A request the listener admitted.
pub(crate) enum Admitted {
    Chat(ChatRequest, Passed),
    Tokens(PassedTokens),
    /// What is served here?
    Front,
    /// A record of the cluster (`api::record`), by its path.
    Record(String),
}

/// Admits a request to the pipeline's API: its token first, before its body is read.
pub(crate) fn admit(
    incoming: IncomingClient,
    admission: &ClientAdmission,
    binding: &GenerationBinding,
    route: &PipelineRoute,
) -> Result<(Admitted, ClientResponse)> {
    let mut came = None;
    let scope = Scope {
        model: binding.model.clone(),
        action: Action::Infer,
    };
    let (_, response) = incoming.prepare_with_reasons(admission, &scope, |request| {
        came = Some(match (request.method.as_str(), request.path.as_str()) {
            ("GET", FRONT_PATH) => Ok(Admitted::Front),
            ("GET", path) if is_record(path) => Ok(Admitted::Record(path.into())),
            ("POST", TOKENS_PATH) => {
                taken(&request.body, route, crate::app::release()).map(Admitted::Tokens)
            }
            _ => {
                let (chat, passed) = chat_of(request, binding, true)?;
                Ok(Admitted::Chat(chat, passed))
            }
        });
        Ok(())
    })?;
    match came.ok_or(Error::Invalid)? {
        Ok(came) => Ok((came, response)),
        Err(fault) => {
            let _ = response.refuse(&fault);
            Err(Error::Invalid)
        }
    }
}

/// What the coordinator serves, `waits`: why it runs nothing now.
pub(crate) fn served(route: &PipelineRoute, waits: Option<Fault>) -> Option<Served> {
    let front = route.front.as_ref()?;
    Some(Served {
        release: crate::app::release().into(),
        model: route.plan.manifest_digest.clone(),
        words: front.words.clone(),
        context: route.plan.context_limit.get(),
        vocabulary: front.vocabulary,
        waits,
    })
}

/// A release or a file's digest from another machine, as this one says it: cut short, and with
/// nothing in it that writes to a terminal.
fn shown(text: &str, most: usize) -> String {
    text.chars()
        .take(most)
        .flat_map(char::escape_default)
        .collect()
}

/// The run a request's body asks for, held to what this coordinator serves. `release`: this
/// program's. A machine of another release is told so before anything else of its body is read:
/// its fields may be others.
pub(crate) fn taken(
    body: &serde_json::Value,
    route: &PipelineRoute,
    release: &str,
) -> std::result::Result<PassedTokens, Fault> {
    let theirs = body["release"].as_str().unwrap_or("");
    if theirs != release {
        return Err(Fault::new(
            Why::Differs,
            format!(
                "the machine asked runs Glyd {} and the coordinator Glyd {release}; a cluster runs \
                 one release, so install the same one on both",
                shown(theirs, 40)
            ),
        ));
    }
    let front = route.front.as_ref().ok_or_else(|| {
        Fault::new(
            Why::Failed,
            "its coordinator was started without the model's files",
        )
    })?;
    let ask: PassedTokens = serde_json::from_value(body.clone()).map_err(|_| {
        Fault::new(
            Why::Invalid,
            "the machine asked sent a request with a field missing or damaged",
        )
    })?;
    let model = &route.plan.manifest_digest;
    for (what, theirs, ours) in [
        ("files of the model", &ask.model, model),
        (
            "revision of the model's tokenizer, chat template or settings",
            &ask.words,
            &front.words,
        ),
    ] {
        if theirs != ours {
            let short = |d: &starlings_protocol::Digest| d.as_str()[..12].to_owned();
            return Err(Fault::new(
                Why::Differs,
                format!(
                    "the machine asked has another {what} ({}) than the coordinator ({}); fetch \
                     the model again on the one that is out of date",
                    short(theirs),
                    short(ours)
                ),
            ));
        }
    }
    let invalid = |words: String| Err(Fault::new(Why::Invalid, words));
    if !is_id(&ask.id) {
        return invalid(format!(
            "a reply's id is {MOST_ID} letters, digits, - and _ at most"
        ));
    }
    let context = route.plan.context_limit.get();
    if ask.prompt.is_empty() || ask.most == 0 {
        return invalid("a run needs a prompt, and one token to make at least".into());
    }
    let lists: [&[u32]; 3] = [&ask.prompt, &ask.made, &ask.ends];
    if let Some(id) = lists
        .into_iter()
        .flatten()
        .find(|&&t| t >= front.vocabulary)
    {
        return invalid(format!(
            "token {id} is not one of the model's ({} tokens)",
            front.vocabulary
        ));
    }
    let tokens = (ask.prompt.len() + ask.made.len()) as u64 + u64::from(ask.most);
    if tokens > u64::from(context) {
        return invalid(format!(
            "the request has {tokens} tokens with its reply, and the cluster runs the model with a \
             context of {context}"
        ));
    }
    if ask.cache_salt.as_deref() == Some("") {
        return invalid("`cache_salt` must be a string that is not empty".into());
    }
    if ask.ends.len() > MOST_ENDS {
        return invalid(format!("a run ends at one of {MOST_ENDS} tokens at most"));
    }
    if !(0.0..=2.0).contains(&ask.temperature)
        || !(ask.top_p > 0.0 && ask.top_p <= 1.0)
        || !(0.0..=1.0).contains(&ask.min_p)
        || ask.top_k >= 1 << 24
        || ask.seed > i32::MAX as u32
    {
        return invalid(
            "a cluster takes temperature from 0 to 2, top_p above 0 and to 1, and min_p from 0 to 1"
                .into(),
        );
    }
    Ok(ask)
}
/// The tokens a run may end at.
const MOST_ENDS: usize = 64;

/// The most tokens the next run of a request makes: its own, and what one lease has the time for.
/// The machine that asks goes on after them.
pub(crate) fn most(ask: &PassedTokens, route: &PipelineRoute) -> u32 {
    ask.most.min(route.max_output_tokens)
}

/// `made` taken out of a request, whose run is told of it beside it.
pub(crate) fn apart(mut ask: PassedTokens) -> (Asked, Vec<u32>) {
    let made = std::mem::take(&mut ask.made);
    let TokenIds(made) = made;
    (Asked::Tokens { ask: Box::new(ask) }, made)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routes::PipelineFront;

    fn route() -> PipelineRoute {
        let plan: starlings_protocol::PlacementPlan = starlings_protocol::decode(
            include_bytes!("../../../../examples/placement-plan.json"),
            starlings_protocol::FixtureMode::Simulation,
        )
        .unwrap();
        PipelineRoute {
            version: starlings_protocol::Version,
            listen: "127.0.0.1:0".parse().unwrap(),
            members: None,
            plan,
            stages: vec![],
            chunk_tokens: 4,
            max_output_tokens: 16,
            lifetime_ms: 30_000,
            stop_tokens: vec![7],
            draft_tokens: 0,
            stage_profiles: vec![],
            resume_seconds: 0,
            front: Some(PipelineFront {
                name: "a/b".into(),
                level: "penguin".into(),
                words: starlings_protocol::byte_digest(b"words"),
                vocabulary: 100,
            }),
        }
    }
    fn body(route: &PipelineRoute) -> serde_json::Value {
        let ask = PassedTokens {
            release: "1.2.3".into(),
            model: route.plan.manifest_digest.clone(),
            words: route.front.as_ref().unwrap().words.clone(),
            id: "chatcmpl-1".into(),
            prompt: vec![1, 2, 3].into(),
            made: vec![4].into(),
            most: 20,
            ends: vec![9],
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            min_p: 0.05,
            seed: 3,
            cache_salt: Some("a".into()),
        };
        serde_json::to_value(ask).unwrap()
    }
    #[test]
    fn a_run_is_held_to_what_is_served_here() {
        let route = route();
        let good = body(&route);
        let ask = taken(&good, &route, "1.2.3").unwrap();
        assert_eq!(most(&ask, &route), 16);
        let (asked, made) = apart(ask);
        assert_eq!((made, asked.ends(&route)), (vec![4], &[9][..]));
        assert!(asked.tokens().unwrap().made.is_empty());
        // (the scope is the coordinator's to name: a stage is not told the salt)
        let told = asked.without_salt();
        assert_eq!((asked.salt(), told.salt()), (Some("a"), None));
        assert_eq!(
            told.tokens().unwrap().prompt,
            asked.tokens().unwrap().prompt
        );
        let sampling = asked.sampling().unwrap();
        assert_eq!(
            (sampling.temperature, sampling.top_p, sampling.min_p),
            (0.7, 0.9, Some(0.05))
        );
        assert_eq!(sampling.top_k.map(|k| k.get()), Some(40));
        let ids = |ids: &[u32]| serde_json::to_value(TokenIds::from(ids)).unwrap();
        let context = route.plan.context_limit.get();
        for (field, value, words) in [
            ("prompt", ids(&[]), "needs a prompt"),
            ("most", 0.into(), "needs a prompt"),
            ("most", context.into(), "context of"),
            ("prompt", ids(&[1, 100]), "token 100 is not"),
            ("made", ids(&[101]), "token 101 is not"),
            ("ends", serde_json::json!([102]), "token 102 is not"),
            ("ends", serde_json::json!(vec![1; 65]), "64 tokens at most"),
            ("temperature", 2.5.into(), "temperature"),
            ("temperature", (-0.1).into(), "temperature"),
            ("top_p", 0.0.into(), "top_p"),
            ("top_p", 1.1.into(), "top_p"),
            ("min_p", 1.1.into(), "min_p"),
            ("top_k", (1 << 24).into(), "min_p"),
            ("seed", (1u32 << 31).into(), "min_p"),
            ("prompt", "AAA".into(), "missing or damaged"),
            ("prompt", 5.into(), "missing or damaged"),
            (
                "cache_salt",
                "".into(),
                "must be a string that is not empty",
            ),
            ("cache_salt", 5.into(), "missing or damaged"),
            ("another", 5.into(), "missing or damaged"),
            ("id", "".into(), "a reply's id is"),
            ("id", "a/../b".into(), "a reply's id is"),
            ("id", "a\u{1b}[2J".into(), "a reply's id is"),
            ("id", "a".repeat(65).into(), "a reply's id is"),
        ] {
            let mut bad = good.clone();
            bad[field] = value.clone();
            let fault = taken(&bad, &route, "1.2.3").unwrap_err();
            assert_eq!(fault.why, Why::Invalid, "{field} {value}");
            assert!(fault.words.contains(words), "{}", fault.words);
        }
    }
    /// Two releases, two revisions of one release's files, and a coordinator that holds nobody to
    /// anything: none of them runs a token.
    #[test]
    fn another_release_or_revision_is_refused_by_name() {
        let mut route = route();
        let good = body(&route);
        // (of another release, whose fields are others too)
        let mut other = good.clone();
        other["later"] = 1.into();
        other["release"] = "9.9.9\u{1b}[2J".into();
        let fault = taken(&other, &route, "1.2.3").unwrap_err();
        assert_eq!(fault.why, Why::Differs);
        assert!(fault.words.contains("Glyd 9.9.9"), "{}", fault.words);
        assert!(fault.words.contains("Glyd 1.2.3"), "{}", fault.words);
        assert!(!fault.words.contains('\u{1b}'));
        for field in ["model", "words"] {
            let mut other = good.clone();
            other[field] = starlings_protocol::byte_digest(b"other").as_str().into();
            let fault = taken(&other, &route, "1.2.3").unwrap_err();
            assert_eq!(fault.why, Why::Differs, "{field}");
            assert!(fault.words.contains("fetch the model again"));
        }
        assert_eq!(
            served(&route, None).unwrap().words,
            route.front.take().unwrap().words
        );
        assert_eq!(taken(&good, &route, "1.2.3").unwrap_err().why, Why::Failed);
        assert_eq!(served(&route, None), None);
    }
}
