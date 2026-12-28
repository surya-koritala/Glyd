//! Explicit local qualification and fixed routes. Evidence is reviewed local policy,
//! not an attestation supplied by a worker or inferred from service readiness.
use serde::{Deserialize, Serialize};
use starlings_adapters::service::{ServiceApi, ServiceConfig};
use starlings_core::routing::WarmReplica;
use starlings_protocol::{Digest, FixtureMode, PlacementPlan, Version};
use starlings_security::Error;
use std::net::SocketAddr;
type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qualification {
    pub version: Version,
    pub fixture: bool,
    pub os: String,
    pub architecture: String,
    pub device_kind: String,
    pub target: Digest,
    pub loading_bytes: starlings_protocol::Decimal,
    pub model_layer_count: u32,
    pub boundary_profile: String,
    pub request_drain_profile: String,
    pub configuration: Digest,
    pub replica: WarmReplica,
    pub max_output_tokens: u32,
    pub memory_qualified: bool,
    pub exact_count_qualified: bool,
    pub request_drain_qualified: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_threads: Option<u32>,
}
impl Qualification {
    pub fn validate(&self) -> Result<()> {
        self.replica.validate().map_err(|_| Error::Invalid)?;
        if (self.fixture && !cfg!(feature = "test-backend"))
            || !matches!(self.os.as_str(), "macos" | "linux" | "windows")
            || !matches!(self.architecture.as_str(), "aarch64" | "x86_64")
            || self.replica.pool != "host"
            || self.device_kind != "cpu"
            || self.replica.backend.len() > 128
            || !self.replica.profile.bytes().all(|b| b.is_ascii_graphic())
            || self.replica.max_sessions != 1
            || !self.replica.accepting
            || !self.memory_qualified
            || !self.exact_count_qualified
            || !self.request_drain_qualified
            || self.max_output_tokens == 0
            || self.max_output_tokens >= self.replica.context_limit
            || self.replica.measured_request_ms > 60_000
            || self.loading_bytes.0 < self.replica.request_bytes
            || !(1..=4096).contains(&self.model_layer_count)
            || self.boundary_profile.is_empty()
            || self.boundary_profile.len() > 128
            || !self.boundary_profile.bytes().all(|b| b.is_ascii_graphic())
            || self.request_drain_profile != "slots-idle-v1"
            || self.configuration.as_str().bytes().all(|b| b == b'0')
            || self.target.as_str().bytes().all(|b| b == b'0')
            || self.cpu_threads.is_some_and(|n| !(1..=4096).contains(&n))
        {
            return Err(Error::Denied);
        }
        Ok(())
    }
    pub fn admit(&self, output: u32) -> Result<()> {
        if output > self.max_output_tokens {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    pub fn check_plan(&self, plan: &PlacementPlan) -> Result<()> {
        let q = &self.replica;
        let [stage] = plan.stages.as_slice() else {
            return Err(Error::Denied);
        };
        if plan.mode != starlings_protocol::PlacementPlanMode::WholeRequest
            || plan.manifest_digest != q.manifest
            || plan.execution_profile != q.profile
            || plan.model_layer_count.get() != self.model_layer_count
            || plan.boundary_profile != self.boundary_profile
            || plan.max_sessions.get() != 1
            || plan.context_limit.get() != q.context_limit
            || stage.node_id != q.node
            || stage.device_id != "cpu"
            || stage.backend_id != q.backend
            || stage.backend_build_digest != q.build
            || stage.memory_pool_id != q.pool
            || stage.reserved_bytes()? != q.request_bytes
        {
            return Err(Error::Denied);
        }
        Ok(())
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerRoute {
    pub version: Version,
    pub listen: SocketAddr,
    pub service: ServiceConfig,
    pub qualification: Qualification,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleanup: Option<CleanupQualification>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contribution: Option<crate::contribution::CpuContribution>,
}
/// Reviewed local policy for a CPU-only backend that cannot leave allocations
/// in another device or an escaped process. Group absence alone supplies neither assertion.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CleanupQualification {
    pub version: Version,
    pub configuration: Digest,
    pub target: Digest,
    pub evidence: Digest,
    pub scope: String,
    pub no_device_work_reviewed: bool,
    pub no_escaped_children_reviewed: bool,
}
impl CleanupQualification {
    pub fn validate(&self, q: &Qualification) -> Result<()> {
        if self.configuration != q.configuration
            || self.target != q.target
            || self.scope != "posix-cpu-group-v1"
            || q.device_kind != "cpu"
            || !matches!(q.os.as_str(), "linux" | "macos")
            || !self.no_device_work_reviewed
            || !self.no_escaped_children_reviewed
            || self.evidence.as_str().bytes().all(|b| b == b'0')
        {
            return Err(Error::Denied);
        }
        Ok(())
    }
}
impl WorkerRoute {
    pub fn validate(&self, approved: &Digest) -> Result<()> {
        approved_record(self, approved)?;
        self.qualification.validate()?;
        if let Some(policy) = &self.contribution {
            policy.validate(&self.qualification)?;
        }
        if let Some(cleanup) = &self.cleanup {
            cleanup.validate(&self.qualification)?;
        }
        let q = &self.qualification;
        let s = &self.service;
        if s.api != ServiceApi::InputTokensV1
            || !starlings_security::network::local_address(self.listen, true)
            || q.os != std::env::consts::OS
            || q.architecture != std::env::consts::ARCH
            || starlings_adapters::resources::HostSnapshot::collect_memory()
                .qualification_target()
                .as_ref()
                != Some(&q.target)
            || s.digest().map_err(|_| Error::Invalid)? != q.configuration
            || s.manifest_digest != q.replica.manifest
            || s.execution_profile != q.replica.profile
            || s.executable_sha256 != q.replica.build
            || s.request_timeout_ms > 60_000
            || (s.backend_version == "synthetic-v1") != q.fixture
            || s.properties
                .as_ref()
                .is_some_and(|p| p.context_tokens < q.replica.context_limit)
        {
            return Err(Error::Denied);
        }
        s.validate(&q.configuration).map_err(|_| Error::Denied)
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoordinatorRoute {
    pub version: Version,
    pub listen: SocketAddr,
    pub worker_endpoint: SocketAddr,
    pub plan: PlacementPlan,
    pub qualification: Qualification,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replicas: Vec<CoordinatorReplica>,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoordinatorReplica {
    pub worker_endpoint: SocketAddr,
    pub plan: PlacementPlan,
    pub qualification: Qualification,
}
impl CoordinatorReplica {
    pub fn validate(&self) -> Result<()> {
        self.qualification.validate()?;
        starlings_protocol::encode(&self.plan, FixtureMode::Reject)?;
        if !starlings_security::network::local_address(self.worker_endpoint, false) {
            return Err(Error::Denied);
        }
        self.qualification.check_plan(&self.plan)
    }
}
impl CoordinatorRoute {
    pub fn workers(&self) -> Vec<CoordinatorReplica> {
        let mut workers = vec![CoordinatorReplica {
            worker_endpoint: self.worker_endpoint,
            plan: self.plan.clone(),
            qualification: self.qualification.clone(),
        }];
        workers.extend(self.replicas.iter().cloned());
        workers
    }
    pub fn validate(&self, approved: &Digest) -> Result<()> {
        approved_record(self, approved)?;
        if !self.listen.ip().is_loopback()
            || self.replicas.len() >= 64
            || serde_json::to_vec(self)?.len() > 16 * 1024
        {
            return Err(Error::Denied);
        }
        let mut nodes = std::collections::BTreeSet::new();
        let mut endpoints = std::collections::BTreeSet::new();
        for worker in self.workers() {
            worker.validate()?;
            let q = &worker.qualification;
            if !nodes.insert(q.replica.node)
                || !endpoints.insert(worker.worker_endpoint)
                || worker.plan.cluster_id != self.plan.cluster_id
                || q.fixture != self.qualification.fixture
                || q.replica.manifest != self.qualification.replica.manifest
                || q.replica.profile != self.qualification.replica.profile
                || q.replica.context_limit != self.qualification.replica.context_limit
                || q.max_output_tokens != self.qualification.max_output_tokens
            {
                return Err(Error::Denied);
            }
        }
        Ok(())
    }
}
/// One warm `glyd-engine rangeworker` stage owned by a worker daemon (GLY-188). The engine
/// bytes, model path, layer range, launch arguments and its `describe` are all approved here.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageRoute {
    pub version: Version,
    /// The coordinator's per-request generation connection.
    pub listen: SocketAddr,
    /// The adjacent stage's boundaries (or the last stage's tokens) arrive here.
    pub data_listen: SocketAddr,
    pub executable: std::path::PathBuf,
    pub executable_sha256: Digest,
    pub model: std::path::PathBuf,
    /// Content identity of weights, configuration and tokenizer, independent of the model path.
    pub model_files_sha256: Digest,
    pub layers: [u32; 2],
    pub context_tokens: u32,
    pub chunk_tokens: u32,
    pub max_prompt_tokens: u32,
    pub max_output_tokens: u32,
    /// `descriptor_digest` of the engine's `describe` for exactly these arguments.
    pub descriptor: Digest,
    pub execution_profile: String,
    pub boundary_profile: String,
    pub backend_id: String,
    /// Device and pool name the plan uses for this stage, e.g. `cuda:0`.
    pub device_id: String,
    pub engine_bytes_limit: starlings_protocol::Decimal,
    /// #1308: what the plan has this stage hold, for every session together (its weights, every
    /// session's keys and values and its margins: the plan stage's figure but its scratch),
    /// reserved once for the stage within `engine_bytes_limit` when it is placed; each request
    /// then reserves only its own, its scratch. Required (a record without it is refused).
    #[serde(default = "nothing")]
    pub stage_bytes: starlings_protocol::Decimal,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub environment: std::collections::BTreeMap<String, String>,
    /// The approved bytes of the library `GLYD_GPU_LIB` names; required with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_library_sha256: Option<Digest>,
    /// GLY-360: the engine's `--head-rows` on the last stage, room for a drafted step's
    /// per-row tokens (a pipeline's `draft_tokens` + 1 at most). 0: not passed, as before.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub head_rows: u32,
    /// GLY-190: requests the stage serves at once, each in its own engine session (the
    /// engine's `--sessions`, `pipeline::MAX_SESSIONS` at most). Each slot after the first has its
    /// own data listener.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub sessions: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub more_data_listen: Vec<SocketAddr>,
    /// #200: the engine's `--layout` (the plan's level as a layout: `i6`, `i5`, `i4`, `mma`,
    /// `mma12`). Empty: none passed (the directory's own level, or the engine's lossless choice),
    /// as in records approved before levels, so their digests still hold.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub layout: String,
    /// #200: the engine's `--fp8-coded`: an FP8 release's matrices held coded, where the plan
    /// says only that fits.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fp8_coded: bool,
    /// #194: what the stage keeps of a mixture's experts in its computer's memory, as the plan
    /// says (the engine's `--places` and `--host-bytes`). None: its GPU holds them all, as in
    /// records approved before it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kept: Option<crate::cluster_plan::Kept>,
    /// #200: the engine's `--boundary residual`: the stage hands on the residual alone, as a
    /// Mac's always does, in a cluster of Macs and NVIDIA machines. False, as in records approved
    /// before it: what the model's layers hand each other.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub residual: bool,
    /// #1297: the digest of the cluster plan this stage is part of (its level and form, every
    /// stage's layers and the model files), which the stage reports back to the first machine in
    /// its samples (`PLAN_PROFILE`); the coordinator issues it a request only while it says the
    /// plan expected of it (`PipelineRoute::stage_profiles`). None: a stage launched alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<Digest>,
    /// #1310: where this stage's requests connect: the next stage's data listeners, one a session
    /// (the last stage's are the first stage's). The stage tries each before its first request
    /// and says in its samples which it could not reach (`REACH_PROFILE`, `UNREACHED_PROFILE`),
    /// so that the first machine names a closed path before it says READY. Empty: not tried.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reach: Vec<SocketAddr>,
}
/// How a stage's sample says it reached every address of its `StageRoute::reach`.
pub const REACH_PROFILE: &str = "glyd-reach:ok";
/// How a stage's sample says what it has not reached yet: this, then the addresses, by commas.
pub const UNREACHED_PROFILE: &str = "glyd-unreached:";
/// How a stage's sample names the plan it serves (`StageRoute::plan`): this, then the digest.
pub const PLAN_PROFILE: &str = "glyd-plan:";
/// How a stage's sample says what it loaded: this, then `START..END:LAYOUT`, and `:fp8-coded`.
pub const SERVES_PROFILE: &str = "glyd-serves:";
/// The layouts a stage may be launched with (`StageRoute::layout`).
pub const STAGE_LAYOUTS: [&str; 5] = ["mma", "mma12", "i6", "i5", "i4"];
fn nothing() -> starlings_protocol::Decimal {
    starlings_protocol::Decimal(0)
}
fn one() -> u32 {
    1
}
fn is_one(n: &u32) -> bool {
    *n == 1
}
impl StageRoute {
    pub fn validate(&self, approved: &Digest) -> Result<()> {
        approved_record(self, approved)?;
        let [start, end] = self.layers;
        let label =
            |s: &str| !s.is_empty() && s.len() <= 128 && s.bytes().all(|b| b.is_ascii_graphic());
        if !starlings_security::network::local_address(self.listen, false)
            || !starlings_security::network::local_address(self.data_listen, false)
            || self.listen == self.data_listen
            || !self.executable.is_absolute()
            || !self.model.is_absolute()
            || start >= end
            || self.chunk_tokens == 0
            || self.chunk_tokens > self.max_prompt_tokens
            || self.max_output_tokens == 0
            || self
                .max_prompt_tokens
                .checked_add(self.max_output_tokens)
                .is_none_or(|n| n > self.context_tokens)
            || self.engine_bytes_limit.0 == 0
            || self.stage_bytes.0 == 0
            || self.stage_bytes.0 > self.engine_bytes_limit.0
            || self.head_rows > starlings_protocol::MAX_DECODE_ROWS.min(self.chunk_tokens)
            || !(1..=crate::pipeline::MAX_SESSIONS as u32).contains(&self.sessions)
            || self.more_data_listen.len() + 1 != self.sessions as usize
            || self.more_data_listen.iter().any(|&a| {
                !starlings_security::network::local_address(a, false)
                    || a == self.listen
                    || a == self.data_listen
            })
            || ![
                &self.execution_profile,
                &self.boundary_profile,
                &self.backend_id,
                &self.device_id,
            ]
            .into_iter()
            .all(|s| label(s))
            || self.environment.len() > 16
            || self.environment.keys().any(|k| {
                k.is_empty()
                    || k.starts_with("LD_")
                    || k.starts_with("DYLD_")
                    || !k
                        .bytes()
                        .all(|b| b.is_ascii_uppercase() || b == b'_' || b.is_ascii_digit())
            })
            || self.environment.contains_key("GLYD_GPU_LIB") != self.gpu_library_sha256.is_some()
            || !(self.layout.is_empty() || STAGE_LAYOUTS.contains(&self.layout.as_str()))
            || self.kept.is_some_and(|kept| !kept.valid())
            || !self.reach_is_a_stages()
        {
            return Err(Error::Denied);
        }
        Ok(())
    }
    /// #1310: `reach` is none, or a stage's data listeners and nothing else to choose: one per
    /// session, on one address of the local network ranges (as every address of a pipeline's
    /// routes is), at consecutive ports from the first; never this stage's own.
    fn reach_is_a_stages(&self) -> bool {
        let Some(first) = self.reach.first() else {
            return true;
        };
        self.reach.len() == self.sessions as usize
            && first.port() != 0
            && self.reach.iter().enumerate().all(|(s, a)| {
                starlings_security::network::local_address(*a, false)
                    && a.ip() == first.ip()
                    && u32::from(a.port()) == u32::from(first.port()) + s as u32
                    && *a != self.listen
                    && *a != self.data_listen
                    && !self.more_data_listen.contains(a)
            })
    }
    /// The approved launch; nothing loads before `prepare`.
    pub fn arguments(&self) -> Vec<String> {
        let mut arguments = vec![
            "rangeworker".into(),
            "--model".into(),
            self.model.to_string_lossy().into_owned(),
            "--layers".into(),
            format!("{}..{}", self.layers[0], self.layers[1]),
            "--ctx".into(),
            self.context_tokens.to_string(),
            "--chunk".into(),
            self.chunk_tokens.to_string(),
        ];
        // Room for a drafted step's per-row tokens on the last stage (GLY-360).
        if self.head_rows > 0 {
            arguments.extend(["--head-rows".into(), self.head_rows.to_string()]);
        }
        // One engine session for each request served at once (GLY-190).
        if self.sessions > 1 {
            arguments.extend(["--sessions".into(), self.sessions.to_string()]);
        }
        // The plan's level, as every stage of the pipeline loads it (#200).
        if !self.layout.is_empty() {
            arguments.extend(["--layout".into(), self.layout.clone()]);
        }
        if self.fp8_coded {
            arguments.push("--fp8-coded".into());
        }
        // One form of the activations between a Mac's stages and an NVIDIA machine's (#200).
        if self.residual {
            arguments.extend(["--boundary".into(), "residual".into()]);
        }
        // Its experts in the computer's memory, where its layers have any (#194).
        if let Some(kept) = self.kept.filter(|kept| kept.host_bytes > 0) {
            arguments.extend([
                "--places".into(),
                kept.places.to_string(),
                "--host-bytes".into(),
                kept.host_bytes.to_string(),
            ]);
        }
        arguments
    }
}

/// Coordinator route for one approved layer pipeline of two or more stages (GLY-188). The plan is a
/// template: its epoch, ID, times and digest are replaced for each request.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineRoute {
    pub version: Version,
    pub listen: SocketAddr,
    /// #582: where the cluster's other machines pass the requests asked at them. None, or absent
    /// as in records approved before it: they do not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub members: Option<SocketAddr>,
    pub plan: PlacementPlan,
    /// Each stage's generation and data listeners, in plan order.
    pub stages: Vec<PipelineStage>,
    pub chunk_tokens: u32,
    pub max_output_tokens: u32,
    /// The lease each stage holds for one request (at most 60 s, not renewable).
    pub lifetime_ms: u32,
    /// #200: how long a request whose stage is lost after its answer began waits until every
    /// stage serves a plan again, to go on after the tokens made (`pipeline::RESUME_MOST` at
    /// most). 0, or absent as in records approved before it: the request ends at once.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub resume_seconds: u32,
    /// Sampled IDs that end a generation, e.g. the model's EOS tokens.
    pub stop_tokens: Vec<u32>,
    /// GLY-360: guessed tokens after each greedy decode step's own (0: none). Absent in
    /// records approved before it, so their digests still hold.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub draft_tokens: u32,
    /// #1297: for each stage in plan order, the words its sample must carry before a request is
    /// issued to it (`stage::plan_profiles`: the plan check and the layers and layout it loaded).
    /// The coordinator checks them on every request, so a stage that restarts with another plan
    /// is not scheduled. They are the stage's own word: they catch an honest machine given
    /// another plan and an older one without them, not one that says what it does not run.
    /// Empty: no check (a route approved before it).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stage_profiles: Vec<Vec<String>>,
    /// What the cluster's machines answer its API with (`api`). Absent, as in records approved
    /// before it: none asks this coordinator for tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub front: Option<PipelineFront>,
}
/// What a machine that answers the cluster's API is held to by its coordinator.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineFront {
    /// The model as people name it, and its level.
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub level: String,
    /// What it read of the model (`api::words`).
    pub words: Digest,
    /// Every token of a request is below it.
    pub vocabulary: u32,
}
fn is_zero(n: &u32) -> bool {
    *n == 0
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineStage {
    pub endpoint: SocketAddr,
    pub data: SocketAddr,
    /// GLY-190: the stage's data listeners for its further session slots, in slot order;
    /// every stage has as many.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub more_data: Vec<SocketAddr>,
}
impl PipelineRoute {
    pub fn validate(&self, approved: &Digest) -> Result<()> {
        approved_record(self, approved)?;
        starlings_protocol::encode(&self.plan, FixtureMode::Reject)?;
        // Two stages to MAX_STAGES, one route entry a plan stage; only two stages draft (a middle
        // stage predicts its steps from the plan alone).
        let stages = self.plan.stages.len();
        if !self.listen.ip().is_loopback()
            || self
                .members
                .is_some_and(|a| !starlings_security::network::local_address(a, false))
            || self.plan.mode != starlings_protocol::PlacementPlanMode::LayerPipeline
            || !(2..=crate::pipeline::MAX_STAGES).contains(&stages)
            || self.stages.len() != stages
            || (stages > 2 && self.draft_tokens != 0)
            || self.plan.max_sessions.get() != 1
            || self.stages.iter().any(|s| {
                !starlings_security::network::local_address(s.endpoint, false)
                    || !starlings_security::network::local_address(s.data, false)
                    || s.more_data.len() >= crate::pipeline::MAX_SESSIONS
                    || s.more_data.len() != self.stages[0].more_data.len()
                    || s.more_data
                        .iter()
                        .any(|&a| !starlings_security::network::local_address(a, false))
            })
            || self.chunk_tokens == 0
            || self.max_output_tokens == 0
            || self.max_output_tokens >= self.plan.context_limit.get()
            || !(1000..=60_000).contains(&self.lifetime_ms)
            || self.resume_seconds > crate::pipeline::RESUME_MOST
            || self.stop_tokens.len() > 64
            || self.draft_tokens >= starlings_protocol::MAX_DECODE_ROWS
            || !(self.stage_profiles.is_empty() || self.stage_profiles.len() == stages)
            || self
                .stage_profiles
                .iter()
                .any(|p| p.is_empty() || p.len() > 4 || p.iter().any(|w| w.len() > 128))
            || self
                .front
                .as_ref()
                .is_some_and(|f| f.vocabulary == 0 || f.vocabulary >= 1 << 24)
            || serde_json::to_vec(self)?.len() > 16 * 1024
        {
            return Err(Error::Denied);
        }
        Ok(())
    }
}

pub fn approved_record(record: &impl Serialize, approved: &Digest) -> Result<()> {
    if &starlings_protocol::content_hash(record)? == approved {
        Ok(())
    } else {
        Err(Error::Denied)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn qualification_is_explicit_strict_and_bounded() {
        let digest = starlings_protocol::byte_digest(b"synthetic unit fixture, not evidence");
        let mut q = Qualification {
            version: Version,
            fixture: true,
            os: "linux".into(),
            architecture: "aarch64".into(),
            device_kind: "cpu".into(),
            target: digest.clone(),
            loading_bytes: starlings_protocol::Decimal(2048),
            model_layer_count: 24,
            boundary_profile: "whole-request-fixture".into(),
            request_drain_profile: "slots-idle-v1".into(),
            configuration: digest.clone(),
            replica: WarmReplica {
                node: "00000000-0000-4000-8000-000000000001".parse().unwrap(),
                manifest: digest.clone(),
                profile: "fixture-profile".into(),
                backend: "fixture-backend".into(),
                build: digest.clone(),
                pool: "host".into(),
                evidence: digest,
                request_bytes: 1024,
                measured_request_ms: 1,
                context_limit: 128,
                max_sessions: 1,
                accepting: true,
            },
            max_output_tokens: 8,
            memory_qualified: true,
            exact_count_qualified: true,
            request_drain_qualified: true,
            cpu_threads: None,
        };
        assert_eq!(q.validate().is_ok(), cfg!(feature = "test-backend"));
        q.fixture = false;
        q.memory_qualified = false;
        assert!(q.validate().is_err());
        q.memory_qualified = true;
        q.device_kind = "cuda".into();
        assert!(q.validate().is_err());
        q.device_kind = "cpu".into();
        let hash = starlings_protocol::content_hash(&q).unwrap();
        let mut value = serde_json::to_value(&q).unwrap();
        assert!(
            value.get("cpu_threads").is_none(),
            "old absent declaration must not change its digest"
        );
        assert_eq!(value["replica"]["request_bytes"], "1024");
        value["extra"] = serde_json::json!(true);
        assert!(serde_json::from_value::<Qualification>(value).is_err());
        q.max_output_tokens = 128;
        assert!(q.validate().is_err());
        assert!(
            approved_record(&q, &hash).is_err(),
            "approval must cover the whole record"
        );
        q.max_output_tokens = 8;
        let mut cleanup = CleanupQualification {
            version: Version,
            configuration: q.configuration.clone(),
            target: q.target.clone(),
            evidence: starlings_protocol::byte_digest(b"synthetic cleanup fixture"),
            scope: "posix-cpu-group-v1".into(),
            no_device_work_reviewed: true,
            no_escaped_children_reviewed: false,
        };
        assert!(cleanup.validate(&q).is_err());
        let mut policy = crate::contribution::CpuContribution {
            version: Version,
            max_host_bytes: starlings_protocol::Decimal(4096),
            min_free_host_bytes: starlings_protocol::Decimal(0),
            max_cpu_threads: 2,
            max_temperature_c: None,
        };
        assert!(
            policy.validate(&q).is_err(),
            "missing qualified CPU thread count"
        );
        q.cpu_threads = Some(1);
        policy.validate(&q).unwrap();
        policy.max_host_bytes.0 = 3071;
        assert!(policy.validate(&q).is_err());
        policy.max_host_bytes.0 = 4096;
        policy.min_free_host_bytes.0 = u64::MAX;
        assert!(policy.validate(&q).is_err());
        policy.min_free_host_bytes.0 = 0;
        q.cpu_threads = Some(3);
        assert!(policy.validate(&q).is_err());
        q.cpu_threads = Some(1);
        let gate = crate::contribution::ContributionGate::new(policy.clone(), &q).unwrap();
        assert!(gate.check().is_err(), "no initial sample");
        gate.update(starlings_adapters::resources::HostSnapshot::collect_memory())
            .unwrap();
        gate.loading_allowed().unwrap();
        let another = crate::contribution::ContributionGate::new(policy, &q).unwrap();
        another
            .update(starlings_adapters::resources::HostSnapshot::collect_memory())
            .unwrap();
        gate.withdraw();
        assert!(gate.check().is_err());
        assert!(
            gate.update(starlings_adapters::resources::HostSnapshot::collect_memory())
                .is_err()
        );
        assert!(
            another.check().is_ok(),
            "a different owner's gate must remain eligible"
        );
        std::thread::sleep(starlings_adapters::resources::TELEMETRY_TTL);
        assert!(
            another.check().is_err(),
            "reads cannot refresh a five-second-old sample"
        );
        cleanup.no_escaped_children_reviewed = true;
        cleanup.validate(&q).unwrap();
        q.os = "windows".into();
        assert!(cleanup.validate(&q).is_err());
        q.os = "linux".into();
        cleanup.configuration = starlings_protocol::byte_digest(b"other config");
        assert!(cleanup.validate(&q).is_err());
    }
    #[test]
    fn pipeline_records_are_approved_whole_and_bounded() {
        let digest = starlings_protocol::byte_digest(b"synthetic stage record, not evidence");
        // Absolute on every platform; nothing is read from these paths.
        let root = std::env::temp_dir();
        let mut stage = StageRoute {
            version: Version,
            listen: "127.0.0.1:9800".parse().unwrap(),
            data_listen: "127.0.0.1:9801".parse().unwrap(),
            executable: root.join("glyd-engine"),
            executable_sha256: digest.clone(),
            model: root.join("qwen"),
            model_files_sha256: digest.clone(),
            layers: [0, 16],
            context_tokens: 1024,
            chunk_tokens: 32,
            max_prompt_tokens: 768,
            max_output_tokens: 256,
            descriptor: digest.clone(),
            execution_profile: "glyd-range".into(),
            boundary_profile: "qwen35-residual-mlp-bf16".into(),
            backend_id: "glyd-rangeworker".into(),
            device_id: "cuda:0".into(),
            engine_bytes_limit: starlings_protocol::Decimal(1 << 30),
            stage_bytes: starlings_protocol::Decimal(1 << 29),
            environment: [("GLYD_GPU_LIB".into(), "/opt/lib.so".into())].into(),
            gpu_library_sha256: Some(digest.clone()),
            head_rows: 0,
            sessions: 1,
            more_data_listen: vec![],
            layout: String::new(),
            fp8_coded: false,
            residual: false,
            kept: None,
            plan: None,
            reach: vec!["10.0.0.2:9771".parse().unwrap()],
        };
        stage
            .validate(&starlings_protocol::content_hash(&stage).unwrap())
            .unwrap();
        assert_eq!(stage.arguments()[4], "0..16");
        assert!(
            !stage
                .arguments()
                .iter()
                .any(|a| a.starts_with("--layout") || a == "--fp8-coded")
        );
        // (the plan's level as a layout, and an FP8 release coded: on the engine's command line)
        let mut level = stage.clone();
        (level.layout, level.fp8_coded) = ("i5".into(), true);
        level
            .validate(&starlings_protocol::content_hash(&level).unwrap())
            .unwrap();
        assert!(level.arguments().ends_with(&[
            "--layout".into(),
            "i5".into(),
            "--fp8-coded".into()
        ]));
        // (#200: a cluster of Macs and NVIDIA machines hands on the residual alone)
        assert!(!stage.arguments().iter().any(|a| a == "--boundary"));
        let mut beside = stage.clone();
        beside.residual = true;
        beside
            .validate(&starlings_protocol::content_hash(&beside).unwrap())
            .unwrap();
        assert!(
            beside
                .arguments()
                .ends_with(&["--boundary".into(), "residual".into()])
        );
        // (#194: experts in the computer's memory; a stage whose layers have none is told nothing,
        // and one of no places, or of more bytes than a computer has, is not approved)
        let mut experts = stage.clone();
        let kept = |places, host_bytes| Some(crate::cluster_plan::Kept { places, host_bytes });
        experts.kept = kept(12, 1 << 34);
        experts
            .validate(&starlings_protocol::content_hash(&experts).unwrap())
            .unwrap();
        assert!(experts.arguments().ends_with(&[
            "--places".into(),
            "12".into(),
            "--host-bytes".into(),
            "17179869184".into()
        ]));
        experts.kept = kept(12, 0);
        assert_eq!(experts.arguments(), stage.arguments());
        for none in [kept(0, 1), kept(1, u64::MAX)] {
            experts.kept = none;
            let digest = starlings_protocol::content_hash(&experts).unwrap();
            assert!(experts.validate(&digest).is_err());
        }
        assert!(
            stage.validate(&digest).is_err(),
            "approval covers the record"
        );
        for change in 0..13 {
            let mut bad = stage.clone();
            match change {
                0 => bad.max_output_tokens = 257,
                // (#1308: a stage held once that is more than the machine has)
                8 => bad.stage_bytes = starlings_protocol::Decimal((1 << 30) + 1),
                // (#1310: more places to reach than sessions, or a place no one listens at, or
                // one outside the local network ranges, or this stage's own listener)
                9 => bad.reach.push("10.0.0.2:9772".parse().unwrap()),
                10 => bad.reach = vec!["0.0.0.0:9771".parse().unwrap()],
                11 => bad.reach = vec!["8.8.8.8:9771".parse().unwrap()],
                12 => bad.reach = vec!["127.0.0.1:9801".parse().unwrap()],
                6 => bad.layout = "hb".into(),
                7 => bad.layout = "i5 --model /x".into(),
                1 => bad.listen = "8.8.8.8:9800".parse().unwrap(),
                2 => bad.model = "relative".into(),
                3 => bad.gpu_library_sha256 = None,
                4 => {
                    bad.environment
                        .insert("LD_PRELOAD".into(), "/tmp/x.so".into());
                }
                _ => {
                    bad.environment.insert("lower".into(), String::new());
                }
            }
            assert!(
                bad.validate(&starlings_protocol::content_hash(&bad).unwrap())
                    .is_err(),
                "{change}"
            );
        }
        stage.chunk_tokens = 0;
        assert!(
            stage
                .validate(&starlings_protocol::content_hash(&stage).unwrap())
                .is_err()
        );
    }
}
