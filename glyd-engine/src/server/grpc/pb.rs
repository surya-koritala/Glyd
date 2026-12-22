//! The messages of the gRPC services (src/server/grpc.rs), written by hand from the services' published schemas and encoded by `prost`: a field here has the number and
//! the type its schema gives it, which is all that is on the wire. A field the server has no use for is left out (a reader passes over the numbers it does not know), but for those a
//! request must be refused for: these are here so that they are seen.

use std::collections::HashMap;

/// A message whose fields nobody here reads: seen to be there, and no more.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct Seen {}

/// `google.protobuf.Struct`, as far as whether it holds a key.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct Struct {
    #[prost(map = "string, message", tag = "1")]
    pub fields: HashMap<String, Seen>,
}

#[derive(Clone, PartialEq, ::prost::Message)]
pub struct TokenIds {
    #[prost(uint32, repeated, tag = "1")]
    pub ids: Vec<u32>,
}

/// `grpc.health.v1`.
pub mod health {
    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct Request {
        #[prost(string, tag = "1")]
        pub service: String,
    }

    pub const SERVING: i32 = 1;
    pub const NOT_SERVING: i32 = 2;
    pub const SERVICE_UNKNOWN: i32 = 3;

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct Response {
        #[prost(int32, tag = "1")]
        pub status: i32,
    }
}

/// Package `vllm`: the services `Inference` and `Control` of vLLM's gRPC server.
pub mod vllm {
    use super::{HashMap, Seen, Struct, TokenIds};

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct GenerateRequest {
        #[prost(string, tag = "1")]
        pub request_id: String,
        #[prost(string, tag = "2")]
        pub model: String,
        #[prost(oneof = "Prompt", tags = "3, 4")]
        pub prompt: Option<Prompt>,
        #[prost(float, optional, tag = "5")]
        pub temperature: Option<f32>,
        #[prost(message, optional, tag = "6")]
        pub sampling: Option<RandomSampling>,
        #[prost(message, optional, tag = "7")]
        pub decoding: Option<DecodingParameters>,
        #[prost(message, optional, tag = "8")]
        pub stopping: Option<StoppingCriteria>,
        #[prost(message, optional, tag = "9")]
        pub response: Option<ResponseOptions>,
        #[prost(message, optional, tag = "10")]
        pub kv: Option<KvCacheParameters>,
        #[prost(uint32, tag = "11")]
        pub truncate_prompt_tokens: u32,
        #[prost(int32, tag = "12")]
        pub priority: i32,
        #[prost(message, repeated, tag = "14")]
        pub media: Vec<Seen>,
        #[prost(string, tag = "15")]
        pub lora_name: String,
        #[prost(bool, optional, tag = "16")]
        pub watermarking: Option<bool>,
        #[prost(message, optional, tag = "18")]
        pub engine_reasoning_gate: Option<ReasoningGate>,
    }

    #[derive(Clone, PartialEq, ::prost::Oneof)]
    pub enum Prompt {
        #[prost(string, tag = "3")]
        Text(String),
        #[prost(message, tag = "4")]
        TokenIds(TokenIds),
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ReasoningGate {
        #[prost(bool, optional, tag = "1")]
        pub reasoning_ended: Option<bool>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct RandomSampling {
        #[prost(uint32, tag = "1")]
        pub num_sequences: u32,
        #[prost(uint32, optional, tag = "2")]
        pub top_k: Option<u32>,
        #[prost(float, optional, tag = "3")]
        pub top_p: Option<f32>,
        #[prost(float, optional, tag = "4")]
        pub min_p: Option<f32>,
        #[prost(int64, optional, tag = "5")]
        pub seed: Option<i64>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct DecodingParameters {
        #[prost(float, tag = "1")]
        pub presence_penalty: f32,
        #[prost(float, tag = "2")]
        pub frequency_penalty: f32,
        #[prost(float, tag = "3")]
        pub repetition_penalty: f32,
        #[prost(map = "uint32, float", tag = "4")]
        pub logit_bias: HashMap<u32, f32>,
        #[prost(uint32, repeated, tag = "5")]
        pub allowed_token_ids: Vec<u32>,
        #[prost(oneof = "OldForm", tags = "6, 7, 8, 9, 10, 11")]
        pub legacy_structured_output: Option<OldForm>,
        #[prost(message, repeated, tag = "12")]
        pub bad_words_token_ids: Vec<TokenIds>,
        #[prost(message, optional, tag = "13")]
        pub structured_output: Option<StructuredOutput>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct Choices {
        #[prost(string, repeated, tag = "1")]
        pub choices: Vec<String>,
    }

    /// The forms as the schema first had them, in the message itself.
    #[derive(Clone, PartialEq, ::prost::Oneof)]
    pub enum OldForm {
        #[prost(string, tag = "6")]
        Json(String),
        #[prost(string, tag = "7")]
        Regex(String),
        #[prost(message, tag = "8")]
        Choice(Choices),
        #[prost(string, tag = "9")]
        Grammar(String),
        #[prost(bool, tag = "10")]
        JsonObject(bool),
        #[prost(string, tag = "11")]
        StructuralTag(String),
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct StructuredOutput {
        #[prost(oneof = "Form", tags = "1, 2, 3, 4, 5, 6")]
        pub kind: Option<Form>,
    }

    #[derive(Clone, PartialEq, ::prost::Oneof)]
    pub enum Form {
        #[prost(string, tag = "1")]
        Json(String),
        #[prost(string, tag = "2")]
        Regex(String),
        #[prost(message, tag = "3")]
        Choice(Choices),
        #[prost(string, tag = "4")]
        Grammar(String),
        #[prost(bool, tag = "5")]
        JsonObject(bool),
        #[prost(string, tag = "6")]
        StructuralTag(String),
    }

    impl From<OldForm> for Form {
        fn from(f: OldForm) -> Form {
            match f {
                OldForm::Json(x) => Form::Json(x),
                OldForm::Regex(x) => Form::Regex(x),
                OldForm::Choice(x) => Form::Choice(x),
                OldForm::Grammar(x) => Form::Grammar(x),
                OldForm::JsonObject(x) => Form::JsonObject(x),
                OldForm::StructuralTag(x) => Form::StructuralTag(x),
            }
        }
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct StoppingCriteria {
        #[prost(uint32, tag = "1")]
        pub max_new_tokens: u32,
        #[prost(uint32, tag = "2")]
        pub min_new_tokens: u32,
        #[prost(uint32, repeated, tag = "3")]
        pub stop_token_ids: Vec<u32>,
        #[prost(string, repeated, tag = "4")]
        pub stop_strings: Vec<String>,
        #[prost(bool, tag = "5")]
        pub include_stop_strings: bool,
        #[prost(bool, tag = "6")]
        pub ignore_eos: bool,
        #[prost(int64, optional, tag = "7")]
        pub thinking_token_budget: Option<i64>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ResponseOptions {
        #[prost(bool, tag = "1")]
        pub prompt_token_ids: bool,
        #[prost(bool, tag = "2")]
        pub prompt_logprobs: bool,
        #[prost(message, optional, tag = "3")]
        pub prompt_candidates: Option<CandidateTokens>,
        #[prost(bool, optional, tag = "4")]
        pub output_text: Option<bool>,
        #[prost(bool, tag = "5")]
        pub output_token_ids: bool,
        #[prost(bool, tag = "6")]
        pub output_logprobs: bool,
        #[prost(message, optional, tag = "7")]
        pub output_candidates: Option<CandidateTokens>,
        #[prost(bool, optional, tag = "8")]
        pub skip_special_tokens: Option<bool>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct KvCacheParameters {
        #[prost(bool, tag = "1")]
        pub bypass_prefix_cache: bool,
        #[prost(string, tag = "2")]
        pub cache_salt: String,
        #[prost(message, optional, tag = "3")]
        pub kv_transfer_params: Option<Struct>,
        #[prost(message, optional, tag = "4")]
        pub ec_transfer_params: Option<Struct>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct CandidateTokens {
        #[prost(oneof = "Select", tags = "1, 2, 3")]
        pub select: Option<Select>,
    }

    #[derive(Clone, PartialEq, ::prost::Oneof)]
    pub enum Select {
        #[prost(uint32, tag = "1")]
        TopN(u32),
        #[prost(message, tag = "2")]
        TokenIds(TokenIds),
        #[prost(bool, tag = "3")]
        All(bool),
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct GenerateResponse {
        #[prost(message, optional, tag = "1")]
        pub prompt_info: Option<PromptInfo>,
        #[prost(message, optional, tag = "2")]
        pub outputs: Option<SequenceOutput>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct SequenceOutput {
        #[prost(uint32, tag = "1")]
        pub index: u32,
        #[prost(string, tag = "2")]
        pub text: String,
        #[prost(uint32, tag = "3")]
        pub num_tokens: u32,
        #[prost(uint32, repeated, tag = "4")]
        pub token_ids: Vec<u32>,
        #[prost(float, repeated, tag = "5")]
        pub logprobs: Vec<f32>,
        #[prost(uint32, repeated, tag = "6")]
        pub ranks: Vec<u32>,
        #[prost(message, repeated, tag = "7")]
        pub candidate_tokens: Vec<Candidates>,
        #[prost(message, optional, tag = "8")]
        pub finish_info: Option<FinishInfo>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct PromptInfo {
        #[prost(uint32, tag = "1")]
        pub num_prompt_tokens: u32,
        #[prost(uint32, repeated, tag = "2")]
        pub token_ids: Vec<u32>,
        #[prost(float, repeated, tag = "3")]
        pub logprobs: Vec<f32>,
        #[prost(uint32, repeated, tag = "4")]
        pub ranks: Vec<u32>,
        #[prost(message, repeated, tag = "5")]
        pub candidate_tokens: Vec<Candidates>,
    }

    pub const LENGTH: i32 = 1;
    pub const STOP: i32 = 2;
    pub const ABORTED: i32 = 3;

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct FinishInfo {
        #[prost(uint32, tag = "1")]
        pub num_output_tokens: u32,
        #[prost(int32, tag = "2")]
        pub finish_reason: i32,
        #[prost(oneof = "StopReason", tags = "3, 4, 5")]
        pub stop_reason: Option<StopReason>,
        #[prost(uint32, optional, tag = "9")]
        pub num_cached_tokens: Option<u32>,
    }

    #[derive(Clone, PartialEq, ::prost::Oneof)]
    pub enum StopReason {
        #[prost(uint32, tag = "3")]
        StopTokenId(u32),
        #[prost(uint32, tag = "4")]
        EosTokenId(u32),
        #[prost(string, tag = "5")]
        StopString(String),
    }

    /// `CandidateTokenInfo`.
    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct Candidates {
        #[prost(message, repeated, tag = "1")]
        pub tokens: Vec<Candidate>,
    }

    /// `CandidateTokenInfo.TokenInfo`.
    #[derive(Clone, Copy, PartialEq, ::prost::Message)]
    pub struct Candidate {
        #[prost(uint32, tag = "1")]
        pub id: u32,
        #[prost(float, tag = "2")]
        pub logprob: f32,
        #[prost(uint32, tag = "3")]
        pub rank: u32,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ServerInfo {
        #[prost(string, tag = "1")]
        pub engine_version: String,
        #[prost(string, tag = "2")]
        pub api_version: String,
        #[prost(string, tag = "3")]
        pub instance_id: String,
        #[prost(message, optional, tag = "4")]
        pub parallelism: Option<Parallelism>,
        #[prost(uint32, tag = "5")]
        pub max_model_len: u32,
        #[prost(uint32, tag = "6")]
        pub kv_block_size: u32,
        #[prost(uint64, tag = "7")]
        pub total_kv_blocks: u64,
        #[prost(uint64, tag = "8")]
        pub max_running_requests: u64,
        #[prost(uint64, tag = "9")]
        pub max_batched_tokens: u64,
        #[prost(uint32, tag = "10")]
        pub max_loras: u32,
        #[prost(string, tag = "12")]
        pub proto_version: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct Parallelism {
        #[prost(uint32, tag = "1")]
        pub tensor_parallel_size: u32,
        #[prost(uint32, tag = "2")]
        pub pipeline_parallel_size: u32,
        #[prost(uint32, tag = "3")]
        pub data_parallel_size: u32,
        #[prost(uint32, tag = "4")]
        pub data_parallel_rank: u32,
        #[prost(uint32, tag = "5")]
        pub decode_context_parallel_size: u32,
        #[prost(uint64, tag = "6")]
        pub world_size: u64,
        #[prost(uint32, tag = "7")]
        pub data_parallel_size_local: u32,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ModelInfo {
        #[prost(string, tag = "1")]
        pub model_id: String,
        #[prost(string, tag = "2")]
        pub served_model_name: String,
        #[prost(string, repeated, tag = "3")]
        pub served_model_aliases: Vec<String>,
        #[prost(bool, tag = "20")]
        pub supports_text_input: bool,
        #[prost(bool, tag = "21")]
        pub supports_token_ids_input: bool,
        #[prost(bool, tag = "22")]
        pub supports_lora: bool,
        #[prost(bool, tag = "23")]
        pub supports_multimodal: bool,
        #[prost(string, tag = "24")]
        pub reasoning_parser: String,
        #[prost(string, tag = "25")]
        pub tool_call_parser: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct AbortRequest {
        #[prost(string, repeated, tag = "1")]
        pub request_ids: Vec<String>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct LoraAdapter {
        #[prost(int64, tag = "1")]
        pub lora_id: i64,
        #[prost(string, tag = "2")]
        pub lora_name: String,
        #[prost(string, tag = "3")]
        pub source_path: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct Loras {
        #[prost(message, repeated, tag = "1")]
        pub adapters: Vec<LoraAdapter>,
    }

    /// `IsPausedResponse` and `IsSleepingResponse`: one word each.
    #[derive(Clone, Copy, PartialEq, ::prost::Message)]
    pub struct Whether {
        #[prost(bool, tag = "1")]
        pub it_is: bool,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct KvEventSources {
        #[prost(message, repeated, tag = "1")]
        pub sources: Vec<KvEventSource>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct KvEventSource {
        #[prost(string, tag = "1")]
        pub transport: String,
        #[prost(string, tag = "2")]
        pub endpoint: String,
        #[prost(string, tag = "3")]
        pub topic: String,
        #[prost(string, tag = "4")]
        pub replay_endpoint: String,
        #[prost(uint32, optional, tag = "5")]
        pub data_parallel_rank: Option<u32>,
        #[prost(string, tag = "6")]
        pub encoding: String,
        #[prost(uint32, tag = "7")]
        pub schema_version: u32,
        #[prost(uint32, tag = "8")]
        pub buffer_steps: u32,
    }
}

/// Packages `vllm.grpc.engine` and `smg.grpc.common`: the service `VllmEngine` that Shepherd Model Gateway (SMG) speaks to a worker.
pub mod smg {
    use super::{HashMap, Seen};

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct GenerateRequest {
        #[prost(string, tag = "1")]
        pub request_id: String,
        #[prost(oneof = "Input", tags = "2, 3")]
        pub input: Option<Input>,
        #[prost(message, optional, tag = "4")]
        pub sampling_params: Option<SamplingParams>,
        #[prost(bool, tag = "5")]
        pub stream: bool,
        #[prost(message, optional, tag = "6")]
        pub kv_transfer_params: Option<Seen>,
        #[prost(message, optional, tag = "7")]
        pub mm_inputs: Option<Seen>,
        #[prost(string, optional, tag = "8")]
        pub kv_transfer_params_json: Option<String>,
        #[prost(int32, optional, tag = "9")]
        pub data_parallel_rank: Option<i32>,
        #[prost(message, optional, tag = "10")]
        pub media_refs: Option<Seen>,
        #[prost(message, repeated, tag = "11")]
        pub extra_mm_inputs: Vec<Seen>,
        #[prost(string, optional, tag = "12")]
        pub ec_transfer_params_json: Option<String>,
        #[prost(string, optional, tag = "14")]
        pub cache_salt: Option<String>,
    }

    #[derive(Clone, PartialEq, ::prost::Oneof)]
    pub enum Input {
        #[prost(message, tag = "2")]
        Tokenized(Tokenized),
        #[prost(string, tag = "3")]
        Text(String),
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct Tokenized {
        #[prost(string, tag = "1")]
        pub original_text: String,
        #[prost(uint32, repeated, tag = "2")]
        pub input_ids: Vec<u32>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct SamplingParams {
        #[prost(float, optional, tag = "1")]
        pub temperature: Option<f32>,
        #[prost(float, tag = "2")]
        pub top_p: f32,
        #[prost(uint32, tag = "3")]
        pub top_k: u32,
        #[prost(float, tag = "4")]
        pub min_p: f32,
        #[prost(float, tag = "5")]
        pub frequency_penalty: f32,
        #[prost(float, tag = "6")]
        pub presence_penalty: f32,
        #[prost(float, tag = "7")]
        pub repetition_penalty: f32,
        #[prost(uint32, optional, tag = "8")]
        pub max_tokens: Option<u32>,
        #[prost(uint32, tag = "9")]
        pub min_tokens: u32,
        #[prost(string, repeated, tag = "10")]
        pub stop: Vec<String>,
        #[prost(uint32, repeated, tag = "11")]
        pub stop_token_ids: Vec<u32>,
        #[prost(bool, tag = "12")]
        pub skip_special_tokens: bool,
        #[prost(bool, tag = "14")]
        pub ignore_eos: bool,
        #[prost(uint32, tag = "15")]
        pub n: u32,
        #[prost(oneof = "Constraint", tags = "16, 17, 18, 19, 20, 21")]
        pub constraint: Option<Constraint>,
        #[prost(int32, optional, tag = "22")]
        pub logprobs: Option<i32>,
        #[prost(int32, optional, tag = "23")]
        pub prompt_logprobs: Option<i32>,
        #[prost(int32, optional, tag = "24")]
        pub seed: Option<i32>,
        #[prost(bool, tag = "25")]
        pub include_stop_str_in_output: bool,
        #[prost(map = "int32, float", tag = "26")]
        pub logit_bias: HashMap<i32, f32>,
        #[prost(int32, optional, tag = "27")]
        pub truncate_prompt_tokens: Option<i32>,
        #[prost(bool, tag = "28")]
        pub grammar_from_first_token: bool,
    }

    #[derive(Clone, PartialEq, ::prost::Oneof)]
    pub enum Constraint {
        #[prost(string, tag = "16")]
        JsonSchema(String),
        #[prost(string, tag = "17")]
        Regex(String),
        #[prost(string, tag = "18")]
        Grammar(String),
        #[prost(string, tag = "19")]
        StructuralTag(String),
        #[prost(bool, tag = "20")]
        JsonObject(bool),
        #[prost(message, tag = "21")]
        Choice(super::vllm::Choices),
    }

    /// A list of token ids with their log-probabilities, the likeliest first.
    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct TopLogProbs {
        #[prost(float, repeated, tag = "1")]
        pub values: Vec<f32>,
        #[prost(uint32, repeated, tag = "2")]
        pub token_ids: Vec<u32>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct OutputLogProbs {
        #[prost(float, repeated, tag = "1")]
        pub token_logprobs: Vec<f32>,
        #[prost(uint32, repeated, tag = "2")]
        pub token_ids: Vec<u32>,
        #[prost(message, repeated, tag = "3")]
        pub top_logprobs: Vec<TopLogProbs>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct InputLogProbs {
        #[prost(message, repeated, tag = "1")]
        pub token_logprobs: Vec<InputLogProb>,
        #[prost(uint32, repeated, tag = "2")]
        pub token_ids: Vec<u32>,
        #[prost(message, repeated, tag = "3")]
        pub top_logprobs: Vec<TopLogProbs>,
    }

    #[derive(Clone, Copy, PartialEq, ::prost::Message)]
    pub struct InputLogProb {
        #[prost(float, optional, tag = "1")]
        pub value: Option<f32>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct GenerateResponse {
        #[prost(oneof = "Response", tags = "1, 2")]
        pub response: Option<Response>,
    }

    #[derive(Clone, PartialEq, ::prost::Oneof)]
    pub enum Response {
        #[prost(message, tag = "1")]
        Chunk(Chunk),
        #[prost(message, tag = "2")]
        Complete(Complete),
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct Chunk {
        #[prost(uint32, repeated, tag = "1")]
        pub token_ids: Vec<u32>,
        #[prost(uint32, tag = "2")]
        pub prompt_tokens: u32,
        #[prost(uint32, tag = "3")]
        pub completion_tokens: u32,
        #[prost(uint32, tag = "4")]
        pub cached_tokens: u32,
        #[prost(message, optional, tag = "5")]
        pub output_logprobs: Option<OutputLogProbs>,
        #[prost(message, optional, tag = "6")]
        pub input_logprobs: Option<InputLogProbs>,
        #[prost(uint32, tag = "7")]
        pub index: u32,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct Complete {
        #[prost(uint32, repeated, tag = "1")]
        pub output_ids: Vec<u32>,
        #[prost(string, tag = "2")]
        pub finish_reason: String,
        #[prost(uint32, tag = "3")]
        pub prompt_tokens: u32,
        #[prost(uint32, tag = "4")]
        pub completion_tokens: u32,
        #[prost(uint32, tag = "5")]
        pub cached_tokens: u32,
        #[prost(message, optional, tag = "6")]
        pub output_logprobs: Option<OutputLogProbs>,
        #[prost(message, optional, tag = "7")]
        pub input_logprobs: Option<InputLogProbs>,
        #[prost(uint32, tag = "8")]
        pub index: u32,
        #[prost(oneof = "Matched", tags = "10, 11")]
        pub matched_stop: Option<Matched>,
    }

    #[derive(Clone, PartialEq, ::prost::Oneof)]
    pub enum Matched {
        #[prost(uint32, tag = "10")]
        TokenId(u32),
        #[prost(string, tag = "11")]
        StopStr(String),
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct EmbedRequest {
        #[prost(string, tag = "1")]
        pub request_id: String,
        #[prost(message, optional, tag = "2")]
        pub tokenized: Option<Tokenized>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct EmbedResponse {
        #[prost(float, repeated, tag = "1")]
        pub embedding: Vec<f32>,
        #[prost(uint32, tag = "2")]
        pub prompt_tokens: u32,
        #[prost(uint32, tag = "3")]
        pub embedding_dim: u32,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct HealthResponse {
        #[prost(bool, tag = "1")]
        pub healthy: bool,
        #[prost(string, tag = "2")]
        pub message: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ModelInfo {
        #[prost(string, tag = "1")]
        pub model_path: String,
        #[prost(bool, tag = "2")]
        pub is_generation: bool,
        #[prost(uint32, tag = "3")]
        pub max_context_length: u32,
        #[prost(uint32, tag = "4")]
        pub vocab_size: u32,
        #[prost(bool, tag = "5")]
        pub supports_vision: bool,
        #[prost(string, tag = "6")]
        pub served_model_name: String,
        #[prost(string, tag = "7")]
        pub tokenizer_path: String,
        #[prost(string, tag = "8")]
        pub model_type: String,
        #[prost(string, repeated, tag = "9")]
        pub architectures: Vec<String>,
        #[prost(int32, repeated, tag = "10")]
        pub eos_token_ids: Vec<i32>,
        #[prost(int32, tag = "11")]
        pub pad_token_id: i32,
        #[prost(int32, tag = "12")]
        pub bos_token_id: i32,
        #[prost(int32, tag = "13")]
        pub max_req_input_len: i32,
        #[prost(string, tag = "14")]
        pub default_sampling_params_json: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ServerInfo {
        #[prost(uint32, tag = "1")]
        pub active_requests: u32,
        #[prost(bool, tag = "2")]
        pub is_paused: bool,
        #[prost(double, tag = "4")]
        pub uptime_seconds: f64,
        #[prost(string, tag = "5")]
        pub server_type: String,
        #[prost(int32, tag = "9")]
        pub data_parallel_size: i32,
        #[prost(int32, tag = "12")]
        pub block_size: i32,
        #[prost(int32, tag = "20")]
        pub max_num_seqs: i32,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct Loads {
        #[prost(string, tag = "1")]
        pub timestamp: String,
        #[prost(string, tag = "2")]
        pub version: String,
        #[prost(int32, tag = "3")]
        pub dp_rank_count: i32,
        #[prost(message, repeated, tag = "4")]
        pub loads: Vec<SchedulerLoad>,
        #[prost(bool, tag = "5")]
        pub dp_rank_count_verified: bool,
    }

    #[derive(Clone, Copy, PartialEq, ::prost::Message)]
    pub struct SchedulerLoad {
        #[prost(int32, tag = "1")]
        pub dp_rank: i32,
        #[prost(int32, tag = "2")]
        pub num_running_reqs: i32,
        #[prost(int32, tag = "3")]
        pub num_waiting_reqs: i32,
        #[prost(int32, tag = "4")]
        pub num_total_reqs: i32,
        #[prost(int32, tag = "5")]
        pub num_used_tokens: i32,
        #[prost(int32, tag = "6")]
        pub max_total_num_tokens: i32,
        #[prost(double, tag = "7")]
        pub token_usage: f64,
        #[prost(double, tag = "10")]
        pub utilization: f64,
        #[prost(int32, tag = "11")]
        pub max_running_requests: i32,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct TokenizerChunk {
        #[prost(bytes = "vec", tag = "1")]
        pub data: Vec<u8>,
        #[prost(string, tag = "2")]
        pub sha256: String,
    }

    #[derive(Clone, Copy, PartialEq, ::prost::Message)]
    pub struct SubscribeRequest {
        #[prost(uint64, tag = "1")]
        pub start_sequence_number: u64,
        #[prost(bool, tag = "3")]
        pub loads_only: bool,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct EventBatch {
        #[prost(uint64, tag = "1")]
        pub sequence_number: u64,
        #[prost(double, tag = "2")]
        pub timestamp: f64,
        #[prost(message, repeated, tag = "3")]
        pub events: Vec<Event>,
        #[prost(int32, optional, tag = "4")]
        pub dp_rank: Option<i32>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct Event {
        #[prost(uint64, tag = "1")]
        pub event_id: u64,
        #[prost(oneof = "Data", tags = "2, 3, 4")]
        pub data: Option<Data>,
    }

    #[derive(Clone, PartialEq, ::prost::Oneof)]
    pub enum Data {
        #[prost(message, tag = "2")]
        Stored(Stored),
        #[prost(message, tag = "3")]
        Removed(Removed),
        #[prost(message, tag = "4")]
        Cleared(Seen),
    }

    pub const DEVICE: i32 = 1;
    pub const HOST: i32 = 2;

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct Stored {
        #[prost(message, repeated, tag = "1")]
        pub blocks: Vec<Block>,
        #[prost(int64, optional, tag = "2")]
        pub parent_block_hash: Option<i64>,
        #[prost(int32, optional, tag = "3")]
        pub tier: Option<i32>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct Block {
        #[prost(int64, tag = "1")]
        pub block_hash: i64,
        #[prost(uint32, repeated, tag = "2")]
        pub token_ids: Vec<u32>,
        #[prost(int32, tag = "3")]
        pub block_size: i32,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct Removed {
        #[prost(int64, repeated, tag = "1")]
        pub block_hashes: Vec<i64>,
        #[prost(int32, optional, tag = "3")]
        pub tier: Option<i32>,
    }
}
