//! The cluster's API on each of its machines. The machine a client asks reads the request, puts
//! it in the model's template and tokens, and writes the reply in the form it was asked in; the
//! coordinator runs the tokens over the stages (`coordinator`), asked over the cluster's channel
//! (`front`). What the machine read of the model is held to what the coordinator read (`words`).
pub(crate) mod coordinator;
pub mod front;
pub(crate) mod status;
pub(crate) mod view;
pub mod words;

use starlings_security::{
    Credential,
    tokens::{CLUSTER_PATH, TRACES_PATH, trace_of},
};

/// The record at `path`: the cluster itself, the last requests, or one of them (`null` where there
/// is none of that id). The holder of a key (`of`) is told of that key's requests alone and of no
/// machine's address; without one it is for the operator of this machine, which coordinates. None:
/// the cluster only starts, or there is no such record.
pub(crate) fn record(board: &view::Board, path: &str, of: Option<&Credential>) -> Option<Vec<u8>> {
    let traces = || crate::trace::LAST.lock().unwrap_or_else(|e| e.into_inner());
    match path {
        CLUSTER_PATH if of.is_some() => view::for_a_client(&board.json()?),
        CLUSTER_PATH => board.json(),
        TRACES_PATH => serde_json::to_vec(&traces().short(of)).ok(),
        path => serde_json::to_vec(&traces().find(of, trace_of(path)?)).ok(),
    }
}
