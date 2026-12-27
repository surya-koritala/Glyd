//! The cluster's API on each of its machines. The machine a client asks reads the request, puts
//! it in the model's template and tokens, and writes the reply in the form it was asked in; the
//! coordinator runs the tokens over the stages (`coordinator`), asked over the cluster's channel
//! (`front`). What the machine read of the model is held to what the coordinator read (`words`).
pub(crate) mod coordinator;
pub mod front;
pub(crate) mod status;
pub(crate) mod view;
pub mod words;
