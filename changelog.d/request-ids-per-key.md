- A request's status and its cancel by id (`/v1/glyd/requests/ID`, `/v1/glyd/requests/ID/cancel`, SGLang's `/abort_request` with a `rid`) answer the
  key the request was made with alone: to another key, or a request with none, the id is not there (404, as an id no request has), so one caller
  behind a proxy that gives each its own key can no longer end another's stream. Reply ids no longer count the server's requests: a completion's,
  a Messages request's and an Ollama request's are 128 random bits (`chatcmpl-` and 32 hex digits) unless the request names its own `request_id`,
  which is now its key's own. Requests that send no key are one scope among themselves, as before.
