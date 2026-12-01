- `GET /info`, `/model_info`, `/get_model_info`, `/server_info`, `/get_server_info` and `/memory_status` answer what `/v1/glyd/info` answers, behind the
  same key, for the clients of TGI, SGLang and TensorRT-LLM that ask by those names; `glyd service` passes them to a model as it does `/v1/glyd/info`.
