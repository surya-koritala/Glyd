# Coming from vLLM

`glyd serve MODEL` takes the place of `vllm serve MODEL`: the same port (8000), OpenAI's API at `/v1`, metrics at `/metrics`. It is one program, with no
Python.

## The models you have

vLLM downloads to the Hugging Face cache, which is Glyd's too: what is there is used as it is, and `glyd ls` lists it. For a folder given to `--download-dir`,
name it:

```bash
glyd ls
glyd serve ORG/NAME
HF_HUB_CACHE=/data/models glyd serve ORG/NAME        # what vLLM had as --download-dir /data/models
```

- The checkpoint is used where it is. Glyd's own packed copy for the GPU goes in Glyd's cache.
- The AWQ, GPTQ, compressed-tensors, ModelOpt and bitsandbytes forms that are read are in
  [Quantized safetensors checkpoints](first-run.md#quantized-safetensors-checkpoints). [Models](models.md) lists the families.

## Commands

| vLLM | Glyd |
| :--- | :--- |
| `vllm serve MODEL` | `glyd serve MODEL` |
| `vllm chat` | the chat page at the server's address, or `glyd run MODEL`, which needs no server |
| `vllm run-batch -i IN -o OUT --model MODEL` | `glyd batch MODEL IN OUT` |
| `vllm bench` | `glyd bench MODEL` |

## Flags

| vLLM | Glyd |
| :--- | :--- |
| `--max-model-len N` | `glyd serve MODEL --context N`; not given, what fits the GPU's memory |
| `--max-num-seqs N` | `glyd serve MODEL --users N` (4 where it is not given) |
| `--gpu-memory-utilization X` | none: `glyd fit MODEL` shows what the plan takes |
| `--tensor-parallel-size`, `--pipeline-parallel-size` | `glyd serve MODEL --devices 0,1`: [Several GPUs](multi-gpu.md) says how a model is split |
| `--host`, `--port`, `--uds` | `glyd serve MODEL --host ADDRESS --port N`, or `glyd serve MODEL --uds PATH` |
| `--api-key KEY` | `glyd serve MODEL --api-key KEY`, or `GLYD_API_KEY` |
| `--ssl-certfile`, `--ssl-keyfile` | `glyd serve MODEL --tls-cert FILE --tls-key FILE` |
| `--allowed-origins` | `glyd serve MODEL --allowed-origins LIST` |
| `--served-model-name NAME` | `glyd serve MODEL --served-model-name NAME` |
| `--chat-template FILE` | `glyd serve MODEL --chat-template FILE` |
| `--default-chat-template-kwargs JSON` | `glyd serve MODEL --chat-template-kwargs JSON` |
| `--enable-lora --lora-modules NAME=PATH` | `glyd serve MODEL --lora NAME=PATH` |
| `--max-loras`, `--max-cpu-loras` | `glyd serve MODEL --max-loras N --max-cpu-loras N` |
| `--tool-call-parser`, `--enable-auto-tool-choice`, `--reasoning-parser` | none needed: the model's family decides |
| `--speculative-config` | `glyd serve MODEL --draft DIR` for a draft model, `glyd serve MODEL --no-draft` for none |
| `--kv-offloading-size GIB` | `glyd serve MODEL --kv-host-memory GIB` |
| `--enable-prefix-caching` | on already |
| `--scheduling-policy`, `--long-prefill-token-threshold` | `glyd serve MODEL --scheduling-policy priority --long-prefill-token-threshold N` |
| `--max-num-queued-reqs`, `--max-num-queued-tokens` | `glyd serve MODEL --max-queued-requests N --max-queued-tokens N` |
| `--max-logprobs`, `--limit-mm-per-prompt`, `--allowed-media-domains` | the same names |
| `--quantization`, `--dtype` | none: the checkpoint says its form, and a [level](levels.md) after the name (`glyd serve MODEL:kestrel`) sets another size |
| `--trust-remote-code` | none: a model's own Python code is never run |
