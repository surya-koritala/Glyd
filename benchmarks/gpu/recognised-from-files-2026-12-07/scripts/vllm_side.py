# vLLM 0.30.0 on the same token ids, greedy, without trust_remote_code (its own Qwen3MoeForCausalLM), bf16: each reply N tokens with top-5 logprobs.
import json, sys
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
model, glyd, out, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
g = json.load(open(glyd))
llm = LLM(model=model, dtype="bfloat16", trust_remote_code=False, max_model_len=2048, gpu_memory_utilization=0.85, enforce_eager=True, seed=0)
sp = SamplingParams(temperature=0, max_tokens=n, logprobs=5, ignore_eos=True)
res = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_ids"]) for r in g["rows"]], sp)
rows = []
for r, o in zip(g["rows"], res):
    c = o.outputs[0]
    top = [{str(k): v.logprob for k, v in lp.items()} for lp in c.logprobs]
    rows.append({"prompt": r["prompt"], "prompt_ids": r["prompt_ids"], "ids": list(c.token_ids), "text": c.text, "top": top})
json.dump({"engine": "vllm", "rows": rows}, open(out, "w"), indent=1)
