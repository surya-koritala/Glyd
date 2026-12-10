# transformers as the reference where no serving engine reads a release (Cosmos3-Edge's NF4 release: vLLM 0.35.0 has no bitsandbytes, and
# SGLang 1.0.0 takes its quantized head for a 16-bit one). The library's own Cosmos3-Edge model (no trust_remote_code, nothing of the
# repository's but its JSON and safetensors), the checkpoint's quantization as saved (bitsandbytes NF4, compute in bf16), each prompt of
# token ids decoded greedily, NEW tokens, the K likeliest tokens' log-probabilities at each place (log_softmax of the float32 logits), written
# in ask.sh's form (OUT.ids.jsonl, OUT.gen.jsonl) so compare.sh and stats.sh read it as they read the servers'.
# usage: python3 -I tf_ask.py MODEL_DIR PROMPTS OUT [K] [NEW] [DTYPE]     (PROMPTS: mkids.sh's form; DTYPE bfloat16 or float32)
import json, sys, time
import torch
import transformers

model_dir, prompts, out = sys.argv[1], sys.argv[2], sys.argv[3]
K = int(sys.argv[4]) if len(sys.argv) > 4 else 5
NEW = int(sys.argv[5]) if len(sys.argv) > 5 else 64
dtype = getattr(torch, sys.argv[6]) if len(sys.argv) > 6 else torch.bfloat16
t0 = time.time()
model = transformers.AutoModelForImageTextToText.from_pretrained(model_dir, dtype=dtype, device_map="cuda")
model.eval()
gc = model.generation_config
eos = gc.eos_token_id
print(f"transformers {transformers.__version__}, torch {torch.__version__}, {type(model).__name__}, loaded in {time.time() - t0:.1f} s, eos {eos}", flush=True)
q = getattr(model.config, "quantization_config", None)
print("quantization:", q.to_dict() if hasattr(q, "to_dict") else q, flush=True)
print("4-bit modules:", sum(1 for m in model.modules() if type(m).__name__ == "Linear4bit"), flush=True)
with open(out + ".ids.jsonl", "w") as fi, open(out + ".gen.jsonl", "w") as fg:
    for line in open(prompts):
        p = json.loads(line)
        ids = torch.tensor([p["prompt"]], device="cuda")
        with torch.inference_mode():
            r = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=NEW, do_sample=False, temperature=None,
                               top_p=None, top_k=None, repetition_penalty=1.0, output_logits=True, return_dict_in_generate=True,
                               eos_token_id=eos, pad_token_id=gc.pad_token_id)
        made = r.sequences[0, ids.shape[1]:].tolist()
        top = []
        for i, t in enumerate(made):
            lp = torch.log_softmax(r.logits[i][0].float(), dim=-1)
            v, k = torch.topk(lp, K)
            row = {int(t): float(lp[t])}
            row.update({int(a): float(b) for a, b in zip(k.tolist(), v.tolist())})
            top.append(sorted(([a, b] for a, b in row.items()), key=lambda x: -x[1]))
        finish = "stop" if made and made[-1] in (eos if isinstance(eos, list) else [eos]) else "length"
        fi.write(json.dumps({"id": p["id"], "prompt_ids": p["prompt"]}) + "\n")
        fg.write(json.dumps({"id": p["id"], "finish": finish, "ids": made, "top": top}) + "\n")
        print(p["id"], len(p["prompt"]), len(made), finish, flush=True)
print(f"done in {time.time() - t0:.1f} s", flush=True)
