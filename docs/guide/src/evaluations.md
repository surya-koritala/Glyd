# Scoring a model with public harnesses

To see for yourself what a level costs in quality, score the model with a harness you already trust. This page has the commands for
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) and [Inspect](https://inspect.aisi.org.uk). Both talk to
`glyd serve` as they talk to any OpenAI-compatible server, so the same commands score another engine: change the address.

## One task from start to end

ARC Challenge is 1,172 multiple-choice science questions. The harness does not ask the model for a letter: it asks how likely the model
finds each answer's text, and takes the likeliest.

1. Serve the model at the level you want to check. `--users` is how many requests run at once, `--context` the longest text each may be:

   ```bash
   glyd serve nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16:penguin --users 16 --context 8192
   ```

2. In another terminal, install the harness into a folder of its own:

   ```bash
   python3 -m venv evals
   evals/bin/pip install "lm-eval[api]" transformers
   ```

3. Run the task. The first run downloads the questions from the Hub:

   ```bash
   export HF_HUB_DISABLE_TELEMETRY=1
   evals/bin/lm-eval run --model local-completions --tasks arc_challenge \
     --model_args model=dory,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=16,max_length=8192 \
     --output_path results --log_samples
   ```

The last lines are the table: `acc` with its standard error (`Stderr`). Stop the server, start it with `:kestrel` in place of `:penguin`, run
step 3 again with another `--output_path`, and compare the two.

- `base_url` is the whole address of the route, `/v1/completions`. `model` can be any name: the server answers with the one it runs.
- The harness asks the server for the model's tokenizer, so it needs none of its own. To use one from the Hub, add
  `tokenizer_backend=huggingface,tokenizer=NAME`.
- `num_concurrent` is how many requests the harness sends at once: as many as `--users`. More of them wait their turn.
- `max_length` is at most the server's `--context`. The harness cuts longer texts from the left; its own default is 2,048.
- A server started with a key: `export OPENAI_API_KEY=...` before the run.
- `batch_size` (several texts in one request) is at most 64.

## A task where the model writes

The same command with a task of another kind: GSM8K, school mathematics, 1,319 questions with five worked examples
before each. `--limit 200` takes the first 200 of them, for a first look.

```bash
evals/bin/lm-eval run --model local-completions --tasks gsm8k \
  --model_args model=dory,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=16,max_length=8192 \
  --output_path results --log_samples
```

To ask through the model's chat template, use `--model local-chat-completions --apply_chat_template` and the address of
`/v1/chat/completions`. Tasks scored by likelihood, as ARC is, do not run that way: the harness has no such form for a chat.
A model that thinks may write one of the task's stop words (`Question:` for GSM8K) while it thinks, and the reply ends there, in other engines
too. Score such a task without the chat template, as above.

## An agent's task with Inspect

AgentDojo gives the model a made-up bank, mailbox, travel agency or workspace, and tools to work in it. Inspect runs the tools itself, in its own
process; no container is needed for these tasks. Without injections it scores how often the task was done:

```bash
glyd serve nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16:penguin --users 4 --context 32768

evals/bin/pip install inspect-ai openai "inspect-evals[agentdojo]"
export LOCAL_BASE_URL=http://127.0.0.1:8000/v1 LOCAL_API_KEY=none
evals/bin/inspect eval inspect_evals/agentdojo --model openai-api/local/dory \
  -T with_injections=false -T with_sandbox_tasks=no \
  --temperature 0 --seed 1234 --max-tokens 4096 --max-connections 4 --max-samples 4
```

In `openai-api/local/dory`, `local` names the two variables (`LOCAL_BASE_URL`, `LOCAL_API_KEY`) and `dory` is the model's name. Use the server's
key where it has one.

## Reading the numbers

- **Compare like with like.** The same harness and version, the same task, the same limit, the same number of examples. A score from a
  model card was often made with another prompt.
- **Look at the standard error first.** Two scores closer than about twice their standard errors are not different on that many questions.
- **Penguin is lossless:** its weights are the release's, bit for bit. Its scores should agree with another engine's on the released
  weights. They need not be equal to the last question: engines add in another order, and a few questions sit on the edge.
- **Two runs of one server** can differ in a few questions for the same reason: what runs beside a request changes the order.

What we measured with these commands is in
[a dated record](https://github.com/surya-koritala/Glyd/blob/main/benchmarks/gpu/harnesses-2026-12-29/README.md).
Glyd's own suite for its levels is in [docs/quality.md](https://github.com/surya-koritala/Glyd/blob/main/docs/quality.md).
