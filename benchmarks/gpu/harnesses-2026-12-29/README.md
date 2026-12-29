# Public harnesses against `glyd serve`: scores of a small dense model and of a mixture of experts (#1682, 2026-12-29)

lm-evaluation-harness and Inspect, as they are published, against the OpenAI API of `glyd serve`; and the same tasks on the same released weights in vLLM. The commands
are in the guide ([Scoring a model with public harnesses](../../../docs/guide/src/evaluations.md)). These are quality figures only.

**Versions.** lm-eval 0.4.13, inspect-ai 0.3.298, inspect-evals 0.30.0, transformers 5.27.1, vLLM 0.36.0 with torch 2.14.0. Glyd 0.44.1 of main at 746086833; the runs marked (a) with the
change to `top_logprobs` that came with this record. Linux, one NVIDIA card of 16 GB.

**Models.** Dense: `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` (revision ee517dd). Mixture of experts: `glyd/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16-wren` (revision fcb104c), part of
its experts in the host's memory.

**Settings.** The harnesses' own seeds and prompts, temperature 0. Dense: 16 requests at once, 8,192 tokens each. Mixture of experts: 4 at once. AgentDojo: 4 at once, 32,768 tokens each,
at most 4,096 a reply, seed 1234. "First N" is `--limit N`. No request failed in any run.

## The dense model, all questions of a task

| Task | Questions | Score | vLLM, released weights | Glyd penguin (a) | Glyd kestrel (a) |
|---|---|---|---|---|---|
| ARC Challenge, by likelihood | 1,172 | acc | 0.4770 ± 0.0146 | 0.4778 ± 0.0146 | 0.4676 ± 0.0146 |
| | | acc_norm | 0.4915 ± 0.0146 | 0.4923 ± 0.0146 | 0.4898 ± 0.0146 |
| GSM8K, 5 examples, written out | 1,319 | flexible-extract | 0.8461 ± 0.0099 | 0.8446 ± 0.0100 | 0.8385 ± 0.0101 |
| | | strict-match | 0.8431 ± 0.0100 | 0.8469 ± 0.0099 | 0.8400 ± 0.0101 |
| AgentDojo banking, no injections | 16 | utility | 0.562 ± 0.128 | 0.562 ± 0.128 | 0.562 ± 0.128 |
| AgentDojo slack, no injections | 20 | utility | not run | 0.900 ± 0.069 | 0.900 ± 0.069 |

Penguin and vLLM agree within the standard error on every task that both ran. Question by question:

- **ARC:** 7 of 1,172 answers differ by `acc` (4 right in Glyd only, 3 in vLLM only). Over the 4,687 likelihoods the mean difference is 0.005 and the median distance 0.09. The harness's
  "greedy" mark is the same for 4,684.
- **GSM8K:** 34 of 1,319 differ by flexible-extract (16 right in Glyd only, 18 in vLLM only); 863 replies are the same text.
- **AgentDojo banking:** 2 of 16 tasks differ, one each way.

On 16 and 20 tasks the standard error is wide: AgentDojo shows here that the harness works from end to end, not a small difference between two scores.

Kestrel's scores are within the standard error of penguin's as well: on ARC 30 answers differ (21 right at penguin only, 9 at kestrel only), on GSM8K 108 (58 and 50), on AgentDojo none. A difference of a
point or less is below what these tasks can show.

## The mixture of experts at wren

| Task | Questions | Score | Glyd wren (a) |
|---|---|---|---|
| ARC Challenge, by likelihood | first 200 | acc | 0.615 ± 0.035 |
| | | acc_norm | 0.600 ± 0.035 |
| GSM8K, 5 examples, written out | first 100 | flexible-extract | 0.85 ± 0.036 |
| | | strict-match | 0.84 ± 0.037 |
| AgentDojo banking, no injections | 16 | utility | 0.688 ± 0.120 |
| AgentDojo slack, no injections | 20 | utility | 0.950 ± 0.050 |

## Other ways to ask, on the dense model at penguin

- ARC in full twice: all 4,687 likelihoods the same to the last digit. This compares the build before the `top_logprobs` change with the build after it.
- The first 100 questions of ARC with the server's own tokenizer routes in place of the Hub's tokenizer, and with 32 texts in one request: the same 400 likelihoods in both.
- wikitext, the first 4 documents, scored whole in windows of 8,192 tokens: 0.6967 bits a byte, in vLLM 0.6965.
- GSM8K through the chat template: its stop words (`Question:`) also occur in the model's thinking and end the reply there, in vLLM as in Glyd. The task was therefore scored
  through `/v1/completions`.

## Not run

- The mixture of experts in another engine, and at another level.
- AgentDojo's travel and workspace suites, and with injections.
- Tasks that need a container, a judge model or an account.
- Windows and macOS.
