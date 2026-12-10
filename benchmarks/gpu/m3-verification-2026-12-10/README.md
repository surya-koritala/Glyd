# Checks owed on released models: #842's list and #282's clients, run on 2026-12-10

#842 lists the checks left on released models when M3's feature issues were closed: a comparison against another engine's tokens or logits, or a
run of a release on a GPU. Each line that a 16 GB card (the RTX 4080 SUPER) or a 24 GB L4 can hold was run on 2026-12-10 and is written up in its own
directory below, with its machine, engine, model (and its release date), commands, figures, scripts, and what it does not say. Lines that need a
card or a computer we do not have were not run and went to #841. #282's client checks against a real model are in `clients/`.

Machines and engines. Two cards, both sm_89: the RTX 4080 SUPER (16 GB, 60.9 GiB of RAM) and an AWS L4 (24 GB, 30 GiB of RAM). Each directory says
which ran what; in short: `qwen4/` and `ibis/` on the RTX 4080 SUPER with main at dda6bf322; `gguf/` LFM3 on the RTX 4080 SUPER, Granite and the block
cuts on the L4, main at 4d754dad; `references/` the bf16 runs on the RTX 4080 SUPER and Dory's float32 runs on the L4, main at 4d754dad;
`references2/`, `quality/`, `long-context/` and `clients/` on the L4, main at 4d754dad; `quantized/` on the L4 (its figures) with a repeat of three
families on the RTX 4080 SUPER, the head of #980 (main at 1f3e5f752 with #976 and #980, which the quantized readers need). Each engine built as the GPU
job builds it, in its image. Every GPU process went through the machine's GPU queue, one at a time, CI's GPU job first. Reference engines (vLLM 0.35.0,
SGLang 1.0.0, llama.cpp b13151, transformers 5.19) ran from their official images or PyPI in throwaway containers, never with a repository's own code.

## The lines of #842

| Line (from) | Result | Directory |
| :--- | :--- | :--- |
| Ibis's model: `ibis/tests` in fast mode on an RTX 4080 SUPER; find the agent check that fails (#140) | server 9/9, parallel 5/6, concurrent 5/5, vision 9/9, agents 18/19. The failing agents check is the 12-round tool loop, and it is the model's own answer: every traced call's argument right, the model stopped at 12 calls in 1 of 6 runs at the server's default temperature 0.5, and at 12 with the right number greedy. The parallel miss is a near tie (a 39th word), not a server fault. | [ibis](ibis) |
| GGUF: logits against llama.cpp within a tolerance written down (#177) | A rule built from llama.cpp's own spread on each file (its quantized run against its F32 rewrite of the same file); Glyd is within it on LFM3-1.7B's Q4_K_M (272 of 277 likeliest the same) and Q8_0 (389 of 391), every miss a near tie. The rule is proposed: agreeing it is the owner's. | [gguf](gguf) |
| GGUF: Q2_K, Q3_K, Q4_1, Q5_0, Q5_1 bit for bit on blocks of released files (#177) | Granite 4.2 3B's own GGUF files: 10 cuts, 28 blocks, 1,792 values, the same bits as llama.cpp's; in the engine's fixture (PR #988). | [gguf](gguf) |
| GGUF: a family other than LFM3 from a quantized file, held to llama.cpp's tokens (#177) | Granite 4.2 3B (2026-08-07), Q4_K_M 156 of 160, Q8_0 205 of 209, within the same rule. | [gguf](gguf) |
| Long context past 40,960: the plain dense family, 12-bit pages, the host KV tier, sinks (#181) | Three parts ran on the L4 at 131,072 tokens, the needle found in prompts of 103K and 126K: MiniCPM5-2B (the row the limit came from) and Granite 4.2 3B; 12-bit pages on MiniCPM5-2B at two users (replies equal to bf16's); the host tier on Granite (75,184 tokens back from the host, first token 6.7 s against 85.8 s, replies equal). Sinks: moved to #841 (Flint, 79.6 GB, is the one release with sinks and a limit past 8,192). | [long-context](long-context) |
| Quality bar: `glyd-engine quality` on a real model on a GPU (#235) | Granite 4.2 3B on the L4: the suite and each lossy level's card against penguin. Every card says refuse: kestrel on top-1 alone (KL 0.0192, top-1 93.2% against 94%), linnet and wren on KL, top-1 and code. | [quality](quality) |
| Mistral Large 4 and dots3.note: greedy tokens against a reference (#550) | Moved to #841: about 1T parameters and 577 GB. | |
| Nanbeige and Dory: greedy tokens against a reference (#552) | Nanbeige 4.2 3B against SGLang and llama.cpp (427/430, 491/494), Dory 1.0 4B against vLLM (339/343); near ties but one place of Nanbeige's long repetition (#991). | [references](references) |
| Inkling and Inkling 2: greedy tokens against a reference (#553) | Moved to #841: 218 GB at kestrel and 394 GB as stored. | |
| Load modes: `lock` on a release with mapped tables under a low lock limit (#577) | Qwen4 at wren, limits of 64 KiB and 4 GiB: the warning said for each table member, 13 members locked and resident under 4 GiB, served under both. The plan does not count the tables (#970). With no limit it needs about 58 GiB of locked RAM: moved to #841. | [qwen4](qwen4) |
| Qwen4: an image through the tower at kestrel on the 16 GB card; the plan and the tower's 0.9 GiB (#838) | 8 of 8 pictures right through the OpenAI and the Anthropic routes. The plan does not count the tower (0.83 GiB); it fits by the plan's slack (#996). | [qwen4](qwen4) |
| Qwen4: linnet, several users, the release's own `<think>` answer (#838) | Linnet answers as kestrel and wren, the `<think>` request refused as they refuse it. Four users at once (wren) each parted from the reply alone at one token through the batched prompt pass, and matched it with that pass off. The release's own answer: moved to #841 (105 GiB of bf16). | [qwen4](qwen4) |
| Qwen4: quality of kestrel and wren against penguin (#838) | Moved to #841 (penguin is about 63 GiB). | |
| Qwen4: linnet's and wren's experts saved once (from the saved-experts record of 2026-12-09) | Saved once (22.1 GB, 18.1 GB); the second starts ready in 33 s and 41 s. | [qwen4](qwen4) |
| #549's releases that fit 24 GB: greedy tokens against a reference | Domyn Edge (llama.cpp, 365/368), Granite Swash 2B (vLLM, 387/390), Cosmos3-Edge (vLLM, 303/306), Alpamayo 2 Edge (vLLM's Cosmos3-Edge reader, 209/211, over the reference's own spread on 2 prompts), Unlimited-OCR-2 (SGLang, 284/288), Mellum 2.1 (vLLM and SGLang with weights offloaded, 200/204 and 165/171, as far as they are from each other). Cosmos3-Edge-FP8 is refused at load (#990). The others are larger than 24 GB: moved to #841. | [references](references), [references2](references2) |
| #178's quantized releases against an engine running them as stored | All seven: Dory 4B NVFP4 (vLLM, 352/356) and MXFP8 (399/403), Granite 4.2 3B MXFP4 (vLLM 436/439, SGLang 486/487), Granite Docling 2B FP8 (78/82) and INT8 (97/100), Cosmos3-Edge NF4 (transformers with bitsandbytes, 321/324), Aion 2.3B NVFP4 (vLLM reading it as Mellum, 306/307). Partings are near ties where both keep 16-bit activations; on W8A8 vLLM also quantizes activations and Glyd is nearer the bf16 release than vLLM is. | [quantized](quantized) |
| #555's families: greedy tokens against a reference | LFM3 was compared with llama.cpp on 2026-12-05 (`../rtx4080s-lfm3-1.7b-2026-12-05`). Apertus 1.5's releases are gated and were not downloaded. The others are larger than 24 GB: moved to #841. | |

## #282: the clients against a real model

Against Qwen4-35B-A3B (2026-12-03) at wren on the L4, 65,536 tokens of context ([clients](clients)):
- Claude Code (Anthropic API), Continue's `cn` (OpenAI API) and Hermes Agent (OpenAI API) each did a task through Read and Write tool calls:
  `tests/clients/agents_check.sh` 3 of 3. Hermes needs `max_tokens` set (else it asks for the whole context as its reply). Their sessions are
  recorded in `clients/sessions/`, Continue's in its own session file.
- Open WebUI 0.14.0: its tool called by the model through the Ollama and the OpenAI connections, its model list, chats and stream:
  `openwebui_check.py --tools` 6 of 6.
- The client matrix: Anthropic 8/8, Ollama 10/10, LangChain 9/9; OpenAI 15/15 and Open Responses 6/6 with the server's effort table, 10/15 without
  it (#1005). `tiny_check.py` 17/21 (#1005 twice, #1006, and one check that assumes a 4,096-token context).
- Seeds 1 to 40 of the forced-call checks on the GPU job's random model: 320 of 320 passed.
- Setup notes: the guide's Connecting tools page, Coding agents.

## Found, and where it went

- #970: Qwen4's mapped tables are left out of the plan's load (and its lock).
- #996: Qwen4's image tower (0.83 GiB) is left out of the plan of a block level.
- #990: Cosmos3-Edge-FP8 (ModelOpt FP8, a scale a tensor) is planned as lossless penguin, then refused at load.
- #991: Nanbeige 4.2 3B, two places of a long repetition 0.5 to 2.4 nats from SGLang and llama.cpp.
- #1005: Qwen4's template refuses OpenAI's efforts none, minimal and medium (a 400); the operator's table works around it.
- #1006: LlamaIndex's streamed agent joins a forced call's arguments from Qwen4's stream into something that is not JSON.
- PR #988: the GGUF block fixture takes the five types; PR #995: `quality --table` renders as a Markdown table.
- The quality cards of a real model all refuse (see quality/): whether the bars or the levels move is not decided here.
