- `--exact-replies` (on `serve` and `service`, with `GLYD_EXACT_REPLIES` and `exact_replies` in the config file, in `[global]` or a
  model's section; on `run` the flag alone, as `--host-margin` is read there; off by default): a
  request's reply is the same bits, tokens and log-probabilities, whether it runs alone, beside other requests, arrives while others
  decode, is asked a second time, or is a conversation's next turn going on from what the server kept. Requests are still batched and
  kept prompts still gone on from, which `GLYD_ENGINE_BATCH_PREFILL=0` gives up. A row is computed by what it is and not by the pass's
  rows (a row that decodes by the step product, a prompt's row by one tile of the prompt kernel a launch), and the cache is gone on from
  where it holds prompts alone (docs/serve-api.md, "Exact replies"). The mode is in the replies' `system_fingerprint` and in
  `/v1/glyd/info` (`defaults.exact_replies`, `info_version` 13). A server without the flag runs as it did.
  - Held for a model on one GPU whose layers are dense attention over every key and gated MLPs (the plain dense family), at every
    level. Refused at the start, in words, for a model with experts, recurrent layers, latent or compressed attention, a sliding window,
    images, a draft model, more than one GPU, layers in the computer's memory or 12-bit KV pages; and on a GPU whose kernels do not
    pass the dozen passes the server compares at its start.
  - On an RTX 4080 SUPER, Granite 4.2 3B at penguin, prompts of 10 to 6,000 tokens, greedy and drawn at temperature 0.8 with a seed:
    3,328 replies on 15 new servers (16 at once, arriving 20 and 150 ms apart, arriving while others decode, asked two and three times,
    a next turn after its first) were the reply alone, tokens and every listed log-probability, 3,328 of 3,328; the default gives 5 to 7
    of 16. The same at kestrel: 1,024 of 1,024. A second ask found 22,452 of 22,483 prompt tokens in the cache. Granite Swash 3B
    (experts) is refused at its start, in words (benchmarks/gpu/rtx4080s-exact-replies-2026-12-06).
  - What it costs there: decoding nothing (one user 125.9 tokens a second with and without); a 6,000-token prompt's first token 0.57 to
    0.73 s; at 16 users 2% of the tokens a second (1,560 to 1,528) and a first token 95 to 133 ms (median) and 137 to 203 ms (95th
    percentile); a conversation's next turn reads the last reply again.
  - `glyd-engine roundcheck CASE --exact` and `usercheck CASE --exact` hold it on every pull request, on random models at each level.
