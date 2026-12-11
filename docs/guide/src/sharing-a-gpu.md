# Sharing the GPU with another program

A model served by `glyd serve` or `glyd service` shares the GPU with whatever else you start: a game, a video editor, a second engine. This page says
what Glyd does when that program wants the GPU's memory, and what you see.

## What happens

- **Memory taken after the load slows nothing.** What serving needs (the weights, the KV cache, the expert cache's places, the work buffers) is made
  when the model loads, so another program can take what is left and the replies go on.
- **When the other program wants more** (it leaves less than 512 MiB of the GPU free, or a step of the model finds none), the server gives memory back
  without dropping a request. A mixture of experts whose experts are in the computer's memory gives first: it keeps half as many of them on the GPU, then a
  quarter, and so on (at most every 5 seconds, never fewer than the experts a token takes), and copies the others in as they are asked for, as on a
  smaller card. That happens between two steps: no request is sent back, and every reply is the one it was to be. Once those places are at their least,
  the KV cache is made again at half its size (at most every 5 seconds, down to a sixteenth, never less than one request's whole context); the requests
  that run are then sent back to wait and go on from their tokens, so a stream has no gap and no repeat.
- **Slower, the same replies.** Experts are copied over the bus more often while their places are fewer, and fewer requests run at once while the KV
  cache is smaller. A request sent back for the KV cache runs again from its tokens; on a model with experts that may change its reply at a near tie.
- **A request held back too long** (30 seconds since it was first sent back) ends with 503 and `Retry-After: 5`; a client that retries gets its
  reply once there is memory.
- **When the other program lets its memory go**, and has held none of it for 10 seconds, the expert cache takes its places back at once, the requests
  running on, and the KV cache is made as large as it was: at once when no request runs, else 30 seconds after it was last made smaller.

## What you see

`glyd ps` prints, under its table, what each model gave back:

```
qwen4: GPU memory taken by another process: 14336 MiB since 2026-12-11T05:02:10Z; the KV cache gave 1536 MiB of its 2048 MiB back to the GPU since
2026-12-11T05:02:11Z; the expert cache holds 1504 MiB of its 6016 MiB on the GPU (the other experts are copied in from the computer's memory as they
are asked for)
```

and once the memory is free again, `the expert cache was made smaller (down to 1504 MiB) and holds its 6016 MiB on the GPU again`. The same figures
are in `GET /v1/glyd/info`, under `memory.pressure`: `cache_bytes` and `cache_planned_bytes` for the KV cache, `expert_cache_bytes` and
`expert_cache_planned_bytes` for the expert cache's places, now and as loaded.

## What keeps its memory

- A model in stages over several GPUs, and every layer across GPUs: their caches keep their size.
- Expert caches whose places are not made fewer: FP8 experts as released (GLM-5.3 and GLM-5.3-Flash in FP8), hummingbird directories and Ibis's codes
  packs, Kimi-K3's and DeepSeek-V4's blocks, and a layer whose calls are planned on the GPU.
- The weights themselves. A program that wants more than the KV cache and the expert cache can give back still finds the GPU short; the model goes
  on with the requests it can hold, and those that wait past 30 seconds get 503.

The server's page ([API reference](api.md), "GPU memory another program takes") has the details, and
[the background service](service.md) says how the service's models share the card with each other.
