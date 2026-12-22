# The standby takes over when the first machine is lost (2026-12-21)

[#582](https://github.com/surya-koritala/Glyd/issues/582) on real GPUs. Three machines, one NVIDIA A10G each, serve a dense model
of 64 layers that none of them holds alone at this level (kestrel). `glyd cluster up --standby 2` names the second machine as the
standby. The first machine is then killed while it streams a reply (`docker kill`, no goodbye), and started again later.

| what | seconds after the kill |
| --- | --- |
| the standby coordinates the cluster (a new epoch) | 13.5 |
| the model is planned again over the two machines left, and loaded | 140.8 |
| a request sent to the third machine is answered whole | 153.3 |
| a request sent to the standby is answered whole | 163.8 |

The first machine, started again with the command it was first started with, stood by for the second 76.8 s later: it did not
coordinate again, and the second machine served on meanwhile.

The replies: the same prompt gives the same text before the kill and after it, greedy and sampled with a seed, though the layers
are split over three machines before (0..22, 22..44, 44..64) and over two after (0..32, 32..64). It gives the same text from
each machine of the cluster: at the first, at the third before the kill and after it, and at the end at the first and the third while the second coordinates.

What the run found: a stage took requests from the first machine's address alone, so after the takeover the second machine
coordinated and every request failed. The daemons' own tests run at one address and did not show it. Fixed in the commit this
record was made with, and tested there.

Limits:

- A reply that streams from the lost machine itself ends with it (no `[DONE]`): its client asks again. In this run, the request in flight was that one.
- Requests wait, or are refused, until the model is loaded again. The time is the model's load: the first load of the run took longer still.
- One run. The three machines are containers on one computer, each with its own network address, GPU and disk directory, so the network between them is faster than a home's.

[record.json](record.json) has every request of the run.
