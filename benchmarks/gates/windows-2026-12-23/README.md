# Windows x86_64 with an NVIDIA GPU, from install to uninstall (2026-12-23)

What the released v0.43.0 does on a real Windows machine, what stood between it and a beta, and what the branch that adds this folder changes. **The label stays
"Preview"**: the reasons are at the end.

| | |
| :--- | :--- |
| Machine | AWS g5.2xlarge: NVIDIA A10G (23,028 MiB), AMD EPYC 7R32 (8 threads), 32 GiB of RAM; new, nothing installed |
| System | Windows Server 2022 Datacenter (10.0.20348), PowerShell 5.1; reached over SSH, nobody logged on at the desktop |
| Driver | NVIDIA 621.40 (CUDA 13.5), in the **WDDM** mode, as a desktop PC's; not TCC |
| Glyd | v0.43.0, by `irm https://getglyd.com/install.ps1 \| iex` |
| Models | ibm-granite/granite-4.2-3b, LiquidAI/LFM3-1.7B, ibm-granite/granite-swash-3b-a600m, Qwen/Qwen3.8-27B, nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 |

"Branch" below is this branch built on the same machine with Microsoft's compiler and v0.43.0's own kernels. Four builds were made as faults came up, so not every row is of the last
one; the only code changed after the last is the length of one wait (the service's start, 40 s). The engine's tests ran on Windows with an earlier one, the GPU hidden from them: 2,363
passed, none failed, 11 are not run by default.

## What passed and what failed

| What | v0.43.0 | Branch |
| :--- | :--- | :--- |
| Install by the documented command: 5.6 s, the kernels of the GPU fetched, `doctor` clean | pass | |
| `glyd`, `--version`, `doctor`, `backend list`, `ls`, `fit` in a new session | pass | |
| First chat with nothing on the disk: 94 s, of it 7.3 GB downloaded and packed; the second start 3.3 s | pass | |
| Install, `doctor`, first chat, `ls` and uninstall in a folder with a space, an accent, Chinese and an apostrophe | pass | |
| `glyd update 0.42.0`, a chat with it, `glyd update` back (6 s, no download), a chat | pass | |
| `glyd update` names the folder as it is typed | **fail**: `\\?\C:\...` | unit test |
| OpenAI chat, streamed and not; forced JSON schema; tool calls (auto, required, streamed, with a result); Anthropic Messages; OpenAI Responses; Ollama's routes; a bad request; Unicode | pass, 22 of 22 checks | |
| A client that leaves in the middle of a stream; eight at once | pass | |
| A second server on a port that is named and taken | refused, in Windows' words | in Glyd's words, unit test |
| A second `glyd serve` with no port named | **fail**: it ended | pass: it takes 8001 |
| Ctrl-C on a server, idle and busy: it ends, and the GPU's memory is free | pass | pass |
| Ctrl-C in a chat, the first | pass | pass |
| Ctrl-C in a chat, the second | **fail**: the chat ended | pass |
| The console: escape codes | **fail**: shown as text | pass |
| The console: thinking apart from the answer (Granite 4.2) | **fail**: shown as the answer, with a bare `</think>` (every system) | pass |
| The service: install, status, a chat, stop, start, uninstall over SSH | pass, by the logon's Run key: Task Scheduler refused the account's name | pass, by Task Scheduler |
| The service after a restart of the machine | it does not run until somebody logs on at the desktop; `glyd service start` over SSH starts it | the same, but `start` in the first half minute after the boot: **one of two failed** (13 s the other time; the wait is now 40 s, not run on Windows) |
| A model larger than the card (Qwen3.8-27B at penguin; GLM-5.3-Flash) | pass: refused in 2 and 3 lines, with the level that does load | |
| A card another server fills (17.1 and 19.7 GB held) | it answers, and so does the other server; the plan says 21.1 GiB free (see below) | the same; `doctor` says what others hold: "hold 18.6 GB now" |
| No network, a model on the disk at penguin | **fail**: refused (every system) | pass: five of five names answered; a sixth, `granite4.2:3b`, loaded, and its answer was cut from the log |
| No network, a model that is not here | pass: refused in words | |
| The network lost inside a download | pass: ends in words, keeps 6.0 GB, the next pull goes on from there | |
| Same tokens as Linux, and the quality limits | see below | |
| An hour of mixed load | pass: 102,961 requests, none failed or wrong | |
| Uninstall by the documented command, no service installed | pass (in the folder with other letters, above) | |
| Uninstall by the documented command with the service installed | **fail**: `glyd.exe`, the running service and its start at logon stay, and the `glyd stop` it advises is refused | pass, by the scheduled task and by the Run key |

The antivirus of Windows (Defender) stopped one form of the install: `powershell -Command "irm ... | iex"` started by another program was refused as
`Trojan:Win32/Commando.C!ml`, a verdict on the command line and not on Glyd's files. The same line in a PowerShell session or a script file, as documented, ran each time.

## The gate

`m1-gate.ps1 -Tier 24gb`, the models of the last six months: 18 passed, 4 failed.

- The JSON schema of LFM3 and of Nemotron: the script's fault. Both think by default and spent the 200 tokens on it. The script now turns thinking off.
- The first token of Qwen3.8-27B: not within the script's 900 s, of which the download of 55.6 GB and then the packing, beside a build that took all eight threads. From the pack
  it took 42 s. The script also planned with `glyd fit MODEL`, which is `glyd run`'s plan (linnet), and served with `--users 1` (wren). It now plans what it serves. The
  same trap was in the command `glyd fit` printed, which this branch corrects.
- Qwen3.8-Flash-Next: the list still expected a refusal, and the planner says it runs with 22 GiB of its experts on the disk. `m1-models.txt` now has what
  v0.43.0's planner answers. The run itself was not tried.

The three rows with the script as it is now: 14 passed, 0 failed.

## The same answers as Linux

Fourteen prompts, 128 tokens each, greedy, against a GeForce RTX 4080 SUPER under Linux with the same release: how many of the 14 texts are the same.

| | penguin | kestrel |
| :--- | --: | --: |
| Granite Swash 3B | 14 | 14 |
| Granite 4.2 3B | 6 | 3 |
| LFM3 1.7B | 5 | 9 |
| Granite 4.2 3B with `--exact-replies` | 14, and every logprob the same | 7 |
| LFM3 1.7B with `--exact-replies` | 10 | 8 |

On each machine a repeat is the same bit for bit, and so is a reply among eight users. Before the first token that differs the logprobs differ by 0.008 to 0.018 on average.
The two machines differ in the GPU as well as in the system, and Glyd takes another path for each generation of GPU: with no A10G under Linux these runs do not say
which of the two it is.

KL over 192 prefixes, from Glyd's penguin on the same machine ([quality/](quality)). Kestrel's limit is a mean of 0.02 and the same best token at 94%.

| | Mean KL | Same best token |
| :--- | --: | --: |
| Granite 4.2 3B, penguin, Windows against Linux | 0.0000 | 100% |
| Granite 4.2 3B, kestrel, Windows | 0.0173 | **92.7%** |
| Granite 4.2 3B, kestrel, Linux | 0.0179 | **93.8%** |
| LFM3 1.7B, penguin, Windows against Linux | 0.0002 | 100% |
| LFM3 1.7B, kestrel, Windows | **0.0360** | **90.1%** |
| LFM3 1.7B, kestrel, Linux | **0.0369** | **90.6%** |

Windows changes nothing here: penguin is the same model on both. **Kestrel misses its limit on both small models, on Linux as on Windows**.

## A card that is full already

Under WDDM the driver's free memory is what Windows would let the program have, whatever others hold. One reply of 256 tokens on v0.43.0 (Granite 4.2 3B, penguin, with its
drafting), beside another server that holds 17.1 GB: with
that server idle the reply ran at the speed it has alone, and while that server answered four requests at under a third of that.

Windows moves the idle server's memory to the computer's, and the reply loses nothing. The second is two servers sharing one GPU as well as its memory: these runs do not
part the two. Plans that count only what the card has left were built and tried here: 3.0 GiB free beside the hour's server, as it should be, and then Granite asked for `--yes` or was refused
where v0.43.0 had answered at full speed. They were taken out again; which of the two Windows should do is open.

## An hour of mixed load

v0.43.0, Granite 4.2 3B at penguin, `--users 8`, twelve clients at once for 60 minutes: questions with one right answer over the OpenAI, Anthropic and Ollama routes, streamed and
not; forced JSON; tool calls; prompts of 1,500 to 6,000 tokens; stories of 800 tokens; clients that leave in the middle. In its first 45 minutes the machine also compiled this branch and ran its tests.

| | |
| :--- | --: |
| Requests (the column in the file counts checks: 123,320, two for a question asked again) | 102,961 |
| Failed, or wrong by the check of its kind | 0 |
| Questions asked again: the same text as alone | 20,359 of 20,359 |
| The server's memory (working set): start, minute 6, 18, 30, 60 | 222, 287, 8,572, 8,575, 8,574 MiB |
| GPU memory: start, end | 19,330, 19,332 MiB |
| Handles: start, end | 397, 306 |

The step from 287 to 8,572 MiB, from minute 8 to 16, is the store in the computer's memory for keys and values that the GPU's cache no longer holds; it stops at its limit of 8 GiB
(`glyd_kv_host_limit_bytes`). Windows also counts the GPU's memory against its commit limit: 4 GB of 37.5 were left with a compiler beside it. Every 15 s: [hour-memory.tsv](hour-memory.tsv).

## What this branch changes

Each with a test, but for the two that say so. "Every system" is a fault that Windows only showed.

| Fault | Now | Where |
| :--- | :--- | :--- |
| The second Ctrl-C in a chat ended it: Windows takes a program's handler away each time it calls it | the handler is set again each time | `glyd-engine/src/cli.rs` |
| A second `glyd serve` ended where port 8000 was taken: Windows words a taken port in its own way | read as a taken port: the next free one, or a refusal in words | `glyd-engine/src/server.rs` |
| Escape codes on the screen | the console is told to read them (no unit test: shown on a real console) | `glyd-engine/src/os.rs`, `entry.rs` |
| Task Scheduler refused the account's name over SSH | the account's identifier is given; where nobody is logged on the service was started by the command itself in this run; since then only a standard account's command does that, an administrator's says that it starts at the next logon (not run again) | `glyd-engine/src/service.rs` |
| `install.ps1 -Uninstall` left the background service, unlike `install.sh` | the service goes first, where it is this folder's program, and the script waits for it to end | `scripts/install.ps1` |
| `glyd service uninstall` said "stopped and removed" of a service that Task Scheduler had not started, which ran on (since this branch starts one itself) | the service is asked to end, as `glyd service stop` does | `glyd-engine/src/service.rs` |
| The wait for the service counted looks: 47 s, as Windows takes two seconds to refuse a connection | by the clock | `glyd-engine/src/service.rs` |
| Nothing said that other programs hold the GPU: under WDDM its free memory does not leave them out | `glyd doctor` says how much they hold, from NVIDIA's management library; the plans are as they were (below) | `glyd-engine/src/doctor.rs`, `dev.rs`, `os.rs` |
| `glyd update` said `\\?\C:\...` | the folder as it is typed | `src/bin/glyd/update.rs` |
| Every system: a chat showed the thinking of a model whose template opens it as the answer, and sent it back as the model's words | shown and kept as thinking | `glyd-engine/src/conv.rs`, `cli.rs`, `server.rs` |
| Every system: a model on the disk did not start with no network, as the Hub is asked for a pre-packed copy first | it runs, and a line says so | `glyd-engine/src/cli.rs` |
| Every system: `glyd fit` printed a `glyd serve` command that would not load the plan (Qwen3.8-27B: linnet for one chat, layers in RAM for a server) | the server's command is of a server's plan | `glyd-engine/src/plan.rs` |

## What still stands before a beta

- **Kestrel's quality on small models**: past its own limit on both, on every system.
- **The release**: v0.43.0, which the documented command installs, has the faults above. A release with this branch has to be installed and run through this again.
- **Not run**: Windows 10 and 11; a GeForce card that also drives a display; an account without administrator's rights; a driver older than 621.40 (the page says 535 or newer);
  a GPU of another generation, or more than one; AMD; winget. The programs are not signed, so SmartScreen asks before a downloaded one starts.
- **The same GPU under Linux**: not to hand, so what is left of the difference in greedy texts is not laid to the system or to the GPU.
- **The service** starts at a logon at the desktop, not at the start of the computer. Such a logon was not tried: the machine was reached over SSH alone. Why one of the two starts
  after a boot failed was not found out; a slow first start of PowerShell is likely.
