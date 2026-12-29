# v0.44.0 from install to uninstall, on Linux, Windows and a Mac (2026-12-28)

What a new user does, run on one computer of each system with a pre-release build of v0.44.0 (0.43.1rc155, commit c78083b76). What changed in the program between
that build and v0.44.0: `glyd code` asks for a longer context on a Mac and on a computer without a GPU, and `glyd fit --cluster` on a Mac plans for the machines that are named.

| | Linux | Windows | Mac |
| :--- | :--- | :--- | :--- |
| Machine | a desktop PC, 60 GB of RAM | AWS g5.xlarge, 16 GB of RAM | a MacBook with an M1 Max, 32 GB |
| GPU | GeForce RTX 4080 SUPER, 16 GB | A10G, 24 GB | the M1 Max's own |
| System | Ubuntu 24.04 (a new container) | Windows Server 2025 | macOS 27 |

Windows 10 and 11 were not run, nor a GeForce card on Windows.

## What passed and what failed

"yes" ran and passed. "-" was not run there.

| What | Linux | Windows | Mac |
| :--- | :--- | :--- | :--- |
| The install line, Enter once at the model it offers, an answer in the chat | yes | yes, at the second try (below) | yes, with a smaller model named by hand |
| `glyd doctor`, `backend list`, `ls` | yes | yes | `doctor` and `ls` |
| Two small models: the first run packs them, the second starts from the pack | yes | yes | one model |
| OpenAI, Anthropic and Ollama forms of the API, streamed and not, tools, a JSON schema, eight requests at once | yes | yes | - |
| A client that leaves in the middle of a reply | yes | yes | - |
| Ctrl-C at a server, in a reply of a chat (three times) and at its prompt | - | yes | - |
| A second server without a port takes the next free one | yes | yes | - |
| Without a network | - | yes | - |
| Images through every API that takes one | - | yes | not supported |
| An answer from larger models of three families (16 to 19 GB of weights) | one of them | yes | - |
| `glyd update` to v0.43.0, a pack of the new build read by it, and the new build again | - | yes | - |
| `glyd code`: it opens, finds and mends a bug, runs the test, and leaves nothing running | yes | yes | **stopped**: the context was too short |
| Uninstall as documented | yes | yes | yes |

- **`glyd code` on the Mac** stopped with the 8,192 tokens it was given. With a server of 32,768 tokens it read a file and answered. v0.44.0 asks for a longer context itself;
  that change has unit tests and has not run on a Mac.
- **The first try on Windows** ended while the 18.5 GB model loaded: `memory allocation of 319291392 bytes failed`. Windows counts what a program takes of the graphics
  card against RAM and the page file together, and this machine's page file could not grow, because its disk had been made larger since Windows started. After a restart the
  same steps passed. With the page file fixed at 4 GB it
  ended the same way again: leave the page file on automatic.
- **The background service on Windows** did not start: it starts when somebody logs on at the desktop, and this machine was reached over SSH alone. Such a logon has not been run.
- **Scores beside Linux's**: not compared. One model's scoring needs more RAM than the Windows machine has, and the others had no scores from Linux to stand beside.

## The public v0.44.1 (2026-12-29)

v0.44.0 was tagged and never published. v0.44.1 has all of it, two mends for Windows and the Mac, and was run from its public address, with the installer's checks on:

| | Linux | Windows | Mac |
| :--- | :--- | :--- | :--- |
| Machine | the desktop PC above | the AWS g5.xlarge above | AWS mac-m4pro.metal, M4 Pro, 48 GB, macOS 26.7 |
| The install line, `glyd --version` | yes | yes | yes, with the offered model taken by Enter |
| An answer from a model | yes | yes | yes |
| `glyd update` from v0.43.0, and an answer after it | yes | - | - |
| `glyd code`: it opens, finds and mends a bug, runs the test, and leaves nothing running | - | - | yes, with Nemotron 3.5 Lightning at kestrel, in a context of 65,536 tokens |
| Uninstall as documented | - | yes | yes |

After the uninstall the Mac keeps `~/.config/glyd`, `~/.local/share/glyd` (Glyd Code's conversations) and `~/.local/state/glyd`.
