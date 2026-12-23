- Windows: `glyd run` and `glyd serve` with no `--port` take the next free port where 8000 is taken, as on Linux and macOS, and a taken `--port` is
  refused in words with the next one to try. Windows says "Only one usage of each socket address", which was not read as a taken port, and both ended.
- Windows: Ctrl-C stops a reply each time it is pressed. The second one in a chat ended the chat, because Windows takes a program's handler away each
  time it calls it.
- Windows: the console is told to read the colours and the progress line. A console that is not told showed their codes (`[2m`) around the thinking.
- Windows: `glyd service install` gives Task Scheduler the account's identifier in place of its name, so the task is made over SSH too, where the name was
  refused and the logon's Run key was used. Where nobody is logged on at the desktop, a standard account's command
  starts the service itself; an administrator's says that it starts at the next logon.
- Windows: the install script's `-Uninstall` takes the background service out first, as on Linux and macOS. It left the service running with `glyd.exe` in place, and the
  logon's entry that starts it.
- Windows: `glyd update` says the install's folder as it is typed (`C:\...`, not `\\?\C:\...`).
- A chat in the terminal shows a model's thinking as thinking where the model's template opens it (Granite 4.2, Qwen3.8). It was shown as the answer, with a bare
  `</think>` after it, and was sent back to the model as its own words on the next turn. All platforms.
- `glyd fit` without `--users` prints the commands that load what it planned: the plan of one chat is `glyd run`'s, and where a server would load another level or context
  (a model with recurrent states keeps more for each user) the `glyd serve` command and the chart's values are of the server's own plan. All platforms.
- A model that is on this computer runs when the Hugging Face Hub cannot be reached, with a line that says no pre-packed download was looked for. It ended with "Check the
  network connection" unless `HF_HUB_OFFLINE=1` was set. All platforms.
- Windows: `glyd doctor` says how much of the GPU other programs hold. Under the WDDM driver the free memory does not leave it out.
