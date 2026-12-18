- A LoRA adapter loaded while the server runs is read through one handle: its folder and files are opened by name without following a link and without
  waiting, each checked to be a regular file within its size limit on that handle, and read through it within two minutes. A link, a pipe or a device put in
  an adapter file's place is refused at once, and a file system that stops answering no longer holds the load route.
- `glyd ps`, `glyd stop` and `glyd service pin` say that a service started by an older glyd is running and must be restarted, not that it is not running.
- `glyd ps` asks the models' servers side by side, 1.5 s for all of them, and lists one that does not answer as such instead of failing.
- The command `glyd cluster` prints to take the write from a model's paths checks in the command itself that each folder is a real folder and each file a
  regular file, not a link.
- `glyd serve --uds` takes away the empty private folders a start killed while making its socket left beside it.
