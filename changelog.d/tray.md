- Glyd has an icon: `glyd tray` puts it in a Mac's menu bar, or in the system tray of Windows and of a Linux desktop. Its menu shows what the background service is doing and
  opens the chat page, loads, unloads, keeps loaded, downloads and deletes models, sets how long an idle model stays and which model a request that names none gets, and
  starts or stops the service. It is a small program of its own beside `glyd`, with none of the engine in it, and asks the service over this computer's own address with this
  account's proof (docs/tray.md). (#585)
- The background service has the chat page too: `http://127.0.0.1:11434/chat`, with every downloaded model to choose from. (#585)
- `default_model` in the config file names the model of a request that names none; `glyd config set KEY VALUE` and `glyd config unset KEY` change one key of the file and leave
  its other lines as they are; `glyd service start`, `restart` and `login on | off` start the installed service, start it again, and say whether it starts at login. (#585)
