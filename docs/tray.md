# The icon in the menu bar

`glyd tray` puts Glyd's icon in the menu bar of a Mac, or in the system tray of Windows and of a Linux desktop. Its menu says what
[the background service](service.md) is doing and does what a person asks of it most: open the chat page, load or unload a model, download one, change how
long an idle model stays.

It is a small program of its own, `glyd-tray`, beside `glyd` in the releases for macOS, for Windows and for Linux with the engine. None of the engine is in it.
What it shows and does goes through the service's HTTP API on this computer, with this account's own proof (as `glyd ps` and `glyd stop` do), or through a `glyd`
command where the service cannot do it: its own start, the config file, an update.

```
glyd tray            # show the icon (one for each account)
glyd tray --print    # print the menu as text and end
```

## What the icon says

| The icon | The service |
|---|---|
| dim | does not run |
| plain | runs, with no model loaded |
| with a dot (green on Windows and Linux) | holds a loaded model |
| with a ring (an amber dot on Windows and Linux) | loads or downloads a model, or starts or stops |

The first line of the menu says it in words. The icon follows the service's events, so a model that a request loads, or that `glyd stop` unloads, shows at once; when
the service is stopped and started again, the icon finds it by itself.

## The menu

- **Open the chat page**: the service's own page, `http://127.0.0.1:11434/chat`, in the browser. It has every downloaded model to choose from.
- **Models**: each downloaded model, with what it is doing (loaded, answering, asleep), the GPU memory it takes and when it is unloaded if no request comes. For
  each one: chat with it, load it, unload it, keep it loaded (`glyd service pin`), and use it where a request names no model (`default_model`).
- **Download a model**: the names Glyd knows (`glyd names`), or the name on the clipboard: `ORG/NAME`, or a model's page on Hugging Face. Progress shows at the top of the
  menu, where the download can be stopped; asked for again, it goes on from where it stopped. A download needs `allow_pull = true` in the config file, which is off
  until it is allowed: the menu offers it.
- **Delete a model's files**: the downloaded models with their sizes; a click on one deletes its files (`glyd rm`).
- **The service**: installed where it is not, started, stopped, started again.
- **Settings**: how long an idle model stays loaded (`keep_alive`), whether the service starts at login, whether this icon does, and the config file in an editor. A
  setting is written into [the config file](config.md)'s `[global]` as `glyd config set` writes it, the file's other lines left as they are. The service reads the file when it
  starts: with no model loaded it is started again at once, else the menu offers it.
- **Look for an update**: what `glyd update --check` says. Once a day the icon looks by itself, unless `update_check = false` (or `GLYD_NO_UPDATE_CHECK=1`). Where there is a
  later release, the menu offers `glyd update`. An update replaces the icon's program too, but the icon that is shown stays the old one until it is quit and shown again
  (`glyd tray`): the menu says so, and so does `glyd update` in a terminal.

What went wrong (a model that did not load, a download that failed) is said at the top of the menu until it is dismissed.

## Where it runs

- **macOS** 11 or later: a menu bar item, with no icon in the Dock.
- **Windows** 10 or later: an icon of the notification area. Windows may put a new icon behind the arrow beside the clock; it can be dragged out.
- **Linux**: any desktop that shows StatusNotifierItem icons: KDE, XFCE, Cinnamon, and GNOME with its AppIndicator extension (Ubuntu has it on). Where there is none, `glyd tray`
  says so. The clipboard is read with `wl-paste`, `xclip` or `xsel`.

A service that wants an API key (`GLYD_API_KEY`) is met with the key in the icon's own environment. Quitting the icon leaves the service as it is.
