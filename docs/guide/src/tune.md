# The fastest settings for your computer

`glyd fit MODEL` reckons how a model will run. `glyd tune MODEL` tries it: it starts the model with one setup after another, times replies on
each, and says which is fastest on this computer.

```bash
glyd tune MODEL
```

It takes a few minutes and says how long before it starts. Ctrl-C stops it and changes nothing.

In Glyd Code it is a line of the settings: `/glyd`, *Find the best settings for this computer*, in the terminal, and *Settings*, *Glyd* on the page. It tries what a coding agent does,
shows what it found, and writes only what you choose. You can stop it at any time.

## What it tries

- Guessing words ahead (drafting) and not guessing.
- The chat lengths that change where the model's parts are kept: a shorter chat can leave room for more of the model on the graphics card.
- Four places for people where your settings have fewer, as some models guess nothing on a server of one place. Models with short convolutions and no experts guess
  ahead on one place too.
- The memory of the chats compressed (`--kv lossless`), where the plan says that the chat is longer for it. The answers are the same, and nothing is guessed ahead with it.
- With `--for many`, how many people are answered at once.

The quality stays the one you have. A setup with other weights is shown apart where there is one, and is never the first answer. Nor is a setup
that shortens the chat you have, or takes away places for people: those are listed under "Faster, but", each with what it costs, such as
"13% faster, half the chat length". Where nothing is faster that keeps what you have, it says so, and the answer it suggests is to keep your settings.
Speeds within 5% of each other count as the same, and then the longer chat wins.

## What you use it for

| | It times |
|---|---|
| `--for chat` (what it does when you name none) | one person's replies |
| `--for code` | a coding agent's long prompts, and a text written again with a change |
| `--for many --users N` | N people at once, all their words together |

`--minutes N` gives it more or less time; it is 4 minutes without. What there is no time for is left out, and it says so.

## What it changes

Nothing before you say yes. Then the settings go into the model's own section of [the config file](config.md), where `glyd run`, `glyd serve` and
the background service read them. Only what the setup needs is written. `glyd tune MODEL --undo` puts back what was there before, by any of
the model's names.

`--yes` takes the best setup without asking, and only where it gives up nothing. `--json` prints every setup with its timings and writes nothing
unless `--yes` is there too.

Close other programs that work the graphics card or the processor first. If one is busy, `glyd tune` says which and does not start, and if one gets busy
meanwhile it offers nothing. Models the background service has loaded make way, and are loaded again at the end.

The fastest settings can change with a new graphics card, a new driver, a new version of Glyd or new files of the model. The first start after
such a change says so in a line, and you can run `glyd tune` again.
