# What fits on a machine

Pick a release and a machine, and this page shows what `glyd fit` says of them: the level, the context, how many users at once, the speed it
predicts, and the steps of the ladder it takes where the release does not load as asked. The answer is made in the page by `fit`'s own code,
the engine's planner built for WebAssembly from the same commit as this guide, out of the release's `config.json` and its files' headers.
Nothing is sent anywhere and nothing is installed.

<style>
.fit-form { display: grid; gap: 0.6em; max-width: 48em; }
.fit-field { display: flex; flex-direction: column; gap: 0.2em; flex: 1 1 12em; }
.fit-field small { opacity: 0.8; }
.fit-row { display: flex; gap: 1em; flex-wrap: wrap; }
.fit-form select, .fit-form input, .fit-form textarea, .fit-form button {
  font: inherit; color: var(--fg); background: var(--bg); border: 1px solid var(--table-border-color); border-radius: 3px; padding: 0.3em;
}
.fit-form textarea { font-family: var(--mono-font, monospace); font-size: 0.85em; }
.fit-form button { justify-self: start; padding: 0.3em 1.4em; cursor: pointer; }
.fit-status { font-style: italic; }
</style>

<div id="fit-calculator">
<p>The calculator runs in the page, with JavaScript and WebAssembly. Without them the same answer is one command on a computer with Glyd:
<code>glyd fit MODEL --machine PRESET</code> (a name that is not a preset prints the list of them).</p>
</div>
<script src="fit/calculator.js"></script>

## What it reads

- The releases offered are the [catalog](catalog.md)'s releases whose files' headers this repository records: their `config.json`, and the
  name, type and shape of every tensor, which `glyd fit` reads from the Hub by range requests. Another release is planned from its
  `config.json`, pasted: from the config alone the sizes are the planner's estimate, where `glyd fit` on a computer reads the headers too.
- A machine is one of `fit`'s presets (`--machine PRESET`), or a preset with its GPUs' count, their memory or the computer's free memory
  changed. The page then shows that machine as the file `glyd fit --machine FILE` reads.
- The speeds are predictions from the GPU makers' figures for one user at about 1,000 positions, what `fit` gives for a machine it is not run
  on. On your computer, `glyd fit` without `--machine` measures the GPU's memory rate and uses what earlier runs there reached.
- The plan is of the release as given and not yet downloaded: nothing else is looked for (a pre-packed download, an earlier load's figures).
- The planner is the released program's: it runs on drivers of CUDA 12 as the release builds do.

## The same on a computer

```bash
glyd fit ibm-granite/granite-4.2-3b --machine rtx4080s
glyd fit ibm-granite/granite-4.2-3b --machine machine.json --json
```

`fit --json` is the JSON the page's table is read from. `fit` exits 0 where `run` would load the plan, and 3 where `run` would refuse.
