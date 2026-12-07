- The user guide has a fit calculator, "What fits on a machine": pick a release and a machine (one of `fit`'s presets, or one with its GPUs'
  count, their memory or the computer's free memory changed) and the page shows what `glyd fit` says, its table, its text and the command to
  run it on a computer. The answer comes from `fit`'s own planner built for WebAssembly and run in the page; a pasted `config.json` is planned
  too. `fit --machine FILE` reads the machine file the page writes for a changed machine.
