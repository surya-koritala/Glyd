- Glyd's GPU code now comes in packages, one for each kind of GPU. The installers and `glyd update` install a small program and
  fetch the one package this computer's GPU takes; a computer with no network installs it from a file. `glyd backend list` shows
  what each is worth here, asked in processes of their own, so one that crashes takes nothing with it, and `glyd doctor` says which
  is used (docs/backends.md). (#160)
- A model that no longer loads goes on with the package of kernels that loaded it before, and where none of a new version's kernels
  run on the GPU, the service starts its models with the program the update replaced, and says so. (#160)
