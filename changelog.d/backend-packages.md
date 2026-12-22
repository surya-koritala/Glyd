- Glyd's GPU code now comes in packages, one for each kind of GPU. The installers and `glyd update` install a small program and
  fetch the one package this computer's GPU takes; a computer with no network installs it from a file. `glyd backend list` shows
  what each is worth here, asked in processes of their own, so one that crashes takes nothing with it, and `glyd doctor` says which
  is used (docs/backends.md). (#160)
- A model that no longer loads after an update goes on with what loaded it before: the service starts it with the other package of
  kernels, or with the program the update replaced, and says so. (#160)
