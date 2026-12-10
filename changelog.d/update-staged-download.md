- `glyd update` downloads into a staging folder beside the install, and a download that is cut off goes on from where it stopped the next time.
  Each file is checked there before anything changes, and the new build is put in place one file at a time so that `glyd` runs at every moment; a
  swap that is cut off is finished by the next `glyd update`. The build it replaced is kept: `glyd update OLD` puts it back with no download.
- `glyd update --download` downloads and checks a release and stops there; `glyd update` then puts it in place with no download, offline too.
  `glyd update --check` and `glyd ps` say when a release is staged. Where `glyd run` or `glyd serve` finds a newer release (at most once a day), they
  start that download in the background for an install of install.sh's or install.ps1's; `GLYD_NO_UPDATE_DOWNLOAD=1` stops the download alone.
- After an update the background service is restarted on the new build on macOS (launchd) and Windows (the scheduled task) as on Linux, once it
  answers no request (ten minutes at the most; still busy then, it is left on the old build and the command that restarts it is said).
- `install.sh --uninstall` and `install.ps1 -Uninstall` also take out the build an update kept and its staging folder.
