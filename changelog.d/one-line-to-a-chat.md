- Installing: a person at a terminal reads a few lines instead of every step, on Linux, a Mac and Windows (`GLYD_VERBOSE=1` has them all, as a log does). On Linux and
  a Mac new terminals find `glyd` by themselves, as on Windows: the installer adds one line to the shell's startup file, says so, and `--uninstall` takes it out again
  (`GLYD_NO_PATH=1` leaves the file as it is). At a terminal on Linux, a computer without an NVIDIA GPU that Glyd can use gets the engine too, which runs models on
  the processor (slowly); before, it got the file compression alone. An NVIDIA card whose driver is not installed is said, with what to install.
