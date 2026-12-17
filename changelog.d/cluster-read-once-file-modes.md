- `glyd cluster`: model files that their group or others may write are read in full at every check (an Ubuntu login's
  umask 002 makes every file it writes so: a 59 GB release was read three times at start-up). `up` and `join` now say
  so once: how much each start reads again, and a `chmod g-w,o-w --` naming exactly the files and folders that may be
  written (a few, quoted; no command where a path cannot be named safely), which lets them be read once. Glyd's own downloads take the group's and others' write away from the files and folders they make (no right is
  ever added, so a umask of 077 or 027 stays as it was), so they are read once.
