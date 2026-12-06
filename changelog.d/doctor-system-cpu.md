- `glyd doctor` prints two more lines, first: `system` (the operating system, the kernel's release, the architecture) and `CPU` (the
  processor's model and the threads the process may run on). What the system does not say is `unknown`; neither line is ever a
  failure. `doctor --json` has them as `kernel`, `cpu` and `threads`. docs/doctor.md explains every line `doctor` can print: what it
  shows, when it counts as a thing to fix, and the fix.
