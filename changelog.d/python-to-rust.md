- The repository's checks and generators that CI runs are Rust, not Python: `cargo xtask gate-docs`, `gen-models` and `gen-reference`
  build and check the guide's pages (scripts/check_tree.sh and scripts/build_site.sh run them; a contributor needs cargo and mdBook, not python3).
- The route tables' tool is `cargo xtask route-tables` (tools/autotune/tables.py before), and its checks are xtask's tests: CI's Versions agree job
  no longer runs Python.
- The kernels job's register check is `cargo xtask kernel-regs`, and the fuzz seeds are `cargo xtask fuzz-seed` (fuzz/seed.py before; OSS-Fuzz's
  build.sh runs it too).
