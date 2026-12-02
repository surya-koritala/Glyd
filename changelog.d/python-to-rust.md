- The repository's checks and generators that CI runs are Rust, not Python: `cargo xtask gate-docs`, `gen-models` and `gen-reference`
  build and check the guide's pages (scripts/check_tree.sh and scripts/build_site.sh run them; a contributor needs cargo and mdBook, not python3).
- The route tables' tool is `cargo xtask route-tables` (tools/autotune/tables.py before), and its checks are xtask's tests: CI's Versions agree job
  no longer runs Python.
- The kernels job's register check is `cargo xtask kernel-regs`, and the fuzz seeds are `cargo xtask fuzz-seed` (fuzz/seed.py before; OSS-Fuzz's
  build.sh runs it too).
- The `gpu` job's server checks are the engine's own development commands: `glyd-engine concurrentcheck URL` (several users at once against a served
  model), `glyd-engine opscheck MODEL` (health, readiness, metrics, traces and a graceful drain of a `serve` it starts) and `glyd-engine listeners PID`
  (the TCP listeners a process holds, on loopback or not); they were scripts/ci_concurrent_check.py, tests/ops_check.py and scripts/listener_scan.py.
- Starlings' native candidate is checked by `cargo xtask starlings-candidate DIR` (the same refusal codes as scripts/verify-candidate.py), and the
  beta installer's test is a Rust test of starlings-cli (`cargo test -p starlings-cli --test packaging`). The GPU bench and the Homebrew check read
  their JSON with jq, and the release's engine build no longer installs Python.
- scripts/verify_roundtrip.sh corrupts its compressed files with `cargo xtask corrupt IN OUT SEED` (the same mutations for the same seeds as
  the Python it held), so CI's round trip of the CLI needs no Python.
