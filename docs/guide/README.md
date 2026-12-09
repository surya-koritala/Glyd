# The user guide

The source of the guide at https://surya-koritala.github.io/Glyd/guide/. mdBook, plain Markdown in `src/`.

```bash
cargo install mdbook --version 0.4.52 --locked
scripts/build_site.sh /tmp/glyd-guide       # from the repository root; open /tmp/glyd-guide/index.html
```

- `src/api.md` and `src/service.md` are not in git: `cargo xtask gen-reference` writes them from `docs/serve-api.md` and `docs/service.md`. Edit those.
- `cargo xtask gate-docs` fails the build if `benchmarks/gates/m1-gate.sh` has a step that `src/gate.md` does not name, or `m2-gate.sh` one that `src/gate-m2.md` does not.
- `src/models.md` is not in git. `cargo xtask gen-models` writes it from `glyd-engine/src/support.rs`, `levels.rs`,
  `machine.rs`, `kvcal.rs`, `plan.rs`, `runtime/config.rs` and `runtime/describe.rs` on every build. If one of those changes shape, the task stops with the reason: fix it in
  the same change.
- The site's build (`scripts/build_pages.sh`) puts main at `/guide/` and each `v*` tag that has this folder at `/guide/vX.Y.Z/`. CI (`ci.yml`)
  builds it on a pull request that touches the site and deploys it on a push to main that does; a release's run deploys it with its tag's guide
  (`gh workflow run ci.yml --ref main -f task=site`, which builds and deploys main by hand).
- Rules: a command goes in only after it was checked against the code on main; a number goes in with its machine and a
  link to its log; a feature in an open pull request is not described until it merges. Short plain sentences.
- When a change makes a page wrong (a flag, a default, a level), fix the page in that change.
