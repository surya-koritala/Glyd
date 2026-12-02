- The repository's checks and generators that CI runs are Rust, not Python: `cargo xtask gate-docs`, `gen-models` and `gen-reference`
  build and check the guide's pages (scripts/check_tree.sh and scripts/build_site.sh run them; a contributor needs cargo and mdBook, not python3).
