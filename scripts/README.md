# scripts/

One row for each file here. "Needs" is what the script cannot run without. "Workflows" are the files of `.github/workflows/`
that name it; a blank means it is run by hand. The corpus scripts write under `corpus/`, which is not in the repository.

Scripts marked **does not run** are kept as the record of a published result and name something that is gone; read them, do not
run them.

## Install, release and the tree

| File | What it does | Needs | Workflows |
| :--- | :--- | :--- | :--- |
| `install.sh` | The installer for Linux and macOS (`curl ... \| sh`): the release's tarballs, each checked against its sha256 and its signature, the background service, then `glyd doctor`. | Network | `release.yml` |
| `install.ps1` | The installer for Windows x86_64: the release's zip, checked against its sha256, under `%LOCALAPPDATA%\Glyd`, then `glyd doctor`. `-Uninstall` (or `GLYD_UNINSTALL=1`) takes out the files it wrote, by name, and its PATH entry, and keeps the models, the cache and the config file. | Network, Windows | `release.yml` |
| `check_install_verify.sh` | Tests `install.sh`'s signature check on a release folder made on the spot: unsigned, signed, refused and skipped cases. | No GPU, no network | `ci.yml` |
| `winget_manifest.sh` | Writes the winget manifests (version, installer, en-US locale) of a release's Windows zip into `winget/manifests/g/Glyd/Glyd/VERSION/`, from the release's `SHA256SUMS-engine`. | Network (cosign, optional: the list's signature) | `release.yml`, `ci.yml` |
| `check_winget.sh` | Checks the three winget manifests of a release (the files, the package and version, the schema each names, the zip's address and its sha256 against the release's `SHA256SUMS-engine`). | Network | `release.yml`, `ci.yml` |
| `../docker/fetch.sh`, `../docker/check.sh` | The Docker images' download of a release's tarballs (the signature of `SHA256SUMS` and `SHA256SUMS-engine`, each tarball's sha256), and the build and check of an image. | Network, Docker | `release.yml`, `ci.yml` |
| `release.sh` | The steps of a release done by hand (RELEASING.md): the tag and its draft release page, the pull request of the formula and winget manifests, the tap, the install check. `--dry-run` writes nothing. | git, curl, `gh` signed in | |
| `release_ready.sh` | Says whether a commit is ready to be tagged: CI's result on it, the version files, the tag, and whether the version is on PyPI. Compiles nothing. | git, curl, `gh` signed in | `release.sh` |
| `check_tree.sh` | Fails where a tracked file is over 1 MiB, or a data file under `benchmarks/`, `research/` or `ibis/results/` is over 64 KB, unless `large-files.allow` lists it. | git | `tree.yml`, `ci.yml` |
| `large-files.allow` | The list `check_tree.sh` reads: the files that may be over its limits, each with its reason. Not a script. | | |
| `test_ignored.sh` | Runs the `#[ignore]`d tests that `glyd-engine/tests/ignored-in-gate.txt` names, each once. | cargo | `ci.yml` |
| `test_after_merge.sh` | Runs the engine's integration tests that `glyd-engine/tests/after-merge-programs.txt` names, each once: the ones that start whole programs and take minutes. | cargo | `ci.yml` |
| `build_site.sh` | Builds the user guide: the models page from the code, then mdBook. | cargo, mdbook 0.4.x | `ci.yml` |
| `build_pages.sh` | Builds the whole Pages site: the root pages of `docs/`, the guide at main, and the guide of each release tag. | git with tags, cargo, python3, mdbook 0.4.x | `ci.yml` |
| `term_svg.py` | Makes one SVG image from terminal captures, the text as captured. | python3 | |

## The engine's checks on a GPU

| File | What it does | Needs | Workflows |
| :--- | :--- | :--- | :--- |
| `ci_gpu_build.sh` | Builds the engine and the GPU library for the CI runner's GPU, reusing an earlier run's build where the sources are the same. | NVIDIA GPU, nvcc, cargo, `GLYD_ENGINE_ARCHS`, `NVCC`, `CARGO_TARGET_DIR` | `gpu-tests.yml`, `ci.yml` (`gpu-bench`), `release.yml` (consumer bench) |
| `ci_serve_small.sh` | Small random models through the run path at penguin: `serve` started twice, a short completion each time; the second start must pack nothing. `CASE+head`: with the model's own draft head, the second start without it, the same replies, those of conversations of several turns that go to the computer's memory and come back too; and before those for one user, where the head must have guessed by the server's own count. `CASE+draft`, `CASE+draft1`: the same with a draft model in the release's own `draft/`, for four users and for one. `/stats` must count what was guessed and kept. | NVIDIA GPU, the engine built, python3 | `gpu-tests.yml` |
| `ci_serve_images.sh` | Images on small random models of each kind of vision tower: every stage of the tower against its CPU reference, then `serve` and the image client checks; and seven of them served as MLX checkpoints. | NVIDIA GPU, the engine built, python3 | `gpu-tests.yml` |
| `ci_serve_mac.sh` | Small random models served on a Mac's GPU as a person starts them, at penguin and a lossy level: what the start says, the checks of `tests/clients/small_check.py`, replies made at once held to the replies alone with `--exact-replies`; and a model with a kind of layer Metal lacks, which runs on the processor and says why; then small models that read images, by `image_check.py`. | a Mac, the engine built with its development commands, python3 | `ci.yml` (`metal`) |
| `consumer_bench.sh` | The consumer benchmarks of a release on this computer's GPU: each row of `benchmarks/consumer/matrix.tsv`, on Glyd and on the other engines installed, by `glyd-engine bench`. | NVIDIA GPU, the models, network | `release.yml` (by hand: `-f task=consumer-bench`) |

## The codec's corpora

| File | What it does | Needs | Workflows |
| :--- | :--- | :--- | :--- |
| `download_corpus.sh` | Downloads the Silesia corpus and the other files the codec's tests and examples read, into `corpus/`. | Network | `ci.yml` |
| `download_bench_corpus.sh` | Downloads the benchmark corpus (logs, JSON, database exports, Parquet; about 7 GB) into `corpus/bench/`. Best-effort. | Network, 7 GB of disk | |
| `download_ext_corpus.sh` | Downloads the telemetry set for record mode (slices of public datasets) into `corpus/ext2/`, with JSON-lines twins (`cargo xtask csv-jsonl`). Best-effort; the taxi trips' CSV only where Python's pyarrow is installed. | Network, cargo | |
| `ext2_jsonl.py` | Turns CSV rows into JSON objects, one a line: `cargo xtask csv-jsonl` does it now, byte for byte, and nothing calls this. | python3 | |
| `download_versions.sh` | Downloads pairs of consecutive versions of real objects (Wikipedia dumps, Linux releases, Ubuntu images; about 5 GB) into `corpus/versions/`. Best-effort. | Network | |
| `download_chain.sh` | Downloads the Linux 6.10 point releases 2 to 14 (about 20 GB) into `corpus/versions/`. Best-effort. | Network | |
| `download_bucket.sh` | Builds a realistic bucket of near-copies over time (about 35 GB) in `corpus/bucket/`. Best-effort. | Network, the two scripts above first | |
| `gate_corpus.sh` | Downloads the terabyte bucket of the store's gate run into a directory. Best-effort, in parallel. | Network, 1 TB of disk | |

## The codec's benchmarks, on this machine

| File | What it does | Needs | Workflows |
| :--- | :--- | :--- | :--- |
| `verify_roundtrip.sh` | Every file given, at every level, on one core and on all, must decompress to the original bytes, and corrupted copies must be refused. | cargo; `corpus/bench/` where no file is given | `ci.yml` |
| `bench_versions.sh` | Glyd's base mode against `zstd --patch-from` on pairs of versions: sizes and times, every rebuild byte-exact. | `corpus/versions/`, zstd | |
| `bench_chain.sh` | The same over a chain of Linux releases: each against the one before, and against the first. | `corpus/versions/` (both download scripts), zstd | |
| `calc_rows.sh` | Measures the rows of the savings calculator (`docs/savings.html`): bytes stored and CPU seconds to decompress, per codec. | `corpus/bench/`, `corpus/ext2/`, `corpus/versions/`, zstd, lz4, GNU `time` (Linux) | |
| `calc_page.py` | Fills `docs/savings.html`'s rows from `calc_rows.sh`'s output. | python3 | |
| `landscape.py` | Every codec on this machine against Glyd, on every kind of data. | python3, the codecs' command lines, the corpora | |
| `landscape_charts.py` | Charts and the README table from a `landscape.py` run. | python3 | |
| `report_suite.py` | Markdown tables from the benchmark suite's JSON lines (`examples/bench_suite.rs`). | python3 | |

## Runs on AWS

Each of these starts instances that cost money and deletes what it made when it ends. They need `AWS_PROFILE` and the `aws`
command. Each script's header says what it costs: read it first.

| File | What it does | Needs beyond AWS | Workflows |
| :--- | :--- | :--- | :--- |
| `aws_workbench.sh` | A workbench on Graviton3 and Sapphire Rapids: `up`, `sync`, `run SCRIPT`, `down`. About $0.70 an hour for the pair until `down`. | ssh | |
| `bench_aws.sh` | The cross-platform benchmark: one instance a type, the Silesia harnesses, results into `benchmarks/<instance type>/`. | ssh | |
| `bench_aws_max.sh` | Where the max level's write time goes on a server core, on three files. Results in `benchmarks/max/<instance type>/`. | ssh | |
| `bench_aws_suite.sh` | The full verification and benchmark program: the round trips, `examples/bench_suite`, and the S3 workflow. | ssh, an S3 bucket | |
| `s3_workflow.sh` | One object-storage workflow per codec: compress, upload, download, decompress, verify, with times and the monthly cost. | An S3 bucket, a dataset directory | |
| `gate_aws.sh` | The store's gate: one instance with NVMe downloads the terabyte corpus and runs `gate_run.sh` against a bucket. | An S3 bucket | |
| `gate_run.sh` | The store's gate itself, on the machine that holds the corpus: zstd and the store, put, get and restore, every read compared. Writes `gate.txt`. | `glyd-store` built, an S3 bucket, the corpus of `gate_corpus.sh` | |
