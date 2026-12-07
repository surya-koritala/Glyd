# examples/

These are the codec's measuring programs: benchmarks, probes and trials written while the compression format was built. They are
not examples of how to use the library, and none needs a GPU. One row for each file.

Run one with

```
cargo run --release --example NAME -- ARGS
```

from the repository's root (the corpus paths are relative to it). The table gives `ARGS`; `[x]` is optional and `[x=3]` is its
default.

**Needs** is the data the program reads:

- `Silesia`: the Silesia corpus in `corpus/` (`scripts/download_corpus.sh`).
- `ext`: `corpus/ext/` (the same script).
- `bench`: `corpus/bench/` (`scripts/download_bench_corpus.sh`).
- `ext2`: `corpus/ext2/` (`scripts/download_ext_corpus.sh`).
- `a file`: any file you name; the kind is in the row.
- `none`: it makes its own data.

**One-off** marks a program its own header calls scratch, or one written for a single question that has been answered. It may
panic on a missing argument in place of printing its usage. The others are kept as tools.

The arguments were read from each file's header and `main`, and each command below was then run once on a Mac with them (built with `--profile ci`, which
is the release code without fat LTO). None of the 73 programs prints a usage text: `--help` is taken as a file name by 54 of them (a panic, or an index out of
range where an argument is missing), 17 ignore it and run on whatever data they find, and two (`bench`, `speed_ceiling`) had not ended after 10 seconds.
The runs used made-up data in place of the corpora, enough for each program to run to its end: twelve small files named as Silesia's, a 140 MB file of JSON
lines as `corpus/ext/gharchive.json`, a few other small files and a sequence dump made for the purpose. The numbers they printed mean nothing. Not run to
the end: `speed_ceiling` (still going after 60 seconds), `parquet_probe` and `resnappy_probe` (there was no Parquet file to give them: each stopped at the
missing file), and `shape_gain` past its first rows (no `corpus/ext2`).

## Benchmarks

| File | What it measures | ARGS | Needs | One-off |
| :--- | :--- | :--- | :--- | :--- |
| `bench_suite.rs` | The suite behind the codec's published benchmarks: Glyd against zstd -3, zstd -19 and LZ4 on large files and small objects, every decode checked. Rows go to a JSON-lines file. `CONTRIBUTING.md` points here for codec speed. | `[--threads N] [--repeats R] [--slow-repeats R] [--out FILE] [--large] [--small] [--codecs a,b,c] [--files f1,f2] [--max-bytes N] [--dir DIR]` (`--large` or `--small` runs that half alone; the codecs are `glyd-default`, `glyd-max`, `glyd-ultra`, `glyd-max-rec`, `glyd-ultra-rec`, `zstd-3`, `zstd-19`, `lz4`; another word panics) | bench | |
| `bench.rs` | The first benchmark harness: Silesia, enwik8 and a workload set, with a CSV and the gates of the original goal. | `[--silesia] [--enwik8] [--workload] [--all] [--csv FILE] [--gates] [--fast] [--strict]` | Silesia | |
| `quick3.rs` | Ratio, compression and decompression speed on Silesia, with liblz4 decoded in the same run; appends to `quick3_log.csv`. | `[label] [runs=3] [min_s=0.3] [-v] [--fast] [--turbo]` | Silesia | |
| `v7_bench.rs` | The max level on Silesia against zstd -3 and -1 in one run, round trips verified; the extended corpus where it is there. | `[runs=3] [min_s=0.3]` | Silesia, ext | |
| `ultra_bench.rs` | The ultra level on Silesia against the max level and zstd -16 and -19. | `[runs=3] [min_s=0.3] [file-filter]` | Silesia | |
| `ext_ultra.rs` | The extended corpus at the ultra level against zstd -16 and -19: ratio and decode speed per file. | `[file-filter]` | ext | |
| `field_survey.rs` | Every codec built in against liblz4 on ratio, compression and decompression speed: does any win on all three? | `[runs=3] [min_secs=0.5]` | Silesia | |
| `mc.rs` | Multi-core decode on Silesia, best of 7. | | Silesia | |
| `parallel_ratio.rs` | Ratio and speed of the parallel paths next to the sequential ones, per level. | | Silesia | |
| `ratio_only.rs` | The exact Silesia ratio with no timing; per-file lines with `-v` or a file name. | `[file] [-v]` | Silesia | |
| `scale.rs` | Max-level throughput at 1, 2, 4, 8 and 10 threads. | `FILE` | a file | yes |
| `small_objects.rs` | Small objects with and without a dictionary: ratio per object size, zstd and Glyd. | `[FILE]` (default `corpus/ext/gharchive.json`; over 128 MB: it measures the first half and trains on the second) | ext | |
| `small_speed.rs` | Small objects with a prepared dictionary: ratio and both speeds, Glyd --max against zstd -3. | `[FILE]` (default `corpus/ext/gharchive.json`; over 128 MB, as `small_objects`) | ext | |
| `dict_gain.rs` | Small objects with and without a trained dictionary (Glyd --max, zstd -3). | | bench | yes |
| `shape_gain.rs` | What a shape dictionary could give small objects, against zstd with a trained dictionary. | | bench, ext2 | yes |
| `bucket.rs` | A bucket compressed across its objects: each object against the stored one it shares most with; totals against zstd -3. | `[--zstd19] FILE...` (in arrival order) | files | |
| `versions.rs` | How much of a new version is new: chunk dedup against the old version, and `zstd --patch-from`. Needs the `zstd` command. | `OLD NEW [mean-chunk=8192]` | two files | |
| `base_delta.rs` | A new version compressed against its base with Glyd, byte-exact and timed, beside the plain size. | `OLD NEW [ultra]` | two files | yes |
| `pair.rs` | A version against its base, and alone: bytes and times. | `BASE NEW` | two files | yes |

## Ceilings and floors

| File | What it measures | ARGS | Needs | One-off |
| :--- | :--- | :--- | :--- | :--- |
| `speed_ceiling.rs` | How fast a decompressor can go on this machine on one core: memcpy and memset against liblz4 and Glyd. It runs for minutes. | | Silesia | |
| `floor.rs` | The decode floor: an ablation ladder over Silesia's real token streams, one cost removed at each rung. | | Silesia | |
| `cfloor.rs` | The compression ceiling ladder over Silesia: memcpy, checksum, hashing, probing, a greedy parse. `NOCHECK` in the environment skips its check. | | Silesia | |
| `zstd_bound.rs` | What zstd's higher levels reach on Silesia inside a 2 MB window, as an upper bound for the max format. | `[levels...]` | Silesia | |
| `huff_speed.rs` | How fast interleaved Huffman decodes: the gate for entropy coding. | | Silesia | yes |
| `rans_speed.rs` | How fast interleaved rANS decodes. | | Silesia | yes |
| `huff_probe.rs` | What Huffman coding costs and saves per block with the real coder, and the decode time. | | Silesia | yes |

## Profiling loops

| File | What it does | ARGS | Needs | One-off |
| :--- | :--- | :--- | :--- | :--- |
| `max_profile.rs` | Decodes every Silesia file at the max level round-robin for some seconds and prints MB/s: for `perf record`. | `[secs=5] [file-filter]` | Silesia | |
| `v7_parse.rs` | The max level's parse alone, timed in 256 KB blocks next to the whole compression. | `[runs=5] [min_s=0.2]`, or `--loop [secs=8]` | Silesia | |
| `fastloop.rs` | Compresses the Silesia files in a loop for 4 seconds, to be sampled. | `[--fast]` | Silesia | yes |
| `enc_loop.rs` | The max level's compression loop over the first 256 MB of a file. | `FILE` | a file | yes |
| `inv_loop.rs` | Loops the record rebuild of a file, to be sampled. | `FILE` | a file of records | yes |
| `small_decode_loop.rs` | A decode loop over small objects with a dictionary. | `[size=1024]` (reads `corpus/ext/gharchive.json`, over 128 MB; ends after about 8 seconds) | ext | yes |
| `small_encode_loop.rs` | A compress loop over small objects with a dictionary. | `[size=1024]` (as `small_decode_loop`) | ext | yes |
| `dec_cpu.rs` | One decode of a `.glyd` file in one of several ways, to be timed by `/usr/bin/time`. `GLYD_THREADS` sets the threads. | `FILE.glyd MODE` (`fresh`, `fresh-seq`, `kept`, `kept-raw` or `kept-seq-raw`) | a `.glyd` file | yes |
| `max_split.rs` | Where the max level's time goes on a file, on one core. `GLYD_BITS="17,16"` sets the table sizes. | `FILE` | a file | yes |
| `ldm_time.rs` | Times the long-distance matcher on a file and prints what its matches cover. | `FILE [any word: the matcher's other mode]` | a file | yes |

## Probes of the format and the parse

All of these are one-off: each answered one question about the format while it was designed.

| File | What it measures | ARGS | Needs |
| :--- | :--- | :--- | :--- |
| `token_stats.rs` | Which 8-bit token layout has the fewest escapes, from the real length and offset distributions. | | Silesia |
| `lzav_decomp.rs` | Whether LZAV's ratio comes from its byte format or its parse: each parse costed in the other's format. | | Silesia |
| `coder_overhead.rs` | The ultra level's output next to the order-0 estimate of its parse. | | Silesia |
| `coder_probe.rs` | Where the coder's bytes go against the ideal. `GLYD_MERGE` sets the block merge. | `lit FILE`, or `seq DUMP` (a dump as `code_seqs`'s, with its `.input`) | a file, or a `code_seqs` dump |
| `code_seqs.rs` | Glyd's entropy stage on zstd's sequences of a file: the section sizes. `GLYD_MERGE=k` codes k blocks as one. | `FILE` (records of four u32, `litLen matchLen offset rep`, a block's end a record with `matchLen` 0, as `ZSTD_generateSequences` gives them; the input they cover is read from `FILE.input`; `parse_stats`'s dump has three u32 a record and is not this one) | a sequence dump and its `.input` |
| `lencode_est.rs` | Estimated sequence bits under Glyd's length codes and under zstd's. | | Silesia |
| `lit_context.rs` | What literal context is worth: order-0 entropy of the literals against entropy under cheap contexts. | | Silesia, ext where it is there |
| `parse_stats.rs` | What the max level's parse finds on a file, against the ultra parse. `GLYD_SEQ_OUT` writes the sequences. | `FILE` | a file |
| `prior_stats.rs` | Code histograms of a parse over Silesia, normalised: the ultra parse's starting prices. `ULTRA=1` for the ultra parse's own. | | Silesia |
| `rep_stats.rs` | How the ultra parse uses repeat offsets, per file. | | Silesia |
| `section_sizes.rs` | Bytes per section of the ultra output of one file. | `NAME` (a file of `corpus/`) | Silesia |
| `table_size_est.rs` | Bytes per entropy table under the current encodings and candidate ones. | | Silesia |
| `table_stats.rs` | How often the ultra level's blocks carry fresh entropy tables. | | Silesia |
| `reuse_probe.rs` | How often a max-level stream's blocks reuse the previous block's tables. | `FILE.glyd` | a `.glyd` file |
| `zstd_anatomy.rs` | What zstd -19 spends where, from its frame format, next to Glyd's ultra parse and output. | | Silesia |
| `small_anatomy.rs` | One small object with a dictionary: where its bytes go. | `[FILE] [size=4096]` (default `corpus/ext/gharchive.json`, over 128 MB as `small_objects`) | ext |
| `cm_trial.rs` | The context-mixing coder on a slice: size and speed. | `FILE [bytes=16 MiB]` | a file |

## Probes of base mode, records and containers

Also one-off.

| File | What it measures | ARGS | Needs |
| :--- | :--- | :--- | :--- |
| `base_cov.rs` | Far-match coverage of one unit against its base. | `OLD NEW [unit=1]` (a unit is 32 MB of NEW, so both files are longer than 32 MB) | two files |
| `base_units.rs` | Per-unit compressed size of a base-mode stream, and the plain size of the same units. | `OLD NEW` | two files |
| `map_probe.rs` | How a unit's sparse anchors land in the base's map. | `BASE NEW` | two files |
| `rec_time.rs` | Times the record transform and its inverse on a file. | `FILE` | a file of records |
| `rec_trial.rs` | The record transform on a slice: the image's size through the max level against the plain size. | `FILE [any word: the image's anatomy too]` | a file of records |
| `rec_diff.rs` | The record transform and its inverse on a file: the lengths and the first byte that differs. | `FILE` | a file of records |
| `rec_micro.rs` | The cost of the pieces of a record rebuild. | | none |
| `inv_bench.rs` | The record inverse's throughput per column type, on 2 million made-up lines. | | none |
| `shape_dbg.rs` | Trains a shape dictionary on a file's first 4 MB and prints it, then 400 objects' raw, image and compressed bytes by column. | `FILE [size=1024]` | a file of records, over 4 MB |
| `open_probe.rs` | What opening a container costs and yields. | `FILE` | a container file |
| `opened.rs` | What opening a deflate container yields: the plain text and the recipe sizes, at each level. | `FILE` | a gzip or zip file |
| `zip_entries.rs` | Each local entry of a zip, and whether it opens. | `FILE.zip` | a zip |
| `parquet_probe.rs` | A Parquet file with snappy pages, three ways: as it is, opened, and opened and modeled. | `FILE.parquet` | a Parquet file |
| `resnappy_probe.rs` | How many snappy pages of a Parquet file the compressor's port writes back byte for byte. | `FILE.parquet` | a Parquet file |
| `rezstd_probe.rs` | A zstd frame decoded and written again through every build: which one matched. | `FILE.zst...` | zstd files |
| `ai_probe.rs` | Model weights in safetensors, transformed so a codec can see their structure. | `info FILE`, `planes FILE OUT`, `entropy FILE`, `xor PREV CUR OUT`, `split FILE OUT` (writes `OUT.0`, `OUT.1`, ...), `exponents FILE` | safetensors files |

## Demonstrations and repros

| File | What it does | ARGS | Needs | One-off |
| :--- | :--- | :--- | :--- | :--- |
| `ai_kv_cache.rs` | A demonstration: blocks of a made-up key-value cache compressed and read back, with the ratio and the times. | | none | yes |
| `cloud_stream.rs` | A demonstration: made-up JSON log records streamed through the writer and the reader, with a seek into the middle. | | none | yes |
| `decode_one.rs` | Decodes one `.glyd` file and prints `OK` with the size, or the error. | `FILE.glyd` | a `.glyd` file | |
| `fuzz_repro.rs` | Replays one recorded fuzz sequence to find the mutation and the decode path that corrupted memory. | `[only] [limit=1000000]` (`only` is one decode path: `decompress`, `decompress_into_raw`, `decompress_parallel` or `decompress_parallel_into_raw`; with one named it writes the case it is on to `/tmp/alk_last_case.txt` and `.bin`) | none | yes |
