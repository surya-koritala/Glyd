# The model catalog

What is listed, who owns it, what a model needs before it is listed, and how a change is reviewed. Short on purpose.

## What the catalog is

- The families the engine runs and the levels each runs at: `glyd-engine/src/support.rs`, shown on the [Models](models.md) page.
- Each level's definition: `glyd-engine/src/levels.rs`.
- The cards: `cards/NAME-LEVEL.json`, the quality cards of the levels (src/quality.rs reads them); a repo's Hugging Face card is
  written by `glyd-engine ship` (glyd-engine/src/ship.rs, from ship_card.md.j2 and what it measured), and the pre-packed repos `glyd/NAME-LEVEL` on the Hub.
- The manifest of short names to Hub repos and sizes, `glyd-engine/models.json` (P4, [#153](https://github.com/surya-koritala/Glyd/issues/153)).

The engine tells a family apart by its `config.json`, so a new size of a listed family runs without a catalog entry. An entry
is for a new family, a new level of a family, or a pre-packed repo.

## What we test and showcase

Models released in the last six months. The guide's examples, new measured runs and new cards use them; the cutoff moves with
the date: it is the same day six months before today (on 2026-12-08 it is 2026-06-08; `recent_cutoff` in `glyd-engine/src/models.rs`), and a family
whose default model was released before it is listed as older from that day on, whatever the catalog's file marks. Short names default to models inside it. An older model that already runs keeps running and keeps its entry. It gets no new
showcase.

## Who owns an entry

- The catalog owner is the maintainer who covers the engine in [MAINTAINERS](https://github.com/surya-koritala/Glyd/blob/main/MAINTAINERS).
  Today that is `@surya-koritala`, who covers all areas.
- Each entry has an entry owner, named in the pull request that adds it. The entry owner can re-run its checks on a machine,
  re-measures it when the engine changes in a way that moves its numbers, and answers issues about it. Until a second maintainer
  joins, the catalog owner is the entry owner.
- `.github/CODEOWNERS` lists the catalog files, so a change to one asks the owner for review.
- An entry whose owner has left goes back to the catalog owner, who finds a new owner or removes the entry in a pull request.

## Before a model is listed

Every item is a file or a command in the pull request.

| Needs | What counts |
| :--- | :--- |
| The kind runs | `glyd supports MODEL` exits 0, and the family has a row in `support.rs` with its test (`every_family_is_told_apart` in the same file reads a fixture `config.json`). |
| A logits test | The engine's top-k logits and KL against a stored reference on a fixed prompt, for a small checkpoint of the family. The per-family harness is `glyd-engine logitscheck` (R7, [#146](https://github.com/surya-koritala/Glyd/issues/146): [glyd-engine/docs/logits-tests.md](https://github.com/surya-koritala/Glyd/blob/main/glyd-engine/docs/logits-tests.md)): a case in `glyd-engine/src/logits.rs` with a random model of the family's layout and its fixture in `glyd-engine/tests/logits`. Attach its output for the family's case. |
| A measured run | `glyd run` or `serve` on named hardware, in `benchmarks/gpu/MACHINE-MODEL-DATE/` with a README: the machine, the driver, the engine's commit, the command, the tokens/s, the memory in use, and the log. The entry's `measured` points at it. `benchmarks/gpu/rtx4080s-qwen3-8b-engine-2026-11-20` is the form to copy; the model in a new run is one from the last six months. |
| Quality, for a lossy level | The pack's quality card from `glyd-engine quality --card` (or `ship`'s `quality` step): KL and top-1 agreement against the lossless level on the suite's fixed texts, and its reasoning, code and long-context tasks, held to the level's bar ([docs/quality.md](https://github.com/surya-koritala/Glyd/blob/main/docs/quality.md)). A card that says refuse is not published. The earlier `research/lossy-2026/kld_study.py` figures (KL from bf16 on WikiText-2) may go beside it. |
| License and gating | The model's license, its link, and whether the Hub gates it, recorded in the manifest entry (`license`, `gated`). If the license allows redistributing derived weights, a pre-packed repo may be published and its card carries the base license (as `cards/nemotron-3-hummingbird.LICENSE` does). If it does not, the model is listed as run-from-the-original-repo only. A gated model's message names the license page and `glyd login`. |
| A card | `cards/NAME-LEVEL.json` with `size_gb`, the speed on each GPU measured, the quality card under `quality` (and `kl_bf16` where it was measured), the date and the Glyd version and commit. A card has only what was measured. A new card is added to `CARDS` in `glyd-engine/src/quality.rs` (a test holds the two lists equal), which is how `glyd fit` shows its figures. |

The Models page needs no edit: it is generated from `support.rs`.

Every entry in `glyd-engine/models.json` carries six fields, and a test in `glyd-engine/src/models.rs`
(`every_entry_says_its_license_whether_it_is_gated_and_where_it_was_measured`) fails CI if one is missing:

| Field | What it says |
| :--- | :--- |
| `license` | The model's license, as the Hub names it (`apache-2.0`, `mit`, or the license's own name where the Hub says `other`). |
| `gated` | `false`, or `"auto"` or `"manual"` as the Hub says: the download needs a login and an accepted license. |
| `ready` | The levels at which there is a ready-made download of the model (`glyd/NAME-LEVEL` on the Hub), an empty list where there is none. The first start and the list of models look for no other; `glyd pull` asks the Hub itself. |
| `measured` | A record in this repository where the engine ran this model, which must exist, or `null` where there is none. |
| `bytes`, `parameters` | The bytes of the release's safetensors files and the parameters in them, as the Hub counts them. The first start goes by them before a plan is made, and `glyd ls --all` says the size of a download by them. |

A `null` is the honest answer for a model nobody has run the engine on, and it keeps that entry from being shown. A manifest
from before these fields still loads: the program only checks that a field, where it is there, is well formed.

## How a review goes

1. The pull request is labeled `area: models` and uses the pull request template. It names the entry owner.
2. `.github/CODEOWNERS` asks the owner for review. The `Build & Test` check must pass.
3. The reviewer goes down the table above and confirms each item: the command was run (re-run `supports` and `fit`), every
   number on the card has a log in the pull request, the license line is right.
4. Where there is a second maintainer, a maintainer does not merge their own catalog change without that review.
5. A number that cannot be repeated is removed from the card, not softened.

## Asking for a model

Open a [Model request](https://github.com/surya-koritala/Glyd/issues/new?template=model_request.yml). Run
`glyd supports MODEL` first and paste what it says; the form also asks for the architecture, the license, whether the
Hub gates it, the size you would run and the hardware.

- If `supports` says the kind runs, the reply is the command to run it. A catalog entry is only needed for a pre-packed repo
  or a card.
- If it does not, the request becomes an engine issue labeled `area: models`. A maintainer decides if it joins the
  [ROADMAP](https://github.com/surya-koritala/Glyd/blob/main/ROADMAP.md), and says why if not.
- Someone who can test on the hardware, or who sends the logits fixture and the measured run, moves a request fastest.
