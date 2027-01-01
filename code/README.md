# Glyd Code

The coding agent that `glyd code` opens. It is based on [OpenCode](https://opencode.ai) (MIT), and is not made by or affiliated with the OpenCode team.

This folder is no copy of their source. It says which version of it is taken, what is changed, and how the program is made:

| File | What it holds |
|---|---|
| `pin` | OpenCode's version, its commit and the sha256 of its source; Bun's version and its sums |
| `patches/` | our changes to their files, in order, each with one purpose, said in its first lines |
| `files/` | files of our own that go beside theirs: the theme, the panels, what asks Glyd for its models, and the tool that reads a web page, from OpenCode 2.6.7 |
| `colours.ts`, `colours.tsv` | the grammars that colour code, built in (OpenCode fetches them while it runs), each with its source and licence |
| `build.sh`, `source.sh` | fetches, checks, patches, builds and packs the program |
| `page.sh`, `page.sum` | builds the page that `glyd code --web` opens, apart from the program: once for each state of what it is made of (`page.sh key`), and kept; the sum it must have |
| `page-names.ts`, `page-names.txt`, `page-icons/` | the page's texts say Glyd Code, by rule, and every file of the finished page is read for their name; our icons |
| `page-licences.ts` | the licence of every part that went into the page, for `licences.ts` |
| `names.ts`, `names.txt` | the build stops where the program would say a name of theirs that has not been read and agreed to |
| `licences.ts`, `allowed.txt`, `exceptions.tsv`, `LGPL.txt`, `mpl.tsv`, `licences/` | the licence of every part that went in; the build stops at one that is not allowed |
| `sources.sh` | the sources of the parts under the LGPL, as a file of a release |
| `released.txt` | whether Glyd's releases have the program: yes, or no, with the day it was decided |
| `test.sh`, `offline.ts`, `packets.ts`, `calls.ts` | a whole task with every call out refused and seen: one call, or one file outside its own folders, fails it |
| `first.ts` | the first use as a person has it, with a Glyd of the same version: asked, downloaded, broken off and gone on with, checked, opened, taken away |
| `walk.ts` | the way of somebody who has just put Glyd on a computer, at the terminal and on the page in a real Chrome: a download stopped, closed and cut off, a setting that holds, the page reloaded, a project whose files name another provider, an update from an earlier release cut off anywhere, nothing left running. Each check says what a person would see were it not so, and keeps the screen |
| `person.ts`, `screen.ts`, `chrome.ts`, `hub.ts` | what it walks with: a home and a terminal of its own, what stands on that terminal's screen, a Chrome, and a stand-in for the Hugging Face Hub |
| `tests.sh`, `tests-differ.txt` | OpenCode's own tests and ours on the patched source, and those of theirs that hold what Glyd Code does otherwise |

```sh
code/page.sh                                  # the page, on Linux x86_64: long, and once for all systems
code/build.sh linux-x64                       # or linux-arm64, darwin-arm64, windows-x64: on a machine of that system
code/test.sh target/glyd-code/glyd-code-v*/glyd-code
code/tests.sh
GLYD_CODE_PROGRAM=/path/to/glyd-code glyd code MODEL        # your own build, in place of the release's
```

`tests.sh` gives each test 30 seconds; on a busy machine `GLYD_CODE_TEST_SECONDS=90 code/tests.sh` gives them more.

**A new version of OpenCode.** Change `pin` and run `build.sh`. A patch that no longer applies stops it and names itself. Read each new name, licence and
failing test before it goes into its list, and what the version calls by itself: `test.sh` sees only the calls that its own task leads to.

**A release** builds, tries and signs the program for each system and keeps it beside Glyd's own files (`.github/workflows/release.yml`), while `released.txt` says
yes. Were it to say no, a release would have none of it, and `glyd code` would open the OpenCode that is installed.
`gh workflow run release.yml --ref BRANCH -f task=glyd-code` does the builds and the trials alone. The page is kept and is built again only
where `page.sh key` has changed or the kept file is gone. Two builds of one key have the same files, byte for byte; `page.sum` has the sum of them that a release's page must have (`page.sh of FILE`).
