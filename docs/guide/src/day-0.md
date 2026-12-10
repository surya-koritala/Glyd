# Day-0 support

How many new releases run on the day they appear. Each night the check of new releases (`scripts/new_releases.sh`, the issue "New releases:
what loads") takes in every model that the organisations behind the README's families put on the Hugging Face Hub in the last two days: their
`config.json` and the headers of their safetensors files, read by ranges, no weights. It says how each one loads with the engine on `main` that
night:

- **ran, by its own builder**: a description builder takes its model type, and every tensor it reads is there;
- **ran, read generically**: no builder takes its type, and its files are of the class the engine reads from them (it runs, and says it has not
  been checked against a reference);
- **refused**: neither, with what kept it from loading;
- **gated**: the Hub asks for a licence to be accepted first, so the check could not read it;
- **not read**: the Hub did not answer, or the files could not be read.

The first night a release is taken in, its outcome goes into the day-0 record, the file
[`day0.tsv`](https://github.com/surya-koritala/Glyd/blob/day0/day0.tsv) of the repository's branch `day0`. A release keeps that first
night's outcome, even when a later change makes it load, so the record says what ran on the day each release appeared. The check runs once a
night, at about 04:00 UTC, so a release's first night is at most a day after it was created.

The **day-0 rate** of a quarter is the share of its releases that ran on their first night, by their own builder or read generically, of those
the check could read. Gated releases and those not read are counted apart. Releases are put in the quarter of the day they were created.
The table below is the record as it was when this guide was built; the file on the branch is up to date with the last night.

{{#include day0-table.md}}

What to do with a release that was refused is the routine on [Adding a model family](adding-a-family.md).
