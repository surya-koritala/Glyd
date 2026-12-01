- Adding a model family is a routine of a few commands (the guide's page "Adding a model family", brought up to date): `glyd-engine intake ORG/NAME`
  now says how many of a release's tensors its description reads, the parts it leaves by name with their counts, and whether a row of the support
  table runs it and at which levels (or the refusal `glyd run` would give); with `--record` it says the next step.
- `glyd-engine addfamily [ORG/NAME ...]` does the mechanical parts in order: each release's header recorded where the tests read it, every fixture
  config's missing description recorded, every case's missing reference fixture recorded from the CPU reference on the case's seed, then the lists a
  case's name goes in and everything that is half added, each in a sentence that names the file and what to do (status 3 where anything is).
- A test, `no_family_is_half_added`, fails in those sentences where a family is half added: a case with no reference fixture or a fixture with no case,
  a fixture config with no recorded description or a record with no config, a case kindcheck does not run, a case whose small model holds tensors its
  description does not read, a family README.md lists that no support row runs.
- A new random case needs no line in the logits checks' model maker or the executor's loader: each finds it by the case table, and a family of
  described layers is loaded by the dense loader.
