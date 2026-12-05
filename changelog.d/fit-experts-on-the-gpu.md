- `fit` counts a mixture of experts' own time in a step, and says a wider range for one. With every expert on the GPU a step's time had no term
  for a layer of experts (its router, the choice, each chosen expert's products), and no calibration record is of a mixture of experts: Granite
  Swash 3B ran 21 to 27% under what `fit` said at every level on an RTX 4080 SUPER (452 tokens a second said at penguin, 344 made), Mellum 2.1 12B
  5 to 8% under. A layer of experts now adds 16 microseconds to a step, and such a plan's range is at least -11% to +8% of its speed, with the reason
  in the `speeds:` line.
  - The 16 microseconds are not a fit of one model and not a law. The two releases' own figures differ: 17 to 18 a layer closes Swash's lossy
    levels and 25 its penguin, about 7 closes Mellum's; a time a layer, a time a chosen expert and a share of the experts' bytes were each tried and
    none holds both. With 16, the fourteen runs measured (2026-12-05, `plancheck`, one user, 8,192 tokens of context, the median of 3; Swash at four
    levels, Mellum at kestrel, linnet and wren, each at about 1,000 and 6,800 prompt tokens) are predicted from 7.1% slow (Mellum at wren) to 11.3%
    fast (Swash at penguin, 6,798 tokens); the ten at lossy levels are within 7.9%. The range is those runs', outward. A third release was not run.
  - On the card, with no run of either model observed, `fit` now says Swash 376 tokens a second at penguin (335 to 414), 455 at kestrel (405 to
    501), 478 at linnet (426 to 526) and 503 at wren (448 to 554), where 344, 451, 467 and 486 were made at 984 prompt tokens; Mellum 242 at
    kestrel (216 to 266), 267 at linnet (238 to 294) and 298 at wren (265 to 328), where 258, 286 and 321 were made at 932.
  - Not changed: a dense model's speeds and bands (no record moved); a plan with experts in the computer's memory, whose time a layer of experts is
    its own figure (Nemotron 3.5 Bolt's record, 60 predicted and 24 to 40 made, is of that path, with experts copied as they are read, which `fit`
    does not price); the prompt rate, which `fit` said 35 to 53% too fast for Mellum (13,527 tokens a second, 8,830 to 10,022 made), and for
    Swash within 7% at its lossy levels and 13% too fast at penguin at 984 tokens, 74 to 91% too fast at 6,798.
