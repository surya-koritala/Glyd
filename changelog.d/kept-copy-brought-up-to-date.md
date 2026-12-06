- A model packed by an earlier glyd is brought up to date where it lacks what this one keeps. A copy of LFM3-VL that 0.36.1 packed holds the text
  model alone; this glyd took it as the model's copy and answered text alone from it ("images are off: ... no tensor
  model.vision_tower.patchifier.weight"), while a fresh cache read images. A kept copy is now checked against the tensors a save made today keeps
  as they are; where some are missing it is made again from the release's files, once, and the first lines say so: `The packed copy of NAME was
  made by an earlier glyd and lacks tensors this one keeps (model.vision_tower.patchifier.weight and 42 more): packing it again for this GPU ...`.
  Where the release's files are no longer all on the computer the copy is used as it is, for text, and the line that says images are off also
  says what to run: `glyd pull ORG/NAME`, then start again. A copy made by this glyd is never made again for this.
