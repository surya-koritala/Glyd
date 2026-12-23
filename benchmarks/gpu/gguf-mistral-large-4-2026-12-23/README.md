# Mistral Large 4's GGUF against the release

The bf16 GGUF of `ggml-org/Mistral-Large-4-1T-A52B-GGUF` (43 parts, 1,602 tensors) is too large for the machines here, so the reading was held to its
header and to small models when it was added. This compares its weights with the release's (`mistralai/Mistral-Large-4-1T-A52B`) without downloading either: some rows of
every kind of tensor the engine's row `mistral-large4` maps, read by ranges of both (53 MB in all), with the row's mapping written out again in `compare.py`.

**102 of 102 comparisons equal, value for value** (`out.txt`): the embedding, the head and the final norm; at layers 0, 3, 38 and 71 all 24 kinds of a layer's own tensors
the layer has; the last head's rows of `kv_b`, which the file stores apart as keys (turned) and values, at layers with a rotary and with none; the first and the last expert
of each stack at the three layers with experts; and the rotary's learned factors, which the file stores as what the frequencies are divided by (equal once rounded to
the release's bf16). The release's FP8 matrices, with a scale a block of 128, are the file's bf16.

The engine's own tool for this, `glyd-engine ggufmap`, is not told the row's names. It placed 1,244 of the 1,602 tensors by name or shape, and **all 1,244 are the release's bit
for bit** (`ggufmap.txt`, its lines cut at 400 characters; of each kind three layers' rows are read, and the others of the kind are counted with them). The other 357 are the two parts of
`kv_b` and the stacked experts, which it does not split by itself and `compare.py` covers, and the last is the table of the rotary. A first run compared nothing: the storage's
addresses had expired before it came to the weights. It asks for new ones now, reads Mistral's names of the FP8 scales, and took 11 minutes in place of six hours.

## Not shown

- The other rows, layers and experts. The whole file has not been loaded, and no answer from it has been read.
- The file's quantized forms, and files of other converters.

## Again

    python3 -I compare.py > out.txt     # needs numpy and the network
