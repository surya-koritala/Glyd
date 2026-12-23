- Fixed: a wrong reply was possible after a failed copy from the computer's memory back to the GPU. With the KV cache's
  tier in the computer's memory on (`--kv-host-memory`, on by default), a prompt whose start is held there has it copied
  back. The blocks were already findable as that start before their bytes had arrived. Where the copy failed and the
  server went on (GPU memory that ran out for a moment, as when another program takes it), a later prompt with the same
  start could go on from blocks that still held another conversation's keys and values. Blocks can now be found only
  once their bytes are on the GPU; after a failed copy the prompt is copied back again or run from its tokens. Nothing
  changes where no copy failed.
